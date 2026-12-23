//! Write-back buffer in front of the state and trie tables.
//!
//! The keys of these tables are hashes, so nearly every changed entry lives on its own leaf page,
//! and MDBX has to write that whole page again on every commit. The buffer keeps the changed
//! entries in memory, writes each commit's changes to a journal table in the same MDBX transaction,
//! and moves a small slice of the key space into the real tables per commit. An entry that changes
//! many times between two visits of its slice, and entries that share a page, then cost one page.
//!
//! - Every transaction sees the buffer merged with the tables, so callers do not notice it.
//! - A read transaction uses the buffer that was committed together with the MDBX snapshot it
//!   reads.
//! - The journal is replayed when the database is opened, so a crash loses nothing that was
//!   committed.

use crate::{version, DatabaseError};
use reth_libmdbx::{
    ffi::MDBX_dbi, Cursor, DatabaseFlags, Environment, Error as MdbxError, Transaction,
    TransactionKind, WriteFlags, RO, RW,
};
use reth_storage_errors::db::DatabaseErrorInfo;
use reth_tracing::tracing::{debug, info};
use rustc_hash::FxHashSet;
use std::{
    borrow::Cow,
    collections::VecDeque,
    fmt,
    ops::Bound,
    path::Path,
    sync::{Arc, Mutex, RwLock},
    time::Instant,
};

/// Name of the table that holds the changes of every commit until all of them reached the real
/// tables.
pub const STATE_BUFFER_JOURNAL: &str = "StateBufferJournal";

/// Longest key and subkey of any buffered table, together.
const MAX_KEY_LEN: usize = 65;
/// Journal values are cut into chunks that fill one 8 KB page, header included.
///
/// The free pages of a large database are scattered. MDBX gives up looking for a run of them after
/// a while and makes the file longer, so chunks of several pages would grow it on every commit.
const JOURNAL_CHUNK: usize = 8192 - 20;
/// A commit that changes more entries than this, such as a pipeline stage, bypasses the buffer.
const BULK_COMMIT_ENTRIES: usize = 2_000_000;
/// Above this many entries, commits move more than one slice.
const MAX_BUFFERED_ENTRIES: usize = 16_000_000;
/// Entries moved per transaction when the buffer is emptied on startup.
const DRAIN_CHUNK: usize = 200_000;
/// Marks a deleted entry in the journal.
const JOURNAL_DELETED: u16 = u16::MAX;

/// Layout of a buffered table. Only the storage v2 key encodings are supported.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BufferedTable {
    index: usize,
    name: &'static str,
    key_len: usize,
    /// Length of the subkey at the start of each value; zero for tables without duplicates.
    subkey_len: usize,
}

const BUFFERED_TABLES: [BufferedTable; 4] = [
    BufferedTable { index: 0, name: "HashedAccounts", key_len: 32, subkey_len: 0 },
    BufferedTable { index: 1, name: "HashedStorages", key_len: 32, subkey_len: 32 },
    BufferedTable { index: 2, name: "AccountsTrie", key_len: 33, subkey_len: 0 },
    BufferedTable { index: 3, name: "StoragesTrie", key_len: 32, subkey_len: 33 },
];

impl BufferedTable {
    pub(crate) fn by_name(name: &str) -> Option<&'static Self> {
        BUFFERED_TABLES.iter().find(|table| table.name == name)
    }

    const fn len(&self) -> usize {
        self.key_len + self.subkey_len
    }

    const fn is_dup(&self) -> bool {
        self.subkey_len > 0
    }

    /// Key of the entry that `key` and `value` form.
    fn entry_key(&self, key: &[u8], value: &[u8]) -> Result<EntryKey, DatabaseError> {
        if key.len() != self.key_len || value.len() < self.subkey_len {
            return Err(self.unsupported_key(key.len()))
        }
        Ok(EntryKey::new(key, &value[..self.subkey_len]))
    }

    fn unsupported_key(&self, len: usize) -> DatabaseError {
        DatabaseError::Other(format!(
            "the state buffer only supports storage v2 keys; {} got a key of {len} bytes",
            self.name
        ))
    }
}

/// Key followed by the subkey, padded to a fixed length. Compares like MDBX orders the entries of
/// one table.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EntryKey([u8; MAX_KEY_LEN]);

impl EntryKey {
    const MIN: Self = Self([0; MAX_KEY_LEN]);
    const MAX: Self = Self([0xff; MAX_KEY_LEN]);

    fn new(key: &[u8], subkey: &[u8]) -> Self {
        Self::padded(key, subkey, 0)
    }

    /// Largest entry key that starts with `key`.
    fn last_of(key: &[u8]) -> Self {
        Self::padded(key, &[], 0xff)
    }

    fn padded(key: &[u8], subkey: &[u8], padding: u8) -> Self {
        let mut bytes = [padding; MAX_KEY_LEN];
        bytes[..key.len()].copy_from_slice(key);
        bytes[key.len()..key.len() + subkey.len()].copy_from_slice(subkey);
        Self(bytes)
    }

    fn successor(mut self) -> Option<Self> {
        for byte in self.0.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                return Some(self)
            }
        }
        None
    }

    fn predecessor(mut self) -> Option<Self> {
        for byte in self.0.iter_mut().rev() {
            *byte = byte.wrapping_sub(1);
            if *byte != 0xff {
                return Some(self)
            }
        }
        None
    }
}

impl fmt::Debug for EntryKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

/// Value of an entry as MDBX stores it, subkey included. `None` marks an entry that was deleted.
type EntryValue = Option<Arc<[u8]>>;
type EntryMap = imbl::OrdMap<EntryKey, EntryValue>;

/// Entries that changed and are not in the tables yet. Cloning is cheap: clones share the unchanged
/// parts.
#[derive(Clone, Default)]
pub(crate) struct StateBuffer {
    entries: [EntryMap; 4],
}

impl StateBuffer {
    fn len(&self) -> usize {
        self.entries.iter().map(|entries| entries.len()).sum()
    }
}

impl fmt::Debug for StateBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateBuffer").field("entries", &self.len()).finish()
    }
}

/// Buffer of the running write transaction, and what the transaction changed in it.
#[derive(Debug, Default)]
pub(crate) struct WriteBuffer {
    buffer: StateBuffer,
    changed: [FxHashSet<EntryKey>; 4],
    cleared: [bool; 4],
}

impl WriteBuffer {
    fn set(&mut self, table: &BufferedTable, key: EntryKey, value: EntryValue) {
        self.buffer.entries[table.index].insert(key, value);
        self.changed[table.index].insert(key);
    }

    fn is_changed(&self) -> bool {
        self.cleared.contains(&true) || self.changed.iter().any(|changed| !changed.is_empty())
    }

    fn journal(&self) -> Vec<u8> {
        let mut journal = Vec::new();
        for table in &BUFFERED_TABLES {
            let changed = &self.changed[table.index];
            journal.push(self.cleared[table.index] as u8);
            journal.extend((changed.len() as u32).to_be_bytes());
            for key in changed {
                journal.extend(&key.0[..table.len()]);
                match &self.buffer.entries[table.index][key] {
                    Some(value) => {
                        let value = &value[table.subkey_len..];
                        journal.extend((value.len() as u16).to_be_bytes());
                        journal.extend(value);
                    }
                    None => journal.extend(JOURNAL_DELETED.to_be_bytes()),
                }
            }
        }
        journal
    }
}

/// Applies one commit's journal to `buffer`.
fn replay(buffer: &mut StateBuffer, journal: &[u8]) -> Result<(), DatabaseError> {
    fn take<'a>(journal: &mut &'a [u8], len: usize) -> Result<&'a [u8], DatabaseError> {
        let (taken, rest) = journal
            .split_at_checked(len)
            .ok_or_else(|| DatabaseError::Other("the state buffer journal is cut short".into()))?;
        *journal = rest;
        Ok(taken)
    }

    let mut journal = journal;
    for table in &BUFFERED_TABLES {
        let entries = &mut buffer.entries[table.index];
        if take(&mut journal, 1)?[0] != 0 {
            entries.clear();
        }
        let count = u32::from_be_bytes(take(&mut journal, 4)?.try_into().expect("4 bytes"));
        for _ in 0..count {
            let key = take(&mut journal, table.len())?;
            let len = u16::from_be_bytes(take(&mut journal, 2)?.try_into().expect("2 bytes"));
            let value = if len == JOURNAL_DELETED {
                None
            } else {
                Some([&key[table.key_len..], take(&mut journal, len as usize)?].concat().into())
            };
            entries.insert(EntryKey::new(key, &[]), value);
        }
    }
    Ok(())
}

fn journal_key(sequence: u64, part: u32) -> [u8; 12] {
    let mut key = [0; 12];
    key[..8].copy_from_slice(&sequence.to_be_bytes());
    key[8..].copy_from_slice(&part.to_be_bytes());
    key
}

fn journal_sequence(key: &[u8]) -> Result<u64, DatabaseError> {
    key.get(..8)
        .map(|sequence| u64::from_be_bytes(sequence.try_into().expect("8 bytes")))
        .ok_or(DatabaseError::Decode)
}

fn read_error(error: impl Into<DatabaseErrorInfo>) -> DatabaseError {
    DatabaseError::Read(error.into())
}

fn write_error(error: impl Into<DatabaseErrorInfo>) -> DatabaseError {
    DatabaseError::Commit(error.into())
}

type RawEntry = (Cow<'static, [u8]>, Cow<'static, [u8]>);

/// Reads the whole journal. Returns the buffer it describes and the sequence number after its last
/// commit.
fn load_journal<K: TransactionKind>(
    txn: &Transaction<K>,
    dbi: MDBX_dbi,
) -> Result<(StateBuffer, u64), DatabaseError> {
    let mut buffer = StateBuffer::default();
    let mut cursor = txn.cursor_with_dbi(dbi).map_err(read_error)?;
    let mut sequence = 0;
    let mut journal = Vec::new();
    let mut next: Option<RawEntry> = cursor.first().map_err(read_error)?;
    while let Some((key, chunk)) = next {
        let chunk_sequence = journal_sequence(&key)?;
        if chunk_sequence != sequence && !journal.is_empty() {
            replay(&mut buffer, &journal)?;
            journal.clear();
        }
        sequence = chunk_sequence;
        journal.extend_from_slice(&chunk);
        next = cursor.next().map_err(read_error)?;
    }
    if !journal.is_empty() {
        replay(&mut buffer, &journal)?;
        sequence += 1;
    }
    Ok((buffer, sequence))
}

/// Removes the journal of every commit before `sequence`.
fn truncate_journal(
    txn: &Transaction<RW>,
    dbi: MDBX_dbi,
    sequence: u64,
) -> Result<(), DatabaseError> {
    let mut cursor = txn.cursor_with_dbi(dbi).map_err(write_error)?;
    while let Some((key, _)) = cursor.first::<Cow<'_, [u8]>, ()>().map_err(write_error)? {
        if journal_sequence(&key)? >= sequence {
            break
        }
        cursor.del(WriteFlags::CURRENT).map_err(write_error)?;
    }
    Ok(())
}

/// Writes `entries` to the table. Entries that already hold the same value are left alone, so their
/// page stays clean.
fn write_entries(
    txn: &Transaction<RW>,
    table: &BufferedTable,
    entries: &[(EntryKey, EntryValue)],
) -> Result<(), DatabaseError> {
    let dbi = txn.open_db(Some(table.name)).map_err(write_error)?.dbi();
    let mut cursor = txn.cursor_with_dbi(dbi).map_err(write_error)?;
    for (entry_key, value) in entries {
        let key = &entry_key.0[..table.key_len];
        let subkey = &entry_key.0[table.key_len..table.len()];
        let stored: Option<Cow<'_, [u8]>> = if table.is_dup() {
            cursor
                .get_both_range::<Cow<'_, [u8]>>(key, subkey)
                .map_err(write_error)?
                .filter(|stored| stored.starts_with(subkey))
        } else {
            cursor.set(key).map_err(write_error)?
        };
        if stored.as_deref() == value.as_deref() {
            continue
        }
        if stored.is_some() && (table.is_dup() || value.is_none()) {
            cursor.del(WriteFlags::CURRENT).map_err(write_error)?;
        }
        if let Some(value) = value {
            cursor.put(key, value, WriteFlags::UPSERT).map_err(write_error)?;
        }
    }
    Ok(())
}

/// Which slice of the key space moves into the tables next.
///
/// One revolution visits every slice once. All entries buffered before a revolution began are in
/// the tables when it ends, which is when their journal can go.
#[derive(Debug, Clone, Default)]
struct Schedule {
    /// Sequence number of the next commit in the journal.
    next_sequence: u64,
    /// `next_sequence` when the running revolution began. Zero until the first one after opening
    /// begins.
    revolution_start: u64,
    /// First key of each slice but the first, per table.
    bounds: [Vec<EntryKey>; 4],
    slice: usize,
}

/// State buffer of an environment, shared by its transactions.
pub(crate) struct SharedStateBuffer {
    /// Commits per revolution.
    commits: usize,
    journal: MDBX_dbi,
    /// Buffers by the ID of the MDBX transaction that committed them, oldest first.
    versions: Mutex<VecDeque<(u64, Arc<StateBuffer>)>>,
    /// Only used by the write transaction.
    schedule: Mutex<Schedule>,
}

impl fmt::Debug for SharedStateBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedStateBuffer")
            .field("commits", &self.commits)
            .field("versions", &self.versions)
            .finish_non_exhaustive()
    }
}

impl SharedStateBuffer {
    /// Opens the buffer of a writable environment. Without `commits`, moves everything a previous
    /// run left in the journal into the tables and returns `None`.
    pub(crate) fn open(
        env: &Environment,
        path: &Path,
        commits: Option<usize>,
    ) -> Result<Option<Self>, DatabaseError> {
        let start = Instant::now();
        let txn = env.begin_rw_txn().map_err(|e| DatabaseError::InitTx(e.into()))?;
        let commits = commits.filter(|commits| *commits > 0);
        let journal = match txn.open_db(Some(STATE_BUFFER_JOURNAL)) {
            Ok(journal) => journal.dbi(),
            Err(MdbxError::NotFound) if commits.is_none() => return Ok(None),
            Err(MdbxError::NotFound) => txn
                .create_db(Some(STATE_BUFFER_JOURNAL), DatabaseFlags::default())
                .map_err(|e| DatabaseError::CreateTable(e.into()))?
                .dbi(),
            Err(e) => return Err(DatabaseError::Open(e.into())),
        };
        let (buffer, next_sequence) = load_journal(&txn, journal)?;
        txn.commit().map_err(write_error)?;
        info!(
            target: "storage::db::state_buffer",
            entries = buffer.len(),
            commits,
            elapsed = ?start.elapsed(),
            "Loaded the state buffer"
        );

        let Some(commits) = commits else {
            drain(env, journal, buffer)?;
            version::set_state_buffer_db_version(path, false)
                .map_err(|e| DatabaseError::Other(e.to_string()))?;
            return Ok(None)
        };
        version::set_state_buffer_db_version(path, true)
            .map_err(|e| DatabaseError::Other(e.to_string()))?;

        Ok(Some(Self {
            commits,
            journal,
            // Zero, because the snapshot has no fixed ID here: MDBX does not count a commit without
            // changes.
            versions: Mutex::new(VecDeque::from([(0, Arc::new(buffer))])),
            // The first commit begins a revolution. Nothing in the journal may go before that one
            // is complete.
            schedule: Mutex::new(Schedule { next_sequence, slice: commits, ..Default::default() }),
        }))
    }

    /// Buffer that belongs to the MDBX snapshot of transaction `id`. `None` if a newer commit
    /// already replaced it.
    fn version(&self, id: u64) -> Option<Arc<StateBuffer>> {
        let versions = self.versions.lock().unwrap();
        versions.iter().rev().find(|(version, _)| *version <= id).map(|(_, buffer)| buffer.clone())
    }

    /// Begins a read transaction together with its buffer.
    pub(crate) fn begin_ro(
        &self,
        env: &Environment,
    ) -> reth_libmdbx::Result<(Transaction<RO>, TxBuffer)> {
        loop {
            let txn = env.begin_ro_txn()?;
            if let Some(buffer) = self.version(txn.id()?) {
                return Ok((txn, TxBuffer::Read(buffer)))
            }
        }
    }

    /// Begins the write transaction together with its buffer.
    pub(crate) fn begin_rw(
        self: &Arc<Self>,
        env: &Environment,
    ) -> reth_libmdbx::Result<(Transaction<RW>, TxBuffer)> {
        let txn = env.begin_rw_txn()?;
        // Waits until the previous commit has settled which version is the last one.
        let _schedule = self.schedule.lock().unwrap();
        let buffer = self.versions.lock().unwrap().back().expect("never empty").1.as_ref().clone();
        let write = Arc::new(RwLock::new(WriteBuffer { buffer, ..Default::default() }));
        Ok((txn.clone(), TxBuffer::Write { shared: self.clone(), txn, write }))
    }

    /// Writes the journal of `write` and moves the next slice into the tables, then runs `commit`.
    fn commit<R>(
        &self,
        txn: &Transaction<RW>,
        mut write: WriteBuffer,
        commit: impl FnOnce() -> Result<R, DatabaseError>,
    ) -> Result<R, DatabaseError> {
        let start = Instant::now();
        let mut schedule = self.schedule.lock().unwrap();
        let mut next = schedule.clone();
        let changed = write.changed.iter().map(|changed| changed.len()).sum::<usize>();
        let mut moved = 0;
        if changed > BULK_COMMIT_ENTRIES {
            for table in &BUFFERED_TABLES {
                moved += move_range(
                    txn,
                    table,
                    &mut write.buffer,
                    Bound::Unbounded,
                    Bound::Unbounded,
                )?;
            }
            truncate_journal(txn, self.journal, u64::MAX)?;
            next.slice = self.commits;
            write = WriteBuffer::default();
        }
        // Written even if it is empty: MDBX gives a commit without changes no ID, and readers would
        // wait for it forever.
        let journal = write.journal();
        let mut cursor = txn.cursor_with_dbi(self.journal).map_err(write_error)?;
        for (part, chunk) in journal.chunks(JOURNAL_CHUNK).enumerate() {
            cursor
                .put(&journal_key(next.next_sequence, part as u32), chunk, WriteFlags::APPEND)
                .map_err(write_error)?;
        }
        let journal_len = journal.len();
        next.next_sequence += 1;
        loop {
            moved += self.move_slice(txn, &mut write.buffer, &mut next)?;
            if write.buffer.len() <= MAX_BUFFERED_ENTRIES {
                break
            }
        }

        let entries = write.buffer.len();
        let version = txn.id().map_err(write_error)?;
        // Published before the commit: a reader sees this version only once its MDBX snapshot has
        // the same ID.
        self.versions.lock().unwrap().push_back((version, Arc::new(write.buffer)));
        let prepared = start.elapsed();
        let result = commit();
        let replaced: Vec<_> = {
            let mut versions = self.versions.lock().unwrap();
            if result.is_ok() {
                let last = versions.len() - 1;
                versions.drain(..last).collect()
            } else {
                versions.pop_back().into_iter().collect()
            }
        };
        if result.is_ok() {
            *schedule = next;
        }
        drop(replaced);

        metrics::gauge!("db.state_buffer.entries").set(entries as f64);
        metrics::counter!("db.state_buffer.moved_entries").increment(moved as u64);
        metrics::counter!("db.state_buffer.journal_bytes").increment(journal_len as u64);
        metrics::gauge!("db.state_buffer.prepare_seconds").set(prepared.as_secs_f64());
        debug!(
            target: "storage::db::state_buffer",
            changed, moved, entries, journal_len, slice = schedule.slice, ?prepared,
            elapsed = ?start.elapsed(),
            "Committed the state buffer"
        );
        result
    }

    /// Moves the next slice into the tables. Starts a new revolution when the last one is complete.
    fn move_slice(
        &self,
        txn: &Transaction<RW>,
        buffer: &mut StateBuffer,
        schedule: &mut Schedule,
    ) -> Result<usize, DatabaseError> {
        if schedule.slice >= self.commits {
            // Everything buffered before the finished revolution began is in the tables.
            truncate_journal(txn, self.journal, schedule.revolution_start)?;
            schedule.revolution_start = schedule.next_sequence;
            schedule.slice = 0;
            for (bounds, entries) in schedule.bounds.iter_mut().zip(&buffer.entries) {
                let slice_len = entries.len().div_ceil(self.commits).max(1);
                *bounds = entries.keys().step_by(slice_len).skip(1).copied().collect();
            }
        }
        let mut moved = 0;
        for table in &BUFFERED_TABLES {
            let bounds = &schedule.bounds[table.index];
            if schedule.slice > bounds.len() {
                continue
            }
            let from = match schedule.slice {
                0 => Bound::Unbounded,
                slice => Bound::Included(bounds[slice - 1]),
            };
            let to =
                bounds.get(schedule.slice).map_or(Bound::Unbounded, |key| Bound::Excluded(*key));
            moved += move_range(txn, table, buffer, from, to)?;
        }
        schedule.slice += 1;
        Ok(moved)
    }
}

/// Moves the entries of one key range from the buffer into the table.
fn move_range(
    txn: &Transaction<RW>,
    table: &BufferedTable,
    buffer: &mut StateBuffer,
    from: Bound<EntryKey>,
    to: Bound<EntryKey>,
) -> Result<usize, DatabaseError> {
    let entries = &mut buffer.entries[table.index];
    let moved: Vec<_> =
        entries.range((from, to)).map(|(key, value)| (*key, value.clone())).collect();
    write_entries(txn, table, &moved)?;
    if moved.len() == entries.len() {
        entries.clear();
    } else {
        for (key, _) in &moved {
            entries.remove(key);
        }
    }
    Ok(moved.len())
}

/// Moves the whole buffer into the tables and empties the journal.
fn drain(env: &Environment, journal: MDBX_dbi, buffer: StateBuffer) -> Result<(), DatabaseError> {
    let start = Instant::now();
    let entries = buffer.len();
    for table in &BUFFERED_TABLES {
        let moved: Vec<_> =
            buffer.entries[table.index].iter().map(|(key, value)| (*key, value.clone())).collect();
        for chunk in moved.chunks(DRAIN_CHUNK) {
            let txn = env.begin_rw_txn().map_err(|e| DatabaseError::InitTx(e.into()))?;
            write_entries(&txn, table, chunk)?;
            txn.commit().map_err(write_error)?;
        }
    }
    // The journal goes last: until then, replaying it gives the same result again.
    let txn = env.begin_rw_txn().map_err(|e| DatabaseError::InitTx(e.into()))?;
    truncate_journal(&txn, journal, u64::MAX)?;
    txn.commit().map_err(write_error)?;
    info!(
        target: "storage::db::state_buffer",
        entries,
        elapsed = ?start.elapsed(),
        "Emptied the state buffer"
    );
    Ok(())
}

/// State buffer of a read-only environment, whose database another process may be writing.
#[derive(Debug, Default)]
pub(crate) struct ReadOnlyStateBuffer {
    /// Last loaded buffer, and the first and last journal keys it was loaded from.
    #[expect(clippy::type_complexity)]
    loaded: Mutex<Option<((Vec<u8>, Vec<u8>), Arc<StateBuffer>)>>,
}

impl ReadOnlyStateBuffer {
    /// Buffer that belongs to the snapshot of `txn`. `None` if the database has no journal.
    pub(crate) fn buffer(&self, txn: &Transaction<RO>) -> Result<Option<TxBuffer>, DatabaseError> {
        let journal = match txn.open_db(Some(STATE_BUFFER_JOURNAL)) {
            Ok(journal) => journal.dbi(),
            Err(MdbxError::NotFound) => return Ok(None),
            Err(e) => return Err(DatabaseError::Open(e.into())),
        };
        let mut cursor = txn.cursor_with_dbi(journal).map_err(read_error)?;
        let Some((first, _)) = cursor.first::<Vec<u8>, ()>().map_err(read_error)? else {
            return Ok(None)
        };
        let Some((last, _)) = cursor.last::<Vec<u8>, ()>().map_err(read_error)? else {
            return Ok(None)
        };
        let mut loaded = self.loaded.lock().unwrap();
        if let Some((range, buffer)) = &*loaded && *range == (first.clone(), last.clone()) {
            return Ok(Some(TxBuffer::Read(buffer.clone())))
        }
        let buffer = Arc::new(load_journal(txn, journal)?.0);
        *loaded = Some(((first, last), buffer.clone()));
        Ok(Some(TxBuffer::Read(buffer)))
    }
}

/// Buffer as one transaction sees it.
#[derive(Debug)]
pub(crate) enum TxBuffer {
    Read(Arc<StateBuffer>),
    Write { shared: Arc<SharedStateBuffer>, txn: Transaction<RW>, write: Arc<RwLock<WriteBuffer>> },
}

impl TxBuffer {
    /// Cursor over the buffer merged with `table`.
    pub(crate) fn cursor(&self, table: &'static BufferedTable) -> BufferedCursor {
        let view = match self {
            Self::Read(buffer) => BufferView::Read(buffer.clone()),
            Self::Write { write, .. } => BufferView::Write(write.clone()),
        };
        BufferedCursor { table, view, position: None, current: None, stored: None }
    }

    /// Forgets the entries of `table`, whose stored entries the transaction cleared.
    pub(crate) fn clear(&self, table: &BufferedTable) {
        if let Self::Write { write, .. } = self {
            let mut write = write.write().unwrap();
            write.buffer.entries[table.index].clear();
            write.changed[table.index].clear();
            write.cleared[table.index] = true;
        }
    }

    /// Runs `commit` after bringing the journal and the tables up to date.
    pub(crate) fn commit<R>(
        self,
        commit: impl FnOnce() -> Result<R, DatabaseError>,
    ) -> Result<R, DatabaseError> {
        match self {
            Self::Write { shared, txn, write } => {
                let write = std::mem::take(&mut *write.write().unwrap());
                if write.is_changed() {
                    shared.commit(&txn, write, commit)
                } else {
                    commit()
                }
            }
            Self::Read(_) => commit(),
        }
    }
}

#[derive(Debug)]
enum BufferView {
    Read(Arc<StateBuffer>),
    Write(Arc<RwLock<WriteBuffer>>),
}

impl BufferView {
    fn with<R>(&self, table: &BufferedTable, f: impl FnOnce(&EntryMap) -> R) -> R {
        match self {
            Self::Read(buffer) => f(&buffer.entries[table.index]),
            Self::Write(write) => f(&write.read().unwrap().buffer.entries[table.index]),
        }
    }
}

/// Where the value of the current entry is.
#[derive(Debug)]
enum CurrentValue {
    Buffered(Arc<[u8]>),
    /// In [`BufferedCursor::stored`].
    Stored,
    Copied(Vec<u8>),
}

/// First stored entry at or after `from`. The MDBX cursor is on that entry.
#[derive(Debug)]
struct StoredEntry {
    from: EntryKey,
    entry: Option<(EntryKey, Vec<u8>)>,
}

/// Position in the merged view of a table and the buffer. The MDBX cursor that reads the table is
/// passed to each call.
#[derive(Debug)]
pub(crate) struct BufferedCursor {
    table: &'static BufferedTable,
    view: BufferView,
    /// Key the cursor is on, or was looking for when it found nothing.
    position: Option<EntryKey>,
    /// Entry the cursor is on. `None` after a deletion or a failed search.
    current: Option<CurrentValue>,
    stored: Option<StoredEntry>,
}

/// Key and value of an entry, as MDBX would return them.
type EntryRef<'a> = Option<(&'a [u8], &'a [u8])>;

impl BufferedCursor {
    fn entry(&self) -> EntryRef<'_> {
        let key = self.position.as_ref()?;
        let value = match self.current.as_ref()? {
            CurrentValue::Buffered(value) => value.as_ref(),
            CurrentValue::Copied(value) => value.as_slice(),
            CurrentValue::Stored => self.stored.as_ref()?.entry.as_ref()?.1.as_slice(),
        };
        Some((&key.0[..self.table.key_len], value))
    }

    /// Entry the cursor is on, if its key is `key`.
    fn entry_of(&self, key: &[u8]) -> EntryRef<'_> {
        self.entry().filter(|(found, _)| *found == key)
    }

    fn search_key(&self, key: &[u8], subkey: &[u8]) -> Result<EntryKey, DatabaseError> {
        if key.len() != self.table.key_len || ![0, self.table.subkey_len].contains(&subkey.len()) {
            return Err(self.table.unsupported_key(key.len()))
        }
        Ok(EntryKey::new(key, subkey))
    }

    fn stored_key(&self, key: &[u8], value: &[u8]) -> EntryKey {
        EntryKey::new(key, &value[..self.table.subkey_len])
    }

    /// Points the MDBX cursor to the first stored entry at or after `from`.
    fn seek_stored<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        from: EntryKey,
        same_key: bool,
    ) -> Result<(), DatabaseError> {
        let mut follows = false;
        if let Some(stored) = &self.stored {
            match &stored.entry {
                _ if from < stored.from => {}
                Some((key, _)) if from <= *key => return Ok(()),
                Some((key, _)) => follows = key.successor() == Some(from),
                None => return Ok(()),
            }
        }
        self.stored = None;
        let mut found: Option<RawEntry> = if follows {
            inner.next().map_err(read_error)?
        } else {
            self.search_stored(inner, from, same_key)?
        };
        // The bound can lie between two keys of the table's own length.
        if let Some((key, value)) = &found && self.stored_key(key, value) < from {
            found = inner.next().map_err(read_error)?;
        }
        let entry = found.map(|(key, value)| (self.stored_key(&key, &value), value.into_owned()));
        // Finding nothing within one key says nothing about the entries after it.
        if entry.is_some() || !same_key {
            self.stored = Some(StoredEntry { from, entry });
        }
        Ok(())
    }

    /// First stored entry whose key is not below `from`, cut to the table's key length. With
    /// `same_key`, finds only entries with the key of `from`, which saves reading the page of the
    /// next key.
    fn search_stored<K: TransactionKind>(
        &self,
        inner: &mut Cursor<K>,
        from: EntryKey,
        same_key: bool,
    ) -> Result<Option<RawEntry>, DatabaseError> {
        let key = &from.0[..self.table.key_len];
        if !self.table.is_dup() {
            return if same_key { inner.set_key(key) } else { inner.set_range(key) }
                .map_err(read_error)
        }
        let subkey = &from.0[self.table.key_len..self.table.len()];
        if let Some(value) = inner.get_both_range(key, subkey).map_err(read_error)? {
            return Ok(Some((Cow::Owned(key.to_vec()), value)))
        }
        if same_key {
            return Ok(None)
        }
        let found: Option<RawEntry> = inner.set_range(key).map_err(read_error)?;
        if found.as_ref().is_some_and(|(found, _)| found.as_ref() == key) {
            return inner.next_nodup().map_err(read_error)
        }
        Ok(found)
    }

    /// Moves to the first entry at or after `from`.
    fn ascend<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        from: EntryKey,
    ) -> Result<bool, DatabaseError> {
        self.ascend_until(inner, from, None)
    }

    /// Moves to the first entry at or after `from`, but not past `last`, the last possible entry of
    /// the key of `from`.
    fn ascend_until<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        from: EntryKey,
        last: Option<EntryKey>,
    ) -> Result<bool, DatabaseError> {
        self.current = None;
        let mut next = Some(from);
        while let Some(from) = next.filter(|from| last.is_none_or(|last| *from <= last)) {
            let buffered = self.view.with(self.table, |entries| {
                entries.get_next(&from).map(|(key, value)| (*key, value.clone()))
            });
            if let Some((key, Some(value))) = &buffered && *key == from {
                self.position = Some(*key);
                self.current = Some(CurrentValue::Buffered(value.clone()));
                return Ok(true)
            }
            self.seek_stored(inner, from, last.is_some())?;
            let stored =
                self.stored.as_ref().and_then(|stored| stored.entry.as_ref()).map(|(key, _)| *key);
            match (buffered, stored) {
                (Some((key, value)), stored) if stored.is_none_or(|stored| key <= stored) => {
                    if let Some(value) = value {
                        self.position = Some(key);
                        self.current = Some(CurrentValue::Buffered(value));
                        return Ok(true)
                    }
                    next = key.successor();
                }
                (_, Some(key)) => {
                    self.position = Some(key);
                    self.current = Some(CurrentValue::Stored);
                    return Ok(true)
                }
                _ => break,
            }
        }
        Ok(false)
    }

    /// Moves to the last entry at or before `to`.
    fn descend<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        to: EntryKey,
    ) -> Result<bool, DatabaseError> {
        self.current = None;
        self.stored = None;
        let mut next = Some(to);
        while let Some(to) = next {
            let buffered = self.view.with(self.table, |entries| {
                entries.get_prev(&to).map(|(key, value)| (*key, value.clone()))
            });
            let mut found = self.search_stored(inner, to, false)?;
            found = match found {
                Some((key, value)) if self.stored_key(&key, &value) <= to => Some((key, value)),
                Some(_) => inner.prev().map_err(read_error)?,
                None => inner.last().map_err(read_error)?,
            };
            let stored = found.map(|(key, value)| (self.stored_key(&key, &value), value));
            match (buffered, stored) {
                (Some((key, value)), stored)
                    if stored.as_ref().is_none_or(|(stored, _)| key >= *stored) =>
                {
                    if let Some(value) = value {
                        self.position = Some(key);
                        self.current = Some(CurrentValue::Buffered(value));
                        return Ok(true)
                    }
                    next = key.predecessor();
                }
                (_, Some((key, value))) => {
                    self.position = Some(key);
                    self.current = Some(CurrentValue::Copied(value.into_owned()));
                    return Ok(true)
                }
                _ => break,
            }
        }
        Ok(false)
    }

    pub(crate) fn first<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        self.ascend(inner, EntryKey::MIN)?;
        Ok(self.entry())
    }

    pub(crate) fn last<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        self.descend(inner, EntryKey::MAX)?;
        Ok(self.entry())
    }

    /// First entry whose key is not below `key`.
    pub(crate) fn seek<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        key: &[u8],
    ) -> Result<EntryRef<'_>, DatabaseError> {
        let from = self.search_key(key, &[])?;
        if !self.ascend(inner, from)? {
            self.position = Some(from);
        }
        Ok(self.entry())
    }

    /// First entry of `key`.
    pub(crate) fn seek_exact<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        key: &[u8],
    ) -> Result<EntryRef<'_>, DatabaseError> {
        self.seek_subkey(inner, key, &[])
    }

    /// First entry of `key` whose subkey is not below `subkey`.
    pub(crate) fn seek_subkey<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        key: &[u8],
        subkey: &[u8],
    ) -> Result<EntryRef<'_>, DatabaseError> {
        let from = self.search_key(key, subkey)?;
        self.ascend_until(inner, from, Some(EntryKey::last_of(key)))?;
        if self.entry_of(key).is_none() {
            self.position = Some(from);
            self.current = None;
        }
        Ok(self.entry())
    }

    pub(crate) fn next<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        let Some(position) = self.position else { return self.first(inner) };
        match position.successor() {
            Some(from) => self.ascend(inner, from)?,
            None => self.current.take().is_none(),
        };
        Ok(self.entry())
    }

    pub(crate) fn prev<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        let Some(position) = self.position else { return self.last(inner) };
        match position.predecessor() {
            Some(to) => self.descend(inner, to)?,
            None => self.current.take().is_none(),
        };
        Ok(self.entry())
    }

    pub(crate) fn current<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        if self.current.is_none() && let Some(position) = self.position {
            self.ascend(inner, position)?;
        }
        Ok(self.entry())
    }

    /// Runs `step`, and stays where the cursor is if that leaves the current key.
    fn within_key<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        step: impl FnOnce(&mut Self, &mut Cursor<K>, EntryKey) -> Result<bool, DatabaseError>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        let Some(position) = self.position else { return Ok(None) };
        let found = step(self, inner, position)?;
        if !found || self.entry_of(&position.0[..self.table.key_len]).is_none() {
            self.position = Some(position);
            self.current = None;
        }
        Ok(self.entry())
    }

    pub(crate) fn next_dup<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        self.within_key(inner, |this, inner, position| match position.successor() {
            Some(from) => this.ascend(inner, from),
            None => Ok(false),
        })
    }

    pub(crate) fn prev_dup<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        self.within_key(inner, |this, inner, position| match position.predecessor() {
            Some(to) => this.descend(inner, to),
            None => Ok(false),
        })
    }

    pub(crate) fn last_dup<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        self.within_key(inner, |this, inner, position| {
            this.descend(inner, EntryKey::last_of(&position.0[..this.table.key_len]))
        })
    }

    /// First entry of the next key.
    pub(crate) fn next_no_dup<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<EntryRef<'_>, DatabaseError> {
        let Some(position) = self.position else { return self.first(inner) };
        if let Some(from) = EntryKey::last_of(&position.0[..self.table.key_len]).successor() {
            self.ascend(inner, from)?;
        } else {
            self.current = None;
        }
        Ok(self.entry())
    }

    fn write(&self) -> &RwLock<WriteBuffer> {
        match &self.view {
            BufferView::Write(write) => write,
            BufferView::Read(_) => unreachable!("only write transactions create writing cursors"),
        }
    }

    /// Inserts or replaces the entry that `key` and `value` form, and moves to it.
    pub(crate) fn put(&mut self, key: &[u8], value: &[u8]) -> Result<(), DatabaseError> {
        let entry_key = self.table.entry_key(key, value)?;
        let value: Arc<[u8]> = value.into();
        self.write().write().unwrap().set(self.table, entry_key, Some(value.clone()));
        self.position = Some(entry_key);
        self.current = Some(CurrentValue::Buffered(value));
        Ok(())
    }

    /// Deletes the entry the cursor is on.
    pub(crate) fn delete_current(&mut self) -> Result<(), DatabaseError> {
        let (Some(position), Some(_)) = (self.position, self.current.take()) else {
            return Err(DatabaseError::Delete(MdbxError::NoData.into()))
        };
        self.write().write().unwrap().set(self.table, position, None);
        Ok(())
    }

    /// Deletes the entry that `key` and `value` form, or all entries of `key` without a value.
    /// Returns whether there was one.
    pub(crate) fn delete<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
        key: &[u8],
        value: Option<&[u8]>,
    ) -> Result<bool, DatabaseError> {
        let value = value.filter(|_| self.table.is_dup());
        let subkey = match value {
            Some(value) => value.get(..self.table.subkey_len).ok_or(DatabaseError::Decode)?,
            None => &[],
        };
        let Some((_, found)) = self.seek_subkey(inner, key, subkey)? else { return Ok(false) };
        match value {
            Some(value) if found != value => return Ok(false),
            Some(_) => self.delete_current()?,
            None => self.delete_current_duplicates(inner)?,
        }
        Ok(true)
    }

    /// Deletes all entries of the key the cursor is on.
    pub(crate) fn delete_current_duplicates<K: TransactionKind>(
        &mut self,
        inner: &mut Cursor<K>,
    ) -> Result<(), DatabaseError> {
        let Some((key, _)) = self.entry() else {
            return Err(DatabaseError::Delete(MdbxError::NoData.into()))
        };
        let key = key.to_vec();
        self.seek_exact(inner, &key)?;
        while self.current.is_some() {
            self.delete_current()?;
            self.next_dup(inner)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        mdbx::{init_db, open_db_read_only, DatabaseArguments, DatabaseEnv},
        tables,
    };
    use alloy_primitives::{B256, U256};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use reth_db_api::{
        cursor::{DbCursorRO, DbCursorRW, DbDupCursorRO, DbDupCursorRW},
        database::Database,
        table::{DupSort, Table},
        transaction::{DbTx, DbTxMut},
    };
    use reth_primitives_traits::{Account, StorageEntry};
    use reth_trie_common::{
        BranchNodeCompact, Nibbles, PackedStorageTrieEntry, PackedStoredNibbles,
        PackedStoredNibblesSubKey,
    };
    use tables::{HashedAccounts, HashedStorages, PackedAccountsTrie, PackedStoragesTrie};

    fn open(path: &Path, commits: Option<usize>) -> DatabaseEnv {
        init_db(path, DatabaseArguments::test().with_state_buffer_commits(commits)).unwrap()
    }

    /// Hash from a small set, so that operations often meet. Some differ in the last byte only.
    fn hash(rng: &mut StdRng, count: u8) -> B256 {
        let mut hash = B256::repeat_byte(rng.random_range(0..count).wrapping_mul(37));
        hash.0[31] = rng.random_range(0..3) * 127;
        hash
    }

    fn nibbles(rng: &mut StdRng) -> Nibbles {
        let len = rng.random_range(0..5);
        Nibbles::from_nibbles((0..len).map(|_| rng.random_range(0..3)).collect::<Vec<u8>>())
    }

    fn node(rng: &mut StdRng) -> BranchNodeCompact {
        BranchNodeCompact::new(0b11, 0, 0b1, vec![B256::random_with(rng)], None)
    }

    fn account(rng: &mut StdRng) -> Account {
        Account { nonce: rng.random_range(0..3), ..Default::default() }
    }

    fn storage_entry(rng: &mut StdRng) -> StorageEntry {
        StorageEntry { key: hash(rng, 6), value: U256::from(rng.random_range(1..1000u64)) }
    }

    fn storage_node(rng: &mut StdRng) -> PackedStorageTrieEntry {
        PackedStorageTrieEntry { nibbles: PackedStoredNibblesSubKey(nibbles(rng)), node: node(rng) }
    }

    fn all<T>(
        walker: Result<impl Iterator<Item = Result<T, DatabaseError>>, DatabaseError>,
    ) -> Vec<T> {
        walker.unwrap().map(Result::unwrap).collect()
    }

    /// Runs the same random reads on both transactions.
    fn compare<T: Table>(
        rng: &mut StdRng,
        buffered: &impl DbTx,
        plain: &impl DbTx,
        mut key: impl FnMut(&mut StdRng) -> T::Key,
    ) where
        T::Value: PartialEq,
    {
        let mut a = buffered.cursor_read::<T>().unwrap();
        let mut b = plain.cursor_read::<T>().unwrap();
        assert_eq!(all(a.walk(None)), all(b.walk(None)));
        assert_eq!(all(a.walk_back(None)), all(b.walk_back(None)));
        let mut found = false;
        for _ in 0..40 {
            let at = key(rng);
            let (a, b) = match rng.random_range(0..8) {
                0 => (a.seek(at.clone()), b.seek(at)),
                1 => (a.seek_exact(at.clone()), b.seek_exact(at)),
                2 => (a.first(), b.first()),
                3 => (a.last(), b.last()),
                4 => {
                    assert_eq!(buffered.get::<T>(at.clone()).unwrap(), plain.get::<T>(at).unwrap());
                    continue
                }
                // Where the cursor is after a failed search is not defined.
                5 if found => (a.prev(), b.prev()),
                6 if found => (a.current(), b.current()),
                _ if found => (a.next(), b.next()),
                _ => continue,
            };
            let b = b.unwrap();
            found = b.is_some();
            assert_eq!(a.unwrap(), b);
        }
    }

    fn compare_dup<T: DupSort>(
        rng: &mut StdRng,
        buffered: &impl DbTx,
        plain: &impl DbTx,
        mut key: impl FnMut(&mut StdRng) -> (T::Key, T::SubKey),
    ) where
        T::Value: PartialEq,
        T::SubKey: Clone,
    {
        let mut a = buffered.cursor_dup_read::<T>().unwrap();
        let mut b = plain.cursor_dup_read::<T>().unwrap();
        for _ in 0..40 {
            let (at, subkey) = key(rng);
            let expected = b.seek_by_key_subkey(at.clone(), subkey.clone()).unwrap();
            assert_eq!(a.seek_by_key_subkey(at.clone(), subkey.clone()).unwrap(), expected);
            if expected.is_some() {
                match rng.random_range(0..5) {
                    0 => assert_eq!(a.next_dup().unwrap(), b.next_dup().unwrap()),
                    1 => assert_eq!(a.next_no_dup().unwrap(), b.next_no_dup().unwrap()),
                    2 => assert_eq!(a.last_dup().unwrap(), b.last_dup().unwrap()),
                    3 => assert_eq!(a.prev_dup().unwrap(), b.prev_dup().unwrap()),
                    _ => assert_eq!(a.next_dup_val().unwrap(), b.next_dup_val().unwrap()),
                }
            }
            assert_eq!(
                all(a.walk_dup(Some(at.clone()), Some(subkey.clone()))),
                all(b.walk_dup(Some(at.clone()), Some(subkey)))
            );
            assert_eq!(all(a.walk_dup(Some(at.clone()), None)), all(b.walk_dup(Some(at), None)));
        }
    }

    fn compare_all(rng: &mut StdRng, buffered: &impl DbTx, plain: &impl DbTx) {
        compare::<HashedAccounts>(rng, buffered, plain, |rng| hash(rng, 7));
        compare::<HashedStorages>(rng, buffered, plain, |rng| hash(rng, 3));
        compare::<PackedAccountsTrie>(rng, buffered, plain, |rng| PackedStoredNibbles(nibbles(rng)));
        compare::<PackedStoragesTrie>(rng, buffered, plain, |rng| hash(rng, 3));
        compare_dup::<HashedStorages>(rng, buffered, plain, |rng| (hash(rng, 3), hash(rng, 6)));
        compare_dup::<PackedStoragesTrie>(rng, buffered, plain, |rng| {
            (hash(rng, 3), PackedStoredNibblesSubKey(nibbles(rng)))
        });
    }

    /// Applies the same random changes to `tx` that any other transaction gets with an equal `rng`.
    fn change(rng: &mut StdRng, tx: &impl DbTxMut) {
        let mut accounts = tx.cursor_write::<HashedAccounts>().unwrap();
        let mut storages = tx.cursor_dup_write::<HashedStorages>().unwrap();
        let mut account_nodes = tx.cursor_write::<PackedAccountsTrie>().unwrap();
        let mut storage_nodes = tx.cursor_dup_write::<PackedStoragesTrie>().unwrap();
        for _ in 0..rng.random_range(1..12) {
            let key = hash(rng, 7);
            let dup_key = hash(rng, 3);
            match rng.random_range(0..12) {
                0 | 1 => accounts.upsert(key, &account(rng)).unwrap(),
                2 => {
                    if accounts.seek_exact(key).unwrap().is_some() {
                        accounts.delete_current().unwrap();
                    }
                }
                3 => tx.put::<HashedAccounts>(key, account(rng)).unwrap(),
                4 => {
                    let inserted = accounts.insert(key, &account(rng));
                    // Consumes the random numbers either way.
                    let _ = inserted;
                }
                5 | 6 => {
                    let entry = storage_entry(rng);
                    if storages
                        .seek_by_key_subkey(dup_key, entry.key)
                        .unwrap()
                        .is_some_and(|found| found.key == entry.key)
                    {
                        storages.delete_current().unwrap();
                    }
                    if rng.random() {
                        storages.upsert(dup_key, &entry).unwrap();
                    }
                }
                7 => {
                    if storages.seek_exact(dup_key).unwrap().is_some() {
                        storages.delete_current_duplicates().unwrap();
                    }
                }
                8 => {
                    let key = PackedStoredNibbles(nibbles(rng));
                    if rng.random() {
                        account_nodes.upsert(key, &node(rng)).unwrap();
                    } else if account_nodes.seek_exact(key).unwrap().is_some() {
                        account_nodes.delete_current().unwrap();
                    }
                }
                9 | 10 => {
                    let entry = storage_node(rng);
                    if storage_nodes
                        .seek_by_key_subkey(dup_key, entry.nibbles.clone())
                        .unwrap()
                        .is_some_and(|found| found.nibbles == entry.nibbles)
                    {
                        storage_nodes.delete_current().unwrap();
                    }
                    if rng.random() {
                        storage_nodes.upsert(dup_key, &entry).unwrap();
                    }
                }
                _ => {
                    if rng.random_range(0..20) == 0 {
                        tx.clear::<PackedAccountsTrie>().unwrap();
                        account_nodes = tx.cursor_write::<PackedAccountsTrie>().unwrap();
                    } else {
                        tx.delete::<HashedStorages>(dup_key, None).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn matches_database_without_buffer() {
        std::thread::scope(|scope| {
            for seed in 0..12 {
                scope.spawn(move || compare_with_plain_database(seed));
            }
        });
    }

    fn compare_with_plain_database(seed: u64) {
        {
            let mut rng = StdRng::seed_from_u64(seed);
            let buffered_dir = tempfile::tempdir().unwrap();
            let plain_dir = tempfile::tempdir().unwrap();
            let mut commits = rng.random_range(1..9);
            let mut buffered = open(buffered_dir.path(), Some(commits));
            let plain = open(plain_dir.path(), None);
            for round in 0..45 {
                let change_seed = rng.random();
                // Transactions from before the change must not see it.
                let old = (buffered.tx().unwrap(), plain.tx().unwrap());
                let txs = (buffered.tx_mut().unwrap(), plain.tx_mut().unwrap());
                change(&mut StdRng::seed_from_u64(change_seed), &txs.0);
                change(&mut StdRng::seed_from_u64(change_seed), &txs.1);
                compare_all(&mut rng, &txs.0, &txs.1);
                if rng.random_range(0..6) == 0 {
                    txs.0.abort();
                    txs.1.abort();
                } else {
                    txs.0.commit().unwrap();
                    txs.1.commit().unwrap();
                }
                compare_all(&mut rng, &old.0, &old.1);
                drop(old);
                compare_all(&mut rng, &buffered.tx().unwrap(), &plain.tx().unwrap());

                if round % 9 == 8 {
                    drop(buffered);
                    let reader =
                        open_db_read_only(buffered_dir.path(), DatabaseArguments::test()).unwrap();
                    compare_all(&mut rng, &reader.tx().unwrap(), &plain.tx().unwrap());
                    drop(reader);
                    if rng.random_range(0..3) == 0 {
                        // Without the buffer, everything has to be in the tables.
                        let drained = open(buffered_dir.path(), None);
                        assert!(drained.state_buffer.is_none());
                        assert_eq!(version::get_db_version(buffered_dir.path()).unwrap(), version::DB_VERSION);
                        compare_all(&mut rng, &drained.tx().unwrap(), &plain.tx().unwrap());
                    }
                    commits = rng.random_range(1..9);
                    buffered = open(buffered_dir.path(), Some(commits));
                    assert_eq!(
                        version::get_db_version(buffered_dir.path()).unwrap(),
                        version::STATE_BUFFER_DB_VERSION
                    );
                    compare_all(&mut rng, &buffered.tx().unwrap(), &plain.tx().unwrap());
                }
            }
        }
    }

    #[test]
    fn journal_chunks_take_one_page() {
        let dir = tempfile::tempdir().unwrap();
        let args = DatabaseArguments::test()
            .with_geometry_page_size(Some(8192))
            .with_state_buffer_commits(Some(4));
        let db = init_db(dir.path(), args).unwrap();
        let tx = db.tx_mut().unwrap();
        for i in 0..5_000u64 {
            let account = Account { nonce: i, ..Default::default() };
            tx.put::<HashedAccounts>(B256::from(U256::from(i)), account).unwrap();
        }
        tx.commit().unwrap();

        let txn = db.begin_ro_txn().unwrap();
        let journal = txn.open_db(Some(STATE_BUFFER_JOURNAL)).unwrap().dbi();
        let stat = txn.db_stat(journal).unwrap();
        assert!(stat.entries() > 10);
        // The last chunk is short and may live in the leaf.
        assert!(stat.overflow_pages() + 1 >= stat.entries());
        assert!(stat.overflow_pages() <= stat.entries());
    }

    #[test]
    fn readers_stay_consistent_during_commits() {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path(), Some(4));
        let accounts: Vec<_> = (0..64u8).map(|i| B256::repeat_byte(i * 4)).collect();
        let write = |nonce| {
            let tx = db.tx_mut().unwrap();
            for account in &accounts {
                tx.put::<HashedAccounts>(*account, Account { nonce, ..Default::default() }).unwrap();
            }
            tx.commit().unwrap();
        };
        write(0);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                (1..400).for_each(write);
                done.store(true, std::sync::atomic::Ordering::Relaxed);
            });
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut last = 0;
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        let tx = db.tx().unwrap();
                        let nonces: Vec<_> = tx
                            .cursor_read::<HashedAccounts>()
                            .unwrap()
                            .walk(None)
                            .unwrap()
                            .map(|entry| entry.unwrap().1.nonce)
                            .collect();
                        assert_eq!(nonces, vec![nonces[0]; accounts.len()]);
                        assert!(nonces[0] >= last);
                        last = nonces[0];
                    }
                });
            }
        });
    }
}
