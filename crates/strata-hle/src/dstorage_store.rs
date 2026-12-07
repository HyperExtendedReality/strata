//! Bounded circular on-disk decoded BCPack store under `cache_dir/dstorage`.
//!
//! Stores decoded bytes of file-backed BCPack (and ZLIB+BCPack) DirectStorage
//! requests across runs so repeat launches read directly from disk with CRC-32
//! verification instead of re-inflating and re-decoding BCPack.
//!
//! Layout in `cache_dir/dstorage`:
//! - `data.bin`: 48-byte header (`MAGIC` + 32-byte BLAKE3 identity) followed by
//!   sequential records `(RECORD_MAGIC, path_len, key[48], path_bytes, decoded_bytes)`.
//!   Wraps circularly back to offset 48 once a record would exceed `cap` (default 8 GiB,
//!   overridable via `STRATA_DSTORAGE_CACHE_GB`; `0` disables the store).
//! - `index.bin`: 48-byte header followed by fixed 72-byte index records
//!   `(key[48], data_offset, path_len, decoded_len, decoded_crc32, record_crc32)`.
//!   Rewritten atomically (`index.tmp` -> `index.bin`) on each circular wrap.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

const MAGIC: &[u8; 16] = b"strata dstorage\0";
/// On-disk format version (bump whenever key/record layout or decode semantics change).
const FORMAT: u32 = 2;
/// Magic (16) + BLAKE3 identity (32).
const HEADER: u64 = 48;
const KEY_LEN: usize = 48;
/// Key (48) + data offset (8) + path_len (4) + decoded_len (4) + decoded_crc (4) + own_crc (4).
const INDEX_RECORD: usize = KEY_LEN + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"SDSR");
/// Magic (4) + path_len (4) + key (48).
const RECORD_HEAD: usize = 4 + 4 + KEY_LEN;
/// Maximum decoded bytes queued for the background writer.
const QUEUE_BYTES: u64 = 256 << 20;
/// Default circular data.bin capacity (8 GiB).
const DEFAULT_CAP_GB: u64 = 8;
/// Refuse to grow `data.bin` when free disk space is below 20 GiB.
const MIN_FREE: u64 = 20 << 30;
const ROOM_EVERY: Duration = Duration::from_secs(5);

const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

static STATE: AtomicU8 = AtomicU8::new(OFF);
static WRITING: AtomicBool = AtomicBool::new(true);
static PENDING: AtomicU64 = AtomicU64::new(0);

static HITS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BAD: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static STORED_BYTES: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static TURNS: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Snapshot of store telemetry counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct StoreStats {
    pub hits: u64,
    pub hit_bytes: u64,
    pub misses: u64,
    pub bad: u64,
    pub stored: u64,
    pub stored_bytes: u64,
    pub evicted: u64,
    pub turns: u64,
    pub dropped: u64,
}

pub fn stats() -> StoreStats {
    StoreStats {
        hits: HITS.load(Relaxed),
        hit_bytes: HIT_BYTES.load(Relaxed),
        misses: MISSES.load(Relaxed),
        bad: BAD.load(Relaxed),
        stored: STORED.load(Relaxed),
        stored_bytes: STORED_BYTES.load(Relaxed),
        evicted: EVICTED.load(Relaxed),
        turns: TURNS.load(Relaxed),
        dropped: DROPPED.load(Relaxed),
    }
}

/// Identifying metadata for an opened DirectStorage file.
#[derive(Clone, Debug)]
pub struct FileId {
    path: Box<str>,
    path_hash: u64,
    size: u64,
    mtime: u64,
}

impl FileId {
    pub fn of(path: &Path, file: &File) -> Option<Self> {
        let meta = file.metadata().ok()?;
        let normalized: Box<str> = path.to_string_lossy().to_ascii_lowercase().into();
        let size = meta.len();
        let mtime = file_mtime(&meta);
        Some(Self {
            path_hash: fnv1a(normalized.as_bytes()),
            path: normalized,
            size,
            mtime,
        })
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

fn file_mtime(meta: &std::fs::Metadata) -> u64 {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.last_write_time()
    }
    #[cfg(not(windows))]
    {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// 48-byte deterministic lookup key for a decoded BCPack request.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StoreKey(pub [u8; KEY_LEN]);

impl StoreKey {
    pub fn of(
        file: &FileId,
        offset: u64,
        source_size: u32,
        intermediate_size: u32,
        uncompressed_size: u32,
        format: u8,
    ) -> Self {
        let mut key = [0u8; KEY_LEN];
        let words = [file.path_hash, file.size, file.mtime, offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small = [
            source_size,
            intermediate_size,
            uncompressed_size,
            u32::from(format),
        ];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Self(key)
    }

    fn hash(&self) -> u64 {
        fnv1a(&self.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Loc {
    key: StoreKey,
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }

    fn index_record(&self) -> [u8; INDEX_RECORD] {
        let mut record = [0u8; INDEX_RECORD];
        record[..KEY_LEN].copy_from_slice(&self.key.0);
        record[KEY_LEN..KEY_LEN + 8].copy_from_slice(&self.offset.to_le_bytes());
        record[KEY_LEN + 8..KEY_LEN + 12].copy_from_slice(&self.path_len.to_le_bytes());
        record[KEY_LEN + 12..KEY_LEN + 16].copy_from_slice(&self.len.to_le_bytes());
        record[KEY_LEN + 16..KEY_LEN + 20].copy_from_slice(&self.crc.to_le_bytes());
        let own = zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]);
        record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());
        record
    }
}

struct Kept {
    bytes: Vec<u8>,
    tracked: bool,
}

impl Drop for Kept {
    fn drop(&mut self) {
        if self.tracked {
            PENDING.fetch_sub(self.bytes.len() as u64, Relaxed);
        }
    }
}

struct Entry {
    key: StoreKey,
    path: Box<str>,
    bytes: Kept,
}

struct Store {
    data_path: PathBuf,
    cap: u64,
    index: RwLock<HashMap<u64, Loc>>,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

struct Files {
    dir: PathBuf,
    data: File,
    index: Option<File>,
    head: u64,
    data_len: u64,
    index_end: u64,
    by_off: BTreeMap<u64, u64>,
    room: Option<(Instant, bool)>,
    check_free_space: bool,
}

impl Files {
    fn room(&mut self) -> bool {
        if !self.check_free_space {
            return true;
        }
        match self.room {
            Some((at, ok)) if at.elapsed() < ROOM_EVERY => ok,
            _ => {
                let ok = free_bytes(&self.dir).is_none_or(|free| free >= MIN_FREE);
                self.room = Some((Instant::now(), ok));
                ok
            }
        }
    }
}

static STORE: OnceLock<Store> = OnceLock::new();

fn identity() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(MAGIC);
    hasher.update(&FORMAT.to_le_bytes());
    hasher.update(&(strata_formats::bcpack::TABLES_SIZE as u64).to_le_bytes());
    hasher.update(b"strata-formats::bcpack::v1");
    *hasher.finalize().as_bytes()
}

fn header() -> [u8; HEADER as usize] {
    let mut hdr = [0u8; HEADER as usize];
    hdr[..16].copy_from_slice(MAGIC);
    hdr[16..].copy_from_slice(&identity());
    hdr
}

fn evict(map: &mut HashMap<u64, Loc>, by_off: &mut BTreeMap<u64, u64>, at: u64, end: u64) {
    let before = by_off.range(..at).next_back().map(|(&o, &h)| (o, h));
    let inside: Vec<(u64, u64)> = by_off.range(at..end).map(|(&o, &h)| (o, h)).collect();
    for (offset, hash) in before.into_iter().chain(inside) {
        match map
            .get(&hash)
            .filter(|l| l.offset == offset)
            .map(|l| offset + l.record_len())
        {
            Some(reach) if reach > at => {
                map.remove(&hash);
                by_off.remove(&offset);
                EVICTED.fetch_add(1, Relaxed);
            }
            Some(_) => {}
            None => {
                by_off.remove(&offset);
            }
        }
    }
}

pub(crate) fn read_all_at(file: &File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        let n = read_at_once(file, out, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        out = &mut out[n..];
        at += n as u64;
    }
    Ok(())
}

fn write_all_at(file: &File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = write_at_once(file, bytes, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        at += n as u64;
    }
    Ok(())
}

#[cfg(windows)]
fn read_at_once(file: &File, out: &mut [u8], at: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(out, at)
}

#[cfg(unix)]
fn read_at_once(file: &File, out: &mut [u8], at: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(out, at)
}

#[cfg(windows)]
fn write_at_once(file: &File, bytes: &[u8], at: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_write(bytes, at)
}

#[cfg(unix)]
fn write_at_once(file: &File, bytes: &[u8], at: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.write_at(bytes, at)
}

#[cfg(windows)]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            free_avail: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0u64;
    // SAFETY: NUL-terminated UTF-16 path and valid out pointer.
    (unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } != 0)
        .then_some(free)
}

#[cfg(not(windows))]
fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

fn open_rw(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        opts.share_mode(FILE_SHARE_READ);
    }
    opts.open(path)
}

fn open_ro(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
    }
    opts.open(path)
}

fn load_store(store: &Store, dir: &Path, check_free_space: bool) -> std::io::Result<Files> {
    std::fs::create_dir_all(dir)?;
    let (data, index) = (
        open_rw(&dir.join("data.bin"))?,
        open_rw(&dir.join("index.bin"))?,
    );
    let hdr = header();
    let matches_hdr = |file: &File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == hdr
    };
    let mut files = Files {
        dir: dir.to_path_buf(),
        data,
        index: None,
        head: HEADER,
        data_len: HEADER,
        index_end: HEADER,
        by_off: BTreeMap::new(),
        room: None,
        check_free_space,
    };
    if !(matches_hdr(&files.data) && matches_hdr(&index)) {
        files.data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&files.data, &hdr, 0)?;
        write_all_at(&index, &hdr, 0)?;
        files.index = Some(index);
        return Ok(files);
    }
    let data_len = files.data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len.saturating_sub(HEADER)) as usize / INDEX_RECORD;
    let mut records = vec![0u8; whole * INDEX_RECORD];
    if !records.is_empty() {
        read_all_at(&index, &mut records, HEADER)?;
    }
    let mut map = HashMap::with_capacity(whole);
    for record in records.chunks_exact(INDEX_RECORD) {
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or([0; 4]));
        let own = word(INDEX_RECORD - 4);
        let loc = Loc {
            key: StoreKey(record[..KEY_LEN].try_into().unwrap_or([0; KEY_LEN])),
            offset: u64::from_le_bytes(record[KEY_LEN..KEY_LEN + 8].try_into().unwrap_or([0; 8])),
            path_len: word(KEY_LEN + 8),
            len: word(KEY_LEN + 12),
            crc: word(KEY_LEN + 16),
        };
        let end = loc.offset.saturating_add(loc.record_len());
        if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
            || loc.offset < HEADER
            || end > data_len.min(store.cap)
        {
            continue;
        }
        let hash = loc.key.hash();
        evict(&mut map, &mut files.by_off, loc.offset, end);
        map.insert(hash, loc);
        files.by_off.insert(loc.offset, hash);
        files.head = end;
    }
    files.index_end = HEADER + (whole * INDEX_RECORD) as u64;
    if index_len > files.index_end {
        index.set_len(files.index_end)?;
    }
    files.data_len = map
        .values()
        .map(|l| l.offset + l.record_len())
        .max()
        .unwrap_or(HEADER);
    if data_len > files.data_len {
        files.data.set_len(files.data_len)?;
    }
    files.index = Some(index);
    *store.index.write().unwrap_or_else(|e| e.into_inner()) = map;
    Ok(files)
}

fn rewrite_index(store: &Store, files: &mut Files) -> std::io::Result<()> {
    let mut bytes = header().to_vec();
    {
        // Write surviving records in ring write order (oldest lap `[head..)`
        // followed by current lap `[..head)`) so `load_store` replays them in
        // chronological order and recovers the exact `files.head`.
        let index = store.index.read().unwrap_or_else(|e| e.into_inner());
        let ordered = files
            .by_off
            .range(files.head..)
            .chain(files.by_off.range(..files.head));
        for (&off, &hash) in ordered {
            if let Some(loc) = index.get(&hash)
                && loc.offset == off
            {
                bytes.extend_from_slice(&loc.index_record());
            }
        }
    }
    let tmp = files.dir.join("index.tmp");
    let written = File::create(&tmp).and_then(|mut f| {
        f.write_all(&bytes)?;
        f.sync_all()
    });
    // Close our handle before renaming on Windows.
    drop(files.index.take());
    let renamed = written.and_then(|()| std::fs::rename(&tmp, files.dir.join("index.bin")));
    let index = open_rw(&files.dir.join("index.bin"))?;
    if renamed.is_ok() {
        files.index_end = bytes.len() as u64;
    }
    files.index = Some(index);
    renamed
}

fn write_one(store: &Store, files: &mut Files, entry: &Entry) -> std::io::Result<()> {
    let hash = entry.key.hash();
    if store
        .index
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&hash)
    {
        return Ok(());
    }
    let bytes = &entry.bytes.bytes;
    let mut loc = Loc {
        key: entry.key,
        offset: 0,
        path_len: entry.path.len() as u32,
        len: bytes.len() as u32,
        crc: zlib_rs::crc32::crc32(0, bytes),
    };
    let len = loc.record_len();
    if HEADER + len > store.cap {
        return Ok(());
    }
    let turn = files.head + len > store.cap;
    loc.offset = if turn { HEADER } else { files.head };
    let end = loc.offset + len;
    if end > files.data_len && !files.room() {
        return Ok(());
    }
    {
        let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
        evict(&mut index, &mut files.by_off, loc.offset, end);
    }
    if turn {
        TURNS.fetch_add(1, Relaxed);
        let _ = rewrite_index(store, files);
    }
    let Some(index_file) = &files.index else {
        return Err(std::io::ErrorKind::NotFound.into());
    };
    let mut head = Vec::with_capacity(RECORD_HEAD + entry.path.len());
    head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
    head.extend_from_slice(&loc.path_len.to_le_bytes());
    head.extend_from_slice(&entry.key.0);
    head.extend_from_slice(entry.path.as_bytes());
    write_all_at(&files.data, &head, loc.offset)?;
    write_all_at(&files.data, bytes, loc.offset + head.len() as u64)?;
    write_all_at(index_file, &loc.index_record(), files.index_end)?;
    files.head = end;
    files.data_len = files.data_len.max(end);
    files.index_end += INDEX_RECORD as u64;
    files.by_off.insert(loc.offset, hash);
    store
        .index
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(hash, loc);
    STORED.fetch_add(1, Relaxed);
    STORED_BYTES.fetch_add(u64::from(loc.len), Relaxed);
    Ok(())
}

fn writer_loop(store: &Store, mut files: Files) {
    loop {
        let entry = {
            let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match queue.pop_front() {
                    Some(entry) => break entry,
                    None => queue = store.wake.wait(queue).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        if let Err(err) = write_one(store, &mut files, &entry) {
            WRITING.store(false, Relaxed);
            crate::crash::log_line(&format!(
                "dstorage_store: write failed ({err}); disabling further writes this run"
            ));
            store
                .queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
    }
}

fn read_verified(
    data_path: &Path,
    file_id: &FileId,
    key: &StoreKey,
    loc: Loc,
) -> Option<Result<Vec<u8>, ()>> {
    thread_local! {
        static READER: std::cell::RefCell<Option<(PathBuf, File)>> = const { std::cell::RefCell::new(None) };
    }
    READER.with_borrow_mut(|reader| {
        if reader.as_ref().is_none_or(|(p, _)| p != data_path) {
            *reader = open_ro(data_path)
                .ok()
                .map(|f| (data_path.to_path_buf(), f));
        }
        let (_, file) = reader.as_ref()?;
        let mut record = vec![0u8; loc.record_len() as usize];
        if read_all_at(file, &mut record, loc.offset).is_err() {
            return Some(Err(()));
        }
        let start = RECORD_HEAD + loc.path_len as usize;
        let head = &record[..start];
        let head_ok = head.len() == RECORD_HEAD + loc.path_len as usize
            && head[..4] == RECORD_MAGIC.to_le_bytes()
            && head[4..8] == loc.path_len.to_le_bytes()
            && head[8..RECORD_HEAD] == key.0
            && head[RECORD_HEAD..] == *file_id.path.as_bytes();
        if !head_ok {
            return Some(Err(()));
        }
        let body = &record[start..];
        if zlib_rs::crc32::crc32(0, body) != loc.crc {
            return Some(Err(()));
        }
        Some(Ok(body.to_vec()))
    })
}

/// Opens the global decoded BCPack disk store in `dir` (typically `cache_dir/dstorage`).
///
/// Controlled by `STRATA_DSTORAGE_CACHE_GB` (default 8 GiB; `0` disables the store).
/// Loading runs on a low-priority background thread; until it finishes, lookups miss cleanly.
pub fn open(dir: PathBuf) {
    let cap_gb = crate::envx::var("STRATA_DSTORAGE_CACHE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB);
    if cap_gb == 0 {
        return;
    }
    let cap = cap_gb.saturating_mul(1 << 30);
    let store = Store {
        data_path: dir.join("data.bin"),
        cap,
        index: RwLock::new(HashMap::new()),
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    };
    if STORE.set(store).is_err() {
        return;
    }
    STATE.store(LOADING, Relaxed);
    let started = std::thread::Builder::new()
        .name("strata-dstorage-store".into())
        .spawn(move || {
            crate::cores::apply_helper_priority_for_current_thread();
            let Some(store) = STORE.get() else {
                return;
            };
            match load_store(store, &dir, true) {
                Ok(files) => {
                    STATE.store(READY, Relaxed);
                    writer_loop(store, files);
                }
                Err(err) => {
                    STATE.store(FAILED, Relaxed);
                    crate::crash::log_line(&format!(
                        "dstorage_store: failed to open {}: {err}",
                        dir.display()
                    ));
                }
            }
        });
    if started.is_err() {
        STATE.store(FAILED, Relaxed);
    }
}

/// Looks up and reads a CRC-32-verified decoded BCPack payload from the global store.
pub fn lookup_and_read(file_id: &FileId, key: &StoreKey) -> Option<Vec<u8>> {
    if STATE.load(Relaxed) != READY {
        return None;
    }
    let store = STORE.get()?;
    let hash = key.hash();
    let loc = match store
        .index
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&hash)
        .copied()
    {
        Some(loc) if loc.key == *key => loc,
        _ => {
            MISSES.fetch_add(1, Relaxed);
            return None;
        }
    };
    match read_verified(&store.data_path, file_id, key, loc) {
        Some(Ok(bytes)) => {
            HITS.fetch_add(1, Relaxed);
            HIT_BYTES.fetch_add(bytes.len() as u64, Relaxed);
            Some(bytes)
        }
        Some(Err(())) => {
            BAD.fetch_add(1, Relaxed);
            let mut idx = store.index.write().unwrap_or_else(|e| e.into_inner());
            if idx.get(&hash) == Some(&loc) {
                idx.remove(&hash);
            }
            None
        }
        None => None,
    }
}

/// Queues a decoded BCPack payload for asynchronous persistence to the global store.
pub fn enqueue_store(file_id: &FileId, key: StoreKey, bytes: Vec<u8>) {
    if !WRITING.load(Relaxed) || !matches!(STATE.load(Relaxed), LOADING | READY) {
        return;
    }
    let Some(store) = STORE.get() else {
        return;
    };
    let n = bytes.len() as u64;
    if PENDING.fetch_add(n, Relaxed) + n > QUEUE_BYTES {
        PENDING.fetch_sub(n, Relaxed);
        DROPPED.fetch_add(1, Relaxed);
        return;
    }
    let entry = Entry {
        key,
        path: file_id.path.clone(),
        bytes: Kept {
            bytes,
            tracked: true,
        },
    };
    store
        .queue
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(entry);
    store.wake.notify_one();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("strata_ds_store_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fake_file_id(name: &str) -> FileId {
        let path: Box<str> = name.to_ascii_lowercase().into();
        FileId {
            path_hash: fnv1a(path.as_bytes()),
            path,
            size: 12345,
            mtime: 67890,
        }
    }

    #[test]
    fn roundtrip_crc_verification_and_reload() {
        let dir = temp_dir("roundtrip");
        let store = Store {
            data_path: dir.join("data.bin"),
            cap: 1 << 20,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let mut files = load_store(&store, &dir, false).unwrap();
        let fid = fake_file_id("G:\\textures\\sky.pak");
        let key = StoreKey::of(&fid, 4096, 100, 0, 16, 0x81);
        let payload = b"DECODED_BCPACK!!".to_vec();

        write_one(
            &store,
            &mut files,
            &Entry {
                key,
                path: fid.path.clone(),
                bytes: Kept {
                    bytes: payload.clone(),
                    tracked: false,
                },
            },
        )
        .unwrap();

        let loc = *store.index.read().unwrap().get(&key.hash()).unwrap();
        assert_eq!(
            read_verified(&store.data_path, &fid, &key, loc),
            Some(Ok(payload.clone()))
        );

        // Reload into a fresh Store instance from disk.
        drop(files);
        let store2 = Store {
            data_path: dir.join("data.bin"),
            cap: 1 << 20,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let _files2 = load_store(&store2, &dir, false).unwrap();
        let loc2 = *store2.index.read().unwrap().get(&key.hash()).unwrap();
        assert_eq!(
            read_verified(&store2.data_path, &fid, &key, loc2),
            Some(Ok(payload))
        );

        // Corrupt a payload byte on disk and confirm CRC-32 rejects it.
        drop(_files2);
        let data_file = open_rw(&store2.data_path).unwrap();
        let body_off = loc2.offset + (RECORD_HEAD + loc2.path_len as usize) as u64;
        write_all_at(&data_file, &[0xFF], body_off).unwrap();
        assert_eq!(
            read_verified(&store2.data_path, &fid, &key, loc2),
            Some(Err(()))
        );

        drop(data_file);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn circular_wrap_evicts_overwritten_entries_and_rewrites_index() {
        let dir = temp_dir("wrap");
        let fid = fake_file_id("G:\\a.pak");
        let entry_size = (RECORD_HEAD + fid.path.len() + 64) as u64;
        // Room for 2 entries plus header, forcing a circular wrap on the 3rd entry.
        let cap = HEADER + entry_size * 2 + 16;
        let store = Store {
            data_path: dir.join("data.bin"),
            cap,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let mut files = load_store(&store, &dir, false).unwrap();

        let keys: Vec<_> = (0..3u64)
            .map(|i| StoreKey::of(&fid, i * 64, 32, 0, 64, 0x87))
            .collect();
        for (i, &key) in keys.iter().enumerate() {
            write_one(
                &store,
                &mut files,
                &Entry {
                    key,
                    path: fid.path.clone(),
                    bytes: Kept {
                        bytes: vec![(i + 1) as u8; 64],
                        tracked: false,
                    },
                },
            )
            .unwrap();
        }

        // Key 0 was overwritten by the wrap; keys 1 and 2 remain valid.
        let idx = store.index.read().unwrap();
        assert!(!idx.contains_key(&keys[0].hash()));
        assert!(idx.contains_key(&keys[1].hash()));
        assert!(idx.contains_key(&keys[2].hash()));
        let loc2 = idx[&keys[2].hash()];
        assert_eq!(loc2.offset, HEADER);
        drop(idx);

        // Reload and verify replay preserves keys 1 and 2 only.
        drop(files);
        let store2 = Store {
            data_path: dir.join("data.bin"),
            cap,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let _files2 = load_store(&store2, &dir, false).unwrap();
        let idx2 = store2.index.read().unwrap();
        assert!(!idx2.contains_key(&keys[0].hash()));
        assert!(idx2.contains_key(&keys[1].hash()));
        assert!(idx2.contains_key(&keys[2].hash()));
        drop(idx2);
        drop(_files2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewrite_index_preserves_ring_write_order_and_recovers_exact_head_after_wrap() {
        let dir = temp_dir("wrap_head");
        let fid = fake_file_id("G:\\ring.pak");
        let entry_size = (RECORD_HEAD + fid.path.len() + 64) as u64;
        // Room for 5 entries plus header so we have multiple surviving entries on both
        // sides of `files.head` after a wrap.
        let cap = HEADER + entry_size * 5 + 8;
        let store = Store {
            data_path: dir.join("data.bin"),
            cap,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let mut files = load_store(&store, &dir, false).unwrap();

        // Write 7 entries: entries 0..5 fill the ring, entries 5 and 6 wrap to slots 0 and 1.
        // Surviving entries: 2, 3, 4 (old lap, >= head) and 5, 6 (new lap, < head).
        let keys: Vec<_> = (0..7u64)
            .map(|i| StoreKey::of(&fid, i * 64, 32, 0, 64, 0x87))
            .collect();
        for (i, &key) in keys.iter().enumerate() {
            write_one(
                &store,
                &mut files,
                &Entry {
                    key,
                    path: fid.path.clone(),
                    bytes: Kept {
                        bytes: vec![(i + 1) as u8; 64],
                        tracked: false,
                    },
                },
            )
            .unwrap();
        }
        let expected_head = HEADER + entry_size * 2;
        assert_eq!(files.head, expected_head);

        // Force an index rewrite with no subsequent write (the exact case where
        // randomized HashMap order would corrupt `files.head` on reload).
        rewrite_index(&store, &mut files).unwrap();
        drop(files);

        let store2 = Store {
            data_path: dir.join("data.bin"),
            cap,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let mut files2 = load_store(&store2, &dir, false).unwrap();
        assert_eq!(
            files2.head, expected_head,
            "load_store must recover exact ring head after wrap + rewrite_index"
        );

        // Next write must land at `expected_head` (evicting entry 2, preserving 3, 4, 5, 6).
        let key7 = StoreKey::of(&fid, 7 * 64, 32, 0, 64, 0x87);
        write_one(
            &store2,
            &mut files2,
            &Entry {
                key: key7,
                path: fid.path.clone(),
                bytes: Kept {
                    bytes: vec![8u8; 64],
                    tracked: false,
                },
            },
        )
        .unwrap();
        let idx2 = store2.index.read().unwrap();
        assert_eq!(idx2[&key7.hash()].offset, expected_head);
        assert!(!idx2.contains_key(&keys[2].hash()));
        for &k in &keys[3..7] {
            assert!(idx2.contains_key(&k.hash()));
        }
        drop(idx2);
        drop(files2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
