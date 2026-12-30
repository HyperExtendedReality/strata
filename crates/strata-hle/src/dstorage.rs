//! DirectStorage HLE: `IDStorageFactory`, `IDStorageFile`,
//! `IDStorageQueue1`, `IDStorageStatusArray` with the slot orders and
//! request layout of the public `dstorage.h` (v1.x). The Xbox flavour of the
//! API is not public; titles calling it by these slots get this behaviour.
//!
//! Requests run asynchronously: `Submit` hands the batch to the queue's
//! worker thread, which reads through the VFS, decompresses, writes the
//! destination (memory, a buffer, a texture region or whole subresources of
//! a Strata D3D12 resource), then completes statuses, fences and events in
//! order.
//!
//! Decompression: zlib (`0x80`, Strata's custom format, bounded to the
//! request's uncompressed size), BCPack (`0x81 + BCn`), and GDeflate (`1`)
//! through Microsoft's DirectStorage redistributable codec (`dstorage.dll`
//! beside Strata, loaded from the application directory only). Without that
//! codec, GDeflate containers are validated and then fail with `E_NOTIMPL` in
//! their status: no portable decoder has been checked against a trusted
//! reference, so none is used. A compressed request must decode to exactly its
//! `UncompressedSize`, and its destination must hold all of it; anything else
//! fails its status instead of landing truncated or partial bytes.
//!
//! ABI variants: `dstorage.dll` uses the public PC layout above, while
//! `xcrdapi.dll` is handled by [`xs`] (`IDStorageFactoryX*`, `IDStorageQueueX*`,
//! `IDStorageFileX`, `IDStorageStatusArrayX`). `QueryInterface` accepts only
//! `IUnknown` and the interface family an object was created for, and every
//! vtable ends in guard slots: a call past the slots implemented here logs the
//! interface and slot and returns `E_NOTIMPL` instead of jumping through a
//! missing entry.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock, Weak};
use std::time::Instant;

use strata_formats::bcpack::{BcPackTables, decode as bcpack_decode};

use crate::d3d12_abi::{FenceInner, ResourceInner};
use crate::dstorage_late as late;
use crate::dstorage_store::{self, FileId, StoreKey};
use crate::vfs::{Intent, Vfs};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const E_HANDLE: i32 = 0x8007_0006u32 as i32;
const E_PENDING: i32 = 0x8000_000Au32 as i32;
const E_ABORT: i32 = 0x8000_4004u32 as i32;
const ERROR_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;
const E_ACCESSDENIED: i32 = 0x8007_0005u32 as i32;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;

/// `DSTORAGE_COMPRESSION_FORMAT`s Strata decodes.
pub const COMPRESSION_NONE: u8 = 0;
pub const COMPRESSION_GDEFLATE: u8 = 1;
/// Custom formats (`DSTORAGE_CUSTOM_COMPRESSION_0` and up): zlib, and BCPack
/// for BC1..BC7 (`0x81..=0x87`).
pub const COMPRESSION_ZLIB: u8 = 0x80;
pub const COMPRESSION_BCPACK: u8 = 0x81;
/// Strata-internal chained formats (`0x91..=0x97`): zlib to the request's
/// intermediate size, then BCPack BC1..BC7. The console API asks for both in
/// one request (`ZlibDecompress` plus a `BcpackMode`).
pub const COMPRESSION_ZLIB_BCPACK: u8 = 0x91;

/// Fine-grained DirectStorage tuning switches:
/// - `STRATA_DSTORAGE_HALF`: halve worker concurrency for low-core / HDD systems
/// - `STRATA_DSTORAGE_RETRIES`: retry count on transient I/O errors (default 2)
/// - `STRATA_DSTORAGE_STAGING_MB`: staging buffer budget in MiB (default 64)
/// - `STRATA_DSTORAGE_FILE_READS`: optional cap on concurrent archive file reads
/// - `STRATA_DSTORAGE_DRAW_THROTTLE`: throttle background decode workers during active draw submission (default on)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectStorageTuning {
    pub half_concurrency: bool,
    pub retries: u32,
    pub staging_mb: u32,
    pub max_concurrent_file_reads: Option<usize>,
    pub draw_throttle: bool,
}

impl Default for DirectStorageTuning {
    fn default() -> Self {
        Self {
            half_concurrency: false,
            retries: 2,
            staging_mb: 64,
            max_concurrent_file_reads: None,
            draw_throttle: true,
        }
    }
}

impl DirectStorageTuning {
    pub fn from_env() -> Self {
        let half_concurrency = crate::envx::var("STRATA_DSTORAGE_HALF")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        let retries = crate::envx::var("STRATA_DSTORAGE_RETRIES")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(2)
            .min(16);
        let staging_mb = crate::envx::var("STRATA_DSTORAGE_STAGING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(64)
            .clamp(8, 1024);
        let max_concurrent_file_reads = crate::envx::var("STRATA_DSTORAGE_FILE_READS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        let draw_throttle = !crate::envx::var("STRATA_DSTORAGE_DRAW_THROTTLE")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(false);
        Self {
            half_concurrency,
            retries,
            staging_mb,
            max_concurrent_file_reads,
            draw_throttle,
        }
    }

    /// Process-cached tuning snapshot (avoids repeated OS environment lookups on hot paths).
    pub fn cached() -> Self {
        static TUNING: OnceLock<DirectStorageTuning> = OnceLock::new();
        *TUNING.get_or_init(Self::from_env)
    }

    pub fn effective_workers(&self, base_workers: usize) -> usize {
        if self.half_concurrency {
            (base_workers / 2).max(1)
        } else {
            base_workers.max(1)
        }
    }
}

/// A COM vtable slot.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Slot(pub *const ());
// SAFETY: immutable static function pointers.
unsafe impl Sync for Slot {}

#[repr(C)]
pub struct Com<T> {
    pub vtable: *const Slot,
    pub refs: AtomicU32,
    /// The interface id the creating call asked for (all zero when unknown);
    /// `QueryInterface` serves only this id and `IUnknown`.
    pub iid: [u8; 16],
    pub inner: T,
}

unsafe fn com<'a, T>(p: *mut c_void) -> &'a Com<T> {
    unsafe { &*(p as *const Com<T>) }
}

/// `IID_IUnknown` `{00000000-0000-0000-C000-000000000046}` in memory order.
const IID_IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xC0, 0, 0, 0, 0, 0, 0, 0x46];

/// Reads a caller's `REFIID` (all zero for null).
unsafe fn read_iid(riid: *const c_void) -> [u8; 16] {
    if riid.is_null() {
        [0; 16]
    } else {
        unsafe { *(riid as *const [u8; 16]) }
    }
}

fn boxed<T>(vtable: &'static [Slot], inner: T) -> *mut c_void {
    boxed_as(vtable, [0; 16], inner)
}

fn boxed_as<T>(vtable: &'static [Slot], iid: [u8; 16], inner: T) -> *mut c_void {
    Box::into_raw(Box::new(Com {
        vtable: vtable.as_ptr(),
        refs: AtomicU32::new(1),
        iid,
        inner,
    })) as *mut c_void
}

/// Whether `QueryInterface` on an object created for `own` serves `asked`.
fn serves_iid(own: &[u8; 16], asked: &[u8; 16]) -> bool {
    *asked == IID_IUNKNOWN || (*own != [0; 16] && own == asked)
}

fn format_iid(iid: &[u8; 16]) -> String {
    let d1 = u32::from_le_bytes([iid[0], iid[1], iid[2], iid[3]]);
    let d2 = u16::from_le_bytes([iid[4], iid[5]]);
    let d3 = u16::from_le_bytes([iid[6], iid[7]]);
    let tail: String = iid[8..].iter().map(|b| format!("{b:02X}")).collect();
    format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{}-{}}}",
        &tail[..4],
        &tail[4..]
    )
}

unsafe extern "win64" fn qi(this: *mut c_void, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        let obj = &*(this as *const Com<()>);
        let asked = read_iid(riid);
        if !serves_iid(&obj.iid, &asked) {
            *out = std::ptr::null_mut();
            crate::crash::log_line(&format!(
                "DirectStorage: QueryInterface for unsupported interface {} refused",
                format_iid(&asked)
            ));
            return E_NOINTERFACE;
        }
        obj.refs.fetch_add(1, Ordering::Relaxed);
        *out = this;
    }
    S_OK
}

/// A vtable slot past the ones implemented for the public PC layout: an
/// unknown ABI variant (e.g. a console-only method) lands here.
unsafe extern "win64" fn unknown_slot<const IFACE: u8, const SLOT: usize>(
    _this: *mut c_void,
) -> i32 {
    let iface = match IFACE {
        0 => "IDStorageFactory",
        1 => "IDStorageFile",
        2 => "IDStorageStatusArray",
        _ => "IDStorageQueue",
    };
    crate::crash::log_line(&format!(
        "DirectStorage: {iface} vtable slot {SLOT} is not part of the implemented PC ABI; returning E_NOTIMPL"
    ));
    E_NOTIMPL
}

/// Builds `N` vtable entries: `impl_slots` followed by guard slots.
macro_rules! guarded_vtable {
    ($iface:literal, [$($slot:expr),* $(,)?], guards: [$($g:literal),*]) => {
        [$($slot,)* $(Slot(unknown_slot::<$iface, $g> as *const ()),)*]
    };
}

unsafe extern "win64" fn add_ref(this: *mut c_void) -> u32 {
    unsafe { &*(this as *const Com<()>) }
        .refs
        .fetch_add(1, Ordering::Relaxed)
        + 1
}

unsafe extern "win64" fn release<T>(this: *mut c_void) -> u32 {
    let prev = unsafe { &*(this as *const Com<()>) }
        .refs
        .fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut Com<T>)) };
        0
    } else {
        prev - 1
    }
}

// ============================================================================
// Decompression
// ============================================================================

type CreateCodecFn = unsafe extern "win64" fn(u32, u32, *const [u8; 16], *mut *mut c_void) -> i32;
type DecompressFn =
    unsafe extern "win64" fn(*mut c_void, *const u8, usize, *mut u8, usize, *mut usize) -> i32;

/// `IID_IDStorageCompressionCodec` (dstorage.h).
const IID_COMPRESSION_CODEC: [u8; 16] = [
    0x21, 0x51, 0xef, 0x84, 0x43, 0x9b, 0x03, 0x4d, 0xb5, 0xc1, 0xcc, 0x34, 0x60, 0x6b, 0x26, 0x2d,
];

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryExA(name: *const i8, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(m: *mut c_void, name: *const i8) -> *const c_void;
    fn SetEvent(h: *mut c_void) -> i32;
}

#[cfg(not(windows))]
unsafe fn SetEvent(_h: *mut c_void) -> i32 {
    1
}

/// The redistributable GDeflate codec (`IDStorageCompressionCodec`), if
/// `dstorage.dll` sits in Strata's own directory.
fn gdeflate_codec() -> Option<usize> {
    static CODEC: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CODEC.get_or_init(|| {
        #[cfg(windows)]
        unsafe {
            const LOAD_LIBRARY_SEARCH_APPLICATION_DIR: u32 = 0x200;
            let m = LoadLibraryExA(
                c"dstorage.dll".as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_APPLICATION_DIR,
            );
            if m.is_null() {
                return None;
            }
            let f = GetProcAddress(m, c"DStorageCreateCompressionCodec".as_ptr());
            if f.is_null() {
                return None;
            }
            let create: CreateCodecFn = std::mem::transmute(f);
            let mut codec = std::ptr::null_mut();
            // GDeflate, default thread count.
            (create(1, 0, &IID_COMPRESSION_CODEC, &mut codec) == 0 && !codec.is_null())
                .then_some(codec as usize)
        }
        #[cfg(not(windows))]
        None
    })
}

/// GDeflate without the redistributable codec: validates the public tile
/// stream header (`[id 0x04, magic 0xFB, num_tiles_le16, flags_le32]` with
/// the last-tile size in `flags`, then one 32-bit offset per tile)
/// against the request's output size, then reports `E_NOTIMPL`.
///
/// GDeflate tiles are 32-stream bit-interleaved deflate; no portable decoder
/// has been validated against a trusted reference, so none is attempted and
/// no heuristic (stored-length, zlib framing) is applied to tile bytes.
/// Malformed or size-mismatched containers are `E_INVALIDARG`.
fn gdeflate_pure_rust(src: &[u8], out_len: usize) -> Result<Vec<u8>, i32> {
    if src.len() < 8 || src[0] != 0x04 || src[1] != 0xFB {
        return Err(E_INVALIDARG);
    }
    let num_tiles = u16::from_le_bytes([src[2], src[3]]) as usize;
    let flags = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
    const TILE_SIZE: usize = 65_536;
    let last_tile_size = ((flags >> 2) & 0x3_FFFF) as usize;
    if last_tile_size > TILE_SIZE {
        return Err(E_INVALIDARG);
    }
    if num_tiles == 0 {
        return if out_len == 0 {
            Ok(Vec::new())
        } else {
            Err(E_INVALIDARG)
        };
    }
    let total = (num_tiles - 1)
        .checked_mul(TILE_SIZE)
        .and_then(|n| {
            n.checked_add(if last_tile_size != 0 {
                last_tile_size
            } else {
                TILE_SIZE
            })
        })
        .ok_or(E_INVALIDARG)?;
    if total != out_len {
        return Err(E_INVALIDARG);
    }
    let table_end = num_tiles
        .checked_mul(4)
        .and_then(|n| n.checked_add(8))
        .ok_or(E_INVALIDARG)?;
    if table_end > src.len() {
        return Err(E_INVALIDARG);
    }
    Err(E_NOTIMPL)
}

/// Maximum capacity retained per thread-local DirectStorage worker scratch buffer.
const MAX_SCRATCH_RETAIN_BYTES: usize = 8 * 1024 * 1024;

thread_local! {
    static SCRATCH_SLOTS: std::cell::RefCell<[Vec<u8>; 2]> =
        const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

fn take_scratch(slot: usize, len: usize) -> Vec<u8> {
    let mut buf = SCRATCH_SLOTS.with_borrow_mut(|slots| std::mem::take(&mut slots[slot]));
    buf.resize(len, 0);
    buf
}

fn return_scratch(slot: usize, mut buf: Vec<u8>) {
    if buf.capacity() <= MAX_SCRATCH_RETAIN_BYTES {
        buf.clear();
        SCRATCH_SLOTS.with_borrow_mut(|slots| {
            slots[slot] = buf;
        });
    }
}

struct ScratchGuard {
    slot: usize,
    buf: Option<Vec<u8>>,
}

impl ScratchGuard {
    fn take(slot: usize, len: usize) -> Self {
        Self {
            slot,
            buf: Some(take_scratch(slot, len)),
        }
    }

    fn as_mut(&mut self) -> &mut Vec<u8> {
        self.buf.as_mut().expect("scratch buffer live")
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            return_scratch(self.slot, buf);
        }
    }
}

fn gdeflate_into(src: &[u8], out_len: usize, dst: &mut Vec<u8>) -> Result<(), i32> {
    let Some(codec) = gdeflate_codec() else {
        *dst = gdeflate_pure_rust(src, out_len)?;
        return Ok(());
    };
    dst.resize(out_len, 0);
    let mut written = 0usize;
    // SAFETY: slot 4 of IDStorageCompressionCodec is DecompressBuffer.
    let hr = unsafe {
        let vt = *(codec as *const *const Slot);
        let f: DecompressFn = std::mem::transmute((*vt.add(4)).0);
        f(
            codec as *mut c_void,
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            &mut written,
        )
    };
    if hr != 0 {
        return Err(hr);
    }
    // The request's uncompressed size is a contract, not an upper bound.
    if written != out_len {
        return Err(E_FAIL);
    }
    Ok(())
}

/// Inflates a zlib stream to exactly `out_len` bytes.
fn inflate_zlib(src: &[u8], out_len: usize) -> Result<Vec<u8>, i32> {
    let mut out = Vec::new();
    inflate_zlib_into(src, &mut out, out_len)?;
    Ok(out)
}

fn inflate_zlib_into(src: &[u8], out: &mut Vec<u8>, out_len: usize) -> Result<(), i32> {
    strata_deflate::zlib(src, out, out_len).map_err(|e| match e {
        strata_deflate::Error::TooLong => E_INVALIDARG,
        strata_deflate::Error::Bad => E_FAIL,
    })?;
    if out.len() == out_len {
        Ok(())
    } else {
        Err(E_FAIL)
    }
}

/// Decompresses `src` in `format` into `dst` (sized to `out_len`).
pub fn decompress_into(
    format: u8,
    src: &[u8],
    out_len: usize,
    tables: &BcPackTables,
    dst: &mut Vec<u8>,
) -> Result<(), i32> {
    match format {
        COMPRESSION_NONE => {
            dst.clear();
            dst.extend_from_slice(src);
            Ok(())
        }
        COMPRESSION_GDEFLATE => gdeflate_into(src, out_len, dst),
        COMPRESSION_ZLIB => inflate_zlib_into(src, dst, out_len),
        f @ COMPRESSION_BCPACK..=0x87 => {
            dst.resize(out_len, 0);
            bcpack_decode(f - COMPRESSION_BCPACK + 1, src, dst, tables).map_err(|_| E_FAIL)
        }
        _ => Err(E_NOTIMPL),
    }
}

/// Decompresses `src` in `format` to exactly `out_len` bytes (uncompressed
/// data passes through unchanged). Output larger than `out_len` is
/// `E_INVALIDARG`; a stream that ends short of it is `E_FAIL`.
pub fn decompress(
    format: u8,
    src: &[u8],
    out_len: usize,
    tables: &BcPackTables,
) -> Result<Vec<u8>, i32> {
    let mut dst = Vec::new();
    decompress_into(format, src, out_len, tables, &mut dst)?;
    Ok(dst)
}

// ============================================================================
// Files
// ============================================================================

static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(1);

/// Maximum cached independent read-only handles per `FileInner`.
const MAX_CACHED_READERS: usize = 8;

pub struct FileInner {
    id: u64,
    pub path: PathBuf,
    /// Kept for `xs::xfile_get_handle` and `file_get_information`.
    pub file: Mutex<Option<File>>,
    /// Pool of independent read-only handles so concurrent worker threads do
    /// not share a synchronous Windows kernel file object/file pointer with
    /// `self.file` or with each other (`None` once closed).
    readers: Mutex<Option<Vec<File>>>,
    /// Metadata identity for the on-disk decoded BCPack store.
    store_id: Option<FileId>,
}

impl FileInner {
    fn is_open(&self) -> bool {
        self.readers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
}

fn read_with_retries_into(
    file: &File,
    offset: u64,
    size: u32,
    buf: &mut Vec<u8>,
) -> Result<(), i32> {
    buf.resize(size as usize, 0);
    let max_retries = DirectStorageTuning::cached().retries;
    for attempt in 0..=max_retries {
        match dstorage_store::read_all_at(file, buf, offset) {
            Ok(()) => return Ok(()),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::Interrupted
                        | std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                ) && attempt < max_retries =>
            {
                std::thread::sleep(std::time::Duration::from_millis(u64::from(attempt + 1)));
            }
            Err(_) => return Err(E_FAIL),
        }
    }
    Err(E_FAIL)
}

fn file_read_into(f: &FileInner, offset: u64, size: u32, buf: &mut Vec<u8>) -> Result<(), i32> {
    let gate = shared_file_read_gate();
    let _permit = gate.acquire();
    let began = Instant::now();
    let checked_out = {
        let mut guard = f.readers.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Err(E_HANDLE);
        };
        pool.pop()
    };
    let handle = match checked_out {
        Some(handle) => Some(handle),
        None => File::open(&f.path).ok(),
    };
    let result = if let Some(handle) = handle {
        let result = read_with_retries_into(&handle, offset, size, buf);
        let mut guard = f.readers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = guard.as_mut()
            && pool.len() < MAX_CACHED_READERS
        {
            pool.push(handle);
        }
        result
    } else {
        // Fallback when the underlying path was renamed/unlinked after OpenFile:
        // serialize against the original open handle.
        let guard = f.file.lock().unwrap_or_else(|e| e.into_inner());
        let Some(file) = guard.as_ref() else {
            return Err(E_HANDLE);
        };
        read_with_retries_into(file, offset, size, buf)
    };
    let elapsed_us = began.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let free_ram = LAST_FREE_RAM.load(Ordering::Relaxed);
    gate.record_read(elapsed_us, size as usize, result.is_ok(), free_ram);
    result
}

unsafe extern "win64" fn file_close(this: *mut c_void) {
    let inner = &unsafe { com::<Arc<FileInner>>(this) }.inner;
    *inner.readers.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *inner.file.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// `GetFileInformation(BY_HANDLE_FILE_INFORMATION*)`: attributes, times,
/// volume serial, size (high/low), links, index (high/low).
unsafe extern "win64" fn file_get_information(this: *mut c_void, out: *mut [u32; 13]) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let f = &unsafe { com::<Arc<FileInner>>(this) }.inner;
    // Query the open file, not its original path: it may have been renamed
    // or replaced since OpenFile. A closed or invalid handle must not look
    // like a successfully queried empty file.
    let guard = f.file.lock().unwrap_or_else(|e| e.into_inner());
    let Some(file) = guard.as_ref() else {
        return E_HANDLE;
    };
    let Ok(metadata) = file.metadata() else {
        return E_FAIL;
    };
    let size = metadata.len();
    let mut info = [0u32; 13];
    info[0] = 0x80; // FILE_ATTRIBUTE_NORMAL
    info[8] = (size >> 32) as u32;
    info[9] = size as u32;
    info[10] = 1;
    unsafe { *out = info };
    S_OK
}

static FILE_VTABLE: [Slot; 13] = guarded_vtable!(1, [
    Slot(qi as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<Arc<FileInner>> as *const ()),
    Slot(file_close as *const ()),
    Slot(file_get_information as *const ()),
], guards: [5, 6, 7, 8, 9, 10, 11, 12]);

// ============================================================================
// Status arrays
// ============================================================================

pub struct StatusInner {
    /// `E_PENDING` until the entry completes, then its HRESULT (lock-free).
    pub entries: Box<[AtomicI32]>,
    /// Whether the title has asked for the entry since it was queued, and was
    /// told to wait.
    polled: Box<[AtomicBool]>,
}

impl StatusInner {
    /// Unused entries read as complete with `S_OK`. None: no memory for them.
    fn new(count: usize) -> Option<Self> {
        let (mut entries, mut polled) = (Vec::new(), Vec::new());
        entries.try_reserve_exact(count).ok()?;
        polled.try_reserve_exact(count).ok()?;
        entries.resize_with(count, || AtomicI32::new(S_OK));
        polled.resize_with(count, || AtomicBool::new(false));
        Some(Self {
            entries: entries.into_boxed_slice(),
            polled: polled.into_boxed_slice(),
        })
    }

    fn polled(&self, index: u32) {
        if let Some(p) = self.polled.get(index as usize)
            && !p.load(Ordering::Relaxed)
        {
            p.store(true, Ordering::Relaxed);
        }
    }

    fn awaited(&self, index: u32) -> bool {
        self.polled
            .get(index as usize)
            .is_some_and(|p| p.load(Ordering::Relaxed))
    }
}

unsafe extern "win64" fn status_is_complete(this: *mut c_void, index: u32) -> u8 {
    let s = &unsafe { com::<Arc<StatusInner>>(this) }.inner;
    let pending = s
        .entries
        .get(index as usize)
        .is_none_or(|e| e.load(Ordering::Acquire) == E_PENDING);
    if pending {
        s.polled(index);
        late::look();
    }
    u8::from(!pending)
}

unsafe extern "win64" fn status_get_hresult(this: *mut c_void, index: u32) -> i32 {
    let s = &unsafe { com::<Arc<StatusInner>>(this) }.inner;
    let hr = s
        .entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire));
    if hr == E_PENDING {
        s.polled(index);
    }
    hr
}

static STATUS_VTABLE: [Slot; 13] = guarded_vtable!(2, [
    Slot(qi as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<Arc<StatusInner>> as *const ()),
    Slot(status_is_complete as *const ()),
    Slot(status_get_hresult as *const ()),
], guards: [5, 6, 7, 8, 9, 10, 11, 12]);

// ============================================================================
// Queues
// ============================================================================

/// `DSTORAGE_REQUEST` (v1.x): options (compression 8 bits, source type 1
/// bit, destination type 7 bits), source union at 8 (24 bytes), destination
/// union at 32 (40 bytes), uncompressed size at 72, cancellation tag at 80,
/// name at 88.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Request {
    pub options: u64,
    pub source: [u64; 3],
    pub destination: [u64; 5],
    pub uncompressed_size: u32,
    pub cancellation_tag: u64,
    pub name: *const u8,
}

const _: () = assert!(std::mem::size_of::<Request>() == 96);

/// Where a request's bytes come from, captured at enqueue time.
enum Source {
    File(Arc<FileInner>, u64, u32),
    Memory(usize, u32),
}

/// Controls when a DirectStorage page-destination's page list is read
/// (`STRATA_PAGE_LIST` = `enqueue` | `submit`; `submit` by default).
///
/// A retail title gives each request a slot of a table it reuses
/// and writes the slot's page number between `EnqueueRequest` and `Submit`:
/// read at enqueue, the slot still holds zero or the page of its last use,
/// which by then can be mapped under the title's frame allocator, whose
/// blocks the bytes then overwrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageListReadMode {
    /// Snapshot the page list during `EnqueueRequest`.
    AtEnqueue,
    /// Read the page list at `Submit` (the queue's submit resolves it), as
    /// the console does: the title fills it between enqueue and submit.
    AtSubmit,
}

/// Parses a `STRATA_PAGE_LIST` value into a [`PageListReadMode`].
pub fn parse_page_list_read_mode(val: Option<&str>) -> PageListReadMode {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("enqueue" | "at_enqueue" | "at-enqueue" | "0" | "early") => {
            PageListReadMode::AtEnqueue
        }
        _ => PageListReadMode::AtSubmit,
    }
}

/// Returns the active [`PageListReadMode`] from `STRATA_PAGE_LIST`.
pub fn page_list_read_mode() -> PageListReadMode {
    parse_page_list_read_mode(crate::envx::var("STRATA_PAGE_LIST").ok().as_deref())
}

/// A DirectStorage page-destination list, either snapshotted at enqueue or
/// deferred until submit/land time according to [`PageListReadMode`].
#[derive(Debug, Clone)]
pub enum PageDestinationList {
    Snapshot {
        pages: Vec<usize>,
        page_size: usize,
    },
    Deferred {
        list_ptr: usize,
        count: usize,
        page_size: usize,
    },
    /// Console physical-page-number list read at landing time: `count` PFNs
    /// at `list_ptr`, the destination starting `first` bytes into the first
    /// 64 KiB page and `size` bytes long; `view` maps a PFN to its address.
    Pfns {
        list_ptr: usize,
        count: usize,
        first: u64,
        size: u32,
        view: fn(u64) -> Option<u64>,
    },
    /// PFNs copied at submit, retained if their views cannot yet be resolved.
    OwnedPfns {
        pages: Vec<u64>,
        first: u64,
        size: u32,
        view: fn(u64) -> Option<u64>,
    },
}

impl PageDestinationList {
    /// Resolves a [`Self::Pfns`] list into `(address, len)` rows now.
    ///
    /// # Safety
    /// `list_ptr` must still point to `count` readable PFNs.
    pub unsafe fn resolve_rows(&self) -> Result<Vec<(usize, usize)>, i32> {
        const PAGE: u64 = 64 * 1024;
        let Self::Pfns {
            list_ptr,
            count,
            first,
            size,
            view,
        } = self
        else {
            return Err(E_INVALIDARG);
        };
        if *list_ptr == 0 || *first >= PAGE {
            return Err(E_INVALIDARG);
        }
        let need = (*first + u64::from(*size)).div_ceil(PAGE) as usize;
        if *count < need {
            return Err(E_INVALIDARG);
        }
        let pfns = unsafe { std::slice::from_raw_parts(*list_ptr as *const u64, need) };
        let mut rows = Vec::with_capacity(need);
        let mut left = u64::from(*size);
        for (i, &pfn) in pfns.iter().enumerate() {
            let offset = if i == 0 { *first } else { 0 };
            let base = view(pfn).ok_or(E_INVALIDARG)?;
            let len = (PAGE - offset).min(left);
            rows.push(((base + offset) as usize, len as usize));
            left -= len;
        }
        Ok(rows)
    }

    /// Resolves a [`Self::Pfns`] list now, every view of each page included.
    ///
    /// # Safety
    /// `list_ptr` must still point to `count` readable PFNs.
    unsafe fn resolve_destination(&self) -> Result<Destination, i32> {
        const PAGE: u64 = 64 * 1024;
        let (pfns, first, size, view) = match self {
            Self::Pfns {
                list_ptr,
                count,
                first,
                size,
                view,
            } => {
                if *list_ptr == 0 || *first >= PAGE {
                    return Err(E_INVALIDARG);
                }
                let need = (*first + u64::from(*size)).div_ceil(PAGE) as usize;
                if *count < need {
                    return Err(E_INVALIDARG);
                }
                (
                    unsafe { std::slice::from_raw_parts(*list_ptr as *const u64, need) },
                    first,
                    size,
                    view,
                )
            }
            Self::OwnedPfns {
                pages,
                first,
                size,
                view,
            } => (pages.as_slice(), first, size, view),
            _ => return Err(E_INVALIDARG),
        };
        if *first >= PAGE || pfns.len() < (*first + u64::from(*size)).div_ceil(PAGE) as usize {
            return Err(E_INVALIDARG);
        }
        pfn_rows(pfns, *first, *size, view, |_| Vec::new()).ok_or(E_INVALIDARG)
    }

    /// Copies the title-owned PFN array while it is still valid at submit.
    unsafe fn snapshot_pfns(&self) -> Result<Self, i32> {
        let Self::Pfns {
            list_ptr,
            count,
            first,
            size,
            view,
        } = self
        else {
            return Err(E_INVALIDARG);
        };
        const PAGE: u64 = 64 * 1024;
        if *list_ptr == 0 || *first >= PAGE {
            return Err(E_INVALIDARG);
        }
        let need = (*first + u64::from(*size)).div_ceil(PAGE) as usize;
        if *count < need {
            return Err(E_INVALIDARG);
        }
        let pages = unsafe { std::slice::from_raw_parts(*list_ptr as *const u64, need) }.to_vec();
        Ok(Self::OwnedPfns {
            pages,
            first: *first,
            size: *size,
            view: *view,
        })
    }

    /// Captures a page list from `(list_ptr, count)` according to `mode`.
    ///
    /// # Safety
    /// If `mode == PageListReadMode::AtEnqueue`, `list_ptr` must be valid for
    /// `count` readable `usize` page addresses now. If `AtSubmit`, it must
    /// remain valid until [`Self::resolve_pages`] is called.
    pub unsafe fn capture(
        list_ptr: *const usize,
        count: usize,
        page_size: usize,
        mode: PageListReadMode,
    ) -> Self {
        match mode {
            PageListReadMode::AtEnqueue => {
                let pages = if list_ptr.is_null() || count == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(list_ptr, count) }.to_vec()
                };
                Self::Snapshot { pages, page_size }
            }
            PageListReadMode::AtSubmit => Self::Deferred {
                list_ptr: list_ptr as usize,
                count,
                page_size,
            },
        }
    }

    /// Resolves the page addresses at landing time.
    ///
    /// # Safety
    /// For `Deferred`, `list_ptr` must still point to `count` readable `usize`
    /// page addresses.
    pub unsafe fn resolve_pages(&self) -> (Vec<usize>, usize) {
        match self {
            Self::Snapshot { pages, page_size } => (pages.clone(), *page_size),
            Self::Pfns { .. } | Self::OwnedPfns { .. } => (Vec::new(), 0),
            Self::Deferred {
                list_ptr,
                count,
                page_size,
            } => {
                let pages = if *list_ptr == 0 || *count == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(*list_ptr as *const usize, *count) }
                        .to_vec()
                };
                (pages, *page_size)
            }
        }
    }
}

/// Where they go.
enum Destination {
    Memory(usize, u32),
    /// A host address range (buffers, whole subresources resolved up front).
    Host(usize, u64),
    /// Rows: `(host address, row bytes)` per source row, in source order.
    Rows(Vec<(usize, usize)>),
    /// Page-destination scatter list (snapshotted at enqueue or read at submit).
    PageList(PageDestinationList),
    /// Rows of physical pages, plus the same bytes again at each other view
    /// of those pages: `(host address, offset into the output, bytes)`. A
    /// view here is a copy of the page, not an alias, so every view is
    /// written.
    Mirrored(Vec<(usize, usize)>, Vec<(usize, usize, usize)>),
}

impl Destination {
    /// Known raw virtual ranges; deferred page lists have no stable address yet.
    fn known_ranges(&self) -> Vec<(usize, usize)> {
        let ranges = match self {
            Self::Memory(p, n) => vec![(*p, *n as usize)],
            Self::Host(p, n) => vec![(*p, usize::try_from(*n).unwrap_or(usize::MAX))],
            Self::Rows(rows) => rows.clone(),
            Self::Mirrored(rows, mirrors) => rows
                .iter()
                .copied()
                .chain(mirrors.iter().map(|&(p, _, n)| (p, n)))
                .collect(),
            Self::PageList(PageDestinationList::Snapshot { pages, page_size }) => {
                pages.iter().map(|&p| (p, *page_size)).collect()
            }
            Self::PageList(_) => Vec::new(),
        };
        ranges
            .into_iter()
            .filter(|&(p, n)| p != 0 && n != 0)
            .collect()
    }
}

/// The rows a physical-page destination lands in: each page at the address
/// `primary` gives, and every other view of it ([`crate::thunks::xmem_pfn_views`])
/// as a mirror.
fn pfn_rows(
    pfns: &[u64],
    first: u64,
    size: u32,
    primary: impl Fn(u64) -> Option<u64>,
    others: impl Fn(u64) -> Vec<u64>,
) -> Option<Destination> {
    const PAGE: u64 = 64 * 1024;
    let mut rows = Vec::with_capacity(pfns.len());
    let mut mirrors = Vec::new();
    let mut left = u64::from(size);
    let mut at = 0usize;
    for (i, &pfn) in pfns.iter().enumerate() {
        if left == 0 {
            break;
        }
        let offset = if i == 0 { first } else { 0 };
        let base = primary(pfn)?;
        let len = (PAGE - offset).min(left);
        rows.push(((base + offset) as usize, len as usize));
        for view in others(pfn) {
            if view != base {
                mirrors.push(((view + offset) as usize, at, len as usize));
            }
        }
        at += len as usize;
        left -= len;
    }
    Some(if mirrors.is_empty() {
        Destination::Rows(rows)
    } else {
        Destination::Mirrored(rows, mirrors)
    })
}

struct RequestCancellation {
    tag: u64,
    cancelled: AtomicBool,
    /// The title memory the read writes by address, indexed from its enqueue
    /// until the request is done or dropped: the request's last strong
    /// reference ends with its execution, after its bytes landed.
    dest: Mutex<Vec<(usize, usize)>>,
}

impl Drop for RequestCancellation {
    fn drop(&mut self) {
        let dest = self.dest.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut index = in_flight_index();
        for &range in dest.iter() {
            index.remove(Some(range));
        }
    }
}

mod destinations;

static IN_FLIGHT: Mutex<Option<destinations::Destinations>> = Mutex::new(None);

struct InFlightIndex(std::sync::MutexGuard<'static, Option<destinations::Destinations>>);

impl InFlightIndex {
    fn remove(&mut self, dest: Option<(usize, usize)>) {
        if let Some(d) = self.0.as_mut() {
            d.remove(dest);
        }
    }
    fn add(&mut self, dest: Option<(usize, usize)>) {
        self.0.get_or_insert_with(Default::default).add(dest);
    }
}

fn in_flight_index() -> InFlightIndex {
    InFlightIndex(IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether a read enqueued and not finished or dropped writes title memory in
/// `[at, at + len)` by address: the streaming allocator's question before it
/// hands a released block out again.
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    IN_FLIGHT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|d| d.meets(at, len))
}

impl RequestCancellation {
    fn register_ranges(&self, ranges: Vec<(usize, usize)>) {
        let mut dest = self.dest.lock().unwrap_or_else(|e| e.into_inner());
        let mut index = in_flight_index();
        for &range in &ranges {
            index.add(Some(range));
        }
        dest.extend(ranges);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

struct FenceRef(usize);

impl Drop for FenceRef {
    fn drop(&mut self) {
        unsafe { release_com(self.0 as *mut c_void) };
    }
}

enum Op {
    Request {
        source: Source,
        format: u8,
        uncompressed: u32,
        /// Size between the two stages of a chained format
        /// ([`COMPRESSION_ZLIB_BCPACK`]); 0 otherwise.
        intermediate: u32,
        destination: Destination,
        cancellation: Arc<RequestCancellation>,
    },
    /// Records an enqueue-time validation failure so the next `Op::Status`
    /// reports the exact error instead of `S_OK`.
    Error(i32),
    Status(Arc<StatusInner>, u32),
    Signal(FenceRef, u64),
    Event(usize),
}

// SAFETY: raw addresses are title memory the request names; COM pointers
// are AddRef'd by the enqueue and only read on the worker.
unsafe impl Send for Op {}

/// Priority weights per class (low, normal, high/realtime): ~10x per level.
const COST: [u64; 3] = [100, 10, 1];

struct RequestData {
    source: Source,
    format: u8,
    uncompressed: u32,
    intermediate: u32,
    destination: Destination,
    cancellation: Arc<RequestCancellation>,
}

// SAFETY: raw addresses are title memory named by the request; COM handles are
// AddRef'd by enqueue and live until completion.
unsafe impl Send for RequestData {}

impl RequestData {
    fn staging_bytes(&self) -> u64 {
        let file = match self.source {
            Source::File(_, _, size) => u64::from(size),
            Source::Memory(_, _) => 0,
        };
        let mid = if (COMPRESSION_ZLIB_BCPACK..=0x97).contains(&self.format) {
            u64::from(self.intermediate)
        } else {
            0
        };
        file + mid
    }

    fn size_weight(&self) -> u64 {
        let src = match self.source {
            Source::File(_, _, n) | Source::Memory(_, n) => u64::from(n),
        };
        u64::from(self.uncompressed).max(src).max(1)
    }

    fn dest_overlap(&self) -> DestOverlap {
        match &self.destination {
            Destination::Memory(p, n) if *n > 0 => {
                DestOverlap::Range(*p, p.saturating_add(*n as usize))
            }
            Destination::Host(p, n) if *n > 0 => {
                DestOverlap::Range(*p, p.saturating_add(*n as usize))
            }
            Destination::Rows(rows) => {
                let mut start = usize::MAX;
                let mut end = 0usize;
                for &(base, len) in rows {
                    if len > 0 {
                        start = start.min(base);
                        end = end.max(base.saturating_add(len));
                    }
                }
                if start < end {
                    DestOverlap::Range(start, end)
                } else {
                    DestOverlap::Empty
                }
            }
            Destination::PageList(_) | Destination::Mirrored(_, _) => DestOverlap::Conservative,
            Destination::Memory(_, _) | Destination::Host(_, _) => DestOverlap::Empty,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DestOverlap {
    /// Zero-byte write; never conflicts.
    Empty,
    /// Contiguous or bounding-box host address range `[start, end)`.
    Range(usize, usize),
    /// Scattered or land-time-resolved destination (`PageList`); serialize
    /// against any other non-empty in-flight request in the same lane.
    Conservative,
}

impl DestOverlap {
    fn conflicts_with(self, other: Self) -> bool {
        match (self, other) {
            (Self::Empty, _) | (_, Self::Empty) => false,
            (Self::Conservative, _) | (_, Self::Conservative) => true,
            (Self::Range(a0, a1), Self::Range(b0, b1)) => a0 < b1 && b0 < a1,
        }
    }
}

enum BarrierOp {
    Error(i32),
    Status(Arc<StatusInner>, u32),
    Signal(FenceRef, u64),
    Event(usize),
    BatchDone(Arc<(Mutex<u64>, Condvar)>),
}

// SAFETY: FenceRef and event handles are valid until executed on completion.
unsafe impl Send for BarrierOp {}

struct QueuedRead {
    seq: u64,
    submitted: Instant,
    req: RequestData,
    staging: u64,
    dest_overlap: DestOverlap,
}

struct Job {
    submitted: Instant,
    lane: u64,
    seq: u64,
    req: RequestData,
    staging: u64,
}

struct Lane {
    class: usize,
    reads: VecDeque<QueuedRead>,
    /// Bytes still to start before each thing the title waits on (a status
    /// entry, a fence, an event), and those after the last.
    batches: VecDeque<u64>,
    loose: u64,
    barriers: VecDeque<(u64, BarrierOp)>,
    running: BTreeMap<u64, DestOverlap>,
    failures: BTreeMap<u64, i32>,
    closed: bool,
}

/// Nesting depth of active GPU draw/submission phases. While non-zero,
/// background (non-urgent, non-awaited) DirectStorage decode workers are
/// capped so burst decompression does not starve title/render threads.
static DRAW_ACTIVE_DEPTH: AtomicU32 = AtomicU32::new(0);

/// Marks the start of an active GPU draw/submission phase.
pub fn enter_draw_phase() {
    DRAW_ACTIVE_DEPTH.fetch_add(1, Ordering::AcqRel);
}

/// Marks the end of an active GPU draw/submission phase and wakes any
/// throttled background decode workers when the outermost phase exits.
pub fn leave_draw_phase() {
    if DRAW_ACTIVE_DEPTH.fetch_sub(1, Ordering::AcqRel) == 1 {
        if let Some(sched) = SCHEDULER_CELL.get() {
            sched.work.notify_all();
        }
    }
}

/// Returns whether a GPU draw/submission phase is currently active.
pub fn is_drawing_frame() -> bool {
    DRAW_ACTIVE_DEPTH.load(Ordering::Acquire) > 0
}

/// RAII guard for [`enter_draw_phase`] / [`leave_draw_phase`].
pub struct DrawPhaseGuard;

impl DrawPhaseGuard {
    pub fn enter() -> Self {
        enter_draw_phase();
        Self
    }
}

impl Drop for DrawPhaseGuard {
    fn drop(&mut self) {
        leave_draw_phase();
    }
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    next_seq: u64,
    staged: u64,
    staging: u64,
    starved: bool,
    clock: [u64; 3],
    now: u64,
    /// Reads started, per class.
    turns: [u64; 3],
    /// Currently executing worker jobs.
    active_workers: usize,
    /// Max concurrent background (non-urgent, non-awaited) workers during draw phase.
    draw_worker_cap: usize,
}

struct Scheduler {
    lanes: Mutex<Lanes>,
    work: Condvar,
    finished: Condvar,
}

impl Lane {
    fn new(class: usize) -> Self {
        Self {
            class: class.min(2),
            reads: VecDeque::new(),
            batches: VecDeque::new(),
            loose: 0,
            barriers: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    /// Bytes to start before the title gets the next answer it waits for.
    fn bytes_to_answer(&self) -> u64 {
        self.batches.front().copied().unwrap_or(self.loose)
    }

    /// Whether the title stands waiting for the lane's next answer: a status it
    /// has asked for already, or an event or a fence, which it does not ask for.
    fn awaited(&self) -> bool {
        match self.barriers.iter().find(|(_, b)| {
            matches!(
                b,
                BarrierOp::Status(..) | BarrierOp::Signal(..) | BarrierOp::Event(_)
            )
        }) {
            Some((_, BarrierOp::Status(status, index))) => status.awaited(*index),
            Some(_) => true,
            None => false,
        }
    }

    /// The first read, of `size`, started.
    fn started(&mut self, size: u64) {
        let Some(left) = self.batches.front_mut() else {
            self.loose = self.loose.saturating_sub(size);
            return;
        };
        *left = left.saturating_sub(size);
        if *left == 0 {
            self.batches.pop_front();
        }
    }

    fn front_blocked_by_overlap(&self) -> bool {
        let Some(front) = self.reads.front() else {
            return false;
        };
        self.running
            .values()
            .any(|&r| front.dest_overlap.conflicts_with(r))
    }

    /// Drains all barriers whose earlier reads have completed. Status stores happen
    /// atomically right away; signals/events/batch-done notifications are returned
    /// so the caller runs them after dropping the scheduler lock.
    fn flush(&mut self, deferred: &mut Vec<BarrierOp>) {
        while let Some(&(seq, _)) = self.barriers.front() {
            let waiting = self.reads.front().map(|r| r.seq);
            let running = self.running.first_key_value().map(|(&s, _)| s);
            if waiting.into_iter().chain(running).any(|s| s < seq) {
                return;
            }
            let Some((_, barrier)) = self.barriers.pop_front() else {
                return;
            };
            match barrier {
                BarrierOp::Error(hr) => {
                    if hr != S_OK {
                        self.failures.entry(seq).or_insert(hr);
                    }
                }
                BarrierOp::Status(status, index) => {
                    strata_gpu::watch::event("ds status", seq, u64::from(index));
                    let later = self.failures.split_off(&seq);
                    let first = std::mem::replace(&mut self.failures, later)
                        .into_values()
                        .next()
                        .unwrap_or(S_OK);
                    if let Some(entry) = status.entries.get(index as usize) {
                        entry.store(first, Ordering::Release);
                    }
                }
                other @ (BarrierOp::Signal(_, _)
                | BarrierOp::Event(_)
                | BarrierOp::BatchDone(_)) => {
                    deferred.push(other);
                }
            }
        }
    }
}

fn run_deferred_barriers(deferred: Vec<BarrierOp>) {
    for op in deferred {
        match op {
            BarrierOp::Signal(fence, value) => {
                strata_gpu::watch::event("ds signal", fence.0 as u64, value);
                unsafe {
                    (*(fence.0 as *const crate::d3d12_abi::Com<FenceInner>))
                        .inner
                        .signal(value)
                };
            }
            BarrierOp::Event(h) => unsafe {
                SetEvent(h as *mut c_void);
            },
            BarrierOp::BatchDone(idle) => {
                let (m, cv) = &*idle;
                *m.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                cv.notify_all();
            }
            BarrierOp::Error(_) | BarrierOp::Status(_, _) => {}
        }
    }
}

impl Lanes {
    /// Tells [`late`] the oldest read that waits.
    fn tell_waiting(&self) {
        late::waits(
            self.lanes
                .values()
                .filter_map(|l| l.reads.front())
                .map(|r| r.submitted)
                .min(),
        );
    }

    fn start(&mut self) -> Option<Job> {
        let throttle_bg = DirectStorageTuning::cached().draw_throttle
            && is_drawing_frame()
            && self.active_workers >= self.draw_worker_cap;
        let eligible = |l: &Lane| {
            !l.reads.is_empty()
                && !l.front_blocked_by_overlap()
                && (!throttle_bg || l.class == 0 || l.awaited())
        };
        let (_, class) = self
            .lanes
            .values()
            .filter(|l| eligible(l))
            .map(|l| (self.clock[l.class], l.class))
            .min()?;
        // Within a class what the title waits for goes first, the lane nearest
        // its answer ahead: the few blocks of a mesh in view do not take turns
        // with the thousands of a batch read ahead. All else goes in the order
        // it came: the title gives the slots of its texture ring back in the
        // order it filled them, so one late slot holds up all behind it. Every
        // few starts the oldest read goes.
        let oldest = self.turns[class] % late::OLDEST_EVERY == late::OLDEST_EVERY - 1;
        let order = |l: &Lane| match (oldest, l.awaited()) {
            (true, _) => (false, 0),
            (false, true) => (false, l.bytes_to_answer()),
            (false, false) => (true, 0),
        };
        let (_, _, id) = self
            .lanes
            .iter()
            .filter(|(_, l)| l.class == class && eligible(l))
            .filter_map(|(&id, l)| Some((order(l), l.reads.front()?.seq, id)))
            .min()?;
        let lane = self.lanes.get_mut(&id)?;
        let staging = lane.reads.front()?.staging;
        if self.staged > 0 && self.staged + staging > self.staging {
            self.starved = true;
            return None;
        }
        let read = lane.reads.pop_front()?;
        let size = read.req.size_weight();
        lane.started(size);
        self.turns[class] += 1;
        self.active_workers += 1;
        lane.running.insert(read.seq, read.dest_overlap);
        self.staged += read.staging;
        self.now = self.clock[class];
        self.clock[class] = self.clock[class].saturating_add(size.saturating_mul(COST[class]));
        Some(Job {
            submitted: read.submitted,
            lane: id,
            seq: read.seq,
            req: read.req,
            staging: read.staging,
        })
    }

    fn finish(
        &mut self,
        lane_id: u64,
        seq: u64,
        staging: u64,
        hr: i32,
        deferred: &mut Vec<BarrierOp>,
    ) {
        self.active_workers = self.active_workers.saturating_sub(1);
        self.staged = self.staged.saturating_sub(staging);
        if let Some(lane) = self.lanes.get_mut(&lane_id) {
            lane.running.remove(&seq);
            if hr != S_OK {
                lane.failures.insert(seq, hr);
            }
            lane.flush(deferred);
        }
    }

    fn submit_batch(
        &mut self,
        lane_id: u64,
        batch: Vec<Op>,
        idle: Arc<(Mutex<u64>, Condvar)>,
        deferred: &mut Vec<BarrierOp>,
    ) -> bool {
        let Some(class) = self
            .lanes
            .get(&lane_id)
            .filter(|l| !l.closed)
            .map(|l| l.class)
        else {
            abort_batch(batch);
            return false;
        };
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&lane_id) else {
            abort_batch(batch);
            return false;
        };
        let mut added_reads = false;
        let submitted = Instant::now();
        for op in batch {
            let seq = self.next_seq;
            self.next_seq += 1;
            if matches!(op, Op::Status(..) | Op::Signal(..) | Op::Event(_)) && lane.loose > 0 {
                lane.batches.push_back(std::mem::take(&mut lane.loose));
            }
            match op {
                Op::Request {
                    source,
                    format,
                    uncompressed,
                    intermediate,
                    destination,
                    cancellation,
                } => {
                    let req = RequestData {
                        source,
                        format,
                        uncompressed,
                        intermediate,
                        destination,
                        cancellation,
                    };
                    let staging = req.staging_bytes();
                    let dest_overlap = req.dest_overlap();
                    lane.loose += req.size_weight();
                    lane.reads.push_back(QueuedRead {
                        seq,
                        submitted,
                        req,
                        staging,
                        dest_overlap,
                    });
                    added_reads = true;
                }
                Op::Error(hr) => lane.barriers.push_back((seq, BarrierOp::Error(hr))),
                Op::Status(s, i) => lane.barriers.push_back((seq, BarrierOp::Status(s, i))),
                Op::Signal(f, v) => lane.barriers.push_back((seq, BarrierOp::Signal(f, v))),
                Op::Event(h) => lane.barriers.push_back((seq, BarrierOp::Event(h))),
            }
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        lane.barriers.push_back((seq, BarrierOp::BatchDone(idle)));
        lane.flush(deferred);
        added_reads
    }
}

fn bcpack_tables() -> &'static BcPackTables {
    static TABLES: OnceLock<BcPackTables> = OnceLock::new();
    TABLES.get_or_init(BcPackTables::uniform_default)
}

fn shared_block_cache() -> &'static DecodedBlocks {
    static CACHE: OnceLock<DecodedBlocks> = OnceLock::new();
    CACHE.get_or_init(DecodedBlocks::from_env)
}

fn pool_worker_count() -> usize {
    if let Ok(raw) = crate::envx::var("STRATA_DSTORAGE_WORKERS")
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        return n.clamp(1, 64);
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let base = (cpus / 2).clamp(2, 16);
    DirectStorageTuning::cached().effective_workers(base)
}

static SCHEDULER_CELL: OnceLock<Scheduler> = OnceLock::new();

fn scheduler() -> &'static Scheduler {
    static STARTED: Once = Once::new();
    let sched = SCHEDULER_CELL.get_or_init(|| {
        let staging = (u64::from(DirectStorageTuning::cached().staging_mb)) << 20;
        let workers = pool_worker_count();
        let draw_worker_cap = if workers <= 2 { 1 } else { 2 };
        Scheduler {
            lanes: Mutex::new(Lanes {
                lanes: HashMap::new(),
                next_id: 1,
                next_seq: 1,
                staged: 0,
                staging,
                starved: false,
                clock: [0; 3],
                now: 0,
                turns: [0; 3],
                active_workers: 0,
                draw_worker_cap,
            }),
            work: Condvar::new(),
            finished: Condvar::new(),
        }
    });
    STARTED.call_once(|| {
        let workers = pool_worker_count();
        for i in 0..workers {
            let _ = std::thread::Builder::new()
                .name(format!("strata-dstorage-{i}"))
                .spawn(move || {
                    // Leave DirectStorage workers unbound from the primary title CCD
                    // and at below-normal helper priority so they never contend with
                    // title/render threads on V-Cache cores.
                    crate::cores::apply_helper_priority_for_current_thread();
                    pool_worker(sched, i);
                });
        }
    });
    sched
}

fn pool_worker(sched: &'static Scheduler, slot: usize) {
    late::enter(slot);
    let tables = bcpack_tables();
    let mut deferred = Vec::new();
    let mut lanes = sched.lanes.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let Some(Job {
            submitted,
            lane,
            seq,
            req,
            staging,
        }) = lanes.start()
        else {
            lanes = sched.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        lanes.tell_waiting();
        drop(lanes);
        late::runs(slot, Some(submitted));
        late::look();
        let hr = execute_request(req, tables);
        late::runs(slot, None);
        late::done(submitted);
        lanes = sched.lanes.lock().unwrap_or_else(|e| e.into_inner());
        lanes.finish(lane, seq, staging, hr, &mut deferred);
        let wake_starved = std::mem::take(&mut lanes.starved);
        let notify_overlap = lanes.lanes.get(&lane).is_some_and(|l| !l.reads.is_empty());
        sched.finished.notify_all();
        if wake_starved || notify_overlap {
            sched.work.notify_all();
        }
        drop(lanes);
        if !deferred.is_empty() {
            run_deferred_barriers(std::mem::take(&mut deferred));
        }
        late::look();
        lanes = sched.lanes.lock().unwrap_or_else(|e| e.into_inner());
    }
}

/// Enables the persistent circular on-disk decoded BCPack cache under `dir`
/// (typically `cache_dir/dstorage`).
pub fn use_cache(dir: PathBuf) {
    dstorage_store::open(dir);
}

pub struct QueueInner {
    lane_id: u64,
    closed: AtomicBool,
    batch: Mutex<Vec<Op>>,
    requests: Mutex<Vec<Weak<RequestCancellation>>>,
    idle: Arc<(Mutex<u64>, Condvar)>,
    pub desc: [u64; 4],
}

impl Drop for QueueInner {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        abort_batch(std::mem::take(
            self.batch.get_mut().unwrap_or_else(|e| e.into_inner()),
        ));
        let sched = scheduler();
        let mut lanes = sched.lanes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lane) = lanes.lanes.get_mut(&self.lane_id) {
            lane.closed = true;
            lane.reads.clear();
            for (_, barrier) in lane.barriers.drain(..) {
                if let BarrierOp::Status(status, index) = barrier
                    && let Some(entry) = status.entries.get(index as usize)
                {
                    entry.store(E_ABORT, Ordering::Release);
                }
            }
        }
        while lanes
            .lanes
            .get(&self.lane_id)
            .is_some_and(|l| !l.running.is_empty())
        {
            lanes = sched
                .finished
                .wait(lanes)
                .unwrap_or_else(|e| e.into_inner());
        }
        lanes.lanes.remove(&self.lane_id);
        sched.finished.notify_all();
    }
}

fn abort_batch(batch: Vec<Op>) {
    for op in batch {
        if let Op::Status(status, index) = op
            && let Some(entry) = status.entries.get(index as usize)
        {
            entry.store(E_ABORT, Ordering::Release);
        }
    }
}

fn is_bcpack_format(format: u8) -> bool {
    (COMPRESSION_BCPACK..=0x87).contains(&format)
        || (COMPRESSION_ZLIB_BCPACK..=0x97).contains(&format)
}

fn execute_request(req: RequestData, tables: &BcPackTables) -> i32 {
    let RequestData {
        source,
        format,
        uncompressed,
        intermediate,
        destination,
        cancellation,
    } = req;
    if cancellation.is_cancelled() {
        return E_ABORT;
    }
    let began = Instant::now();
    let (cache_key, disk_lookup) = match &source {
        Source::File(f, off, size) if format != COMPRESSION_NONE => {
            if !f.is_open() {
                return E_HANDLE;
            }
            let mem_key = (f.id, *off, *size, format, uncompressed);
            let disk = if is_bcpack_format(format) {
                f.store_id.as_ref().map(|fid| {
                    (
                        fid.clone(),
                        StoreKey::of(fid, *off, *size, intermediate, uncompressed, format),
                    )
                })
            } else {
                None
            };
            (Some(mem_key), disk)
        }
        _ => (None, None),
    };
    if let Some(key) = cache_key {
        if let Some(hit) = shared_block_cache().get(&key) {
            let hr = land_tracked(destination, &hit, &cancellation);
            late::served(late::From::Memory, hit.len(), began);
            return hr;
        }
    }
    if let Some((ref fid, ref store_key)) = disk_lookup
        && let Some(hit) = dstorage_store::lookup_and_read(fid, store_key)
    {
        if cancellation.is_cancelled() {
            return E_ABORT;
        }
        let hr = land_tracked(destination, &hit, &cancellation);
        late::served(late::From::Store, hit.len(), began);
        return hr;
    }
    let mut raw_guard = ScratchGuard::take(0, 0);
    let raw_slice: &[u8] = match source {
        Source::File(f, off, size) => match file_read_into(&f, off, size, raw_guard.as_mut()) {
            Ok(()) => raw_guard.as_mut().as_slice(),
            Err(e) => return e,
        },
        Source::Memory(p, n) => unsafe { std::slice::from_raw_parts(p as *const u8, n as usize) },
    };
    let out_bound = if format == COMPRESSION_NONE && uncompressed == 0 {
        raw_slice.len()
    } else {
        uncompressed as usize
    };
    let mut out_guard = ScratchGuard::take(1, 0);
    let (decoded, out_slice): (Result<(), i32>, &[u8]) = if format == COMPRESSION_NONE {
        (Ok(()), raw_slice)
    } else if (COMPRESSION_ZLIB_BCPACK..=0x97).contains(&format) {
        let bc = format - COMPRESSION_ZLIB_BCPACK + COMPRESSION_BCPACK;
        thread_local! {
            static MID: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let res = MID.with_borrow_mut(|mid| {
            inflate_zlib_into(raw_slice, mid, intermediate as usize)?;
            decompress_into(bc, mid, out_bound, tables, out_guard.as_mut())
        });
        (res, out_guard.as_mut().as_slice())
    } else {
        let res = decompress_into(format, raw_slice, out_bound, tables, out_guard.as_mut());
        (res, out_guard.as_mut().as_slice())
    };
    if let Err(e) = decoded {
        if failure_details_enabled() {
            eprintln!(
                "[strata-dstorage] decompress failed: fmt={format} uncompressed={uncompressed} hr=0x{:08x}",
                e as u32
            );
        }
        return e;
    }
    if cancellation.is_cancelled() {
        return E_ABORT;
    }
    let res = land_tracked(destination, out_slice, &cancellation);
    late::served(late::From::Decoded, out_slice.len(), began);
    if res != S_OK && failure_details_enabled() {
        eprintln!(
            "[strata-dstorage] land_request failed: bytes={} hr=0x{:08x}",
            out_slice.len(),
            res as u32
        );
    }
    if res == S_OK {
        if let Some((ref fid, store_key)) = disk_lookup {
            let owned = out_slice.to_vec();
            dstorage_store::enqueue_store(fid, store_key, owned.clone());
            if let Some(key) = cache_key {
                shared_block_cache().insert(key, owned);
            }
        } else if let Some(key) = cache_key {
            shared_block_cache().insert(key, out_slice.to_vec());
        }
    }
    res
}

/// Writes `bytes` to title memory as a finished request does.
///
/// # Safety
///
/// `dst..dst + bytes.len()` is committed memory of the title's.
#[doc(hidden)]
pub unsafe fn land_bytes(dst: *mut u8, bytes: &[u8]) {
    // SAFETY: as the caller says.
    unsafe { copy_with_ro_fallback(bytes.as_ptr(), dst, bytes.len()) }
}

/// Copies `src` into `dst`, lifting the protection of pages the title itself
/// made read-only.
///
/// A page `tex_watch` made read-only is opened there instead: with its
/// protection lifted here the write made no fault, and neither the texture
/// cache nor the card's copy of the block was told of the new data (G280).
unsafe fn copy_with_ro_fallback(src: *const u8, dst: *mut u8, len: usize) {
    strata_gpu::watch::note("ds land", dst as u64, len as u64);
    if len == 0 {
        return;
    }
    // One watched again from here on faults like any other.
    crate::tex_watch::open(dst as u64, len as u64, false);
    const BLOCK: usize = 0x1_0000;
    let mut at = 0;
    while at < len {
        let to = dst as usize + at;
        let n = (BLOCK - to % BLOCK).min(len - at);
        let lifted = crate::tex_watch::lift_read_only(to as u64, n as u64);
        // SAFETY: as the caller says; `at + n <= len`.
        unsafe { std::ptr::copy_nonoverlapping(src.add(at), dst.add(at), n) };
        if let Some(old) = lifted {
            crate::tex_watch::restore_read_only(to as u64, n as u64, old);
            crate::tex_watch::gpu_wrote(to as u64, n as u64);
        }
        at += n;
    }
}

type BlockKey = (u64, u64, u32, u8, u32);

/// Decoded blocks kept in memory (`min(1536 MiB, free RAM / 16)`, or
/// `STRATA_DSTORAGE_CACHE_MB`), for data the camera asks for again.
///
/// Split over [`BLOCK_SHARDS`] locks, and a hit is copied with none held: with
/// one lock held for the copy, eight workers took turns at it.
struct DecodedBlocks {
    shards: [Mutex<BlockShard>; BLOCK_SHARDS],
    /// The most each shard may hold with memory to spare.
    each: usize,
}

/// The share of a `most` bytes large block cache kept with `free` bytes of the
/// PC's memory free: all of it from 4 GiB on, a sixteenth from 2 GiB down.
fn blocks_kept(most: usize, free: u64) -> usize {
    const ALL: u64 = 4 << 30;
    const LEAST: u64 = 2 << 30;
    let over = free.clamp(LEAST, ALL) - LEAST;
    let part = (most as u64 / 1024 * (over >> 21)) as usize;
    part.clamp(most / 16, most)
}

/// Last free physical RAM reported by the present loop (`u64::MAX` until known).
static LAST_FREE_RAM: AtomicU64 = AtomicU64::new(u64::MAX);

/// The decoded blocks give way when the PC runs short of memory (`free` bytes
/// left): they only save reading and unpacking a block again. Freed on a thread
/// of their own, the caller being the title's present.
pub(crate) fn blocks_follow_memory(free: u64) {
    LAST_FREE_RAM.store(free, Ordering::Relaxed);
    shared_file_read_gate().on_memory_pressure(free);
    let cache = shared_block_cache();
    let keep = blocks_kept(cache.each, free);
    let mut over = 0;
    for shard in &cache.shards {
        let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
        shard.max_bytes = keep;
        over += shard.used_bytes.saturating_sub(keep);
    }
    if over < 32 << 20 {
        return;
    }
    static AT_IT: AtomicBool = AtomicBool::new(false);
    if AT_IT.swap(true, Ordering::AcqRel) {
        return;
    }
    let started = std::thread::Builder::new()
        .name("strata-block-trim".into())
        .spawn(move || {
            for shard in &cache.shards {
                let freed = shard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .make_room(keep);
                drop(freed);
            }
            AT_IT.store(false, Ordering::Release);
        });
    if started.is_err() {
        AT_IT.store(false, Ordering::Release);
    }
}

const BLOCK_SHARDS: usize = 16;

/// Lets blocks go in the order they came, passing over once each one served
/// since the last pass.
struct BlockShard {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<BlockKey, (Arc<Vec<u8>>, bool)>,
    order: VecDeque<BlockKey>,
}

impl BlockShard {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &BlockKey) -> Option<Arc<Vec<u8>>> {
        let (data, served) = self.entries.get_mut(key)?;
        *served = true;
        Some(Arc::clone(data))
    }

    fn insert(&mut self, key: BlockKey, data: Vec<u8>) {
        if data.is_empty() || data.len() > self.max_bytes || self.entries.contains_key(&key) {
            return;
        }
        drop(self.make_room(self.max_bytes - data.len()));
        self.used_bytes += data.len();
        self.entries.insert(key, (Arc::new(data), false));
        self.order.push_back(key);
    }

    /// Lets blocks go until `keep` bytes are left, and gives them back: the
    /// caller frees them, with no lock held where it can.
    fn make_room(&mut self, keep: usize) -> Vec<Arc<Vec<u8>>> {
        let mut freed = Vec::new();
        while self.used_bytes > keep {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            match self.entries.get_mut(&oldest) {
                Some((_, served)) if *served => {
                    *served = false;
                    self.order.push_back(oldest);
                }
                Some(_) => {
                    if let Some((gone, _)) = self.entries.remove(&oldest) {
                        self.used_bytes -= gone.len();
                        freed.push(gone);
                    }
                }
                None => {}
            }
        }
        freed
    }
}

impl DecodedBlocks {
    fn from_env() -> Self {
        let mb = crate::envx::var("STRATA_DSTORAGE_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                strata_gpu::residency::os_memory_status()
                    .map_or(512, |(avail_phys, _)| ((avail_phys / 16) >> 20) as usize)
                    .clamp(64, 1536)
            })
            .min(1536);
        let each = (mb << 20) / BLOCK_SHARDS;
        Self {
            shards: std::array::from_fn(|_| Mutex::new(BlockShard::new(each))),
            each,
        }
    }

    fn shard(&self, key: &BlockKey) -> std::sync::MutexGuard<'_, BlockShard> {
        let mixed =
            (key.1 ^ key.0.rotate_left(40) ^ u64::from(key.4)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.shards[(mixed >> 60) as usize % BLOCK_SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn get(&self, key: &BlockKey) -> Option<Arc<Vec<u8>>> {
        self.shard(key).get(key)
    }

    fn insert(&self, key: BlockKey, data: Vec<u8>) {
        self.shard(&key).insert(key, data);
    }
}

/// Whether bounded DirectStorage failure diagnostics (`STRATA_DSTORAGE_FAILURE_DETAILS`)
/// are enabled for local debugging (cached in `OnceLock`).
pub fn failure_details_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::envx::var("STRATA_DSTORAGE_FAILURE_DETAILS").is_ok_and(|v| v == "1"))
}

fn land_tracked(
    mut destination: Destination,
    out: &[u8],
    cancellation: &RequestCancellation,
) -> i32 {
    if let Destination::PageList(list @ PageDestinationList::OwnedPfns { .. }) = &destination {
        let aliases = pfn_aliases(list);
        // SAFETY: OwnedPfns has no borrowed title array.
        match unsafe { list.resolve_destination() } {
            Ok(resolved) => {
                cancellation.register_ranges(aliases);
                cancellation.register_ranges(resolved.known_ranges());
                destination = resolved;
            }
            Err(hr) => return hr,
        }
    }
    land_request(destination, out)
}

fn land_request(destination: Destination, out: &[u8]) -> i32 {
    unsafe {
        match destination {
            Destination::Memory(p, n) => {
                if out.len() > n as usize || (p == 0 && !out.is_empty()) {
                    return E_INVALIDARG;
                }
                copy_with_ro_fallback(out.as_ptr(), p as *mut u8, out.len());
            }
            Destination::Host(p, n) => {
                if out.len() as u64 > n {
                    return E_INVALIDARG;
                }
                copy_with_ro_fallback(out.as_ptr(), p as *mut u8, out.len());
            }
            Destination::Rows(rows) => {
                let mut at = 0usize;
                for (dst, len) in rows {
                    if at + len > out.len() {
                        return E_FAIL;
                    }
                    for to in crate::phys_home::redirect(dst, len, |p| {
                        crate::thunks::xmem_pfn_views(p)
                            .into_iter()
                            .take(1)
                            .collect()
                    }) {
                        copy_with_ro_fallback(out.as_ptr().add(at), to as *mut u8, len);
                    }
                    at += len;
                }
            }
            Destination::Mirrored(rows, mirrors) => {
                let hr = land_request(Destination::Rows(rows), out);
                if hr != S_OK {
                    return hr;
                }
                for (dst, at, len) in mirrors {
                    if at + len > out.len() {
                        return E_FAIL;
                    }
                    copy_with_ro_fallback(out.as_ptr().add(at), dst as *mut u8, len);
                }
            }
            Destination::PageList(list) => {
                if matches!(
                    list,
                    PageDestinationList::Pfns { .. } | PageDestinationList::OwnedPfns { .. }
                ) {
                    let dest = match list.resolve_destination() {
                        Ok(d) => d,
                        Err(hr) => return hr,
                    };
                    return land_request(dest, out);
                }
                let (pages, page_size) = list.resolve_pages();
                if page_size == 0 {
                    return E_INVALIDARG;
                }
                // Every byte needs a page: too few or null pages fail the
                // request before anything lands.
                let needed = out.len().div_ceil(page_size);
                if pages.len() < needed || pages[..needed].contains(&0) {
                    return E_INVALIDARG;
                }
                for (i, dst) in pages[..needed].iter().enumerate() {
                    let at = i * page_size;
                    let chunk = (out.len() - at).min(page_size);
                    copy_with_ro_fallback(out.as_ptr().add(at), *dst as *mut u8, chunk);
                }
            }
        }
    }
    S_OK
}

unsafe fn release_com(p: *mut c_void) {
    unsafe {
        let vt = *(p as *const *const Slot);
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute((*vt.add(2)).0);
        f(p);
    }
}

unsafe fn add_ref_com(p: *mut c_void) {
    unsafe {
        let vt = *(p as *const *const Slot);
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute((*vt.add(1)).0);
        f(p);
    }
}

fn queue<'a>(this: *mut c_void) -> &'a QueueInner {
    // SAFETY: called from this queue's own vtable.
    &unsafe { com::<QueueInner>(this) }.inner
}

/// Resolves a request's destination into host addresses now (the resource
/// may be released before the worker runs; its memory is title memory).
unsafe fn destination(r: &Request) -> Result<Destination, i32> {
    let ty = ((r.options >> 9) & 0x7f) as u32;
    let d = r.destination;
    let res = |p: u64| unsafe {
        (p != 0).then(|| &(*(p as *const crate::d3d12_abi::Com<ResourceInner>)).inner)
    };
    Ok(match ty {
        0 => Destination::Memory(d[0] as usize, d[1] as u32),
        1 => {
            // BUFFER: resource, offset, size.
            let rs = res(d[0]).ok_or(E_INVALIDARG)?;
            Destination::Host((rs.mem.host + d[1]) as usize, d[2] & 0xffff_ffff)
        }
        2 | 3 => {
            // TEXTURE_REGION (resource, subresource, box) or
            // MULTIPLE_SUBRESOURCES (resource, first subresource): the source
            // is in GetCopyableFootprints layout, rows copied into the
            // resource's own layout.
            let rs = res(d[0]).ok_or(E_INVALIDARG)?;
            let t = crate::d3d12_types::TextureLayout::of(&rs.desc);
            let count = t.mips * if t.is_3d { 1 } else { t.depth_or_layers };
            let first = u32::try_from(d[1]).map_err(|_| E_INVALIDARG)?;
            if first >= count {
                return Err(E_INVALIDARG);
            }
            let subs = if ty == 2 { 1 } else { count - first };
            let mut rows = Vec::new();
            let mut fps =
                vec![crate::d3d12_types::PlacedSubresourceFootprint::default(); subs as usize];
            crate::d3d12_types::copyable_footprints(
                &rs.desc,
                first,
                subs,
                0,
                Some(&mut fps),
                None,
                None,
            );
            for (i, fp) in fps.iter().enumerate() {
                let (m, s) = t.subresource(first + i as u32);
                let row_bytes = (fp.footprint.width.div_ceil(t.block) * t.bytes) as usize;
                let n_rows = fp.footprint.height.div_ceil(t.block);
                let slices = if t.is_3d { t.slices(m) } else { 1 };
                let surface =
                    crate::d3d12_types::texture_surface(&rs.desc, rs.mem.host, first + i as u32);
                if surface.tiling.is_some() {
                    let at = surface.locator().ok_or(E_INVALIDARG)?;
                    for z in 0..slices {
                        for y in 0..n_rows {
                            for x in 0..fp.footprint.width.div_ceil(t.block) {
                                let dst = at(x, y, z).ok_or(E_INVALIDARG)?;
                                rows.push((dst as usize, t.bytes as usize));
                            }
                        }
                    }
                    continue;
                }
                for z in 0..slices {
                    let slice = if t.is_3d { z } else { s };
                    for y in 0..n_rows {
                        let dst = rs.mem.host + t.offset(m, slice) + u64::from(y) * t.row_pitch(m);
                        rows.push((dst as usize, row_bytes));
                    }
                }
            }
            Destination::Rows(rows)
        }
        4 => {
            // TILES: resource, tiled_region_start_coordinate, tile_region_size.
            let rs = res(d[0]).ok_or(E_INVALIDARG)?;
            // Only a region starting at tile (0, 0, 0) of subresource 0 is
            // mapped; other start coordinates need the resource's tiling and
            // are reported unsupported instead of landing at tile 0.
            if d[1] != 0 || d[2] != 0 {
                return Err(E_NOTIMPL);
            }
            let tiles = d[3] & 0xffff_ffff;
            if tiles == 0 {
                return Err(E_INVALIDARG);
            }
            Destination::Host(rs.mem.host as usize, tiles.saturating_mul(65_536))
        }
        _ => return Err(E_NOTIMPL),
    })
}

unsafe extern "win64" fn q_enqueue_request(this: *mut c_void, req: *const Request) {
    let q = queue(this);
    if req.is_null() {
        q.batch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Op::Error(E_INVALIDARG));
        return;
    }
    let r = unsafe { *req };
    let format = (r.options & 0xff) as u8;
    if format != COMPRESSION_NONE && r.uncompressed_size == 0 {
        q.batch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Op::Error(E_INVALIDARG));
        return;
    }
    let source = if (r.options >> 8) & 1 == 0 {
        if r.source[0] == 0 {
            q.batch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Op::Error(E_INVALIDARG));
            return;
        }
        let f = unsafe { com::<Arc<FileInner>>(r.source[0] as *mut c_void) };
        Source::File(Arc::clone(&f.inner), r.source[1], r.source[2] as u32)
    } else {
        if r.source[0] == 0 && r.source[1] != 0 {
            q.batch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Op::Error(E_INVALIDARG));
            return;
        }
        Source::Memory(r.source[0] as usize, r.source[1] as u32)
    };
    let destination = match unsafe { destination(&r) } {
        Ok(d) => d,
        Err(hr) => {
            crate::crash::log_line("DirectStorage: unsupported destination type");
            q.batch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Op::Error(hr));
            return;
        }
    };
    push_request(
        q,
        source,
        format,
        r.uncompressed_size,
        0,
        destination,
        r.cancellation_tag,
        Vec::new(),
    );
}

/// Queues a validated request, registering it for `CancelRequestsWithTag`.
fn push_request(
    q: &QueueInner,
    source: Source,
    format: u8,
    uncompressed: u32,
    intermediate: u32,
    destination: Destination,
    tag: u64,
    aliases: Vec<(usize, usize)>,
) {
    let dest = destination.known_ranges();
    let cancellation = Arc::new(RequestCancellation {
        tag,
        cancelled: AtomicBool::new(false),
        dest: Mutex::new(Vec::new()),
    });
    cancellation.register_ranges(dest);
    cancellation.register_ranges(aliases);
    match &destination {
        Destination::Memory(p, n) => {
            strata_gpu::watch::note("ds enqueue", *p as u64, u64::from(*n))
        }
        Destination::Host(p, n) => strata_gpu::watch::note("ds enqueue", *p as u64, *n),
        _ => {}
    }
    let mut batch = q.batch.lock().unwrap_or_else(|e| e.into_inner());
    let mut requests = q.requests.lock().unwrap_or_else(|e| e.into_inner());
    requests.retain(|request| request.strong_count() != 0);
    requests.push(Arc::downgrade(&cancellation));
    batch.push(Op::Request {
        source,
        format,
        uncompressed,
        intermediate,
        destination,
        cancellation,
    });
}

/// `RetrieveErrorRecord(DSTORAGE_ERROR_RECORD*)`: zeroes the `0x290`-byte
/// error record and sets `FirstFailure.CommandType = 0xFFFF_FFFF` (none).
unsafe extern "win64" fn q_retrieve_error_record(_this: *mut c_void, out: *mut u32) {
    if !out.is_null() {
        const DSTORAGE_ERROR_RECORD_BYTES: usize = 0x290;
        // SAFETY: caller provides a writable `DSTORAGE_ERROR_RECORD` buffer.
        unsafe {
            std::ptr::write_bytes(out as *mut u8, 0, DSTORAGE_ERROR_RECORD_BYTES);
            // Offset 8 = `FirstFailure.CommandType` (`DSTORAGE_COMMAND_TYPE_NONE = -1`).
            out.add(2).write_unaligned(u32::MAX);
        }
    }
}

unsafe extern "win64" fn q_enqueue_status(this: *mut c_void, status: *mut c_void, index: u32) {
    if status.is_null() {
        return;
    }
    let s = unsafe { com::<Arc<StatusInner>>(status) };
    if let Some(e) = s.inner.entries.get(index as usize) {
        if let Some(p) = s.inner.polled.get(index as usize) {
            p.store(false, Ordering::Relaxed);
        }
        e.store(E_PENDING, Ordering::Release);
    }
    queue(this)
        .batch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Op::Status(Arc::clone(&s.inner), index));
}

unsafe extern "win64" fn q_enqueue_signal(this: *mut c_void, fence: *mut c_void, value: u64) {
    if fence.is_null() {
        return;
    }
    unsafe { add_ref_com(fence) };
    queue(this)
        .batch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Op::Signal(FenceRef(fence as usize), value));
}

unsafe extern "win64" fn q_enqueue_set_event(this: *mut c_void, event: *mut c_void) {
    queue(this)
        .batch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Op::Event(event as usize));
}

unsafe extern "win64" fn q_submit(this: *mut c_void) {
    let q = queue(this);
    let mut batch = q.batch.lock().unwrap_or_else(|e| e.into_inner());
    if batch.is_empty() {
        return;
    }
    let ops = std::mem::take(&mut *batch);
    drop(batch);
    strata_gpu::watch::event("ds submit", q.lane_id, ops.len() as u64);
    xs::trace_pages_submit();
    if q.closed.load(Ordering::Acquire) {
        abort_batch(ops);
        return;
    }
    submit_to_scheduler(q, ops);
}

fn submit_to_scheduler(q: &QueueInner, mut ops: Vec<Op>) {
    // Physical-page arrays are read now: the title writes them between
    // enqueue and submit, and may reuse them before the request lands.
    for op in &mut ops {
        if let Op::Request {
            destination,
            cancellation,
            uncompressed,
            source,
            ..
        } = op
        {
            // SAFETY: title-owned arrays are valid through submit.
            let bytes = if *uncompressed == 0 {
                match source {
                    Source::File(_, _, n) | Source::Memory(_, n) => *n,
                }
            } else {
                *uncompressed
            };
            match unsafe { snapshot_submit_destination(destination, bytes) } {
                Ok(Some(aliases)) => {
                    cancellation.register_ranges(aliases);
                    cancellation.register_ranges(destination.known_ranges());
                }
                Ok(None) => {}
                Err(hr) => *op = Op::Error(hr),
            }
        }
    }
    let sched = scheduler();
    let mut deferred = Vec::new();
    let added_reads = {
        let mut lanes = sched.lanes.lock().unwrap_or_else(|e| e.into_inner());
        let added = lanes.submit_batch(q.lane_id, ops, Arc::clone(&q.idle), &mut deferred);
        lanes.tell_waiting();
        added
    };
    late::look();
    if added_reads {
        sched.work.notify_all();
    }
    if !deferred.is_empty() {
        run_deferred_barriers(deferred);
    }
}

/// Snapshot deferred title-owned arrays before submit returns. Unresolved PFNs
/// retain their values and remain conservative scheduler destinations.
unsafe fn snapshot_submit_destination(
    destination: &mut Destination,
    bytes: u32,
) -> Result<Option<Vec<(usize, usize)>>, i32> {
    let Destination::PageList(list) = destination else {
        return Ok(None);
    };
    match list {
        PageDestinationList::Pfns { .. } => {
            let owned = unsafe { list.snapshot_pfns()? };
            let aliases = pfn_aliases(&owned);
            *destination = match unsafe { owned.resolve_destination() } {
                Ok(resolved) => resolved,
                Err(_) => Destination::PageList(owned),
            };
            Ok(Some(aliases))
        }
        PageDestinationList::Deferred {
            list_ptr,
            count,
            page_size,
        } => {
            if *list_ptr == 0 || *page_size == 0 {
                return Err(E_INVALIDARG);
            }
            let need = (bytes as usize).div_ceil(*page_size);
            // Bound guest-controlled arrays, including malformed tiny page sizes.
            if need > *count || need > (1 << 20) {
                return Err(E_INVALIDARG);
            }
            let pages =
                unsafe { std::slice::from_raw_parts(*list_ptr as *const usize, need) }.to_vec();
            *list = PageDestinationList::Snapshot {
                pages,
                page_size: *page_size,
            };
            Ok(Some(Vec::new()))
        }
        _ => Ok(None),
    }
}

/// Snapshot currently mapped guest aliases without copying to shared mappings.
fn pfn_aliases(list: &PageDestinationList) -> Vec<(usize, usize)> {
    pfn_aliases_with(list, crate::thunks::xmem_pfn_views)
}

fn pfn_aliases_with(
    list: &PageDestinationList,
    views: impl Fn(u64) -> Vec<u64>,
) -> Vec<(usize, usize)> {
    let PageDestinationList::OwnedPfns {
        pages, first, size, ..
    } = list
    else {
        return Vec::new();
    };
    if *first >= 65536 {
        return Vec::new();
    }
    let mut left = u64::from(*size);
    let mut ranges = Vec::new();
    for (i, &pfn) in pages.iter().enumerate() {
        if left == 0 {
            break;
        }
        let offset = if i == 0 { *first } else { 0 };
        let len = (65536 - offset).min(left);
        ranges.extend(
            views(pfn)
                .into_iter()
                .map(|v| ((v + offset) as usize, len as usize)),
        );
        left -= len;
    }
    ranges
}

unsafe extern "win64" fn q_cancel(this: *mut c_void, mask: u64, value: u64) {
    queue(this)
        .requests
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|request| {
            let Some(request) = request.upgrade() else {
                return false;
            };
            if request.tag & mask == value {
                request.cancelled.store(true, Ordering::Release);
            }
            true
        });
}

unsafe extern "win64" fn q_close(this: *mut c_void) {
    let q = queue(this);
    let ops = std::mem::take(&mut *q.batch.lock().unwrap_or_else(|e| e.into_inner()));
    let was_closed = q.closed.swap(true, Ordering::AcqRel);
    if !ops.is_empty() {
        if was_closed {
            abort_batch(ops);
        } else {
            submit_to_scheduler(q, ops);
        }
    }
}

unsafe extern "win64" fn q_get_error_event(_this: *mut c_void) -> *mut c_void {
    std::ptr::null_mut()
}

/// `Query(DSTORAGE_QUEUE_INFO*)`: the desc, empty slots, auto-submit count.
unsafe extern "win64" fn q_query(this: *mut c_void, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let q = queue(this);
    unsafe {
        std::ptr::copy_nonoverlapping(q.desc.as_ptr() as *const u8, out, 32);
        (out.add(32) as *mut u16).write_unaligned(u16::MAX);
        (out.add(34) as *mut u16).write_unaligned(u16::MAX);
    }
}

// `IDStorageQueue` (dstorage.h): ... GetErrorEvent, RetrieveErrorRecord,
// Query; `IDStorageQueue1` adds EnqueueSetEvent. The console
// `IDStorageQueueX`/`X1` use the same order (see `xs`). Slots past this table
// are guarded.
static QUEUE_VTABLE: [Slot; 20] = guarded_vtable!(3, [
    Slot(qi as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<QueueInner> as *const ()),
    Slot(q_enqueue_request as *const ()),
    Slot(q_enqueue_status as *const ()),
    Slot(q_enqueue_signal as *const ()),
    Slot(q_submit as *const ()),
    Slot(q_cancel as *const ()),
    Slot(q_close as *const ()),
    Slot(q_get_error_event as *const ()),
    Slot(q_retrieve_error_record as *const ()),
    Slot(q_query as *const ()),
    Slot(q_enqueue_set_event as *const ()),
], guards: [13, 14, 15, 16, 17, 18, 19]);

impl QueueInner {
    /// Blocks until every submitted batch has completed (tests and shutdown).
    pub fn wait_idle(&self, submitted: u64) {
        let (m, cv) = &*self.idle;
        let mut done = m.lock().unwrap_or_else(|e| e.into_inner());
        while *done < submitted {
            done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

// ============================================================================
// Factory
// ============================================================================

pub struct FactoryInner {
    pub vfs: Vfs,
}

pub type DStorageFactory = Com<FactoryInner>;

unsafe extern "win64" fn f_create_queue(
    _this: *mut c_void,
    desc: *const [u64; 4],
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::null_mut() };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { *desc };
    if !queue_desc_valid(&d) {
        return E_INVALIDARG;
    }
    let Some(inner) = new_queue_inner(d) else {
        return E_FAIL;
    };
    unsafe { *out = boxed_as(&QUEUE_VTABLE, read_iid(riid), inner) };
    S_OK
}

/// `DSTORAGE_QUEUE_DESC` (`SourceType` @0, `Capacity` @4): the source type is
/// file (0) or memory (1) and the capacity at most `DSTORAGE_MAX_QUEUE_CAPACITY`.
fn queue_desc_valid(d: &[u64; 4]) -> bool {
    let source_type = d[0] as u32;
    let capacity = (d[0] >> 32) as u16;
    source_type <= 1 && capacity <= 0x2000
}

/// Registers a queue lane in the shared DirectStorage worker pool.
fn new_queue_inner(desc: [u64; 4]) -> Option<QueueInner> {
    // Priority is i8 in DSTORAGE_QUEUE_DESC (low=-1, normal=0, high=1, realtime=2).
    let prio = ((desc[0] >> 48) as i8).clamp(-1, 1);
    let class = (prio + 1) as usize;
    let sched = scheduler();
    let lane_id = {
        let mut lanes = sched.lanes.lock().unwrap_or_else(|e| e.into_inner());
        let id = lanes.next_id;
        lanes.next_id += 1;
        lanes.lanes.insert(id, Lane::new(class));
        id
    };
    Some(QueueInner {
        lane_id,
        closed: AtomicBool::new(false),
        batch: Mutex::new(Vec::new()),
        requests: Mutex::new(Vec::new()),
        idle: Arc::new((Mutex::new(0u64), Condvar::new())),
        desc,
    })
}

fn wide(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let mut n = 0;
    unsafe {
        while *p.add(n) != 0 && n < 32768 {
            n += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
    }
}

unsafe extern "win64" fn f_open_file(
    this: *mut c_void,
    path: *const u16,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { open_file_as(this, path, riid, out, &FILE_VTABLE) }
}

/// `OpenFile` through the factory's VFS, returning an object with `vtable`.
unsafe fn open_file_as(
    this: *mut c_void,
    path: *const u16,
    riid: *const c_void,
    out: *mut *mut c_void,
    vtable: &'static [Slot],
) -> i32 {
    if out.is_null() || path.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::null_mut() };
    let console = wide(path);
    let vfs = &unsafe { com::<FactoryInner>(this) }.inner.vfs;
    let host = match vfs.rewrite_for(&console, Intent::Read) {
        Some(host) => host,
        // A mounted path that cannot be translated (outside the mount) must
        // not fall through to the host path of the same name.
        None if vfs.is_mounted(&console) => return E_ACCESSDENIED,
        None => PathBuf::from(&console),
    };
    match File::open(&host) {
        Ok(f) => {
            let store_id = FileId::of(&host, &f);
            let readers = match File::open(&host).or_else(|_| f.try_clone()) {
                Ok(r) => Some(vec![r]),
                Err(_) => Some(Vec::new()),
            };
            let inner = Arc::new(FileInner {
                id: NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed),
                path: host,
                file: Mutex::new(Some(f)),
                readers: Mutex::new(readers),
                store_id,
            });
            unsafe { *out = boxed_as(vtable, read_iid(riid), inner) };
            S_OK
        }
        Err(e) => match e.raw_os_error() {
            Some(code @ (2 | 3)) => {
                crate::files::note_missing_path(&console, code as u32);
                ERROR_FILE_NOT_FOUND
            }
            // HRESULT_FROM_WIN32 of the host's error, not a blanket not-found.
            Some(code) if code > 0 => (0x8007_0000u32 | (code as u32 & 0xFFFF)) as i32,
            _ => ERROR_FILE_NOT_FOUND,
        },
    }
}

unsafe extern "win64" fn f_create_status_array(
    _this: *mut c_void,
    capacity: u32,
    _name: *const u8,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { create_status_array_as(capacity, riid, out, &STATUS_VTABLE) }
}

unsafe fn create_status_array_as(
    capacity: u32,
    riid: *const c_void,
    out: *mut *mut c_void,
    vtable: &'static [Slot],
) -> i32 {
    if out.is_null() || capacity == 0 {
        return E_INVALIDARG;
    }
    // The capacity is title-supplied: an unsatisfiable size fails cleanly
    // instead of aborting the process on allocation.
    let Some(inner) = StatusInner::new(capacity as usize) else {
        unsafe { *out = std::ptr::null_mut() };
        return E_OUTOFMEMORY;
    };
    let inner = Arc::new(inner);
    unsafe { *out = boxed_as(vtable, read_iid(riid), inner) };
    S_OK
}

unsafe extern "win64" fn f_void(_this: *mut c_void, _x: u32) {}

unsafe extern "win64" fn f_ok(_this: *mut c_void, _x: u32) -> i32 {
    S_OK
}

static FACTORY_VTABLE: [Slot; 16] = guarded_vtable!(0, [
    Slot(qi as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<FactoryInner> as *const ()),
    Slot(f_create_queue as *const ()),
    Slot(f_open_file as *const ()),
    Slot(f_create_status_array as *const ()),
    Slot(f_void as *const ()), // SetDebugFlags
    Slot(f_ok as *const ()),   // SetStagingBufferSize
], guards: [8, 9, 10, 11, 12, 13, 14, 15]);

impl Com<FactoryInner> {
    /// A factory with no recorded interface id (`QueryInterface` serves only
    /// `IUnknown`).
    pub fn new_boxed(vfs: Vfs) -> *mut c_void {
        boxed(&FACTORY_VTABLE, FactoryInner { vfs })
    }

    /// A factory created for `riid`, the id passed to `DStorageGetFactory`.
    ///
    /// # Safety
    /// `riid` is null or points at 16 readable bytes.
    pub unsafe fn new_boxed_for(vfs: Vfs, riid: *const c_void) -> *mut c_void {
        boxed_as(
            &FACTORY_VTABLE,
            unsafe { read_iid(riid) },
            FactoryInner { vfs },
        )
    }
}

/// `DStorageGetFactory(REFIID, void**)` with argument checks: a null output
/// is `E_INVALIDARG` rather than a silent success. The factory records
/// `riid` for `QueryInterface`.
///
/// # Safety
/// `riid` is null or points at an IID; `out` is null or writable.
pub unsafe extern "win64" fn get_factory(riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let vfs = crate::vfs::global()
        .read()
        .map(|v| v.clone())
        .unwrap_or_default();
    unsafe { *out = DStorageFactory::new_boxed_for(vfs, riid) };
    S_OK
}

pub mod xs;

const DEFAULT_ADAPTIVE_FILE_READS: usize = 8;
const READ_STRESS_SINGLE_US: u64 = 25_000;
const READ_STRESS_EWMA_US: u64 = 15_000;
const READ_HEALTHY_SINGLE_US: u64 = 6_000;
const READ_HEALTHY_EWMA_US: u64 = 8_000;
const READ_SLOW_MIB_S: u64 = 80;
const READ_HEALTHY_STREAK_FOR_RAMP: u32 = 32;
const RAM_PRESSURE_LOW_BYTES: u64 = 4 << 30;
const RAM_PRESSURE_CRITICAL_BYTES: u64 = 2 << 30;

struct FileReadGateState {
    in_flight: usize,
    limit: usize,
    max_limit: usize,
    adaptive: bool,
    ewma_us: u64,
    ewma_mib_s: u64,
    healthy_streak: u32,
}

/// Concurrency limiter for DirectStorage archive file reads.
///
/// Supports both fixed caps (`FileReadGate::new`) and dynamic latency /
/// throughput / memory-pressure AIMD throttling (`FileReadGate::adaptive`).
pub struct FileReadGate {
    enabled: bool,
    state: Mutex<FileReadGateState>,
    cv: Condvar,
}

pub struct FileReadPermit<'a> {
    gate: Option<&'a FileReadGate>,
}

impl Drop for FileReadPermit<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.gate {
            let mut st = gate.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight = st.in_flight.saturating_sub(1);
            gate.cv.notify_one();
        }
    }
}

fn shared_file_read_gate() -> &'static FileReadGate {
    static GATE: OnceLock<FileReadGate> = OnceLock::new();
    GATE.get_or_init(|| {
        let cap = DirectStorageTuning::cached()
            .max_concurrent_file_reads
            .unwrap_or(DEFAULT_ADAPTIVE_FILE_READS)
            .max(1);
        FileReadGate::adaptive(cap)
    })
}

fn memory_pressure_cap(free_ram_bytes: u64, max_limit: usize) -> usize {
    if free_ram_bytes < RAM_PRESSURE_CRITICAL_BYTES {
        1
    } else if free_ram_bytes < RAM_PRESSURE_LOW_BYTES {
        2.min(max_limit)
    } else {
        max_limit
    }
}

impl FileReadGate {
    pub fn new(limit: Option<usize>) -> Self {
        let cap = limit.filter(|&n| n > 0);
        Self {
            enabled: cap.is_some(),
            state: Mutex::new(FileReadGateState {
                in_flight: 0,
                limit: cap.unwrap_or(0),
                max_limit: cap.unwrap_or(0),
                adaptive: false,
                ewma_us: 0,
                ewma_mib_s: 0,
                healthy_streak: 0,
            }),
            cv: Condvar::new(),
        }
    }

    /// Creates an adaptive gate that starts at `max_limit` and dynamically
    /// backs off on high disk read latency, low throughput, or low free RAM.
    pub fn adaptive(max_limit: usize) -> Self {
        let cap = max_limit.max(1);
        Self {
            enabled: true,
            state: Mutex::new(FileReadGateState {
                in_flight: 0,
                limit: cap,
                max_limit: cap,
                adaptive: true,
                ewma_us: 0,
                ewma_mib_s: 0,
                healthy_streak: 0,
            }),
            cv: Condvar::new(),
        }
    }

    /// Current dynamic concurrency limit (0 if disabled).
    pub fn current_limit(&self) -> usize {
        if !self.enabled {
            return 0;
        }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).limit
    }

    /// Acquires a permit, blocking if `limit` concurrent reads are already active.
    pub fn acquire(&self) -> FileReadPermit<'_> {
        if !self.enabled {
            return FileReadPermit { gate: None };
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.in_flight >= st.limit {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.in_flight += 1;
        FileReadPermit { gate: Some(self) }
    }

    /// Non-blocking permit acquisition.
    pub fn try_acquire(&self) -> Option<FileReadPermit<'_>> {
        if !self.enabled {
            return Some(FileReadPermit { gate: None });
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.in_flight >= st.limit {
            return None;
        }
        st.in_flight += 1;
        Some(FileReadPermit { gate: Some(self) })
    }

    /// Immediately trims concurrency when physical RAM runs low (paging active).
    pub fn on_memory_pressure(&self, free_ram_bytes: u64) {
        if !self.enabled {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.adaptive {
            return;
        }
        let cap = memory_pressure_cap(free_ram_bytes, st.max_limit);
        if st.limit > cap {
            st.limit = cap;
            st.healthy_streak = 0;
        }
    }

    /// Updates adaptive concurrency from a completed archive read.
    pub fn record_read(&self, elapsed_us: u64, bytes: usize, ok: bool, free_ram_bytes: u64) {
        if !self.enabled {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.adaptive {
            return;
        }

        st.ewma_us = if st.ewma_us == 0 {
            elapsed_us
        } else {
            (st.ewma_us * 7 + elapsed_us) / 8
        };

        let mut slow_throughput = false;
        if ok && bytes >= (64 << 10) && elapsed_us > 0 {
            // bytes / us == MB/s; scale to MiB/s (~bytes * 1_000_000 / 1_048_576 / elapsed_us).
            let mib_s = ((bytes as u128 * 1_000_000) / ((elapsed_us as u128) << 20)) as u64;
            st.ewma_mib_s = if st.ewma_mib_s == 0 {
                mib_s
            } else {
                (st.ewma_mib_s * 7 + mib_s) / 8
            };
            slow_throughput = mib_s < READ_SLOW_MIB_S && st.ewma_mib_s < READ_SLOW_MIB_S;
        }

        let ram_cap = memory_pressure_cap(free_ram_bytes, st.max_limit);
        let stressed = !ok
            || elapsed_us >= READ_STRESS_SINGLE_US
            || st.ewma_us >= READ_STRESS_EWMA_US
            || slow_throughput;

        if stressed {
            let next = if !ok { 1 } else { (st.limit / 2).max(1) };
            st.limit = next.min(ram_cap);
            st.healthy_streak = 0;
        } else if st.limit > ram_cap {
            st.limit = ram_cap;
            st.healthy_streak = 0;
        } else if elapsed_us <= READ_HEALTHY_SINGLE_US
            && st.ewma_us <= READ_HEALTHY_EWMA_US
            && st.limit < ram_cap
        {
            st.healthy_streak += 1;
            if st.healthy_streak >= READ_HEALTHY_STREAK_FOR_RAMP {
                st.limit = (st.limit + 1).min(ram_cap);
                st.healthy_streak = 0;
                self.cv.notify_one();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn f<T: Copy>(p: *mut c_void, slot: usize) -> T {
        unsafe {
            let vt = *(p as *const *const Slot);
            std::mem::transmute_copy(&(*vt.add(slot)).0)
        }
    }

    #[test]
    fn decoded_blocks_give_way_to_a_full_memory() {
        const GIB: u64 = 1 << 30;
        let most = 96 << 20;
        assert_eq!(blocks_kept(most, 9 * GIB), most);
        assert_eq!(blocks_kept(most, 3 * GIB), most / 2);
        assert_eq!(blocks_kept(most, GIB), most / 16);
        let mut shard = BlockShard::new(1000);
        for i in 0..10 {
            shard.insert((0, i, 0, 0, 0), vec![1; 100]);
        }
        assert!(shard.get(&(0, 0, 0, 0, 0)).is_some());
        assert_eq!(shard.make_room(300).len(), 7);
        assert_eq!(shard.used_bytes, 300);
        // The one served since outlived the others.
        assert!(shard.get(&(0, 0, 0, 0, 0)).is_some());
    }

    #[test]
    fn a_block_asked_for_again_outlives_newer_ones() {
        let key = |n: u64| (1, n, 0, 0x80, 4);
        let mut shard = BlockShard::new(8);
        shard.insert(key(0), vec![0; 4]);
        shard.insert(key(1), vec![1; 4]);
        assert!(shard.get(&key(0)).is_some());
        shard.insert(key(2), vec![2; 4]);
        assert!(shard.get(&key(0)).is_some());
        assert!(shard.get(&key(1)).is_none());
        assert!(shard.get(&key(2)).is_some());
        assert_eq!(shard.used_bytes, 8);
    }

    #[test]
    fn the_queue_nearest_its_next_answer_goes_first() {
        let request = |size: u32, dest: usize| Op::Request {
            source: Source::Memory(0x1000, size),
            format: COMPRESSION_NONE,
            uncompressed: size,
            intermediate: 0,
            destination: Destination::Memory(dest, size),
            cancellation: Arc::new(RequestCancellation {
                cancelled: AtomicBool::new(false),
                tag: 0,
                dest: Mutex::new(Vec::new()),
            }),
        };
        let mut lanes = Lanes {
            lanes: HashMap::from([(1, Lane::new(2)), (2, Lane::new(2))]),
            next_id: 3,
            next_seq: 1,
            staged: 0,
            staging: 1 << 30,
            starved: false,
            clock: [0; 3],
            now: 0,
            turns: [0; 3],
            active_workers: 0,
            draw_worker_cap: 2,
        };
        let idle = Arc::new((Mutex::new(0), Condvar::new()));
        let bulk = (0..8)
            .map(|i| request(1000, 0x10_0000 + i * 0x1000))
            .collect();
        let small = vec![request(10, 0x90_0000), Op::Event(0)];
        lanes.submit_batch(1, bulk, Arc::clone(&idle), &mut Vec::new());
        lanes.submit_batch(2, small, idle, &mut Vec::new());
        assert_eq!(lanes.lanes[&1].bytes_to_answer(), 8000);
        assert_eq!(lanes.lanes[&2].bytes_to_answer(), 10);
        let order: Vec<u64> = std::iter::from_fn(|| lanes.start().map(|j| j.lane)).collect();
        assert_eq!(order[0], 2);
        assert_eq!(order.len(), 9);
        assert_eq!(lanes.lanes[&1].bytes_to_answer(), 0);
    }

    #[test]
    fn a_ring_is_read_in_order_and_a_status_asked_for_goes_first() {
        let request = |dest: usize| Op::Request {
            source: Source::Memory(0x1000, 100),
            format: COMPRESSION_NONE,
            uncompressed: 100,
            intermediate: 0,
            destination: Destination::Memory(dest, 100),
            cancellation: Arc::new(RequestCancellation {
                cancelled: AtomicBool::new(false),
                tag: 0,
                dest: Mutex::new(Vec::new()),
            }),
        };
        let run = |asked: Option<u32>| -> Vec<u64> {
            let mut lanes = Lanes {
                lanes: (1..=3).map(|id| (id, Lane::new(2))).collect(),
                next_id: 4,
                next_seq: 1,
                staged: 0,
                staging: 1 << 30,
                starved: false,
                clock: [0; 3],
                now: 0,
                turns: [0; 3],
                active_workers: 0,
                draw_worker_cap: 2,
            };
            let status = Arc::new(StatusInner::new(4).unwrap());
            let idle = Arc::new((Mutex::new(0), Condvar::new()));
            // Lane 1 has the most to read, and came first.
            for (lane, reads) in [(1u64, 6usize), (2, 2), (3, 1)] {
                let mut batch: Vec<Op> = (0..reads)
                    .map(|i| request((lane as usize) << 24 | i << 12))
                    .collect();
                batch.push(Op::Status(Arc::clone(&status), lane as u32));
                lanes.submit_batch(lane, batch, Arc::clone(&idle), &mut Vec::new());
            }
            if let Some(i) = asked {
                status.polled(i);
            }
            std::iter::from_fn(|| lanes.start().map(|j| j.lane)).collect()
        };
        assert_eq!(run(None), [1, 1, 1, 1, 1, 1, 2, 2, 3]);
        assert_eq!(run(Some(3)), [3, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert_eq!(run(Some(2)), [2, 2, 1, 1, 1, 1, 1, 1, 3]);
    }

    #[test]
    fn requests_complete_asynchronously_with_status_and_zlib() {
        let dir = std::env::temp_dir().join(format!("strata_ds_test_async_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let payload = b"STRATA_DIRECTSTORAGE_PAYLOAD_1234";
        std::fs::write(dir.join("chunk.bin"), payload).unwrap();
        // zlib stream of "hello hello hello" (stored block, adler32).
        let text = b"hello hello hello";
        let mut z = vec![
            0x78,
            0x01,
            0x01,
            text.len() as u8,
            0,
            !(text.len() as u8),
            0xff,
        ];
        z.extend_from_slice(text);
        let (mut a, mut b) = (1u32, 0u32);
        for &c in text {
            a = (a + u32::from(c)) % 65521;
            b = (b + a) % 65521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());

        let mut vfs = Vfs::new();
        vfs.mount('G', &dir);
        let factory = DStorageFactory::new_boxed(vfs);
        unsafe {
            let create_q: unsafe extern "win64" fn(
                *mut c_void,
                *const [u64; 4],
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(factory, 3);
            let open: unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(factory, 4);
            let status: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *const u8,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(factory, 5);
            let (mut q, mut file, mut st) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            assert_eq!(
                create_q(factory, &[0u64; 4], std::ptr::null(), &mut q),
                S_OK
            );
            let path: Vec<u16> = "G:\\chunk.bin".encode_utf16().chain([0]).collect();
            assert_eq!(
                open(factory, path.as_ptr(), std::ptr::null(), &mut file),
                S_OK
            );
            let missing: Vec<u16> = "G:\\nope.bin".encode_utf16().chain([0]).collect();
            let mut none = std::ptr::null_mut();
            assert_eq!(
                open(factory, missing.as_ptr(), std::ptr::null(), &mut none),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(
                status(factory, 2, std::ptr::null(), std::ptr::null(), &mut st),
                S_OK
            );

            let mut dst = vec![0u8; payload.len()];
            let mut dst2 = vec![0u8; text.len()];
            // File → memory, uncompressed.
            let mut r1 = Request {
                options: 0, // NONE, FILE, MEMORY
                source: [file as u64, 0, payload.len() as u64],
                destination: [dst.as_mut_ptr() as u64, dst.len() as u64, 0, 0, 0],
                uncompressed_size: payload.len() as u32,
                cancellation_tag: 0x14,
                name: std::ptr::null(),
            };
            // Memory → memory, zlib.
            let r2 = Request {
                options: u64::from(COMPRESSION_ZLIB) | (1 << 8),
                source: [z.as_ptr() as u64, z.len() as u64, 0],
                destination: [dst2.as_mut_ptr() as u64, dst2.len() as u64, 0, 0, 0],
                uncompressed_size: text.len() as u32,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            let enq: unsafe extern "win64" fn(*mut c_void, *const Request) = f(q, 3);
            let enq_status: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) = f(q, 4);
            let submit: unsafe extern "win64" fn(*mut c_void) = f(q, 6);
            let cancel: unsafe extern "win64" fn(*mut c_void, u64, u64) = f(q, 7);
            let is_complete: unsafe extern "win64" fn(*mut c_void, u32) -> u8 = f(st, 3);
            let hr: unsafe extern "win64" fn(*mut c_void, u32) -> i32 = f(st, 4);
            enq(q, &r1);
            enq_status(q, st, 0);
            enq(q, &r2);
            enq_status(q, st, 1);
            assert_eq!(is_complete(st, 0), 0, "pending until submitted");
            submit(q);
            (*(q as *const Com<QueueInner>)).inner.wait_idle(1);
            assert_eq!((is_complete(st, 0), hr(st, 0)), (1, S_OK));
            assert_eq!((is_complete(st, 1), hr(st, 1)), (1, S_OK));
            assert_eq!(&dst, payload);
            assert_eq!(&dst2, text);

            dst.fill(0);
            enq(q, &r1);
            cancel(q, 0xf0, 0x10);
            enq_status(q, st, 0);
            enq(q, &r1);
            enq_status(q, st, 1);
            submit(q);
            (*(q as *const Com<QueueInner>)).inner.wait_idle(2);
            assert_eq!((hr(st, 0), hr(st, 1)), (E_ABORT, S_OK));
            assert_eq!(&dst, payload);

            dst.fill(0);
            r1.source[1] = 1; // one byte beyond EOF for this size
            enq(q, &r1);
            enq_status(q, st, 0);
            submit(q);
            (*(q as *const Com<QueueInner>)).inner.wait_idle(3);
            assert_eq!(hr(st, 0), E_FAIL);
            assert!(dst.iter().all(|&byte| byte == 0));

            enq_status(q, st, 1);
            release_com(q);
            assert_eq!(hr(st, 1), E_ABORT);

            for o in [file, st, factory] {
                release_com(o);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pfn_list_lands_through_view_read_at_land_time() {
        fn view(pfn: u64) -> Option<u64> {
            (pfn != 0).then_some(pfn)
        }
        let mut a = vec![0u8; 65_536];
        let mut b = vec![0u8; 65_536];
        let mut pfns = [a.as_mut_ptr() as u64, 0];
        let list = PageDestinationList::Pfns {
            list_ptr: pfns.as_ptr() as usize,
            count: 2,
            first: 65_534,
            size: 4,
            view,
        };
        // Second page unmapped at land time: fails.
        assert_eq!(
            land_request(Destination::PageList(list.clone()), b"WXYZ"),
            E_INVALIDARG
        );
        // The title fills the list in after enqueue; landing sees it.
        pfns[1] = b.as_mut_ptr() as u64;
        assert_eq!(land_request(Destination::PageList(list), b"WXYZ"), S_OK);
        assert_eq!(&a[65_534..], b"WX");
        assert_eq!(&b[..2], b"YZ");
        let few = PageDestinationList::Pfns {
            list_ptr: pfns.as_ptr() as usize,
            count: 1,
            first: 65_534,
            size: 4,
            view,
        };
        assert_eq!(
            land_request(Destination::PageList(few), b"WXYZ"),
            E_INVALIDARG
        );
        let past = PageDestinationList::Pfns {
            list_ptr: pfns.as_ptr() as usize,
            count: 2,
            first: 65_536,
            size: 4,
            view,
        };
        assert_eq!(
            land_request(Destination::PageList(past), b"WXYZ"),
            E_INVALIDARG
        );
    }

    #[test]
    fn page_list_read_mode_enqueue_vs_submit() {
        assert_eq!(parse_page_list_read_mode(None), PageListReadMode::AtSubmit);
        assert_eq!(
            parse_page_list_read_mode(Some("enqueue")),
            PageListReadMode::AtEnqueue
        );
        assert_eq!(
            parse_page_list_read_mode(Some("submit")),
            PageListReadMode::AtSubmit
        );
        assert_eq!(
            parse_page_list_read_mode(Some("1")),
            PageListReadMode::AtSubmit
        );

        let mut p0 = [0u8; 4];
        let mut p1 = [0u8; 4];
        let mut p2 = [0u8; 4];
        let mut list = [p0.as_mut_ptr() as usize, p1.as_mut_ptr() as usize];

        let snap = unsafe {
            PageDestinationList::capture(list.as_ptr(), list.len(), 4, PageListReadMode::AtEnqueue)
        };
        let deferred = unsafe {
            PageDestinationList::capture(list.as_ptr(), list.len(), 4, PageListReadMode::AtSubmit)
        };

        // Mutate the page list after enqueue: snapshot keeps old p1, deferred sees new p2.
        list[1] = p2.as_mut_ptr() as usize;
        let _ = list[1];

        assert_eq!(land_request(Destination::PageList(snap), b"AAAABBBB"), S_OK);
        assert_eq!(&p0, b"AAAA");
        assert_eq!(&p1, b"BBBB");
        assert_eq!(&p2, &[0, 0, 0, 0]);

        assert_eq!(
            land_request(Destination::PageList(deferred), b"CCCCDDDD"),
            S_OK
        );
        assert_eq!(&p0, b"CCCC");
        assert_eq!(&p1, b"BBBB");
        assert_eq!(&p2, b"DDDD");
    }

    #[test]
    fn decompress_enforces_output_bounds_and_rejects_malformed_gdeflate() {
        let tables = BcPackTables::uniform_default();
        // Valid zlib stored block for "hello hello hello" (17 bytes).
        let text = b"hello hello hello";
        let mut z = vec![
            0x78,
            0x01,
            0x01,
            text.len() as u8,
            0,
            !(text.len() as u8),
            0xff,
        ];
        z.extend_from_slice(text);
        let (mut a, mut b) = (1u32, 0u32);
        for &c in text {
            a = (a + u32::from(c)) % 65521;
            b = (b + a) % 65521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());

        // Exact bound succeeds; smaller bound fails with E_INVALIDARG.
        assert_eq!(
            decompress(COMPRESSION_ZLIB, &z, text.len(), &tables).unwrap(),
            text
        );
        assert_eq!(
            decompress(COMPRESSION_ZLIB, &z, text.len() - 1, &tables),
            Err(E_INVALIDARG)
        );

        // GDeflate rejects non-magic input instead of trying unbounded inflate.
        assert_eq!(gdeflate_pure_rust(&z, text.len()), Err(E_INVALIDARG));

        // A longer bound than the stream decodes to is a size-contract failure.
        assert_eq!(
            decompress(COMPRESSION_ZLIB, &z, text.len() + 1, &tables),
            Err(E_FAIL)
        );
    }

    #[test]
    fn scratch_buffers_reuse_under_cap_and_drop_above_cap() {
        let (ptr1, cap1) = {
            let g = ScratchGuard::take(0, 64 * 1024);
            let b = g.buf.as_ref().unwrap();
            (b.as_ptr(), b.capacity())
        };
        let (ptr2, cap2) = {
            let g = ScratchGuard::take(0, 32 * 1024);
            let b = g.buf.as_ref().unwrap();
            (b.as_ptr(), b.capacity())
        };
        assert_eq!(ptr1, ptr2);
        assert_eq!(cap1, cap2);

        {
            let mut g = ScratchGuard::take(0, 0);
            g.as_mut().reserve(MAX_SCRATCH_RETAIN_BYTES + 1024);
            assert!(g.as_mut().capacity() > MAX_SCRATCH_RETAIN_BYTES);
        }
        let g = ScratchGuard::take(0, 16);
        assert!(g.buf.as_ref().unwrap().capacity() <= MAX_SCRATCH_RETAIN_BYTES);
    }

    #[test]
    fn gdeflate_rejects_bad_container() {
        // Without the codec, a well-formed container is reported unsupported
        // rather than guessed at, even if its tile looks stored.
        let mut gd = vec![0x04, 0xFB, 1, 0];
        gd.extend_from_slice(&(4u32 << 2).to_le_bytes()); // last_tile_size = 4
        gd.extend_from_slice(&0u32.to_le_bytes());
        gd.extend_from_slice(b"ABCD");
        assert_eq!(gdeflate_pure_rust(&gd, 4), Err(E_NOTIMPL));
        // Size mismatch, truncated offset table and empty containers.
        assert_eq!(gdeflate_pure_rust(&gd, 3), Err(E_INVALIDARG));
        assert_eq!(gdeflate_pure_rust(&gd, 5), Err(E_INVALIDARG));
        assert_eq!(gdeflate_pure_rust(&gd[..10], 4), Err(E_INVALIDARG));
        let mut many = vec![0x04, 0xFB, 0xFF, 0xFF];
        many.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            gdeflate_pure_rust(&many, 0xFFFF * 65_536),
            Err(E_INVALIDARG)
        );
        let mut empty = vec![0x04, 0xFB, 0, 0];
        empty.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(gdeflate_pure_rust(&empty, 0), Ok(Vec::new()));
        assert_eq!(gdeflate_pure_rust(&empty, 1), Err(E_INVALIDARG));
    }

    #[test]
    fn file_information_uses_open_handle_and_rejects_closed_file() {
        let path = std::env::temp_dir().join(format!(
            "strata_ds_info_{}_{}",
            std::process::id(),
            NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, b"1234567").unwrap();
        let file = File::open(&path).unwrap();
        let readers = File::open(&path).ok().map(|r| vec![r]);
        let inner = Arc::new(FileInner {
            id: NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed),
            // Deliberately unrelated to the open handle.
            path: path.with_extension("missing"),
            file: Mutex::new(Some(file)),
            readers: Mutex::new(readers),
            store_id: None,
        });
        let object = boxed(&FILE_VTABLE, inner);
        let mut info = [0u32; 13];
        unsafe {
            assert_eq!(file_get_information(object, &mut info), S_OK);
            assert_eq!((info[8], info[9]), (0, 7));
            file_close(object);
            info[9] = 99;
            assert_eq!(file_get_information(object, &mut info), E_HANDLE);
            assert_eq!(info[9], 99);
            release::<Arc<FileInner>>(object);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn destinations_never_truncate_or_scatter_partially() {
        let mut small = [0u8; 3];
        assert_eq!(
            land_request(Destination::Memory(small.as_mut_ptr() as usize, 3), b"ABCD"),
            E_INVALIDARG
        );
        assert_eq!(small, [0; 3]);
        assert_eq!(
            land_request(Destination::Memory(0, 4), b"ABCD"),
            E_INVALIDARG
        );
        let mut exact = [0u8; 4];
        assert_eq!(
            land_request(Destination::Memory(exact.as_mut_ptr() as usize, 4), b"ABCD"),
            S_OK
        );
        assert_eq!(&exact, b"ABCD");

        let mut p0 = [0u8; 4];
        let short = PageDestinationList::Snapshot {
            pages: vec![p0.as_mut_ptr() as usize],
            page_size: 4,
        };
        assert_eq!(
            land_request(Destination::PageList(short), b"AAAABB"),
            E_INVALIDARG
        );
        assert_eq!(p0, [0; 4]);
        let holey = PageDestinationList::Snapshot {
            pages: vec![p0.as_mut_ptr() as usize, 0],
            page_size: 4,
        };
        assert_eq!(
            land_request(Destination::PageList(holey), b"AAAABB"),
            E_INVALIDARG
        );
        assert_eq!(p0, [0; 4]);
    }

    #[test]
    fn query_interface_and_unknown_slots_are_explicit() {
        type Qi = unsafe extern "win64" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32;
        type Guard = unsafe extern "win64" fn(*mut c_void) -> i32;
        type CreateStatus = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const u8,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;
        let some_iid: [u8; 16] = [
            0x87, 0x75, 0x39, 0x82, 0x87, 0x7c, 0x3b, 0x45, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let other_iid: [u8; 16] = [9; 16];
        unsafe {
            let factory = DStorageFactory::new_boxed(Vfs::new());
            let qi_fn: Qi = f(factory, 0);
            let mut out = std::ptr::null_mut();
            assert_eq!(qi_fn(factory, IID_IUNKNOWN.as_ptr().cast(), &mut out), S_OK);
            release_com(out);
            assert_eq!(
                qi_fn(factory, other_iid.as_ptr().cast(), &mut out),
                E_NOINTERFACE
            );
            assert!(out.is_null());
            assert_eq!(qi_fn(factory, std::ptr::null(), &mut out), E_INVALIDARG);

            // A created object serves the id it was created for.
            let create: CreateStatus = f(factory, 5);
            let mut st = std::ptr::null_mut();
            assert_eq!(
                create(
                    factory,
                    1,
                    std::ptr::null(),
                    some_iid.as_ptr().cast(),
                    &mut st
                ),
                S_OK
            );
            let qi_st: Qi = f(st, 0);
            assert_eq!(qi_st(st, some_iid.as_ptr().cast(), &mut out), S_OK);
            assert_eq!(out, st);
            release_com(out);
            assert_eq!(
                qi_st(st, other_iid.as_ptr().cast(), &mut out),
                E_NOINTERFACE
            );

            // A console-only slot past the PC layout fails explicitly.
            let guard: Guard = f(factory, 8);
            assert_eq!(guard(factory), E_NOTIMPL);
            let guard: Guard = f(st, 5);
            assert_eq!(guard(st), E_NOTIMPL);

            assert_eq!(
                get_factory(some_iid.as_ptr().cast(), std::ptr::null_mut()),
                E_INVALIDARG
            );
            let mut g = std::ptr::null_mut();
            assert_eq!(get_factory(some_iid.as_ptr().cast(), &mut g), S_OK);
            let qi_g: Qi = f(g, 0);
            assert_eq!(qi_g(g, some_iid.as_ptr().cast(), &mut out), S_OK);
            release_com(out);
            for o in [st, factory, g] {
                release_com(o);
            }
        }
    }

    #[test]
    fn compressed_requests_without_a_size_fail_their_status() {
        let factory = DStorageFactory::new_boxed(Vfs::new());
        unsafe {
            type CreateQ = unsafe extern "win64" fn(
                *mut c_void,
                *const [u64; 4],
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            type CreateStatus = unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *const u8,
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            let create_q: CreateQ = f(factory, 3);
            let create_st: CreateStatus = f(factory, 5);
            let (mut q, mut st) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(
                create_q(factory, &[0u64; 4], std::ptr::null(), &mut q),
                S_OK
            );
            assert_eq!(
                create_q(
                    factory,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut std::ptr::null_mut()
                ),
                E_INVALIDARG
            );
            assert_eq!(
                create_q(
                    factory,
                    &[0x3000u64 << 32, 0, 0, 0],
                    std::ptr::null(),
                    &mut std::ptr::null_mut()
                ),
                E_INVALIDARG
            );
            assert_eq!(
                create_q(
                    factory,
                    &[2u64, 0, 0, 0],
                    std::ptr::null(),
                    &mut std::ptr::null_mut()
                ),
                E_INVALIDARG
            );
            assert_eq!(
                create_st(factory, 2, std::ptr::null(), std::ptr::null(), &mut st),
                S_OK
            );
            let src = [0u8; 8];
            let mut dst = [0xAAu8; 8];
            let r = Request {
                options: u64::from(COMPRESSION_ZLIB) | (1 << 8),
                source: [src.as_ptr() as u64, src.len() as u64, 0],
                destination: [dst.as_mut_ptr() as u64, dst.len() as u64, 0, 0, 0],
                uncompressed_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            let enq: unsafe extern "win64" fn(*mut c_void, *const Request) = f(q, 3);
            let enq_status: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) = f(q, 4);
            let submit: unsafe extern "win64" fn(*mut c_void) = f(q, 6);
            let hr: unsafe extern "win64" fn(*mut c_void, u32) -> i32 = f(st, 4);
            enq(q, &r);
            enq_status(q, st, 0);
            // A GDeflate request without the codec reports E_NOTIMPL, in order.
            let mut gd = vec![0x04, 0xFB, 1, 0];
            gd.extend_from_slice(&(8u32 << 2).to_le_bytes());
            gd.extend_from_slice(&0u32.to_le_bytes());
            gd.extend_from_slice(&[0u8; 8]);
            let g = Request {
                options: u64::from(COMPRESSION_GDEFLATE) | (1 << 8),
                source: [gd.as_ptr() as u64, gd.len() as u64, 0],
                uncompressed_size: 8,
                ..r
            };
            enq(q, &g);
            enq_status(q, st, 1);
            submit(q);
            (*(q as *const Com<QueueInner>)).inner.wait_idle(1);
            assert_eq!(hr(st, 0), E_INVALIDARG);
            if gdeflate_codec().is_none() {
                assert_eq!(hr(st, 1), E_NOTIMPL);
            }
            assert_eq!(dst, [0xAA; 8], "failed requests land nothing");
            for o in [q, st, factory] {
                release_com(o);
            }
        }
    }

    #[test]
    fn known_destination_ranges_are_scattered_and_released_on_drop() {
        let base = 0x6abc_0000_0000usize;
        let destinations = [
            Destination::Memory(base, 16),
            Destination::Host(base + 0x100, 32),
            Destination::Rows(vec![(base + 0x200, 16), (base + 0x300, 16)]),
            Destination::Mirrored(vec![(base + 0x400, 16)], vec![(base + 0x500, 0, 16)]),
            Destination::PageList(PageDestinationList::Snapshot {
                pages: vec![base + 0x600, base + 0x700],
                page_size: 16,
            }),
        ];
        let request = Arc::new(RequestCancellation {
            tag: 0,
            cancelled: AtomicBool::new(false),
            dest: Mutex::new(Vec::new()),
        });
        for dest in &destinations {
            request.register_ranges(dest.known_ranges());
        }
        let clone = Arc::clone(&request);
        for offset in [0, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700] {
            assert!(destination_in_flight(base + offset, 1));
            assert!(!destination_in_flight(base + offset + 0x80, 1));
        }
        drop(request);
        assert!(destination_in_flight(base, 1));
        drop(clone);
        for offset in [0, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700] {
            assert!(!destination_in_flight(base + offset, 1));
        }
        let deferred = Destination::PageList(PageDestinationList::Deferred {
            list_ptr: base,
            count: 2,
            page_size: 16,
        });
        assert!(deferred.known_ranges().is_empty());
    }

    #[test]
    fn submit_snapshots_unresolved_pfns_and_deferred_addresses() {
        fn late_view(pfn: u64) -> Option<u64> {
            (pfn == 7).then_some(0x1234_0000)
        }
        fn no_view(_: u64) -> Option<u64> {
            None
        }
        let mut pfns = [7u64];
        let mut dest = Destination::PageList(PageDestinationList::Pfns {
            list_ptr: pfns.as_ptr() as usize,
            count: 1,
            first: 0x100,
            size: 0x200,
            view: no_view,
        });
        unsafe { snapshot_submit_destination(&mut dest, 0x200).unwrap() };
        pfns[0] = 99;
        let Destination::PageList(PageDestinationList::OwnedPfns {
            pages,
            first,
            size,
            view,
        }) = dest
        else {
            panic!("unresolved PFNs must remain owned and conservative");
        };
        assert_eq!(pages, vec![7]);
        let owned = PageDestinationList::OwnedPfns {
            pages,
            first,
            size,
            view: late_view,
        };
        assert_eq!(
            pfn_aliases_with(&owned, |_| vec![0x2000_0000, 0x3000_0000]),
            vec![(0x2000_0100, 0x200), (0x3000_0100, 0x200)]
        );
        assert!(
            matches!(unsafe { owned.resolve_destination() }, Ok(Destination::Rows(ref rows)) if rows == &[(0x1234_0100, 0x200)])
        );
        assert_eq!(view(7), None);
        assert_eq!(pfns[0], 99);

        let mut addresses = [0x1234usize];
        let mut dest = Destination::PageList(PageDestinationList::Deferred {
            list_ptr: addresses.as_ptr() as usize,
            count: 1,
            page_size: 4096,
        });
        unsafe { snapshot_submit_destination(&mut dest, 1).unwrap() };
        addresses[0] = 0x5678;
        assert!(
            matches!(dest, Destination::PageList(PageDestinationList::Snapshot { ref pages, .. }) if pages == &[0x1234])
        );
        assert_eq!(addresses[0], 0x5678);
    }

    #[test]
    fn rows_and_page_list_destinations_serialize_overlaps() {
        let make_read = |seq: u64, destination: Destination| {
            let req = RequestData {
                source: Source::Memory(0, 0),
                format: 0,
                uncompressed: 0,
                intermediate: 0,
                destination,
                cancellation: Arc::new(RequestCancellation {
                    tag: 0,
                    cancelled: AtomicBool::new(false),
                    dest: Mutex::new(Vec::new()),
                }),
            };
            let dest_overlap = req.dest_overlap();
            QueuedRead {
                submitted: Instant::now(),
                seq,
                req,
                staging: 0,
                dest_overlap,
            }
        };

        // Overlapping Destination::Rows must block in the same lane.
        let mut lane = Lane::new(1);
        let r1 = make_read(1, Destination::Rows(vec![(0x1000, 64), (0x1100, 64)]));
        let r2 = make_read(2, Destination::Rows(vec![(0x1080, 64)]));
        let r3 = make_read(3, Destination::Rows(vec![(0x2000, 64)]));
        lane.running.insert(r1.seq, r1.dest_overlap);
        lane.reads.push_back(r2);
        assert!(lane.front_blocked_by_overlap());
        lane.reads.pop_front();
        // Disjoint Destination::Rows can run concurrently.
        lane.reads.push_back(r3);
        assert!(!lane.front_blocked_by_overlap());

        // Destination::PageList must conservatively serialize against any active write,
        // and block subsequent writes while it is in flight.
        lane.reads.clear();
        let p1 = make_read(
            4,
            Destination::PageList(PageDestinationList::Deferred {
                list_ptr: 0x3000,
                count: 2,
                page_size: 4096,
            }),
        );
        lane.reads.push_back(p1);
        assert!(lane.front_blocked_by_overlap());
        let p1 = lane.reads.pop_front().unwrap();
        lane.running.clear();
        lane.running.insert(p1.seq, p1.dest_overlap);
        lane.reads
            .push_back(make_read(5, Destination::Memory(0x4000, 64)));
        assert!(lane.front_blocked_by_overlap());
    }

    #[test]
    fn file_read_gate_caps_concurrent_archive_reads() {
        let gate = FileReadGate::new(Some(2));
        let p1 = gate.try_acquire();
        let p2 = gate.try_acquire();
        assert!(p1.is_some());
        assert!(p2.is_some());
        assert!(gate.try_acquire().is_none());
        drop(p1);
        assert!(gate.try_acquire().is_some());

        let unlimited = FileReadGate::new(None);
        assert!(unlimited.try_acquire().is_some());
    }

    #[test]
    fn draw_phase_throttles_background_lanes_but_allows_urgent() {
        let mut lanes = Lanes {
            lanes: HashMap::new(),
            next_id: 1,
            next_seq: 1,
            staged: 0,
            staging: 64 << 20,
            starved: false,
            clock: [0; 3],
            now: 0,
            turns: [0; 3],
            active_workers: 2,
            draw_worker_cap: 2,
        };
        let mut bg = Lane::new(2);
        bg.reads.push_back(QueuedRead {
            seq: 1,
            submitted: Instant::now(),
            req: RequestData {
                source: Source::Memory(0, 64),
                format: COMPRESSION_NONE,
                uncompressed: 64,
                intermediate: 0,
                destination: Destination::Memory(0x1000, 64),
                cancellation: Arc::new(RequestCancellation {
                    cancelled: AtomicBool::new(false),
                    tag: 0,
                    dest: Mutex::new(Vec::new()),
                }),
            },
            staging: 64,
            dest_overlap: DestOverlap::Range(0x1000, 0x1040),
        });
        lanes.lanes.insert(1, bg);

        {
            let _guard = DrawPhaseGuard::enter();
            assert!(is_drawing_frame());
            // Background class-2 lane is throttled when active_workers >= draw_worker_cap.
            assert!(lanes.start().is_none());

            // Urgent class-0 lane still dispatches immediately during draw phase.
            let mut urgent = Lane::new(0);
            urgent.reads.push_back(QueuedRead {
                seq: 2,
                submitted: Instant::now(),
                req: RequestData {
                    source: Source::Memory(0, 64),
                    format: COMPRESSION_NONE,
                    uncompressed: 64,
                    intermediate: 0,
                    destination: Destination::Memory(0x2000, 64),
                    cancellation: Arc::new(RequestCancellation {
                        cancelled: AtomicBool::new(false),
                        tag: 0,
                        dest: Mutex::new(Vec::new()),
                    }),
                },
                staging: 64,
                dest_overlap: DestOverlap::Range(0x2000, 0x2040),
            });
            lanes.lanes.insert(2, urgent);
            let job = lanes.start().expect("urgent lane should not be throttled");
            assert_eq!(job.lane, 2);
            let mut deferred = Vec::new();
            lanes.finish(2, job.seq, job.staging, S_OK, &mut deferred);
        }

        // Once the draw phase ends, background work dispatches again.
        assert!(!is_drawing_frame());
        let job = lanes
            .start()
            .expect("background lane should resume after draw phase");
        assert_eq!(job.lane, 1);
    }

    #[test]
    fn adaptive_file_read_gate_backs_off_on_latency_and_ram_pressure_and_recovers() {
        const GIB: u64 = 1 << 30;
        let gate = FileReadGate::adaptive(8);
        assert_eq!(gate.current_limit(), 8);

        // Single high-latency read halves concurrency (8 -> 4 -> 2 -> 1).
        gate.record_read(30_000, 1 << 20, true, 16 * GIB);
        assert_eq!(gate.current_limit(), 4);
        gate.record_read(30_000, 1 << 20, true, 16 * GIB);
        assert_eq!(gate.current_limit(), 2);
        gate.record_read(30_000, 1 << 20, true, 16 * GIB);
        assert_eq!(gate.current_limit(), 1);

        // Consecutive fast reads ramp concurrency back up once EWMA settles.
        for _ in 0..(READ_HEALTHY_STREAK_FOR_RAMP * 2) {
            gate.record_read(1_000, 1 << 20, true, 16 * GIB);
        }
        assert!(gate.current_limit() >= 2);

        // Low physical RAM caps concurrency immediately (<= 2 below 4 GiB, 1 below 2 GiB).
        gate.on_memory_pressure(3 * GIB);
        assert!(gate.current_limit() <= 2);
        gate.on_memory_pressure(GIB);
        assert_eq!(gate.current_limit(), 1);
    }

    /// Unpacks the streams in `UNPACK_FROM` (four bytes of length, then the
    /// stream), against the decoder used before.
    #[test]
    #[ignore = "a measurement, on files of one's own"]
    fn cost_of_unpacking() {
        let dir = std::env::var("UNPACK_FROM").unwrap();
        let all: Vec<(usize, Vec<u8>)> = std::fs::read_dir(dir)
            .unwrap()
            .map(|f| {
                let b = std::fs::read(f.unwrap().path()).unwrap();
                (
                    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize,
                    b[4..].to_vec(),
                )
            })
            .collect();
        let bytes: usize = all.iter().map(|(n, _)| n).sum();
        let before = |src: &[u8], n: usize| {
            let mut out = vec![0u8; n];
            let mut state = zlib_rs::Inflate::new(true, 15);
            state
                .decompress(src, &mut out, zlib_rs::InflateFlush::NoFlush)
                .unwrap();
            out
        };
        for (n, src) in &all {
            assert_eq!(inflate_zlib(src, *n).unwrap(), before(src, *n));
        }
        let time = |f: &dyn Fn(&[u8], usize) -> Vec<u8>| {
            (0..5)
                .map(|_| {
                    let t = Instant::now();
                    for (n, src) in &all {
                        std::hint::black_box(f(src, *n));
                    }
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        };
        let mb = bytes as f64 / 1e6;
        println!(
            "{} streams, {mb:.0} MB: {:.0} MB/s before, {:.0} MB/s now",
            all.len(),
            mb / time(&before),
            mb / time(&|s, n| inflate_zlib(s, n).unwrap())
        );
    }
}
