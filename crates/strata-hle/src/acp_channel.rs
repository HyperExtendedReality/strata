//! The ACP channel, APU heap, SHAPE context, and XAPU audio decoder ABIs.

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use strata_formats::xma::{self, WmaProFrames, XmaFrame, XmaFrameDecoder};

/// Message kind 2: a flowgraph the title loaded has completed (larp's
/// `FLOWGRAPH_COMPLETED`, which all siblings post once per `LOAD_FLOWGRAPH`).
const FLOWGRAPH_COMPLETED: u32 = 2;
const COMMAND_DONE: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;
const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;
const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;
const FRAMES_PER_SECOND: u64 = 375; // 128 samples at 48 kHz
const FRAME_PERIOD: Duration = Duration::from_nanos(2_666_667); // 128 samples at 48 kHz
const E_UNEXPECTED: i32 = 0x8000_ffff_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: i32 = 0x8007_000e_u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const APU_E_HEAP_ALREADY_ALLOCATED: i32 = 0x8ACA_0001_u32 as i32;
const XAPU_E_QUEUE_FULL: i32 = 0x8AC8_1000_u32 as i32;
const XAPU_E_PENDING_RESULTS: i32 = 0x8AC8_1001_u32 as i32;
const XAPU_E_INVALID_STREAM: i32 = 0x8AC8_1003_u32 as i32;
const XAPU_E_BAD_PACKET: i32 = 0x8AC8_1008_u32 as i32;

const APU_ADDR_BASE: u32 = 0x0010_0000;
const SHAPE_CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

const XAPU_CMD_ACTIVATE: u32 = 1;
const XAPU_CMD_DEACTIVATE: u32 = 2;
const XAPU_CMD_PROCESS: u32 = 3;
const XAPU_CMD_RESET: u32 = 5;
const XAPU_CMD_OPT_SIGNAL: u32 = 1;
const XAPU_OPT_DEINTERLEAVED_OUTPUT: u32 = 4;
const XAPU_CONNECT_OPT_RESULT_EVENT: u32 = 8;

#[cfg(windows)]
unsafe extern "system" {
    fn CreateEventW(
        attributes: *const c_void,
        manual_reset: i32,
        initial_state: i32,
        name: *const u16,
    ) -> *mut c_void;
    fn SetEvent(h_event: *mut c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

#[cfg(not(windows))]
unsafe fn CreateEventW(
    _attributes: *const c_void,
    _manual_reset: i32,
    _initial_state: i32,
    _name: *const u16,
) -> *mut c_void {
    1usize as *mut c_void
}

#[cfg(not(windows))]
unsafe fn SetEvent(_h_event: *mut c_void) -> i32 {
    1
}

#[cfg(not(windows))]
unsafe fn CloseHandle(_handle: *mut c_void) -> i32 {
    1
}

#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct Channel {
    events: VecDeque<Message>,
    frame_at: Option<Instant>,
    /// Message kinds registered by the title (0 = deliver all for backwards compat before register).
    mask: u32,
    capacity: usize,
    dropped: u32,
    since: Instant,
}

impl Default for Channel {
    fn default() -> Self {
        Self {
            events: VecDeque::new(),
            frame_at: None,
            mask: 0,
            capacity: 64,
            dropped: 0,
            since: Instant::now(),
        }
    }
}

impl Channel {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    fn post(&mut self, kind: u32, payload: &[u8]) -> Result<(), i32> {
        if self.mask != 0 && (self.mask & kind) == 0 {
            return Ok(());
        }
        if self.capacity != 0 && self.events.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            return Ok(());
        }
        if self.events.try_reserve(1).is_err() {
            return Err(E_OUTOFMEMORY);
        }
        let mut msg = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0u8; 16],
        };
        let n = payload.len().min(msg.data.len());
        msg.data[..n].copy_from_slice(&payload[..n]);
        self.events.push_back(msg);
        Ok(())
    }
}

#[repr(C)]
struct AcpHal {
    vtable: &'static Vtable,
    channel: Mutex<Channel>,
}

#[repr(C)]
struct Vtable {
    connect: unsafe extern "system" fn(&AcpHal, u32, u32) -> i32,
    disconnect: unsafe extern "system" fn(&AcpHal) -> i32,
    submit: unsafe extern "system" fn(&AcpHal, u32, u64, u32, *const c_void, u32) -> i32,
    pop: unsafe extern "system" fn(&AcpHal, *mut Message) -> bool,
    count: unsafe extern "system" fn(&AcpHal) -> u32,
    release: unsafe extern "system" fn(*mut AcpHal),
}

static VTABLE: Vtable = Vtable {
    connect,
    disconnect,
    submit,
    pop,
    count,
    release,
};

unsafe extern "system" fn connect(hal: &AcpHal, _commands: u32, messages: u32) -> i32 {
    crate::audio::set_pro_audio_thread_priority();
    let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
    state.events.clear();
    state.capacity = messages as usize;
    state.dropped = 0;
    state.frame_at = Some(Instant::now() + FRAME_PERIOD);
    0
}

unsafe extern "system" fn disconnect(hal: &AcpHal) -> i32 {
    let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
    if state.frame_at.is_some() {
        if let Err(hr) = state.post(DISCONNECTED, &[]) {
            return hr;
        }
        state.frame_at = None;
    }
    0
}

unsafe extern "system" fn submit(
    hal: &AcpHal,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> i32 {
    {
        let state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
        if state.frame_at.is_none() {
            return E_UNEXPECTED;
        }
    }
    let word = |at: usize| -> Option<u32> {
        // SAFETY: command payload starts with `u32` fields per the ACP HAL ABI.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    // Do not hold `hal.channel` across SHAPE XMA commands so message reads do
    // not wait behind a voice lock.
    match command {
        REGISTER_MESSAGES => {
            let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
            state.mask |= word(0).unwrap_or(0);
        }
        UNREGISTER_MESSAGES => {
            let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
            state.mask &= !word(0).unwrap_or(0);
        }
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(hr) = state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes()) {
                return hr;
            }
        }
        _ if xma_command(command, word) => {}
        _ => {}
    }
    if id != 0 {
        let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..16].copy_from_slice(&state.frame().to_le_bytes());
        if let Err(hr) = state.post(COMMAND_DONE, &done) {
            return hr;
        }
    }
    if notification != 0 {
        let ptr = unsafe { apu_map_apu_address(notification) };
        if !ptr.is_null() {
            // SAFETY: notification points to a u32 in the APU heap read as volatile by the title.
            unsafe { ptr.cast::<u32>().write_volatile(1) };
        }
    }
    0
}

/// Whether `pop` makes up a kind-2 message every 128 samples
/// (`STRATA_ACP_FRAME_TICK=1`; default off). Kind 2 is "flowgraph
/// completed", not an audio frame: a made-up one every 2.7 ms told the
/// title's mixer again and again that a graph had completed, and during
/// world load it freed mix-group effects its mixer thread still walked
/// (`+0x4e59ae4`, `+0x4e59bca`: G12, G13). No sibling posts one; the title
/// keeps its own mixer time.
fn frame_tick() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_ACP_FRAME_TICK").is_ok_and(|v| v.trim() == "1"))
}

unsafe extern "system" fn pop(hal: &AcpHal, output: *mut Message) -> bool {
    if output.is_null() {
        return false;
    }
    let mut state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let message = if let Some(message) = state.events.pop_front() {
        message
    } else if let Some(frame) = state.frame_at.filter(|&frame| frame_tick() && frame <= now) {
        // A title returning from a pause gets a fresh tick without having
        // to drain all of the time that elapsed while it was paused.
        state.frame_at = Some((frame + FRAME_PERIOD).max(now));
        Message {
            kind: FLOWGRAPH_COMPLETED,
            dropped: 0,
            usec: state.usec() as u32,
            data: [0u8; 16],
        }
    } else {
        return false;
    };
    unsafe { output.write_unaligned(message) };
    true
}

unsafe extern "system" fn count(hal: &AcpHal) -> u32 {
    let state = hal.channel.lock().unwrap_or_else(|e| e.into_inner());
    let due = frame_tick() && state.frame_at.is_some_and(|frame| Instant::now() >= frame);
    u32::try_from(state.events.len())
        .unwrap_or(u32::MAX)
        .saturating_add(u32::from(due))
}

unsafe extern "system" fn release(hal: *mut AcpHal) {
    unsafe { drop(Box::from_raw(hal)) };
}

pub(crate) unsafe extern "system" fn create(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let hal = Box::new(AcpHal {
        vtable: &VTABLE,
        channel: Mutex::new(Channel::default()),
    });
    unsafe { out.write(Box::into_raw(hal).cast()) };
    0
}

// ---------------------------------------------------------------------------
// APU Heap (AcpHal.dll)
// ---------------------------------------------------------------------------

struct ApuBlock {
    apu: u32,
    size: usize,
    layout: Layout,
}

struct ApuHeap {
    created: bool,
    next_apu: u32,
    blocks: BTreeMap<usize, ApuBlock>,
    by_apu: BTreeMap<u32, usize>,
}

impl ApuHeap {
    const fn new() -> Self {
        Self {
            created: false,
            next_apu: APU_ADDR_BASE,
            blocks: BTreeMap::new(),
            by_apu: BTreeMap::new(),
        }
    }
}

static APU_HEAP: Mutex<ApuHeap> = Mutex::new(ApuHeap::new());
static SHAPE_CONTEXT_ALLOCS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

#[cfg(test)]
pub(crate) static TEST_MUTEX: Mutex<()> = Mutex::new(());

fn align_up_u32(val: u32, align: u32) -> Option<u32> {
    let mask = align.checked_sub(1)?;
    val.checked_add(mask).map(|v| v & !mask)
}

fn apu_heap_alloc(size: usize, align: usize) -> Result<(*mut u8, u32), i32> {
    if size == 0 || !align.is_power_of_two() {
        return Err(E_INVALIDARG);
    }
    let layout = Layout::from_size_align(size, align.max(16)).map_err(|_| E_INVALIDARG)?;
    let apu_align = u32::try_from(align.max(4)).map_err(|_| E_INVALIDARG)?;
    let apu_size = u32::try_from(size).map_err(|_| E_OUTOFMEMORY)?;

    let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let base = heap.next_apu.max(APU_ADDR_BASE);
    let apu_addr = align_up_u32(base, apu_align).ok_or(E_OUTOFMEMORY)?;
    let next_apu = apu_addr.checked_add(apu_size).ok_or(E_OUTOFMEMORY)?;

    // SAFETY: `layout` has non-zero size and power-of-two alignment.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(E_OUTOFMEMORY);
    }

    let host = ptr as usize;
    heap.next_apu = next_apu;
    heap.blocks.insert(
        host,
        ApuBlock {
            apu: apu_addr,
            size,
            layout,
        },
    );
    heap.by_apu.insert(apu_addr, host);
    Ok((ptr, apu_addr))
}

fn apu_heap_free(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    let host = ptr as usize;
    let removed = {
        let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
        let block = heap.blocks.remove(&host);
        if let Some(ref b) = block {
            heap.by_apu.remove(&b.apu);
        }
        block
    };
    if let Some(block) = removed {
        // SAFETY: `ptr` was allocated with `block.layout` in `apu_heap_alloc`.
        unsafe { std::alloc::dealloc(ptr, block.layout) };
    }
}

/// `ApuCreateHeap(cached, non_cached)` — initializes the APU heap sizing once.
pub(crate) unsafe extern "system" fn apu_create_heap(cached: u32, _non_cached: u32) -> i32 {
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    if heap.created {
        return APU_E_HEAP_ALREADY_ALLOCATED;
    }
    heap.created = true;
    0
}

/// `ApuAlloc(out_ptr, out_apu, size, align, flags)` — allocates 32-bit APU-addressable memory.
pub(crate) unsafe extern "system" fn apu_alloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> i32 {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    match apu_heap_alloc(size as usize, align as usize) {
        Ok((ptr, apu_addr)) => {
            // SAFETY: caller guarantees `out` (and non-null `apu`) are valid out pointers.
            unsafe {
                out.write(ptr.cast());
                if !apu.is_null() {
                    apu.write(apu_addr);
                }
            }
            0
        }
        Err(hr) => hr,
    }
}

/// `ApuFree(ptr)` — frees a block allocated by `ApuAlloc`.
pub(crate) unsafe extern "system" fn apu_free(ptr: *mut c_void) {
    apu_heap_free(ptr.cast());
}

/// `ApuMapVirtualAddress(ptr)` — maps a host pointer inside an APU block to its 32-bit APU address.
pub(crate) unsafe extern "system" fn apu_map_virtual_address(ptr: *const c_void) -> u32 {
    let addr = ptr as usize;
    if addr == 0 {
        return 0;
    }
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    match heap.blocks.range(..=addr).next_back() {
        Some((&start, block)) if addr - start < block.size => block.apu + (addr - start) as u32,
        _ => 0,
    }
}

/// `ApuMapApuAddress(apu)` — maps a 32-bit APU device address back to its host pointer.
pub(crate) unsafe extern "system" fn apu_map_apu_address(apu: u32) -> *mut c_void {
    if apu == 0 {
        return std::ptr::null_mut();
    }
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let Some((&start, &host)) = heap.by_apu.range(..=apu).next_back() else {
        return std::ptr::null_mut();
    };
    let offset = (apu - start) as usize;
    let Some(block) = heap.blocks.get(&host) else {
        return std::ptr::null_mut();
    };
    if offset < block.size {
        (host + offset) as *mut c_void
    } else {
        std::ptr::null_mut()
    }
}

/// `ApuIsVirtualAddressValid(ptr, align)` — checks if `ptr` is in the APU heap with `align` alignment.
pub(crate) unsafe extern "system" fn apu_is_virtual_address_valid(
    ptr: *const c_void,
    align: u32,
) -> bool {
    let apu = unsafe { apu_map_virtual_address(ptr) };
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// ---------------------------------------------------------------------------
// SHAPE Contexts (AcpHal.dll)
// ---------------------------------------------------------------------------

#[repr(C, packed)]
pub struct ShapeContexts {
    pub counts: [u32; 6],
    pub arrays: [*mut c_void; 6],
    pub apu: [u32; 6],
}

/// `AcpHalAllocateShapeContexts(ShapeContexts*)` — allocates the 6 SHAPE context arrays.
pub(crate) unsafe extern "system" fn allocate_shape_contexts(contexts: *mut ShapeContexts) -> i32 {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut slot = SHAPE_CONTEXT_ALLOCS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return E_FAIL;
    }

    // SAFETY: `contexts` is non-null; fields may be unaligned because struct is `packed`.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];

    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let Some(bytes) = (counts[i] as usize).checked_mul(SHAPE_CONTEXT_BYTES[i]) else {
            for ptr in arrays {
                apu_heap_free(ptr.cast());
            }
            return E_OUTOFMEMORY;
        };
        match apu_heap_alloc(bytes, 256) {
            Ok((ptr, apu)) => {
                arrays[i] = ptr.cast();
                addresses[i] = apu;
            }
            Err(hr) => {
                for ptr in arrays {
                    apu_heap_free(ptr.cast());
                }
                return hr;
            }
        }
    }

    // SAFETY: `contexts` is a valid caller-supplied `ShapeContexts` struct.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *slot = Some(arrays.map(|p| p as usize));
    set_shape_xma_array(arrays[4] as usize, counts[4] as usize);
    0
}

/// `AcpHalReleaseShapeContexts()` — releases the previously allocated SHAPE context arrays.
pub(crate) unsafe extern "system" fn release_shape_contexts() -> i32 {
    let mut slot = SHAPE_CONTEXT_ALLOCS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(arrays) = slot.take() else {
        return E_FAIL;
    };
    set_shape_xma_array(0, 0);
    for addr in arrays {
        apu_heap_free(addr as *mut u8);
    }
    0
}

// ---------------------------------------------------------------------------
// SHAPE XMA Hardware Decoder (AcpHal.dll, referencing vodka/modules/audio.rs)
// ---------------------------------------------------------------------------

const XMA_BLOCK_BYTES: usize = 256;
const XMA_SAMPLES_PER_BLOCK: usize = XMA_BLOCK_BYTES / 2;
const XMA_INPUT_INVALID: u32 = 4;
const XMA_SAMPLE_RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
const XMA_LEAD_MS: usize = 60;
/// How long a voice whose input ran out keeps its partial block and
/// decoder state for the title to refill it before its stream ends
/// (vodka `LARP_XMA_HOLD_MS` default).
const XMA_HOLD: Duration = Duration::from_millis(50);
const XMA_WORKERS: usize = 2;

fn apu_heap_bytes(apu: u32, len: usize) -> Option<&'static [u8]> {
    if apu == 0 || len == 0 {
        return None;
    }
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let (&base_apu, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = heap.blocks.get(&host)?;
    let offset = (apu - base_apu) as usize;
    if offset.checked_add(len)? > block.size {
        return None;
    }
    // SAFETY: slice lies within a live APU heap allocation.
    Some(unsafe { std::slice::from_raw_parts((host + offset) as *const u8, len) })
}

fn apu_heap_bytes_mut(apu: u32, len: usize) -> Option<&'static mut [u8]> {
    if apu == 0 || len == 0 {
        return None;
    }
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let (&base_apu, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = heap.blocks.get(&host)?;
    let offset = (apu - base_apu) as usize;
    if offset.checked_add(len)? > block.size {
        return None;
    }
    // SAFETY: slice lies within a live APU heap allocation.
    Some(unsafe { std::slice::from_raw_parts_mut((host + offset) as *mut u8, len) })
}

#[derive(Clone, Copy)]
struct XmaContext(*mut u32);

impl XmaContext {
    fn get(self, word: usize) -> u32 {
        // SAFETY: points into the live SHAPE XMA context array (64 bytes per context).
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1u32 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }

    fn sample_rate(self) -> u32 {
        XMA_SAMPLE_RATES[self.field(1, 27, 2) as usize]
    }
}

struct XmaVoice {
    decoder: Option<WmaProFrames>,
    pcm: VecDeque<i16>,
    f32_buf: Vec<f32>,
    encoded: Vec<u8>,
    skip: usize,
    ended: bool,
    /// When the input ran out while the voice was still enabled: the
    /// title gets [`XMA_HOLD`] to refill it before the stream ends
    /// (vodka `input_ready`).
    dry_since: Option<Instant>,
}

impl XmaVoice {
    fn new(skip: usize) -> Self {
        Self {
            decoder: None,
            pcm: VecDeque::with_capacity(48_000 * XMA_LEAD_MS / 1000 * 2),
            f32_buf: Vec::with_capacity(xma::FRAME_SAMPLES * 2),
            encoded: Vec::with_capacity(2048),
            skip,
            ended: false,
            dry_since: None,
        }
    }
}

struct XmaSlot {
    voice: Mutex<Option<XmaVoice>>,
    ring: Mutex<()>,
}

struct ShapeXma {
    array: usize,
    slots: Vec<XmaSlot>,
}

impl ShapeXma {
    const EMPTY: Self = Self {
        array: 0,
        slots: Vec::new(),
    };

    fn context(&self, index: u32) -> Option<XmaContext> {
        ((index as usize) < self.slots.len() && self.array != 0)
            .then(|| XmaContext((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(ctx) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let mut voice = slot.voice.lock().unwrap_or_else(|e| e.into_inner());
        ctx.set_field(2, 26, 6, 0);
        let skip = ctx.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES;
        *voice = Some(XmaVoice::new(skip));
        drop(voice);
        wake_xma_worker(index);
    }

    fn disable(&self, index: u32) {
        let Some(slot) = self.slots.get(index as usize) else {
            return;
        };
        let mut voice = slot.voice.lock().unwrap_or_else(|e| e.into_inner());
        *voice = None;
    }

    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(ctx) = self.context(index) else {
            return;
        };
        let size = ctx.field(0, 22, 5);
        if size == 0 {
            return;
        }
        let slot = &self.slots[index as usize];
        let _ring = slot.ring.lock().unwrap_or_else(|e| e.into_inner());
        let read = (ctx.field(9, 0, 5) + blocks) % size;
        ctx.set_field(9, 0, 5, read);
        if blocks > 0 {
            ctx.set_field(1, 31, 1, 1);
            if let Ok(mut guard) = slot.voice.try_lock()
                && let Some(voice) = guard.as_mut()
            {
                while ctx.field(1, 31, 1) == 1 && voice.pcm.len() >= XMA_SAMPLES_PER_BLOCK {
                    if !write_xma_block_locked(ctx, voice) {
                        break;
                    }
                }
            }
        }
        drop(_ring);
        wake_xma_worker(index);
    }

    fn pump_partition(&self, busy: &mut Vec<u32>, worker: usize, workers: usize) -> u32 {
        busy.clear();
        busy.extend(
            (worker..self.slots.len())
                .step_by(workers)
                .map(|i| i as u32),
        );
        let mut active = 0u32;
        let mut first = true;
        let mut rounds = 0u32;
        while !busy.is_empty() && rounds < 64 {
            rounds += 1;
            busy.retain(|&index| {
                let Some(ctx) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let mut voice = slot.voice.lock().unwrap_or_else(|e| e.into_inner());
                let Some(voice) = voice.as_mut() else {
                    return false;
                };
                active += u32::from(first);
                step_xma_context(ctx, voice, &slot.ring)
            });
            first = false;
        }
        active
    }
}

static SHAPE_XMA: RwLock<ShapeXma> = RwLock::new(ShapeXma::EMPTY);

fn set_shape_xma_array(array: usize, count: usize) {
    let mut xma = SHAPE_XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = array;
    xma.slots = (0..count)
        .map(|_| XmaSlot {
            voice: Mutex::new(None),
            ring: Mutex::new(()),
        })
        .collect();
}

fn step_xma_context(ctx: XmaContext, voice: &mut XmaVoice, ring: &Mutex<()>) -> bool {
    if ctx.field(0, 22, 5) == 0 {
        return false;
    }
    let mut busy = false;
    let want = ctx.sample_rate() as usize * XMA_LEAD_MS / 1000 * ctx.channels();
    for _ in 0..2 {
        if voice.pcm.len() >= want || !decode_xma_frame(ctx, voice) {
            break;
        }
        busy = true;
    }
    if ctx.field(1, 31, 1) == 0 {
        return busy;
    }
    let mut empty_steps = 0u32;
    while voice.pcm.len() < XMA_SAMPLES_PER_BLOCK {
        let before = voice.pcm.len();
        if !decode_xma_frame(ctx, voice) {
            break;
        }
        if voice.pcm.len() == before {
            empty_steps += 1;
            if empty_steps > 16 {
                return busy;
            }
        } else {
            empty_steps = 0;
        }
    }
    if voice.pcm.is_empty() {
        return busy;
    }
    let _guard = ring.lock().unwrap_or_else(|e| e.into_inner());
    if ctx.field(1, 31, 1) == 0 {
        return busy;
    }
    write_xma_block_locked(ctx, voice) || busy
}

fn write_xma_block_locked(ctx: XmaContext, voice: &mut XmaVoice) -> bool {
    let size = ctx.field(0, 22, 5);
    if size == 0 {
        return false;
    }
    // Only an ended stream's last block is short (padded with silence):
    // a voice waiting on input keeps its partial block (vodka `fill_block`).
    if voice.pcm.is_empty() || (voice.pcm.len() < XMA_SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    let write = ctx.field(0, 27, 5) % size;
    let out_addr = ctx.get(7).wrapping_add(write * XMA_BLOCK_BYTES as u32);
    let Some(dst) = apu_heap_bytes_mut(out_addr, XMA_BLOCK_BYTES) else {
        return false;
    };
    let take = voice.pcm.len().min(XMA_SAMPLES_PER_BLOCK);
    for (i, chunk) in dst.chunks_exact_mut(2).enumerate() {
        let s = if i < take {
            voice.pcm.pop_front().unwrap_or(0)
        } else {
            0
        };
        chunk.copy_from_slice(&s.to_le_bytes());
    }
    let next_write = (write + 1) % size;
    ctx.set_field(0, 27, 5, next_write);
    if next_write == ctx.field(9, 0, 5) % size {
        ctx.set_field(1, 31, 1, 0);
    }
    true
}

/// Whether the voice has input to decode (vodka `input_ready`). Starving
/// is signalled at once (`INPUT_INVALID`), but the partial block and the
/// decoder state are kept for [`XMA_HOLD`]; only then does the stream end
/// (its tail padded out). Input given back clears the error status, which
/// Strata left set: the title's mixer kept seeing a stalled voice, and a
/// short starve wrote zero-padded blocks into the ring (audible gaps).
fn xma_input_ready(ctx: XmaContext, voice: &mut XmaVoice, valid: u32) -> bool {
    let mark_invalid = || {
        ctx.set_field(2, 26, 5, XMA_INPUT_INVALID);
        ctx.set_field(2, 31, 1, 1);
    };
    if valid != 0 {
        if voice.dry_since.take().is_some() || voice.ended {
            voice.ended = false;
            if ctx.field(2, 26, 5) == XMA_INPUT_INVALID {
                ctx.set_field(2, 26, 6, 0);
            }
        }
        return true;
    }
    if voice.ended {
        return false;
    }
    let since = *voice.dry_since.get_or_insert_with(|| {
        mark_invalid();
        Instant::now()
    });
    if since.elapsed() < XMA_HOLD {
        return false;
    }
    voice.dry_since = None;
    voice.ended = true;
    mark_invalid();
    false
}

fn decode_xma_frame(ctx: XmaContext, voice: &mut XmaVoice) -> bool {
    let valid = ctx.field(0, 20, 2);
    if !xma_input_ready(ctx, voice, valid) {
        return false;
    }
    let channels = ctx.channels();
    let mut current = ctx.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        current = 1 - current;
        ctx.set_field(4, 31, 1, current);
        ctx.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (ctx.get(5), ctx.field(0, 0, 12)),
        _ => (ctx.get(6), ctx.field(1, 0, 12)),
    };
    let Some(data) = apu_heap_bytes(address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
        ctx.set_field(0, 20 + current, 1, 0);
        ctx.set_field(2, 0, 26, 0);
        return true;
    };
    let mut at = ctx.field(2, 0, 26) as usize;
    if at < 32 {
        at =
            32 + xma::parse_packet_header(data, 0).map_or(0, |p| p.first_frame_bit_offset as usize);
    }
    let Some((frame_bits, next_opt)) = xma::read_frame_into(data, at, &mut voice.encoded) else {
        ctx.set_field(0, 20 + current, 1, 0);
        ctx.set_field(2, 0, 26, 0);
        return true;
    };
    let decoder = voice
        .decoder
        .get_or_insert_with(|| WmaProFrames::new(ctx.sample_rate()));
    voice.f32_buf.clear();
    let frame = XmaFrame {
        start_bit: at,
        data: std::mem::take(&mut voice.encoded),
        bit_len: frame_bits,
        next_bit: next_opt,
    };
    let _ = decoder.decode(&frame, channels, &mut voice.f32_buf);
    voice.encoded = frame.data;

    let mut next = next_opt.unwrap_or(0);
    let loops = ctx.field(0, 12, 8);
    let loop_end = ctx.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (at == loop_end || (at < loop_end && next_opt.is_none_or(|n| loop_end < n)));
    let mut next_skip = None;
    if loops > 0 && ends_loop {
        let keep = (ctx.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        voice.f32_buf.truncate(keep);
        next = ctx.field(3, 0, 26) as usize;
        next_skip = Some(ctx.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES);
        if loops != 255 {
            ctx.set_field(0, 12, 8, loops - 1);
        }
    }
    let skip = (voice.skip * channels).min(voice.f32_buf.len());
    voice.skip -= skip / channels;
    for &s in &voice.f32_buf[skip..] {
        let q = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        voice.pcm.push_back(q);
    }
    if let Some(skip) = next_skip {
        voice.skip = skip;
    }
    if next == 0 {
        ctx.set_field(0, 20 + current, 1, 0);
    }
    ctx.set_field(2, 0, 26, next as u32);
    true
}

static XMA_WORKERS_POOL: OnceLock<Vec<std::thread::Thread>> = OnceLock::new();

fn wake_xma_worker(index: u32) {
    let threads = XMA_WORKERS_POOL.get_or_init(|| {
        let mut threads = Vec::with_capacity(XMA_WORKERS);
        for worker in 0..XMA_WORKERS {
            let spawned = std::thread::Builder::new()
                .name(format!("strata-xma-{worker}"))
                .spawn(move || {
                    crate::audio::set_pro_audio_thread_priority();
                    let mut busy = Vec::new();
                    loop {
                        let _active = SHAPE_XMA
                            .read()
                            .unwrap_or_else(|e| e.into_inner())
                            .pump_partition(&mut busy, worker, XMA_WORKERS);
                        std::thread::park_timeout(Duration::from_millis(2));
                    }
                });
            if let Ok(handle) = spawned {
                threads.push(handle.thread().clone());
            }
        }
        threads
    });
    if !threads.is_empty() {
        threads[index as usize % threads.len()].unpark();
    }
}

fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = SHAPE_XMA.read().unwrap_or_else(|e| e.into_inner());
    match command {
        ENABLE_XMA => {
            static LOGGED: OnceLock<()> = OnceLock::new();
            LOGGED.get_or_init(|| crate::crash::log_line("audio: AcpHal XMA enabled"));
            xma.enable(word(0).unwrap_or(u32::MAX));
        }
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.slots.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    if command == ENABLE_XMAS {
                        xma.enable(i);
                    } else {
                        xma.disable(i);
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

// ---------------------------------------------------------------------------
// XAPU Audio Decoder / Resampler Queue (xapu.dll)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct XApuConnectInput {
    pub process: u32,
    pub streams: u32,
    pub commands_per_stream: u32,
    pub memory: u32,
    pub frames_per_output: u32,
    pub options: u32,
}

#[repr(C)]
pub struct XApuConnectOutput {
    pub memory: *mut c_void,
    pub result_event: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct XApuCommandId {
    pub kind: u32,
    pub stream: u32,
    pub sequence: u32,
    pub options: u32,
    pub context: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct XApuActivateCommand {
    id: XApuCommandId,
    channels: u32,
    _init_length: u32,
    _init: *const c_void,
    _start_pitch: f32,
    _processing_length: u32,
    _processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct XApuProcessCommand {
    id: XApuCommandId,
    _pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct XApuResult {
    pub id: XApuCommandId,
    pub state: u32,
    pub state_data: u64,
    pub usec: u64,
    pub error: i32,
    pub frames: u32,
    pub output_length: u32,
    pub output: *mut u8,
    pub pitch: f32,
    pub input_length: u32,
    pub input: *const u8,
}

// SAFETY: raw pointers stored inside `XApuResult` are title-owned addresses passed back untouched.
unsafe impl Send for XApuResult {}

fn make_xapu_opus_decoder(channels: usize) -> strata_formats::opus::OpusDecoder {
    #[cfg(windows)]
    {
        static OPUS_REG: OnceLock<()> = OnceLock::new();
        OPUS_REG.get_or_init(crate::opus_host::register);
        crate::opus_host::decoder(channels as u16, 48_000)
    }
    #[cfg(not(windows))]
    {
        strata_formats::opus::OpusDecoder::new(channels as u16, 48_000)
    }
}

struct XApuResultSlot {
    done: AtomicBool,
    result: Mutex<XApuResult>,
}

enum XApuJobCmd {
    Activate { channels: u32 },
    Deactivate,
    Reset,
    Process(XApuProcessCommand),
    Other,
}

struct XApuJob {
    decoder: Arc<Mutex<Option<(strata_formats::opus::OpusDecoder, usize)>>>,
    options: u32,
    event: usize,
    signal: bool,
    cmd: XApuJobCmd,
    slot: Arc<XApuResultSlot>,
    in_flight: Arc<AtomicU32>,
}

// SAFETY: `XApuProcessCommand` holds title-owned pointers in connection memory,
// which stays live until `xapu_disconnect` drains `in_flight` to 0.
unsafe impl Send for XApuJob {}

fn run_xapu_job(job: XApuJob) {
    let mut result = *job.slot.result.lock().unwrap_or_else(|e| e.into_inner());
    let mut dec_slot = job.decoder.lock().unwrap_or_else(|e| e.into_inner());
    match job.cmd {
        XApuJobCmd::Activate { channels } => {
            let ch = if channels == 0 {
                2usize
            } else {
                channels as usize
            };
            if (1..=2).contains(&ch) {
                static LOGGED: OnceLock<()> = OnceLock::new();
                LOGGED.get_or_init(|| {
                    crate::crash::log_line(&format!(
                        "audio: xapu stream activated (channels={ch})"
                    ));
                });
                *dec_slot = Some((make_xapu_opus_decoder(ch), ch));
            } else {
                result.error = E_INVALIDARG;
            }
        }
        XApuJobCmd::Deactivate => {
            *dec_slot = None;
        }
        XApuJobCmd::Reset => {
            if let Some((_, ch)) = *dec_slot {
                *dec_slot = Some((make_xapu_opus_decoder(ch), ch));
            }
        }
        XApuJobCmd::Process(proc_cmd) => {
            result.pitch = proc_cmd.target_pitch;
            result.input_length = proc_cmd.input_length;
            result.input = proc_cmd.input;
            result.output = proc_cmd.output;
            if !proc_cmd.input.is_null()
                && proc_cmd.input_length > 0
                && !proc_cmd.output.is_null()
                && proc_cmd.output_length > 0
                && let Some((dec, channels)) = dec_slot.as_mut()
            {
                let ch = *channels;
                // SAFETY: caller provides `input` packet of `input_length` bytes.
                let packet = unsafe {
                    std::slice::from_raw_parts(proc_cmd.input, proc_cmd.input_length as usize)
                };
                if let Some(pcm) = dec.decode_packet(packet) {
                    let decoded = pcm.len() / ch;
                    let first = (proc_cmd.first_frame as usize).min(decoded);
                    let frames = (decoded - first)
                        .min(proc_cmd.frame_count as usize)
                        .min(proc_cmd.output_length as usize / (4 * ch));
                    let kept = &pcm[first * ch..(first + frames) * ch];
                    if (job.options & XAPU_OPT_DEINTERLEAVED_OUTPUT != 0) && ch == 2 {
                        for (i, frame) in kept.chunks_exact(2).enumerate() {
                            // SAFETY: `frames * 2 * 4 <= proc_cmd.output_length`.
                            unsafe {
                                proc_cmd
                                    .output
                                    .add(i * 4)
                                    .cast::<[u8; 4]>()
                                    .write_unaligned(frame[0].to_le_bytes());
                                proc_cmd
                                    .output
                                    .add((frames + i) * 4)
                                    .cast::<[u8; 4]>()
                                    .write_unaligned(frame[1].to_le_bytes());
                            }
                        }
                    } else {
                        // SAFETY: `kept.len() * 4 <= proc_cmd.output_length` and buffers are disjoint.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                kept.as_ptr().cast::<u8>(),
                                proc_cmd.output,
                                kept.len() * 4,
                            );
                        }
                    }
                    result.frames = frames as u32;
                    result.output_length = (frames * ch * 4) as u32;
                    let (r_frames, r_err) = (result.frames, result.error);
                    static LOGGED: OnceLock<()> = OnceLock::new();
                    LOGGED.get_or_init(|| {
                        crate::crash::log_line(&format!(
                            "audio: xapu decoded {r_frames} frames (err={r_err:#x})"
                        ));
                    });
                } else {
                    // SAFETY: caller provides `output` buffer of `output_length` bytes.
                    unsafe {
                        std::ptr::write_bytes(proc_cmd.output, 0, proc_cmd.output_length as usize);
                    }
                    result.error = XAPU_E_BAD_PACKET;
                    let r_err = result.error;
                    static LOGGED_ERR: OnceLock<()> = OnceLock::new();
                    LOGGED_ERR.get_or_init(|| {
                        crate::crash::log_line(&format!(
                            "audio: xapu decoded 0 frames (err={r_err:#x})"
                        ));
                    });
                }
            } else {
                if !proc_cmd.output.is_null() && proc_cmd.output_length > 0 {
                    // SAFETY: caller provides `output` buffer of `output_length` bytes for silent PCM fill.
                    unsafe {
                        std::ptr::write_bytes(proc_cmd.output, 0, proc_cmd.output_length as usize);
                    }
                }
                result.frames = proc_cmd.frame_count;
                result.output_length = proc_cmd.output_length;
            }
        }
        XApuJobCmd::Other => {}
    }
    drop(dec_slot);
    *job.slot.result.lock().unwrap_or_else(|e| e.into_inner()) = result;
    job.slot.done.store(true, Ordering::Release);
    if job.signal && job.event != 0 {
        // SAFETY: `job.event` is owned by `XApuConnection` and remains valid until `in_flight == 0`.
        unsafe { SetEvent(job.event as *mut c_void) };
    }
    job.in_flight.fetch_sub(1, Ordering::AcqRel);
}

fn xapu_workers() -> &'static [Mutex<std::sync::mpsc::Sender<XApuJob>>] {
    static WORKERS: OnceLock<Vec<Mutex<std::sync::mpsc::Sender<XApuJob>>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        let mut senders = Vec::with_capacity(2);
        for i in 0..2 {
            let (tx, rx) = std::sync::mpsc::channel::<XApuJob>();
            let _ = std::thread::Builder::new()
                .name(format!("strata-xapu-{i}"))
                .spawn(move || {
                    crate::audio::set_pro_audio_thread_priority();
                    while let Ok(job) = rx.recv() {
                        run_xapu_job(job);
                    }
                });
            senders.push(Mutex::new(tx));
        }
        senders
    })
}

struct XApuState {
    queued: Vec<u32>,
    results: VecDeque<Arc<XApuResultSlot>>,
    commands: u32,
    dequeued: u32,
}

pub struct XApuConnection {
    memory: *mut u8,
    layout: Layout,
    event: *mut c_void,
    per_stream: u32,
    options: u32,
    decoders: Vec<Arc<Mutex<Option<(strata_formats::opus::OpusDecoder, usize)>>>>,
    in_flight: Arc<AtomicU32>,
    state: Mutex<XApuState>,
}

// SAFETY: `memory` and `event` are owned by `XApuConnection` and synchronized by its lifecycle.
unsafe impl Send for XApuConnection {}
// SAFETY: mutable state inside `XApuConnection` is guarded by `Mutex<XApuState>`.
unsafe impl Sync for XApuConnection {}

/// `XApuConnect(input, output, handle)` — creates an XAPU decoder connection.
pub(crate) unsafe extern "system" fn xapu_connect(
    input: *const XApuConnectInput,
    output: *mut XApuConnectOutput,
    handle: *mut *mut XApuConnection,
) -> i32 {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `input` is checked non-null.
    let input = unsafe { &*input };
    {
        static LOGGED: OnceLock<()> = OnceLock::new();
        LOGGED.get_or_init(|| {
            crate::crash::log_line(&format!(
                "audio: xapu_connect process={} streams={} options={:#x}",
                input.process, input.streams, input.options
            ));
        });
    }
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: `layout` has non-zero size and alignment 16.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & XAPU_CONNECT_OPT_RESULT_EVENT != 0 {
        // SAFETY: creating an unnamed auto-reset event.
        let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if ev.is_null() {
            // SAFETY: `memory` was just allocated with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        ev
    } else {
        std::ptr::null_mut()
    };

    let conn = Box::new(XApuConnection {
        memory,
        layout,
        event,
        per_stream: input.commands_per_stream,
        options: input.options,
        decoders: (0..input.streams)
            .map(|_| Arc::new(Mutex::new(None)))
            .collect(),
        in_flight: Arc::new(AtomicU32::new(0)),
        state: Mutex::new(XApuState {
            queued: vec![0; input.streams as usize],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }),
    });

    // SAFETY: `output` and `handle` are checked non-null.
    unsafe {
        output.write(XApuConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(conn));
    }
    0
}

/// `XApuDisconnect(handle)` — closes an XAPU connection and releases its buffer/event.
pub(crate) unsafe extern "system" fn xapu_disconnect(handle: *mut XApuConnection) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `handle` was created by `xapu_connect` via `Box::into_raw`.
    let conn = unsafe { Box::from_raw(handle) };
    let deadline = Instant::now() + Duration::from_secs(5);
    while conn.in_flight.load(Ordering::Acquire) != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    if !conn.event.is_null() {
        // SAFETY: `conn.event` is a valid event handle created in `xapu_connect`.
        unsafe { CloseHandle(conn.event) };
    }
    // SAFETY: `conn.memory` was allocated in `xapu_connect` with `conn.layout`.
    unsafe { std::alloc::dealloc(conn.memory, conn.layout) };
    0
}

/// `XApuEnqueueCommand(handle, command, total)` — enqueues a stream command and prepares its result.
pub(crate) unsafe extern "system" fn xapu_enqueue_command(
    handle: *mut XApuConnection,
    command: *const XApuCommandId,
    total: *mut u32,
) -> i32 {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `handle` and `command` are valid pointers; command header may be unaligned.
    let (conn, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = conn.state.lock().unwrap_or_else(|e| e.into_inner());
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return XAPU_E_INVALID_STREAM;
    }
    if state.queued[stream] >= conn.per_stream {
        return XAPU_E_QUEUE_FULL;
    }

    let initial = XApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: 0,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let cmd = match id.kind {
        XAPU_CMD_ACTIVATE => {
            // SAFETY: `ACTIVATE` commands have `XApuActivateCommand` layout.
            let act = unsafe { command.cast::<XApuActivateCommand>().read_unaligned() };
            XApuJobCmd::Activate {
                channels: act.channels,
            }
        }
        XAPU_CMD_DEACTIVATE => XApuJobCmd::Deactivate,
        XAPU_CMD_RESET => XApuJobCmd::Reset,
        XAPU_CMD_PROCESS => {
            // SAFETY: `PROCESS` commands have `XApuProcessCommand` layout.
            let proc_cmd = unsafe { command.cast::<XApuProcessCommand>().read_unaligned() };
            XApuJobCmd::Process(proc_cmd)
        }
        _ => XApuJobCmd::Other,
    };

    let slot = Arc::new(XApuResultSlot {
        done: AtomicBool::new(false),
        result: Mutex::new(initial),
    });
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    state.results.push_back(Arc::clone(&slot));
    let total_cmds = state.commands;
    drop(state);

    if !total.is_null() {
        // SAFETY: caller-provided optional out parameter.
        unsafe { total.write(total_cmds) };
    }
    conn.in_flight.fetch_add(1, Ordering::AcqRel);
    let job = XApuJob {
        decoder: Arc::clone(&conn.decoders[stream]),
        options: conn.options,
        event: conn.event as usize,
        signal: (id.options & XAPU_CMD_OPT_SIGNAL) != 0,
        cmd,
        slot,
        in_flight: Arc::clone(&conn.in_flight),
    };
    if cfg!(test) {
        run_xapu_job(job);
    } else {
        let workers = xapu_workers();
        let sent = workers[stream % workers.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(job);
        if let Err(back) = sent {
            run_xapu_job(back.0);
        }
    }
    0
}

/// `XApuDequeueResult(handle, out)` — pops the next completed XAPU command result.
pub(crate) unsafe extern "system" fn xapu_dequeue_result(
    handle: *mut XApuConnection,
    out: *mut XApuResult,
) -> i32 {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `handle` was created by `xapu_connect`.
    let mut state = unsafe { &*handle }
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(front) = state.results.front() else {
        return XAPU_E_PENDING_RESULTS;
    };
    if !front.done.load(Ordering::Acquire) {
        return XAPU_E_PENDING_RESULTS;
    }
    let slot = state.results.pop_front().unwrap();
    let result = *slot.result.lock().unwrap_or_else(|e| e.into_inner());
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: `out` points to caller storage for one `XApuResult`.
    unsafe { out.write_unaligned(result) };
    0
}

/// `XApuGetResultCount(handle, total)` — returns pending results and optionally total dequeued.
pub(crate) unsafe extern "system" fn xapu_get_result_count(
    handle: *mut XApuConnection,
    total: *mut u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: `handle` was created by `xapu_connect`.
    let state = unsafe { &*handle }
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !total.is_null() {
        // SAFETY: caller-provided optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state
        .results
        .iter()
        .take_while(|s| s.done.load(Ordering::Acquire))
        .count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_starved_xma_voice_holds_its_partial_block_and_recovers_on_refill() {
        let mut words = [0u32; 16];
        let ctx = XmaContext(words.as_mut_ptr());
        ctx.set_field(0, 22, 5, 4); // a ring of four blocks
        ctx.set_field(1, 31, 1, 1); // writable
        let mut voice = XmaVoice::new(0);
        voice.pcm.extend(std::iter::repeat_n(7i16, 10)); // less than a block
        // Starved: signalled at once, but nothing is padded into the ring.
        assert!(!xma_input_ready(ctx, &mut voice, 0));
        assert_eq!(ctx.field(2, 26, 5), XMA_INPUT_INVALID);
        assert!(!voice.ended);
        assert!(!write_xma_block_locked(ctx, &mut voice));
        assert_eq!(voice.pcm.len(), 10);
        // Refilled within the hold: the error is cleared and decoding goes on.
        assert!(xma_input_ready(ctx, &mut voice, 1));
        assert_eq!(ctx.field(2, 26, 6), 0);
        // Starved past the hold: the stream ends and its tail goes out padded.
        assert!(!xma_input_ready(ctx, &mut voice, 0));
        voice.dry_since = Some(Instant::now() - XMA_HOLD);
        assert!(!xma_input_ready(ctx, &mut voice, 0));
        assert!(voice.ended);
        assert_eq!(ctx.field(2, 26, 5), XMA_INPUT_INVALID);
        // The ring's memory is not APU heap here, so only the gate is checked.
        assert!(voice.pcm.len() < XMA_SAMPLES_PER_BLOCK && voice.ended);
    }

    #[test]
    fn observed_acp_vtable_delivers_command_and_disconnect_messages() {
        let mut ptr = std::ptr::null_mut();
        let exported = crate::thunks::resolve_hle("acphal.dll", "AcpHalCreate").unwrap();
        unsafe {
            let create: unsafe extern "system" fn(*mut *mut c_void) -> i32 =
                std::mem::transmute(exported);
            assert_eq!(create(&mut ptr), 0);
            let hal = &*ptr.cast::<AcpHal>();
            let v = hal.vtable;
            let mut message = Message::default();
            assert_eq!(std::mem::size_of::<Message>(), 28);
            assert_eq!((v.count)(hal), 0);
            assert_eq!((v.submit)(hal, 2, 99, 0, std::ptr::null(), 0), E_UNEXPECTED);
            assert_eq!((v.connect)(hal, 8, 8), 0);
            assert_eq!((v.submit)(hal, 0, 99, 0, std::ptr::null(), 0), 0);
            assert!((v.pop)(hal, &mut message));
            let kind = message.kind;
            let id = u64::from_le_bytes(message.data[4..12].try_into().unwrap());
            assert_eq!((kind, id), (COMMAND_DONE, 99));
            // No made-up kind-2 message once a frame is due (`frame_tick` off).
            hal.channel.lock().unwrap().frame_at = Some(Instant::now());
            assert!(!(v.pop)(hal, &mut message));
            assert_eq!((v.count)(hal), 0);
            // A flowgraph load completes once, with its id.
            let load = [0u32, 7u32];
            assert_eq!(
                (v.submit)(hal, LOAD_FLOWGRAPH, 0, 0, load.as_ptr().cast(), 0),
                0
            );
            assert!((v.pop)(hal, &mut message));
            assert_eq!({ message.kind }, FLOWGRAPH_COMPLETED);
            assert_eq!(u32::from_le_bytes(message.data[..4].try_into().unwrap()), 7);
            assert!(!(v.pop)(hal, &mut message));
            assert_eq!((v.disconnect)(hal), 0);
            assert!((v.pop)(hal, &mut message));
            assert_eq!({ message.kind }, DISCONNECTED);
            assert_eq!((v.count)(hal), 0);
            (v.release)(ptr.cast());
        }
    }

    #[test]
    fn acp_submit_sets_notification_and_handles_register_messages() {
        let _guard = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut ptr = std::ptr::null_mut();
            assert_eq!(create(&mut ptr), 0);
            let hal = &*(ptr as *const AcpHal);
            let v = hal.vtable;
            assert_eq!((v.connect)(hal, 8, 8), 0);

            // Allocate a notification word in the APU heap.
            let mut notif_ptr: *mut c_void = std::ptr::null_mut();
            let mut notif_apu: u32 = 0;
            assert_eq!(apu_alloc(&mut notif_ptr, &mut notif_apu, 16, 16, 1), 0);
            assert_eq!(notif_ptr.cast::<u32>().read_volatile(), 0);

            // Register COMMAND_DONE only, then submit a command with notification.
            let mask: u32 = COMMAND_DONE;
            assert_eq!(
                (v.submit)(
                    hal,
                    REGISTER_MESSAGES,
                    42,
                    0,
                    (&mask as *const u32).cast(),
                    notif_apu
                ),
                0
            );
            assert_eq!(notif_ptr.cast::<u32>().read_volatile(), 1);
            let mut message = Message::default();
            assert!((v.pop)(hal, &mut message));
            assert_eq!({ message.kind }, COMMAND_DONE);
            let id = u64::from_le_bytes(message.data[4..12].try_into().unwrap());
            assert_eq!(id, 42);

            apu_free(notif_ptr);
            (v.release)(ptr.cast());
        }
    }

    #[test]
    fn apu_heap_alloc_maps_round_trip_and_frees() {
        let _guard = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            assert_eq!(apu_create_heap(0, 0), E_INVALIDARG);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let mut apu: u32 = 0;
            assert_eq!(apu_alloc(&mut ptr, &mut apu, 512, 256, 1), 0);
            assert!(!ptr.is_null());
            assert_ne!(apu, 0);
            assert_eq!(apu % 256, 0);
            assert_eq!(apu_map_virtual_address(ptr), apu);
            assert_eq!(
                apu_map_virtual_address(ptr.cast::<u8>().add(16).cast()),
                apu + 16
            );
            assert_eq!(apu_map_apu_address(apu), ptr);
            assert_eq!(
                apu_map_apu_address(apu + 16),
                ptr.cast::<u8>().add(16).cast()
            );
            assert!(apu_is_virtual_address_valid(ptr, 256));
            assert!(!apu_is_virtual_address_valid(
                ptr.cast::<u8>().add(4).cast(),
                256
            ));
            apu_free(ptr);
            assert_eq!(apu_map_virtual_address(ptr), 0);
            assert!(apu_map_apu_address(apu).is_null());
            assert!(!apu_is_virtual_address_valid(ptr, 4));
        }
    }

    #[test]
    fn shape_contexts_allocate_and_release_with_packed_abi() {
        let _guard = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            assert_eq!(allocate_shape_contexts(std::ptr::null_mut()), E_INVALIDARG);
            let mut ctx = ShapeContexts {
                counts: [4, 0, 0, 2, 8, 0],
                arrays: [std::ptr::null_mut(); 6],
                apu: [0; 6],
            };
            assert_eq!(allocate_shape_contexts(&mut ctx), 0);
            assert_eq!(allocate_shape_contexts(&mut ctx), E_FAIL);
            let arrays = std::ptr::addr_of!(ctx.arrays).read_unaligned();
            let apus = std::ptr::addr_of!(ctx.apu).read_unaligned();
            assert!(!arrays[0].is_null() && apus[0] != 0);
            assert!(arrays[1].is_null() && apus[1] == 0);
            assert!(!arrays[3].is_null() && apus[3] != 0);
            assert!(!arrays[4].is_null() && apus[4] != 0);
            assert_eq!(apu_map_virtual_address(arrays[4]), apus[4]);
            std::ptr::write_bytes(arrays[4].cast::<u8>(), 0xAA, 8 * SHAPE_CONTEXT_BYTES[4]);
            assert_eq!(release_shape_contexts(), 0);
            assert_eq!(release_shape_contexts(), E_FAIL);
        }
    }

    #[test]
    fn xapu_connect_enqueue_dequeue_and_disconnect() {
        unsafe {
            let input = XApuConnectInput {
                process: 2,
                streams: 4,
                commands_per_stream: 4,
                memory: 4096,
                frames_per_output: 960,
                options: XAPU_CONNECT_OPT_RESULT_EVENT,
            };
            let mut output = XApuConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle: *mut XApuConnection = std::ptr::null_mut();
            assert_eq!(xapu_connect(&input, &mut output, &mut handle), 0);
            assert!(!output.memory.is_null());
            assert!(!output.result_event.is_null());
            assert!(!handle.is_null());

            let mut total = 0u32;
            let mut pcm_out = [0x5Au8; 64];
            let cmd = XApuProcessCommand {
                id: XApuCommandId {
                    kind: XAPU_CMD_PROCESS,
                    stream: 1,
                    sequence: 7,
                    options: XAPU_CMD_OPT_SIGNAL,
                    context: 0x1234_5678,
                },
                _pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 16,
                input_length: 0,
                input: std::ptr::null(),
                output_length: pcm_out.len() as u32,
                output: pcm_out.as_mut_ptr(),
            };
            assert_eq!(
                xapu_enqueue_command(handle, std::ptr::addr_of!(cmd).cast(), &mut total),
                0
            );
            assert_eq!(total, 1);
            assert_eq!(xapu_get_result_count(handle, &mut total), 1);
            assert_eq!(total, 0);
            assert!(pcm_out.iter().all(|&b| b == 0));

            let mut res: XApuResult = std::mem::zeroed();
            assert_eq!(xapu_dequeue_result(handle, &mut res), 0);
            let res_id = std::ptr::addr_of!(res.id).read_unaligned();
            let res_ctx = res_id.context;
            let res_seq = res_id.sequence;
            let res_frames = res.frames;
            assert_eq!(res_ctx, 0x1234_5678);
            assert_eq!(res_seq, 7);
            assert_eq!(res_frames, 16);
            assert_eq!(xapu_get_result_count(handle, &mut total), 0);
            assert_eq!(total, 1);
            assert_eq!(
                xapu_dequeue_result(handle, &mut res),
                XAPU_E_PENDING_RESULTS
            );
            assert_eq!(xapu_disconnect(handle), 0);
        }
    }
}
