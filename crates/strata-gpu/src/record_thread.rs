//! Vulkan's recording calls, made on a core of their own.
//!
//! One thread replays the title's lists, and an eighth of its time went to
//! the driver writing command buffers (run G319), work that needs nothing but
//! the calls' own arguments. [`hooked`] gives an instance whose device
//! functions put each `vkCmd*` in a list instead; the thread
//! `strata-record` makes the calls from it, in the order they were put there.
//!
//! What must see them made makes the rest itself first ([`settle`]): a
//! submission, whatever frees or resets something they may name, and the few
//! calls not worth taking apart. So nothing outside this file knows of it.
//! Buffers, images, views and pipelines are destroyed from the list too, after
//! the calls that name them: the driver takes its time over those. (Memory is
//! freed at once: the title's own, imported, may go right after.)
//!
//! A command pool is used by one thread at a time: [`EXEC`] is held for every
//! call that uses one.
//!
//! `STRATA_RECORD_THREAD=0`: every call is made where it is asked for.

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use ash::vk;

/// Calls handed to the thread at once.
const CHUNK: usize = 128;
/// Short spin window before yielding/napping (~10-14 us on 3-4 GHz x86_64).
#[cfg(target_arch = "x86_64")]
const SHORT_SPIN_TICKS: u64 = 40_000;
/// Medium yield window after the last chunk before sleeping.
const YIELD_WINDOW: Duration = Duration::from_micros(250);
/// With nothing to do the thread looks again after `NAP`, and only waits to be
/// woken after `IDLE`: waking it costs the caller some 5 us, a fifth of what
/// it saves on a list.
const NAP: Duration = Duration::from_micros(100);
const IDLE: Duration = Duration::from_millis(100);
/// Lists kept for use again.
const SPARE: usize = 256;

/// Lock-free hint that `WAITING.full` has at least one queued chunk.
static HAS_WORK: AtomicBool = AtomicBool::new(false);

/// `STRATA_RECORD_SPIN`: adaptive spin-before-park on the recording thread
/// (default on; `0` / `false` / `off` reverts to pure `NAP` sleep).
pub fn record_spin_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| parse_record_spin(crate::envx::var("STRATA_RECORD_SPIN").ok().as_deref()))
}

fn parse_record_spin(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off") =>
        {
            false
        }
        _ => true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitStage {
    Spin,
    Yield,
    Nap,
    Park,
}

fn select_wait_stage(elapsed: Duration, spin_enabled: bool, spun: bool) -> WaitStage {
    if elapsed >= IDLE {
        return WaitStage::Park;
    }
    if !spin_enabled {
        return WaitStage::Nap;
    }
    if !spun {
        WaitStage::Spin
    } else if elapsed < YIELD_WINDOW {
        WaitStage::Yield
    } else {
        WaitStage::Nap
    }
}

#[inline]
fn spin_briefly() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `rdtsc` is always available on x86_64.
        let start = unsafe { std::arch::x86_64::_rdtsc() };
        loop {
            for _ in 0..8 {
                if HAS_WORK.load(Ordering::Acquire) {
                    return true;
                }
                std::hint::spin_loop();
            }
            // SAFETY: `rdtsc` is always available on x86_64.
            if unsafe { std::arch::x86_64::_rdtsc() }.wrapping_sub(start) >= SHORT_SPIN_TICKS {
                return HAS_WORK.load(Ordering::Acquire);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for _ in 0..128 {
            if HAS_WORK.load(Ordering::Acquire) {
                return true;
            }
            std::hint::spin_loop();
        }
        HAS_WORK.load(Ordering::Acquire)
    }
}

/// Where in [`Chunk::data`] a call's array lies, and its length.
#[derive(Clone, Copy)]
struct Many {
    at: u32,
    n: u32,
}

#[derive(Default)]
struct Chunk {
    ops: Vec<Op>,
    /// The arrays of `ops`. (No Vulkan structure is aligned to more.)
    data: Vec<u64>,
}

impl Chunk {
    /// # Safety
    /// `from` is valid for reads of `n` elements, or `n` is 0.
    unsafe fn put<T: Copy>(&mut self, from: *const T, n: u32) -> Many {
        const { assert!(align_of::<T>() <= 8) };
        let at = self.data.len();
        let bytes = size_of::<T>() * n as usize;
        let words = bytes.div_ceil(8);
        if bytes != 0 {
            self.data.reserve(words);
            // SAFETY: the caller's; room was just made, and all of it is
            // written: the last word whole, then the bytes.
            unsafe {
                let to = self.data.as_mut_ptr().add(at);
                to.add(words - 1).write(0);
                std::ptr::copy_nonoverlapping(from.cast::<u8>(), to.cast::<u8>(), bytes);
                self.data.set_len(at + words);
            }
        }
        Many { at: at as u32, n }
    }

    fn get<T: Copy>(&self, m: Many) -> *const T {
        self.data[m.at as usize..].as_ptr().cast()
    }
}

/// Lists that are full, oldest first, and empty ones to fill again.
struct Waiting {
    full: VecDeque<Chunk>,
    spare: Vec<Chunk>,
    asleep: bool,
}

/// On cache lines of its own: what one thread writes all the time and
/// another reads would else slow both down.
#[repr(align(128))]
struct Apart<T>(T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

thread_local! {
    /// The calls this thread asked for and has not handed over. Without a lock:
    /// one a call made the processor wait for the list's memory each time,
    /// which cost as much as the driver's own work.
    ///
    /// A command buffer is recorded by one thread, and handed over when it is
    /// ended: before that no other may submit it. What is destroyed is handed
    /// over at once, or it could outlast its device in the list of a thread
    /// that asks for nothing more.
    static MINE: RefCell<Chunk> = const {
        RefCell::new(Chunk {
            ops: Vec::new(),
            data: Vec::new(),
        })
    };
}

static WAITING: Apart<Mutex<Waiting>> = Apart(Mutex::new(Waiting {
    full: VecDeque::new(),
    spare: Vec::new(),
    asleep: false,
}));
static WAKE: Condvar = Condvar::new();
/// Held while calls are made: whoever takes lists to make them holds it until
/// they are made, which keeps their order.
static EXEC: Apart<Mutex<()>> = Apart(Mutex::new(()));
/// Calls put in the list, and those of them made.
static PUT: Apart<AtomicU64> = Apart(AtomicU64::new(0));
static MADE: Apart<AtomicU64> = Apart(AtomicU64::new(0));
/// Of those, the ones [`settle`] made itself.
static MADE_BY_CALLER: AtomicU64 = AtomicU64::new(0);
/// The thread's time in the driver.
static BUSY_NS: AtomicU64 = AtomicU64::new(0);
/// Command buffers that could not be begun or ended: not to be submitted.
static FAILED: Mutex<Option<HashSet<vk::CommandBuffer>>> = Mutex::new(None);
static ANY_FAILED: AtomicBool = AtomicBool::new(false);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn failed(cmd: vk::CommandBuffer) {
    lock(&FAILED).get_or_insert_default().insert(cmd);
    ANY_FAILED.store(true, Ordering::Release);
}

/// Puts one call in the list; `make` stores its arrays.
#[inline]
fn put(make: impl FnOnce(&mut Chunk) -> Op) {
    MINE.with_borrow_mut(|mine| {
        let op = make(mine);
        mine.ops.push(op);
        if mine.ops.len() >= CHUNK {
            hand_over(mine);
        }
    });
}

#[cold]
fn hand_over(mine: &mut Chunk) {
    if mine.ops.is_empty() {
        return;
    }
    let mut w = lock(&WAITING);
    let next = w.spare.pop().unwrap_or_default();
    PUT.fetch_add(mine.ops.len() as u64, Ordering::AcqRel);
    w.full.push_back(std::mem::replace(mine, next));
    HAS_WORK.store(true, Ordering::Release);
    if std::mem::take(&mut w.asleep) {
        drop(w);
        WAKE.notify_one();
    }
}

/// (Nothing left to hand over once the thread is ending.)
fn hand_over_mine() {
    let _ = MINE.try_with(|m| hand_over(&mut m.borrow_mut()));
}

fn make_all(_exec: &MutexGuard<'_, ()>, chunk: &mut Chunk) {
    for op in &chunk.ops {
        // SAFETY: the arguments were valid when put here, their arrays are
        // copies, and whatever would end a handle of them settles first. The
        // caller holds EXEC, for the pools.
        unsafe { op.make(chunk) };
    }
    MADE.fetch_add(chunk.ops.len() as u64, Ordering::AcqRel);
    chunk.ops.clear();
    chunk.data.clear();
}

/// Makes all calls handed over so far, this thread's among them, and keeps others from making any
/// while the guard is held.
fn settled() -> MutexGuard<'static, ()> {
    hand_over_mine();
    let exec = lock(&EXEC);
    loop {
        let Some(mut chunk) = lock(&WAITING).full.pop_front() else {
            return exec;
        };
        MADE_BY_CALLER.fetch_add(chunk.ops.len() as u64, Ordering::Relaxed);
        make_all(&exec, &mut chunk);
        give_back(chunk);
    }
}

/// Returns once the calls handed over so far, this thread's among them, are
/// made.
pub fn settle() {
    hand_over_mine();
    if PUT.load(Ordering::Acquire) != MADE.load(Ordering::Acquire) {
        drop(settled());
    }
}

fn give_back(chunk: Chunk) {
    let mut w = lock(&WAITING);
    if w.spare.len() < SPARE {
        w.spare.push(chunk);
    }
}

/// What the thread did since last asked.
pub fn report() -> Option<String> {
    // (The count itself stays: [`settle`] goes by it.)
    static TOLD: AtomicU64 = AtomicU64::new(0);
    let all = PUT.load(Ordering::Relaxed);
    let put = all - TOLD.swap(all, Ordering::Relaxed);
    let caller = MADE_BY_CALLER.swap(0, Ordering::Relaxed);
    let busy = BUSY_NS.swap(0, Ordering::Relaxed) / 1_000_000;
    (put != 0).then(|| {
        format!(
            "recording thread: {put} calls, busy {busy} ms; {caller} made by who had to wait for them"
        )
    })
}

/// The title's own threads take every core, and it draws from one of its most
/// urgent: this one put aside in the middle of a list would keep that waiting.
/// It works for a tenth of the time at most.
fn urgent() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
        }
        // SAFETY: this thread's own handle; THREAD_PRIORITY_HIGHEST.
        unsafe { SetThreadPriority(GetCurrentThread(), 2) };
    }
}

fn run() {
    urgent();
    let spin_enabled = record_spin_enabled();
    let mut last = Instant::now();
    let mut spun = false;
    loop {
        // EXEC first: a list taken out before it could be overtaken.
        let exec = lock(&EXEC);
        let next = {
            let mut w = lock(&WAITING);
            let item = w.full.pop_front();
            if w.full.is_empty() {
                HAS_WORK.store(false, Ordering::Release);
            }
            item
        };
        if let Some(mut chunk) = next {
            let from = Instant::now();
            make_all(&exec, &mut chunk);
            drop(exec);
            BUSY_NS.fetch_add(from.elapsed().as_nanos() as u64, Ordering::Relaxed);
            give_back(chunk);
            last = Instant::now();
            spun = false;
            continue;
        }
        drop(exec);
        match select_wait_stage(last.elapsed(), spin_enabled, spun) {
            WaitStage::Spin => {
                spun = true;
                if spin_briefly() {
                    continue;
                }
            }
            WaitStage::Yield => {
                std::thread::yield_now();
            }
            WaitStage::Nap => {
                std::thread::sleep(NAP);
            }
            WaitStage::Park => {
                let mut w = lock(&WAITING);
                while w.full.is_empty() {
                    HAS_WORK.store(false, Ordering::Release);
                    w.asleep = true;
                    w = WAKE.wait(w).unwrap_or_else(|e| e.into_inner());
                }
                w.asleep = false;
                drop(w);
                last = Instant::now();
                spun = false;
            }
        }
    }
}

/// The driver's function a stand-in leads to.
struct Real(AtomicPtr<()>);

impl Real {
    const fn none() -> Self {
        Self(AtomicPtr::new(std::ptr::null_mut()))
    }

    /// # Safety
    /// `F` is the function's own pointer type.
    unsafe fn get<F: Copy>(&self) -> F {
        const { assert!(size_of::<F>() == size_of::<*mut ()>()) };
        let p = self.0.load(Ordering::Relaxed);
        debug_assert!(!p.is_null(), "called before it was asked for");
        // SAFETY: the caller's.
        unsafe { std::mem::transmute_copy(&p) }
    }
}

/// The calls: `plain` ones have nothing but values, `listed` ones say how
/// they are stored and made, `settling` ones are made at once, after all
/// before them and with the pools' lock.
macro_rules! calls {
    (
        plain { $($P:ident $pname:literal ($($pa:ident: $pt:ty),*);)* }
        listed { $($L:ident $lname:literal { $($lf:ident: $lt:ty),* }
            $lshim:item
            |$ls:ident, $lr:ident, $lc:ident| $lmake:block)* }
        settling { $($S:ident $sname:literal ($($sa:ident: $st:ty),*) $(-> $sr:ty)?;)* }
    ) => {
        #[derive(Clone, Copy)]
        enum Op {
            $($P { cmd: vk::CommandBuffer, $($pa: $pt),* },)*
            $($L { $($lf: $lt),* },)*
        }

        #[allow(non_upper_case_globals)]
        mod real {
            use super::Real;
            $(pub(super) static $P: Real = Real::none();)*
            $(pub(super) static $L: Real = Real::none();)*
            $(pub(super) static $S: Real = Real::none();)*
        }

        impl Op {
            /// # Safety
            /// Its handles are valid and EXEC is held.
            unsafe fn make(&self, from: &Chunk) {
                match *self {
                    $(Op::$P { cmd, $($pa),* } => {
                        // SAFETY: the type of the stand-in it was asked for by.
                        let f: unsafe extern "system" fn(vk::CommandBuffer, $($pt),*) =
                            unsafe { real::$P.get() };
                        unsafe { f(cmd, $($pa),*) }
                    })*
                    $(Op::$L { $($lf),* } => {
                        #[allow(unused_variables)]
                        let ($ls, $lr, $lc) = (self, &real::$L, from);
                        $lmake
                    })*
                }
            }
        }

        #[allow(non_snake_case, clippy::too_many_arguments)]
        mod stand_in {
            use super::*;
            $(pub(super) unsafe extern "system" fn $P(cmd: vk::CommandBuffer, $($pa: $pt),*) {
                put(|_| Op::$P { cmd, $($pa),* });
            })*
            $($lshim)*
            $(pub(super) unsafe extern "system" fn $S($($sa: $st),*) $(-> $sr)? {
                let _exec = settled();
                // SAFETY: the caller's; the type of its own stand-in.
                let f: unsafe extern "system" fn($($st),*) $(-> $sr)? =
                    unsafe { real::$S.get() };
                unsafe { f($($sa),*) }
            })*
        }

        /// The stand-in for the driver's function `name`, and where it finds
        /// that.
        fn stand_in_for(name: &[u8]) -> Option<(*const (), &'static Real)> {
            Some(match name {
                $($pname => (stand_in::$P as *const (), &real::$P),)*
                $($lname => (stand_in::$L as *const (), &real::$L),)*
                $($sname => (stand_in::$S as *const (), &real::$S),)*
                _ => return None,
            })
        }
    };
}

type Handles = *const vk::CommandBuffer;
type Alloc<'a> = *const vk::AllocationCallbacks<'a>;

calls! {
    plain {
        BindPipeline b"vkCmdBindPipeline" (point: vk::PipelineBindPoint, pipeline: vk::Pipeline);
        Dispatch b"vkCmdDispatch" (x: u32, y: u32, z: u32);
        DispatchIndirect b"vkCmdDispatchIndirect" (buffer: vk::Buffer, at: u64);
        Draw b"vkCmdDraw" (vertices: u32, instances: u32, first: u32, first_instance: u32);
        DrawIndexed b"vkCmdDrawIndexed"
            (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
        DrawIndirect b"vkCmdDrawIndirect" (buffer: vk::Buffer, at: u64, n: u32, stride: u32);
        DrawIndexedIndirect b"vkCmdDrawIndexedIndirect"
            (buffer: vk::Buffer, at: u64, n: u32, stride: u32);
        DrawIndirectCount b"vkCmdDrawIndirectCount"
            (buffer: vk::Buffer, at: u64, count: vk::Buffer, count_at: u64, most: u32, stride: u32);
        DrawIndexedIndirectCount b"vkCmdDrawIndexedIndirectCount"
            (buffer: vk::Buffer, at: u64, count: vk::Buffer, count_at: u64, most: u32, stride: u32);
        DrawMeshTasks b"vkCmdDrawMeshTasksEXT" (x: u32, y: u32, z: u32);
        DrawMeshTasksIndirect b"vkCmdDrawMeshTasksIndirectEXT"
            (buffer: vk::Buffer, at: u64, n: u32, stride: u32);
        DrawMeshTasksIndirectCount b"vkCmdDrawMeshTasksIndirectCountEXT"
            (buffer: vk::Buffer, at: u64, count: vk::Buffer, count_at: u64, most: u32, stride: u32);
        BindIndexBuffer b"vkCmdBindIndexBuffer" (buffer: vk::Buffer, at: u64, of: vk::IndexType);
        EndRendering b"vkCmdEndRendering" ();
        SetStencilReference b"vkCmdSetStencilReference" (faces: vk::StencilFaceFlags, to: u32);
        SetDepthBounds b"vkCmdSetDepthBounds" (least: f32, most: f32);
        FillBuffer b"vkCmdFillBuffer" (buffer: vk::Buffer, at: u64, len: u64, with: u32);
        WriteBufferMarker b"vkCmdWriteBufferMarkerAMD"
            (stage: vk::PipelineStageFlags, buffer: vk::Buffer, at: u64, mark: u32);
        WriteTimestamp b"vkCmdWriteTimestamp"
            (stage: vk::PipelineStageFlags, pool: vk::QueryPool, query: u32);
        WriteTimestamp2 b"vkCmdWriteTimestamp2"
            (stage: vk::PipelineStageFlags2, pool: vk::QueryPool, query: u32);
        ResetQueryPool b"vkCmdResetQueryPool" (pool: vk::QueryPool, first: u32, n: u32);
        BeginQuery b"vkCmdBeginQuery" (pool: vk::QueryPool, query: u32, how: vk::QueryControlFlags);
        EndQuery b"vkCmdEndQuery" (pool: vk::QueryPool, query: u32);
        EndConditionalRendering b"vkCmdEndConditionalRenderingEXT" ();
    }
    listed {
        Begin b"vkBeginCommandBuffer" { cmd: vk::CommandBuffer, flags: vk::CommandBufferUsageFlags }
        pub(super) unsafe extern "system" fn Begin(
            cmd: vk::CommandBuffer,
            info: *const vk::CommandBufferBeginInfo<'_>,
        ) -> vk::Result {
            // SAFETY: the caller's.
            let i = unsafe { &*info };
            debug_assert!(i.p_next.is_null() && i.p_inheritance_info.is_null());
            put(|_| Op::Begin { cmd, flags: i.flags });
            vk::Result::SUCCESS
        }
        |op, real, from| {
            if ANY_FAILED.load(Ordering::Acquire)
                && let Some(f) = lock(&FAILED).as_mut()
            {
                f.remove(&cmd);
            }
            // SAFETY: as in `make`.
            let r = unsafe {
                let f: vk::PFN_vkBeginCommandBuffer = real.get();
                f(cmd, &vk::CommandBufferBeginInfo::default().flags(flags))
            };
            if r != vk::Result::SUCCESS {
                failed(cmd);
            }
        }

        End b"vkEndCommandBuffer" { cmd: vk::CommandBuffer }
        pub(super) unsafe extern "system" fn End(cmd: vk::CommandBuffer) -> vk::Result {
            put(|_| Op::End { cmd });
            hand_over_mine();
            vk::Result::SUCCESS
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            let r = unsafe {
                let f: vk::PFN_vkEndCommandBuffer = real.get();
                f(cmd)
            };
            if r != vk::Result::SUCCESS {
                failed(cmd);
            }
        }

        PushConstants b"vkCmdPushConstants"
            { cmd: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags,
              offset: u32, bytes: Many }
        pub(super) unsafe extern "system" fn PushConstants(
            cmd: vk::CommandBuffer,
            layout: vk::PipelineLayout,
            stages: vk::ShaderStageFlags,
            offset: u32,
            len: u32,
            values: *const std::ffi::c_void,
        ) {
            // SAFETY: the caller's.
            put(|c| Op::PushConstants {
                cmd, layout, stages, offset,
                bytes: unsafe { c.put(values.cast::<u8>(), len) },
            });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdPushConstants = real.get();
                f(cmd, layout, stages, offset, bytes.n, from.get::<u8>(bytes).cast())
            }
        }

        BindDescriptorSets b"vkCmdBindDescriptorSets"
            { cmd: vk::CommandBuffer, point: vk::PipelineBindPoint, layout: vk::PipelineLayout,
              first: u32, sets: Many, offsets: Many }
        pub(super) unsafe extern "system" fn BindDescriptorSets(
            cmd: vk::CommandBuffer,
            point: vk::PipelineBindPoint,
            layout: vk::PipelineLayout,
            first: u32,
            n: u32,
            sets: *const vk::DescriptorSet,
            offsets_n: u32,
            offsets: *const u32,
        ) {
            // SAFETY: the caller's.
            put(|c| unsafe {
                Op::BindDescriptorSets {
                    cmd, point, layout, first,
                    sets: c.put(sets, n),
                    offsets: c.put(offsets, offsets_n),
                }
            });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdBindDescriptorSets = real.get();
                f(cmd, point, layout, first, sets.n, from.get(sets), offsets.n, from.get(offsets))
            }
        }

        PipelineBarrier2 b"vkCmdPipelineBarrier2"
            { cmd: vk::CommandBuffer, flags: vk::DependencyFlags,
              memory: Many, buffers: Many, images: Many }
        pub(super) unsafe extern "system" fn PipelineBarrier2(
            cmd: vk::CommandBuffer,
            info: *const vk::DependencyInfo<'_>,
        ) {
            // SAFETY: the caller's.
            let i = unsafe { &*info };
            debug_assert!(i.p_next.is_null());
            put(|c| unsafe {
                Op::PipelineBarrier2 {
                    cmd,
                    flags: i.dependency_flags,
                    memory: c.put(i.p_memory_barriers, i.memory_barrier_count),
                    buffers: c.put(i.p_buffer_memory_barriers, i.buffer_memory_barrier_count),
                    images: c.put(i.p_image_memory_barriers, i.image_memory_barrier_count),
                }
            });
        }
        |op, real, from| {
            let mut i = vk::DependencyInfo::default().dependency_flags(flags);
            (i.memory_barrier_count, i.p_memory_barriers) = (memory.n, from.get(memory));
            (i.buffer_memory_barrier_count, i.p_buffer_memory_barriers) =
                (buffers.n, from.get(buffers));
            (i.image_memory_barrier_count, i.p_image_memory_barriers) =
                (images.n, from.get(images));
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdPipelineBarrier2 = real.get();
                f(cmd, &i)
            }
        }

        BeginRendering b"vkCmdBeginRendering"
            { cmd: vk::CommandBuffer, flags: vk::RenderingFlags, area: vk::Rect2D, layers: u32,
              views: u32, colours: Many, depth: Many, stencil: Many }
        pub(super) unsafe extern "system" fn BeginRendering(
            cmd: vk::CommandBuffer,
            info: *const vk::RenderingInfo<'_>,
        ) {
            // SAFETY: the caller's.
            let i = unsafe { &*info };
            debug_assert!(i.p_next.is_null());
            let one = |p: *const vk::RenderingAttachmentInfo<'_>| u32::from(!p.is_null());
            put(|c| unsafe {
                Op::BeginRendering {
                    cmd,
                    flags: i.flags,
                    area: i.render_area,
                    layers: i.layer_count,
                    views: i.view_mask,
                    colours: c.put(i.p_color_attachments, i.color_attachment_count),
                    depth: c.put(i.p_depth_attachment, one(i.p_depth_attachment)),
                    stencil: c.put(i.p_stencil_attachment, one(i.p_stencil_attachment)),
                }
            });
        }
        |op, real, from| {
            let one = |m: Many| if m.n == 0 { std::ptr::null() } else { from.get(m) };
            let mut i = vk::RenderingInfo::default()
                .flags(flags)
                .render_area(area)
                .layer_count(layers)
                .view_mask(views);
            (i.color_attachment_count, i.p_color_attachments) = (colours.n, from.get(colours));
            (i.p_depth_attachment, i.p_stencil_attachment) = (one(depth), one(stencil));
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdBeginRendering = real.get();
                f(cmd, &i)
            }
        }

        SetViewport b"vkCmdSetViewport" { cmd: vk::CommandBuffer, first: u32, all: Many }
        pub(super) unsafe extern "system" fn SetViewport(
            cmd: vk::CommandBuffer,
            first: u32,
            n: u32,
            all: *const vk::Viewport,
        ) {
            // SAFETY: the caller's.
            put(|c| Op::SetViewport { cmd, first, all: unsafe { c.put(all, n) } });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdSetViewport = real.get();
                f(cmd, first, all.n, from.get(all))
            }
        }

        SetScissor b"vkCmdSetScissor" { cmd: vk::CommandBuffer, first: u32, all: Many }
        pub(super) unsafe extern "system" fn SetScissor(
            cmd: vk::CommandBuffer,
            first: u32,
            n: u32,
            all: *const vk::Rect2D,
        ) {
            // SAFETY: the caller's.
            put(|c| Op::SetScissor { cmd, first, all: unsafe { c.put(all, n) } });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdSetScissor = real.get();
                f(cmd, first, all.n, from.get(all))
            }
        }

        SetBlendConstants b"vkCmdSetBlendConstants" { cmd: vk::CommandBuffer, to: [f32; 4] }
        pub(super) unsafe extern "system" fn SetBlendConstants(
            cmd: vk::CommandBuffer,
            to: *const [f32; 4],
        ) {
            // SAFETY: the caller's.
            let to = unsafe { *to };
            put(|_| Op::SetBlendConstants { cmd, to });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdSetBlendConstants = real.get();
                f(cmd, &to)
            }
        }

        SetShadingRate b"vkCmdSetFragmentShadingRateKHR"
            { cmd: vk::CommandBuffer, size: vk::Extent2D,
              how: [vk::FragmentShadingRateCombinerOpKHR; 2] }
        pub(super) unsafe extern "system" fn SetShadingRate(
            cmd: vk::CommandBuffer,
            size: *const vk::Extent2D,
            how: *const [vk::FragmentShadingRateCombinerOpKHR; 2],
        ) {
            // SAFETY: the caller's.
            let (size, how) = unsafe { (*size, *how) };
            put(|_| Op::SetShadingRate { cmd, size, how });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdSetFragmentShadingRateKHR = real.get();
                f(cmd, &size, &how)
            }
        }

        CopyBuffer b"vkCmdCopyBuffer"
            { cmd: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, parts: Many }
        pub(super) unsafe extern "system" fn CopyBuffer(
            cmd: vk::CommandBuffer,
            src: vk::Buffer,
            dst: vk::Buffer,
            n: u32,
            parts: *const vk::BufferCopy,
        ) {
            // SAFETY: the caller's.
            put(|c| Op::CopyBuffer { cmd, src, dst, parts: unsafe { c.put(parts, n) } });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdCopyBuffer = real.get();
                f(cmd, src, dst, parts.n, from.get(parts))
            }
        }

        UpdateBuffer b"vkCmdUpdateBuffer"
            { cmd: vk::CommandBuffer, dst: vk::Buffer, at: u64, len: u64, bytes: Many }
        pub(super) unsafe extern "system" fn UpdateBuffer(
            cmd: vk::CommandBuffer,
            dst: vk::Buffer,
            at: u64,
            len: u64,
            bytes: *const std::ffi::c_void,
        ) {
            // SAFETY: the caller's. (At most 65536 bytes.)
            put(|c| Op::UpdateBuffer {
                cmd, dst, at, len,
                bytes: unsafe { c.put(bytes.cast::<u8>(), len as u32) },
            });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdUpdateBuffer = real.get();
                f(cmd, dst, at, len, from.get::<u8>(bytes).cast())
            }
        }

        CopyBufferToImage b"vkCmdCopyBufferToImage"
            { cmd: vk::CommandBuffer, src: vk::Buffer, dst: vk::Image, layout: vk::ImageLayout,
              parts: Many }
        pub(super) unsafe extern "system" fn CopyBufferToImage(
            cmd: vk::CommandBuffer,
            src: vk::Buffer,
            dst: vk::Image,
            layout: vk::ImageLayout,
            n: u32,
            parts: *const vk::BufferImageCopy,
        ) {
            // SAFETY: the caller's.
            put(|c| Op::CopyBufferToImage {
                cmd, src, dst, layout,
                parts: unsafe { c.put(parts, n) },
            });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdCopyBufferToImage = real.get();
                f(cmd, src, dst, layout, parts.n, from.get(parts))
            }
        }

        CopyImageToBuffer b"vkCmdCopyImageToBuffer"
            { cmd: vk::CommandBuffer, src: vk::Image, layout: vk::ImageLayout, dst: vk::Buffer,
              parts: Many }
        pub(super) unsafe extern "system" fn CopyImageToBuffer(
            cmd: vk::CommandBuffer,
            src: vk::Image,
            layout: vk::ImageLayout,
            dst: vk::Buffer,
            n: u32,
            parts: *const vk::BufferImageCopy,
        ) {
            // SAFETY: the caller's.
            put(|c| Op::CopyImageToBuffer {
                cmd, src, layout, dst,
                parts: unsafe { c.put(parts, n) },
            });
        }
        |op, real, from| {
            // SAFETY: as in `make`.
            unsafe {
                let f: vk::PFN_vkCmdCopyImageToBuffer = real.get();
                f(cmd, src, layout, dst, parts.n, from.get(parts))
            }
        }

        DestroyBuffer b"vkDestroyBuffer" { device: vk::Device, it: vk::Buffer }
        pub(super) unsafe extern "system" fn DestroyBuffer(
            device: vk::Device,
            it: vk::Buffer,
            with: Alloc<'_>,
        ) {
            debug_assert!(with.is_null());
            put(|_| Op::DestroyBuffer { device, it });
            hand_over_mine();
        }
        |op, real, from| {
            // SAFETY: as in `make`: nothing asked for later names it.
            unsafe {
                let f: vk::PFN_vkDestroyBuffer = real.get();
                f(device, it, std::ptr::null())
            }
        }

        DestroyImage b"vkDestroyImage" { device: vk::Device, it: vk::Image }
        pub(super) unsafe extern "system" fn DestroyImage(
            device: vk::Device,
            it: vk::Image,
            with: Alloc<'_>,
        ) {
            debug_assert!(with.is_null());
            put(|_| Op::DestroyImage { device, it });
            hand_over_mine();
        }
        |op, real, from| {
            // SAFETY: as in `make`: nothing asked for later names it.
            unsafe {
                let f: vk::PFN_vkDestroyImage = real.get();
                f(device, it, std::ptr::null())
            }
        }

        DestroyImageView b"vkDestroyImageView" { device: vk::Device, it: vk::ImageView }
        pub(super) unsafe extern "system" fn DestroyImageView(
            device: vk::Device,
            it: vk::ImageView,
            with: Alloc<'_>,
        ) {
            debug_assert!(with.is_null());
            put(|_| Op::DestroyImageView { device, it });
            hand_over_mine();
        }
        |op, real, from| {
            // SAFETY: as in `make`: nothing asked for later names it.
            unsafe {
                let f: vk::PFN_vkDestroyImageView = real.get();
                f(device, it, std::ptr::null())
            }
        }

        DestroyPipeline b"vkDestroyPipeline" { device: vk::Device, it: vk::Pipeline }
        pub(super) unsafe extern "system" fn DestroyPipeline(
            device: vk::Device,
            it: vk::Pipeline,
            with: Alloc<'_>,
        ) {
            debug_assert!(with.is_null());
            put(|_| Op::DestroyPipeline { device, it });
            hand_over_mine();
        }
        |op, real, from| {
            // SAFETY: as in `make`: nothing asked for later names it.
            unsafe {
                let f: vk::PFN_vkDestroyPipeline = real.get();
                f(device, it, std::ptr::null())
            }
        }

        DestroyPipelineLayout b"vkDestroyPipelineLayout" { device: vk::Device, it: vk::PipelineLayout }
        pub(super) unsafe extern "system" fn DestroyPipelineLayout(
            device: vk::Device,
            it: vk::PipelineLayout,
            with: Alloc<'_>,
        ) {
            debug_assert!(with.is_null());
            put(|_| Op::DestroyPipelineLayout { device, it });
            hand_over_mine();
        }
        |op, real, from| {
            // SAFETY: as in `make`: nothing asked for later names it.
            unsafe {
                let f: vk::PFN_vkDestroyPipelineLayout = real.get();
                f(device, it, std::ptr::null())
            }
        }
    }
    settling {
        BuildStructures b"vkCmdBuildAccelerationStructuresKHR"
            (cmd: vk::CommandBuffer, n: u32,
             infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
             ranges: *const *const vk::AccelerationStructureBuildRangeInfoKHR);
        BeginRenderPass b"vkCmdBeginRenderPass"
            (cmd: vk::CommandBuffer, info: *const vk::RenderPassBeginInfo<'_>,
             inside: vk::SubpassContents);
        EndRenderPass b"vkCmdEndRenderPass" (cmd: vk::CommandBuffer);
        PipelineBarrier b"vkCmdPipelineBarrier"
            (cmd: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags,
             flags: vk::DependencyFlags, n: u32, memory: *const vk::MemoryBarrier<'_>,
             buffers_n: u32, buffers: *const vk::BufferMemoryBarrier<'_>,
             images_n: u32, images: *const vk::ImageMemoryBarrier<'_>);
        BeginConditionalRendering b"vkCmdBeginConditionalRenderingEXT"
            (cmd: vk::CommandBuffer, info: *const vk::ConditionalRenderingBeginInfoEXT<'_>);
        CopyImage b"vkCmdCopyImage"
            (cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, dst: vk::Image,
             dst_layout: vk::ImageLayout, n: u32, parts: *const vk::ImageCopy);
        BlitImage b"vkCmdBlitImage"
            (cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, dst: vk::Image,
             dst_layout: vk::ImageLayout, n: u32, parts: *const vk::ImageBlit, by: vk::Filter);
        ClearColorImage b"vkCmdClearColorImage"
            (cmd: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout,
             to: *const vk::ClearColorValue, n: u32, parts: *const vk::ImageSubresourceRange);
        ClearDepthStencilImage b"vkCmdClearDepthStencilImage"
            (cmd: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout,
             to: *const vk::ClearDepthStencilValue, n: u32,
             parts: *const vk::ImageSubresourceRange);
        SetCheckpoint b"vkCmdSetCheckpointNV"
            (cmd: vk::CommandBuffer, mark: *const std::ffi::c_void);
        PushDescriptorSet b"vkCmdPushDescriptorSetKHR"
            (cmd: vk::CommandBuffer, bind_point: vk::PipelineBindPoint,
             layout: vk::PipelineLayout, set: u32, write_count: u32,
             writes: *const vk::WriteDescriptorSet<'_>);
        ResetCommandBuffer b"vkResetCommandBuffer"
            (cmd: vk::CommandBuffer, flags: vk::CommandBufferResetFlags) -> vk::Result;
        FreeCommandBuffers b"vkFreeCommandBuffers"
            (device: vk::Device, pool: vk::CommandPool, n: u32, all: Handles);
        ResetCommandPool b"vkResetCommandPool"
            (device: vk::Device, pool: vk::CommandPool, flags: vk::CommandPoolResetFlags)
            -> vk::Result;
        DestroyCommandPool b"vkDestroyCommandPool"
            (device: vk::Device, pool: vk::CommandPool, with: Alloc<'_>);
    }
}

/// What does not use a command pool, but may end or need something a call
/// still in the list names: made without the lock.
macro_rules! after_all {
    ($($S:ident $name:literal ($($a:ident: $t:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_upper_case_globals)]
        mod real_after {
            use super::Real;
            $(pub(super) static $S: Real = Real::none();)*
        }
        #[allow(non_snake_case)]
        mod after {
            use super::*;
            $(pub(super) unsafe extern "system" fn $S($($a: $t),*) $(-> $r)? {
                settle();
                // SAFETY: the caller's; the type of its own stand-in.
                let f: unsafe extern "system" fn($($t),*) $(-> $r)? =
                    unsafe { real_after::$S.get() };
                unsafe { f($($a),*) }
            })*
        }
        fn after_for(name: &[u8]) -> Option<(*const (), &'static Real)> {
            Some(match name {
                $($name => (after::$S as *const (), &real_after::$S),)*
                _ => return None,
            })
        }
    };
}

after_all! {
    DestroyQueryPool b"vkDestroyQueryPool"
        (device: vk::Device, it: vk::QueryPool, with: Alloc<'_>);
    DestroyDescriptorPool b"vkDestroyDescriptorPool"
        (device: vk::Device, it: vk::DescriptorPool, with: Alloc<'_>);
    ResetDescriptorPool b"vkResetDescriptorPool"
        (device: vk::Device, it: vk::DescriptorPool, flags: vk::DescriptorPoolResetFlags)
        -> vk::Result;
    FreeDescriptorSets b"vkFreeDescriptorSets"
        (device: vk::Device, pool: vk::DescriptorPool, n: u32, all: *const vk::DescriptorSet)
        -> vk::Result;
    DestroySwapchain b"vkDestroySwapchainKHR"
        (device: vk::Device, it: vk::SwapchainKHR, with: Alloc<'_>);
    DestroyDevice b"vkDestroyDevice" (device: vk::Device, with: Alloc<'_>);
}

static ALLOCATE: Real = Real::none();
static ALLOCATE_MEMORY: Real = Real::none();
static SUBMIT: Real = Real::none();
static SUBMIT2: Real = Real::none();

unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    // Nothing in the list can name what is new: only the pool's lock.
    let _exec = lock(&EXEC);
    // SAFETY: the caller's.
    unsafe {
        let f: vk::PFN_vkAllocateCommandBuffers = ALLOCATE.get();
        f(device, info, out)
    }
}

unsafe extern "system" fn allocate_memory(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    with: Alloc<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    // SAFETY: the caller's.
    unsafe {
        let f: vk::PFN_vkAllocateMemory = ALLOCATE_MEMORY.get();
        let r = f(device, info, with, out);
        if r != vk::Result::ERROR_OUT_OF_DEVICE_MEMORY {
            return r;
        }
        // What was destroyed a moment ago may still stand in the list.
        settle();
        f(device, info, with, out)
    }
}

/// Whether one of `cmds` could not be recorded.
fn any_failed(mut cmds: impl Iterator<Item = vk::CommandBuffer>) -> bool {
    ANY_FAILED.load(Ordering::Acquire)
        && lock(&FAILED)
            .as_ref()
            .is_some_and(|f| cmds.any(|c| f.contains(&c)))
}

unsafe extern "system" fn submit(
    queue: vk::Queue,
    n: u32,
    all: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    settle();
    let list = |p, n: u32| match n {
        0 => &[][..],
        // SAFETY: the caller's.
        n => unsafe { std::slice::from_raw_parts(p, n as usize) },
    };
    let infos: &[vk::SubmitInfo<'_>] = match n {
        0 => &[],
        // SAFETY: the caller's.
        n => unsafe { std::slice::from_raw_parts(all, n as usize) },
    };
    let mut cmds = infos.iter().flat_map(|i| {
        list(i.p_command_buffers, i.command_buffer_count)
            .iter()
            .copied()
    });
    if any_failed(&mut cmds) {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    }
    // SAFETY: the caller's.
    unsafe {
        let f: vk::PFN_vkQueueSubmit = SUBMIT.get();
        f(queue, n, all, fence)
    }
}

unsafe extern "system" fn submit2(
    queue: vk::Queue,
    n: u32,
    all: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    settle();
    let infos: &[vk::SubmitInfo2<'_>] = match n {
        0 => &[],
        // SAFETY: the caller's.
        n => unsafe { std::slice::from_raw_parts(all, n as usize) },
    };
    let mut cmds = infos.iter().flat_map(|i| {
        let slice: &[vk::CommandBufferSubmitInfo<'_>] = match i.command_buffer_info_count {
            0 => &[],
            // SAFETY: the caller's.
            m => unsafe { std::slice::from_raw_parts(i.p_command_buffer_infos, m as usize) },
        };
        slice.iter().map(|c| c.command_buffer)
    });
    if any_failed(&mut cmds) {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    }
    // SAFETY: the caller's.
    unsafe {
        let f: vk::PFN_vkQueueSubmit2 = SUBMIT2.get();
        f(queue, n, all, fence)
    }
}

static DRIVER: Real = Real::none();

/// `vkGetDeviceProcAddr` with the stand-ins.
unsafe extern "system" fn device_function(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: the caller's.
    let found = unsafe {
        let f: vk::PFN_vkGetDeviceProcAddr = DRIVER.get();
        f(device, name)
    }?;
    // SAFETY: the caller's.
    let name = unsafe { CStr::from_ptr(name) }.to_bytes();
    let (here, real) = match name {
        b"vkAllocateCommandBuffers" => (allocate as *const (), &ALLOCATE),
        b"vkAllocateMemory" => (allocate_memory as *const (), &ALLOCATE_MEMORY),
        b"vkQueueSubmit" => (submit as *const (), &SUBMIT),
        b"vkQueueSubmit2" => (submit2 as *const (), &SUBMIT2),
        _ => match stand_in_for(name).or_else(|| after_for(name)) {
            Some(s) => s,
            // One made at once would overtake those in the list. (Not found,
            // its caller says so by name.)
            None if name.starts_with(b"vkCmd") => return None,
            None => return Some(found),
        },
    };
    real.0.store(found as *mut (), Ordering::Relaxed);
    // SAFETY: a function, of the type `name` has.
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(here) })
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("STRATA_RECORD_THREAD").is_ok_and(|v| v.trim() == "0"))
}

/// `instance`, from which devices and their extensions get their recording
/// functions from here.
pub(crate) fn hooked(instance: ash::Instance) -> ash::Instance {
    if !on() || std::thread::available_parallelism().map_or(1, usize::from) < 4 {
        return instance;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("strata-record".into())
            .spawn(run)
            .is_ok()
    });
    let mut first = instance.fp_v1_0().clone();
    if !started || first.get_device_proc_addr as usize == device_function as *const () as usize {
        return instance;
    }
    DRIVER
        .0
        .store(first.get_device_proc_addr as *mut (), Ordering::Relaxed);
    first.get_device_proc_addr = device_function;
    ash::Instance::from_parts_1_3(
        instance.handle(),
        first,
        instance.fp_v1_1().clone(),
        instance.fp_v1_3().clone(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recording call with no stand-in is one the device does not have.
    #[test]
    fn every_recording_call_of_the_sources_has_a_stand_in() {
        fn look(dir: &std::path::Path, names: &mut HashSet<String>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    look(&p, names);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    for (at, _) in text.match_indices(".cmd_") {
                        let name: String = text[at + 5..]
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if text[at + 5 + name.len()..].starts_with(['(', ')']) {
                            names.insert(name);
                        }
                    }
                }
            }
        }
        let mut names = HashSet::new();
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for c in ["strata-gpu/src", "strata-hle/src", "strata-cli/src"] {
            look(&here.parent().unwrap().join(c), &mut names);
        }
        // Ours, not Vulkan's.
        for own in ["pool_trim", "count", "pool"] {
            names.remove(own);
        }
        assert!(names.len() > 40, "{names:?}");
        for n in &names {
            let plain: String = n
                .trim_end_matches("_ext")
                .trim_end_matches("_khr")
                .split('_')
                .map(|w| w[..1].to_uppercase() + &w[1..])
                .collect();
            let found = ["", "KHR", "EXT", "AMD", "NV"]
                .iter()
                .any(|tail| stand_in_for(format!("vkCmd{plain}{tail}").as_bytes()).is_some());
            assert!(found, "cmd_{n} has no stand-in");
        }
    }

    #[test]
    fn arrays_come_out_as_they_went_in() {
        let mut c = Chunk::default();
        let bytes = [1u8, 2, 3, 4, 5];
        let wide = [7u64, 8, 9];
        // SAFETY: whole arrays, and the empty one is not read.
        let (a, none, b) = unsafe {
            (
                c.put(bytes.as_ptr(), 5),
                c.put(std::ptr::null::<u32>(), 0),
                c.put(wide.as_ptr(), 3),
            )
        };
        // SAFETY: as long as they were put.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(c.get::<u8>(a), 5), bytes);
            assert_eq!(std::slice::from_raw_parts(c.get::<u64>(b), 3), wide);
        }
        assert_eq!(none.n, 0);
        assert!(size_of::<Op>() <= 72, "{}", size_of::<Op>());
    }

    #[test]
    fn adaptive_spin_parsing_and_stage_selection() {
        assert!(parse_record_spin(None));
        assert!(parse_record_spin(Some("1")));
        assert!(parse_record_spin(Some("true")));
        assert!(!parse_record_spin(Some("0")));
        assert!(!parse_record_spin(Some("off")));
        assert!(!parse_record_spin(Some("FALSE")));

        assert_eq!(
            select_wait_stage(Duration::from_micros(10), true, false),
            WaitStage::Spin
        );
        assert_eq!(
            select_wait_stage(Duration::from_micros(10), true, true),
            WaitStage::Yield
        );
        assert_eq!(
            select_wait_stage(Duration::from_millis(1), true, true),
            WaitStage::Nap
        );
        assert_eq!(select_wait_stage(IDLE, true, true), WaitStage::Park);
        assert_eq!(
            select_wait_stage(Duration::from_micros(10), false, false),
            WaitStage::Nap
        );
    }

    /// What recording costs the thread that asks for it. Run it once as it is
    /// and once with `STRATA_RECORD_THREAD=0`.
    #[test]
    #[ignore = "a measurement"]
    fn what_recording_costs_its_caller() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let dev = &runner.device;
        let pool = runner.cmd_pool;
        // SAFETY: a buffer of its own, never submitted; the pool is locked.
        unsafe {
            let _pool = runner.cmd_pool_lock.lock().unwrap();
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(128)];
            let layout = dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
                    None,
                )
                .unwrap();
            let cmd = dev
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let all = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
            let bytes = [3u8; 128];
            // `void main() {}`, one lane.
            let nothing: [u32; 33] = [
                0x0723_0203,
                0x0001_0300,
                0,
                5,
                0,
                0x0002_0011,
                1,
                0x0003_000e,
                0,
                1,
                0x0005_000f,
                5,
                3,
                0x6e69_616d,
                0,
                0x0006_0010,
                3,
                17,
                1,
                1,
                1,
                0x0002_0013,
                1,
                0x0003_0021,
                2,
                1,
                0x0005_0036,
                1,
                3,
                0,
                2,
                0x0002_00f8,
                4,
            ];
            let mut code = nothing.to_vec();
            code.extend([0x0001_00fd, 0x0001_0038]);
            let module = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .unwrap();
            let make = || {
                dev.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(module)
                                .name(c"main"),
                        )],
                    None,
                )
                .unwrap()[0]
            };
            let pipelines = [make(), make()];
            const GROUPS: u32 = 10_000;
            for _ in 0..6 {
                dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                let mut asked = Vec::with_capacity(GROUPS as usize);
                for k in 0..GROUPS {
                    let c = Instant::now();
                    dev.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&all),
                    );
                    dev.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    let p = pipelines[k as usize & 1];
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p);
                    dev.cmd_dispatch(cmd, 1, 1, 1);
                    asked.push(c.elapsed().as_nanos() as u64);
                    // The replay's own work between two of them.
                    while c.elapsed() < Duration::from_micros(8) {
                        std::hint::spin_loop();
                    }
                }
                let s = Instant::now();
                dev.end_command_buffer(cmd).unwrap();
                settle();
                let sum: u64 = asked.iter().sum();
                asked.sort_unstable();
                println!(
                    "{} ns a group (half under {}, nine of ten under {}, most {}), {:.2} ms to settle",
                    sum / u64::from(GROUPS),
                    asked[asked.len() / 2],
                    asked[asked.len() * 9 / 10],
                    asked[asked.len() - 1],
                    s.elapsed().as_secs_f64() * 1e3
                );
            }
            println!("{:?}", report());
            dev.free_command_buffers(pool, &[cmd]);
            for p in pipelines {
                dev.destroy_pipeline(p, None);
            }
            dev.destroy_shader_module(module, None);
            dev.destroy_pipeline_layout(layout, None);
        }
    }
}
