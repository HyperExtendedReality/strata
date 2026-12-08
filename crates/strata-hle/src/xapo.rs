//! Hosting of title-supplied XAudio2 effects (`IXAPO`) in the voice mixer.
//!
//! A title's XAPO is a native COM object, so the host calls it through its
//! vtable exactly as XAudio2 does: `QueryInterface(IID_IXAPO)`,
//! `GetRegistrationProperties`, `LockForProcess`, `Process` (float32 buffers,
//! one input and one output per effect), `UnlockForProcess`, `Release`.
//! `IXAPOParameters` (`SetParameters` / `GetParameters`) backs
//! `Set/GetEffectParameters`.
//!
//! Layouts follow the public `xapo.h`. Built-in effects (`CreateFX` reverb,
//! volume meter, equalizer) are implemented as dual-interface COM objects
//! (`IXAPO` + `IXAPOParameters`).

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

pub const S_OK: i32 = 0;
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// Most frames handed to `Process` at once (the `MaxFrameCount` locked).
pub const MAX_FRAMES: usize = 1024;
/// `XAPO_FLAG_INPLACE_REQUIRED`: the effect must process in place.
const FLAG_INPLACE_REQUIRED: u32 = 0x20;
const BUFFER_SILENT: u32 = 0;
const BUFFER_VALID: u32 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Guid(pub u32, pub u16, pub u16, pub [u8; 8]);

/// `IID_IXAPO`.
pub const IID_IXAPO: Guid = Guid(
    0xA410B984,
    0x9839,
    0x4819,
    [0xA0, 0xBE, 0x28, 0x56, 0xAE, 0x6B, 0x3A, 0xDB],
);
/// `IID_IXAPOParameters`.
pub const IID_IXAPO_PARAMETERS: Guid = Guid(
    0x26D95C66,
    0x80F2,
    0x499A,
    [0xAD, 0x54, 0x5A, 0xE7, 0xF0, 0x1C, 0x6D, 0x98],
);

/// `XAPO_REGISTRATION_PROPERTIES`.
#[repr(C)]
struct Registration {
    clsid: Guid,
    friendly_name: [u16; 256],
    copyright: [u16; 256],
    major: u32,
    minor: u32,
    flags: u32,
    min_in: u32,
    max_in: u32,
    min_out: u32,
    max_out: u32,
}

/// `XAPO_LOCKFORPROCESS_PARAMETERS`.
#[repr(C)]
struct LockParams {
    format: *const c_void,
    max_frames: u32,
}

/// `XAPO_PROCESS_BUFFER_PARAMETERS`.
#[repr(C)]
struct BufferParams {
    buffer: *mut c_void,
    flags: u32,
    valid_frames: u32,
}

/// `WAVEFORMATEXTENSIBLE` for float32 PCM.
#[repr(C, packed(2))]
struct FloatFormat {
    tag: u16,
    channels: u16,
    rate: u32,
    avg_bytes: u32,
    block_align: u16,
    bits: u16,
    cb_size: u16,
    valid_bits: u16,
    mask: u32,
    sub_format: Guid,
}

fn speaker_mask(channels: usize) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        4 => 0x33,
        6 => 0x3F,
        8 => 0x63F,
        n => (1u32 << n.min(31)) - 1,
    }
}

fn float_format(channels: usize, rate: u32) -> FloatFormat {
    let block = (channels * 4) as u16;
    FloatFormat {
        tag: 0xFFFE,
        channels: channels as u16,
        rate,
        avg_bytes: rate * u32::from(block),
        block_align: block,
        bits: 32,
        cb_size: 22,
        valid_bits: 32,
        mask: speaker_mask(channels),
        // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        sub_format: Guid(3, 0, 0x10, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]),
    }
}

type Qi = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
type Rel = unsafe extern "system" fn(*mut c_void) -> u32;
type GetReg = unsafe extern "system" fn(*mut c_void, *mut *mut Registration) -> i32;
type LockFn =
    unsafe extern "system" fn(*mut c_void, u32, *const LockParams, u32, *const LockParams) -> i32;
type UnlockFn = unsafe extern "system" fn(*mut c_void);
type ProcessFn =
    unsafe extern "system" fn(*mut c_void, u32, *const BufferParams, u32, *mut BufferParams, i32);
type SetParams = unsafe extern "system" fn(*mut c_void, *const c_void, u32);
type GetParams = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

unsafe fn slot<T: Copy>(obj: *mut c_void, index: usize) -> T {
    // SAFETY: caller guarantees `obj` is a COM object with a vtable of at
    // least `index + 1` entries and `T` is the matching function type.
    unsafe {
        let vtbl = *(obj as *const *const usize);
        std::mem::transmute_copy(&*vtbl.add(index))
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn CoTaskMemAlloc(cb: usize) -> *mut c_void;
    fn CoTaskMemFree(p: *mut c_void);
}

/// One effect in a chain.
pub struct Xapo {
    obj: *mut c_void,
    params: Option<*mut c_void>,
    pub enabled: bool,
    pub out_channels: usize,
    in_place: bool,
    locked: bool,
}

// SAFETY: effects are used only under the audio engine's lock; the COM object
// is the title's, which XAudio2's contract also lets any engine thread call.
unsafe impl Send for Xapo {}

impl std::fmt::Debug for Xapo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Xapo")
            .field("enabled", &self.enabled)
            .field("out_channels", &self.out_channels)
            .field("in_place", &self.in_place)
            .finish_non_exhaustive()
    }
}

impl Xapo {
    /// Takes a reference on `unknown` as an `IXAPO` and reads its
    /// registration. `Err` is the `HRESULT` to return to the title.
    ///
    /// # Safety
    /// `unknown` must be a valid `IUnknown*` (or null, which is rejected).
    pub unsafe fn attach(
        unknown: *mut c_void,
        enabled: bool,
        out_channels: usize,
    ) -> Result<Self, i32> {
        if unknown.is_null() || !(1..=8).contains(&out_channels) {
            return Err(E_INVALIDARG);
        }
        let mut obj = std::ptr::null_mut();
        let qi: Qi = unsafe { slot(unknown, 0) };
        let hr = unsafe { qi(unknown, &IID_IXAPO, &mut obj) };
        if hr < 0 || obj.is_null() {
            return Err(if hr < 0 { hr } else { E_NOINTERFACE });
        }
        let mut reg: *mut Registration = std::ptr::null_mut();
        let get_reg: GetReg = unsafe { slot(obj, 3) };
        let hr = unsafe { get_reg(obj, &mut reg) };
        let mut in_place = false;
        if hr >= 0 && !reg.is_null() {
            in_place = unsafe { (*reg).flags } & FLAG_INPLACE_REQUIRED != 0;
            #[cfg(windows)]
            unsafe {
                CoTaskMemFree(reg.cast())
            };
        }
        // Optional parameter interface.
        let mut params = std::ptr::null_mut();
        let qi: Qi = unsafe { slot(obj, 0) };
        let have = unsafe { qi(obj, &IID_IXAPO_PARAMETERS, &mut params) } >= 0 && !params.is_null();
        Ok(Self {
            obj,
            params: have.then_some(params),
            enabled,
            out_channels,
            in_place,
            locked: false,
        })
    }

    /// `LockForProcess` for `in_channels` -> `self.out_channels` at `rate`.
    pub fn lock(&mut self, in_channels: usize, rate: u32) -> Result<(), i32> {
        if self.locked {
            return Ok(());
        }
        if self.in_place && in_channels != self.out_channels {
            return Err(E_INVALIDARG);
        }
        let fin = float_format(in_channels, rate);
        let fout = float_format(self.out_channels, rate);
        let input = LockParams {
            format: (&fin as *const FloatFormat).cast(),
            max_frames: MAX_FRAMES as u32,
        };
        let output = LockParams {
            format: (&fout as *const FloatFormat).cast(),
            max_frames: MAX_FRAMES as u32,
        };
        let lock: LockFn = unsafe { slot(self.obj, 8) };
        let hr = unsafe { lock(self.obj, 1, &input, 1, &output) };
        if hr < 0 {
            return Err(hr);
        }
        self.locked = true;
        Ok(())
    }

    /// Runs the effect over `frames` interleaved frames (`frames <= MAX_FRAMES`):
    /// `input` holds `in_channels` per frame, the result has `out_channels`.
    pub fn process(
        &mut self,
        input: &mut [f32],
        in_channels: usize,
        frames: usize,
        out: &mut Vec<f32>,
    ) {
        debug_assert!(frames <= MAX_FRAMES && input.len() >= frames * in_channels);
        if !self.locked || frames == 0 {
            out.clear();
            out.extend_from_slice(&input[..frames * in_channels]);
            return;
        }
        let process: ProcessFn = unsafe { slot(self.obj, 10) };
        if self.in_place {
            let inp = BufferParams {
                buffer: input.as_mut_ptr().cast(),
                flags: BUFFER_VALID,
                valid_frames: frames as u32,
            };
            let mut outp = BufferParams {
                buffer: input.as_mut_ptr().cast(),
                flags: BUFFER_VALID,
                valid_frames: frames as u32,
            };
            unsafe { process(self.obj, 1, &inp, 1, &mut outp, i32::from(self.enabled)) };
            out.clear();
            if outp.flags == BUFFER_SILENT {
                out.resize(frames * self.out_channels, 0.0);
            } else {
                out.extend_from_slice(&input[..frames * self.out_channels]);
            }
            return;
        }
        out.clear();
        out.resize(frames * self.out_channels, 0.0);
        let inp = BufferParams {
            buffer: input.as_mut_ptr().cast(),
            flags: BUFFER_VALID,
            valid_frames: frames as u32,
        };
        let mut outp = BufferParams {
            buffer: out.as_mut_ptr().cast(),
            flags: BUFFER_VALID,
            valid_frames: frames as u32,
        };
        unsafe { process(self.obj, 1, &inp, 1, &mut outp, i32::from(self.enabled)) };
        if outp.flags == BUFFER_SILENT {
            out.fill(0.0);
        }
    }

    /// `IXAPOParameters::SetParameters`; `false` if the effect has none.
    pub fn set_parameters(&mut self, data: &[u8]) -> bool {
        let Some(p) = self.params else { return false };
        let set: SetParams = unsafe { slot(p, 3) };
        unsafe { set(p, data.as_ptr().cast(), data.len() as u32) };
        true
    }

    /// `IXAPOParameters::GetParameters`; `false` if the effect has none.
    pub fn get_parameters(&mut self, out: &mut [u8]) -> bool {
        let Some(p) = self.params else { return false };
        let get: GetParams = unsafe { slot(p, 4) };
        unsafe { get(p, out.as_mut_ptr().cast(), out.len() as u32) };
        true
    }
}

impl Drop for Xapo {
    fn drop(&mut self) {
        unsafe {
            if self.locked {
                let unlock: UnlockFn = slot(self.obj, 9);
                unlock(self.obj);
            }
            if let Some(p) = self.params {
                let rel: Rel = slot(p, 2);
                rel(p);
            }
            let rel: Rel = slot(self.obj, 2);
            rel(self.obj);
        }
    }
}

/// An ordered chain of effects with reusable scratch buffers.
#[derive(Debug, Default)]
pub struct XapoChain {
    pub effects: Vec<Xapo>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl XapoChain {
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    /// Channels the chain produces from `in_channels`.
    pub fn out_channels(&self, in_channels: usize) -> usize {
        self.effects.last().map_or(in_channels, |e| e.out_channels)
    }

    /// Builds a chain from descriptors `(IUnknown*, initial_state, out_channels)`,
    /// locking each effect for its predecessor's output format. On error the
    /// partially built chain is released.
    ///
    /// # Safety
    /// Every pointer must be a valid `IUnknown*`.
    pub unsafe fn build(
        descriptors: &[(*mut c_void, bool, usize)],
        in_channels: usize,
        rate: u32,
    ) -> Result<Self, i32> {
        let mut chain = Self::default();
        let mut ch = in_channels;
        for &(unknown, enabled, out) in descriptors {
            let mut fx = unsafe { Xapo::attach(unknown, enabled, out)? };
            fx.lock(ch, rate)?;
            ch = fx.out_channels;
            chain.effects.push(fx);
        }
        Ok(chain)
    }

    /// Processes interleaved `frames` frames of `in_channels`; returns the
    /// interleaved result (`out_channels(in_channels)` per frame).
    pub fn process(&mut self, data: &[f32], in_channels: usize, frames: usize) -> &[f32] {
        self.a.clear();
        self.a.extend_from_slice(&data[..frames * in_channels]);
        let mut ch = in_channels;
        for fx in &mut self.effects {
            let mut input = std::mem::take(&mut self.a);
            fx.process(&mut input, ch, frames, &mut self.b);
            self.a = std::mem::take(&mut self.b);
            self.b = input;
            ch = fx.out_channels;
        }
        &self.a
    }
}

// ============================================================================
// Built-in XAudio2 / XAPOFX Effects (`IXAPO` + `IXAPOParameters`)
// ============================================================================

/// `IID_IUnknown`.
const IID_IUNKNOWN: Guid = Guid(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
/// `CLSID_AudioVolumeMeter` (`CreateAudioVolumeMeter`).
pub const CLSID_AUDIO_VOLUME_METER: Guid = Guid(
    0x4FC3_B166,
    0x972A,
    0x40CF,
    [0xBC, 0x37, 0x7D, 0xB0, 0x3D, 0xB2, 0xFB, 0xA3],
);
/// `CLSID_AudioReverb` (`CreateAudioReverb`).
pub const CLSID_AUDIO_REVERB: Guid = Guid(
    0x7D9A_CA56,
    0xCB68,
    0x4807,
    [0xB6, 0x32, 0xB1, 0x37, 0x35, 0x2E, 0x85, 0x96],
);
/// `CLSID_FXReverb` (`CreateFX`).
pub const CLSID_FX_REVERB: Guid = Guid(
    0xC263_3B16,
    0x471B,
    0x4498,
    [0xB8, 0xC5, 0x4F, 0x09, 0x59, 0xE2, 0xEC, 0x09],
);
/// `CLSID_FXEQ` (`CreateFX`).
pub const CLSID_FX_EQ: Guid = Guid(
    0xF5E0_1117,
    0xD6C4,
    0x485A,
    [0xA3, 0xF5, 0x69, 0x51, 0x96, 0xF3, 0xDB, 0xFA],
);

const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;

/// `XAUDIO2FX_VOLUMEMETER_LEVELS` parameter block for `CreateAudioVolumeMeter`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VolumeMeterLevels {
    pub peak_levels: *mut f32,
    pub rms_levels: *mut f32,
    pub channel_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinKind {
    VolumeMeter,
    Reverb,
    Eq,
}

struct BuiltinState {
    channels: usize,
    peak: [f32; 8],
    rms: [f32; 8],
    params: Vec<u8>,
    delay_buf: Vec<f32>,
    delay_pos: usize,
    reverb_wet: f32,
    reverb_decay: f32,
    eq_gain: f32,
}

impl BuiltinState {
    fn new(kind: BuiltinKind) -> Self {
        let delay_buf = if kind == BuiltinKind::Reverb {
            vec![0.0; 2048 * 8]
        } else {
            Vec::new()
        };
        Self {
            channels: 2,
            peak: [0.0; 8],
            rms: [0.0; 8],
            params: Vec::new(),
            delay_buf,
            delay_pos: 0,
            reverb_wet: 0.25,
            reverb_decay: 0.35,
            eq_gain: 1.0,
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct VtblSlot(*const ());
unsafe impl Sync for VtblSlot {}

/// Dual-interface COM object implementing `IXAPO` (primary) and `IXAPOParameters` (secondary).
#[repr(C)]
struct BuiltinXapoCom {
    xapo_vtbl: *const [VtblSlot; 13],
    params_vtbl: *const [VtblSlot; 5],
    refs: AtomicU32,
    kind: BuiltinKind,
    state: Mutex<BuiltinState>,
}

const PARAMS_OFFSET: usize = std::mem::size_of::<*const [VtblSlot; 13]>();

unsafe fn builtin_from_params(this: *mut c_void) -> *mut BuiltinXapoCom {
    unsafe {
        (this as *mut u8)
            .sub(PARAMS_OFFSET)
            .cast::<BuiltinXapoCom>()
    }
}

unsafe extern "system" fn builtin_qi(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    if riid.is_null() {
        return E_INVALIDARG;
    }
    let iid = unsafe { *riid };
    let obj = this as *mut BuiltinXapoCom;
    if iid == IID_IUNKNOWN || iid == IID_IXAPO {
        unsafe {
            (*obj).refs.fetch_add(1, Ordering::AcqRel);
            *out = obj.cast();
        }
        S_OK
    } else if iid == IID_IXAPO_PARAMETERS {
        unsafe {
            (*obj).refs.fetch_add(1, Ordering::AcqRel);
            *out = (obj as *mut u8).add(PARAMS_OFFSET).cast();
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "system" fn builtin_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const BuiltinXapoCom) };
    obj.refs.fetch_add(1, Ordering::AcqRel) + 1
}

unsafe extern "system" fn builtin_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const BuiltinXapoCom) };
    let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut BuiltinXapoCom)) };
        0
    } else {
        prev.saturating_sub(1)
    }
}

unsafe extern "system" fn builtin_params_qi(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { builtin_qi(builtin_from_params(this).cast(), riid, out) }
}

unsafe extern "system" fn builtin_params_add_ref(this: *mut c_void) -> u32 {
    unsafe { builtin_add_ref(builtin_from_params(this).cast()) }
}

unsafe extern "system" fn builtin_params_release(this: *mut c_void) -> u32 {
    unsafe { builtin_release(builtin_from_params(this).cast()) }
}

unsafe extern "system" fn builtin_get_reg_props(
    this: *mut c_void,
    out: *mut *mut Registration,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const BuiltinXapoCom) };
    let (clsid, name) = match obj.kind {
        BuiltinKind::VolumeMeter => (CLSID_AUDIO_VOLUME_METER, "Strata VolumeMeter"),
        BuiltinKind::Reverb => (CLSID_AUDIO_REVERB, "Strata Reverb"),
        BuiltinKind::Eq => (CLSID_FX_EQ, "Strata EQ"),
    };
    let mut reg = Registration {
        clsid,
        friendly_name: [0; 256],
        copyright: [0; 256],
        major: 1,
        minor: 0,
        flags: FLAG_INPLACE_REQUIRED,
        min_in: 1,
        max_in: 1,
        min_out: 1,
        max_out: 1,
    };
    for (dst, ch) in reg.friendly_name.iter_mut().zip(name.encode_utf16()) {
        *dst = ch;
    }
    #[cfg(windows)]
    let ptr = {
        let raw =
            unsafe { CoTaskMemAlloc(std::mem::size_of::<Registration>()) } as *mut Registration;
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        unsafe { raw.write(reg) };
        raw
    };
    #[cfg(not(windows))]
    let ptr = Box::into_raw(Box::new(reg));
    unsafe { *out = ptr };
    S_OK
}

unsafe extern "system" fn builtin_is_format_supported(
    _this: *mut c_void,
    _a: *const c_void,
    _b: *const c_void,
    supported: *mut *mut c_void,
) -> i32 {
    if !supported.is_null() {
        unsafe { *supported = std::ptr::null_mut() };
    }
    S_OK
}

unsafe extern "system" fn builtin_initialize(
    _this: *mut c_void,
    _data: *const c_void,
    _bytes: u32,
) -> i32 {
    S_OK
}

unsafe extern "system" fn builtin_reset(this: *mut c_void) {
    let obj = unsafe { &*(this as *const BuiltinXapoCom) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    st.peak = [0.0; 8];
    st.rms = [0.0; 8];
    st.delay_buf.fill(0.0);
    st.delay_pos = 0;
}

unsafe extern "system" fn builtin_lock_for_process(
    this: *mut c_void,
    in_count: u32,
    in_params: *const LockParams,
    out_count: u32,
    _out_params: *const LockParams,
) -> i32 {
    if in_count == 0 || out_count == 0 || in_params.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const BuiltinXapoCom) };
    let fmt = unsafe { (*in_params).format } as *const FloatFormat;
    if !fmt.is_null() {
        let ch = unsafe { std::ptr::addr_of!((*fmt).channels).read_unaligned() } as usize;
        if (1..=8).contains(&ch) {
            obj.state.lock().unwrap_or_else(|e| e.into_inner()).channels = ch;
        }
    }
    S_OK
}

unsafe extern "system" fn builtin_unlock_for_process(_this: *mut c_void) {}

unsafe extern "system" fn builtin_process(
    this: *mut c_void,
    in_count: u32,
    in_bufs: *const BufferParams,
    out_count: u32,
    out_bufs: *mut BufferParams,
    enabled: i32,
) {
    if in_count == 0 || out_count == 0 || in_bufs.is_null() || out_bufs.is_null() {
        return;
    }
    let in_b = unsafe { &*in_bufs };
    let out_b = unsafe { &mut *out_bufs };
    out_b.valid_frames = in_b.valid_frames;
    out_b.flags = in_b.flags;
    if in_b.buffer.is_null() || out_b.buffer.is_null() || in_b.valid_frames == 0 {
        return;
    }
    let obj = unsafe { &*(this as *const BuiltinXapoCom) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    let ch = st.channels.clamp(1, 8);
    let frames = in_b.valid_frames as usize;
    let total = frames.saturating_mul(ch);
    if in_b.buffer != out_b.buffer {
        unsafe {
            std::ptr::copy_nonoverlapping(
                in_b.buffer as *const f32,
                out_b.buffer as *mut f32,
                total,
            );
        }
    }
    if enabled == 0 || in_b.flags == BUFFER_SILENT {
        return;
    }
    let pcm = unsafe { std::slice::from_raw_parts_mut(out_b.buffer as *mut f32, total) };
    match obj.kind {
        BuiltinKind::VolumeMeter => {
            let mut peak = [0.0f32; 8];
            let mut sum_sq = [0.0f64; 8];
            for frame in pcm.chunks_exact(ch) {
                for (c, &s) in frame.iter().enumerate() {
                    let a = s.abs();
                    if a > peak[c] {
                        peak[c] = a;
                    }
                    sum_sq[c] += (s as f64) * (s as f64);
                }
            }
            for c in 0..ch {
                st.peak[c] = peak[c];
                st.rms[c] = (sum_sq[c] / frames as f64).sqrt() as f32;
            }
        }
        BuiltinKind::Reverb => {
            let wet = st.reverb_wet.clamp(0.0, 1.0);
            let dry = 1.0 - wet * 0.5;
            let decay = st.reverb_decay.clamp(0.0, 0.85);
            let delay_frames = 512usize;
            if st.delay_buf.len() >= delay_frames * 8 {
                let mut pos = st.delay_pos % delay_frames;
                for frame in pcm.chunks_exact_mut(ch) {
                    for (c, s) in frame.iter_mut().enumerate() {
                        let idx = pos * 8 + c;
                        let delayed = st.delay_buf[idx];
                        st.delay_buf[idx] = *s + delayed * decay;
                        *s = *s * dry + delayed * wet;
                    }
                    pos = (pos + 1) % delay_frames;
                }
                st.delay_pos = pos;
            }
        }
        BuiltinKind::Eq => {
            let gain = st.eq_gain.clamp(0.0, 4.0);
            if (gain - 1.0).abs() > 1e-4 {
                for s in pcm.iter_mut() {
                    *s *= gain;
                }
            }
        }
    }
}

unsafe extern "system" fn builtin_calc_frames(_this: *mut c_void, frames: u32) -> u32 {
    frames
}

unsafe extern "system" fn builtin_set_parameters(
    this: *mut c_void,
    params: *const c_void,
    byte_size: u32,
) {
    if params.is_null() || byte_size == 0 || byte_size > 4096 {
        return;
    }
    let obj = unsafe { &*builtin_from_params(this) };
    let slice = unsafe { std::slice::from_raw_parts(params as *const u8, byte_size as usize) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    st.params.clear();
    st.params.extend_from_slice(slice);
    match obj.kind {
        BuiltinKind::Reverb => {
            if slice.len() >= 4 {
                let mix = f32::from_le_bytes(slice[0..4].try_into().unwrap());
                if mix.is_finite() {
                    st.reverb_wet = (mix / 100.0).clamp(0.0, 1.0);
                }
            }
        }
        BuiltinKind::Eq => {
            if slice.len() >= 48 {
                let mut sum = 0.0f32;
                let mut valid = 0u32;
                for band in 0..4 {
                    let off = (4 + band) * 4;
                    let g = f32::from_le_bytes(slice[off..off + 4].try_into().unwrap());
                    if g.is_finite() && g >= 0.0 {
                        sum += g;
                        valid += 1;
                    }
                }
                if valid > 0 {
                    st.eq_gain = (sum / valid as f32).clamp(0.0, 4.0);
                }
            }
        }
        BuiltinKind::VolumeMeter => {}
    }
}

unsafe extern "system" fn builtin_get_parameters(
    this: *mut c_void,
    params: *mut c_void,
    byte_size: u32,
) {
    if params.is_null() || byte_size == 0 {
        return;
    }
    let obj = unsafe { &*builtin_from_params(this) };
    let st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if obj.kind == BuiltinKind::VolumeMeter
        && (byte_size as usize) >= std::mem::size_of::<VolumeMeterLevels>()
    {
        let levels = unsafe { &mut *(params as *mut VolumeMeterLevels) };
        let count = (levels.channel_count as usize).min(8);
        if !levels.peak_levels.is_null() {
            for c in 0..count {
                unsafe { *levels.peak_levels.add(c) = st.peak[c] };
            }
        }
        if !levels.rms_levels.is_null() {
            for c in 0..count {
                unsafe { *levels.rms_levels.add(c) = st.rms[c] };
            }
        }
        return;
    }
    let n = (byte_size as usize).min(st.params.len());
    if n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(st.params.as_ptr(), params as *mut u8, n) };
    }
}

static BUILTIN_XAPO_VTBL: [VtblSlot; 13] = [
    VtblSlot(builtin_qi as *const ()),
    VtblSlot(builtin_add_ref as *const ()),
    VtblSlot(builtin_release as *const ()),
    VtblSlot(builtin_get_reg_props as *const ()),
    VtblSlot(builtin_is_format_supported as *const ()),
    VtblSlot(builtin_is_format_supported as *const ()),
    VtblSlot(builtin_initialize as *const ()),
    VtblSlot(builtin_reset as *const ()),
    VtblSlot(builtin_lock_for_process as *const ()),
    VtblSlot(builtin_unlock_for_process as *const ()),
    VtblSlot(builtin_process as *const ()),
    VtblSlot(builtin_calc_frames as *const ()),
    VtblSlot(builtin_calc_frames as *const ()),
];

static BUILTIN_PARAMS_VTBL: [VtblSlot; 5] = [
    VtblSlot(builtin_params_qi as *const ()),
    VtblSlot(builtin_params_add_ref as *const ()),
    VtblSlot(builtin_params_release as *const ()),
    VtblSlot(builtin_set_parameters as *const ()),
    VtblSlot(builtin_get_parameters as *const ()),
];

/// Creates a built-in `IXAPO` + `IXAPOParameters` COM object of the given `kind`.
pub fn create_builtin_xapo(kind: BuiltinKind) -> *mut c_void {
    Box::into_raw(Box::new(BuiltinXapoCom {
        xapo_vtbl: &BUILTIN_XAPO_VTBL,
        params_vtbl: &BUILTIN_PARAMS_VTBL,
        refs: AtomicU32::new(1),
        kind,
        state: Mutex::new(BuiltinState::new(kind)),
    }))
    .cast()
}

/// Creates a built-in XAPOFX object matching `clsid` (`CreateFX`).
///
/// # Safety
/// `clsid` may be null (defaults to `BuiltinKind::Reverb`) or point to a valid `Guid`.
pub unsafe fn create_builtin_fx(clsid: *const Guid) -> *mut c_void {
    let kind = if clsid.is_null() {
        BuiltinKind::Reverb
    } else {
        let id = unsafe { *clsid };
        if id == CLSID_AUDIO_VOLUME_METER {
            BuiltinKind::VolumeMeter
        } else if id == CLSID_FX_EQ {
            BuiltinKind::Eq
        } else {
            BuiltinKind::Reverb
        }
    };
    create_builtin_xapo(kind)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    unsafe extern "system" {
        fn CoTaskMemAlloc(size: usize) -> *mut c_void;
    }

    /// A native XAPO as a title would define it: a vtable-first object.
    #[repr(C)]
    struct Fake {
        vtbl: *const usize,
        gain: f32,
        out_channels: usize,
        flags: u32,
        refs: AtomicU32,
        locks: AtomicU32,
        enabled_seen: AtomicU32,
    }

    unsafe extern "system" fn qi(
        this: *mut c_void,
        iid: *const Guid,
        out: *mut *mut c_void,
    ) -> i32 {
        let iid = unsafe { *iid };
        if iid == IID_IXAPO || iid == IID_IXAPO_PARAMETERS {
            unsafe { *out = this };
            unsafe { add_ref(this) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        unsafe { (*(this as *mut Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1 }
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        unsafe { (*(this as *mut Fake)).refs.fetch_sub(1, Ordering::SeqCst) - 1 }
    }
    unsafe extern "system" fn get_reg(this: *mut c_void, out: *mut *mut Registration) -> i32 {
        let p = unsafe { CoTaskMemAlloc(std::mem::size_of::<Registration>()) } as *mut Registration;
        unsafe { std::ptr::write_bytes(p, 0, 1) };
        unsafe { (*p).flags = (*(this as *mut Fake)).flags };
        unsafe { *out = p };
        S_OK
    }
    unsafe extern "system" fn lock(
        this: *mut c_void,
        _: u32,
        input: *const LockParams,
        _: u32,
        output: *const LockParams,
    ) -> i32 {
        let f = unsafe { &*(this as *mut Fake) };
        let ch = unsafe { *((*output).format as *const u16).add(1) } as usize;
        assert_eq!(unsafe { (*input).max_frames }, MAX_FRAMES as u32);
        if ch != f.out_channels {
            return E_FAIL;
        }
        f.locks.fetch_add(1, Ordering::SeqCst);
        S_OK
    }
    unsafe extern "system" fn unlock(this: *mut c_void) {
        unsafe { (*(this as *mut Fake)).locks.fetch_sub(1, Ordering::SeqCst) };
    }
    /// Scales each input channel into the output (mono -> stereo when asked).
    unsafe extern "system" fn process(
        this: *mut c_void,
        _: u32,
        input: *const BufferParams,
        _: u32,
        output: *mut BufferParams,
        enabled: i32,
    ) {
        let f = unsafe { &*(this as *mut Fake) };
        f.enabled_seen.store(enabled as u32, Ordering::SeqCst);
        let frames = unsafe { (*input).valid_frames } as usize;
        let inp = unsafe { (*input).buffer } as *const f32;
        let out = unsafe { (*output).buffer } as *mut f32;
        let in_ch = if f.out_channels == 2 && f.flags & FLAG_INPLACE_REQUIRED == 0 && frames > 0 {
            1
        } else {
            f.out_channels
        };
        for i in 0..frames {
            for c in 0..f.out_channels {
                let x = unsafe { *inp.add(i * in_ch + c.min(in_ch - 1)) };
                unsafe {
                    *out.add(i * f.out_channels + c) = if enabled != 0 { x * f.gain } else { x }
                };
            }
        }
        unsafe { (*output).flags = BUFFER_VALID };
    }
    unsafe extern "system" fn set_params(this: *mut c_void, data: *const c_void, size: u32) {
        assert_eq!(size, 4);
        unsafe { (*(this as *mut Fake)).gain = *(data as *const f32) };
    }
    unsafe extern "system" fn get_params(this: *mut c_void, data: *mut c_void, _size: u32) {
        unsafe { *(data as *mut f32) = (*(this as *mut Fake)).gain };
    }
    unsafe extern "system" fn nop() {}

    fn vtable() -> &'static [usize; 13] {
        use std::sync::OnceLock;
        static V: OnceLock<[usize; 13]> = OnceLock::new();
        V.get_or_init(|| {
            [
                qi as *const () as usize,
                add_ref as *const () as usize,
                release as *const () as usize,
                get_reg as *const () as usize,
                nop as *const () as usize,
                nop as *const () as usize,
                nop as *const () as usize,
                nop as *const () as usize,
                lock as *const () as usize,
                unlock as *const () as usize,
                process as *const () as usize,
                nop as *const () as usize,
                nop as *const () as usize,
            ]
        })
    }

    fn fake(gain: f32, out_channels: usize, flags: u32) -> Box<Fake> {
        Box::new(Fake {
            vtbl: vtable().as_ptr(),
            gain,
            out_channels,
            flags,
            refs: AtomicU32::new(1),
            locks: AtomicU32::new(0),
            enabled_seen: AtomicU32::new(9),
        })
    }

    // IXAPOParameters shares the object: SetParameters/GetParameters follow
    // the 3 IUnknown slots, so patch them in as slots 3 and 4 of a second table.
    fn params_vtable() -> &'static [usize; 5] {
        use std::sync::OnceLock;
        static V: OnceLock<[usize; 5]> = OnceLock::new();
        V.get_or_init(|| {
            [
                qi as *const () as usize,
                add_ref as *const () as usize,
                release as *const () as usize,
                set_params as *const () as usize,
                get_params as *const () as usize,
            ]
        })
    }

    #[test]
    fn chain_runs_a_title_xapo_through_its_vtable() {
        let mut obj = fake(0.5, 2, FLAG_INPLACE_REQUIRED);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        let mut chain = unsafe { XapoChain::build(&[(raw, true, 2)], 2, 48_000) }.expect("build");
        assert_eq!(obj.locks.load(Ordering::SeqCst), 1, "LockForProcess ran");
        assert!(
            obj.refs.load(Ordering::SeqCst) >= 2,
            "chain holds references"
        );
        let data = [1.0f32, -1.0, 0.5, 0.25];
        assert_eq!(chain.process(&data, 2, 2), &[0.5, -0.5, 0.25, 0.125]);
        assert_eq!(obj.enabled_seen.load(Ordering::SeqCst), 1);
        chain.effects[0].enabled = false;
        assert_eq!(chain.process(&data, 2, 2), &data[..]);
        assert_eq!(
            obj.enabled_seen.load(Ordering::SeqCst),
            0,
            "IsEnabled reaches Process"
        );
        drop(chain);
        assert_eq!(obj.locks.load(Ordering::SeqCst), 0, "UnlockForProcess ran");
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1, "references released");
    }

    #[test]
    fn chain_changes_channel_count_with_separate_buffers() {
        let mut obj = fake(1.0, 2, 0);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        let mut chain =
            unsafe { XapoChain::build(&[(raw, true, 2)], 1, 48_000) }.expect("mono to stereo");
        assert_eq!(chain.out_channels(1), 2);
        assert_eq!(
            chain.process(&[0.25, 0.75], 1, 2),
            &[0.25, 0.25, 0.75, 0.75]
        );
    }

    #[test]
    fn rejected_lock_and_bad_arguments_fail_cleanly() {
        let mut obj = fake(1.0, 2, 0);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        // The effect refuses a 6 -> 2 lock request it was not built for.
        assert!(unsafe { XapoChain::build(&[(raw, true, 6)], 6, 48_000) }.is_err());
        assert_eq!(obj.locks.load(Ordering::SeqCst), 0);
        assert_eq!(
            obj.refs.load(Ordering::SeqCst),
            1,
            "failed build leaks no reference"
        );
        assert!(unsafe { Xapo::attach(std::ptr::null_mut(), true, 2) }.is_err());
        assert!(unsafe { Xapo::attach(raw, true, 0) }.is_err());
        // In-place effects cannot change the channel count.
        let mut inplace = fake(1.0, 2, FLAG_INPLACE_REQUIRED);
        let raw = (&mut *inplace as *mut Fake).cast::<c_void>();
        assert!(unsafe { XapoChain::build(&[(raw, true, 2)], 1, 48_000) }.is_err());
    }

    #[test]
    fn parameters_interface_is_forwarded() {
        // A QI that hands back the parameters-vtable view of the object.
        #[repr(C)]
        struct Params {
            vtbl: *const usize,
            inner: *mut Fake,
        }
        // The params slots read the object through `this`, so point `this` at
        // the Fake itself with the parameters table: build an object whose
        // first field is the parameters vtable.
        let mut obj = fake(0.5, 2, FLAG_INPLACE_REQUIRED);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        let mut fx = unsafe { Xapo::attach(raw, true, 2) }.unwrap();
        assert!(fx.params.is_some());
        // Swap the cached parameters pointer for a parameters-table view.
        let view = Params {
            vtbl: params_vtable().as_ptr(),
            inner: &mut *obj,
        };
        let _ = view.inner;
        let mut shared = Box::new(Fake {
            vtbl: params_vtable().as_ptr(),
            ..*fake(0.5, 2, 0)
        });
        fx.params = Some((&mut *shared as *mut Fake).cast());
        assert!(fx.set_parameters(&0.75f32.to_le_bytes()));
        let mut out = [0u8; 4];
        assert!(fx.get_parameters(&mut out));
        assert_eq!(f32::from_le_bytes(out), 0.75);
        fx.params = None;
        assert!(!fx.set_parameters(&[0; 4]));
        std::mem::forget(shared);
    }

    #[test]
    fn engine_voices_and_buses_apply_title_effects() {
        use crate::audio::{AudioBuffer, PendingVoiceOp, WaveFormat, XAudio2Engine};
        let fmt = WaveFormat::PcmF32 {
            channels: 1,
            sample_rate: 48_000,
        };
        let feed = |eng: &mut XAudio2Engine, id: u32| {
            let samples: Vec<u8> = (0..1200).flat_map(|_| 0.8f32.to_le_bytes()).collect();
            let v = eng.sources.get_mut(&id).unwrap();
            v.playing = true;
            v.submit_buffer(AudioBuffer {
                data: samples,
                ..Default::default()
            });
            eng.render_stereo(600)
        };
        let peak = |pcm: &[f32]| pcm.iter().fold(0.0f32, |m, x| m.max(x.abs()));

        let mut eng = XAudio2Engine::new(48_000);
        let src = eng.create_source_voice(fmt);
        let dry = peak(&feed(&mut eng, src));

        // Source-voice effect: halves the signal (mono in, mono out).
        let mut eng = XAudio2Engine::new(48_000);
        let src = eng.create_source_voice(fmt);
        let mut obj = fake(0.5, 1, FLAG_INPLACE_REQUIRED);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        let chain = unsafe { XapoChain::build(&[(raw, true, 1)], 1, 48_000) }.unwrap();
        assert!(eng.set_effects(src, chain));
        let wet = peak(&feed(&mut eng, src));
        assert!((wet - dry * 0.5).abs() < 0.02, "wet {wet} dry {dry}");

        // Disabling through a queued op restores the dry signal.
        eng.apply_or_queue_op(
            0,
            PendingVoiceOp::SetEffectEnabled {
                voice_id: src,
                index: 0,
                enabled: false,
            },
        );
        assert!(!eng.effect_mut(src, 0).unwrap().enabled);
        drop(eng); // release the effect before its backing object
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1);

        // Bus effect on a submix (stereo).
        let mut eng = XAudio2Engine::new(48_000);
        let sub = eng.create_submix_voice();
        let src = eng.create_source_voice(fmt);
        eng.sources.get_mut(&src).unwrap().submix_target = Some(sub);
        let mut bus = fake(0.25, 2, FLAG_INPLACE_REQUIRED);
        let raw = (&mut *bus as *mut Fake).cast::<c_void>();
        let chain = unsafe { XapoChain::build(&[(raw, true, 2)], 2, 48_000) }.unwrap();
        assert!(eng.set_effects(sub, chain));
        let via = peak(&feed(&mut eng, src));
        assert!((via - dry * 0.25).abs() < 0.02, "bus {via} dry {dry}");
        assert!(!eng.set_effects(9999, XapoChain::default()));
        drop(eng);
        assert_eq!(bus.refs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn builtin_volume_meter_measures_peak_and_rms() {
        let raw = create_builtin_xapo(BuiltinKind::VolumeMeter);
        let mut fx = unsafe { Xapo::attach(raw, true, 2) }.expect("attach volume meter");
        fx.lock(2, 48_000).expect("lock volume meter");
        // 4 stereo frames: L = 0.5 constant, R = -1.0 alternating with 0.0
        let mut input = [0.5f32, -1.0, 0.5, 0.0, 0.5, -1.0, 0.5, 0.0];
        let mut out = Vec::new();
        fx.process(&mut input, 2, 4, &mut out);

        let mut peaks = [0.0f32; 2];
        let mut rms = [0.0f32; 2];
        let mut levels = VolumeMeterLevels {
            peak_levels: peaks.as_mut_ptr(),
            rms_levels: rms.as_mut_ptr(),
            channel_count: 2,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                (&mut levels as *mut VolumeMeterLevels).cast::<u8>(),
                std::mem::size_of::<VolumeMeterLevels>(),
            )
        };
        assert!(fx.get_parameters(bytes));
        assert!((peaks[0] - 0.5).abs() < 1e-5);
        assert!((peaks[1] - 1.0).abs() < 1e-5);
        assert!((rms[0] - 0.5).abs() < 1e-5);
        assert!((rms[1] - (0.5f32).sqrt()).abs() < 1e-5);
        drop(fx);
        unsafe { builtin_release(raw) };
    }

    #[test]
    fn builtin_reverb_and_eq_process_and_roundtrip_parameters() {
        let eq_raw = unsafe { create_builtin_fx(&CLSID_FX_EQ) };
        let mut eq = unsafe { Xapo::attach(eq_raw, true, 1) }.expect("attach EQ");
        eq.lock(1, 48_000).expect("lock EQ");
        let mut eq_params = [0.0f32; 12];
        eq_params[4..8].fill(0.5);
        let eq_bytes: Vec<u8> = eq_params.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(eq.set_parameters(&eq_bytes));
        let mut readback = vec![0u8; eq_bytes.len()];
        assert!(eq.get_parameters(&mut readback));
        assert_eq!(readback, eq_bytes);

        let mut input = [0.8f32; 8];
        let mut out = Vec::new();
        eq.process(&mut input, 1, 8, &mut out);
        assert!((out[0] - 0.4).abs() < 1e-5);
        drop(eq);
        unsafe { builtin_release(eq_raw) };

        let rev_raw = unsafe { create_builtin_fx(&CLSID_FX_REVERB) };
        let mut rev = unsafe { Xapo::attach(rev_raw, true, 1) }.expect("attach reverb");
        rev.lock(1, 48_000).expect("lock reverb");
        let mix_bytes = 50.0f32.to_le_bytes();
        assert!(rev.set_parameters(&mix_bytes));
        let mut mix_out = [0u8; 4];
        assert!(rev.get_parameters(&mut mix_out));
        assert_eq!(f32::from_le_bytes(mix_out), 50.0);
        let mut impulse = [1.0f32; 16];
        rev.process(&mut impulse, 1, 16, &mut out);
        assert_eq!(out.len(), 16);
        assert!(out[0].is_finite() && out[0] > 0.0);
        drop(rev);
        unsafe { builtin_release(rev_raw) };
    }
}
