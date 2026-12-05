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
//! volume meter, equalizer) are separate and remain unimplemented.

use std::ffi::c_void;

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
pub const IID_IXAPO: Guid =
    Guid(0xA410B984, 0x9839, 0x4819, [0xA0, 0xBE, 0x28, 0x56, 0xAE, 0x6B, 0x3A, 0xDB]);
/// `IID_IXAPOParameters`.
pub const IID_IXAPO_PARAMETERS: Guid =
    Guid(0x26D95C66, 0x80F2, 0x499A, [0xAD, 0x54, 0x5A, 0xE7, 0xF0, 0x1C, 0x6D, 0x98]);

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
    pub unsafe fn attach(unknown: *mut c_void, enabled: bool, out_channels: usize) -> Result<Self, i32> {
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
        Ok(Self { obj, params: have.then_some(params), enabled, out_channels, in_place, locked: false })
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
        let input = LockParams { format: (&fin as *const FloatFormat).cast(), max_frames: MAX_FRAMES as u32 };
        let output = LockParams { format: (&fout as *const FloatFormat).cast(), max_frames: MAX_FRAMES as u32 };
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
    pub fn process(&mut self, input: &mut [f32], in_channels: usize, frames: usize, out: &mut Vec<f32>) {
        debug_assert!(frames <= MAX_FRAMES && input.len() >= frames * in_channels);
        if !self.locked || frames == 0 {
            out.clear();
            out.extend_from_slice(&input[..frames * in_channels]);
            return;
        }
        let process: ProcessFn = unsafe { slot(self.obj, 10) };
        if self.in_place {
            let inp = BufferParams { buffer: input.as_mut_ptr().cast(), flags: BUFFER_VALID, valid_frames: frames as u32 };
            let mut outp = BufferParams { buffer: input.as_mut_ptr().cast(), flags: BUFFER_VALID, valid_frames: frames as u32 };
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
        let inp = BufferParams { buffer: input.as_mut_ptr().cast(), flags: BUFFER_VALID, valid_frames: frames as u32 };
        let mut outp = BufferParams { buffer: out.as_mut_ptr().cast(), flags: BUFFER_VALID, valid_frames: frames as u32 };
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

    unsafe extern "system" fn qi(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> i32 {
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
    unsafe extern "system" fn lock(this: *mut c_void, _: u32, input: *const LockParams, _: u32, output: *const LockParams) -> i32 {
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
    unsafe extern "system" fn process(this: *mut c_void, _: u32, input: *const BufferParams, _: u32, output: *mut BufferParams, enabled: i32) {
        let f = unsafe { &*(this as *mut Fake) };
        f.enabled_seen.store(enabled as u32, Ordering::SeqCst);
        let frames = unsafe { (*input).valid_frames } as usize;
        let inp = unsafe { (*input).buffer } as *const f32;
        let out = unsafe { (*output).buffer } as *mut f32;
        let in_ch = if f.out_channels == 2 && f.flags & FLAG_INPLACE_REQUIRED == 0 && frames > 0 { 1 } else { f.out_channels };
        for i in 0..frames {
            for c in 0..f.out_channels {
                let x = unsafe { *inp.add(i * in_ch + c.min(in_ch - 1)) };
                unsafe { *out.add(i * f.out_channels + c) = if enabled != 0 { x * f.gain } else { x } };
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
                qi as usize, add_ref as usize, release as usize, get_reg as usize, nop as usize,
                nop as usize, nop as usize, nop as usize, lock as usize, unlock as usize,
                process as usize, nop as usize, nop as usize,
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
        V.get_or_init(|| [qi as usize, add_ref as usize, release as usize, set_params as usize, get_params as usize])
    }

    #[test]
    fn chain_runs_a_title_xapo_through_its_vtable() {
        let mut obj = fake(0.5, 2, FLAG_INPLACE_REQUIRED);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        let mut chain = unsafe { XapoChain::build(&[(raw, true, 2)], 2, 48_000) }.expect("build");
        assert_eq!(obj.locks.load(Ordering::SeqCst), 1, "LockForProcess ran");
        assert!(obj.refs.load(Ordering::SeqCst) >= 2, "chain holds references");
        let data = [1.0f32, -1.0, 0.5, 0.25];
        assert_eq!(chain.process(&data, 2, 2), &[0.5, -0.5, 0.25, 0.125]);
        assert_eq!(obj.enabled_seen.load(Ordering::SeqCst), 1);
        chain.effects[0].enabled = false;
        assert_eq!(chain.process(&data, 2, 2), &data[..]);
        assert_eq!(obj.enabled_seen.load(Ordering::SeqCst), 0, "IsEnabled reaches Process");
        drop(chain);
        assert_eq!(obj.locks.load(Ordering::SeqCst), 0, "UnlockForProcess ran");
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1, "references released");
    }

    #[test]
    fn chain_changes_channel_count_with_separate_buffers() {
        let mut obj = fake(1.0, 2, 0);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        let mut chain = unsafe { XapoChain::build(&[(raw, true, 2)], 1, 48_000) }.expect("mono to stereo");
        assert_eq!(chain.out_channels(1), 2);
        assert_eq!(chain.process(&[0.25, 0.75], 1, 2), &[0.25, 0.25, 0.75, 0.75]);
    }

    #[test]
    fn rejected_lock_and_bad_arguments_fail_cleanly() {
        let mut obj = fake(1.0, 2, 0);
        let raw = (&mut *obj as *mut Fake).cast::<c_void>();
        // The effect refuses a 6 -> 2 lock request it was not built for.
        assert!(unsafe { XapoChain::build(&[(raw, true, 6)], 6, 48_000) }.is_err());
        assert_eq!(obj.locks.load(Ordering::SeqCst), 0);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1, "failed build leaks no reference");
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
        let view = Params { vtbl: params_vtable().as_ptr(), inner: &mut *obj };
        let _ = view.inner;
        let mut shared = Box::new(Fake { vtbl: params_vtable().as_ptr(), ..*fake(0.5, 2, 0) });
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
        let fmt = WaveFormat::PcmF32 { channels: 1, sample_rate: 48_000 };
        let feed = |eng: &mut XAudio2Engine, id: u32| {
            let samples: Vec<u8> = (0..1200).flat_map(|_| 0.8f32.to_le_bytes()).collect();
            let v = eng.sources.get_mut(&id).unwrap();
            v.playing = true;
            v.submit_buffer(AudioBuffer { data: samples, ..Default::default() });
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
        eng.apply_or_queue_op(0, PendingVoiceOp::SetEffectEnabled { voice_id: src, index: 0, enabled: false });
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
}
