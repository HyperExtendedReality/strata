//! Float stereo playback through ALSA (`libasound`), loaded at run time.
//!
//! The library is opened with `dlopen`, so Strata has no link-time or package
//! dependency on ALSA: a host without it simply reports the device as
//! unavailable and the audio thread keeps clocked mixing (silent), as it does
//! when a WASAPI device is missing. PulseAudio and PipeWire hosts expose the
//! same `default` PCM through their ALSA plugins.
//!
//! The function table is built from a symbol lookup closure, so the whole
//! backend is exercised in tests against fake entry points on any platform.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};

/// `SND_PCM_STREAM_PLAYBACK`.
const STREAM_PLAYBACK: c_int = 0;
/// `SND_PCM_FORMAT_FLOAT_LE`.
const FORMAT_FLOAT_LE: c_uint = 14;
/// `SND_PCM_ACCESS_RW_INTERLEAVED`.
const ACCESS_RW_INTERLEAVED: c_uint = 3;
/// `SND_PCM_NONBLOCK`.
const MODE_NONBLOCK: c_int = 1;
const EPIPE: c_int = 32;
const EAGAIN: c_int = 11;
/// Requested buffer latency (100 ms, like the WASAPI sink).
const LATENCY_US: c_uint = 100_000;
/// Soft-resample to the device rate if it cannot run at ours.
const SOFT_RESAMPLE: c_int = 1;

type OpenFn = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
type SetParamsFn =
    unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_int, c_uint) -> c_int;
type WriteiFn = unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long;
type AvailFn = unsafe extern "C" fn(*mut c_void) -> c_long;
type RecoverFn = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type CloseFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetParamsFn = unsafe extern "C" fn(*mut c_void, *mut c_ulong, *mut c_ulong) -> c_int;

/// The `libasound` entry points the sink uses.
#[derive(Clone, Copy)]
pub struct AlsaApi {
    open: OpenFn,
    set_params: SetParamsFn,
    writei: WriteiFn,
    avail_update: AvailFn,
    recover: RecoverFn,
    close: CloseFn,
    get_params: GetParamsFn,
}

impl AlsaApi {
    /// Builds the table from a symbol lookup; `None` if any symbol is missing.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<usize>) -> Option<Self> {
        // SAFETY: each address is the named libasound function, whose C
        // signature matches the corresponding type alias above.
        unsafe {
            Some(Self {
                open: std::mem::transmute::<usize, OpenFn>(lookup("snd_pcm_open")?),
                set_params: std::mem::transmute::<usize, SetParamsFn>(lookup(
                    "snd_pcm_set_params",
                )?),
                writei: std::mem::transmute::<usize, WriteiFn>(lookup("snd_pcm_writei")?),
                avail_update: std::mem::transmute::<usize, AvailFn>(lookup(
                    "snd_pcm_avail_update",
                )?),
                recover: std::mem::transmute::<usize, RecoverFn>(lookup("snd_pcm_recover")?),
                close: std::mem::transmute::<usize, CloseFn>(lookup("snd_pcm_close")?),
                get_params: std::mem::transmute::<usize, GetParamsFn>(lookup(
                    "snd_pcm_get_params",
                )?),
            })
        }
    }

    /// Loads `libasound` (Unix hosts only).
    pub fn load() -> Option<Self> {
        #[cfg(unix)]
        {
            use std::ffi::CString;
            unsafe extern "C" {
                fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
            }
            const RTLD_NOW: c_int = 2;
            for name in [c"libasound.so.2", c"libasound.so"] {
                let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    continue;
                }
                // The library stays loaded for the process: the sink's
                // function pointers must remain valid.
                let api = Self::from_lookup(|sym| {
                    let c = CString::new(sym).ok()?;
                    let p = unsafe { dlsym(handle, c.as_ptr()) };
                    (!p.is_null()).then_some(p as usize)
                });
                if api.is_some() {
                    return api;
                }
            }
            None
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
}

/// An open ALSA playback device at float stereo.
pub struct AlsaSink {
    api: AlsaApi,
    pcm: *mut c_void,
    pub buffer_frames: u32,
    pub sample_rate: u32,
}

// SAFETY: used only by the audio thread that opened it.
unsafe impl Send for AlsaSink {}

impl AlsaSink {
    /// Opens `device` (`"default"`) for float stereo at `rate`. Errors are
    /// negative `errno` values from ALSA, or `-1` when the library is missing.
    pub fn open_with(api: AlsaApi, device: &std::ffi::CStr, rate: u32) -> Result<Self, i32> {
        let mut pcm = std::ptr::null_mut();
        let rc = unsafe { (api.open)(&mut pcm, device.as_ptr(), STREAM_PLAYBACK, MODE_NONBLOCK) };
        if rc < 0 || pcm.is_null() {
            return Err(if rc < 0 { rc } else { -1 });
        }
        let rc = unsafe {
            (api.set_params)(
                pcm,
                FORMAT_FLOAT_LE,
                ACCESS_RW_INTERLEAVED,
                2,
                rate,
                SOFT_RESAMPLE,
                LATENCY_US,
            )
        };
        if rc < 0 {
            unsafe { (api.close)(pcm) };
            return Err(rc);
        }
        let (mut buffer, mut period) = (0 as c_ulong, 0 as c_ulong);
        let rc = unsafe { (api.get_params)(pcm, &mut buffer, &mut period) };
        if rc < 0 || buffer == 0 {
            unsafe { (api.close)(pcm) };
            return Err(if rc < 0 { rc } else { -1 });
        }
        // `c_ulong` is `u32` on Windows and `u64` on 64-bit Linux.
        #[allow(clippy::unnecessary_cast)]
        let buffer_frames = buffer.min(u32::MAX as c_ulong) as u32;
        Ok(Self {
            api,
            pcm,
            buffer_frames,
            sample_rate: rate,
        })
    }

    /// Opens the host's default playback device.
    pub fn open_default(rate: u32) -> Result<Self, i32> {
        let api = AlsaApi::load().ok_or(-1)?;
        Self::open_with(api, c"default", rate)
    }

    /// Frames the device buffer can take now. An underrun is recovered first.
    pub fn writable_frames(&self) -> Result<u32, i32> {
        let n = unsafe { (self.api.avail_update)(self.pcm) };
        if n < 0 {
            let rc = unsafe { (self.api.recover)(self.pcm, n as c_int, 1) };
            if rc < 0 {
                return Err(rc);
            }
            return Ok(self.buffer_frames);
        }
        Ok((n as u64).min(u64::from(self.buffer_frames)) as u32)
    }

    /// Writes interleaved stereo frames (at most [`Self::writable_frames`]).
    /// A full device (`EAGAIN`) drops nothing: the caller retries next tick.
    pub fn write_f32(&mut self, stereo: &[f32]) -> Result<(), i32> {
        if stereo.len() % 2 != 0 {
            return Err(-22); // EINVAL
        }
        let mut frames = stereo.len() / 2;
        let mut data = stereo.as_ptr();
        while frames > 0 {
            let n = unsafe { (self.api.writei)(self.pcm, data.cast(), frames as c_ulong) };
            if n >= 0 {
                let n = n as usize;
                frames -= n;
                data = unsafe { data.add(n * 2) };
                if n == 0 {
                    break;
                }
                continue;
            }
            let err = n as c_int;
            if err == -EAGAIN {
                break;
            }
            // Underrun (-EPIPE), suspend and similar: recover, then retry once.
            let rc = unsafe { (self.api.recover)(self.pcm, err, 1) };
            if rc < 0 {
                return Err(rc);
            }
            if err != -EPIPE {
                continue;
            }
        }
        Ok(())
    }
}

impl Drop for AlsaSink {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.pcm) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Fake {
        written: Vec<f32>,
        rate: u32,
        avail: c_long,
        write_script: Vec<c_long>,
        recovers: Vec<c_int>,
        closed: u32,
        format: c_uint,
        channels: c_uint,
    }
    static FAKE: Mutex<Option<Fake>> = Mutex::new(None);
    fn with<R>(f: impl FnOnce(&mut Fake) -> R) -> R {
        f(FAKE.lock().unwrap().as_mut().unwrap())
    }

    unsafe extern "C" fn open(
        pcm: *mut *mut c_void,
        _n: *const c_char,
        stream: c_int,
        mode: c_int,
    ) -> c_int {
        assert_eq!((stream, mode), (STREAM_PLAYBACK, MODE_NONBLOCK));
        unsafe { *pcm = 0x1000 as *mut c_void };
        0
    }
    unsafe extern "C" fn set_params(
        _p: *mut c_void,
        fmt: c_uint,
        access: c_uint,
        ch: c_uint,
        rate: c_uint,
        _r: c_int,
        _l: c_uint,
    ) -> c_int {
        assert_eq!(access, ACCESS_RW_INTERLEAVED);
        with(|f| {
            f.format = fmt;
            f.channels = ch;
            f.rate = rate;
        });
        0
    }
    unsafe extern "C" fn get_params(
        _p: *mut c_void,
        buffer: *mut c_ulong,
        period: *mut c_ulong,
    ) -> c_int {
        unsafe {
            *buffer = 4800;
            *period = 480;
        }
        0
    }
    unsafe extern "C" fn writei(_p: *mut c_void, data: *const c_void, frames: c_ulong) -> c_long {
        with(|f| {
            let result = if f.write_script.is_empty() {
                frames as c_long
            } else {
                f.write_script.remove(0)
            };
            if result > 0 {
                let n = (result as usize).min(frames as usize) * 2;
                f.written.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(data as *const f32, n)
                });
            }
            result
        })
    }
    unsafe extern "C" fn avail(_p: *mut c_void) -> c_long {
        with(|f| f.avail)
    }
    unsafe extern "C" fn recover(_p: *mut c_void, err: c_int, _s: c_int) -> c_int {
        with(|f| f.recovers.push(err));
        0
    }
    unsafe extern "C" fn close(_p: *mut c_void) -> c_int {
        with(|f| f.closed += 1);
        0
    }

    fn fake_api() -> AlsaApi {
        AlsaApi::from_lookup(|name| {
            Some(match name {
                "snd_pcm_open" => open as *const () as usize,
                "snd_pcm_set_params" => set_params as *const () as usize,
                "snd_pcm_writei" => writei as *const () as usize,
                "snd_pcm_avail_update" => avail as *const () as usize,
                "snd_pcm_recover" => recover as *const () as usize,
                "snd_pcm_close" => close as *const () as usize,
                "snd_pcm_get_params" => get_params as *const () as usize,
                _ => return None,
            })
        })
        .expect("all symbols present")
    }

    #[test]
    fn sink_negotiates_float_stereo_writes_recovers_and_closes() {
        *FAKE.lock().unwrap() = Some(Fake {
            avail: 1000,
            ..Default::default()
        });
        let mut sink = AlsaSink::open_with(fake_api(), c"default", 48_000).unwrap();
        with(|f| assert_eq!((f.format, f.channels, f.rate), (FORMAT_FLOAT_LE, 2, 48_000)));
        assert_eq!(sink.buffer_frames, 4800);
        assert_eq!(sink.writable_frames().unwrap(), 1000);

        sink.write_f32(&[0.5, -0.5, 0.25, -0.25]).unwrap();
        with(|f| assert_eq!(f.written, [0.5, -0.5, 0.25, -0.25]));
        assert_eq!(sink.write_f32(&[0.0; 3]), Err(-22));

        // A short write continues with the remainder; EAGAIN stops without error.
        with(|f| {
            f.written.clear();
            f.write_script = vec![1, -(EAGAIN as c_long)];
        });
        sink.write_f32(&[1.0, 1.0, 2.0, 2.0]).unwrap();
        with(|f| assert_eq!(f.written, [1.0, 1.0]));

        // An underrun is recovered and the write retried.
        with(|f| {
            f.written.clear();
            f.write_script = vec![-(EPIPE as c_long)];
        });
        sink.write_f32(&[3.0, 3.0]).unwrap();
        with(|f| {
            assert_eq!(f.recovers, [-EPIPE]);
            assert_eq!(f.written, [3.0, 3.0]);
        });

        // A failed avail query recovers and offers the whole buffer.
        with(|f| f.avail = -(EPIPE as c_long));
        assert_eq!(sink.writable_frames().unwrap(), 4800);

        drop(sink);
        with(|f| assert_eq!(f.closed, 1));
    }

    #[test]
    fn missing_symbols_or_library_report_unavailable() {
        assert!(
            AlsaApi::from_lookup(|n| (n != "snd_pcm_close").then_some(open as *const () as usize))
                .is_none()
        );
        if !cfg!(unix) {
            assert!(AlsaApi::load().is_none());
            assert_eq!(AlsaSink::open_default(48_000).err(), Some(-1));
        }
    }
}
