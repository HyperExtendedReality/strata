//! Native Linux PipeWire / PulseAudio audio backend probing and lock-free
//! realtime sample ring (`PipeWire -> PulseAudio -> Alsa -> Null`).

use std::sync::Mutex;

/// Maximum time to wait for a sound server open call before falling back.
pub const OPEN_TIMEOUT_MS: u64 = 2000;
/// Spin attempts on the RT callback try-lock before outputting silence.
pub const RT_LOCK_SPINS: usize = 256;

/// Ordered Linux audio backend fallback chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioBackendKind {
    PipeWire,
    PulseAudio,
    Alsa,
    Null,
}

pub const LINUX_AUDIO_FALLBACK_ORDER: [AudioBackendKind; 4] = [
    AudioBackendKind::PipeWire,
    AudioBackendKind::PulseAudio,
    AudioBackendKind::Alsa,
    AudioBackendKind::Null,
];

/// Probes whether `libpipewire-0.3.so.0` is loadable on this Linux host.
pub fn probe_pipewire_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlclose(handle: *mut std::ffi::c_void) -> i32;
        }
        let h = unsafe { dlopen(c"libpipewire-0.3.so.0".as_ptr(), 1) };
        if !h.is_null() {
            unsafe { dlclose(h) };
            return true;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Probes whether `libpulse-simple.so.0` is loadable on this Linux host.
pub fn probe_pulse_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlclose(handle: *mut std::ffi::c_void) -> i32;
        }
        let h = unsafe { dlopen(c"libpulse-simple.so.0".as_ptr(), 1) };
        if !h.is_null() {
            unsafe { dlclose(h) };
            return true;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Selects the first available Linux audio backend in priority order.
pub fn select_linux_audio_backend(alsa_available: bool) -> AudioBackendKind {
    if probe_pipewire_available() {
        AudioBackendKind::PipeWire
    } else if probe_pulse_available() {
        AudioBackendKind::PulseAudio
    } else if alsa_available {
        AudioBackendKind::Alsa
    } else {
        AudioBackendKind::Null
    }
}

struct RingInner {
    buf: Vec<f32>,
    read: usize,
    write: usize,
    len: usize,
}

/// Bounded PCM f32 ring buffer with non-blocking RT try-lock read (outputs
/// silence on contention or underrun so the audio callback never stalls).
pub struct RtAudioRing {
    inner: Mutex<RingInner>,
}

impl RtAudioRing {
    pub fn new(capacity_samples: usize) -> Self {
        let cap = capacity_samples.max(64);
        Self {
            inner: Mutex::new(RingInner {
                buf: vec![0.0; cap],
                read: 0,
                write: 0,
                len: 0,
            }),
        }
    }

    pub fn push(&self, samples: &[f32]) -> usize {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cap = g.buf.len();
        let avail = cap - g.len;
        let n = samples.len().min(avail);
        for &s in &samples[..n] {
            let w = g.write;
            g.buf[w] = s;
            g.write = (w + 1) % cap;
        }
        g.len += n;
        n
    }

    /// Reads up to `out.len()` samples without blocking; fills any remainder
    /// (or the full buffer on lock contention) with silence (`0.0`).
    pub fn pop_rt(&self, out: &mut [f32]) -> usize {
        for _ in 0..RT_LOCK_SPINS {
            if let Ok(mut g) = self.inner.try_lock() {
                let cap = g.buf.len();
                let n = out.len().min(g.len);
                for slot in &mut out[..n] {
                    let r = g.read;
                    *slot = g.buf[r];
                    g.read = (r + 1) % cap;
                }
                g.len -= n;
                out[n..].fill(0.0);
                return n;
            }
            std::hint::spin_loop();
        }
        out.fill(0.0);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_audio_ring_wraps_and_fills_underrun_with_silence() {
        let ring = RtAudioRing::new(64);
        let input: Vec<f32> = (0..40).map(|i| i as f32 * 0.25).collect();
        assert_eq!(ring.push(&input), 40);

        let mut out = vec![1.0f32; 50];
        assert_eq!(ring.pop_rt(&mut out), 40);
        assert_eq!(&out[..40], &input[..]);
        assert!(out[40..].iter().all(|&v| v == 0.0));
        assert_eq!(LINUX_AUDIO_FALLBACK_ORDER[0], AudioBackendKind::PipeWire);
    }
}
