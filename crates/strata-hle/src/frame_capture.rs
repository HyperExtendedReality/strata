//! Optional bounded frame capture from the title's queues and presenter.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use strata_gpu::images::GpuImage;
use strata_gpu::replay::{
    CaptureProducer, CaptureProvenance, CapturedOp, ExecutableFrame, FrameCapture,
    MAX_HISTORY_EVENTS, SurfaceSnapshot,
};
use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::ThinCommandList;

struct Pending {
    path: PathBuf,
    target_frame: u64,
    remaining: u32,
    numbered: bool,
    trace: FrameCapture,
}

static CAPTURE: Mutex<Option<Pending>> = Mutex::new(None);
static RESULT: Mutex<Option<Result<PathBuf, String>>> = Mutex::new(None);
static ARMED: AtomicBool = AtomicBool::new(false);

pub fn arm(path: PathBuf, target_frame: u64) {
    arm_range(path, target_frame, 1).expect("valid single-frame capture");
}

pub const MAX_CAPTURE_FRAMES: u32 = 16;

pub fn arm_range(path: PathBuf, target_frame: u64, count: u32) -> Result<(), String> {
    if !(1..=MAX_CAPTURE_FRAMES).contains(&count)
        || target_frame.checked_add(u64::from(count - 1)).is_none()
        || path.file_name().is_none()
    {
        return Err("invalid capture frame range or output path".into());
    }
    *RESULT.lock().unwrap() = None;
    *CAPTURE.lock().unwrap() = Some(Pending {
        path,
        target_frame,
        remaining: count,
        numbered: count > 1,
        trace: FrameCapture::default(),
    });
    ARMED.store(true, Ordering::Release);
    Ok(())
}

pub fn take_result() -> Option<Result<PathBuf, String>> {
    RESULT.lock().unwrap().take()
}

pub(crate) fn record(list: &ThinCommandList) {
    if !ARMED.load(Ordering::Acquire) {
        return;
    }
    let mut slot = CAPTURE.lock().unwrap();
    let Some(pending) = slot.as_mut() else {
        return;
    };
    if pending
        .trace
        .ops
        .len()
        .saturating_add(list.commands().len())
        >= MAX_HISTORY_EVENTS - 1
    {
        stop_at_history_limit(&mut slot);
        return;
    }
    pending.trace.record_list(list);
}

fn stop_at_history_limit(slot: &mut Option<Pending>) {
    *slot = None;
    ARMED.store(false, Ordering::Release);
    *RESULT.lock().unwrap() = Some(Err("frame capture exceeded its history event limit".into()));
}

pub(crate) fn finish(runner: &ComputeRunner, planes: &[&GpuImage], frame: &GpuImage, index: u64) {
    if !ARMED.load(Ordering::Acquire) {
        return;
    }
    let mut slot = CAPTURE.lock().unwrap();
    let Some(pending) = slot.as_mut() else {
        return;
    };
    if pending.trace.ops.len() >= MAX_HISTORY_EVENTS {
        stop_at_history_limit(&mut slot);
        return;
    }
    pending
        .trace
        .record(CapturedOp::Present { frame_index: index });
    if index < pending.target_frame {
        return;
    }
    let path = if pending.numbered {
        numbered_path(&pending.path, index)
    } else {
        pending.path.clone()
    };
    let mut trace = std::mem::take(&mut pending.trace);
    pending.remaining -= 1;
    let finished = pending.remaining == 0;
    if finished {
        *slot = None;
        ARMED.store(false, Ordering::Release);
    }
    drop(slot);
    trace.frame_index = index;
    let result = (|| {
        let planes = planes
            .iter()
            .map(|image| SurfaceSnapshot::capture(runner, image))
            .collect::<Result<Vec<_>, _>>()?;
        let output = SurfaceSnapshot::capture(runner, frame)?;
        ExecutableFrame {
            provenance: Some(CaptureProvenance::new(
                runner,
                CaptureProducer::GuestPresent,
            )),
            trace,
            planes,
            output,
        }
        .encode()
    })();
    match result.map_err(|e| e.to_string()).and_then(|bytes| {
        strata_gpu::present::write_atomic(&path, &bytes).map_err(|e| e.to_string())
    }) {
        Ok(()) => {
            eprintln!("[CAPTURE] Frame {index} saved to {}", path.display());
            if finished {
                *RESULT.lock().unwrap() = Some(Ok(path));
            }
        }
        Err(e) => {
            crate::crash::log_line(&format!("frame capture: {e}"));
            *CAPTURE.lock().unwrap() = None;
            ARMED.store(false, Ordering::Release);
            *RESULT.lock().unwrap() = Some(Err(e));
        }
    }
}

fn numbered_path(base: &std::path::Path, index: u64) -> PathBuf {
    let mut name = base.file_stem().unwrap_or_default().to_os_string();
    name.push(format!(".{index}"));
    name.push(".");
    name.push(
        base.extension()
            .unwrap_or_else(|| std::ffi::OsStr::new("scap")),
    );
    base.with_file_name(name)
}

/// Captured RGBA8 frame produced by [`ScreenshotReadbackHook`] for
/// `XAppCaptureTakeScreenshot`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedScreenshot {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Zero-cost-when-idle GPU readback hook for presented frames.
///
/// The presenter services a pending request with a readback of the final
/// composed frame (after post passes, before window upscaling). The guest
/// `XAppCaptureTakeScreenshot` API is not connected: its result contract is
/// unverified, so it still reports `E_NOTIMPL`.
#[derive(Default)]
pub struct ScreenshotReadbackHook {
    pending: AtomicBool,
    result: Mutex<ScreenshotResult>,
}

#[derive(Default)]
struct ScreenshotResult {
    latest: Option<CapturedScreenshot>,
    last_error: Option<String>,
}

impl ScreenshotReadbackHook {
    pub const fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            result: Mutex::new(ScreenshotResult {
                latest: None,
                last_error: None,
            }),
        }
    }

    /// Ends a pending request whose readback failed, keeping the reason.
    /// Returns `false` when no request was pending.
    pub fn on_present_failed(&self, reason: impl Into<String>) -> bool {
        let mut result = self.result.lock().unwrap();
        if !self.pending.swap(false, Ordering::AcqRel) {
            return false;
        }
        result.latest = None;
        result.last_error = Some(reason.into());
        true
    }

    /// Takes the reason the most recent request failed, if it did.
    pub fn take_error(&self) -> Option<String> {
        self.result.lock().unwrap().last_error.take()
    }

    /// Requests a GPU readback on the next presented frame.
    pub fn request_screenshot(&self) {
        let mut result = self.result.lock().unwrap();
        if !self.pending.load(Ordering::Acquire) {
            result.latest = None;
            result.last_error = None;
        }
        self.pending.store(true, Ordering::Release);
    }

    /// Returns whether a screenshot readback is currently pending.
    pub fn is_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    /// Called by the presenter on frame completion; copies `rgba8` only when armed.
    pub fn on_present_rgba8(&self, width: u32, height: u32, rgba8: &[u8]) -> bool {
        let mut result = self.result.lock().unwrap();
        if !self.pending.swap(false, Ordering::AcqRel) {
            return false;
        }
        let Some(expected) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n > 0)
        else {
            result.last_error = Some(format!("invalid screenshot size {width}x{height}"));
            return false;
        };
        if rgba8.len() < expected {
            result.last_error = Some("screenshot readback returned a truncated image".into());
            return false;
        }
        result.last_error = None;
        result.latest = Some(CapturedScreenshot {
            width,
            height,
            rgba8: rgba8[..expected].to_vec(),
        });
        true
    }

    /// Takes the most recently captured screenshot buffer, if ready.
    pub fn take_screenshot(&self) -> Option<CapturedScreenshot> {
        self.result.lock().unwrap().latest.take()
    }
}

/// Process-wide screenshot readback hook serviced by the presenter.
pub fn screenshot_hook() -> &'static ScreenshotReadbackHook {
    static HOOK: ScreenshotReadbackHook = ScreenshotReadbackHook::new();
    &HOOK
}

/// Converts a tightly packed 8-bit presentation readback to RGBA8. BGRA
/// formats are swizzled; sRGB variants keep their encoded bytes.
fn rgba8_from_presented(format: ash::vk::Format, mut pixels: Vec<u8>) -> Result<Vec<u8>, String> {
    use ash::vk::Format;
    match format {
        Format::R8G8B8A8_UNORM | Format::R8G8B8A8_SRGB => {}
        Format::B8G8R8A8_UNORM | Format::B8G8R8A8_SRGB => {
            for px in pixels.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
        }
        other => return Err(format!("screenshot readback does not support {other:?}")),
    }
    Ok(pixels)
}

/// Services a pending screenshot request from the presented `frame`. Does
/// nothing (and costs one atomic load) when no request is pending.
pub(crate) fn service_screenshot(runner: &ComputeRunner, frame: &GpuImage) {
    let hook = screenshot_hook();
    if !hook.is_pending() {
        return;
    }
    let shot = SurfaceSnapshot::capture(runner, frame)
        .map_err(|e| e.to_string())
        .and_then(|s| Ok((s.width, s.height, rgba8_from_presented(s.format, s.pixels)?)));
    match shot {
        Ok((width, height, rgba8)) => {
            // Records its own error when the image is malformed.
            let _ = hook.on_present_rgba8(width, height, &rgba8);
        }
        Err(e) => {
            hook.on_present_failed(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_series_has_distinct_paths() {
        let base = std::path::Path::new("fixture.scap");
        assert_eq!(numbered_path(base, 5), PathBuf::from("fixture.5.scap"));
        assert_eq!(numbered_path(base, 6), PathBuf::from("fixture.6.scap"));
        assert!(arm_range(base.into(), u64::MAX, 2).is_err());
    }

    #[test]
    fn screenshot_readback_hook_captures_only_when_armed() {
        let hook = ScreenshotReadbackHook::new();
        let frame = [0x11u8, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF];
        assert!(!hook.on_present_rgba8(2, 1, &frame));
        assert!(hook.take_screenshot().is_none());

        hook.request_screenshot();
        assert!(hook.is_pending());
        assert!(hook.on_present_rgba8(2, 1, &frame));
        assert!(!hook.is_pending());

        let shot = hook.take_screenshot().expect("captured screenshot");
        assert_eq!((shot.width, shot.height), (2, 1));
        assert_eq!(shot.rgba8, frame);
    }

    #[test]
    fn screenshot_rejects_empty_and_truncated_images() {
        let hook = ScreenshotReadbackHook::new();
        hook.request_screenshot();
        assert!(!hook.on_present_rgba8(0, 1, &[]));
        assert!(hook.take_screenshot().is_none());
        assert!(hook.take_error().is_some());
        hook.request_screenshot();
        assert!(!hook.on_present_rgba8(2, 1, &[0; 4]));
        assert!(hook.take_screenshot().is_none());
        assert!(hook.take_error().unwrap().contains("truncated"));
        assert!(!hook.is_pending());
    }

    #[test]
    fn failed_readback_clears_the_request_and_reports_why() {
        let hook = ScreenshotReadbackHook::new();
        assert!(!hook.on_present_failed("idle"), "nothing pending");
        assert!(hook.take_error().is_none());
        hook.request_screenshot();
        hook.request_screenshot(); // overlapping requests coalesce
        assert!(hook.on_present_failed("device lost"));
        assert!(!hook.is_pending());
        assert_eq!(hook.take_error().as_deref(), Some("device lost"));
        assert!(hook.take_screenshot().is_none());
    }

    #[test]
    fn new_screenshot_request_discards_previous_result() {
        let hook = ScreenshotReadbackHook::new();
        hook.request_screenshot();
        assert!(hook.on_present_rgba8(1, 1, &[1, 2, 3, 4]));
        hook.request_screenshot();
        assert!(hook.take_screenshot().is_none());
        assert!(hook.on_present_failed("device lost"));
        assert!(hook.take_screenshot().is_none());
        hook.request_screenshot();
        assert!(hook.take_error().is_none());
        assert!(!hook.on_present_rgba8(1, 1, &[0; 2]));
        assert!(hook.take_screenshot().is_none());
        assert!(hook.take_error().unwrap().contains("truncated"));
    }

    #[test]
    fn presented_bgra_is_swizzled_and_nonuniform_pixels_survive() {
        use ash::vk::Format;
        // 3x1 image with distinct channels per pixel.
        let bgra = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let rgba = rgba8_from_presented(Format::B8G8R8A8_UNORM, bgra.clone()).unwrap();
        assert_eq!(rgba, [3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12]);
        assert_eq!(
            rgba8_from_presented(Format::R8G8B8A8_SRGB, bgra.clone()).unwrap(),
            bgra
        );
        assert!(rgba8_from_presented(Format::R16G16B16A16_SFLOAT, bgra).is_err());

        // Successive captures of different sizes (a resize) keep their own dimensions.
        let hook = ScreenshotReadbackHook::new();
        hook.request_screenshot();
        assert!(hook.on_present_rgba8(3, 1, &rgba));
        hook.request_screenshot();
        assert!(hook.on_present_rgba8(1, 2, &[9; 8]));
        let shot = hook.take_screenshot().unwrap();
        assert_eq!((shot.width, shot.height, shot.rgba8.len()), (1, 2, 8));
    }
}
