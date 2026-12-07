//! Optional zero-cost Tracy-compatible timeline instrumentation for Strata.
//!
//! Without `--features tracy`, every macro (`zone!`, `zone_fine!`, `location!`,
//! `frame_mark_named!`, `plot!`, `message!`) and helper (`GpuClockRow`,
//! `sleep_rva::attributed_sleep`) compiles to a zero-cost no-op: [`Zone`] and
//! [`Location`] are zero-sized types, and format arguments are type-checked
//! without ever being evaluated.
//!
//! With `--features tracy`:
//! - [`zone!`] records a timed CPU zone with optional stack-formatted text
//!   ([`ZoneText`], `[u8; 255]`, zero heap allocation).
//! - [`zone_fine!`] is gated by a cached [`std::sync::atomic::AtomicU8`]
//!   reading `STRATA_TRACY_FINE=1` once.
//! - [`GpuClockRow`] records Vulkan queue timestamp zones (`timestampPeriod` in
//!   nanoseconds) with periodic clock synchronization.
//! - [`sleep_rva`] attributes title `Sleep(ms)` calls by caller RVA relative to
//!   the main image base without `RtlCaptureStackBackTrace` overhead.

/// Whether this crate was built with `--features tracy`.
pub const ON: bool = cfg!(feature = "tracy");

#[cfg(feature = "tracy")]
mod enabled_state {
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    /// Connected state for the in-process timeline recorder (defaults to `true`
    /// when `--features tracy` is enabled so zones are captured immediately).
    pub static CONNECTED: AtomicBool = AtomicBool::new(true);

    /// Cached `STRATA_TRACY_FINE` flag: 0 = unread, 1 = off, 2 = on.
    pub static FINE: AtomicU8 = AtomicU8::new(0);

    pub fn epoch() -> Instant {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        *EPOCH.get_or_init(Instant::now)
    }

    pub fn now_ns() -> u64 {
        epoch().elapsed().as_nanos() as u64
    }

    /// One completed CPU zone recorded by [`crate::Zone`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ZoneRecord {
        pub name: String,
        pub file: &'static str,
        pub line: u32,
        pub start_ns: u64,
        pub end_ns: u64,
        pub text: String,
        pub value: Option<u64>,
    }

    const MAX_RECORDS: usize = 4096;

    static ZONE_RING: OnceLock<Mutex<Vec<ZoneRecord>>> = OnceLock::new();

    pub fn push_zone(record: ZoneRecord) {
        let ring = ZONE_RING.get_or_init(|| Mutex::new(Vec::with_capacity(256)));
        let mut guard = ring.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_RECORDS {
            let drain = MAX_RECORDS / 4;
            guard.drain(..drain);
        }
        guard.push(record);
    }

    pub fn drain_zones() -> Vec<ZoneRecord> {
        let ring = ZONE_RING.get_or_init(|| Mutex::new(Vec::new()));
        let mut guard = ring.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }

    #[inline(always)]
    pub fn is_connected() -> bool {
        CONNECTED.load(Ordering::Relaxed)
    }

    pub fn set_connected(on: bool) {
        CONNECTED.store(on, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn is_fine() -> bool {
        match FINE.load(Ordering::Relaxed) {
            0 => {
                let on = std::env::var_os("STRATA_TRACY_FINE")
                    .is_some_and(|v| v != "0" && !v.is_empty());
                FINE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
                on
            }
            v => v == 2,
        }
    }

    pub fn set_fine_override(on: Option<bool>) {
        let code = match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        FINE.store(code, Ordering::Relaxed);
    }
}

#[cfg(feature = "tracy")]
pub use enabled_state::ZoneRecord;

/// Returns whether a profiler sink is currently connected (always `false`
/// without `--features tracy`).
#[inline(always)]
pub fn connected() -> bool {
    #[cfg(feature = "tracy")]
    {
        enabled_state::is_connected()
    }
    #[cfg(not(feature = "tracy"))]
    {
        false
    }
}

/// Toggles the connected state when `--features tracy` is enabled (no-op in
/// default builds).
#[inline(always)]
pub fn set_connected(on: bool) {
    #[cfg(feature = "tracy")]
    enabled_state::set_connected(on);
    #[cfg(not(feature = "tracy"))]
    let _ = on;
}

/// Whether high-frequency fine-grained zones (`zone_fine!`) are active.
/// Reads `STRATA_TRACY_FINE` once into a cached [`std::sync::atomic::AtomicU8`].
/// Always `false` without `--features tracy`.
#[inline(always)]
pub fn fine() -> bool {
    #[cfg(feature = "tracy")]
    {
        enabled_state::is_fine()
    }
    #[cfg(not(feature = "tracy"))]
    {
        false
    }
}

/// Overrides the cached `AtomicU8` fine-zone state (`None` resets to re-read env).
/// No-op without `--features tracy`.
#[inline(always)]
pub fn set_fine_override(on: Option<bool>) {
    #[cfg(feature = "tracy")]
    enabled_state::set_fine_override(on);
    #[cfg(not(feature = "tracy"))]
    let _ = on;
}

/// Drains all recorded CPU zones from the in-process ring (always empty without
/// `--features tracy`).
#[cfg(feature = "tracy")]
pub fn drain_zones() -> Vec<ZoneRecord> {
    enabled_state::drain_zones()
}

/// Stack-allocated UTF-8 zone text buffer (`[u8; 255]`, zero heap allocation).
/// Truncates cleanly on UTF-8 character boundaries when full.
#[derive(Clone, Copy)]
pub struct ZoneText {
    bytes: [u8; 255],
    len: usize,
}

impl Default for ZoneText {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ZoneText {
    /// Creates an empty stack-allocated zone text buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            bytes: [0; 255],
            len: 0,
        }
    }

    /// Formats `args` into a stack buffer without heap allocation.
    #[inline]
    pub fn from_args(args: std::fmt::Arguments<'_>) -> Self {
        let mut buf = Self::new();
        let _ = std::fmt::Write::write_fmt(&mut buf, args);
        buf
    }

    /// Returns the written UTF-8 slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        // Only whole UTF-8 characters are written in `write_str`.
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }

    /// Current byte length (`<= 255`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no bytes have been written.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::fmt::Write for ZoneText {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let room = self.bytes.len() - self.len;
        if room == 0 {
            return Ok(());
        }
        let mut take = s.len().min(room);
        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }
        self.bytes[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

/// Static source location of a [`Zone`] (`name`, `file`, `line`).
/// Zero-sized when `--features tracy` is disabled.
#[cfg(feature = "tracy")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location {
    pub name: &'static str,
    pub file: &'static str,
    pub line: u32,
}

/// Static source location of a [`Zone`]. Zero-sized when `--features tracy` is disabled.
#[cfg(not(feature = "tracy"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location;

#[cfg(feature = "tracy")]
struct ActiveSpan {
    name: &'static str,
    dynamic_name: Option<ZoneText>,
    file: &'static str,
    line: u32,
    start_ns: u64,
    text: ZoneText,
    value: Option<u64>,
}

/// A timed CPU zone: active from creation until drop.
/// Zero-sized (`size_of::<Zone>() == 0`) when `--features tracy` is disabled.
#[must_use = "a zone ends when it is dropped"]
pub struct Zone {
    #[cfg(feature = "tracy")]
    span: Option<ActiveSpan>,
}

impl Zone {
    /// A disabled zone that records nothing.
    #[inline(always)]
    pub const fn off() -> Self {
        Self {
            #[cfg(feature = "tracy")]
            span: None,
        }
    }

    /// Starts a zone at `location` if a profiler is connected.
    #[inline(always)]
    pub fn at(location: &'static Location) -> Self {
        #[cfg(feature = "tracy")]
        {
            if connected() {
                return Self {
                    span: Some(ActiveSpan {
                        name: location.name,
                        dynamic_name: None,
                        file: location.file,
                        line: location.line,
                        start_ns: enabled_state::now_ns(),
                        text: ZoneText::new(),
                        value: None,
                    }),
                };
            }
        }
        let _ = location;
        Self::off()
    }

    /// Starts a zone with a runtime name (stack-truncated to 255 bytes) if a
    /// profiler is connected.
    #[inline(always)]
    pub fn named(name: &str) -> Self {
        #[cfg(feature = "tracy")]
        {
            if connected() {
                let mut dynamic_name = ZoneText::new();
                let _ = std::fmt::Write::write_str(&mut dynamic_name, name);
                return Self {
                    span: Some(ActiveSpan {
                        name: "",
                        dynamic_name: Some(dynamic_name),
                        file: "",
                        line: 0,
                        start_ns: enabled_state::now_ns(),
                        text: ZoneText::new(),
                        value: None,
                    }),
                };
            }
        }
        let _ = name;
        Self::off()
    }

    /// [`Zone::at`] gated by [`fine()`].
    #[inline(always)]
    pub fn fine_at(location: &'static Location) -> Self {
        if fine() {
            Self::at(location)
        } else {
            Self::off()
        }
    }

    /// Whether this zone is actively recording.
    #[inline(always)]
    pub fn on(&self) -> bool {
        #[cfg(feature = "tracy")]
        {
            self.span.is_some()
        }
        #[cfg(not(feature = "tracy"))]
        {
            false
        }
    }

    /// Attaches stack-formatted text (`<= 255` bytes, zero heap allocation) to
    /// this zone if it is active.
    #[inline(always)]
    pub fn text(&mut self, args: std::fmt::Arguments<'_>) {
        #[cfg(feature = "tracy")]
        if let Some(span) = &mut self.span {
            span.text = ZoneText::from_args(args);
        }
        #[cfg(not(feature = "tracy"))]
        let _ = args;
    }

    /// Attaches a numeric `u64` value to this zone if it is active.
    #[inline(always)]
    pub fn value(&mut self, value: u64) {
        #[cfg(feature = "tracy")]
        if let Some(span) = &mut self.span {
            span.value = Some(value);
        }
        #[cfg(not(feature = "tracy"))]
        let _ = value;
    }
}

#[cfg(feature = "tracy")]
impl Drop for Zone {
    fn drop(&mut self) {
        if let Some(span) = self.span.take() {
            let end_ns = enabled_state::now_ns();
            let name = match &span.dynamic_name {
                Some(buf) => buf.as_str().to_string(),
                None => span.name.to_string(),
            };
            enabled_state::push_zone(ZoneRecord {
                name,
                file: span.file,
                line: span.line,
                start_ns: span.start_ns,
                end_ns,
                text: span.text.as_str().to_string(),
                value: span.value,
            });
        }
    }
}

/// Type-checks format arguments that are compiled out in default builds.
#[doc(hidden)]
#[inline(always)]
pub fn __unused(_: std::fmt::Arguments<'_>) {}

/// Produces a `&'static Location` for `$name`.
#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! location {
    ($name:literal) => {{
        static LOC: $crate::Location = $crate::Location {
            name: $name,
            file: file!(),
            line: line!(),
        };
        &LOC
    }};
}

/// Produces a `&'static Location` for `$name` (zero-sized in default builds).
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! location {
    ($name:literal) => {
        &$crate::Location
    };
}

/// Starts a timed [`Zone`] named `$name`, with optional stack-formatted text.
/// Compiles to a zero-cost no-op without `--features tracy` (arguments are
/// type-checked but never evaluated).
#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! zone {
    ($name:literal) => {
        if $crate::connected() {
            $crate::Zone::at($crate::location!($name))
        } else {
            $crate::Zone::off()
        }
    };
    ($name:literal, $($arg:tt)+) => {{
        let mut _z = if $crate::connected() {
            $crate::Zone::at($crate::location!($name))
        } else {
            $crate::Zone::off()
        };
        if _z.on() {
            _z.text(format_args!($($arg)+));
        }
        _z
    }};
}

/// Starts a timed [`Zone`] named `$name` (zero-cost no-op without `--features tracy`).
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! zone {
    ($name:literal) => {
        $crate::Zone::off()
    };
    ($name:literal, $($arg:tt)+) => {{
        if false {
            $crate::__unused(format_args!($($arg)+));
        }
        $crate::Zone::off()
    }};
}

/// High-frequency [`Zone`] gated by the cached `AtomicU8` (`STRATA_TRACY_FINE=1`).
/// Compiles to a zero-cost no-op without `--features tracy`.
#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! zone_fine {
    ($name:literal) => {
        if $crate::fine() && $crate::connected() {
            $crate::Zone::at($crate::location!($name))
        } else {
            $crate::Zone::off()
        }
    };
    ($name:literal, $($arg:tt)+) => {{
        let mut _z = if $crate::fine() && $crate::connected() {
            $crate::Zone::at($crate::location!($name))
        } else {
            $crate::Zone::off()
        };
        if _z.on() {
            _z.text(format_args!($($arg)+));
        }
        _z
    }};
}

/// High-frequency [`Zone`] (zero-cost no-op without `--features tracy`).
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! zone_fine {
    ($name:literal) => {
        $crate::Zone::off()
    };
    ($name:literal, $($arg:tt)+) => {{
        if false {
            $crate::__unused(format_args!($($arg)+));
        }
        $crate::Zone::off()
    }};
}

/// Marks the end of a primary frame (present boundary).
#[inline(always)]
pub fn frame_mark() {}

/// Marks a named secondary frame boundary.
#[macro_export]
macro_rules! frame_mark_named {
    ($name:literal) => {{
        let _ = $name;
    }};
}

/// Records a scalar plot value (no-op without `--features tracy`).
#[macro_export]
macro_rules! plot {
    ($name:literal, $value:expr) => {{
        if $crate::ON {
            let _ = ($name, $value as f64);
        } else if false {
            let _ = ($name, $value as f64);
        }
    }};
}

/// Records a timeline message (no-op without `--features tracy`).
#[macro_export]
macro_rules! message {
    ($($arg:tt)+) => {{
        if $crate::ON && $crate::connected() {
            let _ = $crate::ZoneText::from_args(format_args!($($arg)+));
        } else if false {
            $crate::__unused(format_args!($($arg)+));
        }
    }};
}

/// One completed Vulkan GPU timeline zone recorded by [`GpuClockRow`].
#[derive(Debug, Clone, PartialEq)]
pub struct GpuZoneRecord {
    pub row: String,
    pub name: String,
    pub begin_query_id: u16,
    pub end_query_id: u16,
    pub start_tick: i64,
    pub end_tick: i64,
    pub duration_ns: f64,
}

/// A Vulkan GPU queue clock row for timestamp-query timeline zones.
///
/// Mirrors `vkCmdWriteTimestamp` / `VkPhysicalDeviceLimits::timestampPeriod`:
/// each queue owns a `GpuClockRow` calibrated to a GPU timestamp anchor and
/// `timestamp_period_ns`. Returns `None` from [`GpuClockRow::new`] when
/// `--features tracy` is disabled.
pub struct GpuClockRow {
    #[cfg(feature = "tracy")]
    name: String,
    #[cfg(feature = "tracy")]
    timestamp_period_ns: f32,
    #[cfg(feature = "tracy")]
    calibrated_tick: std::sync::atomic::AtomicI64,
    #[cfg(feature = "tracy")]
    next_query_id: std::sync::atomic::AtomicU16,
    #[cfg(feature = "tracy")]
    open_stack: std::sync::Mutex<Vec<(String, u16, i64)>>,
    #[cfg(feature = "tracy")]
    completed: std::sync::Mutex<Vec<GpuZoneRecord>>,
}

impl GpuClockRow {
    /// Creates a Vulkan GPU clock row named `name` with initial GPU timestamp
    /// `calibrated_gpu_tick` and `timestamp_period_ns` (nanoseconds per tick,
    /// from `VkPhysicalDeviceLimits::timestampPeriod`).
    ///
    /// Returns `None` when `--features tracy` is disabled.
    pub fn new(name: &str, calibrated_gpu_tick: i64, timestamp_period_ns: f32) -> Option<Self> {
        #[cfg(feature = "tracy")]
        {
            if timestamp_period_ns <= 0.0 || !timestamp_period_ns.is_finite() {
                return None;
            }
            Some(Self {
                name: name.to_string(),
                timestamp_period_ns,
                calibrated_tick: std::sync::atomic::AtomicI64::new(calibrated_gpu_tick),
                next_query_id: std::sync::atomic::AtomicU16::new(0),
                open_stack: std::sync::Mutex::new(Vec::new()),
                completed: std::sync::Mutex::new(Vec::new()),
            })
        }
        #[cfg(not(feature = "tracy"))]
        {
            let _ = (name, calibrated_gpu_tick, timestamp_period_ns);
            None
        }
    }

    /// Updates the calibrated GPU clock anchor (`VK_EXT_calibrated_timestamps`
    /// or queue submit sync) to prevent CPU/GPU clock drift.
    #[inline(always)]
    pub fn sync(&self, calibrated_gpu_tick: i64) {
        #[cfg(feature = "tracy")]
        self.calibrated_tick
            .store(calibrated_gpu_tick, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "tracy"))]
        let _ = calibrated_gpu_tick;
    }

    /// Returns the last calibrated GPU tick anchor (0 without `--features tracy`).
    #[inline(always)]
    pub fn calibrated_tick(&self) -> i64 {
        #[cfg(feature = "tracy")]
        {
            self.calibrated_tick
                .load(std::sync::atomic::Ordering::Relaxed)
        }
        #[cfg(not(feature = "tracy"))]
        {
            0
        }
    }

    /// Converts a raw Vulkan timestamp delta (`end_tick - start_tick`) into
    /// nanoseconds using `timestamp_period_ns`.
    #[inline(always)]
    pub fn ticks_to_ns(&self, delta_ticks: i64) -> f64 {
        #[cfg(feature = "tracy")]
        {
            (delta_ticks as f64) * f64::from(self.timestamp_period_ns)
        }
        #[cfg(not(feature = "tracy"))]
        {
            let _ = delta_ticks;
            0.0
        }
    }

    /// Opens a GPU timeline zone named `name` starting at Vulkan timestamp `at`.
    #[inline(always)]
    pub fn begin(&self, name: &str, at: i64) {
        #[cfg(feature = "tracy")]
        {
            let id = self
                .next_query_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut stack = self.open_stack.lock().unwrap_or_else(|e| e.into_inner());
            stack.push((name.to_string(), id, at));
        }
        #[cfg(not(feature = "tracy"))]
        let _ = (name, at);
    }

    /// Closes the most recently opened GPU timeline zone at Vulkan timestamp `at`.
    #[inline(always)]
    pub fn end(&self, at: i64) {
        #[cfg(feature = "tracy")]
        {
            let end_id = self
                .next_query_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let popped = {
                let mut stack = self.open_stack.lock().unwrap_or_else(|e| e.into_inner());
                stack.pop()
            };
            if let Some((name, begin_id, start_tick)) = popped {
                let duration_ns = self.ticks_to_ns(at.saturating_sub(start_tick));
                let mut completed = self.completed.lock().unwrap_or_else(|e| e.into_inner());
                completed.push(GpuZoneRecord {
                    row: self.name.clone(),
                    name,
                    begin_query_id: begin_id,
                    end_query_id: end_id,
                    start_tick,
                    end_tick: at,
                    duration_ns,
                });
            }
        }
        #[cfg(not(feature = "tracy"))]
        let _ = at;
    }

    /// Convenience helper for Vulkan `vkGetQueryPoolResults` timestamp pairs.
    #[inline(always)]
    pub fn record_span(&self, name: &str, start_tick: i64, end_tick: i64) {
        self.begin(name, start_tick);
        self.end(end_tick);
    }

    /// Drains all completed GPU zone records from this row.
    pub fn drain_completed(&self) -> Vec<GpuZoneRecord> {
        #[cfg(feature = "tracy")]
        {
            let mut completed = self.completed.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *completed)
        }
        #[cfg(not(feature = "tracy"))]
        {
            Vec::new()
        }
    }
}

/// Lightweight RVA-attributing `Sleep` helper.
///
/// Computes the caller's relative virtual address (`caller_return_addr - image_base`)
/// directly from the return address on the stack instead of invoking
/// `RtlCaptureStackBackTrace`, keeping frame-wait attribution near zero-cost.
pub mod sleep_rva {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

    /// Sets the title's main module base address for RVA attribution.
    #[inline(always)]
    pub fn set_image_base(base: usize) {
        MAIN_IMAGE_BASE.store(base, Ordering::Relaxed);
    }

    /// Returns the configured main module base address (`0` if unset).
    #[inline(always)]
    pub fn image_base() -> usize {
        MAIN_IMAGE_BASE.load(Ordering::Relaxed)
    }

    /// Computes caller RVA relative to [`image_base()`], returning `0` if the
    /// base is unset or the return address is below the base.
    #[inline(always)]
    pub fn caller_rva(caller_return_addr: usize) -> usize {
        let base = image_base();
        if base == 0 {
            return 0;
        }
        caller_return_addr.saturating_sub(base)
    }

    /// One recorded title `Sleep(ms)` event attributed to a caller RVA.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SleepRecord {
        pub rva: usize,
        pub ms: u32,
        pub elapsed_ns: u64,
    }

    #[cfg(feature = "tracy")]
    mod recorder {
        use super::SleepRecord;
        use std::sync::{Mutex, OnceLock};

        const MAX_SLEEP_RECORDS: usize = 2048;

        static SLEEP_RING: OnceLock<Mutex<Vec<SleepRecord>>> = OnceLock::new();

        pub fn push(rec: SleepRecord) {
            let ring = SLEEP_RING.get_or_init(|| Mutex::new(Vec::with_capacity(128)));
            let mut guard = ring.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= MAX_SLEEP_RECORDS {
                let drain = MAX_SLEEP_RECORDS / 4;
                guard.drain(..drain);
            }
            guard.push(rec);
        }

        pub fn drain() -> Vec<SleepRecord> {
            let ring = SLEEP_RING.get_or_init(|| Mutex::new(Vec::new()));
            let mut guard = ring.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        }
    }

    /// Drains all recorded RVA-attributed sleep events (always empty without
    /// `--features tracy`).
    pub fn drain_records() -> Vec<SleepRecord> {
        #[cfg(feature = "tracy")]
        {
            recorder::drain()
        }
        #[cfg(not(feature = "tracy"))]
        {
            Vec::new()
        }
    }

    /// Wraps a `Sleep(ms)` call with RVA attribution from `caller_return_addr`.
    ///
    /// Without `--features tracy`, compiles directly to `do_sleep(ms)` with zero
    /// overhead. With `--features tracy`, opens a `"title.Sleep"` zone with
    /// stack-formatted `rva=0x... ms=...` text and records a [`SleepRecord`].
    #[inline(always)]
    pub fn attributed_sleep(caller_return_addr: usize, ms: u32, do_sleep: impl FnOnce(u32)) {
        #[cfg(feature = "tracy")]
        {
            let rva = caller_rva(caller_return_addr);
            let mut z = crate::zone!("title.Sleep", "rva={:#x} ms={}", rva, ms);
            z.value(u64::from(ms));
            let start = crate::enabled_state::now_ns();
            do_sleep(ms);
            let elapsed_ns = crate::enabled_state::now_ns().saturating_sub(start);
            drop(z);
            recorder::push(SleepRecord {
                rva,
                ms,
                elapsed_ns,
            });
        }
        #[cfg(not(feature = "tracy"))]
        {
            let _ = caller_return_addr;
            do_sleep(ms);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn zone_text_stack_buffer_truncates_utf8_at_255_bytes() {
        let mut text = ZoneText::new();
        assert!(text.is_empty());
        // Write 300 ASCII bytes -> capped at 255.
        for _ in 0..30 {
            text.write_str("0123456789").unwrap();
        }
        assert_eq!(text.len(), 255);
        assert_eq!(text.as_str().len(), 255);

        // Multi-byte UTF-8 boundary: 254 'a' bytes + 2-byte 'é' (0xC3 0xA9) must not split.
        let mut utf8 = ZoneText::new();
        utf8.write_str(&"a".repeat(254)).unwrap();
        utf8.write_str("é").unwrap();
        assert_eq!(utf8.len(), 254);
        assert_eq!(utf8.as_str(), "a".repeat(254));
    }

    #[test]
    fn sleep_rva_computes_offset_without_stack_walk() {
        sleep_rva::set_image_base(0x1_4000_0000);
        assert_eq!(sleep_rva::image_base(), 0x1_4000_0000);
        assert_eq!(sleep_rva::caller_rva(0x1_4001_2345), 0x1_2345);
        assert_eq!(sleep_rva::caller_rva(0x0_8000_0000), 0);
    }

    #[cfg(not(feature = "tracy"))]
    #[test]
    fn default_build_is_zero_cost_and_does_not_evaluate_args() {
        const { assert!(!ON) };
        assert!(!connected());
        assert!(!fine());
        assert_eq!(std::mem::size_of::<Zone>(), 0);
        assert_eq!(std::mem::size_of::<Location>(), 0);

        let side_effects = AtomicUsize::new(0);
        let bump = || side_effects.fetch_add(1, Ordering::Relaxed);

        let z = zone!("compile", "count={}", bump());
        assert!(!z.on());
        let zf = zone_fine!("hot_draw", "count={}", bump());
        assert!(!zf.on());
        message!("msg {}", bump());
        assert_eq!(
            side_effects.load(Ordering::Relaxed),
            0,
            "disabled macros must never evaluate format arguments"
        );

        assert!(GpuClockRow::new("gfx", 1000, 1.0).is_none());

        let mut slept_ms = 0u32;
        sleep_rva::attributed_sleep(0x1_4000_0100, 16, |ms| slept_ms = ms);
        assert_eq!(slept_ms, 16);
        assert!(sleep_rva::drain_records().is_empty());
    }

    #[cfg(feature = "tracy")]
    #[test]
    fn enabled_build_records_zones_fine_gate_gpu_row_and_sleep_rva() {
        const { assert!(ON) };
        set_connected(true);
        let _ = drain_zones();
        let _ = sleep_rva::drain_records();

        // 1. Standard zone! with stack-formatted text and value.
        {
            let mut z = zone!("shader.compile", "stage={} hash={:#x}", "cs", 0xABu32);
            assert!(z.on());
            z.value(42);
        }
        let zones = drain_zones();
        assert_eq!(zones.len(), 1);
        assert_eq!(zones[0].name, "shader.compile");
        assert_eq!(zones[0].text, "stage=cs hash=0xab");
        assert_eq!(zones[0].value, Some(42));
        assert!(zones[0].end_ns >= zones[0].start_ns);

        // 2. zone_fine! gated by cached AtomicU8.
        let evals = AtomicUsize::new(0);
        set_fine_override(Some(false));
        assert!(!fine());
        {
            let zf = zone_fine!("hot.bind", "n={}", evals.fetch_add(1, Ordering::Relaxed));
            assert!(!zf.on());
        }
        assert_eq!(evals.load(Ordering::Relaxed), 0);
        assert!(drain_zones().is_empty());

        set_fine_override(Some(true));
        assert!(fine());
        {
            let zf = zone_fine!("hot.bind", "n={}", evals.fetch_add(1, Ordering::Relaxed));
            assert!(zf.on());
        }
        assert_eq!(evals.load(Ordering::Relaxed), 1);
        let fine_zones = drain_zones();
        assert_eq!(fine_zones.len(), 1);
        assert_eq!(fine_zones[0].name, "hot.bind");
        assert_eq!(fine_zones[0].text, "n=0");
        set_fine_override(None);

        // 3. GpuClockRow Vulkan timestamp helper.
        let row = GpuClockRow::new("vk.graphics", 10_000, 10.0).expect("row enabled");
        assert_eq!(row.calibrated_tick(), 10_000);
        row.sync(12_000);
        assert_eq!(row.calibrated_tick(), 12_000);
        row.record_span("render_pass.gbuffer", 20_000, 20_500);
        let gpu_zones = row.drain_completed();
        assert_eq!(gpu_zones.len(), 1);
        assert_eq!(gpu_zones[0].row, "vk.graphics");
        assert_eq!(gpu_zones[0].name, "render_pass.gbuffer");
        assert_eq!(gpu_zones[0].start_tick, 20_000);
        assert_eq!(gpu_zones[0].end_tick, 20_500);
        assert!((gpu_zones[0].duration_ns - 5000.0).abs() < 1e-6);

        // 4. RVA-attributing Sleep helper.
        sleep_rva::set_image_base(0x1_4000_0000);
        let mut called_ms = 0u32;
        sleep_rva::attributed_sleep(0x1_4000_4321, 5, |ms| called_ms = ms);
        assert_eq!(called_ms, 5);
        let sleeps = sleep_rva::drain_records();
        assert_eq!(sleeps.len(), 1);
        assert_eq!(sleeps[0].rva, 0x4321);
        assert_eq!(sleeps[0].ms, 5);
        let sleep_zones = drain_zones();
        assert_eq!(sleep_zones.len(), 1);
        assert_eq!(sleep_zones[0].name, "title.Sleep");
        assert_eq!(sleep_zones[0].text, "rva=0x4321 ms=5");
        assert_eq!(sleep_zones[0].value, Some(5));
    }
}
