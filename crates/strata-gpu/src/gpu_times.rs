//! Where the GPU's time goes (`STRATA_GPU_TIMES=1`): a batch takes a timestamp of the GPU clock
//! wherever its work changes kind (another label: a draw's or dispatch's shader, Strata's own
//! work), and one at its end. Nothing waits for them: when the batch's fence has landed ([`land`],
//! from `release_pending`) each stretch between two timestamps is added to the label of the first,
//! and every 15 s the heaviest forty are logged ([`report`]). A stretch is the time between two
//! points on the queue: it holds whatever overlapped it.
//!
//! The replay names its work with [`label`] (a guard: Strata's own work
//! after it is "strata"). Pools need host query reset (Vulkan 1.2
//! `hostQueryReset`); without it nothing is timed.

use ash::vk;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Timestamps a batch takes at most; work past them goes to the last.
pub(crate) const CAP: u32 = 2048;

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_GPU_TIMES").is_ok_and(|v| matches!(v.trim(), "1" | "all"))
    })
}

/// Whether a batch begun now is timed: those of one second in [`ONE_IN`]
/// (`STRATA_GPU_TIMES=all`: every one). A timestamp and two markers at each
/// change of work cost both processors, in every frame.
fn timed_now() -> bool {
    static EPOCH: std::sync::OnceLock<(std::time::Instant, bool)> = std::sync::OnceLock::new();
    let (began, all) = EPOCH.get_or_init(|| {
        (
            std::time::Instant::now(),
            crate::envx::var("STRATA_GPU_TIMES").is_ok_and(|v| v.trim() == "all"),
        )
    });
    *all || in_a_timed_second(began.elapsed().as_secs())
}

/// One second in this many is timed.
const ONE_IN: u64 = 5;

fn in_a_timed_second(second: u64) -> bool {
    second.is_multiple_of(ONE_IN)
}

/// Set once the device has host query reset.
pub(crate) static USABLE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CURRENT: Cell<u32> = const { Cell::new(0) };
    /// Host address of the indirect arguments the next labelled work runs.
    static PROBE: Cell<usize> = const { Cell::new(0) };
    /// What the transfers recorded now are, if not just transfers.
    static TRANSFER_AS: Cell<u32> = const { Cell::new(0) };
    static LAST: Cell<(u8, u64, u32)> = const { Cell::new((0, 0, 0)) };
}

struct Names {
    ids: HashMap<(u8, u64), u32>,
    names: Vec<String>,
}

static NAMES: Mutex<Option<Names>> = Mutex::new(None);

/// Tells the name of a program by the hash its work is labelled with.
pub static PROGRAM_NAME: std::sync::OnceLock<fn(u64) -> Option<String>> =
    std::sync::OnceLock::new();

fn intern(kind: u8, hash: u64) -> u32 {
    intern_with(kind, hash, || None)
}

fn intern_with(kind: u8, hash: u64, text: impl FnOnce() -> Option<String>) -> u32 {
    if let (k, h, id) = LAST.get()
        && (k, h) == (kind, hash)
        && id != 0
    {
        return id;
    }
    let mut g = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let n = g.get_or_insert_with(|| Names {
        ids: HashMap::new(),
        names: vec!["strata".into(), "strata transfers".into()],
    });
    let id = *n.ids.entry((kind, hash)).or_insert_with(|| {
        if let Some(t) = text() {
            n.names.push(t);
            return (n.names.len() - 1) as u32;
        }
        let what = match kind {
            1 => "dispatch",
            2 => "indirect dispatch",
            3 => "draw",
            4 => "mesh draw (emulated)",
            _ => "other",
        };
        let name = PROGRAM_NAME.get().and_then(|f| f(hash));
        let name = name.map_or(String::new(), |n| format!(" {n}"));
        n.names.push(format!("{what} {hash:016x}{name}"));
        (n.names.len() - 1) as u32
    });
    LAST.set((kind, hash, id));
    id
}

/// Names the GPU work recorded on this thread until the guard drops:
/// `kind` 1 dispatch, 2 indirect dispatch, 3 draw, 4 emulated mesh draw;
/// `hash` the shader's.
pub fn label(kind: u8, hash: u64) -> LabelGuard {
    if !enabled() {
        return LabelGuard(None);
    }
    let id = intern(kind, hash);
    LabelGuard(Some(CURRENT.replace(id)))
}

/// Label id of Strata's batched buffer transfers.
pub(crate) const TRANSFERS: u32 = 1;

/// The label of a transfer recorded on this thread now.
pub(crate) fn transfer_label() -> u32 {
    match TRANSFER_AS.get() {
        0 => TRANSFERS,
        id => id,
    }
}

/// Counts the transfers recorded on this thread as "strata: `what`" until
/// the guard drops.
pub(crate) fn transfers_as(what: &'static str) -> TransferGuard {
    TransferGuard(TRANSFER_AS.replace(named(what)))
}

pub(crate) struct TransferGuard(u32);

impl Drop for TransferGuard {
    fn drop(&mut self) {
        TRANSFER_AS.set(self.0);
    }
}

/// Like [`label`], and the group counts at `args` (host address of the
/// three u32s the GPU reads, as they are once the batch has run) are
/// summed for the label.
pub fn label_probed(kind: u8, hash: u64, args: Option<*const u8>) -> LabelGuard {
    let g = label(kind, hash);
    if g.0.is_some() {
        PROBE.set(args.map_or(0, |p| p as usize));
    }
    g
}

/// Names Strata's own GPU work recorded on this thread until the guard
/// drops ("strata: `what`").
pub fn label_named(what: &'static str) -> LabelGuard {
    if !enabled() {
        return LabelGuard(None);
    }
    let id = intern_with(5, what.as_ptr() as u64 ^ (what.len() as u64) << 48, || {
        Some(format!("strata: {what}"))
    });
    LabelGuard(Some(CURRENT.replace(id)))
}

/// The label id of Strata's own work `what` ([`mark_as`]).
pub(crate) fn named(what: &'static str) -> u32 {
    if !enabled() {
        return 0;
    }
    intern_with(5, what.as_ptr() as u64 ^ (what.len() as u64) << 48, || {
        Some(format!("strata: {what}"))
    })
}

/// Names the GPU work of one replayed list command by its kind (`key` one
/// per kind; `name` asked only the first time).
pub fn label_command(key: impl FnOnce() -> u64, name: impl FnOnce() -> String) -> LabelGuard {
    if !enabled() {
        return LabelGuard(None);
    }
    let id = intern_with(6, key(), || Some(format!("command {}", name())));
    LabelGuard(Some(CURRENT.replace(id)))
}

pub struct LabelGuard(Option<u32>);

impl Drop for LabelGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            CURRENT.set(prev);
            PROBE.set(0);
        }
    }
}

/// A batch's timestamps.
pub(crate) struct Stamps {
    pool: vk::QueryPool,
    labels: Vec<u32>,
    probes: Vec<usize>,
}

static FREE_POOLS: Mutex<Vec<vk::QueryPool>> = Mutex::new(Vec::new());

/// Writes a timestamp into `cmd` when this thread's label differs from the
/// batch's last one (or with `end`, always: the batch's last).
///
/// # Safety
/// `cmd` is recording; the caller holds the command pool lock.
pub(crate) unsafe fn mark(
    device: &ash::Device,
    stamps: &mut Option<Stamps>,
    cmd: vk::CommandBuffer,
    end: bool,
) {
    unsafe {
        mark_as(
            device,
            stamps,
            cmd,
            if end { u32::MAX } else { CURRENT.get() },
        )
    }
}

/// [`mark`] with a label of Strata's own (`TRANSFERS`), whatever the
/// thread's label.
///
/// # Safety
/// As [`mark`].
pub(crate) unsafe fn mark_as(
    device: &ash::Device,
    stamps: &mut Option<Stamps>,
    cmd: vk::CommandBuffer,
    label: u32,
) {
    if !enabled() || !USABLE.load(Ordering::Relaxed) {
        return;
    }
    let end = label == u32::MAX;
    let probe = if label == CURRENT.get() {
        PROBE.replace(0)
    } else {
        0
    };
    if stamps.is_none() {
        if end || !timed_now() {
            return;
        }
        let pool = FREE_POOLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .or_else(|| unsafe {
                device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(CAP),
                        None,
                    )
                    .ok()
            });
        let Some(pool) = pool else { return };
        unsafe { device.reset_query_pool(pool, 0, CAP) };
        *stamps = Some(Stamps {
            pool,
            labels: Vec::with_capacity(64),
            probes: Vec::with_capacity(64),
        });
    }
    let s = stamps.as_mut().expect("made above");
    if (s.labels.last() == Some(&label) && probe == 0) || s.labels.len() as u32 >= CAP {
        return;
    }
    unsafe {
        device.cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            s.pool,
            s.labels.len() as u32,
        )
    };
    s.labels.push(label);
    s.probes.push(probe);
    // SAFETY: `cmd` records on this device.
    unsafe { mark_step(device, cmd, label) };
}

/// The kind a step is noted as in [`crate::pipeline_refused::work`].
pub(crate) const STEP: &str = "step";

/// Where steps are marked for the device-loss report: the device, its AMD
/// marker commands and the marker buffer.
static MARKS: std::sync::OnceLock<(vk::Device, ash::amd::buffer_marker::Device, vk::Buffer)> =
    std::sync::OnceLock::new();

/// Steps go to `buffer` too, beside the draws and dispatches: Strata's own
/// fills, clears and copies are no pipeline work and were missing from the
/// report (runs G267 and G268 stopped between two dispatches).
pub(crate) fn mark_steps_in(
    device: vk::Device,
    amd: ash::amd::buffer_marker::Device,
    buffer: vk::Buffer,
) {
    if enabled() {
        let _ = MARKS.set((device, amd, buffer));
    }
}

/// Marks the start of a step: at the bottom of the pipe once all before it
/// is finished.
unsafe fn mark_step(device: &ash::Device, cmd: vk::CommandBuffer, label: u32) {
    let Some((_, amd, buffer)) = MARKS.get().filter(|m| m.0 == device.handle()) else {
        return;
    };
    let seq = crate::pipeline_refused::work::next(
        if label == u32::MAX { 0 } else { label.into() },
        STEP,
        vk::Handle::as_raw(cmd),
    );
    // SAFETY: the marker buffer lives as long as the device.
    unsafe {
        amd.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, *buffer, 8, seq);
        amd.cmd_write_buffer_marker(
            cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            *buffer,
            12,
            seq,
        );
    }
}

/// What label `id` names.
pub(crate) fn name_of(id: u32) -> String {
    let g = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref()
        .and_then(|n| n.names.get(id as usize).cloned())
        .unwrap_or_else(|| "strata".into())
}

/// By label: ms, stretches, groups read by probe, probed stretches, the
/// most groups one ran.
#[derive(Default)]
struct Sum {
    ms: f64,
    runs: u64,
    groups: u64,
    probed: u64,
    most: u64,
}

static SUMS: Mutex<Option<HashMap<u32, Sum>>> = Mutex::new(None);

/// Adds a landed batch's stretches to the sums; gives its pool back.
pub(crate) fn land(device: &ash::Device, stamps: Stamps, period_ns: f32, bits: u32) {
    let n = stamps.labels.len();
    if n >= 2 {
        let mut ticks = vec![0u64; n];
        // SAFETY: the batch's fence has landed (callers release it after).
        let ok = unsafe {
            device.get_query_pool_results(stamps.pool, 0, &mut ticks, vk::QueryResultFlags::TYPE_64)
        }
        .is_ok();
        if ok {
            let mask = 1u64.checked_shl(bits).map_or(u64::MAX, |m| m - 1);
            let mut sums = SUMS.lock().unwrap_or_else(|e| e.into_inner());
            let sums = sums.get_or_insert_with(HashMap::new);
            for i in 0..n - 1 {
                let ms = (ticks[i + 1].wrapping_sub(ticks[i]) & mask) as f64 * f64::from(period_ns)
                    / 1e6;
                if ms < 10_000.0 {
                    let e = sums.entry(stamps.labels[i]).or_default();
                    e.ms += ms;
                    e.runs += 1;
                    let p = stamps.probes[i];
                    if p != 0 {
                        // SAFETY: a UMA host address (title memory stays
                        // mapped); the batch has run. Read as is.
                        let d: [u32; 3] = unsafe { std::ptr::read_volatile(p as *const [u32; 3]) };
                        let g = u64::from(d[0]) * u64::from(d[1]) * u64::from(d[2]);
                        e.groups += g;
                        e.probed += 1;
                        e.most = e.most.max(g);
                    }
                }
            }
        }
    }
    FREE_POOLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(stamps.pool);
}

/// Labels named one by one in a report.
const NAMED: usize = 40;

/// What the labels past the first [`NAMED`] of `ms` (heaviest first) come to:
/// a third of a frame was in them and not said (run G296).
fn rest(ms: &[f64]) -> String {
    let more = ms.get(NAMED..).unwrap_or(&[]);
    if more.is_empty() {
        return String::new();
    }
    format!(
        " | {:.0} ms in {} more labels",
        more.iter().sum::<f64>(),
        more.len()
    )
}

/// The heaviest labels since the last call: one line, or `None`.
pub fn report() -> Option<String> {
    if !enabled() {
        return None;
    }
    let sums = SUMS.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let total: f64 = sums.values().map(|e| e.ms).sum();
    let mut v: Vec<_> = sums.into_iter().collect();
    v.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let name = |id: u32| {
        names
            .as_ref()
            .and_then(|n| n.names.get(id as usize).cloned())
            .unwrap_or_else(|| "strata".into())
    };
    let parts: Vec<String> = v
        .iter()
        .take(NAMED)
        .map(|(id, e)| {
            let groups = if e.probed > 0 {
                format!(", groups avg {} most {}", e.groups / e.probed, e.most)
            } else {
                String::new()
            };
            format!("{:.0} ms {} (x{}{groups})", e.ms, name(*id), e.runs)
        })
        .collect();
    let all: Vec<f64> = v.iter().map(|e| e.1.ms).collect();
    Some(format!(
        "GPU time {total:.0} ms by label (of one second in {ONE_IN}): {}{}; {}",
        parts.join(" | "),
        rest(&all),
        crate::batch::waits_said()
    ))
}

#[cfg(test)]
mod transfer_tests {
    use super::*;

    #[test]
    fn one_second_in_five_is_timed() {
        let timed = (0..100).filter(|&s| super::in_a_timed_second(s)).count();
        assert_eq!(timed, 20);
    }

    #[test]
    fn the_labels_not_named_are_summed() {
        assert_eq!(rest(&[1.0; NAMED]), "");
        let mut ms = vec![9.0; NAMED];
        ms.extend([3.0, 2.0]);
        assert_eq!(rest(&ms), " | 5 ms in 2 more labels");
    }

    #[test]
    fn transfers_keep_their_own_label_outside_a_guard() {
        assert_eq!(transfer_label(), TRANSFERS);
        TRANSFER_AS.set(7);
        assert_eq!(transfer_label(), 7);
        drop(TransferGuard(0));
        assert_eq!(transfer_label(), TRANSFERS);
    }
}
