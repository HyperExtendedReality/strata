//! Where the GPU's time goes (`STRATA_GPU_TIMES=1`), as vodka's card
//! times (`larp-gpu/src/cardzones.rs`, `LARP_CARD_TIMES`): a batch takes a
//! timestamp of the GPU clock wherever its work changes kind (another
//! label: a draw's or dispatch's shader, Strata's own work), and one at its
//! end. Nothing waits for them: when the batch's fence has landed
//! ([`land`], from `release_pending`) each stretch between two timestamps
//! is added to the label of the first, and every 15 s the heaviest forty
//! are logged ([`report`]). A stretch is the time between two points on the
//! queue: it holds whatever overlapped it.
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
    *ON.get_or_init(|| crate::envx::var("STRATA_GPU_TIMES").is_ok_and(|v| v.trim() == "1"))
}

/// Set once the device has host query reset.
pub(crate) static USABLE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CURRENT: Cell<u32> = const { Cell::new(0) };
    /// Host address of the indirect arguments the next labelled work runs.
    static PROBE: Cell<usize> = const { Cell::new(0) };
    static LAST: Cell<(u8, u64, u32)> = const { Cell::new((0, 0, 0)) };
}

struct Names {
    ids: HashMap<(u8, u64), u32>,
    names: Vec<String>,
}

static NAMES: Mutex<Option<Names>> = Mutex::new(None);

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
        n.names.push(format!("{what} {hash:016x}"));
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
        if end {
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
        .take(40)
        .map(|(id, e)| {
            let groups = if e.probed > 0 {
                format!(", groups avg {} most {}", e.groups / e.probed, e.most)
            } else {
                String::new()
            };
            format!("{:.0} ms {} (x{}{groups})", e.ms, name(*id), e.runs)
        })
        .collect();
    Some(format!(
        "GPU time {total:.0} ms by label: {}",
        parts.join(" | ")
    ))
}
