//! The title waits at its render phases until the host pipelines are made
//! (vodka `apps/larp/src/hooks.rs` `render_phases_create` and
//! `larp-gpu/src/pipeline/make.rs` `wait_until_all_made`).
//!
//! `frame_render_phases_create()` (title+0x1D87EF0, the Series X 1.0.2.1
//! build every sibling names) builds every render phase once, after the
//! start press: its constructors create the title's second batch of
//! pipelines and it ends by waiting for all its pipeline jobs. Here a
//! creation returns at once, so the world started with the batch still
//! being built, and each dispatch of a compute pipeline not yet made waited
//! for it in the frame (runs G41/G42: 13-42 s apiece, eight in a row).
//! Detoured, the function runs as it was and then waits until the
//! background precompiler ([`crate::pipeline_warm`]) has nothing queued,
//! while the loading screen keeps presenting with the compile screen over
//! it ([`banner`]). The title's hang watchdog is fed meanwhile, as vodka's
//! `feeder` does (heartbeat title+0x71b6338).
//!
//! `STRATA_PHASE_HOLD=0` turns it off; `STRATA_PHASE_HOLD_S` caps the wait
//! (default 1800 s).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const RVA: usize = 0x01d8_7ef0;
/// `push r15; push r14; push rsi; push rdi; push rbx; sub rsp, 0x40;
/// cmp qword [rip+0x82a4ffd], 0`: moved to the relay (the `cmp` through
/// `rax`, which neither path reads before writing it), which jumps back to
/// the `je` at +0x13.
const ENTRY: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x83, 0x3d, 0xfd, 0x4f,
    0x2a, 0x08, 0x00,
];
/// The `cmp`'s operand: title+0x1D87F03+0x82A4FFD.
const FLAG_RVA: usize = 0x01d8_7f03 + 0x082a_4ffd;
/// The title's watchdog heartbeat (vodka `larp-loader/src/hooks.rs`).
const HEARTBEAT_RVA: usize = 0x071b_6338;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);
static HOLDING: AtomicBool = AtomicBool::new(false);
/// `ENQUEUED` when the hold began: the screen counts this batch alone.
static BATCH_FROM: AtomicU64 = AtomicU64::new(0);

/// The compile screen's text while the title is held, or while the queue
/// has a sizeable batch: `(headline, made, of)`.
pub fn banner() -> Option<(&'static str, u64, u64)> {
    let (queued, left) = crate::pipeline_warm::status();
    if left == 0 {
        return None;
    }
    let from = BATCH_FROM.load(Ordering::Relaxed).min(queued);
    let of = queued - from;
    let made = of.saturating_sub(left);
    if HOLDING.load(Ordering::Relaxed) {
        Some(("COMPILING SHADERS", made, of))
    } else if left >= 8 {
        Some(("COMPILING SHADERS IN THE BACKGROUND", made, of))
    } else {
        None
    }
}

/// Whether the title is held at its render phases for the precompiler.
pub fn holding() -> bool {
    HOLDING.load(Ordering::Relaxed)
}

static IN_WORLD: AtomicBool = AtomicBool::new(false);

/// Whether the hold has ended: the title runs its world.
pub fn in_world() -> bool {
    IN_WORLD.load(Ordering::Relaxed)
}

fn cap() -> Duration {
    let s = crate::envx::var("STRATA_PHASE_HOLD_S")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1800);
    Duration::from_secs(s.clamp(1, 7200))
}

/// Waits until nothing is queued for the precompiler (or the cap), feeding
/// the title's watchdog.
fn wait_until_all_made() {
    let began = Instant::now();
    let (queued, left) = crate::pipeline_warm::status();
    BATCH_FROM.store(queued.saturating_sub(left), Ordering::Relaxed);
    HOLDING.store(true, Ordering::Relaxed);
    crate::crash::log_line(&format!(
        "pipelines: the title's render phases are built; holding it until the {left} queued pipelines are made"
    ));
    let cap = cap();
    let mut said = Instant::now();
    loop {
        let (_, left) = crate::pipeline_warm::status();
        if left == 0 || began.elapsed() >= cap {
            break;
        }
        let at = HEARTBEAT.load(Ordering::Relaxed);
        if at != 0 {
            // SAFETY: the heartbeat of this build (the entry bytes matched),
            // an aligned 8-byte value in the mapped image; only the title's
            // watchdog reads it, to see whether it changed.
            unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
        }
        if said.elapsed() >= Duration::from_secs(10) {
            said = Instant::now();
            crate::crash::log_line(&format!(
                "pipelines: holding at the render phases, {left} left ({:.0} s)",
                began.elapsed().as_secs_f64()
            ));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    HOLDING.store(false, Ordering::Relaxed);
    IN_WORLD.store(true, Ordering::Relaxed);
    let (_, left) = crate::pipeline_warm::status();
    crate::crash::log_line(&format!(
        "pipelines: released the title after {:.1} s ({left} still queued)",
        began.elapsed().as_secs_f64()
    ));
}

/// In place of `frame_render_phases_create()`.
extern "system" fn phases_created() -> u64 {
    // SAFETY: the function as it was (the relay); it takes no argument.
    let original: extern "system" fn() -> u64 =
        unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let result = original();
    wait_until_all_made();
    result
}

pub fn hook(base: usize, size: usize) {
    if crate::envx::var("STRATA_PHASE_HOLD").is_ok_and(|v| v.trim() == "0")
        || RVA + ENTRY.len() > size
        || HEARTBEAT_RVA + 8 > size
    {
        return;
    }
    // SAFETY: inside the mapped image (checked above).
    let entry = unsafe { std::slice::from_raw_parts((base + RVA) as *const u8, ENTRY.len()) };
    if entry != ENTRY {
        crate::crash::log_line("title fix: render-phase hold not placed (another build)");
        return;
    }
    let mut relay = ENTRY[..11].to_vec();
    relay.extend_from_slice(&[0x48, 0xb8]); // mov rax, imm64
    relay.extend_from_slice(&((base + FLAG_RVA) as u64).to_le_bytes());
    relay.extend_from_slice(&[0x48, 0x83, 0x38, 0x00]); // cmp qword [rax], 0
    relay.extend_from_slice(&crate::title_fixes::far_jump(base + RVA + ENTRY.len()));
    let Some(relay) = crate::title_fixes::place_code(&relay) else {
        return;
    };
    ORIGINAL.store(relay, Ordering::Release);
    let mut jump = vec![0x48, 0xb8];
    jump.extend_from_slice(&(phases_created as *const () as u64).to_le_bytes());
    jump.extend_from_slice(&[0xff, 0xe0]); // jmp rax
    jump.resize(ENTRY.len(), 0x90);
    // SAFETY: the bytes compared above, in the mapped image; no title code
    // has run yet.
    let placed = unsafe { crate::patch::write_code((base + RVA) as *mut u8, &ENTRY, &jump) }
        == crate::patch::PatchResult::Applied;
    if placed {
        HEARTBEAT.store(base + HEARTBEAT_RVA, Ordering::Relaxed);
    }
    crate::crash::log_line(&format!(
        "title fix: render-phase hold (the world waits for its pipelines, vodka): {}",
        if placed { "yes" } else { "NO" }
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entry_holds_whole_instructions() {
        // Five pushes (7 bytes), sub rsp (4), cmp [rip], imm8 (8).
        assert_eq!(ENTRY.len(), 19);
        assert_eq!(&ENTRY[11..14], &[0x48, 0x83, 0x3d]);
        let disp = i32::from_le_bytes(ENTRY[14..18].try_into().unwrap());
        assert_eq!(RVA + ENTRY.len() + disp as usize, FLAG_RVA);
    }
}
