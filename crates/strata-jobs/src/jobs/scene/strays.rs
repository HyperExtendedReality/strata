use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

const WINDOW: u32 = 1000;
const TOLERATED: u32 = 200;
const LOAD: usize = 3;
const LOST: usize = 4;

type Load = extern "sysv64" fn(usize) -> usize;

pub(super) struct Strays {
    load: Load,
    lost: AtomicU32,
    before: AtomicU32,
    opened: AtomicU32,
    deep: AtomicBool,
}

#[unsafe(naked)]
extern "sysv64" fn load_mesh(at: usize) -> usize {
    core::arch::naked_asm!("mov rax, [rdi]", "ret", "xor eax, eax", "ret")
}

pub(super) static MESHES: Strays = Strays::new(load_mesh);

#[inline(always)]
pub(super) fn meshed(at: usize) -> usize {
    load_mesh(at)
}

fn clock() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32
}

impl Strays {
    const fn new(load: Load) -> Self {
        Self {
            load,
            lost: AtomicU32::new(0),
            before: AtomicU32::new(0),
            opened: AtomicU32::new(0),
            deep: AtomicBool::new(false),
        }
    }

    pub(super) fn guard(&'static self) -> bool {
        let load = self.load as *const () as usize;
        match crate::host::fault::guard_counted(load, load + LOAD, load + LOST, &self.lost) {
            Ok(()) => {
                self.opened.store(clock(), Ordering::Relaxed);
                self.deep.store(true, Ordering::Relaxed);
                true
            }
            Err(error) => {
                crate::log::warn!(error, "scene: the meshes are not read ahead");
                false
            }
        }
    }

    #[inline(always)]
    pub(super) fn deep(&self) -> bool {
        self.deep.load(Ordering::Relaxed)
    }

    pub(super) fn follow(&self) {
        let now = clock();
        let lost = self.lost.load(Ordering::Relaxed);
        let opened = self.opened.load(Ordering::Relaxed);
        if now.wrapping_sub(opened) >= WINDOW {
            if self
                .opened
                .compare_exchange(opened, now, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                self.before.store(lost, Ordering::Relaxed);
                self.deep.store(true, Ordering::Relaxed);
            }
            return;
        }
        let since = lost.wrapping_sub(self.before.load(Ordering::Relaxed));
        if since > TOLERATED && self.deep() && self.deep.swap(false, Ordering::Relaxed) {
            crate::log::debug!(
                since,
                "scene: too many stale pointers, not reading ahead until the next second"
            );
        }
    }
}
