pub mod assets;
mod extensions;
pub(super) mod lights;
mod materials;
mod objects;
mod tables;

pub(super) use tables::together;

use crate::patching::replace::ReplaceError;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

const SAMPLE: u32 = 1024;

thread_local! {
    static ASKED: Cell<u32> = const { Cell::new(0) };
}

struct Trust {
    name: &'static str,
    lost: AtomicBool,
}

impl Trust {
    const fn new(name: &'static str) -> Self {
        Self {
            name,
            lost: AtomicBool::new(false),
        }
    }

    #[inline(always)]
    fn holds(&self) -> bool {
        !self.lost.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn sampled(&self) -> bool {
        let asked = ASKED.get().wrapping_add(1);
        ASKED.set(asked);
        asked.is_multiple_of(SAMPLE)
    }

    #[cold]
    fn differs(&self, shape: usize) {
        if !self.lost.swap(true, Ordering::Relaxed) {
            crate::log::warn!(
                name = self.name,
                shape = format_args!("{shape:#x}"),
                "a kept answer differs from the title's, asking every time"
            );
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    materials::install()?;
    tables::install()?;
    lights::install();
    objects::install()?;
    extensions::install()
}
