mod areas;
mod lanes;
mod layers;
mod modifiers;
mod portals;
pub(super) mod returns;
mod shown;
mod steps;
mod views;

use super::fan::fan;
use super::image::{base, call, entry, fetch, fetch_owned, global, place, read, title};
use crate::patching::replace::ReplaceError;

#[derive(Clone, Copy)]
struct Pool {
    items: usize,
    stride: usize,
    marks: usize,
    live: u32,
}

impl Pool {
    #[inline(always)]
    unsafe fn at(pool: usize) -> Self {
        unsafe {
            Self {
                items: read(pool),
                stride: read::<u32>(pool + 8) as usize,
                marks: read(pool + 0x28),
                live: read(pool + 0x30),
            }
        }
    }

    #[inline(always)]
    fn mark(&self, index: usize) -> usize {
        self.marks + index * 4
    }

    #[inline(always)]
    fn item(&self, index: usize) -> usize {
        self.items + index * self.stride
    }

    #[inline(always)]
    unsafe fn holds(&self, index: usize) -> bool {
        self.items != 0 && !unsafe { read::<u32>(self.mark(index)) } & self.live == 0
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    areas::install()?;
    modifiers::install()?;
    portals::install()?;
    layers::install()?;
    views::install()?;
    lanes::install()?;
    returns::install()?;
    shown::install()?;
    steps::install()
}
