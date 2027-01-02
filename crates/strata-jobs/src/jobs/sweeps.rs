mod decals;
mod purge;
mod skim;
mod spheres;
mod tables;

use super::fan::fan;
use super::image::{read, title, write};
use crate::patching::replace::ReplaceError;
use std::cell::UnsafeCell;

const NOBODY: u32 = 0x1_ffff;

#[derive(Clone, Copy)]
struct Pool {
    items: usize,
    stride: u32,
    size: u32,
    marks: usize,
    live: u32,
}

impl Pool {
    #[inline(always)]
    unsafe fn at(pool: usize) -> Self {
        unsafe {
            Self {
                items: read(pool),
                stride: read(pool + 8),
                size: read(pool + 0xc),
                marks: read(pool + 0x28),
                live: read(pool + 0x30),
            }
        }
    }

    #[inline(always)]
    unsafe fn mark(&self, slot: u32) -> u32 {
        unsafe { read(self.marks + (slot & NOBODY) as usize * 4) }
    }

    #[inline(always)]
    unsafe fn holds(&self, slot: u32) -> bool {
        !unsafe { self.mark(slot) } & self.live == 0
    }

    #[inline(always)]
    fn item(&self, slot: u32) -> usize {
        self.items + slot.wrapping_mul(self.stride) as usize
    }
}

#[repr(align(64))]
#[derive(Default)]
struct Share<T>(UnsafeCell<T>);

#[derive(Default)]
pub(super) struct Shares<T>(Vec<Share<T>>);

unsafe impl<T: Send> Sync for Shares<T> {}

impl<T: Default> Shares<T> {
    pub(super) fn fit(&mut self, pieces: u32) {
        if self.0.len() < pieces as usize {
            self.0.resize_with(pieces as usize, Share::default);
        }
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn own(&self, piece: u32) -> &mut T {
        unsafe { &mut *self.0[piece as usize].0.get() }
    }
}

#[inline(always)]
pub(super) fn part(count: u32, piece: u32, pieces: u32) -> (u32, u32) {
    let at = |piece: u32| (u64::from(count) * u64::from(piece) / u64::from(pieces)) as u32;
    (at(piece), at(piece + 1))
}

type Allocate = unsafe extern "win64" fn(usize, usize) -> usize;
type Free = unsafe extern "win64" fn(usize);

#[derive(Clone, Copy)]
struct List {
    at: usize,
    own: usize,
    room: u32,
}

impl List {
    unsafe fn append<T: Copy>(&self, items: &[T]) {
        if items.is_empty() {
            return;
        }
        unsafe {
            let count = read::<u32>(self.at + 4);
            let wanted = count + items.len() as u32;
            let mut room = read::<u32>(self.at);
            if room < wanted {
                while room < wanted {
                    room += (room / 2).max(1);
                }
                let old = read::<usize>(self.at + 8);
                let new = if room <= self.room {
                    self.own
                } else {
                    title::<Allocate>(0x4d9_c140)(4, room as usize * size_of::<T>())
                };
                if new != old {
                    if old != 0 && new != 0 {
                        std::ptr::copy_nonoverlapping(
                            old as *const T,
                            new as *mut T,
                            count as usize,
                        );
                    }
                    if old != 0 && old != self.own {
                        title::<Free>(0x4d9_c130)(old);
                    }
                }
                write(self.at + 8, new);
                write(self.at, room);
            }
            let to = read::<usize>(self.at + 8);
            if to != 0 {
                std::ptr::copy_nonoverlapping(
                    items.as_ptr(),
                    (to as *mut T).add(count as usize),
                    items.len(),
                );
            }
            write(self.at + 4, wanted);
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    decals::install()?;
    purge::install()?;
    spheres::install()?;
    tables::install()
}
