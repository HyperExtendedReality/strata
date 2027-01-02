mod claims;
mod hook;
mod visible;

use super::image::{base, read};
pub(super) use super::peek::{follow, peek};
use super::peek::{guarded, peek_wide};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};

pub(super) fn ahead() -> bool {
    guarded()
}

#[inline(always)]
fn fetch_far(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_T1>(at as *const i8) };
}

#[derive(Clone, Copy, Default)]
struct Part {
    index: usize,
    store: usize,
}

impl Part {
    const NONE: Self = Self { index: 0, store: 0 };

    const fn at(index: usize) -> Self {
        Self { index, store: 0 }
    }

    fn of(handle: u32, slot: usize) -> Self {
        let kind = (handle >> 17 & 0x1f) as usize;
        unsafe { Column::of(kind, slot) }.part(handle)
    }

    #[inline(always)]
    pub(super) fn item(self) -> usize {
        match self.index {
            0 => 0,
            index => match peek(index) as u16 {
                u16::MAX => 0,
                index => unsafe {
                    read::<usize>(self.store) + usize::from(index) * read::<usize>(self.store + 8)
                },
            },
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Column {
    indices: usize,
    step: usize,
    store: usize,
}

impl Column {
    #[inline(always)]
    pub(super) unsafe fn of(kind: usize, slot: usize) -> Self {
        let table = base() + 0xabb_f3b0 + kind * 0x238;
        match unsafe { read::<u8>(table + slot) } {
            0xff => Self::default(),
            column => unsafe { Self::within(table, usize::from(column)) },
        }
    }

    #[inline(always)]
    unsafe fn within(table: usize, column: usize) -> Self {
        unsafe {
            let width = read::<u32>(table + 0x14) as usize;
            if width == 0 {
                return Self::default();
            }
            Self {
                indices: read::<usize>(table + 0x20) + column * 2,
                step: width * 2,
                store: read::<usize>(table + 0x30) + column * 16,
            }
        }
    }

    pub(super) const fn only(index: usize) -> Self {
        Self {
            indices: index,
            step: 0,
            store: 0,
        }
    }

    #[inline(always)]
    pub(super) fn index(&self, handle: u32) -> usize {
        self.indices + self.step * (handle & 0x1_ffff) as usize
    }

    #[inline(always)]
    pub(super) fn item(&self, index: usize) -> usize {
        Part {
            index,
            store: self.store,
        }
        .item()
    }

    #[inline(always)]
    fn part(&self, handle: u32) -> Part {
        Part {
            index: self.index(handle),
            store: self.store,
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if !guarded() {
        return Ok(());
    }
    claims::install()?;
    visible::install()
}
