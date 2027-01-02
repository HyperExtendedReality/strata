use crate::jobs::image::read;

#[repr(C)]
pub(super) struct Seen {
    pub(super) entity: *mut u8,
    pub(super) distance: f32,
    pub(super) flags: u32,
    pub(super) fade: u64,
    pub(super) views: u64,
}

const _: () = assert!(size_of::<Seen>() == 32);

impl Seen {
    #[inline(always)]
    pub(super) fn held(&self) -> usize {
        if self.flags & 1 == 0 {
            0
        } else {
            self.entity.addr()
        }
    }
}

pub(super) struct Part {
    pub(super) index: usize,
    pub(super) items: usize,
    pub(super) stride: usize,
}

impl Part {
    #[inline(always)]
    pub(super) unsafe fn of(base: usize, handle: u32, class: u8, slot: usize) -> Option<Self> {
        unsafe {
            let kind = (handle >> 17) as usize & 0x1f;
            if kind != usize::from(class) {
                return None;
            }
            let kind = base + 0xabb_f3b0 + kind * 0x238;
            let width = read::<u32>(kind + 0x14) as usize;
            let column = usize::from(read::<u8>(kind + slot));
            if width == 0 || column == 0xff {
                return None;
            }
            let store = read::<usize>(kind + 0x30) + column * 16;
            Some(Self {
                index: read::<usize>(kind + 0x20)
                    + (width * (handle as usize & 0x1_ffff) + column) * 2,
                items: read(store),
                stride: read(store + 8),
            })
        }
    }

    #[inline(always)]
    pub(super) unsafe fn at(&self) -> Option<usize> {
        match unsafe { read::<u16>(self.index) } {
            0xffff => None,
            index => Some(self.items + usize::from(index) * self.stride),
        }
    }
}
