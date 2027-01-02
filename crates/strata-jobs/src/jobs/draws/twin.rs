use crate::jobs::image::{base, unchanged};
use std::mem::offset_of;
use std::ptr;

const IMAGE: usize = 0xb10_0000;
pub(super) const TABLES: usize = 64;

#[repr(C)]
pub(super) struct Array {
    pub(super) room: u32,
    pub(super) count: u32,
    pub(super) items: *mut u8,
}

#[repr(C, align(64))]
pub(super) struct Own {
    pub(super) begin: usize,
    pub(super) end: usize,
    pub(super) late: Array,
    pub(super) parts: [Array; TABLES],
    pub(super) bodies: [Array; TABLES],
}

pub(super) const BEGIN: usize = offset_of!(Own, begin);
pub(super) const END: usize = offset_of!(Own, end);
pub(super) const LATE: usize = offset_of!(Own, late);
pub(super) const PARTS: usize = offset_of!(Own, parts);
pub(super) const BODIES: usize = offset_of!(Own, bodies);

pub(super) struct Shape {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) digest: &'static str,
    pub(super) fields: &'static [u16],
    pub(super) slots: &'static [(u16, usize, usize)],
}

pub(super) struct Twin {
    pub(super) code: usize,
    pub(super) own: *mut Own,
}

const LEA: u8 = 0x8d;
const LOAD: u8 = 0x8b;

impl Shape {
    fn code(&self, at: usize, own: usize) -> Option<Vec<u8>> {
        let from = (base() + self.start) as *const u8;
        let code = unsafe { std::slice::from_raw_parts(from, self.end - self.start) }.to_vec();
        let mut code = code;
        // A redirected load is a call to code of the runtime's, as far from the copy as from here.
        for (load, _) in crate::host::tls_loads(self.start, self.end) {
            let field = load + 1..load + 5;
            let old = i32::from_le_bytes(code[field.clone()].try_into().unwrap());
            let by = (base() + self.start) as i64 - at as i64;
            let new = i32::try_from(i64::from(old) + by).ok()?;
            code[field].copy_from_slice(&new.to_le_bytes());
        }
        self.moved(
            code,
            base(),
            crate::host::scene_pool::queue(base()),
            at,
            own,
        )
    }

    /// `code`, the scan of the title mapped at `base`, for a copy at `at` that reads `own`.
    fn moved(
        &self,
        mut code: Vec<u8>,
        base: usize,
        queue: usize,
        at: usize,
        own: usize,
    ) -> Option<Vec<u8>> {
        let from = base + self.start;
        let mut shift = |field: u16, by: usize| {
            let field = field as usize;
            let old = i32::from_le_bytes(code[field..field + 4].try_into().unwrap());
            let new = i32::try_from(i64::from(old) + by as i64).ok()?;
            code[field..field + 4].copy_from_slice(&new.to_le_bytes());
            Some(())
        };
        // First to `own`, which the title's code reaches too: the queue can be past the image and the copy far
        // before it, more than a displacement apart.
        for &(field, target, slot) in self.slots {
            let target = if slot == BEGIN { queue } else { base + target };
            shift(field, (own + slot).wrapping_sub(target))?;
        }
        for &field in self.fields {
            shift(field, from.wrapping_sub(at))?;
        }
        for &(field, _, slot) in self.slots {
            if slot == BEGIN {
                let opcode = &mut code[field as usize - 2];
                if *opcode != LEA {
                    return None;
                }
                *opcode = LOAD;
            }
        }
        Some(code)
    }

    pub(super) fn twins(&self, count: usize) -> Option<Vec<Twin>> {
        if !unchanged(self.start, self.end, self.digest) {
            return None;
        }
        let page = crate::host::mem::PAGE;
        let len = self.end - self.start;
        let stride = len.next_multiple_of(64);
        let codes = (stride * count).next_multiple_of(page);
        let owns = (size_of::<Own>() * count).next_multiple_of(page);
        let place = crate::host::mem::near(base()..base() + IMAGE, codes + owns).ok()?;
        let at = place.as_ptr() as usize;
        let twins: Vec<Twin> = (0..count)
            .map(|index| Twin {
                code: at + stride * index,
                own: (at + codes + size_of::<Own>() * index) as *mut Own,
            })
            .collect();
        let written = twins.iter().all(|twin| {
            let Some(code) = self.code(twin.code, twin.own as usize) else {
                return false;
            };
            unsafe {
                ptr::copy_nonoverlapping(code.as_ptr(), twin.code as *mut u8, code.len());
                twin.own.write_bytes(0, 1);
            }
            true
        });
        if !written || crate::host::mem::seal(place, codes).is_err() {
            crate::host::mem::unmap_near(place);
            return None;
        }
        Some(twins)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_far_from_the_queue_reads_its_own_range() {
        const SCAN: Shape = Shape {
            start: 0x1000,
            end: 0x1007,
            digest: "",
            fields: &[3],
            slots: &[(3, 0x940_bff0, BEGIN)],
        };
        let base = 0x1_4000_0000_usize;
        let at = base - 0x7750_0000;
        let own = at + 0x1000;
        for queue in [base + 0x940_bff0, base + 0xb20_0000] {
            let mut code = vec![0x48, LEA, 0x3d, 0, 0, 0, 0];
            code[3..].copy_from_slice(&((queue - (base + 0x1007)) as i32).to_le_bytes());
            let copy = SCAN.moved(code, base, queue, at, own).unwrap();
            assert_eq!(copy[..3], [0x48, LOAD, 0x3d]);
            let reads = (at + 7)
                .wrapping_add_signed(i32::from_le_bytes(copy[3..].try_into().unwrap()) as isize);
            assert_eq!(reads, own + BEGIN, "queue at {queue:#x}");
        }
    }
}
