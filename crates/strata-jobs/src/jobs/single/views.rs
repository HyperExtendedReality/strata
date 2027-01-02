use super::{base, fan, global, read, title};
use crate::patching::near;
use crate::patching::replace::{ReplaceError, patch_group};
use std::sync::atomic::{AtomicU8, Ordering};

const LOOP: usize = 0x80_d2bb;
const AFTER: usize = 0x80_d4d4;
const HELD: [u8; 24] = [
    0x48, 0x8d, 0xac, 0x24, 0x90, 0x05, 0x00, 0x00, 0x48, 0x8d, 0x9c, 0x24, 0x30, 0x09, 0x00, 0x00,
    0x4c, 0x8d, 0x74, 0x24, 0x20, 0x31, 0xff, 0x48,
];
const PIECES: usize = 4;

type Ask = unsafe extern "win64" fn(usize) -> u8;
type Describe = unsafe extern "win64" fn(usize, *mut View, usize) -> u8;
type Next = unsafe extern "win64" fn() -> *mut View;

#[repr(C, align(32))]
struct View([u8; 0xb50 + 0x10]);

impl View {
    fn at(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }

    unsafe fn count(&self, at: usize) -> u32 {
        unsafe { read(self.0.as_ptr().addr() + at) }
    }

    unsafe fn put(&self, to: *mut u8) {
        unsafe {
            let from = self.0.as_ptr();
            let copy = |at: usize, len: usize| {
                std::ptr::copy_nonoverlapping(from.add(at), to.add(at), len);
            };
            copy(0, 0x570);
            copy(0x570, 0x60);
            copy(0x5d0, 0x210);
            copy(0x7e0, 0x10);
            for (count, list, size) in [(0x870, 0x7f0, 32), (0x900, 0x880, 32), (0xb10, 0xa90, 16)]
            {
                copy(count, 4);
                copy(list, self.count(count) as i32 as usize * size);
            }
            copy(0x910, 0x180);
            copy(0xb20, 0x28);
        }
    }
}

unsafe fn method(view: usize, at: usize) -> usize {
    unsafe { read(read::<usize>(view) + at) }
}

unsafe extern "win64" fn describe(count: u32, group: usize) {
    unsafe {
        let ask =
            |view: usize, at: usize| std::mem::transmute::<usize, Ask>(method(view, at))(view) != 0;
        let views: Vec<usize> = (0..count as usize)
            .map(|i| read::<usize>(read::<usize>(global::<usize>(0x983_c0e0)) + i * 8))
            .filter(|&view| ask(view, 0x50) && read::<u8>(view + 0x752) == 1 && !ask(view, 0xa8))
            .collect();
        let describe = title::<Describe>(0x544_d850);
        let mut out: Vec<View> = Vec::with_capacity(views.len());
        out.spare_capacity_mut()
            .iter_mut()
            .for_each(|view| view.as_mut_ptr().write_bytes(0, 1));
        out.set_len(views.len());
        let made: Vec<AtomicU8> = views.iter().map(|_| AtomicU8::new(2)).collect();
        let first = out.as_mut_ptr() as usize;
        let one = |i: usize| {
            let made_one = describe(views[i], (first as *mut View).add(i), group);
            made[i].store(u8::from(made_one != 0), Ordering::Relaxed);
        };
        let usual = |view: usize| {
            method(view, 0x48) == base() + 0xa1_c550 && method(view, 0xb0) == base() + 0xa1_cac0
        };
        let pieces = views.len().min(PIECES);
        fan(pieces as u32, &|piece| {
            for i in (piece as usize..views.len()).step_by(pieces) {
                if usual(views[i]) {
                    one(i);
                }
            }
        });
        for (i, view) in out.iter_mut().enumerate() {
            if made[i].load(Ordering::Relaxed) == 2 {
                one(i);
            }
            if made[i].load(Ordering::Relaxed) != 0 {
                *view.at().add(0x727) &= 0xfe;
                view.put(title::<Next>(0x544_d820)().cast());
            }
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let at = base() + LOOP;
    let held = unsafe { std::slice::from_raw_parts(at as *const u8, HELD.len()) };
    if held != HELD {
        crate::log::warn!("single jobs: keeping the title's views, instructions differ");
        return Ok(());
    }
    let mut code = vec![0x44, 0x89, 0xe9, 0x48, 0x89, 0xf2, 0x48, 0xb8];
    code.extend((describe as *const () as usize).to_le_bytes());
    code.extend([0xff, 0xd0]);
    let Some(jump) = near::jump(at + code.len(), base() + AFTER) else {
        return Ok(());
    };
    code.extend(jump);
    match unsafe { patch_group("views", [(at, code.as_slice())]) } {
        Ok(()) => {}
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => crate::log::warn!(%error, "single jobs: keeping the title's views"),
    }
    Ok(())
}
