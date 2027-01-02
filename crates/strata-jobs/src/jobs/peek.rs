use std::arch::x86_64::__m128i;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;

const LOAD: usize = 3;
const LOST: usize = 4;

static STRAY: AtomicU32 = AtomicU32::new(0);
static GUARDED: OnceLock<bool> = OnceLock::new();

#[unsafe(naked)]
extern "sysv64" fn load_wide_or_zero(at: usize) {
    core::arch::naked_asm!("movups xmm0, [rdi]", "ret", "xorps xmm0, xmm0", "ret")
}

#[unsafe(naked)]
extern "sysv64" fn load_or_zero(at: usize) -> usize {
    core::arch::naked_asm!("mov rax, [rdi]", "ret", "xor eax, eax", "ret")
}

#[inline(always)]
pub(super) fn peek_wide(at: usize) -> [u32; 4] {
    let value: __m128i;
    unsafe {
        core::arch::asm!("call {}", sym load_wide_or_zero, in("rdi") at, out("xmm0") value, options(readonly));
        std::mem::transmute(value)
    }
}

#[inline(always)]
pub(super) fn peek(at: usize) -> usize {
    let value;
    unsafe {
        core::arch::asm!("call {}", sym load_or_zero, in("rdi") at, out("rax") value, options(readonly));
    }
    value
}

pub(super) fn follow(at: usize, offset: usize) -> usize {
    match at {
        0 => 0,
        at => peek(at.wrapping_add(offset)),
    }
}

pub(super) fn guarded() -> bool {
    *GUARDED.get_or_init(|| {
        let loads = [
            load_or_zero as *const () as usize,
            load_wide_or_zero as *const () as usize,
        ];
        loads.into_iter().all(|load| {
            crate::host::fault::guard_counted(load, load + LOAD, load + LOST, &STRAY)
                .inspect_err(|why| {
                    crate::log::warn!(
                        why,
                        "keeping the title's reads that may meet a freed object"
                    );
                })
                .is_ok()
        })
    })
}
