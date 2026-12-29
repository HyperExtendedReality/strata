//! Animation scheduler priority and clip active-state optimizations for the
//! verified retail build.
//!
//! Each patch compares the exact bytes (and full body hash where applicable)
//! it replaces before writing, and leaves the title's code untouched on any
//! mismatch.
//!
//! - `STRATA_ANIM_LPT_PRIO` (default `1`, `=0` disables): promotes animation
//!   post-job priority in the dependency builder at `+0x0007_487b` (inside
//!   `+0x0007_4780`), using a verified 32-byte stub on a near executable page.
//! - `STRATA_ANIM_CLIP_DEVIRT` (default `1`, `=0` disables): replaces the
//!   clip active-state dispatch (`+0x4f9_7ea0`) and base check (`+0x4f9_7ff0`)
//!   with devirtualized equivalents that avoid redundant vtable loads.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const LPT_BUILDER_RVA: usize = 0x0007_4780;
const LPT_BUILDER_LEN: usize = 1520;
const LPT_BUILDER_HASH: &str = "dea95f17a4b7029b159afcbfa73116a56407a9018d055d640e159ceecbefe6d4";
const LPT_SITE_RVA: usize = 0x0007_487b;
const LPT_SITE_LEN: usize = 7;
const LPT_SITE_ORIGINAL: [u8; LPT_SITE_LEN] = [0x45, 0x88, 0xbe, 0x9c, 0x00, 0x00, 0x00];
const LPT_SITE_HASH: &str = "7dbc61e3386fbbf8fe0b0efb5510981f4ab33f685f6a7efb791c21a68c5d808c";
const LPT_STUB_LEN: usize = 32;
const LPT_STUB_BODY: [u8; LPT_STUB_LEN - 5] = [
    0x41, 0x8d, 0x47, 0x01, 0x41, 0x83, 0xff, 0x05, 0x41, 0x0f, 0x47, 0xc7, 0x80, 0x7f, 0x08, 0x02,
    0x41, 0x0f, 0x44, 0xc7, 0x41, 0x88, 0x86, 0x9c, 0x00, 0x00, 0x00,
];

const ANIM_CHECK_CLIP_ACTIVE_DISPATCH_RVA: usize = 0x4f9_7ea0;
const ANIM_CHECK_CLIP_ACTIVE_BASE_RVA: usize = 0x4f9_7ff0;
const ANIM_CLIP_ID_CHECK_RVA: usize = 0x4f9_82e0;
const ANIM_DEFAULT_END_TIME_FN_RVA: usize = 0x5ea_6300;
const ANIM_GET_FIELD_FC_FN_RVA: usize = 0x522_fbd0;
const ANIM_GET_ZERO_FN_RVA: usize = 0x4e5_9bb0;
const ANIM_GET_ONE_FN_RVA: usize = 0x093_cd00;

const ANIM_CHECK_CLIP_ACTIVE_DISPATCH_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x20, 0x48, 0x8b, 0x01,
];

const ANIM_CHECK_CLIP_ACTIVE_BASE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x20, 0xf6, 0x41, 0x1c,
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_DISPATCH: AtomicUsize = AtomicUsize::new(0);
static ORIG_BASE: AtomicUsize = AtomicUsize::new(0);

type AnimClipBoolMethodFn = unsafe extern "win64" fn(*const u8) -> u8;
type AnimClipFloatMethodFn = unsafe extern "win64" fn(*const u8) -> f32;
type AnimClipIdCheckFn = unsafe extern "win64" fn(u32) -> u8;

fn rel32(next: usize, to: usize) -> Option<i32> {
    i32::try_from(to as i128 - next as i128).ok()
}

fn verify_lpt_builder(bytes: &[u8], builder_hash: &str) -> Result<(), &'static str> {
    if bytes.len() < LPT_BUILDER_LEN {
        return Err("builder too short");
    }
    let builder = &bytes[..LPT_BUILDER_LEN];
    if blake3::hash(builder).to_hex().as_str() != builder_hash {
        return Err("builder hash mismatch");
    }
    let site_off = LPT_SITE_RVA - LPT_BUILDER_RVA;
    let site = &builder[site_off..site_off + LPT_SITE_LEN];
    if site != LPT_SITE_ORIGINAL || blake3::hash(site).to_hex().as_str() != LPT_SITE_HASH {
        return Err("site bytes mismatch");
    }
    Ok(())
}

fn build_lpt_stub(site: usize, stub: usize) -> Option<([u8; LPT_STUB_LEN], [u8; LPT_SITE_LEN])> {
    let to_stub = rel32(site + 5, stub)?;
    let back = rel32(stub + LPT_STUB_LEN, site + LPT_SITE_LEN)?;
    let mut code = [0u8; LPT_STUB_LEN];
    code[..LPT_STUB_BODY.len()].copy_from_slice(&LPT_STUB_BODY);
    code[LPT_STUB_BODY.len()] = 0xe9;
    code[LPT_STUB_BODY.len() + 1..].copy_from_slice(&back.to_le_bytes());

    let mut jump = [0xe9, 0, 0, 0, 0, 0x66, 0x90];
    jump[1..5].copy_from_slice(&to_stub.to_le_bytes());
    Some((code, jump))
}

unsafe fn install_lpt_prio(base: usize, size: usize) {
    if size < LPT_BUILDER_RVA + LPT_BUILDER_LEN {
        crate::log::warn!("anim lpt priority: image too short");
        return;
    }
    // SAFETY: caller guarantees the mapped image is readable.
    let builder = unsafe {
        std::slice::from_raw_parts((base + LPT_BUILDER_RVA) as *const u8, LPT_BUILDER_LEN)
    };
    if let Err(reason) = verify_lpt_builder(builder, LPT_BUILDER_HASH) {
        crate::log::warn!("anim lpt priority left out: {reason}");
        return;
    }
    let site = base + LPT_SITE_RVA;
    let Ok(page) = crate::near::near(site, 0) else {
        crate::log::warn!("anim lpt priority left out: no near executable page");
        return;
    };
    let stub = page as usize;
    let Some((code, jump)) = build_lpt_stub(site, stub) else {
        crate::log::warn!("anim lpt priority left out: stub out of rel32 range");
        return;
    };
    // SAFETY: fresh page owned by this installer, and verified site before title threads run.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, LPT_STUB_LEN);
        let mut old = 0u32;
        if VirtualProtect(stub as *const _, 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            crate::log::warn!("anim lpt priority left out: stub protect failed");
            return;
        }
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, LPT_STUB_LEN);

        if VirtualProtect(
            site as *const _,
            LPT_SITE_LEN,
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            crate::log::warn!("anim lpt priority left out: site protect failed");
            return;
        }
        std::ptr::copy_nonoverlapping(jump.as_ptr(), site as *mut u8, LPT_SITE_LEN);
        VirtualProtect(site as *const _, LPT_SITE_LEN, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), site as *const _, LPT_SITE_LEN);
    }
    crate::log::info!("anim lpt priority: installed at +{LPT_SITE_RVA:#x}");
}

#[inline(always)]
unsafe fn anim_check_clip_state_active_base_inner(this: *const u8, base: usize) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x4f97ff0`.
    unsafe {
        if (this.add(0x1c).read() & 0x1f) != 0 {
            return 1;
        }
        if (this.add(0x28).read() & 0x10) == 0 {
            let vt = (this as *const *const usize).read();
            let f_c0: AnimClipBoolMethodFn = std::mem::transmute(vt.add(0xc0 / 8).read());
            if f_c0(this) != 0 {
                return 0;
            }
            let vt2 = (this as *const *const usize).read();
            let f_c8: AnimClipBoolMethodFn = std::mem::transmute(vt2.add(0xc8 / 8).read());
            if f_c8(this) != 0 {
                return 0;
            }
        }
        let id_check: AnimClipIdCheckFn = std::mem::transmute(base + ANIM_CLIP_ID_CHECK_RVA);
        if id_check((this.add(0x30) as *const u32).read()) != 0 {
            return 0;
        }
        if (this.add(0x20).read() & 1) != 0 {
            return u8::from((this.add(0x1c).read() & 0x1f) != 0);
        }

        let vt = (this as *const *const usize).read();
        let v28 = vt.add(0x28 / 8).read();
        let end_time = if v28 == base + ANIM_DEFAULT_END_TIME_FN_RVA {
            let v20 = vt.add(0x20 / 8).read();
            let raw_end = if v20 == base + ANIM_GET_FIELD_FC_FN_RVA {
                (this.add(0xfc) as *const f32).read()
            } else if v20 == base + ANIM_GET_ZERO_FN_RVA {
                0.0f32
            } else if v20 == base + ANIM_GET_ONE_FN_RVA {
                1.0f32
            } else {
                let f20: AnimClipFloatMethodFn = std::mem::transmute(v20);
                f20(this)
            };
            raw_end + (this.add(0x2c) as *const f32).read()
        } else {
            let f28: AnimClipFloatMethodFn = std::mem::transmute(v28);
            f28(this)
        };

        let cur_time = (this.add(0x14) as *const f32).read();
        if cur_time > end_time {
            return 1;
        }
        let rate = (this.add(0x18) as *const f32).read();
        if rate >= 0.0 && cur_time >= end_time {
            return 1;
        }
        u8::from((this.add(0x1c).read() & 0x1f) != 0)
    }
}

extern "win64" fn clip_active_dispatch(this: *const u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4f97ea0`.
    unsafe {
        let vt = (this as *const *const usize).read();
        let v40 = vt.add(0x40 / 8).read();
        if v40 != base + ANIM_CHECK_CLIP_ACTIVE_BASE_RVA {
            let override_fn: AnimClipBoolMethodFn = std::mem::transmute(v40);
            return override_fn(this);
        }
        anim_check_clip_state_active_base_inner(this, base)
    }
}

extern "win64" fn clip_active_base(this: *const u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4f97ff0`.
    unsafe { anim_check_clip_state_active_base_inner(this, base) }
}

unsafe fn install_clip_devirt(base: usize, size: usize) {
    let needed = (ANIM_CHECK_CLIP_ACTIVE_BASE_RVA + ANIM_CHECK_CLIP_ACTIVE_BASE_PROLOGUE.len())
        .max(ANIM_CHECK_CLIP_ACTIVE_DISPATCH_RVA + ANIM_CHECK_CLIP_ACTIVE_DISPATCH_PROLOGUE.len());
    if size < needed {
        crate::log::warn!("anim clip devirt: image too short");
        return;
    }
    IMAGE_BASE.store(base, Relaxed);
    // SAFETY: mapped image before title threads run; `detour` checks exact prologue bytes.
    unsafe {
        if let Err(e) = crate::detour::detour(
            base + ANIM_CHECK_CLIP_ACTIVE_DISPATCH_RVA,
            ANIM_CHECK_CLIP_ACTIVE_DISPATCH_PROLOGUE,
            &[],
            clip_active_dispatch as *const () as usize,
            &ORIG_DISPATCH,
        ) {
            crate::log::warn!("anim clip dispatch devirt left out: {e}");
        }
        if let Err(e) = crate::detour::detour(
            base + ANIM_CHECK_CLIP_ACTIVE_BASE_RVA,
            ANIM_CHECK_CLIP_ACTIVE_BASE_PROLOGUE,
            &[],
            clip_active_base as *const () as usize,
            &ORIG_BASE,
        ) {
            crate::log::warn!("anim clip base devirt left out: {e}");
        }
    }
    crate::log::info!("anim clip devirt: installed");
}

/// Installs the verified animation patches.
///
/// # Safety
/// `base` is the mapped retail image of `size` bytes, and no title code has run.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if !hash.eq_ignore_ascii_case(crate::RETAIL_BUILD) {
        return;
    }
    if !crate::off("STRATA_ANIM_LPT_PRIO") {
        // SAFETY: delegated to caller.
        unsafe { install_lpt_prio(base, size) };
    }
    if !crate::off("STRATA_ANIM_CLIP_DEVIRT") {
        // SAFETY: delegated to caller.
        unsafe { install_clip_devirt(base, size) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpt_builder_rejects_short_and_mismatched_bytes() {
        assert!(verify_lpt_builder(&[0u8; 16], LPT_BUILDER_HASH).is_err());
        let bad = vec![0u8; LPT_BUILDER_LEN];
        assert_eq!(
            verify_lpt_builder(&bad, LPT_BUILDER_HASH),
            Err("builder hash mismatch")
        );
    }

    #[test]
    fn lpt_stub_encodes_relative_jumps() {
        let site = 0x1_4007_487busize;
        let stub = 0x1_3fff_0000usize;
        let (code, jump) = build_lpt_stub(site, stub).expect("within rel32");
        assert_eq!(&code[..LPT_STUB_BODY.len()], &LPT_STUB_BODY);
        assert_eq!(code[LPT_STUB_BODY.len()], 0xe9);
        assert_eq!(jump[0], 0xe9);
        assert_eq!(&jump[5..], &[0x66, 0x90]);
        let to_stub = i32::from_le_bytes(jump[1..5].try_into().unwrap());
        assert_eq!((site + 5).wrapping_add_signed(to_stub as isize), stub);
        let back = i32::from_le_bytes(code[LPT_STUB_BODY.len() + 1..].try_into().unwrap());
        assert_eq!(
            (stub + LPT_STUB_LEN).wrapping_add_signed(back as isize),
            site + LPT_SITE_LEN
        );
    }

    #[test]
    fn lpt_stub_rejects_out_of_range_target() {
        assert!(build_lpt_stub(0x1_0000_0000, 0x2_0000_0000).is_none());
    }
}
