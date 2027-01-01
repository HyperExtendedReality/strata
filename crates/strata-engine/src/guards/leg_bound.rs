//! Null-bound guards for the Leg/Foot IK solvers (retail build `1.0.2.1`).
//!
//! **What goes wrong.** The Ped Leg/Foot IK solver (`CLegIkSolver`) caches a pointer to the Ped's
//! physics/mover component (`0x32`, looked up via `+0x4E6_3D10`) in `[state + 0x8]` (including in
//! the persistent `0x530`-byte state at `[solver + 0x308]` reused by the async MoVE job callback
//! `+0x340_7B40`). That component's `+0x928` field holds a nullable physics bound pointer whose
//! `+0x28` float is the vertical offset; reset/teardown paths such as `+0x4B4_0780` (`+0x4B4_0948`)
//! and `+0x0AA_F0F0` (`+0x0AA_F6AE`) clear `[comp + 0x928] = 0` while the Ped component remains
//! alive, and other callers of `+0x4E6_3D10` (`+0x05B_9B05`, `+0x07B_760D`, `+0x081_5B52`,
//! `+0x38C_05D2`) explicitly null-check `[comp + 0x928]` before reading `[bound + 0x28]`.
//!
//! Six Leg/Foot IK solver functions check `[state + 0x8] != 0` (with a built-in fallback branch)
//! or look up component `0x32`, then dereference `[[comp + 0x928] + 0x28]` without testing
//! `[comp + 0x928]` for null:
//! - `+0x202_1010`: async pelvis IK (`+0x202_1665`, `vaddss xmm0, xmm1, [rax+0x28]`)
//! - `+0x340_A190`: async foot IK (`+0x340_A489`, `vmovss xmm11, [rax+0x28]`)
//! - `+0x00D_5BE0`: sync pelvis IK (`+0x00D_6458`, `vaddss xmm0, xmm1, [rax+0x28]`)
//! - `+0x00D_1530`: sync foot IK (`+0x00D_1823`, `vmovss xmm10, [rax+0x28]`)
//! - `+0x00C_A9A0`: Leg IK root-height helper (`+0x00C_AA81`, `vbroadcastss xmm1, [rax+0x28]`)
//! - `+0x202_6F30`: Leg IK contact Z-offset helper (`+0x202_6FDE`, `vaddss xmm0, xmm0, [rax+0x28]`)
//!
//! **What this does.** Verifies the retail bytes of all six functions and places near stubs:
//! 1. At each entry check (the first five functions), routes to the title's own fallback branch
//!    whenever `[comp + 0x928]` is already null.
//! 2. At every `[comp + 0x928] -> +0x28` dereference site (all six functions), also checks the
//!    loaded pointer locally so a concurrent `[comp + 0x928] = 0` write between the entry check
//!    and the dereference cannot fault (treating the missing bound offset as `0.0`, or skipping
//!    the Z adjustment in `+0x202_6F30`).
//!
//! GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

// --- 1. Async pelvis IK (+0x202_1010) ----------------------------------------------------------

/// `cmp qword ptr [rsi+0x8], 0; je +0x202_16DD`.
const ASYNC_PELVIS_CHECK_AT: usize = 0x202_15C5;
const ASYNC_PELVIS_CHECK: [u8; 11] = [
    0x48, 0x83, 0x7E, 0x08, 0x00, 0x0F, 0x84, 0x0D, 0x01, 0x00, 0x00,
];
const ASYNC_PELVIS_CONT: usize = ASYNC_PELVIS_CHECK_AT + ASYNC_PELVIS_CHECK.len();
const ASYNC_PELVIS_FALLBACK: usize = 0x202_16DD;

/// `mov rax, [rax+0x928]; vfmsub213ss xmm1, xmm6, xmm0; vaddss xmm0, xmm1, [rax+0x28]`.
const ASYNC_PELVIS_DEREF_AT: usize = 0x202_1659;
const ASYNC_PELVIS_DEREF: [u8; 17] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC4, 0xE2, 0x49, 0xAB, 0xC8, 0xC5, 0xF2, 0x58, 0x40,
    0x28,
];
const ASYNC_PELVIS_DEREF_CONT: usize = ASYNC_PELVIS_DEREF_AT + ASYNC_PELVIS_DEREF.len();

// --- 2. Async foot IK (+0x340_A190) ------------------------------------------------------------

/// `cmp qword ptr [rdi+0x8], 0; je +0x340_A386`.
const ASYNC_FOOT_CHECK_AT: usize = 0x340_A363;
const ASYNC_FOOT_CHECK: [u8; 7] = [0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x1C];
const ASYNC_FOOT_CONT: usize = ASYNC_FOOT_CHECK_AT + ASYNC_FOOT_CHECK.len();
const ASYNC_FOOT_FALLBACK: usize = 0x340_A386;

/// `mov rax, [rax+0x928]; vmovss xmm11, [rax+0x28]`.
const ASYNC_FOOT_DEREF_AT: usize = 0x340_A482;
const ASYNC_FOOT_DEREF: [u8; 12] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0x7A, 0x10, 0x58, 0x28,
];
const ASYNC_FOOT_DEREF_CONT: usize = ASYNC_FOOT_DEREF_AT + ASYNC_FOOT_DEREF.len();

// --- 3. Sync pelvis IK (+0x00D_5BE0) -----------------------------------------------------------

/// `cmp qword ptr [rsi+0x8], 0; je +0x00D_6262`.
const SYNC_PELVIS_CHECK_AT: usize = 0x00D_6243;
const SYNC_PELVIS_CHECK: [u8; 7] = [0x48, 0x83, 0x7E, 0x08, 0x00, 0x74, 0x18];
const SYNC_PELVIS_CONT: usize = SYNC_PELVIS_CHECK_AT + SYNC_PELVIS_CHECK.len();
const SYNC_PELVIS_FALLBACK: usize = 0x00D_6262;

/// `mov rax, [rax+0x928]; vfmsub213ss xmm1, xmm7, xmm0; vaddss xmm0, xmm1, [rax+0x28]`.
const SYNC_PELVIS_DEREF_AT: usize = 0x00D_644C;
const SYNC_PELVIS_DEREF: [u8; 17] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC4, 0xE2, 0x41, 0xAB, 0xC8, 0xC5, 0xF2, 0x58, 0x40,
    0x28,
];
const SYNC_PELVIS_DEREF_CONT: usize = SYNC_PELVIS_DEREF_AT + SYNC_PELVIS_DEREF.len();

// --- 4. Sync foot IK (+0x00D_1530) -------------------------------------------------------------

/// `cmp qword ptr [rdi+0x8], 0; je +0x00D_171F`.
const SYNC_FOOT_CHECK_AT: usize = 0x00D_16FF;
const SYNC_FOOT_CHECK: [u8; 7] = [0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x19];
const SYNC_FOOT_CONT: usize = SYNC_FOOT_CHECK_AT + SYNC_FOOT_CHECK.len();
const SYNC_FOOT_FALLBACK: usize = 0x00D_171F;

/// `mov rax, [rax+0x928]; vmovss xmm10, [rax+0x28]`.
const SYNC_FOOT_DEREF_AT: usize = 0x00D_181C;
const SYNC_FOOT_DEREF: [u8; 12] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0x7A, 0x10, 0x50, 0x28,
];
const SYNC_FOOT_DEREF_CONT: usize = SYNC_FOOT_DEREF_AT + SYNC_FOOT_DEREF.len();

// --- 5. Leg IK root-height helper (+0x00C_A9A0) ------------------------------------------------

/// `test r14, r14; sete cl; or cl, al; jne +0x00C_AA93`.
const ROOT_HELPER_CHECK_AT: usize = 0x00C_AA2A;
const ROOT_HELPER_CHECK: [u8; 10] = [0x4D, 0x85, 0xF6, 0x0F, 0x94, 0xC1, 0x08, 0xC1, 0x75, 0x5F];
const ROOT_HELPER_CONT: usize = ROOT_HELPER_CHECK_AT + ROOT_HELPER_CHECK.len();
const ROOT_HELPER_FALLBACK: usize = 0x00C_AA93;

/// `mov rax, [r14+0x928]; vmulps xmm0, xmm0, xmm6; vbroadcastss xmm1, [rax+0x28];`
/// `vsubps xmm1, xmm0, xmm1; vblendps xmm7, xmm0, xmm1, 0x4`.
const ROOT_HELPER_DEREF_AT: usize = 0x00C_AA76;
const ROOT_HELPER_DEREF: [u8; 27] = [
    0x49, 0x8B, 0x86, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xF8, 0x59, 0xC6, 0xC4, 0xE2, 0x79, 0x18, 0x48,
    0x28, 0xC5, 0xF8, 0x5C, 0xC9, 0xC4, 0xE3, 0x79, 0x0C, 0xF9, 0x04,
];
const ROOT_HELPER_DEREF_CONT: usize = ROOT_HELPER_DEREF_AT + ROOT_HELPER_DEREF.len();

// --- 6. Leg IK contact Z-offset helper (+0x202_6F30) -------------------------------------------

/// `mov rax, [rax+0x928]; vshufpd xmm0, xmm7, xmm7, 0x1; vaddss xmm0, xmm0, [rax+0x28]`.
/// Stops before `+0x202_6FE3` (`vinsertps xmm7, xmm7, xmm0, 0x20`), which is also targeted by
/// `jmp +0x202_6FE3` at `+0x202_70F7`.
const CONTACT_Z_DEREF_AT: usize = 0x202_6FD2;
const CONTACT_Z_DEREF: [u8; 17] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xC1, 0xC6, 0xC7, 0x01, 0xC5, 0xFA, 0x58, 0x40,
    0x28,
];
const CONTACT_Z_INSERT_AT: usize = 0x202_6FE3;
const CONTACT_Z_INSERT: [u8; 6] = [0xC4, 0xE3, 0x41, 0x21, 0xF8, 0x20];
const CONTACT_Z_SKIP: usize = 0x202_6FE9;

const ANCHORS: [(usize, &[u8]); 12] = [
    (ASYNC_PELVIS_CHECK_AT, &ASYNC_PELVIS_CHECK),
    (ASYNC_PELVIS_DEREF_AT, &ASYNC_PELVIS_DEREF),
    (ASYNC_FOOT_CHECK_AT, &ASYNC_FOOT_CHECK),
    (ASYNC_FOOT_DEREF_AT, &ASYNC_FOOT_DEREF),
    (SYNC_PELVIS_CHECK_AT, &SYNC_PELVIS_CHECK),
    (SYNC_PELVIS_DEREF_AT, &SYNC_PELVIS_DEREF),
    (SYNC_FOOT_CHECK_AT, &SYNC_FOOT_CHECK),
    (SYNC_FOOT_DEREF_AT, &SYNC_FOOT_DEREF),
    (ROOT_HELPER_CHECK_AT, &ROOT_HELPER_CHECK),
    (ROOT_HELPER_DEREF_AT, &ROOT_HELPER_DEREF),
    (CONTACT_Z_DEREF_AT, &CONTACT_Z_DEREF),
    (CONTACT_Z_INSERT_AT, &CONTACT_Z_INSERT),
];

/// Loads `[state + 0x8]` (`state` encoded via `load_modrm`: `0x46` for `rsi`, `0x47` for `rdi`),
/// jumps to `fallback` if `comp == 0 || [comp + 0x928] == 0`, otherwise continues to `cont`.
/// Clobbers `rax` and flags (both dead at all four solver entry checks).
fn state_bound_check_stub(base: usize, load_modrm: u8, cont: usize, fallback: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x48, 0x8B, load_modrm, 0x08, // mov rax, [rsi|rdi + 0x8]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je fallback
    ]);
    let je_null_comp = code.len() - 1;
    code.extend_from_slice(&[
        0x48, 0x83, 0xB8, 0x28, 0x09, 0x00, 0x00, 0x00, // cmp qword ptr [rax + 0x928], 0
        0x74, 0x00, // je fallback
    ]);
    let je_null_bound = code.len() - 1;
    code.extend_from_slice(&far_jump(base.wrapping_add(cont)));
    let fb = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(fallback)));
    code[je_null_comp] = (fb - (je_null_comp + 1)) as u8;
    code[je_null_bound] = (fb - (je_null_bound + 1)) as u8;
    code
}

/// Guards `mov rax, [rax+0x928]; vfmsub213ss xmm1, xmm6|xmm7, xmm0; vaddss xmm0, xmm1, [rax+0x28]`.
/// When `[rax + 0x928]` is null, copies `xmm1` into `xmm0` (adding `0.0`) and continues to `cont`.
fn pelvis_deref_stub(base: usize, vfmsub_bytes: &[u8; 5], cont: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00]); // mov rax, [rax+0x928]
    code.extend_from_slice(vfmsub_bytes); // vfmsub213ss xmm1, xmm6|xmm7, xmm0
    code.extend_from_slice(&[
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je null_bound
    ]);
    let je_null = code.len() - 1;
    code.extend_from_slice(&[0xC5, 0xF2, 0x58, 0x40, 0x28]); // vaddss xmm0, xmm1, [rax+0x28]
    code.extend_from_slice(&far_jump(base.wrapping_add(cont)));
    let null_bound = code.len();
    code.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xC1]); // vmovaps xmm0, xmm1
    code.extend_from_slice(&far_jump(base.wrapping_add(cont)));
    code[je_null] = (null_bound - (je_null + 1)) as u8;
    code
}

/// Guards `mov rax, [rax+0x928]; vmovss xmm10|xmm11, [rax+0x28]`.
/// When `[rax + 0x928]` is null, zeroes the destination XMM register and continues to `cont`.
fn foot_deref_stub(
    base: usize,
    vmovss_bytes: &[u8; 5],
    vxorps_bytes: &[u8; 5],
    cont: usize,
) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, // mov rax, [rax+0x928]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je null_bound
    ]);
    let je_null = code.len() - 1;
    code.extend_from_slice(vmovss_bytes); // vmovss xmm10|xmm11, [rax+0x28]
    code.extend_from_slice(&far_jump(base.wrapping_add(cont)));
    let null_bound = code.len();
    code.extend_from_slice(vxorps_bytes); // vxorps xmm10|xmm11, xmm10|xmm11, xmm10|xmm11
    code.extend_from_slice(&far_jump(base.wrapping_add(cont)));
    code[je_null] = (null_bound - (je_null + 1)) as u8;
    code
}

/// Entry guard for `+0x00C_AA2A`: routes to `+0x00C_AA93` if `al != 0 || r14 == 0 || [r14+0x928] == 0`.
fn root_helper_check_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x84, 0xC0, // test al, al
        0x75, 0x00, // jne fallback
    ]);
    let jne_al = code.len() - 1;
    code.extend_from_slice(&[
        0x4D, 0x85, 0xF6, // test r14, r14
        0x74, 0x00, // je fallback
    ]);
    let je_r14 = code.len() - 1;
    code.extend_from_slice(&[
        0x49, 0x83, 0xBE, 0x28, 0x09, 0x00, 0x00, 0x00, // cmp qword ptr [r14+0x928], 0
        0x74, 0x00, // je fallback
    ]);
    let je_bound = code.len() - 1;
    code.extend_from_slice(&far_jump(base.wrapping_add(ROOT_HELPER_CONT)));
    let fb = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(ROOT_HELPER_FALLBACK)));
    code[jne_al] = (fb - (jne_al + 1)) as u8;
    code[je_r14] = (fb - (je_r14 + 1)) as u8;
    code[je_bound] = (fb - (je_bound + 1)) as u8;
    code
}

/// Deref guard for `+0x00C_AA76`: when `[r14 + 0x928]` is null, sets `xmm7 = xmm0 * xmm6`
/// (skipping subtraction of `[bound + 0x28]`) and continues to `+0x00C_AA91`.
fn root_helper_deref_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x49, 0x8B, 0x86, 0x28, 0x09, 0x00, 0x00, // mov rax, [r14+0x928]
        0xC5, 0xF8, 0x59, 0xC6, // vmulps xmm0, xmm0, xmm6
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je null_bound
    ]);
    let je_null = code.len() - 1;
    code.extend_from_slice(&[
        0xC4, 0xE2, 0x79, 0x18, 0x48, 0x28, // vbroadcastss xmm1, dword ptr [rax+0x28]
        0xC5, 0xF8, 0x5C, 0xC9, // vsubps xmm1, xmm0, xmm1
        0xC4, 0xE3, 0x79, 0x0C, 0xF9, 0x04, // vblendps xmm7, xmm0, xmm1, 0x4
    ]);
    code.extend_from_slice(&far_jump(base.wrapping_add(ROOT_HELPER_DEREF_CONT)));
    let null_bound = code.len();
    code.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xF8]); // vmovaps xmm7, xmm0
    code.extend_from_slice(&far_jump(base.wrapping_add(ROOT_HELPER_DEREF_CONT)));
    code[je_null] = (null_bound - (je_null + 1)) as u8;
    code
}

/// Deref guard for `+0x202_6FD2`: checks both `rax` (component `0x32`) and `[rax + 0x928]`
/// (physics bound); skips to `+0x202_6FE9` leaving `xmm7` unchanged if either is null.
fn contact_z_deref_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je skip
    ]);
    let je_comp = code.len() - 1;
    code.extend_from_slice(&[
        0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, // mov rax, [rax+0x928]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je skip
    ]);
    let je_bound = code.len() - 1;
    code.extend_from_slice(&[
        0xC5, 0xC1, 0xC6, 0xC7, 0x01, // vshufpd xmm0, xmm7, xmm7, 0x1
        0xC5, 0xFA, 0x58, 0x40, 0x28, // vaddss xmm0, xmm0, dword ptr [rax+0x28]
    ]);
    code.extend_from_slice(&far_jump(base.wrapping_add(CONTACT_Z_INSERT_AT)));
    let skip = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(CONTACT_Z_SKIP)));
    code[je_comp] = (skip - (je_comp + 1)) as u8;
    code[je_bound] = (skip - (je_bound + 1)) as u8;
    code
}

fn build_patches(base: usize) -> Vec<Change> {
    vec![
        Change::jump(
            ASYNC_PELVIS_CHECK_AT,
            &ASYNC_PELVIS_CHECK,
            state_bound_check_stub(base, 0x46, ASYNC_PELVIS_CONT, ASYNC_PELVIS_FALLBACK),
        ),
        Change::jump(
            ASYNC_PELVIS_DEREF_AT,
            &ASYNC_PELVIS_DEREF,
            pelvis_deref_stub(
                base,
                &[0xC4, 0xE2, 0x49, 0xAB, 0xC8],
                ASYNC_PELVIS_DEREF_CONT,
            ),
        ),
        Change::jump(
            ASYNC_FOOT_CHECK_AT,
            &ASYNC_FOOT_CHECK,
            state_bound_check_stub(base, 0x47, ASYNC_FOOT_CONT, ASYNC_FOOT_FALLBACK),
        ),
        Change::jump(
            ASYNC_FOOT_DEREF_AT,
            &ASYNC_FOOT_DEREF,
            foot_deref_stub(
                base,
                &[0xC5, 0x7A, 0x10, 0x58, 0x28], // vmovss xmm11, [rax+0x28]
                &[0xC4, 0x41, 0x20, 0x57, 0xDB], // vxorps xmm11, xmm11, xmm11
                ASYNC_FOOT_DEREF_CONT,
            ),
        ),
        Change::jump(
            SYNC_PELVIS_CHECK_AT,
            &SYNC_PELVIS_CHECK,
            state_bound_check_stub(base, 0x46, SYNC_PELVIS_CONT, SYNC_PELVIS_FALLBACK),
        ),
        Change::jump(
            SYNC_PELVIS_DEREF_AT,
            &SYNC_PELVIS_DEREF,
            pelvis_deref_stub(
                base,
                &[0xC4, 0xE2, 0x41, 0xAB, 0xC8],
                SYNC_PELVIS_DEREF_CONT,
            ),
        ),
        Change::jump(
            SYNC_FOOT_CHECK_AT,
            &SYNC_FOOT_CHECK,
            state_bound_check_stub(base, 0x47, SYNC_FOOT_CONT, SYNC_FOOT_FALLBACK),
        ),
        Change::jump(
            SYNC_FOOT_DEREF_AT,
            &SYNC_FOOT_DEREF,
            foot_deref_stub(
                base,
                &[0xC5, 0x7A, 0x10, 0x50, 0x28], // vmovss xmm10, [rax+0x28]
                &[0xC4, 0x41, 0x28, 0x57, 0xD2], // vxorps xmm10, xmm10, xmm10
                SYNC_FOOT_DEREF_CONT,
            ),
        ),
        Change::jump(
            ROOT_HELPER_CHECK_AT,
            &ROOT_HELPER_CHECK,
            root_helper_check_stub(base),
        ),
        Change::jump(
            ROOT_HELPER_DEREF_AT,
            &ROOT_HELPER_DEREF,
            root_helper_deref_stub(base),
        ),
        Change::jump(
            CONTACT_Z_DEREF_AT,
            &CONTACT_Z_DEREF,
            contact_z_deref_stub(base),
        ),
    ]
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_LEG_BOUND",
        what: "legs and feet of a character without a physics bound",
        anchors: ANCHORS.to_vec(),
        changes: build_patches(base),
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Access, Mapping};
    use super::*;

    /// Synthetic component `0x32` holding only the nullable bound pointer at `+0x928`.
    #[repr(C)]
    struct FakeComp32 {
        _pad: [u8; 0x928],
        bound: *const FakeBound,
    }

    /// Synthetic physics bound holding the vertical offset float at `+0x28`.
    #[repr(C)]
    struct FakeBound {
        _pad: [u8; 0x28],
        offset_z: f32,
    }

    /// Synthetic Leg IK state holding `comp: *const FakeComp32` at `+0x8`.
    #[repr(C)]
    struct FakeIkState {
        _pad: u64,
        comp: *const FakeComp32,
    }

    fn make_comp(bound: *const FakeBound) -> FakeComp32 {
        FakeComp32 {
            _pad: [0; 0x928],
            bound,
        }
    }

    fn make_bound(offset_z: f32) -> FakeBound {
        FakeBound {
            _pad: [0; 0x28],
            offset_z,
        }
    }

    /// Maps an executable window containing a single retail site at `site_rva`, places `cont_code`
    /// at `cont_rva` (and optional `alt_code` at `alt_rva`), and patches `site_rva` through
    /// `detour::jump_stub` with the real generated stub.
    fn map_and_patch_window(
        window_start: usize,
        window_len: usize,
        site_rva: usize,
        old_bytes: &[u8],
        cont_rva: usize,
        cont_code: &[u8],
        alt: Option<(usize, &[u8])>,
        stub_builder: impl FnOnce(usize) -> Vec<u8>,
    ) -> (Mapping, usize) {
        let mut map = Mapping::anonymous(window_len, Access::ReadWrite).unwrap();
        let buf = map.as_mut_slice().unwrap();
        buf.fill(0xCC);
        let put = |buf: &mut [u8], rva: usize, bytes: &[u8]| {
            let off = rva - window_start;
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        };
        put(buf, site_rva, old_bytes);
        put(buf, cont_rva, cont_code);
        if let Some((alt_rva, alt_code)) = alt {
            put(buf, alt_rva, alt_code);
        }
        map.protect(0..window_len, Access::ReadExecute).unwrap();
        let virtual_base = map.addr().wrapping_sub(window_start);
        let stub = stub_builder(virtual_base);
        // SAFETY: `site_rva` holds `old_bytes` inside `map`, idle, and `stub` returns via `cont_code`/`alt_code`.
        unsafe { crate::detour::jump_stub(virtual_base.wrapping_add(site_rva), old_bytes, &stub) }
            .expect("jump_stub places near stub");
        let entry = virtual_base.wrapping_add(site_rva);
        (map, entry)
    }

    #[test]
    fn entry_check_stubs_route_null_comp_and_null_bound_to_fallback() {
        // Return `1` on continue path (`mov eax, 1; ret`) and `2` on fallback (`mov eax, 2; ret`).
        let ret_cont: [u8; 6] = [0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];
        let ret_fb: [u8; 6] = [0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3];

        let bound = make_bound(0.45);
        let comp_valid = make_comp(&bound);
        let comp_null_bound = make_comp(std::ptr::null());

        let state_null_comp = FakeIkState {
            _pad: 0,
            comp: std::ptr::null(),
        };
        let state_null_bound = FakeIkState {
            _pad: 0,
            comp: &comp_null_bound,
        };
        let state_valid = FakeIkState {
            _pad: 0,
            comp: &comp_valid,
        };

        // Test all 4 `[rsi|rdi + 0x8]` solver entry guards.
        for (name, rva, old, modrm, cont, fb) in [
            (
                "async pelvis",
                ASYNC_PELVIS_CHECK_AT,
                ASYNC_PELVIS_CHECK.as_slice(),
                0x46u8,
                ASYNC_PELVIS_CONT,
                ASYNC_PELVIS_FALLBACK,
            ),
            (
                "async foot",
                ASYNC_FOOT_CHECK_AT,
                ASYNC_FOOT_CHECK.as_slice(),
                0x47u8,
                ASYNC_FOOT_CONT,
                ASYNC_FOOT_FALLBACK,
            ),
            (
                "sync pelvis",
                SYNC_PELVIS_CHECK_AT,
                SYNC_PELVIS_CHECK.as_slice(),
                0x46u8,
                SYNC_PELVIS_CONT,
                SYNC_PELVIS_FALLBACK,
            ),
            (
                "sync foot",
                SYNC_FOOT_CHECK_AT,
                SYNC_FOOT_CHECK.as_slice(),
                0x47u8,
                SYNC_FOOT_CONT,
                SYNC_FOOT_FALLBACK,
            ),
        ] {
            let win_start = rva & !0xFFF;
            let (_map, entry) = map_and_patch_window(
                win_start,
                0x1000,
                rva,
                old,
                cont,
                &ret_cont,
                Some((fb, &ret_fb)),
                |base| state_bound_check_stub(base, modrm, cont, fb),
            );
            let run = |state: &FakeIkState| -> u32 {
                let mut res: u64;
                // SAFETY: `entry` reads `[rsi|rdi + 0x8]`, branches to `ret_cont` or `ret_fb`.
                unsafe {
                    if modrm == 0x46 {
                        std::arch::asm!(
                            "call {entry}",
                            entry = in(reg) entry,
                            in("rsi") state as *const FakeIkState,
                            out("rax") res,
                        );
                    } else {
                        std::arch::asm!(
                            "call {entry}",
                            entry = in(reg) entry,
                            in("rdi") state as *const FakeIkState,
                            out("rax") res,
                        );
                    }
                }
                res as u32
            };
            assert_eq!(
                run(&state_null_comp),
                2,
                "{name}: null comp must take fallback"
            );
            assert_eq!(
                run(&state_null_bound),
                2,
                "{name}: null bound must take fallback"
            );
            assert_eq!(run(&state_valid), 1, "{name}: valid bound must continue");
        }

        // Test root helper entry guard (`al != 0 || r14 == 0 || [r14+0x928] == 0`).
        let win_start = ROOT_HELPER_CHECK_AT & !0xFFF;
        let (_map, entry) = map_and_patch_window(
            win_start,
            0x1000,
            ROOT_HELPER_CHECK_AT,
            &ROOT_HELPER_CHECK,
            ROOT_HELPER_CONT,
            &ret_cont,
            Some((ROOT_HELPER_FALLBACK, &ret_fb)),
            root_helper_check_stub,
        );
        let run_root = |al: u64, r14: *const FakeComp32| -> u32 {
            let mut res: u64;
            // SAFETY: `entry` checks `al`, `r14`, and `[r14 + 0x928]` then returns via `ret_cont`/`ret_fb`.
            unsafe {
                std::arch::asm!(
                    "call {entry}",
                    entry = in(reg) entry,
                    inout("rax") al => res,
                    in("r14") r14,
                );
            }
            res as u32
        };
        assert_eq!(
            run_root(1, &comp_valid),
            2,
            "root helper: al != 0 must take fallback"
        );
        assert_eq!(
            run_root(0, std::ptr::null()),
            2,
            "root helper: null r14 must take fallback"
        );
        assert_eq!(
            run_root(0, &comp_null_bound),
            2,
            "root helper: null bound must take fallback"
        );
        assert_eq!(
            run_root(0, &comp_valid),
            1,
            "root helper: valid r14+bound must continue"
        );
    }

    #[test]
    fn pelvis_deref_stubs_handle_valid_and_concurrently_cleared_bounds() {
        let ret_only: [u8; 1] = [0xC3];
        let bound = make_bound(0.75);
        let comp_valid = make_comp(&bound);
        let comp_null = make_comp(std::ptr::null());

        // Async pelvis: `xmm0 = (xmm1 * xmm6 - xmm0) + bound.offset_z` (or `+ 0.0` when null).
        let (_m1, async_entry) = map_and_patch_window(
            ASYNC_PELVIS_DEREF_AT & !0xFFF,
            0x1000,
            ASYNC_PELVIS_DEREF_AT,
            &ASYNC_PELVIS_DEREF,
            ASYNC_PELVIS_DEREF_CONT,
            &ret_only,
            None,
            |base| {
                pelvis_deref_stub(
                    base,
                    &[0xC4, 0xE2, 0x49, 0xAB, 0xC8],
                    ASYNC_PELVIS_DEREF_CONT,
                )
            },
        );
        let run_async = |comp: &FakeComp32, x1: f32, x6: f32, x0: f32| -> f32 {
            let mut out = x0;
            // SAFETY: `async_entry` executes the patched async pelvis deref and returns via `ret`.
            unsafe {
                std::arch::asm!(
                    "call {entry}",
                    entry = in(reg) async_entry,
                    inout("rax") comp as *const FakeComp32 => _,
                    inout("xmm0") out,
                    inout("xmm1") x1 => _,
                    in("xmm6") x6,
                );
            }
            out
        };
        assert_eq!(run_async(&comp_valid, 2.0, 3.0, 1.5), 5.25); // (2*3 - 1.5) + 0.75
        assert_eq!(run_async(&comp_null, 2.0, 3.0, 1.5), 4.5); // (2*3 - 1.5) + 0.0

        // Sync pelvis: `xmm0 = (xmm1 * xmm7 - xmm0) + bound.offset_z` (or `+ 0.0` when null).
        let (_m2, sync_entry) = map_and_patch_window(
            SYNC_PELVIS_DEREF_AT & !0xFFF,
            0x1000,
            SYNC_PELVIS_DEREF_AT,
            &SYNC_PELVIS_DEREF,
            SYNC_PELVIS_DEREF_CONT,
            &ret_only,
            None,
            |base| {
                pelvis_deref_stub(
                    base,
                    &[0xC4, 0xE2, 0x41, 0xAB, 0xC8],
                    SYNC_PELVIS_DEREF_CONT,
                )
            },
        );
        let run_sync = |comp: &FakeComp32, x1: f32, x7: f32, x0: f32| -> f32 {
            let mut out = x0;
            // SAFETY: `sync_entry` executes the patched sync pelvis deref and returns via `ret`.
            unsafe {
                std::arch::asm!(
                    "call {entry}",
                    entry = in(reg) sync_entry,
                    inout("rax") comp as *const FakeComp32 => _,
                    inout("xmm0") out,
                    inout("xmm1") x1 => _,
                    in("xmm7") x7,
                );
            }
            out
        };
        assert_eq!(run_sync(&comp_valid, 4.0, 2.5, 3.0), 7.75); // (4*2.5 - 3) + 0.75
        assert_eq!(run_sync(&comp_null, 4.0, 2.5, 3.0), 7.0); // (4*2.5 - 3) + 0.0
    }

    #[test]
    fn foot_root_and_contact_deref_stubs_handle_null_bounds_without_faulting() {
        let ret_only: [u8; 1] = [0xC3];
        let bound = make_bound(0.625);
        let comp_valid = make_comp(&bound);
        let comp_null = make_comp(std::ptr::null());

        // Async foot (`xmm11`).
        let (_m1, async_foot) = map_and_patch_window(
            ASYNC_FOOT_DEREF_AT & !0xFFF,
            0x1000,
            ASYNC_FOOT_DEREF_AT,
            &ASYNC_FOOT_DEREF,
            ASYNC_FOOT_DEREF_CONT,
            &ret_only,
            None,
            |base| {
                foot_deref_stub(
                    base,
                    &[0xC5, 0x7A, 0x10, 0x58, 0x28],
                    &[0xC4, 0x41, 0x20, 0x57, 0xDB],
                    ASYNC_FOOT_DEREF_CONT,
                )
            },
        );
        let run_async_foot = |comp: &FakeComp32| -> f32 {
            let mut out: f32 = -99.0;
            // SAFETY: executes patched async foot deref and returns via `ret`.
            unsafe {
                std::arch::asm!(
                    "call {entry}",
                    entry = in(reg) async_foot,
                    inout("rax") comp as *const FakeComp32 => _,
                    inout("xmm11") out,
                );
            }
            out
        };
        assert_eq!(run_async_foot(&comp_valid), 0.625);
        assert_eq!(run_async_foot(&comp_null), 0.0);

        // Sync foot (`xmm10`).
        let (_m2, sync_foot) = map_and_patch_window(
            SYNC_FOOT_DEREF_AT & !0xFFF,
            0x1000,
            SYNC_FOOT_DEREF_AT,
            &SYNC_FOOT_DEREF,
            SYNC_FOOT_DEREF_CONT,
            &ret_only,
            None,
            |base| {
                foot_deref_stub(
                    base,
                    &[0xC5, 0x7A, 0x10, 0x50, 0x28],
                    &[0xC4, 0x41, 0x28, 0x57, 0xD2],
                    SYNC_FOOT_DEREF_CONT,
                )
            },
        );
        let run_sync_foot = |comp: &FakeComp32| -> f32 {
            let mut out: f32 = -99.0;
            // SAFETY: executes patched sync foot deref and returns via `ret`.
            unsafe {
                std::arch::asm!(
                    "call {entry}",
                    entry = in(reg) sync_foot,
                    inout("rax") comp as *const FakeComp32 => _,
                    inout("xmm10") out,
                );
            }
            out
        };
        assert_eq!(run_sync_foot(&comp_valid), 0.625);
        assert_eq!(run_sync_foot(&comp_null), 0.0);

        // Root helper deref (`xmm7 = xmm0 * xmm6`, lane 2 subtracts `bound.offset_z` when non-null).
        let (_m3, root_deref) = map_and_patch_window(
            ROOT_HELPER_DEREF_AT & !0xFFF,
            0x1000,
            ROOT_HELPER_DEREF_AT,
            &ROOT_HELPER_DEREF,
            ROOT_HELPER_DEREF_CONT,
            &ret_only,
            None,
            root_helper_deref_stub,
        );
        let run_root_deref = |comp: &FakeComp32, v: [f32; 4], scale: [f32; 4]| -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: executes patched root helper deref and returns via `ret`.
            unsafe {
                std::arch::asm!(
                    "vmovups xmm0, [{v}]",
                    "vmovups xmm6, [{s}]",
                    "call {entry}",
                    "vmovups [{out}], xmm7",
                    v = in(reg) v.as_ptr(),
                    s = in(reg) scale.as_ptr(),
                    out = in(reg) out.as_mut_ptr(),
                    entry = in(reg) root_deref,
                    in("r14") comp as *const FakeComp32,
                    out("rax") _,
                    out("xmm0") _,
                    out("xmm1") _,
                    out("xmm6") _,
                    out("xmm7") _,
                );
            }
            out
        };
        assert_eq!(
            run_root_deref(&comp_valid, [1.0, 2.0, 3.0, 4.0], [2.0; 4]),
            [2.0, 4.0, 5.375, 8.0] // lane 2: 3*2 - 0.625 = 5.375
        );
        assert_eq!(
            run_root_deref(&comp_null, [1.0, 2.0, 3.0, 4.0], [2.0; 4]),
            [2.0, 4.0, 6.0, 8.0] // lane 2: 3*2 - 0.0 = 6.0
        );

        // Contact Z deref: places verbatim `vinsertps xmm7, xmm7, xmm0, 0x20` at `+0x202_6FE3`
        // followed by `ret` at `+0x202_6FE9`.
        let mut insert_then_ret = Vec::from(CONTACT_Z_INSERT);
        insert_then_ret.push(0xC3);
        let (_m4, contact_deref) = map_and_patch_window(
            CONTACT_Z_DEREF_AT & !0xFFF,
            0x1000,
            CONTACT_Z_DEREF_AT,
            &CONTACT_Z_DEREF,
            CONTACT_Z_INSERT_AT,
            &insert_then_ret,
            None,
            contact_z_deref_stub,
        );
        let run_contact = |comp: *const FakeComp32, v: [f32; 4]| -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: executes patched contact Z deref, then `vinsertps` (or skip) and `ret`.
            unsafe {
                std::arch::asm!(
                    "vmovups xmm7, [{v}]",
                    "call {entry}",
                    "vmovups [{out}], xmm7",
                    v = in(reg) v.as_ptr(),
                    out = in(reg) out.as_mut_ptr(),
                    entry = in(reg) contact_deref,
                    inout("rax") comp => _,
                    out("xmm0") _,
                    out("xmm7") _,
                );
            }
            out
        };
        assert_eq!(
            run_contact(&comp_valid, [1.0, 2.0, 3.0, 4.0]),
            [1.0, 2.0, 3.625, 4.0]
        );
        assert_eq!(
            run_contact(&comp_null, [1.0, 2.0, 3.0, 4.0]),
            [1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            run_contact(std::ptr::null(), [1.0, 2.0, 3.0, 4.0]),
            [1.0, 2.0, 3.0, 4.0]
        );
    }
}
