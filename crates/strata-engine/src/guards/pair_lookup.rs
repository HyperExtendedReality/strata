//! Bounds, generation, null, and sentinel guards for the physics CCD pair-list worker pass
//! (`+0x573_7D0 -> +0x51C_3480 -> +0x2FE_AC0`, retail build `1.0.2.1`).
//!
//! **What goes wrong.** During `phSimulator::Update`, `+0x6CC_540` spawns worker tasks running
//! `+0x573_730 -> +0x573_7D0` and immediately advances the physics sync stage (`[sim + 0x20CF8]`,
//! `+0x8E9_D00`) before waiting for the workers at `+0x503_0D30`. Neither `+0x6CC_540` nor the
//! workers hold `g_phLevelLock` (`+0xAAD_4568`) or `g_pairMgrLock` (`+0xA95_DEE8`), and acquiring
//! either lock across `+0x51C_3480` is unsafe because `+0x2FE_AC0` transitively acquires
//! `g_phLevelLock` both shared (`+0x508_14B0`) and exclusively (`+0x98D_62E`).
//!
//! While the CCD workers walk `g_phLevel`'s active-pair list (`[level + 0x14198]`, pool at
//! `[level + 0x14188]`, stride `0x90`), other threads can delete physics instances (`+0x543_52A0`
//! -> `+0x52F_EB00`, clearing `instTable[idx].inst = 0` and incrementing `gen`) and unlink/free
//! pairs (`+0x51E_4B90`, unlinking from `[level + 0x14198]` and overwriting `word [pair + 0]`
//! with `freeListHead`, which may be `0xFFFF`). Three missing guards in the CCD worker path then
//! fault (typically `SEH 0xC0000005` reading `[rdx + 0x156]` at `+0x51C_3516`):
//! 1. **No sentinel check in `+0x573_7D0`.** The worker snapshots `(cap - freeCount) - 1` and
//!    advances `bp = entries[bp].next` (`+0x4E`) in a counted loop without checking `bp == 0`.
//!    Concurrent pair removal shortens the active list so the worker walks onto sentinel `pair[0]`
//!    (all zeroes) and passes `&pair[0]` to `+0x51C_3480` (which also risks pushing CCD slot `0`
//!    onto the free pool via `+0x51C_3650` because `word [pair[0] + 0x5C] == 0 != 0xFFFF`).
//! 2. **No generation, bounds, or null check in `+0x51C_3480` (`+0x51C_34DC..+0x51C_352D`).**
//!    Before even testing whether `+0x2FE_AC0` returned `0`, `+0x51C_3480` looks up `handle1`
//!    without checking for null and looks up `index0` (`word [pair + 0]`) without checking bounds,
//!    generation, or null, then immediately reads `byte [rdx + 0x156]` (and `byte [r8 + 0x156]`).
//!    The tail lookup at `+0x51C_3608` also indexes `instTable` without checking `idx < count`.
//! 3. **No bounds or null check in `+0x2FE_AC0` (`+0x2FEB48..+0x2FEBA5`).** Both handles are
//!    indexed into `instTable` without checking `idx < [g_phLevel + 0x24]` (which is at most
//!    `0x7FFE`, so a freed pair's `0xFFFF` free-list link is out of bounds), and when bit 2 of
//!    `byte [pair + 0x68]` is set, `+0x2FEBCE` passes `r13` and `r15` to `+0xB02_EC0` without
//!    checking whether either instance resolved to null.
//!
//! **What this does.** Verifies the retail bytes of all four sites and installs near stubs:
//! 1. At `+0x573_81C` (`+0x573_7D0`): exits cleanly to `+0x573_86C` if `bp == 0` before or during
//!    the active-pair list advance loop.
//! 2. At `+0x2FEB48` (`+0x2FE_AC0`): checks `byte [pair + 0x68] & 4` first, then bounds-checks
//!    (`< [g_phLevel + 0x24]`), generation-checks, and null-checks both handles, returning `0`
//!    via `+0x2FF_164` on any miss.
//! 3. At `+0x51C_34DC` (`+0x51C_3480`): skips the unused table lookups when `+0x2FE_AC0` returned
//!    `0` (jumping directly to `+0x51C_3534`), and on a nonzero return bounds-, generation-, and
//!    null-checks both handles before dereferencing `[inst + 0x156]` / `[inst + 0x20]`, exiting
//!    cleanly to `+0x51C_3539` if either instance is gone.
//! 4. At `+0x51C_3608` (`+0x51C_3480` tail): bounds-checks the extracted 16-bit index against
//!    `[g_phLevel + 0x24]` before indexing `instTable`, exiting to `+0x51C_3539` if out of range.
//!
//! GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

/// Global `phLevelNew*` pointer RVA.
const PH_LEVEL_RVA: usize = 0xABB_F348;

// --- 1. Active-pair list walker (`+0x573_7D0`) -------------------------------------------------

/// `mov ecx, eax; sub ecx, r14d; jbe +0x573_839`.
const WALKER_ADVANCE_AT: usize = 0x573_81C;
const WALKER_ADVANCE: [u8; 7] = [0x89, 0xC1, 0x44, 0x29, 0xF1, 0x76, 0x16];

/// Inner advance loop `+0x573_823..+0x573_839`.
const WALKER_LOOP_AT: usize = 0x573_823;
const WALKER_LOOP: [u8; 22] = [
    0x0F, 0xB7, 0xD5, 0x48, 0x8D, 0x14, 0xD2, 0xC1, 0xE2, 0x04, 0xFF, 0xC9, 0x0F, 0xB7, 0x6C, 0x13,
    0x4E, 0x75, 0xED, 0x41, 0x89, 0xC6,
];

/// Pair pointer calculation and `call +0x51C_3480`.
const WALKER_CALL_AT: usize = 0x573_839;
const WALKER_CALL: [u8; 21] = [
    0x0F, 0xB7, 0xC5, 0x48, 0x89, 0xF2, 0x48, 0x8D, 0x0C, 0xC0, 0xC1, 0xE1, 0x04, 0x48, 0x01, 0xD9,
    0xE8, 0x32, 0xFC, 0xC4, 0x04,
];

/// Clean epilogue of `+0x573_7D0`: `add rsp, 0x20; pop rbx..r14; ret`.
const WALKER_EPILOGUE_AT: usize = 0x573_86C;
const WALKER_EPILOGUE: [u8; 11] = [
    0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3,
];

// --- 2. CCD test (`+0x2FE_AC0`) ----------------------------------------------------------------

/// Entry setup before `instTable` lookup (`mov r10, rdx .. mov rbx, r9`).
const CCD_HEAD_AT: usize = 0x2FE_B2D;
const CCD_HEAD: [u8; 27] = [
    0x49, 0x89, 0xD2, 0x8B, 0x41, 0x04, 0x48, 0x8B, 0x15, 0x0E, 0x08, 0x8C, 0x0A, 0x4C, 0x89, 0x84,
    0x24, 0xA8, 0x00, 0x00, 0x00, 0x49, 0x89, 0xCE, 0x4C, 0x89, 0xCB,
];

/// `movzx ecx, ax; mov r8d, eax` (displaced by stub 2).
const CCD_LOOKUP_1_AT: usize = 0x2FE_B48;
const CCD_LOOKUP_1: [u8; 6] = [0x0F, 0xB7, 0xC8, 0x41, 0x89, 0xC0];

/// `test byte ptr [r14 + 0x68], 0x4; je +0x2FF_167`.
const CCD_FLAG_TEST_AT: usize = 0x2FE_BA5;
const CCD_FLAG_TEST: [u8; 11] = [
    0x41, 0xF6, 0x46, 0x68, 0x04, 0x0F, 0x84, 0xB7, 0x05, 0x00, 0x00,
];

/// Continuation after both instances and CCD flag are validated.
const CCD_CONT_AT: usize = 0x2FE_BB0;
const CCD_CONT: [u8; 11] = [
    0x41, 0x0F, 0xB7, 0x76, 0x5C, 0x81, 0xFE, 0xFF, 0xFF, 0x00, 0x00,
];

/// Zero-return epilogue: `xor r12d, r12d; vmovaps xmm6, [rsp + 0x410]`.
const CCD_EXIT_ZERO_AT: usize = 0x2FF_164;
const CCD_EXIT_ZERO: [u8; 12] = [
    0x45, 0x31, 0xE4, 0xC5, 0xF8, 0x28, 0xB4, 0x24, 0x10, 0x04, 0x00, 0x00,
];

// --- 3. CCD pair processor (`+0x51C_3480`) -----------------------------------------------------

/// `call +0x2FE_AC0`.
const PROCESS_CALL_CCD_AT: usize = 0x51C_34D7;
const PROCESS_CALL_CCD: [u8; 5] = [0xE8, 0xE4, 0xB5, 0x13, 0xFB];

/// `mov edx, [rsi + 0x4]; mov rcx, rsi` (displaced by stub 3).
const PROCESS_LOOKUP_AT: usize = 0x51C_34DC;
const PROCESS_LOOKUP: [u8; 6] = [0x8B, 0x56, 0x04, 0x48, 0x89, 0xF1];

/// `mov rsi, qword ptr [rip + 0x59FBE5F]` (`PH_LEVEL_RVA`).
const PROCESS_LEVEL_LOAD_AT: usize = 0x51C_34E2;
const PROCESS_LEVEL_LOAD: [u8; 7] = [0x48, 0x8B, 0x35, 0x5F, 0xBE, 0x9F, 0x05];

/// Unguarded `handle0` lookup and `cmp byte ptr [rdx + 0x156], 0x3` through `mov r8b, 0x1`.
const PROCESS_FAULT_SITE_AT: usize = 0x51C_350A;
const PROCESS_FAULT_SITE: [u8; 38] = [
    0x44, 0x0F, 0xB7, 0x09, 0x41, 0xC1, 0xE1, 0x04, 0x4A, 0x8B, 0x14, 0x0A, 0x80, 0xBA, 0x56, 0x01,
    0x00, 0x00, 0x03, 0x74, 0x26, 0x41, 0x80, 0xB8, 0x56, 0x01, 0x00, 0x00, 0x03, 0x75, 0x21, 0x48,
    0x8B, 0x52, 0x20, 0x41, 0xB0, 0x01,
];

/// `call +0x51C_3650` (clear CCD slot) followed by the clean epilogue at `+0x51C_3539`.
const PROCESS_CLEAR_CALL_AT: usize = 0x51C_3534;
const PROCESS_CLEAR_CALL: [u8; 17] = [
    0xE8, 0x17, 0x01, 0x00, 0x00, 0x90, 0x48, 0x81, 0xC4, 0xB0, 0x00, 0x00, 0x00, 0x5B, 0x5F, 0x5E,
    0xC3,
];
const PROCESS_EPILOGUE_AT: usize = 0x51C_3539;

/// Continuation after fixed-vs-dynamic collider selection (`eax != 0`).
const PROCESS_HIT_CONT_AT: usize = 0x51C_3556;
const PROCESS_HIT_CONT: [u8; 13] = [
    0x48, 0x85, 0xD2, 0x41, 0x0F, 0x95, 0xC1, 0x45, 0x20, 0xC8, 0x83, 0xF8, 0x01,
];

// --- 4. Tail instance lookup in `+0x51C_3480` (`+0x51C_3608`) ----------------------------------

/// `movzx eax, cx; mov edx, ecx` (displaced by stub 4).
const PROCESS_TAIL_IDX_AT: usize = 0x51C_3608;
const PROCESS_TAIL_IDX: [u8; 5] = [0x0F, 0xB7, 0xC1, 0x89, 0xCA];

/// `mov rcx, [rsi + 0x28]; shr edx, 0x10; shl eax, 0x4; cmp word ptr [rcx + rax + 0x8], dx`.
const PROCESS_TAIL_TABLE_AT: usize = 0x51C_360D;
const PROCESS_TAIL_TABLE: [u8; 15] = [
    0x48, 0x8B, 0x4E, 0x28, 0xC1, 0xEA, 0x10, 0xC1, 0xE0, 0x04, 0x66, 0x39, 0x54, 0x01, 0x08,
];

const ANCHORS: [(usize, &[u8]); 17] = [
    (WALKER_ADVANCE_AT, &WALKER_ADVANCE),
    (WALKER_LOOP_AT, &WALKER_LOOP),
    (WALKER_CALL_AT, &WALKER_CALL),
    (WALKER_EPILOGUE_AT, &WALKER_EPILOGUE),
    (CCD_HEAD_AT, &CCD_HEAD),
    (CCD_LOOKUP_1_AT, &CCD_LOOKUP_1),
    (CCD_FLAG_TEST_AT, &CCD_FLAG_TEST),
    (CCD_CONT_AT, &CCD_CONT),
    (CCD_EXIT_ZERO_AT, &CCD_EXIT_ZERO),
    (PROCESS_CALL_CCD_AT, &PROCESS_CALL_CCD),
    (PROCESS_LOOKUP_AT, &PROCESS_LOOKUP),
    (PROCESS_LEVEL_LOAD_AT, &PROCESS_LEVEL_LOAD),
    (PROCESS_FAULT_SITE_AT, &PROCESS_FAULT_SITE),
    (PROCESS_CLEAR_CALL_AT, &PROCESS_CLEAR_CALL),
    (PROCESS_HIT_CONT_AT, &PROCESS_HIT_CONT),
    (PROCESS_TAIL_IDX_AT, &PROCESS_TAIL_IDX),
    (PROCESS_TAIL_TABLE_AT, &PROCESS_TAIL_TABLE),
];

fn patch_rel8(code: &mut [u8], pos: usize, target: usize) {
    let rel = isize::try_from(target)
        .expect("target fits isize")
        .checked_sub(isize::try_from(pos + 1).expect("pos fits isize"))
        .expect("rel8 diff fits isize");
    code[pos] = i8::try_from(rel).expect("rel8 in range") as u8;
}

fn patch_rel32(code: &mut [u8], pos: usize, target: usize) {
    let rel = isize::try_from(target)
        .expect("target fits isize")
        .checked_sub(isize::try_from(pos + 4).expect("pos fits isize"))
        .expect("rel32 diff fits isize");
    let bytes = i32::try_from(rel).expect("rel32 in range").to_le_bytes();
    code[pos..pos + 4].copy_from_slice(&bytes);
}

/// Guards `+0x573_7D0`'s active-pair linked-list advance loop against reaching sentinel `pair[0]`.
fn walker_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(80);
    // test bp, bp; je epilogue
    code.extend_from_slice(&[0x66, 0x85, 0xED, 0x74, 0x00]);
    let je_ep1 = code.len() - 1;
    // mov ecx, eax; sub ecx, r14d; jbe done
    code.extend_from_slice(&[0x89, 0xC1, 0x44, 0x29, 0xF1, 0x76, 0x00]);
    let jbe_done = code.len() - 1;
    let loop_top = code.len();
    // movzx edx, bp; lea rdx, [rdx + rdx*8]; shl edx, 4; movzx ebp, word ptr [rbx + rdx + 0x4E]
    code.extend_from_slice(&[
        0x0F, 0xB7, 0xD5, 0x48, 0x8D, 0x14, 0xD2, 0xC1, 0xE2, 0x04, 0x0F, 0xB7, 0x6C, 0x13, 0x4E,
    ]);
    // test bp, bp; je epilogue
    code.extend_from_slice(&[0x66, 0x85, 0xED, 0x74, 0x00]);
    let je_ep2 = code.len() - 1;
    // dec ecx; jne loop_top; mov r14d, eax
    code.extend_from_slice(&[0xFF, 0xC9, 0x75, 0x00]);
    let jne_loop = code.len() - 1;
    code.extend_from_slice(&[0x41, 0x89, 0xC6]);
    let done = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(WALKER_CALL_AT)));
    let epilogue = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(WALKER_EPILOGUE_AT)));
    patch_rel8(&mut code, je_ep1, epilogue);
    patch_rel8(&mut code, jbe_done, done);
    patch_rel8(&mut code, je_ep2, epilogue);
    patch_rel8(&mut code, jne_loop, loop_top);
    code
}

/// Checks the CCD flag first, then bounds-, generation-, and null-checks both `instTable` lookups
/// in `+0x2FE_AC0`, returning `0` via `+0x2FF_164` if either object is missing.
fn ccd_lookup_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(200);
    let mut to_zero = Vec::new();
    let emit_jcc_zero = |code: &mut Vec<u8>, to_zero: &mut Vec<usize>, op: [u8; 2]| {
        code.extend_from_slice(&op);
        to_zero.push(code.len());
        code.extend_from_slice(&[0; 4]);
    };

    // test byte ptr [r14 + 0x68], 4; je exit_zero
    code.extend_from_slice(&[0x41, 0xF6, 0x46, 0x68, 0x04]);
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x84]);
    // test rdx, rdx; je exit_zero
    code.extend_from_slice(&[0x48, 0x85, 0xD2]);
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x84]);
    // mov r9d, [rdx + 0x24]; mov r11, [rdx + 0x28]; test r11, r11; je exit_zero
    code.extend_from_slice(&[
        0x44, 0x8B, 0x4A, 0x24, 0x4C, 0x8B, 0x5A, 0x28, 0x4D, 0x85, 0xDB,
    ]);
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x84]);

    // handle1 (eax) -> r15
    code.extend_from_slice(&[0x0F, 0xB7, 0xC8, 0x44, 0x39, 0xC9]); // movzx ecx, ax; cmp ecx, r9d
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x83]); // jae exit_zero
    code.extend_from_slice(&[
        0x41, 0x89, 0xC0, // mov r8d, eax
        0x41, 0xC1, 0xE8, 0x10, // shr r8d, 0x10
        0xC1, 0xE1, 0x04, // shl ecx, 4
        0x66, 0x45, 0x39, 0x44, 0x0B, 0x08, // cmp word ptr [r11 + rcx + 8], r8w
    ]);
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x85]); // jne exit_zero
    code.extend_from_slice(&[0x4D, 0x8B, 0x3C, 0x0B, 0x4D, 0x85, 0xFF]); // mov r15, [r11+rcx]; test r15, r15
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x84]); // je exit_zero

    // handle0 ([r14]) -> r13
    code.extend_from_slice(&[
        0x41, 0x8B, 0x16, // mov edx, dword ptr [r14]
        0x0F, 0xB7, 0xCA, // movzx ecx, dx
        0x44, 0x39, 0xC9, // cmp ecx, r9d
    ]);
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x83]); // jae exit_zero
    code.extend_from_slice(&[
        0xC1, 0xEA, 0x10, // shr edx, 0x10
        0xC1, 0xE1, 0x04, // shl ecx, 4
        0x66, 0x41, 0x39, 0x54, 0x0B, 0x08, // cmp word ptr [r11 + rcx + 8], dx
    ]);
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x85]); // jne exit_zero
    code.extend_from_slice(&[0x4D, 0x8B, 0x2C, 0x0B, 0x4D, 0x85, 0xED]); // mov r13, [r11+rcx]; test r13, r13
    emit_jcc_zero(&mut code, &mut to_zero, [0x0F, 0x84]); // je exit_zero

    // Complete register and stack state expected at CCD_CONT_AT.
    code.extend_from_slice(&[
        0x45, 0x31, 0xE4, // xor r12d, r12d
        0x4C, 0x89, 0x94, 0x24, 0xF0, 0x00, 0x00, 0x00, // mov [rsp + 0xF0], r10
        0x4C, 0x89, 0xAC, 0x24, 0x88, 0x00, 0x00, 0x00, // mov [rsp + 0x88], r13
        0x4C, 0x89, 0xBC, 0x24, 0x90, 0x00, 0x00, 0x00, // mov [rsp + 0x90], r15
    ]);
    code.extend_from_slice(&far_jump(base.wrapping_add(CCD_CONT_AT)));
    let exit_zero = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(CCD_EXIT_ZERO_AT)));
    for pos in to_zero {
        patch_rel32(&mut code, pos, exit_zero);
    }
    code
}

/// Skips unused `instTable` lookups in `+0x51C_3480` when `+0x2FE_AC0` returned `0`, and guards
/// both handle lookups with bounds, generation, and null checks on the hit path.
fn process_lookup_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(256);
    let mut to_epilogue = Vec::new();
    let emit_jcc_ep = |code: &mut Vec<u8>, to_epilogue: &mut Vec<usize>, op: [u8; 2]| {
        code.extend_from_slice(&op);
        to_epilogue.push(code.len());
        code.extend_from_slice(&[0; 4]);
    };

    // mov rcx, rsi; test eax, eax; je call_clear
    code.extend_from_slice(&[0x48, 0x89, 0xF1, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let je_clear = code.len() - 4;

    // movabs rsi, base + PH_LEVEL_RVA; mov rsi, [rsi]; test rsi, rsi; je epilogue
    code.extend_from_slice(&[0x48, 0xBE]);
    code.extend_from_slice(&(base.wrapping_add(PH_LEVEL_RVA) as u64).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x8B, 0x36, 0x48, 0x85, 0xF6]);
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x84]);
    // mov r10d, [rsi + 0x24]; mov r11, [rsi + 0x28]; test r11, r11; je epilogue
    code.extend_from_slice(&[
        0x44, 0x8B, 0x56, 0x24, 0x4C, 0x8B, 0x5E, 0x28, 0x4D, 0x85, 0xDB,
    ]);
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x84]);

    // handle1 ([rcx + 4]) -> r8
    code.extend_from_slice(&[
        0x8B, 0x51, 0x04, // mov edx, dword ptr [rcx + 4]
        0x44, 0x0F, 0xB7, 0xC2, // movzx r8d, dx
        0x45, 0x39, 0xD0, // cmp r8d, r10d
    ]);
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x83]); // jae epilogue
    code.extend_from_slice(&[
        0x41, 0x89, 0xD1, // mov r9d, edx
        0x41, 0xC1, 0xE9, 0x10, // shr r9d, 0x10
        0x41, 0xC1, 0xE0, 0x04, // shl r8d, 4
        0x66, 0x47, 0x39, 0x4C, 0x03, 0x08, // cmp word ptr [r11 + r8 + 8], r9w
    ]);
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x85]); // jne epilogue
    code.extend_from_slice(&[0x4F, 0x8B, 0x04, 0x03, 0x4D, 0x85, 0xC0]); // mov r8, [r11+r8]; test r8, r8
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x84]); // je epilogue

    // handle0 ([rcx]) -> rdx
    code.extend_from_slice(&[
        0x44, 0x8B, 0x09, // mov r9d, dword ptr [rcx]
        0x41, 0x0F, 0xB7, 0xD1, // movzx edx, r9w
        0x44, 0x39, 0xD2, // cmp edx, r10d
    ]);
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x83]); // jae epilogue
    code.extend_from_slice(&[
        0x41, 0xC1, 0xE9, 0x10, // shr r9d, 0x10
        0xC1, 0xE2, 0x04, // shl edx, 4
        0x66, 0x45, 0x39, 0x4C, 0x13, 0x08, // cmp word ptr [r11 + rdx + 8], r9w
    ]);
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x85]); // jne epilogue
    code.extend_from_slice(&[0x49, 0x8B, 0x14, 0x13, 0x48, 0x85, 0xD2]); // mov rdx, [r11+rdx]; test rdx, rdx
    emit_jcc_ep(&mut code, &mut to_epilogue, [0x0F, 0x84]); // je epilogue

    // Fixed-vs-dynamic collider selection (identical to retail +0x51C_3516..+0x51C_3550).
    code.extend_from_slice(&[0x80, 0xBA, 0x56, 0x01, 0x00, 0x00, 0x03, 0x74, 0x00]);
    let je_inst0 = code.len() - 1;
    code.extend_from_slice(&[0x41, 0x80, 0xB8, 0x56, 0x01, 0x00, 0x00, 0x03, 0x75, 0x00]);
    let jne_none = code.len() - 1;
    code.extend_from_slice(&[0x48, 0x8B, 0x52, 0x20, 0x41, 0xB0, 0x01, 0xEB, 0x00]);
    let jmp_hit1 = code.len() - 1;

    let inst0_fixed = code.len();
    code.extend_from_slice(&[0x49, 0x8B, 0x50, 0x20, 0x41, 0xB0, 0x01, 0xEB, 0x00]);
    let jmp_hit2 = code.len() - 1;

    let no_fixed = code.len();
    code.extend_from_slice(&[0x45, 0x31, 0xC0, 0x31, 0xD2]); // xor r8d, r8d; xor edx, edx

    let hit_cont = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(PROCESS_HIT_CONT_AT)));
    let call_clear = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(PROCESS_CLEAR_CALL_AT)));
    let epilogue = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(PROCESS_EPILOGUE_AT)));

    patch_rel32(&mut code, je_clear, call_clear);
    for pos in to_epilogue {
        patch_rel32(&mut code, pos, epilogue);
    }
    patch_rel8(&mut code, je_inst0, inst0_fixed);
    patch_rel8(&mut code, jne_none, no_fixed);
    patch_rel8(&mut code, jmp_hit1, hit_cont);
    patch_rel8(&mut code, jmp_hit2, hit_cont);
    code
}

/// Bounds-checks the tail `instTable` index at `+0x51C_3608` against `[g_phLevel + 0x24]`.
fn process_tail_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(48);
    // movzx eax, cx; mov edx, ecx; cmp eax, dword ptr [rsi + 0x24]; jae epilogue
    code.extend_from_slice(&[0x0F, 0xB7, 0xC1, 0x89, 0xCA, 0x3B, 0x46, 0x24, 0x73, 0x00]);
    let jae_ep = code.len() - 1;
    code.extend_from_slice(&far_jump(base.wrapping_add(PROCESS_TAIL_TABLE_AT)));
    let epilogue = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(PROCESS_EPILOGUE_AT)));
    patch_rel8(&mut code, jae_ep, epilogue);
    code
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_PAIR_LOOKUP",
        what: "physics pairs whose object is gone",
        anchors: ANCHORS.to_vec(),
        changes: vec![
            Change::jump(WALKER_ADVANCE_AT, &WALKER_ADVANCE, walker_guard_stub(base)),
            Change::jump(CCD_LOOKUP_1_AT, &CCD_LOOKUP_1, ccd_lookup_guard_stub(base)),
            Change::jump(
                PROCESS_LOOKUP_AT,
                &PROCESS_LOOKUP,
                process_lookup_guard_stub(base),
            ),
            Change::jump(
                PROCESS_TAIL_IDX_AT,
                &PROCESS_TAIL_IDX,
                process_tail_guard_stub(base),
            ),
        ],
    }
}
