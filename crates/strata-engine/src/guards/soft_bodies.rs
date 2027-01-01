//! Dirty-table rebuild and invalidation fixes for `CAnimDirectorComponentSecMo` collider overlap
//! (`+0x4F0_14E0`, retail build `1.0.2.1`).
//!
//! **What goes wrong.** Each `crmtNodeSecMo` owns a `0x210`-byte simulation object (`obj = [node +
//! 0x40]`) holding four `atArray`s (`+0x88` stride `0x140`, `+0x98` cloths stride `0x1D0`, `+0xA8`
//! chains stride `0xD0`, `+0xC8` colliders stride `0x70`), an optional child simulation object
//! (`[obj + 0xE8]`, parent back-pointer `[child + 0xF0]`) linking Phase 4's node to Phase 3's
//! colliders, and two Swiss tables (`+0x68` and `+0x78`) storing raw element pointers into those
//! arrays. Bit 6 (`0x40`) of `byte [obj + 0x204]` marks both Swiss tables dirty so the next
//! simulation pass (`+0x42A_5CF0` / `+0x508_8850`) rebuilds them via `+0x509_0B80`.
//!
//! Three bugs leave `[obj + 0x80]` (Table 1, read by collider overlap `+0x4F0_14E0 -> +0x88AA0`)
//! with dangling pointers into freed or shifted buffers (typically faulting at `+0x88B2C` when
//! dereferencing `[r15 + 0x60]` on a recycled collider slot):
//! 1. **Missing dirty check in `+0x4F0_14E0`.** Phase 4 post-update (`+0x48B_4960 -> +0x50B_C930
//!    -> +0x2B9_8891 -> +0x518_B610 -> +0x2C0_BA0 -> +0x5AEF0 -> +0x2B9_C3D0 -> +0x4F0_14E0`)
//!    runs whenever `byte [SecMo + 0x1F0] & 0x2 != 0`, even when simulation did not run (for
//!    example `byte [SecMo + 0x1F0] & 0x8 == 0`, an unvisited node in the active motion tree, or
//!    an early exit in `+0x48B_0590` / `+0x42A_5940`). `+0x4F0_14E0` reads `[obj + 0x78/0x80]`
//!    without checking `byte [obj + 0x204] & 0x40`.
//! 2. **Pre-reserve reallocations in `+0x2B9_9620` omit the dirty bit.** Before adding pending
//!    items, `+0x2B9_9620` pre-reserves `+0x88`, `+0x98` (`+0x1D3_DAC0`), `+0xA8`, and `+0xC8`
//!    (`+0x1FC_9800`), freeing the old backing buffer without setting `0x204 |= 0x40` (or
//!    `parent->0x204 |= 0x40` for `+0xC8`). If no pending item is subsequently added to that node,
//!    the tables stay marked clean while pointing at freed memory.
//! 3. **Add helpers skip setting `0x204 |= 0x40` when `[obj + 0xCC] == 0`.** All four `add_*`
//!    helpers (`+0x604_6D0`, `+0x869_5A0`, `+0x42A_8040`, `+0x42A_8230`) guard `or byte ptr
//!    [rsi + 0x204], 0x40` with `cmp dword ptr [obj + 0xCC], 0; je +7`, overlooking colliders
//!    borrowed from `[obj + 0xE8]`. Reallocating `+0xA8` / `+0x98` / `+0x88` under a linked child
//!    frees old table pointers while leaving `0x204 & 0x40 == 0`.
//!
//! **What this does.** Verifies the retail bytes of all sites and installs:
//! 1. A near stub at `+0x4F0_1507` in `+0x4F0_14E0` that checks `byte [rcx + 0x204] & 0x40` and,
//!    when dirty, rebuilds both Swiss tables via `+0x509_0B80` (with the exact same arguments as
//!    `+0x42A_680E..+0x42A_68B4`) and clears bit `0x40` before loading `[rcx + 0x78/0x80]`.
//! 2. Near stubs at the single epilogues of `+0x1FC_9800` (`+0xC8` realloc: marks both `obj` and
//!    `obj->parent` dirty) and `+0x1D3_DAC0` (`+0x98` realloc: marks `obj` dirty), plus 8-byte
//!    in-place replacements of the redundant `r15` reloads after the four inline pre-reserve
//!    reallocs in `+0x2B9_9620` with `or byte ptr [r15 + 0x204], 0x40`.
//! 3. 2-byte `nop; nop` patches over the `je +7` skips in the four `add_*` helpers so array growth
//!    always marks `obj` dirty even when colliders come only from `[obj + 0xE8]`.
//!
//! GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

// --- 1. Collider overlap dirty check (+0x4F0_14E0) ---------------------------------------------

/// Prologue of `+0x4F0_14E0` through `cmp dword ptr [rcx + 0xAC], 0; jne +0x4F0_1507`.
const OVERLAP_ENTRY_AT: usize = 0x4F0_14E0;
const OVERLAP_ENTRY: [u8; 26] = [
    0x55, 0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x18, 0x48, 0x8D, 0x6C, 0x24,
    0x10, 0x83, 0xB9, 0xAC, 0x00, 0x00, 0x00, 0x00, 0x75, 0x0D,
];

/// `mov ebx, [rcx+0x78]; mov r14, [rcx+0x80]; mov rsi, r8; mov rdi, rdx`.
const OVERLAP_LOAD_AT: usize = 0x4F0_1507;
const OVERLAP_LOAD: [u8; 16] = [
    0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x48, 0x89, 0xD7,
];

/// `sub rsp, 0x20; mov ecx, ebx; mov rdx, r14; call +0x4F0_15D0`.
const OVERLAP_CONT_AT: usize = 0x4F0_1517;
const OVERLAP_CONT: [u8; 14] = [
    0x48, 0x83, 0xEC, 0x20, 0x89, 0xD9, 0x4C, 0x89, 0xF2, 0xE8, 0xAB, 0x00, 0x00, 0x00,
];

/// Prologue of `+0x509_0B80` (`rebuild_swiss_tables`).
const REBUILD_PROLOGUE_AT: usize = 0x509_0B80;
const REBUILD_PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78,
];

// --- 2. Out-of-line pre-reserve / growth reallocations (+0x1FC_9800, +0x1D3_DAC0) --------------

/// `mov [rdi+0x8], rbx; mov [rdi], esi` at the single exit of `+0x1FC_9800` (`rdi = obj + 0xC8`).
const REALLOC_COLLIDERS_WRITE_AT: usize = 0x1FC_9847;
const REALLOC_COLLIDERS_WRITE: [u8; 6] = [0x48, 0x89, 0x5F, 0x08, 0x89, 0x37];

/// `add rsp, 0x58; pop rbx..r15; ret`.
const REALLOC_COLLIDERS_EPILOGUE_AT: usize = 0x1FC_984D;
const REALLOC_COLLIDERS_EPILOGUE: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x58, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F,
    0xC3,
];

/// `mov [rdi+0x8], rax; mov [rdi], esi` at the single exit of `+0x1D3_DAC0` (`rdi = obj + 0x98`).
const REALLOC_CLOTHS_WRITE_AT: usize = 0x1D3_DB0B;
const REALLOC_CLOTHS_WRITE: [u8; 6] = [0x48, 0x89, 0x47, 0x08, 0x89, 0x37];

/// `add rsp, 0x48; pop rbx..r15; ret`.
const REALLOC_CLOTHS_EPILOGUE_AT: usize = 0x1D3_DB11;
const REALLOC_CLOTHS_EPILOGUE: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x48, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F,
    0xC3,
];

// --- 3. Inline pre-reserve reallocations in `+0x2B9_9620` --------------------------------------

/// `mov [r15+0xB0], rax; mov [r15+0xA8], esi; mov rax, [rdi+0x8]; mov r15, [rax+0x40]`.
const PRESERVE_CHAINS_CTX_AT: usize = 0x2B9_9E8B;
const PRESERVE_CHAINS_CTX: [u8; 22] = [
    0x49, 0x89, 0x87, 0xB0, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0xA8, 0x00, 0x00, 0x00, 0x48, 0x8B,
    0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40,
];

/// `mov [r15+0x90], rax; mov [r15+0x88], esi; mov rax, [rdi+0x8]; mov r15, [rax+0x40]`.
const PRESERVE_SIM0_A_CTX_AT: usize = 0x2B9_9F24;
const PRESERVE_SIM0_B_CTX_AT: usize = 0x2B9_9FA7;
const PRESERVE_SIM0_C_CTX_AT: usize = 0x2B9_A027;
const PRESERVE_SIM0_CTX: [u8; 22] = [
    0x49, 0x89, 0x87, 0x90, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0x88, 0x00, 0x00, 0x00, 0x48, 0x8B,
    0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40,
];

/// Redundant 8-byte reload `mov rax, [rdi+0x8]; mov r15, [rax+0x40]` immediately after writing
/// the reallocated array pointer and capacity into `r15` (`rax` is dead on all four sites).
const REDUNDANT_R15_RELOAD: [u8; 8] = [0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40];

/// Exact 8-byte replacement: `or byte ptr [r15 + 0x204], 0x40`.
const OR_R15_DIRTY: [u8; 8] = [0x41, 0x80, 0x8F, 0x04, 0x02, 0x00, 0x00, 0x40];

const PRESERVE_PATCH_RVAS: [usize; 4] = [0x2B9_9E99, 0x2B9_9F32, 0x2B9_9FB5, 0x2B9_A035];

// --- 4. `add_*` dirty-bit skips (`cmp dword ptr [obj + 0xCC], 0; je +7`) -----------------------

/// `+0x604_6D8`: `cmp dword ptr [rcx+0xCC], 0; mov rsi, rcx; je +7; or byte ptr [rsi+0x204], 0x40`.
const ADD_CHAINS_DIRTY_CTX_AT: usize = 0x060_46D8;
const ADD_CHAINS_DIRTY_CTX: [u8; 19] = [
    0x83, 0xB9, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0xCE, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02,
    0x00, 0x00, 0x40,
];

/// `cmp dword ptr [rsi+0xCC], 0; je +7; or byte ptr [rsi+0x204], 0x40`.
const ADD_SIM0_DIRTY_CTX_AT: usize = 0x086_95BC;
const ADD_CLOTHS_DIRTY_CTX_AT: usize = 0x42A_805A;
const ADD_AUX_DIRTY_CTX_AT: usize = 0x42A_8240;
const ADD_RSI_DIRTY_CTX: [u8; 16] = [
    0x83, 0xBE, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0x00, 0x00, 0x40,
];

const JE_SKIP_7: [u8; 2] = [0x74, 0x07];
const NOP_2: [u8; 2] = [0x90, 0x90];

const ADD_SKIP_RVAS: [usize; 4] = [0x060_46E2, 0x086_95C3, 0x42A_8061, 0x42A_8247];

const ANCHORS: [(usize, &[u8]); 16] = [
    (OVERLAP_ENTRY_AT, &OVERLAP_ENTRY),
    (OVERLAP_LOAD_AT, &OVERLAP_LOAD),
    (OVERLAP_CONT_AT, &OVERLAP_CONT),
    (REBUILD_PROLOGUE_AT, &REBUILD_PROLOGUE),
    (REALLOC_COLLIDERS_WRITE_AT, &REALLOC_COLLIDERS_WRITE),
    (REALLOC_COLLIDERS_EPILOGUE_AT, &REALLOC_COLLIDERS_EPILOGUE),
    (REALLOC_CLOTHS_WRITE_AT, &REALLOC_CLOTHS_WRITE),
    (REALLOC_CLOTHS_EPILOGUE_AT, &REALLOC_CLOTHS_EPILOGUE),
    (PRESERVE_CHAINS_CTX_AT, &PRESERVE_CHAINS_CTX),
    (PRESERVE_SIM0_A_CTX_AT, &PRESERVE_SIM0_CTX),
    (PRESERVE_SIM0_B_CTX_AT, &PRESERVE_SIM0_CTX),
    (PRESERVE_SIM0_C_CTX_AT, &PRESERVE_SIM0_CTX),
    (ADD_CHAINS_DIRTY_CTX_AT, &ADD_CHAINS_DIRTY_CTX),
    (ADD_SIM0_DIRTY_CTX_AT, &ADD_RSI_DIRTY_CTX),
    (ADD_CLOTHS_DIRTY_CTX_AT, &ADD_RSI_DIRTY_CTX),
    (ADD_AUX_DIRTY_CTX_AT, &ADD_RSI_DIRTY_CTX),
];

/// Checks `byte [rcx + 0x204] & 0x40` before `+0x4F0_14E0` reads `[rcx + 0x78/0x80]`.
///
/// On the clean fast path, executes the displaced moves and jumps straight to `+0x4F0_1517`.
/// When dirty, calls `+0x509_0B80(&obj->tables_0x68, &obj->arr_0x88, &obj->arr_0x98,
/// &obj->arr_0xA8, &obj->arr_0xC8, obj->child ? &obj->child->arr_0xC8 : NULL)`, clears bit `0x40`,
/// and reloads `[rcx + 0x78/0x80]`. `rsp` is 16-byte aligned at `+0x4F0_1507` (6 pushes + `sub
/// rsp, 0x18`), and `rsi`/`rdi`/`rbx` are already saved in the prologue.
fn overlap_rebuild_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(144);
    code.extend_from_slice(&[
        0x4C, 0x89, 0xC6, // mov rsi, r8
        0x48, 0x89, 0xD7, // mov rdi, rdx
        0xF6, 0x81, 0x04, 0x02, 0x00, 0x00, 0x40, // test byte ptr [rcx + 0x204], 0x40
        0x75, 0x00, // jne rebuild
    ]);
    let jne_rebuild = code.len() - 1;
    let after_rebuild = code.len();
    code.extend_from_slice(&[
        0x8B, 0x59, 0x78, // mov ebx, dword ptr [rcx + 0x78]
        0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, // mov r14, qword ptr [rcx + 0x80]
    ]);
    code.extend_from_slice(&far_jump(base.wrapping_add(OVERLAP_CONT_AT)));

    let rebuild = code.len();
    code[jne_rebuild] = (rebuild - (jne_rebuild + 1)) as u8;
    code.extend_from_slice(&[
        0x48, 0x89, 0xCB, // mov rbx, rcx
        0x48, 0x8B, 0x83, 0xE8, 0x00, 0x00, 0x00, // mov rax, qword ptr [rbx + 0xe8]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je no_child
    ]);
    let je_no_child = code.len() - 1;
    code.extend_from_slice(&[0x48, 0x05, 0xC8, 0x00, 0x00, 0x00]); // add rax, 0xc8
    let no_child = code.len();
    code[je_no_child] = (no_child - (je_no_child + 1)) as u8;

    code.extend_from_slice(&[
        0x48, 0x8D, 0x4B, 0x68, // lea rcx, [rbx + 0x68]
        0x48, 0x8D, 0x93, 0x88, 0x00, 0x00, 0x00, // lea rdx, [rbx + 0x88]
        0x4C, 0x8D, 0x83, 0x98, 0x00, 0x00, 0x00, // lea r8, [rbx + 0x98]
        0x4C, 0x8D, 0x8B, 0xA8, 0x00, 0x00, 0x00, // lea r9, [rbx + 0xa8]
        0x4C, 0x8D, 0x93, 0xC8, 0x00, 0x00, 0x00, // lea r10, [rbx + 0xc8]
        0x48, 0x83, 0xEC, 0x30, // sub rsp, 0x30
        0x4C, 0x89, 0x54, 0x24, 0x20, // mov qword ptr [rsp + 0x20], r10
        0x48, 0x89, 0x44, 0x24, 0x28, // mov qword ptr [rsp + 0x28], rax
        0x48, 0xB8, // movabs rax, rebuild_swiss_tables
    ]);
    code.extend_from_slice(&(base.wrapping_add(REBUILD_PROLOGUE_AT) as u64).to_le_bytes());
    code.extend_from_slice(&[
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x30, // add rsp, 0x30
        0x80, 0xA3, 0x04, 0x02, 0x00, 0x00, 0xBF, // and byte ptr [rbx + 0x204], 0xbf
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0xEB, 0x00, // jmp after_rebuild
    ]);
    let jmp_back = code.len() - 1;
    let rel = (after_rebuild as isize) - ((jmp_back + 1) as isize);
    debug_assert!((-128..=127).contains(&rel));
    code[jmp_back] = rel as i8 as u8;
    code
}

/// Marks `obj` (`rdi - 0xC8`) and `obj->parent` (`[rdi + 0x28]`) dirty at the single exit of
/// `+0x1FC_9800` (`atArray` realloc of `[obj + 0xC8]`). `rax` is dead at return.
fn realloc_colliders_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(48);
    code.extend_from_slice(&REALLOC_COLLIDERS_WRITE);
    code.extend_from_slice(&[
        0x80, 0x8F, 0x3C, 0x01, 0x00, 0x00, 0x40, // or byte ptr [rdi + 0x13c], 0x40
        0x48, 0x8B, 0x47, 0x28, // mov rax, qword ptr [rdi + 0x28]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je done
    ]);
    let je_done = code.len() - 1;
    code.extend_from_slice(&[0x80, 0x88, 0x04, 0x02, 0x00, 0x00, 0x40]); // or byte ptr [rax + 0x204], 0x40
    let done = code.len();
    code[je_done] = (done - (je_done + 1)) as u8;
    code.extend_from_slice(&far_jump(base.wrapping_add(REALLOC_COLLIDERS_EPILOGUE_AT)));
    code
}

/// Marks `obj` (`rdi - 0x98`) dirty at the single exit of `+0x1D3_DAC0` (`atArray` realloc of
/// `[obj + 0x98]`).
fn realloc_cloths_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(32);
    code.extend_from_slice(&REALLOC_CLOTHS_WRITE);
    code.extend_from_slice(&[0x80, 0x8F, 0x6C, 0x01, 0x00, 0x00, 0x40]); // or byte ptr [rdi + 0x16c], 0x40
    code.extend_from_slice(&far_jump(base.wrapping_add(REALLOC_CLOTHS_EPILOGUE_AT)));
    code
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_SOFT_BODIES",
        what: "tables of moving hair and cloth that named freed memory",
        anchors: ANCHORS.to_vec(),
        changes: {
            let mut changes = vec![
                Change::jump(OVERLAP_LOAD_AT, &OVERLAP_LOAD, overlap_rebuild_stub(base)),
                Change::jump(
                    REALLOC_COLLIDERS_WRITE_AT,
                    &REALLOC_COLLIDERS_WRITE,
                    realloc_colliders_stub(base),
                ),
                Change::jump(
                    REALLOC_CLOTHS_WRITE_AT,
                    &REALLOC_CLOTHS_WRITE,
                    realloc_cloths_stub(base),
                ),
            ];
            changes.extend(
                PRESERVE_PATCH_RVAS
                    .map(|at| Change::patch(at, &REDUNDANT_R15_RELOAD, OR_R15_DIRTY)),
            );
            changes.extend(ADD_SKIP_RVAS.map(|at| Change::patch(at, &JE_SKIP_7, NOP_2)));
            changes
        },
    }
}
