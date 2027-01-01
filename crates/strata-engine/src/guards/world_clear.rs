//! World clear: the step that clears the world waits for the step that places
//! things (`STRATA_FIX_WORLD_CLEAR`).
//!
//! The title's list of a frame's steps (made at `+0x2E1_D060`) has the step that
//! places things (`+0x2E1_FE10`) and the one that clears the world after a jump
//! (`+0x2E1_FE80`), both without anything to wait for, so they run side by side:
//! the clearing step can free places while the other takes them. Later steps
//! wait for both and expect what was placed to be there. When the title has just
//! made the clearing step it asks for the current step; the stub there first
//! makes that step wait for the placing one, which the title keeps at
//! `[rsp+0x50]`. The other half of this fault is "half placed", a fix of its own.
//!
//! GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

/// `AddDependency(prereq_node, flag)`: adds `rcx` as a prerequisite of the builder's current node.
const ADD_DEPENDENCY_RVA: usize = 0x190_2FD0;
/// `CurrentNode()`: returns the node at the top of the DAG builder stack.
const CURRENT_NODE_RVA: usize = 0x12E_C1F0;

/// The placing step put at `[rsp+0x50]`.
const DAG_NODE13_SAVE: (usize, &[u8]) = (
    0x2E1_DB5F,
    &[0x4C, 0x89, 0x64, 0x24, 0x50, 0xE8, 0x67, 0x54, 0xAE, 0xFE],
);
/// Caller frame offset where `0x2E1_D060` keeps Node 13 across Node 18's creation.
const CALLER_NODE13_RSP_OFFSET: u32 = 0x50;

/// The clearing step made, put at `[rsp+0x30]`, and the current step asked for.
const DAG_NODE18_CONTEXT: (usize, &[u8]) = (
    0x2E1_DCFB,
    &[
        0x48, 0x8D, 0x05, 0x7E, 0x21, 0x00, 0x00, 0xBA, 0x33, 0xAB, 0x70, 0xC4, 0x45, 0x31, 0xC0,
        0x4C, 0x89, 0x35, 0x07, 0x89, 0xE1, 0x04, 0x4C, 0x89, 0x29, 0x48, 0x89, 0x41, 0x08, 0x48,
        0x8D, 0x05, 0x61, 0x66, 0x1E, 0xFD, 0x48, 0x89, 0x41, 0x10, 0x48, 0x8D, 0x05, 0x56, 0x66,
        0x1E, 0xFD, 0x48, 0x89, 0x41, 0x18, 0xE8, 0x5D, 0x88, 0xE6, 0xFE, 0x48, 0x89, 0x44, 0x24,
        0x30, 0xE8, 0xB3, 0xE4, 0x4C, 0xFE, 0x4C, 0x8B, 0xB0,
    ],
);
/// `call 0x12E_C1F0` inside [`DAG_NODE18_CONTEXT`].
const DAG_NODE18_CURRENT_CALL_RVA: usize = 0x2E1_DD38;
const DAG_NODE18_CURRENT_CALL_BYTES: [u8; 5] = [0xE8, 0xB3, 0xE4, 0x4C, 0xFE];

/// `AddDependency`.
const ADD_DEPENDENCY_FN: (usize, &[u8]) = (
    ADD_DEPENDENCY_RVA,
    &[
        0x56, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x28, 0x89, 0xD3, 0x48, 0x89,
        0xCE,
    ],
);
/// `CurrentNode`.
const CURRENT_NODE_FN: (usize, &[u8]) = (
    CURRENT_NODE_RVA,
    &[
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17, 0x00, 0x00, 0x00, 0x8B, 0x48, 0x3C, 0x48, 0x8B, 0x40,
        0x40,
    ],
);

/// Emits the stub called from `0x2E1_DD38` (replacing `call CurrentNode`):
/// reads the spilled spawner node from `[caller_rsp + CALLER_NODE13_RSP_OFFSET]`, calls
/// `AddDependency(node13, 1)` to order Node 18 after Node 13, and tail-jumps to `CurrentNode()`.
fn dag_dependency_stub(add_dependency: usize, current_node: usize) -> Vec<u8> {
    // `call stub` pushes 8 bytes; `sub rsp, 0x28` restores 16-byte alignment and reserves Win64
    // shadow space, shifting the caller's frame by 0x30 bytes.
    const FRAME_SHIFT: u32 = 8 + 0x28;
    let node13_disp = CALLER_NODE13_RSP_OFFSET + FRAME_SHIFT;

    let mut code = Vec::with_capacity(47);
    // sub rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    // mov rcx, qword ptr [rsp + node13_disp]
    code.extend_from_slice(&[0x48, 0x8B, 0x8C, 0x24]);
    code.extend_from_slice(&node13_disp.to_le_bytes());
    // mov edx, 1
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    // mov rax, imm64 (add_dependency)
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&(add_dependency as u64).to_le_bytes());
    // call rax
    code.extend_from_slice(&[0xFF, 0xD0]);
    // add rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    // jmp [rip+0]; imm64 (current_node)
    code.extend_from_slice(&far_jump(current_node));
    code
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_WORLD_CLEAR",
        what: "the world cleared while things are placed in it",
        anchors: vec![
            DAG_NODE13_SAVE,
            DAG_NODE18_CONTEXT,
            ADD_DEPENDENCY_FN,
            CURRENT_NODE_FN,
        ],
        changes: vec![Change::call(
            DAG_NODE18_CURRENT_CALL_RVA,
            &DAG_NODE18_CURRENT_CALL_BYTES,
            dag_dependency_stub(base + ADD_DEPENDENCY_RVA, base + CURRENT_NODE_RVA),
        )],
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::*;

    static RECORDED_PREREQ: AtomicU64 = AtomicU64::new(0);
    static RECORDED_FLAG: AtomicU64 = AtomicU64::new(0);
    static RECORDED_CALL_ORDER: AtomicUsize = AtomicUsize::new(0);
    static ADD_DEP_ORDER: AtomicUsize = AtomicUsize::new(0);
    static CURRENT_NODE_ORDER: AtomicUsize = AtomicUsize::new(0);
    static ADD_DEP_ENTRY_RSP: AtomicUsize = AtomicUsize::new(0);
    static CURRENT_NODE_ENTRY_RSP: AtomicUsize = AtomicUsize::new(0);

    const NODE13_SENTINEL: u64 = 0x1122_3344_5566_7788;
    const NODE18_SENTINEL: u64 = 0x8877_6655_4433_2211;

    #[unsafe(naked)]
    unsafe extern "win64" fn fake_add_dependency(_prereq: u64, _flag: u64) {
        core::arch::naked_asm!(
            "mov r8, rsp",
            "jmp {inner}",
            inner = sym fake_add_dependency_inner,
        );
    }

    unsafe extern "win64" fn fake_add_dependency_inner(prereq: u64, flag: u64, entry_rsp: usize) {
        ADD_DEP_ENTRY_RSP.store(entry_rsp, Ordering::SeqCst);
        RECORDED_PREREQ.store(prereq, Ordering::SeqCst);
        RECORDED_FLAG.store(flag, Ordering::SeqCst);
        let step = RECORDED_CALL_ORDER.fetch_add(1, Ordering::SeqCst) + 1;
        ADD_DEP_ORDER.store(step, Ordering::SeqCst);
    }

    #[unsafe(naked)]
    unsafe extern "win64" fn fake_current_node() -> u64 {
        core::arch::naked_asm!(
            "mov rcx, rsp",
            "jmp {inner}",
            inner = sym fake_current_node_inner,
        );
    }

    unsafe extern "win64" fn fake_current_node_inner(entry_rsp: usize) -> u64 {
        CURRENT_NODE_ENTRY_RSP.store(entry_rsp, Ordering::SeqCst);
        let step = RECORDED_CALL_ORDER.fetch_add(1, Ordering::SeqCst) + 1;
        CURRENT_NODE_ORDER.store(step, Ordering::SeqCst);
        NODE18_SENTINEL
    }

    #[test]
    fn dag_dependency_stub_passes_spilled_node13_and_tail_calls_current_node() {
        RECORDED_PREREQ.store(0, Ordering::SeqCst);
        RECORDED_FLAG.store(0, Ordering::SeqCst);
        RECORDED_CALL_ORDER.store(0, Ordering::SeqCst);
        ADD_DEP_ORDER.store(0, Ordering::SeqCst);
        CURRENT_NODE_ORDER.store(0, Ordering::SeqCst);
        ADD_DEP_ENTRY_RSP.store(0, Ordering::SeqCst);
        CURRENT_NODE_ENTRY_RSP.store(0, Ordering::SeqCst);

        let stub_bytes = dag_dependency_stub(
            fake_add_dependency as *const () as usize,
            fake_current_node as *const () as usize,
        );
        let stub_page = super::super::testing::code(&stub_bytes).expect("executable dag stub");

        // Build a synthetic caller frame mirroring `0x2E1_D060`:
        //   sub rsp, 0x78                 ; 16-byte aligned frame (8 return addr + 0x78 = 0x80)
        //   mov [rsp + 0x50], rcx         ; spill Node 13 at retail offset +0x50 (independent of prod const)
        //   mov rax, imm64 (stub_page)
        //   call rax                      ; mimics `call 0x12E_C1F0` at +0x2E1_DD38
        //   add rsp, 0x78
        //   ret
        let mut caller = Vec::new();
        caller.extend_from_slice(&[0x48, 0x83, 0xEC, 0x78]);
        caller.extend_from_slice(&[0x48, 0x89, 0x4C, 0x24, 0x50]);
        caller.extend_from_slice(&[0x48, 0xB8]);
        caller.extend_from_slice(&(stub_page.as_ptr() as u64).to_le_bytes());
        caller.extend_from_slice(&[0xFF, 0xD0]);
        caller.extend_from_slice(&[0x48, 0x83, 0xC4, 0x78, 0xC3]);

        let caller_page = super::super::testing::code(&caller).expect("executable caller frame");
        // SAFETY: valid Win64 caller frame invoking `dag_dependency_stub`.
        let run: unsafe extern "win64" fn(u64) -> u64 =
            unsafe { std::mem::transmute(caller_page.as_ptr()) };

        let got = unsafe { run(NODE13_SENTINEL) };

        assert_eq!(
            got, NODE18_SENTINEL,
            "stub must return CurrentNode()'s result"
        );
        assert_eq!(
            RECORDED_PREREQ.load(Ordering::SeqCst),
            NODE13_SENTINEL,
            "AddDependency must receive Node 13 from [caller_rsp+0x50]"
        );
        assert_eq!(
            RECORDED_FLAG.load(Ordering::SeqCst),
            1,
            "AddDependency must receive flag=1"
        );
        assert_eq!(
            ADD_DEP_ORDER.load(Ordering::SeqCst),
            1,
            "AddDependency must run first"
        );
        assert_eq!(
            CURRENT_NODE_ORDER.load(Ordering::SeqCst),
            2,
            "CurrentNode must run second"
        );
        assert_eq!(
            ADD_DEP_ENTRY_RSP.load(Ordering::SeqCst) % 16,
            8,
            "Win64 call entry must be 8 mod 16"
        );
        assert_eq!(
            CURRENT_NODE_ENTRY_RSP.load(Ordering::SeqCst) % 16,
            8,
            "Win64 tail-call entry must be 8 mod 16"
        );
    }
}
