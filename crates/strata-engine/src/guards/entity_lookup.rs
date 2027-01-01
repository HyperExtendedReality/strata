//! Swiss-table probe termination fix for the draw-list entity lookup at `+0x50E_B750`
//! (retail build `1.0.2.1`).
//!
//! **What goes wrong.** Frame `N-1`'s tail job (`+0xC6_3090`) dispatches low-priority async body
//! work (`+0x25D_8000 -> +0x3_17F0 -> +0x3_1890 -> +0x50E_B750`) that runs across the frame
//! boundary while `title main` advances Frame `N` (including streaming/teleports that delete or
//! recycle entities). Frame `N`'s clear jobs (`+0x55B_FA00` and `+0x55A_F8E0`) block on counters
//! decremented only after `+0x3_1890` finishes.
//!
//! `+0x50E_B750` computes the entity's handle live from `fwPool::marks[index]` (so a deleted or
//! recycled entity yields a newer generation than the one inserted into the frame's Swiss table
//! at `+0x876_FC50`) and probes the table without checking for either an empty table (`+0x876_FC48`
//! == 0 / null pointer) or an empty control byte (`0x80`). Every other lookup of `+0x876_FC50`
//! (`+0x56C_6340`, `+0x4F1_3AE1`, `+0x554_F7E0`) checks both and returns cleanly on miss;
//! `+0x50E_B750` loops `inc eax; jmp +0x50E_B80F` forever, wedging Frame `N` until the 30 s hang
//! watchdog fires.
//!
//! **What this does.** Verifies the retail bytes of `+0x50E_B750` and places two near stubs:
//! 1. At `+0x50E_B9D1` (the probe miss path, zero hot-path overhead): reloads the current group's
//!    16 control bytes, runs the same `vpsignb` + `vpmovmskb` empty-slot (`0x80`) test as
//!    `+0x56C_63E1`, and jumps to `+0x50E_B750`'s clean `void` epilogue (`+0x50E_B910`) if an
//!    empty slot is present; otherwise continues probing the next group.
//! 2. At `+0x50E_B805` (before the probe loop): exits to `+0x50E_B910` if the table pointer
//!    (`rdx`) is null or `group_count == 0` (`r10d == 0xFFFF_FFFF`).
//!
//! GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

/// `mov r10d, [rip + 0x3684490]` (`TABLE_CAP_RVA`).
const CAP_LOAD_AT: usize = 0x50E_B7B1;
const CAP_LOAD: [u8; 7] = [0x44, 0x8B, 0x15, 0x90, 0x44, 0x68, 0x03];

/// `dec r10d` (`group_mask = group_count - 1`).
const DEC_CAP_AT: usize = 0x50E_B7DD;
const DEC_CAP: [u8; 3] = [0x41, 0xFF, 0xCA];

/// `mov rdx, [rip + 0x3684455]` (`TABLE_PTR_RVA`).
const PTR_LOAD_AT: usize = 0x50E_B7F4;
const PTR_LOAD: [u8; 7] = [0x48, 0x8B, 0x15, 0x55, 0x44, 0x68, 0x03];

/// `vmovd xmm0, r11d; vpbroadcastb xmm0, xmm0` immediately before the probe loop.
const SETUP_XMM0_AT: usize = 0x50E_B805;
const SETUP_XMM0: [u8; 10] = [0xC4, 0xC1, 0x79, 0x6E, 0xC3, 0xC4, 0xE2, 0x79, 0x78, 0xC0];

/// Probe loop head through `je +0x50E_B9D1`:
/// `and eax, r10d; lea rbx, [rax+rax*8]; shl rbx, 4; vpcmpeqb xmm1, xmm0, [rdx+rbx];`
/// `vpmovmskb r11d, xmm1; test r11d, r11d; je +0x50E_B9D1`.
const LOOP_HEAD_AT: usize = 0x50E_B80F;
const LOOP_HEAD: [u8; 29] = [
    0x44, 0x21, 0xD0, 0x48, 0x8D, 0x1C, 0xC0, 0x48, 0xC1, 0xE3, 0x04, 0xC5, 0xF9, 0x74, 0x0C, 0x1A,
    0xC5, 0x79, 0xD7, 0xD9, 0x45, 0x85, 0xDB, 0x0F, 0x84, 0xA5, 0x01, 0x00, 0x00,
];

/// Clean `void` epilogue: `add rsp, 0x28; pop rbx..r15; ret`.
const EPILOGUE_AT: usize = 0x50E_B910;
const EPILOGUE: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F,
    0xC3,
];

/// `blsr r14d, r14d; jne +0x50E_B833; inc eax; jmp +0x50E_B80F`.
const MISS_TAIL_AT: usize = 0x50E_B9C6;
const MISS_TAIL: [u8; 18] = [
    0xC4, 0xC2, 0x08, 0xF3, 0xCE, 0x0F, 0x85, 0x62, 0xFE, 0xFF, 0xFF, 0xFF, 0xC0, 0xE9, 0x37, 0xFE,
    0xFF, 0xFF,
];

/// `inc eax; jmp +0x50E_B80F` — the unguarded miss continuation at the tail of [`MISS_TAIL`].
const MISS_NEXT_AT: usize = 0x50E_B9D1;
const MISS_NEXT: [u8; 7] = [0xFF, 0xC0, 0xE9, 0x37, 0xFE, 0xFF, 0xFF];

const ANCHORS: [(usize, &[u8]); 7] = [
    (CAP_LOAD_AT, &CAP_LOAD),
    (DEC_CAP_AT, &DEC_CAP),
    (PTR_LOAD_AT, &PTR_LOAD),
    (SETUP_XMM0_AT, &SETUP_XMM0),
    (LOOP_HEAD_AT, &LOOP_HEAD),
    (EPILOGUE_AT, &EPILOGUE),
    (MISS_TAIL_AT, &MISS_TAIL),
];

/// Checks `rdx != 0 && r10d != 0xFFFF_FFFF` (non-empty table) before running `SETUP_XMM0` and
/// entering the probe loop; exits via the clean epilogue otherwise.
fn entry_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    // test rdx, rdx; je epilogue
    code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x74, 0x00]);
    let je_null = code.len() - 1;
    // cmp r10d, -1; je epilogue
    code.extend_from_slice(&[0x41, 0x83, 0xFA, 0xFF, 0x74, 0x00]);
    let je_empty = code.len() - 1;
    // Original displaced instructions: vmovd xmm0, r11d; vpbroadcastb xmm0, xmm0
    code.extend_from_slice(&SETUP_XMM0);
    code.extend_from_slice(&far_jump(base.wrapping_add(LOOP_HEAD_AT)));
    let epilogue = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(EPILOGUE_AT)));
    code[je_null] = (epilogue - (je_null + 1)) as u8;
    code[je_empty] = (epilogue - (je_empty + 1)) as u8;
    code
}

/// Checks the current group's 16 control bytes for an empty slot (`0x80`) on a probe miss.
///
/// Recomputes `rbx = rax * 0x90` because `rbx` holds `group * 0x90` when entered from the `je`
/// miss at `+0x50E_B826` and `rdx + group * 0x90` when falling through from `blsr` at
/// `+0x50E_B9CB`. `rax` was zero-extended and masked by `and eax, r10d` at `+0x50E_B80F` and is
/// untouched across both paths. `rbx`, `r11d`, and `xmm1` are scratch on both the loop-back and
/// epilogue exits.
fn miss_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x48, 0x8D, 0x1C, 0xC0, // lea rbx, [rax + rax*8]
        0x48, 0xC1, 0xE3, 0x04, // shl rbx, 4
        0xC5, 0xF9, 0x6F, 0x0C, 0x1A, // vmovdqa xmm1, xmmword ptr [rdx + rbx]
        0xC4, 0xE2, 0x71, 0x08, 0xC9, // vpsignb xmm1, xmm1, xmm1
        0xC5, 0x79, 0xD7, 0xD9, // vpmovmskb r11d, xmm1
        0x45, 0x85, 0xDB, // test r11d, r11d
        0x75, 0x00, // jne epilogue
    ]);
    let jne_epilogue = code.len() - 1;
    code.extend_from_slice(&[0xFF, 0xC0]); // inc eax
    code.extend_from_slice(&far_jump(base.wrapping_add(LOOP_HEAD_AT)));
    let epilogue = code.len();
    code.extend_from_slice(&far_jump(base.wrapping_add(EPILOGUE_AT)));
    code[jne_epilogue] = (epilogue - (jne_epilogue + 1)) as u8;
    code
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_ENTITY_LOOKUP",
        what: "the search for a deleted thing that never ended",
        anchors: ANCHORS.to_vec(),
        changes: vec![
            Change::jump(MISS_NEXT_AT, &MISS_NEXT, miss_guard_stub(base)),
            Change::jump(SETUP_XMM0_AT, &SETUP_XMM0, entry_guard_stub(base)),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Access, Mapping};
    use super::*;

    /// Retail `+0x50E_B82C..+0x50E_B843`: match verification loop after a tag hit.
    /// `add rbx, rdx; movzx r14d, r11w; tzcnt r11d, r14d; cmp [rbx+r11*8+0x10], ecx; jne +0x50E_B9C6`.
    const MATCH_CHECK_AT: usize = 0x50E_B82C;
    const MATCH_CHECK: [u8; 23] = [
        0x48, 0x01, 0xD3, 0x45, 0x0F, 0xB7, 0xF3, 0xF3, 0x45, 0x0F, 0xBC, 0xDE, 0x42, 0x39, 0x4C,
        0xDB, 0x10, 0x0F, 0x85, 0x83, 0x01, 0x00, 0x00,
    ];

    /// Window mapped for executing the real patched retail probe bytes in Tier 1 tests.
    const WINDOW_START: usize = 0x50E_B700;
    const WINDOW_LEN: usize = 0x400;

    /// One 0x90-byte Swiss-table group (16 control bytes + 16 8-byte key/value entries).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Group {
        ctrl: [u8; 16],
        entries: [u64; 16],
    }

    impl Group {
        fn empty() -> Self {
            Self {
                ctrl: [0x80; 16],
                entries: [0; 16],
            }
        }

        fn set(&mut self, slot: usize, tag: u8, key: u32, payload: u32) {
            self.ctrl[slot] = tag;
            self.entries[slot] = u64::from(key) | (u64::from(payload) << 32);
        }
    }

    /// Retail Murmur3 finalizer + split matching `+0x50E_B7D2..+0x50E_B805`.
    fn hash_handle(handle: u32) -> (u32, u8) {
        let mut h = (handle >> 16) ^ handle;
        h = h.wrapping_mul(0x85EB_CA6B);
        h = (h >> 13) ^ h;
        h = h.wrapping_mul(0xC2B2_AE35);
        h = (h >> 16) ^ h;
        (h >> 7, (h & 0x7F) as u8)
    }

    /// Builds an executable window containing the verbatim retail probe instructions and patches
    /// it as the title is patched, returning a callable harness whose result is:
    /// - `u64::MAX` when the lookup exits via `EPILOGUE_AT` (not found / skipped), or
    /// - `((group_idx as u64) << 4) | (slot_idx as u64)` when the probe finds the key.
    fn build_patched_probe_harness() -> (Mapping, usize) {
        let mut map = Mapping::anonymous(WINDOW_LEN, Access::ReadWrite).unwrap();
        let buf = map.as_mut_slice().unwrap();
        buf.fill(0xCC);
        let put = |buf: &mut [u8], rva: usize, bytes: &[u8]| {
            let off = rva - WINDOW_START;
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        };
        for &(rva, bytes) in &ANCHORS {
            put(buf, rva, bytes);
        }
        put(buf, MATCH_CHECK_AT, &MATCH_CHECK);
        // On key match (`+0x50E_B843`): pack `(eax << 4) | r11d` into `rax`, store into `[r8]`
        // (preserved across the probe loop), and jump to the verbatim `EPILOGUE_AT`.
        let match_at = MATCH_CHECK_AT + MATCH_CHECK.len();
        let mut on_match = [
            0xC1, 0xE0, 0x04, // shl eax, 4
            0x44, 0x09, 0xD8, // or eax, r11d
            0x49, 0x89, 0x00, // mov [r8], rax
            0xE9, 0x00, 0x00, 0x00, 0x00, // jmp EPILOGUE_AT
        ];
        let rel = (EPILOGUE_AT as i32) - ((match_at + on_match.len()) as i32);
        on_match[10..14].copy_from_slice(&rel.to_le_bytes());
        put(buf, match_at, &on_match);

        // Harness entry at `WINDOW_START` (System V / raw asm callee):
        // Expects: ecx=key, rdx=table_ptr, r10d=group_mask, eax=init_group, r11d=tag, r8=&out
        let mut entry = vec![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, // push r15..r12
            0x56, 0x57, 0x55, 0x53, // push rsi, rdi, rbp, rbx
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
            0xE9, 0x00, 0x00, 0x00, 0x00, // jmp SETUP_XMM0_AT
        ];
        let jmp_end = WINDOW_START + entry.len();
        let entry_rel = (SETUP_XMM0_AT as i32) - (jmp_end as i32);
        entry[17..21].copy_from_slice(&entry_rel.to_le_bytes());
        put(buf, WINDOW_START, &entry);

        map.protect(0..WINDOW_LEN, Access::ReadExecute).unwrap();
        let virtual_base = map.addr().wrapping_sub(WINDOW_START);
        // SAFETY: all anchors were placed in `map` at `virtual_base.wrapping_add(rva)`.
        unsafe { super::super::put(virtual_base, &guard(virtual_base)) }.unwrap();
        let harness = map.addr();
        (map, harness)
    }

    fn run_probe(harness: usize, table: *const Group, group_count: u32, key: u32) -> Option<u64> {
        let (init_group, tag) = hash_handle(key);
        let group_mask = group_count.wrapping_sub(1);
        let mut out = u64::MAX;
        // SAFETY: `harness` pushes r15..rbx, allocates 0x28 bytes, runs the patched retail probe
        // loop, and returns through `EPILOGUE_AT` (`add rsp, 0x28; pop rbx..r15; ret`).
        unsafe {
            std::arch::asm!(
                "call {harness}",
                harness = in(reg) harness,
                inout("rcx") u64::from(key) => _,
                inout("rdx") table => _,
                inout("r10") u64::from(group_mask) => _,
                inout("rax") u64::from(init_group) => _,
                inout("r11") u64::from(tag) => _,
                inout("r8") (&raw mut out) => _,
                out("xmm0") _,
                out("xmm1") _,
            );
        }
        (out != u64::MAX).then_some(out)
    }

    #[test]
    fn patched_probe_finds_present_keys_and_exits_cleanly_on_stale_or_empty_tables() {
        let (_map, harness) = build_patched_probe_harness();

        // 1. Empty / uninitialized table (null ptr or group_count == 0) exits cleanly without faulting.
        assert_eq!(run_probe(harness, std::ptr::null(), 0, 0x1234_5678), None);
        assert_eq!(run_probe(harness, std::ptr::null(), 4, 0x1234_5678), None);
        let groups = [Group::empty(); 4];
        assert_eq!(run_probe(harness, groups.as_ptr(), 0, 0x1234_5678), None);

        // 2. Absent key (stale/deleted entity generation) on Path A (`je` miss, no tag match):
        //    terminates on `0x80` empty control byte instead of looping forever.
        let key_old = 0x0400_1234u32;
        let key_new_gen = 0x0440_1234u32;
        let (g_old, t_old) = hash_handle(key_old);
        let mut table = [Group::empty(); 4];
        table[(g_old & 3) as usize].set(5, t_old, key_old, 0xCAFE);
        assert_eq!(
            run_probe(harness, table.as_ptr(), 4, key_old),
            Some(u64::from(((g_old & 3) << 4) | 5))
        );
        assert_eq!(run_probe(harness, table.as_ptr(), 4, key_new_gen), None);

        // 3. Absent key with same h2 tag in the group (Path B: falls through `blsr` after
        //    `add rbx, rdx`, testing that recomputing `rbx = rax * 0x90` works on both paths).
        let (g_new, t_new) = hash_handle(key_new_gen);
        let mut tag_collision = [Group::empty(); 4];
        tag_collision[(g_new & 3) as usize].set(2, t_new, key_new_gen ^ 0x1000, 1);
        tag_collision[(g_new & 3) as usize].set(9, t_new, key_new_gen ^ 0x2000, 2);
        assert_eq!(
            run_probe(harness, tag_collision.as_ptr(), 4, key_new_gen),
            None
        );

        // 4. Multi-group linear probe wrap-around + tombstone (`0xFF`) must NOT stop probing:
        //    fill initial group completely with occupied entries and one `0xFF` (no `0x80`),
        //    place target key in the wrapped next group `(g_old + 1) & 3`.
        let mut wrapped = [Group::empty(); 4];
        let g0 = (g_old & 3) as usize;
        let g1 = (g0 + 1) & 3;
        for slot in 0..15 {
            wrapped[g0].set(
                slot,
                t_old,
                key_old ^ ((slot as u32 + 1) << 24),
                slot as u32,
            );
        }
        // Slot 15 is a non-empty sentinel `0xFF` (not `0x80`): `vpsignb(0xFF, 0xFF) == 0x01`,
        // so the probe must continue into `g1` and find `key_old` at slot 13.
        wrapped[g0].ctrl[15] = 0xFF;
        wrapped[g1].set(13, t_old, key_old, 0xBEEF);
        assert_eq!(
            run_probe(harness, wrapped.as_ptr(), 4, key_old),
            Some(((g1 as u64) << 4) | 13)
        );

        // 5. Multi-group miss: initial group full (no `0x80`), next group has `0x80` -> terminates.
        wrapped[g1] = Group::empty();
        assert_eq!(run_probe(harness, wrapped.as_ptr(), 4, key_old), None);
    }
}
