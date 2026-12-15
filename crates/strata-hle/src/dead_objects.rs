//! Guards for the supported build against objects that no longer exist.
//!
//! Ported from MiniXS (`crates/larp-hle/src/crashguard.rs`): the title keeps
//! using some objects after it has given them back, which the console, where
//! freed memory keeps its contents, never shows. On the host the freed
//! memory is reused or cleared, the object's first eight bytes (its vtable)
//! read zero, and the title faults calling through it. At these sites a
//! null vtable skips the call instead: nothing is called on the object and
//! nothing is written to it.
//!
//! - MiniXS's two sites in the composite entity's loops (`+0xdab0ee`, pass
//!   the state on to a child; `+0xdab157`, ask a child what it is), with
//!   MiniXS's stubs unchanged.
//! - `+0x108234`: `mov rax, [rcx]; mov edx, 1; call [rax]`, the scalar
//!   deleting destructor of an object being deleted; run 225 faulted there
//!   on one whose vtable was zero (deleting it again is what the skip
//!   leaves out).
//! - `+0x108550`: unpacks a descriptor given in `rcx`; called from
//!   `+0x2221942` with `[[entry+0x20]+8]`, which was zero in runs 227 and
//!   230 (the same caller's family as run 225's). A null descriptor reads
//!   as the empty one. This site is entered by a `jmp`.
//!
//! The stubs go in `int3` padding in the image (`+0x5f40966`, 154 bytes, the
//! cave vodka's `larp-ultrawide` uses), reached by a 5-byte `call`. Every
//! site and the cave are compared with the known build's bytes before
//! anything is written. Off with `STRATA_DEAD_OBJECT_GUARD=0`.

const CAVE: usize = 0x05f4_0966;
const CAVE_LEN: usize = 154;
/// Executable zero-filled page slack at the end of `.text` (`VirtualSize`
/// ends at `0x5f40966`, `.rdata` starts at `0x5f41000`).
const CAVE2: usize = 0x05f4_0a00;
const CAVE2_LEN: usize = 256;

struct Site {
    name: &'static str,
    at: usize,
    old: &'static [u8],
    stub: &'static [u8],
    /// Entered by a `jmp` (a function's entry) rather than a `call`.
    jump: bool,
    /// `(offset of a rel32 in the stub, image RVA it jumps to)`: filled in
    /// when the stub is placed.
    back: Option<(usize, usize)>,
}

const SITES: [Site; 13] = [
    // mov rax, [r15]; test rax, rax; jz skip; jmp [rax+0x28];
    // skip: add qword [rsp], 0x2c; ret
    Site {
        name: "child state pass (MiniXS)",
        at: 0x00da_b0ee,
        old: &[0x49, 0x8b, 0x07, 0xff, 0x50, 0x28],
        stub: &[
            0x49, 0x8b, 0x07, 0x48, 0x85, 0xc0, 0x74, 0x03, 0xff, 0x60, 0x28, 0x48, 0x83, 0x04,
            0x24, 0x2c, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // cmp qword [rdi], 0; je skip; mov edx, 0x1d458290; ret;
    // skip: add qword [rsp], 0x3a; ret
    Site {
        name: "child type question (MiniXS)",
        at: 0x00da_b157,
        old: &[0xba, 0x90, 0x82, 0x45, 0x1d],
        stub: &[
            0x48, 0x83, 0x3f, 0x00, 0x74, 0x06, 0xba, 0x90, 0x82, 0x45, 0x1d, 0xc3, 0x48, 0x83,
            0x04, 0x24, 0x3a, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // mov rax, [rcx]; test rax, rax; jz skip; mov edx, 1; jmp [rax]; skip: ret
    // (the return lands on the NOPs before the site's `jmp` past the call).
    Site {
        name: "object delete (run 225)",
        at: 0x0010_8234,
        old: &[0x48, 0x8b, 0x01, 0xba, 0x01, 0, 0, 0, 0xff, 0x10],
        stub: &[
            0x48, 0x8b, 0x01, 0x48, 0x85, 0xc0, 0x74, 0x07, 0xba, 0x01, 0, 0, 0, 0xff, 0x20, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // `+0x108550` unpacks a descriptor at `rcx` (counts at +8/+9) into
    // `rdx`; +0x2221942 passes `[[entry+0x20]+8]`, read as zero in runs 227
    // and 230. A null descriptor gives the empty one (zero counts, zero
    // entry) instead of a fault.
    //   test rcx, rcx; jz skip; push r15; push r14; push rsi; jmp +0x108555
    //   skip: xor eax, eax; mov [rdx], rax; mov [rdx+8], rax;
    //         mov [rdx+0x18], rax; ret
    Site {
        name: "descriptor unpack (runs 227, 230)",
        at: 0x0010_8550,
        old: &[0x41, 0x57, 0x41, 0x56, 0x56],
        // Also skipped: a descriptor that is no user address (bits 47-63
        // set; run 235 passed 0x55aaaaaa00070008 at 647 s):
        // mov rax, rcx; shr rax, 47; jnz skip; test rcx, rcx; jz skip; ...
        stub: &[
            0x48, 0x89, 0xc8, 0x48, 0xc1, 0xe8, 0x2f, 0x75, 0x0f, 0x48, 0x85, 0xc9, 0x74, 0x0a,
            0x41, 0x57, 0x41, 0x56, 0x56, 0xe9, 0, 0, 0, 0, 0x31, 0xc0, 0x48, 0x89, 0x02, 0x48,
            0x89, 0x42, 0x08, 0x48, 0x89, 0x42, 0x18, 0xc3,
        ],
        jump: true,
        back: Some((20, 0x0010_8555)),
    },
    // `+0x107d00` deletes the object at `rdx` through its vtable's first
    // slot (`[[rdx]](rdx, 1)`), skipping a null object: the sibling of the
    // object delete above, entered by a `jmp`. Run 234 reached it at 462 s
    // with an object at a page start whose vtable read zero. A null vtable
    // is skipped like a null object:
    // test rdx, rdx; jz skip; mov rax, [rdx]; test rax, rax; jz skip;
    // mov rcx, rdx; mov edx, 1; jmp [rax]; skip: ret
    Site {
        name: "object delete through rdx (run 234)",
        at: 0x0010_7d00,
        old: &[0x48, 0x85, 0xd2, 0x74, 0x11],
        stub: &[
            0x48, 0x85, 0xd2, 0x74, 0x12, 0x48, 0x8b, 0x02, 0x48, 0x85, 0xc0, 0x74, 0x0a, 0x48,
            0x89, 0xd1, 0xba, 0x01, 0, 0, 0, 0xff, 0x20, 0xc3,
        ],
        jump: true,
        back: None,
    },
    // Runs 222, 232 and 249: the same vtable in r13 is consulted four
    // times to accumulate flags in r12d. If absent, keep the empty mask
    // initialized at +0x523118 and resume at the normal store and cleanup.
    // mov r13,[rdi]; test r13,r13; jz empty; mov rax,[r13+0x40]; ret
    // empty: xor r12d,r12d; add qword [rsp],0x87; ret
    Site {
        name: "missing object flags (runs 222, 232, 249)",
        at: 0x0052_3129,
        old: &[0x4c, 0x8b, 0x2f, 0x49, 0x8b, 0x45, 0x40],
        stub: &[
            0x4c, 0x8b, 0x2f, 0x4d, 0x85, 0xed, 0x74, 0x05, 0x49, 0x8b, 0x45, 0x40, 0xc3, 0x45,
            0x31, 0xe4, 0x48, 0x81, 0x04, 0x24, 0x87, 0, 0, 0, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // Run 250: a relocation field contained 0x55aaaaaa00070008, also
    // observed in run 235. The constructor already clears the field when
    // absent. Return ZF set for this poison prefix, otherwise reproduce
    // the original comparison for the following jne at +0x4da6381.
    Site {
        name: "invalid relocation field (run 250)",
        at: 0x04da_637c,
        old: &[0x48, 0x83, 0x78, 0x08, 0x00],
        stub: &[
            0x81, 0x78, 0x0c, 0xaa, 0xaa, 0xaa, 0x55, 0x74, 0x05, 0x48, 0x83, 0x78, 0x08, 0x00,
            0xc3,
        ],
        jump: false,
        back: None,
    },
    // Run 263: refcount release at `+0x17dc73` (`mov rax, [rcx]; test dl, dl;
    // je +9; mov edx, 1; call [rax]; jmp +3; call [rax+0x10]`) faulted at
    // `+0x17dc7f` reading `0x0` when the object's vtable was zero. Skip the
    // virtual destructor call when `[rcx] == 0`.
    Site {
        name: "refcount release delete (run 263)",
        at: 0x0017_dc73,
        old: &[
            0x48, 0x8b, 0x01, 0x84, 0xd2, 0x74, 0x09, 0xba, 0x01, 0x00, 0x00, 0x00, 0xff, 0x10,
            0xeb, 0x03, 0xff, 0x50, 0x10,
        ],
        stub: &[
            0x48, 0x8b, 0x01, 0x48, 0x85, 0xc0, 0x74, 0x0e, 0x84, 0xd2, 0x74, 0x07, 0xba, 0x01,
            0x00, 0x00, 0x00, 0xff, 0x20, 0xff, 0x60, 0x10, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // Run 266: lock-dec refcount release at `+0x6c01b6` (`mov rax, [rdx];
    // mov rcx, rdx; mov edx, 1; mov rax, [rax]; jmp rax`) faulted at
    // `+0x6c01c1` reading `0x0` when `[rdx] == 0`. Skip when vtable is null.
    Site {
        name: "lock-dec refcount release delete (run 266)",
        at: 0x006c_01b6,
        old: &[
            0x48, 0x8b, 0x02, 0x48, 0x89, 0xd1, 0xba, 0x01, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x00,
            0x48, 0xff, 0xe0,
        ],
        stub: &[
            0x48, 0x8b, 0x02, 0x48, 0x85, 0xc0, 0x74, 0x0e, 0x48, 0x89, 0xd1, 0xba, 0x01, 0x00,
            0x00, 0x00, 0x48, 0x8b, 0x00, 0x48, 0xff, 0xe0, 0xc3,
        ],
        jump: true,
        back: None,
    },
    // Run 324: loop at `+0x11b317` (`mov rax, [rsi+rbx]; mov rcx, [rax+0x10];
    // call ...`) faulted at `+0x11b31b` reading `0xffffffffffffffff` when
    // `[rsi+rbx]` held a non-canonical float pair (`0x44e313e9447b40bc`) from a
    // reused/freed slot. If `rax == 0` or `(rax >> 47) != 0`, return `al = 0`
    // and advance past the call to `+0x11b328` (`lea rcx, [rbx+8]`, +0x0c from
    // the `call` return address `+0x11b31c`).
    Site {
        name: "corrupted list entry (run 324)",
        at: 0x0011_b317,
        old: &[0x48, 0x8b, 0x04, 0x1e, 0x48, 0x8b, 0x48, 0x10],
        stub: &[
            0x48, 0x8b, 0x04, 0x1e, 0x48, 0x85, 0xc0, 0x74, 0x0e, 0x48, 0x89, 0xc1, 0x48, 0xc1,
            0xe9, 0x2f, 0x75, 0x05, 0x48, 0x8b, 0x48, 0x10, 0xc3, 0x31, 0xc0, 0x48, 0x83, 0x04,
            0x24, 0x0c, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // Run 325: virtual call at `+0x964da0` (`mov rax, [rcx]; call [rax+0x20]`)
    // faulted at `+0x964da3` reading `0xffffffffffffffff` with non-canonical
    // vtable `0x00046fb3e628239c` in `rax`. Skip the call when `rax == 0` or
    // `(rax >> 47) != 0`.
    Site {
        name: "corrupted vtable call (run 325)",
        at: 0x0096_4da0,
        old: &[0x48, 0x8b, 0x01, 0xff, 0x50, 0x20],
        stub: &[
            0x48, 0x8b, 0x01, 0x48, 0x85, 0xc0, 0x74, 0x0c, 0x49, 0x89, 0xc2, 0x49, 0xc1, 0xea,
            0x2f, 0x75, 0x03, 0xff, 0x60, 0x20, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // Run 326: dereference at `+0x469590` (`mov rax, [rax+0x30]; mov rax, [rax]`)
    // faulted at `+0x469594` reading `0xffffffffffffffff` with non-canonical
    // `0x8421083ff83e0f8a` in `rax`. Return 0 when `[rax+0x30]` is null or
    // non-canonical so `mov [r14], rax` stores null cleanly.
    Site {
        name: "corrupted deref at +0x469590 (run 326)",
        at: 0x0046_9590,
        old: &[0x48, 0x8b, 0x40, 0x30, 0x48, 0x8b, 0x00],
        stub: &[
            0x48, 0x8b, 0x40, 0x30, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x49, 0x89, 0xc2, 0x49, 0xc1,
            0xea, 0x2f, 0x75, 0x04, 0x48, 0x8b, 0x00, 0xc3, 0x31, 0xc0, 0xc3,
        ],
        jump: false,
        back: None,
    },
    // Twin of `+0x469590` 42 bytes later in the same function (`mov [r14+0x18], rax`).
    Site {
        name: "corrupted deref at +0x4695ba (run 326 twin)",
        at: 0x0046_95ba,
        old: &[0x48, 0x8b, 0x40, 0x30, 0x48, 0x8b, 0x00],
        stub: &[
            0x48, 0x8b, 0x40, 0x30, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x49, 0x89, 0xc2, 0x49, 0xc1,
            0xea, 0x2f, 0x75, 0x04, 0x48, 0x8b, 0x00, 0xc3, 0x31, 0xc0, 0xc3,
        ],
        jump: false,
        back: None,
    },
];

/// `rel32` from the end of a 4-byte field at `field` to `to`.
fn rel32(field: usize, to: usize) -> Option<[u8; 4]> {
    Some(
        i32::try_from(to as i64 - (field as i64 + 4))
            .ok()?
            .to_le_bytes(),
    )
}

/// The site's new bytes: `call` (or `jmp`) the stub at `stub_at`, NOPs
/// over the rest.
fn site_code(at: usize, len: usize, stub_at: usize, jump: bool) -> Option<Vec<u8>> {
    let rel = i32::try_from(stub_at as i64 - (at as i64 + 5)).ok()?;
    let mut code = vec![0x90; len];
    code[0] = if jump { 0xe9 } else { 0xe8 };
    code[1..5].copy_from_slice(&rel.to_le_bytes());
    Some(code)
}

fn say(line: &str) {
    println!("[INFO] title fix: {line}");
    crate::crash::log_line(&format!("title fix: {line}"));
}

/// Installs the guards in the title image mapped at `base` (`size` bytes),
/// before any title code runs.
pub fn install(base: usize, size: usize) {
    if crate::envx::var("STRATA_DEAD_OBJECT_GUARD").is_ok_and(|v| v.trim() == "0") {
        say("dead-object guard off (STRATA_DEAD_OBJECT_GUARD=0)");
        return;
    }
    if CAVE + CAVE_LEN > size
        || CAVE2 + CAVE2_LEN > size
        || SITES.iter().any(|s| s.at + s.old.len() > size)
    {
        return;
    }
    let read = |at: usize, len: usize| -> &[u8] {
        // SAFETY: inside the mapped image (checked above); readable.
        unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }
    };
    if read(CAVE, CAVE_LEN).iter().any(|&b| b != 0xcc)
        || read(CAVE2, CAVE2_LEN).iter().any(|&b| b != 0x00)
        || SITES.iter().any(|s| read(s.at, s.old.len()) != s.old)
    {
        say("dead-object guard not installed: the title's code is not the known build's");
        return;
    }
    let mut offset = 0;
    let mut offset2 = 0;
    let mut placed = Vec::new();
    for s in &SITES {
        let (stub_at, expected_fill) = if offset + s.stub.len() <= CAVE_LEN {
            let at = CAVE + offset;
            offset += s.stub.len();
            (at, 0xccu8)
        } else if offset2 + s.stub.len() <= CAVE2_LEN {
            let at = CAVE2 + offset2;
            offset2 += s.stub.len();
            (at, 0x00u8)
        } else {
            continue;
        };
        let Some(code) = site_code(base + s.at, s.old.len(), base + stub_at, s.jump) else {
            continue;
        };
        let mut stub = s.stub.to_vec();
        if let Some((field, to)) = s.back {
            let Some(rel) = rel32(base + stub_at + field, base + to) else {
                continue;
            };
            stub[field..field + 4].copy_from_slice(&rel);
        }
        let expected = vec![expected_fill; stub.len()];
        // SAFETY: inside the mapped image, bytes compared above; no title
        // code runs yet. The stub first, then the call to it.
        let ok = unsafe {
            crate::patch::write_code((base + stub_at) as *mut u8, &expected, &stub)
                == crate::patch::PatchResult::Applied
                && crate::patch::write_code((base + s.at) as *mut u8, s.old, &code)
                    == crate::patch::PatchResult::Applied
        };
        if ok {
            placed.push(s.name);
        }
    }
    say(&format!(
        "dead-object guard (MiniXS crashguard): installed at {} of {} sites: {}",
        placed.len(),
        SITES.len(),
        placed.join(", ")
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stubs_fit_the_cave_and_end_in_a_return() {
        assert!(SITES.iter().map(|s| s.stub.len()).sum::<usize>() <= CAVE_LEN + CAVE2_LEN);
        for s in &SITES {
            assert!(s.old.len() >= 5, "{}", s.name);
            assert_eq!(s.stub.last(), Some(&0xc3), "{}", s.name);
        }
    }

    #[test]
    fn relocation_guard_preserves_the_original_zero_test() {
        let site = &SITES[6];
        let stub = site.stub;
        assert_eq!(&stub[..3], &[0x81, 0x78, 0x0c]);
        assert_eq!(&stub[3..7], &0x55aa_aaaau32.to_le_bytes());
        assert_eq!(stub[7], 0x74);
        assert_eq!(9 + usize::from(stub[8]), stub.len() - 1);
        assert_eq!(&stub[9..14], site.old);
        assert_eq!(site.at + site.old.len(), 0x04da_6381);
    }

    #[test]
    fn missing_flags_resume_at_the_mask_store() {
        let site = &SITES[5];
        let stub = site.stub;
        assert_eq!(&stub[..3], &site.old[..3]);
        assert_eq!(&stub[8..12], &site.old[3..]);
        assert_eq!(stub[12], 0xc3);
        assert_eq!(8 + usize::from(stub[7]), 13);
        assert_eq!(&stub[13..16], &[0x45, 0x31, 0xe4]);
        let skip = u32::from_le_bytes(stub[20..24].try_into().unwrap());
        assert_eq!(site.at + 5 + skip as usize, 0x0052_31b5);
    }

    #[test]
    fn a_site_calls_its_stub_and_pads_with_nops() {
        let code = site_code(0x1000, 10, 0x2000, false).unwrap();
        assert_eq!(code[0], 0xe8);
        assert_eq!(
            i32::from_le_bytes(code[1..5].try_into().unwrap()),
            0x2000 - 0x1005
        );
        assert!(code[5..].iter().all(|&b| b == 0x90));
        assert!(site_code(0, 5, 0x1_0000_0000, false).is_none());
        assert_eq!(site_code(0x1000, 5, 0x2000, true).unwrap()[0], 0xe9);
    }

    #[test]
    fn the_delete_stub_skips_to_its_return_on_a_null_vtable() {
        let stub = SITES[2].stub;
        // jz's displacement lands on the final `ret`.
        let jz = stub.iter().position(|&b| b == 0x74).unwrap();
        assert_eq!(jz + 2 + stub[jz + 1] as usize, stub.len() - 1);
    }

    #[test]
    fn the_unpack_stub_skips_past_its_jump_back_on_null() {
        let s = &SITES[3];
        let (field, _) = s.back.unwrap();
        // jnz (no user address) and jz (null) land right after the rel32
        // of the jump back.
        assert_eq!(s.stub[7], 0x75);
        assert_eq!(9 + s.stub[8] as usize, field + 4);
        assert_eq!(s.stub[12], 0x74);
        assert_eq!(14 + s.stub[13] as usize, field + 4);
        assert_eq!(s.stub[field - 1], 0xe9);
        // The stub replays the five entry bytes it replaces.
        assert_eq!(&s.stub[14..19], s.old);
    }
}
