//! The part list's four windows run as code, in a copy of the list made around
//! them: at the title's distances, with short work of our own between.

use std::cell::RefCell;

use super::patched::{Page, patched};

/// Where the title's function starts.
const START: usize = 0x545_9260;
const WINDOWS: [&str; 4] = [
    "part_list_start",
    "part_list_count",
    "part_list_finish",
    "part_list_again",
];
const RECORD: usize = 160;

/// The title's list: records, count, capacity.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct List {
    records: usize,
    count: u16,
    capacity: u16,
}

thread_local! {
    /// The storage the title's allocator gives, with its size.
    static STORAGE: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    /// The count another thread would read: at the allocation, after each record.
    static SEEN: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

/// The title's allocation, `(alignment, bytes)`.
extern "system" fn allocate(alignment: usize, bytes: usize, list: *const List) -> usize {
    assert_eq!(alignment, 8);
    look(list);
    STORAGE.with_borrow_mut(|storage| {
        *storage = vec![0; bytes / 8];
        storage.as_ptr() as usize
    })
}

extern "system" fn look(list: *const List) {
    // SAFETY: the test's list, written by this thread only.
    let count = unsafe { (&raw const (*list).count).read_volatile() };
    SEEN.with_borrow_mut(|seen| seen.push(count));
}

/// `call [address]` of a function of ours.
fn call(address: usize) -> Vec<u8> {
    [
        &[0x48, 0xB8][..],
        &(address as u64).to_le_bytes(),
        &[0xFF, 0xD0],
    ]
    .concat()
}

/// The copy `(to, from)` with the windows of the title, or ours.
fn copy(ours: bool) -> Page {
    let head = [
        0x53, 0x56, 0x57, 0x41, 0x56, // push rbx, rsi, rdi, r14
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h
        0x48, 0x89, 0xCB, 0x48, 0x89, 0xD7, // mov rbx, rcx; mov rdi, rdx
        0x0F, 0xB7, 0x49, 0x08, 0x0F, 0xB7, 0x42,
        0x08, // movzx ecx, [rcx+8]; movzx eax, [rdx+8]
        0x66, 0x39, 0xC1, // cmp cx, ax
        0x0F, 0x84, 0x99, 0x01, 0, 0, // je 1b9h
    ];
    // rax: 32 times the count. Then the list's address.
    let allocation = [
        &[0x48, 0x8D, 0x14, 0x80, 0x49, 0x89, 0xD8][..], // lea rdx, [rax+rax*4]; mov r8, rbx
        &call(allocate as *const () as usize),
        &[0x48, 0x89, 0xC6, 0x48, 0x89, 0x33], // mov rsi, rax; mov [rbx], rsi
    ]
    .concat();
    // cx: the count, tested.
    let begin = [
        0x0F, 0x84, 0x31, 0x01, 0, 0, // je 1aah
        0x48, 0x8B, 0x07, // mov rax, [rdi]
        0x48, 0x69, 0xC9, 0xA0, 0, 0, 0, // imul rcx, rcx, 0a0h
        0x48, 0x01, 0xC1, 0x31, 0xD2, // add rcx, rax; xor edx, edx
    ];
    let first = [
        0x4C, 0x8D, 0x8C, 0x10, 0xA0, 0, 0, 0, // lea r9, [rax+rdx+0a0h]
        0x4C, 0x8B, 0x04, 0x10, 0x4C, 0x89, 0x04,
        0x16, // mov r8, [rax+rdx]; mov [rsi+rdx], r8
    ];
    let last = [
        &[0x4C, 0x8B, 0x84, 0x10, 0x90, 0, 0, 0][..], // mov r8, [rax+rdx+90h]
        &[0x4C, 0x89, 0x84, 0x16, 0x90, 0, 0, 0],     // mov [rsi+rdx+90h], r8
        &[0x50, 0x51, 0x52, 0x41, 0x51],              // push rax, rcx, rdx, r9
        &[0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD9],  // sub rsp, 20h; mov rcx, rbx
        &call(look as *const () as usize),
        &[0x48, 0x83, 0xC4, 0x20, 0x41, 0x59, 0x5A, 0x59, 0x58], // add rsp, 20h; pop them
        &[0x48, 0x81, 0xC2, 0xA0, 0, 0, 0, 0x49, 0x39, 0xC9],    // add rdx, 0a0h; cmp r9, rcx
    ]
    .concat();
    let end = [0x48, 0x83, 0xC4, 0x28, 0x41, 0x5E, 0x5F, 0x5E, 0x5B, 0xC3];
    let same = [0x48, 0x8B, 0x33, 0xE9, 0xAF, 0xFE, 0xFF, 0xFF]; // mov rsi, [rbx]; jmp to `test cx, cx`
    let empty = [0x48, 0xC7, 0x03, 0, 0, 0, 0, 0xEB, 0xE0]; // mov qword [rbx], 0; jmp 1aah
    let windows = WINDOWS.map(|name| {
        let (rva, title, to) = patched(name);
        (rva - START, if ours { to } else { title })
    });
    let own: [(usize, &[u8]); 8] = [
        (0, &head),
        (0x3E, &allocation),
        (0x73, &begin),
        (0x91, &first),
        (0xFC, &last),
        (0x1AA, &end),
        (0x1B9, &same),
        (0x1C1, &empty),
    ];
    let idle = [0x90; 0x1CA];
    let mut pieces: Vec<(usize, &[u8])> = vec![(0, &idle)];
    pieces.extend(own);
    pieces.extend(windows.iter().map(|(at, code)| (*at, &code[..])));
    Page::new(&pieces)
}

/// Records of which every word that is copied says where it stood.
fn records(count: usize) -> Vec<u64> {
    (0..count * RECORD / 8)
        .map(|word| 0x1122_3344_5566_0000 + word as u64)
        .collect()
}

/// The list after the copy of `records` over `to`, and the counts seen.
fn run(ours: bool, mut to: List, records: &[u64]) -> (List, Vec<u16>) {
    let page = copy(ours);
    let count = (records.len() * 8 / RECORD) as u16;
    let from = List {
        records: records.as_ptr() as usize,
        count,
        capacity: count,
    };
    SEEN.take();
    // SAFETY: the page's own code on lists of our own; it keeps the registers
    // a function must.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(*mut List, *const List)>(page.0)(
            &raw mut to,
            &raw const from,
        )
    };
    (to, SEEN.take())
}

/// The three words of each record that the copy above moves.
fn moved(records: &[u64]) -> Vec<[u64; 3]> {
    records
        .chunks(RECORD / 8)
        .map(|record| [record[0], record[0x78 / 8], record[0x90 / 8]])
        .collect()
}

const NONE: List = List {
    records: 0,
    count: 0,
    capacity: 0,
};

#[test]
fn a_part_list_is_counted_when_it_is_whole() {
    for old in [
        NONE,
        List {
            records: 0xDEAD_0000,
            count: 2,
            capacity: 2,
        },
    ] {
        for count in [1, 3, 7] {
            let source = records(count);
            for ours in [false, true] {
                let (list, seen) = run(ours, old, &source);
                let storage = STORAGE.take();
                assert_eq!(
                    list,
                    List {
                        records: storage.as_ptr() as usize,
                        count: count as u16,
                        capacity: count as u16
                    }
                );
                assert_eq!(moved(&storage), moved(&source));
                // The title counts records before there is a list to read.
                let shown = if ours { 0 } else { count as u16 };
                assert_eq!(seen, vec![shown; count + 1], "ours: {ours}");
            }
        }
    }
}

#[test]
fn a_part_list_of_the_same_or_no_length_is_left_as_the_title_does() {
    for ours in [false, true] {
        let source = records(4);
        let mut held = vec![0u64; source.len()];
        let old = List {
            records: held.as_mut_ptr() as usize,
            count: 4,
            capacity: 9,
        };
        let (list, seen) = run(ours, old, &source);
        assert_eq!((list, seen), (old, vec![4; 4]), "written in place");
        assert_eq!(moved(&held), moved(&source));

        let (list, seen) = run(ours, old, &[]);
        assert_eq!((list, seen), (NONE, vec![]));
    }
}
