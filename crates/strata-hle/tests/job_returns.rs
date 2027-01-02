//! Records the title gives back come back: put on its lists by its own code, with
//! Strata's engine changes in place, and taken off by the native job. Nothing else
//! of the title runs.
#![cfg(all(windows, target_arch = "x86_64"))]

use std::collections::HashSet;

/// Which frame is being filled, and how many entries its lists have.
const SIDE: usize = 0x8fc_0170;
const MIXED: (usize, usize) = (0x8fc_0174, 0x8f7_1f48);
const SAME: (usize, usize) = (0x8fc_0178, 0x8fc_0168);
const POOLS: usize = 0x8f2_3608;
const NO_ITEM: u64 = 0x1_ffff;

/// A pool as the title lays it out, every item of it in use.
#[repr(C)]
struct Pool {
    marks: *mut u8,
    _8: usize,
    items: *mut u8,
    head: u64,
    size: u32,
}

#[test]
#[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE pointing at the retail image"]
fn what_the_title_gives_back_is_free_again() {
    let path = std::env::var_os("STRATA_TITLE_OPT_TEST_IMAGE").expect("retail image path");
    let options = strata_hle::title::LoadOptions {
        unimplemented: Default::default(),
        search_dir: None,
        mounts: Vec::new(),
        title_data_root: None,
        crash_reporter: None,
    };
    let title = match strata_hle::title::load_title(path.as_ref(), &options) {
        Ok(title) => title,
        Err(e) => panic!("{e}"),
    };
    let base = title.main.base();
    strata_hle::title_fixes::apply(base, title.main.image.size);

    // More than the title's own lists have room for, as a frame of a crowd may give back.
    const ITEMS: usize = 60_000;
    const SIZE: usize = 48;
    for side in 0..2u32 {
        // Kind 56 has a list of its own; 9 shares the other one.
        for (kind, given) in [(56usize, 45_000u32), (9, 30_000)] {
            let mut marks = vec![1u8; ITEMS];
            let mut items = vec![0u8; ITEMS * SIZE];
            let mut pool = Pool {
                marks: marks.as_mut_ptr(),
                _8: 0,
                items: items.as_mut_ptr(),
                head: NO_ITEM,
                size: SIZE as u32,
            };
            // SAFETY: the title's own globals, with none of its threads running; its two
            // functions put an index on a list and touch nothing else.
            unsafe {
                let word = |at: usize| (base + at) as *mut u32;
                ((base + POOLS + kind * 8) as *mut *mut Pool).write(&raw mut pool);
                word(SIDE).write(side);
                for (filling, counts) in [MIXED, SAME] {
                    word(filling).write(0);
                    word(counts + 4 * side as usize).write(0);
                }
                let same: unsafe extern "win64" fn(u32) = std::mem::transmute(base + 0xb_4480);
                let mixed: unsafe extern "win64" fn(u8, u32) = std::mem::transmute(base + 0xb_44b0);
                for i in 0..given {
                    match kind {
                        56 => same(i * 4 / 3),
                        _ => mixed(kind as u8, i * 2),
                    }
                }
                // As the title does when the next frame begins.
                for (filling, counts) in [MIXED, SAME] {
                    word(counts + 4 * side as usize).write(word(filling).read());
                }
                word(SIDE).write(side ^ 1);
                strata_jobs::return_records();
                let head = (&raw const pool.head).read_volatile();
                let mut at = head & NO_ITEM;
                let mut free = HashSet::new();
                while at != NO_ITEM {
                    assert!(free.insert(at), "{at} is free twice");
                    at = u64::from((pool.items.add(at as usize * SIZE) as *const u32).read());
                }
                let wanted: HashSet<u64> = (0..u64::from(given))
                    .map(|i| if kind == 56 { i * 4 / 3 } else { i * 2 })
                    .collect();
                assert_eq!(free.len(), given as usize, "side {side}, kind {kind}");
                assert_eq!(free, wanted);
                assert_eq!(head >> 34, u64::from(given), "free items counted");
                let used = (0..ITEMS).filter(|&i| pool.marks.add(i).read() & 1 == 1);
                assert_eq!(used.count(), ITEMS - given as usize);
            }
        }
    }
}
