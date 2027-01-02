use crate::jobs::alone::slack;
use crate::jobs::image::{base, call, fetch, place, read, title, unchanged};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_ET0, _mm_prefetch};
use std::cell::Cell;

const END: usize = 0x9e4_e9e0;
const HEAD: usize = 0x10;
const TAKEN: u64 = 1 << 16;
const LEAD: u32 = 6;
const STEPS: u32 = 2;

thread_local! {
    static FRONT: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
}

fn size(head: u64) -> usize {
    (head >> 16) as usize & 0xffff_ffff_fff0
}

unsafe extern "win64" fn compact(budget: i32) {
    FRONT.set((0, 0));
    let sweep = || unsafe { title::<extern "win64" fn(i32)>(0x4f8_7510)(budget) };
    unsafe { slack::compact(sweep) };
}

unsafe extern "win64" fn moved(block: usize, by: isize) {
    let base = base();
    unsafe {
        let end = read::<usize>(base + END);
        let gap = block + size(read(block - HEAD));
        let next = gap + size(read(gap)) + HEAD;
        let (mut front, mut lead) = match FRONT.get() {
            (front, lead) if front > next => (front, lead.saturating_sub(1)),
            _ => (next, 0),
        };
        for _ in 0..STEPS {
            if lead == LEAD || front >= end {
                break;
            }
            let head = read::<u64>(front);
            if head & TAKEN != 0 {
                _mm_prefetch::<_MM_HINT_ET0>(read::<usize>(front + HEAD) as *const i8);
                lead += 1;
            }
            front += size(head) + HEAD;
            fetch(front);
        }
        FRONT.set((front, lead));
        title::<extern "win64" fn(usize, isize)>(0x4f8_7700)(block, by);
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x4f8_7510,
        0x4f8_76fa,
        "281afcbf60222c86c536499d84ad763dd0fa82b615e4443fad2a2eb0d39de3d5",
    ) && unchanged(
        0x4f8_7700,
        0x4f8_78e2,
        "a778b31dbac891abc98e7e1eb6880d4141a1d3b5a0121c88ac7018fa2a354779",
    );
    if !same {
        crate::log::warn!("chores: another heap compaction, keeping it");
        return Ok(());
    }
    let calls = [
        call(
            "heap_compaction",
            0x47a_e0cd,
            0x4f8_7510,
            compact as *const () as usize,
        ),
        call(
            "heap_compaction",
            0x4f8_766a,
            0x4f8_7700,
            moved as *const () as usize,
        ),
    ];
    place("heap_compaction", &[], &calls)?;
    Ok(())
}
