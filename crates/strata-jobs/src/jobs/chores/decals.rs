use super::pace::Pace;
use crate::jobs::fan::hands;
use crate::jobs::image::{call, place, read, title, unchanged};
use crate::patching::replace::ReplaceError;
use std::cell::RefCell;
use std::ops::Range;

static PACE: Pace = Pace::new(4_000);

const KINDS: usize = 4;
const BONE: u8 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct Extras {
    rows: usize,
    next: u32,
    _pad: u32,
}

type Shared = [Extras; KINDS];
type Fill = unsafe extern "win64" fn(*mut u8, usize, *mut Shared) -> usize;
type Bound = unsafe extern "win64" fn(*mut u8, usize, u32, *const [f32; 4]) -> usize;

#[derive(Clone, Copy)]
struct Shot {
    record: usize,
    decal: usize,
    bounds: usize,
    index: u32,
    before: [u32; KINDS],
}

struct Held {
    shots: Vec<Shot>,
    used: [u32; KINDS],
    shared: *mut Shared,
    camera: [f32; 4],
}

thread_local! {
    static HELD: RefCell<Held> = const {
        RefCell::new(Held {
            shots: Vec::new(),
            used: [0; KINDS],
            shared: std::ptr::null_mut(),
            camera: [0.0; 4],
        })
    };
}

unsafe fn needs(decal: usize) -> [bool; KINDS] {
    unsafe {
        let style = read::<usize>(decal + 0x10);
        let owner = read::<usize>(decal);
        [
            read::<usize>(style + 0x20) != 0,
            read::<u8>(decal + 0x259) & 2 != 0,
            read::<usize>(style + 0x10) != 0,
            owner != 0 && read::<u8>(owner) == BONE && read::<usize>(owner + 8) != 0,
        ]
    }
}

unsafe extern "win64" fn fill(record: *mut u8, decal: usize, shared: *mut Shared) -> usize {
    unsafe {
        let holding = |held: &Held| !held.shots.is_empty() || hands() > 1;
        if HELD.with_borrow(holding) {
            return HELD.with_borrow_mut(|held| {
                held.shared = shared;
                held.shots.push(Shot {
                    record: record.addr(),
                    decal,
                    bounds: 0,
                    index: 0,
                    before: held.used,
                });
                for (used, need) in held.used.iter_mut().zip(needs(decal)) {
                    *used += u32::from(need);
                }
                0
            });
        }
        title::<Fill>(0x4fe_7080)(record, decal, shared)
    }
}

unsafe extern "win64" fn bound(
    bounds: *mut u8,
    decal: usize,
    index: u32,
    camera: *const [f32; 4],
) -> usize {
    unsafe {
        let kept = HELD.with_borrow_mut(|held| match held.shots.last_mut() {
            Some(shot) if shot.bounds == 0 && shot.decal == decal => {
                shot.bounds = bounds.addr();
                shot.index = index;
                held.camera = camera.read_unaligned();
                true
            }
            _ => false,
        });
        match kept {
            true => 0,
            false => title::<Bound>(0x4f5_6950)(bounds, decal, index, camera),
        }
    }
}

#[repr(align(16))]
struct Aligned<T>(T);

struct Batch<'a> {
    shots: &'a [Shot],
    first: Shared,
    camera: [f32; 4],
}

impl Batch<'_> {
    unsafe fn part(&self, range: Range<usize>) {
        unsafe {
            let fill = title::<Fill>(0x4fe_7080);
            let bound = title::<Bound>(0x4f5_6950);
            let shots = &self.shots[range];
            let mut shared = Aligned(self.first);
            for (extras, before) in shared.0.iter_mut().zip(shots[0].before) {
                extras.next += before;
            }
            for shot in shots {
                fill(shot.record as *mut u8, shot.decal, &mut shared.0);
                let camera = Aligned(self.camera);
                bound(shot.bounds as *mut u8, shot.decal, shot.index, &camera.0);
            }
        }
    }
}

unsafe extern "win64" fn close(map: *mut u8) -> usize {
    unsafe {
        HELD.with_borrow_mut(|held| {
            if !held.shots.is_empty() {
                let batch = Batch {
                    shots: &held.shots,
                    first: held.shared.read_unaligned(),
                    camera: held.camera,
                };
                PACE.run(batch.shots.len(), &|range| batch.part(range));
                for (kind, used) in held.used.iter_mut().enumerate() {
                    (*held.shared)[kind].next += *used;
                    *used = 0;
                }
                held.shots.clear();
            }
        });
        title::<unsafe extern "win64" fn(*mut u8) -> usize>(0x4e8_abd0)(map)
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x39d_9bb0,
        0x39d_a3b1,
        "85c1e0111c6529639916d5f7f5578f4f345a8c07c4d7e574a6ee9d20e9daf30b",
    ) && unchanged(
        0x4fe_7080,
        0x4fe_86ec,
        "a9de510d932a6280096cf5a6dbc3a49296c30b3c654ff616207dd17e818ace69",
    ) && unchanged(
        0x4f5_6950,
        0x4f5_6f84,
        "254f533842c01e548ce9c0da14454f69358174d85876d44430fcd3b265b0bf55",
    );
    if !same {
        crate::log::warn!("chores: another decal job, keeping it");
        return Ok(());
    }
    let (fill, bound, close) = (
        fill as *const () as usize,
        bound as *const () as usize,
        close as *const () as usize,
    );
    let calls = [
        call("decal_records", 0x39d_a200, 0x4fe_7080, fill),
        call("decal_records", 0x39d_a25b, 0x4fe_7080, fill),
        call("decal_records", 0x39d_a331, 0x4fe_7080, fill),
        call("decal_records", 0x39d_a22f, 0x4f5_6950, bound),
        call("decal_records", 0x39d_a28a, 0x4f5_6950, bound),
        call("decal_records", 0x39d_a360, 0x4f5_6950, bound),
        call("decal_records", 0x39d_a394, 0x4e8_abd0, close),
    ];
    place("decal_records", &[], &calls)?;
    Ok(())
}
