use super::{Trust, assets};
use crate::jobs::image::{Code, base, entry, place, read, same};
use crate::patching::replace::ReplaceError;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static TRUST: Trust = Trust::new("object materials");

const ROWS: usize = 512;
const NAME: u32 = 0x6863_ee2e;
const FIND: usize = 0x1d_7580;
const ASK: usize = 0x8_f918;
const TOLD: usize = 0x8_f962;

#[repr(align(64))]
struct Row([AtomicU64; 8]);

static KNOWN: [Row; ROWS] = [const { Row([const { AtomicU64::new(0) }; 8]) }; ROWS];
static DONE: AtomicUsize = AtomicUsize::new(0);

type Find = unsafe extern "win64" fn(usize, u32, u32) -> u32;

unsafe fn find(shape: usize) -> bool {
    unsafe {
        let materials = read::<usize>(shape + 0x10);
        if materials == 0 {
            return false;
        }
        let find = std::mem::transmute::<usize, Find>(base() + FIND);
        let count = u32::from(read::<u16>(materials + 0x18));
        find(read(materials + 0x10), count, NAME) & 0xff != 0
    }
}

#[cold]
unsafe fn learn(row: &Row, seal: u64, shape: usize) -> bool {
    let found = unsafe { find(shape) };
    let held = |known: &AtomicU64| known.load(Ordering::Relaxed);
    let to = row
        .0
        .iter()
        .find(|known| held(known) >> 28 == seal >> 28)
        .or_else(|| row.0.iter().find(|known| held(known) == 0))
        .unwrap_or(&row.0[(assets::spread(seal) >> 40) as usize % 8]);
    to.store(seal | u64::from(found), Ordering::Relaxed);
    found
}

unsafe extern "win64" fn wears(actor: usize) -> u32 {
    unsafe {
        let shape = read::<usize>(actor + 8);
        if shape == 0 {
            return 0;
        }
        let Some(seal) = assets::seal(shape).filter(|_| TRUST.holds()) else {
            return u32::from(find(shape));
        };
        let row = &KNOWN[(assets::spread(seal) >> 55) as usize];
        let known = row
            .0
            .iter()
            .map(|known| known.load(Ordering::Relaxed))
            .find(|known| known & !1 == seal);
        let Some(known) = known else {
            return u32::from(learn(row, seal, shape));
        };
        let found = known & 1 != 0;
        if TRUST.sampled() && find(shape) != found {
            TRUST.differs(shape);
            return u32::from(!found);
        }
        u32::from(found)
    }
}

#[unsafe(naked)]
unsafe extern "win64" fn ask() {
    core::arch::naked_asm!(
        "mov rcx, rdi",
        "call {wears}",
        "mov edx, eax",
        "jmp qword ptr [rip + {done}]",
        wears = sym wears,
        done = sym DONE,
    );
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            ASK,
            0x8_f938,
            "87355e34af741f0667fd62ab93e28f9b31ed1fbea4312b567b2cac3a8b834c74",
        ),
        Code(
            0x8_f93d,
            0x8_f941,
            "73b61bf896399f4e9306de576dce7b23c2f7f7ee932eb1d2b7ee5d0a4e869847",
        ),
        Code(
            FIND,
            0x1d_75de,
            "770e6ec8d67f839dfb1905483d1a011d4e77673dc392eb389eb0c5008d843734",
        ),
        Code(
            0x4d9_dee0,
            0x4d9_df0f,
            "2a2b56f02154c07e4be99f26901e7063d86bf6ed8dc6976272df930235c150ec",
        ),
        Code(
            0x4d9_df10,
            0x4d9_df2c,
            "a4be6dd8ef1712f699ffab193081e651ad0551463d72d8c6f8323cc40d128229",
        ),
    ];
    if !same("object materials", &code) {
        return Ok(());
    }
    DONE.store(base() + TOLD, Ordering::Release);
    place(
        "object materials",
        &[entry(
            "object_materials",
            ASK,
            &[0x48, 0x8b, 0x47, 0x08, 0x48, 0x85, 0xc0],
            ask as *const () as usize,
        )],
        &[],
    )?;
    Ok(())
}
