use crate::jobs::image::{base, call, fetch, over, place, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

const COUNT: usize = 0x909_08ac;
const MEMBERS: usize = 0x909_08b0;
const TURNS: usize = 0x909_0788;
const POOL: usize = 0xabb_e2e8;

const LINKS: usize = 0x172;
const LINKED: usize = 0x178;
const MARKS: usize = 0x1f8;
const FLAGS: usize = 0x204;
const FAR: usize = 16;

type Gather = unsafe extern "win64" fn();
type Find = unsafe extern "win64" fn(u32) -> usize;
type Awake = unsafe extern "win64" fn(usize) -> u8;
type Enlist = unsafe extern "win64" fn(usize);

struct Functions {
    gather: Gather,
    find: Find,
    enlist: Enlist,
}

static TITLE: OnceLock<Functions> = OnceLock::new();
static WATCH: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn gather() {
    let title = TITLE.get().unwrap();
    unsafe {
        let count = read::<u32>(base() + COUNT) as usize;
        let member = |at: usize| read::<usize>(base() + MEMBERS + 8 * at);
        for at in 0..count + FAR {
            if at < count {
                let member = member(at);
                fetch(member + LINKS);
                fetch(member + MARKS);
                fetch(member + FLAGS);
            }
            if at >= FAR {
                let member = member(at - FAR);
                for link in 0..usize::from(read::<u16>(member + LINKS)) {
                    let linked: usize = read(member + LINKED + 8 * link);
                    fetch(linked + LINKS);
                    fetch(linked + MARKS);
                }
            }
        }
        (title.gather)();
    }
}

unsafe extern "win64" fn watch(list: *const u8) {
    unsafe {
        let title = TITLE.get().unwrap();
        let turns = &*((base() + TURNS) as *const AtomicI32);
        let list = list.addr();
        let count = i32::from(read::<u16>(list + 8));
        let pool: usize = read(base() + POOL);
        loop {
            let at = turns.fetch_add(1, Ordering::SeqCst);
            if at >= count {
                return;
            }
            let slot: u16 = read(read::<usize>(list) + 2 * at as usize);
            let used: u32 = read(read::<usize>(pool + 0x28) + 4 * usize::from(slot));
            if !used & read::<u32>(pool + 0x30) != 0 {
                continue;
            }
            let items: usize = read(pool);
            if items == 0 {
                continue;
            }
            let entity = items + u32::from(slot).wrapping_mul(read(pool + 8)) as usize;
            let body = (title.find)(read(entity + 0x9c));
            if body == 0 || read::<u8>(entity + 0x37) & 1 != 0 || read::<u8>(entity + 0xe8) & 1 != 0
            {
                continue;
            }
            let awake = read::<usize>(read::<usize>(body) + 0x28);
            if std::mem::transmute::<usize, Awake>(awake)(body) == 0
                || read::<u8>(body + FLAGS) & 4 != 0
            {
                continue;
            }
            (title.enlist)((title.find)(read(entity + 0x9c)));
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let gathers = unchanged(
        0x4ed_2a00,
        0x4ed_2e6d,
        "904f0d8a94a1e19e7063ec9a8257e3d74c27435b2afbeaf46a20102f841b7734",
    ) && unchanged(
        0x4ed_3070,
        0x4ed_3136,
        "3ef8b0399d1ed48c22effedc472272a8db751170cefede008a2684d38a0cf433",
    );
    let watches = unchanged(
        0x4b_5120,
        0x4b_521a,
        "00bce0c3a430de1fec6481d23a16b76e4be31bbf26d4ad83166dbd18eb137119",
    );
    if !gathers && !watches {
        crate::log::warn!("body: keeping the title's groups, instructions differ");
        return Ok(());
    }
    let base = base();
    let functions = unsafe {
        Functions {
            gather: std::mem::transmute::<usize, Gather>(base + 0x4ed_2a00),
            find: std::mem::transmute::<usize, Find>(base + 0x50b_b780),
            enlist: std::mem::transmute::<usize, Enlist>(base + 0x4ec_d210),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    if gathers {
        place(
            "groups",
            &[],
            &[call(
                "groups",
                0xa1_63aa,
                0x4ed_2a00,
                gather as *const () as usize,
            )],
        )?;
    }
    if watches {
        over(
            "watched bodies",
            0x4b_5120,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            &[],
            watch as *const () as usize,
            &WATCH,
        );
    }
    Ok(())
}
