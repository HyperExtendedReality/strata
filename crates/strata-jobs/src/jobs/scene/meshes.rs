use super::strays::{self, meshed as peek};
use crate::jobs::image::{Code, base, fetch, fetch_owned, place, read, same, title};
use crate::jobs::prepare::together;
use crate::patching::replace::{Call, ReplaceError};

type Build = unsafe extern "win64" fn(*mut u8, u32, u32);

const ACTOR: [usize; 9] = [0x00, 0xc0, 0x125, 0x138, 0x220, 0x260, 0x2c0, 0x300, 0x33f];
const LEVELS: usize = 4;

fn prepare(view: usize, lists: usize, first: u32, end: u32) {
    let kind = peek(view + 0x184) & 0xffff_ffff;
    let list = peek(lists + kind * 16 + 8);
    let actors = || {
        (first..end)
            .map(|i| peek(list + i as usize * 16))
            .filter(|&actor| actor != 0)
    };
    for actor in actors() {
        for line in ACTOR {
            fetch(actor + line);
        }
        fetch_owned(actor + 0x2b0);
    }
    if !strays::MESHES.deep() {
        return;
    }
    for actor in actors() {
        let shape = peek(actor + 8);
        fetch(shape.wrapping_add(0x10));
        fetch(shape.wrapping_add(0x50 + 8 * LEVELS));
        fetch(peek(actor + 0x298));
    }
    let levels = |actor| {
        let shape = peek(actor + 8);
        (0..LEVELS)
            .filter(move |_| shape != 0)
            .map(move |level| peek(shape + 0x50 + level * 8))
            .filter(|&meshes| meshes != 0)
    };
    for actor in actors() {
        levels(actor).for_each(fetch);
        let shape = peek(actor + 8);
        if shape != 0 {
            fetch(peek(shape + 0x10));
        }
    }
    for actor in actors() {
        levels(actor)
            .filter(|meshes| peek(meshes + 8) & 0xffff != 0)
            .for_each(|meshes| fetch(peek(meshes)));
    }
}

unsafe fn build<const LISTS: usize, const ORIGINAL: usize>(view: *mut u8, first: u32, end: u32) {
    unsafe {
        let base = base();
        if end > first && end - first <= 64 {
            strays::MESHES.follow();
            prepare(view.addr(), base + LISTS, first, end);
        }
        together(read(view.addr() + 0x150), || {
            title::<Build>(ORIGINAL)(view, first, end);
        });
    }
}

unsafe extern "win64" fn whole(view: *mut u8, first: u32, end: u32) {
    unsafe { build::<0x856_3b88, 0x4eb_1340>(view, first, end) }
}

unsafe extern "win64" fn merged(view: *mut u8, first: u32, end: u32) {
    unsafe { build::<0x765_0630, 0x556_3920>(view, first, end) }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            0x25d7f80,
            0x25d7fbc,
            "53b633bb928130474d542490d92ada0693c50ce61cb8ff7c0064627083e60e79",
        ),
        Code(
            0x25d7fc0,
            0x25d7ffc,
            "f7c8405c1b7ae9810baa94fb94e9bd5a12d44c35e351dbcbf595a23faf2ff2d7",
        ),
        Code(
            0x4eb1340,
            0x4eb1450,
            "cb3e2ea15fd1d30292b83c5d5763ba5eff6572038f0236e6637fc0085c75d119",
        ),
    ];
    if same("object meshes", &code) {
        place(
            "object meshes",
            &[],
            &[
                Call {
                    name: "scene_meshes",
                    at: base() + 0x25d_7fa3,
                    expected: [0xe8, 0x98, 0x93, 0x8d, 0x02],
                    with: whole as *const () as usize,
                },
                Call {
                    name: "scene_merged_meshes",
                    at: base() + 0x25d_7fe3,
                    expected: [0xe8, 0x38, 0xb9, 0xf8, 0x02],
                    with: merged as *const () as usize,
                },
            ],
        )?;
    }
    Ok(())
}
