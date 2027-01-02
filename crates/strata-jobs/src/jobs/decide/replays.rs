use crate::jobs::image::{over, unchanged};
use std::sync::atomic::{AtomicUsize, Ordering};

type Replay = unsafe extern "win64" fn(*mut u8, *const Values);

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct Values {
    lookup: usize,
    memory: *const u8,
    digest: [u64; 2],
    keys: u32,
    count: u16,
    used: u16,
    room: u16,
}

#[repr(C)]
struct Value {
    owner: u64,
    key: u32,
    serial: u16,
    size: u8,
    kind: u8,
}

const _: () = {
    assert!(std::mem::offset_of!(Values, count) == 0x24);
    assert!(std::mem::offset_of!(Values, room) == 0x28);
    assert!(std::mem::offset_of!(Value, kind) == 0xf);
};

unsafe fn empty(values: *const Values) -> bool {
    unsafe {
        let start = usize::from((*values).room).wrapping_sub(usize::from((*values).used));
        let mut value = (*values).memory.wrapping_add(start).cast::<Value>();
        for _ in 0..(*values).count {
            if (*value).kind != 0 {
                return false;
            }
            value = value.byte_add(usize::from((*value).size));
        }
        true
    }
}

unsafe extern "win64" fn replay(target: *mut u8, values: *const Values) {
    unsafe {
        if empty(values) {
            return;
        }
        std::mem::transmute::<usize, Replay>(ORIGINAL.load(Ordering::Relaxed))(target, values);
    }
}

pub(super) fn install() {
    if !unchanged(
        0x4f6_81f0,
        0x4f6_87e9,
        "5caef9ffb0464763680856de7b0b7ace3b839cf2ef0670409d13aa563bf4b096",
    ) || !unchanged(
        0x4da_60a0,
        0x4da_6186,
        "beed00338c165390f31a759e9b60f8da4d02de51c3f35df90506790cf06211ad",
    ) || !unchanged(
        0x4db_7670,
        0x4db_7718,
        "233153685c992f1fa8129b612e92986b65a274586e80d372d84000569a2d3791",
    ) || !unchanged(
        0x4db_66a0,
        0x4db_66ba,
        "121f2a9ac7bd27cc916072b08350160984a210efab7c0ee2edeb75e482a0ae70",
    ) || !unchanged(
        0x4f1_b500,
        0x4f1_b505,
        "61ee302933b4840535c121847f3a28727d9fdee49faaaf021a5ec52c59fbc0a2",
    ) {
        crate::log::warn!("animation replays: keeping the title's own");
        return;
    }
    over(
        "animation_replays",
        0x4f6_81f0,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        replay as *const () as usize,
        &ORIGINAL,
    );
}
