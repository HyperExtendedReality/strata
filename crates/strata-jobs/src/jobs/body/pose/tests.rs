use super::*;
use crate::patching::detour::{detour, patch, restore_bytes};

static PAIR_POSE_GUARD: Guard = Guard::new(0);
static PAIR_SETTLE_GUARD: Guard = Guard::new(0);
static PAIR_TRIED_SETTLE: AtomicUsize = AtomicUsize::new(0);
static PAIR_RAN_POSED: AtomicUsize = AtomicUsize::new(0);
static PAIR_POSE_HOOK_CALLS: AtomicUsize = AtomicUsize::new(0);
static PAIR_SETTLE_NATIVE_CALLS: AtomicUsize = AtomicUsize::new(0);
static PAIR_SETTLE_HOOK_CALLS: AtomicUsize = AtomicUsize::new(0);
static PAIR_POSE_DETOUR_ORIG: AtomicUsize = AtomicUsize::new(0);
static PAIR_SETTLE_DETOUR_ORIG: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn pair_pose_native(skeleton: *mut u8) {
    unsafe {
        run_pose(
            &PAIR_SETTLE_GUARD,
            skeleton,
            || {
                PAIR_TRIED_SETTLE.fetch_add(1, Ordering::Relaxed);
                true
            },
            || {
                PAIR_RAN_POSED.fetch_add(1, Ordering::Relaxed);
            },
        );
    }
}

bypass_thunk!(pair_pose_bypass(skeleton: *mut u8) => PAIR_POSE_GUARD, pair_pose_native);

unsafe extern "win64" fn pair_pose_detour(skeleton: *mut u8) {
    PAIR_POSE_HOOK_CALLS.fetch_add(1, Ordering::Relaxed);
    let orig = PAIR_POSE_DETOUR_ORIG.load(Ordering::Acquire);
    let f: unsafe extern "win64" fn(*mut u8) = unsafe { std::mem::transmute(orig) };
    unsafe { f(skeleton) };
}

unsafe extern "win64" fn pair_settle_native(skeleton: *mut u8) {
    run_settle(skeleton, || {
        PAIR_SETTLE_NATIVE_CALLS.fetch_add(1, Ordering::Relaxed);
    });
}

bypass_thunk!(pair_settle_bypass(skeleton: *mut u8) => PAIR_SETTLE_GUARD, pair_settle_native);

unsafe extern "win64" fn pair_settle_detour(skeleton: *mut u8) {
    PAIR_SETTLE_HOOK_CALLS.fetch_add(1, Ordering::Relaxed);
    let orig = PAIR_SETTLE_DETOUR_ORIG.load(Ordering::Acquire);
    let f: unsafe extern "win64" fn(*mut u8) = unsafe { std::mem::transmute(orig) };
    unsafe { f(skeleton) };
}

#[test]
fn read_pose_settle_skips_settle_only_when_no_entry_is_hooked() {
    // Three 16-byte-aligned dummy entry prologues on one RX code page (15 NOPs + ret each):
    //   0x00: pose entry
    //   0x20: settle entry
    //   0x40: read entry
    let mut code = [0x90u8; 0x60];
    code[0x0f] = 0xC3;
    code[0x2f] = 0xC3;
    code[0x4f] = 0xC3;
    let orig_five = [0x90u8; 5];
    let page = crate::host::mem::code(&code).unwrap().as_ptr() as usize;
    let (pose_entry, settle_entry, read_entry) = (page, page + 0x20, page + 0x40);

    let read_guard = Guard::new(0);
    unsafe {
        PAIR_POSE_GUARD.arm(pose_entry);
        PAIR_SETTLE_GUARD.arm(settle_entry);
        read_guard.arm(read_entry);
    }

    let skel = 0x1234usize as *mut u8;
    let run_pair = |call_pose_inside_read: bool| {
        let b_tried = PAIR_TRIED_SETTLE.load(Ordering::Relaxed);
        let b_posed = PAIR_RAN_POSED.load(Ordering::Relaxed);
        let b_pose_hook = PAIR_POSE_HOOK_CALLS.load(Ordering::Relaxed);
        let b_settle_native = PAIR_SETTLE_NATIVE_CALLS.load(Ordering::Relaxed);
        let b_settle_hook = PAIR_SETTLE_HOOK_CALLS.load(Ordering::Relaxed);
        unsafe {
            run_read(&read_guard, skel, || {
                if call_pose_inside_read {
                    pair_pose_bypass(skel);
                }
            });
            pair_settle_bypass(skel);
        }
        (
            PAIR_TRIED_SETTLE.load(Ordering::Relaxed) - b_tried,
            PAIR_RAN_POSED.load(Ordering::Relaxed) - b_posed,
            PAIR_POSE_HOOK_CALLS.load(Ordering::Relaxed) - b_pose_hook,
            PAIR_SETTLE_NATIVE_CALLS.load(Ordering::Relaxed) - b_settle_native,
            PAIR_SETTLE_HOOK_CALLS.load(Ordering::Relaxed) - b_settle_hook,
        )
    };

    // 1. Nothing hooked: pose fuses settle, so settle is skipped.
    assert_eq!(run_pair(true), (1, 0, 0, 0, 0));

    // 2. Only settle detoured: pose still runs native `posed`, and settle hits the detour.
    unsafe {
        detour(
            settle_entry,
            &orig_five,
            &[],
            pair_settle_detour as *const () as usize,
            &PAIR_SETTLE_DETOUR_ORIG,
        )
        .unwrap();
    }
    assert_eq!(run_pair(true), (0, 1, 0, 0, 1));

    // 3. Even if settle is detoured after SETTLED was already armed, the bypass thunk still
    //    routes to the detoured settle entry; once restored, a read that exits early without
    //    posing does not observe a stale SETTLED pointer.
    SETTLED.set(skel);
    let before_hook = PAIR_SETTLE_HOOK_CALLS.load(Ordering::Relaxed);
    unsafe { pair_settle_bypass(skel) };
    assert_eq!(
        PAIR_SETTLE_HOOK_CALLS.load(Ordering::Relaxed) - before_hook,
        1
    );
    unsafe { restore_bytes(settle_entry, &orig_five).unwrap() };
    assert_eq!(run_pair(false), (0, 0, 0, 1, 0));

    // 4. Only pose detoured: pose routes through the real bypass thunk to the detour (not
    //    `run_pose`), leaving SETTLED unset so settle still runs.
    unsafe {
        detour(
            pose_entry,
            &orig_five,
            &[],
            pair_pose_detour as *const () as usize,
            &PAIR_POSE_DETOUR_ORIG,
        )
        .unwrap();
    }
    assert_eq!(run_pair(true), (0, 0, 1, 1, 0));
    unsafe { restore_bytes(pose_entry, &orig_five).unwrap() };

    // 5. Only read patched: read does not arm WANTED, so pose uses `posed` and settle runs.
    unsafe { patch(read_entry, &orig_five, &[0xE9, 0, 0, 0, 0]).unwrap() };
    assert_eq!(run_pair(true), (0, 1, 0, 1, 0));
    unsafe { restore_bytes(read_entry, &orig_five).unwrap() };

    // 6. All restored: fused fast path resumes.
    assert_eq!(run_pair(true), (1, 0, 0, 0, 0));
}

#[test]
fn settling_direct_compose_matches_identity_compose_past() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return;
    }
    #[target_feature(enable = "avx2,fma")]
    unsafe fn check() {
        unsafe {
            let same = Bone {
                rotation: _mm_setr_ps(0.0, 0.0, 0.0, 1.0),
                position: _mm_setzero_ps(),
                scale: _mm_set1_ps(1.0),
            };
            let cases = [
                (
                    Bone {
                        rotation: _mm_setr_ps(0.1, -0.2, 0.3, 0.92736185),
                        position: _mm_setr_ps(1.5, -2.25, 3.75, 0.0),
                        scale: _mm_setr_ps(1.0, 1.0, 1.0, 1.0),
                    },
                    Bone {
                        rotation: _mm_setr_ps(-0.3, 0.4, -0.1, 0.86023253),
                        position: _mm_setr_ps(-0.5, 0.75, 1.25, 0.0),
                        scale: _mm_setr_ps(1.2, 0.8, 1.5, 1.0),
                    },
                ),
                (
                    Bone {
                        rotation: _mm_setr_ps(0.5, 0.5, -0.5, 0.5),
                        position: _mm_setr_ps(-10.0, 20.0, -30.0, 0.0),
                        scale: _mm_setr_ps(2.0, 0.5, 1.25, 1.0),
                    },
                    Bone {
                        rotation: _mm_setr_ps(0.0, 0.70710677, 0.0, 0.70710677),
                        position: _mm_setr_ps(0.125, -0.25, 0.5, 0.0),
                        scale: _mm_setr_ps(0.9, 1.1, 0.95, 1.0),
                    },
                ),
            ];
            let to_arr = |v: __m128| -> [f32; 4] { std::mem::transmute(v) };
            for (above, own) in cases {
                let direct = compose(&above, &own);
                let via_past = compose_past(&above, &same, &own);
                for (a, b) in [
                    (to_arr(direct.rotation), to_arr(via_past.rotation)),
                    (to_arr(direct.position), to_arr(via_past.position)),
                    (to_arr(direct.scale), to_arr(via_past.scale)),
                ] {
                    for i in 0..4 {
                        assert!((a[i] - b[i]).abs() <= 1e-6, "lane {i}: {a:?} vs {b:?}");
                    }
                }
            }
        }
    }
    unsafe { check() };
}
