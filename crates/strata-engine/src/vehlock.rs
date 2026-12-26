// SPDX-License-Identifier: GPL-3.0-or-later
//! Serialize vehicle pool detours while allowing same-thread reentry.
//! The free-list hooks call held() even if install() was omitted at startup.
use std::cell::Cell;
use std::sync::{Mutex, OnceLock};

static POOL: Mutex<()> = Mutex::new(());

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn lock_on(value: Option<&str>) -> bool {
    crate::vehfree::on(value, true)
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = lock_on(std::env::var("STRATA_VEH_LOCK").ok().as_deref());
        crate::log::info!(
            on,
            "veh pool: serialize allocation and free detours (STRATA_VEH_LOCK)"
        );
        on
    })
}

/// Cache the policy before the title starts. No separate title patch is needed.
#[allow(dead_code)]
pub fn install() {
    enabled();
}

pub(crate) fn held<R>(f: impl FnOnce() -> R) -> R {
    with_lock(enabled(), f)
}

fn with_lock<R>(on: bool, f: impl FnOnce() -> R) -> R {
    if !on {
        return f();
    }
    // The mutex protects no Rust data. Recover it after unwinding, just
    // as the original SRW lock was released by the outermost guard.
    let depth = DEPTH.with(Cell::get);
    let _outer = (depth == 0).then(|| POOL.lock().unwrap_or_else(|e| e.into_inner()));
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEPTH.with(|d| d.set(self.0));
        }
    }
    let _restore = Restore(depth);
    DEPTH.with(|d| d.set(depth + 1));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    #[test]
    fn opt_out_skips_lock_and_depth() {
        assert!(lock_on(None));
        assert!(lock_on(Some("yes")));
        for off in ["0", " OFF ", "false", "No", ""] {
            assert!(!lock_on(Some(off)));
            with_lock(lock_on(Some(off)), || assert_eq!(DEPTH.with(Cell::get), 0));
        }
    }

    #[test]
    fn a_thread_takes_the_lock_again_inside_itself() {
        let got = with_lock(true, || {
            with_lock(true, || {
                with_lock(true, || {
                    assert_eq!(DEPTH.with(Cell::get), 3);
                    7
                })
            })
        });
        assert_eq!(got, 7);
        assert_eq!(DEPTH.with(Cell::get), 0);
    }

    #[test]
    fn detours_on_different_threads_never_overlap() {
        let inside = Arc::new(AtomicBool::new(false));
        let overlaps = Arc::new(AtomicU32::new(0));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let inside = inside.clone();
                let overlaps = overlaps.clone();
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        with_lock(true, || {
                            if inside.swap(true, Ordering::SeqCst) {
                                overlaps.fetch_add(1, Ordering::SeqCst);
                            }
                            with_lock(true, std::hint::spin_loop);
                            inside.store(false, Ordering::SeqCst);
                        });
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(overlaps.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_panic_inside_gives_the_lock_back() {
        let caught = std::panic::catch_unwind(|| with_lock(true, || panic!("inside")));
        assert!(caught.is_err());
        assert_eq!(DEPTH.with(Cell::get), 0);
        let other = std::thread::spawn(|| with_lock(true, || 1)).join().unwrap();
        assert_eq!(other, 1);
    }
}
