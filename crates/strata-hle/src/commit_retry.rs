//! A commit Windows refuses for its commit limit, asked again.
//!
//! Ported from clancy-larp (`CLANCY_COMMIT_RETRY`, `modules/xmem.rs`):
//! `ERROR_COMMITMENT_LIMIT` (1455) means the page file is too small, and
//! one that grows on its own (the system-managed default) lifts the limit
//! within seconds. So a refused commit is asked again, up to 12 times in
//! 10 s, 20 ms apart at first and doubling to 500 ms, before the caller
//! sees the failure. Only a call that already failed waits, so a commit
//! that succeeds costs nothing more. `ERROR_NOT_ENOUGH_MEMORY` (8) and
//! `ERROR_OUTOFMEMORY` (14) are not the commit limit: asked again they
//! fail the same way, so they are not retried.
//!
//! `STRATA_COMMIT_RETRY=0` turns it off.

use std::time::{Duration, Instant};

const ERROR_COMMITMENT_LIMIT: i32 = 1455;
const ASKS: u32 = 12;
const MOST: Duration = Duration::from_secs(10);

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_COMMIT_RETRY").map_or(true, |v| v.trim() != "0"))
}

/// Whether a refusal with Win32 error `code` is worth asking again.
pub fn limit_refusal(code: Option<i32>) -> bool {
    code == Some(ERROR_COMMITMENT_LIMIT)
}

#[cfg(windows)]
fn set_last_error(code: i32) {
    unsafe extern "system" {
        fn SetLastError(code: u32);
    }
    // SAFETY: sets this thread's last error.
    unsafe { SetLastError(code as u32) };
}

#[cfg(not(windows))]
fn set_last_error(_code: i32) {}

/// Runs `once` (a commit: true when it succeeded) and, when it fails for
/// the commit limit, asks again as described above. `what` names the
/// commit in the log. The thread's last error is the last refusal's when
/// this returns false.
pub fn commit(what: &str, mut once: impl FnMut() -> bool) -> bool {
    if once() {
        return true;
    }
    let mut last = std::io::Error::last_os_error().raw_os_error();
    if !enabled() || !limit_refusal(last) {
        return false;
    }
    let start = Instant::now();
    let mut pause = Duration::from_millis(20);
    for ask in 2..=ASKS {
        if start.elapsed() >= MOST {
            break;
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(500));
        if once() {
            crate::crash::log_line(&format!(
                "memory: {what}: a commit Windows refused for its limit was met when asked again (ask {ask}, {} ms)",
                start.elapsed().as_millis()
            ));
            return true;
        }
        last = std::io::Error::last_os_error().raw_os_error();
        if !limit_refusal(last) {
            break;
        }
    }
    crate::crash::log_line(&format!(
        "memory: {what}: a commit Windows refused for its limit was refused again for {} ms (error {:?}); a larger page file lifts the limit",
        start.elapsed().as_millis(),
        last
    ));
    if let Some(code) = last {
        set_last_error(code);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_commit_limit_is_retried() {
        assert!(limit_refusal(Some(1455)));
        assert!(!limit_refusal(Some(8)));
        assert!(!limit_refusal(Some(14)));
        assert!(!limit_refusal(None));
    }

    #[test]
    fn a_success_is_called_once() {
        let mut n = 0;
        assert!(commit("test", || {
            n += 1;
            true
        }));
        assert_eq!(n, 1);
    }

    #[cfg(windows)]
    #[test]
    fn other_errors_are_not_retried() {
        let mut n = 0;
        assert!(!commit("test", || {
            n += 1;
            set_last_error(8);
            false
        }));
        assert_eq!(n, 1);
    }

    #[cfg(windows)]
    #[test]
    fn the_limit_is_asked_again_until_met() {
        let mut n = 0;
        assert!(commit("test", || {
            n += 1;
            set_last_error(ERROR_COMMITMENT_LIMIT);
            n == 3
        }));
        assert_eq!(n, 3);
    }
}
