//! Catches one compressed texture block written over the start of a streamed
//! object, says what wrote around then, and puts the object's bytes back.
//!
//! Six runs (G278, G279, G283, G285, G290, G292) found an object at the start
//! of a 64 KiB page with its first 8 or 16 bytes replaced by a flat BC4, BC3 or
//! empty block (0x1a1a, 0x1c1c, 0x3434, zeros) and all after them right: the
//! smallest level of a tiled texture lies there. The reuse fence
//! ([`strata_gpu::reuse_fence`]) is meant to keep such writes from memory that
//! has a new owner; what still gets past it is not known. The title only trips
//! over the object much later, when nothing recorded says who wrote it, so the
//! starts of objects are looked at all the time instead.
//!
//! Only where the title cannot have meant it ([`Over::Certain`]); the rest is
//! said and left. `STRATA_PAGE_STARTS=0` turns it off, `=log` leaves the bytes as they are.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

type Start = [u64; 8];

struct Seen {
    since: Instant,
    /// What was there when last looked at, and when that was.
    last: Option<(Start, Instant)>,
}

#[derive(Default)]
struct State {
    starts: BTreeMap<usize, Seen>,
    /// Where the next look goes on, and when the last one was.
    next: usize,
    looked: Option<Instant>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FOUND: AtomicU64 = AtomicU64::new(0);

/// Between two looks, and the most starts in one.
const EVERY: Duration = Duration::from_millis(10);
const MOST: usize = 1000;

fn mode() -> (bool, bool) {
    static MODE: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match crate::envx::var("STRATA_PAGE_STARTS").as_deref() {
        Ok("0") => (false, false),
        Ok("log") => (true, false),
        _ => (true, true),
    })
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_default())
}

/// `at` was handed out for an object the CPU uses (a texture's levels are
/// written by the card for good reason).
pub fn handed_out(at: usize) {
    if mode().0 && at.is_multiple_of(crate::pager::PAGE) {
        let (since, last) = (Instant::now(), None);
        with(|s| s.starts.insert(at, Seen { since, last }));
    }
}

/// `[at, at + len)` was given back: not looked at from here on.
pub fn given_back(at: usize, len: usize) {
    if !mode().0 {
        return;
    }
    with(|s| {
        while let Some((&a, _)) = s.starts.range(at..at + len).next() {
            s.starts.remove(&a);
        }
    });
}

/// What a start written over looks like.
#[derive(Debug, PartialEq, Eq)]
enum Over {
    /// The title cannot have meant it.
    Certain,
    /// Zeros over both words, as the title clears a list or a vector too.
    Maybe,
}

/// Whether `now` is `was` with a texture's block over it.
fn written_over(was: &Start, now: &Start) -> Option<Over> {
    const SMALL: u64 = 0x1_0000;
    // The rest is the same, and is something.
    if was[2..] != now[2..] || now[2..] == [0; 6] || was[0] < SMALL {
        return None;
    }
    // The title's code and its tables of functions.
    let vtable = (0x7ff0_0000_0000..0x8000_0000_0000).contains(&was[0]);
    match now[0] {
        0 if now[1] == 0 && was[1] != 0 => {
            // A data file's header, as the animation's of run G292: the
            // offset of its first part at 12. (Not a pointer and a count, nor
            // four floats.)
            let pointer = (0x1_0000_0000..0x100_0000_0000).contains(&was[0]);
            let offset = was[1] >> 32;
            let header =
                !pointer && (0x10..0x100_0000).contains(&offset) && offset.is_multiple_of(4);
            Some(if vtable || header {
                Over::Certain
            } else {
                Over::Maybe
            })
        }
        // Both ends of the block's range the same, and no steps between.
        v if v != 0 && v < SMALL && v >> 8 == v & 0xff => {
            Some(if vtable { Over::Certain } else { Over::Maybe })
        }
        _ => None,
    }
}

/// # Safety
/// `at` is committed memory of 64 bytes.
unsafe fn read(at: usize) -> Start {
    // SAFETY: the caller's; other threads may write it.
    std::array::from_fn(|i| unsafe { (at as *const u64).add(i).read_volatile() })
}

/// Looks at some of the starts, now and then. By the thread that replays the
/// title's work, at each of its lists.
pub fn look() {
    if !mode().0 {
        return;
    }
    let Ok(mut g) = STATE.try_lock() else { return };
    let Some(s) = g.as_mut() else { return };
    let now = Instant::now();
    if s.starts.is_empty() || s.looked.is_some_and(|t| now.duration_since(t) < EVERY) {
        return;
    }
    s.looked = Some(now);
    let (mut last, mut seen_now) = (0, 0);
    let mut said = Vec::new();
    for (&at, seen) in s.starts.range_mut(s.next..).take(MOST) {
        (last, seen_now) = (at, seen_now + 1);
        // SAFETY: handed out and not given back (that waits for this lock),
        // and committed since before it was handed out.
        let found = unsafe { read(at) };
        if let Some((was, when)) = &seen.last
            && let Some(over) = written_over(was, &found)
        {
            let put_back = mode().1 && over == Over::Certain;
            let n = FOUND.fetch_add(1, Relaxed) + 1;
            if put_back {
                for i in 0..2 {
                    // SAFETY: as above, and aligned. Not over what the title
                    // writes meanwhile.
                    let word = unsafe { AtomicU64::from_ptr((at as *mut u64).add(i)) };
                    let _ = word.compare_exchange(
                        found[i],
                        was[i],
                        std::sync::atomic::Ordering::SeqCst,
                        Relaxed,
                    );
                }
            }
            if n <= 32 {
                said.push((
                    at,
                    n,
                    *was,
                    found,
                    when.elapsed(),
                    seen.since.elapsed(),
                    put_back,
                ));
            }
            if put_back {
                continue;
            }
        }
        seen.last = Some((found, now));
    }
    // From the first again once through.
    s.next = if seen_now < MOST { 0 } else { last + 1 };
    drop(g);
    for (at, n, was, found, seen, since, put_back) in said {
        crate::crash::log_line(&format!(
            "page start: a texture block over the object at {at:#x} (#{n}): {:x?} was {:x?}, then {:x?}, right {:.3} s before, handed out {:.3} s ago{}",
            &found[..2],
            &was[..2],
            &was[2..],
            seen.as_secs_f64(),
            since.as_secs_f64(),
            if put_back {
                "; put back"
            } else {
                "; left as it is"
            }
        ));
        if n > 8 {
            continue;
        }
        let name =
            |h| crate::hang_guard::title_of_spirv(h).and_then(crate::hang_guard::name_of_title);
        let near = strata_gpu::watch::near(at as u64, 64, name);
        for l in near.iter().rev().take(8).rev() {
            crate::crash::log_line(&format!("  over it: {l}"));
        }
        for what in ["write on the card", "texture", "Copy", "title memory"] {
            for l in strata_gpu::watch::recent(what, 6) {
                crate::crash::log_line(&format!("  {l}"));
            }
        }
    }
}

/// How many are followed, and how many were found written over.
pub fn counts() -> (usize, u64) {
    (with(|s| s.starts.len()), FOUND.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OBJECT: Start = [0x7ffa_1a4e_be37, 0x10_b001_b610, 3, 4, 5, 6, 7, 8];

    #[test]
    fn blocks_of_the_runs_are_told_from_the_titles_own_writes() {
        let over = |was: [u64; 2], a, b| {
            let (mut before, mut now) = (OBJECT, OBJECT);
            (before[0], before[1]) = (was[0], was[1]);
            (now[0], now[1]) = (a, b);
            written_over(&before, &now)
        };
        let object = [OBJECT[0], OBJECT[1]];
        for v in [0x1a1a, 0x1c1c, 0x3434] {
            assert_eq!(over(object, v, OBJECT[1]), Some(Over::Certain));
            assert_eq!(over(object, v, 0xffff), Some(Over::Certain));
        }
        assert_eq!(over(object, 0, 0), Some(Over::Certain));
        // An animation's header.
        let clip = [0x8149_0001, 0x0000_0080_0000_06cd];
        assert_eq!(over(clip, 0, 0), Some(Over::Certain));
        // A list or a vector the title clears.
        assert_eq!(
            over([0x48_9cff_0080, 0x20_0000_0010], 0, 0),
            Some(Over::Maybe)
        );
        let ones = 1.0f32.to_bits() as u64 * 0x1_0000_0001;
        assert_eq!(over([ones, ones], 0, 0), Some(Over::Maybe));
        // Another object type, a pointer cleared, a count, nothing.
        assert_eq!(over(object, 0x7ffa_1a00_0000, 0), None);
        assert_eq!(over(object, 0, OBJECT[1]), None);
        assert_eq!(over(object, 0x12, 0), None);
        assert_eq!(over(object, OBJECT[0], OBJECT[1]), None);
        // Given to another: more of it changes.
        assert_eq!(written_over(&OBJECT, &[0; 8]), None);
        assert_eq!(written_over(&OBJECT, &[0, 0, 9, 4, 5, 6, 7, 8]), None);
    }

    #[test]
    fn an_object_written_over_is_put_back_until_it_is_given_back() {
        // (Not a type of that alignment: made on the stack first.)
        let layout = std::alloc::Layout::from_size_align(65536, 65536).unwrap();
        // SAFETY: a size above zero; freed below.
        let at = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<u64>();
        assert!(!at.is_null());
        let put = |v: &[u64]| {
            for (i, v) in v.iter().enumerate() {
                // SAFETY: inside the page.
                unsafe { at.add(i).write_volatile(*v) };
            }
        };
        let look_again = || {
            std::thread::sleep(EVERY * 2);
            look();
        };
        handed_out(at as usize);
        look_again();
        put(&OBJECT);
        look_again();
        put(&[0, 0]);
        look_again();
        // SAFETY: the page lives.
        assert_eq!(unsafe { read(at as usize) }, OBJECT);
        given_back(at as usize, 65536);
        put(&[0, 0]);
        look_again();
        // SAFETY: as above.
        assert_eq!(unsafe { read(at as usize) }[..2], [0, 0]);
        // SAFETY: allocated above with this layout, and followed no more.
        unsafe { std::alloc::dealloc(at.cast(), layout) };
    }
}
