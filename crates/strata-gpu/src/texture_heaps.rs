//! T#s entered before a shader asks for them.
//!
//! A shader that looks a T# up and finds nothing reads zeros and asks, and
//! the image is there two or three frames later. Each time the title
//! streams another level of a texture in it writes another T#, so what it
//! streams most (skin) stayed black for as long as it sharpened (runs
//! G285-G299). The title keeps its T#s in descriptor heaps it writes with
//! the CPU: what changed there since the last look names the new ones.
//!
//! A look comes every 40 ms, and cannot tell a texture that moved from another
//! put in its place: most of what the title streams goes to new memory with
//! each level, and its new T# read as zeros until its image was made (run G323,
//! at each change of scene). Where the layer itself does the title's swap it
//! says so at once ([`note_same`]).

use std::sync::atomic::{
    AtomicBool, AtomicU64, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed,
    Ordering::Release,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One descriptor's words.
type Words = [u32; 8];
/// Descriptors compared as one block, and read (and watched) at once: 64 KiB,
/// the block of the write watch.
const BLOCK: usize = 128;
const READ: usize = 2048;
/// The title's heap has 1.2 million descriptors: at 10 ms a look took a
/// quarter of the replay thread's time (run G300).
const EVERY: Duration = Duration::from_millis(40);
/// A part found written this many times with nothing new in it (the title's
/// per-frame ring) is compared without being watched, and only at one look
/// in [`RING_TURN`]: what streams in is not written there. Not counted in a
/// row: the ring goes round, so each part of it rests between two writes, and
/// nearly all 40 MB were copied at each look (run G301).
const RING: u8 = 8;
const RING_TURN: u32 = 16;

static HEAPS: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
/// T#s written over others of the same texture, as they were written.
static SAME: Mutex<Vec<Change>> = Mutex::new(Vec::new());
static HAS_SAME: AtomicBool = AtomicBool::new(false);
static REPLACED: AtomicU64 = AtomicU64::new(0);
static ADDED: AtomicU64 = AtomicU64::new(0);
static PASSED: AtomicU64 = AtomicU64::new(0);
static LOOKS: AtomicU64 = AtomicU64::new(0);
static LOOK_NS: AtomicU64 = AtomicU64::new(0);

/// The title made a heap of `count` shader-visible resource descriptors.
pub fn note_heap(base: u64, count: u32) {
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.0 != base);
    if count >= 1024 {
        heaps.push((base, count as usize));
    }
}

/// Since the last call: T#s entered in the place of one a shader read, others
/// entered, looks at the heaps, the time they took in ns, and new ones left
/// for a shader to ask for (no room for them).
pub fn heap_counts() -> [u64; 5] {
    [&REPLACED, &ADDED, &LOOKS, &LOOK_NS, &PASSED].map(|n| n.swap(0, Relaxed))
}

/// The title wrote `is` over `was`, the same texture's T# (or none before):
/// in other levels, at another address, or both. From any thread.
pub fn note_same(was: [u32; 8], is: [u32; 8]) {
    if was == is || !streamed(&is) {
        return;
    }
    let mut same = SAME.lock().unwrap_or_else(|e| e.into_inner());
    // Nobody looks T#s up (yet): the oldest are the least use.
    if same.len() >= 1 << 14 {
        same.drain(..1 << 13);
    }
    same.push(Change { was, is });
    HAS_SAME.store(true, Release);
}

#[inline]
pub(super) fn has_same() -> bool {
    HAS_SAME.load(Acquire)
}

/// What [`note_same`] was told since the last call.
pub(super) fn told() -> Vec<News> {
    if !HAS_SAME.swap(false, AcqRel) {
        return Vec::new();
    }
    let same = std::mem::take(&mut *SAME.lock().unwrap_or_else(|e| e.into_inner()));
    same.into_iter()
        .filter(|c| worth_entering(&c.is))
        .map(|change| News {
            same: moved(&change.was, &change.is),
            change,
            new: true,
        })
        .collect()
}

fn worth_entering(w: &Words) -> bool {
    streamed(w) && !super::table::null(w) && super::implausible_sampled_t(w).is_none()
}

pub(super) fn passed_over() {
    PASSED.fetch_add(1, Relaxed);
}

pub(super) fn entered(replaced: bool) {
    if replaced { &REPLACED } else { &ADDED }.fetch_add(1, Relaxed);
}

struct Seen {
    base: u64,
    words: Vec<Words>,
    /// Of each [`READ`] descriptors: the watch's token, while nothing wrote
    /// there, and how many looks found it written with nothing new in it.
    parts: Vec<(Option<u64>, u8)>,
}

/// A descriptor that changed: what it was and what it is.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Change {
    pub was: Words,
    pub is: Words,
}

pub(super) struct HeapWatch {
    seen: Vec<Seen>,
    /// The streamed T#s seen so far. Most of the title's heap is a ring it
    /// copies T#s into for each frame: a copy is nothing new (run G301:
    /// 10,000 entered in 15 s for the 2,000 shaders asked for).
    known: std::collections::HashSet<Words>,
    at: Option<Instant>,
    looks: u32,
}

/// Block-compressed: what the title streams. It also writes its render
/// targets' T#s anew each frame, for shaders that mostly never look them up.
pub(super) fn streamed(w: &Words) -> bool {
    (109..=122).contains(&((w[1] >> 20) & 0x1ff))
}

/// Whether `is` names the resource `was` does, in other levels: the title
/// moves the first level as it streams them in and out.
pub(super) fn same_but_levels(was: &Words, is: &Words) -> bool {
    was[..3] == is[..3] && (was[3] ^ is[3]) & !0x000f_f000 == 0
}

/// Whether T#s of one texture differ in its address and levels only: the image
/// of one can be read for the other's.
fn moved(was: &Words, is: &Words) -> bool {
    (was[1] ^ is[1]) & !0xff == 0 && was[2] == is[2] && (was[3] ^ is[3]) & !0x000f_f000 == 0
}

fn words_of(bytes: &[u8]) -> impl Iterator<Item = Words> + '_ {
    bytes.chunks_exact(32).map(|d| {
        std::array::from_fn(|i| u32::from_le_bytes(d[4 * i..4 * i + 4].try_into().expect("four")))
    })
}

/// A change to a streamed T# worth entering.
pub(super) struct News {
    pub change: Change,
    /// It was in no heap before.
    pub new: bool,
    /// It names the texture the one before did.
    pub same: bool,
}

/// Who looks at the heaps: the thread that draws, or one of its own.
pub(super) enum HeapLooker {
    Here(Box<HeapWatch>),
    Aside(LookAside),
}

/// The looks on a thread of their own: a look compares megabytes of title
/// memory, 1.6 ms of every 45 of the replay thread in run G314, and what it
/// finds only has to be there before a shader asks.
pub(super) struct LookAside {
    /// Dropped with the table: the thread ends.
    ask: std::sync::mpsc::SyncSender<()>,
    found: Arc<Mutex<Vec<News>>>,
    has_found: Arc<AtomicBool>,
    at: Option<crate::tick::Tick>,
}

impl HeapLooker {
    /// On its own thread with a `read` to give it, else (or where no thread
    /// can be made) here.
    pub(super) fn new(read: Option<super::SharedReadFn>) -> Self {
        read.and_then(LookAside::start)
            .map_or_else(|| Self::Here(Box::new(HeapWatch::new())), Self::Aside)
    }

    /// Whether there may be news to take right now without doing a full look.
    #[inline]
    pub(super) fn has_pending(&self) -> bool {
        match self {
            Self::Here(w) => w.at.is_none_or(|at| at.elapsed() >= EVERY),
            Self::Aside(a) => {
                a.has_found.load(Acquire) || a.at.is_none_or(|at| at.elapsed() >= EVERY)
            }
        }
    }

    /// What changed since the last call, as far as it is known.
    pub(super) fn due(&mut self, read: super::ReadFn<'_>) -> Vec<News> {
        match self {
            Self::Here(w) => w.due(read),
            Self::Aside(a) => a.due(),
        }
    }
}

impl LookAside {
    fn start(read: super::SharedReadFn) -> Option<Self> {
        let (ask, asked) = std::sync::mpsc::sync_channel::<()>(1);
        let found = Arc::new(Mutex::new(Vec::new()));
        let has_found = Arc::new(AtomicBool::new(false));
        let sink = Arc::clone(&found);
        let flag = Arc::clone(&has_found);
        std::thread::Builder::new()
            .name("strata-heap-look".into())
            .spawn(move || {
                let mut watch = HeapWatch::new();
                while asked.recv().is_ok() {
                    let news = watch.due(&*read);
                    if !news.is_empty() {
                        sink.lock().unwrap_or_else(|e| e.into_inner()).extend(news);
                        flag.store(true, Release);
                    }
                }
            })
            .ok()?;
        Some(Self {
            ask,
            found,
            has_found,
            at: None,
        })
    }

    fn due(&mut self) -> Vec<News> {
        // A little over what the thread itself keeps to.
        if self.at.is_none_or(|at| at.elapsed() >= EVERY) {
            self.at = Some(crate::tick::Tick::now());
            // Full: it is still at the look before.
            let _ = self.ask.try_send(());
        }
        if !self.has_found.swap(false, AcqRel) {
            return Vec::new();
        }
        std::mem::take(&mut *self.found.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl HeapWatch {
    pub(super) fn new() -> Self {
        Self {
            seen: Vec::new(),
            known: Default::default(),
            at: None,
            looks: 0,
        }
    }

    /// The descriptors that changed since the last look, if one is due.
    fn due(&mut self, read: super::ReadFn<'_>) -> Vec<News> {
        if self.at.is_some_and(|at| at.elapsed() < EVERY) {
            return Vec::new();
        }
        let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let began = Instant::now();
        let changes = self.look(&heaps, read, super::WATCH.get());
        LOOKS.fetch_add(1, Relaxed);
        LOOK_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        self.at = Some(Instant::now());
        changes
            .into_iter()
            .filter(|c| worth_entering(&c.is))
            .map(|change| News {
                new: self.first_sight(&change.is),
                same: same_but_levels(&change.was, &change.is),
                change,
            })
            .collect()
    }

    /// Whether streamed T# `w` was in no heap before.
    fn first_sight(&mut self, w: &Words) -> bool {
        if self.known.len() >= 1 << 19 {
            self.known.clear();
            let all = self.seen.iter().flat_map(|s| &s.words);
            self.known.extend(all.filter(|w| streamed(w)));
        }
        self.known.insert(*w)
    }

    fn look(
        &mut self,
        heaps: &[(u64, usize)],
        read: super::ReadFn<'_>,
        watch: Option<&super::WatchFns>,
    ) -> Vec<Change> {
        let rings = self.looks.is_multiple_of(RING_TURN);
        self.looks = self.looks.wrapping_add(1);
        self.seen
            .retain(|s| heaps.contains(&(s.base, s.words.len())));
        let mut changes = Vec::new();
        for &(base, count) in heaps {
            let known = self.seen.iter().position(|s| s.base == base);
            let first = known.is_none();
            let at = known.unwrap_or_else(|| {
                self.seen.push(Seen {
                    base,
                    words: vec![[0; 8]; count],
                    parts: vec![(None, 0); count.div_ceil(READ)],
                });
                self.seen.len() - 1
            });
            let seen = &mut self.seen[at];
            for (part, start) in (0..count).step_by(READ).enumerate() {
                let n = READ.min(count - start);
                let from = base + 32 * start as u64;
                let len = 32 * n as u64;
                let (token, busy) = &mut seen.parts[part];
                if *busy >= RING {
                    if !rings {
                        continue;
                    }
                    // Watched again from here: it may have been a burst.
                    *token = watch.and_then(|w| (w.arm)(from, len));
                    if token.is_some() {
                        *busy = RING - 1;
                    }
                } else if let Some(w) = watch {
                    if token.is_some() && (w.token)(from, len) == *token {
                        continue;
                    }
                    let written = token.is_some();
                    // Before it is read: a write from here on counts.
                    *token = (w.arm)(from, len);
                    // One that cannot be watched is compared as seldom.
                    if written || token.is_none() {
                        *busy += 1;
                    }
                }
                let Some(bytes) = read(from, 32 * n) else {
                    *token = None;
                    continue;
                };
                let mut news = false;
                for (block, now) in bytes.chunks(32 * BLOCK).enumerate() {
                    let start = start + block * BLOCK;
                    let was = &mut seen.words[start..][..now.len() / 32];
                    // SAFETY: plain words, read as the bytes they are.
                    let old = unsafe {
                        std::slice::from_raw_parts(was.as_ptr().cast::<u8>(), 32 * was.len())
                    };
                    if old == now {
                        continue;
                    }
                    for (k, (was, is)) in was.iter_mut().zip(words_of(now)).enumerate() {
                        if *was == is {
                            continue;
                        }
                        // Nobody asks about others, and the title writes
                        // hundreds of thousands a second of them: to read
                        // each again was a tenth of the replay thread's
                        // time in a still scene (run G301).
                        if !streamed(&is) {
                            *was = is;
                            continue;
                        }
                        // The title may be writing it: once it stays.
                        let again = read(base + 32 * (start + k) as u64, 32);
                        if again.as_deref().and_then(|b| words_of(b).next()) != Some(is) {
                            continue;
                        }
                        news |= !self.known.contains(&is);
                        if first {
                            self.known.insert(is);
                        } else {
                            changes.push(Change { was: *was, is });
                        }
                        *was = is;
                    }
                }
                if news {
                    seen.parts[part].1 = 0;
                }
            }
        }
        changes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn a_look_names_what_changed_and_nothing_twice() {
        let count = 3 * READ + 5;
        let heap = RefCell::new(vec![0u8; 32 * count]);
        let base = 0x3_5000_0000u64;
        let read = |at: u64, n: usize| {
            let at = (at - base) as usize;
            heap.borrow().get(at..at + n).map(<[u8]>::to_vec)
        };
        // Block-compressed, as what is streamed.
        let words = |v: u32| -> Words {
            std::array::from_fn(|k| v + k as u32 + [0, 109 << 20][usize::from(k == 1)])
        };
        let put = |i: usize, v: u32| {
            for (k, w) in words(v).into_iter().enumerate() {
                heap.borrow_mut()[32 * i + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
            }
        };
        let heaps = [(base, count)];
        let mut w = HeapWatch::new();
        put(7, 100);
        assert!(
            w.look(&heaps, &read, None).is_empty(),
            "the first look only learns"
        );
        put(7, 200);
        put(count - 1, 300);
        put(READ, 400);
        assert_eq!(
            w.look(&heaps, &read, None),
            [
                Change {
                    was: words(100),
                    is: words(200)
                },
                Change {
                    was: [0; 8],
                    is: words(400)
                },
                Change {
                    was: [0; 8],
                    is: words(300)
                },
            ]
        );
        // One of another format is nobody's business.
        heap.borrow_mut()[32 * 9 + 4..][..4].copy_from_slice(&(56u32 << 20).to_le_bytes());
        assert!(w.look(&heaps, &read, None).is_empty());
        // Memory that cannot be read is passed over, and a heap made anew
        // is learnt again.
        assert!(w.look(&heaps, &|_, _| None, None).is_empty());
        assert!(w.look(&[(base, 64)], &read, None).is_empty());
    }

    #[test]
    fn has_same_flag_avoids_locking_when_empty() {
        let _ = told(); // drain any prior test state
        assert!(!has_same());
        assert!(told().is_empty());
        let w1 = [0u32, 109 << 20, 0, 8 << 28, 0, 0, 0, 0];
        let w2 = [0x1000u32, 109 << 20, 0, 8 << 28, 0, 0, 0, 0];
        note_same(w1, w2);
        assert!(has_same());
        let news = told();
        assert!(!has_same());
        assert!(!news.is_empty());
    }

    #[test]
    fn looks_on_a_thread_of_their_own_find_the_same() {
        const AT: u64 = 0x3_7000_0000;
        let heap = std::sync::Arc::new(Mutex::new(vec![0u8; 32 * 1024]));
        let theirs = std::sync::Arc::clone(&heap);
        let read: super::super::SharedReadFn = std::sync::Arc::new(move |at, n| {
            let at = at.checked_sub(AT)? as usize;
            theirs.lock().unwrap().get(at..at + n).map(<[u8]>::to_vec)
        });
        note_heap(AT, 1024);
        let mut looker = HeapLooker::new(Some(read));
        assert!(matches!(looker, HeapLooker::Aside(_)));
        let none = |_: u64, _: usize| None;
        let mut wait = |most: u32| {
            let mut found = Vec::new();
            for _ in 0..most {
                found.extend(looker.due(&none));
                if !found.is_empty() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            found
        };
        // The first look learns what is there.
        assert!(wait(20).is_empty());
        // 128x128, BC1, one level.
        let t: Words = [
            0x20_0000,
            109 << 20 | 3 << 30,
            31 | 127 << 14,
            9 << 28 | 0xfac,
            0,
            0,
            0,
            0,
        ];
        let put = |i: usize| {
            for (k, w) in t.iter().enumerate() {
                heap.lock().unwrap()[32 * i + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
            }
        };
        put(3);
        let found = wait(200);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].change.is, found[0].new), (t, true));
        put(9);
        let found = wait(200);
        assert_eq!(
            (found[0].change.is, found[0].new),
            (t, false),
            "a copy is not new"
        );
        note_heap(AT, 0);
    }

    #[test]
    fn only_written_parts_are_read_and_a_ring_seldom() {
        static WRITES: [AtomicU64; 3] = [const { AtomicU64::new(1) }; 3];
        const BASE: u64 = 0x3_6000_0000;
        fn token(at: u64, _: u64) -> Option<u64> {
            Some(WRITES[((at - BASE) / (32 * READ as u64)) as usize].load(Relaxed))
        }
        let watch = super::super::WatchFns {
            arm: token,
            token,
            changes: |since, _| since,
        };
        let heap = RefCell::new(vec![0u8; 32 * 3 * READ]);
        let reads = RefCell::new([0u32; 3]);
        let read = |at: u64, n: usize| {
            let at = (at - BASE) as usize;
            if n > 32 {
                reads.borrow_mut()[at / (32 * READ)] += 1;
            }
            heap.borrow().get(at..at + n).map(<[u8]>::to_vec)
        };
        let write = |part: usize, v: u8| {
            heap.borrow_mut()[32 * READ * part..][..32].fill(v);
            WRITES[part].fetch_add(1, Relaxed);
        };
        let heaps = [(BASE, 3 * READ)];
        let mut w = HeapWatch::new();
        w.look(&heaps, &read, Some(&watch));
        assert_eq!(*reads.borrow(), [1, 1, 1]);
        write(1, 7);
        let found = w.look(&heaps, &read, Some(&watch));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].is, [0x0707_0707; 8]);
        assert_eq!(*reads.borrow(), [1, 2, 1]);
        for i in 0..160 {
            write(2, i as u8 + 1);
            w.look(&heaps, &read, Some(&watch));
        }
        let [a, b, c] = *reads.borrow();
        assert_eq!((a, b), (1, 2));
        assert!((16..=40).contains(&c), "{c} reads of the ring in 160 looks");
        // Quiet again, what it last held is found.
        write(2, 0x47);
        let last = (0..32)
            .flat_map(|_| w.look(&heaps, &read, Some(&watch)))
            .last();
        assert_eq!(last.map(|c| c.is), Some([0x4747_4747; 8]));
    }

    #[test]
    fn a_descriptor_being_written_waits_until_it_stays() {
        let calls = RefCell::new(0u32);
        let read = |_: u64, n: usize| {
            *calls.borrow_mut() += 1;
            // Streamed formats all, another each time.
            Some(vec![
                [0x07, 0x27, 0x47, 0x67, 0x87]
                    [*calls.borrow() as usize % 5];
                n
            ])
        };
        let mut w = HeapWatch::new();
        assert!(w.look(&[(0x1000, 4)], &read, None).is_empty());
        assert!(w.look(&[(0x1000, 4)], &read, None).is_empty());
        let still = |_: u64, n: usize| Some(vec![0x07u8; n]);
        assert_eq!(w.look(&[(0x1000, 4)], &still, None).len(), 4);
    }

    /// `cargo test --release -p strata-gpu heap_look_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn heap_look_cost() {
        for count in [65_536usize, 360_448] {
            let heap: Vec<u8> = (0..32 * count).map(|i| (i / 7) as u8 | 1).collect();
            let read = |at: u64, n: usize| Some(heap[at as usize..][..n].to_vec());
            let mut w = HeapWatch::new();
            w.look(&[(0, count)], &read, None);
            let t = Instant::now();
            for _ in 0..50 {
                assert!(w.look(&[(0, count)], &read, None).is_empty());
            }
            println!("{count} descriptors: {:?} a look", t.elapsed() / 50);
            // A ring: all of it written anew, no streamed texture in it.
            let other: Vec<u8> = (0..32 * count).map(|i| (i / 5) as u8 & 1).collect();
            let anew = |at: u64, n: usize| Some(other[at as usize..][..n].to_vec());
            let t = Instant::now();
            w.look(&[(0, count)], &anew, None);
            println!("{count} descriptors, all written: {:?}", t.elapsed());
        }
    }
}
