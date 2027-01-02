//! Native jobs beside the title's own functions, on the same made-up input: the
//! same results, and how long each takes. Only functions that need nothing but
//! their arguments; nothing else of the title runs.
#![cfg(all(windows, target_arch = "x86_64"))]

use std::collections::HashMap;
use std::time::Instant;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> usize {
        (self.next() % n) as usize
    }
    fn float(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

/// Runs both in turns and says what a call of each takes, at best.
fn race(name: &str, calls: u32, mut title: impl FnMut(), mut native: impl FnMut()) {
    let time = |job: &mut dyn FnMut()| {
        let start = Instant::now();
        (0..calls).for_each(|_| job());
        start.elapsed().as_nanos() as f64 / f64::from(calls)
    };
    let mut best = [f64::MAX; 2];
    for _ in 0..40 {
        best[0] = best[0].min(time(&mut title));
        best[1] = best[1].min(time(&mut native));
    }
    println!(
        "{name}: {:.1} ns -> {:.1} ns ({:.2}x)",
        best[0],
        best[1],
        best[0] / best[1]
    );
}

#[repr(C, align(64))]
#[derive(Clone)]
struct Aligned<const N: usize>([u8; N]);

#[repr(align(32))]
struct Eight([f32; 8]);

fn put<T>(at: &mut [u8], offset: usize, value: T) {
    assert!(offset + size_of::<T>() <= at.len());
    // SAFETY: inside the slice.
    unsafe {
        at.as_mut_ptr()
            .add(offset)
            .cast::<T>()
            .write_unaligned(value)
    };
}

type Lookup = unsafe extern "win64" fn(*const u8, u32, *mut u32) -> bool;
type Select =
    unsafe extern "win64" fn(*mut u32, *mut f32, u32, *const Spheres, u32, u32, *const f32) -> u32;
type Recycle = unsafe extern "win64" fn(*mut u8) -> usize;
type Release = unsafe extern "win64" fn(*mut u8, i16);
type Clear = unsafe extern "win64" fn(*mut u8);
type Place = unsafe extern "win64" fn(u32, *const [f32; 4], *const u8, *mut [f32; 4]) -> u32;

#[repr(C)]
struct Spheres {
    count: i32,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    radius_squared: *const f32,
}

fn lookups(random: &mut Random, title: Lookup, native: Lookup) {
    for round in 0..200 {
        let capacity = 1usize << (1 + random.below(10));
        let mut slots = vec![[u32::MAX, 0]; capacity];
        let held = random.below(capacity as u64 * 3 / 4) as u32;
        let mut keys = Vec::new();
        for value in 0..held {
            let key = random.next() as u32 & 0xffff;
            let mut at = key as usize & (capacity - 1);
            while slots[at][0] != u32::MAX && slots[at][0] != key {
                at = (at + 1) & (capacity - 1);
            }
            slots[at] = [key, value];
            keys.push(key);
        }
        let mut map = Aligned([0u8; 128]);
        put(&mut map.0, 0x18, capacity as u32);
        put(&mut map.0, 0x1c, held);
        put(&mut map.0, 0x20, slots.as_ptr());
        let single = [7u32; 16];
        put(&mut map.0, 0x28, single.as_ptr());
        put(&mut map.0, 0x6c, (round % 3) as u16);
        let asked: Vec<u32> = (0..64)
            .map(|i| match keys.get(i) {
                Some(&key) => key,
                None => random.next() as u32 & 0xffff,
            })
            .chain([0, 1, 7])
            .collect();
        for &key in &asked {
            let (mut a, mut b) = (0xdead, 0xdead);
            // SAFETY: a table as both read it.
            let found = unsafe {
                [
                    title(map.0.as_ptr(), key, &mut a),
                    native(map.0.as_ptr(), key, &mut b),
                ]
            };
            assert_eq!(found[0], found[1], "round {round} key {key}");
            assert!(!found[0] || a == b, "round {round} key {key}: {a} {b}");
        }
        if round == 199 {
            let run = |job: Lookup| {
                for &key in &asked {
                    let mut out = 0;
                    // SAFETY: as above.
                    std::hint::black_box(unsafe { job(map.0.as_ptr(), key, &mut out) });
                }
            };
            race("67 index look-ups", 2000, || run(title), || run(native));
        }
    }
}

fn spheres(random: &mut Random, title: Select, native: Select) {
    for round in 0..400 {
        let blocks = 1 + random.below(40);
        let count = blocks * 8 - random.below(8);
        // The title loads its columns as registers of eight, on their boundary.
        let mut column = |scale: f32, least: f32| {
            (0..blocks)
                .map(|_| Eight(std::array::from_fn(|_| (random.float() * scale).max(least))))
                .collect::<Vec<Eight>>()
        };
        let (x, y, z) = (column(1.0, -1.0), column(1.0, -1.0), column(1.0, -1.0));
        let radius = column(2.0, 0.0);
        let list = Spheres {
            count: count as i32,
            x: x.as_ptr().cast(),
            y: y.as_ptr().cast(),
            z: z.as_ptr().cast(),
            radius_squared: radius.as_ptr().cast(),
        };
        let center = [random.float(), random.float(), random.float(), 0.0];
        let first = random.below(blocks as u64) as u32;
        let written = random.below(5) as u32;
        let mut run = |job: Select| {
            let mut out = (vec![0u32; 400], vec![0f32; 400]);
            // SAFETY: room for every sphere and a register more.
            let now = unsafe {
                job(
                    out.0.as_mut_ptr(),
                    out.1.as_mut_ptr(),
                    written,
                    &list,
                    first,
                    blocks as u32,
                    center.as_ptr(),
                )
            } as usize;
            out.0.truncate(now);
            out.1.truncate(now);
            (
                now,
                out.0,
                out.1.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
            )
        };
        assert_eq!(run(title), run(native), "round {round}");
        if round == 399 {
            let mut out = (vec![0u32; 400], vec![0f32; 400]);
            let (ids, far) = (out.0.as_mut_ptr(), out.1.as_mut_ptr());
            let go = |job: Select| {
                // SAFETY: as above.
                std::hint::black_box(unsafe {
                    job(ids, far, 0, &list, 0, blocks as u32, center.as_ptr())
                });
            };
            race("sphere selection", 5000, || go(title), || go(native));
        }
    }
}

/// A table of chains whose links are places in `nodes`.
struct Chains {
    owner: Vec<u8>,
    table: Box<Aligned<128>>,
    slots: Vec<usize>,
    nodes: Vec<[usize; 5]>,
}

impl Chains {
    fn fill(&mut self, heads: &[Vec<usize>]) {
        let at = |nodes: &[[usize; 5]], i: usize| nodes[i].as_ptr() as usize;
        self.slots.fill(0);
        for node in &mut self.nodes {
            *node = [0; 5];
        }
        for (slot, chain) in heads.iter().enumerate() {
            let mut next = 0;
            for &i in chain {
                self.nodes[i][4] = next;
                next = at(&self.nodes, i);
            }
            self.slots[slot] = next;
        }
        let count = heads.iter().map(Vec::len).sum::<usize>() as u32;
        put(&mut self.table.0, 0, self.slots.as_ptr());
        put(&mut self.table.0, 8, self.slots.len() as u32);
        put(&mut self.table.0, 0x10, count);
        put(&mut self.table.0, 0x28, 0usize);
        put(&mut self.owner, 0xf_0010, self.table.0.as_ptr());
        put(&mut self.owner, 0xf_001c, 5u32);
    }
    /// The free list as places in `nodes`, and all else the job leaves.
    fn left(&self) -> (Vec<usize>, u32, bool, Vec<u8>) {
        let start = self.nodes.as_ptr() as usize;
        let read = |at: usize| usize::from_le_bytes(self.table.0[at..at + 8].try_into().unwrap());
        let mut free = Vec::new();
        let mut at = read(0x28);
        while at != 0 {
            let i = (at - start) / 40;
            free.push(i);
            at = self.nodes[i][0];
        }
        (
            free,
            read(0x10) as u32,
            self.slots.iter().all(|&s| s == 0),
            self.owner[0xf_0018..0xf_0020].to_vec(),
        )
    }
}

fn chains(random: &mut Random, title: Recycle, native: Recycle) {
    for round in 0..100 {
        let capacity = [1, 5, 16, 64, 257, 1024][random.below(6)];
        let nodes = random.below(600);
        let mut heads = vec![Vec::new(); capacity];
        for i in 0..nodes {
            heads[random.below(capacity as u64)].push(i);
        }
        let mut kept = Chains {
            owner: vec![0; 0xf_0100],
            table: Box::new(Aligned([0; 128])),
            slots: vec![0; capacity],
            nodes: vec![[0; 5]; nodes.max(1)],
        };
        let mut run = |job: Recycle| {
            kept.fill(&heads);
            // SAFETY: a table as both read it.
            unsafe { job(kept.owner.as_mut_ptr()) };
            kept.left()
        };
        assert_eq!(run(title), run(native), "round {round}");
    }
}

fn dependencies(random: &mut Random, title: Release, native: Release) {
    const STRIDE: usize = 0x220;
    for round in 0..200 {
        let mut rows = vec![Aligned([0u8; 64]); 8 * STRIDE / 64 + 1];
        for row in &mut rows {
            for byte in &mut row.0 {
                *byte = (random.next() & random.next() & random.next()) as u8;
            }
        }
        let mut graph = vec![Aligned([0u8; 64]); 0x1b00 / 64 + 1];
        for part in &mut graph {
            for byte in &mut part.0 {
                *byte = random.next() as u8;
            }
        }
        let job = random.below(8) as i16;
        let run = |work: Release| {
            let mut graph = graph.clone();
            let start = graph.as_mut_ptr().cast::<u8>();
            // SAFETY: a graph of this size, with rows for every job asked for.
            unsafe {
                start
                    .add(0x1aa0)
                    .cast::<*const u8>()
                    .write(rows.as_ptr().cast());
                work(start, job);
                std::slice::from_raw_parts(start, 0x1b00).to_vec()
            }
        };
        assert!(run(title) == run(native), "round {round}");
        if round == 199 {
            let start = graph.as_mut_ptr().cast::<u8>();
            // SAFETY: as above.
            unsafe {
                start
                    .add(0x1aa0)
                    .cast::<*const u8>()
                    .write(rows.as_ptr().cast())
            };
            race(
                "dependency counts",
                5000,
                || unsafe { title(start, job) },
                || unsafe { native(start, job) },
            );
        }
    }
}

fn sound(random: &mut Random, clear: [Clear; 2], place: [Place; 2]) {
    let mut samples = Box::new(Aligned([1u8; 1088]));
    for job in clear {
        samples.0.fill(1);
        // SAFETY: 256 samples and some more.
        unsafe { job(samples.0.as_mut_ptr()) };
        assert!(
            samples.0[..1024].iter().all(|&b| b == 0) && samples.0[1024..].iter().all(|&b| b == 1)
        );
    }
    let to = samples.0.as_mut_ptr();
    race(
        "sound buffer clears",
        5000,
        || unsafe { clear[0](to) },
        || unsafe { clear[1](to) },
    );
    for round in 0..400 {
        let count = random.below(40);
        let sets: Vec<Aligned<64>> = (0..count * 48 / 64 + 1)
            .map(|_| {
                let mut part = Aligned([0u8; 64]);
                (0..16).for_each(|i| put(&mut part.0, i * 4, random.float()));
                part
            })
            .collect();
        let mut layout = Aligned([0u8; 64]);
        put(&mut layout.0, 4, count as i32);
        put(&mut layout.0, 8, sets.as_ptr());
        #[repr(align(16))]
        struct Lanes([f32; 4]);
        let direction = Lanes([random.float(), random.float(), random.float(), 0.0]);
        let run = |job: Place, mode| {
            let mut gains = Lanes([9.0; 4]);
            // SAFETY: a layout as both read it.
            let set = unsafe { job(mode, &direction.0, layout.0.as_ptr(), &mut gains.0) };
            (set, gains.0.map(f32::to_bits))
        };
        for mode in [0, 2] {
            assert_eq!(
                run(place[0], mode),
                run(place[1], mode),
                "round {round} of {count}"
            );
        }
        if round == 399 {
            race(
                "speaker gains",
                5000,
                || {
                    std::hint::black_box(run(place[0], 0));
                },
                || {
                    std::hint::black_box(run(place[1], 0));
                },
            );
        }
    }
}

#[test]
#[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE pointing at the retail image"]
fn native_jobs_answer_as_the_title_does() {
    let path = std::env::var_os("STRATA_TITLE_OPT_TEST_IMAGE").expect("retail image path");
    let options = strata_hle::title::LoadOptions {
        unimplemented: Default::default(),
        search_dir: None,
        mounts: Vec::new(),
        title_data_root: None,
        crash_reporter: None,
    };
    let title = match strata_hle::title::load_title(path.as_ref(), &options) {
        Ok(title) => title,
        Err(e) => panic!("{e}"),
    };
    let base = title.main.base();
    let native: HashMap<usize, usize> = strata_jobs::side_by_side().into_iter().collect();
    macro_rules! pair {
        ($at:literal) => {
            // SAFETY: functions of these signatures, the title's at its place.
            unsafe {
                [
                    std::mem::transmute(base + $at),
                    std::mem::transmute(native[&$at]),
                ]
            }
        };
    }
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let [a, b]: [Lookup; 2] = pair!(0x4_7dc0);
    lookups(&mut random, a, b);
    let [a, b]: [Select; 2] = pair!(0x54c_03e0);
    spheres(&mut random, a, b);
    let [a, b]: [Recycle; 2] = pair!(0x55a_e100);
    chains(&mut random, a, b);
    let [a, b]: [Release; 2] = pair!(0x4e5_3ad0);
    dependencies(&mut random, a, b);
    sound(&mut random, pair!(0x4d9_f6c0), pair!(0x4da_09d0));
}
