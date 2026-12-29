//! The light at every place of a grid of the world around the camera
//! (`light_field.slang`: holographic cascades of radiance): what passes run over
//! which slots, and the tables of which stretches join to which.

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};

/// Cells a side (`N` of the shader).
pub const SIDE: u32 = 32;
const CELLS: u32 = SIDE * SIDE * SIDE;
/// Where the light and the cascades are (`FIELD_AT`, `TREE_AT`).
#[cfg(test)]
const FIELD_AT: usize = 256 + 64 * CELLS as usize;
const TREE_AT: u64 = 256 + 128 * CELLS as u64;
/// A slot: a float of what passes, four RGB9E5 lights (4B each), and four half-float closures (8B).
const SLOT_BYTES: u64 = 4 + 4 * 4 + 8;

/// FIELD_PASS of the shader.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Clear = 0,
    Picture = 1,
    Remembered = 2,
    Cells = 3,
    Leaf = 4,
    Coarsen = 5,
    Join = 6,
    Top = 7,
    Back = 8,
    Finer = 9,
    Leave = 10,
}

/// Stretches of one length: `slices` of them along the axis, `across` squared
/// beside each other, each at (2 `radius` + 1)² slopes.
#[derive(Clone, Copy, Debug, Default)]
struct Level {
    across: u32,
    /// Slots a slope, and all of them.
    cells: u32,
    slots: u32,
    first: u32,
    /// Rules: which join to it; what its first and second halves are part of.
    join: u32,
    firsts: u32,
    seconds: u32,
}

/// A level and, before the next is made of it, half as fine across and in
/// slopes: the level, and the rules there and back.
#[derive(Clone, Copy, Debug)]
struct Step {
    level: Level,
    coarse: Option<(Level, u32, u32)>,
}

impl Step {
    /// What the next level is made of.
    fn source(&self) -> Level {
        self.coarse.map_or(self.level, |(l, ..)| l)
    }
}

/// The solid angle of slope (`u`, `v`) of a cone 2 `radius` + 1 wide.
fn cone(radius: i32, u: i32, v: i32) -> f32 {
    let r = f64::from(radius);
    let edge = |d: i32, by: f64| ((f64::from(d) + by) / r).clamp(-1.0, 1.0);
    let corner = |a: f64, b: f64| (a * b).atan2((a * a + b * b + 1.0).sqrt());
    let (x0, x1, y0, y1) = (edge(u, -0.5), edge(u, 0.5), edge(v, -0.5), edge(v, 0.5));
    (corner(x1, y1) - corner(x0, y1) - corner(x1, y0) + corner(x0, y0)) as f32
}

fn slope(u: i32, v: i32, radius: i32) -> i32 {
    (u + radius) * (2 * radius + 1) + v + radius
}

#[derive(Default)]
struct Tables {
    /// First pair, how many, and as bits: the share of each and the cone.
    rules: Vec<[u32; 4]>,
    /// Four numbers and, as bits, two weights.
    splits: Vec<[u32; 8]>,
}

type Pair = ([i32; 4], [f32; 2]);

impl Tables {
    fn rule(&mut self, pairs: &[Pair], share: f32, cone: f32) {
        self.rules.push([
            self.splits.len() as u32,
            pairs.len() as u32,
            share.to_bits(),
            cone.to_bits(),
        ]);
        self.splits.extend(pairs.iter().map(|(of, by)| {
            let i = of.map(|v| v as u32);
            let f = by.map(f32::to_bits);
            [i[0], i[1], i[2], i[3], f[0], f[1], 0, 0]
        }));
    }

    fn next(&self) -> u32 {
        self.rules.len() as u32
    }
}

/// After which levels the next is made half as fine across.
const COARSER_AFTER: &[usize] = &[1, 3];

/// The levels of a cascade over `n` cells a side, the slots they take and their
/// tables.
fn plan(n: u32) -> (Vec<Step>, u32, Tables) {
    let mut tables = Tables::default();
    let mut used = 0;
    let mut level = |slices: u32, across: u32, radius: i32| {
        let cells = slices * across * across;
        let slots = cells * (2 * radius as u32 + 1).pow(2);
        let first = used;
        used += slots;
        Level {
            across,
            cells,
            slots,
            first,
            ..Default::default()
        }
    };
    let mut steps = vec![Step {
        level: level(n, n, 0),
        coarse: None,
    }];
    // A stretch of `radius` cells ends up to that many to the side: its slope is
    // where it really goes. A single cell is as many ways, all alike: one slot.
    let (mut slices, mut across, mut radius, mut stride) = (n, n, 1i32, 1.0f32);
    while slices > 1 {
        let at = steps.len() - 1;
        if COARSER_AFTER.contains(&at) {
            let half = radius / 2;
            let coarse = level(slices, across / 2, half);
            // A quarter, a half, a quarter; at the rim what is beyond counts to
            // the last.
            let weights = |d: i32| -> Vec<(i32, f32)> {
                let c = 2 * d;
                if c == -radius {
                    vec![(c, 0.75), (c + 1, 0.25)]
                } else if c == radius {
                    vec![(c - 1, 0.25), (c, 0.75)]
                } else {
                    vec![(c - 1, 0.25), (c, 0.5), (c + 1, 0.25)]
                }
            };
            let mut back: Vec<Vec<Pair>> = vec![Vec::new(); (2 * radius as usize + 1).pow(2)];
            let to = tables.next();
            for u in -half..=half {
                for v in -half..=half {
                    let mut pairs = Vec::new();
                    for (fu, wu) in weights(u) {
                        for (fv, wv) in weights(v) {
                            let fine = slope(fu, fv, radius);
                            pairs.push(([fine, 0, 0, 0], [wu * wv, 0.0]));
                            back[fine as usize]
                                .push(([slope(u, v, half), 0, 0, 0], [wu * wv, 0.0]));
                        }
                    }
                    tables.rule(&pairs, 1.0, 0.0);
                }
            }
            let from = tables.next();
            for pairs in &back {
                tables.rule(pairs, 1.0, 0.0);
            }
            steps[at].coarse = Some((coarse, to, from));
            (across, radius, stride) = (across / 2, half, stride * 2.0);
        }
        let twice = radius * 2;
        let mut next = level(slices / 2, across, twice);
        let from = |u: i32, v: i32| if at == 0 { 0 } else { slope(u, v, radius) };
        let slopes = if at == 0 {
            1
        } else {
            (2 * radius as usize + 1).pow(2)
        };
        let mut firsts: Vec<Vec<Pair>> = vec![Vec::new(); slopes];
        let mut seconds = firsts.clone();
        next.join = tables.next();
        for du in -twice..=twice {
            for dv in -twice..=twice {
                let angle = cone(twice, du, dv) * stride * stride;
                // A slope is walked by its two halves, or the two nearest ways to
                // halve it.
                let halves = |d: i32| {
                    let (a, b) = (d.div_euclid(2), (d + 1).div_euclid(2));
                    if a == b { vec![a] } else { vec![a, b] }
                };
                let mut ways = Vec::new();
                for au in halves(du) {
                    for av in halves(dv) {
                        ways.push([from(au, av), from(du - au, dv - av), au, av]);
                    }
                }
                let share = 1.0 / ways.len() as f32;
                let by = [share, angle * share];
                let whole = slope(du, dv, twice);
                let pairs: Vec<Pair> = ways.iter().map(|&w| (w, by)).collect();
                for &[p, q, u, v] in &ways {
                    firsts[p as usize].push(([whole, q, u, v], by));
                    seconds[q as usize].push(([whole, p, u, v], by));
                }
                tables.rule(&pairs, share, angle);
            }
        }
        next.firsts = tables.next();
        for pairs in &firsts {
            tables.rule(pairs, 1.0, 0.0);
        }
        next.seconds = tables.next();
        for pairs in &seconds {
            tables.rule(pairs, 1.0, 0.0);
        }
        steps.push(Step {
            level: next,
            coarse: None,
        });
        (slices, radius) = (slices / 2, twice);
    }
    (steps, used, tables)
}

/// `FieldPush` of the shader.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    field: u64,
    trace: u64,
    store: u64,
    cams: u64,
    cells: u64,
    tables: u64,
    splits: u32,
    slots: u32,
    axis: u32,
    src: u32,
    dst: u32,
    src_u: u32,
    dst_u: u32,
    src_cc: u32,
    dst_cc: u32,
    rule: u32,
    rule2: u32,
    total: u32,
    tan_x: f32,
    tan_y: f32,
}

/// What the grid is made from: addresses of the trace's store, the lit
/// surfaces' (0 = none), the pair of cameras (0 = none) and the cells, and the
/// tangents of half the picture's width and height.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub trace: u64,
    pub store: u64,
    pub cams: u64,
    pub cells: u64,
    pub tan: [f32; 2],
}

/// The grid's memory and tables.
pub struct LightField {
    field: BdaBuffer,
    tables: BdaBuffer,
    splits: u32,
    slots: u32,
    steps: Vec<Step>,
}

impl LightField {
    pub fn new(runner: &ComputeRunner) -> Result<Self, GpuError> {
        // Every pass writes what the next ones read.
        Self::with(runner, |size| runner.alloc_vram_bda_buffer(size, &[]))
    }

    fn with(
        runner: &ComputeRunner,
        memory: impl FnOnce(u64) -> Result<BdaBuffer, GpuError>,
    ) -> Result<Self, GpuError> {
        let (steps, slots, tables) = plan(SIDE);
        let mut bytes: Vec<u8> = Vec::new();
        for r in &tables.rules {
            bytes.extend(r.iter().flat_map(|v| v.to_le_bytes()));
        }
        let splits = bytes.len() as u32;
        for s in &tables.splits {
            bytes.extend(s.iter().flat_map(|v| v.to_le_bytes()));
        }
        let size = TREE_AT + u64::from(slots) * SLOT_BYTES;
        let field = memory(size)?;
        let tables = match runner.alloc_vram_bda_buffer(bytes.len() as u64, &bytes) {
            Ok(b) => b,
            Err(e) => {
                runner.free_bda_buffer(field);
                return Err(e);
            }
        };
        Ok(Self {
            field,
            tables,
            splits,
            slots,
            steps,
        })
    }

    pub fn bda(&self) -> u64 {
        self.field.bda
    }

    pub fn destroy(self, runner: &ComputeRunner) {
        runner.free_bda_buffer(self.field);
        runner.free_bda_buffer(self.tables);
    }

    fn run(
        &self,
        runner: &ComputeRunner,
        pass: Pass,
        push: Push,
        threads: u32,
    ) -> Result<(), GpuError> {
        // SAFETY: `Push` is plain numbers without padding.
        let bytes = unsafe {
            std::slice::from_raw_parts((&raw const push).cast::<u8>(), size_of::<Push>())
        };
        runner.light_field_dispatch(pass as usize, bytes, [threads.div_ceil(64), 1, 1])
    }

    /// Puts the surfaces seen and remembered in the grid and lights it.
    pub fn record(&self, runner: &ComputeRunner, seen: Seen) -> Result<(), GpuError> {
        let base = Push {
            field: self.field.bda,
            trace: seen.trace,
            store: seen.store,
            cams: seen.cams,
            cells: seen.cells,
            tables: self.tables.bda,
            splits: self.splits,
            slots: self.slots,
            tan_x: seen.tan[0],
            tan_y: seen.tan[1],
            ..Default::default()
        };
        self.run(runner, Pass::Clear, base, 8 * CELLS)?;
        self.run(runner, Pass::Picture, base, 160 * 90)?;
        if seen.store != 0 {
            self.run(runner, Pass::Remembered, base, 4096)?;
        }
        self.solve(runner, base)
    }

    fn solve(&self, runner: &ComputeRunner, base: Push) -> Result<(), GpuError> {
        self.run(runner, Pass::Cells, base, CELLS)?;
        // From one level to another, over `total` slots.
        let between = |axis: u32, src: Level, dst: Level, total: u32| Push {
            axis,
            src: src.first,
            dst: dst.first,
            src_u: src.across,
            dst_u: dst.across,
            src_cc: src.cells,
            dst_cc: dst.cells,
            total,
            ..base
        };
        for axis in 0..3 {
            self.run(runner, Pass::Leaf, Push { axis, ..base }, CELLS)?;
            for pair in self.steps.windows(2) {
                let (from, to) = (pair[0], pair[1].level);
                if let Some((coarse, rule, _)) = from.coarse {
                    let p = between(axis, from.level, coarse, coarse.slots);
                    self.run(runner, Pass::Coarsen, Push { rule, ..p }, coarse.slots)?;
                }
                let rule = to.join;
                let p = between(axis, from.source(), to, to.slots);
                self.run(runner, Pass::Join, Push { rule, ..p }, to.slots)?;
            }
            let top = self.steps[self.steps.len() - 1].level;
            self.run(
                runner,
                Pass::Top,
                between(axis, top, top, top.slots),
                top.slots,
            )?;
            for pair in self.steps.windows(2).rev() {
                let (to, whole) = (pair[0], pair[1].level);
                let part = to.source();
                let p = Push {
                    rule: whole.firsts,
                    rule2: whole.seconds,
                    ..between(axis, part, whole, part.slots)
                };
                self.run(runner, Pass::Back, p, part.slots)?;
                if let Some((coarse, _, rule)) = to.coarse {
                    let p = between(axis, to.level, coarse, to.level.slots);
                    self.run(runner, Pass::Finer, Push { rule, ..p }, to.level.slots)?;
                }
            }
            self.run(runner, Pass::Leave, Push { axis, ..base }, CELLS)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slopes_fill_the_sphere_and_levels_stay_small() {
        for r in [1, 2, 4, 8] {
            let all: f32 = (-r..=r)
                .flat_map(|u| (-r..=r).map(move |v| cone(r, u, v)))
                .sum();
            let sixth = 4.0 * std::f32::consts::PI / 6.0;
            assert!((all - sixth).abs() < 1e-4, "{all} at radius {r}");
        }
        let (steps, slots, tables) = plan(SIDE);
        assert_eq!(steps.len(), 6);
        assert!(slots < 700_000, "{slots} slots");
        for r in &tables.rules {
            assert!((r[0] + r[1]) as usize <= tables.splits.len());
        }
        // Coarsening keeps what there is, and so does its way back.
        for (_, to, _) in steps.iter().filter_map(|s| s.coarse) {
            let r = tables.rules[to as usize];
            let sum: f32 = tables.splits[r[0] as usize..(r[0] + r[1]) as usize]
                .iter()
                .map(|s| f32::from_bits(s[4]))
                .sum();
            assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        }
    }

    /// A surface of cell (x, y, z): how many hits, its light in 256ths of the
    /// mean, which way it faces.
    type Put<'a> = &'a dyn Fn(i32, i32, i32) -> Option<(f32, [f32; 3])>;

    /// The light and its first moments (w: what is closed) for cells put by hand.
    fn lit(runner: &ComputeRunner, put: Put) -> Vec<[[f32; 4]; 4]> {
        let mut field = LightField::with(runner, |n| runner.alloc_bda_buffer(n)).unwrap();
        let mut cells = runner
            .alloc_bda_buffer(crate::ambient_rt::AMBIENT_FALLBACK_CELL_BYTES)
            .unwrap();
        // SAFETY: mapped, and the GPU has nothing to do with them yet.
        unsafe {
            cells.as_mut_slice::<[f32; 4]>(2305).fill([1.0; 4]);
            let all = field
                .field
                .as_mut_slice::<u32>(field.field.size as usize / 4);
            all.fill(0);
            let n = SIDE as i32;
            for i in 0..CELLS as i32 {
                let Some((light, faces)) = put(i % n, i / n % n, i / n / n) else {
                    continue;
                };
                let c = &mut all[64 + 8 * i as usize..][..8];
                c[0] = 1;
                c[1..4].fill((light * 256.0) as u32);
                for (c, f) in c[4..7].iter_mut().zip(faces) {
                    *c = (f * 1024.0) as i32 as u32;
                }
            }
        }
        let base = Push {
            field: field.field.bda,
            cells: cells.bda,
            tables: field.tables.bda,
            splits: field.splits,
            slots: field.slots,
            ..Default::default()
        };
        field.solve(runner, base).unwrap();
        runner.flush_batch().unwrap();
        // SAFETY: mapped, and waited for.
        let out = unsafe {
            field
                .field
                .ptr
                .add(FIELD_AT)
                .cast::<[[f32; 4]; 4]>()
                .cast_const()
        };
        // SAFETY: as above.
        let out = unsafe { std::slice::from_raw_parts(out, CELLS as usize) }.to_vec();
        field.destroy(runner);
        runner.free_bda_buffer(cells);
        out
    }

    fn at(x: i32, y: i32, z: i32) -> usize {
        ((z * SIDE as i32 + y) * SIDE as i32 + x) as usize
    }

    /// Walls all around that send one: one everywhere between them, from no way
    /// more than another, and nothing left open.
    #[test]
    fn a_closed_room_is_as_bright_as_its_walls() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (lo, hi) = (6, 25);
        let room = lit(&runner, &|x, y, z| {
            let p = [x, y, z];
            let within = p.iter().all(|c| (lo..=hi).contains(c));
            let faces = p.map(|c| f32::from(u8::from(c == lo)) - f32::from(u8::from(c == hi)));
            (within && faces != [0.0; 3]).then_some((1.0, faces))
        });
        for (x, y, z) in [(15, 15, 15), (8, 15, 20), (22, 9, 10)] {
            let [all, mx, my, mz] = room[at(x, y, z)];
            // Two cells from a wall some is lost where the cells are coarse; what
            // reads the grid gives those ways the light around.
            assert!((0.85..1.05).contains(&all[3]), "{all:?} at {x} {y} {z}");
            assert!(
                (0.88..1.05).contains(&(all[1] / all[3])),
                "{all:?} at {x} {y} {z}"
            );
            for m in [mx, my, mz] {
                assert!(m[1].abs() < 0.1, "{m:?} at {x} {y} {z}");
            }
        }
    }

    /// A lit wall on one side: light comes from there. A dark wall before it
    /// keeps it away.
    #[test]
    fn light_comes_from_where_the_lamp_is_and_not_through_a_wall() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let scene = |screen: bool| {
            lit(&runner, &move |x, y, z| {
                let mid = |c: i32, r: i32| (16 - r..16 + r).contains(&c);
                if x == 4 && mid(y, 4) && mid(z, 4) {
                    return Some((8.0, [1.0, 0.0, 0.0]));
                }
                (screen && x == 10 && mid(y, 14) && mid(z, 14)).then_some((0.0, [1.0, 0.0, 0.0]))
            })
        };
        let (open, shut) = (scene(false), scene(true));
        // Added up over the lamp's 64 cells: what each place gets of it.
        let exact = |x: i32, y: i32, z: i32| -> f32 {
            (12..20)
                .flat_map(|a| (12..20).map(move |b| (a, b)))
                .map(|(a, b)| {
                    let d = [(x - 4) as f32 - 0.5, (y - a) as f32, (z - b) as f32];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    8.0 * d[0] / (r2 * r2.sqrt()) / (4.0 * std::f32::consts::PI)
                })
                .sum()
        };
        // Neither bunched ahead of it nor lost to the side.
        for x in [16, 20, 24, 28] {
            for (y, z) in [(16, 16), (10, 16), (16, 22), (7, 16)] {
                let (got, want) = (open[at(x, y, z)][0][1], exact(x, y, z));
                assert!(
                    (0.6..1.3).contains(&(got / want)),
                    "{got} for {want} at {x} {y} {z}"
                );
            }
        }
        let here = at(20, 16, 16);
        let got = open[here][0][1];
        assert!(open[here][1][1] < -0.5 * got, "{:?}", open[here]);
        // Behind the screen: a share of the mean of all (1.0) at most.
        let lamp = shut[here][0][1] - 0.5 * shut[here][0][3];
        assert!(lamp < 0.05 * got, "{:?}, {got} without", shut[here]);
    }
}
