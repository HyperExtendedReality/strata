//! Small triangles rasterised in software (`--virtual-geometry`,
//! `STRATA_VIRTUAL_GEOMETRY=1`; off by default).
//!
//! A meshlet's triangles are worked out by a compute pass ahead of their draw
//! (`mesh_stream`). With this on, a second pass (`tri_select.slang`) rasterises
//! the small ones pixel centre by pixel centre and takes out every triangle that
//! can touch no pixel: too small, facing away, or out of the picture. The card
//! draws what is left, in the same order, so the picture does not change. A
//! third pass (`tri_gather.slang`) closes the gaps: over a list with holes the
//! card was no faster than over the whole one.
//!
//! The passes only pay for meshes finer than the picture. Each kind of mesh is
//! tried for a few draws, and goes to the card as it is where too few of its
//! triangles go ([`PAYS`]).
//!
//! It works beside either way of finding light, traced or not: rays never see
//! what is rasterised. A card with mesh shaders of its own draws by this path
//! too while it is on, but for draws with an amplification program.
//!
//! What it is not: the detail of a mesh is still the title's own choice, no
//! clusters are streamed or merged with distance.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use strata_gpu::graphics::GraphicsPsoState;
use strata_gpu::runner::{BdaBuffer, ComputeRunner};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked(crate::envx::var("STRATA_VIRTUAL_GEOMETRY").ok().as_deref()))
}

fn asked(set: Option<&str>) -> bool {
    set.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// Vertices, and triangles, of one meshlet the pass has room for (as in the
/// shader).
const MOST: u32 = 256;

/// Bytes of the indices of one meshlet: with the pass on, those left have a
/// list of their own behind the first, and every meshlet a count behind both.
pub(crate) fn index_bytes(triangles: u32) -> u64 {
    u64::from(triangles) * 12 * if enabled() { 2 } else { 1 } + if enabled() { 4 } else { 0 }
}

/// Where a draw's triangles are.
#[derive(Clone, Copy, Debug)]
pub(crate) enum At {
    /// The addresses of its vertices, its indices (then as much room again and
    /// a word a meshlet) and its record, all zeros so far, and how many meshlets it has.
    Here {
        vertices: u64,
        indices: u64,
        draw: u64,
        groups: u32,
    },
    /// The address of the words the GPU puts those in, in a record of
    /// [`crate::mesh_stream`].
    Told(u64),
}

/// Where the words are in such a record: the dispatch is at 0, the draw at 16.
const RECORD_WORDS: u64 = 40;

/// What the passes have to know of a draw.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    view: [f32; 4],
    flags: u32,
    stride: u32,
    /// The most vertices and triangles of a meshlet.
    each: [u32; 2],
    /// Where the pass counts.
    counts: u64,
}

impl Look {
    /// `None` with the passes off, where they do not pay for mesh program
    /// `hash`, and where the card may draw other pixels than they look at.
    pub(crate) fn of(
        runner: &ComputeRunner,
        hash: u64,
        state: &GraphicsPsoState,
        stride: u32,
        each: [u32; 2],
    ) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let look = Self::new(state, stride, each)?;
        let counts = turn(runner, hash)?;
        Some(Self { counts, ..look })
    }

    fn new(state: &GraphicsPsoState, stride: u32, each: [u32; 2]) -> Option<Self> {
        use ash::vk;
        let [x, y, w, h, ..] = state.viewport?;
        let plain = each.iter().all(|n| (1..=MOST).contains(n))
            && state.polygon_mode == vk::PolygonMode::FILL
            && state.extra_viewports.is_empty()
            && [x, y, w, h].iter().all(|v| v.is_finite())
            && w > 0.0
            && h > 0.0;
        if !plain {
            return None;
        }
        // Of the picture's two ways round, the one a positive area stands for
        // is the front of a clockwise pipeline.
        let positive = if state.front_face == vk::FrontFace::CLOCKWISE {
            vk::CullModeFlags::FRONT
        } else {
            vk::CullModeFlags::BACK
        };
        let negative = vk::CullModeFlags::FRONT_AND_BACK & !positive;
        let flags = u32::from(state.cull_mode.contains(positive))
            | u32::from(state.cull_mode.contains(negative)) << 1
            | u32::from(state.depth_clamp) << 2;
        Some(Self {
            // Upside down, as the card is given it.
            view: [x, y + h, w, -h],
            flags,
            stride,
            each,
            counts: 0,
        })
    }

    /// The push block of the pass that takes triangles out (with optional Hi-Z pyramid).
    pub(crate) fn select(&self, at: At) -> [u8; 104] {
        let (words, v, i, many, groups) = match at {
            At::Here {
                vertices,
                indices,
                groups,
                ..
            } => (0, vertices, indices, 0, groups),
            At::Told(words) => (words, 0, 0, words - RECORD_WORDS, 0),
        };
        let mut pc = [0u8; 104];
        put(&mut pc, 0, [words, v, i, self.counts].map(u64::to_le_bytes));
        put(&mut pc, 32, self.view.map(f32::to_le_bytes));
        let [vertices, triangles] = self.each;
        let last = [self.stride, triangles, self.flags, vertices];
        put(&mut pc, 48, last.map(u32::to_le_bytes));
        put(&mut pc, 64, [many.to_le_bytes()]);
        put(&mut pc, 72, [groups.to_le_bytes()]);
        let hiz_on = crate::envx::var("STRATA_VG_HIZ")
            .ok()
            .is_none_or(|v| v.trim() != "0");
        if hiz_on && let Some(hiz) = crate::cull_first::latest_hiz() {
            put(&mut pc, 80, [hiz.bda.to_le_bytes()]);
            put(
                &mut pc,
                88,
                [hiz.width, hiz.height, hiz.mips, u32::from(hiz.reversed_z)].map(u32::to_le_bytes),
            );
        }
        pc
    }

    /// The push block of the pass that closes the gaps.
    pub(crate) fn gather(&self, at: At) -> [u8; 48] {
        let (addresses, groups) = match at {
            At::Here {
                indices,
                draw,
                groups,
                ..
            } => ([0, indices, draw, 0], groups),
            At::Told(words) => {
                let record = words - RECORD_WORDS;
                ([words, 0, record + 16, record], 0)
            }
        };
        let mut pc = [0u8; 48];
        put(&mut pc, 0, addresses.map(u64::to_le_bytes));
        let [vertices, triangles] = self.each;
        let last = [groups, vertices, triangles, 0];
        put(&mut pc, 32, last.map(u32::to_le_bytes));
        pc
    }
}

fn put<const N: usize, const M: usize>(pc: &mut [u8], at: usize, values: [[u8; N]; M]) {
    pc[at..at + N * M].copy_from_slice(values.as_flattened());
}

fn program(spv: &[u8]) -> (u64, Vec<u32>) {
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (strata_gpu::runner::spirv_hash(&words), words)
}

/// The pass that takes triangles out, and its program's hash.
pub(crate) fn select_pass() -> &'static (u64, Vec<u32>) {
    static PASS: OnceLock<(u64, Vec<u32>)> = OnceLock::new();
    PASS.get_or_init(|| program(strata_runtime_shaders::TRI_SELECT_SPV))
}

/// The pass that closes the gaps, and its program's hash.
pub(crate) fn gather_pass() -> &'static (u64, Vec<u32>) {
    static PASS: OnceLock<(u64, Vec<u32>)> = OnceLock::new();
    PASS.get_or_init(|| program(strata_runtime_shaders::TRI_GATHER_SPV))
}

/// Share of its triangles a kind of mesh must lose for the passes to pay:
/// they take 0.55 of what the card needs for the whole list (RX 580: 1.5 ms and
/// 0.2 ms for 3.1 million triangles it draws in 3.2 ms).
const PAYS: f32 = 0.55;
/// Draws of a kind looked at to find that share, and draws until it is asked
/// again.
const TRIED: u32 = 48;
const KEPT: u32 = 3000;
/// Kinds told apart, by the hash of their mesh program.
const KINDS: usize = 1024;

/// Whether the passes run for one kind of mesh.
#[derive(Clone, Copy, Default)]
struct Kind {
    trying: bool,
    on: bool,
    /// Draws until the next change.
    draws: u32,
    /// The counts when the trial began.
    from: [u32; 2],
}

impl Kind {
    /// Whether the passes run for the next draw, and whether they count; `now`
    /// is what they have counted so far (triangles, and those left).
    fn next(&mut self, now: [u32; 2]) -> (bool, bool) {
        if self.draws > 0 {
            self.draws -= 1;
            return (self.trying || self.on, self.trying);
        }
        if !self.trying {
            *self = Kind {
                trying: true,
                on: self.on,
                draws: TRIED,
                from: now,
            };
            return (true, true);
        }
        // Both wrap.
        let [looked, left] = [0, 1].map(|k| now[k].wrapping_sub(self.from[k]));
        if looked == 0 {
            // The card is not there yet, or draws nothing of it.
            self.draws = TRIED;
            return (true, true);
        }
        self.on = 1.0 - left as f32 / looked as f32 > PAYS;
        self.trying = false;
        self.draws = KEPT;
        (self.on, false)
    }
}

/// The counts' buffer, never freed: whoever adds to it may still run at exit.
struct Counts(BdaBuffer);
// SAFETY: its memory stays mapped, and is only read here.
unsafe impl Send for Counts {}
unsafe impl Sync for Counts {}

static COUNTS: OnceLock<Option<Counts>> = OnceLock::new();
static SEEN: Mutex<[Kind; KINDS]> = Mutex::new(
    [Kind {
        trying: false,
        on: false,
        draws: 0,
        from: [0; 2],
    }; KINDS],
);
/// Mesh draws, and those the passes ran for, since the last report.
static DRAWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the passes run for a draw of mesh program `hash`, and where they
/// count (0: nowhere).
fn turn(runner: &ComputeRunner, hash: u64) -> Option<u64> {
    let made = COUNTS.get_or_init(|| {
        let mut b = runner.alloc_bda_buffer(8 * KINDS as u64).ok()?;
        // SAFETY: mapped, and no pass knows it yet.
        unsafe { b.as_mut_slice::<u32>(2 * KINDS) }.fill(0);
        Some(Counts(b))
    });
    let counts = &made.as_ref()?.0;
    let k = (hash % KINDS as u64) as usize;
    let at = counts.bda + 8 * k as u64;
    // SAFETY: mapped for as long as the program runs; the card only adds to it.
    let now = unsafe { counts.as_slice::<[u32; 2]>(KINDS)[k] };
    let (run, count) = SEEN.lock().unwrap_or_else(|e| e.into_inner())[k].next(now);
    DRAWS[0].fetch_add(1, Relaxed);
    DRAWS[1].fetch_add(u64::from(run), Relaxed);
    run.then_some(if count { at } else { 0 })
}

/// What the passes did since the last call, for the log.
pub(crate) fn report() -> Option<String> {
    let counts = &COUNTS.get()?.as_ref()?.0;
    // SAFETY: as in `turn`.
    let now = unsafe { counts.as_slice::<[u32; 2]>(KINDS) };
    let [looked, left] = [0, 1].map(|k| now.iter().map(|c| u64::from(c[k])).sum::<u64>());
    let kinds = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let on = kinds.iter().filter(|k| k.on).count();
    let [draws, ran] = [0, 1].map(|k| DRAWS[k].swap(0, Relaxed));
    (draws != 0).then(|| {
        format!(
            "virtual geometry: {ran} of {draws} mesh draws, {on} kinds of mesh it pays for; of the triangles tried so far {:.0} % touch no pixel",
            100.0 * looked.saturating_sub(left) as f64 / looked.max(1) as f64,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn only_asked_for() {
        assert!(!asked(None) && !asked(Some("0")) && !asked(Some("")));
        assert!(asked(Some("1")) && asked(Some(" ON ")));
    }

    #[test]
    fn a_draw_the_pass_cannot_foresee_is_left_alone() {
        let mut s = GraphicsPsoState::default();
        assert!(Look::new(&s, 16, [3, 1]).is_none(), "no viewport");
        s.viewport = Some([0.0, 0.0, 64.0, 32.0, 0.0, 1.0]);
        assert!(Look::new(&s, 16, [3, 1]).is_some());
        s.polygon_mode = vk::PolygonMode::LINE;
        assert!(Look::new(&s, 16, [3, 1]).is_none());
    }

    #[test]
    fn a_kind_of_mesh_is_tried_and_left_alone_where_it_does_not_pay() {
        let mut k = Kind::default();
        for n in 0..=TRIED {
            assert_eq!(k.next([10, 10]), (true, true), "{n}");
        }
        // Nothing counted yet: tried on.
        assert_eq!(k.next([10, 10]), (true, true));
        k.draws = 0;
        // Half of them go: not enough.
        assert_eq!(k.next([110, 60]), (false, false));
        assert_eq!(k.next([110, 60]), (false, false));
        k.draws = 0;
        assert_eq!(k.next([110, 60]), (true, true));
        k.draws = 0;
        assert_eq!(k.next([210, 80]), (true, false), "four in five go");
        assert_eq!(k.next([210, 80]), (true, false));
    }

    const SIDE: u32 = 256;
    /// What one vertex takes: its place and one value.
    const STRIDE: u32 = 16 * (1 + PARAMS as u32);
    /// Values a vertex carries besides its place: as many as the game's own.
    const PARAMS: usize = 6;
    type Vertex = [f32; 4 + 4 * PARAMS];

    fn vertex(place: [f32; 4], value: f32) -> Vertex {
        let mut v = [value; 4 + 4 * PARAMS];
        v[..4].copy_from_slice(&place);
        v
    }

    /// A pixel program that writes the value it is given.
    fn value_ps() -> Vec<u32> {
        use strata_shader::rdna2::encode as asm;
        let mut ps = vec![
            (0x32 << 26) | (2 << 18),
            (0x32 << 26) | (2 << 18) | (1 << 16) | 1,
        ];
        ps.extend(asm::exp(0, 0xf, [2, 2, 2, 2], true, true));
        ps.push(asm::s_endpgm());
        let decoded = strata_shader::rdna2::decode_program(&ps).unwrap();
        let wave = strata_shader::wave::analyze_wave_liveness(&decoded);
        let options = strata_shader::ssa::BuildOptions {
            stage: strata_shader::ssa::Stage::Pixel,
            ..Default::default()
        };
        let m = strata_shader::ssa::build_ssa_with(&decoded, &wave, [1, 1, 1], &options).unwrap();
        strata_shader::spirv::emit_spirv(&m)
    }

    /// The program that fetches a mesh draw's vertices, their address in the
    /// first two push words.
    fn puller() -> Vec<u32> {
        let base = u32::from(strata_shader::geometry::EMU_PUSH_VERT_LO);
        let vs = strata_shader::geometry::emit_mesh_emu_vs_spirv(&[0, 1, 2, 3, 4, 5]);
        strata_shader::push_scan::relocate_push_words(&vs, |n| n.checked_sub(base).unwrap_or(n))
            .unwrap()
    }

    struct Scene<'a> {
        runner: &'a ComputeRunner,
        vs: Vec<u32>,
        ps: Vec<u32>,
        vertices: BdaBuffer,
        indices: BdaBuffer,
        groups: u32,
        /// The most vertices and triangles of a meshlet.
        each: [u32; 2],
        target: strata_gpu::images::GpuImage,
    }

    impl<'a> Scene<'a> {
        fn new(
            runner: &'a ComputeRunner,
            vertices: &[Vertex],
            indices: &[u32],
            each: [u32; 2],
        ) -> Self {
            let triangles = each[1];
            // In the card's own memory, as the game's are.
            let there = |bytes: &[u8]| {
                runner
                    .alloc_vram_bda_buffer(bytes.len() as u64, bytes)
                    .unwrap()
            };
            // SAFETY: plain numbers, read as bytes.
            let (v, i) = unsafe { (vertices.align_to::<u8>().1, indices.align_to::<u8>().1) };
            let own = [0u32, 1, 0, 0, 0, 0, 0, 0].map(u32::to_le_bytes);
            let all = [own.as_flattened(), i, i, &vec![0; i.len() / 4]].concat();
            let (v, i) = (there(v), there(&all));
            let groups = indices.len() as u32 / 3 / triangles;
            assert_eq!(indices.len() as u32, groups * triangles * 3);
            let target = runner
                .create_image_2d(
                    vk::Format::R32_SFLOAT,
                    SIDE,
                    SIDE,
                    false,
                    Default::default(),
                )
                .unwrap();
            runner.clear_image(&target, [0; 4], 0.0, 0).unwrap();
            Self {
                runner,
                vs: puller(),
                ps: value_ps(),
                vertices: v,
                indices: i,
                groups,
                each,
                target,
            }
        }

        /// `after` for the second pass, which waits for the first of them all.
        fn select(&self, state: &GraphicsPsoState, counts: u64, after: bool) {
            let at = At::Here {
                vertices: self.vertices.bda,
                indices: self.indices.bda + 32,
                draw: self.indices.bda,
                groups: self.groups,
            };
            let look = Look {
                counts,
                ..Look::new(state, STRIDE, self.each).unwrap()
            };
            let (first, second) = (look.select(at), look.gather(at));
            let ((hash, words), pc) = match after {
                false => (select_pass(), &first[..]),
                true => (gather_pass(), &second[..]),
            };
            let runs = [(pc, [self.groups, 1, 1])];
            self.runner
                .dispatch_spirv_bound_batch(*hash, words, &runs, &Default::default())
                .unwrap();
        }

        fn draw(&self, state: &GraphicsPsoState, whole: bool, times: u32) {
            let mut words = [0u32; 32];
            words[0] = self.vertices.bda as u32;
            words[1] = (self.vertices.bda >> 32) as u32;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let stages = strata_gpu::graphics::GraphicsStages::Classic {
                vs: &self.vs,
                hs: None,
                ds: None,
                gs: None,
                ps: &self.ps,
            };
            let index = Some(strata_gpu::graphics::IndexBufferBinding {
                buffer: self.indices.buffer,
                offset: 32,
                index_type: vk::IndexType::UINT32,
                vertex_offset: 0,
            });
            let to = [Some(&self.target)];
            let none = Default::default();
            let r = self.runner;
            if whole {
                let args = strata_gpu::graphics::DrawArgs {
                    vertex_count: self.groups * self.each[1] * 3,
                    instance_count: times,
                    first_vertex: 0,
                    first_instance: 0,
                };
                r.draw_attachment_slots(
                    stages,
                    &bytes,
                    Some(args),
                    None,
                    &to,
                    None,
                    index,
                    &none,
                    state,
                    None,
                )
            } else {
                let args = strata_gpu::graphics::IndirectDrawArgs {
                    buffer: self.indices.buffer,
                    offset: 0,
                    draw_count: 1,
                    stride: 20,
                    count_buffer: None,
                    mesh_tasks: false,
                };
                r.draw_attachment_slots_indirect(
                    stages, &bytes, args, &to, None, index, &none, state, None,
                )
            }
            .unwrap();
        }

        fn picture(&self) -> Vec<u8> {
            self.runner
                .read_image(&self.target, (SIDE * SIDE * 4) as usize)
                .unwrap()
        }

        fn end(self) {
            self.runner.destroy_image(self.target);
            self.runner.free_bda_buffer(self.vertices);
            self.runner.free_bda_buffer(self.indices);
        }
    }

    /// Every pixel drawn adds what it is given, so one triangle too few shows.
    fn adding() -> GraphicsPsoState {
        GraphicsPsoState {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            viewport: Some([3.25, 5.5, 240.0, 244.5, 0.0, 1.0]),
            blend_attachments: vec![
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ONE)
                    .color_blend_op(vk::BlendOp::ADD)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
            ],
            ..Default::default()
        }
    }

    /// Triangles of every size and kind: the picture is the same to the bit
    /// with the pass and without, whichever way round is drawn.
    #[test]
    fn the_picture_is_the_same_with_the_pass_and_without() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        const TRIANGLES: usize = 84;
        const GROUPS: usize = 240;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        let mut vertices: Vec<Vertex> = Vec::new();
        for k in 0..TRIANGLES * GROUPS {
            // In pixels: from a hundredth of one to half the picture.
            let size = [0.01, 0.3, 1.0, 2.5, 7.0, 20.0, 120.0][k % 7] / 120.0;
            let middle = [next() * 1.1, next() * 1.1];
            let odd = k % 11;
            for _ in 0..3 {
                let w = match odd {
                    0 => next() * 2.0, // some behind the eye
                    1 => 0.0,
                    _ => 1.5 + next(),
                };
                let mut at = [middle[0] + next() * size, middle[1] + next() * size];
                if odd == 2 {
                    // Corners right on pixel centres and edges.
                    at = at.map(|v| (v * 240.0).round() / 240.0);
                }
                if odd == 3 {
                    at[1] = middle[1] + (at[0] - middle[0]) * 0.5; // edge on
                }
                let z = 0.5 + next() * 0.6;
                vertices.push(vertex([at[0] * w, at[1] * w, z * w, w], 1.0 + next()));
            }
        }
        let mut indices: Vec<u32> = (0..vertices.len() as u32).collect();
        // Some never written, as an expansion leaves them.
        indices
            .chunks_exact_mut(3)
            .skip(5)
            .step_by(31)
            .for_each(|t| t.fill(0));
        let mut counts = runner.alloc_bda_buffer(16).unwrap();
        let ways = [
            vk::CullModeFlags::NONE,
            vk::CullModeFlags::FRONT,
            vk::CullModeFlags::BACK,
        ];
        for cull_mode in ways {
            for front_face in [vk::FrontFace::CLOCKWISE, vk::FrontFace::COUNTER_CLOCKWISE] {
                for depth_clamp in [false, true] {
                    let state = GraphicsPsoState {
                        cull_mode,
                        front_face,
                        depth_clamp,
                        ..adding()
                    };
                    let what = format!("{cull_mode:?} {front_face:?} clamp {depth_clamp}");
                    // SAFETY: mapped, and no work is under way.
                    unsafe { counts.as_mut_slice::<u32>(2) }.fill(0);
                    let [with, without] = [true, false].map(|on| {
                        let scene = Scene::new(
                            &runner,
                            &vertices,
                            &indices,
                            [3 * TRIANGLES as u32, TRIANGLES as u32],
                        );
                        if on {
                            scene.select(&state, counts.bda, false);
                            runner.mark_compute_barrier_needed();
                            scene.select(&state, 0, true);
                        }
                        scene.draw(&state, !on, 1);
                        let picture = scene.picture();
                        scene.end();
                        picture
                    });
                    let wrong = with
                        .chunks_exact(4)
                        .zip(without.chunks_exact(4))
                        .filter(|(a, b)| a != b)
                        .count();
                    let lit = without.chunks_exact(4).filter(|p| **p != [0; 4]).count();
                    let c = unsafe { counts.as_slice::<u32>(2) };
                    eprintln!(
                        "{what}: {lit} pixels lit, {wrong} differ, {} of {} left",
                        c[1], c[0]
                    );
                    assert!(lit > 20_000, "{what}: {lit}");
                    assert_eq!(wrong, 0, "{what}");
                    assert!(c[1] < c[0] * 9 / 10, "{what}: the pass takes out nothing");
                }
            }
        }
        runner.free_bda_buffer(counts);
    }

    /// Times meshlets of 7x7 squares at a few sizes on screen. Run by hand.
    #[test]
    #[ignore = "a measurement"]
    fn what_the_pass_costs_and_saves() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        const TRIANGLES: usize = 98;
        const GROUPS: usize = 500;
        const DRAWS: usize = 64;
        const ROUNDS: usize = 10;
        for pixels in [0.3f32, 0.7, 1.5, 4.0] {
            let step = pixels * 2.0 / SIDE as f32;
            let (mut vertices, mut indices) = (Vec::<Vertex>::new(), Vec::new());
            for g in 0..GROUPS {
                let from = vertices.len() as u32;
                let at = |k: usize| (g * k % 1009) as f32 / 1009.0 * 1.8 - 0.9;
                // Half of them face away, as on any closed body.
                let turn = if g % 2 == 0 { step } else { -step };
                for v in 0..64 {
                    let (x, y) = ((v % 8) as f32 * turn, (v / 8) as f32 * step);
                    let z = 0.1 + (g % 97) as f32 * 0.008;
                    vertices.push(vertex([at(37) + x, at(71) + y, z, 1.0], 1.0));
                }
                for q in 0..49u32 {
                    let a = from + q / 7 * 8 + q % 7;
                    indices.extend([a, a + 1, a + 8, a + 1, a + 9, a + 8]);
                }
            }
            let state = GraphicsPsoState {
                cull_mode: vk::CullModeFlags::BACK,
                ..adding()
            };
            let other = Scene::new(&runner, &vertices, &indices, [64, TRIANGLES as u32]);
            let named = strata_gpu::gpu_times::label_named;
            for round in 0..=ROUNDS {
                let scenes: Vec<_> = (0..DRAWS)
                    .map(|_| Scene::new(&runner, &vertices, &indices, [64, TRIANGLES as u32]))
                    .collect();
                let batch = runner.open_batch_always();
                {
                    // The card slows down while the scenes are made.
                    let _l = named("before");
                    runner.deferrable(|| other.draw(&state, true, 400));
                }
                {
                    let _l = named("whole");
                    for s in &scenes {
                        runner.deferrable(|| s.draw(&state, true, 1));
                    }
                }
                for (after, name) in [(false, "select"), (true, "gather")] {
                    let _l = named(name);
                    runner.mark_compute_barrier_needed();
                    for s in &scenes {
                        runner.beside(true, || {
                            runner.deferrable(|| s.select(&state, 0, after));
                        });
                    }
                }
                {
                    let _l = named("left");
                    for s in &scenes {
                        runner.deferrable(|| s.draw(&state, false, 1));
                    }
                }
                runner.flush_batch().unwrap();
                drop(batch);
                scenes.into_iter().for_each(Scene::end);
                if round == 0 {
                    // Pipelines were built in it.
                    strata_gpu::gpu_times::report();
                }
            }
            other.end();
            let said = strata_gpu::gpu_times::report()
                .expect("run with STRATA_GPU_TIMES=all")
                .replace(" | ", "\n  ");
            eprintln!(
                "MEASURED {pixels} px, {ROUNDS} times {:.1} M triangles: {said}",
                (TRIANGLES * GROUPS * DRAWS) as f64 / 1e6
            );
        }
    }
}
