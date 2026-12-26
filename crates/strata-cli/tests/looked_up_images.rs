#![cfg(windows)]

//! T#s shaders find by their words as they run (`strata_gpu` texture_table,
//! shared_images): what they read, checked on the GPU through the queue.

// The D3D12.X queue API takes `Arc<ComputeRunner>` (one thread uses it here).
#![allow(clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex};

use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::PipelineKey;
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::{D3D12CommandListX, D3D12CommandQueueX};
use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
use strata_shader::rdna2::encode::*;
use strata_shader::test_kernels::{image_fetch_8x8, image_store_8x8};

const FETCH: PipelineKey = PipelineKey(1);
const PICK: PipelineKey = PipelineKey(2);
const STORE: PipelineKey = PipelineKey(3);
const MAX64: PipelineKey = PipelineKey(4);
const CLEAR: PipelineKey = PipelineKey(5);
/// An 8x8 RGBA8 image in rows of 256 bytes.
const IMAGE: usize = 8 * 256;
/// What the kernels write per run: 64 texels of four floats.
const OUT: usize = 64 * 16;

fn t_sharp(base: u64, format: u16) -> [u32; 8] {
    ImageDescriptor {
        base_address: base,
        format,
        width: 8,
        height: 8,
        depth: 1,
        kind: ImageKind::Tex2D,
        sw_mode: 0,
        select: [Select::X, Select::Y, Select::Z, Select::W],
        base_level: 0,
        last_level: 0,
        base_array: 0,
    }
    .encode()
}

/// `s8 + 0`: the T# at s8 comes from no memory the host can name.
fn looked_up_fetch() -> Vec<u32> {
    let mut p = vec![s_add_u32(8, 8, 128)];
    p.extend(image_fetch_8x8());
    p
}

/// The T# at s8 is the one at byte `s4 + s5` of the table `s[2:3]`.
fn picked_fetch() -> Vec<u32> {
    let mut p = vec![s_add_u32(20, 4, 5)];
    let [w0, w1] = s_load_dwordx8(8, 2, 0);
    p.extend([w0, (w1 & !(0x7f << 25)) | (20 << 25)]);
    p.extend(image_fetch_8x8());
    p
}

/// Every thread raises texel `(tid & 7, 0)` to `tid >> 3` in the high dword
/// and `63 - tid` in the low one, as one 64-bit value (the title's hair:
/// depth above, strand below).
fn image_max_64() -> Vec<u32> {
    let mut p = vec![
        v_and_b32_imm(10, 7, 0),
        v_mov_b32_sgpr(11, 128),
        // v_sub_u32 v4, 63, v0
        (0x26 << 25) | (4 << 17) | 191,
        v_lshrrev_b32_imm(5, 3, 0),
    ];
    p.extend(image_atomic_umax_2d(4, 10, 8, 3));
    p.push(s_endpgm());
    p
}

/// Thread `tid` writes zeros to texel `(tid & 7, tid >> 3)`.
fn image_clear_8x8() -> Vec<u32> {
    let mut p = vec![v_and_b32_imm(10, 7, 0), v_lshrrev_b32_imm(11, 3, 0)];
    p.extend((4..8).map(|v| v_mov_b32_sgpr(v, 128)));
    p.extend(image_store_2d(4, 10, 8, 0xf));
    p.push(s_endpgm());
    p
}

struct Rig {
    runner: Arc<ComputeRunner>,
    uma: Arc<Mutex<UmaManager>>,
    queue: *mut D3D12CommandQueueX,
}

impl Rig {
    fn new() -> Option<Self> {
        let runner = match ComputeRunner::new() {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("no Vulkan device: skipped ({e})");
                return None;
            }
        };
        let uma = Arc::new(Mutex::new(UmaManager::new()));
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        for (key, prog) in [
            (FETCH, looked_up_fetch()),
            (PICK, picked_fetch()),
            (STORE, image_store_8x8()),
            (MAX64, image_max_64()),
            (CLEAR, image_clear_8x8()),
        ] {
            // SAFETY: just made.
            unsafe { (*queue).register_rdna2_pipeline(key, &prog, [64, 1, 1]) }.expect("translate");
        }
        Some(Self { runner, uma, queue })
    }

    fn alloc(&self, size: usize) -> Option<(u64, *mut u8)> {
        let mut u = self.uma.lock().unwrap();
        let a = u.xmem_alloc_identity(&self.runner, 0, size as u64).ok()?;
        Some((a.console_va, a.cpu_ptr().unwrap()))
    }

    /// Memory shaders reach by its device address (it lasts as long as the
    /// device).
    fn buffer(&self, size: usize) -> (u64, *mut u8) {
        let b = self.runner.alloc_bda_buffer(size as u64).unwrap();
        // SAFETY: mapped for `size` bytes, for as long as the device lives.
        let ptr = unsafe { b.as_slice::<u8>(size) }.as_ptr().cast_mut();
        (b.bda, ptr)
    }

    /// One command list: a dispatch for each `(pipeline, SGPRs)`.
    fn run(&self, dispatches: &[(PipelineKey, [u32; 32])]) {
        self.run_groups(dispatches, 1);
    }

    fn run_groups(&self, dispatches: &[(PipelineKey, [u32; 32])], groups: u32) {
        self.record_groups(dispatches, groups);
        self.runner.flush_batch().unwrap();
    }

    fn record(&self, dispatches: &[(PipelineKey, [u32; 32])]) {
        self.record_groups(dispatches, 1);
    }

    fn record_groups(&self, dispatches: &[(PipelineKey, [u32; 32])], groups: u32) {
        // SAFETY: the queue and list live until released here and in `end`.
        unsafe {
            let list = D3D12CommandListX::new_boxed();
            let vt = (*list).header.vtable;
            let this = list as *mut std::ffi::c_void;
            for (key, sgprs) in dispatches {
                (vt.set_pipeline_state)(this, key.0);
                (vt.set_compute_root_32bit_constants)(this, 0, 32, sgprs.as_ptr(), 0);
                (vt.dispatch)(this, groups, 1, 1);
                // Each reads what the one before it wrote: the title asks for
                // a wait there, and Strata puts none in between otherwise.
                (vt.resource_barrier)(this, 0, 0x8, 0x8 | 0x1);
            }
            (vt.close)(this);
            let lists = [this];
            ((*self.queue).header.vtable.execute_command_lists)(
                self.queue as *mut _,
                1,
                lists.as_ptr(),
            );
            (vt.release)(this);
        }
    }

    fn cpu_wrote(&self, addr: u64, len: u64) {
        // SAFETY: the queue lives until `end`.
        let mut t = unsafe { &*self.queue }.textures.lock().unwrap();
        t.mark_dirty_range(addr, len);
    }

    fn end(self) {
        // SAFETY: made by `new`, released once.
        unsafe { ((*self.queue).header.vtable.release)(self.queue as *mut _) };
        self.uma.lock().unwrap().destroy_all(&self.runner);
    }
}

fn sgprs(out: u64, t: Option<[u32; 8]>) -> [u32; 32] {
    let mut s = [0u32; 32];
    s[0] = out as u32;
    s[1] = (out >> 32) as u32;
    if let Some(t) = t {
        s[8..16].copy_from_slice(&t);
    }
    s
}

/// The colour of image `i`.
fn colour(i: usize) -> [u8; 4] {
    [(i % 251) as u8 + 1, (i / 251) as u8 * 40 + 3, 200, 255]
}

/// Fills image `i` of `mem` with one colour.
unsafe fn paint(mem: *mut u8, i: usize, c: [u8; 4]) {
    for y in 0..8 {
        for x in 0..8 {
            unsafe {
                mem.add(i * IMAGE + y * 256 + x * 4)
                    .cast::<[u8; 4]>()
                    .write(c)
            };
        }
    }
}

/// The first texel run `i` wrote, in bytes.
unsafe fn read(out: *const u8, i: usize) -> [u8; 4] {
    let f = unsafe { out.add(i * OUT).cast::<[f32; 4]>().read() };
    f.map(|v| (v * 255.0).round() as u8)
}

/// 300 textures (the table of before had room for 128) by words of no
/// traceable origin, then by a pick from a table far past its first 16.
#[test]
fn every_looked_up_texture_is_read() {
    let Some(rig) = Rig::new() else { return };
    const N: usize = 300;
    let (Some((tex_va, tex)), Some((out_va, out)), Some((table_va, table))) =
        (rig.alloc(N * IMAGE), rig.alloc(N * OUT), rig.alloc(N * 32))
    else {
        eprintln!("no VK_EXT_external_memory_host: skipped");
        return;
    };
    let ((out_va, out), (table_va, table)) = (rig.buffer(N * OUT), rig.buffer(N * 32));
    let t = |i: usize| t_sharp(tex_va + (i * IMAGE) as u64, 56);
    let o = |i: usize| out_va + (i * OUT) as u64;
    for i in 0..N {
        unsafe {
            paint(tex, i, colour(i));
            table.cast::<[u32; 8]>().add(i).write(t(i));
        }
    }
    let picks: Vec<_> = (0..N)
        .map(|i| {
            let mut s = sgprs(o(i), None);
            s[2] = table_va as u32;
            s[3] = (table_va >> 32) as u32;
            s[4] = 32 * i as u32;
            (PICK, s)
        })
        .collect();
    let fetches: Vec<_> = (0..N).map(|i| (FETCH, sgprs(o(i), Some(t(i))))).collect();
    for (what, list) in [("picked", &picks), ("looked up", &fetches)] {
        // Shaders ask for those they do not find. Two T#s that share a
        // request bit are served one take after the other.
        for _ in 0..4 {
            rig.run(list);
        }
        unsafe { out.write_bytes(0, N * OUT) };
        rig.run(list);
        for i in 0..N {
            assert_eq!(unsafe { read(out, i) }, colour(i), "{what} texture {i}");
        }
    }
    // The CPU writes some of them: later draws read the new texels.
    for i in (0..N).step_by(7) {
        unsafe { paint(tex, i, [9, 8, 7, 255]) };
        rig.cpu_wrote(tex_va + (i * IMAGE) as u64, IMAGE as u64);
    }
    rig.run(&fetches);
    for i in 0..N {
        let want = if i % 7 == 0 {
            [9, 8, 7, 255]
        } else {
            colour(i)
        };
        assert_eq!(
            unsafe { read(out, i) },
            want,
            "texture {i} after CPU writes"
        );
    }
    // A T# that names no image reads zeros, and is no reason to stop.
    let mut nothing = t(0);
    nothing[1] &= !(0x1ff << 20);
    let list = [(FETCH, sgprs(o(0), Some(nothing))), fetches[1]];
    rig.run(&list);
    rig.run(&list);
    assert_eq!(unsafe { read(out, 1) }, colour(1));
    rig.end();
}

/// A T# on its way out is read as before for as long as a shader uses it, in
/// each list, and stays; one nobody uses goes.
#[test]
fn a_texture_in_use_never_reads_black_on_its_way_out() {
    let Some(rig) = Rig::new() else { return };
    const MOVED: PipelineKey = PipelineKey(8);
    let mut kernel = vec![s_add_u32(8, 8, 128 + 32)];
    kernel.extend(image_fetch_8x8());
    // SAFETY: the queue lives until `end`.
    unsafe { (*rig.queue).register_rdna2_pipeline(MOVED, &kernel, [64, 1, 1]) }.expect("translate");
    const N: usize = 40;
    const USED: usize = 20;
    let Some((tex_va, tex)) = rig.alloc(N * IMAGE) else {
        eprintln!("no VK_EXT_external_memory_host: skipped");
        return;
    };
    let (out_va, out) = rig.buffer(N * OUT);
    let t = |i: usize| t_sharp(tex_va + (i * IMAGE) as u64, 56);
    let all: Vec<_> = (0..N)
        .map(|i| {
            unsafe { paint(tex, i, colour(i)) };
            // The kernel adds four images to the address, so no memory and
            // no register of the title's holds the T#.
            let before = t_sharp(tex_va + (i * IMAGE) as u64 - 4 * IMAGE as u64, 56);
            (MOVED, sgprs(out_va + (i * OUT) as u64, Some(before)))
        })
        .collect();
    for _ in 0..4 {
        rig.run(&all);
    }
    let state = |i: usize| {
        // SAFETY: the queue lives until `end`.
        let c = unsafe { &*rig.queue }.textures.lock().unwrap();
        c.looked_up_state(strata_shader::resource::ImageDim::D2, t(i))
    };
    for i in 0..N {
        assert_eq!(state(i), "image", "texture {i} at first");
    }
    let retire = || {
        // SAFETY: as above.
        let mut c = unsafe { &*rig.queue }.textures.lock().unwrap();
        c.retire_looked_up(&rig.runner).unwrap();
    };
    retire();
    let start = std::time::Instant::now();
    let mut lists = 0;
    while start.elapsed() < std::time::Duration::from_secs(5) || lists < 400 {
        unsafe { out.write_bytes(0, N * OUT) };
        rig.run(&all[..USED]);
        for i in 0..USED {
            assert_eq!(
                unsafe { read(out, i) },
                colour(i),
                "list {lists}, texture {i}"
            );
        }
        lists += 1;
        // The title goes on putting them out, as when it streams.
        if lists == 100 {
            retire();
        }
        // And memory runs short.
        if lists == 200 {
            // SAFETY: as above.
            let mut c = unsafe { &*rig.queue }.textures.lock().unwrap();
            c.relieve_looked_up(&rig.runner, 1).unwrap();
        }
    }
    for i in 0..N {
        let want = if i < USED { "image" } else { "not entered" };
        assert_eq!(state(i), want, "texture {i} after {lists} lists");
    }
    // Written while on its way out: read anew once it is known to be used.
    retire();
    unsafe { paint(tex, 0, [9, 8, 7, 255]) };
    rig.cpu_wrote(tex_va, IMAGE as u64);
    for _ in 0..3 {
        rig.run(&all[..1]);
        assert_ne!(
            unsafe { read(out, 0) },
            [0; 4],
            "black while on its way out"
        );
    }
    assert_eq!(unsafe { read(out, 0) }, [9, 8, 7, 255]);
    rig.end();
}

/// Two images take turns in one memory within a list: a shader reads what
/// was there when its dispatch was recorded, the one after the store what
/// the store left.
#[test]
fn a_texture_replaced_mid_list_is_read_as_it_was_at_each_draw() {
    let Some(rig) = Rig::new() else { return };
    let Some((tex_va, tex)) = rig.alloc(IMAGE) else {
        eprintln!("no VK_EXT_external_memory_host: skipped");
        return;
    };
    let (out_va, out) = rig.buffer(4 * OUT);
    let t = t_sharp(tex_va, 56);
    // The same memory stored to as another format (8_8_8_8_SNORM keys
    // an image of its own).
    let o = |i: usize| out_va + (i * OUT) as u64;
    for round in 0..4u8 {
        let old = [10 + round, 20, 30, 40];
        unsafe { paint(tex, 0, old) };
        rig.cpu_wrote(tex_va, IMAGE as u64);
        let fetch = |i| (FETCH, sgprs(o(i), Some(t)));
        rig.run(&[
            fetch(0),
            (STORE, sgprs(o(3), Some(t_sharp(tex_va, 57)))),
            fetch(1),
            fetch(2),
        ]);
        if round == 0 {
            // The first list only asked for the T#.
            continue;
        }
        let (a, b, c) = unsafe { (read(out, 0), read(out, 1), read(out, 2)) };
        assert_eq!(a, old, "round {round}, before the store");
        assert_ne!(b, old, "round {round}, after the store");
        assert_eq!(b, c, "round {round}");
    }
    rig.end();
}

/// 16 fetches a thread, each by a T# four images after the one before, from
/// the T# at s8 on. `looked_up`: by words no memory holds, else all by the
/// T# at s8 as it is.
fn sixteen_fetches(looked_up: bool) -> Vec<u32> {
    let mut p = vec![v_and_b32_imm(10, 7, 0), v_and_b32_imm(11, 7, 0)];
    for k in 0..16u8 {
        if looked_up {
            p.push(s_add_u32(8, 8, 128 + 32));
        }
        p.extend(image_load_2d(16 + 4 * k, 10, 8, 0xf));
    }
    p.push(v_mov_b32_sgpr(4, 128));
    for k in 0..16u32 {
        // v4 += the texel's first component
        p.push((0x03 << 25) | (4 << 17) | (4 << 9) | (256 + 16 + 4 * k));
    }
    // One dword a thread, by its index in the group.
    p.push(v_and_b32_imm(1, 63, 0));
    p.push(v_lshlrev_b32_imm(1, 2, 1));
    p.extend(global_store_dword(1, 4, 0, 0));
    p.push(s_endpgm());
    p
}

/// What a lookup costs the GPU: a million threads with 16 fetches each.
/// `cargo test -p strata-cli --test looked_up_images -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn what_a_lookup_costs() {
    let Some(rig) = Rig::new() else { return };
    const N: usize = 272;
    const GROUPS: u32 = 16_384;
    const DIRECT: PipelineKey = PipelineKey(6);
    const MANY: PipelineKey = PipelineKey(7);
    for (key, looked_up) in [(DIRECT, false), (MANY, true)] {
        // SAFETY: the queue lives until `end`.
        unsafe {
            (*rig.queue).register_rdna2_pipeline(key, &sixteen_fetches(looked_up), [64, 1, 1])
        }
        .expect("translate");
    }
    let Some((tex_va, _)) = rig.alloc(N * IMAGE) else {
        return;
    };
    let (out_va, _) = rig.buffer(OUT);
    let s = |i: usize| sgprs(out_va, Some(t_sharp(tex_va + (i * IMAGE) as u64, 56)));
    let all: Vec<_> = (0..N).map(|i| (FETCH, s(i))).collect();
    for _ in 0..4 {
        rig.run(&all);
    }
    for (what, key, i) in [
        ("traced", DIRECT, 0),
        ("looked up", MANY, 0),
        ("looked up, T#s past the 200th", MANY, 200),
    ] {
        let mut ms: Vec<f64> = (0..15)
            .map(|_| {
                let start = std::time::Instant::now();
                rig.run_groups(&[(key, s(i))], GROUPS);
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        eprintln!("MEASURED {what}: {:.2} ms (best {:.2})", ms[7], ms[0]);
    }
    // What it costs the CPU, each T# known by now: alone, and with an image
    // nobody looks up written before every fetch, as a frame's passes do.
    let Some((other_va, _)) = rig.alloc(4 * IMAGE) else {
        return;
    };
    let store = |i: usize| {
        let t = t_sharp(other_va + (i % 4 * IMAGE) as u64, 56);
        (STORE, sgprs(out_va, Some(t)))
    };
    let stores: Vec<_> = (0..N).map(store).collect();
    let mixed: Vec<_> = (0..N).flat_map(|i| [store(i), all[i]]).collect();
    // Picks from tables of 16 T#s in title memory, where the host reads them.
    let Some((table_va, table)) = rig.alloc(N * 32) else {
        return;
    };
    for i in 0..N {
        // SAFETY: inside the allocation.
        unsafe {
            table
                .cast::<[u32; 8]>()
                .add(i)
                .write(t_sharp(tex_va + (i * IMAGE) as u64, 56));
        }
    }
    let picks: Vec<_> = (0..N)
        .map(|i| {
            let at = table_va + (i % 16 * 16 * 32) as u64;
            let mut s = sgprs(out_va, None);
            s[2] = at as u32;
            s[3] = (at >> 32) as u32;
            (PICK, s)
        })
        .collect();
    let stores_picks: Vec<_> = (0..N).flat_map(|i| [store(i), picks[i]]).collect();
    for (what, list) in [
        ("table picks", &picks),
        ("a store and a table pick", &stores_picks),
        ("fetches", &all),
        ("stores", &stores),
        ("a store and a fetch", &mixed),
    ] {
        let mut us: Vec<f64> = (0..60)
            .map(|_| {
                let start = std::time::Instant::now();
                rig.record(list);
                let took = start.elapsed().as_secs_f64() * 1e6 / N as f64;
                rig.runner.flush_batch().unwrap();
                took
            })
            .collect();
        us.sort_by(f64::total_cmp);
        eprintln!(
            "MEASURED CPU, {what}: {:.1} us each (best {:.1})",
            us[us.len() / 2],
            us[0]
        );
    }
    rig.end();
}

/// A 64-bit atomic compares and replaces both dwords of a texel together:
/// software-drawn hair keeps its nearest strand that way.
#[test]
fn a_64_bit_image_atomic_changes_the_whole_texel() {
    let Some(rig) = Rig::new() else { return };
    if !rig.runner.optional.image_int64_atomics {
        eprintln!("no 64-bit image atomics: skipped");
        rig.end();
        return;
    }
    let Some((tex_va, tex)) = rig.alloc(IMAGE) else {
        eprintln!("no VK_EXT_external_memory_host: skipped");
        return;
    };
    let (out_va, out) = rig.buffer(OUT);
    // Texel 0 starts nearer than anything drawn, texel 1 behind it with a
    // larger low dword.
    unsafe {
        tex.write_bytes(0, IMAGE);
        tex.cast::<[u32; 2]>().write([5, 9]);
        tex.cast::<[u32; 2]>().add(1).write([5000, 6]);
    }
    let t = t_sharp(tex_va, 62);
    rig.run(&[(MAX64, sgprs(out_va, Some(t)))]);
    for _ in 0..3 {
        rig.run(&[(FETCH, sgprs(out_va, Some(t)))]);
    }
    let got = |i: usize| unsafe { out.cast::<[u32; 4]>().add(i).read() };
    assert_eq!(got(0)[..2], [5, 9]);
    for x in 1..8 {
        assert_eq!(got(x)[..2], [63 - (56 + x as u32), 7], "texel {x}");
    }
    assert_eq!(got(8)[..2], [0, 0]);
    rig.end();
}

/// The title clears its hair image, draws strands into it and reads it back
/// each frame, by T#s that may name the texel as floats or as integers: no
/// strand outlives its frame, whichever they name.
#[test]
fn a_cleared_image_forgets_the_strands_of_the_frame_before() {
    let Some(rig) = Rig::new() else { return };
    if !rig.runner.optional.image_int64_atomics {
        eprintln!("no 64-bit image atomics: skipped");
        rig.end();
        return;
    }
    let mut wrong = Vec::new();
    for (w, h) in [(8usize, 8usize), (1280, 720)] {
        for clear in [62u16, 64] {
            for draw in [62u16, 64] {
                for fetch in [62u16, 64] {
                    let size = (w * 8).next_multiple_of(256) * h;
                    let Some((tex_va, tex)) = rig.alloc(size) else {
                        eprintln!("no VK_EXT_external_memory_host: skipped");
                        return;
                    };
                    unsafe { tex.write_bytes(0, size) };
                    let (out_va, out) = rig.buffer(OUT);
                    let t = |format| {
                        let mut d = ImageDescriptor::decode(t_sharp(tex_va, format));
                        (d.width, d.height) = (w as u32, h as u32);
                        d.encode()
                    };
                    let pass = |key, format| (key, sgprs(out_va, Some(t(format))));
                    let got = |i: usize| unsafe { out.cast::<[u32; 4]>().add(i).read() };
                    for frame in 0..4 {
                        rig.run(&[pass(CLEAR, clear), pass(MAX64, draw), pass(FETCH, fetch)]);
                        let drawn = [got(0)[0], got(0)[1]];
                        rig.run(&[pass(CLEAR, clear), pass(FETCH, fetch)]);
                        let cleared = [got(0)[0], got(0)[1]];
                        // The first frames only ask for the looked-up T#.
                        if frame == 3 && (drawn, cleared) != ([7, 7], [0, 0]) {
                            wrong.push((w, clear, draw, fetch, drawn, cleared));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    rig.end();
}
