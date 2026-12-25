//! Runs the title's sun-shadow tile list writers (`cascadeshadows_classify
//! CS_Write{Raster,RT}ClassificationResults`) on the GPU with made-up tile
//! records. Each lane keeps its place in each of 26 lists in `v5..v30`, which
//! the program only reaches through `v_movreld` / `v_movrels`. Needs the
//! extracted programs (`STRATA_TITLE_SHADERS=<folder>`); skipped without it.

use strata_gpu::images::ImageBindings;
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::ssa::BuildOptions;

const TILES: u32 = 32; // 32 x 32 tiles, one group of 1024.
const BINS: usize = 26;
const LIST: usize = 4096; // first list slot, past the records.
const UNSET: u32 = 0xdead_beef;

fn words(b: &mut BdaBuffer, at: usize, values: &[u32]) {
    let all = unsafe { b.as_mut_slice::<u32>(at / 4 + values.len()) };
    all[at / 4..].copy_from_slice(values);
}

/// A structured V#.
fn buffer_at(at: u64, stride: u32, records: u32) -> [u32; 4] {
    [
        at as u32,
        (at >> 32) as u32 & 0xffff | stride << 16,
        records,
        0xfac | 22 << 12,
    ]
}

fn run(part: &str) {
    let Some(dir) = std::env::var_os("STRATA_TITLE_SHADERS") else {
        return;
    };
    let path = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.to_string_lossy().contains(part))
        .expect(part);
    let bytes = std::fs::read(&path).unwrap();
    let p = strata_shader::coverage::extract_programs(&path.to_string_lossy(), &bytes).remove(0);
    let opts = BuildOptions {
        console_wave: strata_shader::wave::console_wave(&p.words),
        compute_inputs: strata_shader::compute_inputs::of(&p.words),
        ..BuildOptions::default()
    };
    let spirv = strata_shader::compile_rdna2_with(&p.words, p.workgroup_size.unwrap(), &opts)
        .unwrap()
        .spirv;

    let runner = ComputeRunner::new().unwrap();
    let slots = LIST + BINS * 1024;
    let mut b = runner
        .alloc_bda_buffer((0x8000 + slots * 16) as u64)
        .unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x8000 / 4]);
    let list = 0x8000;
    words(&mut b, list, &vec![UNSET; slots * 4]);
    let count = TILES * TILES;
    let mut seed = 0x1234_5678u32;
    for i in 0..count {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        words(&mut b, list + (2 * count + i) as usize * 16, &[seed]);
    }
    // s4's table: the records and lists at 1920.
    words(
        &mut b,
        1920,
        &buffer_at(bda + list as u64, 16, slots as u32),
    );
    // s5's table: screen, list bases, per-group offsets, counts.
    words(&mut b, 0x1000, &buffer_at(bda + 0x2000, 0, 0x100));
    words(&mut b, 0x1000 + 32, &buffer_at(bda + 0x3000, 4, 32));
    words(&mut b, 0x1000 + 64, &buffer_at(bda + 0x4000, 104, 4));
    words(&mut b, 0x1000 + 96, &buffer_at(bda + 0x5000, 0, 0x100));
    let size = (TILES * 16) as f32;
    words(&mut b, 0x2000 + 68, &[size.to_bits(), size.to_bits()]);
    let bases: Vec<u32> = (0..32)
        .map(|bin| (LIST + bin % BINS * 1024) as u32)
        .collect();
    words(&mut b, 0x3000, &bases);
    words(&mut b, 0x5000, &[0, count, TILES, 0]);
    let mut push = [0u8; 128];
    for (i, value) in [
        (4, bda as u32),
        (5, bda as u32 + 0x1000),
        (31, (bda >> 32) as u32),
    ] {
        push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    runner
        .dispatch_spirv_bound(&spirv, &push, [1, 1, 1], None, &ImageBindings::default())
        .unwrap();

    let out = unsafe { b.as_slice::<u32>((list + slots * 16) / 4)[list / 4..].to_vec() };
    let mut lengths = [0usize; BINS];
    for (bin, length) in lengths.iter_mut().enumerate() {
        let entries: Vec<u32> = (0..1024)
            .map(|i| out[(LIST + bin * 1024 + i) * 4])
            .collect();
        *length = entries.iter().take_while(|&&e| e != UNSET).count();
        assert!(
            entries[*length..].iter().all(|&e| e == UNSET),
            "{part}: list {bin} has a hole at {length}"
        );
        // Tiles go in thread order, each once.
        let tiles: Vec<u32> = entries[..*length]
            .iter()
            .map(|e| (e >> 8 & 0xff) * 256 + (e & 0xff))
            .collect();
        assert!(
            tiles.windows(2).all(|w| w[0] < w[1]),
            "{part}: list {bin} is out of order: {:x?}",
            &entries[..(*length).min(12)]
        );
    }
    println!("{part}: list lengths {lengths:?}");
    assert!(lengths[4..].iter().any(|&n| n > 64), "{lengths:?}");
}

#[test]
fn raster_shadow_tile_lists_hold_every_tile_once() {
    run("CS_WriteRasterClassificationResults");
}

#[test]
fn rt_shadow_tile_lists_hold_every_tile_once() {
    run("CS_WriteRTClassificationResults");
}

/// The SPIR-V of the title program whose file name has `part`.
fn program(part: &str) -> Option<Vec<u32>> {
    let dir = std::env::var_os("STRATA_TITLE_SHADERS")?;
    let path = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.to_string_lossy().contains(part))
        .expect(part);
    let bytes = std::fs::read(&path).unwrap();
    let p = strata_shader::coverage::extract_programs(&path.to_string_lossy(), &bytes).remove(0);
    let opts = BuildOptions {
        console_wave: strata_shader::wave::console_wave(&p.words),
        compute_inputs: strata_shader::compute_inputs::of(&p.words),
        ..BuildOptions::default()
    };
    let size = p.workgroup_size.unwrap();
    Some(
        strata_shader::compile_rdna2_with(&p.words, size, &opts)
            .unwrap()
            .spirv,
    )
}

/// The lists a tile of record `r` goes in, as the raster programs pick them.
fn raster_bins(r: u32) -> Vec<usize> {
    if r & 1 == 0 {
        return Vec::new();
    }
    let bit = |n: u32| r >> n & 1 != 0;
    let (alpha, deep, far) = (r & 512 == 0 && r & 16 != 0, bit(10), bit(11));
    let main = match (bit(1), far) {
        (false, true) if deep => 15,
        (false, true) => 10 + 2 * usize::from(alpha),
        (false, false) if deep => 6,
        (false, false) => 1 + 2 * usize::from(alpha),
        (true, true) if alpha => 11 + 3 * usize::from(deep),
        (true, true) => 9 | usize::from(deep) << 2,
        (true, false) if alpha => 2 + 3 * usize::from(deep),
        (true, false) => usize::from(deep) << 2,
    };
    let mut bins = vec![main];
    if r & 8196 != 0 {
        bins.push((18 | usize::from(bit(6))) + 2 * usize::from(bit(13)));
    }
    bins
}

/// Counts, sums and writes the lists of a 1280x720 screen: 80 x 45 tiles, so
/// four groups of 1024 of which the last is only partly on the screen.
#[test]
fn raster_shadow_tiles_of_a_whole_screen_are_all_listed() {
    const ROOM: usize = 4096;
    let parts = [
        "CS_CalcRasterClassificationListCounts",
        "CS_CopyShadowTileCounts",
        "CS_WriteRasterClassificationResults",
    ];
    let Some(spirv) = parts.iter().map(|p| program(p)).collect::<Option<Vec<_>>>() else {
        return;
    };
    let (wide, high) = (80u32, 45u32);
    let count = wide * high;
    let first = 3 * count as usize;
    let slots = first + BINS * ROOM;
    let runner = ComputeRunner::new().unwrap();
    let list = 0x8000;
    let mut b = runner.alloc_bda_buffer((list + slots * 16) as u64).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; list / 4]);
    words(&mut b, list, &vec![UNSET; slots * 4]);
    let mut seed = 0x1234_5678u32;
    let mut records = Vec::new();
    for i in 0..count {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        records.push(seed);
        words(&mut b, list + (2 * count + i) as usize * 16, &[seed]);
    }
    words(
        &mut b,
        1920,
        &buffer_at(bda + list as u64, 16, slots as u32),
    );
    // A raw buffer: its bounds are bytes.
    let mut sizes = buffer_at(bda + 0x7000, 0, 0x400);
    sizes[3] |= 3 << 28;
    words(&mut b, 1952, &sizes);
    // Tables of the counting and writing programs, then of the sum.
    words(&mut b, 0x1000, &buffer_at(bda + 0x2000, 0, 0x100));
    words(&mut b, 0x1000 + 32, &buffer_at(bda + 0x3000, 4, 32));
    words(&mut b, 0x1000 + 64, &buffer_at(bda + 0x4000, 104, 4));
    words(&mut b, 0x1000 + 96, &buffer_at(bda + 0x5000, 0, 0x100));
    words(&mut b, 0x1800, &buffer_at(bda + 0x6000, 8, 32));
    words(&mut b, 0x1800 + 32, &buffer_at(bda + 0x4000, 104, 4));
    words(&mut b, 0x1800 + 64, &buffer_at(bda + 0x5000, 0, 0x100));
    let size = [(wide * 16) as f32, (high * 16) as f32].map(f32::to_bits);
    words(&mut b, 0x2000 + 68, &size);
    let bases: Vec<u32> = (0..32).map(|n| (first + n % BINS * ROOM) as u32).collect();
    words(&mut b, 0x3000, &bases);
    // Flags, tiles, tiles a row; then what the sizes of some lists scale by.
    let one = 1f32.to_bits();
    words(
        &mut b,
        0x5000,
        &[0, count, wide, 0, one, one, one, one, one],
    );
    let mut expected = vec![Vec::new(); BINS];
    for (i, &r) in records.iter().enumerate() {
        for bin in raster_bins(r) {
            expected[bin].push(i as u32);
        }
    }
    for (n, code) in spirv.iter().enumerate() {
        let mut push = [0u8; 128];
        let table = if n == 1 { 0x1800 } else { 0x1000 };
        for (i, value) in [
            (4, bda as u32),
            (5, bda as u32 + table),
            (31, (bda >> 32) as u32),
        ] {
            push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let groups = if n == 1 { 1 } else { count.div_ceil(1024) };
        runner
            .dispatch_spirv_bound(code, &push, [groups, 1, 1], None, &ImageBindings::default())
            .unwrap();
        let all = unsafe { b.as_slice::<u32>((list + slots * 16) / 4) };
        for group in 0..4u32 {
            let row = &all[(0x4000 + group as usize * 104) / 4..][..25];
            let counted: Vec<u32> = expected[..25]
                .iter()
                .map(|l| {
                    l.iter()
                        .filter(|&&t| {
                            if n == 0 {
                                t / 1024 == group
                            } else {
                                t / 1024 < group
                            }
                        })
                        .count() as u32
                })
                .collect();
            assert_eq!(row, counted, "{}: group {group}", parts[n]);
        }
        if n == 1 {
            for (bin, l) in expected[..25].iter().enumerate() {
                assert_eq!(all[0x6000 / 4 + bin * 2 + 1], l.len() as u32, "bin {bin}");
                assert_eq!(all[0x7000 / 4 + bin * 8], l.len() as u32, "groups {bin}");
            }
        }
    }
    let out = unsafe { b.as_slice::<u32>((list + slots * 16) / 4)[list / 4..].to_vec() };
    for (bin, l) in expected.iter().enumerate() {
        let listed: Vec<u32> = (0..ROOM)
            .map(|i| out[(first + bin * ROOM + i) * 4])
            .take_while(|&e| e != UNSET)
            .map(|e| (e >> 8 & 0xff) * wide + (e & 0xff))
            .collect();
        assert_eq!(&listed, l, "list {bin}");
    }
}
