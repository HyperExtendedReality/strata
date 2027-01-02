//! Runs a compute program of the title on the GPU over a capture of it
//! (`strata-hle/src/draw_capture.rs`): the captured tables and buffers
//! (relocated into one buffer) and images. Skipped without
//! `STRATA_TITLE_SHADERS` and `STRATA_CS_CAPTURE` (folders).
//! `STRATA_CS_SHADER` picks the program by part of its file name,
//! `STRATA_CS_GROUPS` the dispatch (`x,y,z`), `STRATA_CS_OUT` receives the
//! stored images. `STRATA_CS_PATCH=pc:word,word..` (hexadecimal words)
//! replaces dwords of the program, to end it early and look at a value
//! (`<address>-<format>-<w>x<h>.bin`). `STRATA_CS_CARD=1` puts the buffers in
//! the card's memory instead of the PC's. `STRATA_CS_USER=n=word,n=@address`
//! (hexadecimal) gives other user words.

use ash::vk;
use std::collections::BTreeMap;
use std::path::PathBuf;
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::ComputeRunner;
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::BuildOptions;

fn format_of(name: &str) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match name {
        "R32_SFLOAT" => F::R32_SFLOAT,
        // The depth of it; the stencil of the same address is an `R32_SFLOAT`.
        "D32_SFLOAT_S8_UINT" => F::D32_SFLOAT_S8_UINT,
        "R32G32B32A32_SFLOAT" => F::R32G32B32A32_SFLOAT,
        "R32G32_SFLOAT" => F::R32G32_SFLOAT,
        "R16G16B16A16_SFLOAT" => F::R16G16B16A16_SFLOAT,
        "R16G16_SFLOAT" => F::R16G16_SFLOAT,
        "R16G16_UNORM" => F::R16G16_UNORM,
        "R16_UNORM" => F::R16_UNORM,
        "R16_SFLOAT" => F::R16_SFLOAT,
        "R8_UNORM" => F::R8_UNORM,
        "R8G8_UNORM" => F::R8G8_UNORM,
        "R8G8B8A8_UNORM" => F::R8G8B8A8_UNORM,
        "R8G8B8A8_SRGB" => F::R8G8B8A8_SRGB,
        "B8G8R8A8_UNORM" => F::B8G8R8A8_UNORM,
        "A2B10G10R10_UNORM_PACK32" => F::A2B10G10R10_UNORM_PACK32,
        "A1R5G5B5_UNORM_PACK16" => F::A1R5G5B5_UNORM_PACK16,
        "B10G11R11_UFLOAT_PACK32" => F::B10G11R11_UFLOAT_PACK32,
        "E5B9G9R9_UFLOAT_PACK32" => F::E5B9G9R9_UFLOAT_PACK32,
        "BC1_RGBA_UNORM_BLOCK" => F::BC1_RGBA_UNORM_BLOCK,
        "BC6H_UFLOAT_BLOCK" => F::BC6H_UFLOAT_BLOCK,
        "BC7_UNORM_BLOCK" => F::BC7_UNORM_BLOCK,
        _ => return None,
    })
}

/// What a texel takes, of the formats that are stored.
fn texel_bytes(format: vk::Format) -> usize {
    match format {
        vk::Format::R32G32B32A32_SFLOAT => 16,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
        vk::Format::R8_UNORM => 1,
        vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => 2,
        _ => 4,
    }
}

/// `STRATA_CS_USER=n=word,n=@address`: other user words (hexadecimal) than the
/// capture's, or where an address of it is now.
fn user_words() -> Vec<(usize, Result<u32, u64>)> {
    let Ok(all) = std::env::var("STRATA_CS_USER") else {
        return vec![];
    };
    all.split(',')
        .filter(|one| !one.is_empty())
        .map(|one| {
            let (n, word) = one.split_once('=').unwrap();
            let word = match word.strip_prefix('@') {
                Some(at) => Err(u64::from_str_radix(at, 16).unwrap()),
                None => Ok(u32::from_str_radix(word, 16).unwrap()),
            };
            (n.parse().unwrap(), word)
        })
        .collect()
}

#[test]
fn a_compute_program_over_a_capture() {
    let (Some(shaders), Some(capture)) = (
        std::env::var_os("STRATA_TITLE_SHADERS"),
        std::env::var_os("STRATA_CS_CAPTURE"),
    ) else {
        return;
    };
    let which = std::env::var("STRATA_CS_SHADER").unwrap();
    let path = std::fs::read_dir(shaders)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            let n = p.to_string_lossy();
            n.contains(&which) && n.ends_with(".bin")
        })
        .expect("shader");
    let bytes = std::fs::read(&path).unwrap();
    let mut program =
        strata_shader::coverage::extract_programs(&path.to_string_lossy(), &bytes).remove(0);
    // Known by the title's own words.
    let compute_inputs = strata_shader::compute_inputs::of(&program.words);
    let console_wave = strata_shader::wave::console_wave(&program.words);
    if let Ok(patch) = std::env::var("STRATA_CS_PATCH") {
        let (pc, words) = patch.split_once(':').unwrap();
        let pc: usize = pc.parse().unwrap();
        for (k, w) in words.split(',').enumerate() {
            program.words[pc + k] = u32::from_str_radix(w, 16).unwrap();
        }
    }
    let (mut saved, mut memory) = (
        BTreeMap::<u64, Vec<(vk::Format, [u32; 3], PathBuf)>>::new(),
        BTreeMap::<u64, Vec<u8>>::new(),
    );
    let capture = PathBuf::from(capture);
    for path in std::fs::read_dir(&capture)
        .unwrap()
        .map(|e| e.unwrap().path())
    {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let parts: Vec<&str> = name.split('-').collect();
        let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
        match parts[..] {
            ["mem", at] => {
                memory.insert(hex(at), std::fs::read(&path).unwrap());
            }
            ["img", at, format, size] => {
                let n: Vec<u32> = size.split('x').map(|v| v.parse().unwrap()).collect();
                // A chain (`x<levels>`) is saved beside its first level.
                if let (Some(format), &[w, h, d]) = (format_of(format), &n[..]) {
                    saved
                        .entry(hex(at))
                        .or_default()
                        .push((format, [w, h, d], path));
                }
            }
            _ => {}
        }
    }
    let text = std::fs::read_to_string(capture.join("draw.txt")).unwrap();
    let line = text.lines().find(|l| l.starts_with("user [")).unwrap();
    let mut user: Vec<u32> = line[6..line.find(']').unwrap()]
        .split(", ")
        .map(|w| u32::from_str_radix(w, 16).unwrap())
        .collect();
    user.resize(32, 0);
    // s4 and s5 are 32-bit pointers to the tables; s31 is their high half.
    let table_at = |u: &[u32], n: usize| u64::from(u[n]) | u64::from(u[31]) << 32;
    let roots = [4usize, 5].map(|n| memory[&table_at(&user, n)].clone());

    let runner = ComputeRunner::new().unwrap();
    let mut at = 0x1000u64;
    let mut place = BTreeMap::new();
    for (&address, bytes) in &memory {
        let start = at + (address & 0xfff);
        place.insert(address, start);
        at = (start + bytes.len() as u64 + 0x1_1000) & !0xfff;
    }
    let zeros = at;
    let size = at + 0x100_0000;
    let mut buffer = runner.alloc_bda_buffer(size).unwrap();
    let on_card = std::env::var_os("STRATA_CS_CARD")
        .map(|_| runner.alloc_vram_bda_buffer(size, &[]).unwrap());
    let bda = on_card.as_ref().map_or(buffer.bda, |b| b.bda);
    let all = unsafe { buffer.as_mut_slice::<u8>(size as usize) };
    all.fill(0);
    let moved = |address: u64| -> Option<u64> {
        let (&base, &start) = place.range(..=address).next_back()?;
        (address - base < memory[&base].len() as u64).then(|| bda + start + (address - base))
    };
    let patch = |words: &mut [u32]| {
        let mut i = 0;
        while i + 1 < words.len() {
            let address = u64::from(words[i]) | u64::from(words[i + 1] & 0xffff) << 32;
            if address >> 32 == 3 {
                // A V# the capture has no memory for reads zeros.
                let buffer_form = words.get(i + 3).is_some_and(|w| w & 0xfff == 0xfac);
                if let Some(new) = moved(address).or(buffer_form.then_some(bda + zeros)) {
                    words[i] = new as u32;
                    words[i + 1] = words[i + 1] & 0xffff_0000 | (new >> 32) as u32;
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
    };
    for (address, bytes) in &memory {
        let mut words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        patch(&mut words);
        let start = place[address] as usize;
        for (k, w) in words.iter().enumerate() {
            all[start + k * 4..start + k * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    for n in [4, 5] {
        user[n] = moved(table_at(&user, n)).unwrap() as u32;
    }
    patch(&mut user[..4]);
    user[31] = (bda >> 32) as u32;
    for (n, word) in user_words() {
        user[n] = match word {
            Ok(word) => word,
            Err(at) => moved(at).unwrap() as u32,
        };
    }
    if let Some(card) = &on_card {
        runner
            .copy_buffer_regions(buffer.buffer, card.buffer, &[(0, 0, size)])
            .unwrap();
        runner.flush_batch().unwrap();
        runner.wait_in_flight().unwrap();
    }

    // As the translator reads it: a fix may bring its images in another order.
    let decoded =
        strata_shader::rdna2::decode_program(&strata_shader::title_fixes::fixed(&program.words))
            .unwrap();
    let uses = strata_shader::resource::trace_descriptors(&decoded);
    let binds = strata_shader::resource::planned_image_bindings(&decoded, &uses, 0, 0);
    let sampler = runner
        .create_sampler(&strata_shader::descriptor::SamplerDescriptor::decode([
            0x92,
            0,
            0x0500_0000,
            0,
        ]))
        .unwrap();
    let mut images: BTreeMap<(u64, bool, bool), (GpuImage, vk::Format, [u32; 3])> = BTreeMap::new();
    let mut stored = std::collections::BTreeSet::new();
    let mut bindings = ImageBindings::default();
    for (u, b) in uses.iter().zip(binds) {
        let (Origin::Load { base, offset }, Some(b)) = (&u.resource, b) else {
            continue;
        };
        let Origin::Pair { lo, .. } = &**base else {
            continue;
        };
        let table = match **lo {
            Origin::User(4) => 0,
            Origin::User(5) => 1,
            _ => continue,
        };
        let word = |k: usize| {
            let at = *offset as usize + k * 4;
            u32::from_le_bytes(roots[table][at..at + 4].try_into().unwrap())
        };
        let address = (u64::from(word(0)) | u64::from(word(1) & 0xff) << 32) << 8;
        let writes = matches!(b, ImageBinding::Storage(_));
        let shared = (word(1) >> 20) & 0x1ff == 81;
        // IMG_FORMAT 5 is the stencil plane; any other view there is of the depth.
        let stencil = (word(1) >> 20) & 0x1ff == 5;
        let found = saved.get(&address).and_then(|v| {
            v.iter()
                .find(|f| !stencil && f.0 == vk::Format::D32_SFLOAT_S8_UINT)
                .or(v.iter().find(|f| f.0 == vk::Format::R32_SFLOAT))
                .or(v.first())
        });
        let Some((format, [w, h, d], file)) = found else {
            println!("table {table} +{offset:#x}: {address:#x} not saved");
            continue;
        };
        // IMG_FORMAT 81 is 5_9_9_9: the same bytes as its 32-bit store view.
        let format = match (
            shared || *format == vk::Format::E5B9G9R9_UFLOAT_PACK32,
            writes,
        ) {
            (true, false) => vk::Format::E5B9G9R9_UFLOAT_PACK32,
            (true, true) => vk::Format::R32_SFLOAT,
            _ if *format == vk::Format::D32_SFLOAT_S8_UINT => vk::Format::R32_SFLOAT,
            _ => *format,
        };
        if writes {
            stored.insert((address, true, stencil));
        }
        let (img, ..) = images.entry((address, writes, stencil)).or_insert_with(|| {
            let shape = match word(3) >> 28 {
                10 => ImageShape::D3 { depth: *d },
                11 => ImageShape::Cube { cubes: *d / 6 },
                _ => ImageShape::D2 { layers: *d },
            };
            let img = runner
                .create_image(&ImageSpec {
                    format,
                    width: *w,
                    height: *h,
                    shape,
                    mips: 1,
                    storage: writes,
                    // The stencil plane (IMG_FORMAT 5) reads in green; captures
                    // up to run G304 hold T#s with it in red, which
                    // `STRATA_CS_STENCIL_RED` brings back.
                    components: if (word(1) >> 20) & 0x1ff == 5
                        && file
                            .with_file_name(format!(
                                "img-{address:x}-D32_SFLOAT_S8_UINT-{w}x{h}x1.bin"
                            ))
                            .exists()
                        && std::env::var_os("STRATA_CS_STENCIL_RED").is_none()
                    {
                        vk::ComponentMapping {
                            r: vk::ComponentSwizzle::ZERO,
                            g: vk::ComponentSwizzle::R,
                            b: vk::ComponentSwizzle::ZERO,
                            a: vk::ComponentSwizzle::ONE,
                        }
                    } else {
                        vk::ComponentMapping {
                            r: vk::ComponentSwizzle::R,
                            g: vk::ComponentSwizzle::G,
                            b: vk::ComponentSwizzle::B,
                            a: vk::ComponentSwizzle::A,
                        }
                    },
                })
                .unwrap();
            let mut texels = std::fs::read(file).unwrap();
            if texels.len() == (*w * *h * *d) as usize * 8 && format == vk::Format::R32_SFLOAT {
                // Depth and stencil beside each other.
                texels = texels
                    .chunks_exact(8)
                    .flat_map(|t| &t[..4])
                    .copied()
                    .collect();
            }
            runner.upload_image(&img, &texels).unwrap();
            (img, format, [*w, *h, *d])
        });
        match b {
            ImageBinding::Sampled(s) => bindings.set_texture_dim(s, img.view, Some(sampler), u.dim),
            ImageBinding::Fetched(s) => bindings.set_texture_dim(s, img.view, None, u.dim),
            ImageBinding::Storage(s) => bindings.set_storage(s, img.view),
        }
    }
    println!("bound {} images, {} stored", images.len(), stored.len());
    let opts = BuildOptions {
        console_wave,
        compute_inputs,
        ..BuildOptions::default()
    };
    let compiled =
        strata_shader::compile_rdna2_with(&program.words, program.workgroup_size.unwrap(), &opts)
            .unwrap();
    let mut push = [0u8; 128];
    for (bytes, word) in push.chunks_exact_mut(4).zip(&user) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    let groups: Vec<u32> = std::env::var("STRATA_CS_GROUPS")
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let hash = strata_gpu::runner::spirv_hash(&compiled.spirv);
    println!("SPIR-V {hash:016x}, {} words", compiled.spirv.len());
    if let Some(out) = std::env::var_os("STRATA_CS_OUT") {
        let bytes: Vec<u8> = compiled
            .spirv
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        std::fs::write(PathBuf::from(out).join("program.spv"), bytes).unwrap();
    }
    if let Some(d) = runner.driver_shader(&compiled.spirv).unwrap() {
        println!(
            "driver: {} VGPRs, {} SGPRs, {} scratch bytes, {} code bytes",
            d.vgprs, d.sgprs, d.scratch_bytes, d.code_bytes
        );
        if let Some(out) = std::env::var_os("STRATA_CS_OUT") {
            std::fs::write(PathBuf::from(out).join("driver.txt"), d.disassembly).unwrap();
        }
    }
    // `STRATA_CS_TIMES=N`: the card's time for the dispatch, of N.
    if let Ok(times) = std::env::var("STRATA_CS_TIMES") {
        let mut ns = runner
            .time_dispatch(
                &compiled.spirv,
                &push,
                [groups[0], groups[1], groups[2]],
                &bindings,
                times.parse().unwrap(),
            )
            .unwrap();
        ns.sort_by(f64::total_cmp);
        println!(
            "GPU ms: best {:.3}, median {:.3}",
            ns[0] / 1e6,
            ns[ns.len() / 2] / 1e6
        );
    }
    runner
        .dispatch_spirv_bound(
            &compiled.spirv,
            &push,
            [groups[0], groups[1], groups[2]],
            None,
            &bindings,
        )
        .unwrap();
    if let Some(out) = std::env::var_os("STRATA_CS_OUT") {
        for key in &stored {
            let (img, format, [w, h, d]) = &images[key];
            let size = (w * h * d) as usize * texel_bytes(*format);
            let bytes = runner.read_image(img, size).unwrap();
            let name = format!("{:x}-{format:?}-{w}x{h}x{d}.bin", key.0);
            std::fs::write(PathBuf::from(&out).join(name), bytes).unwrap();
        }
        // The buffers it changed, unless they are on the card.
        if on_card.is_none() {
            let all = unsafe { buffer.as_slice::<u8>(size as usize) };
            for (address, before) in &memory {
                let now = &all[place[address] as usize..][..before.len()];
                let title = |b: &[u8]| {
                    let mut words: Vec<u32> = b
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                        .collect();
                    patch(&mut words);
                    words
                };
                if title(before) != title(now) && now != &before[..] {
                    let name = format!("mem-{address:x}.bin");
                    std::fs::write(PathBuf::from(&out).join(name), now).unwrap();
                }
            }
        }
    }
}
