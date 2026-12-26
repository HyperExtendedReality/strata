//! Runs a title tiled-light pixel shader on the GPU over a draw capture: the
//! captured root tables and buffers (relocated into one buffer) and images.
//! Skipped without `STRATA_TITLE_SHADERS` and `STRATA_LIT_CAPTURES`
//! (folders separated by `;`, the first one's memory and tables are used).
//! `STRATA_LIT_SHADER` picks the program by part of its file name and
//! `STRATA_LIT_OUT` receives the two targets. Lights' looked-up textures are
//! off (`STRATA_DYN_LOOKUP=0` must be set), samplers are linear clamp.

use ash::vk;
use std::collections::BTreeMap;
use std::path::PathBuf;
use strata_gpu::graphics::{DrawArgs, GraphicsPsoState};
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::ComputeRunner;
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::{BuildOptions, Stage};

const W: u32 = 1280;
const H: u32 = 720;

fn format_of(name: &str) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match name {
        "R32_SFLOAT" => F::R32_SFLOAT,
        "R32G32B32A32_SFLOAT" => F::R32G32B32A32_SFLOAT,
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

#[test]
fn a_tiled_light_pixel_shader_over_a_capture() {
    let (Some(shaders), Some(captures)) = (
        std::env::var_os("STRATA_TITLE_SHADERS"),
        std::env::var_os("STRATA_LIT_CAPTURES"),
    ) else {
        return;
    };
    assert_eq!(std::env::var("STRATA_DYN_LOOKUP").as_deref(), Ok("0"));
    let which = std::env::var("STRATA_LIT_SHADER").unwrap_or("MATERIAL_SKIN".into());
    let path = std::fs::read_dir(shaders)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            let n = p.to_string_lossy();
            n.contains(&which) && n.ends_with(".bin")
        })
        .expect("shader");
    let program = strata_shader::coverage::extract_programs(
        &path.to_string_lossy(),
        &std::fs::read(&path).unwrap(),
    )
    .remove(0);
    // `STRATA_LIT_CUT=pc:a,b,c,d` ends the program at dword `pc` (top level
    // only) by exporting those VGPRs: to look at a value on the way.
    let mut program = program;
    if let Ok(cut) = std::env::var("STRATA_LIT_CUT") {
        let (pc, regs) = cut.split_once(':').unwrap();
        let regs: Vec<u8> = regs.split(',').map(|v| v.parse().unwrap()).collect();
        let pc: usize = pc.parse().unwrap();
        program.words.truncate(pc);
        program.words.extend(strata_shader::rdna2::encode::exp(
            0,
            0xf,
            [regs[0], regs[1], regs[2], regs[3]],
            true,
            false,
        ));
        program.words.push(strata_shader::rdna2::encode::s_endpgm());
    }
    // `STRATA_LIT_PROBE=pc:a,b,c,d` ends the lanes that get to dword `pc`
    // (anywhere, in loops too) by exporting those VGPRs (`sN`: that SGPR); the others go on. `pc:u,a,b,c,d`
    // shows them as unsigned integers.
    if let Ok(probe) = std::env::var("STRATA_LIT_PROBE") {
        let (pc, regs) = probe.split_once(':').unwrap();
        let whole = regs.strip_prefix("u,");
        let mut words: Vec<u32> = Vec::new();
        let r: Vec<u8> = (0u8..)
            .zip(whole.unwrap_or(regs).split(','))
            .map(|(k, v)| match v.strip_prefix('s') {
                // v_mov_b32 vk, sN
                Some(s) => {
                    let from: u32 = s.parse().unwrap();
                    words.push(0x7e00_0200 | u32::from(k) << 17 | from);
                    k
                }
                None => v.parse().unwrap(),
            })
            .collect();
        let pc: usize = pc.parse().unwrap();
        // v_cvt_f32_u32 vN, vN
        words.extend(
            r.iter()
                .filter(|_| whole.is_some())
                .map(|&v| 0x7e00_0000 | u32::from(v) << 17 | 6 << 9 | (256 + u32::from(v))),
        );
        words.extend(strata_shader::rdna2::encode::exp(
            0,
            0xf,
            [r[0], r[1], r[2], r[3]],
            true,
            false,
        ));
        words.push(strata_shader::rdna2::encode::s_endpgm());
        program.words[pc..pc + words.len()].copy_from_slice(&words);
    }
    // `STRATA_LIT_POKE=pc:hex,hex;pc:hex` replaces dwords.
    for poke in std::env::var("STRATA_LIT_POKE")
        .iter()
        .flat_map(|v| v.split(';'))
    {
        let (pc, new) = poke.split_once(':').unwrap();
        let pc: usize = pc.parse().unwrap();
        for (k, w) in new.split(',').enumerate() {
            program.words[pc + k] = u32::from_str_radix(w, 16).unwrap();
        }
    }
    let folders: Vec<PathBuf> = captures
        .to_string_lossy()
        .split(';')
        .map(PathBuf::from)
        .collect();

    // Saved images by address: (format, width, height, slices, file).
    let mut saved: BTreeMap<u64, Vec<(vk::Format, u32, u32, u32, PathBuf)>> = BTreeMap::new();
    for dir in &folders {
        for path in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let parts: Vec<&str> = name.split('-').collect();
            let ["img", at, format, size] = parts[..] else {
                continue;
            };
            let Some(format) = format_of(format) else {
                continue;
            };
            let n: Vec<u32> = size.split('x').map(|v| v.parse().unwrap()).collect();
            let at = u64::from_str_radix(at, 16).unwrap();
            saved
                .entry(at)
                .or_default()
                .push((format, n[0], n[1], n[2], path));
        }
    }
    // Saved memory by address.
    let mut memory: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    for path in std::fs::read_dir(&folders[0])
        .unwrap()
        .map(|e| e.unwrap().path())
    {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        if let Some(at) = name.strip_prefix("mem-") {
            let at = u64::from_str_radix(at, 16).unwrap();
            memory.insert(at, std::fs::read(&path).unwrap());
        }
    }
    let text = std::fs::read_to_string(folders[0].join("draw.txt")).unwrap();
    let line = text.lines().find(|l| l.starts_with("user [")).unwrap();
    let mut user: Vec<u32> = line[6..line.find(']').unwrap()]
        .split(", ")
        .map(|w| u32::from_str_radix(w, 16).unwrap())
        .collect();
    user.resize(32, 0);
    // s8, s9 and s14 are 32-bit pointers; s31 is their high half.
    let table_at = |u: &[u32], n: usize| u64::from(u[n]) | u64::from(u[31]) << 32;
    let roots = [8usize, 9].map(|n| memory.get(&table_at(&user, n)).cloned().unwrap_or_default());
    // The lights' texture table is indexed far past what was saved.
    memory
        .entry(table_at(&user, 14))
        .or_default()
        .resize(0x40_0000, 0);

    let runner = ComputeRunner::new().unwrap();
    // One buffer: each region at its address's offset in a page, then zeros
    // that pointers to memory the capture lacks are sent to.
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
    let bda = buffer.bda;
    let all = unsafe { buffer.as_mut_slice::<u8>(size as usize) };
    all.fill(0);
    let moved = |address: u64| -> Option<u64> {
        let (&base, &start) = place.range(..=address).next_back()?;
        (address - base < memory[&base].len() as u64).then(|| bda + start + (address - base))
    };
    let (mut patched, mut lost) = (0, 0);
    let mut patch = |words: &mut [u32]| {
        let mut i = 0;
        while i + 1 < words.len() {
            let (lo, hi) = (words[i], words[i + 1]);
            let address = u64::from(lo) | u64::from(hi & 0xffff) << 32;
            if hi & 0xffff == 3 {
                // A V# the capture has no memory for reads zeros.
                let new = moved(address).or_else(|| {
                    let buffer_form = words.get(i + 3).is_some_and(|w| w & 0xfff == 0xfac);
                    buffer_form.then(|| {
                        lost += 1;
                        bda + zeros
                    })
                });
                if let Some(new) = new {
                    words[i] = new as u32;
                    words[i + 1] = hi & 0xffff_0000 | (new >> 32) as u32;
                    patched += 1;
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
    for n in [8, 9, 14] {
        user[n] = moved(table_at(&user, n)).expect("table saved") as u32;
    }
    patch(&mut user[..4]);
    user[31] = (bda >> 32) as u32;
    println!("pointers moved {patched}, to zeros {lost}");

    let decoded = strata_shader::rdna2::decode_program(&program.words).unwrap();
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
    let mut images: BTreeMap<(usize, i32), GpuImage> = BTreeMap::new();
    let mut bindings = ImageBindings::default();
    let mut missing = std::collections::BTreeSet::new();
    for (u, b) in uses.iter().zip(binds) {
        let (Origin::Load { base, offset }, Some(b)) = (&u.resource, b) else {
            continue;
        };
        let Origin::Pair { lo, .. } = &**base else {
            continue;
        };
        let table = match **lo {
            Origin::User(8) => 0,
            Origin::User(9) => 1,
            _ => continue,
        };
        let word = |k: usize| {
            let at = *offset as usize + k * 4;
            u32::from_le_bytes(roots[table][at..at + 4].try_into().unwrap())
        };
        let address = (u64::from(word(0)) | u64::from(word(1) & 0xff) << 32) << 8;
        let kind = word(3) >> 28;
        let found = saved.get(&address).and_then(|v| {
            // A depth image is saved in its own format too.
            v.iter()
                .find(|f| f.0 == vk::Format::R32_SFLOAT)
                .or(v.first())
        });
        let Some((format, w, h, n, file)) = found else {
            missing.insert((*offset, address, kind));
            continue;
        };
        // IMG_FORMAT 81 is 5_9_9_9: saved under its 32-bit store view when no
        // sampled view was made; the bytes are the same.
        let format = if (word(1) >> 20) & 0x1ff == 81
            && std::env::var_os("STRATA_LIT_E5_AS_R32").is_none()
        {
            &vk::Format::E5B9G9R9_UFLOAT_PACK32
        } else {
            format
        };
        let img = images.entry((table, *offset)).or_insert_with(|| {
            let shape = match kind {
                10 => ImageShape::D3 { depth: *n },
                11 => ImageShape::Cube { cubes: *n / 6 },
                _ => ImageShape::D2 { layers: *n },
            };
            let img = runner
                .create_image(&ImageSpec {
                    format: *format,
                    width: *w,
                    height: *h,
                    shape,
                    mips: 1,
                    storage: false,
                    components: Default::default(),
                })
                .unwrap();
            runner
                .upload_image(&img, &std::fs::read(file).unwrap())
                .unwrap();
            img
        });
        if std::env::var_os("STRATA_LIT_SPV").is_some() {
            println!("pc {} table {table} +{offset:#x}: {b:?} {kind}", u.pc);
        }
        match b {
            ImageBinding::Sampled(s) => bindings.set_texture_dim(s, img.view, Some(sampler), u.dim),
            ImageBinding::Fetched(s) => bindings.set_texture_dim(s, img.view, None, u.dim),
            ImageBinding::Storage(s) => bindings.set_storage(s, img.view),
        }
    }
    println!(
        "bound {} images; not saved (default): {missing:x?}",
        images.len()
    );

    let opts = |stage| BuildOptions {
        stage,
        console_wave: strata_shader::wave::console_wave(&program.words),
        ps_input_vgprs: Some(strata_shader::geometry::PsInputVgprs {
            persp_center: Some(0),
            pos_x: Some(2),
            pos_y: Some(3),
            total_vgprs: 4,
            ..Default::default()
        }),
        ps_cb_shader_mask: std::env::var("STRATA_LIT_MASK").map_or(0xff, |v| v.parse().unwrap()),
        ..BuildOptions::default()
    };
    let ps = strata_shader::compile_rdna2_with(&program.words, [1, 1, 1], &opts(Stage::Pixel))
        .unwrap()
        .spirv;
    if let Some(out) = std::env::var_os("STRATA_LIT_SPV") {
        let bytes: Vec<u8> = ps.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
    }
    let vs = strata_shader::compile_rdna2_with(
        &strata_shader::test_kernels::fullscreen_triangle_vs(),
        [1, 1, 1],
        &BuildOptions {
            stage: Stage::Vertex,
            ..BuildOptions::default()
        },
    )
    .unwrap()
    .spirv;
    // `STRATA_LIT_VS=file.spv:vertices:instances` draws with that vertex
    // shader: the title draws a square for each tile, whose pixels share
    // waves with other tiles', which one triangle never does.
    let other = std::env::var("STRATA_LIT_VS").ok().map(|v| {
        let mut p = v.rsplitn(3, ':');
        let instances: u32 = p.next().unwrap().parse().unwrap();
        let vertices: u32 = p.next().unwrap().parse().unwrap();
        let spirv: Vec<u32> = std::fs::read(p.next().unwrap())
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (spirv, vertices, instances)
    });
    let (vs, vertex_count, instance_count) = other.unwrap_or((vs, 3, 1));
    let target = |format| {
        runner
            .create_image(&ImageSpec {
                format,
                width: W,
                height: H,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: Default::default(),
            })
            .unwrap()
    };
    let color = target(vk::Format::R16G16B16A16_SFLOAT);
    let extra = target(vk::Format::R32_SFLOAT);
    runner
        .clear_image_aspects(&color, false, false, [0; 4], 0.0, 0)
        .unwrap();
    let push: Vec<u8> = user.iter().flat_map(|w| w.to_le_bytes()).collect();
    runner
        .draw_spirv_with_state(
            &vs,
            &ps,
            &push,
            DrawArgs {
                vertex_count,
                instance_count,
                first_vertex: 0,
                first_instance: 0,
            },
            &[&color, &extra],
            None,
            None,
            &bindings,
            &GraphicsPsoState {
                cull_mode: vk::CullModeFlags::NONE,
                ..GraphicsPsoState::default()
            },
        )
        .unwrap();
    let got = runner.read_image(&color, (W * H * 8) as usize).unwrap();
    let written = got.chunks_exact(8).filter(|p| p[..6] != [0; 6]).count();
    println!("{written} pixels with colour");
    if let Some(out) = std::env::var_os("STRATA_LIT_OUT") {
        std::fs::write(&out, &got).unwrap();
        let second = runner.read_image(&extra, (W * H * 4) as usize).unwrap();
        std::fs::write(PathBuf::from(out).with_extension("mrt1"), second).unwrap();
    }
    runner.free_bda_buffer(buffer);
    drop((color, extra, images));
}
