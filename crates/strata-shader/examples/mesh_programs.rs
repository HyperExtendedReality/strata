//! Translates every mesh program under a folder as the mesh emulation does and
//! prints, per file: SPIR-V words, vertices, primitives, parameters, wave.
//! A second folder also receives each expansion pass as `.spv` and as a
//! recipe `.json` for `blob_bench`.
use std::sync::atomic::{AtomicUsize, Ordering};
use strata_shader::container::{fssm_blocks, fssm_stage_io};
use strata_shader::geometry::{MeshShaderDesc, translate_mesh_emulated_for_pixel};

fn one(path: &std::path::Path, out: Option<&str>) -> String {
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    let Ok(bytes) = std::fs::read(path) else {
        return format!("{name} unreadable");
    };
    let io = fssm_blocks(&bytes).into_iter().map(|b| fssm_stage_io(&b));
    let Some((info, wave64)) = io.clone().find_map(|io| Some((io.ms_info?, io.ms_wave64))) else {
        return format!("{name} no mesh stage");
    };
    let desc = MeshShaderDesc {
        console_wave: wave64.map_or(0, |w| if w { 64 } else { 32 }),
        workgroup_size: [info.threads.clamp(1, 1024), 1, 1],
        max_vertices: info.max_vertices.clamp(1, 256),
        max_primitives: info.max_primitives.clamp(1, 256),
        ..Default::default()
    };
    let all: Vec<u8> = (0..32).collect();
    let programs = strata_shader::coverage::extract_programs(&name, &bytes);
    let Some(p) = programs.first() else {
        return format!("{name} no program");
    };
    match translate_mesh_emulated_for_pixel(&p.words, &desc, &all) {
        Err(e) => format!("{name} REFUSED {e:?}"),
        Ok(m) => {
            if let Some(out) = out {
                let bytes: Vec<u8> = m.compute.iter().flat_map(|w| w.to_le_bytes()).collect();
                let json = format!("{{\"Compute\":{{\"code\":{:?}}}}}", m.compute);
                std::fs::write(format!("{out}/{name}.spv"), bytes).expect("written");
                std::fs::write(format!("{out}/{name}.json"), json).expect("written");
            }
            format!(
                "{name} ok {} words {} v {} p {} params {:?} wave {}",
                p.words.len(),
                m.compute.len(),
                m.max_vertices,
                m.max_primitives,
                m.param_locations,
                desc.console_wave
            )
        }
    }
}

fn main() {
    let dir = std::env::args().nth(1).expect("folder of mesh containers");
    let out = std::env::args().nth(2);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("readable folder")
        .filter_map(|e| Some(e.ok()?.path()))
        .collect();
    files.sort();
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, |n| (n.get() * 3 / 4).max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, || {
                    while let Some(f) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                        println!("{}", one(f, out.as_deref()));
                    }
                })
                .expect("a thread");
        }
    });
}
