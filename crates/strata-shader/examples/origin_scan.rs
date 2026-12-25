//! Lists the descriptors of saved title shaders that are traced to a table
//! offset no table has (64 KiB and up: a number some other value left in the
//! register the offset was traced through).
//!
//! `cargo run -p strata-shader --example origin_scan -- <dir or shader.bin>...`

use strata_shader::resource::{
    ImageBinding, MAX_IMAGE_SLOTS, Origin, TABLE_SLOTS, planned_image_bindings, trace_descriptors,
};

fn far(o: &Origin) -> bool {
    match o {
        Origin::Load { base, offset } | Origin::Table { base, offset } => {
            !(-0x1_0000..0x1_0000).contains(offset) || far(base)
        }
        Origin::LoadDyn { base, offset, .. } => {
            !(-0x1_0000..0x1_0000).contains(offset) || far(base)
        }
        _ => false,
    }
}

fn main() {
    let mut files = Vec::new();
    for a in std::env::args().skip(1) {
        match std::fs::read_dir(&a) {
            Ok(d) => files.extend(d.flatten().map(|e| e.path())),
            Err(_) => files.push(a.into()),
        }
    }
    files.sort();
    let (mut programs, mut uses, mut bad, mut bad_programs) = (0, 0, 0, 0);
    for f in files {
        let Ok(bytes) = std::fs::read(&f) else {
            continue;
        };
        let name = f
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        for p in strata_shader::coverage::extract_programs(&name, &bytes) {
            let Ok(insts) = strata_shader::rdna2::decode_program(&p.words) else {
                continue;
            };
            programs += 1;
            let mut here = 0;
            let traced = trace_descriptors(&insts);
            let top = planned_image_bindings(&insts, &traced, 0, 0)
                .into_iter()
                .flatten()
                .map(|b| match b {
                    ImageBinding::Sampled(s)
                    | ImageBinding::Fetched(s)
                    | ImageBinding::Storage(s) => s,
                })
                .max()
                .unwrap_or(0);
            if top + TABLE_SLOTS >= MAX_IMAGE_SLOTS {
                println!("SLOTS {name} {top}");
            }
            for u in traced {
                uses += 1;
                // One line per use, for a comparison of two builds.
                println!(
                    "{name} {:?} pc {} {:?} {}",
                    p.stage, u.pc, u.kind, u.resource
                );
                if far(&u.resource) {
                    here += 1;
                    println!("FAR {name} pc {} {}", u.pc, u.resource);
                }
            }
            bad += here;
            bad_programs += usize::from(here > 0);
        }
    }
    println!("TOTAL programs {programs}, uses {uses}, far {bad} in {bad_programs} programs");
}
