//! Lists the buffers saved title shaders store to through a table, and the
//! record fields that pick them (`strata_shader::record_index`).
//!
//! `cargo run -p strata-shader --example record_picks -- <dir or shader.bin>...`

use strata_shader::ext::Mem;
use strata_shader::rdna2::Inst;
use strata_shader::record_index::trace_picks;
use strata_shader::resource::{Origin, ResourceKind, trace_descriptors};

fn readable(o: &Origin) -> bool {
    matches!(
        o,
        Origin::User(_) | Origin::Load { .. } | Origin::LoadDyn { .. } | Origin::Table { .. }
    )
}

fn main() {
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for a in std::env::args().skip(1) {
        match std::fs::read_dir(&a) {
            Ok(d) => files.extend(d.flatten().map(|e| e.path())),
            Err(_) => files.push(a.into()),
        }
    }
    files.sort();
    let (mut programs, mut stores, mut known) = (0, 0, 0);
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
            let uses = trace_descriptors(&insts);
            // Why a store of it cannot be followed at all.
            let lost = insts.iter().find_map(|d| {
                let global = match &d.inst {
                    Inst::GlobalStore { .. }
                    | Inst::GlobalStoreSub { .. }
                    | Inst::GlobalAtomic { .. } => true,
                    Inst::Ext(x) => matches!(x.memory(), Some((Mem::Global { .. }, true))),
                    _ => false,
                };
                if global {
                    return Some(format!("pc {} to an address", d.pc));
                }
                let buffer = match &d.inst {
                    Inst::BufferStore { .. } | Inst::BufferAtomic { .. } => true,
                    Inst::Ext(x) => matches!(x.memory(), Some((Mem::Buffer { .. }, true))),
                    _ => false,
                };
                let u = uses
                    .iter()
                    .find(|u| u.pc == d.pc && u.kind == ResourceKind::Buffer);
                (buffer && !u.is_some_and(|u| u.contiguous && readable(&u.resource)))
                    .then(|| format!("pc {} from {:?}", d.pc, u.map(|u| u.resource.to_string())))
            });
            if let Some(why) = lost {
                println!("LOST {name}: {why}");
            }
            let begun = std::time::Instant::now();
            let picks = trace_picks(&insts, &uses, |u| {
                insts
                    .binary_search_by_key(&u.pc, |d| d.pc)
                    .is_ok_and(|at| match &insts[at].inst {
                        Inst::BufferStore { .. } | Inst::BufferAtomic { .. } => true,
                        Inst::Ext(x) => matches!(x.memory(), Some((Mem::Buffer { .. }, true))),
                        _ => false,
                    })
            });
            if picks.is_empty() {
                continue;
            }
            programs += 1;
            stores += picks.len();
            let found = picks.values().flatten().count();
            known += found;
            println!(
                "{name}: {found} of {} known, {:.1} ms",
                picks.len(),
                begun.elapsed().as_secs_f64() * 1e3
            );
            let mut said = Vec::new();
            for p in picks.values().flatten() {
                let mut line = format!("    [{}]+{:#x} range {:?}:", p.table, p.offset, p.range);
                for f in &p.fields {
                    line += &format!(
                        " (({}.{:#x} >> {}) & {:#x}) << {}",
                        f.records, f.at, f.shr, f.mask, f.shl
                    );
                }
                if !said.contains(&line) {
                    said.push(line);
                }
            }
            said.sort();
            said.iter().for_each(|l| println!("{l}"));
        }
    }
    println!("TOTAL programs {programs}, stores {stores}, known {known}");
}
