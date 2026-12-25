//! Counts how the host can find the buffers saved title shaders read:
//! directly, by numbers of the dispatch's constants
//! (`strata_shader::scalar_index`), by fields of records
//! (`strata_shader::record_index`), or not.
//!
//! `cargo run --release -p strata-shader --example read_survey -- [-v] <dir or shader.bin>...`

use strata_shader::ext::Mem;
use strata_shader::rdna2::Inst;
use strata_shader::resource::{Origin, ResourceKind, trace_descriptors};

fn main() {
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    let mut verbose = false;
    for a in std::env::args().skip(1) {
        if a == "-v" {
            verbose = true;
            continue;
        }
        match std::fs::read_dir(&a) {
            Ok(d) => files.extend(d.flatten().map(|e| e.path())),
            Err(_) => files.push(a.into()),
        }
    }
    files.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let total = std::sync::Mutex::new([0usize; 5]);
    std::thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(f) = files.get(i) else { return };
                    let Ok(bytes) = std::fs::read(f) else {
                        continue;
                    };
                    let name = f.file_name().unwrap_or_default().to_string_lossy();
                    for p in strata_shader::coverage::extract_programs(&name, &bytes) {
                        let n = one(&name, &p.words, verbose);
                        let mut t = total.lock().unwrap();
                        t.iter_mut().zip(n).for_each(|(t, n)| *t += n);
                    }
                }
            });
        }
    });
    println!(
        "TOTAL [direct, constants, records, unknown, by address] {:?}",
        total.lock().unwrap()
    );
}

fn one(name: &str, words: &[u32], verbose: bool) -> [usize; 5] {
    let mut n = [0usize; 5];
    let Ok(insts) = strata_shader::rdna2::decode_program(words) else {
        return n;
    };
    let uses = trace_descriptors(&insts);
    let load = |pc: usize| {
        insts
            .binary_search_by_key(&pc, |d| d.pc)
            .is_ok_and(|at| match &insts[at].inst {
                Inst::BufferLoad { .. } => true,
                Inst::Ext(x) => matches!(x.memory(), Some((Mem::Buffer { .. }, false))),
                _ => false,
            })
    };
    let begun = std::time::Instant::now();
    let indexed = strata_shader::scalar_index::trace_indexed(&insts, &uses, |u| load(u.pc));
    let first = begun.elapsed();
    let picks = strata_shader::record_index::trace_picks(&insts, &uses, |u| {
        load(u.pc) && !indexed.contains_key(&u.pc)
    });
    let second = begun.elapsed() - first;
    let mut left: Vec<String> = Vec::new();
    for u in &uses {
        if u.kind != ResourceKind::Buffer || !load(u.pc) {
            continue;
        }
        let direct = u.contiguous
            && matches!(
                u.resource,
                Origin::User(_) | Origin::Load { .. } | Origin::LoadDyn { .. }
            );
        let k = if direct {
            0
        } else if indexed.contains_key(&u.pc) {
            1
        } else if matches!(picks.get(&u.pc), Some(Some(_))) {
            2
        } else {
            let why = format!("{} contiguous {}", u.resource, u.contiguous);
            if !left.contains(&why) {
                left.push(why);
            }
            3
        };
        n[k] += 1;
    }
    n[4] = insts
        .iter()
        .filter(|d| matches!(d.inst, Inst::GlobalLoad { .. } | Inst::GlobalLoadSub { .. }))
        .count();
    if n[1..].iter().any(|&n| n != 0) {
        println!(
            "{name}: {n:?} {:.1} + {:.1} ms{}",
            first.as_secs_f64() * 1e3,
            second.as_secs_f64() * 1e3,
            left.iter().map(|l| format!(" | {l}")).collect::<String>()
        );
    }
    if verbose {
        let mut said = Vec::new();
        for i in indexed.values().flatten() {
            if !said.contains(&i) {
                said.push(i);
                println!("    [{}]+{:#x} + {:?}", i.table, i.offset, i.index);
            }
        }
    }
    n
}
