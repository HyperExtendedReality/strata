//! How programs address their descriptor tables: for every table whose lowest
//! range does not start at 0, whether the program's own load offsets are the
//! ranges' offsets as they stand ("absolute") or counted from the lowest
//! ("relative"). `--print` prints each file's root layout instead.
use std::collections::{BTreeMap, HashMap};
use strata_shader::rdna2::{Inst, Operand, decode_program};

fn main() {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let print = args.first().is_some_and(|a| a == "--print");
    if print {
        args.remove(0);
    }
    let mut files = Vec::new();
    for a in &args {
        match std::fs::read_dir(a) {
            Ok(d) => files.extend(d.filter_map(|e| Some(e.ok()?.path()))),
            Err(_) => files.push(a.into()),
        }
    }
    files.sort();
    let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
    let mut shown: HashMap<&str, usize> = HashMap::new();
    for f in &files {
        let Ok(bytes) = std::fs::read(f) else {
            continue;
        };
        let layout = strata_shader::container::extract_fssm_root_layout(&bytes);
        if print {
            println!("{}", f.display());
            layout.iter().for_each(|p| println!("  {p:?}"));
            continue;
        }
        let mut tables: BTreeMap<(u8, u8), Vec<u32>> = BTreeMap::new();
        for p in layout.iter().filter(|p| p.root_type == 3) {
            let e = tables.entry((p.user_sgpr, p.slot)).or_default();
            e.push(p.table_offset_dwords * 4);
        }
        tables.retain(|_, v| !v.contains(&0));
        if tables.is_empty() {
            *tally.entry("no table off 0").or_default() += 1;
            continue;
        }
        let programs = strata_shader::coverage::extract_programs("p", &bytes);
        let Some(insts) = programs.first().and_then(|p| decode_program(&p.words).ok()) else {
            continue;
        };
        for ((sgpr, slot), ranges) in &tables {
            // SGPRs holding the table's address, in program order.
            let mut holds = vec![*sgpr];
            let mut loads: Vec<i64> = Vec::new();
            for i in &insts {
                match &i.inst {
                    Inst::SMovB32 { dst, src0 } => {
                        let from = matches!(src0, Operand::Sgpr(s) if holds.contains(s));
                        holds.retain(|h| h != dst);
                        if from {
                            holds.push(*dst);
                        }
                    }
                    Inst::SLoadDword {
                        sbase,
                        offset,
                        soffset: None,
                        dst,
                        count,
                    } => {
                        if holds.contains(sbase) {
                            loads.push(i64::from(*offset));
                        }
                        holds.retain(|h| !(*dst..dst.saturating_add(*count)).contains(h));
                    }
                    _ => {}
                }
            }
            let low = i64::from(*ranges.iter().min().unwrap());
            // Loads may start inside a range's array, never below it.
            let absolute = loads.iter().all(|&l| l >= low);
            let exact = loads
                .iter()
                .filter(|&&l| ranges.contains(&(l as u32)))
                .count();
            let relative = loads
                .iter()
                .filter(|&&l| ranges.contains(&((l + low) as u32)))
                .count();
            let kind = match (loads.is_empty(), absolute, exact, relative) {
                (true, ..) => "no fixed load seen",
                (_, true, e, r) if e > r => "absolute",
                (_, false, e, r) if r > e => "relative",
                _ => "unclear",
            };
            *tally.entry(kind).or_default() += 1;
            let n = shown.entry(kind).or_default();
            *n += 1;
            if *n <= 6 && kind != "no fixed load seen" {
                let name = f.file_stem().unwrap_or_default().to_string_lossy();
                println!("{kind}: {name} s{sgpr} slot {slot} ranges {ranges:?} loads {loads:?}");
            }
        }
    }
    println!("{tally:?}");
}
