//! Lists the title's image accesses whose T# the branch taken picks, with
//! what lies between the join and the access.
use strata_shader::resource::ResourceKind;
fn main() {
    for dir in std::env::args().skip(1) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.extension().is_none_or(|x| x != "bin") {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            for prog in strata_shader::coverage::extract_programs(&name, &bytes) {
                let Ok(d) = strata_shader::rdna2::decode_program(&prog.words) else {
                    continue;
                };
                let branches: Vec<(usize, usize)> = d
                    .iter()
                    .filter_map(|i| strata_shader::rdna2::branch_target(&i.inst).map(|t| (i.pc, t)))
                    .collect();
                for u in strata_shader::resource::trace_descriptors(&d) {
                    if !u.split || u.kind == ResourceKind::Buffer {
                        continue;
                    }
                    // Joins at or before the access, latest first.
                    let mut joins: Vec<usize> = branches
                        .iter()
                        .map(|b| b.1)
                        .filter(|&t| t <= u.pc)
                        .collect();
                    joins.sort_unstable();
                    joins.dedup();
                    let j = joins.last().copied().unwrap_or(0);
                    let from: Vec<usize> =
                        branches.iter().filter(|b| b.1 == j).map(|b| b.0).collect();
                    let inside = branches.iter().filter(|b| b.0 >= j && b.0 < u.pc).count();
                    println!(
                        "{name} {:?} pc {} s{} {} join {j} from {from:?} branches between {inside}",
                        u.kind, u.pc, u.first_sgpr, u.resource
                    );
                }
            }
        }
    }
}
