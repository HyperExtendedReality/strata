//! Every instruction form of a list, run as a compute program of its own on the
//! GPU, against results worked out elsewhere: all registers it may write, in
//! every lane, for several inputs with the edge values of its type.
//!
//! The list is a file made outside this repository, named by
//! `STRATA_INSTRUCTION_CASES`; without it there is nothing to do.
//! `STRATA_INSTRUCTION_PART=i/n` runs every n-th case from the i-th.

use strata_gpu::runner::ComputeRunner;

/// The program stores the mode register here, which translated code has not.
const SLOT_MODE: usize = 6;

const KINDS: [&str; 4] = ["value", "step", "zero-sign", "nan"];

/// What is wrong with the results of one instruction, by [`KINDS`]: how often,
/// and the first of it.
#[derive(Default)]
struct Kinds {
    checked: usize,
    wrong: [(usize, String); 4],
}

/// Which of [`KINDS`] `got` for `want` is.
fn kind(got: u32, want: u32) -> usize {
    let nan = |v: u32| v & 0x7fff_ffff > 0x7f80_0000;
    let (a, b) = ([got & 0xffff, got >> 16], [want & 0xffff, want >> 16]);
    let near = |a: u32, b: u32| a.abs_diff(b) <= 1;
    if (got ^ want) == 1 << 31 && got << 1 == 0 {
        2
    } else if nan(got) && nan(want) {
        3
    } else if near(got, want) || (near(a[0], b[0]) && near(a[1], b[1])) {
        1
    } else {
        0
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn word(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
}

fn words(b: &[u8]) -> Vec<u32> {
    let (w, _) = b.as_chunks::<4>();
    w.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

#[test]
#[ignore = "needs a list of cases"]
fn instructions_give_the_expected_results() {
    let Ok(path) = std::env::var("STRATA_INSTRUCTION_CASES") else {
        eprintln!("no STRATA_INSTRUCTION_CASES: skipped");
        return;
    };
    let part = std::env::var("STRATA_INSTRUCTION_PART").ok();
    let (part, parts) = part
        .as_deref()
        .and_then(|p| p.split_once('/'))
        .map_or((0, 1), |(a, b)| (a.parse().unwrap(), b.parse().unwrap()));
    let list = std::fs::read(path).unwrap();
    let mut r = Reader(&list);
    let runner = ComputeRunner::new().unwrap();
    let mut buffer = runner.alloc_bda_buffer(1 << 17).unwrap();
    let (mut ran, mut n) = (0, 0usize);
    let mut refused = Vec::new();
    let mut wrong: std::collections::BTreeMap<String, Kinds> = Default::default();
    while !r.0.is_empty() {
        let [
            label,
            wave64,
            mode,
            code,
            half,
            s_used,
            s_end,
            v_end,
            groups,
        ] = std::array::from_fn(|_| r.word() as usize);
        let mut code = words(r.take(code * 4));
        if mode & 0xc == 0xc {
            // `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 3`, as the title does.
            code.splice(0..0, [0xba80_0881, 3]);
        }
        let label = String::from_utf8_lossy(r.take(label)).into_owned();
        let groups: Vec<[&[u8]; 3]> = (0..groups)
            .map(|_| [half, half, half / 4].map(|n| r.take(n)))
            .collect();
        n += 1;
        if n % parts != part {
            continue;
        }
        let lanes = if wave64 != 0 { 64 } else { 32 };
        let opts = strata_shader::ssa::BuildOptions {
            console_wave: lanes,
            ..Default::default()
        };
        let compiled = match strata_shader::compile_rdna2_with(&code, [lanes, 1, 1], &opts) {
            Ok(c) => c,
            Err(e) => {
                refused.push(format!("{label}: {e:?}"));
                continue;
            }
        };
        ran += 1;
        for (g, [input, expected, open]) in groups.into_iter().enumerate() {
            // SAFETY: a mapped buffer nothing on the GPU uses now.
            let at = unsafe { buffer.as_mut_slice::<u8>(2 * half) };
            at[..half].copy_from_slice(input);
            at[half..].fill(0);
            let mut push = [0u8; 128];
            push[..8].copy_from_slice(&buffer.bda.to_le_bytes());
            if let Err(e) = runner.dispatch_spirv(&compiled.spirv, &push, [1, 1, 1]) {
                refused.push(format!("{label}: {e:?}"));
                break;
            }
            // SAFETY: the dispatch is done.
            let got = words(&unsafe { buffer.as_slice::<u8>(2 * half) }[half..]);
            let want = words(expected);
            // (nor what is in no register, or not the same on every console)
            for d in (0..v_end).filter(|d| *d != SLOT_MODE && !(s_used..s_end).contains(d)) {
                if open[d] != 0 {
                    continue;
                }
                let name = label.split(' ').next().unwrap_or("").to_owned();
                let kinds = wrong.entry(name).or_default();
                kinds.checked += 1;
                if got[d] == want[d] {
                    continue;
                }
                let place = if d < s_end {
                    format!("scalar slot {d}")
                } else {
                    let (v, lane) = ((d - s_end) / lanes as usize, (d - s_end) % lanes as usize);
                    format!("vector {v} lane {lane}")
                };
                let kind = &mut kinds.wrong[kind(got[d], want[d])];
                kind.0 += 1;
                if kind.1.is_empty() {
                    kind.1 = format!(
                        "{label} mode {mode:#x} input {g}: {place} is {:#010x}, not {:#010x}",
                        got[d], want[d]
                    );
                }
            }
        }
    }
    runner.free_bda_buffer(buffer);
    wrong.retain(|_, k| k.wrong.iter().any(|w| w.0 != 0));
    eprintln!(
        "{ran} cases ran, {} refused, {} names wrong",
        refused.len(),
        wrong.len()
    );
    for r in refused.iter().take(40) {
        eprintln!("REFUSED {r}");
    }
    for (name, k) in &wrong {
        for (what, (n, first)) in KINDS.iter().zip(&k.wrong) {
            if *n != 0 {
                eprintln!("WRONG {what} {name} {n} of {}: {first}", k.checked);
            }
        }
    }
    assert!(refused.is_empty() && wrong.is_empty());
}
