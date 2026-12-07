//! Fixed-seed malformed-input tests: parsers and the RDNA2 translator must
//! return `Err` (or a result), never panic or hang, on arbitrary bytes.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use strata_shader::rdna2::encode::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn no_panic<T>(what: &str, seed: u64, f: impl FnOnce() -> T) {
    let t = Instant::now();
    let r = catch_unwind(AssertUnwindSafe(f));
    assert!(r.is_ok(), "{what} panicked (seed {seed})");
    assert!(
        t.elapsed() < Duration::from_secs(10),
        "{what} too slow (seed {seed})"
    );
}

#[test]
fn container_parsers_never_panic_on_random_bytes() {
    let mut rng = Rng(0x5eed_0001);
    for i in 0..400u64 {
        let len = (rng.next() % 600) as usize;
        let mut b = rng.bytes(len);
        // Bias toward plausible magics so deeper paths are reached.
        if i % 3 == 0 && b.len() >= 4 {
            b[..4].copy_from_slice(match i % 9 {
                0 => b"DXBC",
                3 => b"FSSM",
                _ => b"FSPX",
            });
        }
        no_panic("parse_dxbc", i, || {
            let _ = strata_shader::container::parse_dxbc(&b);
        });
        no_panic("parse_fssm", i, || {
            let _ = strata_shader::container::parse_fssm(&b);
            let _ = strata_shader::container::parse_fssm_signature_registers(&b);
        });
        no_panic("parse_fspx", i, || {
            let _ = strata_shader::container::parse_fspx(&b);
        });
        no_panic("parse_dxil", i, || {
            let _ = strata_shader::dxil::parse_dxil(&b);
        });
    }
}

#[test]
fn rdna2_translator_never_panics_on_random_words() {
    let mut rng = Rng(0x5eed_0002);
    for i in 0..300u64 {
        let n = 1 + (rng.next() % 64) as usize;
        let words: Vec<u32> = (0..n).map(|_| rng.next() as u32).collect();
        no_panic("compile_rdna2_to_spirv(random)", i, || {
            let _ = strata_shader::compile_rdna2_to_spirv(&words, [64, 1, 1]);
        });
        no_panic("decode_program(random)", i, || {
            let _ = strata_shader::rdna2::decode_program(&words);
        });
    }
}

#[test]
fn rdna2_translator_survives_mutated_valid_programs() {
    let mut base = global_load_dword(1, 0, 0, 0).to_vec();
    base.extend(v_mov_b32_literal(2, 1.0f32.to_bits()));
    base.extend(exp(12, 0xf, [1, 1, 2, 2], false, false));
    base.push(s_endpgm());
    let mut rng = Rng(0x5eed_0003);
    for i in 0..300u64 {
        let mut w = base.clone();
        for _ in 0..1 + rng.next() % 3 {
            let idx = (rng.next() as usize) % w.len();
            w[idx] ^= 1 << (rng.next() % 32);
        }
        if i % 5 == 0 {
            w.truncate((rng.next() as usize) % w.len() + 1);
        }
        no_panic("compile_rdna2_to_spirv(mutated)", i, || {
            let _ = strata_shader::compile_rdna2_to_spirv(&w, [8, 8, 1]);
        });
    }
    // Empty and degenerate workgroup sizes must be Err/Ok, not a panic.
    no_panic("empty", 0, || {
        let _ = strata_shader::compile_rdna2_to_spirv(&[], [64, 1, 1]);
    });
    no_panic("zero wg", 0, || {
        let _ = strata_shader::compile_rdna2_to_spirv(&base, [0, 0, 0]);
    });
}
