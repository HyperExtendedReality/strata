//! Hash maps for the translator's own numbers.
//!
//! Its passes look values up by id millions of times per large program, and the
//! standard hasher, made to withstand chosen keys, was much of their time. Keys
//! here come from the program being translated, so a multiply and rotate a word
//! is enough.

use std::hash::{BuildHasherDefault, Hasher};

pub type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<WordHasher>>;
pub type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<WordHasher>>;

#[derive(Clone, Copy, Default)]
pub struct WordHasher(u64);

impl WordHasher {
    #[inline]
    fn word(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl Hasher for WordHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // The map takes its bucket from the low bits, the weakest here.
        self.0 ^ (self.0 >> 32)
    }
    /// A word for each eight bytes, the last filled up with zeros. (Without
    /// a copy of a length known only at run time for each, which was a call:
    /// the keys of the texture cache and of the descriptor sets are hashed
    /// thousands of times a frame.)
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for &w in words {
            self.word(u64::from_le_bytes(w));
        }
        if !rest.is_empty() {
            let mut w = 0;
            let (four, tail) = match rest.split_first_chunk::<4>() {
                Some((four, tail)) => (u64::from(u32::from_le_bytes(*four)), tail),
                None => (0, rest),
            };
            for &b in tail.iter().rev() {
                w = w << 8 | u64::from(b);
            }
            if rest.len() >= 4 {
                w = w << 32 | four;
            }
            self.word(w);
        }
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.word(v.into());
    }
    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.word(v.into());
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.word(v.into());
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.word(v);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.word(v as u64);
    }
    #[inline]
    fn write_isize(&mut self, v: isize) {
        self.word(v as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    fn as_it_was(mut h: WordHasher, bytes: &[u8]) -> u64 {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            h.word(u64::from_le_bytes(w));
        }
        h.finish()
    }

    /// The same numbers as ever: the translator's output must not move.
    #[test]
    fn bytes_hash_as_they_did() {
        let bytes: Vec<u8> = (0..200u32)
            .map(|i| (i.wrapping_mul(167) ^ 91) as u8)
            .collect();
        for from in 0..8 {
            for to in from..bytes.len() {
                let mut h = WordHasher::default();
                h.write(&bytes[from..to]);
                assert_eq!(
                    h.finish(),
                    as_it_was(WordHasher::default(), &bytes[from..to]),
                    "{from}..{to}"
                );
            }
        }
    }

    /// `cargo test --release -p strata-shader hash_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn hash_cost() {
        let bytes = [7u8; 1216];
        // A texture's key (20 bytes) and a descriptor set's (1,216).
        for len in [20, 1216] {
            let time = |f: &dyn Fn(&[u8]) -> u64| {
                let t = std::time::Instant::now();
                for _ in 0..1_000_000 {
                    std::hint::black_box(f(std::hint::black_box(&bytes[..len])));
                }
                t.elapsed().as_nanos() / 1_000_000
            };
            let old = time(&|b| as_it_was(WordHasher::default(), b));
            let new = time(&|b| {
                let mut h = WordHasher::default();
                h.write(b);
                h.finish()
            });
            println!("{len} bytes: {old} ns, now {new} ns");
        }
    }

    #[test]
    fn neighbouring_numbers_spread_over_the_buckets() {
        let h = BuildHasherDefault::<WordHasher>::default();
        let used: HashSet<u64> = (0..4096u32).map(|v| h.hash_one(v) & 4095).collect();
        assert!(used.len() > 2000, "{} of 4096 buckets", used.len());
        let tags: HashSet<u64> = (0..4096u32).map(|v| h.hash_one(v) >> 57).collect();
        assert_eq!(tags.len(), 128);
    }
}
