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
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.word(u64::from_le_bytes(w));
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

    #[test]
    fn neighbouring_numbers_spread_over_the_buckets() {
        let h = BuildHasherDefault::<WordHasher>::default();
        let used: HashSet<u64> = (0..4096u32).map(|v| h.hash_one(v) & 4095).collect();
        assert!(used.len() > 2000, "{} of 4096 buckets", used.len());
        let tags: HashSet<u64> = (0..4096u32).map(|v| h.hash_one(v) >> 57).collect();
        assert_eq!(tags.len(), 128);
    }
}
