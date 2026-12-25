//! What the hardware puts in a compute program's registers before its first
//! instruction, from its container's compute record: the thread's place in its
//! group in `v0`-`v2`, the group's id in the SGPRs after the user data, as
//! `COMPUTE_PGM_RSRC2` enables them.
//!
//! Before this was read, every compute program got its global x in `v0`, 0 in
//! `v1` and `v2`, and root arguments where its group id belongs, in groups of
//! 64x1x1: a pass over the screen's tiles worked on no tile but the first.

use crate::fast_hash::HashMap;
use std::sync::RwLock;

/// Offsets in the compute record's stage data.
const RSRC2: usize = 0x24;
const THREADS: usize = 0x28;

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputeInputs {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, the system SGPRs and VGPRs that
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeInputs {
    /// From a compute record's stage data; `None` unless its group size is
    /// one a dispatch can have.
    pub fn parse(stage_data: &[u8]) -> Option<Self> {
        let word = |at: usize| {
            stage_data
                .get(at..at + 4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        };
        let threads = [word(THREADS)?, word(THREADS + 4)?, word(THREADS + 8)?];
        let total = threads
            .iter()
            .try_fold(1u32, |n, &t| n.checked_mul(t))
            .filter(|n| (1..=1024).contains(n));
        total.map(|_| Self {
            rsrc2: word(RSRC2).unwrap_or(0),
            threads,
        })
    }

    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1f) as u8
    }

    /// The SGPR of each enabled group id component, in order after the user
    /// SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        let mut next = self.user_sgprs();
        let mut take = |bit: u32| {
            (self.rsrc2 >> bit & 1 != 0).then(|| {
                next += 1;
                next - 1
            })
        };
        let ids = [take(7), take(8), take(9)];
        (ids, take(10))
    }

    /// Thread id components in `v0`, `v1`, `v2` (1 to 3).
    pub fn thread_id_vgprs(&self) -> u8 {
        ((self.rsrc2 >> 11 & 3) as u8 + 1).min(3)
    }
}

/// The settings of programs whose container was seen, by their code words
/// (as [`crate::wave::note_console_wave`] keeps their wave size).
static NOTED: RwLock<Option<HashMap<u64, ComputeInputs>>> = RwLock::new(None);

/// Records `words`' settings.
pub fn note(words: &[u32], inputs: ComputeInputs) {
    NOTED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(crate::cache::hash_rdna2(words), inputs);
}

/// `words`' settings as its container gave them; `None` when no container
/// was seen (a bare program: its global x stays in `v0`).
pub fn of(words: &[u32]) -> Option<ComputeInputs> {
    NOTED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&crate::cache::hash_rdna2(words))
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_registers_follow_the_user_ones() {
        let mut data = [0u8; 0x34];
        // USER_SGPR 6, TGID_X, TGID_Y, TG_SIZE, two thread id components.
        let rsrc2 = (6u32 << 1) | (1 << 7) | (1 << 8) | (1 << 10) | (1 << 11);
        for (at, v) in [(0x24, rsrc2), (0x28, 8), (0x2c, 8), (0x30, 1)] {
            data[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let c = ComputeInputs::parse(&data).unwrap();
        assert_eq!(c.threads, [8, 8, 1]);
        assert_eq!(c.system_sgprs(), ([Some(6), Some(7), None], Some(8)));
        assert_eq!(c.thread_id_vgprs(), 2);
        // No group size: not a compute record's stage data.
        assert_eq!(ComputeInputs::parse(&[0; 0x34]), None);
        assert_eq!(ComputeInputs::parse(&data[..0x30]), None);
    }
}
