//! The title's weather tables as the weather fix reads them: the season sets
//! with their cycles, and the day patterns a cycle names.
//!
//! Set: 24 bytes, hash +0, cycles +8, count u16 +0x10. Cycle: 40 bytes, hash
//! +0, days (u32 pattern indices) +8, count u16 +0x10. Day pattern: 80 bytes,
//! two lists of weather types (u32) at +0x10 and +0x20, each with a u16 count
//! 8 bytes on.
//!
//! GPL-3.0-or-later.

use super::read;

const SET_BYTES: usize = 24;
const CYCLE_BYTES: usize = 40;
const PATTERN_BYTES: usize = 80;
const LIST_AT: usize = 8;
const COUNT_AT: usize = 0x10;
const PATTERN_LISTS: [usize; 2] = [0x10, 0x20];

const SEASONS: usize = 4;
const MOST_CYCLES: usize = 8;

/// The season sets in the year's order, by their names' hashes: winter,
/// spring, summer, autumn.
pub(super) const SEASON_HASHES: [u32; SEASONS] =
    [0x3EAC_282A, 0x6A4F_DBC9, 0x91F6_D955, 0x6C51_F409];

/// The story's chapters, latest first: the flag that is set once it is
/// reached, and the season set and cycle it plays in.
pub(super) const STORY: [Chapter; 5] = [
    Chapter {
        flag: 0x9817_5B29,
        set: 0x6C51_F409,
        cycle: 0xB0F3_4E0C,
        name: "autumn, first part",
    },
    Chapter {
        flag: 0x47B0_3A5C,
        set: 0x91F6_D955,
        cycle: 0xE402_EEEA,
        name: "summer, first part",
    },
    Chapter {
        flag: 0x35C1_167E,
        set: 0x6A4F_DBC9,
        cycle: 0x6F9D_6D8A,
        name: "spring, second part",
    },
    Chapter {
        flag: 0x63F7_F2EB,
        set: 0x6A4F_DBC9,
        cycle: 0x011C_FBC6,
        name: "spring, first part",
    },
    Chapter {
        flag: 0x0161_2DBB,
        set: 0x3EAC_282A,
        cycle: 0xD74C_17E3,
        name: "winter, second part",
    },
];

#[derive(Clone, Copy, Debug)]
pub(super) struct Chapter {
    pub flag: u32,
    pub set: u32,
    pub cycle: u32,
    pub name: &'static str,
}

/// The season sets as loaded: each one's hash and its cycles' hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Seasons {
    sets: [(u32, [u32; MOST_CYCLES], usize); SEASONS],
}

impl Seasons {
    /// `Ok(None)` while they are not loaded; `Err` names what is not as this
    /// fix knows it.
    ///
    /// # Safety
    /// `sets` is null or the title's live table of `count` sets.
    pub unsafe fn read(sets: usize, count: u16) -> Result<Option<Seasons>, &'static str> {
        if sets == 0 || count == 0 {
            return Ok(None);
        }
        if usize::from(count) != SEASONS {
            return Err("the season sets are not four");
        }
        let mut out = Seasons {
            sets: [(0, [0; MOST_CYCLES], 0); SEASONS],
        };
        for (index, set) in out.sets.iter_mut().enumerate() {
            let at = sets + index * SET_BYTES;
            // SAFETY: by this function's contract; a set's cycles live with it.
            let (hash, cycles, count) = unsafe {
                (
                    read::<u32>(at),
                    read::<usize>(at + LIST_AT),
                    usize::from(read::<u16>(at + COUNT_AT)),
                )
            };
            if !SEASON_HASHES.contains(&hash) {
                return Err("a season set is not one of the four known");
            }
            if !(1..=MOST_CYCLES).contains(&count) {
                return Err("a season has no cycle or more than eight");
            }
            if cycles == 0 {
                return Ok(None);
            }
            *set = (hash, [0; MOST_CYCLES], count);
            for (cycle, hash) in set.1[..count].iter_mut().enumerate() {
                // SAFETY: as above.
                *hash = unsafe { read(cycles + cycle * CYCLE_BYTES) };
            }
        }
        Ok(Some(out))
    }

    /// The indices of the chapter's set and cycle.
    fn find(&self, chapter: &Chapter) -> Option<[u32; 2]> {
        let set = self.sets.iter().position(|set| set.0 == chapter.set)?;
        let cycle = self.sets[set].1[..self.sets[set].2]
            .iter()
            .position(|hash| *hash == chapter.cycle)?;
        Some([set as u32, cycle as u32])
    }

    /// How far on in the year a set and cycle are.
    fn rank(&self, [set, cycle]: [u32; 2]) -> Option<usize> {
        let set = self
            .sets
            .get(set as usize)
            .filter(|set| (cycle as usize) < set.2)?;
        let season = SEASON_HASHES.iter().position(|hash| *hash == set.0)?;
        Some(season * MOST_CYCLES + cycle as usize)
    }

    /// The season of chapter `step` of [`STORY`] when it comes later in the
    /// year than the `active` one.
    pub fn ahead(&self, step: usize, active: [u32; 2]) -> Result<Option<[u32; 2]>, &'static str> {
        let Some(chapter) = STORY.get(step) else {
            return Ok(None);
        };
        let want = self
            .find(chapter)
            .ok_or("a chapter's season is not in the season sets")?;
        Ok(self
            .rank(active)
            .filter(|now| self.rank(want).is_some_and(|rank| rank > *now))
            .map(|_| want))
    }
}

/// Whether any season's schedule holds `weather`. One that none holds (a
/// hurricane) only ever comes from the story.
///
/// # Safety
/// The title's live tables, `sets` one [`Seasons::read`] accepted.
pub(super) unsafe fn scheduled(
    weather: u32,
    sets: usize,
    patterns: usize,
    pattern_count: u16,
) -> bool {
    // SAFETY (all reads): by this function's contract; every list is used up
    // to its own count, and a pattern index is checked against the table's.
    let list = |at: usize| unsafe { (read::<usize>(at), usize::from(read::<u16>(at + LIST_AT))) };
    if patterns == 0 {
        return false;
    }
    (0..SEASONS).any(|set| {
        let (cycles, count) = list(sets + set * SET_BYTES + LIST_AT);
        cycles != 0
            && (0..count).any(|cycle| {
                let (days, count) = list(cycles + cycle * CYCLE_BYTES + LIST_AT);
                days != 0
                    && (0..count).any(|day| {
                        // SAFETY: as above.
                        let pattern = unsafe { read::<u32>(days + day * 4) };
                        pattern < u32::from(pattern_count)
                            && PATTERN_LISTS.iter().any(|at| {
                                let (types, count) =
                                    list(patterns + pattern as usize * PATTERN_BYTES + at);
                                // SAFETY: as above.
                                types != 0
                                    && (0..count)
                                        .any(|i| unsafe { read::<u32>(types + i * 4) } == weather)
                            })
                    })
            })
    })
}
