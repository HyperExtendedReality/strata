//! Dry rain: falling drops for the rainy weather that has none.
//!
//! Many of the title's scheduled weather types (index 17 and up) are named
//! rain, shower or storm but carry a preset whose rain is zero. While one of
//! them is in the sky outside missions, its record borrows the preset of the
//! wet base type of its kind, and the falling-rain override follows the
//! blend. Everything borrowed is given back once it is no longer wanted.
//!
//! The title reads the same records on this thread in the same update.
//!
//! GPL-3.0-or-later.

use std::sync::{Mutex, OnceLock, PoisonError};

use super::{read, scripted};

/// The title's globals, resolved from the rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    pub on_mission: usize,
    pub preset_manager: usize,
    pub override_type: usize,
    pub forced_type: usize,
    pub type_count: usize,
    pub types: usize,
    pub prev_type: usize,
    pub next_type: usize,
    pub interp: usize,
    pub rain_level: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State::new());

/// A weather type record: 0x38 bytes, preset at +0x28, kind at +0x30.
const TYPE_BYTES: usize = 0x38;
const TYPE_PRESET: usize = 0x28;
const TYPE_KIND: usize = 0x30;
/// The rain amount (f32) in a preset.
const PRESET_RAIN: usize = 0x18;
/// The base types come first; scheduled ones start here.
const FIRST_SCHEDULED: usize = 17;
const MOST_TYPES: usize = 512;

/// The base type that rains for a wet kind (its name's hash).
pub(super) fn wet_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x995C_7F44 => 7,                                            // drizzle
        0x54A6_9840 | 0xB677_829F => 8,                              // rain, thunder
        0x7D71_0BF6 | 0xE7CB_5783 | 0x7C1C_4A13 | 0x606D_FA69 => 10, // heavy rain, heavy shower, thunderstorms
        0x6515_D1FA | 0x320D_0951 => 11,                             // tropical storm, hurricane
        0xE726_79D5 | 0x031E_5073 => 12,                             // shower, showers
        _ => return None,
    })
}

/// What the sky shows: two types and how far it is from the first to the
/// second; `next` below zero is no second type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Blend {
    pub prev: i32,
    pub next: i32,
    pub interp: f32,
}

/// A record whose preset is borrowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Swap {
    index: usize,
    kind: u32,
    own: usize,
    borrowed: usize,
}

/// The title's table of weather types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Types {
    table: usize,
    count: usize,
}

impl Types {
    pub fn new(table: usize, count: u32) -> Option<Types> {
        let count = count as usize;
        let whole = table != 0
            && table.is_multiple_of(8)
            && (FIRST_SCHEDULED + 1..=MOST_TYPES).contains(&count);
        whole.then_some(Types { table, count })
    }

    fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * TYPE_BYTES)
    }

    /// # Safety
    /// (All below.) The table is the title's live one, on its thread.
    unsafe fn kind(&self, index: usize) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: inside the table; a kind is a live record of the title's.
        unsafe {
            match read::<usize>(record + TYPE_KIND) {
                0 if index < FIRST_SCHEDULED => Some(read(record)),
                0 => Some(0),
                named => named.is_multiple_of(4).then(|| read(named)),
            }
        }
    }

    unsafe fn preset(&self, index: usize) -> Option<usize> {
        // SAFETY: inside the table.
        self.record(index)
            .map(|record| unsafe { read(record + TYPE_PRESET) })
    }

    unsafe fn put(&self, index: usize, preset: usize) {
        if let Some(record) = self.record(index) {
            // SAFETY: an aligned pointer field inside the table.
            unsafe { ((record + TYPE_PRESET) as *mut usize).write_volatile(preset) };
        }
    }

    /// The type's rain, and the swap it needs for it. `None` when the table
    /// is not settled: nothing is changed on such a frame.
    unsafe fn sample(&self, index: i32, held: &[Option<Swap>; 2]) -> Option<(f32, Option<Swap>)> {
        let index = usize::try_from(index).ok()?;
        // SAFETY: as this function's contract.
        unsafe {
            let (now, kind) = (self.preset(index)?, self.kind(index)?);
            let ours = held
                .iter()
                .flatten()
                .find(|s| s.index == index && s.kind == kind && s.borrowed == now);
            let own = ours.map_or(now, |s| s.own);
            let rain = rain_of(own)?;
            let Some(base) = wet_base(kind).filter(|_| rain <= 0.0) else {
                return Some((rain, None));
            };
            let borrowed = self.preset(base)?;
            let rain = rain_of(borrowed).filter(|rain| *rain > 0.0)?;
            Some((
                rain,
                Some(Swap {
                    index,
                    kind,
                    own,
                    borrowed,
                }),
            ))
        }
    }

    /// Gives a preset back, unless the title has replaced the record since.
    unsafe fn give_back(&self, swap: Swap) {
        // SAFETY: as this function's contract.
        unsafe {
            if self.kind(swap.index) == Some(swap.kind)
                && self.preset(swap.index) == Some(swap.borrowed)
            {
                self.put(swap.index, swap.own);
            }
        }
    }
}

/// # Safety
/// `preset` is null or a live preset of the title's.
unsafe fn rain_of(preset: usize) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    if !preset.is_multiple_of(4) {
        return None;
    }
    // SAFETY: by this function's contract.
    let rain: f32 = unsafe { read(preset + PRESET_RAIN) };
    rain.is_finite().then_some(rain.max(0.0))
}

/// What this fix holds of the title's.
pub(super) struct State {
    /// The table the swaps are in.
    table: usize,
    swaps: [Option<Swap>; 2],
    /// The override's own bits and the ones written over them.
    level: Option<(u32, u32)>,
}

impl State {
    pub const fn new() -> State {
        State {
            table: 0,
            swaps: [None; 2],
            level: None,
        }
    }

    /// One frame: `blend` is `None` when nothing is wanted (a mission).
    /// Returns whether the falling rain is driven.
    ///
    /// # Safety
    /// `types` is the title's live table and `level` its override, on the
    /// title's update thread.
    pub unsafe fn update(
        &mut self,
        types: Option<Types>,
        blend: Option<Blend>,
        level: *mut u32,
    ) -> bool {
        // SAFETY (whole body): by this function's contract.
        unsafe {
            // A table being built: the swaps are kept, to be given back in it.
            let Some(types) = types else {
                return self.drive(None, level);
            };
            if self.table != types.table {
                // What was borrowed went with the old table.
                self.swaps = [None; 2];
                self.table = types.table;
            }
            let plan = blend.and_then(|blend| plan(&types, blend, &self.swaps));
            let wanted = plan.map_or([None; 2], |(swaps, _)| swaps);
            for swap in self
                .swaps
                .into_iter()
                .flatten()
                .filter(|s| !wanted.contains(&Some(*s)))
            {
                types.give_back(swap);
            }
            for swap in wanted.into_iter().flatten() {
                types.put(swap.index, swap.borrowed);
            }
            self.swaps = wanted;
            self.drive(plan.map(|(_, rain)| rain), level)
        }
    }

    /// Holds the override at `rain`, or gives it back. It is taken only from
    /// the title's inactive value (below zero): a script's own is left alone.
    unsafe fn drive(&mut self, rain: Option<f32>, level: *mut u32) -> bool {
        // SAFETY: by `update`'s contract.
        let now = unsafe { level.read_volatile() };
        let held = self.level.take().filter(|(_, mine)| *mine == now);
        let next = match (rain, held) {
            (Some(rain), _) => {
                let current = f32::from_bits(now);
                let own = held
                    .map(|(own, _)| own)
                    .or((current.is_finite() && current < 0.0).then_some(now));
                let Some(own) = own else { return false };
                self.level = Some((own, rain.to_bits()));
                rain.to_bits()
            }
            (None, Some((own, _))) => own,
            (None, None) => return false,
        };
        if next != now {
            // SAFETY: as above.
            unsafe { level.write_volatile(next) };
        }
        self.level.is_some()
    }
}

/// The swaps and the rain of `blend`; `None` when it is dry or unsettled.
///
/// # Safety
/// As [`State::update`].
unsafe fn plan(
    types: &Types,
    blend: Blend,
    held: &[Option<Swap>; 2],
) -> Option<([Option<Swap>; 2], f32)> {
    // SAFETY: by this function's contract.
    unsafe {
        let (prev, first) = types.sample(blend.prev, held)?;
        let (next, second) = if blend.next < 0 || blend.next == blend.prev {
            (prev, None)
        } else {
            types.sample(blend.next, held)?
        };
        let interp = if blend.interp.is_finite() {
            blend.interp.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rain = (prev * (1.0 - interp) + next * interp).min(1.0);
        (rain > 0.0).then_some(([first, second], rain))
    }
}

/// After the title's weather update, on its thread.
pub(super) fn after_update() {
    let Some(at) = AT.get() else { return };
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    let before = state.level.is_some();
    // SAFETY: globals of the verified image, on the thread that owns them.
    let driven = unsafe {
        let blend = (!scripted(at.on_mission, at.preset_manager)).then(|| {
            let single = [at.override_type, at.forced_type]
                .into_iter()
                .map(|a| read::<i32>(a))
                .find(|t| *t >= 0);
            match single {
                Some(prev) => Blend {
                    prev,
                    next: -1,
                    interp: 0.0,
                },
                None => Blend {
                    prev: read(at.prev_type),
                    next: read(at.next_type),
                    interp: read(at.interp),
                },
            }
        });
        state.update(
            Types::new(read(at.types), read(at.type_count)),
            blend,
            at.rain_level as *mut u32,
        )
    };
    if driven != before {
        crate::log::debug!(driven, "title faults: dry rain");
    }
}
