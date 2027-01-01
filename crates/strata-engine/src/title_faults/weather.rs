//! Stuck weather: the title's own schedule stops being used when a script's
//! weather hold outlives its script, or when the season stays the first
//! chapter's whatever the story's progress.
//!
//! About every three seconds, before the title's weather update and on its
//! thread, this
//! - clears a timed hold the title's own test says is past (the title only
//!   does so while no weather is forced);
//! - lets a forced or frozen weather go, through the title's own release,
//!   when the mission or preset it came with has ended, or after a whole
//!   in-game day; a weather no season schedules (a hurricane) only after a
//!   mission or preset ended;
//! - asks for the season of the furthest chapter reached through the title's
//!   own function, forward only, and never over one a script picked since.
//!
//! Nothing happens while a mission or a preset runs or a transition is under
//! way. What the title's functions set is saved with the game.
//!
//! GPL-3.0-or-later.

use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::title_lock::TitleLock;
use super::weather_tables::{STORY, Seasons, scheduled};
use super::{read, scripted};

/// The title's globals and functions, resolved from the rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    pub on_mission: usize,
    pub preset_manager: usize,
    pub override_type: usize,
    pub forced_type: usize,
    pub frozen: usize,
    pub transition_from: usize,
    pub over_type: usize,
    pub release_pending: usize,
    pub hold_until: usize,
    pub active_set: usize,
    pub active_cycle: usize,
    pub sets: usize,
    pub set_count: usize,
    pub day_patterns: usize,
    pub day_pattern_count: usize,
    pub clock: usize,
    /// `bool(const Clock*)`.
    pub hold_expired: usize,
    /// `void()`.
    pub release_weather: usize,
    /// `void(u32 set, u32 cycle)`, hashes.
    pub set_season: usize,
    /// `bool(u32 hash)`.
    pub flag_set: usize,
    pub lock: TitleLock,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State {
    session: Session::new(),
    next: None,
    idle: false,
    unanswered: 0,
});

const POLL: Duration = Duration::from_secs(3);
/// In-game minutes. A longer step between two looks is a load or a skip.
const JUMP: i64 = 15;
/// After a mission's end, for its own cleanup.
const GRACE: i64 = 10;
/// How long a mission's end explains a weather that is still held.
const RECENT: i64 = 5 * 60;
/// A forced weather this old was left behind.
const STALE: i64 = 24 * 60;
/// Requests for a season the title did not take before it is left alone.
const MOST_ASKS: u32 = 8;

/// The title's clock: weekday, day, month (0 to 11), year, hour, minute,
/// second, millisecond.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Clock(pub [i32; 8]);

impl Clock {
    /// Minutes that only grow with the clock (months of 31 days); `None` for
    /// a clock that is not set.
    pub fn minutes(&self) -> Option<i64> {
        let [_, day, month, year, hour, minute, ..] = self.0;
        let set = (1..=31).contains(&day)
            && (0..12).contains(&month)
            && (1901..2600).contains(&year)
            && (0..24).contains(&hour)
            && (0..60).contains(&minute);
        let days = (i64::from(year) * 12 + i64::from(month)) * 31 + i64::from(day);
        set.then(|| days * 1440 + i64::from(hour) * 60 + i64::from(minute))
    }
}

/// The weather a script holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pin {
    /// The forced type, below zero for a freeze alone.
    pub weather: i32,
    pub frozen: bool,
}

/// What one look sees.
#[derive(Clone, Copy, Debug)]
pub(super) struct Look {
    pub minutes: i64,
    /// Active season set and cycle.
    pub active: [u32; 2],
    /// The chapter's, when it is further on.
    pub want: Option<[u32; 2]>,
    /// The chapter ([`STORY`] index).
    pub step: usize,
    pub pin: Option<Pin>,
    /// A mission runs or a preset owns the sky.
    pub scripted: bool,
    /// A fade, a hold, a release or a scripted transition is under way.
    pub moving: bool,
    /// The type override is set.
    pub overridden: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Decision {
    /// Let the held weather go, and why.
    pub release: Option<&'static str>,
    /// Ask for this set and cycle.
    pub season: Option<[u32; 2]>,
}

#[derive(Clone, Copy, Debug)]
struct Last {
    minutes: i64,
    step: usize,
    active: [u32; 2],
    scripted: bool,
}

/// What is remembered between looks.
#[derive(Debug)]
pub(super) struct Session {
    last: Option<Last>,
    /// A season is to be asked for once nothing holds the weather.
    pending: bool,
    /// The season this fix set.
    set: Option<[u32; 2]>,
    /// The held weather and since when, missions not counted.
    pin: Option<(Pin, i64)>,
    ended: Option<i64>,
}

impl Session {
    pub const fn new() -> Session {
        Session {
            last: None,
            pending: false,
            set: None,
            pin: None,
            ended: None,
        }
    }

    /// `scheduled` says whether a season's schedule holds a weather type.
    pub fn decide(&mut self, look: &Look, scheduled: impl FnOnce(u32) -> bool) -> Decision {
        let now = look.minutes;
        let last = self.last.replace(Last {
            minutes: now,
            step: look.step,
            active: look.active,
            scripted: look.scripted,
        });
        let jumped = last.is_some_and(|last| now < last.minutes || now - last.minutes > JUMP);
        match last {
            Some(last) if !jumped && last.step == look.step => {
                if last.active != look.active && self.set != Some(look.active) {
                    // A script picked this season: left until a load or chapter.
                    self.pending = false;
                }
            }
            _ => self.pending = true,
        }
        // Sets past the four seasons are the story's own.
        let season = (look.active[0] as usize) < super::weather_tables::SEASON_HASHES.len();
        if season && look.want.is_none() {
            self.pending = false;
        }
        if jumped {
            self.ended = None;
        }
        if last.is_some_and(|last| last.scripted) && !look.scripted {
            self.ended = Some(now);
        }
        self.pin = look.pin.map(|pin| match self.pin {
            Some((held, since)) if held == pin && !jumped && !look.scripted => (pin, since),
            _ => (pin, now),
        });
        if look.scripted || look.moving || !season {
            return Decision::default();
        }
        if let Some((pin, since)) = self.pin {
            let ended = self
                .ended
                .filter(|ended| since <= *ended && now - ended <= RECENT);
            let release = match ended {
                Some(ended) => (now - ended >= GRACE).then_some("its mission is over"),
                None => (now - since >= STALE
                    && u32::try_from(pin.weather).map_or(true, scheduled))
                .then_some("held for a whole in-game day"),
            };
            if release.is_some() {
                self.pin = None;
            }
            return Decision {
                release,
                season: None,
            };
        }
        Decision {
            release: None,
            season: look.want.filter(|_| self.pending && !look.overridden),
        }
    }

    /// The title took the season asked for, or never will.
    pub fn settled(&mut self, taken: Option<[u32; 2]>) {
        self.pending = false;
        if let (Some(season), Some(last)) = (taken, self.last.as_mut()) {
            self.set = Some(season);
            last.active = season;
        }
    }
}

struct State {
    session: Session,
    next: Option<Instant>,
    /// The tables are not the ones this fix knows: nothing more is done.
    idle: bool,
    unanswered: u32,
}

/// Before the title's weather update, on its thread.
pub(super) fn before_update() {
    let Some(at) = AT.get() else { return };
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    let now = Instant::now();
    if state.idle || state.next.is_some_and(|next| now < next) {
        return;
    }
    state.next = Some(now + POLL);
    // SAFETY: addresses of the verified image, on the thread of its update.
    if let Err(why) = unsafe { look(at, &mut state) } {
        state.idle = true;
        crate::log::warn!(why, "title faults: weather left as it is");
    }
}

/// # Safety
/// `at` is resolved from the verified image; called on the thread that runs
/// the title's weather update, before it.
unsafe fn look(at: &At, state: &mut State) -> Result<(), &'static str> {
    // SAFETY (whole body): by this function's contract; the functions are the
    // title's own, called as its code calls them.
    unsafe {
        let clock: Clock = read(at.clock);
        let Some(minutes) = clock.minutes() else {
            return Ok(());
        };
        let Some(seasons) = Seasons::read(read(at.sets), read(at.set_count))? else {
            return Ok(());
        };
        if read::<i32>(at.hold_until) > 0 {
            let expired: extern "system" fn(*const Clock) -> u8 =
                std::mem::transmute(at.hold_expired);
            if expired(&clock) != 0 {
                (at.hold_until as *mut i32).write_volatile(0);
                crate::log::info!("title faults: cleared a weather hold that was past");
            }
        }
        let flag_set: extern "system" fn(u32) -> u8 = std::mem::transmute(at.flag_set);
        let step = STORY
            .iter()
            .position(|chapter| flag_set(chapter.flag) != 0)
            .unwrap_or(STORY.len());
        let active = || [read::<u32>(at.active_set), read::<u32>(at.active_cycle)];
        let (weather, frozen) = (read::<i32>(at.forced_type), read::<u8>(at.frozen) != 0);
        let look = Look {
            minutes,
            active: active(),
            want: seasons.ahead(step, active())?,
            step,
            pin: (weather >= 0 || frozen).then_some(Pin { weather, frozen }),
            scripted: scripted(at.on_mission, at.preset_manager),
            moving: read::<i32>(at.over_type) >= 0
                || read::<i32>(at.hold_until) != 0
                || read::<i32>(at.transition_from) != -1
                || read::<u8>(at.release_pending) != 0,
            overridden: read::<i32>(at.override_type) >= 0,
        };
        let decision = state.session.decide(&look, |weather| {
            scheduled(
                weather,
                read(at.sets),
                read(at.day_patterns),
                read(at.day_pattern_count),
            )
        });
        if let Some(why) = decision.release {
            let release: extern "system" fn() = std::mem::transmute(at.release_weather);
            at.lock.hold(|| release());
            crate::log::info!(
                weather,
                frozen,
                why,
                "title faults: let go of a weather left behind"
            );
        }
        if let Some(season) = decision.season {
            let chapter = &STORY[step];
            let set: extern "system" fn(u32, u32) = std::mem::transmute(at.set_season);
            at.lock.hold(|| set(chapter.set, chapter.cycle));
            if active() == season {
                state.unanswered = 0;
                state.session.settled(Some(season));
                crate::log::info!(
                    season = chapter.name,
                    "title faults: season set to the story's"
                );
            } else {
                state.unanswered += 1;
                if state.unanswered >= MOST_ASKS {
                    state.unanswered = 0;
                    state.session.settled(None);
                    crate::log::warn!(
                        season = chapter.name,
                        "title faults: the title did not take the season"
                    );
                }
            }
        }
        Ok(())
    }
}
