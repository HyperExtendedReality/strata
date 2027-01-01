//! What a constant that a script uses once an update stands for at the
//! present frame rate (pure).
//!
//! The title runs every script once a frame, and its scripts were tuned at 30
//! frames a second: "after 10 updates" is a third of a second there. At 30
//! frames a second every rule gives the script's own constant.
//! GPL-3.0-or-later.

use serde::Deserialize;

/// A frame of the console, in seconds.
const CONSOLE_STEP: f64 = 1.0 / 30.0;
/// This near to the console's time the script's own constant stands.
const SAME: f64 = 0.01;
/// The frames the clock remembers: the longest wait of a row (500 updates,
/// 16.7 s) up to 490 frames a second.
const FRAMES: usize = 8192;

/// How a constant follows the frame time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rule {
    /// A limit a counter of updates is compared with (`>=`, `>`): as many of
    /// the last frames as fill the same time. One slow frame is one long
    /// frame of the wait, not the end of it.
    Count,
    /// A count the script compares with `==`: as [`Rule::Count`], but it
    /// moves only when it is off by more than an eighth, so the counter does
    /// not step over it from one frame to the next.
    Mark,
    /// Added or taken off in every update.
    Step,
    /// The share of the way to a target that every update goes.
    Share,
    /// A factor of every update.
    Power,
    /// A length of time every update divides by, to get the share of the way
    /// it goes. Right while a share is small.
    Span,
}

impl Rule {
    /// Whether `constant` makes sense for the rule.
    pub fn admits(self, constant: f32) -> bool {
        match self {
            Rule::Count | Rule::Mark => {
                (1.0..=500.0).contains(&constant) && constant.fract() == 0.0
            }
            Rule::Step => constant.is_finite() && constant != 0.0,
            Rule::Share => constant > 0.0 && constant < 1.0,
            Rule::Power | Rule::Span => constant.is_finite() && constant > 0.0,
        }
    }

    /// The 32 bits the script itself would load.
    pub fn plain(self, constant: f32) -> u32 {
        match self {
            Rule::Count | Rule::Mark => constant as u32,
            Rule::Step | Rule::Share | Rule::Power | Rule::Span => constant.to_bits(),
        }
    }

    /// The 32 bits to load in this frame; `before` are those of the last one.
    pub fn bits(self, constant: f32, before: u32, clock: &Clock) -> u32 {
        let k = f64::from(constant);
        let count = || {
            let frames = clock.frames(k * CONSOLE_STEP);
            if (f64::from(frames) - k).abs() <= k * SAME {
                constant as u32
            } else {
                frames
            }
        };
        let frames = clock.updates();
        let value = match self {
            Rule::Count => return count(),
            Rule::Mark => {
                let now = count();
                return if now.abs_diff(before) > before / 8 {
                    now
                } else {
                    before
                };
            }
            Rule::Step => k * frames,
            Rule::Share => share(k, frames),
            Rule::Power => k.powf(frames),
            Rule::Span => k / frames,
        };
        (value as f32).to_bits()
    }
}

/// The share of the way that `updates` updates of the console go, each going `k`.
fn share(k: f64, updates: f64) -> f64 {
    if updates == 1.0 {
        k
    } else {
        1.0 - (1.0 - k).powf(updates)
    }
}

/// The parts of [`Fields::shares`].
pub const PARTS: usize = 64;

/// What an instruction makes of a number it reads while a script runs, where
/// a row cannot name the constant: in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Fields {
    /// A step is multiplied by this.
    pub step: f32,
    /// A share `k` becomes `k * factor + rest`, by the part of 0 to 1 it lies
    /// in: straight lines between exact points.
    pub shares: [(f32, f32); PARTS],
}

impl Fields {
    pub fn of(clock: &Clock) -> Self {
        let updates = clock.updates();
        let start = |part: usize| part as f64 / PARTS as f64;
        let mut from = 0.0;
        let shares = std::array::from_fn(|part| {
            let to = share(start(part + 1), updates);
            let factor = (to - from) * PARTS as f64;
            let rest = from - factor * start(part);
            from = to;
            (factor as f32, rest as f32)
        });
        Fields {
            step: updates as f32,
            shares,
        }
    }
}

/// The time of the last frames in which the scripts ran.
pub struct Clock {
    /// When each frame ended, in seconds; a ring, the newest at `head`.
    ends: Vec<f64>,
    head: usize,
    step: f64,
}

impl Clock {
    /// Before the first frame: as if the title had run at 30 frames a second.
    pub fn new() -> Self {
        let ends = (0..FRAMES)
            .map(|i| (i as f64 - (FRAMES - 1) as f64) * CONSOLE_STEP)
            .collect();
        Clock {
            ends,
            head: FRAMES - 1,
            step: CONSOLE_STEP,
        }
    }

    /// A frame of `step` seconds. The title keeps its step between 1/3000 and
    /// 1/15 of a second; anything else is not a step and is left out.
    pub fn add(&mut self, step: f32) {
        if !(step > 0.0 && step < 1.0) {
            return;
        }
        self.step = f64::from(step);
        let end = self.ends[self.head] + self.step;
        self.head = (self.head + 1) % FRAMES;
        self.ends[self.head] = end;
    }

    /// How many updates of the console the last frame stands for; one, within
    /// 1 % of its time.
    fn updates(&self) -> f64 {
        let updates = self.step / CONSOLE_STEP;
        if (updates - 1.0).abs() <= SAME {
            1.0
        } else {
            updates
        }
    }

    /// The time the last `count` frames took.
    fn time(&self, count: usize) -> f64 {
        self.ends[self.head] - self.ends[(self.head + FRAMES - count) % FRAMES]
    }

    /// How many of the last frames come nearest to `seconds`, at least one.
    fn frames(&self, seconds: f64) -> u32 {
        let enough = seconds - self.step / 2.0;
        let (mut low, mut high) = (1, FRAMES - 1);
        while low < high {
            let middle = (low + high) / 2;
            if self.time(middle) >= enough {
                high = middle
            } else {
                low = middle + 1
            }
        }
        low as u32
    }
}
