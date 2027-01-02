//! Lines for the runtime's log: `info!(name = value, %shown, ?dumped, "text {}", args)`.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// Where the lines go.
pub static SAY: OnceLock<fn(&str)> = OnceLock::new();

/// Warnings so far: while the jobs are placed, the parts left to the title.
pub static WARNED: AtomicU32 = AtomicU32::new(0);

/// A line being put together: the values named before its text.
#[derive(Default)]
pub struct Line(pub String);

impl Line {
    pub fn with(mut self, name: &str, value: std::fmt::Arguments<'_>) -> Self {
        let _ = write!(self.0, " {name}={value}");
        self
    }
    pub fn say(self, level: &str, text: std::fmt::Arguments<'_>) {
        if level == "WARN" || level == "ERROR" {
            WARNED.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(say) = SAY.get() {
            say(&format!("jobs [{level}] {text}{}", self.0));
        }
    }
}

macro_rules! line {
    ($l:literal, $a:expr; % $n:ident, $($r:tt)*) => { $crate::log::line!($l, $a.with(stringify!($n), format_args!("{}", $n)); $($r)*) };
    ($l:literal, $a:expr; ? $n:ident, $($r:tt)*) => { $crate::log::line!($l, $a.with(stringify!($n), format_args!("{:?}", $n)); $($r)*) };
    ($l:literal, $a:expr; $n:ident = ? $e:expr, $($r:tt)*) => { $crate::log::line!($l, $a.with(stringify!($n), format_args!("{:?}", $e)); $($r)*) };
    ($l:literal, $a:expr; $n:ident = % $e:expr, $($r:tt)*) => { $crate::log::line!($l, $a.with(stringify!($n), format_args!("{}", $e)); $($r)*) };
    ($l:literal, $a:expr; $n:ident = $e:expr, $($r:tt)*) => { $crate::log::line!($l, $a.with(stringify!($n), format_args!("{:?}", $e)); $($r)*) };
    ($l:literal, $a:expr; $n:ident, $($r:tt)*) => { $crate::log::line!($l, $a.with(stringify!($n), format_args!("{:?}", $n)); $($r)*) };
    ($l:literal, $a:expr; $($text:tt)*) => { $a.say($l, format_args!($($text)*)) };
}
macro_rules! info { ($($t:tt)*) => { $crate::log::line!("INFO", $crate::log::Line::default(); $($t)*) }; }
macro_rules! warn_ { ($($t:tt)*) => { $crate::log::line!("WARN", $crate::log::Line::default(); $($t)*) }; }
macro_rules! error { ($($t:tt)*) => { $crate::log::line!("ERROR", $crate::log::Line::default(); $($t)*) }; }
/// Compiled and never said.
macro_rules! debug { ($($t:tt)*) => { if false { $crate::log::line!("DEBUG", $crate::log::Line::default(); $($t)*) } }; }
#[allow(unused_imports)]
pub(crate) use debug as trace;
#[allow(unused_imports)]
pub(crate) use {debug, error, info, line, warn_ as warn};
