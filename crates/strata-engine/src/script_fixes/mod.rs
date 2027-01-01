//! Mistakes of the title's own scripts, corrected in the script's code once
//! each time the title loads it. GPL-3.0-or-later.
//!
//! The title reads, decrypts, unpacks and links a script itself; the hook is
//! the one call that links it, before anything can run it. A fix is data
//! ([`rows`], `faults.toml`): a few new bytes in place of as many old ones,
//! so it holds no memory and the script runs at its own speed. A constant that
//! counts updates can follow the frame time ([`time`], `timing.toml`): the
//! scripts were tuned at 30 frames a second, and below or above that their
//! waits and prompts would take longer or shorter. With no row of a fix that
//! is on nothing is hooked.

mod clock;
mod rows;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_time;
mod time;

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use crate::detour::call_site;
use crate::title_faults::Fix;
use rows::{Refusal, Row};

const ROWS: &str = concat!(
    include_str!("faults.toml"),
    "\n",
    include_str!("timing.toml")
);

/// The store's call of a program's constructor, `ptr(program, context)`.
const CALL: (usize, [u8; 5]) = (0x299_4ACF, [0xe8, 0xec, 0x46, 0x47, 0x01]);
const CONSTRUCT: usize = 0x3E0_91C0;

const BAD_BYTES: Refusal = "the script store holds other code";
const HOOK_FAILED: Refusal = "the script store could not be hooked";

/// The program object: its name hash (u32), its code and the code's bytes
/// (u32).
const NAME: usize = 0x10;
const CODE: usize = 0xE8;
const CODE_LEN: usize = 0xF8;

type Construct = extern "system" fn(*mut u8, usize) -> *mut u8;

struct Installed {
    construct: Construct,
    rows: Vec<Row>,
}

static INSTALLED: OnceLock<Installed> = OnceLock::new();

/// In place of the store's call of the program's constructor.
extern "system" fn construct(program: *mut u8, context: usize) -> *mut u8 {
    let Some(installed) = INSTALLED.get() else {
        // The call goes here only once it is set.
        return program;
    };
    let made = (installed.construct)(program, context);
    // SAFETY: the program its constructor just finished; the store hands it
    // out only after this call.
    unsafe { correct(program, &installed.rows) };
    made
}

/// Applies the rows of the script `program`.
///
/// # Safety
/// `program` is a constructed program object that nothing else uses yet.
unsafe fn correct(program: *mut u8, all: &[Row]) {
    // SAFETY: by this function's contract, as the three below.
    let rows = rows::of(all, unsafe { program.add(NAME).cast::<u32>().read() });
    if rows.is_empty() {
        return;
    }
    // SAFETY: the code is one run of bytes: the interpreter goes from one
    // instruction to the next, and jumps, by adding to its address.
    let code = unsafe {
        let at = program.add(CODE).cast::<*mut u8>().read();
        std::slice::from_raw_parts_mut(at, program.add(CODE_LEN).cast::<u32>().read() as usize)
    };
    rows::apply(rows, code, |row, outcome| {
        if outcome.is_ok() {
            row.slots().for_each(time::used);
            if row.reads_fields() {
                time::fields_used();
            }
        }
        if row.told.swap(true, Ordering::Relaxed) {
            return;
        }
        let script = format_args!("{:#010x}", row.script);
        match outcome {
            Ok(()) => {
                crate::log::info!(
                    "script fixes: {} put into script {script}",
                    row.fix.switch()
                )
            }
            Err(why) => crate::log::warn!(
                "script fixes: {} left out of script {script}: {why}",
                row.fix.switch()
            ),
        }
    });
}

/// Hooks the script store if a fix that is on has a row.
///
/// # Safety
/// `base` is the mapped image of the build the rows are for (`hash`), and none
/// of its code has run.
pub(crate) unsafe fn install(hash: &str, base: usize) {
    if !hash.eq_ignore_ascii_case(crate::RETAIL_BUILD) {
        return;
    }
    // SAFETY: by this function's contract.
    match unsafe { install_rows(ROWS, base, Fix::on) } {
        Ok(0) => {}
        Ok(count) => crate::log::info!("script fixes: {count} corrections wait for their scripts"),
        Err(why) => crate::log::warn!("script fixes: left out: {why}"),
    }
}

/// Answers with how many rows are in use.
unsafe fn install_rows(
    text: &str,
    base: usize,
    on: impl Fn(Fix) -> bool,
) -> Result<usize, Refusal> {
    let (mut rows, slots) = rows::parse(text)?;
    rows.retain(|row| on(row.fix));
    if rows.is_empty() {
        return Ok(0);
    }
    let (rva, call) = CALL;
    // SAFETY: by this function's contract.
    if unsafe { ((base + rva) as *const [u8; 5]).read() } != call {
        return Err(BAD_BYTES);
    }
    if rows.iter().any(Row::timed) {
        // SAFETY: as above.
        let clock = unsafe { time::check(base) }.and_then(|clock| clock.install(slots));
        if let Err(why) = clock {
            crate::log::warn!("script fixes: no timing: {why}");
            rows.retain(|row| !row.timed());
        }
    }
    let count = rows.len();
    // SAFETY: the constructor of the image, which the call just compared names.
    let construct_program = unsafe { std::mem::transmute::<usize, Construct>(base + CONSTRUCT) };
    INSTALLED
        .set(Installed {
            construct: construct_program,
            rows,
        })
        .map_err(|_| HOOK_FAILED)?;
    // SAFETY: the bytes just compared, a whole call; the title has not started
    // and the hook has the constructor's signature.
    unsafe { call_site(base + rva, &call, construct as *const () as usize) }
        .map_err(|_| HOOK_FAILED)?;
    Ok(count)
}
