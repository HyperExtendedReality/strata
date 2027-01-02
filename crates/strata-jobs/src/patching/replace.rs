use std::cell::Cell;
use std::io;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::PoisonError;

use crate::host::mem::{Left, PatchError};

use super::detour::{DetourError, call_site};
use super::near::{absolute_jump, emit_near_stub, jump};

const JMP: u8 = 0xE9;
const CALL: u8 = 0xE8;
const INT3: u8 = 0xCC;

#[derive(Debug, Clone, Copy)]
pub struct Entry<'a> {
    pub name: &'a str,
    pub at: usize,
    pub expected: &'a [u8],
    pub with: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Call<'a> {
    pub name: &'a str,
    pub at: usize,
    pub expected: [u8; 5],
    pub with: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Replaced {
    pub at: usize,
    pub relay: Option<usize>,
}

#[derive(Debug, thiserror::Error)]
pub enum ReplaceError {
    #[error("{name}: an entry replaced whole is five bytes or more, not {len}")]
    Length { name: String, len: usize },
    #[error("{name} at {at:#x}: {} is not a direct call (E8 and a 32-bit displacement)", hex(.expected))]
    NotACall {
        name: String,
        at: usize,
        expected: [u8; 5],
    },
    #[error("{name} at {at:#x} holds {}, not {}", hex(.found), hex(.expected))]
    OtherCode {
        name: String,
        at: usize,
        expected: Vec<u8>,
        found: Vec<u8>,
    },
    #[error("{name} at {at:#x} overlaps {other}, already replaced or in the same group")]
    Overlap {
        name: String,
        at: usize,
        other: String,
    },
    #[error("{name} at {at:#x}: {len} bytes from there run past the end of the address space")]
    PastTheEnd { name: String, at: usize, len: usize },
    #[error("{name} at {at:#x}: no stub memory within reach of a 32-bit jump")]
    NoRoom { name: String, at: usize },
    #[error(
        "{name} at {at:#x} cannot be written ({source}); the group's earlier writes were put back"
    )]
    Write {
        name: String,
        at: usize,
        source: io::Error,
    },
    #[error("{name} at {at:#x} cannot be written ({source}); {}", left(.live, .writable))]
    NotPutBack {
        name: String,
        at: usize,
        source: io::Error,
        live: Vec<(String, usize)>,
        writable: Vec<Range<usize>>,
    },
}

fn left(live: &[(String, usize)], writable: &[Range<usize>]) -> String {
    let mut said = Vec::new();
    if live.is_empty() {
        said.push("the group's writes were put back".to_owned());
    } else {
        let named = live
            .iter()
            .map(|(name, at)| format!("{name} at {at:#x}"))
            .collect::<Vec<_>>()
            .join(", ");
        said.push(format!(
            "the title's code could not be put back at {named}, which stays replaced"
        ));
    }
    if !writable.is_empty() {
        let pages = writable
            .iter()
            .map(|r| format!("{:#x}..{:#x}", r.start, r.end))
            .collect::<Vec<_>>()
            .join(", ");
        said.push(format!(
            "{pages} could not be closed again and stay writable"
        ));
    }
    said.join("; ")
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

static PLACED: Mutex<Vec<(Range<usize>, String)>> = Mutex::new(Vec::new());

/// A call `replace_all` rewrote: where it is, its bytes now and the function they reach.
struct Rewritten {
    at: usize,
    now: [u8; 5],
    with: usize,
}

static REWRITTEN: Mutex<Vec<Rewritten>> = Mutex::new(Vec::new());

struct Write<'a> {
    name: &'a str,
    at: usize,
    old: Vec<u8>,
    new: Vec<u8>,
    relay: Option<usize>,
}

pub unsafe fn patch_group<'a>(
    name: &str,
    changes: impl IntoIterator<Item = (usize, &'a [u8])>,
) -> Result<(), ReplaceError> {
    let mut placed = PLACED.lock().unwrap_or_else(PoisonError::into_inner);
    let mut writes = Vec::<Write>::new();
    for (at, bytes) in changes {
        let len = bytes.len();
        let end = at
            .checked_add(len)
            .ok_or_else(|| ReplaceError::PastTheEnd {
                name: name.to_owned(),
                at,
                len,
            })?;
        if let Some((_, other)) = placed.iter().find(|(r, _)| r.start < end && at < r.end) {
            return Err(ReplaceError::Overlap {
                name: name.to_owned(),
                at,
                other: other.clone(),
            });
        }
        let old = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        if old != bytes {
            writes.push(Write {
                name,
                at,
                old: old.to_vec(),
                new: bytes.to_vec(),
                relay: None,
            });
        }
    }
    write_all(&writes, &mut Image).map_err(|failed| failure(&writes, failed, &mut placed))
}

type Planned<'a> = (&'a str, usize, &'a [u8], usize, u8);

/// # Safety
/// As [`replace_all`]: each `at` is mapped, `expected.len()` bytes.
unsafe fn checked<'a>(
    entries: &[Entry<'a>],
    calls: &'a [Call<'a>],
    placed: &[(Range<usize>, String)],
) -> Result<Vec<Planned<'a>>, ReplaceError> {
    let mut plan: Vec<Planned<'a>> = Vec::with_capacity(entries.len() + calls.len());
    for e in entries {
        if e.expected.len() < 5 {
            return Err(ReplaceError::Length {
                name: e.name.to_owned(),
                len: e.expected.len(),
            });
        }
        plan.push((e.name, e.at, e.expected, e.with, JMP));
    }
    for c in calls {
        if c.expected[0] != CALL {
            return Err(ReplaceError::NotACall {
                name: c.name.to_owned(),
                at: c.at,
                expected: c.expected,
            });
        }
        plan.push((c.name, c.at, &c.expected, c.with, CALL));
    }

    for (i, &(name, at, expected, _, _)) in plan.iter().enumerate() {
        let end = at
            .checked_add(expected.len())
            .ok_or_else(|| ReplaceError::PastTheEnd {
                name: name.to_owned(),
                at,
                len: expected.len(),
            })?;
        let range = at..end;
        let earlier = plan[..i].iter().map(|&(n, a, x, _, _)| (a..a + x.len(), n));
        let before = placed.iter().map(|(r, n)| (r.clone(), n.as_str()));
        if let Some((_, other)) = before
            .chain(earlier)
            .find(|(r, _)| r.start < range.end && range.start < r.end)
        {
            return Err(ReplaceError::Overlap {
                name: name.to_owned(),
                at,
                other: other.to_owned(),
            });
        }
        // SAFETY: mapped code, by contract.
        let found = unsafe { std::slice::from_raw_parts(at as *const u8, expected.len()) };
        if found != expected {
            return Err(ReplaceError::OtherCode {
                name: name.to_owned(),
                at,
                expected: expected.to_vec(),
                found: found.to_vec(),
            });
        }
    }
    Ok(plan)
}

/// # Safety
/// Each [`Entry::at`] and [`Call::at`] is mapped, `expected.len()` bytes from there, and nothing
/// writes them meanwhile.
pub unsafe fn check_all(entries: &[Entry], calls: &[Call]) -> Result<(), ReplaceError> {
    let placed = PLACED.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: as this function's contract.
    unsafe { checked(entries, calls, &placed) }.map(drop)
}

/// # Safety
/// Each [`Entry::at`] is the start of a mapped title function at least `expected.len()` long,
/// whose `expected` bytes no other branch jumps into (past the jump they become `int3`); each
/// [`Call::at`] is a direct call in mapped code. Each `with` has the signature of the function it
/// stands in for, does all of it that the callers rely on, and lives for the process. No thread
/// executes any of those bytes while they are written (the writes are not atomic): replacements
/// go in before the title's entry point runs, as everything the runtime places does.
/// Nothing else patches those pages meanwhile (`detour`, `redirect_calls`, any other
/// `crate::host::mem::patch`): `patch` takes no lock, so another one there could take the
/// protections it finds open for the ones to put back. Startup installs every hook from one
/// thread; a second `replace_all` waits for this one. Each `expected` is read before the first
/// write and the bytes put back are a copy, so it may be any slice.
pub unsafe fn replace_all(
    entries: &[Entry],
    calls: &[Call],
) -> Result<Vec<Replaced>, ReplaceError> {
    unsafe { replace_reporting(entries, calls, trace_write) }
}

fn trace_write(w: &Write<'_>) {
    crate::log::trace!(
        at = format_args!("{:#x}", w.at),
        relay = format_args!("{:#x?}", w.relay),
        "replace: {} {}",
        if w.new[0] == JMP {
            "replaced"
        } else {
            "call rewritten"
        },
        w.name
    );
}

unsafe fn replace_reporting(
    entries: &[Entry],
    calls: &[Call],
    report: impl Fn(&Write<'_>),
) -> Result<Vec<Replaced>, ReplaceError> {
    let mut placed = PLACED.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: as this function's contract.
    let plan = unsafe { checked(entries, calls, &placed) }?;

    let mut writes = Vec::with_capacity(plan.len());
    for &(name, at, expected, with, op) in &plan {
        let relay = Cell::new(None);
        let rel = match jump(at, with) {
            Some(direct) => direct,
            // SAFETY: a stub of our own, unused until the write below is in.
            None => match unsafe {
                emit_near_stub(name, at, |stub| {
                    relay.set(Some(stub));
                    Some(absolute_jump(with).to_vec())
                })
            } {
                Some(rel) => rel,
                None => {
                    return Err(ReplaceError::NoRoom {
                        name: name.to_owned(),
                        at,
                    });
                }
            },
        };
        let mut new = expected.to_vec();
        new[0] = op;
        new[1..5].copy_from_slice(&rel[1..]);
        new[5..].fill(INT3);
        writes.push(Write {
            name,
            at,
            old: expected.to_vec(),
            new,
            relay: relay.get(),
        });
    }

    write_all(&writes, &mut Image).map_err(|failed| failure(&writes, failed, &mut placed))?;

    placed.extend(
        writes
            .iter()
            .map(|w| (w.at..w.at + w.new.len(), w.name.to_owned())),
    );
    REWRITTEN
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .extend(
            writes
                .iter()
                .zip(&plan)
                .filter(|(w, _)| w.new[0] == CALL)
                .map(|(w, &(.., with, _))| Rewritten {
                    at: w.at,
                    now: std::array::from_fn(|i| w.new[i]),
                    with,
                }),
        );
    drop(placed);
    for w in &writes {
        report(w);
    }
    Ok(writes
        .iter()
        .map(|w| Replaced {
            at: w.at,
            relay: w.relay,
        })
        .collect())
}

trait Text {
    fn put(&mut self, at: usize, bytes: &[u8]) -> Result<(), PatchError>;
    fn holds(&self, at: usize, bytes: &[u8]) -> bool;
    fn protect(&mut self, parts: &[(Range<usize>, u32)]) -> Result<(), (io::Error, Left)>;
}

struct Image;

impl Text for Image {
    fn put(&mut self, at: usize, bytes: &[u8]) -> Result<(), PatchError> {
        // SAFETY: bytes compared by `replace_all`, which by contract nothing runs while they are
        // written.
        unsafe { crate::host::mem::patch_reporting(at, bytes.len(), |b| b.copy_from_slice(bytes)) }
    }

    fn holds(&self, at: usize, bytes: &[u8]) -> bool {
        // SAFETY: mapped code, by `replace_all`'s contract; `patch` never takes read access away.
        unsafe { std::slice::from_raw_parts(at as *const u8, bytes.len()) == bytes }
    }

    fn protect(&mut self, parts: &[(Range<usize>, u32)]) -> Result<(), (io::Error, Left)> {
        crate::host::mem::reprotect(parts)
    }
}

#[derive(Debug)]
struct Failed {
    index: usize,
    source: io::Error,
    live: Vec<usize>,
    writable: Vec<Range<usize>>,
}

fn write_all(writes: &[Write], text: &mut impl Text) -> Result<(), Failed> {
    for (i, w) in writes.iter().enumerate() {
        let Err(PatchError { source, left, .. }) = text.put(w.at, &w.new) else {
            continue;
        };
        let mut failed = Failed {
            index: i,
            source,
            live: Vec::new(),
            writable: Vec::new(),
        };
        put_back(text, writes, i, &mut failed);
        give_back(text, &left, &mut failed.writable);
        for j in (0..i).rev() {
            put_back(text, writes, j, &mut failed);
        }
        failed.live.reverse();
        return Err(failed);
    }
    Ok(())
}

fn put_back(text: &mut impl Text, writes: &[Write], j: usize, failed: &mut Failed) {
    let w = &writes[j];
    if text.holds(w.at, &w.old) {
        return;
    }
    if let Err(error) = text.put(w.at, &w.old) {
        crate::log::error!(name = w.name, at = format_args!("{:#x}", w.at), %error, "replace: could not put the title's code back");
        give_back(text, &error.left, &mut failed.writable);
    }
    if !text.holds(w.at, &w.old) {
        failed.live.push(j);
    }
}

fn give_back(text: &mut impl Text, left: &[(Range<usize>, u32)], writable: &mut Vec<Range<usize>>) {
    if left.is_empty() {
        return;
    }
    if let Err((error, refused)) = text.protect(left) {
        crate::log::error!(%error, "replace: a page of the title's code stays writable");
        writable.extend(refused.into_iter().map(|(range, _)| range));
    }
}

fn failure(
    writes: &[Write],
    failed: Failed,
    placed: &mut Vec<(Range<usize>, String)>,
) -> ReplaceError {
    let live: Vec<(String, usize)> = failed
        .live
        .iter()
        .map(|&j| {
            let w = &writes[j];
            placed.push((w.at..w.at + w.new.len(), w.name.to_owned()));
            (w.name.to_owned(), w.at)
        })
        .collect();
    let w = &writes[failed.index];
    let (name, at, source) = (w.name.to_owned(), w.at, failed.source);
    if live.is_empty() && failed.writable.is_empty() {
        ReplaceError::Write { name, at, source }
    } else {
        ReplaceError::NotPutBack {
            name,
            at,
            source,
            live,
            writable: failed.writable,
        }
    }
}

/// # Safety
/// As [`replace_all`].
pub unsafe fn replace(
    name: &str,
    at: usize,
    expected: &[u8],
    with: usize,
) -> Result<Replaced, ReplaceError> {
    let entry = Entry {
        name,
        at,
        expected,
        with,
    };
    // SAFETY: as this function's contract.
    unsafe { replace_all(&[entry], &[]) }.map(|r| r[0])
}

/// # Safety
/// As [`replace_all`].
pub unsafe fn rewrite_call(
    name: &str,
    at: usize,
    expected: [u8; 5],
    with: usize,
) -> Result<Replaced, ReplaceError> {
    let call = Call {
        name,
        at,
        expected,
        with,
    };
    // SAFETY: as this function's contract.
    unsafe { replace_all(&[], &[call]) }.map(|r| r[0])
}

/// Points the title's direct call at `at` to `hook`, also when [`replace_all`] rewrote it before,
/// and returns the function it reached until now, for `hook` to call.
///
/// # Safety
/// As [`call_site`], with `expected` the title's own bytes there.
pub unsafe fn chain_call(at: usize, expected: &[u8; 5], hook: usize) -> Result<usize, DetourError> {
    // SAFETY: mapped code, by contract.
    let found = unsafe { (at as *const [u8; 5]).read() };
    let reached = if found == *expected {
        let [_, a, b, c, d] = found;
        (at + 5).wrapping_add_signed(i32::from_le_bytes([a, b, c, d]) as isize)
    } else {
        REWRITTEN
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|r| r.at == at && r.now == found)
            .ok_or(DetourError::OtherCode(at))?
            .with
    };
    // SAFETY: as this function's contract; `found` was read above.
    unsafe { call_site(at, &found, hook) }?;
    Ok(reached)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: [u8; 20] = [
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x05, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0xB8, 1, 0, 0,
        0, 0xC3,
    ];
    const CALLER: usize = 0;
    const SITE: usize = 4;
    const CALLEE: usize = 14;
    const CALLEE_ENTRY: &[u8] = &[0xB8, 1, 0, 0, 0];
    const CALL_BYTES: [u8; 5] = [0xE8, 0x05, 0, 0, 0];

    extern "win64" fn product(rcx: usize, rdx: usize) -> usize {
        rcx * rdx
    }

    fn ours() -> usize {
        product as *const () as usize
    }

    fn title() -> usize {
        crate::host::mem::code(&CODE).unwrap().as_ptr() as usize
    }

    fn run(at: usize, rcx: usize, rdx: usize) -> usize {
        // SAFETY: code of `title`'s, which takes two arguments in the Microsoft x64 ABI.
        unsafe {
            std::mem::transmute::<usize, extern "win64" fn(usize, usize) -> usize>(at)(rcx, rdx)
        }
    }

    fn bytes(at: usize, len: usize) -> &'static [u8] {
        // SAFETY: a page of `title`'s, mapped for the process.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) }
    }

    fn perms(at: usize) -> &'static str {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualQuery};
        // SAFETY: a structure of integers and pointers, filled by the call.
        let mut info = unsafe { std::mem::zeroed() };
        // SAFETY: our own structure.
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if info.Protect == PAGE_EXECUTE_READ {
            "r-xp"
        } else {
            "other"
        }
    }

    #[test]
    fn a_replaced_function_is_never_run_and_every_call_returns_ours() {
        let at = title();
        assert_eq!((run(at + CALLER, 6, 7), run(at + CALLEE, 6, 7)), (1, 1));
        // SAFETY: the callee's whole first instruction, which nothing runs now.
        let replaced = unsafe { replace("callee", at + CALLEE, CALLEE_ENTRY, ours()) }.unwrap();
        assert_eq!(run(at + CALLEE, 6, 7), 42, "called at its entry");
        assert_eq!(run(at + CALLER, 6, 7), 42, "called by the title's caller");
        let relay = replaced.relay.expect("ours out of reach of the entry");
        assert_eq!(bytes(at + CALLEE, 5), jump(at + CALLEE, relay).unwrap());
        assert_eq!(bytes(relay, 14), absolute_jump(ours()));
        assert_eq!(
            perms(at),
            "r-xp",
            "the title's page is read and execute again"
        );
        assert_eq!(perms(relay), "r-xp");
    }

    #[test]
    fn a_group_with_one_mismatch_anywhere_writes_nothing() {
        let (a, b, c) = (title(), title(), title());
        let entry = |name, at| Entry {
            name,
            at: at + CALLEE,
            expected: CALLEE_ENTRY,
            with: ours(),
        };
        let other = [0xB8, 2, 0, 0, 0];
        let entries = [
            entry("a", a),
            Entry {
                expected: &other,
                ..entry("b", b)
            },
            entry("c", c),
        ];
        let call = Call {
            name: "a.site",
            at: a + SITE,
            expected: CALL_BYTES,
            with: ours(),
        };
        // SAFETY: refused before anything is written.
        let refused = unsafe { replace_all(&entries, &[call]) };
        let Err(ReplaceError::OtherCode { name, at, .. }) = &refused else {
            panic!("{refused:?}")
        };
        assert_eq!((name.as_str(), *at), ("b", b + CALLEE));
        for page in [a, b, c] {
            assert_eq!(bytes(page, CODE.len()), CODE);
            assert_eq!(perms(page), "r-xp");
        }
        let entries = [entry("a", a), entry("b", b), entry("c", c)];
        // SAFETY: the bytes of each page, which nothing runs now.
        let replaced = unsafe { replace_all(&entries, &[call]) }.unwrap();
        assert_eq!(replaced.len(), 4);
        assert_eq!([a, b, c].map(|p| run(p + CALLEE, 6, 7)), [42; 3]);
        let mut rewritten = jump(a + SITE, replaced[3].relay.unwrap()).unwrap();
        rewritten[0] = CALL;
        assert_eq!(bytes(a + SITE, 5), rewritten);
    }
}
