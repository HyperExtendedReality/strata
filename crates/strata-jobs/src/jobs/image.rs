use crate::patching::detour::{DetourError, detour};
use crate::patching::replace::{Call, Entry, ReplaceError, replace_all};
use std::arch::x86_64::{_MM_HINT_ET0, _MM_HINT_T0, _mm_prefetch};
use std::sync::atomic::{AtomicUsize, Ordering};

static BASE: AtomicUsize = AtomicUsize::new(0);

pub(super) struct Code(pub usize, pub usize, pub &'static str);

pub(super) fn mapped(base: usize) {
    BASE.store(base, Ordering::Relaxed);
}

#[inline(always)]
pub(super) fn base() -> usize {
    BASE.load(Ordering::Relaxed)
}

#[inline(always)]
pub(super) unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

#[inline(always)]
pub(super) unsafe fn write<T: Copy>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) };
}

#[inline(always)]
pub(super) unsafe fn global<T: Copy>(rva: usize) -> T {
    unsafe { read(base() + rva) }
}

#[inline(always)]
pub(super) unsafe fn title<F: Copy>(rva: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    unsafe { std::mem::transmute_copy(&(base() + rva)) }
}

#[inline(always)]
pub(super) fn fetch(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) };
}

#[inline(always)]
pub(super) fn fetch_owned(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_ET0>(at as *const i8) };
}

/// The title's code from `start` to `end` as it came, without what the runtime
/// does to every image and without changes that leave its meaning as it was.
pub(super) fn shipped(start: usize, end: usize) -> Vec<u8> {
    let live = unsafe { std::slice::from_raw_parts((base() + start) as *const u8, end - start) };
    let mut code = live.to_vec();
    if let Some(entry) = super::body::displaced(start) {
        code[..entry.len()].copy_from_slice(entry);
    }
    crate::host::scene_pool::as_shipped(start, &mut code);
    crate::host::tls_as_shipped(start, &mut code);
    super::known::as_shipped(start, &mut code);
    code
}

pub(super) fn unchanged(start: usize, end: usize, expected: &str) -> bool {
    blake3::hash(&shipped(start, end)).to_hex().as_str() == expected
}

pub(super) fn same(name: &str, code: &[Code]) -> bool {
    let other = code
        .iter()
        .find(|&&Code(start, end, expected)| !unchanged(start, end, expected));
    if let Some(Code(start, ..)) = other {
        crate::log::warn!(
            name,
            at = format_args!("{start:#x}"),
            "keeping the title's own job, instructions differ"
        );
    }
    other.is_none()
}

pub(super) fn called(at: usize) -> Option<usize> {
    let at = base() + at;
    let [0xe8, a, b, c, d] = (unsafe { (at as *const [u8; 5]).read() }) else {
        return None;
    };
    Some((at + 5).wrapping_add_signed(i32::from_le_bytes([a, b, c, d]) as isize))
}

pub(super) fn call(name: &'static str, at: usize, target: usize, with: usize) -> Call<'static> {
    let [a, b, c, d] = (target as i32 - at as i32 - 5).to_le_bytes();
    Call {
        name,
        at: base() + at,
        expected: [0xe8, a, b, c, d],
        with,
    }
}

pub(super) fn entry(
    name: &'static str,
    at: usize,
    expected: &'static [u8],
    with: usize,
) -> Entry<'static> {
    Entry {
        name,
        at: base() + at,
        expected,
        with,
    }
}

pub(super) fn place(name: &str, entries: &[Entry], calls: &[Call]) -> Result<bool, ReplaceError> {
    kept(name, unsafe { replace_all(entries, calls) }.map(drop))
}

pub(super) fn kept(name: &str, placed: Result<(), ReplaceError>) -> Result<bool, ReplaceError> {
    match placed {
        Ok(()) => Ok(true),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            crate::log::warn!(%error, name, "keeping the title's own job");
            Ok(false)
        }
    }
}

pub(super) fn over(
    name: &str,
    at: usize,
    displaced: &[u8],
    relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> bool {
    match unsafe { detour(base() + at, displaced, relative, hook, original) } {
        Ok(()) => true,
        Err(error @ DetourError::Write(..)) => {
            crate::log::error!(%error, name, "a job of the title may be half replaced");
            true
        }
        Err(error) => {
            crate::log::warn!(%error, name, "keeping the title's own job");
            false
        }
    }
}
