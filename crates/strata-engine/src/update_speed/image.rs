//! Reading and comparing the title's bytes before any of them changes.

pub(super) const BUILD: &str = crate::parachute_guard::TITLE_HASH;

/// Reads through the kernel, so a bad address answers `false`.
pub(super) fn read(address: usize, bytes: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut copied = 0;
    // SAFETY: our own process and buffer.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut copied,
        )
    };
    ok != 0 && copied == bytes.len()
}

pub(super) fn matches(base: usize, at: usize, expected: &[u8]) -> bool {
    let mut got = vec![0; expected.len()];
    base.checked_add(at).is_some_and(|a| read(a, &mut got)) && got == expected
}
