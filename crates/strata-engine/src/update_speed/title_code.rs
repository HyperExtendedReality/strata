//! What the changes share: code compared before any of it changes, and the switches.

/// Code of the game: its offset in the program, and its bytes.
pub struct Site {
    pub at: usize,
    pub bytes: &'static [u8],
}

/// Puts a change in with `place`, unless its switch says no, and says so if it does not fit.
pub fn guard(switch: &str, what: &str, without: &str, place: impl FnOnce() -> Result<(), String>) {
    if crate::off(switch) {
        return;
    }
    if let Err(why) = place() {
        crate::log::warn!("{switch}: {what} left out: {why}; {without}");
    }
}

/// Compares all of `sites` with the image, before a guard writes to any of them.
///
/// # Safety
/// `base` is a mapped image that reaches past every site.
pub unsafe fn compare(base: usize, sites: &[&Site]) -> Result<(), String> {
    for site in sites {
        // SAFETY: inside the image, by the contract.
        if unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) }
            != site.bytes
        {
            return Err(format!(
                "+{:#x} is not the code this was written for",
                site.at
            ));
        }
    }
    Ok(())
}

/// Memory laid out as the title's image, for the guards' tests: only the pages that are written exist.
#[cfg(test)]
pub mod image {
    use super::Site;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree,
    };

    /// Past every offset the guards name.
    const SIZE: usize = 0xB00_0000;

    pub struct Image {
        pub base: usize,
    }

    impl Image {
        pub fn new(sites: &[&Site]) -> Self {
            // SAFETY: addresses kept for this test alone.
            let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) }
                as usize;
            assert_ne!(base, 0);
            let image = Self { base };
            for site in sites {
                image.write(site.at, site.bytes);
            }
            image
        }

        pub fn write(&self, at: usize, bytes: &[u8]) {
            assert!(at + bytes.len() <= SIZE);
            // SAFETY: inside the addresses kept above; the pages of these bytes are made first (again changes nothing).
            unsafe {
                let made = VirtualAlloc(
                    (self.base + at) as *const _,
                    bytes.len(),
                    MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                );
                assert!(!made.is_null());
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (self.base + at) as *mut u8,
                    bytes.len(),
                );
            }
        }

        /// Bytes that were written before.
        pub fn read(&self, at: usize, len: usize) -> Vec<u8> {
            // SAFETY: made in `write`.
            unsafe { std::slice::from_raw_parts((self.base + at) as *const u8, len) }.to_vec()
        }

        /// With any one byte of `sites` changed, `place` refuses and changes nothing at any of them. What `place` writes
        /// must lie in `sites`.
        pub fn refuses_other_code(
            &self,
            sites: &[&Site],
            place: unsafe fn(usize) -> Result<(), String>,
        ) {
            let all = || {
                sites
                    .iter()
                    .map(|s| self.read(s.at, s.bytes.len()))
                    .collect::<Vec<_>>()
            };
            for site in sites {
                for n in 0..site.bytes.len() {
                    let at = site.at + n;
                    let was = self.read(at, 1)[0];
                    self.write(at, &[was ^ 1]);
                    let before = all();
                    // SAFETY: the code of the test's own image, which nothing runs now.
                    let why = unsafe { place(self.base) }.expect_err("another build's code");
                    assert!(why.contains("not the code"), "+{at:#x}: {why}");
                    assert_eq!(all(), before, "+{at:#x}");
                    self.write(at, &[was]);
                }
            }
        }
    }

    impl Drop for Image {
        fn drop(&mut self) {
            // SAFETY: made in `new`, and nothing runs in it any more.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }
}
