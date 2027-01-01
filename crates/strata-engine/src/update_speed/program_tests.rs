//! The title's file laid out in memory, for tests that run single functions of it.

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
};

pub(crate) struct Laid {
    pub base: usize,
}

/// Stays for good: what is put into it remains reachable.
pub(crate) fn lay_out() -> Laid {
    let path = std::env::var_os("STRATA_TITLE_OPT_TEST_IMAGE").expect("retail image path");
    let raw = std::fs::read(path).expect("read the image");
    assert_eq!(
        blake3::hash(&raw).to_hex().as_str(),
        super::image::BUILD,
        "another build"
    );
    let info = crate::image::ImageInfo::parse(&raw).unwrap();
    // SAFETY: a fresh allocation of the image's size, filled from the file.
    let base = unsafe {
        let base = VirtualAlloc(
            std::ptr::null(),
            info.size_of_image as usize,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
        .cast::<u8>();
        assert!(!base.is_null());
        std::ptr::copy_nonoverlapping(raw.as_ptr(), base, 0x1000);
        for s in &info.sections {
            let len = s.file_size.min(s.virtual_size) as usize;
            std::ptr::copy_nonoverlapping(
                raw.as_ptr().add(s.file_offset as usize),
                base.add(s.rva as usize),
                len,
            );
        }
        crate::tests::relocate(base, &raw);
        base as usize
    };
    Laid { base }
}
