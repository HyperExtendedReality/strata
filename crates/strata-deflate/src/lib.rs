//! Whole-buffer zlib decompression by libdeflate (Eric Biggers, MIT): a read's
//! compressed and uncompressed bytes are both all there, so nothing has to be
//! kept from one call to the next.

use std::ffi::c_void;
use std::ptr::NonNull;

unsafe extern "C" {
    fn libdeflate_alloc_decompressor() -> *mut c_void;
    fn libdeflate_free_decompressor(d: *mut c_void);
    fn libdeflate_zlib_decompress_ex(
        d: *mut c_void,
        src: *const c_void,
        src_len: usize,
        dst: *mut c_void,
        dst_len: usize,
        used: *mut usize,
        written: *mut usize,
    ) -> i32;
}

/// Why a stream was not decompressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Not a whole, valid zlib stream.
    Bad,
    /// The stream holds more than there is room for.
    TooLong,
}

struct Decompressor(NonNull<c_void>);

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: made by `libdeflate_alloc_decompressor`, freed once.
        unsafe { libdeflate_free_decompressor(self.0.as_ptr()) }
    }
}

/// Decompresses the zlib stream at the start of `src` into `out`, whose old
/// content is dropped, up to `most` bytes. Its checksum is checked. Bytes after
/// the stream are left alone. On an error `out` is left empty.
pub fn zlib(src: &[u8], out: &mut Vec<u8>, most: usize) -> Result<(), Error> {
    thread_local! {
        // SAFETY: a plain call; null when out of memory.
        static OWN: Option<Decompressor> =
            NonNull::new(unsafe { libdeflate_alloc_decompressor() }).map(Decompressor);
    }
    out.clear();
    out.reserve_exact(most);
    let (mut used, mut written) = (0usize, 0usize);
    let r = OWN.with(|d| {
        let d = d.as_ref().ok_or(Error::Bad)?;
        // SAFETY: a live decompressor of this thread's, `src` readable, and
        // `most` bytes of the vector's own room to write, never read before.
        Ok(unsafe {
            libdeflate_zlib_decompress_ex(
                d.0.as_ptr(),
                src.as_ptr().cast(),
                src.len(),
                out.as_mut_ptr().cast(),
                most,
                &mut used,
                &mut written,
            )
        })
    })?;
    match r {
        0 => {
            debug_assert!(written <= most && used <= src.len());
            // SAFETY: the decompressor wrote the first `written` bytes.
            unsafe { out.set_len(written) };
            Ok(())
        }
        3 => Err(Error::TooLong),
        _ => Err(Error::Bad),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "hello hello hello" as zlib packs it.
    const HELLO: [u8; 17] = [
        0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00, 0x3a, 0x2e, 0x06,
        0x7d, 0,
    ];

    #[test]
    fn a_stream_is_decompressed_and_what_follows_it_left_alone() {
        let mut out = vec![9; 3];
        zlib(&HELLO, &mut out, 17).unwrap();
        assert_eq!(out, b"hello hello hello");
        zlib(&HELLO, &mut out, 40).unwrap();
        assert_eq!(out.len(), 17);
    }

    #[test]
    fn too_little_room_a_cut_stream_and_a_wrong_checksum_are_told() {
        let mut out = Vec::new();
        assert_eq!(zlib(&HELLO, &mut out, 16), Err(Error::TooLong));
        assert_eq!(zlib(&HELLO[..12], &mut out, 17), Err(Error::Bad));
        let mut wrong = HELLO;
        wrong[14] ^= 1;
        assert_eq!(zlib(&wrong, &mut out, 17), Err(Error::Bad));
        assert!(out.is_empty());
    }
}
