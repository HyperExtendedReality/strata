//! Clean-room console data format decoders and layout tables.
//!
//! Pure byte-in / byte-out modules with zero external media or SDK dependencies:
//! - [`texture`]: Full DXGI/GFX10 texture-format table and RDNA2 tiled layout math.
//! - [`bcpack`]: Hardware-compatible BCPack (rANS + BC1/BC3/BC4/BC5/BC6H/BC7) decoder.
//! - [`xma`]: XMA / XMA2 packet parser and frame-level audio decoder.

pub mod bcpack;
pub(crate) mod envx;
pub mod gfx;
pub mod opus;
pub mod opus_native;
pub mod precompiled_index;
/// Title-specific archive format; only with the off-by-default `sgd5`
/// feature (a plug-in, not part of the general runtime).
#[cfg(feature = "sgd5")]
pub mod sgd5;
pub mod texture;
pub mod wmapro;
mod wmapro_tables;
pub mod xma;

/// Returns `true` if `dir` contains a published precompiled shader/pipeline index.
pub fn has_precompiled_index(dir: &std::path::Path) -> bool {
    precompiled_index::precompiled_index_present(dir)
}

/// Computes the canonical hex container hash for precompiled index lookup.
pub fn precompiled_container_hash(bytes: &[u8]) -> String {
    precompiled_index::container_hash_hex(bytes)
}

/// Checks whether `bytes` begins with an `SGD5` title-archive header (when `sgd5` feature is enabled).
#[cfg(feature = "sgd5")]
pub fn is_sgd5_archive(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == b"SGD5"
}
