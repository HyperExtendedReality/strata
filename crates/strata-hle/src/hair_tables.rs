//! The hair's three small tables are copied from the bytes they have when the
//! copy is recorded (`STRATA_HAIR_TABLES=0` turns it off).
//!
//! The title writes them anew every frame, each into a buffer that a copy takes
//! to a texture: two with the colours along a strand and one with its width, in
//! rows for the hair in sight. What draws a character's hair names its rows by
//! number, and the numbers move as characters come and go. A copy reads its
//! source when it runs, which here can be after the title has written a later
//! frame's rows over it: this frame's numbers then name other rows, or empty
//! ones, and hair turns grey for a frame.
//!
//! The textures are known by the programs that read them, which name them in
//! their descriptor table. From then on a copy into one of them takes its source
//! from memory of the list's own, filled as it is recorded.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use strata_gpu::thin_list::TextureCopy;

/// Colours (two) and widths.
const TABLES: usize = 3;
/// More than any of them takes: 320 rows of 64 texels.
const MOST_BYTES: u64 = 256 << 10;
/// The user SGPR with the descriptor table of root parameter 0.
const TABLE_SGPR: usize = 4;
/// The high half of every table's address: these programs clear the register
/// behind [`TABLE_SGPR`] before they load, and their loads then take this one.
const HIGH_SGPR: usize = 31;

/// A program that reads tables: the first 8 bytes of its container's BLAKE3, and
/// each table with its texture's place in the descriptor table, in bytes.
type Reader = (u64, &'static [(usize, u64)]);
const COLOURS: &[(usize, u64)] = &[(0, 992), (1, 1024)];
const READERS: [Reader; 9] = [
    // CS_ResolveToGBufferTiled_0 to _7
    (0x1c81_6562_6a58_1de4, COLOURS),
    (0x0ccc_1487_7cbe_c21e, COLOURS),
    (0xa83a_0864_ccef_9b67, COLOURS),
    (0x7383_50c1_a01b_713a, COLOURS),
    (0xd240_837d_597c_e9d1, COLOURS),
    (0xf7fe_cc64_e2b9_8ed5, COLOURS),
    (0x0c03_80d9_ec64_8626, COLOURS),
    (0x54bc_c847_8432_ba15, COLOURS),
    // CSGenerateHairVB
    (0x72f5_52f4_553f_b5f9, &[(2, 960)]),
];

struct Tables {
    /// The readers' translated programs, in the order of [`READERS`]; 0: not made yet.
    programs: [AtomicU64; READERS.len()],
    /// The tables' addresses, as the last reader named them; 0: none yet.
    at: [AtomicU64; TABLES],
}

static TABLES_NOW: Tables = Tables::new();

impl Tables {
    const fn new() -> Self {
        Self {
            programs: [const { AtomicU64::new(0) }; READERS.len()],
            at: [const { AtomicU64::new(0) }; TABLES],
        }
    }

    fn made(&self, container: u64, spirv: u64) {
        if let Some(n) = READERS.iter().position(|r| r.0 == container) {
            self.programs[n].store(spirv, Relaxed);
        }
    }

    fn used(&self, spirv: u64, table: u64, read: impl Fn(u64) -> Option<Vec<u32>>) {
        let Some(n) = self.programs.iter().position(|p| p.load(Relaxed) == spirv) else {
            return;
        };
        for &(which, byte) in READERS[n].1 {
            // A texture's descriptor starts with its address, in units of 256 bytes.
            if let Some([low, high]) = read(table + byte).as_deref() {
                let at = (u64::from(*low) | u64::from(high & 0xff) << 32) << 8;
                if self.at[which].load(Relaxed) != at {
                    self.at[which].store(at, Relaxed);
                }
            }
        }
    }

    /// The bytes of `copy`'s source if it fills one of the tables from a buffer.
    fn source(&self, copy: &TextureCopy) -> Option<u64> {
        let (to, from) = (&copy.dst, &copy.src);
        let plain = copy.src_origin == [0; 3] && copy.extent[2] == 1 && from.tiling.is_none();
        if !plain || to.va == 0 || !self.at.iter().any(|a| a.load(Relaxed) == to.va) {
            return None;
        }
        let row = u64::from(copy.extent[0]) * u64::from(from.bpe);
        let len = u64::from(copy.extent[1].checked_sub(1)?) * from.row_pitch + row;
        (1..=MOST_BYTES).contains(&len).then_some(len)
    }
}

fn table_of(sgprs: &[u32; 32]) -> u64 {
    u64::from(sgprs[TABLE_SGPR]) | u64::from(sgprs[HIGH_SGPR]) << 32
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("STRATA_HAIR_TABLES").is_ok_and(|v| v.trim() == "0"))
}

/// The compute program of `container` was translated to what `spirv` hashes.
pub(crate) fn made(container: &[u8], spirv: u64) {
    let hash = blake3::hash(container);
    if let Some(first) = hash.as_bytes().first_chunk::<8>() {
        TABLES_NOW.made(u64::from_be_bytes(*first), spirv);
    }
}

/// The compute program `spirv` runs with `sgprs`; `read` gives two dwords of the
/// title's memory.
#[inline]
pub(crate) fn used(spirv: u64, sgprs: &[u32; 32], read: impl Fn(u64) -> Option<Vec<u32>>) {
    TABLES_NOW.used(spirv, table_of(sgprs), read);
}

/// Before `copy` is recorded: one that fills a table gets a source of its own, in
/// memory that `take(bytes, alignment)` gives.
pub(crate) fn early(copy: &mut TextureCopy, take: impl FnOnce(usize, usize) -> Option<usize>) {
    let Some(len) = TABLES_NOW.source(copy).filter(|_| enabled()) else {
        return;
    };
    if !crate::d3d12x::ensure_readable(copy.src.va, len as usize) {
        return;
    }
    let Some(own) = take(len as usize, 512) else {
        return;
    };
    // SAFETY: the source was just found readable, and the list's own memory has
    // `len` bytes that nothing else uses.
    unsafe {
        std::ptr::copy_nonoverlapping(copy.src.va as *const u8, own as *mut u8, len as usize);
    }
    copy.src.va = own as u64;
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        crate::crash::log_line("hair tables: copied from what they hold when recorded")
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_gpu::thin_list::Surface;

    fn copy(to: u64, from: u64, rows: u32) -> TextureCopy {
        let surface = |va| Surface {
            va,
            row_pitch: 256,
            slice_pitch: 256 * u64::from(rows),
            bpe: 4,
            tiling: None,
        };
        TextureCopy {
            dst: surface(to),
            dst_origin: [0; 3],
            src: surface(from),
            src_origin: [0; 3],
            extent: [64, rows, 1],
        }
    }

    #[test]
    fn only_textures_a_reader_named_are_tables() {
        let t = Tables::new();
        assert_eq!(t.source(&copy(0x12_3400, 0x1000, 128)), None);
        t.made(READERS[3].0, 77);
        t.made(1, 78);
        let table = |at: u64| match at {
            1992 => Some(vec![0x1234, 0xabcd_ef00]),
            2024 => Some(vec![0x5678, 1]),
            _ => None,
        };
        t.used(78, 1000, table);
        assert_eq!(t.source(&copy(0x12_3400, 0x1000, 128)), None);
        t.used(77, 1000, table);
        assert_eq!(t.source(&copy(0x12_3400, 0x1000, 128)), Some(128 * 256));
        assert!(t.source(&copy(0x100_0056_7800, 0x1000, 150)).is_some());
        assert_eq!(t.source(&copy(0, 0x1000, 128)), None);
        // Larger than any table, and one from the middle of a surface.
        assert_eq!(t.source(&copy(0x12_3400, 0x1000, 4096)), None);
        let mut part = copy(0x12_3400, 0x1000, 128);
        part.src_origin = [1, 0, 0];
        assert_eq!(t.source(&part), None);
    }

    /// Run G348: with the low half alone no table was ever found.
    #[test]
    fn a_descriptor_table_may_lie_above_4_gib() {
        let mut sgprs = [7; 32];
        (sgprs[TABLE_SGPR], sgprs[HIGH_SGPR]) = (0x6118_0000, 0x10);
        assert_eq!(table_of(&sgprs), 0x10_6118_0000);
    }

    #[test]
    fn a_table_keeps_the_rows_of_its_recording() {
        let mut rows = vec![0x11u8; 128 * 256];
        let mut own = vec![0u8; 128 * 256];
        let to = 0x7_7777_0000;
        TABLES_NOW.at[2].store(to, Relaxed);
        let mut c = copy(to, rows.as_ptr() as u64, 128);
        early(&mut c, |len, _| {
            assert!(len <= own.len());
            Some(own.as_mut_ptr() as usize)
        });
        rows.fill(0x22);
        assert_eq!(c.src.va, own.as_ptr() as u64);
        assert!(own.iter().all(|&b| b == 0x11));
        TABLES_NOW.at[2].store(0, Relaxed);
    }
}
