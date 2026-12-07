//! DirectStorage 64 KiB physical-page alias tripwire and payload integrity ledger.
//!
//! Tracks 64-bit hashes of every payload piece written into title memory (split
//! by 64 KiB console page), records physical-page map/unmap history, and trips
//! when a page with a recently written payload is unmapped, remapped, or
//! overwritten through an alias.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Console page size (64 KiB): the unit physical pages, GPU page views, and sparse tiles use.
pub const PAGE_SIZE: usize = 0x1_0000;

/// Fast non-cryptographic 64-bit hash (four multiply-rotate lanes + length mix).
pub fn hash(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = [
        0x243F_6A88_85A3_08D3u64,
        0x1319_8A2E_0370_7344,
        0xA409_3822_299F_31D0,
        0x082E_FA98_EC4E_6C89,
    ];
    let mut mix = |block: &[u8]| {
        for (lane, word) in h.iter_mut().zip(block.chunks_exact(8)) {
            *lane = (*lane ^ u64::from_le_bytes(word.try_into().unwrap()))
                .wrapping_mul(K)
                .rotate_left(29);
        }
    };
    let mut blocks = bytes.chunks_exact(32);
    for block in &mut blocks {
        mix(block);
    }
    let mut tail = [0u8; 32];
    tail[..blocks.remainder().len()].copy_from_slice(blocks.remainder());
    mix(&tail);
    let x = h[0]
        ^ h[1].rotate_left(16)
        ^ h[2].rotate_left(32)
        ^ h[3].rotate_left(48)
        ^ (bytes.len() as u64).wrapping_mul(K);
    (x ^ (x >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// Physical page backing an address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Backing {
    pub page: usize,
    pub kind: &'static str,
}

/// State of a DirectStorage destination page list at execution time.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum PageList {
    #[default]
    None,
    Same,
    OnStack,
    Changed {
        entries: u8,
        stale: u8,
    },
    NotPages,
}

/// One piece of a payload written into title memory (within one 64 KiB page).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PayloadRecord {
    pub timestamp_ms: u64,
    pub address: usize,
    pub len: u32,
    pub hash: u64,
    pub backing: Option<Backing>,
    pub list: PageList,
}

/// A physical-page mapping event recorded in `MapHistory`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapEvent {
    pub timestamp_ms: u64,
    pub page: usize,
    pub virtual_address: usize,
    pub op: &'static str,
}

/// Alert emitted when a tracked 64 KiB physical page changes mapping within the tripwire window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripwireAlert {
    pub page: usize,
    pub op: &'static str,
    pub virtual_address: usize,
    pub payload_address: usize,
    pub age_ms: u64,
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Tripwire window in milliseconds from `STRATA_DS_TRIPWIRE` / `XCL_DS_TRIPWIRE` (seconds).
pub fn tripwire_window_ms() -> u64 {
    static WIN: OnceLock<u64> = OnceLock::new();
    *WIN.get_or_init(|| {
        crate::envx::var("STRATA_DS_TRIPWIRE")
            .or_else(|_| crate::envx::var("XCL_DS_TRIPWIRE"))
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|&s| s > 0.0)
            .map_or(0, |s| (s * 1000.0) as u64)
    })
}

/// Ledger of 64 KiB page payloads and mapping history.
#[derive(Default)]
pub struct AliasLedger {
    /// Most recent payload per physical page.
    by_page: HashMap<usize, PayloadRecord>,
    /// Ring buffer of recent map/unmap events.
    history: VecDeque<MapEvent>,
    max_history: usize,
}

impl AliasLedger {
    pub fn new(max_history: usize) -> Self {
        Self {
            by_page: HashMap::new(),
            history: VecDeque::new(),
            max_history: max_history.max(16),
        }
    }

    /// Record a DirectStorage payload write split across 64 KiB page boundaries.
    pub fn record_payload_write(
        &mut self,
        address: usize,
        bytes: &[u8],
        backing_fn: impl Fn(usize) -> Option<Backing>,
        list: PageList,
    ) {
        let ts = now_ms();
        let mut offset = 0usize;
        while offset < bytes.len() {
            let cur_addr = address + offset;
            let page_rem = PAGE_SIZE - (cur_addr % PAGE_SIZE);
            let chunk_len = (bytes.len() - offset).min(page_rem);
            let chunk = &bytes[offset..offset + chunk_len];
            let backing = backing_fn(cur_addr);
            let rec = PayloadRecord {
                timestamp_ms: ts,
                address: cur_addr,
                len: chunk_len as u32,
                hash: hash(chunk),
                backing,
                list,
            };
            if let Some(b) = backing {
                self.by_page.insert(b.page, rec);
            }
            offset += chunk_len;
        }
    }

    /// Record a physical-page mapping change and return a `TripwireAlert` if a
    /// payload was written to `page` within `window_ms`.
    pub fn record_mapping_change(
        &mut self,
        page: usize,
        virtual_address: usize,
        op: &'static str,
        window_ms: u64,
    ) -> Option<TripwireAlert> {
        let ts = now_ms();
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(MapEvent {
            timestamp_ms: ts,
            page,
            virtual_address,
            op,
        });

        if window_ms == 0 {
            return None;
        }
        let rec = self.by_page.get(&page)?;
        let age_ms = ts.saturating_sub(rec.timestamp_ms);
        if age_ms <= window_ms {
            Some(TripwireAlert {
                page,
                op,
                virtual_address,
                payload_address: rec.address,
                age_ms,
            })
        } else {
            None
        }
    }

    /// Verify whether `current_bytes` at `page` still match the recorded payload hash.
    pub fn verify_page(&self, page: usize, current_bytes: &[u8]) -> Option<bool> {
        let rec = self.by_page.get(&page)?;
        if current_bytes.len() < rec.len as usize {
            return Some(false);
        }
        Some(hash(&current_bytes[..rec.len as usize]) == rec.hash)
    }

    pub fn history(&self) -> &VecDeque<MapEvent> {
        &self.history
    }
}

static GLOBAL_LEDGER: OnceLock<Mutex<AliasLedger>> = OnceLock::new();

pub fn global_ledger() -> &'static Mutex<AliasLedger> {
    GLOBAL_LEDGER.get_or_init(|| Mutex::new(AliasLedger::new(2048)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_detects_single_bit_flip() {
        let mut a = vec![0xABu8; 4096];
        let h1 = hash(&a);
        a[1337] ^= 1;
        let h2 = hash(&a);
        assert_ne!(h1, h2);
    }

    #[test]
    fn tripwire_fires_on_recent_page_unmap_and_verifies_payload() {
        let mut ledger = AliasLedger::new(64);
        let data = vec![0x5Au8; 1024];
        ledger.record_payload_write(
            0x2000_0000,
            &data,
            |_| {
                Some(Backing {
                    page: 7,
                    kind: "xmem",
                })
            },
            PageList::Same,
        );
        assert_eq!(ledger.verify_page(7, &data), Some(true));
        let mut corrupted = data.clone();
        corrupted[0] = 0xFF;
        assert_eq!(ledger.verify_page(7, &corrupted), Some(false));

        let alert = ledger
            .record_mapping_change(7, 0x2000_0000, "unmap", 5_000)
            .expect("tripwire should fire");
        assert_eq!(alert.page, 7);
        assert_eq!(alert.op, "unmap");
    }
}
