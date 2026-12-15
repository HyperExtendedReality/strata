//! The host side of the looked-up descriptor table
//! ([`strata_shader::resource::dynamic`]), ported from XSEmu
//! `gpu/src/xs/heaps/dynamic.rs`: the buffer shaders look T#s up in by their
//! words and write their requests into, host-visible so the binder reads the
//! requests and writes the entries in place. Each looked-up T# takes one of
//! its bank's [`DYN_SLOTS`] positions (slot `DYN_BASE + position` of that
//! bank's arrays) and a bucket naming it. Requests are taken from the ring as
//! far as the first one still being written, so work still running loses
//! none. Entries stay for the device's life; once a bank's positions are used
//! up, further words are named once and read the default image.

use std::collections::HashMap;
use std::sync::Mutex;

use strata_shader::resource::DYN_SLOTS;
use strata_shader::resource::dynamic::{
    BANKS, BYTES, HEADER, MAX_REQUESTS, PROBES, RECORD, REQUESTED, REQUESTED_BITS, REQUESTS,
    RESOURCE_BUCKET, RESOURCE_BUCKETS, buckets_of, hash,
};

use crate::runner::BdaBuffer;
use ash::vk;

/// A bank and its words, as a request names them.
type Key = (u32, [u32; 8]);

/// What [`Held::slots`] holds for words none of whose buckets was empty.
const UNPLACED: u32 = u32::MAX;

pub struct DynTable {
    buf: BdaBuffer,
    /// A uniform buffer holding the table's address, low word then high,
    /// bound at set 0 `BINDING_DYN_TABLE` (shaders read the address there,
    /// so their code is the same in every run and the driver's pipeline
    /// cache matches it).
    address_buf: BdaBuffer,
    held: Mutex<Held>,
}

// SAFETY: the mapping lives as long as the buffer; every access is a
// volatile dword read or write, and the bookkeeping is behind the mutex.
unsafe impl Send for DynTable {}
unsafe impl Sync for DynTable {}

#[derive(Default)]
struct Held {
    slots: HashMap<Key, u32>,
    /// Each bank's entries: position, then words.
    entries: [Vec<[u32; 8]>; BANKS as usize],
    named_full: [bool; BANKS as usize],
    /// The count of the next request to take.
    taken: u32,
}

impl DynTable {
    /// The table in `buf` (host-visible, at least [`BYTES`] long), zeroed.
    pub fn new(buf: BdaBuffer, address_buf: BdaBuffer) -> Self {
        assert!(buf.size >= u64::from(BYTES));
        assert!(address_buf.size >= 8);
        // SAFETY: both mapped for their size.
        unsafe {
            std::ptr::write_bytes(buf.ptr, 0, BYTES as usize);
            address_buf.ptr.cast::<u64>().write_volatile(buf.bda);
        }
        Self {
            buf,
            address_buf,
            held: Mutex::new(Held::default()),
        }
    }

    /// The uniform buffer holding [`Self::address`].
    pub fn address_buffer(&self) -> vk::Buffer {
        self.address_buf.buffer
    }

    pub fn address(&self) -> u64 {
        self.buf.bda
    }

    fn dword(&self, byte: u32) -> u32 {
        // SAFETY: inside the mapping; the GPU may write it meanwhile, so it
        // is read once, as it is.
        unsafe {
            self.buf
                .ptr
                .add(byte as usize)
                .cast::<u32>()
                .read_volatile()
        }
    }

    fn set(&self, byte: u32, value: u32) {
        // SAFETY: inside the mapping.
        unsafe {
            self.buf
                .ptr
                .add(byte as usize)
                .cast::<u32>()
                .write_volatile(value);
        }
    }

    /// The requests shaders finished writing since the last take, each bank
    /// and its words, the malformed left out: from the ring up to the first
    /// record not yet holding its request's tag (XSEmu `Dynamic::take`).
    /// Hash bits are cleared when any request was found, so words a shader
    /// still misses are asked for again.
    fn take(&self, taken: &mut u32) -> Vec<Key> {
        let count = self.dword(HEADER);
        if count == *taken {
            return Vec::new();
        }
        if count.wrapping_sub(*taken) > MAX_REQUESTS {
            *taken = count.wrapping_sub(MAX_REQUESTS);
        }
        let mut keys = Vec::new();
        while *taken != count {
            let at = REQUESTS + (*taken & (MAX_REQUESTS - 1)) * RECORD;
            let tag = taken.wrapping_add(1);
            if self.dword(at) != tag {
                break;
            }
            let shape = self.dword(at + 4);
            let (bank, len) = (shape & 0xFF, shape >> 8);
            let well_formed = bank < BANKS && len == 8;
            let words: [u32; 8] = std::array::from_fn(|k| self.dword(at + 8 + 4 * k as u32));
            if self.dword(at) != tag || self.dword(HEADER).wrapping_sub(*taken) > MAX_REQUESTS {
                break;
            }
            if well_formed {
                keys.push((bank, words));
            }
            *taken = tag;
        }
        for w in 0..REQUESTED_BITS / 32 {
            self.set(REQUESTED + 4 * w, 0);
        }
        keys
    }

    /// The byte of `key`'s first empty bucket among the [`PROBES`] a lookup
    /// tries, if any.
    fn bucket(&self, key: &Key) -> Option<u32> {
        let h = hash(&key.1);
        (0..PROBES)
            .map(|p| {
                buckets_of(key.0) + (h.wrapping_add(p) & (RESOURCE_BUCKETS - 1)) * RESOURCE_BUCKET
            })
            .find(|&at| self.dword(at + 32) == 0)
    }

    /// Fills the bucket at byte `at` with `key`'s words, naming `position`:
    /// the words first, the entry last.
    fn fill(&self, at: u32, key: &Key, position: u32) {
        for (k, &w) in key.1.iter().enumerate() {
            self.set(at + 4 * k as u32, w);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.set(at + 32, position + 1);
    }

    /// Enters the T#s shaders asked for since the last take in the table, so
    /// work recorded from now on finds them (XSEmu `Bindless::take_dynamic`),
    /// and returns each bank's entries by position.
    pub fn sync(&self) -> [Vec<[u32; 8]>; BANKS as usize] {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let mut taken = held.taken;
        let keys = self.take(&mut taken);
        held.taken = taken;
        for key in keys {
            if held.slots.contains_key(&key) {
                continue;
            }
            let bank = key.0 as usize;
            if held.entries[bank].len() as u32 >= DYN_SLOTS {
                if !std::mem::replace(&mut held.named_full[bank], true) {
                    eprintln!(
                        "[strata-gpu] all {DYN_SLOTS} {} slots for T#s looked up by their words are in use",
                        ["texture", "storage image"][bank]
                    );
                }
                continue;
            }
            let Some(at) = self.bucket(&key) else {
                held.slots.insert(key, UNPLACED);
                eprintln!(
                    "[strata-gpu] the buckets of looked-up T# {:08x?} are full",
                    key.1
                );
                continue;
            };
            let position = held.entries[bank].len() as u32;
            held.entries[bank].push(key.1);
            held.slots.insert(key, position);
            self.fill(at, &key, position);
            if crate::envx::var("STRATA_TRACE_DYN").is_ok() {
                eprintln!(
                    "[strata-gpu] looked-up {} T# {:08x?} -> slot {}",
                    ["texture", "storage image"][bank],
                    key.1,
                    position
                );
            }
        }
        held.entries.clone()
    }
}
