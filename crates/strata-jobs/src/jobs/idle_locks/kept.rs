mod sites;

use super::super::image::kept;
use crate::host::slots;
use crate::patching::replace::{ReplaceError, patch_group};
use sites::{GIVES, MIXED, TAKES};
use std::cell::Cell;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

const HEAD: usize = 0xa9b_3da8;
const LINKS: usize = 0xa9b_3d20;
const EMPTY: u16 = 0x40;
const LIVE: u32 = 1 << 31;
const SEATS: u16 = 12;
const APART: u16 = 5;

#[derive(Clone, Copy, PartialEq)]
enum Reg {
    Rbx = 3,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

struct Pool {
    base: usize,
    offset: i32,
}

static POOL: OnceLock<Pool> = OnceLock::new();
static SEATED: Mutex<u16> = Mutex::new(0);

thread_local! {
    static SEAT: Cell<bool> = const { Cell::new(false) };
}

impl Pool {
    fn head(&self) -> &AtomicU64 {
        unsafe { AtomicU64::from_ptr((self.base + HEAD) as *mut u64) }
    }

    fn link(&self, index: u16) -> &AtomicU16 {
        unsafe { AtomicU16::from_ptr((self.base + LINKS + 2 * usize::from(index)) as *mut u16) }
    }

    fn take(&self) -> Option<u16> {
        let mut seen = self.head().load(Ordering::Acquire);
        loop {
            let index = (seen >> 32) as u16;
            if index >= EMPTY {
                return None;
            }
            let next = (seen >> 48) as u16;
            let after = self.link(next).load(Ordering::Acquire);
            let new = u64::from((seen as u32).wrapping_add(1))
                | u64::from(next) << 32
                | u64::from(after) << 48;
            match self
                .head()
                .compare_exchange(seen, new, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Some(index),
                Err(now) => seen = now,
            }
        }
    }

    fn give(&self, index: u16) {
        let mut seen = self.head().load(Ordering::Acquire);
        loop {
            let first = (seen >> 32) as u16;
            self.link(index).store(first, Ordering::Release);
            let new = u64::from(seen as u32) | u64::from(index) << 32 | u64::from(first) << 48;
            match self
                .head()
                .compare_exchange(seen, new, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return,
                Err(now) => seen = now,
            }
        }
    }

    fn seat(&self) -> Option<u32> {
        let mut seated = SEATED.lock().unwrap_or_else(PoisonError::into_inner);
        if *seated == SEATS {
            return None;
        }
        let first = *seated * APART;
        *seated += 1;
        let mut others = [0; EMPTY as usize];
        let mut count = 0;
        let mut kept = 0;
        while kept >> 8 == 0
            && let Some(index) = self.take()
        {
            if index == first || index == first + 1 {
                kept = kept << 8 | u32::from(index + 1);
            } else {
                others[count] = index;
                count += 1;
            }
        }
        for &index in others[..count].iter().rev() {
            self.give(index);
        }
        Some(kept)
    }
}

pub(super) fn settle() {
    if SEAT.get() {
        return;
    }
    if let Some(pool) = POOL.get() {
        SEAT.set(true);
        if let Some(first) = pool.seat() {
            // SAFETY: the slot taken for this, on this thread.
            unsafe { (slots::here(pool.offset) as *mut u32).write(first | LIVE) };
        }
    }
}

struct Code {
    bytes: Vec<u8>,
    at: usize,
    jumps: Vec<(usize, u8)>,
    marks: [usize; 3],
}

const DONE: u8 = 0;
const SLOW: u8 = 1;
const AGAIN: u8 = 2;

impl Code {
    fn new(at: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(128),
            at,
            jumps: Vec::new(),
            marks: [0; 3],
        }
    }

    fn put(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    fn mark(&mut self, label: u8) {
        self.marks[usize::from(label)] = self.bytes.len();
    }

    fn jump(&mut self, opcode: u8, label: u8) {
        self.bytes.push(opcode);
        self.jumps.push((self.bytes.len(), label));
        self.bytes.push(0);
    }

    fn reach(&mut self, opcode: &[u8], target: usize) -> Option<()> {
        self.put(opcode);
        let next = self.at + self.bytes.len() + 4;
        self.put(
            &i32::try_from(target as i64 - next as i64)
                .ok()?
                .to_le_bytes(),
        );
        Some(())
    }

    fn load_kept(&mut self, offset: i32) {
        self.put(&[0x65, 0x8b, 0x04, 0x25]);
        self.put(&offset.to_le_bytes());
        self.put(&[0x85, 0xc0]);
        self.jump(0x79, SLOW);
    }

    fn store_kept(&mut self, offset: i32) {
        self.put(&[0x0d, 0x00, 0x00, 0x00, 0x80, 0x65, 0x89, 0x04, 0x25]);
        self.put(&offset.to_le_bytes());
        self.jump(0xeb, DONE);
    }

    fn finish(mut self, len: usize) -> Option<Vec<u8>> {
        if self.bytes.len() < len {
            self.jump(0xeb, DONE);
        }
        self.marks[usize::from(DONE)] = len;
        for &(place, label) in &self.jumps {
            let to = self.marks[usize::from(label)] as i64 - (place as i64 + 1);
            self.bytes[place] = i8::try_from(to).ok()? as u8;
        }
        if self.bytes.len() > len {
            return None;
        }
        self.bytes.resize(len, 0xcc);
        Some(self.bytes)
    }
}

fn take(pool: &Pool, at: usize, len: usize, table: Option<Reg>) -> Option<Vec<u8>> {
    let head = pool.base + HEAD;
    let mut code = Code::new(at);
    if table.is_none() {
        code.reach(&[0x4c, 0x8d, 0x05], pool.base + LINKS)?;
    }
    code.load_kept(pool.offset);
    code.put(&[0x0f, 0xb6, 0xd0, 0xff, 0xca]);
    code.jump(0x78, SLOW);
    code.put(&[0xc1, 0xe8, 0x08, 0x0f, 0xb6, 0xc0]);
    code.store_kept(pool.offset);
    code.mark(SLOW);
    code.reach(&[0x48, 0x8b, 0x05], head)?;
    code.mark(AGAIN);
    code.put(&[
        0x48, 0x89, 0xc2, 0x48, 0xc1, 0xea, 0x20, 0x66, 0x83, 0xfa, 0x40,
    ]);
    code.jump(0x74, SLOW);
    code.put(&[
        0x49, 0x89, 0xc1, 0x44, 0x8d, 0x50, 0x01, 0x49, 0xc1, 0xe9, 0x30,
    ]);
    let table = table.unwrap_or(Reg::R8);
    let (far, low) = (table as u8 >> 3, table as u8 & 7);
    code.put(&if table == Reg::R8 {
        [
            0x47, 0x0f, 0xb7, 0x1c, 0x48, 0x49, 0xc1, 0xe1, 0x20, 0x49, 0xc1, 0xe3, 0x30, 0x4d,
            0x09, 0xd9,
        ]
    } else {
        [
            0x46 | far,
            0x0f,
            0xb7,
            0x04,
            0x48 | low,
            0x49,
            0xc1,
            0xe1,
            0x20,
            0x49,
            0xc1,
            0xe0,
            0x30,
            0x4d,
            0x09,
            0xc1,
        ]
    });
    code.put(&[0x4d, 0x09, 0xca]);
    code.reach(&[0xf0, 0x4c, 0x0f, 0xb1, 0x15], head)?;
    code.jump(0x75, AGAIN);
    code.finish(len)
}

fn give(pool: &Pool, at: usize, len: usize, index: Reg, others: &[u8]) -> Option<Vec<u8>> {
    let head = pool.base + HEAD;
    let (far, low) = (index as u8 >> 3, index as u8 & 7);
    let mut code = Code::new(at);
    code.put(others);
    code.load_kept(pool.offset);
    code.put(&[0xa9, 0x00, 0xff, 0x00, 0x00]);
    code.jump(0x75, SLOW);
    code.put(&[0xc1, 0xe0, 0x08, 0x40 | far, 0x8d]);
    code.put(if low == 4 {
        &[0x4c, 0x24, 0x01]
    } else {
        &[][..]
    });
    if low != 4 {
        code.put(&[0x48 | low, 0x01]);
    }
    code.put(&[0x09, 0xc8]);
    code.store_kept(pool.offset);
    code.mark(SLOW);
    code.reach(&[0x4c, 0x8d, 0x05], pool.base + LINKS)?;
    code.reach(&[0x48, 0x8b, 0x05], head)?;
    code.mark(AGAIN);
    code.put(&[0x48, 0x89, 0xc1, 0x48, 0xc1, 0xe9, 0x20]);
    code.put(&[0x66, 0x41 | far << 1, 0x89, 0x0c, 0x40 | low << 3]);
    code.put(&[
        0x0f,
        0xb7,
        0xc9,
        0xc1,
        0xe1,
        0x10,
        0x40 | far,
        0x0b,
        0xc8 | low,
    ]);
    code.put(&[0x48, 0xc1, 0xe1, 0x20, 0x89, 0xc2, 0x48, 0x09, 0xd1]);
    code.reach(&[0xf0, 0x48, 0x0f, 0xb1, 0x0d], head)?;
    code.jump(0x75, AGAIN);
    code.finish(len)
}

pub(super) unsafe fn install(
    base: usize,
    same: impl Fn(usize, usize, u64) -> bool,
) -> Result<(), ReplaceError> {
    let Some(offset) = slots::take(1) else {
        return Ok(());
    };
    let pool = POOL.get_or_init(|| Pool { base, offset });
    let sites = TAKES.len() + GIVES.len() + MIXED.len();
    let mut changes = Vec::with_capacity(sites);
    for &(at, table, bytes) in TAKES {
        let len = if table.is_none() { 122 } else { 115 };
        if let Some(code) = take(pool, base + at, len, table)
            && same(at, len, bytes)
        {
            changes.push((base + at, code));
        }
    }
    let plain = GIVES
        .iter()
        .map(|&(at, len, index, bytes)| (at, len, index, &[][..], bytes));
    for (at, len, index, others, bytes) in plain.chain(MIXED.iter().copied()) {
        if let Some(code) = give(pool, base + at, len, index, others)
            && same(at, len, bytes)
        {
            changes.push((base + at, code));
        }
    }
    if changes.len() != sites {
        crate::log::warn!(
            placed = changes.len(),
            of = sites,
            "kept locks: some of the title's lock slots stay shared"
        );
    }
    let changes = changes.iter().map(|(at, code)| (*at, &code[..]));
    kept("kept locks", unsafe { patch_group("kept_locks", changes) })?;
    Ok(())
}
