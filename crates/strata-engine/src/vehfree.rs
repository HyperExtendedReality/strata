// SPDX-License-Identifier: GPL-3.0-or-later
//! The vehicles' two-layer GPU buffer pool ("standard_vehicle_2lyr_compute",
//! `VehFreeList`): its list walks capped by default.
//!
//! Runs play-20261205-154606 and play-20261206-183355 froze for good: a
//! title job thread walked the pool's free list in `sub_142626830` (first
//! fit) at full CPU for 22 s with the same registers, holding the title
//! lock at title+0x76B8E70, until the title's 30 s watchdog ended the
//! process. The walk's only ways out are "found" and the sentinel, so the
//! free list held a loop that missed the sentinel. Its twin
//! `sub_142626930` (last fit, backward) and the backward walk of the
//! address list in the free path `sub_140AD5100` have the same shape.
//!
//! - `STRATA_VEH_FREELIST_GUARD` (on by default; `0` turns it off): the three
//!   functions are detoured. Before
//!   the title's own walk, the same walk is made here, at most once over
//!   each node (the pool's node count, `dword_14908F01C`). If it ends as the
//!   title's would, the title's function runs as it was. If it comes back
//!   to a node, or would read a node past the table, the title's function
//!   is not run: the allocs return 0, the title's own "no room" (their
//!   callers `sub_140BC0530` / `sub_140BC0670` try once more and leave the
//!   vehicle's record without that buffer, `+12` / `+14` zero, which
//!   `sub_140BC0750` and `sub_14082C970` take as "nothing to draw with"),
//!   and the free returns without freeing (its callers ignore its result;
//!   the block stays taken). A warning says so with the loop's nodes, the
//!   first time and then at 2, 4, 8, ... times; the node table and the
//!   pool's globals go to `stalls.log` in `STRATA_DATA_DIR`, once a run. The same holds for the links the
//!   title uses at the node its walk stopped on (the block an alloc found,
//!   the next block of a free that merges both neighbours): each must name
//!   a node of the table. And for the free's search for an unused
//!   free-block node: if it would find none and stop on the head (an
//!   `int3` at title+0xAD52AB) or past the table, the free is not run.
//!   The guard also says when an alloc is asked for an owner node that is
//!   still linked (see below): the first 20 times a run with the thread,
//!   the owner's record (`+12`/`+14` sizes, `+24` reference count, `+36`
//!   handle count) and the title's frames on the stack, then their count
//!   at powers of two; a dump of its own the first time.
//! - `STRATA_VEH_REALLOC_FREE` (implies the guard; unset, it follows the
//!   guard, so on by default): an alloc for an owner node that is still
//!   linked frees it first (through the guarded free), and returns "no
//!   room" if that free is refused.
//!
//! Why the second switch: `sub_140BC0380` grows a record's block in three
//! steps, each under the lock on its own: an unlocked size check, the free
//! (`sub_140BC04D0`, which does nothing when the record's size word is
//! already 0), then the alloc (`sub_140BC0530`, which zeroes that word and
//! links the owner node in again without asking whether it is still
//! linked). Two job threads on the same record can run them as A free,
//! B free (nothing), A alloc, B alloc: the owner node is then linked twice
//! in the address list. A model of the title's alloc and free (this
//! module's tests) never corrupts the lists without such a double alloc,
//! and with them it reaches free-list loops and endless free walks; with
//! the free-first rule it stays sound. That race is not seen in a run yet:
//! the guard's "still linked" line is what would show it.
//!
//! `vehlock.rs` serializes the three detours, including the walk and the
//! operation it protects. A grow can span multiple detours, so the
//! free-first rule still matters when two grows interleave.
//!
//! Every writer of the lists holds the title lock (title+0x76B8E70) and so
//! do the callers of all three functions, so the walk made here reads the
//! lists as the title's own will. With neither switch on nothing is placed.

use crate::poolfix::image;
use crate::sites::Function;
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[derive(Clone, Copy)]
struct VehFreeList {
    first_fit: Function,
    last_fit: Function,
    free: Function,
    count: usize,
    table: usize,
    first_free: usize,
    head: usize,
    sentinel: usize,
    header: usize,
    header_len: usize,
    records: usize,
    record_count: usize,
}

const TABLE: VehFreeList = VehFreeList {
    first_fit: Function {
        rva: 0x262_6830,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
        rip_relative: &[],
    },
    last_fit: Function {
        rva: 0x262_6930,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
        rip_relative: &[],
    },
    free: Function {
        rva: 0xAD_5100,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        rip_relative: &[],
    },
    count: 0x908_F01C,
    table: 0x908_F020,
    first_free: 0x908_F02E,
    head: 0x908_F030,
    sentinel: 0x908_F032,
    header: 0x908_F018,
    header_len: 0x30,
    records: 0x908_EFF0,
    record_count: 0x908_F040,
};

/// Bytes of one node.
const NODE: usize = 20;
/// A link that names no node.
const NONE: u16 = 0xFFFF;
/// Nodes the log line names, at most.
const NAMED: usize = 16;

/// One node of the table: `{u16 addr_next, u16 addr_prev, u16 free_next,
/// u16 free_prev, u32 offset, u32 size, u16, u16}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Node {
    addr_next: u16,
    addr_prev: u16,
    free_next: u16,
    free_prev: u16,
    offset: u32,
    size: u32,
    tail: u32,
}

impl Node {
    fn read(bytes: &[u8]) -> Self {
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        Self {
            addr_next: u16_at(0),
            addr_prev: u16_at(2),
            free_next: u16_at(4),
            free_prev: u16_at(6),
            offset: u32_at(8),
            size: u32_at(12),
            tail: u32_at(16),
        }
    }

    /// Not in either list: what `sub_140AD5100` returns early on (size 0,
    /// every link none), and what an unused node is.
    fn unlinked(&self) -> bool {
        self.size == 0
            && [
                self.addr_next,
                self.addr_prev,
                self.free_next,
                self.free_prev,
            ] == [NONE; 4]
    }

    fn text(&self, index: u16) -> String {
        format!(
            "{index}: offset={} size={} addr={}<>{} free={}<>{}",
            self.offset,
            self.size,
            link(self.addr_prev),
            link(self.addr_next),
            link(self.free_prev),
            link(self.free_next)
        )
    }
}

fn link(at: u16) -> String {
    if at == NONE {
        "-".to_owned()
    } else {
        at.to_string()
    }
}

/// The pool as the title's globals give it, read under its lock.
#[derive(Debug, Clone, Copy)]
struct Pool<'a> {
    nodes: &'a [u8],
    first_free: u16,
    head: u16,
    sentinel: u16,
}

impl Pool<'_> {
    fn count(&self) -> usize {
        self.nodes.len() / NODE
    }

    fn node(&self, at: u16) -> Option<Node> {
        let at = usize::from(at);
        (at < self.count()).then(|| Node::read(&self.nodes[at * NODE..(at + 1) * NODE]))
    }

    fn owner(&self, at: u16) -> Option<Node> {
        self.node(at)
            .filter(|_| at < self.first_free && at != self.head && at != self.sentinel)
    }

    /// A free-block node (`sub_140AD52D0`).
    fn is_free(&self, at: u16) -> bool {
        at >= self.first_free && at != self.head && at != self.sentinel
    }
}

/// What a walk does at a node.
enum Step {
    /// The title's walk ends here.
    Stop,
    /// It goes on to this node.
    Next(u16),
}

/// How a walk the title is about to make would go.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Walk {
    /// It ends (or is not made).
    Ends,
    /// It comes back to a node: `path` from its start, the loop from
    /// `path[from]` on.
    Loops { path: Vec<u16>, from: usize },
    /// It would read node `index` (past the table, or not one a walk may
    /// end on) after `after` (`None`: the first read). Also a link the
    /// title uses at the node its walk stopped on (`after`) that names no
    /// node of the table.
    Off { index: u16, after: Option<u16> },
    /// The free's search for an unused free-block node finds none and stops
    /// on node `at`: the head (the title's `int3` at title+0xAD52AB), the
    /// sentinel, or past the table.
    NoSpare { at: u16 },
}

/// The walk from `start`, as `step` goes at each node, made at most once
/// over each node (no allocation unless it does not end): `Ok` with the
/// node it stops on.
fn walk(pool: &Pool, start: u16, step: impl Fn(&Node) -> Step) -> Result<(u16, Node), Walk> {
    let mut at = start;
    let mut prev = None;
    for _ in 0..=pool.count() {
        let Some(node) = pool.node(at) else {
            return Err(Walk::Off {
                index: at,
                after: prev,
            });
        };
        match step(&node) {
            Step::Stop => return Ok((at, node)),
            Step::Next(next) => {
                prev = Some(at);
                at = next;
            }
        }
    }
    // More steps than nodes: it came back to one. Again, keeping the path.
    let mut seen = vec![usize::MAX; pool.count()];
    let mut path = Vec::new();
    let mut at = start;
    loop {
        let i = usize::from(at);
        if seen[i] != usize::MAX {
            return Err(Walk::Loops {
                from: seen[i],
                path,
            });
        }
        seen[i] = path.len();
        path.push(at);
        match pool.node(at).map(|n| step(&n)) {
            Some(Step::Next(next)) if usize::from(next) < pool.count() => at = next,
            // Not reached: the first walk did not end.
            _ => return Err(Walk::Ends),
        }
    }
}

/// The links the title uses at node `at`, where its walk stopped, each
/// one a node of the table, or the first that is not. The title loads
/// them sign-extended and indexes with their low 32 bits, so 0xFFFF lands
/// about 80 GB past the table.
fn links_in(pool: &Pool, at: u16, links: &[u16]) -> Walk {
    match links.iter().find(|&&l| pool.node(l).is_none()) {
        Some(&index) => Walk::Off {
            index,
            after: Some(at),
        },
        None => Walk::Ends,
    }
}

/// `sub_142626830(owner, size)`'s walk: from the head's `free_next`, the
/// first block of `size` or more, or the sentinel. The loop compares the
/// sign-extended link with the zero-extended sentinel; the first test is
/// of 16 bits. On the block found the title links the owner in before it
/// (the block's `addr_prev`, 0x1426268A5) and, on an exact fit, takes the
/// block out of both lists (its `addr_next`, 0x1426268BF, and its free
/// links in `sub_1426268F0`).
fn first_fit(pool: &Pool, size: u32) -> Walk {
    let Some(head) = pool.node(pool.head) else {
        return Walk::Off {
            index: pool.head,
            after: None,
        };
    };
    if head.free_next == pool.sentinel {
        return Walk::Ends;
    }
    let sentinel = u32::from(pool.sentinel);
    let found = walk(pool, head.free_next, |n| {
        if n.size >= size || n.free_next as i16 as i32 as u32 == sentinel {
            Step::Stop
        } else {
            Step::Next(n.free_next)
        }
    });
    match found {
        Ok((at, n)) if n.size == size => links_in(
            pool,
            at,
            &[n.addr_prev, n.addr_next, n.free_prev, n.free_next],
        ),
        Ok((at, n)) if n.size > size => links_in(pool, at, &[n.addr_prev]),
        Ok(_) => Walk::Ends,
        Err(w) => w,
    }
}

/// `sub_142626930(owner, size)`'s walk: from the sentinel's `free_prev`
/// back to the head, the last block of `size` or more. On the block found
/// the title links the owner in after it (the block's `addr_next`,
/// 0x1426269A3) and, on an exact fit, takes the block out of both lists
/// (its `addr_prev`, 0x1426269B9, and its free links in `sub_1426268F0`).
fn last_fit(pool: &Pool, size: u32) -> Walk {
    let Some(sentinel) = pool.node(pool.sentinel) else {
        return Walk::Off {
            index: pool.sentinel,
            after: None,
        };
    };
    if sentinel.free_prev == pool.head {
        return Walk::Ends;
    }
    let head = u32::from(pool.head);
    let found = walk(pool, sentinel.free_prev, |n| {
        if n.size >= size || n.free_prev as i16 as i32 as u32 == head {
            Step::Stop
        } else {
            Step::Next(n.free_prev)
        }
    });
    match found {
        Ok((at, n)) if n.size == size => links_in(
            pool,
            at,
            &[n.addr_next, n.addr_prev, n.free_prev, n.free_next],
        ),
        Ok((at, n)) if n.size > size => links_in(pool, at, &[n.addr_next]),
        Ok(_) => Walk::Ends,
        Err(w) => w,
    }
}

/// The free-block node `sub_140AD5100` takes for the block it frees when
/// neither neighbour is free: the first of size 0 from the first
/// free-block node on (0x140AD51B0; the search does not skip the head or
/// the sentinel), else where the search ends.
fn spare(pool: &Pool) -> u16 {
    let first = usize::from(pool.first_free);
    (first..pool.count())
        .find(|&i| pool.node(i as u16).is_some_and(|n| n.size == 0))
        .unwrap_or(pool.count().max(first)) as u16
}

/// `sub_140AD5100(owner)`'s walk: none if the node is not linked or an
/// address neighbour is a free block (it merges instead; with both free,
/// the second merge, `sub_140AD52F0` at 0x140AD532D, takes the next
/// block's `addr_next` and `free_next`); else an unused free-block node
/// for the block ([`spare`]), then a walk from its `addr_prev` back past
/// owner nodes to the free block or the head the new block is linked in
/// after. The walk in the title reads the lists after the new block took
/// the owner's place; it goes the same way except that it stops at the
/// new block where this one would go on through the owner, so this one
/// ending means the title's does.
fn free_walk(pool: &Pool, owner: u16) -> Walk {
    let Some(node) = pool.owner(owner) else {
        return Walk::Off {
            index: owner,
            after: None,
        };
    };
    if node.unlinked() {
        return Walk::Ends;
    }
    for neighbour in [node.addr_prev, node.addr_next] {
        if pool.node(neighbour).is_none() {
            return Walk::Off {
                index: neighbour,
                after: Some(owner),
            };
        }
    }
    match (pool.is_free(node.addr_prev), pool.is_free(node.addr_next)) {
        (true, true) => {
            let next = pool.node(node.addr_next).expect("looked at above");
            return links_in(pool, node.addr_next, &[next.addr_next, next.free_next]);
        }
        (true, false) | (false, true) => return Walk::Ends,
        (false, false) => {}
    }
    let at = spare(pool);
    if pool.node(at).is_none() || at == pool.head || at == pool.sentinel {
        return Walk::NoSpare { at };
    }
    // The node the walk ends on, and the one before it.
    let mut end = (node.addr_prev, owner);
    if node.addr_prev < pool.first_free {
        let first_free = pool.first_free;
        let found = walk(pool, node.addr_prev, |n| {
            if n.addr_prev >= first_free {
                Step::Stop
            } else {
                Step::Next(n.addr_prev)
            }
        });
        match found {
            Ok((at, n)) => end = (n.addr_prev, at),
            Err(w) => return w,
        }
    }
    // It ends on a free block or the head, whose free_next is a node.
    let (at, after) = end;
    match pool.node(at) {
        Some(n) if at != pool.sentinel && pool.node(n.free_next).is_some() => Walk::Ends,
        _ => Walk::Off {
            index: at,
            after: Some(after),
        },
    }
}

/// Nodes two or more others name as their next in a list: `(node, by)`,
/// at most [`NAMED`]. In a sound pool there are none.
fn named_twice(pool: &Pool, next: impl Fn(&Node) -> u16) -> Vec<(u16, Vec<u16>)> {
    let mut by: Vec<Vec<u16>> = vec![Vec::new(); pool.count()];
    for i in 0..pool.count() {
        let n = pool.node(i as u16).unwrap();
        let to = next(&n);
        if !n.unlinked() && usize::from(to) < pool.count() {
            by[usize::from(to)].push(i as u16);
        }
    }
    by.into_iter()
        .enumerate()
        .filter(|(_, by)| by.len() > 1)
        .map(|(i, by)| (i as u16, by))
        .take(NAMED)
        .collect()
}

/// The log line's account of a walk that does not end.
fn describe(pool: &Pool, found: &Walk) -> String {
    match found {
        Walk::Ends => "it ends".to_owned(),
        Walk::Loops { path, from } => {
            let cycle = &path[*from..];
            let named: Vec<String> = cycle
                .iter()
                .take(NAMED)
                .map(|&i| pool.node(i).unwrap().text(i))
                .collect();
            format!(
                "it comes back to node {} after {} steps: a loop of {} nodes{} [{}]",
                cycle[0],
                path.len(),
                cycle.len(),
                if cycle.len() > NAMED {
                    format!(", the first {NAMED}")
                } else {
                    String::new()
                },
                named.join("; ")
            )
        }
        Walk::Off { index, after } => match after {
            Some(a) => format!(
                "it would read node {} (of {}) after node {}",
                link(*index),
                pool.count(),
                pool.node(*a).map_or_else(|| a.to_string(), |n| n.text(*a))
            ),
            None => format!(
                "it would start at node {} (of {})",
                link(*index),
                pool.count()
            ),
        },
        Walk::NoSpare { at } => format!(
            "no unused free-block node for the freed block: the title's search for one stops on node {} (of {}), {}",
            link(*at),
            pool.count(),
            if *at == pool.head {
                "the head, where the title stops on an int3 (title+0xAD52AB)"
            } else if *at == pool.sentinel {
                "the sentinel"
            } else {
                "past the table"
            }
        ),
    }
}

/// The node table and the pool's globals, as text for `stalls.log`.
/// Unused nodes are counted, not listed.
fn dump_text(why: &str, header_rva: usize, header: &[u8], pool: &Pool) -> String {
    let mut text = format!(
        "veh pool dump (STRATA_VEH_FREELIST_GUARD): {why}\n  globals at title+{header_rva:#x}: {}\n  \
         nodes={} first_free={} head={} sentinel={}\n",
        header
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        pool.count(),
        pool.first_free,
        pool.head,
        pool.sentinel
    );
    for (what, list) in [
        ("addr_next", named_twice(pool, |n| n.addr_next)),
        ("free_next", named_twice(pool, |n| n.free_next)),
    ] {
        for (node, by) in list {
            let _ = writeln!(text, "  node {node} is the {what} of {by:?}");
        }
    }
    let _ = writeln!(
        text,
        "  node addr_next addr_prev free_next free_prev offset size tail"
    );
    let mut unused = 0;
    for i in 0..pool.count() {
        let n = pool.node(i as u16).unwrap();
        if n.unlinked() && n.offset == 0 && n.tail == 0 {
            unused += 1;
            continue;
        }
        let _ = writeln!(
            text,
            "  {i} {} {} {} {} {} {} {:#x}",
            link(n.addr_next),
            link(n.addr_prev),
            link(n.free_next),
            link(n.free_prev),
            n.offset,
            n.size,
            n.tail
        );
    }
    let _ = writeln!(
        text,
        "  ({unused} unused nodes not listed: size 0, every link none, offset 0)"
    );
    text
}

/// Whether a switch is on: `1`, `on`, `true` or `yes` is on; `0`, `off`,
/// `false`, `no` or an empty value is off; unset or anything else is
/// `default`.
pub(crate) fn on(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("" | "0" | "off" | "false" | "no") => false,
        _ => default,
    }
}

/// The two switches' values (`STRATA_VEH_FREELIST_GUARD`,
/// `STRATA_VEH_REALLOC_FREE`) as `(guard, realloc_free)`: the guard is on by
/// default, and the free-first rule follows the guard unless it is set.
fn switches(guard: Option<&str>, realloc_free: Option<&str>) -> (bool, bool) {
    let guard = on(guard, true);
    (guard, on(realloc_free, guard))
}

/// Whether to say a count's line: the first, then at powers of two.
fn say(count: u64) -> bool {
    count.is_power_of_two()
}

/// "Still linked" lines said in full a run; after them, their count at
/// powers of two.
const LINKED_FULL: u64 = 20;
/// Title frames a "still linked" line names, at most.
const CHAIN: usize = 8;

/// What to say for the `count`th "still linked" alloc of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Line {
    /// The line with the probe's detail.
    Full,
    /// Only the count.
    Count,
    /// Nothing.
    Quiet,
}

fn linked_line(count: u64) -> Line {
    if (1..=LINKED_FULL).contains(&count) {
        Line::Full
    } else if say(count) {
        Line::Count
    } else {
        Line::Quiet
    }
}

/// The record that owns node `owner`, of `records` (record `i` owns nodes
/// `i` and `i + records`): its index and whether the node is its second
/// buffer's.
fn record_of(owner: u16, records: u32) -> Option<(u32, bool)> {
    let owner = u32::from(owner);
    if owner < records {
        Some((owner, false))
    } else if owner < records.saturating_mul(2) {
        Some((owner - records, true))
    } else {
        None
    }
}

/// Bytes of one record.
const RECORD: usize = 48;

/// The fields of a record (`qword_14908EFF0`, 48 bytes each) the "still
/// linked" line gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Record {
    /// +0, +2: its two owner nodes.
    nodes: [u16; 2],
    /// +12, +14: its two buffers' sizes (`sub_140BC0530` zeroes the first
    /// before its alloc, `sub_140BC0670` the second).
    sizes: [u16; 2],
    /// +24: the reference count (u8).
    refs: u8,
    /// +36: entity handles in its list.
    handles: u32,
}

impl Record {
    fn read(b: &[u8; RECORD]) -> Self {
        let u16_at = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        Self {
            nodes: [u16_at(0), u16_at(2)],
            sizes: [u16_at(12), u16_at(14)],
            refs: b[24],
            handles: u32::from_le_bytes(b[36..40].try_into().unwrap()),
        }
    }

    fn text(&self, index: u32, second: bool) -> String {
        format!(
            "record {index} ({} buffer): nodes {}/{} sizes {}/{} refs {} handles {}",
            if second { "second" } else { "first" },
            self.nodes[0],
            self.nodes[1],
            self.sizes[0],
            self.sizes[1],
            self.refs,
            self.handles
        )
    }
}

/// The calling thread, and the title's frames above us.
#[cfg(windows)]
mod host {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn RtlCaptureStackBackTrace(
            skip: u32,
            count: u32,
            frames: *mut *mut c_void,
            hash: *mut u32,
        ) -> u16;
    }

    pub(super) fn thread() -> u32 {
        // SAFETY: no arguments.
        unsafe { GetCurrentThreadId() }
    }

    /// The return addresses on this thread's stack that lie in the title
    /// (`base`, `size` bytes), nearest first, as offsets in it.
    pub(super) fn title_chain(base: usize, size: usize) -> Vec<usize> {
        let mut frames = [std::ptr::null_mut(); 32];
        // SAFETY: room for the frames asked for.
        let n = unsafe {
            RtlCaptureStackBackTrace(
                0,
                frames.len() as u32,
                frames.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        frames[..usize::from(n)]
            .iter()
            .map(|&f| f as usize)
            .filter(|&f| f >= base && f - base < size)
            .map(|f| f - base)
            .take(super::CHAIN)
            .collect()
    }
}

#[cfg(not(windows))]
mod host {
    pub(super) fn thread() -> u32 {
        0
    }

    pub(super) fn title_chain(_base: usize, _size: usize) -> Vec<usize> {
        Vec::new()
    }
}

fn chain_text(chain: &[usize]) -> String {
    if chain.is_empty() {
        return "none".to_owned();
    }
    chain
        .iter()
        .map(|f| format!("title+{f:#x}"))
        .collect::<Vec<_>>()
        .join(" < ")
}

/// Where the pool's globals are in the image, and the switches.
struct Places {
    base: usize,
    image_size: usize,
    layout: VehFreeList,
    realloc_free: bool,
}

static PLACES: OnceLock<Places> = OnceLock::new();
/// The three functions as they were.
static FIRST_FIT: AtomicUsize = AtomicUsize::new(0);
static LAST_FIT: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
/// Walks refused, allocs for a linked owner, and the dumps written.
static REFUSED: AtomicU64 = AtomicU64::new(0);
static LINKED: AtomicU64 = AtomicU64::new(0);
static DUMPED_LOOP: AtomicBool = AtomicBool::new(false);
static DUMPED_LINKED: AtomicBool = AtomicBool::new(false);

/// Runs `f` with the pool as the title's globals give it now; `None` before
/// the title made it.
///
/// # Safety
/// Called under the pool's lock (title+0x76B8E70), by a caller of one of
/// the three functions.
unsafe fn with_pool<T>(p: &Places, f: impl FnOnce(&Pool, &[u8]) -> T) -> Option<T> {
    // SAFETY: the title's globals in its mapped image; the lock is held, so
    // nothing writes them meanwhile.
    unsafe {
        let v = &p.layout;
        let count = ((p.base + v.count) as *const u32).read() as usize;
        let table = ((p.base + v.table) as *const usize).read();
        // The title sign-extends links before indexing. Even an in-range
        // link with bit 15 set would access memory outside this table.
        if table == 0
            || count == 0
            || count > i16::MAX as usize + 1
            || table.checked_add(count * NODE).is_none()
        {
            return None;
        }
        let pool = Pool {
            nodes: std::slice::from_raw_parts(table as *const u8, count * NODE),
            first_free: ((p.base + v.first_free) as *const u16).read(),
            head: ((p.base + v.head) as *const u16).read(),
            sentinel: ((p.base + v.sentinel) as *const u16).read(),
        };
        let header = std::slice::from_raw_parts((p.base + v.header) as *const u8, v.header_len);
        Some(f(&pool, header))
    }
}

/// The record that owns node `owner`, as the title's globals give it now;
/// `None` before the title made the records, or for a node no record owns.
///
/// # Safety
/// As [`with_pool`].
unsafe fn record(p: &Places, owner: u16) -> Option<(u32, bool, Record)> {
    // SAFETY: the title's globals in its mapped image; the record is in the
    // table the title made for `records` of them.
    unsafe {
        let records = ((p.base + p.layout.record_count) as *const u32).read();
        let (index, second) = record_of(owner, records)?;
        let table = ((p.base + p.layout.records) as *const usize).read();
        if table == 0 {
            return None;
        }
        let mut bytes = [0; RECORD];
        image::read(table.checked_add(RECORD * index as usize)?, &mut bytes)
            .then(|| (index, second, Record::read(&bytes)))
    }
}

/// Appends `text` to `stalls.log` in `STRATA_DATA_DIR` (the runner copies it
/// into the run).
fn to_stalls_log(text: &str) {
    use std::io::Write;
    let Some(dir) = std::env::var_os("STRATA_DATA_DIR") else {
        crate::log::warn!("veh pool: no STRATA_DATA_DIR, so no dump");
        return;
    };
    let path = std::path::Path::new(&dir).join("stalls.log");
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(mut file) => {
            let _ = file.write_all(text.as_bytes());
            crate::log::warn!(
                "veh pool: the node table and the pool's globals are in {}",
                path.display()
            );
        }
        Err(e) => crate::log::warn!("veh pool: no dump: {}: {e}", path.display()),
    }
}

/// A walk that would not end: said, dumped once, counted.
fn refused(what: &str, pool: &Pool, header: &[u8], p: &Places, found: &Walk) {
    let count = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    let account = describe(pool, found);
    if say(count) {
        crate::log::warn!(
            "veh pool: {what}: {account}; not run, the title gets its own \"no room\" (or the block stays taken) \
             (STRATA_VEH_FREELIST_GUARD; {count} walks refused this run)"
        );
    }
    if !DUMPED_LOOP.swap(true, Ordering::Relaxed) {
        to_stalls_log(&dump_text(
            &format!("{what}: {account}"),
            p.layout.header,
            header,
            pool,
        ));
    }
}

/// The guarded free: `Ok` when the title's free ran (or had nothing to do),
/// `Err` when its walk would not have ended and it did not run.
///
/// # Safety
/// As [`with_pool`].
unsafe fn free_checked(p: &Places, owner: u64) -> Result<u64, ()> {
    // SAFETY: by contract.
    let refuse = unsafe {
        with_pool(p, |pool, header| {
            let found = free_walk(pool, owner as u16);
            let refuse = found != Walk::Ends;
            if refuse {
                refused(
                    &format!("the free of owner node {} (sub_140AD5100)", owner as u16),
                    pool,
                    header,
                    p,
                    &found,
                );
            }
            refuse
        })
    };
    if refuse != Some(false) {
        return Err(());
    }
    // SAFETY: the function as it was, with its own argument.
    let original: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(FREE.load(Ordering::Acquire)) };
    Ok(original(owner))
}

/// In place of `sub_140AD5100(owner)`.
extern "system" fn freed(owner: u64) -> u64 {
    let p = PLACES.get().expect("placed after the places");
    // SAFETY: the title's callers hold the lock.
    crate::vehlock::held(|| unsafe { free_checked(p, owner) }.unwrap_or(0))
}

/// An alloc (first or last fit): the owner's state looked at, then the
/// walk; the title's function runs if it would end.
fn alloc(
    original: &AtomicUsize,
    which: &str,
    owner: u64,
    size: u64,
    walk_of: fn(&Pool, u32) -> Walk,
) -> u64 {
    let p = PLACES.get().expect("placed after the places");
    let index = owner as u16;
    // SAFETY: the title's callers hold the lock.
    let Some(node) = (unsafe {
        with_pool(p, |pool, header| {
            let Some(node) = pool.owner(index) else {
                refused(
                    "invalid allocation owner",
                    pool,
                    header,
                    p,
                    &Walk::Off { index, after: None },
                );
                return None;
            };
            Some(node)
        })
    })
    .flatten() else {
        return 0;
    };
    if !node.unlinked() {
        let count = LINKED.fetch_add(1, Ordering::Relaxed) + 1;
        let line = linked_line(count);
        let probe = if line == Line::Full {
            // SAFETY: as above.
            let owner_record = unsafe { record(p, index) }.map_or_else(
                || "no record".to_owned(),
                |(i, second, r)| r.text(i, second),
            );
            format!(
                "; thread {}, {owner_record}, title chain {}",
                host::thread(),
                chain_text(&host::title_chain(p.base, p.image_size))
            )
        } else {
            String::new()
        };
        let what = format!(
            "an alloc ({which}) of {size} for owner node {} that is still linked, never freed ({count} this run{probe})",
            node.text(index)
        );
        let then = if p.realloc_free {
            "it is freed first (STRATA_VEH_REALLOC_FREE)"
        } else {
            "linking it again breaks the pool's lists (STRATA_VEH_REALLOC_FREE=1 frees it first)"
        };
        match line {
            Line::Full if count == LINKED_FULL => crate::log::warn!(
                "veh pool: {what}: {then} (STRATA_VEH_FREELIST_GUARD; the next ones are counted, not said)"
            ),
            Line::Full => crate::log::warn!("veh pool: {what}: {then} (STRATA_VEH_FREELIST_GUARD)"),
            Line::Count => crate::log::warn!(
                "veh pool: {count} allocs for a still-linked owner node this run, the first {LINKED_FULL} said in \
                 full: {then} (STRATA_VEH_FREELIST_GUARD)"
            ),
            Line::Quiet => {}
        }
        if !DUMPED_LINKED.swap(true, Ordering::Relaxed) {
            // SAFETY: as above.
            unsafe {
                with_pool(p, |pool, header| {
                    to_stalls_log(&dump_text(&what, p.layout.header, header, pool))
                })
            };
        }
        if p.realloc_free {
            // SAFETY: as above.
            if unsafe { free_checked(p, owner) }.is_err() {
                return 0;
            }
        }
    }
    // SAFETY: as above.
    let refuse = unsafe {
        with_pool(p, |pool, header| {
            let found = walk_of(pool, size as u32);
            let refuse = found != Walk::Ends;
            if refuse {
                refused(
                    &format!(
                        "the alloc ({which}) of {} for owner node {index}",
                        size as u32
                    ),
                    pool,
                    header,
                    p,
                    &found,
                );
            }
            refuse
        })
    };
    if refuse != Some(false) {
        return 0;
    }
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(original.load(Ordering::Acquire)) };
    original(owner, size)
}

/// In place of `sub_142626830(owner, size) -> found`.
extern "system" fn first_fit_alloc(owner: u64, size: u64) -> u64 {
    crate::vehlock::held(|| {
        alloc(
            &FIRST_FIT,
            "first fit, sub_142626830",
            owner,
            size,
            first_fit,
        )
    })
}

/// In place of `sub_142626930(owner, size) -> found`.
extern "system" fn last_fit_alloc(owner: u64, size: u64) -> u64 {
    crate::vehlock::held(|| alloc(&LAST_FIT, "last fit, sub_142626930", owner, size, last_fit))
}

fn verified(base: usize, image_size: usize, v: &VehFreeList) -> bool {
    let entries = [v.free, v.first_fit, v.last_fit];
    // The header includes all globals except the records pointer.
    let fits = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= image_size);
    if base.checked_add(image_size).is_none()
        || !fits(v.header, v.header_len)
        || !fits(v.records, size_of::<usize>())
        || entries.iter().any(|f| !fits(f.rva, f.entry.len()))
    {
        crate::log::warn!("veh pool: title image does not contain the required sites");
        return false;
    }
    image::verify_entries(base, &entries)
}

/// Detours the pool's two allocs and its free in the image at `base`, if a
/// switch is on and it is a build we have them for. Call before the title
/// runs.
#[allow(dead_code)]
pub fn install(blake3_hex: &str, base: usize, image_size: usize) {
    let (guard, realloc_free) = switches(
        std::env::var("STRATA_VEH_FREELIST_GUARD").ok().as_deref(),
        std::env::var("STRATA_VEH_REALLOC_FREE").ok().as_deref(),
    );
    if !guard && !realloc_free {
        crate::log::info!(
            "veh pool: STRATA_VEH_FREELIST_GUARD=0: the vehicle buffer pool's walks are not guarded"
        );
        return;
    }
    if realloc_free && !guard {
        crate::log::info!(
            "veh pool: STRATA_VEH_REALLOC_FREE frees through the guarded free: STRATA_VEH_FREELIST_GUARD is on too"
        );
    }
    if !blake3_hex.eq_ignore_ascii_case(image::BUILD) {
        crate::log::warn!("veh pool: unsupported title build");
        return;
    }
    let v = TABLE;
    if !verified(base, image_size, &v) {
        return;
    }
    if PLACES
        .set(Places {
            base,
            image_size,
            layout: v,
            realloc_free,
        })
        .is_err()
    {
        crate::log::warn!("veh pool: hooks already initialized");
        return;
    }
    // The allocs depend on the guarded free. Never fall back to an
    // unverified title function when installing its trampoline fails.
    for (f, hook, original, name) in [
        (
            &v.free,
            freed as *const () as usize,
            &FREE,
            "free sub_140AD5100",
        ),
        (
            &v.first_fit,
            first_fit_alloc as *const () as usize,
            &FIRST_FIT,
            "first fit sub_142626830",
        ),
        (
            &v.last_fit,
            last_fit_alloc as *const () as usize,
            &LAST_FIT,
            "last fit sub_142626930",
        ),
    ] {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`; the entry is
        // compared by the call; the hook has the function's signature; no title code runs yet.
        if let Err(e) =
            unsafe { crate::detour::detour(base + f.rva, f.entry, f.rip_relative, hook, original) }
        {
            crate::log::warn!(
                "veh pool: {name} at title+{:#x} not placed: {e}, skipping remaining hooks",
                f.rva
            );
            return;
        }
    }
    crate::log::info!(
        "veh pool: walks of the vehicle buffer pool's lists are capped at its node count; a walk that would not end \
         is not run and the title gets \"no room\" (STRATA_VEH_FREELIST_GUARD, on by default; all 3 functions \
         detoured; \
         allocs for a still-linked owner node {})",
        if realloc_free {
            "free it first (STRATA_VEH_REALLOC_FREE)"
        } else {
            "are said, not changed"
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_vehicle_entries_must_match_and_fit_the_image() {
        let mut v = TABLE;
        let mut bytes = Vec::new();
        for f in [&mut v.free, &mut v.first_fit, &mut v.last_fit] {
            f.rva = bytes.len();
            bytes.extend_from_slice(f.entry);
        }
        v.header = bytes.len();
        v.records = v.header;
        bytes.resize(v.header + v.header_len, 0);
        let base = bytes.as_ptr() as usize;
        assert!(verified(base, bytes.len(), &v));
        assert!(!verified(base, bytes.len() - 1, &v));
        assert!(!verified(usize::MAX, bytes.len(), &v));
        for i in 0..v.header {
            bytes[i] ^= 1;
            assert!(!verified(base, bytes.len(), &v));
            bytes[i] ^= 1;
        }
    }

    #[test]
    fn missing_or_unindexable_node_tables_never_reach_the_title_free() {
        // Copy the title's header layout, placing it at offset zero.
        let mut layout = TABLE;
        layout.count -= layout.header;
        layout.table -= layout.header;
        layout.first_free -= layout.header;
        layout.head -= layout.header;
        layout.sentinel -= layout.header;
        layout.header = 0;
        let mut header = [0u64; 6];
        let p = Places {
            base: header.as_mut_ptr() as usize,
            image_size: std::mem::size_of_val(&header),
            layout,
            realloc_free: true,
        };
        let nodes = Model::new(1, 100).bytes();
        let address = nodes.as_ptr() as u64;
        for (count, table) in [(7u64, 0), (0, address), (0x8001, address), (7, u64::MAX)] {
            header[0] = count << 32;
            header[1] = table;
            // SAFETY: exclusively owned header, invalid tables must be
            // rejected before reading any nodes or calling a trampoline.
            assert_eq!(unsafe { with_pool(&p, |pool, _| pool.count()) }, None);
        }
        header[0] = 7 << 32;
        header[1] = address;
        header[2] = 2 << 48;
        header[3] = 5 | (6 << 16);
        // SAFETY: header and all seven nodes live through the walk.
        assert_eq!(
            unsafe { with_pool(&p, |pool, _| first_fit(pool, 100)) },
            Some(Walk::Ends)
        );
        std::hint::black_box(&header);
    }

    #[test]
    fn reserved_nodes_are_never_owners() {
        let m = Model::new(4, 1000);
        for index in [m.first_free, m.head, m.sentinel, NONE] {
            assert_eq!(
                m.check(|p| free_walk(p, index)),
                Walk::Off { index, after: None }
            );
        }
    }

    /// The pool's lists as the title keeps them, in memory: a model of
    /// `sub_145BA9270` (init), `sub_142626830` (alloc), `sub_140AD5100`
    /// with `sub_140AD52F0` (free, merge), from their disassembly.
    struct Model {
        nodes: Vec<Node>,
        first_free: u16,
        head: u16,
        sentinel: u16,
        /// What a write past the table lands on (the title's would land
        /// on whatever lies there).
        outside: Node,
    }

    const UNUSED: Node = Node {
        addr_next: NONE,
        addr_prev: NONE,
        free_next: NONE,
        free_prev: NONE,
        offset: 0,
        size: 0,
        tail: 0,
    };

    impl Model {
        fn new(records: u16, arena: u32) -> Self {
            let count = 4 * records + 3;
            let mut m = Self {
                nodes: vec![UNUSED; usize::from(count)],
                first_free: 2 * records,
                head: count - 2,
                sentinel: count - 1,
                outside: UNUSED,
            };
            let (h, s, b) = (m.head, m.sentinel, m.first_free);
            m.n(h).free_next = b;
            m.n(h).addr_next = b;
            m.n(s).free_prev = b;
            m.n(s).addr_prev = b;
            *m.n(b) = Node {
                addr_next: s,
                addr_prev: h,
                free_next: s,
                free_prev: h,
                offset: 0,
                size: arena,
                tail: 0,
            };
            m
        }

        fn n(&mut self, at: u16) -> &mut Node {
            match self.nodes.get_mut(usize::from(at)) {
                Some(n) => n,
                None => &mut self.outside,
            }
        }

        fn bytes(&self) -> Vec<u8> {
            let mut b = Vec::with_capacity(self.nodes.len() * NODE);
            for n in &self.nodes {
                for v in [n.addr_next, n.addr_prev, n.free_next, n.free_prev] {
                    b.extend(v.to_le_bytes());
                }
                b.extend(n.offset.to_le_bytes());
                b.extend(n.size.to_le_bytes());
                b.extend(n.tail.to_le_bytes());
            }
            b
        }

        fn check<T>(&self, f: impl FnOnce(&Pool) -> T) -> T {
            let bytes = self.bytes();
            f(&Pool {
                nodes: &bytes,
                first_free: self.first_free,
                head: self.head,
                sentinel: self.sentinel,
            })
        }

        fn unlink_free(&mut self, v: u16) {
            let (p, nx) = (self.n(v).free_prev, self.n(v).free_next);
            self.n(p).free_next = nx;
            self.n(nx).free_prev = p;
            let n = self.n(v);
            (n.addr_next, n.addr_prev, n.free_next, n.free_prev) = (NONE, NONE, NONE, NONE);
        }

        /// `sub_142626830`; `None` where the title would not come back.
        fn alloc(&mut self, a: u16, size: u32) -> Option<bool> {
            if self.check(|p| first_fit(p, size)) != Walk::Ends {
                return None;
            }
            let mut v = self.n(self.head).free_next;
            if v == self.sentinel {
                return Some(false);
            }
            while self.n(v).size < size {
                v = self.n(v).free_next;
                if v == self.sentinel {
                    return Some(false);
                }
            }
            let exact = self.n(v).size == size;
            self.n(a).size = size;
            self.n(v).size -= size;
            self.n(a).offset = self.n(v).offset;
            self.n(v).offset += size;
            let vp = self.n(v).addr_prev;
            self.n(a).addr_prev = vp;
            self.n(vp).addr_next = a;
            if exact {
                let vn = self.n(v).addr_next;
                self.n(a).addr_next = vn;
                self.n(vn).addr_prev = a;
                self.unlink_free(v);
            } else {
                self.n(a).addr_next = v;
                self.n(v).addr_prev = a;
            }
            Some(true)
        }

        fn is_free(&self, x: u16) -> bool {
            x >= self.first_free && x != self.head && x != self.sentinel
        }

        fn merge(&mut self, a1: u16, a2: u16) {
            let gone = if a1 < self.first_free {
                self.n(a2).size += self.n(a1).size;
                self.n(a2).offset = self.n(a1).offset;
                self.n(a1).size = 0;
                let p = self.n(a1).addr_prev;
                self.n(a2).addr_prev = p;
                self.n(p).addr_next = a2;
                a1
            } else {
                self.n(a1).size += self.n(a2).size;
                self.n(a2).size = 0;
                let nx = self.n(a2).addr_next;
                self.n(a1).addr_next = nx;
                self.n(nx).addr_prev = a1;
                if a2 >= self.first_free {
                    let f = self.n(a2).free_next;
                    self.n(a1).free_next = f;
                    self.n(f).free_prev = a1;
                }
                a2
            };
            let n = self.n(gone);
            (n.addr_next, n.addr_prev, n.free_next, n.free_prev) = (NONE, NONE, NONE, NONE);
        }

        /// `sub_140AD5100`; `None` where the title would not come back or
        /// would write past the table.
        fn free(&mut self, a: u16) -> Option<()> {
            if self.check(|p| free_walk(p, a)) != Walk::Ends {
                return None;
            }
            let n = *self.n(a);
            if n.unlinked() {
                return Some(());
            }
            let (prev, next) = (n.addr_prev, n.addr_next);
            if self.is_free(prev) {
                self.merge(prev, a);
                if self.is_free(next) {
                    self.merge(prev, next);
                }
                return Some(());
            }
            if self.is_free(next) {
                self.merge(a, next);
                return Some(());
            }
            let r =
                (self.first_free..self.sentinel).find(|&r| self.nodes[usize::from(r)].size == 0)?;
            if r == self.head {
                return None;
            }
            self.n(r).size = n.size;
            self.n(r).offset = n.offset;
            self.n(a).size = 0;
            self.n(r).addr_next = next;
            self.n(r).addr_prev = prev;
            self.n(a).addr_next = NONE;
            self.n(a).addr_prev = NONE;
            self.n(prev).addr_next = r;
            self.n(next).addr_prev = r;
            let mut i = prev;
            while i < self.first_free {
                i = self.n(i).addr_prev;
            }
            let f = self.n(i).free_next;
            self.n(r).free_prev = i;
            self.n(r).free_next = f;
            self.n(i).free_next = r;
            self.n(f).free_prev = r;
            Some(())
        }

        /// Every free block reachable from the head, the sentinel at the end.
        fn sound(&self) -> bool {
            self.check(|p| {
                let mut at = p.node(p.head).unwrap().free_next;
                for _ in 0..p.count() {
                    if at == p.sentinel {
                        return true;
                    }
                    match p.node(at) {
                        Some(n) => at = n.free_next,
                        None => return false,
                    }
                }
                false
            })
        }
    }

    /// A small deterministic generator (xorshift).
    struct Rand(u64);
    impl Rand {
        fn next(&mut self, below: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % below
        }
    }

    /// How a model run ended.
    #[derive(Debug)]
    enum End {
        /// Sound after every step.
        Sound,
        /// The lists broke (a free-list loop, a link past the table) and no
        /// walk was refused yet.
        Broken,
        /// The guard refused a walk: alloc (true) or free (false), and how.
        Refused(bool, Walk),
    }

    /// 400 random allocs and frees over 16 owner nodes; with `double`,
    /// sometimes an alloc for a node still linked (the race), and with
    /// `free_first`, the alloc frees such a node first. With `on_broken`
    /// it goes on after the lists broke, until a walk is refused.
    fn run(seed: u64, double: bool, free_first: bool, on_broken: bool) -> End {
        let mut m = Model::new(8, 2000);
        let mut r = Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut broken = false;
        for _ in 0..400 {
            let o = r.next(16) as u16;
            let size = 1 + r.next(199) as u32;
            let linked = !m.nodes[usize::from(o)].unlinked();
            let mut free = linked;
            if linked && double && r.next(50) == 0 {
                if free_first && m.free(o).is_none() {
                    return End::Refused(false, m.check(|p| free_walk(p, o)));
                }
                free = false;
            }
            let came_back = if free {
                m.free(o)
            } else {
                m.alloc(o, size).map(|_| ())
            };
            if came_back.is_none() {
                return End::Refused(
                    !free,
                    m.check(|p| {
                        if free {
                            free_walk(p, o)
                        } else {
                            first_fit(p, size)
                        }
                    }),
                );
            }
            if !m.sound() {
                broken = true;
                if !on_broken {
                    return End::Broken;
                }
            }
        }
        if broken { End::Broken } else { End::Sound }
    }

    #[test]
    fn the_model_stays_sound_without_a_double_alloc() {
        for seed in 0..200 {
            let end = run(seed, false, false, false);
            assert!(matches!(end, End::Sound), "seed {seed}: {end:?}");
        }
    }

    #[test]
    fn a_double_alloc_breaks_the_lists_and_freeing_first_does_not() {
        let broken = (0..200)
            .filter(|&seed| !matches!(run(seed, true, false, false), End::Sound))
            .count();
        assert!(broken > 100, "{broken} of 200 runs broke");
        for seed in 0..200 {
            let end = run(seed, true, true, false);
            assert!(matches!(end, End::Sound), "seed {seed}: {end:?}");
        }
    }

    /// Two threads grow owner node `o` with `sub_140BC0380`'s three
    /// steps each: the unlocked size check, the free (if too small), the
    /// alloc (if too small). Unlocked, the six steps interleave at random;
    /// `locked` models the stronger case of serializing an entire grow. Between
    /// rounds a random owner is freed, so the pool keeps changing. `true`
    /// while the lists stay sound and no node is linked twice.
    fn grows(seed: u64, locked: bool) -> bool {
        let mut m = Model::new(8, 4000);
        let mut r = Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        for _ in 0..300 {
            let o = r.next(16) as u16;
            let wants = [1 + r.next(199) as u32, 1 + r.next(199) as u32];
            let (mut step, mut grow) = ([0usize; 2], [false; 2]);
            while step != [3, 3] {
                let t = match (locked, step) {
                    (true, [s, _]) if s < 3 => 0,
                    (true, _) => 1,
                    (false, [3, _]) => 1,
                    (false, [_, 3]) => 0,
                    (false, _) => r.next(2) as usize,
                };
                let ok = match step[t] {
                    0 => {
                        grow[t] = m.nodes[usize::from(o)].size < wants[t];
                        true
                    }
                    1 if grow[t] => m.free(o).is_some(),
                    2 if grow[t] => m.alloc(o, wants[t]).is_some(),
                    _ => true,
                };
                step[t] += 1;
                if !ok || !m.sound() || !m.check(|p| named_twice(p, |n| n.addr_next)).is_empty() {
                    return false;
                }
            }
            if r.next(3) == 0 && m.free(r.next(16) as u16).is_none() {
                return false;
            }
        }
        true
    }

    #[test]
    fn grows_under_the_lock_keep_the_lists_sound() {
        let broken = (0..200).filter(|&seed| !grows(seed, false)).count();
        assert!(broken > 50, "{broken} of 200 unlocked runs broke");
        for seed in 0..200 {
            assert!(grows(seed, true), "seed {seed}: a locked run broke");
        }
    }

    #[test]
    fn the_guard_refuses_the_loops_a_double_alloc_makes() {
        let ends: Vec<End> = (0..200).map(|seed| run(seed, true, false, true)).collect();
        let alloc_loops = ends
            .iter()
            .filter(|e| matches!(e, End::Refused(true, Walk::Loops { .. })))
            .count();
        let free_refused = ends
            .iter()
            .filter(|e| matches!(e, End::Refused(false, _)))
            .count();
        assert!(alloc_loops > 0, "no alloc walk loop in 200 runs: {ends:?}");
        assert!(free_refused > 0, "no free walk refused in 200 runs");
        // The loop named is one: its first node is where it came back to.
        for end in &ends {
            if let End::Refused(_, Walk::Loops { path, from }) = end {
                let last = *path.last().unwrap();
                assert!(path[*from..].contains(&last));
            }
        }
        // The forward and backward walks of a sound pool end, found or not.
        let mut sound = Model::new(4, 1000);
        sound.alloc(0, 100).unwrap();
        sound.alloc(1, 100).unwrap();
        assert_eq!(sound.check(|p| first_fit(p, 10)), Walk::Ends);
        assert_eq!(sound.check(|p| first_fit(p, 5000)), Walk::Ends);
        assert_eq!(sound.check(|p| last_fit(p, 5000)), Walk::Ends);
    }

    /// A table of free blocks linked 2 -> 3 -> 4 -> 2 (forward) and the
    /// same backward, head 5, sentinel 6, the head's links into the loop.
    fn looped() -> Model {
        let mut m = Model::new(1, 0);
        m.nodes = vec![UNUSED; 7];
        (m.first_free, m.head, m.sentinel) = (2, 5, 6);
        for (i, next, prev) in [(2u16, 3u16, 4u16), (3, 4, 2), (4, 2, 3)] {
            *m.n(i) = Node {
                addr_next: next,
                addr_prev: prev,
                free_next: next,
                free_prev: prev,
                offset: 0,
                size: 10,
                tail: 0,
            };
        }
        m.n(5).free_next = 2;
        m.n(6).free_prev = 4;
        m
    }

    #[test]
    fn both_fits_refuse_a_loop_and_name_its_nodes() {
        let m = looped();
        assert_eq!(
            m.check(|p| first_fit(p, 11)),
            Walk::Loops {
                path: vec![2, 3, 4],
                from: 0
            }
        );
        assert_eq!(
            m.check(|p| last_fit(p, 11)),
            Walk::Loops {
                path: vec![4, 3, 2],
                from: 0
            }
        );
        // Room in the loop: the title's walk stops at the first block.
        assert_eq!(m.check(|p| first_fit(p, 10)), Walk::Ends);
        let text = m.check(|p| describe(p, &first_fit(p, 11)));
        assert!(text.contains("a loop of 3 nodes"), "{text}");
        assert!(
            text.contains("2: offset=0 size=10 addr=4<>3 free=4<>3"),
            "{text}"
        );
    }

    #[test]
    fn a_link_past_the_table_is_refused() {
        let mut m = looped();
        m.n(3).free_next = 40;
        assert_eq!(
            m.check(|p| first_fit(p, 11)),
            Walk::Off {
                index: 40,
                after: Some(3)
            }
        );
        m.n(5).free_next = NONE;
        assert_eq!(
            m.check(|p| first_fit(p, 11)),
            Walk::Off {
                index: NONE,
                after: None
            }
        );
    }

    #[test]
    fn the_free_walk_ends_at_a_free_block_or_the_head() {
        // Owners 0..7 (four records), arena 1000: 0, 1, 2 allocated in
        // address order, the rest free.
        let mut m = Model::new(4, 1000);
        for o in 0..3 {
            m.alloc(o, 100).unwrap();
        }
        // Owner 1: neighbours 0 and 2 are owners, so it walks to the head.
        assert_eq!(m.check(|p| free_walk(p, 1)), Walk::Ends);
        // Owner 2: next is the free block, so it merges and does not walk.
        assert_eq!(m.check(|p| free_walk(p, 2)), Walk::Ends);
        // Not linked: nothing to do.
        assert_eq!(m.check(|p| free_walk(p, 5)), Walk::Ends);
        m.free(1).unwrap();
        assert!(m.sound());
    }

    #[test]
    fn the_free_walk_refuses_a_loop_of_owners_and_an_end_on_the_sentinel() {
        let mut m = Model::new(4, 1000);
        for o in 0..3 {
            m.alloc(o, 100).unwrap();
        }
        // 1's walk goes 0 -> ...; make 0's addr_prev 1 (a loop of owners).
        m.n(0).addr_prev = 1;
        assert_eq!(
            m.check(|p| free_walk(p, 1)),
            Walk::Loops {
                path: vec![0, 1],
                from: 0
            }
        );
        m.n(0).addr_prev = m.sentinel;
        let sentinel = m.sentinel;
        assert_eq!(
            m.check(|p| free_walk(p, 1)),
            Walk::Off {
                index: sentinel,
                after: Some(0)
            }
        );
        m.n(0).addr_prev = 70;
        assert_eq!(
            m.check(|p| free_walk(p, 1)),
            Walk::Off {
                index: 70,
                after: Some(0)
            }
        );
        // A neighbour past the table.
        m.n(1).addr_next = 90;
        assert_eq!(
            m.check(|p| free_walk(p, 1)),
            Walk::Off {
                index: 90,
                after: Some(1)
            }
        );
    }

    #[test]
    fn a_found_block_with_a_link_past_the_table_is_refused() {
        // Owners 0..7, free-block nodes 8..16, head 17, sentinel 18: one
        // free block, node 8, of 1000.
        let fresh = || Model::new(4, 1000);
        let m = fresh();
        for size in [10, 1000] {
            assert_eq!(m.check(|p| first_fit(p, size)), Walk::Ends);
            assert_eq!(m.check(|p| last_fit(p, size)), Walk::Ends);
        }
        // First fit links the owner in before the block: its addr_prev,
        // always.
        let mut m = fresh();
        m.n(8).addr_prev = NONE;
        assert_eq!(
            m.check(|p| first_fit(p, 10)),
            Walk::Off {
                index: NONE,
                after: Some(8)
            }
        );
        assert_eq!(
            m.check(|p| first_fit(p, 1000)),
            Walk::Off {
                index: NONE,
                after: Some(8)
            }
        );
        // Last fit takes it only on an exact fit.
        assert_eq!(m.check(|p| last_fit(p, 10)), Walk::Ends);
        assert_eq!(
            m.check(|p| last_fit(p, 1000)),
            Walk::Off {
                index: NONE,
                after: Some(8)
            }
        );
        // Last fit links the owner in after the block: its addr_next,
        // always; first fit only on an exact fit.
        let mut m = fresh();
        m.n(8).addr_next = 40;
        assert_eq!(
            m.check(|p| last_fit(p, 10)),
            Walk::Off {
                index: 40,
                after: Some(8)
            }
        );
        assert_eq!(m.check(|p| first_fit(p, 10)), Walk::Ends);
        assert_eq!(
            m.check(|p| first_fit(p, 1000)),
            Walk::Off {
                index: 40,
                after: Some(8)
            }
        );
        // The free links: only an exact fit takes the block out.
        for free_link in [true, false] {
            let mut m = fresh();
            if free_link {
                m.n(8).free_prev = 0x8000;
            } else {
                m.n(8).free_next = 0x8000;
            }
            assert_eq!(m.check(|p| first_fit(p, 10)), Walk::Ends);
            assert_eq!(m.check(|p| last_fit(p, 10)), Walk::Ends);
            assert_eq!(
                m.check(|p| first_fit(p, 1000)),
                Walk::Off {
                    index: 0x8000,
                    after: Some(8)
                }
            );
            assert_eq!(
                m.check(|p| last_fit(p, 1000)),
                Walk::Off {
                    index: 0x8000,
                    after: Some(8)
                }
            );
        }
        // The log line names the block.
        let mut m = fresh();
        m.n(8).addr_prev = NONE;
        let text = m.check(|p| describe(p, &first_fit(p, 10)));
        assert!(
            text.contains("it would read node - (of 19) after node 8: offset=0 size=1000"),
            "{text}"
        );
    }

    #[test]
    fn a_free_between_two_free_blocks_checks_the_next_ones_links() {
        // Owners 0, 1, 2 in address order, then 1 freed: head, 0, 9 (free),
        // 2, 8 (free), sentinel. Owner 2 has a free block on both sides.
        let mut m = Model::new(4, 1000);
        for o in 0..3 {
            m.alloc(o, 100).unwrap();
        }
        m.free(1).unwrap();
        assert!(m.sound());
        assert_eq!((m.nodes[2].addr_prev, m.nodes[2].addr_next), (9, 8));
        assert_eq!(m.check(|p| free_walk(p, 2)), Walk::Ends);
        let sound = m.nodes.clone();
        m.n(8).free_next = NONE;
        assert_eq!(
            m.check(|p| free_walk(p, 2)),
            Walk::Off {
                index: NONE,
                after: Some(8)
            }
        );
        // Owner 0 merges with one block only: the next block's links are
        // not used.
        assert_eq!(m.check(|p| free_walk(p, 0)), Walk::Ends);
        m.nodes.clone_from(&sound);
        m.n(8).addr_next = 50;
        assert_eq!(
            m.check(|p| free_walk(p, 2)),
            Walk::Off {
                index: 50,
                after: Some(8)
            }
        );
        m.nodes.clone_from(&sound);
        m.free(2).unwrap();
        assert!(m.sound());
    }

    #[test]
    fn a_free_with_no_unused_free_block_node_is_refused() {
        // Owners 0, 1, 2 in address order: owner 1 needs an unused
        // free-block node (9 now).
        let mut m = Model::new(4, 1000);
        for o in 0..3 {
            m.alloc(o, 100).unwrap();
        }
        assert_eq!(m.check(spare), 9);
        assert_eq!(m.check(|p| free_walk(p, 1)), Walk::Ends);
        // Every free-block node in use: the search stops on the head.
        for i in 9..17 {
            m.n(i).size = 1;
        }
        let (head, count) = (m.head, m.nodes.len() as u16);
        assert_eq!(m.check(|p| free_walk(p, 1)), Walk::NoSpare { at: head });
        let text = m.check(|p| describe(p, &free_walk(p, 1)));
        assert!(
            text.contains("stops on node 17 (of 19), the head, where the title stops on an int3"),
            "{text}"
        );
        // Owners next to a free block merge and need none.
        assert_eq!(m.check(|p| free_walk(p, 2)), Walk::Ends);
        // Head and sentinel of a size too: past the table.
        m.n(head).size = 1;
        let sentinel = m.sentinel;
        m.n(sentinel).size = 1;
        assert_eq!(m.check(|p| free_walk(p, 1)), Walk::NoSpare { at: count });
        m.n(sentinel).size = 0;
        assert_eq!(m.check(|p| free_walk(p, 1)), Walk::NoSpare { at: sentinel });
    }

    #[test]
    fn the_still_linked_line_is_full_twenty_times_then_counted() {
        let full = (1..=1000).filter(|&c| linked_line(c) == Line::Full).count();
        assert_eq!(full, 20);
        assert_eq!(linked_line(0), Line::Quiet);
        assert_eq!(linked_line(1), Line::Full);
        assert_eq!(linked_line(20), Line::Full);
        assert_eq!(linked_line(21), Line::Quiet);
        assert_eq!(linked_line(31), Line::Quiet);
        assert_eq!(linked_line(32), Line::Count);
        assert_eq!(linked_line(64), Line::Count);
        assert_eq!(linked_line(100), Line::Quiet);
    }

    #[test]
    fn the_record_of_a_node() {
        assert_eq!(record_of(0, 1400), Some((0, false)));
        assert_eq!(record_of(0x459, 1400), Some((0x459, false)));
        assert_eq!(record_of(1400, 1400), Some((0, true)));
        assert_eq!(record_of(2799, 1400), Some((1399, true)));
        assert_eq!(record_of(2800, 1400), None);
        assert_eq!(record_of(5, 0), None);
        let mut bytes = [0u8; RECORD];
        bytes[0..2].copy_from_slice(&0x459u16.to_le_bytes());
        bytes[2..4].copy_from_slice(&(0x459u16 + 1400).to_le_bytes());
        bytes[12..14].copy_from_slice(&0x81u16.to_le_bytes());
        bytes[14..16].copy_from_slice(&7u16.to_le_bytes());
        bytes[24] = 2;
        bytes[36..40].copy_from_slice(&3u32.to_le_bytes());
        let r = Record::read(&bytes);
        assert_eq!(
            r,
            Record {
                nodes: [0x459, 0x459 + 1400],
                sizes: [0x81, 7],
                refs: 2,
                handles: 3
            }
        );
        assert_eq!(
            r.text(0x459, false),
            "record 1113 (first buffer): nodes 1113/2513 sizes 129/7 refs 2 handles 3"
        );
        assert_eq!(
            chain_text(&[0xBC_0576, 0xBC_03B5]),
            "title+0xbc0576 < title+0xbc03b5"
        );
        assert_eq!(chain_text(&[]), "none");
    }

    #[test]
    fn the_dump_lists_used_nodes_and_double_names() {
        let mut m = Model::new(4, 1000);
        m.alloc(0, 100).unwrap();
        m.alloc(1, 100).unwrap();
        m.alloc(0, 50).unwrap();
        let text = m.check(|p| dump_text("test", 0x908_F018, &[0xAB, 0x01], p));
        assert!(text.starts_with("veh pool dump (STRATA_VEH_FREELIST_GUARD): test\n  globals at title+0x908f018: ab01\n"), "{text}");
        assert!(
            text.contains("nodes=19 first_free=8 head=17 sentinel=18"),
            "{text}"
        );
        assert!(text.contains("is the addr_next of"), "{text}");
        assert!(text.contains("unused nodes not listed"), "{text}");
        assert!(text.contains("\n  0 "), "{text}");
        // A sound pool names no node twice.
        let mut sound = Model::new(4, 1000);
        sound.alloc(0, 100).unwrap();
        assert!(sound.check(|p| named_twice(p, |n| n.addr_next)).is_empty());
        assert!(sound.check(|p| named_twice(p, |n| n.free_next)).is_empty());
    }

    #[test]
    fn switches_and_counts() {
        assert!(on(Some("1"), false));
        assert!(on(Some(" 1 "), false));
        assert!(on(Some("yes"), false));
        assert!(!on(None, false));
        assert!(on(None, true));
        assert!(!on(Some("0"), true));
        assert!(!on(Some("0 "), true));
        assert!(on(Some("2"), true));
        // Both on by default; 0 on the guard turns both off; the free-first
        // rule can be turned off alone, or on alone (it implies the guard).
        assert_eq!(switches(None, None), (true, true));
        assert_eq!(switches(Some("0"), None), (false, false));
        assert_eq!(switches(None, Some("0")), (true, false));
        assert_eq!(switches(Some("0"), Some("1")), (false, true));
        assert_eq!(switches(Some("1"), Some("1")), (true, true));
        assert!(say(1) && say(2) && say(4) && say(1024));
        assert!(!say(3) && !say(5) && !say(0));
    }
}
