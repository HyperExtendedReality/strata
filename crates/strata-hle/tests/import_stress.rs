//! An import makes the driver read the first byte of every page and write it
//! back, which undoes title writes racing it (runs G258, G262, G264: pointers
//! at page starts of streamed memory with their low byte zero). Imported
//! before the title has the memory, and never again, nothing is lost.
//! `cargo test --release -p strata-hle --test import_stress -- --ignored --nocapture`
#![cfg(windows)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use strata_gpu::{runner::ComputeRunner, uma::UmaManager};
use strata_hle::phys_section as ps;

const CHUNK: u64 = 16 << 20;
const CHUNKS: u64 = 4;
const SLOT: u64 = 0x1_0000;

fn peb() -> u64 {
    let p: u64;
    // SAFETY: reads the TEB's PEB pointer.
    unsafe { std::arch::asm!("mov {}, gs:[0x60]", out(reg) p) };
    p
}

#[test]
#[ignore = "20 s, needs a GPU"]
fn pages_imported_before_use_keep_their_bytes() {
    assert_eq!(run(false), 0);
}

/// Shows the loss: the count is what a renewed import costs.
#[test]
#[ignore = "20 s, needs a GPU"]
fn pages_written_while_imports_are_renewed_lose_bytes() {
    println!("lost: {}", run(true));
}

fn run(renew: bool) -> u64 {
    let runner = ComputeRunner::new().unwrap();
    let base = ps::reserve(0, (CHUNKS + 1) * CHUNK);
    assert_ne!(base, 0);
    let base = base.next_multiple_of(CHUNK);
    println!("base {base:#x} peb {:#x}", peb());
    let mut uma = UmaManager::new();
    uma.open_span(&runner, base, CHUNKS * CHUNK);
    for i in 0..CHUNKS {
        let at = base + i * CHUNK;
        assert!(ps::commit(at, if renew { CHUNK / 2 } else { CHUNK }));
        assert!(ps::fill(at, CHUNK));
        // SAFETY: every slot is backed.
        unsafe { uma.xmem_import_committed_identity(&runner, at as *mut u8, CHUNK) }.unwrap();
    }
    let stop = AtomicBool::new(false);
    let (bad, rounds, renewed) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let report = |what: &str, at: u64, got: u64, want: u64| {
        if bad.fetch_add(1, Relaxed) < 40 {
            println!("BAD {what} {at:#x}: {got:#x}, expected {want:#x}");
        }
    };
    std::thread::scope(|s| {
        for t in 0..6u64 {
            let (stop, rounds, report) = (&stop, &rounds, &report);
            s.spawn(move || {
                let mut n = t + 1;
                while !stop.load(Relaxed) {
                    n = n.wrapping_mul(6364136223846793005).wrapping_add(t * 2 + 1);
                    // Each thread has its own slots of every chunk.
                    let slot = (n >> 33) % (CHUNK / SLOT / 6) * 6 + t;
                    let at = base + (n >> 50) % CHUNKS * CHUNK + slot * SLOT;
                    let len = SLOT;
                    if renew {
                        ps::decommit(at, len);
                        if !ps::commit(at, len) {
                            continue;
                        }
                    } else {
                        // SAFETY: committed, and this thread's alone.
                        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len as usize) };
                    }
                    // SAFETY: committed, and this thread's alone.
                    let words =
                        unsafe { std::slice::from_raw_parts_mut(at as *mut u64, len as usize / 8) };
                    for (i, w) in words.iter().enumerate() {
                        if *w != 0 {
                            report("fresh page", at + i as u64 * 8, *w, 0);
                        }
                    }
                    for (i, w) in words.iter_mut().enumerate() {
                        *w = n ^ i as u64;
                    }
                    // Then the page starts over and over, where a write
                    // racing an import is undone.
                    for k in 0..400u64 {
                        for page in 0..len as usize / 4096 {
                            // SAFETY: as above; memory another party may write.
                            unsafe { std::ptr::write_volatile(&mut words[page * 512], n ^ k) };
                        }
                        for page in 0..len as usize / 4096 {
                            // SAFETY: as above.
                            let got = unsafe { std::ptr::read_volatile(&words[page * 512]) };
                            if got != n ^ k {
                                report("page start", at + page as u64 * 4096, got, n ^ k);
                            }
                        }
                    }
                    rounds.fetch_add(1, Relaxed);
                }
            });
        }
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while std::time::Instant::now() < end {
            if !renew {
                std::thread::sleep(std::time::Duration::from_millis(5));
                continue;
            }
            let _ = ps::take_changed();
            for i in 0..CHUNKS {
                let at = base + i * CHUNK;
                ps::fill(at, CHUNK);
                // SAFETY: slots may change under it, as in the game.
                if unsafe { uma.reimport_identity(&runner, at) } {
                    renewed.fetch_add(1, Relaxed);
                } else {
                    // SAFETY: as above.
                    let _ = unsafe {
                        uma.xmem_import_committed_identity(&runner, at as *mut u8, CHUNK)
                    };
                }
            }
        }
        stop.store(true, Relaxed);
    });
    println!(
        "rounds {} imports renewed {} bad {}",
        rounds.load(Relaxed),
        renewed.load(Relaxed),
        bad.load(Relaxed)
    );
    bad.load(Relaxed)
}

/// How much of a page start an import puts back: a block of 64 bytes there
/// is written over and over while the import is made again and again.
#[test]
#[ignore = "10 s, needs a GPU"]
fn an_import_puts_back_so_many_bytes_of_a_page() {
    const WORDS: usize = 16;
    let runner = ComputeRunner::new().unwrap();
    let base = ps::reserve(0, 2 * CHUNK).next_multiple_of(CHUNK);
    let mut uma = UmaManager::new();
    uma.open_span(&runner, base, CHUNK);
    assert!(ps::commit(base, CHUNK));
    // SAFETY: committed above.
    unsafe { uma.xmem_import_committed_identity(&runner, base as *mut u8, CHUNK) }.unwrap();
    let stop = AtomicBool::new(false);
    let lost: [AtomicU64; 4 * WORDS] = std::array::from_fn(|_| AtomicU64::new(0));
    let events = AtomicU64::new(0);
    std::thread::scope(|s| {
        for t in 0..6usize {
            let (stop, lost, events) = (&stop, &lost, &events);
            s.spawn(move || {
                let pages = (CHUNK / 4096) as usize / 6;
                let mut k = 0u8;
                while !stop.load(Relaxed) {
                    k = k.wrapping_add(1);
                    for p in 0..pages {
                        let at = (base as usize + (p * 6 + t) * 4096) as *mut u8;
                        // Every byte differs from the round before.
                        for i in 0..4 * WORDS {
                            // SAFETY: committed, this thread's own page.
                            unsafe { at.add(i).write_volatile(k) };
                        }
                    }
                    for p in 0..pages {
                        let at = (base as usize + (p * 6 + t) * 4096) as *mut u8;
                        let mut any = false;
                        for (i, n) in lost.iter().enumerate() {
                            // SAFETY: as above.
                            if unsafe { at.add(i).read_volatile() } != k {
                                n.fetch_add(1, Relaxed);
                                any = true;
                            }
                        }
                        events.fetch_add(any as u64, Relaxed);
                    }
                }
            });
        }
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < end {
            // SAFETY: the pages stay committed.
            if !unsafe { uma.reimport_identity(&runner, base) } {
                // SAFETY: as above.
                let _ =
                    unsafe { uma.xmem_import_committed_identity(&runner, base as *mut u8, CHUNK) };
            }
        }
        stop.store(true, Relaxed);
    });
    let lost: Vec<u64> = lost.iter().map(|n| n.load(Relaxed)).collect();
    println!("events {} lost by byte {lost:?}", events.load(Relaxed));
    assert!(
        lost[1..].iter().all(|&n| n == 0),
        "more than the first byte"
    );
}
