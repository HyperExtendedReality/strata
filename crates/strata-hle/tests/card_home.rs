#![cfg(windows)]

//! Title memory living on the card, with the page faults that tell of the
//! title's writes: a process of its own for the exception handler.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use strata_gpu::runner::ComputeRunner;
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::settle_card;
use strata_hle::{phys_section, tex_watch, veh::VehGuard};

const PAGE: u64 = 64 << 10;
const LEN: u64 = 32 * PAGE;

fn put(at: u64, v: u32) {
    // SAFETY: a shown page of the test's reservation.
    unsafe { (at as *mut u32).write_volatile(v) }
}

#[test]
fn the_card_sees_what_the_title_writes_to_shown_pages() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    if !runner.spans() {
        eprintln!("no sparse buffers: skipped");
        return;
    }
    let _veh = VehGuard::install().expect("a handler");
    let pages: Vec<u64> = (0..LEN / PAGE).map(|i| 0x7e58_0000 + i).collect();
    assert!(phys_section::alloc(&pages));
    let base = phys_section::reserve(0, LEN + 4 * PAGE);
    assert_ne!(base, 0);
    let (first, twice) = (base, base + PAGE);
    for (i, &p) in pages.iter().enumerate() {
        assert!(phys_section::show(base + i as u64 * PAGE, p));
    }
    // Page 1 is shown a second time: two device addresses, one copy.
    let again = base + LEN;
    assert!(phys_section::show(again, pages[1]));
    let uma = Mutex::new(UmaManager::new());
    {
        let mut u = uma.lock().unwrap();
        u.open_span(&runner, base, LEN + 4 * PAGE);
        // SAFETY: shown above, until released below.
        unsafe { u.xmem_import_committed_identity(&runner, base as *mut u8, LEN) }
            .expect("imports");
        // SAFETY: as above.
        unsafe { u.xmem_import_committed_identity(&runner, again as *mut u8, PAGE) }
            .expect("imports");
    }
    let mut out = runner.alloc_bda_buffer(8).unwrap();
    let mut seen = |va: u64| {
        let (buffer, at, _) = uma.lock().unwrap().buffer_at(va).unwrap();
        runner
            .copy_buffer_regions(buffer, out.buffer, &[(at, 0, 4)])
            .unwrap();
        runner.flush_batch().unwrap();
        runner.wait_in_flight().unwrap();
        // SAFETY: the copy has finished.
        let read = unsafe { out.as_mut_slice::<u32>(1) };
        read[0]
    };
    put(first, 1);
    put(twice, 1);
    let read_for = |time: Duration| {
        let begun = Instant::now();
        while begun.elapsed() < time {
            let u = uma.lock().unwrap();
            u.card_reads(first, 64);
            u.card_reads(twice, 64);
            drop(u);
            settle_card(&uma, &runner);
            runner.flush_batch().unwrap();
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    read_for(Duration::from_secs(3));
    // Read-only while it lives on the card.
    assert!(tex_watch::armed_protection(first).is_some(), "not watched");

    // Each write faults, is made, and is on the card before the next work.
    let mut stale = 0;
    for v in 10..14 {
        put(first, v);
        assert!(tex_watch::armed_protection(first).is_none());
        // Before the tick the GPU still reads the card's copy.
        stale += u32::from(seen(first) != v);
        settle_card(&uma, &runner);
        assert_eq!(seen(first), v);
        assert!(
            tex_watch::armed_protection(first).is_some(),
            "watched again"
        );
    }
    assert_eq!(stale, 4, "the block never lived on the card");

    // So does each piece of a file that lands there: written with the page's
    // protection lifted, it told nobody and the card kept the old bytes (G280).
    for v in 20..22u32 {
        // SAFETY: a shown page of the test's reservation.
        unsafe { strata_hle::dstorage::land_bytes(first as *mut u8, &v.to_le_bytes()) };
        settle_card(&uma, &runner);
        assert_eq!(seen(first), v, "a landed piece is not on the card");
        assert!(tex_watch::armed_protection(first).is_some());
    }
    // Pieces landing while the block is watched and written again and again:
    // no page of it stays read-only with nobody to open it (G283).
    let ends = Instant::now() + Duration::from_millis(1500);
    std::thread::scope(|s| {
        for t in 1..4u64 {
            s.spawn(move || {
                let bytes = [7u8; 4096];
                while Instant::now() < ends {
                    let to = (first + t * 0x1000) as *mut u8;
                    // SAFETY: a shown page of the test's reservation.
                    unsafe { strata_hle::dstorage::land_bytes(to, &bytes) };
                }
            });
        }
        s.spawn(|| {
            while Instant::now() < ends {
                let _ = tex_watch::arm(first, PAGE);
            }
        });
        let mut v = 0;
        while Instant::now() < ends {
            v += 1;
            put(first + 0x8000, v);
        }
    });
    tex_watch::open(first, PAGE, false);
    for page in 0..16 {
        assert_eq!(
            tex_watch::stray_page(first + page * 0x1000),
            None,
            "page {page} stayed read-only"
        );
    }
    // The page shown twice: on the card at both addresses, whichever is
    // written, by the title or by the GPU.
    let get = |at: u64| unsafe { (at as *const u32).read_volatile() };
    settle_card(&uma, &runner);
    let was = seen(twice);
    put(twice, was + 1);
    assert_eq!((seen(twice), seen(again)), (was, was), "not on the card");
    settle_card(&uma, &runner);
    assert_eq!((seen(twice), seen(again)), (was + 1, was + 1));
    put(again, 60);
    settle_card(&uma, &runner);
    assert_eq!((seen(twice), seen(again)), (60, 60));
    for (i, at) in [twice, again, twice, again].into_iter().enumerate() {
        let v = 100 + i as u32;
        let u = uma.lock().unwrap();
        assert!(u.gpu_fill_buffer(&runner, at + 4, 4, v).unwrap());
        drop(u);
        runner.flush_batch().unwrap();
        runner.wait_in_flight().unwrap();
        assert_eq!((get(twice + 4), get(again + 4)), (v, v), "not sent back");
        assert_eq!((seen(twice + 4), seen(again + 4)), (v, v));
        settle_card(&uma, &runner);
    }
    // Its second address goes, with a write only the card has seen.
    {
        let mut u = uma.lock().unwrap();
        assert!(u.gpu_fill_buffer(&runner, again + 8, 4, 9).unwrap());
        assert!(u.free_allocation(&runner, again));
    }
    settle_card(&uma, &runner);
    assert_eq!((get(twice + 8), seen(twice + 8)), (9, 9));
    put(twice, 61);
    settle_card(&uma, &runner);
    assert_eq!(seen(twice), 61);

    // Written all the time, it goes back and is read where it is written.
    for v in 0..40 {
        put(first, v);
        settle_card(&uma, &runner);
        assert_eq!(seen(first), v);
    }
    put(first, 77);
    assert_eq!(seen(first), 77, "back in title memory");

    // What the title allocates of its own (`XMemVirtualAlloc`), whose writes
    // are otherwise only asked for, lives on the card too.
    strata_gpu::uma::WRITE_WATCH_COMMITTED.store(true, std::sync::atomic::Ordering::Relaxed);
    let own = {
        let mut u = uma.lock().unwrap();
        let a = u.xmem_alloc_identity(&runner, 0, 32 * PAGE).unwrap();
        (a.console_va, a.size)
    };
    tex_watch::allocated(own.0, own.1);
    put(own.0, 5);
    let begun = Instant::now();
    while begun.elapsed() < Duration::from_secs(3) {
        uma.lock().unwrap().card_reads(own.0, 64);
        settle_card(&uma, &runner);
        runner.flush_batch().unwrap();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(tex_watch::armed_protection(own.0).is_some(), "not watched");
    assert_eq!(seen(own.0), 5);
    put(own.0, 6);
    assert_eq!(seen(own.0), 5, "the allocation never lived on the card");
    settle_card(&uma, &runner);
    assert_eq!(seen(own.0), 6);
    assert!(uma.lock().unwrap().free_allocation(&runner, own.0));
    tex_watch::freed(own.0);
    assert!(tex_watch::armed_protection(own.0).is_none(), "still armed");
    settle_card(&uma, &runner);

    runner.free_bda_buffer(out);
    let mut u = uma.lock().unwrap();
    u.destroy_all(&runner);
    assert!(phys_section::release(base));
    for p in pages {
        phys_section::free(p);
    }
}
