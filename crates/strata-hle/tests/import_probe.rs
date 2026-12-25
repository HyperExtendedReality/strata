//! What a host import does to the pages: it writes to every one of them and
//! refuses read-only ones, so title writes cannot be held back meanwhile.
#![cfg(windows)]
use std::ffi::c_void;
use strata_gpu::{runner::ComputeRunner, uma::UmaManager};
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(a: *mut c_void, n: usize, t: u32, p: u32) -> *mut c_void;
    fn VirtualProtect(a: *mut c_void, n: usize, p: u32, o: *mut u32) -> i32;
    fn GetWriteWatch(
        f: u32,
        b: *mut c_void,
        n: usize,
        a: *mut *mut c_void,
        c: *mut usize,
        g: *mut u32,
    ) -> u32;
}
#[test]
#[ignore = "needs a GPU"]
fn which_imports_write_and_what_read_only_does() {
    let runner = ComputeRunner::new().unwrap();
    const N: usize = 4 << 20;
    for prot in [4u32, 2, 0x104, 8] {
        unsafe {
            let p = VirtualAlloc(std::ptr::null_mut(), N, 0x20_3000, 4) as *mut u8;
            if p.is_null() {
                println!("alloc failed");
                continue;
            }
            std::ptr::write_bytes(p, 7, N);
            let mut addrs = vec![std::ptr::null_mut(); N / 4096];
            let (mut c, mut g) = (addrs.len(), 0u32);
            GetWriteWatch(1, p.cast(), N, addrs.as_mut_ptr(), &mut c, &mut g);
            let mut old = 0;
            let ok = VirtualProtect(p.cast(), N, prot, &mut old);
            let mut uma = UmaManager::new();
            let r = uma
                .xmem_import_committed_identity(&runner, p, N as u64)
                .map(|a| a.host_bda);
            let mut c = addrs.len();
            GetWriteWatch(0, p.cast(), N, addrs.as_mut_ptr(), &mut c, &mut g);
            println!("PROT {prot:#x} (set {ok}): import {r:x?}; pages written {c}");
            VirtualProtect(p.cast(), N, 4, &mut old);
            if r.is_ok() {
                // SAFETY: committed memory of this test.
                std::ptr::write_bytes(p.add(N / 2), 9, 4096);
                let done = uma.gpu_copy_buffer(&runner, p as u64, p as u64 + N as u64 / 2, 4096);
                runner.wait_in_flight().unwrap();
                println!(
                    "   gpu copy {done:?}: reads back {}, lost {}",
                    *p.add(5),
                    runner.is_device_lost()
                );
            }
        }
    }
}
