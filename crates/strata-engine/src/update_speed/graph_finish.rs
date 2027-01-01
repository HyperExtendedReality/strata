//! The worker calls +0x4eaa040 with a job embedded at node +0x68. The wrapper
//! and the calls at +0x256fe07 and +0x25703bf enter +0x63cd0, which can run
//! several graph nodes in succession. Only the finish of a node changes.
//!
//! After the callback and the locked subtraction at +0x63ea0, +0x63eb3 puts the
//! count in EAX. R14B records whether the job took holds on its dependents.
//! The engine undoes the holds only if R14B == 1 and the count is nonzero.
//! Both sides of that branch reload the priority. Move the load ahead of
//! the branch so it can jump directly to the store at +0x63ee7. The test,
//! locked loop and entry for a skipped node stay at their original addresses.

use super::title_code::{self, Site};

const AT: usize = 0x63_EBB;
const ORIGINAL: [u8; 55] = [
    0x85, 0xc0, 0x0f, 0x94, 0xc1, // test eax,eax / sete cl
    0x41, 0x80, 0xf6, 1, 0x41, 0x08, 0xce, // xor r14b,1 / or r14b,cl
    0x0f, 0x85, 0x98, 0, 0, 0, // jne +0x63f65
    0x44, 0x8b, 0x74, 0x24, 0x28, // mov r14d,[rsp+28h]
    0x66, 0xf0, 0xff, 0x4f, 8, 0xff, 0xc8, 0x75, 0xf7, 0xeb, 0x0a, // locked loop
    0xc7, 0x83, 0xf0, 0, 0, 0, 3, 0, 0, 0, // skipped node
    0x4c, 0x89, 0xf9, 0x48, 0x89, 0xda, 0xe8, 0x8e, 0x9a, 0x54, 0x05, // helper(r15,rbx)
];
const FINISH: Site = Site {
    at: AT,
    bytes: &ORIGINAL,
};
// The other way of retrieving the priority jumps straight to the same helper.
const RELOAD: Site = Site {
    at: 0x63_F65,
    bytes: &[0x44, 0x8b, 0x74, 0x24, 0x28, 0xe9, 0x78, 0xff, 0xff, 0xff],
};
// mov [rcx+0xa88],rdx / ret
const HELPER: Site = Site {
    at: 0x55A_D980,
    bytes: &[0x48, 0x89, 0x91, 0x88, 0x0a, 0, 0, 0xc3],
};
// xor ecx,ecx / lea rdx,[rsp+38h] replace both argument registers and the flags.
const AFTER: Site = Site {
    at: 0x63_EF2,
    bytes: &[0x31, 0xc9, 0x48, 0x8d, 0x54, 0x24, 0x38],
};
const SITES: [&Site; 4] = [&FINISH, &RELOAD, &HELPER, &AFTER];

fn replacement() -> [u8; ORIGINAL.len()] {
    let mut code = ORIGINAL;
    // The OR has already consumed R14B. MOV leaves its flags for the same JNE.
    code[12..23].copy_from_slice(&[
        0x44, 0x8b, 0x74, 0x24, 0x28, // mov r14d,[rsp+28h] (preserves flags)
        0x75, 0x19, // jne +0x63ee7
        0x0f, 0x1f, 0x40, 0, // nop
    ]);
    code[44..].copy_from_slice(&[
        0x49, 0x89, 0x9f, 0x88, 0x0a, 0, 0, // mov [r15+0xa88],rbx
        0x0f, 0x1f, 0x40, 0, // nop
    ]);
    code
}

/// # Safety
/// The verified image is mapped at `base` and no title threads are running.
unsafe fn place(base: usize) -> Result<(), String> {
    // SAFETY: all four ranges are in this image. Check the two bypassed blocks
    // and the live registers at the join before making a single in-place change.
    unsafe {
        title_code::compare(base, &SITES)?;
        super::change(base, AT, &ORIGINAL, &replacement(), "graph node completion")
    }
}

/// # Safety
/// As for [`place`].
pub(super) unsafe fn install(base: usize) {
    title_code::guard(
        "STRATA_FAST_GRAPH_FINISH",
        "graph node completion",
        "original dispatch",
        || {
            // SAFETY: called during installation, before the title runs.
            unsafe { place(base) }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use title_code::image::Image;

    #[test]
    fn any_mismatch_leaves_every_site_alone() {
        Image::new(&SITES).refuses_other_code(&SITES, place);
    }

    #[test]
    #[ignore = "needs STRATA_TITLE_OPT_TEST_IMAGE"]
    fn retail_image() {
        let image = crate::update_speed::program_tests::lay_out();
        // SAFETY: this is a private, verified image. No title code runs.
        unsafe { title_code::compare(image.base, &SITES) }.unwrap();
        let switch = std::env::var("STRATA_FAST_GRAPH_FINISH").unwrap_or_default();
        let enabled = !matches!(
            switch.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        );
        // SAFETY: same idle image.
        unsafe { install(image.base) };
        let want = if enabled { replacement() } else { ORIGINAL };
        assert!(super::super::image::matches(image.base, AT, &want));
    }

    // Test the actual instructions and both branch destinations. The fixture uses
    // one allocation for the node, counter and scratch, with disjoint output fields.
    type Frame = [u64; 0xa90 / 8];
    type Finish = unsafe extern "system" fn(&mut Frame, u32, u32, u32);

    fn fixture() -> (Image, Finish) {
        let image = Image::new(&SITES);
        let before = [
            0x53, 0x57, 0x41, 0x56, 0x41, 0x57, // save rbx, rdi, r14, r15
            0x48, 0x83, 0xec, 0x38, // shadow space, priority and alignment
            0x48, 0x8d, 0x59, 0x40, // rbx = node at frame+40h
            0x48, 0x8d, 0xb9, 0x80, 1, 0, 0, // rdi = dependent at frame+180h
            0x49, 0x89, 0xcf, // r15 = frame
            0x41, 0x89, 0xd6, 0x44, 0x89, 0xc0, // r14d = edx, eax = r8d
            0x44, 0x89, 0x4c, 0x24, 0x28, // [rsp+28h] = r9d
            0x85, 0xc0, 0x78, 0x22, // negative test count enters the skipped path at +0x63edd
        ];
        let entry = AT - before.len();
        image.write(entry, &before);
        image.write(
            AFTER.at + AFTER.bytes.len(),
            &[
                0x41, 0x89, 0x07, 0x45, 0x89, 0x77, 4, // save eax and r14d
                0x48, 0x83, 0xc4, 0x38, 0x41, 0x5f, 0x41, 0x5e, 0x5f, 0x5b, 0xc3,
            ],
        );
        // SAFETY: the prologue and epilogue implement the Windows x64 ABI for Finish.
        let finish = unsafe { std::mem::transmute::<usize, Finish>(image.base + entry) };
        (image, finish)
    }

    #[test]
    fn every_flag_and_count_and_the_skipped_node() {
        let (_original, old) = fixture();
        let (image, new) = fixture();
        // SAFETY: the fixture has all sites and is idle.
        unsafe { place(image.base) }.unwrap();
        let mut frame = [0; 0xa90 / 8];
        for flag in 0..=255 {
            for count in (0..=255).chain([u32::MAX]) {
                let mut run = |finish: Finish| {
                    frame.fill(0);
                    frame[0x188 / 8] = 0x1234_5678_9abc_0001;
                    // SAFETY: both images are still live, and all fields fit in frame.
                    unsafe { finish(&mut frame, flag, count, 0xabcd_0123) };
                    assert_eq!(frame[0xa88 / 8], frame.as_ptr() as u64 + 0x40);
                    frame
                };
                assert_eq!(run(old), run(new), "flag={flag}, count={count}");
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark of the completion instructions alone"]
    fn benchmark() {
        let (_original, old) = fixture();
        let (image, new) = fixture();
        // SAFETY: all sites belong to the idle test image.
        unsafe { place(image.base) }.unwrap();
        const N: usize = 200_000;
        for (flag, count) in [(0, 0), (1, 0), (1, 1), (0, u32::MAX)] {
            let time = |finish: Finish| {
                let mut frame = [0; 0xa90 / 8];
                let start = std::time::Instant::now();
                for _ in 0..N {
                    // SAFETY: both fixtures remain mapped and each call has a full frame.
                    unsafe { finish(&mut frame, flag, count, 5) };
                }
                start.elapsed().as_nanos() as f64 / N as f64
            };
            let mut deltas = [0.; 51];
            for (i, delta) in deltas.iter_mut().enumerate() {
                let (a, b) = if i % 2 == 0 { (old, new) } else { (new, old) };
                let [first, second, third, fourth] = [a, b, b, a].map(time);
                let diff = (second + third - first - fourth) / 2.;
                *delta = if i % 2 == 0 { diff } else { -diff };
            }
            deltas.sort_by(f64::total_cmp);
            println!(
                "flag={flag} count={count} median change {:+.3} ns",
                deltas[25]
            );
        }
    }
}
