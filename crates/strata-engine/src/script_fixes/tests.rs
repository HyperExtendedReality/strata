use std::ffi::c_void;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use super::rows::{BAD_ROWS, OTHER_CODE, apply, of, parse};
use super::*;

const SCRIPT: u32 = 0x1234_5678;

/// Code of a program, no two places alike within 256 bytes.
fn code(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 7 + i / 256) as u8).collect()
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn key(fix: Fix) -> String {
    fix.switch()["STRATA_".len()..].to_lowercase()
}

/// A row for `code`, whose function is `at - 32 .. at + 32`: `to` at `at`.
fn row(fix: Fix, script: u32, code: &[u8], at: usize, to: &str) -> String {
    let function = at - 32..at + 32;
    let from: String = code[at..at + to.len() / 2]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!(
        "[[row]]\nfix = \"{}\"\nscript = {script}\ncode_len = {}\nfunction = {}\nfunction_len = 64\nblake3 = \"{}\"\nedits = [{{ at = {at}, from = \"{from}\", to = \"{to}\" }}]\n",
        key(fix),
        code.len(),
        function.start,
        digest(&code[function.clone()]),
    )
}

/// The outcome of each row of `text` over `code`.
fn run(text: &str, code: &mut [u8]) -> Vec<Result<(), Refusal>> {
    let mut told = Vec::new();
    apply(
        &parse(text).expect("the rows parse").0,
        code,
        |_, outcome| told.push(outcome),
    );
    told
}

#[test]
fn the_shipped_rows_and_the_site_decode() {
    let (rows, _) = parse(ROWS).expect("the rows parse");
    let count = |fix| rows.iter().filter(|row| row.fix == fix).count();
    let shipped: Vec<_> = Fix::ALL
        .into_iter()
        .map(|fix| (fix, count(fix)))
        .filter(|(_, rows)| *rows != 0)
        .collect();
    let expected = [
        (Fix::StuntJumps, 1),
        (Fix::LostLines, 18),
        (Fix::MissionMixups, 18),
        (Fix::MinigameControls, 2),
        (Fix::FullPicks, 31),
        (Fix::StuckMoments, 2),
        (Fix::SleepScene, 1),
        (Fix::SoftTriggers, 1),
        (Fix::HideoutRemark, 1),
        (Fix::MiddleLift, 1),
        (Fix::ThirdMood, 1),
        (Fix::WaterLevel, 1),
        (Fix::MovedFurniture, 1),
        (Fix::TvCall, 1),
        (Fix::WantedLimit, 16),
        (Fix::HideoutTalks, 6),
        (Fix::SecondGroup, 1),
        (Fix::OwnDispute, 2),
        (Fix::ScriptTime, 73),
        (Fix::UnsureTiming, 18),
        (Fix::TiringPrompt, 1),
    ];
    assert_eq!(shipped, expected);
    assert_eq!(
        CALL.0 + 5 + i32::from_le_bytes(CALL.1[1..].try_into().unwrap()) as usize,
        CONSTRUCT
    );
}

#[test]
fn a_row_changes_its_bytes_only_also_across_a_page_border() {
    for at in [32, 4094, 0x4000 - 2, 0x1_0000 - 1, 0x1_1000 - 32] {
        let original = code(0x1_1000);
        let mut patched = original.clone();
        assert_eq!(
            run(
                &row(Fix::MenuIdle, SCRIPT, &original, at, "a1a2a3a4"),
                &mut patched
            ),
            [Ok(())]
        );
        let mut expected = original;
        expected[at..at + 4].copy_from_slice(&[0xA1, 0xA2, 0xA3, 0xA4]);
        assert!(patched == expected, "at {at:#x}");
    }
}

#[test]
fn another_version_of_the_script_is_refused_by_name_and_left_alone() {
    let original = code(0x2000);
    let text = row(Fix::MenuIdle, SCRIPT, &original, 0x1000, "a1a2");
    let mut in_function = original.clone();
    in_function[0x1000 + 31] ^= 1;
    let longer = code(0x2001);
    let shorter = code(0x10);
    for other in [in_function, longer, shorter, Vec::new()] {
        let mut kept = other.clone();
        assert_eq!(run(&text, &mut kept), [Err(OTHER_CODE)]);
        assert!(kept == other);
    }
    // Loaded again over its own result: never twice.
    let mut patched = original;
    run(&text, &mut patched);
    let once = patched.clone();
    assert_eq!(run(&text, &mut patched), [Err(OTHER_CODE)]);
    assert!(patched == once);
}

#[test]
fn two_fixes_of_one_function_do_not_depend_on_each_other() {
    let original = code(0x2000);
    let first = row(Fix::MenuIdle, SCRIPT, &original, 0x1000, "a1a2");
    let second = row(Fix::SlowFrames, SCRIPT, &original, 0x1002, "b1b2");
    let mut both = original.clone();
    assert_eq!(
        run(&format!("{first}{second}"), &mut both),
        [Ok(()), Ok(())]
    );
    assert_eq!(both[0x1000..0x1004], [0xA1, 0xA2, 0xB1, 0xB2]);
    let meet = row(Fix::SlowFrames, SCRIPT, &original, 0x1001, "b1b2");
    assert_eq!(parse(&format!("{first}{meet}")).err(), Some(BAD_ROWS));
    let elsewhere = row(Fix::SlowFrames, SCRIPT + 1, &original, 0x1001, "b1b2");
    assert!(parse(&format!("{first}{elsewhere}")).is_ok());
}

#[test]
fn a_fix_that_is_off_has_no_row() {
    let original = code(0x2000);
    let text = [
        row(Fix::MenuIdle, SCRIPT + 1, &original, 0x1000, "a1"),
        row(Fix::SlowFrames, SCRIPT, &original, 0x1000, "b1"),
    ]
    .concat();
    let mut rows = parse(&text).unwrap().0;
    rows.retain(|row| row.fix == Fix::MenuIdle);
    assert!(of(&rows, SCRIPT).is_empty() && of(&rows, SCRIPT + 2).is_empty());
    assert_eq!(of(&rows, SCRIPT + 1).len(), 1);
    assert_eq!(of(&parse(&text).unwrap().0, SCRIPT)[0].fix, Fix::SlowFrames);
}

#[test]
fn a_wrong_row_is_refused() {
    let original = code(0x2000);
    let good = row(Fix::MenuIdle, SCRIPT, &original, 0x1000, "a1a2");
    assert!(parse(&good).is_ok());
    for (what, with) in [
        ("fix = \"fix_menu_idle\"", "fix = \"fix_everything\""),
        ("to = \"a1a2\"", "to = \"a1\""),
        ("to = \"a1a2\"", "to = \"a1a\""),
        ("at = 4096", "at = 4127"),
        ("at = 4096", "at = 4063"),
        ("code_len = 8192", "code_len = 4100"),
        ("function_len = 64", "function_len = 9223372036854775807"),
        ("blake3 = \"", "blake3 = \"00"),
        ("code_len", "size"),
    ] {
        let bad = good.replacen(what, with, 1);
        assert_ne!(bad, good, "{what}");
        assert_eq!(parse(&bad).err(), Some(BAD_ROWS), "{with}");
    }
    let bytes = good.find("edits").unwrap();
    assert_eq!(
        parse(&format!("{}edits = []\n", &good[..bytes])).err(),
        Some(BAD_ROWS)
    );
}

/// A program object whose code is `code`.
fn program(name: u32, code: &mut [u8]) -> [u64; 0x28] {
    let mut object = [0u64; 0x28];
    object[NAME / 8] = u64::from(name);
    object[CODE / 8] = code.as_mut_ptr() as u64;
    object[CODE_LEN / 8] = 0xFFFF_FFFF_0000_0000 | code.len() as u64;
    object
}

#[test]
fn the_program_object_names_its_script_and_code() {
    let original = code(0x2000);
    let rows = parse(&row(Fix::MenuIdle, SCRIPT, &original, 0x1000, "a1a2"))
        .unwrap()
        .0;
    let mut other = original.clone();
    // SAFETY: a program object of this test, as the one below.
    unsafe { correct(program(SCRIPT + 1, &mut other).as_mut_ptr().cast(), &rows) };
    assert!(other == original);
    let mut patched = original;
    // SAFETY: as above.
    unsafe { correct(program(SCRIPT, &mut patched).as_mut_ptr().cast(), &rows) };
    assert_eq!(patched[0x1000..0x1002], [0xA1, 0xA2]);
    assert!(rows[0].told.load(Ordering::Relaxed));
}

#[test]
fn only_a_fix_that_is_on_and_has_a_row_hooks_the_store() {
    let text = row(Fix::MenuIdle, SCRIPT, &code(0x2000), 0x1000, "a1a2");
    // Address 0 is not read.
    // SAFETY: as said.
    assert_eq!(unsafe { install_rows(&text, 0, |_| false) }, Ok(0));
    let size = CALL.0 + 0x1000;
    // SAFETY: a fresh allocation, large enough for the site.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(base, 0);
    let on = |fix| fix == Fix::MenuIdle;
    // SAFETY: the allocation, which nothing runs; here and below.
    unsafe {
        assert_eq!(install_rows(&text, base, on), Err(BAD_BYTES));
        ((base + CALL.0) as *mut [u8; 5]).write(CALL.1);
        assert_eq!(install_rows(&text, base, on), Ok(1));
        let written = ((base + CALL.0) as *const [u8; 5]).read();
        assert!(written[0] == 0xE8 && written != CALL.1);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}
