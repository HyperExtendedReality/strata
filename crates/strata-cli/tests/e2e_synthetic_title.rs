//! End-to-end: a synthetic console-style title, generated in-test from bytes
//! (no binary blobs, no third-party code: legally shareable), is run through
//! the real `strata-cli` binary in a child process.
//!
//! The title is a hand-assembled PE32+ executable that
//!   * is linked at a base address the OS cannot give it (KUSER_SHARED_DATA),
//!     so the image is really relocated and one absolute pointer in `.data`
//!     must still point at itself;
//!   * imports one console API Strata implements (`xgameruntime.dll!
//!     XSystemGetDeviceType`), two kernel32 imports (`GetCurrentProcessId`,
//!     host passthrough; `ExitProcess`, hooked by Strata) and one import
//!     nobody serves (`strata_e2e_missing.dll!StrataE2eNotImplemented`);
//!   * has a TLS callback that records every notification reason;
//!   * checks all of the above itself and reports the failures as its exit
//!     code (`0x80 + failed-check mask`), or exits with the requested code.
//!
//! Tests skip (print `SKIPPED ...`) when preconditions are missing: not
//! Windows x86-64 (compiled out), or the host refuses to map the unsigned test
//! image (Smart App Control).
//! See `docs/TESTING_E2E.md`.
#![cfg(all(windows, target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use strata_hle::testpe::{DATA, RDATA, TEXT, TestPe, at, rel};

/// Preferred base: KUSER_SHARED_DATA is always mapped there, so the OS loader
/// must relocate the image.
const IMAGE_BASE: u64 = 0x7FFE_0000;
const IMAGE_BASE_FIELD: usize = 0x40 + 24 + 24;

// .rdata layout
const IDT: u32 = RDATA; // 3 descriptors + terminator
const INT_XGR: u32 = RDATA + 0x50;
const INT_K32: u32 = RDATA + 0x60;
const INT_MISSING: u32 = RDATA + 0x80;
const NAME_DEVTYPE: u32 = RDATA + 0x90;
const NAME_EXIT: u32 = RDATA + 0xA8;
const NAME_GPID: u32 = RDATA + 0xB8;
const NAME_MISSING: u32 = RDATA + 0xD0;
const DLL_XGR: u32 = RDATA + 0xF0;
const DLL_K32: u32 = RDATA + 0x104;
const DLL_MISSING: u32 = RDATA + 0x114;
const TLS_DIR: u32 = RDATA + 0x130;
const TLS_CALLBACKS: u32 = RDATA + 0x160;
const NAME_CREATE_THREAD: u32 = RDATA + 0x178;

// .data layout
const TLS_MASK: u32 = DATA;
const TLS_INDEX: u32 = DATA + 0x04;
const SELF_PTR: u32 = DATA + 0x08;
const TLS_TEMPLATE: u32 = DATA + 0x20;
const IAT_XGR: u32 = DATA + 0x40;
const IAT_K32: u32 = DATA + 0x50; // ExitProcess, GetCurrentProcessId
const IAT_MISSING: u32 = DATA + 0x70;

const TLS_CALLBACK: u32 = TEXT + 0x100;
const EXIT_THREAD: u32 = TEXT + 0x140;

/// Exit codes the title never produces itself on success.
const FAILURE_BASE: i32 = 0x80;

#[derive(Clone, Copy)]
struct TitleSpec {
    exit_code: u32,
    /// Leave through `kernel32!ExitProcess` instead of returning.
    via_exit_process: bool,
    /// Call the unresolved import (and expect 0 back).
    call_missing: bool,
    /// Ask to exit from a worker while the guest main thread stays busy.
    force_exit: bool,
}

const RETURNS_0: TitleSpec = TitleSpec {
    exit_code: 0,
    via_exit_process: false,
    call_missing: false,
    force_exit: false,
};

fn rip(code: &mut Vec<u8>, opcode: &[u8], target: u32) {
    let at_rva = TEXT + code.len() as u32;
    code.extend_from_slice(opcode);
    code.extend_from_slice(&rel(at_rva, opcode.len() as u32 + 4, target));
}

fn build_title(spec: TitleSpec) -> Vec<u8> {
    let abs = |rva: u32| IMAGE_BASE + u64::from(rva);
    let mut code = Vec::new();
    // push rbx ; sub rsp,32 ; xor ebx,ebx
    code.extend_from_slice(&[0x53, 0x48, 0x83, 0xEC, 0x20, 0x31, 0xDB]);
    // bit0: the TLS callback saw DLL_PROCESS_ATTACH (mask bit 1)
    rip(&mut code, &[0x8B, 0x05], TLS_MASK); // mov eax,[mask]
    code.extend_from_slice(&[0xA8, 0x02, 0x75, 0x03, 0x83, 0xCB, 0x01]);
    // bit1: relocated absolute pointer still points at itself
    rip(&mut code, &[0x48, 0x8B, 0x05], SELF_PTR); // mov rax,[self_ptr]
    rip(&mut code, &[0x48, 0x8D, 0x0D], SELF_PTR); // lea rcx,[self_ptr]
    code.extend_from_slice(&[0x48, 0x39, 0xC8, 0x74, 0x03, 0x83, 0xCB, 0x02]);
    // bit2: HLE import answers with a console device type (5 or 6)
    rip(&mut code, &[0xFF, 0x15], IAT_XGR);
    code.extend_from_slice(&[
        0x8D, 0x40, 0xFB, 0x83, 0xF8, 0x01, 0x76, 0x03, 0x83, 0xCB, 0x04,
    ]);
    // bit3: host passthrough import works
    rip(&mut code, &[0xFF, 0x15], IAT_K32 + 8);
    code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x03, 0x83, 0xCB, 0x08]);
    // bit4: the unresolved slot holds a stub address, not a name RVA
    rip(&mut code, &[0x48, 0x8B, 0x05], IAT_MISSING);
    code.extend_from_slice(&[
        0x48, 0x3D, 0x00, 0x00, 0x01, 0x00, 0x73, 0x03, 0x83, 0xCB, 0x10,
    ]);
    if spec.call_missing {
        // bit5: a stub with the zero policy returns 0
        code.extend_from_slice(&[0xB9, 0x2A, 0x00, 0x00, 0x00]);
        rip(&mut code, &[0xFF, 0x15], IAT_MISSING);
        code.extend_from_slice(&[0x85, 0xC0, 0x74, 0x03, 0x83, 0xCB, 0x20]);
    }
    // exit code: 0x80+mask on failure, the requested code otherwise
    code.extend_from_slice(&[0x85, 0xDB, 0x74, 0x08]);
    code.extend_from_slice(&[0x8D, 0x8B]);
    code.extend_from_slice(&(FAILURE_BASE as u32).to_le_bytes());
    code.extend_from_slice(&[0xEB, 0x05, 0xB9]);
    code.extend_from_slice(&spec.exit_code.to_le_bytes());
    if spec.via_exit_process {
        rip(&mut code, &[0xFF, 0x15], IAT_K32);
        code.push(0xCC);
    } else {
        // mov eax,ecx ; add rsp,32 ; pop rbx ; ret
        code.extend_from_slice(&[0x89, 0xC8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
    }
    assert!(code.len() < 0x100, "entry overlaps the TLS callback");

    let mut pe = TestPe::default();
    pe.text = code;
    if spec.force_exit {
        // CreateThread(NULL, 0, exit_thread, NULL, 0, NULL).
        pe.text = vec![
            0x48, 0x83, 0xEC, 0x38, 0x31, 0xC0, 0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC9,
        ];
        rip(&mut pe.text, &[0x4C, 0x8D, 0x05], EXIT_THREAD); // lea r8,[exit_thread]
        pe.text
            .extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20, 0x48, 0x89, 0x44, 0x24, 0x28]);
        rip(&mut pe.text, &[0xFF, 0x15], IAT_K32 + 16);
        // A null handle returns 255. On success, spin until the loader stops us.
        pe.text
            .extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x04, 0xF3, 0x90, 0xEB, 0xFC]);
        pe.text
            .extend_from_slice(&[0xB8, 0xFF, 0, 0, 0, 0x48, 0x83, 0xC4, 0x38, 0xC3]);
        let mut worker = vec![0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9]; // ExitProcess(0)
        rip_at(&mut worker, EXIT_THREAD, &[0xFF, 0x15], IAT_K32);
        worker.push(0xCC); // ExitProcess does not return.
        at(&mut pe.text, (EXIT_THREAD - TEXT) as usize, &worker);
    }
    // TLS callback(hModule, reason, reserved): mask |= 1 << (reason & 31)
    let mut cb = vec![
        0x89, 0xD1, 0x83, 0xE1, 0x1F, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xD3, 0xE0,
    ];
    rip_at(&mut cb, TLS_CALLBACK, &[0x48, 0x8D, 0x15], TLS_MASK); // lea rdx,[mask]
    cb.extend_from_slice(&[0xF0, 0x09, 0x02, 0xC3]); // lock or [rdx],eax ; ret
    at(&mut pe.text, 0x100, &cb);

    // .rdata: import tables, names, TLS directory
    let u32le = |v: u32| v.to_le_bytes();
    let desc = |i: usize, int: u32, name: u32, iat: u32| (i * 20, [int, 0, 0, name, iat]);
    for (off, f) in [
        desc(0, INT_XGR, DLL_XGR, IAT_XGR),
        desc(1, INT_K32, DLL_K32, IAT_K32),
        desc(2, INT_MISSING, DLL_MISSING, IAT_MISSING),
    ] {
        for (n, v) in f.iter().enumerate() {
            at(&mut pe.rdata, off + n * 4, &u32le(*v));
        }
    }
    at(&mut pe.rdata, 0x60, &[0; 4]); // keep rdata long enough before the tables below
    let thunks = |rvas: &[u32]| {
        rvas.iter()
            .flat_map(|r| u64::from(*r).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let int_xgr = thunks(&[NAME_DEVTYPE, 0]);
    let int_k32 = if spec.force_exit {
        thunks(&[NAME_EXIT, NAME_GPID, NAME_CREATE_THREAD, 0])
    } else {
        thunks(&[NAME_EXIT, NAME_GPID, 0])
    };
    let int_missing = thunks(&[NAME_MISSING, 0]);
    at(&mut pe.rdata, (INT_XGR - RDATA) as usize, &int_xgr);
    at(&mut pe.rdata, (INT_K32 - RDATA) as usize, &int_k32);
    at(&mut pe.rdata, (INT_MISSING - RDATA) as usize, &int_missing);
    for (rva, name) in [
        (NAME_DEVTYPE, "XSystemGetDeviceType"),
        (NAME_EXIT, "ExitProcess"),
        (NAME_GPID, "GetCurrentProcessId"),
        (NAME_MISSING, "StrataE2eNotImplemented"),
    ] {
        let mut entry = vec![0u8, 0];
        entry.extend_from_slice(name.as_bytes());
        entry.push(0);
        at(&mut pe.rdata, (rva - RDATA) as usize, &entry);
    }
    if spec.force_exit {
        at(
            &mut pe.rdata,
            (NAME_CREATE_THREAD - RDATA) as usize,
            b"\0\0CreateThread\0",
        );
    }
    for (rva, name) in [
        (DLL_XGR, "xgameruntime.dll"),
        (DLL_K32, "kernel32.dll"),
        (DLL_MISSING, "strata_e2e_missing.dll"),
    ] {
        at(
            &mut pe.rdata,
            (rva - RDATA) as usize,
            format!("{name}\0").as_bytes(),
        );
    }
    // IMAGE_TLS_DIRECTORY64: empty raw template, no zero fill, one callback
    let tls: [u64; 4] = [
        abs(TLS_TEMPLATE),
        abs(TLS_TEMPLATE),
        abs(TLS_INDEX),
        abs(TLS_CALLBACKS),
    ];
    for (i, v) in tls.iter().enumerate() {
        at(
            &mut pe.rdata,
            (TLS_DIR - RDATA) as usize + i * 8,
            &v.to_le_bytes(),
        );
    }
    at(&mut pe.rdata, (TLS_DIR - RDATA) as usize + 32, &[0; 8]);
    at(
        &mut pe.rdata,
        (TLS_CALLBACKS - RDATA) as usize,
        &abs(TLS_CALLBACK).to_le_bytes(),
    );
    at(&mut pe.rdata, (TLS_CALLBACKS - RDATA) as usize + 8, &[0; 8]);

    // .data: IATs start out as copies of the INTs, as a linker writes them
    at(&mut pe.data, 0, &[0; 0x20]);
    at(
        &mut pe.data,
        (SELF_PTR - DATA) as usize,
        &abs(SELF_PTR).to_le_bytes(),
    );
    at(&mut pe.data, (IAT_XGR - DATA) as usize, &int_xgr);
    at(&mut pe.data, (IAT_K32 - DATA) as usize, &int_k32);
    at(&mut pe.data, (IAT_MISSING - DATA) as usize, &int_missing);

    pe.dirs = vec![(1, IDT, 80), (9, TLS_DIR, 40)];
    pe.relocs = vec![
        TLS_DIR,
        TLS_DIR + 8,
        TLS_DIR + 16,
        TLS_DIR + 24,
        TLS_CALLBACKS,
        SELF_PTR,
    ];
    let mut image = pe.build();
    at(&mut image, IMAGE_BASE_FIELD, &IMAGE_BASE.to_le_bytes());
    image
}

fn rip_at(code: &mut Vec<u8>, fn_rva: u32, opcode: &[u8], target: u32) {
    let at_rva = fn_rva + code.len() as u32;
    code.extend_from_slice(opcode);
    code.extend_from_slice(&rel(at_rva, opcode.len() as u32 + 4, target));
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Sandbox {
    dir: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("strata-e2e-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn write(&self, file: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join(file);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn crash_log(&self) -> String {
        std::fs::read_to_string(self.dir.join("crash.log")).unwrap_or_default()
    }

    fn report(&self) -> Option<serde_json::Value> {
        let text = std::fs::read_to_string(self.dir.join("report.json")).ok()?;
        serde_json::from_str(&text).ok()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Outcome {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    timed_out: bool,
}

impl Outcome {
    fn all(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }
}

fn drain<R: std::io::Read + Send + 'static>(mut r: R) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = r.read_to_end(&mut s);
        String::from_utf8_lossy(&s).into_owned()
    })
}

fn cli(args: &[&str], timeout: Duration) -> Outcome {
    let mut command = Command::new(env!("CARGO_BIN_EXE_strata-cli"));
    command.args(args);
    run_command(command, timeout)
}

fn run_command(mut command: Command, timeout: Duration) -> Outcome {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn strata-cli");
    let t_out = drain(child.stdout.take().unwrap());
    let t_err = drain(child.stderr.take().unwrap());
    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if start.elapsed() > timeout {
            timed_out = true;
            let _ = child.kill();
            break child.wait().unwrap();
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Outcome {
        code: status.code(),
        stdout: t_out.join().unwrap_or_default(),
        stderr: t_err.join().unwrap_or_default(),
        timed_out,
    }
}

const RUN_TIMEOUT: Duration = Duration::from_secs(90);

#[test]
fn preflight_rejects_a_missing_target() {
    let sb = Sandbox::new("preflight-missing");
    let target = sb.dir.join("absent.exe");
    let outcome = cli(
        &["preflight", "--json", target.to_str().unwrap()],
        RUN_TIMEOUT,
    );
    assert_eq!(outcome.code, Some(1), "{}", outcome.all());
    assert!(outcome.stdout.is_empty());
    assert!(outcome.stderr.contains("[target]"));
    assert!(outcome.stderr.contains("absent.exe"));
}

#[test]
fn successful_headless_title_does_not_mark_graphics_warmed() {
    let sb = Sandbox::new("headless-warmup");
    let exe = sb.write("synthetic_title.exe", &build_title(RETURNS_0));
    let home = sb.dir.join("home");
    let mut command = Command::new(env!("CARGO_BIN_EXE_strata-cli"));
    command
        .arg("run")
        .arg(exe)
        .arg("--offline")
        .arg("--data-root")
        .arg(sb.dir.join("data"))
        .env("STRATA_HOME", &home)
        .env("STRATA_WARMUP_RESTART", "1");
    let outcome = run_command(command, RUN_TIMEOUT);
    if let Some(why) = skip_reason(&outcome) {
        eprintln!("SKIPPED headless-warmup: {why}\n{}", outcome.all());
        return;
    }
    assert_clean(&outcome);
    assert_eq!(outcome.code, Some(0), "{}", outcome.all());
    assert!(outcome.stderr.contains("STRATA_WARMUP_RESTART"));
    assert!(!home.join("cache").join("warmed").exists());
}

/// `strata-cli run <exe>` with isolated data, crash log and report.
fn run_title(sb: &Sandbox, exe: &Path, extra: &[&str]) -> Outcome {
    let exe = exe.to_string_lossy().into_owned();
    let data = sb.dir.join("data").to_string_lossy().into_owned();
    let crash = sb.dir.join("crash.log").to_string_lossy().into_owned();
    let report = sb.dir.join("report.json").to_string_lossy().into_owned();
    let mut args = vec![
        "run",
        &exe,
        "--offline",
        "--data-root",
        &data,
        "--crash-log",
        &crash,
        "--report",
        &report,
    ];
    args.extend_from_slice(extra);
    cli(&args, RUN_TIMEOUT)
}

/// Why this host cannot run the fixture, if it cannot.
fn skip_reason(o: &Outcome) -> Option<&'static str> {
    let all = o.all().to_ascii_lowercase();
    if all.contains("smart app control") || all.contains("error 225") || all.contains("error 1260")
    {
        Some("host policy refuses to map unsigned test images (Smart App Control / AppLocker)")
    } else {
        None
    }
}

macro_rules! skip_if_unrunnable {
    ($o:expr) => {
        if let Some(why) = skip_reason(&$o) {
            eprintln!("SKIPPED {}: {why}\n{}", module_path!(), $o.all());
            return;
        }
    };
}

fn assert_clean(o: &Outcome) {
    assert!(
        !o.timed_out,
        "title did not shut down in {RUN_TIMEOUT:?}\n{}",
        o.all()
    );
}

// ---------------------------------------------------------------------------
// Success paths
// ---------------------------------------------------------------------------

fn run_ok(name: &str, spec: TitleSpec, extra: &[&str]) -> Option<(Sandbox, Outcome)> {
    let sb = Sandbox::new(name);
    let exe = sb.write("synthetic_title.exe", &build_title(spec));
    let out = run_title(&sb, &exe, extra);
    assert_clean(&out);
    if let Some(why) = skip_reason(&out) {
        eprintln!("SKIPPED {name}: {why}\n{}", out.all());
        return None;
    }
    Some((sb, out))
}

#[test]
fn entry_return_propagates_zero_and_reports_stages() {
    let Some((sb, out)) = run_ok("ret0", RETURNS_0, &["--headless"]) else {
        return;
    };
    // Exit 0 also means every self-check inside the title passed: TLS callback
    // saw PROCESS_ATTACH, the relocated pointer is intact, the HLE and host
    // imports answer, and the unresolved slot holds a stub (not a name RVA).
    assert_eq!(out.code, Some(0), "{}", out.all());
    assert!(
        out.stdout.contains("[PASS] Title exited with code 0"),
        "{}",
        out.all()
    );
    // The unresolved import is reported, not silently stubbed.
    assert!(
        out.stdout
            .contains("unresolved strata_e2e_missing.dll!StrataE2eNotImplemented"),
        "{}",
        out.all()
    );
    let report = sb.report().expect("run report written");
    assert_eq!(report["status"], "finished");
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["startup"]["presentation"], "headless");
    assert_eq!(report["startup"]["used_unimplemented_calls"], false);
    assert!(report["startup"]["failed_stage"].is_null());
    assert!(report["startup"]["load_ms"].as_f64().unwrap() >= 0.0);
    assert!(report["startup"]["guest_run_ms"].as_f64().unwrap() >= 0.0);
    let main = &report["modules"][0];
    assert_eq!(main["module"], "synthetic_title.exe");
    assert_eq!(
        main["hle"], 2,
        "XSystemGetDeviceType + hooked ExitProcess: {main}"
    );
    assert_eq!(main["host"], 1, "GetCurrentProcessId: {main}");
    assert_eq!(
        main["unresolved"],
        serde_json::json!(["strata_e2e_missing.dll!StrataE2eNotImplemented"])
    );
    assert_eq!(
        report["unimplemented_stub_calls"], 0,
        "nothing called the stub"
    );
    let log = sb.crash_log();
    assert!(
        log.contains("bound to stubs") || log.contains("stubs that do not perform the call"),
        "crash log: {log}"
    );
    assert!(
        log.contains("strata_e2e_missing.dll!StrataE2eNotImplemented"),
        "crash log: {log}"
    );
}

#[test]
fn image_is_really_relocated() {
    let Some((_sb, out)) = run_ok("reloc", RETURNS_0, &[]) else {
        return;
    };
    assert_eq!(out.code, Some(0), "{}", out.all());
    let line = out
        .stdout
        .lines()
        .find(|l| l.contains("synthetic_title.exe at 0x"))
        .expect("module line");
    let base = line
        .split("at 0x")
        .nth(1)
        .and_then(|s| s.split(' ').next())
        .unwrap();
    let base = u64::from_str_radix(base, 16).unwrap();
    assert_ne!(
        base, IMAGE_BASE,
        "preferred base is unmappable; loader must have moved the image: {line}"
    );
}

#[test]
fn nonzero_exit_code_propagates_from_entry_return() {
    let Some((_sb, out)) = run_ok(
        "ret42",
        TitleSpec {
            exit_code: 42,
            ..RETURNS_0
        },
        &[],
    ) else {
        return;
    };
    assert_eq!(out.code, Some(42), "{}", out.all());
    assert!(
        out.stdout.contains("[FAIL] Title exited with code 42"),
        "{}",
        out.all()
    );
}

#[test]
fn exit_process_call_propagates_code_and_shuts_down() {
    let spec = TitleSpec {
        exit_code: 7,
        via_exit_process: true,
        ..RETURNS_0
    };
    let Some((sb, out)) = run_ok("exitproc", spec, &[]) else {
        return;
    };
    assert_eq!(out.code, Some(7), "{}", out.all());
    let report = sb
        .report()
        .expect("run report is written after ExitProcess");
    assert_eq!(report["status"], "failed");
    assert_eq!(report["exit_code"], 7);
}

#[test]
fn exit_process_with_zero_is_a_clean_exit() {
    let spec = TitleSpec {
        exit_code: 0,
        via_exit_process: true,
        ..RETURNS_0
    };
    let Some((sb, out)) = run_ok("exitproc0", spec, &[]) else {
        return;
    };
    assert_eq!(out.code, Some(0), "{}", out.all());
    assert_eq!(sb.report().unwrap()["status"], "finished");
}

#[test]
fn rejecting_dll_attach_reports_the_failing_module() {
    exercise_dependency_detach(false, false);
}

#[test]
fn successful_launch_detaches_dependencies_on_shutdown() {
    exercise_dependency_detach(true, false);
}

#[test]
fn exit_process_detaches_dependencies_on_shutdown() {
    exercise_dependency_detach(true, true);
}

fn exercise_dependency_detach(accept_attach: bool, via_exit_process: bool) {
    let name = if !accept_attach {
        "attach-failure"
    } else if via_exit_process {
        "exit-detach"
    } else {
        "normal-detach"
    };
    let sandbox = Sandbox::new(name);
    let spec = TitleSpec {
        via_exit_process,
        ..RETURNS_0
    };
    let exe = sandbox.write("synthetic_title.exe", &build_title(spec));
    // Supply a title-local DLL for the synthetic fixture's missing import.
    // It either accepts attach or rejects it before the EXE entry.
    let dll_name = "strata_e2e_missing.dll";
    let dependency_name = "strata_e2e_dependency.dll";
    let marker = sandbox.dir.join("dependency-detached.marker");
    let mut code = vec![0x83, 0xFA, 0x00, 0x75, 0x00]; // if reason != PROCESS_DETACH, return
    // A normal process exit supplies non-null reserved; rollback supplies null.
    // Only create the marker if the reserved argument has the expected value.
    code.extend_from_slice(&[0x4D, 0x85, 0xC0, if accept_attach { 0x74 } else { 0x75 }, 0]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]); // shadow space and three stack arguments
    rip(&mut code, &[0x48, 0x8D, 0x0D], DATA + 0x20); // path
    code.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x40]); // GENERIC_WRITE
    code.extend_from_slice(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // no sharing or security
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x20, 2, 0, 0, 0]); // CREATE_ALWAYS
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x28, 0x80, 0, 0, 0]); // normal file
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]);
    rip(&mut code, &[0xFF, 0x15], DATA); // CreateFileW
    code.extend_from_slice(&[0x48, 0x89, 0xC1]);
    rip(&mut code, &[0xFF, 0x15], DATA + 8); // CloseHandle
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38]);
    code[4] = (code.len() - 5).try_into().unwrap();
    code[9] = (code.len() - 10).try_into().unwrap();
    code.extend_from_slice(&[0xB8, 1, 0, 0, 0, 0xC3]);
    let mut dependency = TestPe {
        dll: true,
        dll_name: dependency_name.into(),
        text: code,
        exports: vec![("Dependency".into(), TEXT)],
        ..Default::default()
    };
    for (offset, value) in [(0, RDATA + 0x40), (12, RDATA + 0x90), (16, DATA)] {
        at(&mut dependency.rdata, offset, &value.to_le_bytes());
    }
    for (offset, value) in [(0x40, RDATA + 0x60), (0x48, RDATA + 0x70)] {
        at(
            &mut dependency.rdata,
            offset,
            &u64::from(value).to_le_bytes(),
        );
        at(
            &mut dependency.data,
            offset - 0x40,
            &u64::from(value).to_le_bytes(),
        );
    }
    at(&mut dependency.rdata, 0x60, b"\0\0CreateFileW\0");
    at(&mut dependency.rdata, 0x70, b"\0\0CloseHandle\0");
    at(&mut dependency.rdata, 0x90, b"kernel32.dll\0");
    let path: Vec<u8> = marker
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .flat_map(u16::to_le_bytes)
        .collect();
    at(&mut dependency.data, 0x20, &path);
    dependency.dirs.push((1, RDATA, 40));
    sandbox.write(dependency_name, &dependency.build());
    let mut dll = TestPe {
        dll: true,
        dll_name: dll_name.into(),
        // Return TRUE or FALSE from DllMain, according to the test case.
        text: vec![0xB8, u8::from(accept_attach), 0, 0, 0, 0xC3],
        exports: vec![("StrataE2eNotImplemented".into(), TEXT)],
        ..Default::default()
    };
    // Import the dependency so it is mapped and attached before this DLL.
    for (offset, value) in [(0, RDATA + 0x40), (12, RDATA + 0x70), (16, DATA)] {
        at(&mut dll.rdata, offset, &value.to_le_bytes());
    }
    at(&mut dll.rdata, 0x40, &u64::from(RDATA + 0x60).to_le_bytes());
    at(&mut dll.rdata, 0x48, &[0; 8]);
    at(&mut dll.rdata, 0x60, b"\0\0Dependency\0");
    at(&mut dll.rdata, 0x70, b"strata_e2e_dependency.dll\0");
    at(&mut dll.data, 0, &u64::from(RDATA + 0x60).to_le_bytes());
    at(&mut dll.data, 8, &[0; 8]);
    dll.dirs.push((1, RDATA, 40));
    sandbox.write(dll_name, &dll.build());

    let outcome = run_title(&sandbox, &exe, &[]);
    assert_clean(&outcome);
    skip_if_unrunnable!(outcome);
    assert_eq!(
        outcome.code,
        Some(if accept_attach { 0 } else { 1 }),
        "{}",
        outcome.all()
    );
    let report = sandbox.report().expect("run report");
    let log = sandbox.crash_log();
    if accept_attach {
        assert_eq!(report["status"], "finished");
        assert_eq!(report["exit_code"], 0);
        assert!(report["startup"]["failed_stage"].is_null());
        assert!(
            marker.is_file(),
            "dependency did not receive process detach with non-null reserved: {log}"
        );
        return;
    }
    assert_eq!(report["status"], "failed");
    assert_eq!(report["startup"]["failed_stage"], "attach");
    assert!(report["exit_code"].is_null());
    let error = report["title_error"].as_str().unwrap();
    assert!(
        error.contains(dll_name) && error.contains("DllMain returned FALSE"),
        "{error}"
    );
    assert!(log.contains("aborting title startup"), "{log}");
    assert!(
        log.contains(&format!("unloaded title module {dependency_name}")),
        "{log}"
    );
    assert!(
        log.contains(&format!("unloaded title module {dll_name}")),
        "{log}"
    );
    assert!(
        marker.is_file(),
        "dependency did not receive rollback detach with null reserved: {log}"
    );
}

#[test]
fn forced_shutdown_fails_even_when_guest_requests_zero() {
    let sb = Sandbox::new("forced-exit");
    let spec = TitleSpec {
        force_exit: true,
        ..RETURNS_0
    };
    let exe = sb.write("synthetic_title.exe", &build_title(spec));
    let outcome = run_title(&sb, &exe, &[]);
    assert_clean(&outcome);
    skip_if_unrunnable!(outcome);
    assert_eq!(outcome.code, Some(1), "{}", outcome.all());
    assert!(
        outcome
            .stderr
            .contains("forced termination (guest exit code 0)"),
        "{}",
        outcome.all(),
    );
    let report = sb.report().expect("forced shutdown report");
    assert_eq!(report["status"], "failed");
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["shutdown"]["forced_guest_termination"], true);
}

#[test]
fn calling_unresolved_import_with_zero_policy_is_reported_by_name() {
    let spec = TitleSpec {
        call_missing: true,
        ..RETURNS_0
    };
    let Some((sb, out)) = run_ok("callzero", spec, &["--unimplemented", "zero"]) else {
        return;
    };
    assert_eq!(
        out.code,
        Some(0),
        "stub returned 0 and the title carried on: {}",
        out.all()
    );
    let report = sb.report().unwrap();
    assert_eq!(report["unimplemented_stub_calls"], 1, "{report}");
    assert_eq!(report["startup"]["used_unimplemented_calls"], true);
    let called = report["called_import_stubs"].to_string();
    assert!(
        called.contains("StrataE2eNotImplemented"),
        "called stubs: {called}"
    );
    let sites = report["called_import_sites"].as_array().unwrap();
    assert_eq!(sites.len(), 1, "{sites:?}");
    let site = &sites[0];
    assert_eq!(site["dll"], "strata_e2e_missing.dll");
    assert_eq!(site["symbol"], "StrataE2eNotImplemented");
    assert_eq!(site["calls"], 1);
    assert!(
        site["first_caller"]
            .as_str()
            .unwrap()
            .starts_with("synthetic_title.exe+0x"),
        "{site}"
    );
}

#[test]
fn windowed_run_reports_exit_before_first_present() {
    let Some((sb, out)) = run_ok("window-no-present", RETURNS_0, &["--window"]) else {
        return;
    };
    assert_eq!(out.code, Some(0), "{}", out.all());
    let report = sb.report().expect("run report");
    assert_eq!(report["startup"]["presentation"], "no-present-call");
    assert_eq!(report["frames_shown"], 0);
}

#[test]
fn calling_unresolved_import_with_trap_policy_does_not_continue_silently() {
    let spec = TitleSpec {
        exit_code: 3,
        call_missing: true,
        ..RETURNS_0
    };
    let Some((_sb, out)) = run_ok("calltrap", spec, &["--unimplemented", "trap"]) else {
        return;
    };
    assert_ne!(
        out.code,
        Some(3),
        "a trapped stub must not look like a clean run: {}",
        out.all()
    );
    assert_ne!(out.code, Some(0), "{}", out.all());
}

// ---------------------------------------------------------------------------
// Static tools: no GPU needed
// ---------------------------------------------------------------------------

#[test]
fn bind_check_lists_exactly_the_unresolved_import() {
    let sb = Sandbox::new("bindcheck");
    let exe = sb.write("synthetic_title.exe", &build_title(RETURNS_0));
    let out = cli(
        &["bind-check", &exe.to_string_lossy()],
        Duration::from_secs(60),
    );
    assert_clean(&out);
    assert_eq!(out.code, Some(0), "{}", out.all());
    // `bind-check` applies the same import overrides as `run`, so the hooked
    // `ExitProcess` counts as HLE.
    assert!(
        out.stdout.contains("Resolved via Strata HLE thunks: 2"),
        "{}",
        out.all()
    );
    assert!(
        out.stdout.contains("Resolved via Host Windows DLLs:   1"),
        "{}",
        out.all()
    );
    assert!(
        out.stdout.contains("Unresolved imports:               1"),
        "{}",
        out.all()
    );
    assert!(
        out.stdout
            .contains("[MISSING] strata_e2e_missing.dll!StrataE2eNotImplemented"),
        "{}",
        out.all()
    );
}

#[test]
fn bind_check_rejects_a_truncated_image_with_the_parse_error() {
    let sb = Sandbox::new("bindtrunc");
    let image = build_title(RETURNS_0);
    let exe = sb.write("short.exe", &image[..0x80]);
    let out = cli(
        &["bind-check", &exe.to_string_lossy()],
        Duration::from_secs(60),
    );
    assert_clean(&out);
    assert_eq!(out.code, Some(1), "{}", out.all());
    assert!(
        out.stderr.contains("PE32+ parse failed") && out.stderr.contains("too small"),
        "{}",
        out.all()
    );
}

// ---------------------------------------------------------------------------
// Failure cases: each names its stage and the cause
// ---------------------------------------------------------------------------

fn expect_load_failure(name: &str, bytes: Option<Vec<u8>>, stage: &str, needles: &[&str]) {
    let sb = Sandbox::new(name);
    let exe = sb.write("broken.exe", &bytes.unwrap_or_default());
    let out = run_title(&sb, &exe, &[]);
    assert_clean(&out);
    skip_if_unrunnable!(out);
    assert_eq!(out.code, Some(1), "{}", out.all());
    assert!(
        out.stderr.contains("failed:"),
        "error is attributed to the load: {}",
        out.all()
    );
    let err = out.stderr.to_ascii_lowercase();
    for needle in needles {
        assert!(
            err.contains(&needle.to_ascii_lowercase()),
            "stderr lacks {needle:?}: {}",
            out.all()
        );
    }
    let log = sb.crash_log();
    assert!(
        log.contains(&format!("at the {stage} stage")),
        "crash log must name the {stage} stage: {log:?}\n{}",
        out.all()
    );
    let report = sb.report().expect("load failure report");
    assert_eq!(report["status"], "load-failed");
    assert_eq!(report["startup"]["failed_stage"], stage);
}

#[test]
fn truncated_below_headers() {
    let image = build_title(RETURNS_0);
    expect_load_failure(
        "trunc-hdr",
        Some(image[..0x80].to_vec()),
        "parse",
        &["too small"],
    );
}

#[test]
fn truncated_inside_a_section() {
    let image = build_title(RETURNS_0);
    expect_load_failure(
        "trunc-sec",
        Some(image[..0x500].to_vec()),
        "parse",
        &["section", "outside"],
    );
}

#[test]
fn empty_file() {
    expect_load_failure("empty", Some(Vec::new()), "parse", &["too small"]);
}

#[test]
fn not_a_pe() {
    expect_load_failure("junk", Some(vec![0x41; 0x400]), "parse", &["MZ"]);
}

#[test]
fn bad_pe_signature() {
    let mut image = build_title(RETURNS_0);
    at(&mut image, 0x40, b"NE\0\0");
    expect_load_failure("badsig", Some(image), "parse", &["PE"]);
}

#[test]
fn pe32_machine_is_skipped_with_a_32_bit_message() {
    let mut image = build_title(RETURNS_0);
    at(&mut image, 0x44, &0x014cu16.to_le_bytes());
    expect_load_failure("pe32", Some(image), "parse", &["32-bit"]);
}

#[test]
fn pe32_optional_header_magic_is_not_pe32_plus() {
    let mut image = build_title(RETURNS_0);
    at(&mut image, 0x40 + 24, &0x010bu16.to_le_bytes());
    expect_load_failure("pe32magic", Some(image), "parse", &["PE32+"]);
}

#[test]
fn foreign_machine_is_rejected_actionably() {
    // ARM64 image with x64-shaped headers: refused up front, naming the machine.
    let mut image = build_title(RETURNS_0);
    at(&mut image, 0x44, &0xAA64u16.to_le_bytes());
    expect_load_failure(
        "arm64",
        Some(image),
        "parse",
        &["unsupported machine type", "0xAA64"],
    );
}

#[test]
fn tls_directory_in_headers_reports_prepare_failure() {
    let mut image = build_title(RETURNS_0);
    // The loader must not clear the TLS callback field inside PE headers.
    // Keep the rest of the image valid to exercise preparation, not parsing.
    const TLS_DIRECTORY_ENTRY: usize = 0x40 + 24 + 112 + 9 * 8;
    at(&mut image, TLS_DIRECTORY_ENTRY, &0x100u32.to_le_bytes());
    expect_load_failure(
        "tls-in-headers",
        Some(image),
        "prepare",
        &["TLS directory write targets PE headers"],
    );
}

#[test]
fn missing_file_is_refused_before_loading_with_the_path() {
    let sb = Sandbox::new("missing");
    let exe = sb.dir.join("does-not-exist.exe");
    let out = run_title(&sb, &exe, &[]);
    assert_clean(&out);
    assert_eq!(out.code, Some(1), "{}", out.all());
    assert!(
        out.stderr.contains("does-not-exist.exe") && out.stderr.contains("does not exist"),
        "{}",
        out.all()
    );
    assert!(
        out.stderr.contains("check the path"),
        "message says what to do: {}",
        out.all()
    );
}

#[test]
fn directory_instead_of_file_is_refused() {
    let sb = Sandbox::new("dirarg");
    let out = run_title(&sb, &sb.dir.clone(), &[]);
    assert_clean(&out);
    assert_eq!(out.code, Some(1), "{}", out.all());
    assert!(!out.stderr.is_empty(), "an error is printed: {}", out.all());
}

/// Writes the fixture to `$STRATA_E2E_DUMP_DIR` for manual runs:
/// `STRATA_E2E_DUMP_DIR=out cargo test -p strata-cli --test e2e_synthetic_title dump_fixture -- --ignored`
#[test]
#[ignore = "writes files for manual runs"]
fn dump_fixture() {
    let Some(dir) = std::env::var_os("STRATA_E2E_DUMP_DIR") else {
        eprintln!("SKIPPED dump_fixture: set STRATA_E2E_DUMP_DIR");
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("synthetic_title.exe"), build_title(RETURNS_0)).unwrap();
    let mut arm = build_title(RETURNS_0);
    at(&mut arm, 0x44, &0xAA64u16.to_le_bytes());
    std::fs::write(dir.join("arm64.exe"), arm).unwrap();
}
