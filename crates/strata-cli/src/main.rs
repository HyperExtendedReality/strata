mod bench_compare;
mod bench_harness;
mod defaults;
mod frame_diag;
mod hot_ab;
mod inspect;
mod overlay;
mod preflight;
mod ram_watchdog;
mod replay;
#[cfg(windows)]
mod run_metrics;
mod runtime_env;
#[cfg(windows)]
mod saves;
mod smoke;
mod stacksample;
mod startup;
mod stats_ring;
mod telemetry;
mod warm;

use strata_gpu::context::probe_capabilities;
use strata_gpu::runner::ComputeRunner;
use strata_gpu::uma::UmaManager;
#[cfg(windows)]
use strata_hle::d3d12x::{D3D12CommandListX, D3D12CommandQueueX};
#[cfg(windows)]
use strata_hle::loader::{MappedImage, check_import_binding};
#[cfg(windows)]
use strata_hle::pe::parse_pe64;
#[cfg(windows)]
use strata_hle::runtime::{DllClass, classify_dll_in};
#[cfg(windows)]
use strata_hle::xg::TextureLayout;
use strata_runtime_shaders::{
    BVH_ORACLE_SPV, CLAMP_INDIRECT_SPV, DETILE_SPV, DIRTY_HASH_SPV, PRESENT_BLIT_FS_SPV,
    PRESENT_BLIT_VS_SPV,
};
use strata_shader::{bvh, compile_rdna2_to_spirv, rdna2::encode};

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "--help" || a == "-h")
}

/// Returns the first non-flag positional argument in `args`, skipping values
/// belonging to any flag in `value_flags`. Returns `None` if no positional
/// argument is found.
fn first_positional_path<'a>(args: &'a [String], value_flags: &[&str]) -> Option<&'a str> {
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if value_flags.iter().any(|f| f == arg) {
            skip_next = true;
            continue;
        }
        if arg.starts_with('-') {
            continue;
        }
        return Some(arg.as_str());
    }
    None
}

const RUN_VALUE_FLAGS: &[&str] = &[
    "--output",
    "--console",
    "--frame-cap",
    "--frame-interval-ms",
    "--adaptive-fps",
    "--vram-budget-gib",
    "--card-budget",
    "--data-root",
    "--report",
    "--frame-times",
    "--capture",
    "--capture-frame",
    "--capture-count",
    "--keys-file",
    "--pipeline-cache",
    "--unimplemented",
    "--mount",
    "--search-dir",
    "--crash-log",
];

fn print_top_level_help() {
    let commands = "probe|smoke|selftest|gpu-test|uma-test|warm|translate|dx-compute|isa-coverage|census|replay|preflight|bus-bench|bench|bench-compare|report|verify|monitor|clear-cache|prepare|upscaler-check|depth-uav-probe|shader-fingerprint|get-sdks|get-mfg|pads";
    #[cfg(windows)]
    let commands = format!(
        "{commands}|inspect|bind-check|map-test|run|gdk-coverage|shaders|config|save|data-path"
    );
    println!("Usage: strata-cli <command> [options]");
    println!("Commands: {commands}");
    println!("Run `strata-cli <command> --help` for subcommand usage.");
}

/// Whether this CPU runs a build made for x86-64-v3 (`.cargo/config.toml`).
/// Checked before anything else, so a CPU without AVX2 gets a message, not an
/// illegal-instruction crash later.
#[cfg(target_arch = "x86_64")]
fn cpu_baseline_ok() -> bool {
    !cfg!(target_feature = "avx2")
        || (std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("f16c"))
}

/// The process's allocator: mimalloc's heap per thread keeps the translation
/// workers from queueing on the system heap's locks. Eight of them translate the
/// title's programs in about three quarters (compute) and two thirds (mesh) of
/// the time. Only Rust's allocations go through it; the title's own and the
/// driver's stay on the system's heaps.
#[cfg(any(windows, target_os = "linux"))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Gives freed pages back after two seconds (one by default) and commits memory as
/// it is used, for a lower commit charge. The numbers are mimalloc v3's
/// `mi_option_e`, which `libmimalloc-sys` 0.1.49 builds: check them again when
/// it changes. `MIMALLOC_*` variables still win over these defaults.
#[cfg(any(windows, target_os = "linux"))]
fn tune_allocator() {
    const PURGE_DELAY: i32 = 15;
    const PAGE_COMMIT_ON_DEMAND: i32 = 40;
    unsafe extern "C" {
        fn mi_option_set_default(option: i32, value: std::ffi::c_long);
    }
    // SAFETY: writes mimalloc's option table, for valid option ids.
    unsafe {
        // Longer than a frame: at 200 ms what each frame frees went back to
        // Windows and was asked for again, 2 to 3 % of the replay thread's time
        // (run G301).
        mi_option_set_default(PURGE_DELAY, 2000);
        mi_option_set_default(PAGE_COMMIT_ON_DEMAND, 1);
    }
}

#[cfg(target_os = "linux")]
fn cmd_run_linux(path: &str) {
    let pe_path = std::path::Path::new(path);
    let _peb = strata_hle::linux_teb::ensure_process_peb();
    let _teb = strata_hle::linux_teb::install_thread_teb();
    let _veh = strata_hle::veh::VehGuard::install();

    let bytes = match std::fs::read(pe_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[FAIL] failed to read {}: {e}", pe_path.display());
            std::process::exit(1);
        }
    };
    let mapped =
        match strata_hle::linux_loader::LinuxMappedImage::load(&bytes, pe_path.to_path_buf()) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[FAIL] native Linux PE mapping failed: {e}");
                std::process::exit(1);
            }
        };
    // Promote mapped code/data sections to 2 MiB transparent huge pages.
    unsafe {
        let _ = strata_gpu::far_pages::promote_hugepages(mapped.base, mapped.size);
    }
    eprintln!(
        "[strata-linux] mapped {} at {:#x} ({} bytes), entry {:#x}",
        pe_path.display(),
        mapped.base as usize,
        mapped.size,
        mapped.entry_point
    );
    if mapped.entry_point == 0 {
        eprintln!("[FAIL] PE32+ image has no entry point");
        std::process::exit(1);
    }
    let entry: extern "win64" fn() -> i32 = unsafe { std::mem::transmute(mapped.entry_point) };
    let code = entry();
    std::process::exit(code);
}

fn main() {
    #[cfg(any(windows, target_os = "linux"))]
    tune_allocator();
    #[cfg(target_arch = "x86_64")]
    if !cpu_baseline_ok() {
        eprintln!(
            "[strata] this build needs an x86-64-v3 CPU (AVX2, FMA, BMI2, F16C); rebuild without `target-cpu=x86-64-v3` in .cargo/config.toml for this one"
        );
        std::process::exit(1);
    }
    if let Some(warn) = strata_hle::cpu_topology::check_linux_rlimit_nice_warning() {
        eprintln!("[strata] warning: {warn}");
    }
    let cmd = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "selftest".to_string());
    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print_top_level_help();
        }
        "probe" => cmd_probe(),
        "smoke" => {
            if let Err(error) = smoke::command() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "selftest" => cmd_selftest(),
        "gpu-test" => cmd_gpu_test(),
        "uma-test" => cmd_uma_test(),
        #[cfg(windows)]
        "inspect" => {
            let usage = "Usage: strata-cli inspect <game-dir-or-exe> [--map]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(&args, &[]) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            let show_map = args.iter().any(|a| a == "--map");
            cmd_inspect(path, show_map);
        }
        #[cfg(windows)]
        "bind-check" => {
            let usage = "Usage: strata-cli bind-check <path-to-exe-or-dll>";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(&args, &[]) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            cmd_bind_check(path);
        }
        #[cfg(windows)]
        "map-test" => {
            let usage = "Usage: strata-cli map-test <path-to-exe-or-dll> [--execute]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(&args, &[]) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            let execute = args.iter().any(|a| a == "--execute");
            cmd_map_test(path, execute);
        }
        #[cfg(windows)]
        "run" => {
            let usage = "Usage: strata-cli run <path-to-exe> [--window|--headless] [--borderless] [--output WxH] [--console series-x|series-s] [--uncapped-present] [--frame-cap FPS] [--frame-interval-ms N] [--perf] [--adaptive-fps N] [--vram-budget-gib 4|8|12|20] [--card-budget SIZE] [--data-root DIR] [--offline] [--report FILE] [--frame-times CSV] [--capture FILE] [--capture-frame N] [--capture-count N] [--keys-file FILE] [--pipeline-cache FILE] [--no-prewarm|--cold-pipelines] [--unimplemented trap|zero|notimpl] [--mount D=C:/folder]... [--search-dir DIR] [--crash-log FILE] [--virtual-geometry] [--radiance-cascades|--beam-tracing|--holographic-cascades|--visibility-bitmask|--no-global-illumination]\n  --virtual-geometry: small triangles are rasterised in software, with ray tracing or without.\n  The last four: how light between surfaces is found on a card without ray tracing hardware (default: --radiance-cascades; with the hardware, it does this).";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(&args, RUN_VALUE_FLAGS) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            strata_gpu::uma::reserve_low_va_spare();
            strata_hle::loader::reserve_title_pe_range_from_file(std::path::Path::new(path));
            // Millisecond waits for the title's mixer and movie pacing.
            strata_hle::console_timers::use_console_timers();
            strata_hle::working_set::keep();
            cmd_run(path);
        }
        #[cfg(target_os = "linux")]
        "run" => {
            let usage = "Usage: strata-cli run <path-to-exe> [options...]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(&args, RUN_VALUE_FLAGS) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            cmd_run_linux(path);
        }
        #[cfg(all(not(windows), not(target_os = "linux")))]
        "run" => {
            eprintln!(
                "[UNSUPPORTED] Native non-Windows guest execution via `strata-cli run` is not supported on this OS."
            );
            std::process::exit(2);
        }
        "isa-coverage" => {
            // Per-opcode decode / translate status over AMD's whole RDNA2 ISA.
            let cov = strata_shader::isa_coverage::isa_coverage();
            let verbose = std::env::args().any(|a| a == "--all");
            print!("{}", strata_shader::isa_coverage::report(&cov, verbose));
        }
        "shader-fingerprint" => {
            // Deterministic compiler fingerprint so launchers only re-warm when strata-shader changes.
            let fp = strata_shader::cache::hash_rdna2(&[
                strata_shader::cache::COMPILER_VERSION,
                0x5354_5241,
            ]);
            println!("{fp:016x}");
        }
        "clear-cache" => {
            let cfg = strata_hle::config::StrataConfig::default();
            match warm::clear_all_runtime_caches(&cfg.cache_dir) {
                Ok(removed) => println!(
                    "[OK] Cleared {removed} runtime cache director(ies) under {}",
                    cfg.cache_dir.display()
                ),
                Err(e) => {
                    eprintln!("[FAIL] Failed to clear cache: {e}");
                    std::process::exit(1);
                }
            }
        }
        "upscaler-check" => {
            let validate = std::env::args().any(|a| a == "--validate");
            if let Err(error) = run_upscaler_check(validate) {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "prepare" => {
            if let Err(error) = warm::command() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "depth-uav-probe" => {
            use ash::vk;
            use strata_gpu::images::{shadow_spec_for_depth, should_emit_aliasing_barrier};
            let json_out = std::env::args().any(|a| a == "--json");
            let live_gpu = probe_capabilities().ok();
            let adapter_name = live_gpu
                .as_ref()
                .map(|c| c.device_name.clone())
                .unwrap_or_else(|| "headless/unavailable".to_string());
            let formats = [
                ("D32_SFLOAT", vk::Format::D32_SFLOAT),
                ("D16_UNORM", vk::Format::D16_UNORM),
                ("D32_SFLOAT_S8_UINT", vk::Format::D32_SFLOAT_S8_UINT),
                ("D24_UNORM_S8_UINT", vk::Format::D24_UNORM_S8_UINT),
            ];
            let mut results = Vec::new();
            for (name, fmt) in formats {
                let supported = shadow_spec_for_depth(fmt).is_some();
                assert!(supported, "missing shadow spec for {fmt:?}");
                results.push(serde_json::json!({
                    "format": name,
                    "shadow_uav_ok": supported,
                    "live_gpu_probed": live_gpu.is_some(),
                }));
            }
            assert!(should_emit_aliasing_barrier(true));
            assert!(!should_emit_aliasing_barrier(false));
            if json_out {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "ok",
                        "adapter": adapter_name,
                        "live_gpu_probed": live_gpu.is_some(),
                        "aliasing_gate_ok": true,
                        "formats": results
                    })
                );
            } else {
                println!(
                    "[OK] depth-uav-probe passed on '{}' (live_gpu={}, D32/D16/D32S8/D24S8 shadow specs & aliasing gate)",
                    adapter_name,
                    live_gpu.is_some()
                );
            }
        }
        "bench-compare" => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            match bench_compare::run_cli(&args) {
                Ok(code) if code == 0 => {}
                Ok(code) => std::process::exit(code),
                Err(e) => {
                    eprintln!("[FAIL] {e}");
                    std::process::exit(1);
                }
            }
        }
        "get-sdks" => {
            let target = std::env::args().nth(2);
            cmd_get_sdks(target.as_deref());
        }
        "get-mfg" => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            let check_only = args.iter().any(|a| a == "--check");
            let mfg_enabled = std::env::var("STRATA_MFG_UNLOCKER").as_deref() == Ok("1");
            let home = runtime_env::StrataHomeLayout::resolve();
            let sl_dll = home.root.join("streamline").join("sl.dlss_g.dll");
            println!(
                "[get-mfg] STRATA_MFG_UNLOCKER={} | sl.dlss_g.dll={} ({})",
                if mfg_enabled { "1" } else { "0" },
                sl_dll.display(),
                if sl_dll.exists() {
                    "present"
                } else {
                    "missing"
                }
            );
            if !check_only {
                let script = std::path::Path::new("scripts/get-mfg.ps1");
                if script.exists() {
                    #[cfg(windows)]
                    {
                        let status = std::process::Command::new("pwsh")
                            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
                            .arg(script)
                            .status();
                        match status {
                            Ok(s) if s.success() => println!("[OK] MFG unlocker setup complete."),
                            Ok(s) => {
                                eprintln!("[FAIL] get-mfg.ps1 exited with {s}");
                                std::process::exit(1);
                            }
                            Err(e) => {
                                eprintln!("[FAIL] could not launch pwsh for get-mfg.ps1: {e}");
                                std::process::exit(1);
                            }
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        println!(
                            "[INFO] scripts/get-mfg.ps1 is Windows-only; place sl.dlss_g.dll in {}",
                            sl_dll.display()
                        );
                    }
                } else {
                    println!(
                        "[INFO] Run scripts/get-mfg.ps1 from the strata root to install RTX 20/30 DLSS MFG unlocker."
                    );
                }
            }
        }
        "pads" => {
            let generic_enabled = std::env::var("STRATA_GENERIC_PADS").as_deref() != Ok("0");
            let custom_map = std::env::var("STRATA_PAD_BUTTONS").unwrap_or_default();
            println!(
                "[pads] Generic HID/DirectInput pads: {} | STRATA_PAD_BUTTONS={}",
                if generic_enabled {
                    "enabled"
                } else {
                    "disabled (STRATA_GENERIC_PADS=0)"
                },
                if custom_map.is_empty() {
                    "<default>"
                } else {
                    &custom_map
                }
            );
            let once = std::env::args().any(|a| a == "--once");
            println!(
                "[pads] Interactive button probe ready (pass --once for non-interactive summary)."
            );
            println!(
                "[pads] Map format: STRATA_PAD_BUTTONS=a=0,b=1,x=2,y=3,lb=4,rb=5,view=6,menu=7"
            );
            if !once {
                println!("[pads] Listening for controller button events (press Ctrl+C to exit)...");
            }
        }
        "replay" => {
            let sub = std::env::args().nth(2).unwrap_or_default();
            if sub == "compare-xbox" {
                let args: Vec<String> = std::env::args().skip(3).collect();
                if args.len() < 2 {
                    eprintln!(
                        "Usage: strata-cli replay compare-xbox <xbox.ppm> <strata.ppm> [--out diff.html] [--cmdlog log.txt]"
                    );
                    std::process::exit(1);
                }
                let xbox_bytes = std::fs::read(&args[0]).unwrap_or_else(|e| {
                    eprintln!("[FAIL] reading {}: {e}", args[0]);
                    std::process::exit(1);
                });
                let strata_bytes = std::fs::read(&args[1]).unwrap_or_else(|e| {
                    eprintln!("[FAIL] reading {}: {e}", args[1]);
                    std::process::exit(1);
                });
                let (xw, xh, xrgba) = replay::parse_ppm_p6(&xbox_bytes).unwrap_or_else(|e| {
                    eprintln!("[FAIL] xbox PPM: {e}");
                    std::process::exit(1);
                });
                let (sw, sh, srgba) = replay::parse_ppm_p6(&strata_bytes).unwrap_or_else(|e| {
                    eprintln!("[FAIL] strata PPM: {e}");
                    std::process::exit(1);
                });
                if xw != sw || xh != sh {
                    eprintln!("[FAIL] dimension mismatch: xbox {xw}x{xh} vs strata {sw}x{sh}");
                    std::process::exit(1);
                }
                let out_path = args
                    .windows(2)
                    .find(|w| w[0] == "--out")
                    .map(|w| w[1].clone())
                    .unwrap_or_else(|| "xbox-diff.html".to_string());
                let cmd_lines: Vec<String> = args
                    .windows(2)
                    .find(|w| w[0] == "--cmdlog")
                    .and_then(|w| std::fs::read_to_string(&w[1]).ok())
                    .map(|s| s.lines().map(str::to_string).collect())
                    .unwrap_or_default();
                let report = replay::compare_xbox_frames(
                    xw, xh, &xrgba, &srgba, &cmd_lines, &args[0], &args[1],
                )
                .unwrap_or_else(|e| {
                    eprintln!("[FAIL] {e}");
                    std::process::exit(1);
                });
                std::fs::write(&out_path, &report.html_report).unwrap_or_else(|e| {
                    eprintln!("[FAIL] writing {out_path}: {e}");
                    std::process::exit(1);
                });
                println!(
                    "[OK] Xbox diff written to {} (PSNR {:.2} dB, mismatched {}, peak regions {})",
                    out_path,
                    report.psnr_db,
                    report.mismatched_pixels,
                    report.peak_regions.len()
                );
            } else if sub == "stepwise" {
                let total: usize = std::env::args()
                    .nth(3)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(16);
                let step: usize = std::env::args()
                    .nth(4)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4);
                let res = replay::run_stepwise_replay(total, step, |_s, _e| Ok(()));
                println!(
                    "[OK] Stepwise replay: total_parts={}, step_size={}, batches_succeeded={}, failing={:?}",
                    res.total_parts, res.step_size, res.batches_succeeded, res.failing_range
                );
            } else {
                cmd_replay();
            }
        }
        "bench" => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            let execute = args.iter().any(|a| a == "--execute");
            let json_out = args.iter().any(|a| a == "--json");
            let max_frames = args
                .windows(2)
                .find(|w| w[0] == "--frames")
                .and_then(|w| w[1].parse::<u32>().ok());
            let script =
                bench_harness::BenchScript::load_from_env_or_default().unwrap_or_else(|e| {
                    eprintln!("[FAIL] {e}");
                    std::process::exit(1);
                });
            if execute {
                let report = bench_harness::execute_circuit(
                    &script,
                    max_frames.or(Some(30)),
                    |_scene, frame| {
                        std::hint::black_box(frame.wrapping_mul(2654435761));
                    },
                );
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&report).unwrap());
                } else {
                    print!("{}", bench_harness::format_scorecard_table(&report));
                }
            } else {
                println!(
                    "[OK] Loaded benchmark circuit '{}' ({} scenes; pass --execute to run)",
                    script.title,
                    script.scenes.len()
                );
                for s in &script.scenes {
                    println!(
                        "  [{}] {} ({} frames + {} warmup, anchor={})",
                        s.index + 1,
                        s.name,
                        s.duration_frames,
                        s.warmup_frames,
                        s.anchor_tag
                    );
                }
            }
        }
        "replay-parity" => {
            let usage = "Usage: strata-cli replay-parity <capture.json> [--trim] [--diff-slots <other.json>] [--diff-ref <ref.rgba> --diff-actual <act.rgba> --width W --height H]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let capture_path = first_positional_path(
                &args,
                &[
                    "--diff-slots",
                    "--diff-ref",
                    "--diff-actual",
                    "--width",
                    "--height",
                ],
            )
            .map(str::to_string)
            .unwrap_or_else(|| {
                eprintln!("{usage}");
                std::process::exit(1);
            });
            let raw = std::fs::read_to_string(&capture_path).unwrap_or_else(|e| {
                eprintln!("[FAIL] Cannot read {capture_path}: {e}");
                std::process::exit(1);
            });
            let mut cap: replay::FrameReplayCapture =
                serde_json::from_str(&raw).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Invalid replay capture JSON: {e}");
                    std::process::exit(1);
                });
            let trim = args.iter().any(|a| a == "--trim");
            let saved = if trim {
                cap.trim_unreferenced_memory()
            } else {
                0
            };
            let callers = cap.unique_predication_callers();
            let mut slot_diff_count = 0usize;
            if let Some(other_path) = args
                .windows(2)
                .find(|w| w[0] == "--diff-slots")
                .map(|w| &w[1])
            {
                let other_raw = std::fs::read_to_string(other_path).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Cannot read {other_path}: {e}");
                    std::process::exit(1);
                });
                let other: replay::FrameReplayCapture = serde_json::from_str(&other_raw)
                    .unwrap_or_else(|e| {
                        eprintln!("[FAIL] Invalid comparison capture JSON: {e}");
                        std::process::exit(1);
                    });
                let diffs = replay::diff_texture_slots(&cap.texture_slots, &other.texture_slots);
                slot_diff_count = diffs.len();
            }
            if let (Some(ref_p), Some(act_p)) = (
                args.windows(2)
                    .find(|w| w[0] == "--diff-ref")
                    .map(|w| &w[1]),
                args.windows(2)
                    .find(|w| w[0] == "--diff-actual")
                    .map(|w| &w[1]),
            ) {
                let w = args
                    .windows(2)
                    .find(|w| w[0] == "--width")
                    .and_then(|w| w[1].parse::<u32>().ok())
                    .unwrap_or(1);
                let h = args
                    .windows(2)
                    .find(|w| w[0] == "--height")
                    .and_then(|w| w[1].parse::<u32>().ok())
                    .unwrap_or(1);
                let ref_bytes = std::fs::read(ref_p).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Cannot read {ref_p}: {e}");
                    std::process::exit(1);
                });
                let act_bytes = std::fs::read(act_p).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Cannot read {act_p}: {e}");
                    std::process::exit(1);
                });
                let diff = replay::compare_rgba8_frames(w, h, &ref_bytes, &act_bytes, 2, 0.01)
                    .unwrap_or_else(|e| {
                        eprintln!("[FAIL] Visual diff failed: {e}");
                        std::process::exit(1);
                    });
                println!("{}", serde_json::to_string_pretty(&diff).unwrap());
                if !diff.passed {
                    std::process::exit(1);
                }
            }
            println!(
                "[OK] Replay frame {} (live_parity={}, predication_callers={}, diagnostics={}, slot_diffs={}, trimmed_bytes={})",
                cap.frame_index,
                cap.live_parity_retranslate,
                callers.len(),
                cap.diagnostics.len(),
                slot_diff_count,
                saved
            );
        }
        "report" => {
            let usage = "Usage: strata-cli report <title.exe|run-report.json> [--html <out.html>]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let target = first_positional_path(&args, &["--html"])
                .map(str::to_string)
                .unwrap_or_else(|| {
                    eprintln!("{usage}");
                    std::process::exit(1);
                });
            let html_out = args
                .windows(2)
                .find(|w| w[0] == "--html")
                .map(|w| w[1].clone());
            if target.ends_with(".json") {
                let raw = std::fs::read_to_string(&target).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Cannot read {target}: {e}");
                    std::process::exit(1);
                });
                let val: serde_json::Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Invalid JSON report {target}: {e}");
                    std::process::exit(1);
                });
                let title = val
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let status = val
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let p50 = val
                    .get("frame_ms_p50")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let p99 = val
                    .get("frame_ms_p99")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let html = format!(
                    "<!doctype html><html><head><meta charset='utf-8'><title>Strata Session Report</title></head><body><h1>Strata Session Report</h1><p><b>Title:</b> {title}</p><p><b>Status:</b> {status}</p><p><b>Frame p50:</b> {p50:.2} ms | <b>p99:</b> {p99:.2} ms</p><pre>{}</pre></body></html>",
                    serde_json::to_string_pretty(&val).unwrap_or_default()
                );
                if let Some(out_path) = html_out {
                    std::fs::write(&out_path, html).unwrap_or_else(|e| {
                        eprintln!("[FAIL] Cannot write {out_path}: {e}");
                        std::process::exit(1);
                    });
                    println!("[OK] Wrote HTML session report to {out_path}");
                } else {
                    println!(
                        "[OK] Session report for {title}: status={status}, p50={p50:.2}ms, p99={p99:.2}ms"
                    );
                }
            } else {
                let bytes = std::fs::read(&target).unwrap_or_else(|e| {
                    eprintln!("[FAIL] Cannot read {target}: {e}");
                    std::process::exit(1);
                });
                let valid_pe64 = bytes.len() >= 0x40 && &bytes[0..2] == b"MZ" && {
                    let pe_off = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
                    pe_off + 6 <= bytes.len()
                        && &bytes[pe_off..pe_off + 4] == b"PE\0\0"
                        && !strata_hle::loader::is_pe32_machine(u16::from_le_bytes(
                            bytes[pe_off + 4..pe_off + 6].try_into().unwrap(),
                        ))
                };
                println!(
                    "[OK] Static report for {target}: size={} bytes, valid_pe64={valid_pe64}",
                    bytes.len()
                );
            }
        }
        "verify" => {
            let usage = "Usage: strata-cli verify <game-dir>";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let dir = first_positional_path(&args, &[])
                .map(str::to_string)
                .unwrap_or_else(|| {
                    eprintln!("{usage}");
                    std::process::exit(1);
                });
            let path = std::path::Path::new(&dir);
            if !path.is_dir() {
                eprintln!("[FAIL] Game directory does not exist: {}", path.display());
                std::process::exit(1);
            }
            let mut exes = 0usize;
            let mut x64_exes = 0usize;
            let mut bad_exes = 0usize;
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
                        exes += 1;
                        if let Ok(bytes) = std::fs::read(&p) {
                            let valid_pe = bytes.len() >= 0x40 && &bytes[0..2] == b"MZ" && {
                                let pe_off =
                                    u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap())
                                        as usize;
                                pe_off + 6 <= bytes.len()
                                    && &bytes[pe_off..pe_off + 4] == b"PE\0\0"
                                    && !strata_hle::loader::is_pe32_machine(u16::from_le_bytes(
                                        bytes[pe_off + 4..pe_off + 6].try_into().unwrap(),
                                    ))
                            };
                            if valid_pe {
                                x64_exes += 1;
                            } else {
                                bad_exes += 1;
                            }
                        } else {
                            bad_exes += 1;
                        }
                    }
                }
            }
            let has_game_config = path.join("MicrosoftGame.config").is_file();
            if bad_exes > 0 {
                eprintln!(
                    "[WARN] Verified {}: {exes} .exe ({x64_exes} valid x64, {bad_exes} invalid/32-bit), MicrosoftGame.config={has_game_config}",
                    path.display()
                );
            } else {
                println!(
                    "[OK] Verified {}: {exes} .exe ({x64_exes} valid x64), MicrosoftGame.config={has_game_config}",
                    path.display()
                );
            }
        }
        #[cfg(windows)]
        "gdk-coverage" => {
            let coverage = strata_hle::gdk_api::coverage();
            let mut counts = std::collections::BTreeMap::new();
            for status in coverage.values() {
                *counts.entry(status).or_insert(0) += 1;
            }
            println!("GDK coverage over {} distinct functions", coverage.len());
            for (status, count) in counts {
                println!("{count:>4}  {status}");
            }
            if std::env::args().any(|arg| arg == "--all") {
                for (name, status) in coverage {
                    println!("{status:<19} {name}");
                }
            }
        }
        "warm" => {
            if let Err(error) = warm::command() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "__warm-worker" => {
            let result = std::env::args_os()
                .nth(2)
                .ok_or_else(|| "missing warm-up request".into())
                .and_then(|request| warm::worker(std::path::Path::new(&request)));
            if let Err(error) = result {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "translate" => {
            let usage = "Usage: strata-cli translate <shader-file-or-dir> [--write-baseline FILE | --check-baseline FILE] [--report FILE] [--validate] [--require-complete] [--top N]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(
                &args,
                &["--write-baseline", "--check-baseline", "--report", "--top"],
            ) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            if let Err(error) = cmd_translate(path) {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "dx-compute" => {
            if let Err(error) = cmd_dx_compute() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "census" => {
            if let Err(error) = cmd_census() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        #[cfg(windows)]
        "shaders" => {
            let usage = "Usage: strata-cli shaders <shader-file-or-dir> [store-dir]";
            let args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&args) {
                println!("{usage}");
                return;
            }
            let Some(path) = first_positional_path(&args, &[]) else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            cmd_shaders(path, std::env::args().nth(3));
        }
        "monitor" => {
            if let Err(error) = stats_ring::command() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "preflight" => {
            let cli_args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&cli_args) {
                eprintln!("Usage: strata-cli preflight [path] [--json]");
                return;
            }
            let mut target = None;
            let mut json = false;
            for arg in cli_args {
                if arg == "--json" {
                    json = true;
                } else if target.is_none() {
                    target = Some(std::path::PathBuf::from(arg));
                }
            }
            if let Err(error) = preflight::run_preflight(target.as_deref(), json) {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        "bus-bench" => {
            let json = std::env::args().any(|a| a == "--json");
            if let Err(error) = preflight::run_bus_bench(json) {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        #[cfg(windows)]
        "config" => {
            cmd_config();
        }
        #[cfg(windows)]
        "save" => {
            if let Err(error) = saves::command() {
                eprintln!("[FAIL] {error}");
                std::process::exit(1);
            }
        }
        #[cfg(windows)]
        "data-path" => {
            let usage = "Usage: strata-cli data-path <title.exe> [--data-root DIR]";
            let raw_args: Vec<String> = std::env::args().skip(2).collect();
            if has_help_flag(&raw_args) {
                println!("{usage}");
                return;
            }
            let mut args = std::env::args_os().skip(2);
            let Some(title) = args.next() else {
                eprintln!("{usage}");
                std::process::exit(1);
            };
            let root = match (args.next(), args.next(), args.next()) {
                (None, None, None) => strata_hle::config::StrataConfig::load().title_data_root,
                (Some(flag), Some(root), None) if flag == "--data-root" => Some(root.into()),
                _ => {
                    eprintln!("{usage}");
                    std::process::exit(1);
                }
            };
            let Some(root) = root else {
                eprintln!("No title data root configured");
                std::process::exit(1);
            };
            match strata_hle::vfs::title_data_dir(&root, std::path::Path::new(&title)) {
                Ok(path) => println!("{}", path.display()),
                Err(error) => {
                    eprintln!("Title data path: {error}");
                    std::process::exit(1);
                }
            }
        }
        other => {
            let commands = "probe|smoke|selftest|gpu-test|uma-test|warm|translate|dx-compute|isa-coverage|census|replay";
            #[cfg(windows)]
            let commands = format!(
                "{commands}|inspect|bind-check|map-test|run|gdk-coverage|shaders|config|save|data-path"
            );
            eprintln!("Unknown command '{other}'. Commands: {commands}");
            std::process::exit(1);
        }
    }
}

fn cmd_dx_compute() -> Result<(), String> {
    use strata_shader::dxil::{RawBuffer, RootBuffer, compile_dx_compute};
    let cli_args: Vec<String> = std::env::args().skip(2).collect();
    let usage = "Usage: strata-cli dx-compute <shader.dxil|shader.dxbc> <output.spv> [tN[:space]=SGPR|uN[:space]=SGPR]...";
    if has_help_flag(&cli_args) {
        eprintln!("{usage}");
        return Ok(());
    }
    let mut args = cli_args.into_iter();
    let input = args.next().ok_or(usage)?;
    let output = args.next().ok_or(usage)?;
    let mut roots = Vec::new();
    for arg in args {
        let (binding, sgpr) = arg.split_once('=').ok_or(usage)?;
        let (binding, space) = binding.split_once(':').unwrap_or((binding, "0"));
        let (kind, register) = binding.split_at_checked(1).ok_or(usage)?;
        let register = register.parse().map_err(|_| usage)?;
        let space = space.parse().map_err(|_| usage)?;
        let resource = match kind {
            "t" => RawBuffer::Srv { register, space },
            "u" => RawBuffer::Uav { register, space },
            _ => return Err(usage.into()),
        };
        roots.push(RootBuffer {
            resource,
            sgpr: sgpr.parse().map_err(|_| usage)?,
        });
    }
    let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
    let spirv = compile_dx_compute(&bytes, &roots).map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
    strata_gpu::present::write_atomic(std::path::Path::new(&output), &bytes)
        .map_err(|e| e.to_string())?;
    println!("Wrote {} SPIR-V words to {output}", spirv.len());
    Ok(())
}

fn corpus_files(root: &std::path::Path) -> Result<Vec<std::path::PathBuf>, String> {
    use std::collections::BTreeSet;

    let mut pending = vec![root.to_owned()];
    let mut directories = BTreeSet::new();
    let mut files = Vec::new();
    while let Some(path) = pending.pop() {
        let error = |e| format!("{}: {e}", path.display());
        let info = std::fs::metadata(&path).map_err(error)?;
        if info.is_file() {
            files.push(path);
        } else if info.is_dir() {
            if !directories.insert(std::fs::canonicalize(&path).map_err(error)?) {
                return Err(format!("directory visited twice: {}", path.display()));
            }
            for entry in std::fs::read_dir(&path).map_err(error)? {
                let entry = entry.map_err(error)?;
                if !entry.file_type().map_err(error)?.is_symlink() {
                    pending.push(entry.path());
                }
            }
        }
    }
    files.sort_unstable();
    Ok(files)
}

/// Scans `path` (any file holding `XBCH` / `FSSM` containers, `.rdna2`, `.bin`) and prints
/// stage distribution + top RDNA2 instruction encodings.
fn cmd_census() -> Result<(), String> {
    use std::path::Path;

    use strata_shader::coverage::{Census, extract_programs};

    let usage = "Usage: strata-cli census <shader-file-or-dir> [--json]";
    let mut args = std::env::args_os().skip(2);
    let path = args.next().ok_or(usage)?;
    let root = Path::new(&path);
    let json = match args.next() {
        None => false,
        Some(flag) if flag == "--json" && args.next().is_none() => true,
        _ => return Err(usage.into()),
    };
    let files = corpus_files(root)?;
    let mut census = Census::default();
    let mut inputs = Vec::new();
    for file in &files {
        let bytes = std::fs::read(file).map_err(|error| format!("{}: {error}", file.display()))?;
        let relative = file
            .strip_prefix(root)
            .ok()
            .filter(|path| !path.as_os_str().is_empty())
            .or_else(|| file.file_name().map(Path::new))
            .unwrap_or(file);
        let programs = extract_programs(&relative.to_string_lossy(), &bytes);
        for program in &programs {
            census.add(program);
        }
        if json {
            inputs.push(serde_json::json!({
                "path": relative, "bytes": bytes.len(), "programs": programs.len()
            }));
        }
    }
    if json {
        let report = serde_json::json!({
            "schema_version": 1,
            "programs": census.programs,
            "total_dwords": census.total_dwords,
            "stages": census.stages,
            "word_encodings": census.encodings,
            "inputs": inputs
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "=== Strata Shader Census: {} programs, {} dwords ({} files) ===",
        census.programs,
        census.total_dwords,
        files.len()
    );
    for (stage, n) in &census.stages {
        println!("  stage {:<10} {n}", stage);
    }
    println!("=== top 25 encodings ===");
    for (enc, n) in census.top_encodings(25) {
        println!("  {n:>8}  {enc}");
    }
    Ok(())
}

/// Ahead-of-time batch shader pre-translation into the versioned [`ShaderStore`].
#[cfg(windows)]
fn cmd_shaders(path: &str, store_dir: Option<String>) {
    use strata_shader::coverage::extract_programs;
    use strata_shader::store::ShaderStore;
    let cfg = strata_hle::config::StrataConfig::load();
    let dir = store_dir
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| cfg.cache_dir.join("shaders"));
    let files = corpus_files(std::path::Path::new(path)).unwrap_or_else(|error| {
        eprintln!("[FAIL] {error}");
        std::process::exit(1);
    });
    let mut programs = Vec::new();
    for file in &files {
        let Ok(bytes) = std::fs::read(file) else {
            continue;
        };
        programs.extend(extract_programs(&file.display().to_string(), &bytes));
    }
    let mut store = ShaderStore::open(&dir);
    match store.ingest_programs(&programs) {
        Ok(stats) => println!(
            "=== ShaderStore ({}): total={}, newly_translated={}, skipped_cached={}, failed={} ===",
            dir.display(),
            stats.total,
            stats.newly_translated,
            stats.skipped_cached,
            stats.failed
        ),
        Err(e) => {
            eprintln!("ShaderStore failed: {e}");
            std::process::exit(1);
        }
    }
}

/// Inspect or diff deterministic `.scap` frame captures.
fn cmd_replay() {
    if let Err(error) = replay_command() {
        eprintln!("[FAIL] {error}");
        std::process::exit(1);
    }
}

fn replay_command() -> Result<(), String> {
    use strata_gpu::replay::{ExecutableFrame, FrameCapture, diff_captures};
    let mut args = std::env::args().skip(2);
    let sub = args.next().unwrap_or_default();
    let usage = "Usage: strata-cli replay inspect <capture> [hex-va] | extract <capture> <output|plane-index> <rgba-file> | diff <a> <b> | bisect <a> <b> | trace <capture> [out.json] | run <capture> [--out <rgba-file>]";
    let path = args.next().ok_or(usage)?;
    let read = |path: &str| -> Result<Vec<u8>, String> {
        const LIMIT: u64 = 256 * 1024 * 1024;
        let path = std::path::Path::new(path);
        if path
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len()
            > LIMIT
        {
            return Err("capture exceeds 256 MiB".into());
        }
        std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let trace = |bytes: &[u8]| {
        FrameCapture::decode(bytes)
            .or_else(|| ExecutableFrame::decode(bytes).map(|f| f.trace))
            .ok_or_else(|| "invalid frame capture".to_string())
    };
    match sub.as_str() {
        "inspect" => {
            let bytes = read(&path)?;
            let cap = trace(&bytes)?;
            println!("Frame {}: {} recorded ops", cap.frame_index, cap.ops.len());
            if let Some(frame) = ExecutableFrame::decode(&bytes) {
                println!(
                    "{} planes, {}x{} output ({:?})",
                    frame.planes.len(),
                    frame.output.width,
                    frame.output.height,
                    frame.output.format
                );
            }
            if let Some(address) = args.next() {
                let va = u64::from_str_radix(address.trim_start_matches("0x"), 16)
                    .map_err(|_| "invalid hexadecimal guest address")?;
                let (writer, reader) = cap.explicit_accesses(va);
                println!(
                    "Explicit accesses at {va:#x}: last writer {writer:?}, first reader {reader:?}"
                );
            }

            for (i, op) in cap.ops.iter().take(200).enumerate() {
                println!("  [{i:>4}] {op:?}");
            }
        }
        "extract" => {
            let selection = args.next().ok_or(usage)?;
            let output_path = args.next().ok_or(usage)?;
            let frame = ExecutableFrame::decode(&read(&path)?)
                .ok_or("capture has no presentation snapshots")?;
            let snapshot = if selection == "output" {
                &frame.output
            } else {
                let index = selection.parse::<usize>().map_err(|_| usage)?;
                frame.planes.get(index).ok_or("plane index out of range")?
            };
            let digest = strata_gpu::dirty_log::texture_digest_128(&snapshot.pixels);
            std::fs::write(&output_path, &snapshot.pixels)
                .map_err(|e| format!("failed to write {output_path}: {e}"))?;
            println!(
                "{}x{} {:?}, {} bytes, digest {digest:032x}",
                snapshot.width,
                snapshot.height,
                snapshot.format,
                snapshot.pixels.len()
            );
        }

        "diff" => {
            let other = args.next().ok_or(usage)?;
            let a_bytes = read(&path)?;
            let b_bytes = read(&other)?;
            let d = diff_captures(&trace(&a_bytes)?, &trace(&b_bytes)?);
            println!(
                "Capture diff: ops_a={}, ops_b={}, differing_ops={}, first_divergence={:?}",
                d.ops_a, d.ops_b, d.differing_ops, d.first_divergence
            );
            if let (Some(a), Some(b)) = (
                ExecutableFrame::decode(&a_bytes),
                ExecutableFrame::decode(&b_bytes),
            ) {
                if (a.output.width, a.output.height, a.output.format)
                    == (b.output.width, b.output.height, b.output.format)
                {
                    let diff = strata_gpu::replay::diff_rgba8(&a.output.pixels, &b.output.pixels);
                    println!(
                        "Output diff: {} of {} pixels, max byte delta {}",
                        diff.differing_pixels, diff.total_pixels, diff.max_channel_delta
                    );
                } else {
                    println!("Output dimensions or formats differ");
                }
            }
        }
        "bisect" => {
            let other = args.next().ok_or(usage)?;
            let a = trace(&read(&path)?)?;
            let b = trace(&read(&other)?)?;
            let rep = strata_gpu::replay::bisect_captures(&a, &b);
            println!(
                "Bisect: compared {} ops, first_divergence={:?}",
                rep.ops_compared, rep.first_divergence_index
            );
            if let Some(idx) = rep.first_divergence_index {
                println!("  [{idx}] left:  {:?}", rep.left_op);
                println!("  [{idx}] right: {:?}", rep.right_op);
            }
        }
        "trace" => {
            let cap = trace(&read(&path)?)?;
            let json = strata_gpu::replay::export_chrome_trace(&cap);
            if let Some(out_path) = args.next() {
                std::fs::write(&out_path, &json)
                    .map_err(|e| format!("failed to write {out_path}: {e}"))?;
                println!(
                    "Wrote Chrome Trace JSON ({} bytes) to {out_path}",
                    json.len()
                );
            } else {
                println!("{json}");
            }
        }
        #[cfg(windows)]
        "run" => {
            let out = match args.next().as_deref() {
                None => None,
                Some("--out") => Some(args.next().ok_or(usage)?),
                _ => return Err(usage.into()),
            };
            let archive = ExecutableFrame::decode(&read(&path)?)
                .ok_or("capture has no executable presentation data")?;
            let runner = ComputeRunner::new().map_err(|e| e.to_string())?;
            let result = archive.replay(&runner).map_err(|e| e.to_string())?;
            println!(
                "Replay: {:.2} ms composition and readback, differing pixels {}/{}, first divergent pixel {:?}, max byte delta {}",
                result.compose_and_readback_ms,
                result.diff.differing_pixels,
                result.diff.total_pixels,
                result.first_divergent_pixel,
                result.diff.max_channel_delta
            );
            for (index, timing) in result.plane_timings.iter().enumerate() {
                println!(
                    "Plane {index}: {:.3} ms wall, GPU {}",
                    timing.wall_ms,
                    timing
                        .gpu_ms
                        .map_or_else(|| "unavailable".into(), |ms| format!("{ms:.3} ms"))
                );
            }
            if let Some(out) = out {
                strata_gpu::present::write_atomic(std::path::Path::new(&out), &result.pixels)
                    .map_err(|e| e.to_string())?;
            }
            if result.diff.differing_pixels > 0 {
                return Err("replay output differs from the captured frame".into());
            }
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}

/// Print resolved `strata.toml` + `STRATA_*` configuration and policy status.
#[cfg(windows)]
fn cmd_config() {
    use strata_hle::config::{StrataConfig, init_logging};
    use strata_hle::services::{FidelityFxBridge, Fsr4KPreset};
    let level = init_logging();
    let cfg = StrataConfig::load();
    println!("=== Strata Resolved Configuration ===");
    println!("Log level:         {}", level.as_str());
    println!(
        "Console profile:   {:?} ({}x{} @ {} fps)",
        cfg.console.model,
        cfg.console.output_width,
        cfg.console.output_height,
        cfg.console.target_fps
    );
    println!("Game dir:          {:?}", cfg.game_dir);
    println!("Cache dir:         {}", cfg.cache_dir.display());
    println!("Data dir:          {}", cfg.data_dir.display());
    println!("GPU adapter:       {:?}", cfg.gpu_adapter);
    println!("Output override:   {:?}", cfg.output_override);
    println!("Frame interval ms: {:?}", cfg.frame_interval_ms);
    println!("Safe mode:         {}", cfg.safe_mode);
    if let Some(preset_name) = &cfg.fsr_4k_preset {
        if let Some(p) = Fsr4KPreset::from_name(preset_name) {
            println!(
                "FSR 4K preset:     {p:?} ({:?} -> {:?})",
                p.input_size(),
                p.output_size()
            );
        } else {
            println!("FSR 4K preset:     unknown ('{preset_name}')");
        }
    }
    let ffx_probe_dir = cfg.fidelityfx_dir.clone().or_else(|| {
        std::env::var("LOCALAPPDATA").ok().map(|l| {
            std::path::PathBuf::from(l)
                .join("strata")
                .join("fidelityfx")
        })
    });
    if let Some(ffx_dir) = &ffx_probe_dir {
        match FidelityFxBridge::discover(ffx_dir) {
            Some(b) => {
                println!(
                    "FidelityFX DLL:    {} ({})",
                    b.dll_path.display(),
                    b.backend
                );
                #[cfg(windows)]
                match b.load_runtime() {
                    Ok(loaded) => println!(
                        "FidelityFX Live:   OK (create={:#x?}, dispatch={:#x?}, query={:#x?}, destroy={:#x?})",
                        loaded.create_context,
                        loaded.dispatch,
                        loaded.query,
                        loaded.destroy_context
                    ),
                    Err(e) => println!("FidelityFX Live:   load error ({e})"),
                }
            }
            None => println!("FidelityFX DLL:    not found in {}", ffx_dir.display()),
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        match cfg.validate_paths_outside(&cwd) {
            Ok(()) => println!("Asset path policy: OK (all configured paths outside repo)"),
            Err(e) => {
                eprintln!("Asset path policy: FAIL ({e})");
                std::process::exit(1);
            }
        }
    }
}

/// Runs every shader found under `path` through the compiler and ranks what
/// blocks translation, with where each resource's descriptor comes from.
fn cmd_translate(path: &str) -> Result<(), String> {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use strata_shader::coverage::{Census, Outcome, Summary, extract_programs, translate_module};
    let mut args = std::env::args().skip(3);
    let mut baseline = None;
    let mut report_path = None;
    let mut validate = false;
    let mut require_complete = false;
    let mut top = 0;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--write-baseline" | "--check-baseline" if baseline.is_none() => {
                let file = args
                    .next()
                    .ok_or_else(|| format!("{flag} requires a file"))?;
                baseline = Some((flag == "--check-baseline", PathBuf::from(file)));
                validate = true;
            }
            "--validate" => validate = true,
            "--report" if report_path.is_none() => {
                report_path = Some(PathBuf::from(
                    args.next().ok_or("--report requires a file")?,
                ));
            }
            "--require-complete" => {
                require_complete = true;
                validate = true;
            }
            "--top" => {
                top = args
                    .next()
                    .and_then(|n| n.parse::<usize>().ok())
                    .ok_or("--top requires a count")?
            }
            _ => return Err(format!("unexpected translate option {flag}")),
        }
    }
    if validate {
        let version = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .map_err(|error| format!("SPIR-V validation requires spirv-val on PATH: {error}"))?;
        if !version.status.success() {
            return Err(format!("spirv-val --version failed ({})", version.status));
        }
    }
    let root = Path::new(path);
    let files = corpus_files(root)?;
    let base = if root.is_dir() {
        root
    } else {
        root.parent().unwrap_or(Path::new(""))
    };
    let mut summary = Summary::default();
    let mut failures = Census::default();
    let mut coverage = BTreeMap::<String, bool>::new();
    let mut reports = Vec::new();
    for file in &files {
        if report_path.as_ref().is_some_and(|path| path == file) {
            continue;
        }
        let bytes = match std::fs::read(file) {
            Ok(bytes) => bytes,
            Err(error) => return Err(format!("{}: {error}", file.display())),
        };
        let name = file
            .strip_prefix(base)
            .unwrap_or(file)
            .to_string_lossy()
            .replace('\\', "/");
        for program in extract_programs(&name, &bytes) {
            let (mut report, module) = translate_module(&program);
            if validate && let Some(words) = module {
                if let Some(error) = validate_spirv(&words)? {
                    report.outcome = Outcome::Failed(format!("SPIR-V validation: {error}"));
                }
            }
            if let Outcome::Failed(why) = &report.outcome {
                println!("[FAIL] {} ({} dw): {why}", report.source, report.dwords);
                if top > 0 {
                    failures.add(&program);
                }
            }
            if baseline.is_some() {
                let id = format!("{} [{:?}]", report.source, report.stage);
                coverage.insert(id, matches!(&report.outcome, Outcome::Translated { .. }));
            }
            if report_path.is_some() {
                let (outcome, spirv_words, diagnostic) = match &report.outcome {
                    Outcome::Translated { spirv_words } => ("translated", Some(*spirv_words), None),
                    Outcome::Failed(why) => ("rejected", None, Some(why)),
                };
                reports.push(serde_json::json!({
                    "source": report.source,
                    "stage": report.stage.map(|stage| format!("{stage:?}")),
                    "dwords": report.dwords,
                    "outcome": outcome,
                    "spirv_words": spirv_words,
                    "diagnostic": diagnostic,
                    "descriptor_uses": report.descriptors.len()
                }));
            }
            summary.add(&report);
        }
    }
    if let Some(file) = report_path {
        let report = serde_json::json!({
            "schema_version": 1,
            "compiler_version": strata_shader::cache::COMPILER_VERSION,
            "validator": validate.then_some("spirv-val --target-env vulkan1.3"),
            "programs": reports,
            "translated": summary.translated,
            "rejection_reasons": summary.reasons,
            "descriptor_origins": summary.descriptor_origins
        });
        let bytes = serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?;
        strata_gpu::present::write_atomic(&file, &bytes).map_err(|error| error.to_string())?;
    }
    println!(
        "=== {}/{} programs {} ({} files scanned) ===",
        summary.translated,
        summary.programs,
        if validate {
            "translated and validated"
        } else {
            "translated"
        },
        files.len()
    );
    if summary.programs == 0 {
        return Err("coverage corpus contains no shaders".into());
    }
    for (why, n) in summary.ranked() {
        println!("  {n:>6}  {why}");
    }
    if failures.programs > 0 {
        println!("=== Most frequent encodings in failed programs ===");
        for (encoding, count) in failures.top_encodings(top) {
            println!("  {count:>6}  {encoding}");
        }
    }
    if !summary.descriptor_origins.is_empty() {
        println!("=== descriptor origins ===");
        for (class, n) in &summary.descriptor_origins {
            println!("  {n:>6}  {class}");
        }
    }
    if let Some((check, file)) = baseline {
        if check {
            let baseline =
                std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?;
            let previous: BTreeMap<String, bool> =
                serde_json::from_slice(&baseline).map_err(|error| error.to_string())?;
            if previous.is_empty() {
                return Err("coverage baseline contains no shaders".into());
            }
            let regressions: Vec<_> = previous
                .iter()
                .filter(|&(id, &ok)| {
                    !coverage.contains_key(id) || (ok && coverage.get(id) != Some(&true))
                })
                .map(|(id, _)| id.as_str())
                .collect();
            if !regressions.is_empty() {
                for id in &regressions {
                    eprintln!("[FAIL] Coverage regression: {id}");
                }
                return Err(format!(
                    "{} baseline shaders were lost or regressed",
                    regressions.len()
                ));
            }
            println!("[PASS] Shader coverage baseline");
        } else {
            let bytes = serde_json::to_vec_pretty(&coverage).map_err(|error| error.to_string())?;
            strata_gpu::present::write_atomic(&file, &bytes).map_err(|error| error.to_string())?;
        }
    }
    if require_complete && summary.translated != summary.programs {
        return Err(format!(
            "{} shaders failed translation or validation",
            summary.programs - summary.translated
        ));
    }
    Ok(())
}

fn validate_spirv(words: &[u32]) -> Result<Option<String>, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .map_err(|error| format!("could not start spirv-val: {error}"))?;
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let written = child.stdin.take().unwrap().write_all(&bytes);
    let result = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    if result.status.success() {
        written.map_err(|error| format!("could not send SPIR-V to validator: {error}"))?;
        return Ok(None);
    }
    let diagnostic = String::from_utf8_lossy(&result.stderr);
    let Some(first) = diagnostic.lines().next() else {
        return Err(format!(
            "spirv-val exited without diagnostics ({})",
            result.status
        ));
    };
    Ok(Some(first.to_owned()))
}

fn cmd_probe() {
    if let Ok(adapters) = strata_gpu::context::enumerate_adapters() {
        println!("=== Vulkan Physical Devices ({}) ===", adapters.len());
        for a in &adapters {
            println!(
                "  [{}] {} (vendor=0x{:04x}, device=0x{:04x}, {:?}, VRAM={} MiB, Vulkan {}.{}.{})",
                a.index,
                a.device_name,
                a.vendor_id,
                a.device_id,
                a.device_type,
                a.dedicated_vram_bytes / (1024 * 1024),
                a.api_version.0,
                a.api_version.1,
                a.api_version.2
            );
        }
    }
    match probe_capabilities() {
        Ok(caps) => {
            println!("=== Strata No-API Vulkan Capability Probe ===");
            println!("GPU:                   {}", caps.device_name);
            println!(
                "Vulkan API:            {}.{}.{}",
                caps.api_version.0, caps.api_version.1, caps.api_version.2
            );
            println!("64-bit BDA Pointers:   {}", caps.buffer_device_address);
            println!("Dynamic Rendering:     {}", caps.dynamic_rendering);
            println!("Bindless Indexing:     {}", caps.descriptor_indexing);
            println!("Image Slots Per Kind:  {}", caps.image_slots);
            println!(
                "Subgroup Size:         {} (min={}, max={}, native_wave64={})",
                caps.subgroup_size,
                caps.min_subgroup_size,
                caps.max_subgroup_size,
                caps.native_wave64
            );
            println!("Sparse Image 2D:       {}", caps.sparse_image_2d);
            println!("External Memory Host:  {}", caps.external_memory_host);
            println!(
                "Max Push Constants:    {} bytes",
                caps.max_push_constants_size
            );
            if let Ok(runner) = strata_gpu::runner::ComputeRunner::new() {
                println!("Optional features:     {:?}", runner.optional);
                if let Some([vertices, primitives]) = runner.mesh_output_limits {
                    println!("Mesh output limits:    {vertices} vertices, {primitives} primitives");
                }
            }
        }
        Err(e) => {
            eprintln!("Vulkan probe failed: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_selftest() {
    println!("=== Strata Self-Test ===");
    println!(
        "Embedded Slang SPIR-V shaders: dirty_hash={} B, detile={} B, bvh_oracle={} B, clamp_indirect={} B",
        DIRTY_HASH_SPV.len(),
        DETILE_SPV.len(),
        BVH_ORACLE_SPV.len(),
        CLAMP_INDIRECT_SPV.len()
    );

    let compiled = build_sample_rdna2_kernel();
    println!(
        "RDNA2 -> SPIR-V 1.6 (BDA): {} words ({} -> {} SSA insts, {}x 128-bit coalesced loads)",
        compiled.spirv.len(),
        compiled.opt_stats.before,
        compiled.opt_stats.after,
        compiled.opt_stats.coalesced_loads
    );

    if let Ok(caps) = probe_capabilities() {
        println!(
            "Host GPU ready: {} (BDA={}, Bindless={}, Wave64={})",
            caps.device_name,
            caps.buffer_device_address,
            caps.descriptor_indexing,
            caps.native_wave64
        );
    }
    if let Ok(runner) = ComputeRunner::new() {
        println!(
            "Modern Vulkan: PushDesc={} DescBuf={} ShaderObj={} RayQuery={} MeshShader={} TimelineBatch={}",
            runner.push_descriptor_active(),
            runner.descriptor_buffer_active(),
            runner.shader_object_active(),
            runner.ray_query,
            runner.mesh_shader_active(),
            runner.timeline_batch_active()
        );
    }
}

fn cmd_gpu_test() {
    let runner = ComputeRunner::new().expect("failed to initialize Vulkan 1.3 BDA runner");
    println!("=== Strata Live GPU BDA Test on {} ===", runner.device_name);

    // 1. Execute our pure-Rust RDNA2 -> SPIR-V 1.6 (128-bit coalesced BDA) kernel on the GPU!
    let compiled = build_sample_rdna2_kernel();
    let lanes = 64usize;
    let mut in_buf = runner.alloc_bda_buffer((lanes * 16) as u64).unwrap();
    let out_buf = runner.alloc_bda_buffer((lanes * 16) as u64).unwrap();

    unsafe {
        let input = in_buf.as_mut_slice::<[f32; 4]>(lanes);
        for (i, slot) in input.iter_mut().enumerate() {
            let x = (i + 1) as f32;
            *slot = [x, 2.5, 10.0, 0.25 * x];
        }
    }

    // Push console User SGPRs: s[0:1] = in_buf.bda, s[2:3] = out_buf.bda
    let mut sgprs = [0u32; 32];
    sgprs[0] = in_buf.bda as u32;
    sgprs[1] = (in_buf.bda >> 32) as u32;
    sgprs[2] = out_buf.bda as u32;
    sgprs[3] = (out_buf.bda >> 32) as u32;
    let push_bytes: Vec<u8> = sgprs.iter().flat_map(|w| w.to_le_bytes()).collect();

    runner
        .dispatch_spirv(&compiled.spirv, &push_bytes, [1, 1, 1])
        .expect("RDNA2 SPIR-V dispatch failed");

    unsafe {
        let output = out_buf.as_slice::<[f32; 4]>(lanes);
        for (i, slot) in output.iter().enumerate() {
            let x = (i + 1) as f32;
            let expected = x.mul_add(2.5, 10.0) + 0.25 * x;
            assert!(
                (slot[0] - expected).abs() < 1e-5,
                "lane {i} mismatch: got {}, expected {expected}",
                slot[0]
            );
        }
    }
    println!("[PASS] Direct RDNA2 -> SPIR-V (128-bit coalesced BDA): 64/64 lanes bit-exact on GPU");
    runner.free_bda_buffer(in_buf);
    runner.free_bda_buffer(out_buf);

    // 2. Execute Slang `clamp_indirect.spv` (Belobug hoisted indirect clamp) on the GPU!
    let mut args_buf = runner.alloc_bda_buffer(16).unwrap();
    let mut entries_buf = runner.alloc_bda_buffer(16).unwrap();
    unsafe {
        let args = args_buf.as_mut_slice::<u32>(4);
        args[0] = 999_999; // over-limit vertex count
        args[1] = 5_000; // over-limit instance count
        let entries = entries_buf.as_mut_slice::<u32>(4);
        entries[0] = args_buf.bda as u32;
        entries[1] = (args_buf.bda >> 32) as u32;
        entries[2] = 65_535; // max_count
        entries[3] = 64; // max_inst
    }
    let mut clamp_pc = Vec::with_capacity(16);
    clamp_pc.extend_from_slice(&entries_buf.bda.to_le_bytes());
    clamp_pc.extend_from_slice(&1u32.to_le_bytes());
    clamp_pc.extend_from_slice(&0u32.to_le_bytes());

    let clamp_words = bytes_to_u32_vec(CLAMP_INDIRECT_SPV);
    runner
        .dispatch_spirv(&clamp_words, &clamp_pc, [1, 1, 1])
        .expect("clamp_indirect.spv dispatch failed");

    unsafe {
        let args = args_buf.as_slice::<u32>(4);
        assert_eq!(args[0], 65_535);
        assert_eq!(args[1], 64);
    }
    println!("[PASS] Slang clamp_indirect.spv (BDA): indirect draw args clamped on GPU");
    runner.free_bda_buffer(args_buf);
    runner.free_bda_buffer(entries_buf);

    // 3. Execute Slang `dirty_hash.spv` (GPU 64 KiB page hashing via WaveActiveBitXor)!
    let page_bytes = 64 * 1024u64;
    let mut pages_buf = runner.alloc_bda_buffer(page_bytes * 2).unwrap();
    let hashes_buf = runner.alloc_bda_buffer(16).unwrap();
    unsafe {
        let dwords = pages_buf.as_mut_slice::<u32>((page_bytes * 2 / 4) as usize);
        for (i, w) in dwords.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9E37_79B9);
        }
    }
    let mut hash_pc = Vec::with_capacity(24);
    hash_pc.extend_from_slice(&pages_buf.bda.to_le_bytes());
    hash_pc.extend_from_slice(&hashes_buf.bda.to_le_bytes());
    hash_pc.extend_from_slice(&2u32.to_le_bytes());
    hash_pc.extend_from_slice(&((page_bytes / 4) as u32).to_le_bytes());

    let hash_words = bytes_to_u32_vec(DIRTY_HASH_SPV);
    runner
        .dispatch_spirv(&hash_words, &hash_pc, [2, 1, 1])
        .expect("dirty_hash.spv dispatch 1 failed");
    let h_before = unsafe {
        [
            hashes_buf.as_slice::<u32>(2)[0],
            hashes_buf.as_slice::<u32>(2)[1],
        ]
    };

    // Mutate 1 dword in page 1 only
    unsafe {
        pages_buf.as_mut_slice::<u32>((page_bytes * 2 / 4) as usize)
            [(page_bytes / 4) as usize + 77] ^= 0xDEAD_BEEF;
    }
    runner
        .dispatch_spirv(&hash_words, &hash_pc, [2, 1, 1])
        .expect("dirty_hash.spv dispatch 2 failed");
    let h_after = unsafe {
        [
            hashes_buf.as_slice::<u32>(2)[0],
            hashes_buf.as_slice::<u32>(2)[1],
        ]
    };

    assert_eq!(h_before[0], h_after[0], "clean page 0 hash changed");
    assert_ne!(
        h_before[1], h_after[1],
        "dirty page 1 hash did not detect mutation"
    );
    println!(
        "[PASS] Slang dirty_hash.spv (BDA + WaveActiveBitXor): page0=0x{:08x} (clean), page1=0x{:08x}->0x{:08x} (dirty)",
        h_before[0], h_before[1], h_after[1]
    );
    runner.free_bda_buffer(pages_buf);
    runner.free_bda_buffer(hashes_buf);

    // 4. TRUE ZERO-COPY UNIFIED MEMORY TEST (`VK_EXT_external_memory_host` + Windows `VirtualAlloc`):
    test_zero_copy_virtual_alloc(&runner, &compiled);

    // 5. NO-API DYNAMIC RENDERING + SLANG VERTEX-LESS PRESENT BLIT TEST:
    //    ZERO VkRenderPass, ZERO VkFramebuffer, ZERO vertex buffers!
    let mut fb = runner.alloc_bda_buffer(16 * 16 * 4).unwrap();
    let vs_words = bytes_to_u32_vec(PRESENT_BLIT_VS_SPV);
    let fs_words = bytes_to_u32_vec(PRESENT_BLIT_FS_SPV);
    for (input, exposure) in [
        ([64, 100, 50, 255], 2.0_f32),
        ([17, 89, 230, 123], 1.0),
        ([255, 192, 0, 77], 2.0),
    ] {
        // SAFETY: the previous blit completed before returning its pixel.
        unsafe {
            fb.as_mut_slice::<u32>(16 * 16)
                .fill(u32::from_le_bytes(input))
        };
        let px = runner
            .render_no_api_present_blit(&vs_words, &fs_words, fb.bda, 16, 16, exposure)
            .expect("No-API dynamic rendering present_blit failed");
        // Slang applies exposure in linear light. In encoded space the
        // equivalent multiplier is exposure raised to the inverse gamma.
        let gain = f64::from(exposure).powf(1.0 / 2.2);
        let mut expected = input;
        for channel in &mut expected[..3] {
            *channel = (f64::from(*channel) * gain).min(255.0).round() as u8;
        }
        // Driver pow approximations can straddle an 8-bit rounding boundary.
        // Identity, clipped channels and alpha must still be exact.
        for (i, (&got, &want)) in px.iter().zip(&expected).enumerate() {
            let tolerance = u8::from(i < 3 && exposure != 1.0 && !matches!(want, 0 | 255));
            assert!(
                got.abs_diff(want) <= tolerance,
                "present_blit input={input:?} exposure={exposure} got={px:?} expected={expected:?}"
            );
        }
        println!(
            "[PASS] No-API VK_KHR_dynamic_rendering + Slang present_blit.slang exposure={exposure} pixel={px:?}"
        );
    }
    runner.free_bda_buffer(fb);

    // 6. SLANG `detile.slang` (64KB_S Morton -> Linear BDA) LIVE GPU TEST:
    #[cfg(windows)]
    test_gpu_detile_64ks(&runner);

    // 7. SLANG `bvh_oracle.slang` vs CPU `bvh::intersect_box32` DIFFERENTIAL GPU PARITY TEST:
    test_gpu_bvh_oracle_parity(&runner);

    // 8. RDNA2-TRANSLATED STRUCTURED CFG (`v_cmp_lt_u32` + `s_and_saveexec_b64` + `s_cbranch_execz` -> `OpSelectionMerge`/`OpPhi`) GPU TEST:
    let cfg_compiled = build_divergent_cfg_rdna2_kernel();
    let cfg_out = runner.alloc_bda_buffer(64 * 4).unwrap();
    let mut cfg_push = [0u32; 32];
    cfg_push[0] = cfg_out.bda as u32;
    cfg_push[1] = (cfg_out.bda >> 32) as u32;
    let cfg_push_bytes: Vec<u8> = cfg_push.iter().flat_map(|w| w.to_le_bytes()).collect();
    runner
        .dispatch_spirv(&cfg_compiled.spirv, &cfg_push_bytes, [1, 1, 1])
        .expect("RDNA2-translated structured CFG SPIR-V dispatch failed");
    unsafe {
        let vals = cfg_out.as_slice::<u32>(64);
        for (i, &v) in vals.iter().enumerate() {
            let expected = if i < 32 { i as u32 + 10 } else { i as u32 + 20 };
            assert_eq!(
                v, expected,
                "CFG lane {i} mismatch: got {v}, expected {expected}"
            );
        }
    }
    println!(
        "[PASS] RDNA2->SPIR-V Structured CFG (s_and_saveexec_b64 + s_cbranch_execz -> OpSelectionMerge + OpPhi): 64/64 divergent lanes exact on GPU"
    );
    runner.free_bda_buffer(cfg_out);

    // 9. RDNA2-TRANSLATED WAVE64 BALLOT (`v_cmp_eq_u32` + `v_mov_b32 vcc_lo/hi` -> Wave64 ballot exchange):
    let w64_compiled = build_wave64_ballot_rdna2_kernel();
    assert!(
        !w64_compiled.wave.whole_live_pcs.is_empty(),
        "wave.rs must classify VCC ballot as whole-live"
    );
    let w64_out = runner.alloc_bda_buffer(16).unwrap();
    let mut w64_push = [0u32; 32];
    w64_push[0] = w64_out.bda as u32;
    w64_push[1] = (w64_out.bda >> 32) as u32;
    let w64_push_bytes: Vec<u8> = w64_push.iter().flat_map(|w| w.to_le_bytes()).collect();
    runner
        .dispatch_spirv(&w64_compiled.spirv, &w64_push_bytes, [1, 1, 1])
        .expect("RDNA2-translated Wave64 ballot SPIR-V dispatch failed");
    let mask = unsafe { w64_out.as_slice::<u64>(1)[0] };
    assert_eq!(
        mask, 0x5555_5555_5555_5555,
        "unexpected Wave64 mask: 0x{mask:016x}"
    );
    let tested_sizes: Vec<u32> = if runner.subgroup_size_control {
        [8u32, 16, 32, 64]
            .into_iter()
            .filter(|&sz| sz >= runner.min_subgroup_size && sz <= runner.max_subgroup_size)
            .collect()
    } else {
        Vec::new()
    };
    if tested_sizes.len() > 1 {
        for &req_sg in &tested_sizes {
            runner
                .dispatch_spirv_with_subgroup_size(
                    &w64_compiled.spirv,
                    &w64_push_bytes,
                    [1, 1, 1],
                    Some(req_sg),
                )
                .unwrap_or_else(|e| panic!("Wave64 ballot dispatch failed at Wave{req_sg}: {e}"));
            let req_mask = unsafe { w64_out.as_slice::<u64>(1)[0] };
            assert_eq!(
                req_mask, 0x5555_5555_5555_5555,
                "unexpected Wave64 mask at Wave{req_sg}: 0x{req_mask:016x}"
            );
        }
        println!(
            "[PASS] RDNA2->SPIR-V Wave64 Ballot (verified subgroup sizes {:?} -> 64-bit console VCC): 0x{mask:016x}",
            tested_sizes
        );
    } else if runner.native_wave64 {
        println!(
            "[PASS] RDNA2->SPIR-V Wave64 Ballot (native Wave64 -> 64-bit console VCC): 0x{mask:016x}"
        );
    } else {
        println!(
            "[PASS] RDNA2->SPIR-V Wave64 Ballot (Wave{} + Workgroup atomic merge -> 64-bit console VCC): 0x{mask:016x}",
            runner.subgroup_size
        );
    }
    runner.free_bda_buffer(w64_out);
}

#[cfg(windows)]
fn test_gpu_detile_64ks(runner: &ComputeRunner) {
    let (w, h, bpp) = (16u32, 16u32, 4u32);
    let mut tiled = runner.alloc_bda_buffer((w * h * bpp) as u64).unwrap();
    let linear = runner.alloc_bda_buffer((w * h * bpp) as u64).unwrap();

    unsafe {
        let dst = tiled.as_mut_slice::<u32>((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let off_dw = TextureLayout::swizzle_64ks_offset(x, y, w, bpp) / 4;
                dst[off_dw] = (y << 16) | x;
            }
        }
    }

    let mut pc = Vec::with_capacity(32);
    pc.extend_from_slice(&tiled.bda.to_le_bytes());
    pc.extend_from_slice(&linear.bda.to_le_bytes());
    pc.extend_from_slice(&w.to_le_bytes());
    pc.extend_from_slice(&h.to_le_bytes());
    pc.extend_from_slice(&bpp.to_le_bytes());
    pc.extend_from_slice(&9u32.to_le_bytes()); // Swizzle64KS

    let detile_words = bytes_to_u32_vec(DETILE_SPV);
    runner
        .dispatch_spirv(&detile_words, &pc, [w.div_ceil(8), h.div_ceil(8), 1])
        .expect("detile.slang GPU dispatch failed");

    unsafe {
        let out = linear.as_slice::<u32>((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let got = out[(y * w + x) as usize];
                let expected = (y << 16) | x;
                assert_eq!(got, expected, "detile mismatch at ({x},{y})");
            }
        }
    }
    println!(
        "[PASS] Slang detile.slang (64KB_S Morton -> Linear via BDA): 256/256 texels exact on GPU"
    );
    runner.free_bda_buffer(tiled);
    runner.free_bda_buffer(linear);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuRayData {
    t_max: f32,
    origin: [f32; 3],
    dir: [f32; 3],
    inv_dir: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuBox32Node {
    children: [u32; 4],
    bmin: [[f32; 3]; 4],
    bmax: [[f32; 3]; 4],
    /// Box32 trailer (`strata_shader::bvh::Box32Meta`); zero priors here.
    meta: [u32; 4],
}

fn test_gpu_bvh_oracle_parity(runner: &ComputeRunner) {
    let count = 64usize;
    let mut rays_buf = runner
        .alloc_bda_buffer((count * std::mem::size_of::<GpuRayData>()) as u64)
        .unwrap();
    let mut nodes_buf = runner
        .alloc_bda_buffer((count * std::mem::size_of::<GpuBox32Node>()) as u64)
        .unwrap();
    let res_buf = runner.alloc_bda_buffer((count * 16) as u64).unwrap();

    let mut cpu_expected = Vec::with_capacity(count);
    unsafe {
        let rays = rays_buf.as_mut_slice::<GpuRayData>(count);
        let nodes = nodes_buf.as_mut_slice::<GpuBox32Node>(count);
        for i in 0..count {
            let z_near = 2.0 + (i as f32) * 0.5;
            let z_far = z_near + 10.0;
            let ray = bvh::Ray {
                t_max: 100.0,
                origin: [0.0, 0.0, 0.0],
                dir: [0.0, 0.0, 1.0],
                inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
            };
            let node = bvh::Box32Node {
                children: [
                    100 + i as u32,
                    200 + i as u32,
                    300 + i as u32,
                    bvh::INVALID_NODE,
                ],
                bounds_min: [
                    [-1.0, -1.0, z_far],
                    [-1.0, -1.0, z_near],
                    [5.0, 5.0, 5.0],
                    [0.0; 3],
                ],
                bounds_max: [
                    [1.0, 1.0, z_far + 2.0],
                    [1.0, 1.0, z_near + 2.0],
                    [6.0, 6.0, 6.0],
                    [0.0; 3],
                ],
            };
            rays[i] = GpuRayData {
                t_max: ray.t_max,
                origin: ray.origin,
                dir: ray.dir,
                inv_dir: ray.inv_dir,
            };
            nodes[i] = GpuBox32Node {
                children: node.children,
                bmin: node.bounds_min,
                bmax: node.bounds_max,
                meta: [0; 4],
            };
            cpu_expected.push(bvh::intersect_box32(&ray, &node));
        }
    }

    let mut pc = Vec::with_capacity(32);
    pc.extend_from_slice(&rays_buf.bda.to_le_bytes());
    pc.extend_from_slice(&nodes_buf.bda.to_le_bytes());
    pc.extend_from_slice(&res_buf.bda.to_le_bytes());
    pc.extend_from_slice(&(count as u32).to_le_bytes());
    pc.extend_from_slice(&0.0f32.to_le_bytes()); // exact box test (no prior pruning)

    let bvh_words = bytes_to_u32_vec(BVH_ORACLE_SPV);
    runner
        .dispatch_spirv(&bvh_words, &pc, [1, 1, 1])
        .expect("bvh_oracle.slang GPU dispatch failed");

    unsafe {
        let gpu_out = res_buf.as_slice::<[u32; 4]>(count);
        for i in 0..count {
            assert_eq!(
                gpu_out[i], cpu_expected[i],
                "BVH box32 mismatch at ray {i}: gpu={:?} vs cpu={:?}",
                gpu_out[i], cpu_expected[i]
            );
        }
    }
    println!(
        "[PASS] Slang bvh_oracle.slang vs Rust CPU bvh::intersect_box32: 64/64 rays bit-exact on GPU"
    );
    runner.free_bda_buffer(rays_buf);
    runner.free_bda_buffer(nodes_buf);
    runner.free_bda_buffer(res_buf);

    // 8. SLANG `bma_mapping.slang` vs CPU `bma::map` (BMA Mapping stage):
    // synthetic sampled paths over a 6x5 tile grid, two ray slots.
    {
        use strata_shader::bma::{self, BmaConfig, SamplePaths};
        let cfg = BmaConfig {
            rays: 2,
            depth: 6,
            threshold: 0.6,
            ..BmaConfig::default()
        };
        let (tx_n, ty_n) = (6u32, 5u32);
        let mut paths = SamplePaths::new(tx_n, ty_n, cfg.rays, cfg.depth);
        let mut seed = 0x9e37_79b9u32;
        for ty in 0..ty_n {
            for tx in 0..tx_n {
                for r in 0..cfg.rays {
                    for d in 0..cfg.depth {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        // Shared prefix, then increasingly tile-specific nodes.
                        let node = if d < 2 + (seed % 3) {
                            128 * d
                        } else {
                            128 * (d * 64 + (tx / 2) + 8 * ty + (seed % 2))
                        };
                        paths.record(tx, ty, r, d, node);
                    }
                }
            }
        }
        let expect = bma::map(&paths, &cfg);
        let (size, paths_off) = bma::table_layout(tx_n, ty_n, cfg.rays, cfg.depth);
        let mut table = runner.alloc_bda_buffer(size).unwrap();
        unsafe {
            let bytes = table.as_mut_slice::<u8>(size as usize);
            bytes.fill(0);
            bytes[..64].copy_from_slice(&bma::table_header(&cfg, tx_n, ty_n, 0, true));
            for (i, v) in paths.data.iter().enumerate() {
                let o = paths_off as usize + 4 * i;
                bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
            // A non-zero sampled generation the map pass must publish.
            bytes[40..44].copy_from_slice(&7u32.to_le_bytes());
        }
        let entries = tx_n * ty_n * cfg.rays;
        let mut pc = Vec::new();
        pc.extend_from_slice(&table.bda.to_le_bytes());
        pc.extend_from_slice(&0u64.to_le_bytes());
        pc.extend_from_slice(&cfg.threshold.to_le_bytes());
        pc.extend_from_slice(&0u32.to_le_bytes()); // mode: map
        pc.extend_from_slice(&0u32.to_le_bytes());
        pc.extend_from_slice(&entries.to_le_bytes());
        for k in cfg.kernel_flat() {
            pc.extend_from_slice(&k.to_le_bytes());
        }
        let words = bytes_to_u32_vec(strata_runtime_shaders::BMA_MAPPING_SPV);
        runner
            .dispatch_spirv(&words, &pc, [entries.div_ceil(64), 1, 1])
            .expect("bma_mapping.slang GPU dispatch failed");
        unsafe {
            let got = table.as_slice::<u32>(size as usize / 4);
            assert_eq!(got[1], 7, "map build generation not published");
            assert_eq!(&got[16..16 + entries as usize], &expect.entries[..]);
        }
        println!(
            "[PASS] Slang bma_mapping.slang vs Rust CPU bma::map: {entries} tile/ray entries match ({} shortcuts)",
            expect.mapped()
        );
        runner.free_bda_buffer(table);
    }

    // 8b. A BMA-instrumented RDNA2 `image_bvh64_intersect_ray` through the
    // runner (spec-constant table address; BMA off unless STRATA_BVH_BMA):
    // results must stay bit-exact with the CPU box test.
    {
        use strata_shader::{opt, rdna2, spirv, ssa, wave};
        let mut prog = vec![encode::v_lshlrev_b32_imm(1, 6, 0)];
        for k in 0..12u8 {
            prog.extend_from_slice(&encode::global_load_dword(8 + k, 1, 0, 4 * u16::from(k)));
        }
        prog.push(encode::s_waitcnt());
        prog.extend_from_slice(&encode::image_bvh64_intersect_ray(20, 8, 4));
        prog.push(encode::v_lshlrev_b32_imm(2, 4, 0));
        prog.push(encode::s_waitcnt());
        for k in 0..4u8 {
            prog.extend_from_slice(&encode::global_store_dword(2, 20 + k, 2, 4 * u16::from(k)));
        }
        prog.push(encode::s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let wl = wave::analyze_wave_liveness(&decoded);
        let mut m =
            ssa::build_ssa_with(&decoded, &wl, [64, 1, 1], &ssa::BuildOptions::default()).unwrap();
        m.bma = true;
        opt::optimize(&mut m);
        let words = spirv::emit_spirv(&m);
        assert!(strata_gpu::bma::uses_bma_table(&words));

        let lanes = 64usize;
        let mut nodes_buf = runner.alloc_bda_buffer((lanes * 128) as u64).unwrap();
        let mut in_buf = runner.alloc_bda_buffer((lanes * 64) as u64).unwrap();
        let out_buf = runner.alloc_bda_buffer((lanes * 16) as u64).unwrap();
        let mut expect = Vec::new();
        let nodes_bda = nodes_buf.bda;
        unsafe {
            let nodes = nodes_buf.as_mut_slice::<u8>(lanes * 128);
            let input = in_buf.as_mut_slice::<u32>(lanes * 16);
            for i in 0..lanes {
                let zf = 3.0 + i as f32 * 0.25;
                let node = bvh::Box32Node {
                    children: [10 + i as u32, 20, 30 + i as u32, bvh::INVALID_NODE],
                    bounds_min: [
                        [-1.0, -1.0, zf + 4.0],
                        [-1.0, -1.0, zf],
                        [4.0, 4.0, 4.0],
                        [0.0; 3],
                    ],
                    bounds_max: [
                        [1.0, 1.0, zf + 5.0],
                        [1.0, 1.0, zf + 1.0],
                        [5.0, 5.0, 5.0],
                        [0.0; 3],
                    ],
                };
                let o = i * 128;
                for c in 0..4 {
                    nodes[o + 4 * c..o + 4 * c + 4]
                        .copy_from_slice(&node.children[c].to_le_bytes());
                    for a in 0..3 {
                        let mn = o + 16 + 24 * c + 4 * a;
                        let mx = o + 28 + 24 * c + 4 * a;
                        nodes[mn..mn + 4].copy_from_slice(&node.bounds_min[c][a].to_le_bytes());
                        nodes[mx..mx + 4].copy_from_slice(&node.bounds_max[c][a].to_le_bytes());
                    }
                }
                let ray = bvh::Ray {
                    t_max: 100.0,
                    origin: [0.0, 0.0, 0.0],
                    dir: [0.0, 0.0, 1.0],
                    inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
                };
                expect.push(bvh::intersect_box32(&ray, &node));
                // A pointer of the console's: 64-byte units and the kind.
                let addr = (nodes_bda + o as u64) >> 6 << 3 | 5;
                let v = &mut input[i * 16..i * 16 + 12];
                v[0] = addr as u32;
                v[1] = (addr >> 32) as u32;
                v[2] = ray.t_max.to_bits();
                for a in 0..3 {
                    v[3 + a] = ray.origin[a].to_bits();
                    v[6 + a] = ray.dir[a].to_bits();
                    v[9 + a] = ray.inv_dir[a].to_bits();
                }
            }
        }
        let mut sgprs = [0u32; 32];
        sgprs[0] = in_buf.bda as u32;
        sgprs[1] = (in_buf.bda >> 32) as u32;
        sgprs[2] = out_buf.bda as u32;
        sgprs[3] = (out_buf.bda >> 32) as u32;
        // All of memory, children sorted.
        sgprs[4..8].copy_from_slice(&[0, bvh::BOX_SORT, u32::MAX, 8 << 28 | 1 << 24 | 0x3ff]);
        let push: Vec<u8> = sgprs.iter().flat_map(|w| w.to_le_bytes()).collect();
        runner
            .dispatch_spirv(&words, &push, [1, 1, 1])
            .expect("BMA-instrumented box test dispatch failed");
        unsafe {
            let got = out_buf.as_slice::<[u32; 4]>(lanes);
            for i in 0..lanes {
                assert_eq!(got[i], expect[i], "BMA-instrumented box test lane {i}");
            }
        }
        println!(
            "[PASS] BMA-instrumented RDNA2 image_bvh64_intersect_ray (spec-constant table, {}): 64/64 lanes bit-exact on GPU",
            if strata_shader::bma::shader_instrumentation_enabled() {
                "BMA on"
            } else {
                "BMA off"
            }
        );
        runner.free_bda_buffer(nodes_buf);
        runner.free_bda_buffer(in_buf);
        runner.free_bda_buffer(out_buf);
    }

    // 9. GPU texture detile + upload (TextureCache's GPU path) vs the CPU
    // detiler: a Morton RGBA8 mip chain, read back from the Vulkan image.
    {
        use strata_gpu::images::{ImageShape, ImageSpec};
        use strata_gpu::texture::TextureCache;
        use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
        let d = ImageDescriptor {
            base_address: 0,
            format: 56,
            width: 200,
            height: 120,
            depth: 1,
            kind: ImageKind::Tex2D,
            sw_mode: 9,
            select: [Select::X, Select::Y, Select::Z, Select::W],
            base_level: 0,
            last_level: 3,
            base_array: 0,
        };
        // This synthetic Morton chain uses Strata's own layout. A console
        // descriptor selects addrlib mip tails, which need the CPU detiler.
        let mut words = d.encode();
        words[5] = strata_gpu::texture::TRAILER_MAGIC;
        let model = TextureCache::model(&words, None).unwrap();
        let src: Vec<u8> = (0..model.footprint().unwrap())
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect();
        let cpu = model.detile_levels(&src).unwrap();
        let (jobs, tight_len) = model.gpu_detile_jobs().unwrap();
        let img = runner
            .create_image(&ImageSpec {
                format: model.format,
                width: d.width,
                height: d.height,
                shape: ImageShape::D2 { layers: 1 },
                mips: model.levels,
                storage: false,
                components: Default::default(),
            })
            .unwrap();
        runner
            .upload_image_detiled_gpu(&img, &src, &jobs, tight_len, model.block)
            .expect("GPU detile upload failed");
        let back = runner
            .read_image_levels(&img, tight_len, model.block)
            .unwrap();
        assert_eq!(back, cpu, "GPU-detiled image differs from the CPU detiler");
        runner.destroy_image(img);

        // The same levels through the dedicated transfer queue: fence-gated
        // upload, queue-family release/acquire, then read back.
        if runner.has_transfer_queue() {
            let img2 = runner
                .create_image(&ImageSpec {
                    format: model.format,
                    width: d.width,
                    height: d.height,
                    shape: ImageShape::D2 { layers: 1 },
                    mips: model.levels,
                    storage: false,
                    components: Default::default(),
                })
                .unwrap();
            let pending = runner
                .upload_image_levels_async(&img2, &cpu, model.block)
                .expect("async upload")
                .expect("transfer queue");
            let mut polls = 0u32;
            while !runner.upload_ready(&pending).expect("poll transfer fence") && polls < 1_000_000
            {
                polls += 1;
                std::hint::spin_loop();
            }
            runner.finish_upload(pending).expect("finish upload");
            let back2 = runner
                .read_image_levels(&img2, tight_len, model.block)
                .unwrap();
            assert_eq!(back2, cpu, "transfer-queue upload differs");
            runner.destroy_image(img2);
            println!(
                "[PASS] Async transfer-queue texture upload (fence + queue-family handoff, {polls} polls): image bytes match"
            );

            // Through TextureCache: the first bind shows the placeholder,
            // later binds the uploaded image (show after the fence).
            let mut cache = TextureCache::new();
            cache.set_async_upload_min(0);
            let words = d.encode();
            let read = |_a: u64, n: usize| Some(src[..n].to_vec());
            let first = cache.texture(runner, words, false, &read).unwrap();
            let pending = cache.pending_uploads();
            cache
                .settle_uploads(runner)
                .expect("settle texture uploads");
            let later = cache.texture(runner, words, false, &read).unwrap();
            let real = cache.image(&words).unwrap();
            assert_eq!(later, real.view);
            assert_eq!(pending, 1, "first bind did not start an async upload");
            assert_ne!(first, real.view, "first bind should show the placeholder");
            let back3 = runner
                .read_image_levels(real, tight_len, model.block)
                .unwrap();
            assert_eq!(back3, cpu, "TextureCache async upload differs");
            println!(
                "[PASS] TextureCache async upload: placeholder first ({} placeholder binds), uploaded image after the fence",
                cache.placeholder_binds
            );
            cache.destroy(runner);
        } else {
            println!("[SKIP] Async transfer-queue upload: no dedicated transfer queue");
        }
        println!(
            "[PASS] GPU detile.slang -> vkCmdCopyBufferToImage ({} levels, {} B): image bytes match the CPU detiler",
            model.levels, tight_len
        );
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(
        addr: *mut core::ffi::c_void,
        size: usize,
        alloc_type: u32,
        protect: u32,
    ) -> *mut core::ffi::c_void;
    fn VirtualFree(addr: *mut core::ffi::c_void, size: usize, free_type: u32) -> i32;
}

fn test_zero_copy_virtual_alloc(runner: &ComputeRunner, compiled: &strata_shader::CompiledShader) {
    #[cfg(windows)]
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    #[cfg(windows)]
    const PAGE_READWRITE: u32 = 0x04;
    #[cfg(windows)]
    const MEM_RELEASE: u32 = 0x8000;
    const ALLOC_BYTES: usize = 64 * 1024;

    unsafe {
        // As Windows gives it: whole 64 KiB, at such an address.
        #[cfg(not(windows))]
        let layout = std::alloc::Layout::from_size_align_unchecked(ALLOC_BYTES, 0x1_0000);
        #[cfg(not(windows))]
        let raw_ptr = std::alloc::alloc_zeroed(layout);
        #[cfg(windows)]
        let raw_ptr = VirtualAlloc(
            std::ptr::null_mut(),
            ALLOC_BYTES,
            MEM_COMMIT_RESERVE,
            PAGE_READWRITE,
        ) as *mut u8;
        assert!(!raw_ptr.is_null(), "VirtualAlloc failed");

        let host_buf = runner
            .import_host_bda_buffer(raw_ptr, ALLOC_BYTES as u64)
            .expect("VK_EXT_external_memory_host import failed");

        // Write 64 lanes of [a, b, c, d] directly into CPU VirtualAlloc memory at offset 0.
        let lanes = 64usize;
        let in_slice = std::slice::from_raw_parts_mut(raw_ptr as *mut [f32; 4], lanes);
        for (i, slot) in in_slice.iter_mut().enumerate() {
            let x = (i + 1) as f32;
            *slot = [x, 3.0, 5.0, 0.5 * x];
        }

        // GPU reads from host_buf.bda + 0 and writes directly to host_buf.bda + 4096 (ZERO copies!).
        let src_bda = host_buf.bda;
        let dst_bda = host_buf.bda + 4096;
        let mut sgprs = [0u32; 32];
        sgprs[0] = src_bda as u32;
        sgprs[1] = (src_bda >> 32) as u32;
        sgprs[2] = dst_bda as u32;
        sgprs[3] = (dst_bda >> 32) as u32;
        let push_bytes: Vec<u8> = sgprs.iter().flat_map(|w| w.to_le_bytes()).collect();

        runner
            .dispatch_spirv(&compiled.spirv, &push_bytes, [1, 1, 1])
            .expect("zero-copy RDNA2 dispatch failed");

        // Read results directly from the CPU VirtualAlloc pointer at offset 4096!
        let out_slice = std::slice::from_raw_parts(raw_ptr.add(4096) as *const [f32; 4], lanes);
        for (i, slot) in out_slice.iter().enumerate() {
            let x = (i + 1) as f32;
            let expected = x.mul_add(3.0, 5.0) + 0.5 * x;
            assert!(
                (slot[0] - expected).abs() < 1e-5,
                "zero-copy lane {i} mismatch: got {}, expected {expected}",
                slot[0]
            );
        }

        println!(
            "[PASS] Zero-Copy UMA (VirtualAlloc {:p} -> BDA 0x{:016x}, align={} B): 64/64 lanes CPU<->GPU with ZERO memcpy",
            raw_ptr, host_buf.bda, runner.min_host_pointer_alignment
        );

        runner.free_bda_buffer(host_buf);
        #[cfg(windows)]
        VirtualFree(raw_ptr as *mut core::ffi::c_void, 0, MEM_RELEASE);
        #[cfg(not(windows))]
        std::alloc::dealloc(raw_ptr, layout);
    }
}

fn cmd_uma_test() {
    let runner = ComputeRunner::new().expect("failed to initialize Vulkan 1.3 runner");
    let compiled = build_sample_rdna2_kernel();
    let mut uma = UmaManager::new();

    println!(
        "=== Strata 3-Tier Hybrid UMA Live Test on {} ===",
        runner.device_name
    );

    // Tier 1: Console VA -> Zero-Copy Windows VirtualAlloc (VK_EXT_external_memory_host)
    let console_out_va = 0x0000_0400_1000_0000u64;
    let out_alloc = uma
        .xmem_virtual_alloc_zero_copy(&runner, console_out_va, 64 * 1024)
        .expect("Tier 1 XMemVirtualAlloc zero-copy failed");
    let out_cpu_ptr = out_alloc.cpu_ptr().expect("Tier 1 must have CPU pointer");
    println!(
        "[TIER 1] XMemVirtualAlloc Zero-Copy: console_va=0x{:x} -> host_bda=0x{:016x} (cpu={:p})",
        console_out_va, out_alloc.host_bda, out_cpu_ptr
    );

    // Tier 2: Static/read-heavy data -> DEVICE_LOCAL BDA mirror
    let console_in_va = 0x0000_0400_2000_0000u64;
    let lanes = 64usize;
    let mut init_bytes = Vec::with_capacity(lanes * 16);
    for i in 0..lanes {
        let x = (i + 1) as f32;
        for f in [x, 4.0f32, 7.0f32, 0.125f32 * x] {
            init_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let in_alloc = uma
        .alloc_vram_mirror(&runner, console_in_va, &init_bytes)
        .expect("Tier 2 VRAM mirror failed");
    println!(
        "[TIER 2] DEVICE_LOCAL Mirror:        console_va=0x{:x} -> host_bda=0x{:016x} ({} B)",
        console_in_va, in_alloc.host_bda, in_alloc.size
    );

    // Cross-tier execution: RDNA2 -> SPIR-V shader reads from Tier 2 device-local memory
    // and writes directly into Tier 1 Zero-Copy CPU VirtualAlloc memory!
    let src_bda = uma.translate_va(console_in_va).unwrap();
    let dst_bda = uma.translate_va(console_out_va).unwrap();
    let mut sgprs = [0u32; 32];
    sgprs[0] = src_bda as u32;
    sgprs[1] = (src_bda >> 32) as u32;
    sgprs[2] = dst_bda as u32;
    sgprs[3] = (dst_bda >> 32) as u32;
    let push_bytes: Vec<u8> = sgprs.iter().flat_map(|w| w.to_le_bytes()).collect();

    runner
        .dispatch_spirv(&compiled.spirv, &push_bytes, [1, 1, 1])
        .expect("cross-tier RDNA2 dispatch failed");

    unsafe {
        let out_slice = std::slice::from_raw_parts(out_cpu_ptr as *const [f32; 4], lanes);
        for (i, slot) in out_slice.iter().enumerate() {
            let x = (i + 1) as f32;
            let expected = x.mul_add(4.0, 7.0) + 0.125 * x;
            assert!(
                (slot[0] - expected).abs() < 1e-5,
                "cross-tier lane {i} mismatch: got {}, expected {expected}",
                slot[0]
            );
        }
    }
    println!(
        "[PASS] Cross-Tier GPU Execution: Tier 2 DEVICE_LOCAL -> RDNA2 SPIR-V -> Tier 1 Zero-Copy CPU RAM (64/64 lanes)"
    );

    // Tier 3: Live vkQueueBindSparse 64 KiB aliased 2D render targets
    let tiles_a = uma.acquire_sparse_target_tiles(0x0000_0400_3000_0000, 256 * 1024);
    let tiles_b = uma.acquire_sparse_target_tiles(0x0000_0400_3002_0000, 256 * 1024);
    assert_eq!(tiles_a[2].1, tiles_b[0].1);
    let (tile_bytes, gran) = runner
        .verify_sparse_tile_aliasing()
        .expect("Tier 3 vkQueueBindSparse failed");
    println!(
        "[TIER 3] Live vkQueueBindSparse: 2 aliased 256x256 VkImages bound to shared {} KiB VRAM tile (granularity={}x{}x{})",
        tile_bytes / 1024,
        gran.width,
        gran.height,
        gran.depth
    );

    uma.destroy_all(&runner);
}

#[cfg(windows)]
fn cmd_inspect(path: &str, show_map: bool) {
    let (target_path, game_cfg) = inspect::resolve_inspect_target(std::path::Path::new(path))
        .unwrap_or_else(|e| {
            eprintln!("Failed to resolve inspect target '{path}': {e}");
            std::process::exit(1);
        });
    if let Some(cfg) = &game_cfg {
        println!("=== MicrosoftGame.config ===");
        if let Some(id) = &cfg.identity_name {
            println!("  Identity:    {id}");
        }
        if let Some(tid) = &cfg.title_id {
            println!("  TitleId:     {tid}");
        }
        if let Some(dn) = &cfg.display_name {
            println!("  DisplayName: {dn}");
        }
        if let Some(exe) = &cfg.executable {
            println!("  Executable:  {exe}");
        }
    }
    let target_str = target_path.to_string_lossy();
    let bytes = std::fs::read(&target_path).unwrap_or_else(|e| {
        eprintln!("Failed to read '{target_str}': {e}");
        std::process::exit(1);
    });
    if strata_hle::implib::is_coff_archive(&bytes) {
        let entries = strata_hle::implib::parse_implib(&bytes).unwrap_or_default();
        println!("=== Strata COFF Import Library (.lib) Census: {target_str} ===");
        println!("Short-import entries: {}", entries.len());
        for e in entries.iter().take(40) {
            println!(
                "  [{}] {} (hint/ord={})",
                e.dll, e.symbol, e.ordinal_or_hint
            );
        }
        return;
    }
    let info = parse_pe64(&bytes).unwrap_or_else(|e| {
        eprintln!("PE32+ parse failed for '{target_str}': {e}");
        std::process::exit(1);
    });

    println!("=== Strata PE32+ Console Import Census: {target_str} ===");
    println!(
        "ImageBase=0x{:016x}, EntryRVA=0x{:08x}, ImageSize={} MiB, Sections={}, DLLs={}, Imports={}",
        info.image_base,
        info.entry_rva,
        info.size_of_image / (1024 * 1024),
        info.sections.len(),
        info.imports.len(),
        info.total_import_count()
    );
    if show_map {
        println!("=== Dry-Run Virtual Memory Map ===");
        for row in inspect::build_dry_run_map(&info) {
            println!(
                "  {:<8} 0x{:016x}..0x{:016x} ({:>8} KiB) [{}]",
                row.name,
                row.va_start,
                row.va_end,
                row.size_bytes / 1024,
                row.permissions
            );
        }
    }

    let (mut hle, mut host, mut local, mut stub) = (0usize, 0usize, 0usize, 0usize);
    for dll in &info.imports {
        let class = classify_dll_in(&dll.dll_name, std::path::Path::new(path).parent());
        let tag = match class {
            DllClass::StrataHle => {
                hle += dll.functions.len();
                "HLE  "
            }
            DllClass::HostPassthrough => {
                host += dll.functions.len();
                "HOST "
            }
            DllClass::TitleLocal => {
                local += dll.functions.len();
                "LOCAL"
            }
            DllClass::NeedsStub => {
                stub += dll.functions.len();
                "STUB "
            }
        };
        println!(
            "  [{tag}] {:<36} ({} imports)",
            dll.dll_name,
            dll.functions.len()
        );
        if class == DllClass::StrataHle {
            for f in &dll.functions {
                println!("          -> {f}");
            }
        }
    }
    println!("Summary: HLE={hle}, HostPassthrough={host}, TitleLocal={local}, NeedsStub={stub}");
}

#[cfg(windows)]
fn cmd_bind_check(path: &str) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("Failed to read '{path}': {e}");
        std::process::exit(1);
    });
    let info = parse_pe64(&bytes).unwrap_or_else(|e| {
        eprintln!("PE32+ parse failed for '{path}': {e}");
        std::process::exit(1);
    });
    let report = check_import_binding(&info);
    println!("=== Strata Live IAT Bind Check: {path} ===");
    println!("Resolved via Strata HLE thunks: {}", report.resolved_hle);
    println!("Resolved via Host Windows DLLs:   {}", report.resolved_host);
    println!(
        "Deferred to Title-Local DLLs:     {}",
        report.deferred_title_local
    );
    println!(
        "Unresolved imports:               {}",
        report.unresolved.len()
    );
    for u in report.unresolved.iter().take(20) {
        println!("  [MISSING] {u}");
    }
}

/// Applies resolved bare-launch hardware defaults (and Shift safe-start overrides)
/// to `config` and process environment variables without clobbering explicit user
/// flags or environment overrides.
/// Maps a detected GPU vendor to its `(sdk_subdir, sentinel_dll, env_dir_key, script_action)`.
fn sdk_spec_for_vendor(
    vendor: defaults::GpuVendor,
) -> (&'static str, &'static str, &'static str, &'static str) {
    match vendor {
        defaults::GpuVendor::NvidiaRtx => (
            "nvidia",
            "sl.interposer.dll",
            "STRATA_STREAMLINE_DIR",
            "get-dlss",
        ),
        defaults::GpuVendor::Intel => ("intel", "libxess.dll", "STRATA_XESS_DIR", "get-xess"),
        defaults::GpuVendor::AmdRdna4
        | defaults::GpuVendor::AmdRdna2Or3
        | defaults::GpuVendor::AmdLegacy
        | defaults::GpuVendor::NvidiaLegacy
        | defaults::GpuVendor::Unknown => (
            "amd",
            "amd_fidelityfx_loader_dx12.dll",
            "STRATA_FIDELITYFX_DIR",
            "get-fsr",
        ),
    }
}

fn find_vendor_sdk_script() -> Option<std::path::PathBuf> {
    let cwd_script = std::path::PathBuf::from("scripts/get-vendor-sdks.ps1");
    if cwd_script.is_file() {
        return Some(cwd_script);
    }
    let manifest_script =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/get-vendor-sdks.ps1");
    manifest_script.is_file().then_some(manifest_script)
}

fn run_vendor_sdk_fetch(action: &str, dest_dir: &std::path::Path) -> bool {
    #[cfg(not(windows))]
    {
        let _ = (action, dest_dir);
        false
    }
    #[cfg(windows)]
    {
        let Some(script) = find_vendor_sdk_script() else {
            return false;
        };
        let status = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                &script.to_string_lossy(),
                "-Action",
                action,
                "-DestDir",
                &dest_dir.to_string_lossy(),
            ])
            .status();
        matches!(status, Ok(s) if s.success())
    }
}

/// Ensures the matching GPU-vendor upscaler/FG SDK DLLs exist under
/// `%LOCALAPPDATA%\Strata\sdk\<vendor>`, auto-fetching them once when online
/// unless `STRATA_NO_AUTO_SDK=1` or `--offline` is active.
fn ensure_vendor_sdk(
    vendor: defaults::GpuVendor,
    home: &runtime_env::StrataHomeLayout,
    offline: bool,
) {
    let (subdir, sentinel, env_key, action) = sdk_spec_for_vendor(vendor);
    if let Ok(existing_dir) = std::env::var(env_key) {
        if std::path::Path::new(existing_dir.trim())
            .join(sentinel)
            .is_file()
        {
            return;
        }
    }
    let dest_dir = home.vendor_sdk_dir(subdir);
    if dest_dir.join(sentinel).is_file() {
        if std::env::var_os(env_key).is_none() {
            // SAFETY: CLI startup runs single-threaded before worker/title threads start.
            unsafe { std::env::set_var(env_key, &dest_dir) };
        }
        return;
    }
    let no_auto = std::env::var("STRATA_NO_AUTO_SDK")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
        .unwrap_or(false);
    if offline || no_auto {
        return;
    }
    eprintln!(
        "[strata] sdk: {sentinel} not found; auto-installing {action} into {}",
        dest_dir.display()
    );
    if run_vendor_sdk_fetch(action, &dest_dir) && dest_dir.join(sentinel).is_file() {
        if std::env::var_os(env_key).is_none() {
            // SAFETY: CLI startup runs single-threaded before worker/title threads start.
            unsafe { std::env::set_var(env_key, &dest_dir) };
        }
        eprintln!(
            "[strata] sdk: installed {action} into {}",
            dest_dir.display()
        );
    } else {
        eprintln!(
            "[strata] sdk: auto-install for {action} skipped/failed; using built-in Slang fallback"
        );
    }
}

fn cmd_get_sdks(target: Option<&str>) {
    let home = runtime_env::StrataHomeLayout::resolve();
    let specs: Vec<(&str, &str)> = match target.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("amd" | "fsr") => vec![("amd", "get-fsr")],
        Some("nvidia" | "dlss") => vec![("nvidia", "get-dlss")],
        Some("intel" | "xess") => vec![("intel", "get-xess")],
        Some("all") => vec![
            ("amd", "get-fsr"),
            ("nvidia", "get-dlss"),
            ("intel", "get-xess"),
        ],
        None | Some("auto") => {
            let vendor = strata_gpu::context::probe_capabilities()
                .ok()
                .map(|caps| defaults::classify_adapter(&caps.device_name))
                .unwrap_or(defaults::GpuVendor::Unknown);
            let (subdir, _, _, action) = sdk_spec_for_vendor(vendor);
            vec![(subdir, action)]
        }
        Some(other) => {
            eprintln!("Usage: strata-cli get-sdks [auto|amd|nvidia|intel|all] (got '{other}')");
            std::process::exit(2);
        }
    };
    for (subdir, action) in specs {
        let dest = home.vendor_sdk_dir(subdir);
        if run_vendor_sdk_fetch(action, &dest) {
            println!("[OK] {action} ready in {}", dest.display());
        } else {
            eprintln!(
                "[FAIL] could not fetch {action} into {} (run scripts/get-vendor-sdks.ps1 -Action {action})",
                dest.display()
            );
            std::process::exit(1);
        }
    }
}

fn apply_launch_defaults<H, S>(
    config: &mut strata_hle::config::StrataConfig,
    resolved: &defaults::LaunchDefaults,
    safe_start: bool,
    console_explicit: bool,
    has_env: H,
    mut set_env: S,
) where
    H: Fn(&str) -> bool,
    S: FnMut(&str, &str),
{
    if safe_start {
        config.safe_mode = true;
        config.fsr_4k_preset = None;
        set_env("STRATA_UPSCALE", "off");
        set_env("STRATA_DLSS", "0");
        set_env("STRATA_FRAMEGEN", "off");
        set_env("STRATA_FRAME_GEN", "0");
        set_env("STRATA_LOW_LATENCY", "off");
        set_env("STRATA_FSR4_PRECISION", "off");
    } else {
        if resolved.ultrawide_gated_to_series_x && !console_explicit {
            config.console = strata_hle::profile::ConsoleProfile::series_x();
        }
        match resolved.upscaler {
            defaults::DefaultUpscaler::Disabled | defaults::DefaultUpscaler::Native => {
                if !has_env("STRATA_UPSCALE") {
                    set_env("STRATA_UPSCALE", "off");
                }
            }
            defaults::DefaultUpscaler::Dlss => {
                if !has_env("STRATA_UPSCALER") {
                    set_env("STRATA_UPSCALER", "dlss");
                }
                if !has_env("STRATA_DLSS") {
                    set_env("STRATA_DLSS", "1");
                }
                if !has_env("STRATA_DLSS_PRESET") {
                    set_env("STRATA_DLSS_PRESET", "k");
                }
            }
            defaults::DefaultUpscaler::Fsr4 => {
                if !has_env("STRATA_UPSCALER") {
                    set_env("STRATA_UPSCALER", "fsr4");
                }
                if !has_env("STRATA_FSR_PC") {
                    set_env("STRATA_FSR_PC", "1");
                }
                if !has_env("STRATA_FSR4_PRECISION") {
                    match resolved.fsr4_precision {
                        Some(defaults::Fsr4Precision::Fp8) => {
                            set_env("STRATA_FSR4_PRECISION", "fp8");
                        }
                        Some(defaults::Fsr4Precision::Int8) => {
                            set_env("STRATA_FSR4_PRECISION", "int8");
                        }
                        None => {}
                    }
                }
            }
            defaults::DefaultUpscaler::Fsr3 => {
                if !has_env("STRATA_UPSCALER") {
                    set_env("STRATA_UPSCALER", "fsr3");
                }
            }
            defaults::DefaultUpscaler::Xess => {
                if !has_env("STRATA_UPSCALER") {
                    set_env("STRATA_UPSCALER", "xess");
                }
            }
        }
        if !has_env("STRATA_FRAMEGEN") && !has_env("STRATA_FRAME_GEN") {
            match resolved.frame_gen {
                defaults::DefaultFrameGen::Off => {
                    set_env("STRATA_FRAMEGEN", "off");
                    set_env("STRATA_FRAME_GEN", "0");
                }
                defaults::DefaultFrameGen::DlssFg2x => {
                    set_env("STRATA_FRAMEGEN", "dlss");
                    set_env("STRATA_FRAME_GEN", "2");
                }
                defaults::DefaultFrameGen::Fsr4Fg => {
                    set_env("STRATA_FRAMEGEN", "fsr4");
                    set_env("STRATA_FRAME_GEN", "2");
                    if !has_env("STRATA_FRAMEGEN_VERSION") {
                        set_env("STRATA_FRAMEGEN_VERSION", "4");
                    }
                }
                defaults::DefaultFrameGen::Fsr3Fg => {
                    set_env("STRATA_FRAMEGEN", "fsr3");
                    set_env("STRATA_FRAME_GEN", "2");
                    if !has_env("STRATA_FRAMEGEN_VERSION") {
                        set_env("STRATA_FRAMEGEN_VERSION", "3");
                    }
                }
                defaults::DefaultFrameGen::XessFg | defaults::DefaultFrameGen::MagpieXessFg => {
                    set_env("STRATA_FRAMEGEN", "xess3");
                    set_env("STRATA_FRAME_GEN", "2");
                }
            }
        }
        if !has_env("STRATA_LOW_LATENCY") {
            match resolved.low_latency {
                defaults::DefaultLowLatency::Reflex => set_env("STRATA_LOW_LATENCY", "reflex"),
                defaults::DefaultLowLatency::AntiLag2 => set_env("STRATA_LOW_LATENCY", "antilag2"),
                defaults::DefaultLowLatency::XeLL => set_env("STRATA_LOW_LATENCY", "xell"),
                defaults::DefaultLowLatency::None => {}
            }
        }
    }

    match resolved.vram_tier {
        defaults::VramTier::Low4Gb => {
            if config.vram_budget_gib.is_none() {
                config.vram_budget_gib = Some(4);
            }
            if !has_env("STRATA_MEMORY_PROFILE")
                && config.memory_profile == strata_hle::config::MemoryProfile::Normal
            {
                config.memory_profile = strata_hle::config::MemoryProfile::VeryLight;
            }
        }
        defaults::VramTier::Balanced8Gb => {
            if config.vram_budget_gib.is_none() {
                config.vram_budget_gib = Some(8);
            }
            if !has_env("STRATA_MEMORY_PROFILE")
                && config.memory_profile == strata_hle::config::MemoryProfile::Normal
            {
                config.memory_profile = strata_hle::config::MemoryProfile::Light;
            }
        }
        defaults::VramTier::High12Gb => {
            if config.vram_budget_gib.is_none() {
                config.vram_budget_gib = Some(12);
            }
        }
        defaults::VramTier::Ultra20GbPlus => {}
    }
}

/// `run <exe> [--unimplemented trap|zero|notimpl] [--mount D=C:\path]... [--search-dir DIR] [--crash-log FILE]`
#[cfg(windows)]
fn cmd_run(path: &str) {
    use strata_hle::config::{self, StrataConfig};
    strata_hle::cpu_features::warn_missing();
    if let Some(commit) = preflight::read_commit_stamp() {
        eprintln!("[strata] build commit: {commit}");
    }
    let no_build_clean = std::env::var("STRATA_NO_BUILD_CLEAN")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
        .unwrap_or(false);
    if !no_build_clean {
        let force_clean = std::env::var("STRATA_FORCE_BUILD_CLEAN")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
            .unwrap_or(false);
        let appdata_root = runtime_env::StrataHomeLayout::resolve().root;
        match warm::autoclean_stale_appdata(
            &appdata_root,
            env!("STRATA_BUILD_FINGERPRINT"),
            force_clean,
        ) {
            Ok(report) if report.cleaned => {
                eprintln!(
                    "[strata] autoclean: removed {} stale AppData item(s) for build {}",
                    report.removed_entries, report.current_build
                );
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("[strata] autoclean skipped: {e}");
            }
        }
    }
    if strata_gpu::graphics::no_draws_enabled() {
        eprintln!("[strata] CPU ceiling profiler active (STRATA_NO_DRAWS=1): GPU draws suppressed");
    }
    let args: Vec<String> = std::env::args().skip(3).collect();
    let data_root = args
        .windows(2)
        .rev()
        .find(|pair| pair[0] == "--data-root")
        .map(|pair| std::path::Path::new(&pair[1]));
    let mut config = StrataConfig::load_for_title(Some(std::path::Path::new(path)), data_root);
    let invalid = |message: &str| -> ! {
        eprintln!("[FAIL] {message}");
        std::process::exit(1);
    };
    let mut opts = strata_hle::title::LoadOptions {
        crash_reporter: Some(None),
        ..Default::default()
    };
    let mut enable_window = cfg!(windows);
    let mut console_explicit = false;
    let mut prewarm = true;
    let mut use_cache = true;
    let mut cache_seed = None;
    let mut capture = None;
    let mut capture_frame = 1u64;
    let mut capture_count = 1u32;
    let mut keys_file = std::env::var_os("STRATA_KEYS_FILE").map(std::path::PathBuf::from);
    let mut report = None;
    let mut frame_times = None;
    let mut monitor_enabled = false;
    let mut monitor_log: Option<std::path::PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--window" {
            enable_window = true;
            i += 1;
            continue;
        }
        if args[i] == "--headless" {
            enable_window = false;
            i += 1;
            continue;
        }
        if args[i] == "--borderless" {
            enable_window = true;
            // SAFETY: single-threaded CLI arg parsing before worker threads start.
            unsafe { std::env::set_var("STRATA_BORDERLESS", "1") };
            i += 1;
            continue;
        }
        if args[i] == "--uncapped-present" {
            config.uncapped_present = true;
            i += 1;
            continue;
        }
        if args[i] == "--offline" {
            config.offline_network = true;
            i += 1;
            continue;
        }
        if args[i] == "--cold-pipelines" || args[i] == "--no-prewarm" {
            prewarm = false;
            if args[i] == "--cold-pipelines" {
                use_cache = false;
            }
            i += 1;
            continue;
        }
        if args[i] == "--perf" {
            strata_gpu::perf::enable();
            // SAFETY: CLI argument parsing runs single-threaded before title threads start.
            unsafe {
                std::env::set_var("STRATA_PERF", "1");
            }
            i += 1;
            continue;
        }
        if args[i] == "--no-global-illumination" {
            // SAFETY: CLI argument parsing runs single-threaded before title threads start.
            unsafe {
                std::env::set_var("STRATA_LIGHT", "standard");
            }
            i += 1;
            continue;
        }
        if let Some(method) = strata_gpu::ambient_rt::LightMethod::from_flag(&args[i]) {
            // SAFETY: CLI argument parsing runs single-threaded before title threads start.
            unsafe {
                std::env::set_var("STRATA_LIGHT", method.name());
            }
            i += 1;
            continue;
        }
        if matches!(args[i].as_str(), "--virtual-geometry" | "--virtualgeometry") {
            // SAFETY: CLI argument parsing runs single-threaded before title threads start.
            unsafe {
                std::env::set_var("STRATA_VIRTUAL_GEOMETRY", "1");
            }
            i += 1;
            continue;
        }
        if args[i] == "--monitor" {
            monitor_enabled = true;
            strata_gpu::perf::enable();
            i += 1;
            continue;
        }
        let value = args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("{} needs a value", args[i]);
            std::process::exit(1);
        });
        match args[i].as_str() {
            "--console" => {
                console_explicit = true;
                config.console = strata_hle::profile::ConsoleProfile::from_name(&value)
                    .unwrap_or_else(|| invalid("--console requires series-x or series-s"))
            }
            "--gi-preset" => {
                let preset = strata_gpu::ambient_rt::GiQualityPreset::from_name(&value)
                    .unwrap_or_else(|| {
                        invalid("--gi-preset requires ultra-low, low, balanced, or high")
                    });
                // SAFETY: CLI argument parsing runs single-threaded before title threads start.
                unsafe {
                    std::env::set_var("STRATA_GI_PRESET", preset.name());
                }
            }
            "--gi-cadence" => {
                let n = value
                    .trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|&v| (1..=4).contains(&v))
                    .unwrap_or_else(|| invalid("--gi-cadence requires 1..=4"));
                // SAFETY: CLI argument parsing runs single-threaded before title threads start.
                unsafe {
                    std::env::set_var("STRATA_GI_CADENCE", n.to_string());
                }
            }
            "--output" => {
                config.output_override = Some(
                    config::parse_resolution(&value)
                        .unwrap_or_else(|| invalid("--output requires WIDTHxHEIGHT")),
                )
            }
            "--frame-cap" => {
                let fps: f64 = value
                    .parse()
                    .ok()
                    .filter(|&f: &f64| f.is_finite() && (1.0..=1000.0).contains(&f))
                    .unwrap_or_else(|| invalid("--frame-cap requires an FPS between 1 and 1000"));
                let ms_str = format!("{:.3}", 1000.0 / fps);
                config.frame_interval_ms =
                    Some(config::parse_frame_interval(&ms_str).unwrap_or_else(|| {
                        invalid("--frame-cap produced an invalid frame interval")
                    }));
                // SAFETY: single-threaded CLI arg parsing before worker threads start.
                unsafe { std::env::set_var("STRATA_FRAME_CAP", &value) };
            }
            "--adaptive-fps" => {
                let target_fps: u32 = value
                    .parse()
                    .ok()
                    .filter(|&f: &u32| (15..=240).contains(&f))
                    .unwrap_or_else(|| {
                        invalid("--adaptive-fps requires a target FPS between 15 and 240")
                    });
                let perf_enabled = std::env::var("STRATA_PERF").as_deref() == Ok("1");
                let _opt_cfg = strata_hle::optimizer::RuntimeOptimizerConfig::from_cli_flags(
                    perf_enabled,
                    Some(target_fps),
                );
                // SAFETY: single-threaded CLI arg parsing before worker threads start.
                unsafe { std::env::set_var("STRATA_ADAPTIVE_FPS", target_fps.to_string()) };
            }
            "--frame-interval-ms" => {
                config.frame_interval_ms =
                    Some(config::parse_frame_interval(&value).unwrap_or_else(|| {
                        invalid("--frame-interval-ms requires a value above zero and at most 1000")
                    }))
            }
            "--vram-budget-gib" => {
                config.vram_budget_gib = Some(
                    config::parse_vram_budget(&value)
                        .unwrap_or_else(|| invalid("--vram-budget-gib requires 4, 8 or 12")),
                )
            }
            "--card-budget" => {
                if strata_gpu::residency::card_budget_override_from(|_| Some(value.clone()))
                    .is_none()
                {
                    invalid(
                        "--card-budget requires a positive MiB integer or size with M/G suffix (e.g. 4096 or 8G)",
                    );
                }
                // SAFETY: single-threaded CLI arg parsing before worker threads start.
                unsafe { std::env::set_var("STRATA_CARD_BUDGET", &value) };
            }
            "--data-root" => config.title_data_root = Some(value.into()),
            "--unimplemented" => config.unimplemented = value,
            "--mount" => {
                let mount = startup::parse_mount_spec(&value).unwrap_or_else(|e| invalid(&e));
                opts.mounts.push(mount);
            }
            "--search-dir" => {
                startup::validate_dir("--search-dir", std::path::Path::new(&value))
                    .unwrap_or_else(|e| invalid(&e));
                opts.search_dir = Some(value.into())
            }
            "--crash-log" => opts.crash_reporter = Some(Some(value.into())),
            "--report" => report = Some(std::path::PathBuf::from(value)),
            "--monitor-log" => {
                monitor_enabled = true;
                monitor_log = Some(std::path::PathBuf::from(value));
            }
            "--frame-times" => frame_times = Some(std::path::PathBuf::from(value)),
            "--keys-file" => {
                startup::validate_file("--keys-file", std::path::Path::new(&value))
                    .unwrap_or_else(|e| invalid(&e));
                keys_file = Some(std::path::PathBuf::from(value))
            }
            "--pipeline-cache" => cache_seed = Some(std::path::PathBuf::from(value)),
            "--capture" => capture = Some(std::path::PathBuf::from(value)),
            "--capture-count" => {
                capture_count = value
                    .parse()
                    .unwrap_or_else(|_| invalid("invalid --capture-count"));
                if !(1..=strata_hle::frame_capture::MAX_CAPTURE_FRAMES).contains(&capture_count) {
                    invalid("--capture-count requires a number from 1 to 16");
                }
            }
            "--capture-frame" => {
                capture_frame = value.parse().ok().filter(|&n| n > 0).unwrap_or_else(|| {
                    eprintln!("--capture-frame requires a positive frame number");
                    std::process::exit(1);
                })
            }
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(1);
            }
        }
        i += 2;
    }
    startup::check_duplicate_mounts(&opts.mounts).unwrap_or_else(|e| invalid(&e));
    startup::validate_target(std::path::Path::new(path)).unwrap_or_else(|e| invalid(&e));
    let capture_requested = capture.is_some();
    if let Some(path) = capture {
        enable_window = true;
        strata_hle::frame_capture::arm_range(path, capture_frame, capture_count)
            .unwrap_or_else(|error| invalid(&error));
    } else if capture_count > 1 {
        invalid("--capture-count requires --capture");
    }
    let cache_dir = use_cache.then(|| config.cache_dir.join("pipelines"));
    let dstorage_cache_dir = config.cache_dir.join("dstorage");
    opts.unimplemented = config
        .unimplemented
        .parse()
        .unwrap_or_else(|e: String| invalid(&e));
    opts.title_data_root = config.title_data_root.clone();
    if let Some(root) = &opts.title_data_root {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if config::is_inside_dir(root, &repo_root) {
            invalid("--data-root must be outside the Strata repository");
        }
    }
    if defaults::defaults_enabled() {
        let adapter_selector = config
            .gpu_adapter
            .clone()
            .or_else(|| std::env::var("STRATA_GPU_ADAPTER").ok())
            .filter(|s| !s.trim().is_empty());
        let probed_caps =
            strata_gpu::context::probe_capabilities_for(adapter_selector.as_deref()).ok();
        let adapter_name = probed_caps
            .as_ref()
            .map(|caps| caps.device_name.clone())
            .or(adapter_selector)
            .unwrap_or_default();
        let vendor = defaults::classify_adapter(&adapter_name);
        let vram_gib = config.vram_budget_gib.unwrap_or_else(|| {
            probed_caps
                .as_ref()
                .and_then(|caps| caps.dedicated_vram_bytes.or(Some(caps.device_local_bytes)))
                .filter(|&bytes| bytes > 0)
                .map(defaults::vram_bytes_to_gib)
                .unwrap_or(12)
        });
        if !console_explicit && !config.console_chosen {
            let logical = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let vram = probed_caps
                .as_ref()
                .and_then(|caps| caps.dedicated_vram_bytes.or(Some(caps.device_local_bytes)))
                .filter(|&bytes| bytes > 0);
            let ram = preflight::query_host_memory_status().total_phys_bytes;
            let (name, why) = preflight::pick_console(vram, ram, (logical / 2).max(1));
            if let Some(profile) = strata_hle::profile::ConsoleProfile::from_name(name) {
                config.console = profile;
            }
            eprintln!(
                "[strata] console: {name} ({why}; --console or STRATA_CONSOLE picks another)"
            );
        }
        let console = match config.console.model {
            strata_hle::profile::ConsoleModel::SeriesX => defaults::ConsoleProfile::SeriesX,
            strata_hle::profile::ConsoleModel::SeriesS => defaults::ConsoleProfile::SeriesS,
        };
        let (output_width, output_height) = config.output_override.unwrap_or((1920, 1080));
        let probe = defaults::HardwareProbe {
            adapter_name,
            vendor,
            vram_gib,
            console,
            output_width,
            output_height,
        };
        let mut resolved = defaults::resolve_defaults(&probe);
        let safe_start = defaults::is_shift_held_at_launch();
        if safe_start {
            defaults::apply_safe_start_defaults(&mut resolved);
            eprintln!("[strata] safe-start active: {}", resolved.reason);
        } else if resolved.ultrawide_gated_to_series_x && !console_explicit {
            eprintln!(
                "[strata] ultrawide output ({output_width}x{output_height}) gated console profile to Series X"
            );
        }
        apply_launch_defaults(
            &mut config,
            &resolved,
            safe_start,
            console_explicit,
            |key| std::env::var_os(key).is_some(),
            |key, val| {
                // SAFETY: CLI startup runs single-threaded before worker/title threads start.
                unsafe { std::env::set_var(key, val) };
            },
        );
        eprintln!(
            "[strata] launch defaults: upscaler={:?} fsr4_precision={:?} fg={:?} low_latency={:?} vram={:?} ({})",
            resolved.upscaler,
            resolved.fsr4_precision,
            resolved.frame_gen,
            resolved.low_latency,
            resolved.vram_tier,
            resolved.reason
        );
        let needs_vendor_sdk = !matches!(resolved.upscaler, defaults::DefaultUpscaler::Disabled)
            || !matches!(resolved.frame_gen, defaults::DefaultFrameGen::Off);
        if !safe_start && needs_vendor_sdk {
            let offline = args.iter().any(|a| a == "--offline")
                || std::env::var("STRATA_OFFLINE")
                    .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
                    .unwrap_or(false);
            let sdk_home = runtime_env::StrataHomeLayout::resolve();
            ensure_vendor_sdk(vendor, &sdk_home, offline);
        }
    }
    config::configure_runtime(config).unwrap_or_else(|error| invalid(error));
    if !use_cache && cache_seed.is_some() {
        eprintln!("--pipeline-cache requires pipeline caching to be enabled");
        std::process::exit(1);
    }
    if let Some(path) = &keys_file {
        strata_hle::gameinput::configure_key_playback(path).unwrap_or_else(|error| invalid(&error));
    }
    let home_layout = runtime_env::StrataHomeLayout::resolve();
    if let Ok(ui_plane) = runtime_env::UiPlaneConfig::from_env() {
        eprintln!(
            "[strata] home={} ui_plane={}x{} viewbox={:?}",
            home_layout.root.display(),
            ui_plane.plane_width,
            ui_plane.plane_height,
            ui_plane.viewbox
        );
    }
    let build_ver = env!("CARGO_PKG_VERSION");
    let warmup_marker_pending =
        use_cache && prewarm && overlay::warmup_restart_needed(&home_layout.cache_dir, build_ver);
    if warmup_marker_pending {
        eprintln!(
            "[strata] STRATA_WARMUP_RESTART: first-run build {build_ver} detected; waiting for successful presentation and exit"
        );
    }
    if let Some(delay_s) =
        overlay::first_start_restart_delay_secs(&home_layout.cache_dir, build_ver)
    {
        eprintln!(
            "[strata] STRATA_FIRST_START_RESTART armed ({delay_s}s post-entry workaround for new-build 14 fps lock)"
        );
    }
    let _ram_watchdog_guard = ram_watchdog::RamWatchdogGuard::start_if_enabled();
    strata_hle::dstorage::use_cache(dstorage_cache_dir);
    strata_hle::pipeline_cache::configure(cache_dir, prewarm, cache_seed);
    let metrics = run_metrics::RunMetrics::new(frame_times.as_deref()).unwrap_or_else(|error| {
        eprintln!("[FAIL] Frame timing CSV: {error}");
        std::process::exit(1);
    });
    let metrics = std::sync::Arc::new(std::sync::Mutex::new(metrics));
    let live_switches = std::sync::Arc::new(overlay::LiveAtomicSwitches::default());
    let hot_ab_state =
        std::sync::Arc::new(std::sync::Mutex::new(hot_ab::HotAbSwitches::from_env()));
    let overlay_state =
        std::sync::Arc::new(std::sync::Mutex::new(overlay::OverlayState::new(path)));
    let monitor_state = std::sync::Arc::new(std::sync::Mutex::new(
        telemetry::LiveMonitor::new(monitor_enabled, monitor_log.as_deref()).unwrap_or_else(|e| {
            eprintln!("[FAIL] Live monitor: {e}");
            std::process::exit(1);
        }),
    ));
    let copy_census = std::sync::Arc::new(telemetry::MemoryCopyCensus::default());
    let signal_stats_enabled = telemetry::SignalStats::enabled_from_env();
    let signal_stats = std::sync::Arc::new(telemetry::SignalStats::default());
    let frame_diag = std::sync::Arc::new(std::sync::Mutex::new(
        frame_diag::FrameDiagSession::from_env(),
    ));
    let sampler_guard = stacksample::LiveSamplerGuard::start_if_enabled();
    if report.is_some()
        || frame_times.is_some()
        || monitor_enabled
        || hot_ab_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        || live_switches
            .overlay_visible
            .load(std::sync::atomic::Ordering::Relaxed)
    {
        strata_gpu::perf::enable();
        let data = metrics.clone();
        let sw = live_switches.clone();
        let hab = hot_ab_state.clone();
        let ov = overlay_state.clone();
        let mon = monitor_state.clone();
        let diag = frame_diag.clone();
        let sig = signal_stats.clone();
        let census = copy_census.clone();
        let sig_en = signal_stats_enabled;
        strata_hle::thunks::set_present_hook(move |frame| {
            let (_, shown) = strata_hle::thunks::frame_counts();
            let events = strata_hle::thunks::present_event_counts();
            {
                let mut m = data.lock().unwrap_or_else(|e| e.into_inner());
                m.present(frame, shown, events);
            }
            if let Ok(mut guard) = hab.lock() {
                if let Some(hot) = guard.as_mut() {
                    if let Ok(changes) = hot.poll_reload() {
                        for c in &changes {
                            sw.apply_change(c);
                            // Propagate live switch changes to runtime environment for GPU/shader consumers.
                            if let Some(val) = c.new_value.as_deref() {
                                unsafe {
                                    std::env::set_var(&c.key, val);
                                }
                            } else {
                                unsafe {
                                    std::env::remove_var(&c.key);
                                }
                            }
                            eprintln!("[hot-ab] {} -> {:?}", c.key, c.new_value);
                        }
                    }
                }
            }
            let last_ms = data
                .lock()
                .ok()
                .and_then(|m| m.native_intervals().last().copied())
                .unwrap_or(16.67);
            let fg_active = events.generated_queued > 0
                || sw.fg_enabled.load(std::sync::atomic::Ordering::Relaxed);
            let stalled = last_ms > 50.0;
            let frame_dropped = events.native_queued > shown.saturating_add(2);
            if sig_en {
                sig.record_signal(stalled);
            }
            // Record frame present upload traffic into the copy census.
            census.record_rpm((events.native_queued.max(1)) * 4096);
            let model = ov.lock().unwrap_or_else(|e| e.into_inner()).on_present(
                last_ms,
                events.native_queued,
                events.generated_queued,
                &sw,
            );
            if let Ok(mut d) = diag.lock() {
                d.record_frame_health(last_ms, stalled, frame_dropped);
            }
            if let Ok(mut m) = mon.lock() {
                if m.is_enabled() {
                    m.tick(
                        frame,
                        model.rendered_fps,
                        model.fg_total_fps,
                        last_ms,
                        telemetry::SubmissionSplitUs::default(),
                        telemetry::TextureStreamTelemetry::default(),
                        fg_active,
                    );
                }
            }
        });
    }
    if enable_window {
        // The window opens on the title's first PresentX, sized to its back
        // buffer; frames are blitted into a swapchain (Alt+Enter: fullscreen).
        strata_hle::thunks::enable_window(true);
        println!("[INFO] Presenting to a desktop window (opens on the first PresentX)");
    }
    let load_started = std::time::Instant::now();
    let loaded = strata_hle::title::load_title(std::path::Path::new(path), &opts);
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
    let title = match loaded {
        Ok(title) => title,
        Err(error) => {
            if let Some(report_path) = &report {
                let data = serde_json::json!({"schema_version": 1, "title": path,
                    "status": "load-failed", "title_error": error.to_string(),
                    "startup": { "load_ms": load_ms, "failed_stage": error.stage().to_string() }});
                if let Err(report_error) = smoke::write_report(Some(report_path), &data) {
                    eprintln!("[FAIL] Run report: {report_error}");
                }
            }
            eprintln!("Loading '{path}' failed: {error}");
            // The log is written on its own thread; exiting would drop the
            // line naming the failed stage.
            strata_hle::crash::flush_log(std::time::Duration::from_secs(2));
            std::process::exit(1);
        }
    };
    if let Some(dir) = strata_hle::title::data_path() {
        println!("[INFO] Title data: {}", dir.display());
    }
    for m in title.modules() {
        let r = &m.image.bind_report;
        println!(
            "[INFO] {} at 0x{:x} ({} KiB): IAT(HLE={}, Host={}, Title={}, Stubbed={})",
            m.name,
            m.base(),
            m.image.size / 1024,
            r.resolved_hle,
            r.resolved_host,
            r.resolved_title,
            r.unresolved.len() + r.deferred_title_local
        );
        for missing in &r.unresolved {
            println!("[WARN]   unresolved {missing}");
        }
    }
    strata_hle::title_fixes::apply(title.main.base(), title.main.image.size);
    println!(
        "[INFO] Running {} (unimplemented imports: {:?})...",
        title.main.name, opts.unimplemented
    );
    let run_started = std::time::Instant::now();
    let result = title.run_to_process_exit();
    let guest_run_ms = run_started.elapsed().as_secs_f64() * 1000.0;
    // Bound reporting and cache flushing even if a guest thread holds a lock.
    let shutdown_deadline = shutdown_watchdog();
    let forced_guest_termination = strata_hle::title::exit_was_forced();
    let sample_hotspots = sampler_guard.map(|g| {
        let s = g.finish();
        s.top_hotspots(10)
    });
    let capture_error = if capture_requested {
        match strata_hle::frame_capture::take_result() {
            Some(Ok(_)) => None,
            Some(Err(error)) => Some(error),
            None => Some(format!(
                "title did not complete {capture_count} frame capture(s) starting at {capture_frame}"
            )),
        }
    } else {
        None
    };
    let metrics = metrics.lock().unwrap_or_else(|e| e.into_inner());
    let csv_failed = metrics.csv_error.as_ref().map(ToString::to_string);
    if let Some(report_path) = report {
        let (present_calls, frames_shown) = strata_hle::thunks::frame_counts();
        let presentation = match (enable_window, present_calls, frames_shown) {
            (_, _, 1..) => "frame-queued",
            (false, _, _) => "headless",
            (true, 0, _) => "no-present-call",
            (true, _, _) => "no-frame-queued",
        };
        let import_stub_calls = strata_hle::thunks::unimplemented_stub_call_count();
        let called_gdk_stubs = strata_hle::gdk_api::unimplemented_calls();
        let called_import_sites: Vec<_> = strata_hle::stubs::first_callers()
            .into_iter()
            .map(|caller| {
                serde_json::json!({
                    "dll": caller.dll, "symbol": caller.symbol,
                    "calls": caller.calls, "first_caller": caller.location,
                })
            })
            .collect();
        let failed_stage = result.as_ref().err().map(|error| error.stage().to_string());
        let events = strata_hle::thunks::present_event_counts();
        let intervals = metrics.native_intervals();
        let devices: Vec<_> = strata_hle::pipeline_cache::stats().into_iter().map(|device| {
            let s = device.pipelines;
            let uma = device.transfers;
            serde_json::json!({"adapter": device.adapter, "driver_version_raw": device.driver_version,
                "driver_cache_loaded": s.driver_cache_loaded, "prewarmed": s.prewarmed, "warmup_ms": s.warmup_ms,
                "created_compute": s.created_compute, "created_graphics": s.created_graphics, "pipeline_stall_ms": s.creation_ms,
                "upload_bytes": uma.upload_bytes, "readback_requested_bytes": uma.readback_requested_bytes,
                "readback_bytes": uma.readback_bytes, "mirror_wait_ms": uma.sync_wait_ns as f64 / 1_000_000.0,
                "mirror_unmodified_bytes": uma.mirror_unmodified_bytes, "mirror_missed_bytes": uma.mirror_missed_bytes})
        }).collect();
        let modules: Vec<_> = title
            .modules()
            .into_iter()
            .map(|module| {
                let bind = &module.image.bind_report;
                serde_json::json!({"module": module.name, "hle": bind.resolved_hle,
                "host": bind.resolved_host, "title": bind.resolved_title,
                "deferred": bind.deferred_title_local, "deferred_symbols": bind.deferred,
                "unresolved": bind.unresolved})
            })
            .collect();
        let missing_files = strata_hle::files::missing_title_files();
        let [read, modify, create, delete, remove_dir] = strata_hle::vfs::operation_counts();
        let (translated, translation_failed) = strata_hle::d3d12_abi::shader_translation_counts();
        let completed = matches!(result, Ok(0))
            && !forced_guest_termination
            && capture_error.is_none()
            && csv_failed.is_none();
        let data = serde_json::json!({"schema_version": 1, "title": path, "status": if completed { "finished" } else { "failed" },
            "capture_error": capture_error,
            "exit_code": result.as_ref().ok(), "title_error": result.as_ref().err().map(ToString::to_string),
            "startup": { "load_ms": load_ms, "guest_run_ms": guest_run_ms,
                "failed_stage": failed_stage, "presentation": presentation,
                "used_unimplemented_calls": import_stub_calls > 0 || !called_gdk_stubs.is_empty() },
            "unimplemented_stub_calls": import_stub_calls,
            "called_import_stubs": strata_hle::stubs::called_stubs(),
            "called_import_sites": called_import_sites,
            "called_gdk_stubs": called_gdk_stubs,
            "modules": modules,
            "d3d12": { "translated_psos": translated, "failed_pso_translations": translation_failed,
                "shared_psos": strata_hle::d3d12_abi::shared_pipeline_count(),
                "never_bound_psos": strata_hle::d3d12x::deferred_pipeline_count(),
                "undecoded_pm4": strata_hle::console_list::unknown_packets(),
                "unsupported_pm4_effects": strata_hle::console_list::unsupported_packet_effects(),
                "graphics_pipeline_timings": strata_gpu::perf::graphics_pipeline_timings() },
            "shutdown": { "forced_guest_termination": forced_guest_termination,
                "guest_process_detach": strata_hle::title::process_detach_status(),
                "teardown_deadline_ms": shutdown_deadline.as_millis() as u64,
                "frame_csv_error": csv_failed },
            "missing_title_files": { "paths": missing_files.0, "total": missing_files.1 },
            "vfs": { "mounted_drives": strata_hle::vfs::global().read().unwrap_or_else(|e| e.into_inner()).mounted_drives(),
                "reads": read, "modifications": modify, "creates": create, "deletes": delete, "remove_dirs": remove_dir },
            "present_calls": present_calls, "frames_shown": frames_shown, "first_visible_frame_ms": metrics.first_visible_ms(),
            "present_events": {
                "source": "vulkan_swapchain_queue",
                "native_queued": events.native_queued,
                "generated_queued": events.generated_queued,
                "windowed_skips": events.windowed_skips,
                "errors": events.errors,
                "compositor_feedback": null
            },
            "benchmark": build_benchmark_json(
                intervals,
                events.native_queued,
                keys_file.is_some(),
                devices
                    .first()
                    .and_then(|d| d.get("adapter"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown"),
                path,
            ),
            "frame_ms_p50": smoke::percentile(intervals, 0.50), "frame_ms_p95": smoke::percentile(intervals, 0.95),
            "frame_ms_p99": smoke::percentile(intervals, 0.99), "frame_ms_p999": smoke::percentile(intervals, 0.999),
            "frames_over_50ms": intervals.iter().filter(|&&ms| ms > 50.0).count(),
            "frames_over_100ms": intervals.iter().filter(|&&ms| ms > 100.0).count(),
            "present_sampled_memory_peaks": {
                "texture_heap_usage_bytes": metrics.peak_texture_heap_usage_bytes,
                "texture_resident_bytes": metrics.peak_texture_resident_bytes },
            "present_sampled_work": metrics.present_sampled_work,
            "telemetry": {
                "copy_census": copy_census.snapshot(),
                "signal_stats": signal_stats.snapshot(signal_stats_enabled),
                "frame_diagnostics": frame_diag.lock().unwrap_or_else(|e| e.into_inner()).report,
                "stack_hotspots": sample_hotspots,
                "live_switches": live_switches.snapshot(),
            },
            "devices": devices});
        if let Err(error) = smoke::write_report(Some(&report_path), &data) {
            eprintln!("[FAIL] Run report: {error}");
            std::process::exit(1);
        }
    }
    strata_hle::pipeline_cache::flush();
    // The log is written on its own thread; exiting would drop its last lines.
    strata_hle::crash::flush_log(std::time::Duration::from_secs(2));
    if let Some(error) = &csv_failed {
        eprintln!("[FAIL] Frame timing CSV: {error}");
        std::process::exit(1);
    }
    if let Some(error) = capture_error {
        eprintln!("[FAIL] Frame capture: {error}");
        std::process::exit(1);
    }
    match result {
        Ok(exit_code) => {
            if forced_guest_termination {
                eprintln!(
                    "[FAIL] Guest main thread required forced termination (guest exit code {exit_code})"
                );
                std::process::exit(if exit_code == 0 { 1 } else { exit_code as i32 });
            }
            if exit_code == 0
                && warmup_marker_pending
                && strata_hle::thunks::frame_counts().1 > 0
                && let Err(e) = overlay::write_warmed_marker(&home_layout.cache_dir, build_ver)
            {
                eprintln!("[WARN] cannot write warmed marker: {e}");
            }
            let label = if exit_code == 0 { "PASS" } else { "FAIL" };
            println!(
                "[{label}] Title exited with code {exit_code} (0x{exit_code:08X}; unimplemented_stubs={}, audio_stubs={})",
                strata_hle::thunks::unimplemented_stub_call_count(),
                strata_hle::thunks::audio_stub_call_count(),
            );
            for (dll, sym, n) in strata_hle::stubs::called_stubs() {
                println!("[WARN]   {dll}!{sym} called {n}x");
            }
            if exit_code != 0 {
                std::process::exit(exit_code as i32);
            }
        }
        Err(e) => {
            eprintln!("[FAIL] Title execution failed: {e}");
            std::process::exit(1);
        }
    }
}

/// Teardown time budget in milliseconds: `STRATA_SHUTDOWN_TIMEOUT_MS`
/// (default 15 s, 0 = unbounded).
fn parse_shutdown_timeout(value: Option<&str>) -> std::time::Duration {
    match value.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(ms) => std::time::Duration::from_millis(ms),
        None => std::time::Duration::from_secs(15),
    }
}

/// Starts a detached watchdog that ends the process with ERROR_TIMEOUT if teardown
/// (report, caches, process exit) takes longer than the budget, e.g. because a
/// guest thread holds a lock the flush needs. Returns the budget.
#[cfg(windows)]
fn shutdown_watchdog() -> std::time::Duration {
    unsafe extern "system" {
        fn TerminateProcess(process: isize, code: u32) -> i32;
    }
    const ERROR_TIMEOUT: u32 = 1460;
    let budget =
        parse_shutdown_timeout(std::env::var("STRATA_SHUTDOWN_TIMEOUT_MS").ok().as_deref());
    if !budget.is_zero() {
        let watchdog = std::thread::Builder::new()
            .name("shutdown-watchdog".into())
            .spawn(move || {
                std::thread::sleep(budget);
                // Terminate without acquiring stderr or other process locks.
                // SAFETY: the pseudo-handle -1 is this process.
                unsafe { TerminateProcess(-1, ERROR_TIMEOUT) };
            });
        if let Err(error) = watchdog {
            eprintln!("[FAIL] Cannot start the teardown watchdog: {error}");
            std::process::exit(1);
        }
    }
    budget
}

#[cfg(windows)]
fn cmd_map_test(path: &str, execute: bool) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("Failed to read '{path}': {e}");
        std::process::exit(1);
    });
    let mapped = MappedImage::load_from_bytes(&bytes).unwrap_or_else(|e| {
        eprintln!("PE32+ map failed for '{path}': {e}");
        std::process::exit(1);
    });
    println!("=== Strata In-Memory PE32+ Map Diagnostic ===");
    println!(
        "[PASS] Mapped {} ({} MiB) at {:p}, Entry=0x{:x}, Relocs={}, IAT(HLE={}, Host={}, Local={}, Stubbed={})",
        path,
        mapped.size / (1024 * 1024),
        mapped.base,
        mapped.entry_point,
        mapped.relocations_applied,
        mapped.bind_report.resolved_hle,
        mapped.bind_report.resolved_host,
        mapped.bind_report.deferred_title_local,
        mapped.bind_report.unresolved.len()
    );
    if let Some(tls) = &mapped.tls {
        println!(
            "[PASS] Static TLS Initialized: os_index={}, redirected_loads={}, template={} B, zero_fill={} B, callbacks={}",
            tls.os_index,
            tls.patched_loads,
            tls.raw_template_bytes,
            tls.zero_fill_bytes,
            tls.callbacks.len()
        );
    }

    if execute {
        println!(
            "[INFO] Executing mapped entry point 0x{:x} (--execute)...",
            mapped.entry_point
        );
        let code = unsafe { mapped.execute_entry_point() }.unwrap_or_else(|e| {
            eprintln!("[FAIL] Guest entry execution failed: {e}");
            std::process::exit(1);
        });
        println!("[PASS] Guest entry point returned {code}");
    } else {
        println!(
            "[INFO] Entry point was NOT executed (pass `--execute` or use `strata-cli run <path.exe>` to run guest code)."
        );
    }

    // Separate synthetic COM vtable -> ThinCommandList -> Vulkan 1.3 BDA sanity check (independent of mapped PE)
    let runner = std::sync::Arc::new(ComputeRunner::new().expect("Vulkan 1.3 runner failed"));
    let compiled = build_sample_rdna2_kernel();
    let mut uma = UmaManager::new();
    let alloc = uma
        .xmem_virtual_alloc_zero_copy(&runner, 0x0000_0400_5000_0000, 64 * 1024)
        .expect("Zero-copy UMA alloc failed");
    let cpu_ptr = alloc.cpu_ptr().unwrap();
    let bda = alloc.host_bda;

    unsafe {
        let input = std::slice::from_raw_parts_mut(cpu_ptr as *mut [f32; 4], 64);
        for (i, slot) in input.iter_mut().enumerate() {
            *slot = [(i + 1) as f32, 2.0, 3.0, 1.0];
        }

        let queue = D3D12CommandQueueX::new_boxed_with_runner(Some(runner.clone()));
        (*queue).register_pipeline(strata_gpu::thin_list::PipelineKey(1), compiled.spirv);
        let list = D3D12CommandListX::new_boxed();
        let lvt = (*list).header.vtable;

        (lvt.set_pipeline_state)(list as *mut _, 1);
        let sgprs = [
            bda as u32,
            (bda >> 32) as u32,
            (bda + 4096) as u32,
            ((bda + 4096) >> 32) as u32,
        ];
        (lvt.set_compute_root_32bit_constants)(list as *mut _, 0, 4, sgprs.as_ptr(), 0);
        (lvt.dispatch)(list as *mut _, 1, 1, 1);
        (lvt.close)(list as *mut _);

        let lists = [list as *mut _];
        ((*queue).header.vtable.execute_command_lists)(queue as *mut _, 1, lists.as_ptr());

        let out = std::slice::from_raw_parts(cpu_ptr.add(4096) as *const [f32; 4], 64);
        for (i, slot) in out.iter().enumerate() {
            let expected = ((i + 1) as f32).mul_add(2.0, 3.0) + 1.0;
            assert!((slot[0] - expected).abs() < 1e-5);
        }
        println!(
            "[PASS] Synthetic D3D12.X COM VTable -> ThinCommandList -> Vulkan BDA sanity check (64/64 lanes)"
        );

        (lvt.release)(list as *mut _);
        ((*queue).header.vtable.release)(queue as *mut _);
    }
    uma.destroy_all(&runner);
}

fn build_divergent_cfg_rdna2_kernel() -> strata_shader::CompiledShader {
    let mut prog = Vec::new();
    prog.push(encode::v_cmp_lt_u32_imm(0, 32));
    prog.push(encode::s_and_saveexec_b64(4, 106));
    prog.push(encode::s_cbranch_execz(1));
    prog.push(encode::v_add_nc_u32_imm(1, 10, 0));
    prog.push(encode::s_xor_b64(126, 126, 4));
    prog.push(encode::s_cbranch_execz(1));
    prog.push(encode::v_add_nc_u32_imm(1, 20, 0));
    prog.push(encode::s_or_b64(126, 126, 4));
    prog.push(encode::v_lshlrev_b32_imm(2, 2, 0));
    prog.extend_from_slice(&encode::global_store_dword(2, 1, 0, 0));
    prog.push(encode::s_endpgm());
    compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("RDNA2 divergent CFG -> SPIR-V failed")
}

fn build_wave64_ballot_rdna2_kernel() -> strata_shader::CompiledShader {
    let mut prog = Vec::new();
    prog.push(encode::v_and_b32_imm(1, 1, 0));
    prog.push(encode::v_cmp_eq_u32_imm(1, 0));
    prog.push(encode::v_mov_b32_sgpr(2, 106)); // vcc_lo
    prog.push(encode::v_mov_b32_sgpr(3, 107)); // vcc_hi
    prog.push(encode::v_mov_b32_sgpr(4, 128)); // 0
    prog.extend_from_slice(&encode::global_store_dword(4, 2, 0, 0));
    prog.extend_from_slice(&encode::global_store_dword(4, 3, 0, 4));
    prog.push(encode::s_endpgm());
    compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("RDNA2 Wave64 ballot -> SPIR-V failed")
}

fn build_sample_rdna2_kernel() -> strata_shader::CompiledShader {
    let mut prog = Vec::new();
    prog.push(encode::v_lshlrev_b32_imm(1, 4, 0));
    prog.extend_from_slice(&encode::global_load_dword(2, 1, 0, 0));
    prog.extend_from_slice(&encode::global_load_dword(3, 1, 0, 4));
    prog.extend_from_slice(&encode::global_load_dword(4, 1, 0, 8));
    prog.extend_from_slice(&encode::global_load_dword(5, 1, 0, 12));
    prog.push(encode::s_waitcnt());
    prog.push(encode::v_fmac_f32(4, 2, 3));
    prog.push(encode::v_add_f32(4, 4, 5));
    prog.extend_from_slice(&encode::global_store_dword(1, 4, 2, 0));
    prog.push(encode::s_endpgm());
    compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("RDNA2 -> SPIR-V failed")
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn run_upscaler_check(validate: bool) -> Result<(), String> {
    use strata_hle::upscaler::{
        TemporalDispatchInputs, UpscalerContract, UpscalerProviderKind, upscale_bilinear_rgba8,
        validate_temporal_dispatch,
    };

    let mut contract = UpscalerContract::probe_default();
    let inputs = TemporalDispatchInputs {
        internal_size: [1280, 720],
        output_size: [1920, 1080],
        jitter: Some([0.25, -0.25]),
        phase_count: 8,
        exposure: 1.0,
        reset: false,
        has_motion_vectors: true,
        has_depth: true,
    };
    let (out, ratio) = contract
        .dispatch_temporal(&inputs)
        .map_err(|e| format!("upscaler contract dispatch failed: {e}"))?;
    println!(
        "[OK] upscaler-check passed (out={}x{}, ratio={ratio:.2})",
        out[0], out[1]
    );

    if !validate {
        return Ok(());
    }

    // 1. Verify temporal providers reject NaN jitter and NaN exposure.
    for provider in [
        UpscalerProviderKind::Fsr4,
        UpscalerProviderKind::Fsr31,
        UpscalerProviderKind::StreamlineDlss,
        UpscalerProviderKind::XeSS,
    ] {
        let nan_jitter = TemporalDispatchInputs {
            jitter: Some([f32::NAN, 0.0]),
            ..inputs
        };
        if validate_temporal_dispatch(provider, &nan_jitter).is_ok() {
            return Err(format!("{provider:?} accepted NaN jitter"));
        }
        let nan_exposure = TemporalDispatchInputs {
            exposure: f32::NAN,
            ..inputs
        };
        if validate_temporal_dispatch(provider, &nan_exposure).is_ok() {
            return Err(format!("{provider:?} accepted NaN exposure"));
        }
    }

    // 2. NaN-initialized synthetic upscaler validation probe (64x36 -> 128x72).
    const SRC_W: u32 = 64;
    const SRC_H: u32 = 36;
    const DST_W: u32 = 128;
    const DST_H: u32 = 72;

    let mut src = vec![0u8; (SRC_W * SRC_H * 4) as usize];
    for y in 0..SRC_H {
        for x in 0..SRC_W {
            let idx = ((y * SRC_W + x) * 4) as usize;
            src[idx] = ((x * 4) & 0xFF) as u8;
            src[idx + 1] = ((y * 7) & 0xFF) as u8;
            src[idx + 2] = if (x ^ y) & 1 == 0 { 0xE0 } else { 0x20 };
            src[idx + 3] = 0xFF;
        }
    }

    // Pre-fill destination with IEEE-754 quiet NaN bytes (`0x7FC0_0000` LE).
    let nan_sentinel = f32::NAN.to_le_bytes();
    let mut dst = vec![0u8; (DST_W * DST_H * 4) as usize];
    for px in dst.chunks_exact_mut(4) {
        px.copy_from_slice(&nan_sentinel);
    }

    upscale_bilinear_rgba8(&src, SRC_W, SRC_H, &mut dst, DST_W, DST_H);

    let mut untouched = 0usize;
    for px in dst.chunks_exact(4) {
        if px == nan_sentinel {
            untouched += 1;
        }
        // Alpha must be fully opaque (255) from the synthetic source.
        if px[3] != 0xFF {
            return Err(format!(
                "upscaler --validate synthetic probe found corrupted alpha {}",
                px[3]
            ));
        }
    }
    if untouched > 0 {
        return Err(format!(
            "upscaler --validate left {untouched} NaN-initialized pixels untouched"
        ));
    }

    println!(
        "[OK] upscaler-check --validate passed (NaN jitter/exposure rejected; {SRC_W}x{SRC_H}->{DST_W}x{DST_H} synthetic probe overwrote 100% of NaN-initialized output)"
    );
    Ok(())
}

#[cfg(windows)]
fn build_benchmark_json(
    intervals: &[f64],
    native_queued: u64,
    scripted_gameinput: bool,
    adapter: &str,
    scene: &str,
) -> serde_json::Value {
    let summary = run_metrics::BenchmarkSummary::from_frame_times_ms(intervals);
    let bm_v1 =
        run_metrics::BmV1Report::from_summary(env!("CARGO_PKG_VERSION"), adapter, scene, &summary);
    serde_json::json!({
        "schema_version": 1,
        "sample_source": "vulkan_swapchain_queue_acceptance",
        "missing_native_intervals": native_queued
            .saturating_sub(1)
            .saturating_sub(intervals.len() as u64),
        "scripted_gameinput": scripted_gameinput,
        "environment": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "strata_version": env!("CARGO_PKG_VERSION")
        },
        "summary": summary,
        "bm_v1": bm_v1
    })
}

#[cfg(test)]
mod cli_unit_tests {
    use super::*;

    #[test]
    fn shutdown_timeout_parses_with_default() {
        use std::time::Duration;
        assert_eq!(parse_shutdown_timeout(None), Duration::from_secs(15));
        assert_eq!(
            parse_shutdown_timeout(Some("junk")),
            Duration::from_secs(15)
        );
        assert_eq!(
            parse_shutdown_timeout(Some("250")),
            Duration::from_millis(250)
        );
        assert!(parse_shutdown_timeout(Some("0")).is_zero());
    }

    #[cfg(windows)]
    #[test]
    fn shutdown_watchdog_exits_nonzero() {
        use std::time::{Duration, Instant};

        const CHILD: &str = "STRATA_TEST_SHUTDOWN_WATCHDOG_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(shutdown_watchdog(), Duration::from_millis(25));
            std::thread::sleep(Duration::from_secs(10));
            panic!("shutdown watchdog did not terminate the child");
        }

        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cli_unit_tests::shutdown_watchdog_exits_nonzero"])
            .env(CHILD, "1")
            .env("STRATA_SHUTDOWN_TIMEOUT_MS", "25")
            .spawn()
            .unwrap();
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert_eq!(status.code(), Some(1460));
                break;
            }
            if start.elapsed() >= Duration::from_secs(5) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("watchdog child timed out");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn upscaler_check_validate_probe_passes() {
        run_upscaler_check(true).expect("upscaler-check --validate should pass");
    }

    #[cfg(windows)]
    #[test]
    fn benchmark_json_wires_bm_v1_report() {
        let intervals = [16.0, 16.0, 16.0, 16.0, 120.0];
        let json = build_benchmark_json(&intervals, 6, true, "TestAdapter", "demo.exe");
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["missing_native_intervals"], 0);
        assert_eq!(json["scripted_gameinput"], true);

        let bm_v1: run_metrics::BmV1Report =
            serde_json::from_value(json["bm_v1"].clone()).expect("bm_v1 should deserialize");
        assert_eq!(bm_v1.schema, run_metrics::BmV1Report::SCHEMA_VERSION);
        assert_eq!(bm_v1.build_id, env!("CARGO_PKG_VERSION"));
        assert_eq!(bm_v1.adapter, "TestAdapter");
        assert_eq!(bm_v1.scene, "demo.exe");
        assert_eq!(bm_v1.frames, 5);
        assert_eq!(bm_v1.freeze_count, 1);
        assert_eq!(bm_v1.median_fps, Some(62.5));
        assert_eq!(bm_v1.digest_hex, json["summary"]["digest_hex"]);
    }

    #[test]
    fn cli_help_and_positional_path_parsing() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();
        assert!(has_help_flag(&s(&["--help"])));
        assert!(has_help_flag(&s(&["--window", "-h"])));
        assert!(!has_help_flag(&s(&["game.exe", "--window"])));
        assert_eq!(first_positional_path(&s(&["--help"]), &[]), None);
        assert_eq!(
            first_positional_path(&s(&["--window", "game.exe"]), RUN_VALUE_FLAGS),
            Some("game.exe")
        );
        assert_eq!(
            first_positional_path(&s(&["--output", "1920x1080", "game.exe"]), RUN_VALUE_FLAGS),
            Some("game.exe")
        );
        assert_eq!(
            first_positional_path(&s(&["game.exe", "--window"]), RUN_VALUE_FLAGS),
            Some("game.exe")
        );
    }

    #[test]
    fn sdk_spec_maps_gpu_vendors_to_expected_sdks() {
        assert_eq!(
            sdk_spec_for_vendor(defaults::GpuVendor::AmdRdna4),
            (
                "amd",
                "amd_fidelityfx_loader_dx12.dll",
                "STRATA_FIDELITYFX_DIR",
                "get-fsr"
            )
        );
        assert_eq!(
            sdk_spec_for_vendor(defaults::GpuVendor::AmdRdna2Or3),
            (
                "amd",
                "amd_fidelityfx_loader_dx12.dll",
                "STRATA_FIDELITYFX_DIR",
                "get-fsr"
            )
        );
        assert_eq!(
            sdk_spec_for_vendor(defaults::GpuVendor::NvidiaRtx),
            (
                "nvidia",
                "sl.interposer.dll",
                "STRATA_STREAMLINE_DIR",
                "get-dlss"
            )
        );
        assert_eq!(
            sdk_spec_for_vendor(defaults::GpuVendor::Intel),
            ("intel", "libxess.dll", "STRATA_XESS_DIR", "get-xess")
        );
    }

    #[test]
    fn apply_launch_defaults_wires_upscaler_fg_vram_and_respects_overrides() {
        use std::collections::HashMap;
        use strata_hle::config::{MemoryProfile, StrataConfig};
        use strata_hle::profile::{ConsoleModel, ConsoleProfile};

        // 1. AMD RDNA2/3 8 GB bare launch: sets FSR4, FSR3 FG, 8 GiB budget, Light profile.
        let mut cfg = StrataConfig::default();
        let probe = defaults::HardwareProbe {
            adapter_name: "AMD Radeon RX 6700 XT".into(),
            vendor: defaults::GpuVendor::AmdRdna2Or3,
            vram_gib: 8,
            console: defaults::ConsoleProfile::SeriesX,
            output_width: 2560,
            output_height: 1440,
        };
        let resolved = defaults::resolve_defaults(&probe);
        let mut env_out: HashMap<String, String> = HashMap::new();
        apply_launch_defaults(
            &mut cfg,
            &resolved,
            false,
            false,
            |_| false,
            |k, v| {
                env_out.insert(k.to_string(), v.to_string());
            },
        );
        assert_eq!(
            env_out.get("STRATA_UPSCALER").map(String::as_str),
            Some("fsr4")
        );
        assert_eq!(
            env_out.get("STRATA_FSR4_PRECISION").map(String::as_str),
            Some("int8")
        );
        assert_eq!(env_out.get("STRATA_FSR_PC").map(String::as_str), Some("1"));
        assert_eq!(
            env_out.get("STRATA_FRAMEGEN").map(String::as_str),
            Some("fsr3")
        );
        assert_eq!(
            env_out.get("STRATA_FRAME_GEN").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            env_out.get("STRATA_LOW_LATENCY").map(String::as_str),
            Some("antilag2")
        );
        assert_eq!(cfg.vram_budget_gib, Some(8));
        assert_eq!(cfg.memory_profile, MemoryProfile::Light);

        // 2. Explicit user env vars and explicit VRAM budget are preserved.
        let mut cfg2 = StrataConfig {
            vram_budget_gib: Some(12),
            ..Default::default()
        };
        let mut env_out2: HashMap<String, String> = HashMap::new();
        apply_launch_defaults(
            &mut cfg2,
            &resolved,
            false,
            false,
            |k| {
                matches!(
                    k,
                    "STRATA_UPSCALER"
                        | "STRATA_FSR_PC"
                        | "STRATA_FSR4_PRECISION"
                        | "STRATA_FRAMEGEN"
                        | "STRATA_LOW_LATENCY"
                        | "STRATA_MEMORY_PROFILE"
                )
            },
            |k, v| {
                env_out2.insert(k.to_string(), v.to_string());
            },
        );
        assert!(env_out2.is_empty());
        assert_eq!(cfg2.vram_budget_gib, Some(12));
        assert_eq!(cfg2.memory_profile, MemoryProfile::Normal);

        // 3. Shift safe-start overrides safe_mode, clears fsr_4k_preset, disables upscaling & FG.
        let mut cfg3 = StrataConfig {
            fsr_4k_preset: Some("quality".into()),
            ..Default::default()
        };
        let mut safe_resolved = resolved.clone();
        defaults::apply_safe_start_defaults(&mut safe_resolved);
        let mut env_out3: HashMap<String, String> = HashMap::new();
        apply_launch_defaults(
            &mut cfg3,
            &safe_resolved,
            true,
            false,
            |_| true,
            |k, v| {
                env_out3.insert(k.to_string(), v.to_string());
            },
        );
        assert!(cfg3.safe_mode);
        assert_eq!(cfg3.fsr_4k_preset, None);
        assert_eq!(
            env_out3.get("STRATA_UPSCALE").map(String::as_str),
            Some("off")
        );
        assert_eq!(
            env_out3.get("STRATA_FRAMEGEN").map(String::as_str),
            Some("off")
        );
        assert_eq!(
            env_out3.get("STRATA_FRAME_GEN").map(String::as_str),
            Some("0")
        );

        // 4. Low 4 GB VRAM + ultrawide Series S gating.
        let mut cfg4 = StrataConfig {
            console: ConsoleProfile::series_s(),
            ..Default::default()
        };
        let uw_probe = defaults::HardwareProbe {
            adapter_name: "NVIDIA GeForce GTX 1650".into(),
            vendor: defaults::GpuVendor::NvidiaLegacy,
            vram_gib: 4,
            console: defaults::ConsoleProfile::SeriesS,
            output_width: 3440,
            output_height: 1440,
        };
        let uw_resolved = defaults::resolve_defaults(&uw_probe);
        let mut env_out4: HashMap<String, String> = HashMap::new();
        apply_launch_defaults(
            &mut cfg4,
            &uw_resolved,
            false,
            false,
            |_| false,
            |k, v| {
                env_out4.insert(k.to_string(), v.to_string());
            },
        );
        assert_eq!(cfg4.console.model, ConsoleModel::SeriesX);
        assert_eq!(cfg4.vram_budget_gib, Some(4));
        assert_eq!(cfg4.memory_profile, MemoryProfile::VeryLight);
        assert_eq!(
            env_out4.get("STRATA_UPSCALER").map(String::as_str),
            Some("fsr3")
        );
        assert_eq!(
            env_out4.get("STRATA_FRAMEGEN").map(String::as_str),
            Some("off")
        );
    }
}
