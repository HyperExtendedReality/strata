// Build-time Slang -> SPIR-V 1.6 compiler for Strata internal runtime shaders.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// Keep the reported compiler options and the actual invocation in sync.
const COMMON_FLAGS: &[&str] = &[
    "-target",
    "spirv",
    "-profile",
    "spirv_1_6",
    "-fvk-use-entrypoint-name",
    "-O2",
];

const SHADERS: &[(&str, &str, &str, &str)] = &[
    ("dirty_hash.slang", "dirty_hash.spv", "main", "compute"),
    ("mirror_diff.slang", "mirror_diff.spv", "main", "compute"),
    ("card_back.slang", "card_back.spv", "main", "compute"),
    (
        "card_back_pick.slang",
        "card_back_pick.spv",
        "main",
        "compute",
    ),
    (
        "card_back_merge.slang",
        "card_back_merge.spv",
        "main",
        "compute",
    ),
    ("detile.slang", "detile.spv", "main", "compute"),
    ("table_retile.slang", "table_retile.spv", "main", "compute"),
    (
        "copy_elements.slang",
        "copy_elements.spv",
        "main",
        "compute",
    ),
    ("bvh_oracle.slang", "bvh_oracle.spv", "main", "compute"),
    ("ray_probe.slang", "ray_probe.spv", "main", "compute"),
    ("bma_mapping.slang", "bma_mapping.spv", "main", "compute"),
    (
        "clamp_indirect.slang",
        "clamp_indirect.spv",
        "main",
        "compute",
    ),
    (
        "clamp_dispatch_indirect.slang",
        "clamp_dispatch_indirect.spv",
        "main",
        "compute",
    ),
    ("tex_convert.slang", "tex_convert.spv", "main", "compute"),
    ("mip_gen.slang", "mip_gen.spv", "main", "compute"),
    ("msaa_resolve.slang", "msaa_resolve.spv", "main", "compute"),
    (
        "chunk_dirty_hash.slang",
        "chunk_dirty_hash.spv",
        "main",
        "compute",
    ),
    (
        "scatter_upload.slang",
        "scatter_upload.spv",
        "main",
        "compute",
    ),
    ("scatter_copy.slang", "scatter_copy.spv", "main", "compute"),
    ("rect_expand.slang", "rect_expand.spv", "main", "compute"),
    (
        "ambient_clamp.slang",
        "ambient_clamp.spv",
        "main",
        "compute",
    ),
    ("field_clear.slang", "field_clear.spv", "main", "compute"),
    (
        "field_picture.slang",
        "field_picture.spv",
        "main",
        "compute",
    ),
    (
        "field_remembered.slang",
        "field_remembered.spv",
        "main",
        "compute",
    ),
    ("field_cells.slang", "field_cells.spv", "main", "compute"),
    ("field_leaf.slang", "field_leaf.spv", "main", "compute"),
    (
        "field_coarsen.slang",
        "field_coarsen.spv",
        "main",
        "compute",
    ),
    ("field_join.slang", "field_join.spv", "main", "compute"),
    ("field_top.slang", "field_top.spv", "main", "compute"),
    ("field_back.slang", "field_back.spv", "main", "compute"),
    ("field_finer.slang", "field_finer.spv", "main", "compute"),
    ("field_leave.slang", "field_leave.spv", "main", "compute"),
    ("tri_gather.slang", "tri_gather.spv", "main", "compute"),
    ("tri_select.slang", "tri_select.spv", "main", "compute"),
    ("light_far.slang", "light_far.spv", "main", "compute"),
    ("light_finest.slang", "light_finest.spv", "main", "compute"),
    (
        "light_coarser.slang",
        "light_coarser.spv",
        "main",
        "compute",
    ),
    (
        "light_cascade.slang",
        "light_cascade.spv",
        "main",
        "compute",
    ),
    ("light_join.slang", "light_join.spv", "main", "compute"),
    ("light_beams.slang", "light_beams.spv", "main", "compute"),
    ("light_proof.slang", "light_proof.spv", "main", "compute"),
    ("light_spread.slang", "light_spread.spv", "main", "compute"),
    (
        "cortao_depths.slang",
        "cortao_depths.spv",
        "main",
        "compute",
    ),
    ("cortao_look.slang", "cortao_look.spv", "main", "compute"),
    (
        "cortao_filter.slang",
        "cortao_filter.spv",
        "main",
        "compute",
    ),
    (
        "ambient_fallback.slang",
        "ambient_fallback.spv",
        "main",
        "compute",
    ),
    (
        "reflection_limit.slang",
        "reflection_limit.spv",
        "main",
        "compute",
    ),
    ("overlay_hud.slang", "overlay_hud.spv", "main", "compute"),
    (
        "bcpack_decode.slang",
        "bcpack_decode.spv",
        "main",
        "compute",
    ),
    ("upscale_easu.slang", "upscale_easu.spv", "main", "compute"),
    ("upscale_rcas.slang", "upscale_rcas.spv", "main", "compute"),
    ("oidn_denoise.slang", "oidn_denoise.spv", "main", "compute"),
    (
        "oidn_temporal.slang",
        "oidn_temporal.spv",
        "main",
        "compute",
    ),
    (
        "surface_cache.slang",
        "surface_cache.spv",
        "main",
        "compute",
    ),
    ("cas_9tap.slang", "cas_9tap.spv", "main", "compute"),
    (
        "frame_interpolate.slang",
        "frame_interpolate.spv",
        "main",
        "compute",
    ),
    ("compose_vs.slang", "compose_vs.spv", "main", "vertex"),
    ("compose_fs.slang", "compose_fs.spv", "main", "fragment"),
    ("hdr_to_sdr.slang", "hdr_to_sdr.spv", "main", "compute"),
    (
        "present_blit.slang",
        "present_blit_vs.spv",
        "main_vs",
        "vertex",
    ),
    (
        "present_blit.slang",
        "present_blit_fs.spv",
        "main_fs",
        "fragment",
    ),
    (
        "depth24_convert.slang",
        "depth24_convert.spv",
        "main",
        "compute",
    ),
    ("rgb9e5_pack.slang", "rgb9e5_pack.spv", "main", "compute"),
    (
        "mesh_indirect_task.slang",
        "mesh_indirect_task.spv",
        "main",
        "amplification",
    ),
    (
        "upscale_bilinear.slang",
        "upscale_bilinear.spv",
        "main",
        "compute",
    ),
];

fn find_slangc() -> PathBuf {
    if let Some(path) = env::var_os("STRATA_SLANGC") {
        let compiler = PathBuf::from(path);
        // Explicit overrides can also be executable names resolved through PATH.
        // Track the resolved file so replacing it invalidates Cargo's output.
        if compiler.components().count() == 1
            && !compiler.is_file()
            && let Some(path) = env::var_os("PATH")
            && let Some(resolved) = resolve_named_on_path(&path, &compiler)
        {
            return resolved;
        }
        return compiler;
    }
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let relative = if cfg!(windows) {
            "Bin/slangc.exe"
        } else {
            "bin/slangc"
        };
        let candidate = Path::new(&sdk).join(relative);
        if candidate.exists() {
            return candidate;
        }
    }
    // Cargo must watch the resolved executable, not the bare PATH command.
    // Otherwise replacing a compiler in place leaves old SPIR-V in OUT_DIR.
    if let Some(path) = env::var_os("PATH")
        && let Some(executable) = resolve_on_path(&path, cfg!(windows))
    {
        return executable;
    }
    PathBuf::from("slangc")
}

fn resolve_on_path(path: &std::ffi::OsStr, windows: bool) -> Option<PathBuf> {
    let name = if windows { "slangc.exe" } else { "slangc" };
    resolve_named_on_path(path, Path::new(name))
}

fn resolve_named_on_path(path: &std::ffi::OsStr, name: &Path) -> Option<PathBuf> {
    for directory in env::split_paths(path) {
        let candidate = directory.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        if cfg!(windows) && name.extension().is_none() {
            let executable = candidate.with_extension("exe");
            if executable.is_file() {
                return Some(executable);
            }
        }
    }
    None
}

fn query_slangc_version(slangc: &Path) -> (String, bool) {
    for flag in ["-v", "--version"] {
        if let Ok(out) = Command::new(slangc).arg(flag).output() {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let combined = if !stdout.trim().is_empty() {
                    stdout.trim().to_string()
                } else {
                    stderr.trim().to_string()
                };
                if !combined.is_empty() {
                    return (
                        combined.lines().next().unwrap_or("unknown").to_string(),
                        true,
                    );
                }
            }
            // Executable launched; treat `-v` exit as usable only when `-v` ran.
            if flag == "-v" {
                return ("unknown".to_string(), true);
            }
        }
    }
    ("unknown".to_string(), false)
}

/// Parse a literal preprocessor include, including whitespace between `#` and `include`.
fn literal_include(line: &str) -> Option<&str> {
    let directive = line.trim_start().strip_prefix('#')?.trim_start();
    let rest = directive.strip_prefix("include")?;
    // Do not mistake another directive, such as `include_next`, for an include.
    if rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let rest = rest.trim_start();
    let (inner, terminator) = rest
        .strip_prefix('"')
        .map(|s| (s, '"'))
        .or_else(|| rest.strip_prefix('<').map(|s| (s, '>')))?;
    let end = inner.find(terminator)?;
    Some(&inner[..end])
}

/// Recursively collect literal includes relative to the including file or shader directory.
fn collect_transitive_includes(shader_dir: &Path, file: &Path, seen: &mut BTreeSet<PathBuf>) {
    let Ok(canonical) = fs::canonicalize(file) else {
        return;
    };
    if !seen.insert(canonical) {
        return;
    }
    let Ok(contents) = fs::read_to_string(file) else {
        return;
    };
    let parent = file.parent().unwrap_or(shader_dir);
    for line in contents.lines() {
        if let Some(inc_rel) = literal_include(line) {
            let candidate = parent.join(inc_rel);
            let resolved = if candidate.exists() {
                candidate
            } else {
                shader_dir.join(inc_rel)
            };
            if resolved.exists() {
                collect_transitive_includes(shader_dir, &resolved, seen);
            } else {
                // Slang may resolve it elsewhere (a module or search path);
                // it is then not tracked for rebuilds, so say so.
                println!(
                    "cargo:warning=unresolved Slang include `{inc_rel}` in {}: not tracked for rebuilds",
                    file.display()
                );
            }
        }
    }
}

/// FNV-1a 64 of `bytes`, for the build provenance manifest.
fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A path relative to `root` with `/` separators, so the manifest is the
/// same on every host and checkout location.
fn relative_display(root: &Path, path: &Path) -> String {
    let root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    path.strip_prefix(&root)
        .unwrap_or(path)
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Returns true if a Slang source line contains an `import` token outside a
/// leading `//` comment. Used conservatively to decide whether a shader's
/// cache key must include the full local source inventory hash.
fn source_uses_import(contents: &str) -> bool {
    for line in contents.lines() {
        let code = line.split("//").next().unwrap_or("");
        let mut tokens = code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        if tokens.any(|t| t == "import") {
            return true;
        }
    }
    false
}

/// Deterministic per-shader cache key covering compiler identity, flags,
/// entry/stage, transitive `#include` contents, and (when `import` is present)
/// the full local source inventory hash.
#[allow(clippy::too_many_arguments)]
fn shader_cache_key(
    compiler_hash: u64,
    version: &str,
    flags: &str,
    src_name: &str,
    entry: &str,
    stage: &str,
    source_hashes: &[(String, u64)],
    inventory_hash: Option<u64>,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        h = (h ^ 0xff).wrapping_mul(0x0100_0000_01b3);
    };
    feed(&compiler_hash.to_le_bytes());
    feed(version.as_bytes());
    feed(flags.as_bytes());
    feed(src_name.as_bytes());
    feed(entry.as_bytes());
    feed(stage.as_bytes());
    for (rel, sh) in source_hashes {
        feed(rel.as_bytes());
        feed(&sh.to_le_bytes());
    }
    if let Some(inv) = inventory_hash {
        feed(b"INV");
        feed(&inv.to_le_bytes());
    }
    h
}

/// Write bytes atomically to `path` via a unique temp file in the same directory.
fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes)?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        // On Windows, `rename` may fail if another process briefly opened the destination.
        if path.exists() {
            return Ok(());
        }
        return Err(e);
    }
    Ok(())
}

/// Record the complete local Slang source inventory. Slang `import` resolves
/// modules independently of textual `#include`, so an include graph alone
/// cannot describe every source that could affect compilation. This inventory
/// deliberately includes unused modules as well; it makes no claim that each
/// file is a dependency of every entry point.
fn append_source_inventory(manifest: &mut String, shader_dir: &Path) -> std::io::Result<u64> {
    fn visit(dir: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                visit(&entry.path(), files)?;
            } else if kind.is_file() && entry.path().extension().is_some_and(|ext| ext == "slang") {
                files.push(entry.path());
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    visit(shader_dir, &mut files)?;
    files.sort();
    let mut inv_text = String::new();
    for file in files {
        let bytes = fs::read(&file)?;
        let canonical = fs::canonicalize(&file)?;
        inv_text.push_str(&format!(
            "inventory {} {:016x}\n",
            relative_display(shader_dir, &canonical),
            fnv64(&bytes)
        ));
    }
    manifest.push_str(&inv_text);
    Ok(fnv64(inv_text.as_bytes()))
}

/// Provenance of one build: compiler identity, options, and for each output
/// the entry, stage and every transitively included source with its hash.
/// Contains no absolute paths or timestamps.
fn build_manifest(
    shader_dir: &Path,
    compiler_name: &str,
    version: &str,
    flags: &str,
    per_shader: &[(&str, &str, &str, &str, BTreeSet<PathBuf>)],
) -> String {
    let mut out = format!(
        "slangc {compiler_name}
version {version}
flags {flags}
"
    );
    for (src, spv, entry, stage, files) in per_shader {
        out.push_str(&format!(
            "shader {src} -> {spv} entry {entry} stage {stage}
"
        ));
        for file in files {
            let hash = fs::read(file).map_or(0, |bytes| fnv64(&bytes));
            out.push_str(&format!(
                "  source {} {hash:016x}
",
                relative_display(shader_dir, file)
            ));
        }
    }
    out
}

/// Bind the manifest to the actual compiler and output bytes, including when
/// modules came from the precompiled fallback instead of the compiler.
fn append_artifact_provenance(
    manifest: &mut String,
    compiler: Option<&[u8]>,
    outputs: &[(&str, Vec<u8>)],
) {
    match compiler {
        Some(bytes) => manifest.push_str(&format!(
            "source-mode compiled\ncompiler-hash {:016x}\n",
            fnv64(bytes)
        )),
        None => manifest.push_str("source-mode precompiled\n"),
    }
    for (name, bytes) in outputs {
        manifest.push_str(&format!("output {name} {:016x}\n", fnv64(bytes)));
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slangc = find_slangc();
    let (slangc_version, compiler_usable) = query_slangc_version(&slangc);
    let flags = COMMON_FLAGS.join(" ");

    println!("cargo:rerun-if-env-changed=STRATA_SLANGC_REQUIRE_VERSION");
    println!("cargo:rerun-if-env-changed=STRATA_SLANGC_NO_CACHE");
    match env::var("STRATA_SLANGC_REQUIRE_VERSION") {
        // Pin the compiler for reproducible builds (CI, releases).
        Ok(required) if !required.trim().is_empty() => {
            if !slangc_version.contains(required.trim()) {
                panic!(
                    "slangc version `{slangc_version}` ({}) does not match STRATA_SLANGC_REQUIRE_VERSION `{}`",
                    slangc.display(),
                    required.trim()
                );
            }
        }
        _ if slangc_version == "unknown" => println!(
            "cargo:warning=could not query the slangc version ({}); shader provenance is incomplete",
            slangc.display()
        ),
        _ => {}
    }
    println!("cargo:rerun-if-env-changed=STRATA_SLANGC");
    println!("cargo:rerun-if-env-changed=STRATA_SLANG_COVERAGE");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=PATH");
    // Also watch directory membership: a newly added include, module, or
    // generated file can change resolution without changing an existing file.
    // Cargo recursively monitors directory contents for this directive.
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    if slangc.exists() {
        println!("cargo:rerun-if-changed={}", slangc.display());
    }
    println!("cargo:rustc-env=STRATA_SLANGC_VERSION={slangc_version}");
    println!("cargo:rustc-env=STRATA_SLANGC_FLAGS={flags}");

    let mut watched_files = BTreeSet::new();
    let mut per_shader = Vec::with_capacity(SHADERS.len());
    for &(src_name, out_name, entry, stage) in SHADERS {
        let mut files = BTreeSet::new();
        collect_transitive_includes(&shader_dir, &shader_dir.join(src_name), &mut files);
        watched_files.extend(files.iter().cloned());
        per_shader.push((src_name, out_name, entry, stage, files));
    }
    for path in &watched_files {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let compiler_name = slangc
        .file_name()
        .map_or_else(|| "slangc".into(), |n| n.to_string_lossy().into_owned());
    let mut manifest = build_manifest(
        &shader_dir,
        &compiler_name,
        &slangc_version,
        &flags,
        &per_shader,
    );
    let inventory_hash = append_source_inventory(&mut manifest, &shader_dir).unwrap_or_else(|e| {
        panic!(
            "cannot inventory Slang sources in {}: {e}",
            shader_dir.display()
        )
    });

    println!("cargo:rerun-if-env-changed=STRATA_PRECOMPILED_SPV_DIR");
    let precompiled = env::var_os("STRATA_PRECOMPILED_SPV_DIR").map(PathBuf::from);
    if let Some(dir) = &precompiled {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    // A missing compiler is a clear, actionable error unless a precompiled
    // SPIR-V directory is supplied as a documented fallback.
    if !compiler_usable && precompiled.is_none() {
        panic!(
            "slangc not found or not executable ({}). Install the Vulkan SDK / Slang (>= 2024.x),              set STRATA_SLANGC to the compiler, or set STRATA_PRECOMPILED_SPV_DIR to a directory              of prebuilt SPIR-V 1.6 .spv files named as the build outputs.",
            slangc.display()
        );
    }

    let compiler_bytes = compiler_usable.then(|| {
        fs::read(&slangc).unwrap_or_else(|e| {
            panic!(
                "cannot read Slang compiler {} for provenance: {e}",
                slangc.display()
            )
        })
    });
    let compiler_hash = compiler_bytes.as_deref().map_or(0, fnv64);
    let use_cache = compiler_usable
        && env::var("STRATA_SLANGC_NO_CACHE")
            .ok()
            .is_none_or(|v| v.trim().is_empty() || v.trim() == "0");
    let cache_dir = out_dir.join(".slang_cache");
    if use_cache {
        let _ = fs::create_dir_all(&cache_dir);
    }

    let cache_keys: Vec<Option<u64>> = per_shader
        .iter()
        .map(|(src_name, _out_name, entry, stage, files)| {
            if !use_cache {
                return None;
            }
            let mut source_hashes = Vec::with_capacity(files.len());
            let mut uses_import = false;
            for file in files {
                let bytes = fs::read(file).ok()?;
                if let Ok(text) = std::str::from_utf8(&bytes)
                    && source_uses_import(text)
                {
                    uses_import = true;
                }
                source_hashes.push((relative_display(&shader_dir, file), fnv64(&bytes)));
            }
            Some(shader_cache_key(
                compiler_hash,
                &slangc_version,
                &flags,
                src_name,
                entry,
                stage,
                &source_hashes,
                uses_import.then_some(inventory_hash),
            ))
        })
        .collect();

    // Remove stale outputs before building so a failed shader never reuses an old .spv.
    for &(_src_name, out_name, _entry, _stage) in SHADERS {
        let _ = fs::remove_file(out_dir.join(out_name));
    }

    let outputs: Vec<(&str, Vec<u8>)> = if !compiler_usable {
        let dir = precompiled.as_ref().expect("checked above");
        SHADERS
            .iter()
            .map(|&(src_name, out_name, entry, stage)| {
                let from = dir.join(out_name);
                let dst = out_dir.join(out_name);
                println!("cargo:rerun-if-changed={}", from.display());
                fs::copy(&from, &dst).unwrap_or_else(|e| {
                    panic!("precompiled shader {} unavailable: {e}", from.display())
                });
                let bytes = fs::read(&dst)
                    .unwrap_or_else(|e| panic!("{out_name}: compiler produced no output: {e}"));
                if let Err(why) = validate_spirv_entry(&bytes, entry, stage) {
                    panic!("{out_name} (from {src_name}) is not a valid SPIR-V 1.6 module: {why}");
                }
                (out_name, bytes)
            })
            .collect()
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(SHADERS.len())
            .max(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<std::sync::Mutex<Option<Vec<u8>>>> = (0..SHADERS.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= SHADERS.len() {
                        break;
                    }
                    let (src_name, out_name, entry, stage) = SHADERS[i];
                    let dst = out_dir.join(out_name);
                    let cache_path = cache_keys[i]
                        .map(|k| cache_dir.join(format!("{k:016x}.spv")));
                    let cached_bytes = cache_path.as_ref().and_then(|cp| {
                        let b = fs::read(cp).ok()?;
                        validate_spirv_entry(&b, entry, stage).ok()?;
                        Some(b)
                    });
                    let bytes = if let Some(b) = cached_bytes {
                        fs::write(&dst, &b).unwrap_or_else(|e| {
                            panic!("{out_name}: failed writing cached SPIR-V: {e}")
                        });
                        b
                    } else {
                        let src = shader_dir.join(src_name);
                        let output = Command::new(&slangc)
                            .arg(&src)
                            .arg("-I")
                            .arg(&shader_dir)
                            .args(COMMON_FLAGS)
                            .arg("-entry")
                            .arg(entry)
                            .arg("-stage")
                            .arg(stage)
                            .arg("-o")
                            .arg(&dst)
                            .output()
                            .unwrap_or_else(|e| {
                                panic!("failed to invoke slangc ({}): {e}", slangc.display())
                            });
                        if !output.status.success() {
                            panic!(
                                "slangc failed for {src_name}:\nstdout:\n{}\nstderr:\n{}",
                                String::from_utf8_lossy(&output.stdout),
                                String::from_utf8_lossy(&output.stderr),
                            );
                        }
                        let b = fs::read(&dst).unwrap_or_else(|e| {
                            panic!("{out_name}: compiler produced no output: {e}")
                        });
                        if let Err(why) = validate_spirv_entry(&b, entry, stage) {
                            panic!(
                                "{out_name} (from {src_name}) is not a valid SPIR-V 1.6 module: {why}"
                            );
                        }
                        if let Some(cp) = cache_path {
                            let _ = write_file_atomic(&cp, &b);
                        }
                        b
                    };
                    *results[i].lock().unwrap() = Some(bytes);
                });
            }
        });
        SHADERS
            .iter()
            .zip(results)
            .map(|(&(_, out_name, _, _), cell)| {
                let bytes = cell
                    .into_inner()
                    .unwrap()
                    .unwrap_or_else(|| panic!("{out_name}: missing compiled output"));
                (out_name, bytes)
            })
            .collect()
    };
    append_artifact_provenance(&mut manifest, compiler_bytes.as_deref(), &outputs);
    fs::write(out_dir.join("slang_manifest.txt"), &manifest)
        .unwrap_or_else(|e| panic!("cannot write the Slang build manifest: {e}"));
    println!(
        "cargo:rustc-env=STRATA_SLANG_MANIFEST_HASH={:016x}",
        fnv64(manifest.as_bytes())
    );
}

/// Structural SPIR-V check: magic, version >= 1.6, word alignment, and a
/// well-formed instruction stream (no zero-length or overrunning words).
fn validate_spirv_header(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(format!("bad length {}", bytes.len()));
    }
    let word = |i: usize| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    };
    if word(0) != 0x0723_0203 {
        return Err(format!("bad magic {:#x}", word(0)));
    }
    if word(1) < 0x0001_0600 {
        return Err(format!("version {:#x} below 1.6", word(1)));
    }
    let total = bytes.len() / 4;
    let mut i = 5;
    while i < total {
        let count = (word(i) >> 16) as usize;
        if count == 0 || i + count > total {
            return Err(format!("malformed instruction at word {i}"));
        }
        i += count;
    }
    Ok(())
}

/// Verify that the module exports the entry point and execution model expected
/// by its host pipeline. This catches misnamed or swapped precompiled modules.
fn validate_spirv_entry(bytes: &[u8], entry: &str, stage: &str) -> Result<(), String> {
    validate_spirv_header(bytes)?;
    let model = match stage {
        "vertex" => 0,
        "fragment" => 4,
        "compute" => 5,
        "amplification" => 5364, // TaskEXT
        _ => return Err(format!("unsupported shader stage {stage}")),
    };
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        if words[i] & 0xffff == 15 && count >= 4 && words[i + 1] == model {
            let mut name = Vec::new();
            for word in &words[i + 3..i + count] {
                name.extend_from_slice(&word.to_le_bytes());
            }
            if let Some(end) = name.iter().position(|&b| b == 0)
                && &name[..end] == entry.as_bytes()
            {
                return Ok(());
            }
        }
        i += count;
    }
    Err(format!("missing {stage} entry point `{entry}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_distinguishes_compiler_and_precompiled_output_changes() {
        let manifest = |compiler: Option<&[u8]>, output: &[u8]| {
            let mut result = String::new();
            append_artifact_provenance(&mut result, compiler, &[("test.spv", output.to_vec())]);
            result
        };
        assert_ne!(
            manifest(Some(b"compiler-a"), b"shader"),
            manifest(Some(b"compiler-b"), b"shader")
        );
        assert_ne!(manifest(None, b"shader-a"), manifest(None, b"shader-b"));
        assert_ne!(
            manifest(Some(b"compiler-a"), b"shader"),
            manifest(None, b"shader")
        );
    }

    #[test]
    fn path_resolution_finds_compiler_in_later_directory() {
        let root = env::temp_dir().join(format!("strata-slang-path-{}", std::process::id()));
        let first = root.join("first");
        let second = root.join("second");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        let compiler = second.join(if cfg!(windows) {
            "slangc.exe"
        } else {
            "slangc"
        });
        fs::write(&compiler, b"test").unwrap();
        let search = env::join_paths([&first, &second]).unwrap();
        assert_eq!(resolve_on_path(&search, cfg!(windows)), Some(compiler));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn collects_nested_includes_once() {
        let root = env::temp_dir().join(format!("strata-slang-includes-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("a.slang"), "#include \"b.slang\"\n").unwrap();
        fs::write(root.join("b.slang"), "# include <a.slang>\n").unwrap();
        let mut seen = BTreeSet::new();
        collect_transitive_includes(&root, &root.join("a.slang"), &mut seen);
        assert_eq!(seen.len(), 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parses_literal_include_directives_without_accepting_other_text() {
        assert_eq!(
            literal_include(" \t# \tinclude \"file.slang\" // note"),
            Some("file.slang")
        );
        assert_eq!(literal_include("#include<file.slang>"), Some("file.slang"));
        assert_eq!(literal_include("#include_next <file.slang>"), None);
        assert_eq!(literal_include("// #include \"file.slang\""), None);
        assert_eq!(literal_include("#include MACRO"), None);
        assert_eq!(literal_include("#include \"unterminated"), None);
    }

    #[test]
    fn manifest_is_relative_and_changes_with_any_transitive_source() {
        let root = env::temp_dir().join(format!("strata-slang-manifest-{}", std::process::id()));
        fs::create_dir_all(root.join("inc")).unwrap();
        fs::write(
            root.join("a.slang"),
            "#include \"inc/b.slang\"
",
        )
        .unwrap();
        fs::write(
            root.join("inc/b.slang"),
            "// v1
",
        )
        .unwrap();
        let collect = || {
            let mut files = BTreeSet::new();
            collect_transitive_includes(&root, &root.join("a.slang"), &mut files);
            build_manifest(
                &root,
                "slangc",
                "1.0",
                "-O2",
                &[("a.slang", "a.spv", "main", "compute", files)],
            )
        };
        let first = collect();
        assert!(first.contains("source inc/b.slang "), "{first}");
        assert!(
            !first.contains(&*root.to_string_lossy()),
            "absolute path leaked: {first}"
        );
        assert_eq!(collect(), first, "manifest must be deterministic");
        fs::write(
            root.join("inc/b.slang"),
            "// v2
",
        )
        .unwrap();
        assert_ne!(
            collect(),
            first,
            "nested include change must change provenance"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn source_inventory_tracks_imported_and_new_modules() {
        let root = env::temp_dir().join(format!("strata-slang-modules-{}", std::process::id()));
        fs::create_dir_all(root.join("nested")).unwrap();
        fs::write(root.join("main.slang"), "import helper;\n").unwrap();
        fs::write(root.join("nested/helper.slang"), "// first\n").unwrap();
        let inventory = || {
            let mut manifest = String::new();
            let _ = append_source_inventory(&mut manifest, &root).unwrap();
            manifest
        };
        let first = inventory();
        assert!(first.contains("inventory nested/helper.slang "));
        assert!(!first.contains(&*root.to_string_lossy()));
        assert_eq!(first, inventory());
        fs::write(root.join("nested/helper.slang"), "// changed\n").unwrap();
        let changed = inventory();
        assert_ne!(first, changed);
        fs::write(root.join("new.slang"), "// new module\n").unwrap();
        assert_ne!(changed, inventory());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn spirv_header_validation_rejects_malformed_modules() {
        let mut ok = Vec::new();
        for w in [0x0723_0203u32, 0x0001_0600, 0, 1, 0, 0x0001_0011] {
            ok.extend_from_slice(&w.to_le_bytes());
        }
        assert!(validate_spirv_header(&ok).is_ok());
        assert!(validate_spirv_header(&[]).is_err());
        assert!(validate_spirv_header(&ok[..ok.len() - 1]).is_err());
        let mut bad = ok.clone();
        bad[0] ^= 1;
        assert!(validate_spirv_header(&bad).is_err());
        let mut old = ok.clone();
        old[4..8].copy_from_slice(&0x0001_0300u32.to_le_bytes());
        assert!(validate_spirv_header(&old).is_err());
        let mut over = ok.clone();
        over[20..24].copy_from_slice(&0x0009_0011u32.to_le_bytes());
        assert!(validate_spirv_header(&over).is_err());
        let mut zero = ok;
        zero[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(validate_spirv_header(&zero).is_err());
    }

    #[test]
    fn validates_entry_name_and_stage() {
        let words = [
            0x0723_0203u32,
            0x0001_0600,
            0,
            2,
            0,
            0x0005_000f,
            5,
            1,
            0x6e69_616d,
            0,
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(validate_spirv_entry(&bytes, "main", "compute").is_ok());
        assert!(validate_spirv_entry(&bytes, "other", "compute").is_err());
        assert!(validate_spirv_entry(&bytes, "main", "vertex").is_err());
    }

    #[test]
    fn explicit_compiler_name_resolves_on_path() {
        let root = env::temp_dir().join(format!("strata-slang-override-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let compiler = root.join("custom-slangc");
        fs::write(&compiler, b"test").unwrap();
        let path = env::join_paths([&root]).unwrap();
        assert_eq!(
            resolve_named_on_path(&path, Path::new("custom-slangc")),
            Some(compiler)
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn import_detection_ignores_comments_and_substrings() {
        assert!(source_uses_import("import helper;\n"));
        assert!(source_uses_import("  import\tfoo_bar;\n"));
        assert!(!source_uses_import("// import ignored;\n"));
        assert!(!source_uses_import("uint imported_count = 0;\n"));
    }

    #[test]
    fn cache_key_changes_with_every_input() {
        let srcs = vec![("a.slang".to_string(), 1u64)];
        let base = shader_cache_key(10, "v1", "-O2", "a.slang", "main", "compute", &srcs, None);
        assert_ne!(
            base,
            shader_cache_key(11, "v1", "-O2", "a.slang", "main", "compute", &srcs, None)
        );
        assert_ne!(
            base,
            shader_cache_key(10, "v2", "-O2", "a.slang", "main", "compute", &srcs, None)
        );
        assert_ne!(
            base,
            shader_cache_key(10, "v1", "-O3", "a.slang", "main", "compute", &srcs, None)
        );
        assert_ne!(
            base,
            shader_cache_key(10, "v1", "-O2", "a.slang", "alt", "compute", &srcs, None)
        );
        assert_ne!(
            base,
            shader_cache_key(10, "v1", "-O2", "a.slang", "main", "vertex", &srcs, None)
        );
        assert_ne!(
            base,
            shader_cache_key(
                10,
                "v1",
                "-O2",
                "a.slang",
                "main",
                "compute",
                &[("a.slang".to_string(), 2u64)],
                None
            )
        );
        assert_ne!(
            base,
            shader_cache_key(
                10,
                "v1",
                "-O2",
                "a.slang",
                "main",
                "compute",
                &srcs,
                Some(99)
            )
        );
    }
}
