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
    ("detile.slang", "detile.spv", "main", "compute"),
    ("table_retile.slang", "table_retile.spv", "main", "compute"),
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
    ("rect_expand.slang", "rect_expand.spv", "main", "compute"),
    (
        "ambient_clamp.slang",
        "ambient_clamp.spv",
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

fn query_slangc_version(slangc: &Path) -> String {
    for flag in ["-v", "--version"] {
        if let Ok(out) = Command::new(slangc).arg(flag).output()
            && out.status.success()
        {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let combined = if !stdout.trim().is_empty() {
                stdout.trim().to_string()
            } else {
                stderr.trim().to_string()
            };
            if !combined.is_empty() {
                return combined.lines().next().unwrap_or("unknown").to_string();
            }
        }
    }
    "unknown".to_string()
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

/// Record the complete local Slang source inventory. Slang `import` resolves
/// modules independently of textual `#include`, so an include graph alone
/// cannot describe every source that could affect compilation. This inventory
/// deliberately includes unused modules as well; it makes no claim that each
/// file is a dependency of every entry point.
fn append_source_inventory(manifest: &mut String, shader_dir: &Path) -> std::io::Result<()> {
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
    for file in files {
        let bytes = fs::read(&file)?;
        let canonical = fs::canonicalize(&file)?;
        manifest.push_str(&format!(
            "inventory {} {:016x}\n",
            relative_display(shader_dir, &canonical),
            fnv64(&bytes)
        ));
    }
    Ok(())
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
    let slangc_version = query_slangc_version(&slangc);
    let flags = COMMON_FLAGS.join(" ");

    println!("cargo:rerun-if-env-changed=STRATA_SLANGC_REQUIRE_VERSION");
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
    append_source_inventory(&mut manifest, &shader_dir).unwrap_or_else(|e| {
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
    let compiler_usable = Command::new(&slangc).arg("-v").output().is_ok();
    if !compiler_usable && precompiled.is_none() {
        panic!(
            "slangc not found or not executable ({}). Install the Vulkan SDK / Slang (>= 2024.x),              set STRATA_SLANGC to the compiler, or set STRATA_PRECOMPILED_SPV_DIR to a directory              of prebuilt SPIR-V 1.6 .spv files named as the build outputs.",
            slangc.display()
        );
    }

    let mut outputs = Vec::with_capacity(SHADERS.len());
    for &(src_name, out_name, entry, stage) in SHADERS {
        let src = shader_dir.join(src_name);
        let dst = out_dir.join(out_name);
        // Never let a stale module from an earlier build satisfy a failed one.
        let _ = fs::remove_file(&dst);

        if !compiler_usable {
            let dir = precompiled.as_ref().expect("checked above");
            let from = dir.join(out_name);
            println!("cargo:rerun-if-changed={}", from.display());
            fs::copy(&from, &dst).unwrap_or_else(|e| {
                panic!("precompiled shader {} unavailable: {e}", from.display())
            });
        } else {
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
                .unwrap_or_else(|e| panic!("failed to invoke slangc ({}): {e}", slangc.display()));

            if !output.status.success() {
                panic!(
                    "slangc failed for {src_name}:
stdout:
{}
stderr:
{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr),
                );
            }
        }

        let bytes = fs::read(&dst)
            .unwrap_or_else(|e| panic!("{out_name}: compiler produced no output: {e}"));
        if let Err(why) = validate_spirv_entry(&bytes, entry, stage) {
            panic!("{out_name} (from {src_name}) is not a valid SPIR-V 1.6 module: {why}");
        }
        outputs.push((out_name, bytes));
    }
    let compiler_bytes = compiler_usable.then(|| {
        fs::read(&slangc).unwrap_or_else(|e| {
            panic!(
                "cannot read Slang compiler {} for provenance: {e}",
                slangc.display()
            )
        })
    });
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
            append_source_inventory(&mut manifest, &root).unwrap();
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
}
