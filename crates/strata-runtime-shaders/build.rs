// Build-time Slang -> SPIR-V 1.6 compiler for Strata internal runtime shaders.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[(&str, &str, &str, &str)] = &[
    ("dirty_hash.slang", "dirty_hash.spv", "main", "compute"),
    ("mirror_diff.slang", "mirror_diff.spv", "main", "compute"),
    ("detile.slang", "detile.spv", "main", "compute"),
    ("bvh_oracle.slang", "bvh_oracle.spv", "main", "compute"),
    ("ray_probe.slang", "ray_probe.spv", "main", "compute"),
    ("bma_mapping.slang", "bma_mapping.spv", "main", "compute"),
    (
        "clamp_indirect.slang",
        "clamp_indirect.spv",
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
    (
        "rgb9e5_pack.slang",
        "rgb9e5_pack.spv",
        "main",
        "compute",
    ),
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
        return path.into();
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
    PathBuf::from("slangc")
}

fn query_slangc_version(slangc: &Path) -> String {
    for flag in ["-v", "--version"] {
        if let Ok(out) = Command::new(slangc).arg(flag).output() {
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

/// Recursively collect `#include "..."` targets relative to `shader_dir`.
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
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("#include") {
            let rest = rest.trim_start();
            if let Some(inner) = rest.strip_prefix('"')
                && let Some(end) = inner.find('"')
            {
                let inc_rel = &inner[..end];
                let candidate = parent.join(inc_rel);
                let resolved = if candidate.exists() {
                    candidate
                } else {
                    shader_dir.join(inc_rel)
                };
                if resolved.exists() {
                    collect_transitive_includes(shader_dir, &resolved, seen);
                }
            }
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slangc = find_slangc();
    let slangc_version = query_slangc_version(&slangc);
    let flags = "-target spirv -profile spirv_1_6 -fvk-use-entrypoint-name -O2";

    println!("cargo:rerun-if-env-changed=STRATA_SLANGC");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=PATH");
    if slangc.exists() {
        println!("cargo:rerun-if-changed={}", slangc.display());
    }
    println!("cargo:rustc-env=STRATA_SLANGC_VERSION={slangc_version}");
    println!("cargo:rustc-env=STRATA_SLANGC_FLAGS={flags}");

    let mut watched_files = BTreeSet::new();
    for &(src_name, _, _, _) in SHADERS {
        collect_transitive_includes(&shader_dir, &shader_dir.join(src_name), &mut watched_files);
    }
    for path in &watched_files {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    for &(src_name, out_name, entry, stage) in SHADERS {
        let src = shader_dir.join(src_name);
        let dst = out_dir.join(out_name);

        let output = Command::new(&slangc)
            .arg(&src)
            .arg("-I")
            .arg(&shader_dir)
            .arg("-target")
            .arg("spirv")
            .arg("-profile")
            .arg("spirv_1_6")
            .arg("-entry")
            .arg(entry)
            .arg("-stage")
            .arg(stage)
            .arg("-fvk-use-entrypoint-name")
            .arg("-O2")
            .arg("-o")
            .arg(&dst)
            .output()
            .unwrap_or_else(|e| panic!("failed to invoke slangc ({}): {e}", slangc.display()));

        if !output.status.success() {
            panic!(
                "slangc failed for {src_name}:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }
}
