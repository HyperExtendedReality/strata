//! Host CPU check against the console's Zen 2 instruction set.
//!
//! Titles are compiled for the console CPU and run natively, so an
//! instruction the host lacks faults. `veh.rs` emulates a few rare ones;
//! this reports the rest at startup instead of as a crash later.

/// Zen 2 features console code may use without checking, with what a
/// missing one breaks.
const CONSOLE_FEATURES: &[(&str, &str)] = &[
    ("sse4.2", "string / CRC32 instructions"),
    ("popcnt", "POPCNT"),
    ("avx", "256-bit vector math"),
    ("avx2", "256-bit integer vector math"),
    ("fma", "fused multiply-add"),
    ("f16c", "half-float conversion"),
    ("bmi1", "ANDN / BEXTR / TZCNT"),
    ("bmi2", "PDEP / PEXT / SHLX / RORX"),
    (
        "lzcnt",
        "LZCNT (decodes as BSR without it: wrong results, no fault)",
    ),
    ("movbe", "MOVBE"),
    ("sha", "SHA-NI hashing"),
    ("sse4a", "INSERTQ / EXTRQ / MOVNTSS / MOVNTSD (AMD only)"),
];

/// Console CPU features the host does not report, with their effect.
pub fn missing_console_features() -> Vec<(&'static str, &'static str)> {
    CONSOLE_FEATURES
        .iter()
        .copied()
        .filter(|(f, _)| !detected(f))
        .collect()
}

#[cfg(target_arch = "x86_64")]
fn detected(feature: &str) -> bool {
    use std::arch::is_x86_feature_detected as d;
    match feature {
        "sse4.2" => d!("sse4.2"),
        "popcnt" => d!("popcnt"),
        "avx" => d!("avx"),
        "avx2" => d!("avx2"),
        "fma" => d!("fma"),
        "f16c" => d!("f16c"),
        "bmi1" => d!("bmi1"),
        "bmi2" => d!("bmi2"),
        "lzcnt" => d!("lzcnt"),
        "movbe" => d!("movbe"),
        "sha" => d!("sha"),
        "sse4a" => d!("sse4a"),
        _ => true,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detected(_: &str) -> bool {
    false
}

/// Prints one warning per missing feature (call once at startup).
pub fn warn_missing() {
    for (f, what) in missing_console_features() {
        if f == "sse4a" && cfg!(all(windows, target_arch = "x86_64")) {
            eprintln!(
                "[strata] warning: host CPU lacks {f} ({what}); supported instructions are emulated on illegal-instruction faults"
            );
        } else {
            eprintln!("[strata] warning: host CPU lacks {f} ({what}); titles that use it may fail");
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reports_only_known_features() {
        for (f, _) in super::missing_console_features() {
            assert!(super::CONSOLE_FEATURES.iter().any(|(k, _)| *k == f));
        }
    }
}
