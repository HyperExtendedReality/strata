//! Clean-room AMD GPU generation classifier (keyed off PCI vendor/device IDs)
//! and concurrent pipeline-compile worker cap.

/// PCI vendor ID for AMD / ATI.
pub const AMD_VENDOR_ID: u32 = 0x1002;

/// Default maximum concurrent shader-pipeline compile workers on AMD GPUs
/// to avoid driver-compiler memory/threading crashes under heavy parallel load.
pub const DEFAULT_AMD_COMPILE_WORKER_CAP: usize = 8;

/// Coarse AMD GPU architecture generation classified from PCI IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AmdGen {
    NotAmd,
    LegacyOrRdna12,
    Rdna3,
    Rdna4,
}

impl AmdGen {
    /// Classifies an adapter from `VkPhysicalDeviceProperties::{vendor_id, device_id}`.
    pub const fn from_pci(vendor_id: u32, device_id: u32) -> Self {
        if vendor_id != AMD_VENDOR_ID {
            return Self::NotAmd;
        }
        match device_id {
            0x7440..=0x749f => Self::Rdna3,
            0x7500..=0x75ff => Self::Rdna4,
            _ => Self::LegacyOrRdna12,
        }
    }

    pub const fn is_amd(self) -> bool {
        !matches!(self, Self::NotAmd)
    }

    pub const fn is_rdna3_or_newer(self) -> bool {
        matches!(self, Self::Rdna3 | Self::Rdna4)
    }
}

/// Computes the concurrent pipeline-compile worker cap for `gen` and `cpu_threads`.
///
/// On AMD GPUs, defaults to `min(cpu_threads, 8)` unless overridden via
/// `STRATA_AMD_COMPILE_WORKERS`. Non-AMD GPUs return `cpu_threads.max(1)`.
pub fn amd_compile_worker_cap(arch: AmdGen, cpu_threads: usize) -> usize {
    let threads = cpu_threads.max(1);
    if !arch.is_amd() {
        return threads;
    }
    if let Ok(raw) = crate::envx::var("STRATA_AMD_COMPILE_WORKERS") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            if v > 0 {
                return v.min(threads);
            }
        }
    }
    threads.min(DEFAULT_AMD_COMPILE_WORKER_CAP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_classification_covers_rdna3_rdna4_and_non_amd() {
        assert_eq!(AmdGen::from_pci(0x10DE, 0x2684), AmdGen::NotAmd);
        assert_eq!(
            AmdGen::from_pci(AMD_VENDOR_ID, 0x73BF),
            AmdGen::LegacyOrRdna12
        );
        assert_eq!(AmdGen::from_pci(AMD_VENDOR_ID, 0x744C), AmdGen::Rdna3);
        assert_eq!(AmdGen::from_pci(AMD_VENDOR_ID, 0x7550), AmdGen::Rdna4);
        assert!(AmdGen::Rdna3.is_rdna3_or_newer());
        assert!(AmdGen::Rdna4.is_rdna3_or_newer());
        assert!(!AmdGen::LegacyOrRdna12.is_rdna3_or_newer());
    }

    #[test]
    fn amd_worker_cap_clamps_amd_only() {
        assert_eq!(amd_compile_worker_cap(AmdGen::NotAmd, 24), 24);
        assert_eq!(
            amd_compile_worker_cap(AmdGen::Rdna4, 24),
            DEFAULT_AMD_COMPILE_WORKER_CAP
        );
        assert_eq!(amd_compile_worker_cap(AmdGen::Rdna3, 4), 4);
    }
}
