//! Runtime Vulkan GPU shader coverage session (`EKS-P41mt-k`).
//!
//! Allocates a zeroed BDA coverage buffer, specializes instrumented SPIR-V
//! modules to its address, reads back counters, and exports LCOV + dead-block lists.

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};
use strata_shader::gpu_coverage::{
    BlockMeta, CoverageMode, InstrumentedSpirv, dead_blocks, decode_hits, export_lcov,
    instrument_spirv,
};

#[derive(Debug, Clone)]
pub struct CoverageReport {
    pub blocks: Vec<BlockMeta>,
    pub hits: Vec<u64>,
    pub dead: Vec<u32>,
    pub covered_ratio: f64,
    pub lcov: String,
}

/// Host session for collecting GPU shader execution coverage over BDA counters.
pub struct GpuCoverageSession {
    instrumented: InstrumentedSpirv,
    buffer: BdaBuffer,
}

impl GpuCoverageSession {
    pub fn new(
        runner: &ComputeRunner,
        spirv_words: &[u32],
        mode: CoverageMode,
    ) -> Result<Self, GpuError> {
        let instrumented = instrument_spirv(spirv_words, mode)
            .map_err(|_| GpuError::Unsupported("invalid SPIR-V"))?;
        let mut buffer = runner.alloc_bda_buffer(instrumented.buffer_bytes.max(16))?;
        let dwords = (instrumented.buffer_bytes.max(16) / 4) as usize;
        // SAFETY: host-mapped zero initialization before any GPU dispatch.
        unsafe { buffer.as_mut_slice::<u32>(dwords) }.fill(0);
        Ok(Self {
            instrumented,
            buffer,
        })
    }

    pub fn buffer_bda(&self) -> u64 {
        self.buffer.bda
    }

    pub fn instrumented_words(&self) -> &[u32] {
        &self.instrumented.words
    }

    pub fn finish(self, runner: &ComputeRunner, test_name: &str) -> CoverageReport {
        let dwords = (self.instrumented.buffer_bytes.max(4) / 4) as usize;
        // SAFETY: caller synchronized GPU work before reading back.
        let raw = unsafe { self.buffer.as_slice::<u32>(dwords) }.to_vec();
        runner.free_bda_buffer(self.buffer);
        let hits = decode_hits(self.instrumented.blocks.len(), self.instrumented.mode, &raw);
        let dead = dead_blocks(&self.instrumented.blocks, &hits);
        let covered = hits.iter().filter(|&&h| h > 0).count();
        let covered_ratio = if hits.is_empty() {
            1.0
        } else {
            covered as f64 / hits.len() as f64
        };
        let lcov = export_lcov(test_name, &self.instrumented.blocks, &hits);
        CoverageReport {
            blocks: self.instrumented.blocks,
            hits,
            dead,
            covered_ratio,
            lcov,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instruments_real_slang_runtime_shader() {
        let words: Vec<u32> = strata_runtime_shaders::AMBIENT_CLAMP_SPV
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let inst = instrument_spirv(&words, CoverageMode::HitOrMiss).unwrap();
        assert!(
            inst.blocks.len() >= 2,
            "AMBIENT_CLAMP_SPV should have multiple basic blocks"
        );
        let hits = decode_hits(inst.blocks.len(), inst.mode, &[0b101]);
        assert_eq!(hits[0], 1);
        assert_eq!(hits[1], 0);
        assert!(dead_blocks(&inst.blocks, &hits).contains(&1));
    }
}
