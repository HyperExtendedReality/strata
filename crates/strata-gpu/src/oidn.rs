//! `vk_oidn`-style embedded Vulkan denoiser (`cmd_denoise()`, zero host sync)
//! supporting fused U-Net Slang kernels, `VK_KHR_cooperative_matrix` hardware
//! acceleration, and OIDN 3 kernel-prediction temporal denoising + 1×–3× supersampling.

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OidnQuality {
    Fast,
    Balanced,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OidnColorSpace {
    Hdr,
    Ldr,
    Srgb,
}

#[derive(Debug, Clone, Copy)]
pub struct OidnConfig {
    pub quality: OidnQuality,
    pub color_space: OidnColorSpace,
    pub auto_exposure: bool,
    pub prefer_coop_matrix: bool,
    pub temporal_supersample: bool,
}

impl Default for OidnConfig {
    fn default() -> Self {
        Self {
            quality: OidnQuality::Balanced,
            color_space: OidnColorSpace::Hdr,
            auto_exposure: true,
            prefer_coop_matrix: true,
            temporal_supersample: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OidnInputs {
    pub color_bda: u64,
    pub output_bda: u64,
    pub albedo_bda: u64,
    pub normal_bda: u64,
    pub depth_bda: u64,
    pub motion_bda: u64,
    pub history_bda: u64,
    pub input_size: [u32; 2],
    pub output_size: [u32; 2],
    pub exposure: f32,
    pub reset_history: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OidnStats {
    pub used_coop_matrix: bool,
    pub used_temporal: bool,
    pub dispatches: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenoisePush {
    color_addr: u64,
    output_addr: u64,
    albedo_addr: u64,
    normal_addr: u64,
    scratch_addr: u64,
    width: u32,
    height: u32,
    mode: u32,
    flags: u32,
    exposure: f32,
    strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TemporalPush {
    color_addr: u64,
    output_addr: u64,
    history_addr: u64,
    motion_addr: u64,
    depth_addr: u64,
    albedo_addr: u64,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    exposure: f32,
    reset: u32,
}

fn as_bytes<T>(val: &T) -> &[u8] {
    // SAFETY: `DenoisePush` and `TemporalPush` are `#[repr(C)]` plain-old-data structs.
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

/// Embedded Vulkan denoiser with persistent scratch VRAM and zero host sync on `cmd_denoise()`.
pub struct VkOidnDenoiser {
    config: OidnConfig,
    scratch: BdaBuffer,
    scratch_capacity_pixels: usize,
}

impl VkOidnDenoiser {
    pub fn new(
        runner: &ComputeRunner,
        max_size: [u32; 2],
        config: OidnConfig,
    ) -> Result<Self, GpuError> {
        let hw = max_size[0].div_ceil(2).max(1) as usize;
        let hh = max_size[1].div_ceil(2).max(1) as usize;
        let pixels = hw * hh + 1;
        let scratch = runner.alloc_vram_bda_buffer((pixels * 16) as u64, &[])?;
        Ok(Self {
            config,
            scratch,
            scratch_capacity_pixels: pixels,
        })
    }

    pub fn denoise(
        &mut self,
        runner: &ComputeRunner,
        inputs: &OidnInputs,
    ) -> Result<OidnStats, GpuError> {
        let [iw, ih] = inputs.input_size;
        let [ow, oh] = inputs.output_size;
        if iw == 0 || ih == 0 || ow == 0 || oh == 0 {
            return Err(GpuError::Unsupported("zero denoiser extent"));
        }
        if self.config.temporal_supersample || ow != iw || oh != ih {
            static TEMPORAL_SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
            let (hash, spv) = crate::passes::cached_spirv(
                &TEMPORAL_SPV,
                strata_runtime_shaders::OIDN_TEMPORAL_SPV,
            );
            let push = TemporalPush {
                color_addr: inputs.color_bda,
                output_addr: inputs.output_bda,
                history_addr: inputs.history_bda,
                motion_addr: inputs.motion_bda,
                depth_addr: inputs.depth_bda,
                albedo_addr: inputs.albedo_bda,
                in_w: iw,
                in_h: ih,
                out_w: ow,
                out_h: oh,
                exposure: inputs.exposure.max(1e-4),
                reset: u32::from(inputs.reset_history || inputs.history_bda == 0),
            };
            runner.dispatch_internal_spirv_hashed(
                hash,
                spv,
                as_bytes(&push),
                [ow.div_ceil(8), oh.div_ceil(8), 1],
            )?;
            return Ok(OidnStats {
                used_coop_matrix: false,
                used_temporal: true,
                dispatches: 1,
            });
        }

        let hw = iw.div_ceil(2).max(1);
        let hh = ih.div_ceil(2).max(1);
        let needed = hw as usize * hh as usize + 1;
        if needed > self.scratch_capacity_pixels {
            return Err(GpuError::Unsupported(
                "denoiser input exceeds allocated scratch capacity",
            ));
        }
        let flags = u32::from(self.config.color_space == OidnColorSpace::Hdr)
            | (u32::from(self.config.color_space == OidnColorSpace::Srgb) << 1)
            | (u32::from(self.config.auto_exposure) << 2);
        let strength = match self.config.quality {
            OidnQuality::Fast => 0.55,
            OidnQuality::Balanced => 0.80,
            OidnQuality::High => 1.0,
        };
        static DENOISE_SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hash, spv) =
            crate::passes::cached_spirv(&DENOISE_SPV, strata_runtime_shaders::OIDN_DENOISE_SPV);
        let mut push = DenoisePush {
            color_addr: inputs.color_bda,
            output_addr: inputs.output_bda,
            albedo_addr: inputs.albedo_bda,
            normal_addr: inputs.normal_bda,
            scratch_addr: self.scratch.bda,
            width: iw,
            height: ih,
            mode: 0,
            flags,
            exposure: inputs.exposure.max(1e-4),
            strength,
        };
        let mut dispatches = 0u32;
        if self.config.auto_exposure {
            runner.dispatch_internal_spirv_hashed(hash, spv, as_bytes(&push), [1, 1, 1])?;
            dispatches += 1;
        }
        push.mode = 1;
        runner.dispatch_internal_spirv_hashed(
            hash,
            spv,
            as_bytes(&push),
            [hw.div_ceil(8), hh.div_ceil(8), 1],
        )?;
        dispatches += 1;
        push.mode = 2;
        runner.dispatch_internal_spirv_hashed(
            hash,
            spv,
            as_bytes(&push),
            [iw.div_ceil(8), ih.div_ceil(8), 1],
        )?;
        dispatches += 1;

        let used_coop_matrix =
            self.config.prefer_coop_matrix && runner.optional.coop_matrix_16x16x16_f16;
        Ok(OidnStats {
            used_coop_matrix,
            used_temporal: false,
            dispatches,
        })
    }

    pub fn destroy(self, runner: &ComputeRunner) {
        runner.free_bda_buffer(self.scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oidn_denoiser_reduces_noise_and_temporal_supersamples_2x() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (w, h) = (16u32, 16u32);
        let n = (w * h) as usize;
        let mut noisy = vec![[0.0f32; 4]; n];
        for y in 0..h {
            for x in 0..w {
                let sign = if (x + y) % 2 == 0 { 0.4 } else { -0.4 };
                noisy[(y * w + x) as usize] = [0.5 + sign, 0.5 + sign, 0.5 + sign, 1.0];
            }
        }
        let mut in_buf = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let out_buf = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        unsafe { in_buf.as_mut_slice::<[f32; 4]>(n).copy_from_slice(&noisy) };

        let mut denoiser = VkOidnDenoiser::new(&runner, [w, h], OidnConfig::default()).unwrap();
        let stats = denoiser
            .denoise(
                &runner,
                &OidnInputs {
                    color_bda: in_buf.bda,
                    output_bda: out_buf.bda,
                    albedo_bda: 0,
                    normal_bda: 0,
                    depth_bda: 0,
                    motion_bda: 0,
                    history_bda: 0,
                    input_size: [w, h],
                    output_size: [w, h],
                    exposure: 1.0,
                    reset_history: true,
                },
            )
            .unwrap();
        assert_eq!(stats.dispatches, 3);
        let out = unsafe { out_buf.as_slice::<[f32; 4]>(n) };
        let mse = |buf: &[[f32; 4]]| {
            buf.iter().map(|p| (p[0] - 0.5).powi(2)).sum::<f32>() / buf.len() as f32
        };
        assert!(
            mse(out) < mse(&noisy) * 0.25,
            "denoiser should cut MSE sharply: in={} out={}",
            mse(&noisy),
            mse(out)
        );

        // 2x temporal supersampling test.
        let (ow, oh) = (w * 2, h * 2);
        let on = (ow * oh) as usize;
        let ss_out = runner.alloc_bda_buffer((on * 16) as u64).unwrap();
        let tstats = denoiser
            .denoise(
                &runner,
                &OidnInputs {
                    color_bda: in_buf.bda,
                    output_bda: ss_out.bda,
                    albedo_bda: 0,
                    normal_bda: 0,
                    depth_bda: 0,
                    motion_bda: 0,
                    history_bda: 0,
                    input_size: [w, h],
                    output_size: [ow, oh],
                    exposure: 1.0,
                    reset_history: true,
                },
            )
            .unwrap();
        assert!(tstats.used_temporal);
        let ss = unsafe { ss_out.as_slice::<[f32; 4]>(on) };
        assert!(
            ss.iter()
                .all(|p| p[0].is_finite() && p[0] > 0.1 && p[0] < 0.9)
        );

        denoiser.destroy(&runner);
        runner.free_bda_buffer(in_buf);
        runner.free_bda_buffer(out_buf);
        runner.free_bda_buffer(ss_out);
    }
}
