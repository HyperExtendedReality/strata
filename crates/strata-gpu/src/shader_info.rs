//! For measuring translated compute shaders: what the driver made of one
//! (`VK_AMD_shader_info`: registers, scratch and the hardware program) and how
//! long a dispatch of it takes on the card. With `STRATA_SHADER_INFO=1` the
//! extension is enabled; nothing else uses this module.

use crate::context::GpuError;
use crate::images::ImageBindings;
use crate::runner::ComputeRunner;
use ash::vk;

/// `STRATA_SHADER_INFO=1`: enable `VK_AMD_shader_info` on the device.
pub(crate) fn wanted() -> bool {
    crate::envx::var("STRATA_SHADER_INFO").is_ok_and(|v| v == "1")
}

/// The driver's figures for one compute pipeline.
#[derive(Debug, Default, Clone)]
pub struct DriverShader {
    pub vgprs: u32,
    pub sgprs: u32,
    pub lds_bytes: usize,
    pub scratch_bytes: usize,
    /// The hardware program's size.
    pub code_bytes: usize,
    /// The driver's listing, empty if it gives none.
    pub disassembly: String,
}

impl ComputeRunner {
    /// What the driver made of `spirv`; `None` without the extension.
    pub fn driver_shader(&self, spirv: &[u32]) -> Result<Option<DriverShader>, GpuError> {
        if !wanted() {
            return Ok(None);
        }
        // The pipeline a dispatch with even counts would run.
        let mut even = [(&[][..], [2, 2, 1])];
        let pipeline = match self.paired(crate::runner::spirv_hash(spirv), spirv, &mut even) {
            Some(p) => p,
            None => self.pipeline_for(spirv, None)?,
        };
        // SAFETY: the extension is enabled and the pipeline is ours.
        Ok(Some(unsafe {
            self.told(pipeline, vk::ShaderStageFlags::COMPUTE)
        }))
    }

    /// As [`Self::driver_shader`] for a pixel shader, behind a vertex shader
    /// that gives it nothing (its inputs read as anything).
    pub fn driver_pixel(&self, spirv: &[u32]) -> Result<Option<DriverShader>, GpuError> {
        if !wanted() {
            return Ok(None);
        }
        let vertex: Vec<u32> = strata_runtime_shaders::COMPOSE_VS_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let formats = [vk::Format::R16G16B16A16_SFLOAT; 8];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(vk::Format::D32_SFLOAT);
        let blends = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA); 8];
        // SAFETY: everything made here is freed here.
        unsafe {
            let module = |words: &[u32]| {
                self.device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            };
            let (vs, ps) = (module(&vertex)?, module(spirv)?);
            let stage = |stage, module| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
            };
            let made = self.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&[
                        stage(vk::ShaderStageFlags::VERTEX, vs),
                        stage(vk::ShaderStageFlags::FRAGMENT, ps),
                    ])
                    .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
                    .input_assembly_state(
                        &vk::PipelineInputAssemblyStateCreateInfo::default()
                            .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                    )
                    .viewport_state(
                        &vk::PipelineViewportStateCreateInfo::default()
                            .viewports(&[vk::Viewport::default().width(64.0).height(64.0)])
                            .scissors(&[vk::Rect2D::default()]),
                    )
                    .rasterization_state(
                        &vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0),
                    )
                    .multisample_state(
                        &vk::PipelineMultisampleStateCreateInfo::default()
                            .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                    )
                    .depth_stencil_state(&vk::PipelineDepthStencilStateCreateInfo::default())
                    .color_blend_state(
                        &vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends),
                    )
                    .layout(self.layout_of(&[spirv]))
                    .push_next(&mut rendering)],
                None,
            );
            self.device.destroy_shader_module(vs, None);
            self.device.destroy_shader_module(ps, None);
            let pipeline = made.map_err(|(_, e)| e)?[0];
            let out = self.told(pipeline, vk::ShaderStageFlags::FRAGMENT);
            self.device.destroy_pipeline(pipeline, None);
            Ok(Some(out))
        }
    }

    /// # Safety
    /// The extension is enabled and `pipeline` alive.
    unsafe fn told(&self, pipeline: vk::Pipeline, stage: vk::ShaderStageFlags) -> DriverShader {
        let ext = ash::amd::shader_info::Device::new(&self.instance, &self.device);
        let mut out = DriverShader::default();
        unsafe {
            if let Ok(s) = ext.get_shader_info_statistics(pipeline, stage) {
                out.vgprs = s.resource_usage.num_used_vgprs;
                out.sgprs = s.resource_usage.num_used_sgprs;
                out.lds_bytes = s.resource_usage.lds_usage_size_in_bytes;
                out.scratch_bytes = s.resource_usage.scratch_mem_usage_in_bytes;
            }
            if let Ok(bytes) = ext.get_shader_info_binary(pipeline, stage) {
                out.code_bytes = bytes.len();
            }
            if let Ok(bytes) = ext.get_shader_info_disassembly(pipeline, stage) {
                out.disassembly = String::from_utf8_lossy(&bytes)
                    .trim_end_matches('\0')
                    .to_string();
            }
        }
        out
    }

    /// Runs the dispatch `times` times, each after the one before has
    /// finished, and returns the card's nanoseconds for each.
    pub fn time_dispatch(
        &self,
        spirv: &[u32],
        push: &[u8],
        groups: [u32; 3],
        images: &ImageBindings,
        times: u32,
    ) -> Result<Vec<f64>, GpuError> {
        // As a dispatch of the title's: groups paired where the module can.
        let mut pushed = [(push, groups)];
        let paired = self.paired(crate::runner::spirv_hash(spirv), spirv, &mut pushed);
        let [(_, groups)] = pushed;
        let pipeline = match paired {
            Some(p) => p,
            None => self.pipeline_for(spirv, None)?,
        };
        let layout = self.layout_of(&[spirv]);
        let period = f64::from(
            unsafe { self.instance.get_physical_device_properties(self.pdev) }
                .limits
                .timestamp_period,
        );
        let dev = &self.device;
        // SAFETY: everything made here is waited on and freed here.
        unsafe {
            let set = self.image_set(images)?;
            let pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?;
            let queries = dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(times * 2),
                None,
            )?;
            let cmd = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            dev.cmd_reset_query_pool(cmd, queries, 0, times * 2);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, set);
            dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, push);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            let wait = vk::DependencyInfo::default().memory_barriers(&barrier);
            for k in 0..times {
                dev.cmd_pipeline_barrier2(cmd, &wait);
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    queries,
                    2 * k,
                );
                dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    queries,
                    2 * k + 1,
                );
            }
            dev.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            dev.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )?;
            dev.wait_for_fences(&[fence], true, u64::MAX)?;
            let mut stamps = vec![0u64; times as usize * 2];
            dev.get_query_pool_results(
                queries,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            dev.destroy_fence(fence, None);
            dev.destroy_query_pool(queries, None);
            dev.destroy_command_pool(pool, None);
            self.free_image_set(set);
            Ok(stamps
                .chunks_exact(2)
                .map(|p| p[1].wrapping_sub(p[0]) as f64 * period)
                .collect())
        }
    }
}
