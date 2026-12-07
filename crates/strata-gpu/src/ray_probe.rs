//! A hardware closest-hit query for opaque triangle geometry. The returned
//! primitive index is the ordinal in the supplied triangle array.

use ash::vk;

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleHit {
    pub primitive: u32,
    pub t: f32,
    pub barycentrics: [f32; 2],
}

#[derive(Default, Debug, Clone, Copy)]
pub struct RayQueryTiming {
    pub build: std::time::Duration,
    pub trace: std::time::Duration,
}

/// Single-instance parameters for the hardware conformance probe.
#[derive(Clone, Copy, Debug)]
pub struct RayProbeInstance {
    pub translation: [f32; 3],
    pub instance_mask: u8,
    pub ray_mask: u8,
}

impl Default for RayProbeInstance {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            instance_mask: 0xff,
            ray_mask: 0xff,
        }
    }
}

struct QueryScene<'a> {
    runner: &'a ComputeRunner,
    api: &'a ash::khr::acceleration_structure::Device,
    structures: Vec<vk::AccelerationStructureKHR>,
    buffers: Vec<BdaBuffer>,
}

impl Drop for QueryScene<'_> {
    fn drop(&mut self) {
        for handle in self.structures.drain(..).rev() {
            unsafe { self.api.destroy_acceleration_structure(handle, None) };
        }
        for buffer in self.buffers.drain(..) {
            self.runner.free_bda_buffer(buffer);
        }
    }
}

impl QueryScene<'_> {
    fn buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<&mut BdaBuffer, GpuError> {
        self.buffers
            .push(self.runner.alloc_bda_buffer_with_usage(size, usage)?);
        Ok(self.buffers.last_mut().expect("just allocated"))
    }

    fn build(
        &mut self,
        kind: vk::AccelerationStructureTypeKHR,
        geometry: vk::AccelerationStructureGeometryKHR<'_>,
        count: u32,
    ) -> Result<u64, GpuError> {
        let geometries = [geometry];
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(kind)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.api.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &[count],
                &mut sizes,
            );
        }
        let storage = self
            .buffer(
                sizes.acceleration_structure_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            )?
            .buffer;
        let handle = unsafe {
            self.api.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .ty(kind)
                    .size(sizes.acceleration_structure_size)
                    .buffer(storage),
                None,
            )?
        };
        self.structures.push(handle);
        let alignment = self.runner.acceleration_scratch_alignment.max(1);
        let scratch = self
            .buffer(
                sizes.build_scratch_size.max(1) + alignment - 1,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?
            .bda;
        info = info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.next_multiple_of(alignment),
            });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        self.runner.one_shot(|dev, cmd| unsafe {
            self.api
                .cmd_build_acceleration_structures(cmd, &[info], &[&range]);
            let visibility = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&visibility),
            );
        })?;
        Ok(unsafe {
            self.api.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(handle),
            )
        })
    }

    fn build_opaque_triangles(
        &mut self,
        triangles: &[[[f32; 3]; 3]],
        vertex_count: u32,
        params: RayProbeInstance,
    ) -> Result<u64, GpuError> {
        let input_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let vertices = self.buffer(std::mem::size_of_val(triangles) as u64, input_usage)?;
        unsafe { vertices.as_mut_slice(triangles.len()) }.copy_from_slice(triangles);
        let mesh = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vertices.bda,
            })
            .vertex_stride(12)
            .max_vertex(vertex_count - 1)
            .index_type(vk::IndexType::NONE_KHR);
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: mesh });
        let primitive_count = vertex_count / 3;
        let blas = self.build(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            geometry,
            primitive_count,
        )?;

        let instance = self.buffer(
            std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64,
            input_usage,
        )?;
        let [x, y, z] = params.translation;
        (unsafe { instance.as_mut_slice(1) })[0] = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z],
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, params.instance_mask),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas,
            },
        };
        let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
            vk::DeviceOrHostAddressConstKHR {
                device_address: instance.bda,
            },
        );
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
        self.build(vk::AccelerationStructureTypeKHR::TOP_LEVEL, geometry, 1)
    }
}

fn ray_push(
    scene_address: u64,
    output: &BdaBuffer,
    origin: [f32; 3],
    direction: [f32; 3],
    [t_min, t_max]: [f32; 2],
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(48);
    bytes.extend_from_slice(&scene_address.to_le_bytes());
    bytes.extend_from_slice(&output.bda.to_le_bytes());
    for value in origin
        .into_iter()
        .chain([t_min])
        .chain(direction)
        .chain([t_max])
    {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Rejects inputs the hardware query cannot represent faithfully, with an
/// explicit reason: non-finite geometry, rays or transforms, a zero
/// direction, or a negative/non-finite `t_max`. Callers fall back to their
/// software traversal on error instead of trusting an undefined result.
pub fn validate_opaque_triangle_query(
    triangles: &[[[f32; 3]; 3]],
    origin: [f32; 3],
    direction: [f32; 3],
    t_max: f32,
    params: RayProbeInstance,
) -> Result<(), GpuError> {
    if !origin.iter().chain(&direction).all(|n| n.is_finite()) {
        return Err(GpuError::Unsupported(
            "ray probe: non-finite ray origin or direction",
        ));
    }
    if direction == [0.0; 3] {
        return Err(GpuError::Unsupported("ray probe: zero ray direction"));
    }
    if !t_max.is_finite() || t_max < 0.0 {
        return Err(GpuError::Unsupported(
            "ray probe: t_max must be finite and non-negative",
        ));
    }
    if !params.translation.iter().all(|n| n.is_finite()) {
        return Err(GpuError::Unsupported(
            "ray probe: non-finite instance transform",
        ));
    }
    if !triangles.iter().flatten().flatten().all(|n| n.is_finite()) {
        return Err(GpuError::Unsupported(
            "ray probe: non-finite triangle vertex",
        ));
    }
    if triangles
        .len()
        .checked_mul(3)
        .and_then(|v| u32::try_from(v).ok())
        .is_none()
    {
        return Err(GpuError::Unsupported("ray probe: too many triangles"));
    }
    Ok(())
}

/// Independent CPU reference for [`ComputeRunner::query_opaque_instance_timed`]:
/// closest Möller–Trumbore hit over `[0, t_max]` with back faces kept (the
/// probe instance disables culling), the instance translation applied, and
/// the instance/ray mask test. Degenerate triangles never hit.
pub fn cpu_closest_opaque_triangle(
    triangles: &[[[f32; 3]; 3]],
    origin: [f32; 3],
    direction: [f32; 3],
    t_max: f32,
    params: RayProbeInstance,
) -> Option<TriangleHit> {
    if params.instance_mask & params.ray_mask == 0 {
        return None;
    }
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let widen = |v: [f32; 3]| v.map(f64::from);
    let t = widen(params.translation);
    let (o, d) = (widen(origin), widen(direction));
    let mut best: Option<TriangleHit> = None;
    for (index, tri) in triangles.iter().enumerate() {
        let [a, b, c] = tri.map(|v| {
            let v = widen(v);
            [v[0] + t[0], v[1] + t[1], v[2] + t[2]]
        });
        let (e1, e2) = (sub(b, a), sub(c, a));
        let p = cross(d, e2);
        let det = dot(e1, p);
        if det.abs() < 1e-12 {
            continue;
        }
        let s = sub(o, a);
        let u = dot(s, p) / det;
        let q = cross(s, e1);
        let v = dot(d, q) / det;
        let hit_t = dot(e2, q) / det;
        if u < 0.0 || v < 0.0 || u + v > 1.0 || hit_t < 0.0 || hit_t > f64::from(t_max) {
            continue;
        }
        if best.is_none_or(|h| (hit_t as f32) < h.t) {
            best = Some(TriangleHit {
                primitive: index as u32,
                t: hit_t as f32,
                barycentrics: [u as f32, v as f32],
            });
        }
    }
    best
}

impl ComputeRunner {
    /// Traces one ray against opaque triangles in an existing Vulkan TLAS.
    ///
    /// # Safety
    /// The caller keeps a valid TLAS of opaque triangles alive for the call,
    /// makes its build visible to compute, and supplies valid Vulkan ray inputs.
    pub unsafe fn trace_opaque_triangle_distance(
        &self,
        tlas: u64,
        origin: [f32; 3],
        direction: [f32; 3],
        range: [f32; 2],
    ) -> Result<f32, GpuError> {
        if !self.ray_query {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT.into());
        }
        let output = self.alloc_bda_buffer(4)?;
        let push = ray_push(tlas, &output, origin, direction, range);
        static SHADER: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        let shader = SHADER.get_or_init(strata_shader::rayquery::compile_closest_hit_distance);
        let result = self
            .dispatch_spirv(shader, &push, [1, 1, 1])
            .map(|()| unsafe { output.as_slice::<f32>(1)[0] });
        self.free_bda_buffer(output);
        result
    }

    pub fn query_opaque_triangles(
        &self,
        triangles: &[[[f32; 3]; 3]],
        origin: [f32; 3],
        direction: [f32; 3],
        t_max: f32,
    ) -> Result<Option<TriangleHit>, GpuError> {
        self.query_opaque_triangles_timed(triangles, origin, direction, t_max)
            .map(|(hit, _)| hit)
    }

    pub fn query_opaque_triangles_timed(
        &self,
        triangles: &[[[f32; 3]; 3]],
        origin: [f32; 3],
        direction: [f32; 3],
        t_max: f32,
    ) -> Result<(Option<TriangleHit>, RayQueryTiming), GpuError> {
        self.query_opaque_instance_timed(
            triangles,
            origin,
            direction,
            t_max,
            RayProbeInstance::default(),
        )
    }

    pub fn query_opaque_instance_timed(
        &self,
        triangles: &[[[f32; 3]; 3]],
        origin: [f32; 3],
        direction: [f32; 3],
        t_max: f32,
        params: RayProbeInstance,
    ) -> Result<(Option<TriangleHit>, RayQueryTiming), GpuError> {
        let api = self
            .acceleration_structure
            .as_ref()
            .filter(|_| self.ray_query)
            .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        if triangles.is_empty() {
            return Ok((None, RayQueryTiming::default()));
        }
        let vertex_count = u32::try_from(triangles.len().saturating_mul(3))
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let primitive_count = vertex_count / 3;
        let mut limits = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        unsafe {
            self.instance.get_physical_device_properties2(
                self.pdev,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut limits),
            );
        }
        if u64::from(primitive_count) > limits.max_primitive_count {
            return Err(GpuError::Unsupported(
                "ray probe: triangle count exceeds the device's maxPrimitiveCount",
            ));
        }
        if limits.max_instance_count == 0 {
            return Err(GpuError::Unsupported(
                "ray probe: device reports no TLAS instances",
            ));
        }
        validate_opaque_triangle_query(triangles, origin, direction, t_max, params)?;
        let build = std::time::Instant::now();
        let mut scene = QueryScene {
            runner: self,
            api,
            structures: Vec::new(),
            buffers: Vec::new(),
        };
        let tlas = scene.build_opaque_triangles(triangles, vertex_count, params)?;
        let build = build.elapsed();
        let trace = std::time::Instant::now();

        let output = scene.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let mut push = ray_push(tlas, output, origin, direction, [0.0, t_max]);
        push.extend_from_slice(&u32::from(params.ray_mask).to_le_bytes());
        static SHADER: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        let words = SHADER.get_or_init(|| {
            strata_runtime_shaders::RAY_PROBE_SPV
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect()
        });
        self.dispatch_spirv(words, &push, [1, 1, 1])?;
        let result = unsafe { output.as_slice::<u32>(4) };
        let hit = (result[0] != u32::MAX).then(|| TriangleHit {
            primitive: result[0],
            t: f32::from_bits(result[1]),
            barycentrics: [f32::from_bits(result[2]), f32::from_bits(result[3])],
        });
        Ok((
            hit,
            RayQueryTiming {
                build,
                trace: trace.elapsed(),
            },
        ))
    }
}

/// CLI argument passed to the out-of-process ray-tracing node probe child.
///
/// Running the probe in a separate process prevents allocating a probe buffer
/// on the title's Vulkan device before UMA layout is established (which
/// black-screens RDNA 2 GPUs such as the RX 6700 XT).
pub const NODE_PROBE_ARG: &str = "node-probe";

/// Maximum time to wait for the out-of-process `node-probe` child to exit.
pub const NODE_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Exit code returned by [`run_node_probe_standalone`] when hardware ray query
/// matches the expected console intersection result.
pub const NODE_PROBE_EXIT_OK: i32 = 0;
/// Exit code when the probe ran but returned an unexpected result or failed.
pub const NODE_PROBE_EXIT_MISMATCH: i32 = 1;
/// Exit code when no Vulkan host device could be created.
pub const NODE_PROBE_EXIT_NO_DEVICE: i32 = 2;

/// Spawns `current_exe() node-probe` in an isolated child process so the
/// hardware RT probe never touches the title's Vulkan device.
pub fn probe_node_apart() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.arg(NODE_PROBE_ARG);
    probe_node_apart_with_command(cmd, NODE_PROBE_TIMEOUT)
}

/// Spawns `cmd` with null stdin/stdout and waits up to `timeout` for exit 0.
/// Kills the child and returns `false` if it exceeds `timeout`.
pub fn probe_node_apart_with_command(
    mut cmd: std::process::Command,
    timeout: std::time::Duration,
) -> bool {
    let mut child = match cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(_) => return false,
    };
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Entry point for `<exe> node-probe`: creates a standalone `ComputeRunner`
/// in this child process, executes the canonical opaque-triangle RT probe,
/// and returns [`NODE_PROBE_EXIT_OK`] (0) when hardware ray query succeeds.
pub fn run_node_probe_standalone() -> i32 {
    let Ok(runner) = ComputeRunner::new() else {
        return NODE_PROBE_EXIT_NO_DEVICE;
    };
    let tri = [[[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]]];
    match runner.query_opaque_triangles(&tri, [0.0; 3], [0.0, 0.0, 1.0], 10.0) {
        Ok(Some(hit)) if hit.primitive == 0 && (hit.t - 2.0).abs() < 1e-3 => NODE_PROBE_EXIT_OK,
        _ => NODE_PROBE_EXIT_MISMATCH,
    }
}

/// Probes `RADV.bvh64` capability by combining the active driver name, `RADV_PERFTEST`
/// environment flag, and an optional live hardware ray-query sanity check on `runner`.
pub fn probe_radv_bvh64_capability(
    driver_name: &str,
    runner: Option<&ComputeRunner>,
) -> crate::radv_alias::RadvBvh64Capability {
    let probe_passed = match runner {
        Some(r) if r.ray_query && r.acceleration_structure.is_some() => {
            let tri = [[[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]]];
            matches!(
                r.query_opaque_triangles(&tri, [0.0; 3], [0.0, 0.0, 1.0], 10.0),
                Ok(Some(hit)) if hit.primitive == 0 && (hit.t - 2.0).abs() < 1e-3
            )
        }
        _ => false,
    };
    crate::radv_alias::RadvBvh64Capability::detect_from_env(driver_name, probe_passed)
}

/// Runs an in-frame dual-dispatch `rt_diff` validation on `runner` by tracing `rays` against
/// `triangles` with Hardware RayQuery and comparing against the provided SW-BVH outputs.
pub fn dual_dispatch_rt_diff_triangles(
    runner: &ComputeRunner,
    triangles: &[[[f32; 3]; 3]],
    rays: &[([f32; 3], [f32; 3], f32)],
    sw_outputs: &[crate::raytracing::RtSampleHit],
    config: crate::raytracing::RtDiffConfig,
    frame_index: u64,
) -> Result<crate::raytracing::RtDiffReport, GpuError> {
    let mut hw_outputs = Vec::with_capacity(rays.len());
    for &(origin, direction, t_max) in rays {
        let hit = runner.query_opaque_triangles(triangles, origin, direction, t_max)?;
        hw_outputs.push(crate::raytracing::RtSampleHit::from(hit));
    }
    let validator = crate::raytracing::RtDiffValidator::new(config);
    Ok(validator.validate_frame(frame_index, sw_outputs, &hw_outputs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_process_node_probe_handles_success_failure_and_timeout() {
        #[cfg(windows)]
        let ok_cmd = {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "exit 0"]);
            c
        };
        #[cfg(not(windows))]
        let ok_cmd = std::process::Command::new("true");
        assert!(probe_node_apart_with_command(
            ok_cmd,
            std::time::Duration::from_secs(5)
        ));

        #[cfg(windows)]
        let fail_cmd = {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "exit 1"]);
            c
        };
        #[cfg(not(windows))]
        let fail_cmd = std::process::Command::new("false");
        assert!(!probe_node_apart_with_command(
            fail_cmd,
            std::time::Duration::from_secs(5)
        ));

        #[cfg(windows)]
        let slow_cmd = {
            let mut c = std::process::Command::new("ping");
            c.args(["-n", "10", "127.0.0.1"]);
            c
        };
        #[cfg(not(windows))]
        let slow_cmd = {
            let mut c = std::process::Command::new("sleep");
            c.arg("5");
            c
        };
        assert!(!probe_node_apart_with_command(
            slow_cmd,
            std::time::Duration::from_millis(60)
        ));
    }

    #[test]
    fn query_validation_reports_explicit_reasons() {
        let tri = [[[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]]];
        let ok = RayProbeInstance::default();
        let check =
            |tris: &[[[f32; 3]; 3]], o, d, t, p| validate_opaque_triangle_query(tris, o, d, t, p);
        assert!(check(&tri, [0.0; 3], [0.0, 0.0, 1.0], 10.0, ok).is_ok());
        assert!(check(&tri, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0, ok).is_err());
        assert!(check(&tri, [0.0; 3], [0.0; 3], 10.0, ok).is_err());
        assert!(check(&tri, [0.0; 3], [0.0, 0.0, 1.0], -1.0, ok).is_err());
        assert!(check(&tri, [0.0; 3], [0.0, 0.0, 1.0], f32::INFINITY, ok).is_err());
        let moved = RayProbeInstance {
            translation: [f32::INFINITY, 0.0, 0.0],
            ..ok
        };
        assert!(check(&tri, [0.0; 3], [0.0, 0.0, 1.0], 10.0, moved).is_err());
        let bad = [[[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]];
        assert!(check(&bad, [0.0; 3], [0.0, 0.0, 1.0], 10.0, ok).is_err());
    }

    /// Synthetic scene: overlapping triangles at distinct depths, one
    /// degenerate triangle and one back-facing triangle.
    fn differential_scene() -> Vec<[[f32; 3]; 3]> {
        vec![
            [[-2.0, -2.0, 6.0], [2.0, -2.0, 6.0], [0.0, 2.0, 6.0]],
            [[-1.0, -1.0, 3.0], [1.0, -1.0, 3.0], [0.0, 1.0, 3.0]],
            [[0.0, 0.0, 4.0], [1.0, 1.0, 4.0], [2.0, 2.0, 4.0]],
            [[3.0, 3.0, 5.0], [2.0, 4.0, 5.0], [4.0, 4.0, 5.0]],
        ]
    }

    fn differential_rays() -> Vec<([f32; 3], [f32; 3], f32)> {
        let mut rays = Vec::new();
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        for _ in 0..48 {
            let origin = [next() * 8.0 - 4.0, next() * 8.0 - 4.0, -1.0];
            rays.push((origin, [0.0, 0.0, 1.0], 20.0));
        }
        // Short t_max: misses the far triangle; exact misses outside geometry.
        rays.push(([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.5));
        rays.push(([10.0, 10.0, 0.0], [0.0, 0.0, 1.0], 20.0));
        rays.push(([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 20.0));
        rays
    }

    #[test]
    fn cpu_reference_handles_hits_misses_masks_and_transforms() {
        let scene = differential_scene();
        let ok = RayProbeInstance::default();
        let hit = cpu_closest_opaque_triangle(&scene, [0.0; 3], [0.0, 0.0, 1.0], 20.0, ok).unwrap();
        assert_eq!((hit.primitive, hit.t), (1, 3.0));
        assert!(cpu_closest_opaque_triangle(&scene, [0.0; 3], [0.0, 0.0, 1.0], 2.5, ok).is_none());
        let back =
            cpu_closest_opaque_triangle(&scene, [0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 20.0, ok);
        assert_eq!(back.map(|h| h.primitive), Some(0));
        let masked = RayProbeInstance {
            instance_mask: 0x0f,
            ray_mask: 0xf0,
            ..ok
        };
        assert!(
            cpu_closest_opaque_triangle(&scene, [0.0; 3], [0.0, 0.0, 1.0], 20.0, masked).is_none()
        );
        let moved = RayProbeInstance {
            translation: [0.0, 0.0, 1.0],
            ..ok
        };
        let hit =
            cpu_closest_opaque_triangle(&scene, [0.0; 3], [0.0, 0.0, 1.0], 20.0, moved).unwrap();
        assert_eq!((hit.primitive, hit.t), (1, 4.0));
    }

    /// Hardware ray query against the independent CPU reference: hits,
    /// misses, t_max clipping, back faces, translation and masks.
    #[test]
    fn hardware_ray_query_matches_cpu_reference() {
        let runner = match ComputeRunner::new() {
            Ok(runner) if runner.ray_query && runner.acceleration_structure.is_some() => runner,
            Ok(_) => {
                eprintln!("skipping ray-query differential test: no ray query support");
                return;
            }
            Err(error) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping ray-query differential test: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        let scene = differential_scene();
        let instances = [
            RayProbeInstance::default(),
            RayProbeInstance {
                translation: [0.5, -0.25, 1.0],
                ..Default::default()
            },
            RayProbeInstance {
                instance_mask: 0x01,
                ray_mask: 0x02,
                ..Default::default()
            },
        ];
        for params in instances {
            for (origin, direction, t_max) in differential_rays() {
                let expected =
                    cpu_closest_opaque_triangle(&scene, origin, direction, t_max, params);
                let (actual, _) = runner
                    .query_opaque_instance_timed(&scene, origin, direction, t_max, params)
                    .unwrap();
                match (expected, actual) {
                    (None, None) => {}
                    (Some(e), Some(a)) => {
                        assert_eq!(a.primitive, e.primitive, "{origin:?} {params:?}");
                        assert!((a.t - e.t).abs() <= 1e-4, "{origin:?}: {} vs {}", a.t, e.t);
                    }
                    // Rays grazing an edge may legitimately differ under
                    // watertight hardware tests; report anything else.
                    (e, a) => {
                        let near_edge = e.or(a).is_some_and(|h| {
                            let [u, v] = h.barycentrics;
                            u < 1e-3 || v < 1e-3 || (1.0 - u - v) < 1e-3
                        });
                        assert!(
                            near_edge,
                            "{origin:?} {params:?}: cpu {e:?} vs device {a:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn emitted_ray_query_uses_tlas_address_and_returns_t_max_on_miss() {
        let shader = strata_shader::rayquery::compile_closest_hit_distance();
        if crate::envx::var_os("STRATA_REQUIRE_SPIRV_VAL").is_some() {
            let path =
                std::env::temp_dir().join(format!("strata-ray-emitter-{}.spv", std::process::id()));
            let bytes = shader
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>();
            std::fs::write(&path, bytes).unwrap();
            let output = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device");
            return;
        };
        let Some(api) = runner
            .acceleration_structure
            .as_ref()
            .filter(|_| runner.ray_query)
        else {
            eprintln!("no Vulkan ray query capability");
            return;
        };
        let mut scene = QueryScene {
            runner: &runner,
            api,
            structures: Vec::new(),
            buffers: Vec::new(),
        };
        let tlas = scene
            .build_opaque_triangles(
                &[[[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]]],
                3,
                RayProbeInstance::default(),
            )
            .unwrap();
        let samples = [([0.0; 3], 2.0), ([2.0, 0.0, 0.0], 10.0)];
        for (origin, expected) in samples {
            let result = unsafe {
                runner.trace_opaque_triangle_distance(tlas, origin, [0.0, 0.0, 1.0], [0.0, 10.0])
            }
            .unwrap();
            assert_eq!(result, expected);
        }
    }
}
