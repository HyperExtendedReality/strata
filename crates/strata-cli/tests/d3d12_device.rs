#![cfg(windows)]

//! The title-facing D3D12 ABI end to end on a live GPU: a device from
//! `StandardDevice::new_boxed`, a root signature from its serialized form, a
//! graphics PSO from raw RDNA2 vertex/pixel code, a render target in an RTV
//! heap, clears, viewport and scissor state, a draw, and the result read
//! back through `Map` — every call through the `d3d12.h` vtable slots.

use std::ffi::c_void;

use strata_hle::d3d12_abi::*;
use strata_hle::d3d12_types::*;
use strata_shader::test_kernels::{fullscreen_triangle_vs, interpolated_color_ps};

unsafe fn f<T: Copy>(p: *mut c_void, slot: usize) -> T {
    unsafe {
        let vt = *(p as *const *const VTableSlot);
        std::mem::transmute_copy(&(*vt.add(slot)).0)
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The 8x8 RGBA8 target's pixels (rows 256 bytes apart).
unsafe fn pixels(base: *const u8) -> Vec<[u8; 4]> {
    let mut v = Vec::new();
    for y in 0..8 {
        for x in 0..8 {
            let p = unsafe { base.add(y * 256 + x * 4) };
            v.push(unsafe { std::ptr::read(p as *const [u8; 4]) });
        }
    }
    v
}

fn near(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 2)
}

#[test]
fn a_title_draws_through_the_d3d12_vtables() {
    draw_through_d3d12(
        &bytes(&fullscreen_triangle_vs()),
        &bytes(&interpolated_color_ps()),
        &[[64, 128, 191, 255]],
    );
}

#[test]
fn dxil_vertex_and_pixel_draw_through_the_d3d12_vtables() {
    use std::process::Command;

    let dxc = std::env::var_os("STRATA_DXC").unwrap_or_else(|| "dxc".into());
    let dir = std::env::temp_dir().join(format!("strata-dxil-graphics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("triangle.hlsl");
    let output = dir.join("triangle.dxil");
    std::fs::write(
        &source,
        r"
        struct Vertex { float4 position : SV_Position; float3 color : COLOR0; float blue : COLOR1; };
        Vertex vs(uint inst : SV_InstanceID, uint id : SV_VertexID) {
            float2 pos = float2((id << 1u) & 2u, id & 2u);
            Vertex result;
            uint depth = inst > 0 ? 1u : 0u;
            result.position = float4(pos * 2.0 - 1.0, float(depth) * 0.25, 1.0);
            result.color = float3(pos.x, 0.25, 0.5);
            result.blue = 0.5;
            return result;
        }
        struct Targets { float4 one : SV_Target1; float4 zero : SV_Target0; };
        Targets ps(float blue : COLOR1, float2 color : COLOR0, float4 pos : SV_Position,
                   bool front : SV_IsFrontFace) {
            Targets result;
            result.one = float4((color.x / blue) * 0.5, color.y, blue, 1.0) * pos.w;
            result.zero = float4(front ? 0.25 : 0.125, 0.5, 0.75, pos.w);
            return result;
        }
        float4 ps_missing_lane(float4 color : COLOR0) : SV_Target0 {
            return color;
        }
    ",
    )
    .unwrap();
    let compile = |profile, entry| {
        let result = Command::new(&dxc)
            .args(["-T", profile, "-E", entry, "-Fo"])
            .arg(&output)
            .arg(&source)
            .output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        std::fs::read(&output)
    };
    let stages = compile("vs_6_0", "vs").and_then(|vertex| {
        let pixel = compile("ps_6_0", "ps")?;
        let signature = strata_shader::dxil::reflect_dx_shader(&vertex).unwrap();
        let colors: Vec<_> = signature
            .outputs
            .iter()
            .filter(|e| e.semantic_name == "COLOR")
            .collect();
        assert_eq!(colors.len(), 2);
        assert_eq!(colors[0].register, colors[1].register);
        assert_eq!(colors[0].mask | colors[1].mask, 0xf);
        let missing_lane = compile("ps_6_0", "ps_missing_lane")?;
        assert!(matches!(
            strata_shader::dxil::compile_dxil_graphics_pair(&vertex, &missing_lane),
            Err(strata_shader::dxil::DxilError::InvalidProgram(
                "DXIL varying signatures do not match"
            ))
        ));
        Ok((vertex, pixel))
    });
    let _ = std::fs::remove_file(output);
    let _ = std::fs::remove_file(source);
    let _ = std::fs::remove_dir(dir);
    match stages {
        Ok((vertex, pixel)) => {
            draw_through_d3d12(&vertex, &pixel, &[[32, 128, 191, 255], [0, 64, 128, 255]])
        }
        Err(error)
            if error.kind() == std::io::ErrorKind::NotFound
                && std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_none() =>
        {
            eprintln!("DXC unavailable: {error}");
        }
        Err(error) => panic!("DXIL fixture compilation failed: {error}"),
    }
}

/// A draw whose pipeline is still building in the background is skipped, so
/// which pixels arrive would depend on the driver's cache: build in line.
fn build_pipelines_in_line() {
    // SAFETY: Windows' environment calls are thread safe.
    unsafe { std::env::set_var("STRATA_ASYNC_PIPELINES", "0") };
}

fn draw_through_d3d12(vs: &[u8], ps: &[u8], colors: &[[u8; 4]]) {
    build_pipelines_in_line();
    let dev = StandardDevice::new_boxed() as *mut c_void;
    if unsafe { (*(dev as *const StandardDevice)).inner.backend.is_none() } {
        eprintln!("no Vulkan 1.3 GPU: skipped");
        return;
    }
    unsafe {
        let get_removed_reason: unsafe extern "system" fn(*mut c_void) -> i32 =
            f(dev, DEVICE_SLOT_GET_DEVICE_REMOVED_REASON);
        assert_eq!(get_removed_reason(dev), 0);
        // Root signature: no parameters.
        let desc: [u64; 5] = [0, 0, 0, 0, 0];
        let blob = serialize_root_signature(desc.as_ptr() as *const u8, 1);
        let create_rs: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const u8,
            usize,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_ROOT_SIGNATURE);
        let mut rs = std::ptr::null_mut();
        assert_eq!(
            create_rs(dev, 0, blob.as_ptr(), blob.len(), std::ptr::null(), &mut rs),
            S_OK
        );

        // Graphics PSO from the fixture's vertex and pixel programs.
        let mut pd: GraphicsPipelineStateDesc = std::mem::zeroed();
        pd.root_signature = rs;
        pd.vs = ShaderBytecode {
            ptr: vs.as_ptr(),
            len: vs.len(),
        };
        pd.ps = ShaderBytecode {
            ptr: ps.as_ptr(),
            len: ps.len(),
        };
        for i in 0..colors.len() {
            pd.blend.render_target[i].write_mask = 0xf;
            pd.rtv_formats[i] = 28; // R8G8B8A8_UNORM
        }
        pd.sample_mask = u32::MAX;
        pd.rasterizer.fill_mode = 3;
        pd.rasterizer.cull_mode = 1;
        pd.rasterizer.depth_clip_enable = 1;
        pd.primitive_topology_type = 3;
        pd.num_render_targets = colors.len() as u32;
        pd.sample_count = 1;
        let create_pso: unsafe extern "system" fn(
            *mut c_void,
            *const GraphicsPipelineStateDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_GRAPHICS_PSO);
        let mut pso = std::ptr::null_mut();
        assert_eq!(create_pso(dev, &pd, std::ptr::null(), &mut pso), S_OK);

        // An 8x8 render target and its RTV.
        let rd = ResourceDesc {
            dimension: DIMENSION_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            flags: 1, // ALLOW_RENDER_TARGET
            ..Default::default()
        };
        let create_res: unsafe extern "system" fn(
            *mut c_void,
            *const HeapProperties,
            u32,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMITTED_RESOURCE);
        let targets: Vec<_> = colors
            .iter()
            .map(|_| {
                let mut rt = std::ptr::null_mut();
                assert_eq!(
                    create_res(
                        dev,
                        &HeapProperties::default(),
                        0,
                        &rd,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        &mut rt
                    ),
                    S_OK
                );
                rt
            })
            .collect();
        let rt = targets[0];
        let create_heap: unsafe extern "system" fn(
            *mut c_void,
            *const DescriptorHeapDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP);
        let mut heap = std::ptr::null_mut();
        let hd = DescriptorHeapDesc {
            heap_type: HEAP_TYPE_RTV,
            num_descriptors: colors.len() as u32 + u32::from(colors.len() > 1),
            ..Default::default()
        };
        assert_eq!(create_heap(dev, &hd, std::ptr::null(), &mut heap), S_OK);
        let cpu_start: unsafe extern "system" fn(*mut c_void, *mut u64) -> *mut u64 = f(heap, 9);
        let mut rtv = 0u64;
        cpu_start(heap, &mut rtv);
        let create_rtv: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const RenderTargetViewDesc,
            u64,
        ) = f(dev, DEVICE_SLOT_CREATE_RTV);
        let descriptor_stride: unsafe extern "system" fn(*mut c_void, u32) -> u32 =
            f(dev, DEVICE_SLOT_GET_DESCRIPTOR_HANDLE_INC);
        let stride = u64::from(descriptor_stride(dev, HEAP_TYPE_RTV));
        for (i, &target) in targets.iter().enumerate() {
            create_rtv(dev, target, std::ptr::null(), rtv + i as u64 * stride);
        }

        // Queue and list.
        let create_q: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12CommandQueueDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_QUEUE);
        let mut q = std::ptr::null_mut();
        assert_eq!(
            create_q(
                dev,
                &D3D12CommandQueueDesc::default(),
                std::ptr::null(),
                &mut q
            ),
            S_OK
        );
        let create_cl: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_LIST);
        let mut list = std::ptr::null_mut();
        assert_eq!(
            create_cl(
                dev,
                0,
                0,
                std::ptr::null_mut(),
                pso,
                std::ptr::null(),
                &mut list
            ),
            S_OK
        );

        let set_rs: unsafe extern "system" fn(*mut c_void, *mut c_void) =
            f(list, CMDLIST_SLOT_SET_GRAPHICS_ROOT_SIGNATURE);
        let set_vp: unsafe extern "system" fn(*mut c_void, u32, *const Viewport) =
            f(list, CMDLIST_SLOT_RS_SET_VIEWPORTS);
        let set_sc: unsafe extern "system" fn(*mut c_void, u32, *const Rect) =
            f(list, CMDLIST_SLOT_RS_SET_SCISSOR_RECTS);
        let set_rt: unsafe extern "system" fn(*mut c_void, u32, *const u64, i32, *const u64) =
            f(list, CMDLIST_SLOT_OM_SET_RENDER_TARGETS);
        let clear: unsafe extern "system" fn(*mut c_void, u64, *const f32, u32, *const Rect) =
            f(list, CMDLIST_SLOT_CLEAR_RENDER_TARGET_VIEW);
        let draw: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) =
            f(list, CMDLIST_SLOT_DRAW_INSTANCED);
        let close: unsafe extern "system" fn(*mut c_void) -> i32 = f(list, CMDLIST_SLOT_CLOSE);
        let reset: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32 =
            f(list, CMDLIST_SLOT_RESET);
        let exec: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) =
            f(q, QUEUE_SLOT_EXECUTE_COMMAND_LISTS);
        let map: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(rt, RESOURCE_SLOT_MAP);
        let mut mapped = std::ptr::null_mut();
        assert_eq!(map(rt, 0, std::ptr::null(), &mut mapped), S_OK);
        let create_fence: unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_FENCE);
        let mut fence = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 0, 0, std::ptr::null(), &mut fence), S_OK);
        let signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 =
            f(q, QUEUE_SLOT_SIGNAL);
        let wait: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> i32 =
            f(fence, FENCE_SLOT_SET_EVENT_ON_COMPLETION);
        // Submit, wait on a fence, then `Map` each target for reading, as a
        // title does before its CPU looks at what the GPU drew.
        let mut fence_value = 0;
        let mut run = |list: *mut c_void| {
            exec(q, 1, &list);
            fence_value += 1;
            assert_eq!(signal(q, fence, fence_value), S_OK);
            assert_eq!(wait(fence, fence_value, std::ptr::null_mut()), S_OK);
            for &target in &targets {
                let mut image = std::ptr::null_mut();
                assert_eq!(map(target, 0, std::ptr::null(), &mut image), S_OK);
            }
        };

        // 1. A clear alone: every pixel blue.
        set_rt(list, colors.len() as u32, &rtv, 1, std::ptr::null());
        clear(
            list,
            rtv,
            [0.0f32, 0.0, 1.0, 1.0].as_ptr(),
            0,
            std::ptr::null(),
        );
        assert_eq!(close(list), S_OK);
        run(list);
        for (i, px) in pixels(mapped as *const u8).into_iter().enumerate() {
            assert!(near(px, [0, 0, 255, 255]), "clear pixel {i}: {px:?}");
        }

        // 2. Clear red, then a fullscreen triangle writing param0 everywhere.
        assert_eq!(reset(list, std::ptr::null_mut(), pso), S_OK);
        set_rs(list, rs);
        let vp = Viewport {
            width: 8.0,
            height: 8.0,
            max_depth: 1.0,
            ..Default::default()
        };
        set_vp(list, 1, &vp);
        set_sc(
            list,
            1,
            &Rect {
                left: 0,
                top: 0,
                right: 8,
                bottom: 8,
            },
        );
        set_rt(list, colors.len() as u32, &rtv, 1, std::ptr::null());
        clear(
            list,
            rtv,
            [1.0f32, 0.0, 0.0, 1.0].as_ptr(),
            0,
            std::ptr::null(),
        );
        draw(list, 3, 1, 0, 0);
        assert_eq!(close(list), S_OK);
        run(list);
        let param0 = colors[0];
        for (index, (&target, &expected)) in targets.iter().zip(colors).enumerate() {
            let mut image = std::ptr::null_mut();
            assert_eq!(map(target, 0, std::ptr::null(), &mut image), S_OK);
            for (i, pixel) in pixels(image.cast()).into_iter().enumerate() {
                let mut expected = expected;
                if index == 1 {
                    // The DXIL fixture interpolates red across the eight pixel centers.
                    expected[0] = ((i % 8) as f32 * 255.0 / 8.0 + 255.0 / 16.0).round() as u8;
                }
                assert!(near(pixel, expected), "target {index} pixel {i}: {pixel:?}");
            }
        }

        // 3. An indexed indirect draw with the right half clipped.
        let rd = ResourceDesc {
            dimension: DIMENSION_BUFFER,
            width: 64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            ..Default::default()
        };
        let mut draw_buffer = std::ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                &HeapProperties::default(),
                0,
                &rd,
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut draw_buffer
            ),
            S_OK
        );
        let va: unsafe extern "system" fn(*mut c_void) -> u64 =
            f(draw_buffer, RESOURCE_SLOT_GET_GPU_VA);
        let address = va(draw_buffer);
        let mut mapped_draw = std::ptr::null_mut();
        assert_eq!(
            map(draw_buffer, 0, std::ptr::null(), &mut mapped_draw),
            S_OK
        );
        let data = mapped_draw.cast::<u8>();
        data.cast::<[u16; 4]>().write([0, 1, 2, 3]);
        data.add(16)
            .cast::<[u32; 5]>()
            .write([3, 1, 1, (-1i32) as u32, 0]);
        assert_eq!(reset(list, std::ptr::null_mut(), pso), S_OK);
        set_rs(list, rs);
        set_vp(list, 1, &vp);
        set_sc(
            list,
            1,
            &Rect {
                left: 0,
                top: 0,
                right: 4,
                bottom: 8,
            },
        );
        set_rt(list, colors.len() as u32, &rtv, 1, std::ptr::null());
        clear(
            list,
            rtv,
            [0.0f32, 1.0, 0.0, 1.0].as_ptr(),
            0,
            std::ptr::null(),
        );
        let set_ib: unsafe extern "system" fn(*mut c_void, *const IndexBufferView) =
            f(list, CMDLIST_SLOT_IA_SET_INDEX_BUFFER);
        set_ib(
            list,
            &IndexBufferView {
                location: address,
                size: 8,
                format: 57, // R16_UINT
            },
        );
        let create_sig: unsafe extern "system" fn(
            *mut c_void,
            *const CommandSignatureDesc,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_SIGNATURE);
        let argument = IndirectArgumentDesc {
            arg_type: 1, // DRAW_INDEXED
            u: [0; 3],
        };
        let signature = CommandSignatureDesc {
            byte_stride: 20,
            num_argument_descs: 1,
            argument_descs: &argument,
            node_mask: 0,
        };
        let mut sig = std::ptr::null_mut();
        assert_eq!(
            create_sig(
                dev,
                &signature,
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut sig
            ),
            S_OK
        );
        let execute_indirect: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            u64,
            *mut c_void,
            u64,
        ) = f(list, CMDLIST_SLOT_EXECUTE_INDIRECT);
        execute_indirect(list, sig, 1, draw_buffer, 16, std::ptr::null_mut(), 0);
        assert_eq!(close(list), S_OK);
        run(list);
        for (i, px) in pixels(mapped as *const u8).into_iter().enumerate() {
            let want = if i % 8 < 4 { param0 } else { [0, 255, 0, 255] };
            assert!(near(px, want), "scissored pixel {i}: {px:?}");
        }

        if let [_, second] = targets.as_slice() {
            // Slot zero is unbound. SV_Target1 must still reach slot one.
            let null_rtv = rtv + 2 * stride;
            create_rtv(dev, std::ptr::null_mut(), std::ptr::null(), null_rtv);
            let handles = [null_rtv, rtv + stride];
            assert_eq!(reset(list, std::ptr::null_mut(), pso), S_OK);
            set_rs(list, rs);
            set_vp(list, 1, &vp);
            set_sc(
                list,
                1,
                &Rect {
                    left: 0,
                    top: 0,
                    right: 8,
                    bottom: 8,
                },
            );
            set_rt(list, 2, handles.as_ptr(), 0, std::ptr::null());
            clear(
                list,
                handles[1],
                [0.0f32, 0.0, 1.0, 1.0].as_ptr(),
                0,
                std::ptr::null(),
            );
            draw(list, 3, 1, 0, 0);
            assert_eq!(close(list), S_OK);
            run(list);
            let mut image = std::ptr::null_mut();
            assert_eq!(map(*second, 0, std::ptr::null(), &mut image), S_OK);
            assert!(near(pixels(image.cast())[0], [16, 64, 128, 255]));
            assert!(near(pixels(mapped.cast())[7], [0, 255, 0, 255]));

            // Reverse the pipeline's front-face orientation while holding the
            // vertex winding constant and check the other DXIL select arm.
            pd.rasterizer.front_counter_clockwise = 1;
            let mut front_pso = std::ptr::null_mut();
            assert_eq!(create_pso(dev, &pd, std::ptr::null(), &mut front_pso), S_OK);
            assert_eq!(reset(list, std::ptr::null_mut(), front_pso), S_OK);
            set_rs(list, rs);
            set_vp(list, 1, &vp);
            set_sc(
                list,
                1,
                &Rect {
                    left: 0,
                    top: 0,
                    right: 8,
                    bottom: 8,
                },
            );
            set_rt(list, 2, &rtv, 1, std::ptr::null());
            draw(list, 3, 1, 0, 0);
            assert_eq!(close(list), S_OK);
            run(list);
            assert!(near(pixels(mapped.cast())[0], [64, 128, 191, 255]));
            let release_pso: unsafe extern "system" fn(*mut c_void) -> u32 =
                f(front_pso, SLOT_RELEASE);
            release_pso(front_pso);
        }

        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = f(dev, SLOT_RELEASE);
        for o in [list, q, heap, pso, rs, draw_buffer, sig, fence]
            .into_iter()
            .chain(targets)
        {
            let r: unsafe extern "system" fn(*mut c_void) -> u32 = f(o, SLOT_RELEASE);
            r(o);
        }
        assert_eq!(rel(dev), 0);
    }
}

/// The result of a translated guest draw reaches the display: a graphics PSO
/// from RDNA2 vertex/pixel code draws a fullscreen triangle into a render
/// target through the D3D12 vtables, the target is presented through the
/// `PresentX` export a title links, and the captured plane and composited
/// output carry the shader's colour. Opens a window for a moment.
#[test]
#[ignore = "opens a desktop window and requires a Vulkan GPU"]
fn translated_draw_result_is_presented_and_composited() {
    let (vs, ps) = (
        bytes(&fullscreen_triangle_vs()),
        bytes(&interpolated_color_ps()),
    );
    let expected = [64u8, 128, 191, 255];
    let dev = StandardDevice::new_boxed() as *mut c_void;
    if unsafe { (*(dev as *const StandardDevice)).inner.backend.is_none() } {
        eprintln!("no Vulkan 1.3 GPU: skipped");
        return;
    }
    unsafe {
        let desc: [u64; 5] = [0; 5];
        let blob = serialize_root_signature(desc.as_ptr() as *const u8, 1);
        let create_rs: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const u8,
            usize,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_ROOT_SIGNATURE);
        let mut rs = std::ptr::null_mut();
        assert_eq!(
            create_rs(dev, 0, blob.as_ptr(), blob.len(), std::ptr::null(), &mut rs),
            S_OK
        );

        let mut pd: GraphicsPipelineStateDesc = std::mem::zeroed();
        pd.root_signature = rs;
        pd.vs = ShaderBytecode {
            ptr: vs.as_ptr(),
            len: vs.len(),
        };
        pd.ps = ShaderBytecode {
            ptr: ps.as_ptr(),
            len: ps.len(),
        };
        pd.blend.render_target[0].write_mask = 0xf;
        pd.rtv_formats[0] = 28;
        pd.sample_mask = u32::MAX;
        pd.rasterizer.fill_mode = 3;
        pd.rasterizer.cull_mode = 1;
        pd.rasterizer.depth_clip_enable = 1;
        pd.primitive_topology_type = 3;
        pd.num_render_targets = 1;
        pd.sample_count = 1;
        let create_pso: unsafe extern "system" fn(
            *mut c_void,
            *const GraphicsPipelineStateDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_GRAPHICS_PSO);
        let mut pso = std::ptr::null_mut();
        assert_eq!(create_pso(dev, &pd, std::ptr::null(), &mut pso), S_OK);

        let rd = ResourceDesc {
            dimension: DIMENSION_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            flags: 1,
            ..Default::default()
        };
        let create_res: unsafe extern "system" fn(
            *mut c_void,
            *const HeapProperties,
            u32,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMITTED_RESOURCE);
        let mut rt = std::ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                &HeapProperties::default(),
                0,
                &rd,
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut rt
            ),
            S_OK
        );
        let create_heap: unsafe extern "system" fn(
            *mut c_void,
            *const DescriptorHeapDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP);
        let mut heap = std::ptr::null_mut();
        let hd = DescriptorHeapDesc {
            heap_type: HEAP_TYPE_RTV,
            num_descriptors: 1,
            ..Default::default()
        };
        assert_eq!(create_heap(dev, &hd, std::ptr::null(), &mut heap), S_OK);
        let cpu_start: unsafe extern "system" fn(*mut c_void, *mut u64) -> *mut u64 = f(heap, 9);
        let mut rtv = 0u64;
        cpu_start(heap, &mut rtv);
        let create_rtv: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const RenderTargetViewDesc,
            u64,
        ) = f(dev, DEVICE_SLOT_CREATE_RTV);
        create_rtv(dev, rt, std::ptr::null(), rtv);

        let create_q: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12CommandQueueDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_QUEUE);
        let mut q = std::ptr::null_mut();
        assert_eq!(
            create_q(
                dev,
                &D3D12CommandQueueDesc::default(),
                std::ptr::null(),
                &mut q
            ),
            S_OK
        );
        let create_cl: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_LIST);
        let mut list = std::ptr::null_mut();
        assert_eq!(
            create_cl(
                dev,
                0,
                0,
                std::ptr::null_mut(),
                pso,
                std::ptr::null(),
                &mut list
            ),
            S_OK
        );

        let set_rs: unsafe extern "system" fn(*mut c_void, *mut c_void) =
            f(list, CMDLIST_SLOT_SET_GRAPHICS_ROOT_SIGNATURE);
        let set_vp: unsafe extern "system" fn(*mut c_void, u32, *const Viewport) =
            f(list, CMDLIST_SLOT_RS_SET_VIEWPORTS);
        let set_sc: unsafe extern "system" fn(*mut c_void, u32, *const Rect) =
            f(list, CMDLIST_SLOT_RS_SET_SCISSOR_RECTS);
        let set_rt: unsafe extern "system" fn(*mut c_void, u32, *const u64, i32, *const u64) =
            f(list, CMDLIST_SLOT_OM_SET_RENDER_TARGETS);
        let draw: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) =
            f(list, CMDLIST_SLOT_DRAW_INSTANCED);
        let close: unsafe extern "system" fn(*mut c_void) -> i32 = f(list, CMDLIST_SLOT_CLOSE);
        let exec: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) =
            f(q, QUEUE_SLOT_EXECUTE_COMMAND_LISTS);
        set_rs(list, rs);
        set_vp(
            list,
            1,
            &Viewport {
                width: 8.0,
                height: 8.0,
                max_depth: 1.0,
                ..Default::default()
            },
        );
        set_sc(
            list,
            1,
            &Rect {
                left: 0,
                top: 0,
                right: 8,
                bottom: 8,
            },
        );
        set_rt(list, 1, &rtv, 1, std::ptr::null());
        draw(list, 3, 1, 0, 0);
        assert_eq!(close(list), S_OK);
        exec(q, 1, &list);

        // Present the drawn target through the export a title links.
        let present: unsafe extern "system" fn(
            u32,
            *const c_void,
            *const c_void,
            *const c_void,
        ) -> i32 = std::mem::transmute(
            strata_hle::thunks::resolve_hle("d3d12_xs.dll", "PresentX").expect("PresentX"),
        );
        let resources = [rt];
        let mut plane = [0u8; 72];
        plane[8..12].copy_from_slice(&1u32.to_le_bytes());
        plane[16..24].copy_from_slice(&(resources.as_ptr() as u64).to_le_bytes());

        let dir =
            std::env::temp_dir().join(format!("strata-translated-present-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let before = strata_hle::thunks::frame_counts();
        strata_hle::frame_capture::arm_range(dir.join("frame.scap"), before.0 + 1, 1).unwrap();
        strata_hle::thunks::enable_window(true);
        assert_eq!(
            present(1, plane.as_ptr().cast(), std::ptr::null(), std::ptr::null()),
            0
        );
        strata_hle::thunks::enable_window(false);

        let counts = strata_hle::thunks::frame_counts();
        assert_eq!(counts.0 - before.0, 1, "one PresentX call");
        let events = strata_hle::thunks::present_event_counts();
        assert_eq!((events.errors, events.windowed_skips), (0, 0), "{events:?}");
        assert!(
            events.native_queued >= 1,
            "the swapchain accepted the frame"
        );
        assert_eq!(
            strata_hle::frame_capture::take_result().unwrap().unwrap(),
            dir.join("frame.scap")
        );
        let frame = strata_gpu::replay::ExecutableFrame::decode(
            &std::fs::read(dir.join("frame.scap")).expect("capture written"),
        )
        .unwrap();
        assert_eq!(frame.planes.len(), 1);
        let plane = &frame.planes[0];
        assert_eq!((plane.width, plane.height), (8, 8));
        for (i, px) in plane.pixels.chunks_exact(4).enumerate() {
            assert!(
                near(px.try_into().unwrap(), expected),
                "plane pixel {i}: {px:?}"
            );
        }
        // The composited output is the plane scaled to the window: its center
        // is the shader's colour too.
        let out = &frame.output;
        let (cx, cy) = (out.width as usize / 2, out.height as usize / 2);
        let center = &out.pixels[(cy * out.width as usize + cx) * 4..][..4];
        assert!(
            near(center.try_into().unwrap(), expected),
            "output center {center:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
