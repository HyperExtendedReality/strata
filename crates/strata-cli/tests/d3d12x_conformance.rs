#![cfg(windows)]

//! D3D12.X COM vtable, resource/heap/fence, upscaler NaN-validation, and
//! CPU-ceiling conformance tests.

use std::ffi::c_void;

use strata_hle::d3d12_abi::*;
use strata_hle::d3d12_types::*;
use strata_hle::d3d12x::D3D12ResourceX;

unsafe fn vtable_fn<T: Copy>(obj: *mut c_void, slot: usize) -> T {
    unsafe {
        let vt = *(obj as *const *const VTableSlot);
        std::mem::transmute_copy(&(*vt.add(slot)).0)
    }
}

#[test]
fn d3d12x_resource_com_lifecycle_and_map_roundtrip() {
    unsafe {
        let res = D3D12ResourceX::new_boxed(1024, 0x0000_0001_0000_0000);
        let obj = res as *mut c_void;
        let vt = (*res).header.vtable;

        // AddRef / Release refcount checks
        assert_eq!(((*vt).add_ref)(obj), 2);
        assert_eq!(((*vt).release)(obj), 1);

        // GPU virtual address matches requested address
        assert_eq!(((*vt).get_gpu_virtual_address)(obj), 0x0000_0001_0000_0000);

        // Map -> write -> Unmap -> Map -> verify
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(((*vt).map)(obj, 0, std::ptr::null(), &mut ptr), 0);
        assert!(!ptr.is_null());
        let slice = std::slice::from_raw_parts_mut(ptr as *mut u8, 16);
        for (i, b) in slice.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17).wrapping_add(3);
        }
        ((*vt).unmap)(obj, 0, std::ptr::null());

        let mut ptr2: *mut c_void = std::ptr::null_mut();
        assert_eq!(((*vt).map)(obj, 0, std::ptr::null(), &mut ptr2), 0);
        let readback = std::slice::from_raw_parts(ptr2 as *const u8, 16);
        for (i, &b) in readback.iter().enumerate() {
            assert_eq!(b, (i as u8).wrapping_mul(17).wrapping_add(3));
        }
        ((*vt).unmap)(obj, 0, std::ptr::null());

        assert_eq!(((*vt).release)(obj), 0);
    }
}

#[test]
fn standard_device_queues_heaps_and_fences_conform() {
    let device = StandardDevice::new_boxed() as *mut c_void;
    assert!(!device.is_null());

    unsafe {
        let create_queue: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12CommandQueueDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = vtable_fn(device, 8);
        let create_heap: unsafe extern "system" fn(
            *mut c_void,
            *const DescriptorHeapDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = vtable_fn(device, 14);
        let inc_size: unsafe extern "system" fn(*mut c_void, u32) -> u32 = vtable_fn(device, 15);
        let create_fence: unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = vtable_fn(device, 36);

        // Create DIRECT, COMPUTE, and COPY queues
        for queue_type in [0u32, 2u32, 3u32] {
            let desc = D3D12CommandQueueDesc {
                list_type: queue_type,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            let mut queue: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                create_queue(device, &desc, std::ptr::null(), &mut queue),
                0,
                "CreateCommandQueue failed for type {queue_type}"
            );
            assert!(!queue.is_null());
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = vtable_fn(queue, 2);
            release(queue);
        }

        // Descriptor heaps & increment sizes for CBV_SRV_UAV(0), SAMPLER(1), RTV(2), DSV(3)
        for heap_type in 0u32..4u32 {
            assert!(
                inc_size(device, heap_type) > 0,
                "increment size for heap type {heap_type} must be non-zero"
            );
            let desc = DescriptorHeapDesc {
                heap_type,
                num_descriptors: 16,
                flags: 0,
                node_mask: 0,
            };
            let mut heap: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                create_heap(device, &desc, std::ptr::null(), &mut heap),
                0,
                "CreateDescriptorHeap failed for type {heap_type}"
            );
            assert!(!heap.is_null());
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = vtable_fn(heap, 2);
            release(heap);
        }

        // Fence initial value, Signal, and GetCompletedValue
        let mut fence: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_fence(device, 41, 0, std::ptr::null(), &mut fence), 0);
        assert!(!fence.is_null());
        let get_completed: unsafe extern "system" fn(*mut c_void) -> u64 = vtable_fn(fence, 8);
        let signal: unsafe extern "system" fn(*mut c_void, u64) -> i32 = vtable_fn(fence, 10);
        assert_eq!(get_completed(fence), 41);
        assert_eq!(signal(fence, 42), 0);
        assert_eq!(get_completed(fence), 42);

        let release_fence: unsafe extern "system" fn(*mut c_void) -> u32 = vtable_fn(fence, 2);
        release_fence(fence);

        let release_dev: unsafe extern "system" fn(*mut c_void) -> u32 = vtable_fn(device, 2);
        release_dev(device);
    }
}

#[test]
fn upscaler_nan_validation_conformance() {
    use strata_hle::upscaler::{
        TemporalDispatchInputs, UpscalerProviderKind, upscale_bilinear_rgba8,
        validate_temporal_dispatch,
    };

    let base = TemporalDispatchInputs {
        internal_size: [1280, 720],
        output_size: [1920, 1080],
        jitter: Some([0.25, -0.25]),
        phase_count: 8,
        exposure: 1.0,
        reset: false,
        has_motion_vectors: true,
        has_depth: true,
    };

    // NaN jitter and NaN exposure must be rejected for temporal providers
    assert!(
        validate_temporal_dispatch(
            UpscalerProviderKind::Fsr4,
            &TemporalDispatchInputs {
                jitter: Some([f32::NAN, 0.0]),
                ..base
            }
        )
        .is_err()
    );
    assert!(
        validate_temporal_dispatch(
            UpscalerProviderKind::StreamlineDlss,
            &TemporalDispatchInputs {
                exposure: f32::NAN,
                ..base
            }
        )
        .is_err()
    );
    assert!(
        validate_temporal_dispatch(
            UpscalerProviderKind::XeSS,
            &TemporalDispatchInputs {
                phase_count: 0,
                ..base
            }
        )
        .is_err()
    );

    // NaN-initialized output buffer must be 100% overwritten by synthetic upscale
    let src = vec![0x80u8; 16 * 16 * 4];
    let nan_bytes = f32::NAN.to_le_bytes();
    let mut dst = vec![0u8; 32 * 32 * 4];
    for px in dst.chunks_exact_mut(4) {
        px.copy_from_slice(&nan_bytes);
    }
    upscale_bilinear_rgba8(&src, 16, 16, &mut dst, 32, 32);
    assert!(dst.chunks_exact(4).all(|px| px == [0x80, 0x80, 0x80, 0x80]));
}

#[test]
fn no_draws_cpu_ceiling_toggle_conformance() {
    let expected = std::env::var("STRATA_NO_DRAWS").is_ok_and(|v| v == "1");
    assert_eq!(strata_gpu::graphics::no_draws_enabled(), expected);
}

#[test]
fn console_list_pm4_inline_replay_conformance() {
    use std::sync::atomic::Ordering;
    use strata_hle::console_list::{
        DISPATCH_RECORD, InlineBuffer, InlineOp, InlineRecordSlots, NoMemory,
        PKT3_DISPATCH_DIRECT, PKT3_DRAW_INDEX_AUTO, PKT3_NUM_INSTANCES, pkt3,
    };

    let buf = InlineBuffer::new(256);
    let slots = InlineRecordSlots::default();
    slots.attach(&buf);
    assert_eq!(slots.written(), 0);

    let write_words = |words: &[u32]| {
        let cur = slots.write_ptr.load(Ordering::Acquire);
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), cur, words.len());
            slots
                .write_ptr
                .store(cur.add(words.len()), Ordering::Release);
        }
    };

    // Write a mixed D3D12.X inline record + PM4 command stream
    write_words(&[
        pkt3(PKT3_NUM_INSTANCES, 1),
        4,
        pkt3(PKT3_DRAW_INDEX_AUTO, 2),
        36,
        2,
        pkt3(PKT3_DISPATCH_DIRECT, 4),
        8,
        4,
        2,
        0,
        DISPATCH_RECORD,
        2,
        1,
        1,
    ]);

    let ops = buf.drain(&slots, &NoMemory, None, None, false);
    assert_eq!(
        ops,
        vec![
            InlineOp::Draw {
                vertex_count: 36,
                instance_count: 4,
            },
            InlineOp::Dispatch {
                x: 8,
                y: 4,
                z: 2,
                is_thread_count: false,
            },
            InlineOp::Dispatch {
                x: 2,
                y: 1,
                z: 1,
                is_thread_count: false,
            },
        ]
    );
    assert_eq!(buf.undecoded.load(Ordering::Relaxed), 0);
    assert!(buf.drain(&slots, &NoMemory, None, None, false).is_empty());

    // Resetting the inline buffer clears the write cursor and read offset
    buf.reset(&slots);
    assert_eq!(slots.written(), 0);
    assert_eq!(buf.read.load(Ordering::Acquire), 0);
}

#[test]
fn console_list_rdna2_packets_graphics_roots_and_overflow_conformance() {
    use std::sync::atomic::Ordering;
    use strata_hle::console_list::{
        CONTEXT_BASE, InlineBuffer, InlineOp, InlineRecordSlots, NoMemory, PARAM_BASE,
        PKT3_CLEAR_STATE, PKT3_DISPATCH_MESH_DIRECT, PKT3_DISPATCH_MESH_INDIRECT_MULTI,
        PKT3_DRAW_INDEX_AUTO, PKT3_DRAW_INDEX_INDIRECT_MULTI, PKT3_DRAW_INDIRECT_MULTI,
        PKT3_INDEX_BASE, PKT3_INDEX_BUFFER_SIZE, PKT3_INDEX_TYPE, PKT3_NUM_INSTANCES,
        PKT3_SET_BASE, PKT3_SET_CONTEXT_REG_INDEX, PKT3_SET_SH_REG_INDEX, RecordParam, ShaderStage,
        pkt3,
    };

    let buf = InlineBuffer::new(256);
    let slots = InlineRecordSlots::default();
    slots.attach(&buf);

    let write_words = |slots: &InlineRecordSlots, words: &[u32]| {
        let cur = slots.write_ptr.load(Ordering::Acquire);
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), cur, words.len());
            slots
                .write_ptr
                .store(cur.add(words.len()), Ordering::Release);
        }
    };

    // 1. Graphics inline root-argument records (constants, descriptor, table)
    let gfx_params = [
        RecordParam::Constants,
        RecordParam::Descriptor,
        RecordParam::Table,
    ];
    let hdr_const = PARAM_BASE | (0 << 10) | (2 * 4) | ((2 - 1) << 16);
    let hdr_desc = PARAM_BASE | (1 << 10);
    let hdr_table = PARAM_BASE | (2 << 10);
    write_words(
        &slots,
        &[
            hdr_const, 0x1111, 0x2222, hdr_desc, 0x8000, 0x1, hdr_table, 0xA0,
        ],
    );
    let ops = buf.drain(&slots, &NoMemory, None, Some(gfx_params.to_vec()), true);
    assert_eq!(
        ops,
        vec![
            InlineOp::RootArg {
                graphics: true,
                index: 0,
                kind: RecordParam::Constants,
                offset_dw: 2,
                values: vec![0x1111, 0x2222],
            },
            InlineOp::RootArg {
                graphics: true,
                index: 1,
                kind: RecordParam::Descriptor,
                offset_dw: 0,
                values: vec![0x8000, 0x1],
            },
            InlineOp::RootArg {
                graphics: true,
                index: 2,
                kind: RecordParam::Table,
                offset_dw: 0,
                values: vec![0xA0],
            },
        ]
    );
    assert_eq!(buf.undecoded.load(Ordering::Relaxed), 0);

    // 2. RDNA2 multi-indirect draw/mesh + indexed SH/context reg packets + CLEAR_STATE
    write_words(
        &slots,
        &[
            pkt3(PKT3_SET_BASE, 3),
            1,
            0x10_0000,
            0,
            pkt3(PKT3_INDEX_TYPE, 1),
            1,
            pkt3(PKT3_INDEX_BASE, 2),
            0x20_0000,
            0,
            pkt3(PKT3_INDEX_BUFFER_SIZE, 1),
            512,
            pkt3(PKT3_DRAW_INDIRECT_MULTI, 8),
            0x40,
            0,
            0,
            1 << 30,
            16,
            0x30_0000,
            0,
            20,
            pkt3(PKT3_DRAW_INDEX_INDIRECT_MULTI, 8),
            0x80,
            0,
            0,
            0,
            8,
            0,
            0,
            24,
            pkt3(PKT3_DISPATCH_MESH_DIRECT, 4),
            4,
            2,
            1,
            0,
            pkt3(PKT3_DISPATCH_MESH_INDIRECT_MULTI, 8),
            0xC0,
            0,
            0,
            1 << 30,
            32,
            0x40_0000,
            0,
            12,
            pkt3(PKT3_SET_SH_REG_INDEX, 2),
            (3 << 28) | (0x0C + 1),
            0xDEAD_BEEF,
            pkt3(PKT3_SET_CONTEXT_REG_INDEX, 2),
            (3 << 28) | 0x10,
            0xCAFE_BABE,
            pkt3(PKT3_NUM_INSTANCES, 1),
            5,
            pkt3(PKT3_CLEAR_STATE, 1),
            0,
            pkt3(PKT3_DRAW_INDEX_AUTO, 2),
            6,
            2,
        ],
    );
    let ops = buf.drain(&slots, &NoMemory, None, Some(gfx_params.to_vec()), true);
    assert_eq!(buf.undecoded.load(Ordering::Relaxed), 0);
    assert_eq!(
        ops,
        vec![
            InlineOp::DrawIndirectMulti {
                args_va: 0x10_0040,
                count_va: 0x30_0000,
                max_count: 16,
                stride: 20,
                indexed: false,
                index_va: 0x20_0000,
                max_indices: 512,
                index_type: 1,
            },
            InlineOp::DrawIndirectMulti {
                args_va: 0x10_0080,
                count_va: 0,
                max_count: 8,
                stride: 24,
                indexed: true,
                index_va: 0x20_0000,
                max_indices: 512,
                index_type: 1,
            },
            InlineOp::DispatchMesh { x: 4, y: 2, z: 1 },
            InlineOp::DispatchMeshIndirectMulti {
                args_va: 0x10_00C0,
                count_va: 0x40_0000,
                max_count: 32,
                stride: 12,
            },
            InlineOp::UserData {
                stage: ShaderStage::Pixel,
                offset_dw: 1,
                values: vec![0xDEAD_BEEF],
            },
            InlineOp::Predication {
                va: 0,
                skip_if_zero: true,
            },
            InlineOp::Draw {
                vertex_count: 6,
                instance_count: 1,
            },
        ]
    );
    {
        let st = buf.state.lock().unwrap();
        assert_eq!(st.instances, 1);
        assert_eq!(st.index_base, 0);
        assert_eq!(st.indirect_base, 0);
        assert!(!st.regs.contains_key(&(CONTEXT_BASE + 0x10)));
    }

    // 3. InlineBuffer overflow tracking and reset
    let small = InlineBuffer::new(4);
    let small_slots = InlineRecordSlots::default();
    small.reset(&small_slots);
    assert!(!small_slots.overflowed());
    assert!(!small.overflowed());

    let start = small_slots.buf_start.load(Ordering::Acquire);
    small_slots
        .write_ptr
        .store(start.wrapping_add(7), Ordering::Release);
    assert!(small_slots.overflowed());
    assert_eq!(small_slots.overflow_bytes(), 12);
    assert_eq!(small_slots.written(), 4);

    let _ = small.drain(&small_slots, &NoMemory, None, None, false);
    assert!(small.overflowed());
    assert_eq!(small.overflow_bytes(), 12);

    small.reset(&small_slots);
    assert!(!small_slots.overflowed());
    assert!(!small.overflowed());
    assert_eq!(small.overflow_bytes(), 0);
}

#[test]
fn xg_xs_swizzle_layout_parity_conformance() {
    use std::collections::HashSet;
    use strata_hle::xg::{SwizzleMode, TextureLayout};

    // Linear layout: 256-byte row pitch alignment, 4 KiB total alignment
    let linear = TextureLayout::compute_2d(100, 64, 4, SwizzleMode::Linear);
    assert_eq!(linear.row_pitch_bytes, 512);
    assert_eq!(linear.total_size_bytes, 512 * 64);
    assert_eq!(linear.alignment_bytes, 4096);

    // 64KB_S and 64KB_D layouts: 64 KiB alignment and minimum 64 KiB allocation
    let small_s = TextureLayout::compute_2d(16, 16, 4, SwizzleMode::Swizzle64KS);
    assert_eq!(small_s.alignment_bytes, 65_536);
    assert_eq!(small_s.total_size_bytes, 65_536);
    assert_eq!(small_s.row_pitch_bytes, 64);

    let big_d = TextureLayout::compute_2d(256, 256, 4, SwizzleMode::Swizzle64KD);
    assert_eq!(big_d.alignment_bytes, 65_536);
    assert_eq!(big_d.total_size_bytes, 256 * 1024);
    assert_eq!(big_d.row_pitch_bytes, 1024);

    // 8x8 Morton micro-tile addressing must be bijective over a 16x16 RGBA8 texture
    let mut offsets = HashSet::new();
    for y in 0..16 {
        for x in 0..16 {
            let off = TextureLayout::swizzle_64ks_offset(x, y, 16, 4);
            assert_eq!(off % 4, 0);
            assert!(off < 16 * 16 * 4);
            assert!(offsets.insert(off), "duplicate offset {off} at ({x}, {y})");
        }
    }
    assert_eq!(offsets.len(), 256);
    assert_eq!(TextureLayout::swizzle_64ks_offset(0, 0, 16, 4), 0);
    assert_eq!(TextureLayout::swizzle_64ks_offset(1, 0, 16, 4), 4);
    assert_eq!(TextureLayout::swizzle_64ks_offset(0, 1, 16, 4), 8);
    assert_eq!(TextureLayout::swizzle_64ks_offset(1, 1, 16, 4), 12);
    assert_eq!(TextureLayout::swizzle_64ks_offset(8, 0, 16, 4), 256);
}

#[test]
fn linux_loader_tls_directory_parity_conformance() {
    use strata_hle::linux_loader::{
        LinuxTlsTemplate, materialize_tls_block, parse_tls_directory_in_buffer,
    };

    // Build a minimal synthetic PE32+ header with DIR_TLS (index 9) at RVA 0x200
    let mut raw = vec![0u8; 0x300];
    let pe_off: usize = 0x40;
    raw[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
    raw[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
    let opt_size: u16 = 240;
    raw[pe_off + 20..pe_off + 22].copy_from_slice(&opt_size.to_le_bytes());
    let opt_off = pe_off + 24;
    // PE32+ magic (0x20B)
    raw[opt_off..opt_off + 2].copy_from_slice(&0x020bu16.to_le_bytes());
    // NumberOfRvaAndSizes = 16
    raw[opt_off + 108..opt_off + 112].copy_from_slice(&16u32.to_le_bytes());
    // DataDirectory[9] = TLS directory (rva = 0x200, size = 40)
    let tls_dir_entry = opt_off + 112 + 9 * 8;
    raw[tls_dir_entry..tls_dir_entry + 4].copy_from_slice(&0x200u32.to_le_bytes());
    raw[tls_dir_entry + 4..tls_dir_entry + 8].copy_from_slice(&40u32.to_le_bytes());

    // Build a relocated image buffer with IMAGE_TLS_DIRECTORY64 at 0x200 and raw TLS data at 0x280
    let actual_base: u64 = 0x0000_0001_4000_0000;
    let mut image_buf = vec![0u8; 0x400];
    let tls_data_rva: usize = 0x280;
    let tls_init_bytes: [u8; 16] = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
        0x01,
    ];
    image_buf[tls_data_rva..tls_data_rva + 16].copy_from_slice(&tls_init_bytes);

    let start_va = actual_base + tls_data_rva as u64;
    let end_va = start_va + 16;
    let index_va = actual_base + 0x240;
    let callbacks_va = actual_base + 0x250;
    let zero_fill: u32 = 8;

    let off = 0x200usize;
    image_buf[off..off + 8].copy_from_slice(&start_va.to_le_bytes());
    image_buf[off + 8..off + 16].copy_from_slice(&end_va.to_le_bytes());
    image_buf[off + 16..off + 24].copy_from_slice(&index_va.to_le_bytes());
    image_buf[off + 24..off + 32].copy_from_slice(&callbacks_va.to_le_bytes());
    image_buf[off + 32..off + 36].copy_from_slice(&zero_fill.to_le_bytes());

    let parsed = parse_tls_directory_in_buffer(&raw, &image_buf, actual_base)
        .expect("TLS directory should parse");
    assert_eq!(
        parsed,
        LinuxTlsTemplate {
            raw_data_rva: tls_data_rva,
            raw_data_len: 16,
            zero_fill_size: 8,
            address_of_index_va: index_va,
            callbacks_va,
        }
    );

    let block = materialize_tls_block(&parsed, &image_buf).expect("TLS block should materialize");
    assert_eq!(block.len(), 24);
    assert_eq!(&block[..16], &tls_init_bytes);
    assert_eq!(&block[16..], &[0u8; 8]);
}
