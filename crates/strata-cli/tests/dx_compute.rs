#![allow(clippy::undocumented_unsafe_blocks)]

use strata_gpu::runner::ComputeRunner;
use strata_shader::dxil::{RawBuffer, RootBuffer, compile_dx_compute};

const ROOTS: [RootBuffer; 2] = [
    RootBuffer {
        resource: RawBuffer::Srv {
            register: 0,
            space: 0,
        },
        sgpr: 0,
    },
    RootBuffer {
        resource: RawBuffer::Uav {
            register: 0,
            space: 0,
        },
        sgpr: 2,
    },
];

// Tokenized SM 5.0 for a synthetic raw-buffer kernel. It masks and increments,
// compare-exchanges 9 to 13, then checks the old and final values in
// the result of the same source transform as the DXIL fixture.
fn tokenized_shader() -> Vec<u8> {
    let program: &[u32] = &[
        0x50050, 120, 0x0100086a, 0x030000a1, 0x107000, 0, 0x0300009d, 0x11e000, 0, 0x0200005f,
        0x20012, 0x02000068, 3, 0x0400009b, 8, 1, 1, 0x06000029, 0x100012, 0, 0x2000a, 0x4001, 2,
        0x070000a9, 0x11e000, 0, 0x10000a, 0, 0x4001, 6, 0x070000ad, 0x11e000, 0, 0x10000a, 0,
        0x4001, 2, 0x090000b4, 0x100012, 1, 0x11e000, 0, 0x10000a, 0, 0x4001, 1, 0x0b0000b9,
        0x100012, 2, 0x11e000, 0, 0x10000a, 0, 0x4001, 9, 0x4001, 13, 0x890000a5, 0x800002c2,
        0x199983, 0x100022, 0, 0x10000a, 0, 0x107006, 0, 0x09000023, 0x100022, 0, 0x10001a, 0,
        0x4001, 3, 0x10000a, 1, 0x0700001e, 0x100022, 0, 0x10001a, 0, 0x10000a, 2, 0x0700001e,
        0x100022, 0, 0x10001a, 0, 0x4001, 0xfffffff4, 0x890000a5, 0x800002c2, 0x199983, 0x100042,
        0, 0x10000a, 0, 0x11e006, 0, 0x0700001e, 0x100022, 0, 0x10001a, 0, 0x10002a, 0, 0x0700001e,
        0x100022, 0, 0x10001a, 0, 0x4001, 0xfffffff3, 0x070000a6, 0x11e012, 0, 0x10000a, 0,
        0x10001a, 0, 0x0100003e,
    ];
    dxbc_container(program)
}

fn dxbc_container(program: &[u32]) -> Vec<u8> {
    let payload = program
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let mut result = b"DXBC".to_vec();
    result.extend_from_slice(&[0; 16]);
    for word in [1, payload.len() as u32 + 44, 1, 36] {
        result.extend(word.to_le_bytes());
    }
    result.extend(b"SHEX");
    result.extend((payload.len() as u32).to_le_bytes());
    result.extend(payload);
    result
}

fn run(container: &[u8], label: &str, expected: impl Fn(usize, u32) -> u32) {
    assert!(compile_dx_compute(container, &ROOTS[..1]).is_err());
    let spirv = compile_dx_compute(container, &ROOTS).unwrap();
    if std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_some() {
        let file = std::env::temp_dir().join(format!("strata-{label}-{}.spv", std::process::id()));
        std::fs::write(
            &file,
            spirv
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let val = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&file)
            .output()
            .unwrap();
        std::fs::remove_file(file).unwrap();
        assert!(
            val.status.success(),
            "{}",
            String::from_utf8_lossy(&val.stderr)
        );
    }

    let runner = match ComputeRunner::new() {
        Ok(runner) => runner,
        Err(error) => {
            eprintln!("no Vulkan device: {error}");
            return;
        }
    };
    let mut input = runner.alloc_bda_buffer(64).unwrap();
    let mut output = runner.alloc_bda_buffer(64).unwrap();
    let values = std::array::from_fn::<_, 16, _>(|i| i as u32 + 500);
    unsafe { input.as_mut_slice(16).copy_from_slice(&values) };
    unsafe { output.as_mut_slice::<u32>(16).fill(7) };
    let push = [input.bda, output.bda]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    runner.dispatch_spirv(&spirv, &push, [2, 1, 1]).unwrap();
    assert_eq!(
        unsafe { output.as_slice::<u32>(16) },
        std::array::from_fn::<_, 16, _>(|i| expected(i, values[i]))
    );
    runner.free_bda_buffer(input);
    runner.free_bda_buffer(output);
}

#[test]
fn dxbc_raw_compute_executes() {
    run(&tokenized_shader(), "dxbc", |_, value| value * 3 + 5);
}

#[test]
fn dxbc_group_inputs_execute() {
    // Write group.x + local.x + flat local index to each dispatch lane.
    let shader = dxbc_container(&[
        0x50050, 45, 0x0100086a, 0x0300009d, 0x11e000, 0, 0x0200005f, 0x24000, 0x0200005f, 0x21012,
        0x0200005f, 0x22012, 0x0200005f, 0x20012, 0x02000068, 1, 0x0400009b, 8, 1, 1, 0x0500001e,
        0x100012, 0, 0x2100a, 0x2200a, 0x0600001e, 0x100012, 0, 0x10000a, 0, 0x2400a, 0x06000029,
        0x100022, 0, 0x2000a, 0x4001, 2, 0x070000a6, 0x11e012, 0, 0x10001a, 0, 0x10000a, 0,
        0x0100003e,
    ]);
    run(&shader, "dxbc-groups", |i, _| (i / 8 + 2 * (i % 8)) as u32);
}

#[cfg(windows)]
#[test]
fn compute_pso_uses_root_descriptor_order() {
    run_compute_pso(&tokenized_shader());
}

#[cfg(windows)]
fn run_compute_pso(shader: &[u8]) {
    use std::ffi::c_void;
    use std::ptr::null;
    use strata_hle::d3d12_abi::*;
    use strata_hle::d3d12_types::*;

    unsafe fn slot<T: Copy>(object: *mut c_void, slot: usize) -> T {
        let table = unsafe { *object.cast::<*const VTableSlot>() };
        unsafe { std::mem::transmute_copy(&(*table.add(slot)).0) }
    }

    let dev = StandardDevice::new_boxed();
    let device = dev.cast::<c_void>();
    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
        unsafe { slot(device, SLOT_RELEASE) };
    let Some(backend) = (unsafe { &(*dev).inner.backend }) else {
        unsafe { release(device) };
        eprintln!("no Vulkan device");
        return;
    };
    // UAV is first in the root signature. The SRV therefore lives in SGPR 2:3.
    let params = [[4u64, 0, 0, 0], [3, 0, 0, 0]];
    let desc = [2u64, params.as_ptr() as u64, 0, 0, 0];
    let blob = unsafe { serialize_root_signature(desc.as_ptr().cast(), 1) };
    let create_root: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const u8,
        usize,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = unsafe { slot(device, DEVICE_SLOT_CREATE_ROOT_SIGNATURE) };
    let mut root = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_root(device, 0, blob.as_ptr(), blob.len(), null(), &mut root) },
        S_OK
    );
    let mut desc: ComputePipelineStateDesc = unsafe { std::mem::zeroed() };
    desc.cs = ShaderBytecode {
        ptr: shader.as_ptr(),
        len: shader.len(),
    };
    let create_pso: unsafe extern "system" fn(
        *mut c_void,
        *const ComputePipelineStateDesc,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = unsafe { slot(device, DEVICE_SLOT_CREATE_COMPUTE_PSO) };
    let mut pso = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_pso(device, &desc, null(), &mut pso) },
        E_NOTIMPL
    );
    assert!(pso.is_null());
    desc.root_signature = root;
    assert_eq!(unsafe { create_pso(device, &desc, null(), &mut pso) }, S_OK);
    let key = unsafe { (*pso.cast::<Com<PipelineStateInner>>()).inner.key };
    let runner = &backend.runner;
    let mut input = runner.alloc_bda_buffer(32).unwrap();
    let mut output = runner.alloc_bda_buffer(32).unwrap();
    unsafe { input.as_mut_slice::<u32>(8).fill(7) };
    unsafe { output.as_mut_slice::<u32>(8).fill(7) };
    let push = [output.bda, input.bda]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    let table = backend.pipelines.lock().unwrap();
    runner
        .dispatch_spirv(&table[&key].spirv, &push, [1, 1, 1])
        .unwrap();
    assert_eq!(unsafe { output.as_slice::<u32>(8) }, &[26; 8]);
    drop(table);
    runner.free_bda_buffer(input);
    runner.free_bda_buffer(output);
    unsafe {
        release(pso);
        release(root);
        release(device);
    }
}

#[test]
fn dxil_raw_compute_executes() {
    use std::process::Command;
    let dxc = std::env::var_os("STRATA_DXC").unwrap_or_else(|| "dxc".into());
    let dir = std::env::temp_dir().join(format!("strata-dxil-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let source = dir.join("transform.hlsl");
    let output = dir.join("transform.dxil");
    std::fs::write(
        &source,
        r"
        ByteAddressBuffer sourceData : register(t0);
        RWByteAddressBuffer targetData : register(u0);
        [numthreads(8, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID,
                  uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex) {
            uint offset = id.x * 4;
            uint beforeAdd, beforeSwap, beforeFailedSwap;
            targetData.InterlockedAdd(offset, 2, beforeAdd);
            targetData.InterlockedCompareExchange(offset, 9, 13, beforeSwap);
            targetData.InterlockedCompareExchange(offset, 9, 41, beforeFailedSwap);
            uint after = targetData.Load(offset);
            uint beforeAnd, beforeOr, beforeXor, beforeUMin, beforeUMax, beforeExchange;
            int beforeSMin, beforeSMax;
            targetData.InterlockedAnd(offset, 6, beforeAnd);
            targetData.InterlockedOr(offset, 2, beforeOr);
            targetData.InterlockedXor(offset, 3, beforeXor);
            targetData.InterlockedMin(offset, -2, beforeSMin);
            targetData.InterlockedMax(offset, -1, beforeSMax);
            targetData.InterlockedMin(offset, 17u, beforeUMin);
            targetData.InterlockedMax(offset, 19u, beforeUMax);
            targetData.InterlockedExchange(offset, 23u, beforeExchange);
            uint finalValue = targetData.Load(offset);
            targetData.Store(offset, sourceData.Load(offset) * 3 + 5
                + (beforeAdd - 7) + (beforeSwap - 9) * 3
                + (beforeFailedSwap - 13) * 5 + (after - 13) * 7
                + (beforeAnd - 13) * 11 + (beforeOr - 4) * 13
                + (beforeXor - 6) * 17 + (beforeSMin - 5) * 19
                + (beforeSMax + 2) * 23 + (beforeUMin + 1) * 29
                + (beforeUMax - 17) * 31 + (beforeExchange - 19) * 37
                + (finalValue - 23) * 41
                + (id.x - (group.x * 8 + local.x)) * 43
                + (index - local.x) * 47);
        }",
    )
    .unwrap();
    let result = Command::new(dxc)
        .args(["-T", "cs_6_0", "-E", "main", "-Fo"])
        .arg(&output)
        .arg(&source)
        .output();
    let bytes = std::fs::read(&output);
    let _ = std::fs::remove_file(output);
    std::fs::remove_file(source).unwrap();
    std::fs::remove_dir(dir).unwrap();
    match result {
        Err(err)
            if err.kind() == std::io::ErrorKind::NotFound
                && std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_none() =>
        {
            eprintln!("DXC unavailable: {err}");
        }
        result => {
            let result = result.unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let bytes = bytes.unwrap();
            run(&bytes, "dxil", |_, value| value * 3 + 5);
            #[cfg(windows)]
            run_compute_pso(&bytes);
        }
    }
}
