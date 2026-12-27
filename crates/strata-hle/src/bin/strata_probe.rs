//! A stand-in title (our own code) that `tests/probe.rs` loads through
//! Strata's title loader. It is never run directly: its console imports only
//! resolve under Strata.
//!
//! Each check prints `ok`/`FAIL`; the failures are also written to
//! `T:\probe-failures.txt`, and the exit code (through the CRT's `exit`, which
//! Strata turns into the end of the title) is the number of failures.

#[cfg(windows)]
use std::cell::Cell;
#[cfg(windows)]
use std::ffi::c_void;

#[cfg(windows)]
#[link(name = "xmem", kind = "raw-dylib")]
unsafe extern "system" {
    fn XMemIsToolsMemAvailable() -> i32;
}

#[cfg(windows)]
#[link(name = "kernelx", kind = "raw-dylib")]
unsafe extern "system" {
    /// Not in Strata's HLE: reaches the host's kernel export.
    fn GetTickCount64() -> u64;
    /// Exists nowhere: bound to a named stub.
    fn StrataProbeMissing(a: u64) -> u64;
}

#[cfg(windows)]
#[link(name = "strata_probe_helper", kind = "raw-dylib")]
unsafe extern "system" {
    fn helper_attach_count() -> u32;
    fn helper_thread_attaches() -> u32;
}

#[cfg(windows)]
#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn GetModuleHandleExW(flags: u32, name: *const u16, out: *mut *mut c_void) -> i32;
    fn GetModuleFileNameW(module: *mut c_void, buf: *mut u16, size: u32) -> u32;
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

#[cfg(windows)]
unsafe extern "C" {
    static __ImageBase: u8;
}

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

#[cfg(windows)]
unsafe fn slot<T: Copy>(object: *mut c_void, index: usize) -> T {
    use strata_hle::d3d12_abi::VTableSlot;
    let vtable = *object.cast::<*const VTableSlot>();
    std::mem::transmute_copy(&(*vtable.add(index)).0)
}

#[cfg(windows)]
struct ProbeObject(*mut c_void);

#[cfg(windows)]
impl ProbeObject {
    fn create(
        call: impl FnOnce(*mut *mut c_void) -> i32,
        stage: &'static str,
    ) -> Result<Self, &'static str> {
        let mut result = Self(std::ptr::null_mut());
        if call(&mut result.0) != strata_hle::d3d12_abi::S_OK || result.0.is_null() {
            return Err(stage);
        }
        Ok(result)
    }
}

#[cfg(windows)]
impl Drop for ProbeObject {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    slot(self.0, strata_hle::d3d12_abi::SLOT_RELEASE);
                release(self.0);
            }
        }
    }
}

/// Exercise the guest PSO and queue ABI with a synthetic RDNA2 program.
/// Each translated invocation writes its lane number to a root UAV.
#[cfg(windows)]
unsafe fn compute_workload(device: *mut c_void, queue: *mut c_void) -> Result<(), &'static str> {
    use std::ptr::{null, null_mut};
    use strata_hle::d3d12_abi::*;
    use strata_hle::d3d12_types::*;
    use strata_shader::rdna2::encode;

    let create_resource: unsafe extern "system" fn(
        *mut c_void,
        *const HeapProperties,
        u32,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = slot(device, DEVICE_SLOT_CREATE_COMMITTED_RESOURCE);
    let buffer = ResourceDesc {
        dimension: DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_count: 1,
        flags: 4,
        ..Default::default()
    };
    let out = ProbeObject::create(
        |p| {
            create_resource(
                device,
                &HeapProperties::default(),
                0,
                &buffer,
                0,
                null(),
                null(),
                p,
            )
        },
        "create UAV buffer",
    )?;
    let map: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32 =
        slot(out.0, RESOURCE_SLOT_MAP);
    let mut mapped = null_mut();
    if map(out.0, 0, null(), &mut mapped) != S_OK || mapped.is_null() {
        return Err("map UAV buffer");
    }
    mapped.cast::<u8>().write_bytes(0xff, 256);
    let gpu_address: unsafe extern "system" fn(*mut c_void) -> u64 =
        slot(out.0, RESOURCE_SLOT_GET_GPU_VA);
    let address = gpu_address(out.0);
    if address == 0 {
        return Err("get UAV GPU address");
    }

    // Serialized root signature 1.0: one UAV at u0, visible to all stages.
    let root_blob = [1u32, 1, 24, 0, 0, 0, 4, 0, 36, 0, 0];
    let create_root: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const u8,
        usize,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = slot(device, DEVICE_SLOT_CREATE_ROOT_SIGNATURE);
    let root = ProbeObject::create(
        |p| {
            create_root(
                device,
                0,
                root_blob.as_ptr().cast(),
                size_of_val(&root_blob),
                null(),
                p,
            )
        },
        "create root signature",
    )?;
    let mut isa = vec![encode::v_lshlrev_b32_imm(1, 2, 0)];
    isa.extend(encode::global_store_dword(1, 0, 0, 0));
    isa.push(encode::s_endpgm());
    let pso_desc = ComputePipelineStateDesc {
        root_signature: root.0,
        cs: ShaderBytecode {
            ptr: isa.as_ptr().cast(),
            len: size_of_val(isa.as_slice()),
        },
        node_mask: 0,
        cached_pso: CachedPipelineState {
            blob: null(),
            size: 0,
        },
        flags: 0,
    };
    let create_pso: unsafe extern "system" fn(
        *mut c_void,
        *const ComputePipelineStateDesc,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = slot(device, DEVICE_SLOT_CREATE_COMPUTE_PSO);
    let pso = ProbeObject::create(
        |p| create_pso(device, &pso_desc, null(), p),
        "create compute PSO",
    )?;
    let create_list: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = slot(device, DEVICE_SLOT_CREATE_COMMAND_LIST);
    let list = ProbeObject::create(
        |p| create_list(device, 0, 0, null_mut(), pso.0, null(), p),
        "create command list",
    )?;
    // The console table places the query and predication quartet before
    // the root methods. The shared early list and queue slots match PC.
    const CONSOLE_SET_COMPUTE_ROOT_SIGNATURE: usize = 33;
    const CONSOLE_SET_COMPUTE_ROOT_UAV: usize = 45;
    let set_root: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        slot(list.0, CONSOLE_SET_COMPUTE_ROOT_SIGNATURE);
    let set_uav: unsafe extern "system" fn(*mut c_void, u32, u64) =
        slot(list.0, CONSOLE_SET_COMPUTE_ROOT_UAV);
    let dispatch: unsafe extern "system" fn(*mut c_void, u32, u32, u32) =
        slot(list.0, CMDLIST_SLOT_DISPATCH);
    let close: unsafe extern "system" fn(*mut c_void) -> i32 = slot(list.0, CMDLIST_SLOT_CLOSE);
    set_root(list.0, root.0);
    set_uav(list.0, 0, address);
    dispatch(list.0, 1, 1, 1);
    if close(list.0) != S_OK {
        return Err("close command list");
    }
    let execute: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) =
        slot(queue, QUEUE_SLOT_EXECUTE_COMMAND_LISTS);
    execute(queue, 1, &list.0);
    let output = std::slice::from_raw_parts(mapped.cast::<u32>(), 64);
    if !output.iter().copied().eq(0..64) {
        return Err("translated dispatch readback");
    }
    Ok(())
}

/// Create two title resources using the console ABI, then exercise both
/// PresentX entry points. The host test checks which frames reached Vulkan.
#[cfg(windows)]
unsafe fn graphics_workload(d3d: *mut c_void, create: *mut c_void) -> bool {
    use std::ptr::{null, null_mut};
    use strata_hle::d3d12_abi::*;
    use strata_hle::d3d12_types::*;

    #[repr(C)]
    struct Plane {
        token: u64,
        resource_count: u32,
        reserved: u32,
        resources: *const *mut c_void,
        options: [u64; 6],
    }
    const _: () = assert!(size_of::<Plane>() == 72);
    type Present =
        unsafe extern "system" fn(u32, *const Plane, *const c_void, *const c_void) -> i32;
    type QueuePresent =
        unsafe extern "system" fn(*mut c_void, u32, *const Plane, *const c_void) -> i32;
    let show = unsafe { GetProcAddress(d3d, c"PresentX".as_ptr().cast()) };
    if create.is_null() || show.is_null() {
        return false;
    }
    let present: Present = unsafe { std::mem::transmute(show) };
    // D3D12XboxCreateDevice(adapter, params, riid, device)
    let create_device: unsafe extern "system" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = unsafe { std::mem::transmute(create) };
    let params = [0u64; 16];
    // IID_ID3D12Device, in the in-memory GUID byte order expected by COM.
    let riid: [u8; 16] = [
        0xf1, 0x19, 0x98, 0x18, 0xb6, 0x1d, 0x57, 0x4b, 0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85,
        0xf7,
    ];
    let mut device = null_mut();
    if create_device(
        null(),
        params.as_ptr().cast(),
        riid.as_ptr().cast(),
        &mut device,
    ) != S_OK
        || device.is_null()
    {
        return false;
    }

    let create_texture: unsafe extern "system" fn(
        *mut c_void,
        *const HeapProperties,
        u32,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = slot(device, DEVICE_SLOT_CREATE_COMMITTED_RESOURCE);
    let mut textures = [null_mut(); 2];
    for (index, resource) in textures.iter_mut().enumerate() {
        let width = if index == 0 { 2 } else { 8 };
        let desc = ResourceDesc {
            dimension: DIMENSION_TEXTURE2D,
            width,
            height: 4,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            ..Default::default()
        };
        if create_texture(
            device,
            &HeapProperties::default(),
            0,
            &desc,
            0,
            null(),
            null(),
            resource,
        ) != S_OK
            || resource.is_null()
        {
            return false;
        }
        let map: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = slot(*resource, RESOURCE_SLOT_MAP);
        let mut mapped = null_mut();
        if map(*resource, 0, null(), &mut mapped) != S_OK || mapped.is_null() {
            return false;
        }
        for y in 0..4 {
            for x in 0..width as usize {
                let pixel = if index == 0 {
                    [64, 0, 0, 255]
                } else if x == 3 {
                    [0, 128, 0, 128]
                } else {
                    [0; 4]
                };
                mapped
                    .cast::<u8>()
                    .add(y * 256 + x * 4)
                    .copy_from_nonoverlapping(pixel.as_ptr(), 4);
            }
        }
    }
    let create_queue: unsafe extern "system" fn(
        *mut c_void,
        *const D3D12CommandQueueDesc,
        *const c_void,
        *mut *mut c_void,
    ) -> i32 = slot(device, DEVICE_SLOT_CREATE_COMMAND_QUEUE);
    let mut queue = null_mut();
    if create_queue(
        device,
        &D3D12CommandQueueDesc::default(),
        null(),
        &mut queue,
    ) != S_OK
        || queue.is_null()
    {
        return false;
    }
    let queue_present: QueuePresent = slot(queue, QUEUE_SLOT_PRESENT_X);
    let dispatch_ok = match compute_workload(device, queue) {
        Ok(()) => {
            println!("[probe] ok   translated RDNA2 dispatch and UAV readback");
            true
        }
        Err(stage) => {
            eprintln!("[probe] FAIL compute workload: {stage}");
            false
        }
    };
    let planes = textures.each_ref().map(|resource| Plane {
        token: 0,
        resource_count: 1,
        reserved: 0,
        resources: resource,
        options: [0; 6],
    });
    let passes = (0..4).all(|_| present(2, planes.as_ptr(), null(), null()) == S_OK)
        && (0..4).all(|_| queue_present(queue, 2, planes.as_ptr(), null()) == S_OK);
    for object in [textures[0], textures[1], queue, device] {
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = slot(object, SLOT_RELEASE);
        release(object);
    }
    passes && dispatch_ok
}

#[cfg(windows)]
thread_local! {
    static SLOT: Cell<u32> = const { Cell::new(7) };
}

#[cfg(not(windows))]
fn main() {
    eprintln!("strata_probe is a Windows-only PE test binary");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut failures: Vec<&str> = Vec::new();
    let mut check = |ok: bool, what: &'static str| {
        println!("[probe] {} {what}", if ok { "ok  " } else { "FAIL" });
        if !ok {
            failures.push(what);
        }
    };

    check(
        unsafe { XMemIsToolsMemAvailable() } == 0,
        "HLE import (xmem.dll)",
    );
    check(
        unsafe { GetTickCount64() } > 0,
        "kernelx falls back to the host",
    );
    check(
        unsafe { helper_attach_count() } == 1,
        "title DLL attached once, before main",
    );

    SLOT.with(|s| s.set(8));
    let other = std::thread::spawn(|| SLOT.with(Cell::get))
        .join()
        .unwrap_or(0);
    check(
        other == 7 && SLOT.with(Cell::get) == 8,
        "static TLS per thread",
    );
    check(
        unsafe { helper_thread_attaches() } >= 1,
        "DLL_THREAD_ATTACH reaches title DLLs",
    );

    let caught = std::panic::catch_unwind(|| panic!("probe")).is_err();
    check(caught, "unwinding through title frames");

    let base = &raw const __ImageBase as *mut c_void;
    check(
        unsafe { GetModuleHandleW(std::ptr::null()) } == base,
        "GetModuleHandle(NULL) is the title",
    );
    let mut buf = [0u16; 260];
    let n = unsafe { GetModuleFileNameW(std::ptr::null_mut(), buf.as_mut_ptr(), 260) } as usize;
    let me = String::from_utf16_lossy(&buf[..n]).to_ascii_lowercase();
    check(
        me.ends_with("strata_probe.exe"),
        "GetModuleFileName(NULL) is the title",
    );

    let d3d = unsafe { LoadLibraryW(wide("d3d12_xs.dll").as_ptr()) };
    let create = unsafe { GetProcAddress(d3d, c"D3D12XboxCreateDevice".as_ptr().cast()) };
    check(
        !d3d.is_null() && !create.is_null(),
        "LoadLibrary/GetProcAddress of a console DLL",
    );
    if std::fs::read(r"T:\probe-graphics").is_ok() {
        check(
            unsafe { graphics_workload(d3d, create) },
            "scaled scene and overlay through both PresentX entry points",
        );
    }

    let helper = unsafe { LoadLibraryW(wide("strata_probe_helper.dll").as_ptr()) };
    let mut owner = std::ptr::null_mut();
    let from_addr = unsafe {
        GetModuleHandleExW(
            4 | 2,
            helper_attach_count as *const () as *const u16,
            &mut owner,
        )
    };
    check(
        !helper.is_null() && from_addr != 0 && owner == helper,
        "LoadLibrary of a title DLL",
    );

    let wrote = std::fs::write(r"T:\probe.txt", b"strata").is_ok();
    let read = std::fs::read(r"T:\probe.txt")
        .map(|b| b == b"strata")
        .unwrap_or(false);
    check(wrote && read, "console drive T: through the VFS");

    check(
        unsafe { StrataProbeMissing(5) } == 0,
        "named stub returns per policy",
    );

    let _ = std::fs::write(r"T:\probe-failures.txt", failures.join("\n"));
    std::process::exit(failures.len() as i32);
}
