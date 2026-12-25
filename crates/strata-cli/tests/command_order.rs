#![cfg(windows)]

//! GPU memory written by a command list lands in command order.

// The D3D12.X queue API takes `Arc<ComputeRunner>` (one thread uses it here).
#![allow(clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex};

use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::{
    IndirectArg, IndirectLayout, PipelineKey, Surface, TextureCopy, ThinCommand, ThinCommandList,
};
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::D3D12CommandQueueX;
use strata_shader::compile_rdna2_to_spirv;
use strata_shader::rdna2::encode::*;

/// Runs `list` over 16 words of title memory holding `words`; `record` gets
/// their console address and their GPU address. `None`: no device to run on.
fn run(words: [u32; 4], record: impl FnOnce(&mut ThinCommandList, u64, u64)) -> Option<[u32; 4]> {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return None;
    };
    let runner = Arc::new(runner);
    let uma = Arc::new(Mutex::new(UmaManager::new()));
    let (va, bda, host) = {
        let mut memory = uma.lock().unwrap();
        let Ok(a) = memory.xmem_alloc_identity(&runner, 0, 4096) else {
            eprintln!("no VK_EXT_external_memory_host: skipped");
            return None;
        };
        let p = a.cpu_ptr().unwrap().cast::<u32>();
        unsafe { p.copy_from_nonoverlapping(words.as_ptr(), words.len()) };
        (a.console_va, a.host_bda, p)
    };
    let mut list = ThinCommandList::new();
    record(&mut list, va, bda);
    let result = unsafe {
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        (*queue).execute_command_lists(vec![list]);
        runner.flush_batch().unwrap();
        ((*queue).header.vtable.release)(queue as *mut _);
        std::array::from_fn(|i| host.add(i).read_volatile())
    };
    uma.lock().unwrap().destroy_all(&runner);
    Some(result)
}

fn fill(va: u64, value: u32) -> ThinCommand {
    ThinCommand::FillMemory {
        va,
        len: 4,
        pattern: [value; 4],
        dwords: 1,
    }
}

/// A draw record completed by earlier work of its own list: nothing may
/// rewrite it before that work has run.
#[test]
fn an_indirect_draw_leaves_its_record_alone_until_its_producer_ran() {
    // The record's address is the GPU's here: the pass under test wrote
    // through it on the GPU.
    let Some(record) = run([6, 0, 0, 0], |list, va, bda| {
        list.push(fill(va + 4, 1));
        list.draw_indirect(bda, u32::MAX, u32::MAX);
    }) else {
        return;
    };
    assert_eq!(record, [6, 1, 0, 0]);
}

/// A copy the CPU has to do (its ranges overlap) comes after the list's
/// earlier GPU work, also where that work only writes the destination.
#[test]
fn a_copy_done_on_the_cpu_waits_for_earlier_gpu_writes() {
    let Some(words) = run([1, 2, 3, 4], |list, va, _| {
        list.push(fill(va + 8, 7));
        list.push(ThinCommand::CopyBufferRegion {
            dst_va: va,
            dst_offset: 4,
            src_va: va,
            src_offset: 0,
            num_bytes: 8,
        });
    }) else {
        return;
    };
    assert_eq!(words, [1, 1, 2, 4]);
}

/// Two texels a row, two rows with a gap between them.
fn region(dst: u64, dst_bpe: u32, dst_pitch: u64, src: u64, src_bpe: u32) -> ThinCommand {
    let surface = |va, row_pitch, bpe| Surface {
        va,
        row_pitch,
        slice_pitch: 2 * row_pitch,
        bpe,
        tiling: None,
    };
    ThinCommand::CopyTexture(Box::new(TextureCopy {
        dst: surface(dst, dst_pitch, dst_bpe),
        dst_origin: [0; 3],
        src: surface(src, 16, src_bpe),
        src_origin: [0; 3],
        extent: [1, 2, 1],
    }))
}

/// Rows copied between images in memory land between the GPU work before
/// and after them, and leave what lies between the rows alone.
#[test]
fn an_image_copy_takes_its_place_among_gpu_work() {
    let Some(words) = run([1, 2, 3, 4], |list, va, _| {
        // Source rows at +256 and +272, destination rows at +0 and +8.
        list.push(fill(va + 256, 10));
        list.push(fill(va + 272, 20));
        list.push(region(va, 4, 8, va + 256, 4));
        list.push(fill(va + 272, 30));
        list.push(fill(va + 256, 40));
    }) else {
        return;
    };
    assert_eq!(words, [10, 2, 20, 4]);
}

/// The depth plane of D32S8 elements is copied on the CPU, after the GPU
/// work before it and before the work after it.
#[test]
fn a_depth_plane_copy_waits_for_earlier_gpu_writes() {
    let Some(words) = run([1, 2, 3, 4], |list, va, _| {
        list.push(fill(va + 256, 10));
        list.push(fill(va + 272, 20));
        list.push(fill(va + 8, 9));
        list.push(region(va, 4, 8, va + 256, 8));
        list.push(fill(va + 4, 5));
    }) else {
        return;
    };
    assert_eq!(words, [10, 5, 20, 4]);
}

/// Records a dispatch writes are what the `ExecuteIndirect`s after it run:
/// in its own list and in later lists of one `ExecuteCommandLists`, through
/// imported title memory.
#[test]
fn execute_indirect_reads_what_an_earlier_dispatch_wrote() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let runner = Arc::new(runner);
    let uma = Arc::new(Mutex::new(UmaManager::new()));
    let (va, bda, host) = {
        let mut memory = uma.lock().unwrap();
        let Ok(a) = memory.xmem_alloc_identity(&runner, 0, 4096) else {
            eprintln!("no VK_EXT_external_memory_host: skipped");
            return;
        };
        let p = a.cpu_ptr().unwrap().cast::<u32>();
        unsafe { p.write_bytes(0, 64) };
        (a.console_va, a.host_bda, p)
    };
    // Every thread writes 1 at its thread id, from the address in s0:s1.
    let mut prog = vec![v_mov_b32_sgpr(1, 129), v_lshlrev_b32_imm(2, 2, 0)];
    prog.extend_from_slice(&global_store_dword(2, 1, 0, 0));
    prog.push(s_endpgm());
    // Three threads: the record [1, 1, 1].
    let writer = compile_rdna2_to_spirv(&prog, [3, 1, 1]).unwrap().spirv;
    let marker = compile_rdna2_to_spirv(&prog, [1, 1, 1]).unwrap().spirv;

    let bind = |list: &mut ThinCommandList, pso: u64, addr: u64| {
        list.bind_pipeline(PipelineKey(pso));
        list.push_sgprs(0, &[addr as u32, (addr >> 32) as u32]);
    };
    let consume = |list: &mut ThinCommandList, record: u64, out: u64| {
        bind(list, 2, bda + out);
        list.push(ThinCommand::ExecuteIndirect {
            layout: Arc::new(IndirectLayout {
                stride: 12,
                args: vec![IndirectArg::Dispatch],
            }),
            max_count: 1,
            args_va: va + record,
            count_va: 0,
        });
    };
    unsafe {
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        (*queue).register_pipeline(PipelineKey(1), writer);
        (*queue).register_pipeline(PipelineKey(2), marker);
        for round in 0..16 {
            host.write_bytes(0, 64);
            // One list: two records, each produced just before its consumers.
            let mut first = ThinCommandList::new();
            bind(&mut first, 1, bda);
            first.dispatch(1, 1, 1, [3, 1, 1], false);
            consume(&mut first, 0, 128);
            consume(&mut first, 0, 132);
            bind(&mut first, 1, bda + 16);
            first.dispatch(1, 1, 1, [3, 1, 1], false);
            consume(&mut first, 16, 136);
            // A producer whose consumers are in the next list.
            bind(&mut first, 1, bda + 32);
            first.dispatch(1, 1, 1, [3, 1, 1], false);
            let mut second = ThinCommandList::new();
            consume(&mut second, 32, 140);
            consume(&mut second, 32, 144);
            (*queue).execute_command_lists(vec![first, second]);
            runner.flush_batch().unwrap();
            let marks: [u32; 5] = std::array::from_fn(|i| host.add(32 + i).read_volatile());
            assert_eq!(marks, [1; 5], "round {round}");
        }
        ((*queue).header.vtable.release)(queue as *mut _);
    }
    uma.lock().unwrap().destroy_all(&runner);
}
