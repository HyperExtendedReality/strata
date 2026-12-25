#![cfg(windows)]

//! Indirect dispatch through the D3D12.X command list and queue: the group
//! counts are read from title memory at execution.

// The D3D12.X queue API takes `Arc<ComputeRunner>` (one thread uses it here).
#![allow(clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex};

use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::PipelineKey;
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::{D3D12CommandListX, D3D12CommandQueueX};
use strata_shader::compile_rdna2_to_spirv;
use strata_shader::rdna2::encode::*;

#[test]
fn indirect_dispatch_reads_args_and_validates_the_adapter_limits() {
    let Ok(mut runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let group_limit = 3_000;
    runner.max_workgroup_count[0] = group_limit;
    let runner = Arc::new(runner);
    let uma = Arc::new(Mutex::new(UmaManager::new()));

    // Title memory holding the arguments: x = 3,000 groups.
    let (args_va, args) = {
        let mut u = uma.lock().unwrap();
        let Ok(a) = u.xmem_alloc_identity(&runner, 0, 4096) else {
            eprintln!("no VK_EXT_external_memory_host: skipped");
            return;
        };
        let p = a.cpu_ptr().unwrap() as *mut u32;
        unsafe { p.copy_from_nonoverlapping([group_limit, 1, 1].as_ptr(), 3) };
        (a.console_va, p)
    };

    // One thread per group writes 1 at its global id.
    let mut prog = vec![v_mov_b32_sgpr(1, 129), v_lshlrev_b32_imm(2, 2, 0)];
    prog.extend_from_slice(&global_store_dword(2, 1, 0, 0));
    prog.push(s_endpgm());
    let spirv = compile_rdna2_to_spirv(&prog, [1, 1, 1]).unwrap().spirv;
    let output_words = group_limit as usize + 1;
    let mut out = runner.alloc_bda_buffer((output_words * 4) as u64).unwrap();
    unsafe { out.as_mut_slice::<u32>(output_words).fill(0) };

    unsafe {
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        (*queue).register_pipeline(PipelineKey(7), spirv);
        let list = D3D12CommandListX::new_boxed();
        let vt = (*list).header.vtable;
        let this = list as *mut std::ffi::c_void;
        (vt.set_pipeline_state)(this, 7);
        let sgprs = [out.bda as u32, (out.bda >> 32) as u32];
        (vt.set_compute_root_32bit_constants)(this, 0, 2, sgprs.as_ptr(), 0);
        (vt.dispatch_indirect)(this, args_va);
        (vt.close)(this);
        let lists = [this];
        ((*queue).header.vtable.execute_command_lists)(queue as *mut _, 1, lists.as_ptr());
        // ExecuteCommandLists submits asynchronously; read back only finished work.
        runner.flush_batch().unwrap();
        let executed = &(*queue).executed_gpu_dispatches;
        let order = std::sync::atomic::Ordering::Relaxed;
        assert_eq!(executed.load(order), 1);
        assert!(
            out.as_slice::<u32>(group_limit as usize)
                .iter()
                .all(|&v| v == 1)
        );

        // Replay the same list after the guest edits the indirect argument.
        // The allocation guard space also covers the first out-of-range group.
        out.as_mut_slice::<u32>(output_words).fill(0);
        args.write(group_limit + 1);
        ((*queue).header.vtable.execute_command_lists)(queue as *mut _, 1, lists.as_ptr());
        // ExecuteCommandLists submits asynchronously; read back only finished work.
        runner.flush_batch().unwrap();
        // The limits are applied on the GPU, so the dispatch is still issued
        // (with no groups): only its output tells that it was rejected.
        assert!(out.as_slice::<u32>(output_words).iter().all(|&v| v == 0));
        (vt.release)(this);
        ((*queue).header.vtable.release)(queue as *mut _);
    }
    runner.free_bda_buffer(out);
    uma.lock().unwrap().destroy_all(&runner);
}

#[test]
fn gpu_predicate_and_indirect_count_are_read_in_command_order() {
    use strata_gpu::thin_list::{IndirectArg, IndirectLayout, ThinCommand, ThinCommandList};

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
        // The two 16-byte records have padding and intentionally different group counts.
        let words = [0, 0, 0, 0, 1, 1, 1, 0xdeadbeef, 2, 1, 1, 0xfeedface];
        unsafe { p.copy_from_nonoverlapping(words.as_ptr(), words.len()) };
        (a.console_va, a.host_bda, p)
    };
    let mut prog = vec![v_mov_b32_sgpr(1, 129), v_lshlrev_b32_imm(2, 2, 0)];
    prog.extend_from_slice(&global_store_dword(2, 1, 0, 0));
    prog.push(s_endpgm());
    let shader = compile_rdna2_to_spirv(&prog, [1, 1, 1]).unwrap();
    let mut out = runner.alloc_bda_buffer(32).unwrap();
    unsafe { out.as_mut_slice::<u32>(8).fill(0) };

    let mut list = ThinCommandList::new();
    let set_bda = |list: &mut ThinCommandList, addr: u64| {
        list.push_sgprs(0, &[addr as u32, (addr >> 32) as u32]);
    };
    list.bind_pipeline(PipelineKey(7));
    set_bda(&mut list, out.bda);
    list.push(ThinCommand::SetPredication {
        va,
        skip_if_zero: true,
    });
    list.dispatch(4, 1, 1, [1, 1, 1], false);
    list.push(ThinCommand::SetPredication {
        va: 0,
        skip_if_zero: true,
    });
    set_bda(&mut list, bda);
    list.dispatch(1, 1, 1, [1, 1, 1], false);
    set_bda(&mut list, out.bda);
    list.push(ThinCommand::SetPredication {
        va,
        skip_if_zero: false,
    });
    list.dispatch(4, 1, 1, [1, 1, 1], false);
    list.push(ThinCommand::SetPredication {
        va,
        skip_if_zero: true,
    });
    let execute = ThinCommand::ExecuteIndirect {
        layout: Arc::new(IndirectLayout {
            stride: 16,
            args: vec![IndirectArg::Dispatch],
        }),
        max_count: 2,
        args_va: va + 16,
        count_va: va,
    };
    list.push(execute.clone());
    list.push(ThinCommand::WriteU64 { va, value: 3 });
    set_bda(&mut list, out.bda + 16);
    list.push(execute);
    let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
    unsafe {
        (*queue).register_pipeline(PipelineKey(7), shader.spirv.clone());
        (*queue).execute_thin(&list);
        // ExecuteCommandLists submits asynchronously; read back only finished work.
        runner.flush_batch().unwrap();
        // The two predicated-off dispatches leave words 1..4 zero (on a
        // device with conditional rendering the CPU counts no skips).
        assert_eq!(out.as_slice::<u32>(8), [1, 0, 0, 0, 1, 1, 0, 0]);
        let mut consumer = ThinCommandList::new();
        consumer.bind_pipeline(PipelineKey(7));
        set_bda(&mut consumer, out.bda);
        consumer.push(ThinCommand::SetPredication {
            va,
            skip_if_zero: true,
        });
        consumer.dispatch(1, 1, 1, [1, 1, 1], false);
        for dedicated in [false, true] {
            if dedicated && !runner.has_async_compute_queue() {
                eprintln!("dedicated compute family unavailable: skipped");
                continue;
            }
            host.write(0);
            out.as_mut_slice::<u32>(8).fill(0);
            (*queue).execute_thin(&consumer);
            // ExecuteCommandLists submits asynchronously; read back only finished work.
            runner.flush_batch().unwrap();
            assert_eq!(out.as_slice::<u32>(1), [0]);
            runner
                .dispatch_imported_host_compute(
                    &shader.spirv,
                    &bda.to_le_bytes(),
                    [1, 1, 1],
                    dedicated,
                )
                .unwrap();
            (*queue).execute_thin(&consumer);
            // ExecuteCommandLists submits asynchronously; read back only finished work.
            runner.flush_batch().unwrap();
            assert_eq!(out.as_slice::<u32>(8), [1, 0, 0, 0, 0, 0, 0, 0]);
        }
        ((*queue).header.vtable.release)(queue.cast());
    }
    runner.free_bda_buffer(out);
    uma.lock().unwrap().destroy_all(&runner);
}
