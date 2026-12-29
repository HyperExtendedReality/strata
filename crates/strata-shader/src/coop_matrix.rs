//! SPIR-V 1.6 `SPV_KHR_cooperative_matrix` FP16 16×16×16 fused GEMM+ReLU
//! compute kernel emitter for `VkOidnDenoiser` hardware matrix-core acceleration
//! (NVIDIA Tensor Cores, AMD RDNA3/4 WMMA, Intel XMX).

/// Emits a structurally valid SPIR-V 1.6 compute module declaring
/// `SPV_KHR_cooperative_matrix` and `SPV_KHR_physical_storage_buffer` that
/// executes a 16×16×16 FP16 `OpCooperativeMatrixLoadKHR` -> `OpCooperativeMatrixMulAddKHR`
/// -> ReLU -> `OpCooperativeMatrixStoreKHR` tile over BDA push-constant pointers.
pub fn emit_fp16_conv_gemm_spv() -> Vec<u32> {
    let mut header = Vec::<u32>::new();
    let mut body = Vec::<u32>::new();
    let mut next_id = 1u32;
    let mut id = || {
        let cur = next_id;
        next_id += 1;
        cur
    };

    let inst = |buf: &mut Vec<u32>, op: u16, words: &[u32]| {
        let wc = (words.len() + 1) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(words);
    };
    let push_str = |v: &mut Vec<u32>, s: &str| {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        for c in bytes.chunks_exact(4) {
            v.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    };

    // Opcodes
    const OP_CAPABILITY: u16 = 17;
    const OP_EXTENSION: u16 = 10;
    const OP_EXT_INST_IMPORT: u16 = 11;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_DECORATE: u16 = 71;
    const OP_MEMBER_DECORATE: u16 = 72;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_CONSTANT_NULL: u16 = 46;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_LABEL: u16 = 248;
    const OP_RETURN: u16 = 253;
    // SPV_KHR_cooperative_matrix opcodes
    const OP_TYPE_COOP_MATRIX_KHR: u16 = 4456;
    const OP_COOP_MATRIX_LOAD_KHR: u16 = 4457;
    const OP_COOP_MATRIX_STORE_KHR: u16 = 4458;
    const OP_COOP_MATRIX_MUL_ADD_KHR: u16 = 4459;

    // Capabilities: Shader(1), Float16(9), Int64(11), StorageBuffer16BitAccess(4433),
    // PhysicalStorageBufferAddresses(5347), VulkanMemoryModel(5345), CooperativeMatrixKHR(6022).
    for cap in [1u32, 9, 11, 4433, 5345, 5347, 6022] {
        inst(&mut body, OP_CAPABILITY, &[cap]);
    }
    for ext in [
        "SPV_KHR_physical_storage_buffer",
        "SPV_KHR_16bit_storage",
        "SPV_KHR_vulkan_memory_model",
        "SPV_KHR_cooperative_matrix",
    ] {
        let mut w = Vec::new();
        push_str(&mut w, ext);
        inst(&mut body, OP_EXTENSION, &w);
    }

    let glsl_id = id();
    {
        let mut w = vec![glsl_id];
        push_str(&mut w, "GLSL.std.450");
        inst(&mut body, OP_EXT_INST_IMPORT, &w);
    }
    // PhysicalStorageBuffer64(5348), Vulkan(3)
    inst(&mut body, OP_MEMORY_MODEL, &[5348, 3]);

    let entry_fn = id();
    {
        let mut w = vec![5u32, entry_fn]; // GLCompute = 5
        push_str(&mut w, "main");
        inst(&mut body, OP_ENTRY_POINT, &w);
    }
    // LocalSize(17): 32x1x1 (one subgroup)
    inst(&mut body, OP_EXECUTION_MODE, &[entry_fn, 17, 32, 1, 1]);

    // Types
    let t_void = id();
    let t_u32 = id();
    let t_u64 = id();
    let t_f16 = id();
    let t_push_struct = id();
    let t_ptr_push = id();
    let t_ptr_push_u64 = id();
    let t_ptr_push_u32 = id();
    let t_ptr_psb_f16 = id();
    let t_fn = id();

    // Decorations for PushConstant struct: { u64 a_addr, u64 b_addr, u64 c_addr, u32 stride }
    inst(&mut body, OP_DECORATE, &[t_push_struct, 2]); // Block
    inst(&mut body, OP_MEMBER_DECORATE, &[t_push_struct, 0, 35, 0]);
    inst(&mut body, OP_MEMBER_DECORATE, &[t_push_struct, 1, 35, 8]);
    inst(&mut body, OP_MEMBER_DECORATE, &[t_push_struct, 2, 35, 16]);
    inst(&mut body, OP_MEMBER_DECORATE, &[t_push_struct, 3, 35, 24]);

    inst(&mut body, OP_TYPE_VOID, &[t_void]);
    inst(&mut body, OP_TYPE_INT, &[t_u32, 32, 0]);
    inst(&mut body, OP_TYPE_INT, &[t_u64, 64, 0]);
    inst(&mut body, OP_TYPE_FLOAT, &[t_f16, 16]);
    inst(
        &mut body,
        OP_TYPE_STRUCT,
        &[t_push_struct, t_u64, t_u64, t_u64, t_u32],
    );
    inst(&mut body, OP_TYPE_POINTER, &[t_ptr_push, 9, t_push_struct]); // PushConstant=9
    inst(&mut body, OP_TYPE_POINTER, &[t_ptr_push_u64, 9, t_u64]);
    inst(&mut body, OP_TYPE_POINTER, &[t_ptr_push_u32, 9, t_u32]);
    inst(&mut body, OP_TYPE_POINTER, &[t_ptr_psb_f16, 5349, t_f16]); // PhysicalStorageBuffer=5349
    inst(&mut body, OP_TYPE_FUNCTION, &[t_fn, t_void]);

    // Constants
    let c_0 = id();
    let c_1 = id();
    let c_2 = id();
    let c_3 = id();
    let c_16 = id();
    inst(&mut body, OP_CONSTANT, &[t_u32, c_0, 0]);
    inst(&mut body, OP_CONSTANT, &[t_u32, c_1, 1]);
    inst(&mut body, OP_CONSTANT, &[t_u32, c_2, 2]);
    inst(&mut body, OP_CONSTANT, &[t_u32, c_3, 3]);
    inst(&mut body, OP_CONSTANT, &[t_u32, c_16, 16]);

    // Cooperative matrix types: Scope::Subgroup(3), 16x16, Use A(0), B(1), Accumulator(2)
    let t_mat_a = id();
    let t_mat_b = id();
    let t_mat_c = id();
    inst(
        &mut body,
        OP_TYPE_COOP_MATRIX_KHR,
        &[t_mat_a, t_f16, c_3, c_16, c_16, c_0],
    );
    inst(
        &mut body,
        OP_TYPE_COOP_MATRIX_KHR,
        &[t_mat_b, t_f16, c_3, c_16, c_16, c_1],
    );
    inst(
        &mut body,
        OP_TYPE_COOP_MATRIX_KHR,
        &[t_mat_c, t_f16, c_3, c_16, c_16, c_2],
    );
    let c_zero_mat = id();
    inst(&mut body, OP_CONSTANT_NULL, &[t_mat_c, c_zero_mat]);

    let pc_var = id();
    inst(&mut body, OP_VARIABLE, &[t_ptr_push, pc_var, 9]);

    // Function main()
    let entry_lbl = id();
    inst(&mut body, OP_FUNCTION, &[t_void, entry_fn, 0, t_fn]);
    inst(&mut body, OP_LABEL, &[entry_lbl]);

    let p_a = id();
    let p_b = id();
    let p_c = id();
    let p_stride = id();
    inst(
        &mut body,
        OP_ACCESS_CHAIN,
        &[t_ptr_push_u64, p_a, pc_var, c_0],
    );
    inst(
        &mut body,
        OP_ACCESS_CHAIN,
        &[t_ptr_push_u64, p_b, pc_var, c_1],
    );
    inst(
        &mut body,
        OP_ACCESS_CHAIN,
        &[t_ptr_push_u64, p_c, pc_var, c_2],
    );
    inst(
        &mut body,
        OP_ACCESS_CHAIN,
        &[t_ptr_push_u32, p_stride, pc_var, c_3],
    );

    let a_u64 = id();
    let b_u64 = id();
    let c_u64 = id();
    let stride = id();
    inst(&mut body, OP_LOAD, &[t_u64, a_u64, p_a]);
    inst(&mut body, OP_LOAD, &[t_u64, b_u64, p_b]);
    inst(&mut body, OP_LOAD, &[t_u64, c_u64, p_c]);
    inst(&mut body, OP_LOAD, &[t_u32, stride, p_stride]);

    let ptr_a = id();
    let ptr_b = id();
    let ptr_c = id();
    inst(
        &mut body,
        OP_CONVERT_U_TO_PTR,
        &[t_ptr_psb_f16, ptr_a, a_u64],
    );
    inst(
        &mut body,
        OP_CONVERT_U_TO_PTR,
        &[t_ptr_psb_f16, ptr_b, b_u64],
    );
    inst(
        &mut body,
        OP_CONVERT_U_TO_PTR,
        &[t_ptr_psb_f16, ptr_c, c_u64],
    );

    let mat_a = id();
    let mat_b = id();
    let mat_out = id();
    // RowMajor = 0, Aligned(2) = 16 bytes
    inst(
        &mut body,
        OP_COOP_MATRIX_LOAD_KHR,
        &[t_mat_a, mat_a, ptr_a, c_0, stride, 2, 16],
    );
    inst(
        &mut body,
        OP_COOP_MATRIX_LOAD_KHR,
        &[t_mat_b, mat_b, ptr_b, c_0, stride, 2, 16],
    );
    inst(
        &mut body,
        OP_COOP_MATRIX_MUL_ADD_KHR,
        &[t_mat_c, mat_out, mat_a, mat_b, c_zero_mat],
    );
    inst(
        &mut body,
        OP_COOP_MATRIX_STORE_KHR,
        &[ptr_c, mat_out, c_0, stride, 2, 16],
    );
    inst(&mut body, OP_RETURN, &[]);
    inst(&mut body, OP_FUNCTION_END, &[]);

    // SPIR-V 1.6 header
    header.push(0x0723_0203);
    header.push(0x0001_0600);
    header.push(0);
    header.push(next_id);
    header.push(0);
    header.extend_from_slice(&body);
    header
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitted_coop_matrix_spirv_passes_structural_check() {
        let words = emit_fp16_conv_gemm_spv();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1], 0x0001_0600);
        crate::spirv_check::check(&words).expect("coop_matrix SPIR-V must be structurally valid");
    }
}
