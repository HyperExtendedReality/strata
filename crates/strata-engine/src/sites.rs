//! The addresses the changes need in the one build they are for.
//! GPL-3.0-or-later.

/// A title function to detour.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what the detour's
    /// jump displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative
    /// operands.
    pub rip_relative: &'static [usize],
}

/// A load in title code rewritten in place: its bytes and what they become
/// (the same length).
#[derive(Debug, Clone, Copy)]
pub struct Load {
    pub rva: usize,
    pub old: &'static [u8],
    pub new: &'static [u8],
}

/// The title's shared tables of views, one per global shader block and
/// frame half (`g_desc_global_tables`): the first bind of a block in a
/// frame runs the block's setter and rewrites every entry of its table,
/// then sets the block's byte in `g_desc_global_table_written`; a bind
/// that finds the byte set binds the table's address alone. Nothing orders
/// the threads that record: each that binds a block before the first has
/// set its byte rewrites the same table, while one that has finished may be
/// recording draws that name it. The console reads the entries when the
/// card runs the draws; we read them when a draw is recorded.
#[derive(Debug, Clone, Copy)]
pub struct GlobalTables {
    /// `desc_global_table_bind_gfx_q(context, block)` and
    /// `desc_global_table_bind_compute_q(context, block)`, two integer
    /// arguments each.
    pub binds: [Function; 2],
    /// Offset in the image of `g_desc_global_table_written`, a byte per
    /// block (bit 0: written this frame), and the number of blocks.
    pub written: usize,
    pub blocks: usize,
}

/// Hot spinlock, MPMC job-queue pop, and transient-heap contention fixes
/// (`STRATA_TTAS_SPINFIX`, default on).
#[derive(Debug, Clone, Copy)]
pub struct SpinFixes {
    /// `sysCriticalSectionToken::Lock` (`0x4B40`, 14,586 call sites): the
    /// global recursive critical section, a raw 1,000-iteration
    /// `LOCK CMPXCHG` spin loop with no `PAUSE` (each probe takes the line
    /// for ownership).
    pub critical_lock: Function,
    /// Slow waiter helper (`0xA7_C330`) called once the spin budget expires.
    pub critical_slow_wait: usize,
    /// `GetCurrentThreadId` IAT thunk (`0x10D_65A0`) and the title's TLS
    /// cache of it (`0x1454` into its static TLS block).
    pub get_current_tid: usize,
    pub tls_tid_at: usize,
    /// Bounded 2048-slot Vyukov MPMC job-queue pop (`0x4D9_DA60`) with no
    /// `PAUSE` on its retries.
    pub mpmc_pop: Function,
    /// `g_frameheap` bump allocator (`0x3_1E30`): 64-bit `DIV` GCD/modulo
    /// loops on every allocation.
    pub frameheap_alloc: Function,
    pub frameheap_align_table: usize,
    pub frameheap_bias: usize,
    pub frameheap_base: usize,
    pub frameheap_buffers: usize,
    pub frameheap_buffer_stride: usize,
    pub frameheap_state: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Hooks {
    pub global_tables: Option<GlobalTables>,
    pub spin_fixes: Option<SpinFixes>,
    pub audio_mix_unlock: Option<Load>,
    pub turn_limit: Option<Load>,
}

static RETAIL: Hooks = Hooks {
    global_tables: Some(GlobalTables {
        // Each begins with four pushes (r15, r14, r13, r12).
        binds: [
            Function {
                rva: 0x4D_5880,
                entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
                rip_relative: &[],
            },
            Function {
                rva: 0x10_2830,
                entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
                rip_relative: &[],
            },
        ],
        written: 0x765_1190,
        blocks: 62,
    }),
    spin_fixes: Some(SpinFixes {
        // push r15, r14, rsi, rdi, rbp, rbx; sub rsp, 28h.
        critical_lock: Function {
            rva: 0x4B40,
            entry: &[
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
            ],
            rip_relative: &[],
        },
        critical_slow_wait: 0xA7_C330,
        get_current_tid: 0x10D_65A0,
        tls_tid_at: 0x1454,
        // mov eax, [rcx+4]; mov r8d, eax; mov edx, eax.
        mpmc_pop: Function {
            rva: 0x4D9_DA60,
            entry: &[0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2],
            rip_relative: &[],
        },
        // push r15..rbx; sub rsp, 38h.
        frameheap_alloc: Function {
            rva: 0x3_1E30,
            entry: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xEC, 0x38,
            ],
            rip_relative: &[],
        },
        frameheap_align_table: 0x620_85C0,
        frameheap_bias: 0x77A_E2A0,
        frameheap_base: 0x77A_E310,
        frameheap_buffers: 0x77A_E1D0,
        frameheap_buffer_stride: 0x18,
        frameheap_state: 0x77A_E340,
    }),
    audio_mix_unlock: Some(Load {
        rva: 0x526_7747,
        old: &[0x0F, 0x84, 0xAE, 0x05, 0, 0],
        new: &[0x0F, 0x84, 0x32, 0x05, 0, 0],
    }),
    // `ja` becomes nops.
    turn_limit: Some(Load {
        rva: 0x87_52D4,
        old: &[0x0F, 0x87, 0x26, 0x03, 0, 0],
        new: &[0x90; 6],
    }),
};

/// The addresses of the build with this BLAKE3.
pub fn hooks(blake3_hex: &str) -> Option<&'static Hooks> {
    blake3_hex
        .eq_ignore_ascii_case(crate::RETAIL_BUILD)
        .then_some(&RETAIL)
}
