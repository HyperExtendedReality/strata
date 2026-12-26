//! Clean-room Xbox Series X|S (`D3D12.X`) inline command-list buffer.
//!
//! Console titles' inlined `ID3D12GraphicsCommandList` fast paths write
//! command dwords straight into a linear buffer the object tracks at fixed
//! offsets: `+0x18` write cursor, `+0x28` buffer start, `+0x30` buffer end.
//! Strata owns that buffer ([`InlineBuffer`]) and its pointers
//! ([`InlineRecordSlots`], placed at `+0x18` of every Strata COM object so
//! no other field sits where a title writes), and drains what the title
//! wrote into the list's thin command list in order with its vtable calls.
//!
//! The stream is AMD PM4 (GFX10 packet definitions, as AMD publishes them
//! in its open-source drivers): type-0 register writes, type-2 filler and
//! type-3 packets. Decoded type-3 packets:
//!
//! * state: `SET_SH_REG`, `SET_SH_REG_INDEX`, `SET_CONTEXT_REG`,
//!   `SET_CONTEXT_REG_INDEX`, `SET_UCONFIG_REG`, `SET_CONFIG_REG`,
//!   `LOAD_{SH,CONTEXT,UCONFIG}_REG`, `INDEX_TYPE`, `INDEX_BASE`,
//!   `INDEX_BUFFER_SIZE`, `SET_BASE`, `NUM_INSTANCES`, `SET_PREDICATION`,
//!   `CLEAR_STATE`; user-data registers become user SGPRs and
//!   `VGT_PRIMITIVE_TYPE` the topology;
//! * work: `DRAW_INDEX_AUTO`, `DRAW_INDEX_2`, `DRAW_INDEX_OFFSET_2`,
//!   `DRAW_INDIRECT`, `DRAW_INDEX_INDIRECT`, `DRAW_INDIRECT_MULTI`,
//!   `DRAW_INDEX_INDIRECT_MULTI`, `DISPATCH_DIRECT`, `DISPATCH_INDIRECT`,
//!   `DISPATCH_MESH_DIRECT`, `DISPATCH_MESH_INDIRECT_MULTI`;
//! * memory: `WRITE_DATA`, `COPY_DATA`, `DMA_DATA`, `RELEASE_MEM` (32/64-bit
//!   data or the GPU clock);
//! * control: `INDIRECT_BUFFER{,_CONST}` (followed into title memory, four
//!   levels deep), `COND_EXEC`;
//! * synchronisation the in-order Vulkan replay already gives:
//!   `EVENT_WRITE`, `WAIT_REG_MEM`, `ACQUIRE_MEM`, `CONTEXT_CONTROL`,
//!   `CLEAR_STATE`, `PREAMBLE_CNTL`, `NOP`.
//!
//! Ahead of PM4, the records D3D12.X code compiled into titles writes:
//! root-argument records built from the headers Strata puts at `+0x344 + 4·i`
//! (`0xC000_0000 | i << 10`, plus `offset · 4` and `(count - 1) << 16`), the
//! 7-dword pipeline packet copied from `+0x10` of a pipeline state, and dispatch
//! records (`0x4002_C400` / `0x4002_E800`, `x, y, z`). Root-argument records are
//! recognised while a compute or graphics root signature is set, using its
//! parameter kinds for their length.
//!
//! Every other packet is counted and reported by opcode, never guessed at,
//! and a dword that is neither stops the drain.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Console object fields after the inline slots: `+0x38..+0x960`.
pub const CONSOLE_FIELDS_START: usize = 0x38;
pub const CONSOLE_FIELDS_END: usize = 0x960;
/// `+0x144 + 4·i`: graphics root parameter `i`'s record header.
pub const GRAPHICS_PARAM_HEADERS: usize = 0x144;
/// `+0x344 + 4·i`: compute root parameter `i`'s record header.
pub const PARAM_HEADERS: usize = 0x344;
/// `+0x544`: the pipeline state last set (32-byte shadow at `+0x544..+0x564`).
pub const CURRENT_PIPELINE: usize = 0x544;
pub const MAX_ROOT_PARAMS: usize = 64;
/// Root-argument record header base (bits 31:30 set).
pub const PARAM_BASE: u32 = 0xC000_0000;
/// First dword of a pipeline state's 28-byte packet.
pub const PIPE_MARKER: u32 = 0x8C0F_E002;
/// Dispatch record headers.
pub const DISPATCH_RECORD: u32 = 0x4002_C400;
pub const DISPATCH_RECORD_ALT: u32 = 0x4002_E800;

/// The console fields `+0x38..+0x960` of a Strata object.
#[repr(C)]
pub struct ConsoleFields {
    words: [AtomicU32; (CONSOLE_FIELDS_END - CONSOLE_FIELDS_START) / 4],
}

impl Default for ConsoleFields {
    fn default() -> Self {
        Self {
            words: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }
}

impl ConsoleFields {
    /// The dword at object offset `at`.
    pub fn word(&self, at: usize) -> &AtomicU32 {
        &self.words[(at - CONSOLE_FIELDS_START) / 4]
    }

    pub fn set_graphics_param_header(&self, i: usize) {
        self.word(GRAPHICS_PARAM_HEADERS + 4 * i)
            .store(PARAM_BASE | (i as u32) << 10, Ordering::Release);
    }

    pub fn set_param_header(&self, i: usize) {
        self.word(PARAM_HEADERS + 4 * i)
            .store(PARAM_BASE | (i as u32) << 10, Ordering::Release);
    }

    pub fn set_current_pipeline(&self, pso: u64) {
        self.word(CURRENT_PIPELINE)
            .store(pso as u32, Ordering::Release);
        self.word(CURRENT_PIPELINE + 4)
            .store((pso >> 32) as u32, Ordering::Release);
    }
}

/// How a root parameter's record carries its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordParam {
    /// Root constants: the header's count of dwords.
    Constants,
    /// Descriptor table: one dword (its GPU address, high half 0).
    Table,
    /// Root CBV / SRV / UAV: a 64-bit GPU address.
    Descriptor,
}

/// Size of the inline buffer Strata hands each command list (256 KiB).
pub const INLINE_BUFFER_DWORDS: usize = 64 * 1024;

pub const PKT3_NOP: u8 = 0x10;
pub const PKT3_SET_BASE: u8 = 0x11;
pub const PKT3_CLEAR_STATE: u8 = 0x12;
pub const PKT3_INDEX_BUFFER_SIZE: u8 = 0x13;
pub const PKT3_DISPATCH_DIRECT: u8 = 0x15;
pub const PKT3_DISPATCH_INDIRECT: u8 = 0x16;
pub const PKT3_SET_PREDICATION: u8 = 0x20;
pub const PKT3_COND_EXEC: u8 = 0x22;
pub const PKT3_DRAW_INDIRECT: u8 = 0x24;
pub const PKT3_DRAW_INDEX_INDIRECT: u8 = 0x25;
pub const PKT3_INDEX_BASE: u8 = 0x26;
pub const PKT3_DRAW_INDEX_2: u8 = 0x27;
pub const PKT3_CONTEXT_CONTROL: u8 = 0x28;
pub const PKT3_INDEX_TYPE: u8 = 0x2A;
pub const PKT3_DRAW_INDIRECT_MULTI: u8 = 0x2C;
pub const PKT3_DRAW_INDEX_AUTO: u8 = 0x2D;
pub const PKT3_DRAW_INDEX_INDIRECT_MULTI: u8 = 0x2E;
pub const PKT3_NUM_INSTANCES: u8 = 0x2F;
pub const PKT3_INDIRECT_BUFFER_CONST: u8 = 0x33;
pub const PKT3_DRAW_INDEX_OFFSET_2: u8 = 0x35;
pub const PKT3_WRITE_DATA: u8 = 0x37;
pub const PKT3_WAIT_REG_MEM: u8 = 0x3C;
pub const PKT3_INDIRECT_BUFFER: u8 = 0x3F;
pub const PKT3_COPY_DATA: u8 = 0x40;
pub const PKT3_EVENT_WRITE: u8 = 0x46;
pub const PKT3_RELEASE_MEM: u8 = 0x49;
pub const PKT3_PREAMBLE_CNTL: u8 = 0x4A;
pub const PKT3_DISPATCH_MESH_DIRECT: u8 = 0x4C;
pub const PKT3_DISPATCH_MESH_INDIRECT_MULTI: u8 = 0x4D;
pub const PKT3_DMA_DATA: u8 = 0x50;
pub const PKT3_ACQUIRE_MEM: u8 = 0x58;
pub const PKT3_LOAD_UCONFIG_REG: u8 = 0x5E;
pub const PKT3_LOAD_SH_REG: u8 = 0x5F;
pub const PKT3_LOAD_CONTEXT_REG: u8 = 0x61;
pub const PKT3_SET_CONFIG_REG: u8 = 0x68;
pub const PKT3_SET_CONTEXT_REG: u8 = 0x69;
pub const PKT3_SET_SH_REG: u8 = 0x76;
pub const PKT3_SET_UCONFIG_REG: u8 = 0x79;
pub const PKT3_SET_SH_REG_INDEX: u8 = 0x9B;
pub const PKT3_SET_CONTEXT_REG_INDEX: u8 = 0x9F;

/// Register space bases (dword register indices).
pub const CONFIG_BASE: u32 = 0x2000;
pub const SH_BASE: u32 = 0x2C00;
pub const CONTEXT_BASE: u32 = 0xA000;
pub const UCONFIG_BASE: u32 = 0xC000;

/// `SPI_SHADER_USER_DATA_PS_0` / `_VS_0`, `_GS_0`, `_HS_0`, `COMPUTE_USER_DATA_0`.
const USER_DATA: [(u32, ShaderStage); 5] = [
    (SH_BASE + 0x0C, ShaderStage::Pixel),
    (SH_BASE + 0x4C, ShaderStage::Vertex),
    (SH_BASE + 0x8C, ShaderStage::Geometry),
    (SH_BASE + 0x10C, ShaderStage::Hull),
    (SH_BASE + 0x240, ShaderStage::Compute),
];
const USER_DATA_REGS: u32 = 32;
/// `VGT_PRIMITIVE_TYPE`.
const VGT_PRIMITIVE_TYPE: u32 = UCONFIG_BASE + 0x242;

/// The inline-writer fields at object offsets `+0x18..+0x38`.
#[repr(C)]
#[derive(Debug, Default)]
pub struct InlineRecordSlots {
    /// `+0x18`: next dword the title writes.
    pub write_ptr: AtomicPtr<u32>,
    /// `+0x20`: not given a meaning; kept so `+0x28` stays aligned.
    pub reserved: AtomicUsize,
    /// `+0x28`: start of the inline buffer.
    pub buf_start: AtomicPtr<u32>,
    /// `+0x30`: exclusive end of the inline buffer.
    pub buf_end: AtomicPtr<u32>,
}

impl InlineRecordSlots {
    /// Points the slots at `buf` with an empty stream.
    pub fn attach(&self, buf: &InlineBuffer) {
        let start = buf.start();
        self.buf_start.store(start, Ordering::Release);
        self.buf_end
            .store(start.wrapping_add(buf.len()), Ordering::Release);
        self.write_ptr.store(start, Ordering::Release);
    }

    /// Whether an inline buffer is currently attached to these slots.
    pub fn is_attached(&self) -> bool {
        !self.buf_start.load(Ordering::Acquire).is_null()
    }

    /// Dwords the title has written, clamped to the buffer.
    pub fn written(&self) -> usize {
        let start = self.buf_start.load(Ordering::Acquire);
        let end = self.buf_end.load(Ordering::Acquire);
        let cur = self.write_ptr.load(Ordering::Acquire);
        if start.is_null() || cur < start {
            return 0;
        }
        (cur.min(end) as usize - start as usize) / 4
    }

    /// Bytes the title wrote past `buf_end`, or `0` when within bounds.
    pub fn overflow_bytes(&self) -> usize {
        let start = self.buf_start.load(Ordering::Acquire);
        let end = self.buf_end.load(Ordering::Acquire);
        let cur = self.write_ptr.load(Ordering::Acquire);
        if start.is_null() || cur <= end {
            return 0;
        }
        cur as usize - end as usize
    }

    /// Whether the title's write cursor advanced past `buf_end`.
    pub fn overflowed(&self) -> bool {
        self.overflow_bytes() > 0
    }
}

/// GPU state the PM4 stream sets, carried across drains of one list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pm4State {
    pub instances: u32,
    /// 0 = 16-bit, 1 = 32-bit, 2 = 8-bit indices.
    pub index_type: u32,
    pub index_base: u64,
    pub index_count: u32,
    /// `SET_BASE` index 1: the base of indirect draw / dispatch arguments.
    pub indirect_base: u64,
    /// Every register written, by absolute dword index.
    pub regs: BTreeMap<u32, u32>,
    /// The compute root signature's parameter kinds (root-argument records).
    pub params: Option<Vec<RecordParam>>,
    /// The graphics root signature's parameter kinds (root-argument records).
    pub graphics_params: Option<Vec<RecordParam>>,
    /// Whether the graphics root signature is active for root-argument records.
    pub graphics_active: bool,
}

impl Pm4State {
    fn new() -> Self {
        Self {
            instances: 1,
            ..Default::default()
        }
    }

    fn clear_state(&mut self) {
        self.instances = 1;
        self.index_type = 0;
        self.index_base = 0;
        self.index_count = 0;
        self.indirect_base = 0;
        self.regs.clear();
    }
}

/// The inline buffer a command list owns (interior-mutable: the title's
/// code writes it through the `+0x18` cursor).
pub struct InlineBuffer {
    words: Box<[AtomicU32]>,
    /// Dwords already drained into the thin list.
    pub read: AtomicUsize,
    /// State the stream set so far.
    pub state: Mutex<Pm4State>,
    /// Type-3 packets with no decoding here, and non-PM4 stops.
    pub undecoded: AtomicU32,
    /// Peak bytes written past `buf_end` observed across drains.
    pub overflow_bytes: AtomicUsize,
}

static UNKNOWN_PACKETS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];

pub fn unknown_packets() -> BTreeMap<String, u64> {
    UNKNOWN_PACKETS
        .iter()
        .enumerate()
        .filter_map(|(op, count)| {
            let count = count.load(Ordering::Relaxed);
            (count != 0).then(|| (format!("0x{op:02x}"), count))
        })
        .collect()
}

/// Group packets with no emitted behavior by their known PM4 effect.
pub fn unsupported_packet_effects() -> BTreeMap<&'static str, u64> {
    let mut effects = BTreeMap::new();
    for (opcode, count) in UNKNOWN_PACKETS.iter().enumerate() {
        let count = count.load(Ordering::Relaxed);
        if count != 0 {
            *effects.entry(packet_effect(opcode as u8)).or_default() += count;
        }
    }
    effects
}

fn packet_effect(opcode: u8) -> &'static str {
    match opcode {
        PKT3_WAIT_REG_MEM | PKT3_ACQUIRE_MEM | PKT3_RELEASE_MEM => "synchronization",
        PKT3_EVENT_WRITE => "event",
        PKT3_WRITE_DATA | PKT3_COPY_DATA | PKT3_DMA_DATA => "memory",
        PKT3_DISPATCH_DIRECT
        | PKT3_DISPATCH_INDIRECT
        | PKT3_DISPATCH_MESH_DIRECT
        | PKT3_DISPATCH_MESH_INDIRECT_MULTI => "dispatch",
        PKT3_DRAW_INDIRECT
        | PKT3_DRAW_INDEX_INDIRECT
        | PKT3_DRAW_INDIRECT_MULTI
        | PKT3_DRAW_INDEX_INDIRECT_MULTI
        | PKT3_DRAW_INDEX_2
        | PKT3_DRAW_INDEX_AUTO
        | PKT3_DRAW_INDEX_OFFSET_2 => "draw",
        PKT3_SET_PREDICATION
        | PKT3_COND_EXEC
        | PKT3_INDIRECT_BUFFER_CONST
        | PKT3_INDIRECT_BUFFER => "control_flow",
        PKT3_CLEAR_STATE
        | PKT3_INDEX_BASE
        | PKT3_SET_BASE
        | PKT3_SET_SH_REG_INDEX
        | PKT3_SET_CONTEXT_REG_INDEX
        | PKT3_LOAD_UCONFIG_REG
        | PKT3_LOAD_SH_REG
        | PKT3_LOAD_CONTEXT_REG => "state",
        _ => "unknown",
    }
}

impl Default for InlineBuffer {
    fn default() -> Self {
        Self::new(INLINE_BUFFER_DWORDS)
    }
}

impl InlineBuffer {
    pub fn new(dwords: usize) -> Self {
        Self {
            words: (0..dwords).map(|_| AtomicU32::new(0)).collect(),
            read: AtomicUsize::new(0),
            state: Mutex::new(Pm4State::new()),
            undecoded: AtomicU32::new(0),
            overflow_bytes: AtomicUsize::new(0),
        }
    }

    pub fn overflowed(&self) -> bool {
        self.overflow_bytes.load(Ordering::Relaxed) > 0
    }

    pub fn overflow_bytes(&self) -> usize {
        self.overflow_bytes.load(Ordering::Relaxed)
    }

    pub fn start(&self) -> *mut u32 {
        self.words.as_ptr() as *mut u32
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Forgets everything written (`Reset`) and rewinds the attached slots.
    pub fn reset(&self, slots: &InlineRecordSlots) {
        slots.attach(self);
        self.reset_detached();
    }

    /// Forgets everything written (`Reset`) without attaching inline slots.
    pub fn reset_detached(&self) {
        self.read.store(0, Ordering::Release);
        self.overflow_bytes.store(0, Ordering::Relaxed);
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Pm4State::new();
    }

    /// Decodes the dwords written since the last drain. `mem` reads title
    /// memory (chained indirect buffers, `COND_EXEC` and `LOAD_*_REG`).
    pub fn drain(
        &self,
        slots: &InlineRecordSlots,
        mem: &dyn MemReader,
        compute_params: Option<Vec<RecordParam>>,
        graphics_params: Option<Vec<RecordParam>>,
        graphics_active: bool,
    ) -> Vec<InlineOp> {
        let overflow = slots.overflow_bytes();
        if overflow > 0 {
            self.overflow_bytes.fetch_max(overflow, Ordering::Relaxed);
        }
        let end = slots.written().min(self.words.len());
        let begin = self.read.load(Ordering::Acquire).min(end);
        let words: Vec<u32> = self.words[begin..end]
            .iter()
            .map(|w| w.load(Ordering::Relaxed))
            .collect();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.params = compute_params;
        st.graphics_params = graphics_params;
        st.graphics_active = graphics_active;
        let decoded = decode_pm4_with(&words, &mut st, mem);
        for &op in &decoded.unknown_opcodes {
            UNKNOWN_PACKETS[usize::from(op)].fetch_add(1, Ordering::Relaxed);
        }
        self.undecoded
            .fetch_add(decoded.undecoded, Ordering::Relaxed);
        // A stop leaves the cursor where it is: nothing past it is trusted.
        self.read.store(begin + decoded.consumed, Ordering::Release);
        decoded.ops
    }
}

/// Reads `dwords` dwords of title memory at `va`, if readable.
pub trait MemReader {
    fn read(&self, va: u64, dwords: usize) -> Option<Vec<u32>>;
}

/// No title memory: chained buffers and memory conditions are skipped.
pub struct NoMemory;

impl MemReader for NoMemory {
    fn read(&self, _: u64, _: usize) -> Option<Vec<u32>> {
        None
    }
}

/// Title memory is host memory: read it directly after a readability check.
pub struct HostMemory;

impl MemReader for HostMemory {
    fn read(&self, va: u64, dwords: usize) -> Option<Vec<u32>> {
        if va == 0 || va % 4 != 0 || !crate::d3d12x::readable(va, dwords * 4) {
            return None;
        }
        // SAFETY: `readable` checked the committed, readable range.
        let s = unsafe { std::slice::from_raw_parts(va as *const u32, dwords) };
        Some(s.to_vec())
    }
}

/// Which shader stage a user-data register block belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Hull,
    Geometry,
    Pixel,
    Compute,
}

/// A command decoded from the inline stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineOp {
    Draw {
        vertex_count: u32,
        instance_count: u32,
    },
    DrawIndexed {
        index_va: u64,
        /// Index buffer size in indices.
        max_indices: u32,
        index_type: u32,
        index_count: u32,
        first_index: u32,
        instance_count: u32,
    },
    /// Indirect draw: `VkDrawIndirectCommand`-shaped arguments at `args_va`.
    DrawIndirect {
        args_va: u64,
        indexed: bool,
        index_va: u64,
        max_indices: u32,
        index_type: u32,
    },
    /// Multi-draw indirect (`DRAW_INDIRECT_MULTI` / `DRAW_INDEX_INDIRECT_MULTI`).
    DrawIndirectMulti {
        args_va: u64,
        count_va: u64,
        max_count: u32,
        stride: u32,
        indexed: bool,
        index_va: u64,
        max_indices: u32,
        index_type: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
        is_thread_count: bool,
    },
    DispatchIndirect {
        args_va: u64,
    },
    /// Work after this waits for all before it (`ACQUIRE_MEM`, a partial
    /// flush, or a poll of a register or of memory).
    Wait,
    /// Direct mesh shader dispatch (`DISPATCH_MESH_DIRECT`).
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    /// Multi-dispatch mesh indirect (`DISPATCH_MESH_INDIRECT_MULTI`).
    DispatchMeshIndirectMulti {
        args_va: u64,
        count_va: u64,
        max_count: u32,
        stride: u32,
    },
    /// User SGPRs of a stage (`SET_SH_REG` / `LOAD_SH_REG` of user data).
    UserData {
        stage: ShaderStage,
        offset_dw: u8,
        values: Vec<u32>,
    },
    /// `VGT_PRIMITIVE_TYPE` as a `VkPrimitiveTopology`
    /// (or `strata_shader::rect::RECTLIST_VK_MARKER`).
    Topology(i32),
    WriteMemory {
        va: u64,
        values: Vec<u32>,
    },
    CopyMemory {
        dst: u64,
        src: u64,
        bytes: u64,
    },
    FillMemory {
        va: u64,
        bytes: u64,
        value: u32,
    },
    /// The GPU clock to `va` (`RELEASE_MEM` / `COPY_DATA` timestamp).
    Timestamp {
        va: u64,
    },
    /// `va` 0 turns predication off.
    Predication {
        va: u64,
        skip_if_zero: bool,
    },
    /// A root-argument record of compute or graphics root parameter `index`.
    RootArg {
        graphics: bool,
        index: u32,
        kind: RecordParam,
        offset_dw: u32,
        values: Vec<u32>,
    },
    /// A pipeline packet: the pipeline state object at `pso`.
    SetPipeline {
        pso: u64,
    },
    /// Memory wait (`WAIT_REG_MEM` in memory space).
    WaitValue {
        va: u64,
        cmp: u32,
        reference: u64,
        wide: bool,
    },
}

/// Result of [`decode_pm4`].
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Decoded {
    pub ops: Vec<InlineOp>,
    /// Dwords consumed (whole packets only).
    pub consumed: usize,
    /// Packets with no meaning here, plus one for a non-PM4 stop.
    pub undecoded: u32,
    /// Opcodes of the undecoded type-3 packets.
    pub unknown_opcodes: Vec<u8>,
}

/// Decodes whole PM4 packets with no title memory (see [`decode_pm4_with`]).
pub fn decode_pm4(words: &[u32], instances: &mut u32) -> Decoded {
    let mut st = Pm4State::new();
    st.instances = *instances;
    let d = decode_pm4_with(words, &mut st, &NoMemory);
    *instances = st.instances;
    d
}

/// Decodes whole PM4 packets from `words`. A truncated final packet is
/// left unconsumed (the title may still be writing it).
pub fn decode_pm4_with(words: &[u32], st: &mut Pm4State, mem: &dyn MemReader) -> Decoded {
    let mut out = Decoded::default();
    decode_into(words, st, mem, &mut out, 0);
    out
}

fn addr(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi & 0xffff) << 32)
}

fn addr48(lo: u32, hi: u32) -> u64 {
    addr(lo & !3, hi)
}

fn vk_topology(di_pt: u32) -> Option<i32> {
    Some(match di_pt {
        0x1 => 0,  // point list
        0x2 => 1,  // line list
        0x3 => 2,  // line strip
        0x4 => 3,  // triangle list
        0x5 => 5,  // triangle fan
        0x6 => 4,  // triangle strip
        0x9 => 10, // patch list
        0xA => 6,  // line list adj
        0xB => 7,  // line strip adj
        0xC => 8,  // triangle list adj
        0xD => 9,  // triangle strip adj
        0x11 => strata_shader::rect::RECTLIST_VK_MARKER,
        _ => return None,
    })
}

/// Records register writes; user data and the topology become ops.
fn set_regs(st: &mut Pm4State, base: u32, values: &[u32], out: &mut Decoded) {
    for (k, &v) in values.iter().enumerate() {
        let reg = base + k as u32;
        st.regs.insert(reg, v);
        if reg == VGT_PRIMITIVE_TYPE
            && let Some(t) = vk_topology(v & 0x3f)
        {
            out.ops.push(InlineOp::Topology(t));
        }
    }
    for &(ud, stage) in &USER_DATA {
        let lo = base.max(ud);
        let hi = (base + values.len() as u32).min(ud + USER_DATA_REGS);
        if lo < hi {
            out.ops.push(InlineOp::UserData {
                stage,
                offset_dw: (lo - ud) as u8,
                values: values[(lo - base) as usize..(hi - base) as usize].to_vec(),
            });
        }
    }
}

fn index_bytes(index_type: u32) -> u64 {
    match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    }
}

fn decode_into(
    words: &[u32],
    st: &mut Pm4State,
    mem: &dyn MemReader,
    out: &mut Decoded,
    depth: u32,
) {
    let top = depth == 0;
    let mut pc = 0usize;
    while pc < words.len() {
        let header = words[pc];
        if let Some(used) = decode_record(&words[pc..], st, out) {
            match used {
                Some(n) => {
                    pc += n;
                    if top {
                        out.consumed = pc;
                    }
                    continue;
                }
                None => break, // truncated: the title is mid-write
            }
        }
        match header >> 30 {
            // Type-0: `count + 1` consecutive registers from `base`.
            0 => {
                let n = ((header >> 16) & 0x3fff) as usize + 1;
                if pc + 1 + n > words.len() {
                    break;
                }
                let base = header & 0xffff;
                set_regs(st, base, &words[pc + 1..pc + 1 + n], out);
                pc += 1 + n;
            }
            // Type-2: a single filler dword.
            2 => pc += 1,
            3 => {
                let body = ((header >> 16) & 0x3fff) as usize + 1;
                if pc + 1 + body > words.len() {
                    break;
                }
                let opcode = ((header >> 8) & 0xff) as u8;
                let b = &words[pc + 1..pc + 1 + body];
                let mut skip = 0usize;
                if !decode_packet(opcode, b, st, mem, out, depth, &mut skip) {
                    out.undecoded += 1;
                    out.unknown_opcodes.push(opcode);
                }
                pc = (pc + 1 + body + skip).min(words.len());
            }
            // Type-1 is unused on GFX10; anything else is not PM4.
            _ => {
                out.undecoded += 1;
                break;
            }
        }
        if top {
            out.consumed = pc;
        }
    }
}

/// A D3D12.X record at the start of `w`: `None` when `w[0]` is not one,
/// `Some(None)` when it is but is not complete yet, else its length.
fn decode_record(w: &[u32], st: &Pm4State, out: &mut Decoded) -> Option<Option<usize>> {
    let h = w[0];
    if h == DISPATCH_RECORD || h & !4 == DISPATCH_RECORD_ALT {
        if w.len() < 4 {
            return Some(None);
        }
        out.ops.push(InlineOp::Dispatch {
            x: w[1],
            y: w[2],
            z: w[3],
            is_thread_count: false,
        });
        return Some(Some(4));
    }
    if h == PIPE_MARKER {
        if w.len() < 7 {
            return Some(None);
        }
        out.ops.push(InlineOp::SetPipeline {
            pso: u64::from(w[2]) | (u64::from(w[3]) << 32),
        });
        return Some(Some(7));
    }
    let (graphics, params) = if st.graphics_active {
        if let Some(p) = st.graphics_params.as_ref() {
            (true, p)
        } else {
            let p = st.params.as_ref()?;
            (false, p)
        }
    } else if let Some(p) = st.params.as_ref() {
        (false, p)
    } else {
        let p = st.graphics_params.as_ref()?;
        (true, p)
    };
    if h & 0xC000_0000 != PARAM_BASE {
        return None;
    }
    let index = (h >> 10) & 0x3f;
    let kind = *params.get(index as usize)?;
    let offset_dw = (h & 0x3ff) >> 2;
    let n = match kind {
        RecordParam::Constants => ((h >> 16) & 0x3fff) as usize + 1,
        RecordParam::Table => 1,
        RecordParam::Descriptor => 2,
    };
    if w.len() < 1 + n {
        return Some(None);
    }
    out.ops.push(InlineOp::RootArg {
        graphics,
        index,
        kind,
        offset_dw,
        values: w[1..1 + n].to_vec(),
    });
    Some(Some(1 + n))
}

/// Decodes one type-3 packet; `false` when it has no meaning here.
/// `skip` is set to dwords after the packet to drop (`COND_EXEC`).
fn decode_packet(
    opcode: u8,
    b: &[u32],
    st: &mut Pm4State,
    mem: &dyn MemReader,
    out: &mut Decoded,
    depth: u32,
    skip: &mut usize,
) -> bool {
    let n = b.len();
    match opcode {
        PKT3_NOP | PKT3_CONTEXT_CONTROL | PKT3_PREAMBLE_CNTL => {}
        PKT3_ACQUIRE_MEM => out.ops.push(InlineOp::Wait),
        // The compute, vertex and pixel partial flushes.
        PKT3_EVENT_WRITE if n >= 1 && matches!(b[0] & 0x3f, 0x07 | 0x0f | 0x10) => {
            out.ops.push(InlineOp::Wait);
        }
        PKT3_WAIT_REG_MEM if n >= 6 && ((b[0] >> 4) & 1 == 0) => out.ops.push(InlineOp::Wait),
        PKT3_WAIT_REG_MEM if n >= 6 && ((b[0] >> 4) & 1 == 1) && b[4] == u32::MAX => {
            let cmp = match b[0] & 7 {
                0 => 7, // ALWAYS
                1 => 1, // LT
                2 => 3, // LE
                3 => 2, // EQ
                4 => 5, // NE
                5 => 6, // GE
                6 => 4, // GT
                _ => return false,
            };
            out.ops.push(InlineOp::WaitValue {
                va: addr48(b[1], b[2]),
                cmp,
                reference: u64::from(b[3]),
                wide: false,
            });
            out.ops.push(InlineOp::Wait);
        }
        PKT3_CLEAR_STATE => {
            st.clear_state();
            out.ops.push(InlineOp::Predication {
                va: 0,
                skip_if_zero: true,
            });
        }
        PKT3_NUM_INSTANCES => st.instances = b[0].max(1),
        PKT3_INDEX_TYPE => st.index_type = b[0] & 3,
        PKT3_INDEX_BASE if n >= 2 => st.index_base = addr(b[0], b[1]),
        PKT3_INDEX_BUFFER_SIZE => st.index_count = b[0],
        PKT3_SET_BASE if n >= 3 => {
            if b[0] & 0xf == 1 {
                st.indirect_base = addr(b[1], b[2]);
            }
        }
        PKT3_SET_SH_REG
        | PKT3_SET_SH_REG_INDEX
        | PKT3_SET_CONTEXT_REG
        | PKT3_SET_CONTEXT_REG_INDEX
        | PKT3_SET_UCONFIG_REG
        | PKT3_SET_CONFIG_REG
            if n >= 1 =>
        {
            let space = match opcode {
                PKT3_SET_SH_REG | PKT3_SET_SH_REG_INDEX => SH_BASE,
                PKT3_SET_CONTEXT_REG | PKT3_SET_CONTEXT_REG_INDEX => CONTEXT_BASE,
                PKT3_SET_UCONFIG_REG => UCONFIG_BASE,
                _ => CONFIG_BASE,
            };
            set_regs(st, space + (b[0] & 0xffff), &b[1..], out);
        }
        PKT3_LOAD_SH_REG | PKT3_LOAD_CONTEXT_REG | PKT3_LOAD_UCONFIG_REG if n >= 2 => {
            let space = match opcode {
                PKT3_LOAD_SH_REG => SH_BASE,
                PKT3_LOAD_CONTEXT_REG => CONTEXT_BASE,
                _ => UCONFIG_BASE,
            };
            let base_va = addr48(b[0], b[1]);
            // (register offset, count) pairs; the data sits at
            // `base + offset * 4` in memory.
            for pair in b[2..].chunks_exact(2) {
                let (off, count) = (pair[0] & 0xffff, (pair[1] & 0x3fff) as usize);
                let Some(vals) = mem.read(base_va + u64::from(off) * 4, count) else {
                    return false;
                };
                set_regs(st, space + off, &vals, out);
            }
        }
        PKT3_SET_PREDICATION if n >= 3 => {
            let op = (b[0] >> 16) & 7;
            let va = addr48(b[1], b[2]);
            out.ops.push(match op {
                0 => InlineOp::Predication {
                    va: 0,
                    skip_if_zero: true,
                },
                // BOOL64 / BOOL32: "draw visible" draws while the value is set.
                3 | 4 => InlineOp::Predication {
                    va,
                    skip_if_zero: b[0] & (1 << 8) != 0,
                },
                _ => return false, // occlusion / primitive-count results
            });
        }
        PKT3_DRAW_INDEX_AUTO if n >= 2 => out.ops.push(InlineOp::Draw {
            vertex_count: b[0],
            instance_count: st.instances,
        }),
        PKT3_DRAW_INDEX_2 if n >= 5 => out.ops.push(InlineOp::DrawIndexed {
            index_va: addr(b[1], b[2]),
            max_indices: b[0],
            index_type: st.index_type,
            index_count: b[3],
            first_index: 0,
            instance_count: st.instances,
        }),
        PKT3_DRAW_INDEX_OFFSET_2 if n >= 4 => out.ops.push(InlineOp::DrawIndexed {
            index_va: st.index_base,
            max_indices: b[0],
            index_type: st.index_type,
            index_count: b[2],
            first_index: b[1],
            instance_count: st.instances,
        }),
        PKT3_DRAW_INDIRECT | PKT3_DRAW_INDEX_INDIRECT if n >= 4 => {
            out.ops.push(InlineOp::DrawIndirect {
                args_va: st.indirect_base + u64::from(b[0]),
                indexed: opcode == PKT3_DRAW_INDEX_INDIRECT,
                index_va: st.index_base,
                max_indices: st.index_count,
                index_type: st.index_type,
            })
        }
        PKT3_DRAW_INDIRECT_MULTI | PKT3_DRAW_INDEX_INDIRECT_MULTI if n >= 8 => {
            let count_indirect = b[3] & (1 << 30) != 0;
            out.ops.push(InlineOp::DrawIndirectMulti {
                args_va: st.indirect_base + u64::from(b[0]),
                count_va: if count_indirect {
                    addr48(b[5], b[6])
                } else {
                    0
                },
                max_count: b[4],
                stride: b[7],
                indexed: opcode == PKT3_DRAW_INDEX_INDIRECT_MULTI,
                index_va: st.index_base,
                max_indices: st.index_count,
                index_type: st.index_type,
            });
        }
        PKT3_DISPATCH_DIRECT if n >= 4 => out.ops.push(InlineOp::Dispatch {
            x: b[0],
            y: b[1],
            z: b[2],
            is_thread_count: b[3] & 0x20 != 0,
        }),
        PKT3_DISPATCH_INDIRECT if n >= 2 => out.ops.push(InlineOp::DispatchIndirect {
            args_va: st.indirect_base + u64::from(b[0]),
        }),
        PKT3_DISPATCH_MESH_DIRECT if n >= 4 => out.ops.push(InlineOp::DispatchMesh {
            x: b[0],
            y: b[1],
            z: b[2],
        }),
        PKT3_DISPATCH_MESH_INDIRECT_MULTI if n >= 8 => {
            let count_indirect = b[3] & (1 << 30) != 0;
            out.ops.push(InlineOp::DispatchMeshIndirectMulti {
                args_va: st.indirect_base + u64::from(b[0]),
                count_va: if count_indirect {
                    addr48(b[5], b[6])
                } else {
                    0
                },
                max_count: b[4],
                stride: b[7],
            });
        }
        PKT3_WRITE_DATA if n >= 3 => {
            let dst_sel = (b[0] >> 8) & 0xf;
            // 2: TC_L2, 5: memory (both plain memory to Strata).
            if !matches!(dst_sel, 2 | 5) {
                return false;
            }
            out.ops.push(InlineOp::WriteMemory {
                va: addr48(b[1], b[2]),
                values: b[3..].to_vec(),
            });
        }
        PKT3_COPY_DATA if n >= 5 => {
            let src_sel = b[0] & 0xf;
            let dst_sel = (b[0] >> 8) & 0xf;
            let wide = b[0] & (1 << 16) != 0;
            if !matches!(dst_sel, 1 | 2 | 5) {
                return false;
            }
            let dst = addr48(b[3], b[4]);
            match src_sel {
                1 | 2 => out.ops.push(InlineOp::CopyMemory {
                    dst,
                    src: addr48(b[1], b[2]),
                    bytes: if wide { 8 } else { 4 },
                }),
                5 => out.ops.push(InlineOp::WriteMemory {
                    va: dst,
                    values: if wide { vec![b[1], b[2]] } else { vec![b[1]] },
                }),
                9 => out.ops.push(InlineOp::Timestamp { va: dst }),
                _ => return false,
            }
        }
        PKT3_DMA_DATA if n >= 6 => {
            let src_sel = (b[0] >> 29) & 3;
            let dst_sel = (b[0] >> 20) & 3;
            let bytes = u64::from(b[5] & 0x03ff_ffff);
            if dst_sel != 0 && dst_sel != 3 {
                return false;
            }
            let dst = addr(b[3], b[4]);
            match src_sel {
                0 | 3 => out.ops.push(InlineOp::CopyMemory {
                    dst,
                    src: addr(b[1], b[2]),
                    bytes,
                }),
                2 => out.ops.push(InlineOp::FillMemory {
                    va: dst,
                    bytes,
                    value: b[1],
                }),
                _ => return false,
            }
        }
        PKT3_RELEASE_MEM if n >= 6 => {
            let data_sel = (b[1] >> 29) & 7;
            let va = addr48(b[2], b[3]);
            match data_sel {
                0 => {} // no data: only the event
                1 => out.ops.push(InlineOp::WriteMemory {
                    va,
                    values: vec![b[4]],
                }),
                2 => out.ops.push(InlineOp::WriteMemory {
                    va,
                    values: vec![b[4], b[5]],
                }),
                3 => out.ops.push(InlineOp::Timestamp { va }),
                _ => return false,
            }
        }
        PKT3_INDIRECT_BUFFER | PKT3_INDIRECT_BUFFER_CONST if n >= 3 => {
            if depth >= 4 {
                return false;
            }
            let va = addr48(b[0], b[1]);
            let dwords = (b[2] & 0xf_ffff) as usize;
            let Some(ib) = mem.read(va, dwords) else {
                return false;
            };
            decode_into(&ib, st, mem, out, depth + 1);
        }
        PKT3_COND_EXEC if n >= 4 => {
            let Some(v) = mem.read(addr48(b[0], b[1]), 1) else {
                return false;
            };
            if v[0] == 0 {
                *skip = (b[3] & 0x3fff) as usize;
            }
        }
        _ => return false,
    }
    true
}

/// A PM4 type-3 header for `opcode` with `body` dwords.
pub fn pkt3(opcode: u8, body: usize) -> u32 {
    (3 << 30) | (((body as u32 - 1) & 0x3fff) << 16) | (u32::from(opcode) << 8)
}

/// Bytes per index for an `INDEX_TYPE` value.
pub fn index_size(index_type: u32) -> u64 {
    index_bytes(index_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(BTreeMap<u64, Vec<u32>>);

    impl MemReader for Fake {
        fn read(&self, va: u64, dwords: usize) -> Option<Vec<u32>> {
            let v = self.0.get(&va)?;
            (v.len() >= dwords).then(|| v[..dwords].to_vec())
        }
    }

    #[test]
    fn decodes_justified_pm4_packets_and_reports_the_rest() {
        let words = [
            pkt3(PKT3_NOP, 2),
            0,
            0,
            0x8000_0000, // type-2 filler
            pkt3(PKT3_NUM_INSTANCES, 1),
            4,
            pkt3(PKT3_DRAW_INDEX_AUTO, 2),
            3,
            2,
            pkt3(0x7d, 3), // an opcode with no meaning here
            0,
            0,
            0,
            pkt3(PKT3_DISPATCH_DIRECT, 4),
            64,
            1,
            1,
            0x21,
            pkt3(PKT3_DRAW_INDEX_AUTO, 2), // truncated: the title is mid-write
            6,
        ];
        let mut instances = 1;
        let d = decode_pm4(&words, &mut instances);
        assert_eq!(
            d.ops,
            [
                InlineOp::Draw {
                    vertex_count: 3,
                    instance_count: 4
                },
                InlineOp::Dispatch {
                    x: 64,
                    y: 1,
                    z: 1,
                    is_thread_count: true
                },
            ]
        );
        assert_eq!(d.unknown_opcodes, [0x7d]);
        assert_eq!(d.consumed, words.len() - 2);
    }

    #[test]
    fn reports_unimplemented_sync_without_stopping_the_stream() {
        let words = [
            pkt3(PKT3_WAIT_REG_MEM, 6),
            0,
            0,
            0,
            0,
            0,
            0,
            pkt3(PKT3_EVENT_WRITE, 1),
            0,
            pkt3(PKT3_DISPATCH_DIRECT, 4),
            1,
            1,
            1,
            0,
        ];
        let d = decode_pm4(&words, &mut 1);
        assert_eq!(d.consumed, words.len());
        // An event that is no partial flush stays undecoded.
        assert_eq!(d.undecoded, 1);
        assert_eq!(
            d.unknown_opcodes
                .iter()
                .copied()
                .map(packet_effect)
                .collect::<Vec<_>>(),
            ["event"]
        );
        assert!(matches!(
            d.ops.as_slice(),
            [
                InlineOp::Wait,
                InlineOp::Dispatch {
                    x: 1,
                    y: 1,
                    z: 1,
                    ..
                }
            ]
        ));
    }

    #[test]
    fn a_poll_of_a_register_is_a_wait() {
        let words = [
            pkt3(PKT3_WAIT_REG_MEM, 6),
            3, // mem_space=0 (register poll), func=EQ
            0x0000_2004,
            0,
            0,
            0x0000_0001,
            10,
        ];
        let d = decode_pm4(&words, &mut 1);
        assert_eq!(d.consumed, words.len());
        assert_eq!(d.undecoded, 0);
        assert_eq!(d.ops, [InlineOp::Wait]);
    }

    #[test]
    fn a_partial_flush_is_a_wait() {
        for event in [0x07, 0x0f, 0x10] {
            let d = decode_pm4(&[pkt3(PKT3_EVENT_WRITE, 1), event | 4 << 8], &mut 1);
            assert_eq!((d.ops, d.undecoded), (vec![InlineOp::Wait], 0));
        }
    }

    #[test]
    fn decodes_acquire_mem_and_memory_wait_reg_mem() {
        let words = [
            pkt3(PKT3_ACQUIRE_MEM, 6),
            0,
            0,
            0,
            0,
            0,
            0,
            pkt3(PKT3_WAIT_REG_MEM, 6),
            (1 << 4) | 3, // mem_space=1, func=EQ (3 -> D3D12 cmp 2)
            0x2000_0000,
            0x0000_0001,
            42,
            u32::MAX,
            10,
        ];
        let d = decode_pm4(&words, &mut 1);
        assert_eq!(d.consumed, words.len());
        assert_eq!(d.undecoded, 0);
        assert_eq!(
            d.ops,
            [
                InlineOp::Wait,
                InlineOp::WaitValue {
                    va: 0x0001_2000_0000,
                    cmp: 2,
                    reference: 42,
                    wide: false,
                },
                InlineOp::Wait,
            ]
        );
    }

    #[test]
    fn user_data_topology_indexed_and_indirect() {
        let mut st = Pm4State::new();
        let words = [
            pkt3(PKT3_SET_SH_REG, 3),
            0x240 + 2, // COMPUTE_USER_DATA_2..3
            0xaa,
            0xbb,
            pkt3(PKT3_SET_UCONFIG_REG, 2),
            0x242,
            0x6, // triangle strip
            pkt3(PKT3_INDEX_TYPE, 1),
            1,
            pkt3(PKT3_DRAW_INDEX_2, 5),
            300,
            0x1000,
            0x1,
            36,
            0,
            pkt3(PKT3_SET_BASE, 3),
            1,
            0x8000,
            0,
            pkt3(PKT3_DISPATCH_INDIRECT, 2),
            0x10,
            0,
        ];
        let d = decode_pm4_with(&words, &mut st, &NoMemory);
        assert_eq!(d.undecoded, 0);
        assert_eq!(
            d.ops,
            [
                InlineOp::UserData {
                    stage: ShaderStage::Compute,
                    offset_dw: 2,
                    values: vec![0xaa, 0xbb]
                },
                InlineOp::Topology(4),
                InlineOp::DrawIndexed {
                    index_va: 0x1_0000_1000,
                    max_indices: 300,
                    index_type: 1,
                    index_count: 36,
                    first_index: 0,
                    instance_count: 1
                },
                InlineOp::DispatchIndirect { args_va: 0x8010 },
            ]
        );
    }

    #[test]
    fn chains_indirect_buffers_and_honours_cond_exec() {
        let ib = vec![pkt3(PKT3_DRAW_INDEX_AUTO, 2), 9, 2];
        let mem = Fake(BTreeMap::from([
            (0x4000, ib),
            (0x5000, vec![0]),
            (0x5004, vec![1]),
        ]));
        let words = [
            pkt3(PKT3_INDIRECT_BUFFER, 3),
            0x4000,
            0,
            3,
            // false condition: the next 3 dwords are skipped
            pkt3(PKT3_COND_EXEC, 4),
            0x5000,
            0,
            0,
            3,
            pkt3(PKT3_DRAW_INDEX_AUTO, 2),
            1,
            2,
            pkt3(PKT3_RELEASE_MEM, 6),
            0,
            2 << 29,
            0x6000,
            0,
            7,
            8,
        ];
        let mut st = Pm4State::new();
        let d = decode_pm4_with(&words, &mut st, &mem);
        assert_eq!(
            d.ops,
            [
                InlineOp::Draw {
                    vertex_count: 9,
                    instance_count: 1
                },
                InlineOp::WriteMemory {
                    va: 0x6000,
                    values: vec![7, 8]
                },
            ]
        );
        assert_eq!(d.consumed, words.len());
    }

    #[test]
    fn decodes_d3d12x_records_with_a_root_signature() {
        let mut st = Pm4State::new();
        st.params = Some(vec![
            RecordParam::Constants,
            RecordParam::Descriptor,
            RecordParam::Table,
        ]);
        let pso = 0x1234_5678_9abcu64;
        let words = [
            PIPE_MARKER,
            0,
            pso as u32,
            (pso >> 32) as u32,
            0,
            0,
            0,
            // two constants at offset 3 of parameter 0
            PARAM_BASE | 3 << 2 | 1 << 16,
            10,
            11,
            PARAM_BASE | 1 << 10,
            0x1000,
            0x2,
            PARAM_BASE | 2 << 10,
            0x80,
            DISPATCH_RECORD,
            8,
            4,
            1,
        ];
        let d = decode_pm4_with(&words, &mut st, &NoMemory);
        assert_eq!(d.undecoded, 0, "{:?}", d.unknown_opcodes);
        assert_eq!(
            d.ops,
            [
                InlineOp::SetPipeline { pso },
                InlineOp::RootArg {
                    graphics: false,
                    index: 0,
                    kind: RecordParam::Constants,
                    offset_dw: 3,
                    values: vec![10, 11]
                },
                InlineOp::RootArg {
                    graphics: false,
                    index: 1,
                    kind: RecordParam::Descriptor,
                    offset_dw: 0,
                    values: vec![0x1000, 2]
                },
                InlineOp::RootArg {
                    graphics: false,
                    index: 2,
                    kind: RecordParam::Table,
                    offset_dw: 0,
                    values: vec![0x80]
                },
                InlineOp::Dispatch {
                    x: 8,
                    y: 4,
                    z: 1,
                    is_thread_count: false
                },
            ]
        );
        assert_eq!(d.consumed, words.len());
    }

    #[test]
    fn console_fields_cover_the_header_table_and_pipeline() {
        let f = ConsoleFields::default();
        f.set_graphics_param_header(3);
        assert_eq!(
            f.word(GRAPHICS_PARAM_HEADERS + 12).load(Ordering::Relaxed),
            PARAM_BASE | 3 << 10
        );
        f.set_param_header(5);
        assert_eq!(
            f.word(PARAM_HEADERS + 20).load(Ordering::Relaxed),
            PARAM_BASE | 5 << 10
        );
        f.set_current_pipeline(0xdead_beef_0000);
        assert_eq!(f.word(CURRENT_PIPELINE + 4).load(Ordering::Relaxed), 0xdead);
        const { assert!(GRAPHICS_PARAM_HEADERS + 4 * MAX_ROOT_PARAMS <= PARAM_HEADERS) };
        const { assert!(PARAM_HEADERS + 4 * MAX_ROOT_PARAMS <= CURRENT_PIPELINE) };
        const { assert!(CURRENT_PIPELINE + 32 <= CONSOLE_FIELDS_END) };
    }

    #[test]
    fn a_non_pm4_dword_stops_the_drain() {
        let mut instances = 1;
        let d = decode_pm4(&[0x4234_5678, pkt3(PKT3_NOP, 1), 0], &mut instances);
        assert!(d.ops.is_empty());
        assert_eq!((d.consumed, d.undecoded), (0, 1));
    }

    #[test]
    fn drains_incrementally_through_the_write_cursor() {
        let buf = InlineBuffer::new(64);
        let slots = InlineRecordSlots::default();
        buf.reset(&slots);
        let write = |words: &[u32]| unsafe {
            let p = slots.write_ptr.load(Ordering::Acquire);
            p.copy_from_nonoverlapping(words.as_ptr(), words.len());
            slots.write_ptr.store(p.add(words.len()), Ordering::Release);
        };
        write(&[pkt3(PKT3_DRAW_INDEX_AUTO, 2), 3, 2]);
        assert_eq!(buf.drain(&slots, &NoMemory, None, None, false).len(), 1);
        assert!(
            buf.drain(&slots, &NoMemory, None, None, false).is_empty(),
            "nothing new"
        );
        write(&[pkt3(PKT3_DISPATCH_DIRECT, 4), 1, 1, 1, 1]);
        assert_eq!(buf.drain(&slots, &NoMemory, None, None, false).len(), 1);
        buf.reset(&slots);
        assert_eq!(slots.written(), 0);
    }

    #[test]
    fn decodes_graphics_root_arg_records_when_graphics_root_is_active() {
        let mut st = Pm4State::new();
        st.params = Some(vec![RecordParam::Table]);
        st.graphics_params = Some(vec![
            RecordParam::Constants,
            RecordParam::Descriptor,
            RecordParam::Table,
        ]);
        st.graphics_active = true;
        let words = [
            PARAM_BASE | 2 << 2 | 1 << 16, // param 0: 2 constants at offset 2
            0x11,
            0x22,
            PARAM_BASE | 1 << 10, // param 1: descriptor
            0x4000,
            0x3,
            PARAM_BASE | 2 << 10, // param 2: table
            0x90,
        ];
        let d = decode_pm4_with(&words, &mut st, &NoMemory);
        assert_eq!(d.undecoded, 0);
        assert_eq!(
            d.ops,
            [
                InlineOp::RootArg {
                    graphics: true,
                    index: 0,
                    kind: RecordParam::Constants,
                    offset_dw: 2,
                    values: vec![0x11, 0x22],
                },
                InlineOp::RootArg {
                    graphics: true,
                    index: 1,
                    kind: RecordParam::Descriptor,
                    offset_dw: 0,
                    values: vec![0x4000, 0x3],
                },
                InlineOp::RootArg {
                    graphics: true,
                    index: 2,
                    kind: RecordParam::Table,
                    offset_dw: 0,
                    values: vec![0x90],
                },
            ]
        );
    }

    #[test]
    fn decodes_rdna2_multi_indirect_mesh_and_indexed_reg_packets() {
        let mut st = Pm4State::new();
        let words = [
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
            1 << 30, // count_indirect_enable
            16,
            0x30_0000,
            0,
            20,
            pkt3(PKT3_DRAW_INDEX_INDIRECT_MULTI, 8),
            0x80,
            0,
            0,
            0, // no count_indirect_enable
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
            (3 << 28) | (0x0C + 1), // SPI_SHADER_USER_DATA_PS_1
            0xDEAD_BEEF,
            pkt3(PKT3_SET_CONTEXT_REG_INDEX, 2),
            (3 << 28) | 0x10,
            0xCAFE_BABE,
        ];
        let d = decode_pm4_with(&words, &mut st, &NoMemory);
        assert_eq!(d.undecoded, 0, "{:?}", d.unknown_opcodes);
        assert_eq!(d.consumed, words.len());
        assert_eq!(
            d.ops,
            [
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
            ]
        );
        assert_eq!(st.regs.get(&(CONTEXT_BASE + 0x10)), Some(&0xCAFE_BABE));
    }

    #[test]
    fn clear_state_resets_pm4_state_and_predication() {
        let mut st = Pm4State::new();
        let words = [
            pkt3(PKT3_NUM_INSTANCES, 1),
            7,
            pkt3(PKT3_INDEX_TYPE, 1),
            1,
            pkt3(PKT3_INDEX_BASE, 2),
            0x5000,
            0,
            pkt3(PKT3_INDEX_BUFFER_SIZE, 1),
            100,
            pkt3(PKT3_SET_BASE, 3),
            1,
            0x9000,
            0,
            pkt3(PKT3_SET_CONTEXT_REG, 2),
            0x20,
            0x1234,
            pkt3(PKT3_CLEAR_STATE, 1),
            0,
            pkt3(PKT3_DRAW_INDEX_AUTO, 2),
            3,
            2,
        ];
        let d = decode_pm4_with(&words, &mut st, &NoMemory);
        assert_eq!(d.undecoded, 0);
        assert_eq!(st.instances, 1);
        assert_eq!(st.index_type, 0);
        assert_eq!(st.index_base, 0);
        assert_eq!(st.index_count, 0);
        assert_eq!(st.indirect_base, 0);
        assert!(st.regs.is_empty());
        assert_eq!(
            d.ops,
            [
                InlineOp::Predication {
                    va: 0,
                    skip_if_zero: true,
                },
                InlineOp::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                },
            ]
        );
    }

    #[test]
    fn tracks_inline_buffer_overflow_cleanly() {
        let buf = InlineBuffer::new(4);
        let slots = InlineRecordSlots::default();
        buf.reset(&slots);
        assert!(!slots.overflowed());
        assert_eq!(slots.overflow_bytes(), 0);
        assert!(!buf.overflowed());

        let start = slots.buf_start.load(Ordering::Acquire);
        // Simulate a write cursor advancing 2 dwords (8 bytes) past buf_end.
        slots
            .write_ptr
            .store(start.wrapping_add(6), Ordering::Release);
        assert!(slots.overflowed());
        assert_eq!(slots.overflow_bytes(), 8);
        assert_eq!(slots.written(), 4);

        let _ = buf.drain(&slots, &NoMemory, None, None, false);
        assert!(buf.overflowed());
        assert_eq!(buf.overflow_bytes(), 8);

        buf.reset(&slots);
        assert!(!slots.overflowed());
        assert!(!buf.overflowed());
        assert_eq!(buf.overflow_bytes(), 0);
    }
}
