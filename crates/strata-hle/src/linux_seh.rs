//! Native PE32+ `.pdata` (`RUNTIME_FUNCTION`) and `UNWIND_INFO` x64 stack unwinder.
//!
//! Enables Windows x64 C++ SEH/VEH stack walking (`RtlVirtualUnwind`) on Linux
//! without relying on the Windows kernel loader.

use std::sync::{OnceLock, RwLock};

/// `RUNTIME_FUNCTION` entry from a PE32+ `.pdata` directory.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin_address: u32,
    pub end_address: u32,
    pub unwind_info_address: u32,
}

/// Decoded x64 `UNWIND_INFO` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindInfoHeader {
    pub version: u8,
    pub flags: u8,
    pub prolog_size: u8,
    pub count_of_codes: u8,
    pub frame_register: u8,
    pub frame_offset: u8,
}

/// x64 `UNWIND_OP_CODES`.
pub const UWOP_PUSH_NONVOL: u8 = 0;
pub const UWOP_ALLOC_LARGE: u8 = 1;
pub const UWOP_ALLOC_SMALL: u8 = 2;
pub const UWOP_SET_FPREG: u8 = 3;
pub const UWOP_SAVE_NONVOL: u8 = 4;
pub const UWOP_SAVE_NONVOL_FAR: u8 = 5;
pub const UWOP_SAVE_XMM128: u8 = 8;
pub const UWOP_SAVE_XMM128_FAR: u8 = 9;
pub const UWOP_PUSH_MACHFRAME: u8 = 10;

/// Minimal x64 register context for `unwind_step`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnwindContext {
    pub rip: u64,
    pub rsp: u64,
    pub gprs: [u64; 16],
}

struct RegisteredImage {
    image_base: u64,
    image_end: u64,
    functions: Vec<RuntimeFunction>,
}

static PDATA_REGISTRY: OnceLock<RwLock<Vec<RegisteredImage>>> = OnceLock::new();

fn registry() -> &'static RwLock<Vec<RegisteredImage>> {
    PDATA_REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

/// Registers a sorted `.pdata` function table for an image mapped at `[image_base, image_end)`.
pub fn register_pdata(image_base: u64, image_size: u64, mut functions: Vec<RuntimeFunction>) {
    functions.sort_unstable_by_key(|f| f.begin_address);
    let mut reg = registry().write().unwrap_or_else(|e| e.into_inner());
    reg.retain(|img| img.image_base != image_base);
    reg.push(RegisteredImage {
        image_base,
        image_end: image_base.saturating_add(image_size),
        functions,
    });
}

/// Looks up the `RuntimeFunction` covering `rip`, returning `(image_base, RuntimeFunction)`.
pub fn lookup_function(rip: u64) -> Option<(u64, RuntimeFunction)> {
    let reg = registry().read().unwrap_or_else(|e| e.into_inner());
    for img in reg.iter() {
        if rip < img.image_base || rip >= img.image_end {
            continue;
        }
        let rva = (rip - img.image_base) as u32;
        let idx = img.functions.partition_point(|f| f.begin_address <= rva);
        if idx > 0 {
            let f = img.functions[idx - 1];
            if rva >= f.begin_address && rva < f.end_address {
                return Some((img.image_base, f));
            }
        }
    }
    None
}

/// Parses an `UNWIND_INFO` header from raw bytes.
pub fn parse_unwind_header(bytes: &[u8]) -> Option<UnwindInfoHeader> {
    if bytes.len() < 4 {
        return None;
    }
    Some(UnwindInfoHeader {
        version: bytes[0] & 0x07,
        flags: bytes[0] >> 3,
        prolog_size: bytes[1],
        count_of_codes: bytes[2],
        frame_register: bytes[3] & 0x0f,
        frame_offset: bytes[3] >> 4,
    })
}

/// Performs one `RtlVirtualUnwind`-equivalent step over `unwind_bytes` using
/// `read_u64(addr)` to read saved registers and the return address from the stack.
pub fn unwind_step(
    ctx: &mut UnwindContext,
    prolog_offset: u8,
    unwind_bytes: &[u8],
    mut read_u64: impl FnMut(u64) -> Option<u64>,
) -> bool {
    let Some(hdr) = parse_unwind_header(unwind_bytes) else {
        return false;
    };
    let code_bytes = hdr.count_of_codes as usize * 2;
    if unwind_bytes.len() < 4 + code_bytes {
        return false;
    }
    let codes = &unwind_bytes[4..4 + code_bytes];
    let mut i = 0usize;
    while i < hdr.count_of_codes as usize {
        let off = codes[i * 2];
        let op_info = codes[i * 2 + 1];
        let op = op_info & 0x0f;
        let info = op_info >> 4;
        let apply = prolog_offset >= off;
        match op {
            UWOP_PUSH_NONVOL => {
                if apply {
                    if let Some(val) = read_u64(ctx.rsp) {
                        ctx.gprs[info as usize] = val;
                    }
                    ctx.rsp = ctx.rsp.wrapping_add(8);
                }
                i += 1;
            }
            UWOP_ALLOC_SMALL => {
                if apply {
                    ctx.rsp = ctx.rsp.wrapping_add(u64::from(info) * 8 + 8);
                }
                i += 1;
            }
            UWOP_ALLOC_LARGE => {
                let extra_slots = if info == 0 { 1 } else { 2 };
                if i + extra_slots >= hdr.count_of_codes as usize {
                    return false;
                }
                if apply {
                    let alloc = if info == 0 {
                        u64::from(u16::from_le_bytes([
                            codes[(i + 1) * 2],
                            codes[(i + 1) * 2 + 1],
                        ])) * 8
                    } else {
                        u64::from(u32::from_le_bytes([
                            codes[(i + 1) * 2],
                            codes[(i + 1) * 2 + 1],
                            codes[(i + 2) * 2],
                            codes[(i + 2) * 2 + 1],
                        ]))
                    };
                    ctx.rsp = ctx.rsp.wrapping_add(alloc);
                }
                i += 1 + extra_slots;
            }
            UWOP_SET_FPREG => {
                if apply && hdr.frame_register != 0 {
                    ctx.rsp = ctx.gprs[hdr.frame_register as usize]
                        .wrapping_sub(u64::from(hdr.frame_offset) * 16);
                }
                i += 1;
            }
            UWOP_SAVE_NONVOL => {
                if i + 1 >= hdr.count_of_codes as usize {
                    return false;
                }
                if apply {
                    let scaled = u64::from(u16::from_le_bytes([
                        codes[(i + 1) * 2],
                        codes[(i + 1) * 2 + 1],
                    ])) * 8;
                    if let Some(val) = read_u64(ctx.rsp.wrapping_add(scaled)) {
                        ctx.gprs[info as usize] = val;
                    }
                }
                i += 2;
            }
            UWOP_SAVE_NONVOL_FAR => {
                if i + 2 >= hdr.count_of_codes as usize {
                    return false;
                }
                if apply {
                    let off32 = u64::from(u32::from_le_bytes([
                        codes[(i + 1) * 2],
                        codes[(i + 1) * 2 + 1],
                        codes[(i + 2) * 2],
                        codes[(i + 2) * 2 + 1],
                    ]));
                    if let Some(val) = read_u64(ctx.rsp.wrapping_add(off32)) {
                        ctx.gprs[info as usize] = val;
                    }
                }
                i += 3;
            }
            UWOP_SAVE_XMM128 => i += 2,
            UWOP_SAVE_XMM128_FAR => i += 3,
            UWOP_PUSH_MACHFRAME => {
                if apply {
                    let delta = if info == 0 { 40 } else { 48 };
                    ctx.rsp = ctx.rsp.wrapping_add(delta);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(ret_rip) = read_u64(ctx.rsp) else {
        return false;
    };
    ctx.rip = ret_rip;
    ctx.rsp = ctx.rsp.wrapping_add(8);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdata_lookup_and_synthetic_prolog_unwind() {
        let base = 0x1_4000_0000u64;
        register_pdata(
            base,
            0x10_0000,
            vec![RuntimeFunction {
                begin_address: 0x1000,
                end_address: 0x1080,
                unwind_info_address: 0x2000,
            }],
        );
        let (found_base, rf) = lookup_function(base + 0x1020).unwrap();
        assert_eq!(found_base, base);
        assert_eq!(rf.begin_address, 0x1000);
        assert!(lookup_function(base + 0x2000).is_none());

        // Synthetic prolog: push rbx (reg 3) at off 2, sub rsp, 0x28 (info=4 => 40B) at off 6.
        let unwind_bytes = [
            1u8, // version=1, flags=0
            6,   // prolog_size=6
            2,   // count_of_codes=2
            0,   // no frame reg
            6,   // off=6
            (4 << 4) | UWOP_ALLOC_SMALL,
            2, // off=2
            (3 << 4) | UWOP_PUSH_NONVOL,
        ];
        // Fake stack: 40B local alloc, then saved rbx, then return address.
        let mut stack = [0u64; 8];
        stack[5] = 0xDEAD_BEEF_1234_5678; // saved rbx at rsp+40
        stack[6] = 0x1_4000_9999; // return rip at rsp+48
        let stack_base = 0x7000_0000u64;
        let mut ctx = UnwindContext {
            rip: base + 0x1020,
            rsp: stack_base,
            gprs: [0; 16],
        };
        let ok = unwind_step(&mut ctx, 6, &unwind_bytes, |addr| {
            let idx = ((addr - stack_base) / 8) as usize;
            stack.get(idx).copied()
        });
        assert!(ok);
        assert_eq!(ctx.gprs[3], 0xDEAD_BEEF_1234_5678);
        assert_eq!(ctx.rip, 0x1_4000_9999);
        assert_eq!(ctx.rsp, stack_base + 56);
    }
}
