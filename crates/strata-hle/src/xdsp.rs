//! XDsp stream lifecycle and synchronous convolution command execution.
//!
//! The packed activation layout and command shape are based on observed
//! compatibility-layer ABI evidence. Unsupported transforms fail explicitly.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_OUTOFMEMORY: i32 = 0x8007_000eu32 as i32;
const XDSP_E_NOT_ALL_HANDLES_DEACTIVATED: i32 = 0x8ac8_10a4u32 as i32;
const MAX_IR_FLOATS: usize = 256 * 1024;

#[repr(C, packed)]
struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}
#[repr(C)]
struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}
#[repr(C)]
struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    first_failed: AtomicU32,
    result: AtomicI32,
}
struct Connection {
    max_streams: usize,
    max_channels: u32,
    ir_seconds: u32,
}
struct Stream {
    owner: usize,
    frames: usize,
    planar: bool,
    last: u32,
    status: Box<Status>,
    convolvers: Vec<crate::dsp::UniformPartitionedOverlapAddConvolver>,
}
#[derive(Default)]
struct Registry {
    next: usize,
    connections: HashMap<usize, Connection>,
    streams: HashMap<usize, Stream>,
}
fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(Registry {
            next: 1,
            ..Registry::default()
        })
    })
}
fn next_handle(reg: &mut Registry) -> Option<usize> {
    let next = reg.next.checked_add(1)?;
    let id = reg.next;
    reg.next = next;
    Some(id)
}
unsafe extern "system" fn connect(
    base: *mut c_void,
    length: u32,
    ir_seconds: u32,
    streams: u32,
    channels: u32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        out.write(std::ptr::null_mut());
    }
    if base.is_null()
        || !(0x1_0000..=0x1f40_0000).contains(&length)
        || ir_seconds > 0x80
        || streams == 0
        || streams > 0x100
        || channels == 0
        || channels > 2
    {
        return E_INVALIDARG;
    }
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    // The hardware permits at most eight clients and 128 aggregate IR seconds.
    if reg.connections.len() >= 8
        || reg.connections.values().map(|c| c.ir_seconds).sum::<u32>() + ir_seconds > 128
    {
        return E_OUTOFMEMORY;
    }
    if reg.connections.try_reserve(1).is_err() {
        return E_OUTOFMEMORY;
    }
    let Some(id) = next_handle(&mut reg) else {
        return E_OUTOFMEMORY;
    };
    reg.connections.insert(
        id,
        Connection {
            max_streams: streams as usize,
            max_channels: channels,
            ir_seconds,
        },
    );
    unsafe {
        out.write(id as *mut c_void);
    }
    0
}
unsafe extern "system" fn disconnect(handle: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    let id = handle as usize;
    if !reg.connections.contains_key(&id) {
        return E_INVALIDARG;
    }
    if reg.streams.values().any(|stream| stream.owner == id) {
        return XDSP_E_NOT_ALL_HANDLES_DEACTIVATED;
    }
    reg.connections.remove(&id);
    0
}
unsafe extern "system" fn activate(
    handle: *mut c_void,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut c_void,
) -> i32 {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    unsafe {
        status.write(std::ptr::null());
        stream.write(std::ptr::null_mut());
    }
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // Packed ABI fields are copied without creating unaligned references.
    let (kind, options, frames, channels, count, ir) = unsafe {
        (
            std::ptr::addr_of!((*desc).kind).read_unaligned(),
            std::ptr::addr_of!((*desc).options).read_unaligned(),
            std::ptr::addr_of!((*desc).frames).read_unaligned(),
            std::ptr::addr_of!((*desc).channels).read_unaligned(),
            std::ptr::addr_of!((*desc).ir_floats).read_unaligned() as usize,
            std::ptr::addr_of!((*desc).ir).read_unaligned(),
        )
    };
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    let owner = handle as usize;
    let Some(conn) = reg.connections.get(&owner) else {
        return E_INVALIDARG;
    };
    if reg.streams.values().filter(|s| s.owner == owner).count() >= conn.max_streams {
        return E_OUTOFMEMORY;
    }
    // Nonzero option bits and other transform kinds need independent ABI evidence.
    if kind == 1 && conn.ir_seconds == 0 {
        return E_INVALIDARG;
    }
    if kind != 1 || options & !0x0a != 0 {
        eprintln!(
            "[strata] XDspActivate: unsupported DSP configuration kind={kind:#x} options={options:#x} frames={frames} channels={channels}"
        );
        return E_NOTIMPL;
    }
    if channels == 0
        || channels > conn.max_channels
        || !matches!(frames, 512 | 1024)
        || (channels != 2 && options & 0x0a != 0)
    {
        return E_INVALIDARG;
    }
    if ir.is_null()
        || count == 0
        || count > MAX_IR_FLOATS
        || !(ir as usize).is_multiple_of(std::mem::align_of::<f32>())
    {
        return E_INVALIDARG;
    }
    let nch = channels as usize;
    let response_channels = if options & 0x08 != 0 { 2 } else { 1 };
    let Some(total) = count
        .checked_mul(response_channels)
        .filter(|&n| n <= MAX_IR_FLOATS)
    else {
        return E_INVALIDARG;
    };
    let raw = unsafe { std::slice::from_raw_parts(ir, total) };
    let analysis = crate::audio::analyse_ir(raw, response_channels, frames as usize);
    let response_taps: Vec<Vec<f32>> = match analysis.layout {
        Some(crate::audio::ConvolutionLayout::Blocks) => {
            let Some(recovered) =
                crate::audio::blocks_to_samples(raw, response_channels, frames as usize)
            else {
                return E_INVALIDARG;
            };
            let per_channel = recovered.samples.len() / response_channels;
            if per_channel == 0 || recovered.samples.len() % response_channels != 0 {
                return E_INVALIDARG;
            }
            recovered
                .samples
                .chunks_exact(per_channel)
                .map(|c| c.to_vec())
                .collect()
        }
        Some(crate::audio::ConvolutionLayout::Samples { .. }) => {
            raw.chunks_exact(count).map(|c| c.to_vec()).collect()
        }
        None => return E_NOTIMPL,
    };
    let channel_taps: Vec<&[f32]> = (0..nch)
        .map(|channel| response_taps[channel % response_channels].as_slice())
        .collect();
    if reg.streams.try_reserve(1).is_err() {
        return E_OUTOFMEMORY;
    }
    let Some(id) = next_handle(&mut reg) else {
        return E_OUTOFMEMORY;
    };
    let entry = Stream {
        owner,
        frames: frames as usize,
        planar: options & 0x02 != 0,
        last: 0,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            first_failed: AtomicU32::new(0),
            result: AtomicI32::new(0),
        }),
        convolvers: channel_taps
            .iter()
            .map(|taps| {
                crate::dsp::UniformPartitionedOverlapAddConvolver::new(taps, frames as usize)
            })
            .collect(),
    };
    let status_ptr: *const Status = &*entry.status;
    reg.streams.insert(id, entry);
    unsafe {
        status.write(status_ptr);
        stream.write(id as *mut c_void);
    }
    0
}
unsafe extern "system" fn deactivate(stream: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    if reg.streams.remove(&(stream as usize)).is_some() {
        0
    } else {
        E_INVALIDARG
    }
}
unsafe extern "system" fn submit(
    handle: *mut c_void,
    command: *const Command,
    ticket: *mut u32,
) -> i32 {
    if command.is_null() {
        return E_INVALIDARG;
    }
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    let Some(stream) = reg.streams.get_mut(&(handle as usize)) else {
        return E_INVALIDARG;
    };
    let cmd = unsafe { command.read_unaligned() };
    if cmd.input.is_null()
        || cmd.output.is_null()
        || !(cmd.input as usize).is_multiple_of(4)
        || !(cmd.output as usize).is_multiple_of(4)
        || !cmd.gains.iter().all(|x| x.is_finite())
    {
        return E_INVALIDARG;
    }
    // Copy before writing to support overlapping input and output buffers.
    let channels = stream.convolvers.len();
    let sample_count = stream.frames * channels;
    let input = unsafe { std::slice::from_raw_parts(cmd.input, sample_count) }.to_vec();
    let mut output = vec![0.0; sample_count];
    let next = stream.last.wrapping_add(1);
    stream.last = next;
    stream.status.submitted.store(next, Ordering::Release);
    let mut channel_input = vec![0.0; stream.frames];
    let mut channel_output = vec![0.0; stream.frames];
    for (channel, convolver) in stream.convolvers.iter_mut().enumerate() {
        for frame in 0..stream.frames {
            channel_input[frame] = input[if stream.planar {
                channel * stream.frames + frame
            } else {
                frame * channels + channel
            }];
        }
        convolver.process_block(&channel_input, &mut channel_output);
        for frame in 0..stream.frames {
            let gain =
                cmd.gains[0] + (cmd.gains[1] - cmd.gains[0]) * frame as f32 / stream.frames as f32;
            let index = if stream.planar {
                channel * stream.frames + frame
            } else {
                frame * channels + channel
            };
            output[index] = channel_output[frame] * gain;
        }
    }
    unsafe {
        std::ptr::copy_nonoverlapping(output.as_ptr(), cmd.output, sample_count);
    }
    stream.status.result.store(0, Ordering::Relaxed);
    stream.status.completed.store(next, Ordering::Release);
    if !ticket.is_null() {
        unsafe {
            ticket.write(next);
        }
    }
    0
}
pub(crate) fn resolve(dll: &str, symbol: &str) -> Option<usize> {
    if dll != "chad.dll" {
        return None;
    }
    Some(match symbol {
        "XDspConnectWithMaximumStreamLimit" => connect as *const () as usize,
        "XDspDisconnect" => disconnect as *const () as usize,
        "XDspActivate" => activate as *const () as usize,
        "XDspDeactivate" => deactivate as *const () as usize,
        "XDspSubmitCommand" => submit as *const () as usize,
        _ => return None,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn convolution_commands_publish_output_and_sequence() {
        unsafe {
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    1,
                    1,
                    1,
                    &mut conn
                ),
                0
            );
            let ir = [0.5f32, 0.25];
            let desc = StreamDesc {
                kind: 1,
                options: 0,
                frames: 1024,
                channels: 1,
                ir_floats: 2,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(activate(conn, &desc, &mut status, &mut stream), 0);
            let mut input = vec![0.0f32; 1024];
            input[0] = 1.0;
            input[1023] = 1.0;
            let mut out = vec![0.0f32; 1024];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: out.as_mut_ptr(),
                reserved: 0,
            };
            let mut seq = 0;
            assert_eq!(submit(stream, &cmd, &mut seq), 0);
            assert_eq!(seq, 1);
            assert_eq!((*status).completed.load(Ordering::Acquire), 1);
            assert!((out[0] - 0.5).abs() < 0.0001);
            assert!((out[1] - 0.25).abs() < 0.0001);
            input.fill(0.0);
            assert_eq!(submit(stream, &cmd, &mut seq), 0);
            assert_eq!(seq, 2);
            assert_eq!((*status).completed.load(Ordering::Acquire), 2);
            assert!((out[0] - 0.25).abs() < 0.0001);
            assert_eq!(deactivate(stream), 0);
            assert_eq!(submit(stream, &cmd, &mut seq), E_INVALIDARG);
            assert_eq!(disconnect(conn), 0);
        }
    }
    #[test]
    fn stereo_512_convolution_keeps_channels_independent() {
        unsafe {
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    1,
                    2,
                    2,
                    &mut conn
                ),
                0
            );
            let ir = [0.5f32, 0.125, 0.25, 0.75];
            let desc = StreamDesc {
                kind: 1,
                options: 8,
                frames: 512,
                channels: 2,
                ir_floats: 2,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(activate(conn, &desc, &mut status, &mut stream), 0);
            let mut input = vec![0.0; 1024];
            input[0] = 1.0;
            input[1] = 2.0;
            let mut out = vec![0.0; 1024];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(submit(stream, &cmd, std::ptr::null_mut()), 0);
            for (actual, expected) in out.iter().zip([0.5, 0.5, 0.125, 1.5]) {
                assert!((actual - expected).abs() < 0.0001, "{actual} != {expected}");
            }
            assert_eq!((*status).completed.load(Ordering::Acquire), 1);
            assert_eq!(deactivate(stream), 0);
            assert_eq!(disconnect(conn), 0);
        }
    }

    #[test]
    fn stereo_planar_uses_shared_response() {
        unsafe {
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    1,
                    1,
                    2,
                    &mut conn
                ),
                0
            );
            let ir = [0.5f32, 0.25];
            let desc = StreamDesc {
                kind: 1,
                options: 2,
                frames: 512,
                channels: 2,
                ir_floats: 2,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(activate(conn, &desc, &mut status, &mut stream), 0);
            let mut input = vec![0.0f32; 1024];
            input[0] = 1.0;
            input[512] = 2.0;
            let mut out = vec![0.0f32; 1024];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(submit(stream, &cmd, std::ptr::null_mut()), 0);
            for (index, expected) in [(0, 0.5), (1, 0.25), (512, 1.0), (513, 0.5)] {
                assert!((out[index] - expected).abs() < 0.0001, "{}", out[index]);
            }
            assert_eq!(deactivate(stream), 0);
            assert_eq!(disconnect(conn), 0);
        }
    }

    #[test]
    fn console_frequency_blocks_recover_unit_impulse() {
        unsafe {
            let frames = 1024usize;
            let mut ir = vec![0.0f32; frames * 2 * 3];
            for bin in 0..frames {
                ir[2 * bin] = if bin % 2 == 0 { 1.0 } else { -1.0 };
                ir[frames * 2 + 2 * bin] = 1.0;
            }
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    1,
                    1,
                    1,
                    &mut conn
                ),
                0
            );
            let desc = StreamDesc {
                kind: 1,
                options: 0,
                frames: frames as u32,
                channels: 1,
                ir_floats: ir.len() as u32,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(activate(conn, &desc, &mut status, &mut stream), 0);
            let mut input = vec![0.0; frames];
            input[0] = 0.75;
            let mut out = vec![0.0; frames];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(submit(stream, &cmd, std::ptr::null_mut()), 0);
            assert!((out[0] - 0.75).abs() < 0.001, "{}", out[0]);
            assert!(out[1..].iter().all(|x| x.abs() < 0.001));
            assert_eq!(deactivate(stream), 0);
            assert_eq!(disconnect(conn), 0);
        }
    }

    #[test]
    fn disconnect_requires_deactivated_streams() {
        unsafe {
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    1,
                    1,
                    1,
                    &mut conn
                ),
                0
            );
            let ir = [1.0f32];
            let desc = StreamDesc {
                kind: 1,
                options: 0,
                frames: 512,
                channels: 1,
                ir_floats: 1,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(activate(conn, &desc, &mut status, &mut stream), 0);
            assert_eq!(disconnect(conn), XDSP_E_NOT_ALL_HANDLES_DEACTIVATED);
            assert_eq!(deactivate(stream), 0);
            assert_eq!(disconnect(conn), 0);
        }
    }

    #[test]
    fn zero_ir_budget_cannot_activate_convolution() {
        unsafe {
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    0,
                    1,
                    1,
                    &mut conn
                ),
                0
            );
            let ir = [1.0f32];
            let desc = StreamDesc {
                kind: 1,
                options: 0,
                frames: 1024,
                channels: 1,
                ir_floats: 1,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(
                activate(conn, &desc, &mut status, &mut stream),
                E_INVALIDARG
            );
            assert!(status.is_null());
            assert!(stream.is_null());
            assert_eq!(disconnect(conn), 0);
        }
    }

    #[test]
    fn unsupported_format_does_not_create_stream() {
        unsafe {
            let mut conn = std::ptr::null_mut();
            assert_eq!(
                connect(
                    std::ptr::dangling_mut::<c_void>(),
                    0x10000,
                    1,
                    1,
                    1,
                    &mut conn
                ),
                0
            );
            let ir = [1.0];
            let desc = StreamDesc {
                kind: 2,
                options: 0,
                frames: 1024,
                channels: 1,
                ir_floats: 1,
                ir: ir.as_ptr(),
            };
            let mut status = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(activate(conn, &desc, &mut status, &mut stream), E_NOTIMPL);
            assert!(stream.is_null());
            assert!(status.is_null());
            assert_eq!(disconnect(conn), 0);
        }
    }
}
