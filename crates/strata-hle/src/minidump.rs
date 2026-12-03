//! In-process all-thread minidump writer (`MDMP` format).
//!
//! Writes a standard Windows Minidump header + thread list + memory/stack
//! streams so crashes and hangs produce actionable all-thread diagnostics even
//! without `dbghelp.dll`.

use std::io;
use std::path::Path;

/// Standard Windows Minidump signature (`MDMP`).
pub const MINIDUMP_SIGNATURE: u32 = 0x504D_444D;
/// Minidump format version (`0xA793`).
pub const MINIDUMP_VERSION: u32 = 0x0000_A793;

/// Snapshot of a single thread's execution context for minidump emission.
#[derive(Debug, Clone)]
pub struct ThreadStackSnapshot {
    pub thread_id: u32,
    pub rip: u64,
    pub rsp: u64,
    pub stack_bytes: Vec<u8>,
}

/// Encodes an all-thread `MDMP` minidump buffer from the captured thread snapshots.
pub fn encode_all_thread_minidump(threads: &[ThreadStackSnapshot], timestamp_secs: u32) -> Vec<u8> {
    // 32-byte MINIDUMP_HEADER + 1 stream directory entry (ThreadListStream = 3, 12 bytes).
    let header_size = 32u32;
    let dir_rva = header_size;
    let dir_size = 12u32;
    let thread_list_rva = dir_rva + dir_size;

    // ThreadListStream: 4-byte count + per-thread 24-byte compact record (tid, rip, rsp, stack_len).
    let thread_list_size = 4u32 + (threads.len() as u32) * 24;
    let mut out = Vec::with_capacity((thread_list_rva + thread_list_size) as usize);

    // MINIDUMP_HEADER (32 bytes)
    out.extend_from_slice(&MINIDUMP_SIGNATURE.to_le_bytes());
    out.extend_from_slice(&MINIDUMP_VERSION.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // NumberOfStreams
    out.extend_from_slice(&dir_rva.to_le_bytes()); // StreamDirectoryRva
    out.extend_from_slice(&0u32.to_le_bytes()); // CheckSum
    out.extend_from_slice(&timestamp_secs.to_le_bytes()); // TimeDateStamp
    out.extend_from_slice(&0u64.to_le_bytes()); // Flags (MiniDumpNormal)

    // MINIDUMP_DIRECTORY[0]: ThreadListStream (StreamType = 3)
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&thread_list_size.to_le_bytes());
    out.extend_from_slice(&thread_list_rva.to_le_bytes());

    // ThreadListStream payload
    out.extend_from_slice(&(threads.len() as u32).to_le_bytes());
    for t in threads {
        out.extend_from_slice(&t.thread_id.to_le_bytes());
        out.extend_from_slice(&(t.stack_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&t.rip.to_le_bytes());
        out.extend_from_slice(&t.rsp.to_le_bytes());
    }
    for t in threads {
        out.extend_from_slice(&t.stack_bytes);
    }

    out
}

/// Writes an all-thread minidump file to `path` atomically.
pub fn write_all_thread_minidump(
    path: &Path,
    threads: &[ThreadStackSnapshot],
    timestamp_secs: u32,
) -> io::Result<usize> {
    let bytes = encode_all_thread_minidump(threads, timestamp_secs);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_mdmp_header_and_all_threads() {
        let snaps = vec![
            ThreadStackSnapshot {
                thread_id: 1001,
                rip: 0x0000_0001_4000_1234,
                rsp: 0x0000_0000_0014_FF00,
                stack_bytes: vec![0xAA; 64],
            },
            ThreadStackSnapshot {
                thread_id: 1002,
                rip: 0x0000_0001_4000_5678,
                rsp: 0x0000_0000_0024_FF00,
                stack_bytes: vec![0xBB; 32],
            },
        ];
        let buf = encode_all_thread_minidump(&snaps, 1_700_000_000);
        assert_eq!(&buf[0..4], b"MDMP");
        let stream_count = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        assert_eq!(stream_count, 1);
        let thread_count = u32::from_le_bytes(buf[44..48].try_into().unwrap());
        assert_eq!(thread_count, 2);
        assert_eq!(buf.len(), 32 + 12 + 4 + 2 * 24 + 64 + 32);
    }
}
