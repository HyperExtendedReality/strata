//! Graceful fetch-buffer OOM fallback (`fetchmem.rs`).
//!
//! On low-RAM PCs, yields and falls back to smaller chunked fetch buffers
//! instead of aborting/terminating when a large staging allocation fails.

/// Outcome of a graceful fetch-buffer allocation attempt.
#[derive(Debug, PartialEq, Eq)]
pub enum FetchAllocOutcome {
    /// Allocated the full requested size.
    Full(Vec<u8>),
    /// Fell back to a smaller chunked buffer after OOM pressure.
    Degraded { buffer: Vec<u8>, chunk_count: usize },
    /// Completely exhausted even at minimum chunk size.
    Exhausted,
}

/// Allocates a fetch buffer with graceful halving fallback on low-RAM systems.
pub fn alloc_fetch_buffer_graceful(
    requested_bytes: usize,
    min_chunk_bytes: usize,
) -> FetchAllocOutcome {
    alloc_fetch_buffer_with_cap(requested_bytes, min_chunk_bytes, usize::MAX)
}

/// Allocates a fetch buffer with graceful halving fallback, rejecting any single
/// allocation larger than `max_single_alloc_bytes`.
pub fn alloc_fetch_buffer_with_cap(
    requested_bytes: usize,
    min_chunk_bytes: usize,
    max_single_alloc_bytes: usize,
) -> FetchAllocOutcome {
    let min_chunk = min_chunk_bytes.max(4096);
    if requested_bytes == 0 {
        return FetchAllocOutcome::Full(Vec::new());
    }
    if requested_bytes <= max_single_alloc_bytes {
        let mut buf = Vec::new();
        if buf.try_reserve_exact(requested_bytes).is_ok() {
            buf.resize(requested_bytes, 0);
            return FetchAllocOutcome::Full(buf);
        }
    }

    let mut candidate = (requested_bytes / 2).max(min_chunk);
    while candidate >= min_chunk {
        if candidate <= max_single_alloc_bytes {
            let mut fallback = Vec::new();
            if fallback.try_reserve_exact(candidate).is_ok() {
                fallback.resize(candidate, 0);
                let chunks = requested_bytes.div_ceil(candidate);
                return FetchAllocOutcome::Degraded {
                    buffer: fallback,
                    chunk_count: chunks,
                };
            }
        }
        if candidate == min_chunk {
            break;
        }
        candidate = (candidate / 2).max(min_chunk);
    }
    FetchAllocOutcome::Exhausted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_full_buffer_when_memory_available() {
        match alloc_fetch_buffer_graceful(65_536, 4096) {
            FetchAllocOutcome::Full(b) => assert_eq!(b.len(), 65_536),
            other => panic!("expected Full, got {other:?}"),
        }
    }

    #[test]
    fn degrades_or_exhausts_gracefully_without_panicking() {
        match alloc_fetch_buffer_with_cap(65_536, 4096, 16_384) {
            FetchAllocOutcome::Degraded {
                buffer,
                chunk_count,
            } => {
                assert_eq!(buffer.len(), 16_384);
                assert_eq!(chunk_count, 4);
            }
            other => panic!("expected Degraded, got {other:?}"),
        }
        assert_eq!(
            alloc_fetch_buffer_with_cap(65_536, 4096, 2048),
            FetchAllocOutcome::Exhausted
        );
    }
}
