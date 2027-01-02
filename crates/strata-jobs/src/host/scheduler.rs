//! Work in pieces. The title's own workers keep their own scheduler, so a job's
//! pieces run one after another on the thread that asks.

pub(crate) fn fan(pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    (0..pieces).for_each(body);
}

pub(crate) fn offer(pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    (0..pieces).for_each(body);
}

pub(crate) fn lend(pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    (0..pieces).for_each(body);
}

/// Threads a job's pieces can have.
pub(crate) fn hands() -> u32 {
    1
}
