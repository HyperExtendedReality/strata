//! One of the title's recursive locks and its two functions. GPL-3.0-or-later.

#[derive(Clone, Copy, Debug)]
pub(super) struct TitleLock {
    pub object: usize,
    pub take: usize,
    pub give: usize,
}

impl TitleLock {
    /// Runs `inside` with the lock held.
    ///
    /// # Safety
    /// The three addresses are those of the verified, running title.
    pub unsafe fn hold<R>(&self, inside: impl FnOnce() -> R) -> R {
        // SAFETY: `void(lock)` both, the pair the title itself uses.
        let (take, give) = unsafe {
            (
                std::mem::transmute::<usize, extern "system" fn(usize)>(self.take),
                std::mem::transmute::<usize, extern "system" fn(usize)>(self.give),
            )
        };
        take(self.object);
        let result = inside();
        give(self.object);
        result
    }
}
