//! Watches on pages the title writes to. The runtime has its own, which a job
//! must not share, so none is given and the jobs that ask look everything up.

use std::convert::Infallible;

pub struct Own(Infallible);

impl Own {
    pub fn new(_at: usize, _len: usize) -> Option<Self> {
        None
    }

    /// Adds the pages written since the last call.
    pub fn drain(&self, _pages: &mut Vec<usize>) -> bool {
        match self.0 {}
    }
}
