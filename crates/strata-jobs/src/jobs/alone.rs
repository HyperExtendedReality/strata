pub(super) mod masks;
mod paint;
pub(super) mod slack;
mod tail;

use super::image;
use crate::patching::replace::{Call, ReplaceError};

fn calls(name: &'static str, calls: &[(usize, usize, usize)]) -> Vec<Call<'static>> {
    calls
        .iter()
        .map(|&(at, target, with)| image::call(name, at, target, with))
        .collect()
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        masks::install();
    }
    slack::install();
    tail::install()?;
    paint::install()
}
