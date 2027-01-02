mod batches;
mod ranges;

use super::{body, fan};
use crate::patching::replace::ReplaceError;

pub(super) fn install() -> Result<(), ReplaceError> {
    ranges::install()?;
    batches::install()
}
