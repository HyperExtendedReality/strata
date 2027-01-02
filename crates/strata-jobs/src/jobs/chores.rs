mod decals;
mod heap;
mod pace;
mod pending;
mod tracks;

use crate::patching::replace::ReplaceError;

pub(super) fn install() -> Result<(), ReplaceError> {
    decals::install()?;
    heap::install()?;
    tracks::install()?;
    pending::install()
}
