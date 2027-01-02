mod exact;
mod lights;
mod marks;
mod order;
mod rules;
mod twin;

use crate::patching::replace::ReplaceError;

pub(super) fn install() -> Result<(), ReplaceError> {
    order::install()?;
    marks::install()?;
    rules::install()?;
    lights::install()
}
