mod boxes;
mod conditions;
mod fades;
mod groups;
mod late_helper;
mod lots;
mod marks;
mod models;
mod pose;
mod roots;
mod trees;
mod view;

pub(super) use lots::{ahead, displaced, lot};
pub(super) use marks::listed;

use crate::patching::replace::ReplaceError;

pub(super) fn install() -> Result<(), ReplaceError> {
    fades::install()?;
    pose::install()?;
    roots::install()?;
    trees::install()?;
    marks::install()?;
    boxes::install()?;
    models::install();
    lots::install();
    conditions::install();
    late_helper::install();
    groups::install()
}
