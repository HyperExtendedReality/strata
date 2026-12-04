//! Runs the unit tests embedded in `build.rs` (Cargo never runs a build
//! script's own `#[cfg(test)]` module).

#[path = "../build.rs"]
#[allow(dead_code)]
mod build_script;
