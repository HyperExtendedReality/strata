mod casts;
mod curves;
mod mounts;
mod overlaps;
mod replays;
mod slots;
mod tags;
mod waits;
mod walk;

pub(super) fn install() {
    if !is_x86_feature_detected!("fma") {
        return;
    }
    casts::install();
    curves::install();
    mounts::install();
    overlaps::install();
    replays::install();
    slots::install();
    tags::install();
    waits::install();
    walk::install();
}
