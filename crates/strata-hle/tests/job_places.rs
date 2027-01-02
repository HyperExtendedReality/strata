//! The native jobs against the title as Strata loads it, with
//! Strata's own fixes and the engine changes in place. Nothing of the title runs.
#![cfg(windows)]

use std::sync::atomic::Ordering::Relaxed;

#[test]
#[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE pointing at the retail image"]
fn native_jobs_fit_the_loaded_title() {
    let path = std::env::var_os("STRATA_TITLE_OPT_TEST_IMAGE").expect("retail image path");
    let options = strata_hle::title::LoadOptions {
        unimplemented: Default::default(),
        search_dir: None,
        mounts: Vec::new(),
        title_data_root: None,
        crash_reporter: None,
    };
    let title = match strata_hle::title::load_title(path.as_ref(), &options) {
        Ok(title) => title,
        Err(e) => panic!("{e}"),
    };
    strata_hle::title_fixes::apply(title.main.base(), title.main.image.size);
    assert_eq!(strata_hle::title_fixes::JOBS_LEFT_OUT.load(Relaxed), 0);
}
