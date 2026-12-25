//! A colour target written as sRGB and read back through a UNORM T# must show
//! the written bytes, not the decoded ones. In run G286 the copy of a
//! character's baked skin read the sRGB image and wrote linear values, which
//! the material then decoded again: black skin.

use std::sync::{Arc, Mutex};

use strata_gpu::images::ImageShape;
use strata_gpu::runner::ComputeRunner;
use strata_gpu::texture::{TRAILER_MAGIC, TRAILER_SRGB, TextureCache};
use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
use strata_shader::resource::ImageDim;

#[test]
fn a_unorm_read_of_an_owed_srgb_target_gets_the_raw_bytes() {
    let Ok(runner) = ComputeRunner::new() else {
        return;
    };
    let mut d = ImageDescriptor::decode([0; 8]);
    (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, 56);
    d.kind = ImageKind::Tex2D;
    d.depth = 1;
    d.base_address = 0x10_0000;
    d.select = [Select::X, Select::Y, Select::Z, Select::W];
    let unorm = d.encode();
    let mut target = unorm;
    target[5] = TRAILER_MAGIC | TRAILER_SRGB;

    let mem = Arc::new(Mutex::new(vec![0u8; 0x1_0000]));
    let (r, w) = (mem.clone(), mem.clone());
    let read = move |_: u64, len: usize| Some(r.lock().unwrap()[..len].to_vec());
    let write = move |_: u64, b: &[u8]| {
        w.lock().unwrap()[..b.len()].copy_from_slice(b);
        true
    };
    let (r2, w2) = (read.clone(), write.clone());
    let mut cache = TextureCache::new();
    cache.defer_write_backs(
        Arc::new(move |_, a, n| r2(a, n)),
        Arc::new(move |_, a, b| w2(a, b)),
    );
    let half = 0.2f32.to_bits();
    cache
        .clear(
            &runner,
            target,
            None,
            [half, half, half, half],
            1.0,
            0,
            &write,
            &read,
        )
        .unwrap();
    assert_eq!(cache.late_write_back_count(), 1);

    let view = cache.texture(&runner, unorm, false, &read).unwrap();
    let written = cache.image(&target).unwrap();
    assert_eq!(written.shape, ImageShape::D2 { layers: 1 });
    assert_ne!(
        Some(view),
        written.view_for(ImageDim::D2),
        "the sRGB view decodes what was written"
    );
    assert_eq!(
        written.twin.as_ref().and_then(|t| t.view_for(ImageDim::D2)),
        Some(view),
        "the same texels seen as UNORM"
    );
    cache.destroy(&runner);
}

#[test]
fn a_store_through_the_owed_target_is_what_a_later_read_sees() {
    let Ok(runner) = ComputeRunner::new() else {
        return;
    };
    let mut d = ImageDescriptor::decode([0; 8]);
    (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, 56);
    d.kind = ImageKind::Tex2D;
    d.depth = 1;
    d.base_address = 0x10_0000;
    d.select = [Select::X, Select::Y, Select::Z, Select::W];
    let unorm = d.encode();
    let mut target = unorm;
    target[5] = TRAILER_MAGIC | TRAILER_SRGB;

    let mem = Arc::new(Mutex::new(vec![0u8; 0x1_0000]));
    let (r, w) = (mem.clone(), mem.clone());
    let read = move |_: u64, len: usize| Some(r.lock().unwrap()[..len].to_vec());
    let write = move |_: u64, b: &[u8]| {
        w.lock().unwrap()[..b.len()].copy_from_slice(b);
        true
    };
    let (r2, w2) = (read.clone(), write.clone());
    let mut cache = TextureCache::new();
    cache.defer_write_backs(
        Arc::new(move |_, a, n| r2(a, n)),
        Arc::new(move |_, a, b| w2(a, b)),
    );
    // The UNORM T#'s own image, written first.
    cache.texture(&runner, unorm, true, &read).unwrap();
    cache
        .write_back_later(&runner, unorm, None, &write, &read)
        .unwrap();
    // Then the target over it, then a store through the UNORM T# again (the
    // decoration dilate): it goes into the target's texels.
    let half = 0.2f32.to_bits();
    cache
        .clear(
            &runner,
            target,
            None,
            [half, half, half, half],
            1.0,
            0,
            &write,
            &read,
        )
        .unwrap();

    cache.texture(&runner, unorm, true, &read).unwrap();
    cache
        .write_back_later(&runner, unorm, None, &write, &read)
        .unwrap();
    let view = cache.texture(&runner, unorm, false, &read).unwrap();
    let written = cache.image(&target).unwrap();
    assert_eq!(written.shape, ImageShape::D2 { layers: 1 });
    assert_ne!(
        Some(view),
        written.view_for(ImageDim::D2),
        "the sRGB view decodes what was written"
    );
    assert_eq!(
        written.twin.as_ref().and_then(|t| t.view_for(ImageDim::D2)),
        Some(view),
        "the same texels seen as UNORM"
    );
    cache.destroy(&runner);
}
