//! Finds the draw behind a metal that has no colour (`STRATA_DRAW_CAPTURE`).
//!
//! A cell's steel toilet came out black in runs G308 and G309: its surface was
//! whole and marked as metal, but both its colour and its reflectance were 0, so
//! no light could show on it. The passes of the light cannot say why; the draw
//! that made the surface can. Every few seconds the finished surfaces are looked
//! over for such a patch. If there is one, a pixel in it is read after each draw
//! of the next frame, and the draw that left it so is saved with its textures.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Between looks, and before the first.
const EVERY: Duration = Duration::from_secs(5);
/// Draws saved in a run.
const SAVES: usize = 4;
/// Frames a pixel is followed for before the next look.
const FRAMES: u32 = 2;
/// The least texels of such a patch worth following.
const LEAST: usize = 1500;

/// The surfaces a draw fills: colour, reflectance and kind, by address (targets
/// 0, 2 and 3 of the title's deferred draws).
pub(crate) type Surfaces = [u64; 3];

#[derive(Default)]
struct Watch {
    surfaces: Option<Surfaces>,
    looked: Option<Instant>,
    /// The pixel followed, the kind it last had, and frames left.
    follow: Option<([u32; 2], [u8; 4], u32)>,
    saved: usize,
}

static WATCH: Mutex<Option<Watch>> = Mutex::new(None);
/// Whether a pixel is followed: asked at every draw.
static FOLLOWING: AtomicBool = AtomicBool::new(false);

fn none(texel: &[u8]) -> bool {
    texel[..3] == [0, 0, 0]
}

/// The middle of the widest run of colourless metal in the pictures (4 bytes a
/// texel, `width` a row), if there is enough of it.
fn patch(colour: &[u8], reflects: &[u8], kind: &[u8], width: usize) -> Option<[u32; 2]> {
    let texels = colour.len().min(reflects.len()).min(kind.len()) / 4;
    let (mut count, mut run, mut widest) = (0usize, 0usize, (0usize, 0usize));
    for i in 0..texels {
        if i % width == 0 {
            run = 0;
        }
        let t = 4 * i..4 * i + 4;
        if none(&colour[t.clone()]) && none(&reflects[t.clone()]) && !none(&kind[t]) {
            count += 1;
            run += 1;
            if run > widest.0 {
                widest = (run, i - run / 2);
            }
        } else {
            run = 0;
        }
    }
    let at = widest.1;
    (count >= LEAST).then(|| [(at % width) as u32, (at / width) as u32])
}

/// Notes the surfaces a deferred draw fills.
pub(crate) fn fills(surfaces: Surfaces) {
    let mut g = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_default().surfaces = Some(surfaces);
}

/// Whether those are the surfaces noted last.
pub(crate) fn known(surfaces: Surfaces) -> bool {
    let g = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().is_some_and(|w| w.surfaces == Some(surfaces))
}

pub(crate) fn following() -> bool {
    FOLLOWING.load(Ordering::Relaxed)
}

/// The surfaces are finished (the search for reflections reads them): looks for
/// a patch if it is time. `read` gives a whole surface and its width.
pub(crate) fn finished(read: impl Fn(u64) -> Option<(Vec<u8>, u32)>) {
    let mut g = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let w = g.get_or_insert_default();
    if let Some((_, _, left)) = &mut w.follow {
        *left -= 1;
        if *left > 0 {
            return;
        }
        w.follow = None;
        FOLLOWING.store(false, Ordering::Relaxed);
    }
    if w.saved >= SAVES || w.looked.is_some_and(|t| t.elapsed() < EVERY) {
        return;
    }
    let first = w.looked.replace(Instant::now()).is_none();
    let Some(s) = w.surfaces.filter(|_| !first) else {
        return;
    };
    let (Some((colour, width)), Some((reflects, _)), Some((kind, _))) =
        (read(s[0]), read(s[1]), read(s[2]))
    else {
        return;
    };
    if let Some(at) = patch(&colour, &reflects, &kind, width as usize) {
        crate::crash::log_line(&format!("colourless metal: at {at:?}, following it"));
        w.follow = Some((at, [0; 4], FRAMES));
        FOLLOWING.store(true, Ordering::Relaxed);
    }
}

/// A draw filled `surfaces`: the folder to save it to if it made the followed
/// pixel colourless metal. `texel` reads one of a surface.
pub(crate) fn drew(
    spirv_hash: u64,
    surfaces: Surfaces,
    texel: impl Fn(u64, [u32; 2]) -> Option<[u8; 4]>,
) -> Option<PathBuf> {
    let folder = crate::draw_capture::folder()?;
    let mut g = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let w = g.as_mut()?;
    let (at, was, _) = w.follow.as_mut()?;
    // Most draws miss the pixel: one read tells.
    let kind = texel(surfaces[2], *at)?;
    if kind == *was {
        return None;
    }
    *was = kind;
    if none(&kind)
        || !none(&texel(surfaces[1], *at)?)
        || !none(&texel(surfaces[0], *at)?)
        || w.saved >= SAVES
    {
        return None;
    }
    let n = w.saved;
    w.saved += 1;
    Some(folder.join(format!("metal{n}-{spirv_hash:016x}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_patch_is_colourless_metal_and_not_the_sky() {
        let (w, h) = (100usize, 60usize);
        let mut colour = vec![9u8; w * h * 4];
        let (mut reflects, mut kind) = (colour.clone(), colour.clone());
        // The sky: nothing drawn at all.
        for i in 0..w * 10 * 4 {
            (colour[i], reflects[i], kind[i]) = (0, 0, 0);
        }
        assert_eq!(patch(&colour, &reflects, &kind, w), None);
        // The toilet: 40 wide from x 50, 40 rows from y 15.
        for y in 15..55 {
            for x in 50..90 {
                let t = 4 * (y * w + x);
                colour[t..t + 3].fill(0);
                reflects[t..t + 3].fill(0);
                kind[t + 2] = 202;
            }
        }
        let [x, y] = patch(&colour, &reflects, &kind, w).unwrap();
        assert!((60..80).contains(&x) && (15..55).contains(&y), "{x} {y}");
        // A metal that does reflect is as it should be.
        reflects.fill(255);
        assert_eq!(patch(&colour, &reflects, &kind, w), None);
    }
}
