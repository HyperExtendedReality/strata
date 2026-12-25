//! Saves the title's final composite draw with everything it reads, so that
//! the pass can be run again offline (`STRATA_DRAW_CAPTURE=<folder>`).
//!
//! A few times a run, each in its own folder `<n>`: `draw.txt` (program, user
//! data, every image with its T# and file), `mem-<address>.bin` (what each
//! user-data pointer points at, and each buffer those tables describe) and
//! `img-<address>-<format>.bin` (each image's levels one after another, all
//! slices of each, tightly packed).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use strata_gpu::images::GpuImage;
use strata_gpu::runner::ComputeRunner;

/// Seconds after the first such draw at which one is saved.
/// (run G293: blown out at 144 and 159 s, 50 and 65 s after the first draw,
/// right at 172 s).
const AT: [u64; 3] = [50, 65, 80];
/// Bytes saved of each table user data points at: the title's table of global
/// descriptors reaches past 0x1640. A shorter one is read up to [`TABLE_MIN`].
const TABLE: usize = 0x1800;
const TABLE_MIN: usize = 0x800;
/// Most bytes saved of one buffer: a bit per pixel of 1280x720 is 0x1_c200
/// (the under-skin blur's lists of the skin).
const BUFFER: usize = 0x2_0000;

/// One image the draw reads or writes.
pub(crate) struct Image {
    pub what: String,
    pub words: [u32; 8],
}

fn folder() -> Option<&'static Path> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            crate::envx::var_os("STRATA_DRAW_CAPTURE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

/// Whether `name` (`group:Name_hash`) is the title's final composite, and not
/// `PS_CompositeIndirectDrawBlend`, which draws into the scene before it.
fn is_composite(name: &str) -> bool {
    name.rsplit(':')
        .next()
        .is_some_and(|n| n.starts_with("PS_Composite") && !n.contains("IndirectDraw"))
}

/// The folder to save this draw to, if one is due.
pub(crate) fn due(spirv_hash: u64) -> Option<PathBuf> {
    let folder = folder()?;
    static STATE: Mutex<(Option<Instant>, usize)> = Mutex::new((None, 0));
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let at = *AT.get(state.1)?;
    if !is_composite(&crate::cull_first::name_of_spirv(spirv_hash)?) {
        return None;
    }
    let first = *state.0.get_or_insert_with(Instant::now);
    if first.elapsed().as_secs() < at {
        return None;
    }
    state.1 += 1;
    Some(folder.join(state.1.to_string()))
}

/// Seconds after the first screen-probe resolve at which the light it left is
/// saved, with the passes that read it. A save is about 4 GB: the four of run
/// G288 nearly filled the disk. The first is for the orange sky over the night
/// street (about 307 s into run G294), the second for the room
/// where a character's face is black (about 490 s into run G291).
const LIGHT_AT: [u64; 2] = [133, 390];
/// Different passes saved each time, the resolve among them.
const LIGHT_PASSES: usize = 3;

#[derive(Default)]
struct Light {
    first: Option<Instant>,
    /// Saves begun.
    round: usize,
    /// The light's addresses, and the programs saved this time.
    lights: Vec<u64>,
    saved: Vec<u64>,
    /// When the save began, and the [`is_followed`] programs saved in it.
    began: Option<Instant>,
    followed: Vec<u64>,
    /// Draws of characters saved in it ([`is_character`]).
    characters: usize,
    /// What the pass that lays the fog over the scene wrote, and how many
    /// passes writing there after it were saved ([`Light::over`]).
    scene: Vec<u64>,
    overs: usize,
    /// Dispatches of the scene's blur saved in it ([`is_blur`]).
    blurs: usize,
}

/// Dispatches saved in each save that blur the scene: one program makes every
/// level, and the last was one huge blue everywhere (run G288).
const BLURS: usize = 24;

fn is_blur(name: &str) -> bool {
    name.contains("DiffusionHierarchy")
}

/// Programs saved in each save that write into the scene after the fog: one
/// adds 154 to the blue of sky pixels (run G287).
const OVERS: usize = 32;

/// Draws of characters saved with each light, whatever their program: one
/// program draws faces, arms and clothes, and a face alone was black (G285).
const CHARACTERS: usize = 24;
/// Bakes saved a run ([`crate::cull_first::bakes`], and what dilates and
/// copies a character's decorations).
const BAKES: usize = 8;
/// Seconds after the first light from which bakes are saved: the eight of run
/// G291 all went to shirts of the first scene, and the character whose skin
/// comes late (black at 698 s, right at 718 s in run G289) is seen long after.
const BAKES_AT: u64 = 300;

/// Whether `name` draws a character into the G-buffer.
fn is_character(name: &str) -> bool {
    name.contains("PS_DeferredPed")
}

fn is_character_bake(name: &str) -> bool {
    name.contains("PS_BakeDecorations") || name.contains("CS_Decoration")
}

/// How long after a save began the passes that follow it are saved, and how
/// many: one or two frames' worth. Saving itself does not count ([`save`]): in
/// run G276 four passes took the twelve seconds, and skin was never saved.
const FOLLOW_SECONDS: u64 = 12;
const FOLLOW_PASSES: usize = 96;

/// The passes saved whatever they read: what makes the shadow masks, lights
/// skin and turns that light into the picture, draws decals and foliage into
/// the G-buffer, makes the sky, puts the clouds and fog over the scene, and
/// scales the picture up (its blue came out speckled in run G286).
fn is_followed(name: &str) -> bool {
    let n = name.trim_start_matches(|c: char| !c.is_ascii_alphabetic());
    n.contains("subsurfacescatter:")
        || n.contains("SSSResolve")
        || n.contains("shadowmask:CS_") && !n.contains("TraceShadowRays")
        || n.contains("ShadowMask")
        || n.contains("TL_PS_") && n.contains("PBR_MATERIAL_SKIN")
        || n.contains("vfx_proj_decal_vbuffer:")
        || n.contains("PropFoliageDeferred")
        || n.contains("CS_ReconstructRaymarch")
        || n.contains("CS_ApplyCombinedDeferred")
        || n.contains("sky_scattering:")
        || n.contains("CS_SkyMain")
        || n.contains("CS_TAA2_Resolve")
        || n.contains("sr_tracing:")
        || n.contains("sr_denoising:")
        || n.contains("combined_reflections:")
}

/// Whether `name` makes the sun's shadow mask: the depth ranges, the tile
/// classes and lists, and what draws the tiles.
fn is_sun_shadow(name: &str) -> bool {
    name.contains("cascadeshadows")
}

/// When the sun shadow passes are saved, in seconds after the first light, and
/// for how long. They have a time of their own: the scenes of [`LIGHT_AT`]
/// have no sun, and in run G291 not one of them was saved. The yard, whose
/// tiles near the camera came out wrong, is on screen then.
const SUN_AT: u64 = 318;
const SUN_SECONDS: u64 = 12;

/// The sun shadow passes saved so far.
#[derive(Default)]
struct Sun {
    began: Option<Instant>,
    /// What saving took, which does not count.
    spent: Duration,
    saved: Vec<u64>,
}

impl Sun {
    /// Whether `spirv_hash`, a sun shadow pass `at` seconds after the first
    /// light, is to be saved: each program once.
    fn due(&mut self, spirv_hash: u64, at: u64) -> bool {
        if at < SUN_AT || self.saved.contains(&spirv_hash) {
            return false;
        }
        let began = *self.began.get_or_insert_with(Instant::now);
        if began.elapsed().saturating_sub(self.spent).as_secs() >= SUN_SECONDS {
            return false;
        }
        self.saved.push(spirv_hash);
        true
    }
}

static SUN: Mutex<Option<Sun>> = Mutex::new(None);

impl Light {
    /// A resolve left its light at `base`, `at` seconds after the first:
    /// whether a save begins with it.
    fn left(&mut self, spirv_hash: u64, base: u64, at: u64) -> bool {
        if LIGHT_AT.get(self.round).is_none_or(|&due| at < due) {
            return false;
        }
        self.round += 1;
        self.lights = vec![base];
        self.saved = vec![spirv_hash];
        self.began = Some(Instant::now());
        self.followed.clear();
        self.characters = 0;
        self.scene.clear();
        self.overs = 0;
        self.blurs = 0;
        true
    }

    /// `spent` went on saving: the passes that follow get it back.
    fn saving(&mut self, spent: Duration) {
        self.began = self.began.map(|b| b + spent);
    }

    /// Whether `spirv_hash`, which reads `bases`, is to be saved too.
    fn read(&mut self, spirv_hash: u64, bases: &mut dyn FnMut() -> Vec<u64>) -> bool {
        if self.lights.is_empty()
            || self.saved.len() >= LIGHT_PASSES
            || self.saved.contains(&spirv_hash)
            || !bases().iter().any(|b| self.lights.contains(b))
        {
            return false;
        }
        self.saved.push(spirv_hash);
        true
    }
}

impl Light {
    /// Whether `spirv_hash` is to be saved as one of the [`is_followed`]
    /// passes, `since` seconds after the save began.
    fn follow(&mut self, spirv_hash: u64, since: u64, followed: impl FnOnce() -> bool) -> bool {
        if since >= FOLLOW_SECONDS
            || self.followed.len() >= FOLLOW_PASSES
            || self.followed.contains(&spirv_hash)
            || self.saved.contains(&spirv_hash)
            || !followed()
        {
            return false;
        }
        self.followed.push(spirv_hash);
        true
    }

    /// Whether `spirv_hash`, which writes `writes`, is to be saved as one that
    /// writes into the scene after the fog.
    fn over(&mut self, spirv_hash: u64, since: u64, writes: impl FnOnce() -> Vec<u64>) -> bool {
        if self.scene.is_empty()
            || since >= FOLLOW_SECONDS
            || self.overs >= OVERS
            || self.followed.contains(&spirv_hash)
            || self.saved.contains(&spirv_hash)
            || !writes().iter().any(|w| self.scene.contains(w))
        {
            return false;
        }
        self.overs += 1;
        self.followed.push(spirv_hash);
        true
    }
}

/// The folder to save this draw or dispatch to if it is one of the passes
/// that follow a save of the light ([`is_followed`]), or writes into the
/// scene after the fog; `writes` lists the addresses of the images it writes.
pub(crate) fn follows(spirv_hash: u64, writes: impl Fn() -> Vec<u64>) -> Option<PathBuf> {
    let folder = folder()?;
    let name = crate::cull_first::name_of_spirv(spirv_hash);
    let is = |what: fn(&str) -> bool| name.as_deref().is_some_and(what);
    if is(is_character_bake) {
        // Each bake is told: when a character's skin is made, next to when it
        // is first drawn.
        const TOLD: usize = 400;
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        static BAKED: AtomicUsize = AtomicUsize::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < TOLD {
            let into = writes();
            let name = name.as_deref().unwrap_or_default();
            crate::crash::log_line(&format!("character bake: {name} into {into:x?}"));
        }
        let first = LIGHT.lock().unwrap_or_else(|e| e.into_inner());
        let since = first.as_ref()?.first?.elapsed().as_secs();
        if since < BAKES_AT {
            return None;
        }
        let n = BAKED.fetch_add(1, Ordering::Relaxed);
        return (n < BAKES).then(|| folder.join(format!("bake{n}-{spirv_hash:016x}")));
    }
    let mut g = LIGHT.lock().unwrap_or_else(|e| e.into_inner());
    let light = g.as_mut()?;
    if is(is_sun_shadow) {
        let at = light.first?.elapsed().as_secs();
        let mut sun = SUN.lock().unwrap_or_else(|e| e.into_inner());
        let due = sun.get_or_insert_default().due(spirv_hash, at);
        return due.then(|| folder.join(format!("sun-{spirv_hash:016x}")));
    }
    let since = light.began?.elapsed().as_secs();
    if is(is_character) {
        light.characters += 1;
        let n = light.characters;
        let due = n <= CHARACTERS && since < FOLLOW_SECONDS;
        let round = light.round;
        return due.then(|| folder.join(format!("light{round}-ped{n}-{spirv_hash:016x}")));
    }
    if is(is_blur) {
        light.blurs += 1;
        let (n, round) = (light.blurs, light.round);
        let due = n <= BLURS && since < FOLLOW_SECONDS;
        return due.then(|| folder.join(format!("light{round}-blur{n}-{spirv_hash:016x}")));
    }
    if since < FOLLOW_SECONDS && is(|n| n.contains("CS_ApplyCombinedDeferred")) {
        light.scene = writes();
    }
    let due = light.follow(spirv_hash, since, || is(is_followed))
        || light.over(spirv_hash, since, &writes);
    due.then(|| light_folder(spirv_hash, light)).flatten()
}

static LIGHT: Mutex<Option<Light>> = Mutex::new(None);

fn light_folder(spirv_hash: u64, light: &Light) -> Option<PathBuf> {
    Some(folder()?.join(format!("light{}-{spirv_hash:016x}", light.round)))
}

/// The screen-probe resolve `spirv_hash` left its light at `base`: the
/// folder to save it to, if one is due.
pub(crate) fn light_left(spirv_hash: u64, base: u64) -> Option<PathBuf> {
    folder()?;
    let mut g = LIGHT.lock().unwrap_or_else(|e| e.into_inner());
    let light = g.get_or_insert_default();
    let at = light.first.get_or_insert_with(Instant::now).elapsed();
    light
        .left(spirv_hash, base, at.as_secs())
        .then(|| light_folder(spirv_hash, light))
        .flatten()
}

/// The folder to save a pass to that reads the light, if one is due;
/// `bases` lists the addresses of its images, asked only while saving.
pub(crate) fn light_read(spirv_hash: u64, mut bases: impl FnMut() -> Vec<u64>) -> Option<PathBuf> {
    folder()?;
    let mut g = LIGHT.lock().unwrap_or_else(|e| e.into_inner());
    let light = g.as_mut()?;
    light
        .read(spirv_hash, &mut bases)
        .then(|| light_folder(spirv_hash, light))
        .flatten()
}

/// The address and size of the buffer a V# describes; `None` for words that
/// are not one (its TYPE, bits 30-31 of the last, is 0).
fn buffer(v: &[u32]) -> Option<(u64, usize)> {
    let base = u64::from(v[0]) | u64::from(v[1] & 0xffff) << 32;
    let stride = v[1] >> 16 & 0x3fff;
    let size = u64::from(v[2]) * u64::from(stride.max(1));
    (v[3] >> 30 == 0 && v[3] != 0 && base != 0 && base.is_multiple_of(4) && size != 0)
        .then(|| (base, size.min(BUFFER as u64) as usize))
}

/// Saves the draw to `to`; the line for the log.
pub(crate) fn save(
    to: &Path,
    runner: &ComputeRunner,
    spirv_hash: u64,
    sgprs: &[u32; 32],
    images: &[Image],
    find: &dyn Fn(&[u32; 8]) -> Vec<(usize, String)>,
    pixels: &dyn Fn(usize) -> Option<Vec<u8>>,
    read: &dyn Fn(u64, usize) -> Option<Vec<u8>>,
) -> String {
    let name = crate::cull_first::name_of_spirv(spirv_hash).unwrap_or_default();
    if let Err(e) = std::fs::create_dir_all(to) {
        return format!("draw capture: {}: {e}", to.display());
    }
    let started = Instant::now();
    // What the draw wrote and what earlier work of its batch wrote.
    let _ = runner.flush_batch();
    let mut text = format!("{name} spirv {spirv_hash:016x}\nuser {sgprs:08x?}\n");
    let mut files = 0usize;
    let mut put = |file: &str, bytes: &[u8]| {
        files += usize::from(std::fs::write(to.join(file), bytes).is_ok());
    };
    // Read once each: a pass names some images at twenty places.
    let mut taken = BTreeSet::new();
    for i in images {
        let _ = write!(text, "image {} T# {:08x?}", i.what, i.words);
        for (id, label) in find(&i.words) {
            let _ = write!(text, " [{label}]");
            if !taken.insert(id) {
                continue;
            }
            if let Some(px) = pixels(id) {
                put(&format!("img-{label}.bin"), &px);
            } else {
                text.push_str(" unread");
            }
        }
        text.push('\n');
    }
    let mut seen = BTreeSet::new();
    let high = u64::from(sgprs[31]) << 32;
    for &low in sgprs[..31].iter().filter(|&&w| w != 0 && w % 4 == 0) {
        let table = high | u64::from(low);
        if !seen.insert(table) {
            continue;
        }
        let Some(bytes) = read(table, TABLE).or_else(|| read(table, TABLE_MIN)) else {
            continue;
        };
        put(&format!("mem-{table:x}.bin"), &bytes);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for (at, len) in words.chunks_exact(4).filter_map(buffer) {
            if seen.insert(at)
                && let Some(bytes) = read(at, len)
            {
                put(&format!("mem-{at:x}.bin"), &bytes);
            }
        }
    }
    put("draw.txt", text.as_bytes());
    if let Some(l) = LIGHT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        l.saving(started.elapsed());
    }
    if let Some(s) = SUN.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && s.began.is_some()
    {
        s.spent += started.elapsed();
    }
    format!("draw capture: {name}: {files} files in {}", to.display())
}

/// An image's name in the capture: address, format, width x height x slices
/// and, where it has several, its levels.
pub(crate) fn label(base: u64, img: &GpuImage) -> String {
    let levels = match img.mips {
        0 | 1 => String::new(),
        n => format!("x{n}"),
    };
    format!(
        "{base:x}-{:?}-{}x{}x{}{levels}",
        img.format,
        img.width,
        img.height,
        img.level_slices(0)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_final_composite_is_captured() {
        assert!(is_composite("postfx:PS_Composite_97148495"));
        assert!(is_composite("PS_CompositeNMBNoise_97148495"));
        assert!(!is_composite("PS_CompositeIndirectDrawBlend_b2bfd10d"));
        assert!(!is_composite("postfx:PS_AreaDraw_Composite_40792bed"));
        assert!(!is_composite("CS_Composite_97148495"));
    }

    #[test]
    fn the_light_is_saved_with_the_passes_that_read_it() {
        let mut l = Light::default();
        assert!(!l.read(1, &mut || panic!("no save is under way")));
        assert!(!l.left(9, 0x100, LIGHT_AT[0] - 1));
        assert!(l.left(9, 0x100, LIGHT_AT[0]));
        assert!(!l.left(9, 0x200, LIGHT_AT[0] + 1));
        assert!(!l.read(1, &mut || vec![0x200]));
        assert!(l.read(1, &mut || vec![0x300, 0x100]));
        assert!(!l.read(1, &mut || panic!("saved already")));
        assert!(l.read(2, &mut || vec![0x100]));
        assert!(!l.read(4, &mut || panic!("enough are saved")));
        // The next save starts over with the light of its own frame.
        assert!(l.left(9, 0x200, LIGHT_AT[1] + 1));
        assert!(l.read(1, &mut || vec![0x200]));
    }

    #[test]
    fn the_skin_and_shadow_passes_of_a_save_are_saved_once() {
        assert!(is_followed("1subsurfacescatter:CS_SSSResolve_ae43264d"));
        assert!(is_followed("3shadowmask:CS_GenerateShadowMasks_13d14336"));
        assert!(is_followed("TL_PS_PBR_MATERIAL_SKIN_42ad1e50"));
        assert!(is_character("PS_DeferredPedTexturedNC_b1a27fc2"));
        assert!(is_blur("CS_GenerateDiffusionHierarchy_Upscale_d61107e5"));
        assert!(!is_character("PS_DeferredTextured_c5fd36bb"));
        assert!(is_character_bake(
            "decoration_blend:CS_DecorationCopy_c8599a44"
        ));
        assert!(is_followed("3TL_PS_NoDir_PBR_MATERIAL_SKIN_42ad1e50"));
        assert!(!is_followed("TL_PS_PBR_MATERIAL_HAIR_42ad1e50"));
        assert!(is_followed(
            "vfx_proj_decal_vbuffer:ProjDecalClassify_0a1b2c3d"
        ));
        assert!(!is_followed("TL_PS_PBR_MATERIAL_STANDARD_42ad1e50"));
        let mut l = Light::default();
        assert!(l.left(9, 0x100, LIGHT_AT[0]));
        assert!(!l.follow(9, 0, || panic!("saved with the light")));
        assert!(!l.follow(1, 0, || false));
        // A save of a minute leaves the time of the passes after it.
        l.saving(Duration::from_secs(60));
        assert!(l.began.is_some_and(|b| b.elapsed() == Duration::ZERO));
        assert!(l.follow(2, 0, || true));
        assert!(!l.follow(2, 0, || panic!("saved already")));
        assert!(!l.follow(3, FOLLOW_SECONDS, || panic!("too late")));
        assert!(l.left(9, 0x100, LIGHT_AT[1] + 1));
        assert!(l.follow(2, 0, || true));
    }

    #[test]
    fn sun_shadow_passes_are_saved_once_in_their_own_time() {
        assert!(is_sun_shadow(
            "cascadeshadows_classify:CS_ShadowTileClassify_06677d61"
        ));
        let mut s = Sun::default();
        assert!(!s.due(1, SUN_AT - 1));
        assert!(s.due(1, SUN_AT));
        assert!(!s.due(1, SUN_AT));
        assert!(s.due(2, SUN_AT + 100));
        // What saving takes does not count, all else does.
        s.began = Instant::now().checked_sub(Duration::from_secs(SUN_SECONDS + 1));
        assert!(!s.due(3, SUN_AT));
        s.spent = Duration::from_secs(5);
        assert!(s.due(3, SUN_AT));
    }

    #[test]
    fn what_draws_over_the_fog_is_saved_once() {
        let mut l = Light::default();
        assert!(l.left(9, 0x100, LIGHT_AT[0]));
        assert!(!l.over(1, 0, || panic!("no fog yet")));
        l.scene = vec![0x500];
        assert!(!l.over(1, 0, || vec![0x600]));
        assert!(l.over(1, 0, || vec![0x600, 0x500]));
        assert!(!l.over(1, 0, || panic!("saved already")));
        assert!(!l.over(2, FOLLOW_SECONDS, || panic!("too late")));
        assert!(l.left(9, 0x100, LIGHT_AT[1] + 1));
        assert!(!l.over(1, 0, || panic!("another frame's fog")));
    }

    #[test]
    fn a_buffer_descriptor_gives_its_range() {
        // A constant buffer of 0x5a0 bytes, and a structured one of 16 x 32.
        assert_eq!(
            buffer(&[0x1000, 0x4, 0x5a0, 0x2001_6fac]),
            Some((0x4_0000_1000, 0x5a0))
        );
        assert_eq!(
            buffer(&[0x1000, 0x0020_0004, 16, 0x1001_6fac]),
            Some((0x4_0000_1000, 512))
        );
        // Nothing, and an image T#'s words.
        assert_eq!(buffer(&[0; 4]), None);
        assert_eq!(buffer(&[0x1000, 0x4, 0x5a0, 0xa050_0fac]), None);
        // A whole heap: cut.
        let (_, len) = buffer(&[0x1000, 0x4, u32::MAX, 0x2001_6fac]).unwrap();
        assert_eq!(len, BUFFER);
    }
}
