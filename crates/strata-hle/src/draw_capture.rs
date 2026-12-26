//! Saves the title's final composite draw with everything it reads, so that
//! the pass can be run again offline (`STRATA_DRAW_CAPTURE=<folder>`).
//!
//! A few times a run, each in its own folder `<n>`: `draw.txt` (program, user
//! data, every image with its T# and file), `mem-<address>.bin` (what each
//! user-data pointer points at, and each buffer those tables describe) and
//! `img-<address>-<format>.bin` (each image's levels one after another, all
//! slices of each, tightly packed). For a character's draw, also the textures
//! its material may pick by number ([`material_textures`]).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use strata_gpu::images::GpuImage;
use strata_gpu::runner::ComputeRunner;

/// Seconds after the first such draw at which one is saved.
/// (run G293: blown out at 144 and 159 s, 50 and 65 s after the first draw,
/// right at 172 s). From 205 on: faces black or red in the shade (run G297: 356,
/// 515 and 531 s, 146 s after the start).
const AT: [u64; 8] = [65, 80, 205, 212, 365, 372, 379, 386];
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

/// The skin's last pass as it was recorded this frame: program, user data and
/// images. Saved with the finished picture ([`due`]), not when it runs: a save
/// waits for the card, and faces black in play were right in every one made so
/// (run G297).
pub(crate) struct SkinPass {
    pub spirv_hash: u64,
    pub sgprs: [u32; 32],
    pub images: Vec<Image>,
}

pub(crate) static SKIN: Mutex<Option<SkinPass>> = Mutex::new(None);

/// Whether the draw is that pass, and captures are on.
pub(crate) fn is_skin_pass(spirv_hash: u64) -> bool {
    folder().is_some()
        && crate::cull_first::name_of_spirv(spirv_hash).is_some_and(|n| is_skin_name(&n))
}

fn is_skin_name(name: &str) -> bool {
    name.contains("PS_SSSResolve")
}

pub(crate) fn folder() -> Option<&'static Path> {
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

/// Seconds after the first screen-probe resolve from which the light it left
/// is saved, with the passes that read it, once a dark room is on screen
/// ([`dark_room`]): the saves of run G298, made at fixed times, showed a sunny
/// street and a bright cafe. A save is about 4 GB: the four of run G288 nearly
/// filled the disk. The first is for the corridor (about 930 s into run G298),
/// the second for what came after it (1500 s).
const LIGHT_AT: [u64; 2] = [420, 900];

static DARK_ROOM: AtomicBool = AtomicBool::new(false);

/// Takes in the room's mean light (its colour, and the seconds since the scene
/// began), and with that whether a dark room is on screen: the dark ones of run
/// G298 lay between 0.02 and 0.06, lit ones above 0.2.
pub(crate) fn note_room(mean: [f32; 4]) {
    DARK_ROOM.store(dark_room(mean), Ordering::Relaxed);
}

fn dark_room([r, g, b, seconds]: [f32; 4]) -> bool {
    let light = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    // The cell is lit, but the player's orange back fills the picture there:
    // hardly any green, and red alone above 0.1 (run G301).
    (0.015..0.1).contains(&light) && r.max(g).max(b) < 0.1 && seconds > 10.0
}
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
pub(crate) fn is_character(name: &str) -> bool {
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
        // The lamps each part of the screen gets, and the picture the
        // stand-in light starts from.
        || n.contains("CS_CacheScreenSpaceRadiance")
        || n.contains("CS_ClusterLights")
        || n.contains("CS_ComputeDerivedLightClusters")
        || n.contains("CS_MaterialTiles")
}

/// Whether `name` makes the reflections of the picture: which pixels want a
/// ray, what it met on screen, what stands for a miss, and the blur and the
/// scaling after. A program's name comes without its group.
fn is_reflection(name: &str) -> bool {
    !name.contains("ScreenProbe")
        && [
            "CS_Tiling_Generate",
            "CS_RayPrePass",
            "CS_RayBudgeting",
            "CS_GenerateRayBins",
            "CS_RayMiss",
            "CS_ResolveScreenSpace",
            "CS_ResolveGBuffer",
            "CS_ResolveVBuffer",
            "CS_SpatialFilter",
            "CS_TemporalResolve1_Opaque",
            "CS_TemporalResolve2_Opaque",
            "CS_BilateralBlur",
            "CS_UpdateHistory",
            "CS_UpscaleOpaque",
        ]
        .iter()
        .any(|n| name.contains(n))
}

/// When the reflection passes are saved, in seconds after the first light, and
/// for how long. A story save goes on in the cell, whose metal was black in
/// squares from the first picture on (run G308).
const REFLECTIONS_AT: [u64; 2] = [90, 300];
const REFLECTION_SECONDS: u64 = 10;

/// The save of the reflection passes under way, each program once in it.
#[derive(Default)]
struct Reflections {
    round: usize,
    began: Option<Instant>,
    /// What saving took, which does not count.
    spent: Duration,
    saved: Vec<u64>,
}

impl Reflections {
    /// The save `spirv_hash`, a reflection pass `at` seconds after the first
    /// light, is to go to.
    fn due(&mut self, spirv_hash: u64, at: u64) -> Option<usize> {
        if REFLECTIONS_AT.get(self.round).is_some_and(|&due| at >= due) {
            self.round += 1;
            self.began = Some(Instant::now());
            self.spent = Duration::ZERO;
            self.saved.clear();
        }
        let began = self.began?;
        if began.elapsed().saturating_sub(self.spent).as_secs() >= REFLECTION_SECONDS
            || self.saved.contains(&spirv_hash)
        {
            return None;
        }
        self.saved.push(spirv_hash);
        Some(self.round)
    }
}

static REFLECTIONS: Mutex<Option<Reflections>> = Mutex::new(None);

/// Seconds after the first light at which what makes the sky is saved: a night
/// shot of run G295 that came out right (about 225 s into the run) and one
/// blown out (about 262 s). Few passes, so the scene hardly waits.
const SKY_AT: [u64; 2] = [60, 97];
const SKY_SECONDS: u64 = 12;

/// Whether `name` makes the sky, its tables or its light, or lays the fog over
/// it. A program's name comes without its group.
fn is_sky(name: &str) -> bool {
    [
        "CS_SkyMain",
        "CS_SkyAtmosphereLUT",
        "CS_SkyRadianceCache",
        "CS_AmbientCubeIBR",
        "CS_ApplyCombinedDeferred",
        "CS_SkyView",
        "CS_Transmittance",
        "CS_MultipleScattering",
        "CS_DirectionalLightTransmittanceLUT",
        "CS_AerialPerspective",
    ]
    .iter()
    .any(|n| name.contains(n))
}

/// The save of the sky passes under way, each program once in it.
#[derive(Default)]
struct Sky {
    round: usize,
    began: u64,
    saved: Vec<u64>,
}

impl Sky {
    /// The save `spirv_hash`, a sky pass `at` seconds after the first light, is
    /// to go to.
    fn due(&mut self, spirv_hash: u64, at: u64) -> Option<usize> {
        if SKY_AT.get(self.round).is_some_and(|&due| at >= due) {
            self.round += 1;
            self.began = at;
            self.saved.clear();
        }
        if self.round == 0
            || at.saturating_sub(self.began) >= SKY_SECONDS
            || self.saved.contains(&spirv_hash)
        {
            return None;
        }
        self.saved.push(spirv_hash);
        Some(self.round)
    }
}

static SKY: Mutex<Option<Sky>> = Mutex::new(None);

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
    if is(is_reflection) {
        let at = light.first?.elapsed().as_secs();
        let mut passes = REFLECTIONS.lock().unwrap_or_else(|e| e.into_inner());
        let due = passes.get_or_insert_default().due(spirv_hash, at);
        return due.map(|round| folder.join(format!("reflect{round}-{spirv_hash:016x}")));
    }
    if is(is_sky) {
        let at = light.first?.elapsed().as_secs();
        let mut sky = SKY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = sky.get_or_insert_default().due(spirv_hash, at) {
            return Some(folder.join(format!("sky{n}-{spirv_hash:016x}")));
        }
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
    if !DARK_ROOM.load(Ordering::Relaxed) {
        return None;
    }
    light
        .left(spirv_hash, base, at.as_secs())
        .then(|| light_folder(spirv_hash, light))
        .flatten()
}

/// The programs `STRATA_CAPTURE_PROGRAMS` names, each by the first eight
/// bytes of its container's checksum, in hex and separated by commas.
fn wanted_programs(list: &str) -> Vec<u64> {
    list.split(',')
        .filter_map(|p| u64::from_str_radix(p.trim().trim_start_matches("0x"), 16).ok())
        .collect()
}

/// Whether draws of the shader in `container` are to be saved.
pub(crate) fn is_wanted(container: &[u8]) -> bool {
    static LIST: OnceLock<Vec<u64>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let list = crate::envx::var("STRATA_CAPTURE_PROGRAMS").unwrap_or_default();
        wanted_programs(&list)
    });
    !list.is_empty()
        && container.starts_with(b"DXBC")
        && container
            .get(4..12)
            .is_some_and(|c| list.contains(&u64::from_be_bytes(c.try_into().unwrap())))
}

/// Saves of one wanted program, of all of them, and the least time between two
/// of one: a thing in someone's hand is seen for some seconds a scene.
const WANTED_EACH: usize = 6;
const WANTED_ALL: usize = 40;
const WANTED_EVERY: Duration = Duration::from_secs(12);
/// Draws saved one after another once F9 is pressed, and the presses heeded:
/// one material draws many things, and the one looked at was not among those
/// saved in turn (run G323: her bag, not the gun).
const WANTED_NOW: usize = 14;
const WANTED_PRESSES: usize = 4;

/// Saves so far of each wanted program, with the time of its last.
#[derive(Default)]
struct Wanted(Vec<(u64, usize, Instant)>);

impl Wanted {
    fn due(&mut self, spirv_hash: u64, now: Instant) -> Option<usize> {
        let all: usize = self.0.iter().map(|w| w.1).sum();
        match self.0.iter_mut().find(|w| w.0 == spirv_hash) {
            _ if all >= WANTED_ALL => return None,
            Some(w) if w.1 >= WANTED_EACH || now.duration_since(w.2) < WANTED_EVERY => {
                return None;
            }
            Some(w) => (w.1, w.2) = (w.1 + 1, now),
            None => self.0.push((spirv_hash, 1, now)),
        }
        Some(all)
    }
}

/// The draws F9 asked for.
#[derive(Default)]
struct Asked {
    down: bool,
    presses: usize,
    left: usize,
}

impl Asked {
    /// The number of this draw's save, if it is one of those asked for.
    fn due(&mut self, down: bool) -> Option<usize> {
        if down && !self.down && self.left == 0 && self.presses < WANTED_PRESSES {
            self.presses += 1;
            self.left = WANTED_NOW;
        }
        self.down = down;
        self.left = self.left.checked_sub(1)?;
        Some(self.presses * 100 + WANTED_NOW - self.left)
    }
}

/// Whether F9 is held.
#[cfg(not(windows))]
fn f9() -> bool {
    false
}

/// Whether F9 is held.
#[cfg(windows)]
fn f9() -> bool {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetAsyncKeyState(vkey: i32) -> i16;
    }
    // Pressed between two draws of these counts too: the low bit.
    // SAFETY: plain query of a key's state.
    unsafe { GetAsyncKeyState(0x78) != 0 }
}

/// The folder to save this draw of a wanted program to, if one is due.
pub(crate) fn wanted(spirv_hash: u64) -> Option<PathBuf> {
    // A folder of its own: the light's captures stall the game for seconds.
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    let folder = FOLDER
        .get_or_init(|| {
            crate::envx::var_os("STRATA_PROGRAM_CAPTURE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()?;
    if !crate::cull_first::is_wanted(spirv_hash) {
        return None;
    }
    static ASKED: Mutex<Asked> = Mutex::new(Asked {
        down: false,
        presses: 0,
        left: 0,
    });
    let asked = ASKED.lock().unwrap_or_else(|e| e.into_inner()).due(f9());
    if let Some(n) = asked {
        return Some(folder.join(format!("asked{n}-{spirv_hash:016x}")));
    }
    static SAVES: Mutex<Wanted> = Mutex::new(Wanted(Vec::new()));
    let mut saves = SAVES.lock().unwrap_or_else(|e| e.into_inner());
    let n = saves.due(spirv_hash, Instant::now())?;
    Some(folder.join(format!("wanted{n}-{spirv_hash:016x}")))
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

/// Words of a material buffer no longer than this are tried as indices.
const MATERIAL: usize = 0x4000;
/// Entries of a table of T#s read to tell it from other data, and how many of
/// them must name an image.
const PROBED: u32 = 64;
const PROBED_IMAGES: usize = 32;
/// Indices tried at most, and textures listed at most.
const LAST_INDEX: u32 = 0x4_0000;
const MATERIAL_TEXTURES: usize = 128;

fn names_image(t: &[u32; 8]) -> bool {
    t[3] >> 28 >= 8 && (t[1] >> 20) & 0x1ff != 0 && t[0] != 0
}

fn t_at(at: u64, read: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Option<[u32; 8]> {
    let bytes = read(at, 32)?;
    let mut t = [0u32; 8];
    for (w, b) in t.iter_mut().zip(bytes.chunks_exact(4)) {
        *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    names_image(&t).then_some(t)
}

/// The textures a material may pick by number, which no descriptor trace
/// names: a character's skin is looked up so, and without these a capture
/// cannot say what a black face read. A table of T#s is one that user data
/// points at; the numbers are those in the small buffers the other tables
/// describe. More than the draw reads: any word that is a valid number
/// counts.
pub(crate) fn material_textures(
    sgprs: &[u32; 32],
    read: &dyn Fn(u64, usize) -> Option<Vec<u8>>,
) -> Vec<(u32, [u32; 8])> {
    let high = u64::from(sgprs[31]) << 32;
    let pointers: BTreeSet<u64> = sgprs[..31]
        .iter()
        .filter(|&&w| w != 0 && w % 4 == 0)
        .map(|&w| high | u64::from(w))
        .collect();
    let (textures, others): (Vec<u64>, Vec<u64>) = pointers.into_iter().partition(|&at| {
        (0..PROBED)
            .filter(|&k| t_at(at + 32 * u64::from(k), read).is_some())
            .count()
            >= PROBED_IMAGES
    });
    let mut indices = BTreeSet::new();
    for table in others {
        let Some(bytes) = read(table, TABLE).or_else(|| read(table, TABLE_MIN)) else {
            continue;
        };
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for (at, len) in words.chunks_exact(4).filter_map(buffer) {
            if len <= MATERIAL
                && let Some(bytes) = read(at, len)
            {
                indices.extend(
                    bytes
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .filter(|&w| w != 0 && w < LAST_INDEX),
                );
            }
        }
    }
    textures
        .iter()
        .flat_map(|&at| {
            indices
                .iter()
                .filter_map(move |&n| Some((n, t_at(at + 32 * u64::from(n), read)?)))
        })
        .take(MATERIAL_TEXTURES)
        .collect()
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
    if let Some(s) = REFLECTIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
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
    fn a_dark_room_is_told_from_a_lit_one() {
        // Run G298: the corridor, the common room, a cafe, the street, a cut.
        assert!(dark_room([0.088, 0.040, 0.026, 36.8]));
        assert!(!dark_room([0.112, 0.030, 0.004, 21.4]));
        assert!(!dark_room([0.060, 0.014, 0.003, 1.3]));
        assert!(dark_room([0.0434, 0.0366, 0.0142, 322.0]));
        assert!(!dark_room([2.99, 3.2, 4.6, 12.0]));
        assert!(!dark_room([0.27, 0.19, 0.21, 27.7]));
        assert!(!dark_room([0.112, 0.030, 0.004, 0.5]));
        assert!(!dark_room([0.0, 0.0, 0.0, 9.0]));
    }

    #[test]
    fn the_textures_a_material_picks_by_number_are_listed() {
        let t = |n: u32| [0x0100_0000 + n, 0xc380_0000, 0, 0x9000_0fac, 0, 0, 0, 0];
        let mut memory = std::collections::BTreeMap::<u64, u8>::new();
        let mut put = |at: u64, words: &[u32]| {
            for (i, b) in words.iter().flat_map(|w| w.to_le_bytes()).enumerate() {
                memory.insert(at + i as u64, b);
            }
        };
        // The table of T#s, a table with one V#, and the material buffer.
        for n in 0..1000 {
            put(0x3_1000_0000 + 32 * u64::from(n), &t(n));
        }
        put(0x3_2000_0000, &[0; TABLE / 4]);
        put(0x3_2000_0000, &[0x3000_0000, 3 | 16 << 16, 1, 0x1000_0fac]);
        put(0x3_3000_0000, &[900, 0x3f80_0000, 0, 0]);
        let read = |at: u64, len: usize| {
            (at..at + len as u64)
                .map(|a| memory.get(&a).copied())
                .collect::<Option<Vec<u8>>>()
        };
        let mut sgprs = [0u32; 32];
        (sgprs[2], sgprs[4], sgprs[31]) = (0x1000_0000, 0x2000_0000, 3);
        assert_eq!(material_textures(&sgprs, &read), [(900, t(900))]);
    }

    #[test]
    fn only_the_final_composite_is_captured() {
        assert!(is_composite("postfx:PS_Composite_97148495"));
        assert!(is_composite("PS_CompositeNMBNoise_97148495"));
        assert!(!is_composite("PS_CompositeIndirectDrawBlend_b2bfd10d"));
        assert!(!is_composite("postfx:PS_AreaDraw_Composite_40792bed"));
        assert!(!is_composite("CS_Composite_97148495"));
        assert!(is_skin_name("subsurfacescatter:PS_SSSResolve_44ece319"));
        assert!(!is_skin_name("1subsurfacescatter:CS_SSSResolve_ae43264d"));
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
    fn reflection_passes_are_saved_once_in_their_own_time() {
        for name in [
            "CS_RayPrePass_Opaque_SSR_a80bdf75",
            "CS_RayMiss_de6b91a6",
            "sr_tracing:CS_ResolveScreenSpace_ed816b5d",
            "CS_UpscaleOpaque_38354a09",
        ] {
            assert!(is_reflection(name), "{name}");
        }
        assert!(!is_reflection(
            "CS_ScreenProbes_RadianceSpatialFilter_bd3e0c64"
        ));
        let mut s = Reflections::default();
        assert_eq!(s.due(1, REFLECTIONS_AT[0] - 1), None);
        assert_eq!(s.due(1, REFLECTIONS_AT[0]), Some(1));
        assert_eq!(s.due(1, REFLECTIONS_AT[0]), None);
        // What saving takes does not count, all else does.
        s.began = Instant::now().checked_sub(Duration::from_secs(REFLECTION_SECONDS + 1));
        assert_eq!(s.due(3, REFLECTIONS_AT[0] + 1), None);
        s.spent = Duration::from_secs(5);
        assert_eq!(s.due(3, REFLECTIONS_AT[0] + 1), Some(1));
        assert_eq!(s.due(1, REFLECTIONS_AT[1] + 5), Some(2));
        assert_eq!(s.due(1, REFLECTIONS_AT[1] + 6), None);
    }

    #[test]
    fn the_sky_is_saved_in_a_good_and_a_bad_night_shot() {
        assert!(is_sky("sky_dome:CS_SkyMain_1d0e398e"));
        assert!(is_sky("sky_system:CS_AmbientCubeIBR_CubeMap_cc8e13a6"));
        for table in [
            "CS_SkyView_0c93c234",
            "CS_Transmittance_2a4ed48b",
            "CS_MultipleScattering_33462e9b",
            "CS_DirectionalLightTransmittanceLUT_bbe463ce",
        ] {
            assert!(is_sky(table), "{table}");
        }
        assert!(!is_sky("TL_PS_PBR_MATERIAL_SKIN_42ad1e50"));
        let mut s = Sky::default();
        assert_eq!(s.due(1, SKY_AT[0] - 1), None);
        assert_eq!(s.due(1, SKY_AT[0]), Some(1));
        assert_eq!(s.due(1, SKY_AT[0]), None);
        assert_eq!(s.due(2, SKY_AT[0] + 1), Some(1));
        assert_eq!(s.due(3, SKY_AT[0] + SKY_SECONDS), None);
        assert_eq!(s.due(1, SKY_AT[1]), Some(2));
        assert_eq!(s.due(1, SKY_AT[1] + 1), None);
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
    fn a_press_saves_the_next_draws_in_a_row() {
        let mut a = Asked::default();
        assert_eq!(a.due(false), None);
        assert_eq!(a.due(true), Some(101));
        // Held or let go: the same press.
        let rest = (0..40).filter_map(|n| a.due(n < 30)).collect::<Vec<_>>();
        assert_eq!(rest, (102..=100 + WANTED_NOW).collect::<Vec<_>>());
        assert_eq!(a.due(true), Some(201));
    }

    #[test]
    fn wanted_programs_are_saved_a_few_times_each() {
        assert_eq!(
            wanted_programs("519a4712d5d7239c, 0x38fd62d402f8c2f1,,x"),
            [0x519a_4712_d5d7_239c, 0x38fd_62d4_02f8_c2f1]
        );
        assert!(wanted_programs("").is_empty());
        let mut w = Wanted::default();
        let start = Instant::now();
        assert_eq!(w.due(1, start), Some(0));
        assert_eq!(w.due(1, start + WANTED_EVERY / 2), None);
        assert_eq!(w.due(2, start + WANTED_EVERY / 2), Some(1));
        let times = (1..40).filter(|&n| w.due(1, start + WANTED_EVERY * n).is_some());
        assert_eq!(times.count(), WANTED_EACH - 1);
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
