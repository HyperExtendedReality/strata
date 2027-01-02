use super::{base, each, fetch, read, title, write};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub(super) const EMIT: usize = 0x4f2_ab60;
const POOLS: usize = 0xabb_e7c0;
const MARKS: usize = 0xab7_5fb0;
const MAIN: [usize; 2] = [0x8fd_c4e0, 0x98e_6410];
const LIT: [usize; 2] = [0x98e_6418, 0x98e_6420];
const DISTANT: usize = 0x98e_6428;
const CASCADES: usize = 0x8fd_c4e8;
const LOADERS: usize = 0x765_f610;
const REACH: usize = 0x68b_9d64;
const CAMERA_INDEX: usize = 0xa21_0d10;
const CAMERAS: usize = 0xa94_bbb0;
const CAMERA_SIZE: usize = 0x730;
const PARTS: usize = 0xabb_f3b0;
const PART_SIZE: usize = 0x238;
const SCRIPT: usize = 0x76d_5420;
const SOUGHT: usize = 0x98d_781d;
const WATCHED: usize = 0x98d_7814;
const VIEWER: usize = 0x9f3_6120;

const MIRROR_GLOBE_M: f32 = 100.0;
const MIRROR_CONE_M: f32 = 300.0;
// 150 deg rear cone (75 deg half-angle) covers side + rearview mirrors and curved highways.
const MIRROR_CONE_COS: f32 = 0.258_819_04;
const MIRROR_CONE_SIN: f32 = 0.965_925_8;
const MIRROR_AWAY_SCALE_SQ: f32 = 0.0625; // 1/4 distance -> 4x HD tier reach inside zone

#[derive(Clone, Copy)]
pub(super) struct MirrorZone {
    pub(super) active: bool,
    pub(super) has_rear: bool,
    pub(super) origin: [f32; 3],
    pub(super) rear_xy: [f32; 2],
    pub(super) globe_m: f32,
    pub(super) cone_m: f32,
    pub(super) cone_cos: f32,
    pub(super) cone_sin: f32,
    pub(super) away_scale_sq: f32,
}

const MIRROR_PHASE: usize = 0x852_7e38;

impl MirrorZone {
    pub(super) const fn inactive() -> Self {
        Self {
            active: false,
            has_rear: false,
            origin: [0.0; 3],
            rear_xy: [0.0; 2],
            globe_m: 0.0,
            cone_m: 0.0,
            cone_cos: 1.0,
            cone_sin: 0.0,
            away_scale_sq: 1.0,
        }
    }

    pub(super) unsafe fn mirror_view_bit() -> u64 {
        unsafe {
            let phase = read::<usize>(base() + MIRROR_PHASE);
            if phase < 0x1_0000 || (phase >> 47) != 0 || (phase & 3) != 0 {
                return 0;
            }
            1u64 << (read::<u32>(phase + 0x0c) & 63)
        }
    }

    pub(super) unsafe fn now() -> Self {
        if !crate::host::planar_mirror::is_active() {
            return Self::inactive();
        }
        unsafe {
            let at = base() + VIEWER;
            let origin = read::<[f32; 3]>(at + 0x10);
            let fwd = read::<[f32; 3]>(at + 0x20);
            if !origin.iter().all(|v| v.is_finite()) {
                return Self::inactive();
            }
            let hlen = (fwd[0] * fwd[0] + fwd[1] * fwd[1]).sqrt();
            let (has_rear, rear_xy) = if hlen.is_finite() && hlen > 1e-4 {
                (true, [-fwd[0] / hlen, -fwd[1] / hlen])
            } else {
                (false, [0.0, 0.0])
            };
            Self {
                active: true,
                has_rear,
                origin,
                rear_xy,
                globe_m: MIRROR_GLOBE_M,
                cone_m: MIRROR_CONE_M,
                cone_cos: MIRROR_CONE_COS,
                cone_sin: MIRROR_CONE_SIN,
                away_scale_sq: MIRROR_AWAY_SCALE_SQ,
            }
        }
    }

    #[inline(always)]
    pub(super) fn contains(&self, pos: [f32; 3]) -> bool {
        self.contains_radius(pos, 0.0)
    }

    #[inline(always)]
    pub(super) fn contains_radius(&self, pos: [f32; 3], radius: f32) -> bool {
        if !self.active || !pos.iter().all(|v| v.is_finite()) {
            return false;
        }
        let r = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            0.0
        };
        let dx = pos[0] - self.origin[0];
        let dy = pos[1] - self.origin[1];
        let dz = pos[2] - self.origin[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        let g = self.globe_m + r;
        if d2 <= g * g {
            return true;
        }
        if self.has_rear {
            let c = self.cone_m + r;
            if d2 <= c * c {
                let h2 = dx * dx + dy * dy;
                let dot = dx * self.rear_xy[0] + dy * self.rear_xy[1];
                // Exact horizontal sphere-cone intersection so wide/curved highway slabs stay kept.
                let rhs = dot * dot + 2.0 * r * dot * self.cone_sin + r * r;
                if dot >= -r * self.cone_sin && h2 * (self.cone_cos * self.cone_cos) <= rhs {
                    return true;
                }
            }
        }
        false
    }
}
const LIMITS: usize = 0x9f3_6104;
const LOADER: [usize; 2] = [0x76d_558c, 0x76d_5590];
const ASKS: Queue = Queue {
    limit: 0x9f1_60c0,
    used: 0x9f1_60c4,
};
const MAKES: Queue = Queue {
    limit: 0x9f1_60f0,
    used: 0x9f1_60f4,
};
const ASKED: usize = 0x9f1_60c8;
const MADE: usize = 0x9f1_60f8;

const CHUNK: usize = 128;
const AHEAD: usize = 6;
const LOCAL: u32 = 0x1_ffff;
const RANKED: u32 = 0x101e;
const STREAMED: u32 = 0x759e;

const LIVE: u32 = 1;
const PLACED: u64 = 1;
const LOADING: u64 = 1 << 2;
const SETTLED: u64 = 1 << 2 | 1 << 8;
const HELD: u64 = 1 << 37;
const URGENT: u64 = 1 << 40;
const PROXIED: u64 = 1 << 46;
const CLASS: u32 = 33;
const TIER: u32 = 30;

type Bounds = unsafe extern "win64" fn(usize, *mut [__m128; 2]) -> usize;
type Reach = unsafe extern "win64" fn(usize, bool, f32) -> bool;
type Hold = unsafe extern "win64" fn(u32, usize);
type Eye = unsafe extern "win64" fn(*mut __m128) -> usize;
type Near = unsafe extern "win64" fn(*const __m128, usize, u32) -> bool;
type Seen = unsafe extern "win64" fn(usize, *const __m128, *const __m128, f32) -> bool;
type Rank = unsafe extern "win64" fn(
    *const Line,
    usize,
    *const u64,
    u32,
    u32,
    u32,
    *const __m128,
    *const __m128,
    f32,
    u32,
    u8,
    *mut u8,
) -> f32;

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Line {
    pub(super) object: usize,
    pub(super) distance: f32,
    pub(super) flags: u32,
    pub(super) views: u64,
    pub(super) kind: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Ask {
    object: usize,
    id: u32,
    rank: f32,
    main: u8,
    rest: [u8; 7],
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Make {
    object: usize,
    rank: f32,
    rest: u32,
}

struct Queue {
    limit: usize,
    used: usize,
}

#[derive(Clone, Copy)]
struct FastDiv {
    mul: u64,
    shift: u8,
    is_one: bool,
}

impl FastDiv {
    #[inline(always)]
    fn new(d: u32) -> Self {
        let d = u64::from(d);
        if d <= 1 {
            return Self {
                mul: 0,
                shift: 0,
                is_one: true,
            };
        }
        if d.is_power_of_two() {
            return Self {
                mul: 0,
                shift: d.trailing_zeros() as u8 - 1,
                is_one: false,
            };
        }
        let s = 64 - d.leading_zeros();
        let m_low = (((1u128 << (64 + s)) - 1) / u128::from(d) + 1) as u64;
        Self {
            mul: m_low,
            shift: (s - 1) as u8,
            is_one: false,
        }
    }

    #[inline(always)]
    fn div(self, n: u64) -> u64 {
        if self.is_one {
            return n;
        }
        let t = ((u128::from(n) * u128::from(self.mul)) >> 64) as u64;
        (t + ((n - t) >> 1)) >> self.shift
    }
}

#[derive(Clone, Copy)]
struct Pool {
    first: usize,
    div: FastDiv,
    marks_words: usize,
}

struct Marks {
    words: usize,
    word: usize,
    bits: u32,
}

struct Viewer {
    flags: u32,
    place: u32,
    room: u32,
    at: __m128,
    toward: __m128,
    lens: f32,
    scripted: bool,
    sought: bool,
    watched: bool,
    zone: MirrorZone,
}

struct Far {
    views: u64,
    loaders: u64,
    main: u64,
    eye: [__m128; 2],
    reach: f32,
}

const _: () = {
    assert!(size_of::<Line>() == 0x20);
    assert!(size_of::<Ask>() == 0x18);
    assert!(size_of::<Make>() == 0x10);
};

impl Line {
    #[inline(always)]
    fn class(&self) -> usize {
        (self.kind >> CLASS & 15) as usize
    }

    #[inline(always)]
    fn tier(&self) -> u64 {
        self.kind >> TIER & 7
    }

    #[inline(always)]
    fn object(&self) -> usize {
        if self.flags & LIVE != 0 {
            self.object
        } else {
            0
        }
    }
}

impl Queue {
    unsafe fn reserve(&self, wanted: usize) -> Option<(usize, usize)> {
        unsafe {
            let used = AtomicU32::from_ptr((base() + self.used) as *mut u32);
            let limit = read::<u32>(base() + self.limit);
            let mut now = used.load(Ordering::Relaxed);
            loop {
                let room = limit.wrapping_sub(now).min(wanted as u32);
                if limit == now || room == 0 {
                    return None;
                }
                match used.compare_exchange(now, now + room, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(_) => return Some((now as usize, room as usize)),
                    Err(other) => now = other,
                }
            }
        }
    }
}

impl Marks {
    #[inline(always)]
    unsafe fn add(&mut self, words: usize, index: usize, bits: u32) {
        let word = index >> 3;
        if word != self.word || words != self.words {
            unsafe { self.flush() };
            self.word = word;
            self.words = words;
        }
        self.bits |= bits << ((index & 7) * 4);
    }

    #[inline(always)]
    unsafe fn flush(&mut self) {
        if self.bits != 0 {
            unsafe {
                let target = AtomicU32::from_ptr((self.words + self.word * 4) as *mut u32);
                if target.load(Ordering::Relaxed) & self.bits != self.bits {
                    target.fetch_or(self.bits, Ordering::SeqCst);
                }
            }
            self.bits = 0;
        }
    }
}

impl Viewer {
    unsafe fn now() -> Self {
        unsafe {
            let base = base();
            let at = base + VIEWER;
            Self {
                flags: read(at + 4),
                place: read(at + 8),
                room: read(at + 0xc),
                at: read(at + 0x10),
                toward: read(at + 0x20),
                lens: read(at + 0x30),
                scripted: read::<usize>(base + SCRIPT) != 0,
                sought: read::<u8>(base + SOUGHT) == 1,
                watched: read::<u8>(base + WATCHED) & 1 != 0,
                zone: MirrorZone::now(),
            }
        }
    }

    #[inline(always)]
    unsafe fn in_mirror_zone(&self, object: usize, distance: f32) -> bool {
        if !self.zone.active || object == 0 {
            return false;
        }
        let w = unsafe { world(object) };
        let pos: [f32; 4] = unsafe { std::mem::transmute(w) };
        if self.zone.contains([pos[0], pos[1], pos[2]]) {
            return true;
        }
        if distance <= self.zone.cone_m + 256.0 {
            let (center, radius) = unsafe {
                let mut space = [_mm_setzero_ps(); 2];
                bounds(object, &mut space);
                let half = _mm_set1_ps(0.5);
                let center: [f32; 4] =
                    std::mem::transmute(_mm_mul_ps(_mm_add_ps(space[0], space[1]), half));
                let ext: [f32; 4] =
                    std::mem::transmute(_mm_mul_ps(_mm_sub_ps(space[1], space[0]), half));
                let radius = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt();
                ([center[0], center[1], center[2]], radius)
            };
            return self.zone.contains_radius(center, radius);
        }
        false
    }

    unsafe fn ask(&self, line: &Line, object: usize, main: bool, flags: u32, skip: *mut u8) -> f32 {
        let rank: Rank = title(0x4e7_cd20);
        unsafe {
            rank(
                line,
                object,
                &line.views,
                u32::from(main),
                self.place,
                self.room,
                &self.at,
                &self.toward,
                self.lens,
                flags,
                0,
                skip,
            )
        }
    }

    #[inline(always)]
    unsafe fn rank(
        &self,
        line: &Line,
        object: usize,
        main: bool,
        flags: u32,
        skip: *mut u8,
    ) -> f32 {
        unsafe {
            let near = 1.0 / (line.distance + 1e-6);
            let near = if 0.95 > near { near } else { 0.95 };
            if self.scripted || line.kind & PLACED != 0 {
                return self.ask(line, object, main, flags, skip);
            }
            if main {
                if flags & 1 != 0 {
                    return self.ask(line, object, main, flags, skip);
                }
                let seen: Seen = title(0x4e7_d1b0);
                let ahead = flags & 2 != 0 || seen(object, &self.at, &self.toward, self.lens);
                return near + if ahead { 7.0 } else { 6.0 };
            }
            if self.sought || self.watched && line.tier() == 5 {
                return self.ask(line, object, main, flags, skip);
            }
            if line.kind & SETTLED == SETTLED && !matches!(read::<u8>(object + 0x96) & 15, 0 | 5) {
                return near + 5.0;
            }
            if self.in_mirror_zone(object, line.distance) {
                return near + 7.0;
            }
            near + 1.0
        }
    }
}

unsafe fn part(id: u32) -> usize {
    unsafe {
        let parts = base() + PARTS + (id >> 17 & 31) as usize * PART_SIZE;
        let width = read::<u32>(parts + 0x14);
        let kind = read::<u8>(parts + 0x4a);
        if width == 0 || kind == 0xff {
            return 0;
        }
        let row = width.wrapping_mul(id & LOCAL).wrapping_add(u32::from(kind));
        let index = read::<u16>(read::<usize>(parts + 0x20) + row as usize * 2);
        if index == 0xffff {
            return 0;
        }
        let list = read::<usize>(parts + 0x30) + usize::from(kind) * 16;
        usize::from(index) * read::<usize>(list + 8) + read::<usize>(list)
    }
}

#[inline(always)]
unsafe fn world(at: usize) -> __m128 {
    unsafe {
        let local = _mm_load_ps((at + 0x70) as *const f32);
        let sectors = _mm_castps_si128(local);
        let sectors = _mm_cvtepi32_ps(_mm_srai_epi32::<16>(_mm_unpackhi_epi16(sectors, sectors)));
        let sectors = _mm_castpd_ps(_mm_permute_pd::<3>(_mm_castps_pd(sectors)));
        _mm_fmadd_ps(sectors, _mm_setr_ps(32.0, 32.0, 0.0, 0.0), local)
    }
}

#[inline(always)]
unsafe fn bounds(object: usize, out: &mut [__m128; 2]) {
    unsafe {
        let base = base();
        let methods = read::<usize>(object);
        let whole = read::<usize>(methods + 0x238);
        if whole != base + 0x4f2_b110 {
            std::mem::transmute::<usize, Bounds>(whole)(object, out);
            return;
        }
        let of = read::<usize>(methods + 0x230);
        let local = if of == base + 0x4f2_b260 {
            read::<usize>(object + 0x20) + 0x30
        } else if of == base + 0x4f2_b280 {
            match part(read(object + 0x9c)) {
                0 => read::<usize>(object + 0x20) + 0x30,
                part => part + 0x20,
            }
        } else {
            std::mem::transmute::<usize, Bounds>(of)(object, out);
            out.as_ptr().addr()
        };
        let (low, high) = (read::<__m128>(local), read::<__m128>(local + 0x10));
        let half = _mm_set1_ps(0.5);
        let plain = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
        let axes = each([0x40, 0x50, 0x60], |at| {
            _mm_load_ps((object + at) as *const f32)
        });
        let middle = _mm_mul_ps(_mm_add_ps(high, low), half);
        let size = _mm_mul_ps(_mm_sub_ps(high, low), half);
        let splat = |value: __m128| {
            [
                _mm_permute_ps::<0x00>(value),
                _mm_permute_ps::<0x55>(value),
                _mm_permute_ps::<0xaa>(value),
            ]
        };
        let (at, by) = (splat(middle), splat(size));
        let center = _mm_fmadd_ps(at[0], axes[0], world(object));
        let center = _mm_fmadd_ps(axes[1], at[1], center);
        let center = _mm_fmadd_ps(axes[2], at[2], center);
        let steep = each(axes, |axis| _mm_and_ps(axis, plain));
        let extent = _mm_mul_ps(by[0], steep[0]);
        let extent = _mm_fmadd_ps(by[1], steep[1], extent);
        let extent = _mm_fmadd_ps(by[2], steep[2], extent);
        *out = [_mm_sub_ps(center, extent), _mm_add_ps(center, extent)];
    }
}

impl Far {
    unsafe fn now(main: u64, views: u64) -> Self {
        unsafe {
            let base = base();
            let camera = read::<i32>(base + CAMERA_INDEX) as isize * CAMERA_SIZE as isize;
            let at = read::<__m128>((base + CAMERAS + 0xf0).wrapping_add_signed(camera));
            let options: unsafe extern "win64" fn() -> usize = title(0x4f2_b4a0);
            let options = options();
            let eye = |reach: f32| _mm_insert_ps::<0x30>(at, _mm_set_ss(reach));
            Self {
                views,
                loaders: read(base + LOADERS),
                main,
                eye: [eye(read(options + 0xe4)), eye(read(options + 0x11c))],
                reach: read(base + REACH),
            }
        }
    }

    unsafe fn drops(&self, line: &Line, object: usize) -> bool {
        unsafe {
            let class = line.class();
            if class == 3 {
                let reach: Reach = title(0x4f2_b550);
                if reach(object, line.views >> 8 & self.main != 0, self.reach) {
                    return true;
                }
            }
            let kept = line.tier() != 4
                || class == 4
                || class == 12 && read::<u8>(object + 0x95) & 0x20 != 0
                || read::<u8>(object + 0xb3) & 2 != 0;
            if kept {
                return false;
            }
            let mut space = [_mm_setzero_ps(); 2];
            bounds(object, &mut space);
            let [low, high] = space;
            let eye = self.eye[usize::from(read::<u8>(object + 0x94) & 1)];
            let half = _mm_set1_ps(0.5);
            let zero = _mm_setzero_ps();
            let plain = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
            let away = _mm_fnmadd_ps(_mm_add_ps(high, low), half, eye);
            let reach = _mm_mul_ps(eye, eye);
            let away = _mm_fmadd_ps(half, _mm_sub_ps(low, high), _mm_and_ps(plain, away));
            let away = _mm_max_ps(zero, away);
            let away = _mm_blend_ps::<8>(_mm_mul_ps(away, away), zero);
            let away = _mm_hadd_ps(away, away);
            let away = _mm_hadd_ps(away, away);
            let past = _mm_cmp_ps::<_CMP_NLE_US>(away, _mm_permute_ps::<0xff>(reach));
            _mm_movemask_ps(past) != 0
        }
    }

    #[inline(always)]
    unsafe fn trim(&self, line: &mut Line, object: usize) {
        unsafe {
            if self.drops(line, object) {
                line.views &= !(self.views << 8);
                if line.views >> 8 & !self.loaders == 0 {
                    line.kind |= LOADING;
                }
            }
        }
    }
}

unsafe fn proxy(object: usize) {
    unsafe {
        let find: unsafe extern "win64" fn(u32) -> usize = title(0x25e_64f0);
        let found = find(read(object + 0x9c));
        if found != 0 {
            write(found + 0x2c, read::<u8>(found + 0x2c) | 4);
        }
    }
}

unsafe fn hold(line: &Line, object: usize, shown: bool) {
    unsafe {
        if !shown {
            let mut at = _mm_setzero_ps();
            let eye: Eye = title(0x4f2_b0e0);
            let near: Near = title(0x4f2_b390);
            eye(&mut at);
            if !near(&at, line.object, line.flags) {
                return;
            }
        }
        if object != 0 {
            let hold: Hold = title(0x4f2_b340);
            hold(line.class() as u32, object);
        }
    }
}

#[inline(always)]
fn loads(class: usize, state: u8) -> bool {
    class != 2 || state & 0x3e == 0x18
}

unsafe fn chunk(lines: &mut [Line], masks: &Masks, viewer: &Viewer, pools: &mut [Pool; 16]) {
    unsafe {
        let base = base();
        let mut marks = Marks {
            words: 0,
            word: 0,
            bits: 0,
        };
        let mut asks = [const { std::mem::MaybeUninit::<Ask>::uninit() }; CHUNK];
        let mut makes = [const { std::mem::MaybeUninit::<Make>::uninit() }; CHUNK];
        let (mut asked, mut made) = (0, 0);
        let count = lines.len();
        for i in 0..count {
            if i + AHEAD < count {
                let next = lines.get_unchecked(i + AHEAD).object();
                if next != 0 {
                    for at in [0x20, 0x90, 0xc8] {
                        fetch(next.wrapping_add(at));
                    }
                }
            }
            let line = lines.get_unchecked_mut(i);
            let object = line.object();
            let in_zone = viewer.in_mirror_zone(object, line.distance);
            let shown = line.views >> 8;
            if shown & masks.far.views != 0 && !in_zone {
                masks.far.trim(line, object);
            }
            let shown = line.views >> 8;
            let class = line.class();
            if object != 0 && line.kind & LOADING != 0 {
                let fade = line.views as u8;
                if read::<u8>(object + 0x90) != fade {
                    write(object + 0x90, fade);
                }
                let state = read::<u8>(object + 0x94);
                if state & 0x40 != 0 {
                    write(object + 0x94, state & 0xbf);
                }
            }
            let main = shown & masks.main != 0;
            if main && line.kind & PROXIED != 0 {
                if object != 0 {
                    proxy(object);
                }
                line.flags &= !LIVE;
                continue;
            }
            let lit = shown & masks.lit != 0;
            if object != 0 {
                let pool = pools.get_unchecked_mut(class);
                if pool.first == 0 {
                    let at = read::<usize>(base + POOLS + class * 8);
                    *pool = Pool {
                        first: read(at),
                        div: FastDiv::new(read::<u32>(at + 8)),
                        marks_words: read::<usize>(base + MARKS + class * 16),
                    };
                }
                let index = pool.div.div((object - pool.first) as u64) as usize;
                let bits = 8
                    | u32::from(main)
                    | u32::from(lit) << 1
                    | u32::from((shown & masks.rest != 0) || in_zone) << 2;
                marks.add(pool.marks_words, index, bits);
            }
            if line.kind & HELD != 0 {
                hold(line, object, main || lit || in_zone);
            }
            if object == 0 || STREAMED >> class & 1 == 0 {
                continue;
            }
            if read::<usize>(object + 0x28) != 0 {
                if RANKED >> class & 1 != 0 {
                    let rank = viewer.rank(line, object, main, viewer.flags, std::ptr::null_mut());
                    write(object + 0xc8, rank);
                }
                continue;
            }
            let model = read::<usize>(object + 0x20);
            if model == 0 || !loads(class, read(object + 0xb4)) {
                continue;
            }
            let state = read::<u8>(model + 0x84);
            let ready = state & 8 != 0;
            if !ready && state & 0x40 != 0 {
                continue;
            }
            let flags = if ready || line.kind & URGENT == 0 {
                viewer.flags
            } else {
                viewer.flags | 2
            };
            let mut skip = 0;
            let rank = viewer.rank(line, object, main, flags, &mut skip);
            let rank = if rank > 0.0 { rank } else { 0.0 };
            let least: f32 = read(base + LIMITS + usize::from(read::<u8>(object + 0x96) & 15) * 4);
            if least > rank || skip != 0 {
                continue;
            }
            if ready {
                makes[made].write(Make {
                    object,
                    rank,
                    rest: 0,
                });
                made += 1;
            } else {
                let owner = usize::from(read::<u8>(object + 0x30));
                let at = read::<usize>(base + POOLS + owner * 8);
                let index = (object - read::<usize>(at)) as u64 / u64::from(read::<u32>(at + 8));
                let index = index as u32 & LOCAL;
                let turn = read::<u32>(read::<usize>(at + 0x28) + index as usize * 4) << 5;
                asks[asked].write(Ask {
                    object,
                    id: (owner as u32 & 31) << 17 | index | turn & 0xffc0_0000,
                    rank,
                    main: u8::from(line.views >> 8 & masks.loads != 0),
                    rest: [0; 7],
                });
                asked += 1;
            }
        }
        marks.flush();
        if asked != 0
            && let Some((at, room)) = ASKS.reserve(asked)
        {
            let to = read::<usize>(base + ASKED) as *mut Ask;
            std::ptr::copy_nonoverlapping(asks.as_ptr().cast(), to.add(at), room);
        }
        if made != 0
            && let Some((at, room)) = MAKES.reserve(made)
        {
            let to = (base + MADE) as *mut Make;
            std::ptr::copy_nonoverlapping(makes.as_ptr().cast(), to.add(at), room);
        }
    }
}

struct Masks {
    main: u64,
    lit: u64,
    rest: u64,
    loads: u64,
    far: Far,
}

pub(super) unsafe fn emit(lines: &mut [Line]) {
    unsafe {
        let base = base();
        let mask = |at: usize| AtomicU64::from_ptr((base + at) as *mut u64).load(Ordering::Relaxed);
        let main = mask(MAIN[0]) | mask(MAIN[1]);
        let distant = mask(DISTANT);
        let loader = each(LOADER, |at| read::<u8>(base + at) & 63);
        let masks = Masks {
            main,
            lit: mask(LIT[0]) | mask(LIT[1]),
            rest: distant | mask(CASCADES),
            loads: 1 << loader[0] | 1 << loader[1],
            far: Far::now(mask(MAIN[1]), distant),
        };
        let viewer = Viewer::now();
        let mut pools = [Pool {
            first: 0,
            div: FastDiv::new(1),
            marks_words: 0,
        }; 16];
        for part in lines.chunks_mut(CHUNK) {
            chunk(part, &masks, &viewer, &mut pools);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FastDiv, loads};

    #[test]
    fn fast_div_matches_exact_u64_division() {
        let divisors: Vec<u32> = (1..=512)
            .chain([
                768,
                1023,
                1024,
                1025,
                4096,
                65535,
                65536,
                1 << 20,
                (1 << 31) - 1,
                1 << 31,
                (1 << 31) + 1,
                u32::MAX,
            ])
            .collect();
        let dividends: &[u64] = &[
            0,
            1,
            2,
            3,
            7,
            15,
            16,
            17,
            255,
            256,
            1023,
            1024,
            65535,
            65536,
            1_000_000,
            u32::MAX as u64 - 1,
            u32::MAX as u64,
            u32::MAX as u64 + 1,
            (1u64 << 48) - 1,
            1u64 << 48,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        for d in divisors {
            let fd = FastDiv::new(d);
            for &n in dividends {
                assert_eq!(fd.div(n), n / u64::from(d), "n={n} d={d}");
            }
            for k in 0u64..8 {
                for off in [0u64, 1, u64::from(d).saturating_sub(1)] {
                    let n = k.saturating_mul(u64::from(d)).saturating_add(off);
                    assert_eq!(fd.div(n), n / u64::from(d), "n={n} d={d}");
                }
            }
        }
    }

    #[test]
    fn a_parked_object_asks_for_its_full_model() {
        let cases = [
            ("parked", 2, 0x18, true),
            ("parked, other bits set", 2, 0xd9, true),
            ("not parked", 2, 0, false),
            ("another state", 2, 0x1a, false),
            ("another class", 3, 0, true),
            ("another class, same state", 3, 0x18, true),
        ];
        for (name, class, state, want) in cases {
            assert_eq!(loads(class, state), want, "case {name}");
        }
    }
}
