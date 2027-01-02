use super::{base, call, fetch, fetch_owned, global, place, read, title};
use crate::jobs::fan::fan;
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;

type Task = unsafe extern "win64" fn();
type Truth = unsafe extern "win64" fn() -> u8;
type Place = unsafe extern "win64" fn() -> usize;
type Reset = unsafe extern "win64" fn(usize);
type Mark = unsafe extern "win64" fn(u32);
type Append = unsafe extern "win64" fn(usize, usize);
type Drawn = unsafe extern "win64" fn(usize, u32) -> u8;

const GATHER: usize = 0x50e_cfd0;
const PIECE: usize = 192;
const FAR: usize = 14;
const NEAR: usize = 7;
const TURN: usize = 8;

const ROWS: usize = 0x9c;
const ROOM: usize = 0x98;
const LIST: usize = 0xa0;
const LINKED: usize = 0x114;
const LIMIT: usize = 0x104;

const PROP: u32 = 4;
const CAR: u32 = 2;
const PERSON: u32 = 3;
const RIDER: u32 = 10;

const HELD: u16 = 0x4000;
const FADES: u64 = 1 << 15;
const CAR_LIT: u32 = 55;
const CAR_KIND: u64 = 1 << 57;
const PERSON_WET: u32 = 53;
const CAR_OPEN: u64 = 1 << 54;
const STYLE: u64 = 0x3c << 56;
const PLAIN: u32 = 1 << 21;
const WATER: u64 = 0x9b0d_a3c6_67d3_272c;

#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    draw: usize,
    key: u64,
    tag: u32,
    model: u32,
}

const _: () = assert!(size_of::<Row>() == 24);

#[derive(Clone, Copy)]
struct Parts {
    stride: usize,
    rows: usize,
    pools: usize,
}

impl Parts {
    unsafe fn of(rva: usize) -> Self {
        unsafe {
            Self {
                stride: global::<u32>(rva + 0x14) as usize,
                rows: global(rva + 0x20),
                pools: global(rva + 0x30),
            }
        }
    }

    #[inline(always)]
    fn row(&self, handle: u32) -> usize {
        self.rows + (handle as usize & 0x1_ffff) * self.stride * 2
    }

    #[inline(always)]
    unsafe fn slot(&self, handle: u32, part: usize) -> Option<usize> {
        let slot = unsafe { read::<u16>(self.row(handle) + part * 2) };
        (slot != u16::MAX).then_some(slot as usize)
    }

    #[inline(always)]
    unsafe fn find(&self, handle: u32, part: usize) -> Option<usize> {
        unsafe {
            let slot = self.slot(handle, part)?;
            let pool = self.pools + part * 16;
            let at = read::<usize>(pool).wrapping_add(slot * read::<usize>(pool + 8));
            (at != 0).then_some(at)
        }
    }

    #[inline(always)]
    unsafe fn has(&self, handle: u32, part: usize) -> bool {
        unsafe { self.slot(handle, part).is_some() && read::<usize>(self.pools + part * 16) != 0 }
    }
}

#[inline(always)]
fn kind(handle: u32) -> u32 {
    handle >> 17 & 0x1f
}

unsafe fn linked(handle: u32) -> Option<usize> {
    unsafe {
        let parts = 0xabb_f3b0 + kind(handle) as usize * 0x238;
        if global::<u32>(parts + 0x14) == 0 {
            return None;
        }
        match global::<u8>(parts + 0x39) {
            u8::MAX => None,
            part => {
                let link = Parts::of(parts).find(handle, part as usize)?;
                let other = read::<usize>(link + 0x10);
                if other == 0 {
                    return None;
                }
                let draw = read::<usize>(other + 0x28);
                (draw != 0).then_some(draw)
            }
        }
    }
}

struct Scene {
    list: usize,
    out: usize,
    detail: u64,
    near: bool,
    levels: u32,
    skip_hidden: bool,
    holds: bool,
    view: usize,
    reach: f32,
    linked: bool,
    tagged: bool,
    styled: u32,
    cars: Parts,
    props: Parts,
    people: Parts,
    still: usize,
    shut: usize,
}

impl Scene {
    #[inline(always)]
    fn item(&self, i: usize) -> usize {
        self.list + i * 0x20
    }

    #[inline(always)]
    unsafe fn far(&self, i: usize) {
        unsafe {
            let (entity, draw) = (read::<usize>(self.item(i)), read::<usize>(self.item(i) + 8));
            fetch(self.item(i) + 0x100);
            for part in [0, 0x34, 0x9c, 0xb4] {
                fetch(entity.wrapping_add(part));
            }
            fetch(draw.wrapping_add(0x12b));
            fetch(draw.wrapping_add(0x138));
        }
    }

    #[inline(always)]
    unsafe fn near(&self, i: usize, marks: &mut [usize; TURN]) {
        unsafe {
            let (entity, draw) = (read::<usize>(self.item(i)), read::<usize>(self.item(i) + 8));
            if draw == 0 {
                return;
            }
            let kind = u32::from(read::<u8>(entity + 0x30));
            let mark = Self::mark(entity, kind);
            marks[i % TURN] = mark;
            fetch(mark >> 3);
            if !matches!(kind, CAR | PERSON) {
                let look = read::<usize>(entity + 0x20);
                fetch(look.wrapping_add(0x60));
                fetch(look.wrapping_add(0xb8));
            }
            let parts = match kind {
                CAR => {
                    fetch(entity + 0xfa);
                    &self.cars
                }
                PROP => {
                    fetch(entity + 0xc0);
                    &self.props
                }
                _ => return,
            };
            fetch(draw + 0xf0);
            fetch(parts.row(read(entity + 0x9c)));
        }
    }

    #[inline(always)]
    unsafe fn mark(entity: usize, kind: u32) -> usize {
        unsafe {
            let pool = global::<usize>(0xabb_e7c0 + kind as usize * 8);
            let marks = global::<usize>(0xab7_5fb0 + kind as usize * 16);
            let index = (entity - read::<usize>(pool)) as u64 / u64::from(read::<u32>(pool + 8));
            marks * 8 + (index as u32).wrapping_mul(4) as usize
        }
    }

    #[inline(always)]
    unsafe fn marks(mark: usize) -> u32 {
        unsafe { read::<u32>((mark >> 5) * 4) >> (mark & 31) }
    }

    #[target_feature(enable = "avx2,f16c")]
    unsafe fn still(&self, entity: usize, handle: u32) -> u32 {
        const TINY: u16 = 12;
        unsafe {
            if read::<u16>(entity + 0xc0) == TINY || read::<u16>(entity + 0xc2) == TINY {
                let part = match kind(handle) {
                    PROP => self.props.find(handle, 5),
                    _ => None,
                };
                if let Some(part) = part {
                    if read::<u8>(part + 0x65) & 0xc0 != 0 || read::<u8>(part + 0x80) != 0 {
                        return 0;
                    }
                    let bounds = read::<usize>(part + 0x40);
                    let half = |at: usize| {
                        let half = _mm_cvtsi32_si128(i32::from(read::<u16>(bounds + at)));
                        _mm_cvtss_f32(_mm_cvtph_ps(half))
                    };
                    let apart = half(0xea) - half(0xe6);
                    return u32::from(apart == 0.0 || apart.is_nan());
                }
            }
            read::<u32>(entity + 0xb4) >> 31
        }
    }

    #[inline(always)]
    unsafe fn open(&self, item: usize) -> Option<(usize, usize)> {
        unsafe {
            let (entity, draw) = (read::<usize>(item), read::<usize>(item + 8));
            if draw == 0 {
                return None;
            }
            let waiting = read::<u8>(draw + 0x12b);
            if waiting & 0x10 != 0 {
                ((draw + 0x12b) as *mut u8).write(waiting & 0xef);
            }
            let hidden = read::<u8>(draw + 0x138) == 0
                && self.skip_hidden
                && read::<u8>(draw + 0xac8) & 1 != 0;
            (!hidden).then_some((entity, draw))
        }
    }

    unsafe fn hold(&self, items: std::ops::Range<usize>) {
        unsafe {
            let count = (base() + 0x84c_e104) as *mut u32;
            let list = global::<usize>(0x84c_e108) as *mut usize;
            for i in items {
                if let Some((entity, _)) = self.open(self.item(i))
                    && read::<u16>(entity + 0x32) & HELD != 0
                {
                    let at = count.read();
                    count.write(at + 1);
                    list.add(at as usize).write(entity);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn detail(&self, item: usize, entity: usize, draw: usize, kind: u32, marks: u32) -> u64 {
        unsafe {
            let bits = read::<u16>(entity + 0x32);
            let detail = self.detail * 2 + 1 + u64::from(bits & 0x800 != 0);
            if self.detail == 0 {
                return detail;
            }
            let distance = read::<f32>(item + 0x18);
            if matches!(kind, PROP | CAR)
                && read::<f32>(draw + 0xf0) >= read::<f32>(self.view + 0x7c)
                && distance > self.reach
            {
                return detail;
            }
            if read::<u8>(entity + 0xb3) & 2 != 0 {
                return detail;
            }
            let level = match u32::from(read::<u16>(entity + 0x96) & 0xf) {
                5 => 0,
                level => level,
            };
            if level > self.levels {
                return detail & !1;
            }
            let detail = detail & if kind == PROP && level != 0 { 7 } else { 5 };
            let close = self.near
                && match kind {
                    CAR => true,
                    PERSON => {
                        let handle = read::<u32>(entity + 0x9c);
                        !(self::kind(handle) == PERSON && self.people.has(handle, 5))
                    }
                    _ => false,
                }
                && marks & 2 == 0
                && read::<f32>(self.view + 0x6c) >= distance;
            detail + u64::from(close) * 8
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    unsafe fn row(&self, item: usize, mark: usize, held: &mut bool) -> Option<Row> {
        unsafe {
            let (entity, draw) = self.open(item)?;
            *held |= self.holds && read::<u16>(entity + 0x32) & HELD != 0;
            let kind = u32::from(read::<u8>(entity + 0x30));
            let handle = read::<u32>(entity + 0x9c);
            let marks = Self::marks(mark);
            let (mut bound, mut leads, mut follows) = (false, false, false);
            match kind {
                PROP => {
                    if let Some(other) = linked(handle) {
                        let class = read::<u8>(other + 0x138);
                        follows = class == 1 && read::<u8>(other + 0xb60) & 0x10 != 0;
                        bound = class == 0 || class == 1 && !follows;
                    }
                }
                RIDER => {
                    let link = read::<usize>(entity + 0x100);
                    let other = if link == 0 { 0 } else { read(link + 0x28) };
                    if other != 0 && read::<u8>(other + 0x138) == 1 {
                        leads = read::<u8>(other + 0xb60) & 0x10 != 0;
                        bound = true;
                    }
                }
                _ => {}
            }
            let detail = self.detail(item, entity, draw, kind, marks);
            if detail == 0 {
                return None;
            }
            let bits = u32::from(read::<u16>(entity + 0x32));
            let group = match bound {
                true if leads && bits & 0x2000 != 0 => 2,
                true => 0x80,
                false => bits >> 10 & 0xc,
            };
            let tag = u32::from(read::<u16>(item + 0x1e));
            let draw = read::<usize>(entity + 0x28);
            let level = u64::from(read::<u16>(entity + 0x96));
            let class = u32::from(read::<u8>(draw + 0x138));
            let level = if matches!(level & 0xf, 0 | 5) {
                0
            } else {
                level & 7
            };
            if level != 0 && class == 2 {
                return None;
            }
            let mut key = detail << 17 & 0xf_ffff_fffe_0000
                | u64::from((tag & 0x1f).trailing_zeros() << 3 & 0x38)
                | u64::from(group << 6)
                | level;
            let prop = self::kind(handle) == PROP;
            if prop && self.props.has(handle, 5) {
                let part = self.props.find(handle, 5).unwrap_or(0);
                let size = read::<u16>(read::<usize>(part + 0x40) + 0xea);
                key |= u64::from(size & 0x7fff <= 0x7c00) << 14;
            }
            if self.linked && tag & 0x1fe0 == 0x20 {
                key |= FADES;
            }
            key |= u64::from(marks & 1) << 52;
            key |= u64::from(read::<u32>(entity + 0x34) & 0x20) << 52;
            key |= u64::from(follows) << 56;
            let mut paint = if self.tagged {
                (tag >> 5) << 24 | tag << 9 & 0x40_0000
            } else {
                0xff00_0000
            };
            if self::kind(handle) == CAR && self.cars.has(handle, 0x30) {
                let car = self.cars.find(handle, 0x30).unwrap_or(0);
                let doors = read::<u8>(car + 0x610);
                let open = doors & 1 == 0 || doors & 2 != 0 && read::<f32>(car + 0x514) != 0.0;
                key = key & !CAR_OPEN | u64::from(open) << 54;
            }
            let mut model = u32::MAX;
            match kind {
                CAR => {
                    let lit = self::kind(handle) == CAR && self.cars.has(handle, 0x27);
                    key = key & !(1 << CAR_LIT) | u64::from(lit) << CAR_LIT;
                    if !(9..12).contains(&read::<u8>(entity + 0xfa)) {
                        key &= !CAR_KIND;
                    }
                }
                PERSON => {
                    let wet = u64::from(read::<u16>(draw + 0xac8) >> 12 & 1);
                    key = key & !(1 << PERSON_WET) | wet << PERSON_WET;
                }
                _ if read::<u32>(self.out + 0xf0) == self.styled
                    || matches!(class, 0x12 | 0x14) =>
                {
                    let look = read::<usize>(entity + 0x20);
                    key &= !STYLE;
                    key |= u64::from(read::<u16>(look + 0xb8) >> 14) << 58;
                    key |= u64::from(read::<u64>(look + 0x60) == WATER) << 61;
                    model = read(look + 0xbc);
                    if matches!(class, 0x12 | 0x14) {
                        paint = paint & !PLAIN | self.plain(look, handle);
                    }
                }
                _ => {}
            }
            let shown = if paint & PLAIN != 0 {
                0
            } else {
                match read::<usize>(read::<usize>(entity) + 0x2f0) {
                    method if method == self.still => 0,
                    method if method == self.shut => self.still(entity, handle),
                    method => {
                        let drawn = std::mem::transmute::<usize, Drawn>(method);
                        u32::from(drawn(entity, (key >> 3) as u32 & 7))
                    }
                }
            };
            Some(Row {
                draw,
                key: key & !0x1_0000 | u64::from(shown << 16),
                tag: paint,
                model,
            })
        }
    }

    #[cold]
    unsafe fn plain(&self, look: usize, handle: u32) -> u32 {
        type Look = unsafe extern "win64" fn(usize, *mut u32);
        unsafe {
            if read::<u32>(look + 0x50) >> 9 & 1 == 0 {
                return 0;
            }
            let part = match kind(handle) {
                PROP => self.props.find(handle, 1),
                _ => None,
            };
            let mut found = 0;
            title::<Look>(0x4_97c0)(look, &raw mut found);
            match part {
                Some(part) if found != 0 => {
                    let state = read::<u8>(part + 0x1da);
                    if read::<u8>(part + 0x1d9) != 0 || state & 2 == 0 {
                        u32::from(state & 1) << 21
                    } else {
                        PLAIN
                    }
                }
                _ => 0,
            }
        }
    }

    unsafe fn gather(&self, count: usize) {
        #[repr(align(64))]
        struct Kept([std::sync::atomic::AtomicU32; 16]);
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        const MOST: usize = 128;
        let rows = unsafe { read::<usize>(self.out + LIST) };
        let pieces = count.div_ceil(PIECE).min(MOST);
        let size = count.div_ceil(pieces);
        let kept = [const { Kept([const { AtomicU32::new(0) }; 16]) }; MOST / 16];
        let kept = |piece: usize| &kept[piece / 16].0[piece % 16];
        fan(pieces as u32, &|piece| {
            let piece = piece as usize;
            let start = piece * size;
            let end = (start + size).min(count);
            let mut to = (rows as *mut Row).wrapping_add(start);
            let mut held = false;
            let mut marks = [0; TURN];
            unsafe {
                for i in start..(start + FAR).min(end) {
                    self.far(i);
                }
                for i in start..(start + NEAR).min(end) {
                    self.near(i, &mut marks);
                }
                for i in start..end {
                    if i + FAR < end {
                        self.far(i + FAR);
                    }
                    if i + NEAR < end {
                        self.near(i + NEAR, &mut marks);
                    }
                    fetch_owned(to as usize + 0x140);
                    if let Some(row) = self.row(self.item(i), marks[i % TURN], &mut held) {
                        to.write(row);
                        to = to.add(1);
                    }
                }
            }
            let wrote = (to as usize - rows) / size_of::<Row>() - start;
            kept(piece).store(wrote as u32 | u32::from(held) << 31, Relaxed);
        });
        let mut total = 0;
        for piece in 0..pieces {
            let from = piece * size;
            let wrote = kept(piece).load(Relaxed);
            if wrote >> 31 != 0 {
                unsafe { self.hold(from..(from + size).min(count)) };
            }
            let wrote = wrote as usize & 0xffff;
            if from != total && wrote != 0 {
                let rows = rows as *mut Row;
                unsafe { rows.add(from).copy_to(rows.add(total), wrote) };
            }
            total += wrote;
        }
        let mut linked = 0;
        if self.linked {
            for i in 0..total {
                let key = unsafe { (*(rows as *const Row).add(i)).key };
                linked += u32::from(key & FADES != 0);
            }
        }
        unsafe {
            ((self.out + ROWS) as *mut u32).write(total as u32);
            ((self.out + LINKED) as *mut u32).write(linked);
        }
    }
}

unsafe fn extras(out: usize) {
    unsafe {
        let set = global::<usize>(0x856_4508);
        let groups = read::<usize>(set + 0x58);
        let slots = (read::<u32>(set + 0x50) << 4) as usize;
        for slot in 0..slots {
            let group = groups + (slot >> 4) * 0x110;
            if read::<u8>(group + (slot & 0xf)) != 0x80 {
                let light = read::<usize>(group + (slot & 0xf) * 16 + 0x18);
                title::<Append>(0x326_da50)(out, light);
            }
        }
    }
}

unsafe fn wire(out: usize) {
    unsafe {
        let device = global::<usize>(0x8fd_c570);
        if read::<i32>(device + 8) < 5 || read::<usize>(device + 0x248) == 0 {
            return;
        }
        let owner = title::<Place>(0x328_5820);
        let made = owner();
        let wired = (base() + 0x852_7e01) as *mut u8;
        if made != 0 && wired.read() & 1 == 0 {
            wired.write(1);
            title::<Append>(0x17e_1b50)(out, made);
            ((owner() + 0xd8) as *mut usize).write(out);
        }
    }
}

unsafe fn run() -> bool {
    unsafe {
        let out = global::<usize>(0x852_7dc8);
        if out == 0 {
            return false;
        }
        let focused = global::<usize>(0x840_d910) != 0 && read::<u8>(out + 0xee) & 1 != 0;
        let owned = global::<f32>(0xab4_8f28) > global::<f32>(0x5fc_6edc);
        if focused || owned {
            return false;
        }
        if title::<Truth>(0x522_0e10)() == 0 {
            return true;
        }
        title::<Mark>(0x4fa_b4b0)(1);
        let frame = global::<i32>(0xa21_0d10) as usize;
        let turn = read::<u32>(global::<usize>(0x852_7dd0) + 0xc) as usize;
        let list = global::<usize>(0x97d_fe58 + frame * 0x548 + turn * 24 + 0x210);
        ((base() + 0x852_7e00) as *mut u8).write(0);
        let view = title::<Place>(0x4f2_b4a0)();
        let near = title::<Truth>(0x22_c900)() != 0;
        title::<Reset>(0x22_c920)(out);
        let count = read::<i32>(list + 0x24).max(0) as usize;
        if count > read::<u32>(out + ROOM).min(read(out + LIMIT)) as usize {
            return false;
        }
        if count != 0 {
            let detail = u64::from(global::<u8>(0x852_7e02));
            Scene {
                list: read(list + 0x28),
                out,
                detail,
                near,
                levels: global(0x6ad_e5b8),
                skip_hidden: global::<f32>(0xab4_8ea4) > 0.0,
                holds: global::<u8>(0x84c_e860) != 0
                    && (global::<u8>(0x8d5_9c28) | global::<u8>(0x8d5_9c29)) & 1 == 0,
                view,
                reach: global::<f32>(0x615_a404) * read::<f32>(view + 0xe4),
                linked: read::<usize>(out + 0xe0) != 0,
                tagged: read::<u8>(out + 0xe8) != 0,
                styled: if global::<u8>(0x840_dc58) != 0 {
                    0x2001
                } else {
                    0
                },
                cars: Parts::of(0xabb_dfd0),
                props: Parts::of(0xabb_e010),
                people: Parts::of(0xabb_eeb8),
                still: base() + 0x503_f490,
                shut: base() + 0x556_f7a0,
            }
            .gather(count);
        }
        extras(out);
        wire(out);
        title::<Mark>(0x4da_28d0)(1);
        true
    }
}

unsafe extern "win64" fn gather() {
    unsafe {
        if !(run()) {
            title::<Task>(GATHER)();
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")) {
        return Ok(());
    }
    let gather = call(
        "shown_gather",
        0x22_9a38,
        GATHER,
        gather as *const () as usize,
    );
    place("shown", &[], &[gather])?;
    Ok(())
}
