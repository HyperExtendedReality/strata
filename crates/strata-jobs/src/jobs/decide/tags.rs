use crate::jobs::image::{base, over, unchanged};
use std::arch::x86_64::*;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;

type Told = unsafe extern "win64" fn(*mut u8, *mut Answer);

const ALWAYS: u32 = 0x2c7f_d7de;
const ALWAYS_MARK: i8 = 0x5e;
const ALWAYS_GROUP: u32 = 0x58_ffaf;
const IDLE: [u32; 2] = [0xde7e_cd51, 0x2558_4db6];
const SPARED: u32 = 0x61ff_af49;
const LATER: u32 = 0xb4c7_079c;
const VACANT: i8 = i8::MIN;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TOLD: OnceLock<Told> = OnceLock::new();

#[repr(C)]
struct State {
    tags: *const Tags,
    _8: [u32; 2],
    waits: [u32; 2],
    _18: [u8; 2],
    result: u8,
}

#[repr(C)]
struct Tags {
    groups: u32,
    _4: [u32; 3],
    first: *const Group,
}

#[repr(C, align(16))]
struct Group {
    marks: [i8; 16],
    tags: [u32; 16],
}

#[derive(Default)]
#[repr(C)]
struct Answer {
    asked: usize,
    list: usize,
    name: u32,
}

#[repr(C)]
struct List {
    _0: u32,
    count: u32,
    offset: usize,
}

const _: () = {
    assert!(std::mem::offset_of!(State, waits) == 0x10);
    assert!(std::mem::offset_of!(State, result) == 0x1a);
    assert!(size_of::<Group>() == 0x50);
};

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn same(group: *const Group, tag: u32) -> u32 {
    unsafe {
        let tags = (&raw const (*group).tags).cast::<__m256i>();
        let tag = _mm256_set1_epi32(tag as i32);
        let low = _mm256_cmpeq_epi32(_mm256_loadu_si256(tags), tag);
        let high = _mm256_cmpeq_epi32(_mm256_loadu_si256(tags.add(1)), tag);
        let bits = |half| _mm256_movemask_ps(_mm256_castsi256_ps(half)) as u32;
        bits(low) | bits(high) << 8
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn marked(group: *const Group, mark: i8) -> u32 {
    unsafe {
        let marks = _mm_load_si128((&raw const (*group).marks).cast());
        _mm_movemask_epi8(_mm_cmpeq_epi8(marks, _mm_set1_epi8(mark))) as u32
    }
}

#[target_feature(enable = "avx2")]
unsafe fn test(told: Told, entity: *mut u8, state: *mut State) -> u8 {
    unsafe {
        let tags = (*state).tags;
        let (groups, first) = ((*tags).groups, (*tags).first);
        if groups != 0 {
            let mut at = ALWAYS_GROUP;
            loop {
                at &= groups - 1;
                let group = first.add(at as usize);
                if marked(group, ALWAYS_MARK) & same(group, ALWAYS) != 0 {
                    (*state).result |= 1;
                    return 1;
                }
                if marked(group, VACANT) != 0 {
                    break;
                }
                at += 1;
            }
        }
        let mut answer = Answer::default();
        told(entity, &mut answer);
        let list = std::ptr::with_exposed_provenance::<List>(answer.list);
        let mut own: &[u32] = &[];
        if !list.is_null() {
            let count = (*list).count & 0x7fff_ffff;
            if count != 0 {
                let start = list.wrapping_byte_add(8).wrapping_byte_add((*list).offset);
                own = std::slice::from_raw_parts(start.cast(), count as usize);
            }
        }
        let mut later = 0;
        let mut spared = false;
        let mut hit = false;
        for &tag in own {
            spared |= tag == SPARED;
            hit |= IDLE.contains(&tag);
            if tag == LATER {
                later = 2;
            }
        }
        if !spared && !own.is_empty() {
            hit &= (*state).waits == [0; 2];
            for index in 0..groups as usize {
                if hit {
                    break;
                }
                let group = first.add(index);
                let found = own.iter().fold(0, |found, &tag| found | same(group, tag));
                hit = found & !marked(group, VACANT) != 0;
            }
            if hit {
                (*state).result |= 1;
                return 1;
            }
        }
        (*state).result = (*state).result & 0xfd | later;
        0
    }
}

unsafe extern "win64" fn tagged(entity: *mut u8, _: usize, state: *mut State) -> u8 {
    unsafe { test(*TOLD.get().unwrap_unchecked(), entity, state) }
}

pub(super) fn install() {
    if !is_x86_feature_detected!("avx2")
        || !unchanged(
            0x4de_bf10,
            0x4de_c23e,
            "431f8cb702f2cb2453462af4c7144b272f59a9b6817a32c8a364f412b16d4214",
        )
        || !unchanged(
            0x8c80,
            0x8ccb,
            "cec91022214eadd0ff93d0ce522360913fa38bfd6524999bcf38a71ea9d87a28",
        )
        || !unchanged(
            0x615_9672,
            0x615_9673,
            "684200d461e94e063925de567369dd89b8c1959b6f94ec8e740edf4c2bd21396",
        )
    {
        crate::log::warn!("animation tags: keeping the title's own");
        return;
    }
    let told = unsafe { std::mem::transmute::<usize, Told>(base() + 0x8c80) };
    if TOLD.set(told).is_err() {
        return;
    }
    over(
        "animation_tags",
        0x4de_bf10,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
        &[],
        tagged as *const () as usize,
        &ORIGINAL,
    );
}
