use crate::patching::{
    near,
    replace::{ReplaceError, patch_group},
};
use std::arch::x86_64::*;

#[repr(C)]
struct Objects {
    _header: usize,
    handles: *mut u64,
    ids: *mut u32,
    distances: *mut u32,
    fields: [*mut u32; 10],
    _unused: [usize; 3],
    extra: *mut u32,
    _reserved: [usize; 2],
    flags: *mut u32,
    hits: *mut u64,
    hidden: *mut u64,
    _padding: usize,
    indices: *mut i32,
}

const _: () = {
    assert!(std::mem::offset_of!(Objects, fields) == 0x20);
    assert!(std::mem::offset_of!(Objects, extra) == 0x88);
    assert!(std::mem::offset_of!(Objects, flags) == 0xa0);
    assert!(std::mem::offset_of!(Objects, hidden) == 0xb0);
    assert!(std::mem::offset_of!(Objects, indices) == 0xc0);
};

const fn shuffles<const N: usize>(width: usize) -> [[u8; 16]; N] {
    let mut table = [[0x80; 16]; N];
    let mut i = 0;
    while i < N {
        let mut mask = i;
        let mut out = 0;
        while mask != 0 {
            let start = mask.trailing_zeros() as usize * width;
            let mut j = 0;
            while j < width {
                table[i][out] = (start + j) as u8;
                out += 1;
                j += 1;
            }
            mask &= mask - 1;
        }
        i += 1;
    }
    table
}

static WORDS: [[u8; 16]; 16] = shuffles(4);
static PAIRS: [[u8; 16]; 4] = shuffles(8);

#[inline(always)]
unsafe fn pack_pairs(dst: *mut u64, value: __m256i, mask: u32) {
    unsafe {
        let lo = (mask & 3) as usize;
        let hi = ((mask >> 2) & 3) as usize;
        let a = _mm_loadu_si128(PAIRS[lo].as_ptr().cast());
        let b = _mm_loadu_si128(PAIRS[hi].as_ptr().cast());
        let packed = _mm256_shuffle_epi8(value, _mm256_set_m128i(b, a));
        _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
        _mm_storeu_si128(
            dst.add(lo.count_ones() as usize).cast(),
            _mm256_extracti128_si256::<1>(packed),
        );
    }
}

#[inline(always)]
unsafe fn pack<const HANDLES: bool, const BOTH: bool>(
    dst: *mut Objects,
    src: *const Objects,
    i: usize,
    out: usize,
    mask: u32,
) {
    unsafe {
        let lo = (mask & 15) as usize;
        let next = out + lo.count_ones() as usize;
        let first = _mm_loadu_si128(WORDS[lo].as_ptr().cast());
        let last = _mm_loadu_si128(WORDS[((mask >> 4) & 15) as usize].as_ptr().cast());
        let order = _mm256_set_m128i(last, first);
        let store = |to: *mut u32, value: __m256i| {
            let packed = _mm256_shuffle_epi8(value, order);
            _mm_storeu_si128(to.add(out).cast(), _mm256_castsi256_si128(packed));
            if BOTH {
                _mm_storeu_si128(to.add(next).cast(), _mm256_extracti128_si256::<1>(packed));
            }
        };
        let copy = |to: *mut u32, from: *const u32| {
            let ptr = from.add(i);
            let value = if BOTH {
                _mm256_loadu_si256(ptr.cast())
            } else {
                _mm256_zextsi128_si256(_mm_loadu_si128(ptr.cast()))
            };
            store(to, value);
        };
        for field in 0..10 {
            copy((*dst).fields[field], (*src).fields[field]);
        }
        copy((*dst).extra, (*src).extra);
        if HANDLES {
            copy((*dst).ids, (*src).ids);
            if !(*src).distances.is_null() {
                copy((*dst).distances, (*src).distances);
            }
        }
        let lanes = _mm256_add_epi32(
            _mm256_set1_epi32(i as i32),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        );
        store((*dst).indices.cast(), lanes);
        let emit = |at: usize, to: usize, selected: u32| {
            let pairs = |target: *mut u64, source: *const u64| {
                pack_pairs(
                    target.add(to),
                    _mm256_loadu_si256(source.add(at).cast()),
                    selected,
                );
            };
            pairs((*dst).hidden, (*src).hidden);
            if HANDLES {
                pairs((*dst).handles, (*src).handles);
            }
        };
        emit(i, out, mask);
        if BOTH {
            emit(i + 4, next, mask >> 4);
        }
    }
}

#[inline(always)]
unsafe fn dense<const HANDLES: bool>(dst: *mut Objects, src: *const Objects, i: usize, out: usize) {
    unsafe {
        let copy = |to: *mut u32, from: *const u32| {
            _mm256_storeu_si256(to.add(out).cast(), _mm256_loadu_si256(from.add(i).cast()));
        };
        for field in 0..10 {
            copy((*dst).fields[field], (*src).fields[field]);
        }
        copy((*dst).extra, (*src).extra);
        if HANDLES {
            copy((*dst).ids, (*src).ids);
            if !(*src).distances.is_null() {
                copy((*dst).distances, (*src).distances);
            }
        }
        let lanes = _mm256_add_epi32(
            _mm256_set1_epi32(i as i32),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        );
        _mm256_storeu_si256((*dst).indices.add(out).cast(), lanes);
        for j in [0, 4] {
            let pairs = |to: *mut u64, from: *const u64| {
                _mm256_storeu_si256(
                    to.add(out + j).cast(),
                    _mm256_loadu_si256(from.add(i + j).cast()),
                );
            };
            pairs((*dst).hidden, (*src).hidden);
            if HANDLES {
                pairs((*dst).handles, (*src).handles);
            }
        }
    }
}

#[target_feature(enable = "avx2,popcnt")]
unsafe extern "win64" fn select<const HANDLES: bool>(
    dst: *mut Objects,
    src: *mut Objects,
    count: u32,
    view: *const u8,
) -> u32 {
    unsafe {
        let bit = 1i64.wrapping_shl(*view.add(0x718) as u32);
        let view_bit = _mm256_set1_epi64x(bit);
        let category = _mm256_set1_epi32((*view.add(0x726) as i32) << 23);
        let layer =
            _mm256_set1_epi32(i32::from(view.add(0x720).cast::<u16>().read_unaligned()) << 12);
        let required = _mm256_set1_epi32(1i32.wrapping_shl(*view.add(0x722) as u32));
        let zero = _mm256_setzero_si256();
        let slots = (count as usize).next_multiple_of(4);
        let mut out = 0;
        let mut initialized = 0;
        let mut i = 0;
        while i < slots {
            let both = slots - i >= 8;
            let lower = _mm256_loadu_si256((*src).hidden.add(i).cast());
            let upper = if both {
                _mm256_loadu_si256((*src).hidden.add(i + 4).cast())
            } else {
                lower
            };
            if _mm256_testc_si256(_mm256_and_si256(lower, upper), view_bit) != 0 {
                i += 8;
                continue;
            }
            let load = |p: *const u32| {
                if both {
                    _mm256_loadu_si256(p.add(i).cast())
                } else {
                    _mm256_zextsi128_si256(_mm_loadu_si128(p.add(i).cast()))
                }
            };
            let missing = |v, bits| _mm256_cmpeq_epi32(_mm256_and_si256(v, bits), zero);
            let tags = load((*src).fields[1]);
            let category_miss = missing(load((*src).fields[0]), category);
            let disabled = _mm256_cmpgt_epi32(tags, _mm256_set1_epi32(-1));
            let reject = _mm256_or_si256(
                _mm256_or_si256(disabled, category_miss),
                _mm256_or_si256(missing(tags, layer), missing(tags, required)),
            );
            let visible = |bits| {
                let clear = _mm256_cmpeq_epi64(_mm256_and_si256(bits, view_bit), zero);
                _mm256_movemask_pd(_mm256_castsi256_pd(clear)) as u32
            };
            let open = visible(lower) | if both { visible(upper) << 4 } else { 0 };
            let hidden = _mm256_movemask_ps(_mm256_castsi256_ps(reject)) as u32;
            let changed = open & hidden;
            if changed != 0 {
                let mark = |at: usize, mask, prior| {
                    let p = (*src).hidden.add(at).cast();
                    let hide = _mm256_and_si256(_mm256_cvtepi32_epi64(mask), view_bit);
                    _mm256_storeu_si256(p, _mm256_or_si256(prior, hide));
                };
                if changed & 15 != 0 {
                    mark(i, _mm256_castsi256_si128(reject), lower);
                }
                if changed >> 4 != 0 {
                    mark(i + 4, _mm256_extracti128_si256::<1>(reject), upper);
                }
            }
            let selected = open & !hidden;
            let group = |bits| if bits != 0 && bit < 0 { 15 } else { bits };
            let lo = group(selected & 15);
            let hi = group(selected >> 4);
            let valid = (1u32 << (count as usize - i).min(8)) - 1;
            let mask = (lo | (hi << 4)) & valid;
            if mask == 255 {
                initialized = out + 8;
                dense::<HANDLES>(dst, src, i, out);
            } else if lo != 0 && hi != 0 {
                initialized = out + (mask & 15).count_ones() as usize + 4;
                pack::<HANDLES, true>(dst, src, i, out, mask);
            } else if lo != 0 {
                initialized = out + 4;
                pack::<HANDLES, false>(dst, src, i, out, mask);
            } else if hi != 0 {
                initialized = out + 4;
                pack::<HANDLES, false>(dst, src, i + 4, out, mask >> 4);
            }
            out += mask.count_ones() as usize;
            i += 8;
        }
        if initialized != 0 {
            let clear = |at: usize| {
                _mm_storeu_si128((*dst).flags.add(at).cast(), _mm_setzero_si128());
                _mm256_storeu_si256((*dst).hits.add(at).cast(), zero);
            };
            let mut start = 0;
            while start + 8 <= initialized {
                _mm256_storeu_si256((*dst).flags.add(start).cast(), zero);
                _mm256_storeu_si256((*dst).hits.add(start).cast(), zero);
                _mm256_storeu_si256((*dst).hits.add(start + 4).cast(), zero);
                start += 8;
            }
            if initialized - start > 4 {
                clear(start);
            }
            if start != initialized {
                clear(initialized - 4);
            }
        }
        out as u32
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn scatter(dst: *mut Objects, src: *const Objects, count: usize) {
    unsafe {
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut i = 0;
        while i < count {
            let indices = (*src).indices.add(i);
            let first = indices.read();
            if count - i >= 8 {
                let expected = _mm256_add_epi32(lanes, _mm256_set1_epi32(first));
                let actual = _mm256_loadu_si256(indices.cast());
                let diff = _mm256_xor_si256(expected, actual);
                if _mm256_testz_si256(diff, diff) != 0 {
                    let at = first as isize;
                    let merge = |to: *mut __m256i, from: *const __m256i| {
                        _mm256_storeu_si256(
                            to,
                            _mm256_or_si256(_mm256_loadu_si256(to), _mm256_loadu_si256(from)),
                        );
                    };
                    merge((*dst).flags.offset(at).cast(), (*src).flags.add(i).cast());
                    for j in [0, 4] {
                        merge(
                            (*dst).hidden.offset(at + j).cast(),
                            (*src).hidden.add(i + j as usize).cast(),
                        );
                        merge(
                            (*dst).hits.offset(at + j).cast(),
                            (*src).hits.add(i + j as usize).cast(),
                        );
                    }
                    i += 8;
                    continue;
                }
            }
            let end = (i + 8).min(count);
            while i < end {
                if i + 16 < count {
                    let ahead = (*src).indices.add(i + 16).read() as isize;
                    _mm_prefetch::<_MM_HINT_T0>((*dst).hidden.wrapping_offset(ahead).cast());
                    _mm_prefetch::<_MM_HINT_T0>((*dst).hits.wrapping_offset(ahead).cast());
                    _mm_prefetch::<_MM_HINT_T0>((*dst).flags.wrapping_offset(ahead).cast());
                }
                let at = (*src).indices.add(i).read() as isize;
                *(*dst).hidden.offset(at) |= *(*src).hidden.add(i);
                *(*dst).flags.offset(at) |= *(*src).flags.add(i);
                *(*dst).hits.offset(at) |= *(*src).hits.add(i);
                i += 1;
            }
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let body = super::image::shipped(0x96f50, 0xadbb1);
    if blake3::hash(&body).to_hex().as_str()
        != "c261c088340a81ee9a1b547a828b7da3fb6f7c4d16984b075d6c964fd4332e06"
    {
        crate::log::warn!("visibility: keeping the title's loops, instructions differ");
        return Ok(());
    }
    let call = |start, end, mut args: Vec<u8>, function: usize| {
        args.extend([0x48, 0xb8]);
        args.extend(function.to_le_bytes());
        args.extend([0xff, 0xd0]);
        args.extend(near::jump(base + start + args.len(), base + end).unwrap());
        (base + start, args)
    };
    let select_args = vec![
        0x4c, 0x89, 0xe1, 0x4c, 0x89, 0xea, 0x44, 0x8b, 0x44, 0x24, 0x74,
    ];
    let scatter_args = vec![
        0x48, 0x8b, 0x4c, 0x24, 0x78, 0x48, 0x8b, 0x54, 0x24, 0x68, 0x49, 0x89, 0xc0,
    ];
    let loops = [
        call(
            0x97daf,
            0x98126,
            select_args.clone(),
            select::<true> as *const () as usize,
        ),
        call(
            0x988a8,
            0x98ba7,
            select_args,
            select::<false> as *const () as usize,
        ),
        call(
            0xa5a2d,
            0xa5a8e,
            scatter_args,
            scatter as *const () as usize,
        ),
    ];
    match unsafe {
        patch_group(
            "visibility",
            loops.iter().map(|(at, code)| (*at, code.as_slice())),
        )
    } {
        Ok(()) => crate::log::info!("visibility: selecting and merging eight objects at a time"),
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => crate::log::warn!(%error, "visibility: keeping the title's loops"),
    }
    Ok(())
}
