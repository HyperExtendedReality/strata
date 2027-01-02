mod camera;
mod covers;
mod distant;
mod emit;
mod grids;
mod maps;
mod plain;
mod record;
mod sift;

use crate::jobs::image::unchanged;
use crate::patching::detour::detour;
use crate::patching::replace::{Call, ReplaceError, replace_all};
use emit::Line;
use std::arch::x86_64::{__m128, _MM_HINT_T0, _mm_prefetch};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

static BASE: OnceLock<usize> = OnceLock::new();
static BOXED: AtomicUsize = AtomicUsize::new(0);

const LISTED: usize = 0x4f2_da60;
const PACKED: usize = 0x4f2_e420;
const GATHER: usize = 0x4f2_ea90;
const TEST: usize = 0x9_6f50;
const MARK: usize = 0x4f2_aaa0;

struct Code(usize, usize, &'static str);

const CODE: [Code; 28] = [
    Code(
        0x9_67e0,
        0x9_6e5d,
        "0d48643d9c923f40f1dcd8f6ec0d061240b2cc2d7a90255942821031fcc662bc",
    ),
    Code(
        0x9_6f50,
        0x9_7daf,
        "416bcb71259a46367ac0ce9dd9a0cafbdc42546152c59f475d37d6e64664e2f3",
    ),
    Code(
        0x9_8126,
        0x9_88a8,
        "260053f212891022e356d00f8aaee187d0e4b6fcfcfc2e733f255903191b2817",
    ),
    Code(
        0x9_8ba7,
        0xa_5a2d,
        "04f2b339d333b255e0194d6f438e03934009e641386d56a021036792412bf3ce",
    ),
    Code(
        0xa_5a8e,
        0xa_dbb1,
        "44dfbd5a58d0470f95f3166c04047e9c2c9c111f18bf839eda055007f6882b9e",
    ),
    Code(
        0x23e_01c0,
        0x23e_5b5f,
        "ef04aff0464d0a4d76d88fc8b1d32abfcc0fa3734809e204dd1863a27db5d796",
    ),
    Code(
        0x483_4530,
        0x483_47b0,
        "1c46b7da51732f69b536f5c2bbaa28a9d0fc447ccef389eb3bcdd4cc8a782388",
    ),
    Code(
        0x483_4f00,
        0x483_55a7,
        "c4ad39f38037d90e02699ef3fcc7133695dd8374c0cd57f2c5b7e7fb1d2317df",
    ),
    Code(
        0x483_55b0,
        0x483_5f01,
        "210a7ea6e9534cdc33c9dc0ab97ac07aacbea288a35bda9890f4d4383081913d",
    ),
    Code(
        0x483_5f10,
        0x483_6116,
        "e3b6b7c513b4f820478876dd5fef96016bb5c1c05d5f2779cb5b4dd56003fee3",
    ),
    Code(
        0x4de_9760,
        0x4de_98ac,
        "9aa3fde8af3ee4078e61a9a4fcc93b40f03626511953e5289f3013a6c29a4d9a",
    ),
    Code(
        0x4de_98b0,
        0x4de_9efb,
        "6e1603a0c1ac700a31ffadc94a979ad812c18e33edf528c830f9dc290369f19d",
    ),
    Code(
        0x4de_a0f0,
        0x4de_a189,
        "b396c535692eecc97a55be6a81deeb6eafe09a98f937b45b1daeeb2db579e617",
    ),
    Code(
        0x4e7_cd20,
        0x4e7_d1a8,
        "2068ba20404fe9275593d9ca65d73cf8789ddeb400837c0535e9cbbecd9f1afd",
    ),
    Code(
        0x4e9_4350,
        0x4e9_4aac,
        "357286fd67b2927410b9903cf959ef94cfc266870f61d723ab49101f1dd5eec3",
    ),
    Code(
        0x4e9_4ab0,
        0x4e9_4fcc,
        "d67dce81610addac9de95c1a4210e13d315bf80a0abac78d43cd89f2045d8272",
    ),
    Code(
        0x4e9_a620,
        0x4e9_ae8e,
        "30703959540dfe5d113ba2b4e05ea45cc3c2bfbb01e7c033ed409b4298930f42",
    ),
    Code(
        0x4ef_de00,
        0x4ef_e183,
        "fffc4ecca06b13ccbb36b9834d6d332f441bc1a2766ec6619b24012ca0640100",
    ),
    Code(
        0x4ef_e190,
        0x4ef_ef30,
        "3cd79697a8e7ab7633b3d34c54b385e8572b6167887e6f3d2c449c996728bb29",
    ),
    Code(
        0x4f2_aaa0,
        0x4f2_aac7,
        "e75b8ae7cba49a23719e260ef9cd15fa7ed656d9381b264c7632a9b454185b8a",
    ),
    Code(
        0x4f2_ab60,
        0x4f2_b0e0,
        "935e87b164d31fa67b1ec00c98ffaf5eec7f2b9ff86df002bc7d723006cf5e31",
    ),
    Code(
        0x4f2_b110,
        0x4f2_b335,
        "73388558a467bff72e66ae4cb8895abdb76f92d37a9ed92039641d5d65f56b33",
    ),
    Code(
        0x4f2_b980,
        0x4f2_d1b4,
        "2cb11ae5d82f0cdd1a3cbbf158fcf6e12a35edc3b48b9d37478002f5f738400d",
    ),
    Code(
        0x4f2_da60,
        0x4f2_e41b,
        "aec78c734ee6ceee0ddae03449208eb5d51cfec7ca6666a8b3c95bd87e9ecd51",
    ),
    Code(
        0x4f2_e420,
        0x4f2_ea38,
        "7e258a7cae587aa70dedbe04b07dd19885667d18c7803e18baad807a4a948765",
    ),
    Code(
        0x4f3_2970,
        0x4f3_29a5,
        "70e149f0fd1eb37ab320d459d5fa64802293cf32cc88d1ad385646db853a04d3",
    ),
    Code(
        0x55d_3d30,
        0x55d_3e08,
        "d37e2940e451929ce5fe892c596d5bf667e87af9023ba48cbdd06d0620507675",
    ),
    Code(
        0x55d_3e10,
        0x55d_3eb9,
        "8c527885157b8e9f85f0556cf07e2d8aed5b59a0514c7157aba5c8483db5feca",
    ),
];

type Test = unsafe extern "win64" fn(usize, usize, *const Rows, u32, usize, u32);
type Gather = unsafe extern "win64" fn(usize, *mut Rows, usize, *mut u32);
type Mark = unsafe extern "win64" fn(usize, *mut u8);

#[repr(C)]
struct Lines {
    room: u32,
    count: u32,
    rest: u64,
    lines: [Line; 0],
}

#[repr(C)]
struct Rows {
    header: usize,
    handles: *const u64,
    links: *const u32,
    ranges: *const f32,
    shapes: *const u32,
    tags: *const u32,
    ids: *const u32,
    center: [*const f32; 3],
    extent: [*const f32; 3],
    radius: *const f32,
    rest: [usize; 3],
    near: *const f32,
    distance: *const f32,
    channels: *const u32,
    flags: *const u32,
    hits: *const u64,
    hidden: *mut u64,
    local: *const u32,
}

struct Block {
    world: usize,
    shape: usize,
    first: u32,
    flags: u32,
    seen: u64,
    loaders: u64,
    reserved: u64,
    answers: bool,
    main: usize,
}

const VIEW_ID: usize = 0x718;

const _: () = {
    assert!(std::mem::offset_of!(Lines, lines) == 0x10);
    assert!(std::mem::offset_of!(Rows, shapes) == 0x20);
    assert!(std::mem::offset_of!(Rows, center) == 0x38);
    assert!(std::mem::offset_of!(Rows, radius) == 0x68);
    assert!(std::mem::offset_of!(Rows, near) == 0x88);
    assert!(std::mem::offset_of!(Rows, flags) == 0xa0);
    assert!(std::mem::offset_of!(Rows, local) == 0xb8);
};

#[inline(always)]
fn base() -> usize {
    *BASE.get().unwrap()
}

#[inline(always)]
unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

#[inline(always)]
unsafe fn write<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

#[inline(always)]
fn each<A: Copy, B, const N: usize>(from: [A; N], of: impl Fn(A) -> B) -> [B; N] {
    std::array::from_fn(
        #[inline(always)]
        |i| of(from[i]),
    )
}

#[inline(always)]
fn fetch(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) };
}

#[inline(always)]
fn title<F: Copy>(at: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    let at = base() + at;
    unsafe { std::mem::transmute_copy(&at) }
}

impl Block {
    unsafe fn of(context: usize) -> Self {
        unsafe {
            Self {
                world: read(context),
                shape: read(context + 0x1e0),
                first: read(context + 0x1ec),
                flags: read(context + 0x264),
                seen: read(context + 0x210),
                loaders: read(context + 0x218),
                reserved: read(context + 0x220),
                answers: read::<u8>(context + 0x230) == 1,
                main: read(context + 0x1d8),
            }
        }
    }
}

unsafe extern "win64" fn record(
    context: usize,
    lines: *mut Lines,
    rows: *const Rows,
    count: u32,
    _shape: usize,
) {
    unsafe {
        let to = lines.cast::<u8>().add(0x10).cast::<Line>();
        let first = (*lines).count as usize;
        let block = Block::of(context);
        (*lines).count = record::record(&block, &*rows, count as usize, to, first) as u32;
    }
}

unsafe extern "win64" fn drawn(lists: usize, to: usize, arena: usize) {
    unsafe {
        title::<maps::Draw>(maps::DRAW)(lists, to, arena);
        maps::drawn(to);
    }
}

unsafe extern "win64" fn hidden(
    out: *mut __m128,
    matrix: *const __m128,
    scale: *const __m128,
    near: f32,
    depths: *const __m128,
    corners: *const __m128,
    kind: u32,
    shift: *const __m128,
    frame: *const __m128,
    least: *const __m128,
) {
    unsafe {
        let shape = covers::Box3 {
            matrix,
            scale,
            near,
            depths,
            map: maps::Map::of(depths),
            corners,
            kind: kind & 0xffff,
            shift,
            frame,
            least,
        };
        if let Some(shown) = shape.shown() {
            return covers::tell(out, shown);
        }
        title::<covers::Hidden>(covers::HIDDEN)(
            out, matrix, scale, near, depths, corners, kind, shift, frame, least,
        )
    }
}

unsafe extern "win64" fn boxed(
    out: *mut __m128,
    along: bool,
    matrix: *const __m128,
    scale: *const __m128,
    near: f32,
    depths: *const __m128,
    eye: *const __m128,
    low: *const __m128,
    high: *const __m128,
    shift: *const __m128,
    frame: *const __m128,
    least: *const __m128,
) {
    unsafe {
        let shown = || {
            let face = match along {
                true => covers::Face::along(eye.read()),
                false => covers::Face::of(eye.read()),
            };
            let (kind, corners) = face.corners(low.read(), high.read())?;
            let shape = covers::Box3 {
                matrix,
                scale,
                near,
                depths,
                map: maps::Map::of(depths),
                corners: corners.as_ptr(),
                kind,
                shift,
                frame,
                least,
            };
            shape.shown()
        };
        if let Some(shown) = shown() {
            return covers::tell(out, shown);
        }
        let boxed: covers::Boxed = std::mem::transmute(BOXED.load(Ordering::Relaxed));
        boxed(
            out, along, matrix, scale, near, depths, eye, low, high, shift, frame, least,
        )
    }
}

unsafe extern "win64" fn bounds(grid: usize, out: *mut [__m128; 2], shape: usize) {
    unsafe {
        if let Some(found) = grids::bounds(grid, shape) {
            return out.write(found);
        }
        title::<grids::Bounds>(grids::BOUNDS)(grid, out, shape)
    }
}

unsafe extern "win64" fn touched(grid: usize, around: *const __m128) -> bool {
    unsafe { grids::covers(grid, around) || title::<grids::Touched>(grids::TOUCHED)(grid, around) }
}

unsafe extern "win64" fn mark(emit: usize, list: *mut u8) {
    unsafe {
        if emit != base() + emit::EMIT {
            super::body::listed(list);
            return title::<Mark>(MARK)(emit, list);
        }
        let count = list.add(4).cast::<u32>().read() as usize;
        let lines = std::slice::from_raw_parts_mut(list.add(0x10).cast::<Line>(), count);
        emit::emit(lines);
    }
}

unsafe extern "win64" fn gather(context: usize, rows: *mut Rows, desc: usize, count: *mut u32) {
    unsafe {
        title::<Gather>(GATHER)(context, rows, desc, count);
        sift::sift(context, &*rows, *count as usize);
    }
}

unsafe fn tested(context: usize, rows: &Rows, count: usize, view: usize, channels: u32) -> bool {
    unsafe {
        let id = read::<u32>(view + VIEW_ID) & 63;
        let left = sift::left(context, id);
        left == Some(0)
            || plain::test(context, rows, count, view, channels)
            || camera::test(context, rows, count, view)
            || distant::test(context, rows, count, view, channels)
            || left.is_none() && sift::closed(rows, count, 1 << id)
    }
}

unsafe extern "win64" fn test(
    context: usize,
    out: usize,
    rows: *const Rows,
    count: u32,
    view: usize,
    channels: u32,
) {
    unsafe {
        if !tested(context, &*rows, count as usize, view, channels) {
            title::<Test>(TEST)(context, out, rows, count, view, channels);
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let known = is_x86_feature_detected!("fma")
        && CODE
            .iter()
            .all(|&Code(start, end, expected)| unchanged(start, end, expected));
    if !known || BASE.set(base).is_err() {
        crate::log::warn!("visible: keeping the title's object lists, instructions differ");
        return Ok(());
    }
    let call = |name, at: usize, target: usize, with: usize| {
        let [a, b, c, d] = (target as i32 - at as i32 - 5).to_le_bytes();
        Call {
            name,
            at: base + at,
            expected: [0xe8, a, b, c, d],
            with,
        }
    };
    let calls = [
        call(
            "visible_listed",
            0x4f2_c86b,
            LISTED,
            record as *const () as usize,
        ),
        call(
            "visible_packed",
            0x4f2_c8ad,
            PACKED,
            record as *const () as usize,
        ),
        call(
            "visible_views",
            0x4f2_c80b,
            TEST,
            test as *const () as usize,
        ),
        call(
            "visible_blocks",
            0x4f2_c0df,
            GATHER,
            gather as *const () as usize,
        ),
        call(
            "visible_marks",
            0x4f2_aa85,
            MARK,
            mark as *const () as usize,
        ),
        call(
            "visible_box",
            0x483_60f8,
            covers::HIDDEN,
            hidden as *const () as usize,
        ),
        call(
            "visible_tilted",
            0x483_6388,
            covers::HIDDEN,
            hidden as *const () as usize,
        ),
        call(
            "visible_map",
            0x483_44df,
            maps::DRAW,
            drawn as *const () as usize,
        ),
        call(
            "visible_grid",
            0xa_45c3,
            grids::BOUNDS,
            bounds as *const () as usize,
        ),
        call(
            "visible_grid_sun",
            0xa_52aa,
            grids::BOUNDS,
            bounds as *const () as usize,
        ),
        call(
            "visible_near_0",
            0xa_5be8,
            grids::TOUCHED,
            touched as *const () as usize,
        ),
        call(
            "visible_near_1",
            0xa_5c44,
            grids::TOUCHED,
            touched as *const () as usize,
        ),
        call(
            "visible_near_2",
            0xa_5cb9,
            grids::TOUCHED,
            touched as *const () as usize,
        ),
        call(
            "visible_near_3",
            0xa_5d2e,
            grids::TOUCHED,
            touched as *const () as usize,
        ),
    ];
    unsafe { covers::learn(base) };
    match unsafe { replace_all(&[], &calls) } {
        Ok(_) => {
            let placed = unsafe {
                detour(
                    base + covers::BOX,
                    &covers::BOX_DISPLACED,
                    &[],
                    boxed as *const () as usize,
                    &BOXED,
                )
            };
            if let Err(error) = placed {
                crate::log::warn!(%error, "visible: keeping the title's way into the box test");
            }
        }
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => crate::log::warn!(%error, "visible: keeping the title's object lists"),
    }
    Ok(())
}
