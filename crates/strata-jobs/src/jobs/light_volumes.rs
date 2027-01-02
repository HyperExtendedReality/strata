use super::image::{Code, call, global, place, same, title};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{
    __m128i, _mm_mfence, _mm_sfence, _mm_store_si128, _mm_storeu_si128, _mm_stream_load_si128,
};
use std::sync::Mutex;

static DRAFTS: [Mutex<Draft>; 2] = [const { Mutex::new(Draft::new()) }; 2];

const ROWS: usize = 0x90;
const GLOBALS: usize = 0x550;
const LINE: usize = 64;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; LINE]);

struct Draft {
    lines: Vec<Line>,
    card: usize,
    len: usize,
}

impl Draft {
    const fn new() -> Self {
        Self {
            lines: Vec::new(),
            card: 0,
            len: 0,
        }
    }
}

#[repr(C)]
struct Mapped {
    at: usize,
    size: u32,
    pitch: u32,
}

const OPEN: usize = 0x4db_7900;
const CLOSE: usize = 0x4e8_abd0;
const COPY: usize = 0x5f4_0560;

type Open = unsafe extern "win64" fn(*mut u8, *mut Mapped) -> u8;
type Close = unsafe extern "win64" fn(*mut Mapped) -> usize;

unsafe fn open(which: usize, buffer: *mut u8, mapped: *mut Mapped, len: usize) -> u8 {
    unsafe {
        let done = title::<Open>(OPEN)(buffer, mapped);
        let card = (*mapped).at;
        if done == 0 || card == 0 || len == 0 {
            return done;
        }
        let mut draft = DRAFTS[which].lock().unwrap();
        if draft.card == 0 {
            draft.lines.resize(len.div_ceil(LINE), Line([0; LINE]));
            draft.card = card;
            draft.len = len;
            (*mapped).at = draft.lines.as_ptr().addr();
        }
        done
    }
}

unsafe extern "win64" fn open_rows(buffer: *mut u8, mapped: *mut Mapped) -> u8 {
    unsafe {
        let rows = global::<u32>(0x9ff_00cc) as usize;
        open(0, buffer, mapped, rows * 2 * ROWS)
    }
}

unsafe extern "win64" fn open_globals(buffer: *mut u8, mapped: *mut Mapped) -> u8 {
    unsafe { open(1, buffer, mapped, GLOBALS) }
}

unsafe extern "win64" fn close(mapped: *mut Mapped) -> usize {
    unsafe {
        for draft in &DRAFTS {
            let mut draft = draft.lock().unwrap();
            if draft.card != 0 && (*mapped).at == draft.lines.as_ptr().addr() {
                std::ptr::copy_nonoverlapping(
                    draft.lines.as_ptr().cast::<u8>(),
                    draft.card as *mut u8,
                    draft.len,
                );
                _mm_sfence();
                (*mapped).at = draft.card;
                draft.card = 0;
                break;
            }
        }
        title::<Close>(CLOSE)(mapped)
    }
}

#[target_feature(enable = "sse4.1")]
unsafe extern "win64" fn copy_back(to: *mut u8, from: *const u8, len: usize) -> *mut u8 {
    unsafe {
        let whole = match from.addr() & 15 == 0 {
            true => len & !(LINE - 1),
            false => 0,
        };
        let aligned = to.addr() & 15 == 0;
        _mm_mfence();
        for at in (0..whole).step_by(LINE) {
            let line = from.add(at).cast::<__m128i>();
            let line = [
                _mm_stream_load_si128(line),
                _mm_stream_load_si128(line.add(1)),
                _mm_stream_load_si128(line.add(2)),
                _mm_stream_load_si128(line.add(3)),
            ];
            let to = to.add(at).cast::<__m128i>();
            for (i, part) in line.into_iter().enumerate() {
                match aligned {
                    true => _mm_store_si128(to.add(i), part),
                    false => _mm_storeu_si128(to.add(i), part),
                }
            }
        }
        std::ptr::copy_nonoverlapping(from.add(whole), to.add(whole), len - whole);
        to
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            0x1f_50b0,
            0x1f_5925,
            "e23fcbc6bc07e611f1e1dab9c9e98b13e44a318f7c04b91d667533a09484a475",
        ),
        Code(
            0x1f_48c0,
            0x1f_4e58,
            "7e1284a2526eda18e29ede4d2c7bfd0d79d396065cd0513a66aa704c24776fa7",
        ),
    ];
    if !same("light volumes", &code) || !is_x86_feature_detected!("sse4.1") {
        return Ok(());
    }
    let hook = |at, target, with| call("light_volumes", at, target, with);
    let calls = [
        hook(0x1f_5111, OPEN, open_rows as *const () as usize),
        hook(0x1f_5185, OPEN, open_globals as *const () as usize),
        hook(0x1f_57b2, CLOSE, close as *const () as usize),
        hook(0x1f_57bc, CLOSE, close as *const () as usize),
        hook(0x1f_4c70, COPY, copy_back as *const () as usize),
    ];
    place("light volumes", &[], &calls)?;
    Ok(())
}
