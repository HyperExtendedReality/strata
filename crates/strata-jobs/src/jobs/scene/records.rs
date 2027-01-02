use super::LOCAL;
use crate::jobs::image::{Code, base, fetch, over, read, same};
use crate::jobs::peek::{guarded, peek};
use std::sync::atomic::AtomicUsize;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

type Refresh = unsafe extern "win64" fn(usize);
type Take = unsafe extern "win64" fn(*mut u32) -> *mut Record;
type Return = unsafe extern "win64" fn(u32);

type Record = [u16; 24];

#[repr(C)]
struct Parameters {
    _reserved: u32,
    count: u32,
    list: *const usize,
    state: u64,
}

const CHANGED: u64 = 1 << 63;
const FIELDS: [u8; 24] = [
    0, 1, 23, 20, 16, 3, 4, 5, 6, 7, 2, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 21, 22,
];

fn same_words(held: usize, record: &Record) -> bool {
    record
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .all(|(i, words)| {
            let [a, b, c, d] = words.map(u64::from);
            peek(held + i * 8) as u64 == a | b << 16 | c << 32 | d << 48
        })
}

unsafe extern "win64" fn publish(parameters: *mut Parameters) -> u32 {
    unsafe {
        let state = (*parameters).state;
        if state & CHANGED == 0 {
            return state as u32 & LOCAL;
        }
        let base = base();
        let current = state as u32 & LOCAL;
        let held = || {
            let pool = read::<usize>(base + 0x8f2_37c8);
            read::<usize>(pool + 0x10) + current as usize * read::<u32>(pool + 0x20) as usize
        };
        fetch(held());
        fetch(held() + 0x2f);
        let refresh = std::mem::transmute::<usize, Refresh>(base + 0x4f3_f7b0);
        let mut record = read::<Record>(base + 0x8fc_0180);
        for i in 0..(*parameters).count as usize {
            let parameter = read::<usize>((*parameters).list.add(i).addr());
            if read::<u8>(parameter + 0x18) & 2 != 0 {
                refresh(parameter);
            }
            let value = read::<i32>(parameter + 0x14);
            let field = read::<u32>(parameter + 0x10) as usize;
            if value >= 0 && field < FIELDS.len() {
                record[usize::from(FIELDS[field])] = value as u16;
            }
        }
        if current != read::<u32>(base + 0x6ba_7c30) {
            if same_words(held(), &record) {
                (*parameters).state &= !CHANGED;
                return current;
            }
            std::mem::transmute::<usize, Return>(base + 0xb_4480)(current);
        }
        let mut slot = 0;
        let to = std::mem::transmute::<usize, Take>(base + 0x4f3_fad0)(&mut slot);
        to.write(record);
        let slot = slot & LOCAL;
        (*parameters).state = (state & !CHANGED & !u64::from(LOCAL)) | u64::from(slot);
        slot
    }
}

pub(super) fn install() {
    let code = [
        Code(
            0x4f3f640,
            0x4f3f7ae,
            "e6b41bc135b149f05165e9642797ccc703267a2ac705726dedc7131c2f62e415",
        ),
        Code(
            0x4f3fad0,
            0x4f3fc31,
            "e076506877cdbaf56b71d8c3b1870cac5f040960226937c21c20f3352ccd6495",
        ),
    ];
    if guarded() && same("object records", &code) {
        over(
            "object records",
            0x4f3_f640,
            &[0x41, 0x56, 0x56, 0x57, 0x53],
            &[],
            publish as *const () as usize,
            &ORIGINAL,
        );
    }
}
