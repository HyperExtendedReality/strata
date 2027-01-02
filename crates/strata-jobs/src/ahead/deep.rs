use super::code::*;
use super::sites::{Site, pooled};

const LAMP_BLOCK: [(i32, u8); 4] = [(0x10, 4), (0x40, 1), (0x50, 1), (0x60, 4)];
const LAMP_SHAPE: [(i32, u8); 7] = [
    (0x10, 4),
    (0x20, 4),
    (0x40, 4),
    (0x50, 2),
    (0x60, 2),
    (0x70, 2),
    (0x80, 2),
];

fn columns(c: &mut Code, table: u8, item: u8, spare: u8, columns: &[(i32, u8)]) {
    c.load(spare, at(table, 0));
    c.address(spare, by(spare, item, 4, 0));
    c.touch(by(spare, item, 8, 0));
    for &(field, wide) in columns {
        c.load(spare, at(table, field));
        c.touch(by(spare, item, wide, 0));
    }
}

fn lamps(c: &mut Code) {
    let near = |c: &mut Code, gap: i32| {
        c.address(RAX, at(R12, gap));
        c.compare_mem(RAX, at(RSP, 0x138));
        c.leave(Unless::AtLeast);
    };
    near(c, 0xc0);
    for (field, lines) in [
        (0xc0, &[0, 0x40, 0x80][..]),
        (0xc8, &[0, 0x40, 0x80, 0x130]),
    ] {
        c.load(RCX, by(RBX, R12, 1, field));
        for &line in lines {
            c.touch(at(RCX, line));
        }
    }
    c.step();
    near(c, 0x60);
    c.load_u16(RDX, by(RBX, R12, 1, 0x7c));
    c.load(RCX, by(RBX, R12, 1, 0x60));
    c.needs(RCX);
    columns(c, RCX, RDX, RAX, &LAMP_BLOCK);
    for field in [0x30, 0x90] {
        c.load(RAX, at(RCX, field));
        c.touch(by(RAX, RDX, 1, 0));
    }
    c.load(RAX, at(RCX, 0x80));
    c.touch(by(RAX, RDX, 4, 0));
    c.load(RCX, by(RBX, R12, 1, 0x68));
    c.needs(RCX);
    columns(c, RCX, RDX, RAX, &LAMP_SHAPE);
    c.step();
    near(c, 0x20);
    c.load(RCX, by(RBX, R12, 1, 0x20));
    c.follow(RCX, 0x80);
    c.needs(RCX);
    c.load_u16(RDX, by(RBX, R12, 1, 0x3c));
    c.load_u16(RDX, by(RCX, RDX, 4, 0));
    c.load(RCX, by(RBX, R12, 1, 0x30));
    c.needs(RCX);
    c.load(RAX, at(RCX, 0x10));
    c.touch(by(RAX, RDX, 4, 0));
    c.load(RAX, at(RCX, 0));
    c.shift_left(RDX, 4);
    c.touch(by(RAX, RDX, 1, 0));
    c.step();
}

fn glows(c: &mut Code) {
    c.address(RAX, at(RSI, 0x60));
    c.compare_mem(RAX, at(RSP, 0x58));
    c.leave(Unless::AtLeast);
    c.load(RCX, at(RAX, 0));
    for line in [0, 0x40, 0x80, 0x130] {
        c.touch(at(RCX, line));
    }
    c.step();
    c.address(RAX, at(RSI, 0x30));
    c.compare_mem(RAX, at(RSP, 0x58));
    c.leave(Unless::AtLeast);
    c.load_u16(RDX, at(RAX, 0xc));
    c.load(RCX, at(RAX, 0));
    c.needs(RCX);
    columns(c, RCX, RDX, RAX, &LAMP_SHAPE);
    c.step();
}

fn shown(c: &mut Code) {
    c.compare_to(RBX, 8);
    c.leave(Unless::NotAbove);
    c.load(RAX, by(R12, R15, 8, 8 * 24));
    for line in [0x90, 0xe0] {
        c.touch(at(RAX, line));
    }
    c.step();
    c.compare_to(RBX, 4);
    c.leave(Unless::NotAbove);
    c.load(RAX, by(R12, R15, 8, 4 * 24));
    c.needs(RAX);
    c.load(RDX, at(RAX, 0xe0));
    for line in [0x68, 0x98, 0xf0] {
        c.touch(at(RDX, line));
    }
    c.load(RAX, at(RAX, 0xe8));
    for line in [0, 0x20, 0x9c] {
        c.touch(at(RAX, line));
    }
    c.step();
}

fn parts(c: &mut Code) {
    c.address(RAX, at(R12, 60));
    c.compare(RAX, R15);
    c.leave(Unless::AtLeast);
    c.load(RCX, at(RSI, 0x1d8));
    c.load_u16(RCX, by(RCX, RAX, 1, 0));
    c.shift_left(RCX, 6);
    c.add(RCX, at(RSI, 0x1e8));
    c.touch(at(RCX, 0x1d));
    c.touch(at(RCX, 0x3f));
    c.step();
}

fn nodes(c: &mut Code) {
    c.address(R9, at(RDX, 12));
    c.compare_u32(R9, at(RCX, 0x3c));
    c.leave(Unless::NotLess);
    c.load(R8, at(RCX, 0x40));
    c.load(R8, by(R8, R9, 8, 0));
    for line in [0x70, 0xa0, 0xc9] {
        c.touch_to_write(at(R8, line));
    }
    c.step();
}

fn asked(c: &mut Code) {
    c.address(RAX, at(R12, 0x20));
    c.compare(RAX, RBP);
    c.leave(Unless::AtLeast);
    c.load(RAX, by(R13, RAX, 1, 0));
    c.touch(at(RAX, 0));
    c.step();
}

fn collected(c: &mut Code) {
    c.load(R11, at(RCX, 0x8));
    c.address(R11, at(R11, 0x10));
    for back in [0x10, 0x20, 0x30, 0x40] {
        c.address(R10, at(R8, -back));
        c.compare(R10, R11);
        c.leave(Unless::Below);
        c.load(R10, at(R10, 0));
        for line in [0, 0x40] {
            c.touch(at(R10, line));
        }
        c.step();
    }
}

const EFFECTS: usize = 0x99a_b2e0;
const PLACE_WIDTH: usize = 0xabb_dfe4;
const PLACES: usize = 0xabb_dff0;
const PARTS: usize = 0xabb_e000;
const PART: i32 = 0x10;

fn effect(c: &mut Code, ahead: i32) {
    pooled(c, EFFECTS, R13, R14, R15, ahead);
}

fn places(c: &mut Code, ahead: i32) {
    effect(c, ahead);
    c.follow(RAX, 0x8);
    c.aligned(RAX);
    c.needs(RAX);
    c.load_u32(RCX, at(RAX, 0x9c));
    c.load_u32(RDX, at(RAX, 0x9c));
    c.keep_bits(RDX, 0x3e_0000);
    c.compare_u32_to(RDX, 0x4_0000);
    c.leave(Unless::Different);
    c.keep_bits(RCX, 0x1_ffff);
    c.multiply(RCX, global(PLACE_WIDTH));
    c.load(RAX, global(PLACES));
}

fn effects(c: &mut Code) {
    effect(c, 6);
    c.follow(RAX, 0x70);
    for line in [0x40, 0x80, 0xc0] {
        c.touch(at(RAX, line));
    }
    c.step();
    places(c, 6);
    c.touch(by(RAX, RCX, 2, 0x18));
    c.step();
    effect(c, 4);
    c.load_u32(RDX, at(RAX, 0x6c));
    c.load(R8, at(RAX, 0x70));
    for part in 1..=4 {
        c.compare_to(RDX, part);
        c.leave(Unless::NotAbove);
        c.load(RCX, at(R8, i32::from(part) * 0x28 + 0x8));
        c.touch(at(RCX, 0x10));
    }
    c.step();
    places(c, 3);
    c.address(R8, by(RAX, RCX, 2, 0));
    c.load(RAX, global(PARTS));
    for (kind, line) in [(0xc, 0), (0xd, 0xba), (0x12, 0x10)] {
        c.load_u16(RCX, at(R8, kind * 2));
        c.multiply(RCX, at(RAX, kind * PART + 0x8));
        c.add(RCX, at(RAX, kind * PART));
        c.touch(at(RCX, line));
    }
    c.step();
}

pub static DEEP: [Site; 8] = [
    Site {
        at: 0x3d9_0afe,
        bytes: &[0x48, 0x8b, 0x8b, 0x50, 0x01, 0x00, 0x00],
        free: RAX,
        ahead: effects,
    },
    Site {
        at: 0x4e4_fa20,
        bytes: &[
            0x49, 0x83, 0xc4, 0x20, 0x4c, 0x39, 0xa4, 0x24, 0x38, 0x01, 0x00, 0x00,
        ],
        free: RAX,
        ahead: lamps,
    },
    Site {
        at: 0x4dd_445b,
        bytes: &[0x4c, 0x8b, 0x3e, 0x44, 0x0f, 0xb7, 0x66, 0x0c],
        free: RAX,
        ahead: glows,
    },
    Site {
        at: 0x55_0c21,
        bytes: &[
            0x4b, 0x8b, 0x3c, 0xfc, 0x48, 0x8b, 0x87, 0xe8, 0x00, 0x00, 0x00,
        ],
        free: RAX,
        ahead: shown,
    },
    Site {
        at: 0x4e7_2ebd,
        bytes: &[0x4c, 0x8b, 0x8e, 0xd8, 0x01, 0x00, 0x00],
        free: RAX,
        ahead: parts,
    },
    Site {
        at: 0x500_a154,
        bytes: &[0x4c, 0x8b, 0x41, 0x40, 0x4d, 0x8b, 0x04, 0xd0],
        free: R8,
        ahead: nodes,
    },
    Site {
        at: 0x4ec_fd00,
        bytes: &[0x4f, 0x8b, 0x7c, 0x25, 0x00],
        free: RAX,
        ahead: asked,
    },
    Site {
        at: 0x508_5f35,
        bytes: &[0x4c, 0x89, 0x0a, 0x48, 0x8b, 0x40, 0xf8],
        free: R10,
        ahead: collected,
    },
];
