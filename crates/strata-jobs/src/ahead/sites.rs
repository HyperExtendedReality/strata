use super::code::*;

#[derive(Clone, Copy)]
enum Views {
    Held(u8),
    Stacked(i32),
}

pub struct Site {
    pub at: usize,
    pub bytes: &'static [u8],
    pub free: u8,
    pub ahead: fn(&mut Code),
}

const VISIBLE_END: usize = 0x957f170;
const WEIGHTS: usize = 0x75289b0;

fn visible(c: &mut Code, item: u8, spare: u8, views: Views, entity: &[i32], drawable: &[i32]) {
    c.address(spare, at(item, 0x100));
    c.compare_mem(spare, global(VISIBLE_END));
    c.leave(Unless::AtLeast);
    c.load(spare, at(spare, 0));
    for &line in entity {
        c.touch(at(spare, line));
    }
    c.step();
    c.address(spare, at(item, 0x80));
    c.compare_mem(spare, global(VISIBLE_END));
    c.leave(Unless::AtLeast);
    c.load(spare, at(spare, 0x10));
    c.shift_right_u64(spare, 8);
    match views {
        Views::Held(views) => c.test_bits(spare, views),
        Views::Stacked(disp) => c.test_mem(spare, at(RSP, disp)),
    }
    c.leave(Unless::Zero);
    c.load(spare, at(item, 0x80));
    c.follow(spare, 0x28);
    for &line in drawable {
        c.touch(at(spare, line));
    }
    c.step();
}

pub fn pooled(c: &mut Code, pool: usize, list: u8, index: u8, count: u8, ahead: i32) {
    c.address(RAX, at(index, ahead));
    c.compare(RAX, count);
    c.leave(Unless::AtLeast);
    c.load(RCX, at(list, 0));
    c.load_u16(RAX, by(RCX, RAX, 2, 0));
    c.load(RCX, global(pool));
    c.multiply(RAX, at(RCX, 8));
    c.add(RAX, at(RCX, 0));
}

fn pooled_entity(
    c: &mut Code,
    pool: usize,
    list: u8,
    index: u8,
    count: u8,
    ahead: i32,
    path: &[i32],
    lines: &[i32],
) {
    pooled(c, pool, list, index, count, ahead);
    c.follow(RAX, 0x8);
    c.aligned(RAX);
    for &field in path {
        c.follow(RAX, field);
    }
    for &line in lines {
        c.touch(at(RAX, line));
    }
    c.step();
}

fn skeletons(c: &mut Code) {
    const POOL: usize = 0x99aad80;
    pooled(c, POOL, R12, RBX, R13, 7);
    c.touch(at(RAX, 0x8));
    c.touch(at(RAX, 0x30));
    c.step();
    pooled_entity(c, POOL, R12, RBX, R13, 6, &[], &[0x9c, 0xd8]);
    pooled_entity(c, POOL, R12, RBX, R13, 5, &[0xd8], &[0x10]);
    pooled_entity(c, POOL, R12, RBX, R13, 4, &[0xd8, 0x10], &[0, 0x60]);
    pooled_entity(
        c,
        POOL,
        R12,
        RBX,
        R13,
        3,
        &[0xd8, 0x10, 0x60],
        &[0, 0x18, 0x1d8],
    );
    pooled_entity(
        c,
        POOL,
        R12,
        RBX,
        R13,
        2,
        &[0xd8, 0x10, 0x60, 0],
        &[0, 0x40, 0x80],
    );
    pooled_entity(
        c,
        POOL,
        R12,
        RBX,
        R13,
        2,
        &[0xd8, 0x10, 0x60, 0x18],
        &[0x28, 0x6c],
    );
    pooled_entity(
        c,
        POOL,
        R12,
        RBX,
        R13,
        1,
        &[0xd8, 0x10, 0x60, 0x18, 0x28],
        &[0, 0x40],
    );
    pooled_entity(
        c,
        POOL,
        R12,
        RBX,
        R13,
        1,
        &[0xd8, 0x10, 0x60, 0x18, 0x30],
        &[0, 0x40],
    );
    for (ahead, path, line) in [
        (6, &[0x30][..], 0xa0),
        (5, &[0x30, 0xa0], 0x18),
        (4, &[0x30, 0xa0, 0x18], 0),
        (3, &[0x30, 0xa0, 0x18, 0], 0),
    ] {
        pooled(c, POOL, R12, RBX, R13, ahead);
        for &field in path {
            c.follow(RAX, field);
        }
        c.touch(at(RAX, line));
        c.step();
    }
}

fn movement(c: &mut Code) {
    const POOL: usize = 0x99ab2f0;
    pooled(c, POOL, R15, R12, R13, 5);
    for line in [0x8, 0x298, 0x4c0, 0x4ec] {
        c.touch(at(RAX, line));
    }
    c.step();
    pooled(c, POOL, R15, R12, R13, 4);
    c.follow(RAX, 0x8);
    c.touch(at(RAX, 0x20));
    c.step();
}

fn attachments(c: &mut Code) {
    const POOL: usize = 0x99ab2e0;
    pooled(c, POOL, R13, R14, R15, 7);
    c.touch(at(RAX, 0x8));
    c.touch(at(RAX, 0x63));
    c.step();
    for (ahead, path, line) in [
        (6, &[0x70][..], 0x8),
        (6, &[0x8], 0x20),
        (5, &[0x70, 0x8], 0x10),
        (5, &[0x8, 0x28], 0x20),
        (4, &[0x8, 0x28, 0x20], 0),
        (3, &[0x8, 0x28, 0x20, 0], 0x10),
        (5, &[0x8, 0x20], 0x30),
    ] {
        pooled(c, POOL, R13, R14, R15, ahead);
        for &field in path {
            c.follow(RAX, field);
        }
        c.touch(at(RAX, line));
        c.step();
    }
}

fn draws(c: &mut Code) {
    for (ahead, path, lines) in [
        (10, &[][..], &[0x10, 0x98, 0xc0, 0x125][..]),
        (6, &[0x8], &[0x50]),
        (4, &[0x8, 0x50], &[0]),
        (3, &[0x8, 0x50, 0], &[0]),
        (2, &[0x8, 0x50, 0, 0], &[0x31]),
    ] {
        c.address_u32(RAX, at(R13, ahead));
        c.compare_u32_with(RAX, R15);
        c.leave(Unless::AtLeast);
        c.copy_u32(RCX, RAX);
        c.load(RDX, at(RSI, 0xa0));
        c.subtract_u32(RCX, RBP);
        c.copy_if_below_u32(RCX, RAX);
        c.load_if_below(RDX, at(RSI, 0xb0));
        c.address(RCX, by(RCX, RCX, 2, 0));
        c.load(RCX, by(RDX, RCX, 8, 0));
        for &field in path {
            c.follow(RCX, field);
        }
        for &line in lines {
            c.touch(at(RCX, line));
        }
        c.step();
    }
}

fn next_in_list(c: &mut Code) {
    c.load(RAX, at(R15, 0));
    c.touch(at(RAX, 0));
}

fn occluders(c: &mut Code) {
    c.load(RDX, at(RSP, 0x68));
    c.load(R13, at(RDX, 0xb0));
    c.load(RDX, at(RDX, 0x8));
    c.test_u64(RDX);
    c.stop(Unless::Zero);
    for (ahead, lines) in [(4, &[0, 0x40][..]), (8, &[0x80])] {
        c.address(RBX, at(R12, ahead));
        c.compare(RBX, R15);
        c.stop(Unless::AtLeast);
        for next in ahead..ahead + 4 {
            c.test_mem(R14, by(R13, R12, 8, 8 * next));
            c.leave(Unless::Different);
            c.load(RAX, by(RDX, R12, 8, 8 * next));
            c.needs(RAX);
            for &line in lines {
                c.touch(at(RAX, line));
            }
            c.step();
        }
    }
}

fn shown_group(c: &mut Code, ahead: u8) {
    c.address_u32(R9, by(R15, R14, ahead, 0));
    c.compare_u32_with(R9, RAX);
    c.leave(Unless::AtLeast);
    c.times_32(R9);
    c.load(R10, by(RCX, R9, 1, 0));
}

fn shown_groups(c: &mut Code) {
    shown_group(c, 4);
    c.touch(at(R10, 0x20));
    c.step();
    shown_group(c, 2);
    c.follow(R10, 0x20);
    c.needs(R10);
    c.touch(at(R10, 0xa8));
    c.step();
    shown_group(c, 1);
    c.follow(R10, 0x20);
    c.follow(R10, 0xa8);
    c.needs(R10);
    c.load_u16(R11, by(RCX, R9, 1, 0x1e));
    c.keep_bits(R11, 0x1f);
    c.lowest_bit(R11);
    c.multiply_by(R11, R12);
    c.shift_right(R11, 5);
    c.touch(by(R10, R11, 4, 0));
    c.touch(by(R10, R11, 4, 0x40));
    c.step();
}

fn sorted_boxes(c: &mut Code) {
    c.load(RCX, global(0x8982268));
    for ahead in [6, 10] {
        c.address_u32(RDX, at(RAX, ahead));
        c.load_u16(RDX, by(RCX, RDX, 2, 0));
        c.shift_left(RDX, 6);
        c.add(RDX, global(0x8982238));
        c.touch(at(RDX, 0));
    }
}

fn conditions(c: &mut Code) {
    c.load(RDX, at(RDI, 0x10));
    c.load_u16(R11, at(RDI, 0x18));
    for ahead in [2, 1] {
        c.address_u32(R10, at(RCX, ahead));
        c.compare_u32_with(R10, R11);
        c.leave(Unless::AtLeast);
        c.load(RAX, by(RDX, R10, 8, 0));
        c.touch(at(RAX, 0));
        if ahead == 1 {
            c.follow(RAX, 0);
            c.touch(at(RAX, 0x20));
        }
        c.step();
    }
}

fn worn_part(c: &mut Code, ahead: i32) {
    c.address(RCX, at(RBP, 8 * ahead));
    c.compare(RCX, R13);
    c.leave(Unless::AtLeast);
    c.load(RAX, by(R14, RCX, 1, 0x18));
    c.needs(RAX);
}

fn worn_parts(c: &mut Code) {
    const MESHED: usize = 0x116200;
    worn_part(c, 2);
    c.touch(at(RAX, 0));
    c.touch(at(RAX, 0x3c));
    c.touch(at(RAX, 0x70));
    c.step();
    worn_part(c, 1);
    c.load(RCX, at(RAX, 0));
    c.load(RCX, at(RCX, 0xd0));
    c.address(R10, global(MESHED));
    c.compare(RCX, R10);
    c.leave(Unless::Different);
    c.load(RAX, at(RAX, 0x70));
    c.follow(RAX, 0x8);
    c.touch(at(RAX, 0x8c));
    c.step();
}

fn wearer(c: &mut Code) {
    c.load(RAX, at(RBP, -8));
    c.address(RCX, at(RBX, 8));
    c.compare_mem(RCX, at(RBP, 0x20));
    c.leave(Unless::AtLeast);
    c.load(RCX, by(RAX, RCX, 1, 0));
    c.needs(RCX);
    c.touch(at(RCX, 0x14));
    c.touch(at(RCX, 0x99));
    c.load(RAX, at(RCX, 0x18));
    c.touch(at(RAX, 0));
    c.step();
}

fn blended(c: &mut Code) {
    for line in 0..8 {
        c.touch_to_write(at(RAX, 0x40 * line));
    }
}

fn lamp(c: &mut Code, ahead: i32) {
    c.address(RCX, at(RBX, ahead));
    c.compare(RCX, RDI);
    c.leave(Unless::AtLeast);
    c.load(RCX, by(RAX, RCX, 8, 0));
    c.needs(RCX);
}

fn lamps(c: &mut Code) {
    c.load(RAX, global(0x849bc90));
    lamp(c, 4);
    c.touch(at(RCX, 0x34));
    c.touch(at(RCX, 0xe0));
    c.step();
    for (field, lines) in [(0xe8, &[0x34, 0x9c][..]), (0xe0, &[0xa0])] {
        lamp(c, 2);
        c.follow(RCX, field);
        c.needs(RCX);
        for &line in lines {
            c.touch(at(RCX, line));
        }
        c.step();
    }
}

fn member(c: &mut Code, ahead: i32) {
    c.address(RCX, at(R14, 4 * ahead));
    c.compare(RCX, R8);
    c.leave(Unless::AtLeast);
    c.load_u32(RCX, at(RCX, 0));
    c.keep_bits(RCX, 0x1ffff);
    c.multiply(RCX, at(RAX, 8));
    c.add(RCX, at(RAX, 0));
}

fn members(c: &mut Code) {
    c.load(RAX, global(0xa04ec10));
    member(c, 3);
    for line in [0xabc, 0xc28, 0xc64, 0xc98] {
        c.touch(at(RCX, line));
    }
    c.step();
    member(c, 1);
    for field in [0xc38, 0xc30, 0xc28] {
        c.load(R10, at(RCX, field));
        c.touch(at(R10, 0));
    }
    c.step();
}

fn requests(c: &mut Code) {
    c.load(RAX, at(RBX, 0));
    for ahead in [2, 1] {
        c.address_u32(RCX, at(R15, ahead));
        c.compare_u32_with(RCX, RDI);
        c.leave(Unless::AtLeast);
        c.load(RCX, by(RAX, RCX, 8, 0));
        if ahead == 1 {
            c.follow(RCX, 0);
        }
        c.touch(at(RCX, 0));
        c.step();
    }
}

fn fragment(c: &mut Code, ahead: i32) {
    c.address_u32(RCX, at(RBX, ahead));
    c.compare_u32(RCX, at(RSP, 0xb0));
    c.leave(Unless::AtLeast);
    c.load(RDX, by(RAX, RCX, 8, 0));
    c.needs(RDX);
}

fn fragments(c: &mut Code) {
    fragment(c, 4);
    c.touch(at(RDX, 0));
    c.step();
    fragment(c, 2);
    c.follow(RDX, 0x8);
    c.touch(at(RDX, 0));
    c.step();
    fragment(c, 1);
    c.load(RDX, global(0x8982178));
    c.load(RDX, by(RDX, RCX, 8, 0));
    c.touch(at(RDX, 0));
    c.shift_left(RCX, 4);
    for list in [0x8982198, 0x89821b8] {
        c.load(RDX, global(list));
        c.load(RDX, by(RDX, RCX, 1, 8));
        c.touch(at(RDX, 0));
    }
    c.step();
}

fn mirrored(c: &mut Code) {
    for (from, to, more) in [(0, 4, 0x100), (4, 8, 0x200), (8, 16, u32::MAX)] {
        for line in from..to {
            c.touch_to_write(at(RSI, 0x40 * line));
            c.touch(at(RDI, 0x40 * line));
        }
        if from == 0 {
            c.touch(at(RBX, 0));
            c.touch(at(RBX, 0x40));
        }
        if more != u32::MAX {
            c.compare_u32_to(RBP, more);
            c.stop(Unless::NotAbove);
        }
    }
}

pub const SITES: &[Site] = &[
    Site {
        at: 0x32626dd,
        bytes: &[0x31, 0xc0, 0x41, 0x39, 0xed],
        free: RAX,
        ahead: draws,
    },
    Site {
        at: 0x33cc0,
        bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        free: RAX,
        ahead: |c| {
            c.load(RAX, at(RCX, 0x8));
            c.touch(at(RAX, 0x18));
            c.load(RAX, at(RCX, 0x40));
            c.follow(RAX, 0);
            c.touch(at(RAX, 0x28));
            c.step();
        },
    },
    Site {
        at: 0x4e9b4b2,
        bytes: &[0x49, 0x8b, 0x4f, 0x08, 0x41, 0x8b, 0x57, 0x10],
        free: RAX,
        ahead: next_in_list,
    },
    Site {
        at: 0x50b89a2,
        bytes: &[0x49, 0x8b, 0x4f, 0x08, 0x41, 0x8b, 0x57, 0x10],
        free: RAX,
        ahead: next_in_list,
    },
    Site {
        at: 0x557b2b0,
        bytes: &[0x41, 0x8b, 0x4c, 0x35, 0x00],
        free: RAX,
        ahead: |c| {
            c.address(RAX, at(RSI, 0x30));
            c.compare(RAX, R12);
            c.leave(Unless::AtLeast);
            c.load_u32(RAX, by(R13, RAX, 1, 0));
            c.load(RCX, global(WEIGHTS));
            c.address(RAX, by(RAX, RAX, 2, 0));
            c.address(RAX, by(RCX, RAX, 8, 0));
            c.touch(at(RAX, 0));
            c.touch(at(RAX, 0x14));
            c.step();
        },
    },
    Site {
        at: 0x483461c,
        bytes: &[0x4d, 0x8b, 0x66, 0x28, 0x4d, 0x85, 0xe4],
        free: RAX,
        ahead: |c| {
            c.address_u32(RAX, at(RSI, 2));
            c.compare_u32(RAX, at(R13, 0x10));
            c.leave(Unless::NotLess);
            c.load(RAX, at(R14, 0xa8));
            for line in [0, 0x40, 0x80] {
                c.touch(at(RAX, line));
            }
            c.step();
        },
    },
    Site {
        at: 0x227a3b0,
        bytes: &[0x48, 0x8b, 0x86, 0xd0, 0x04, 0x00, 0x00],
        free: RAX,
        ahead: |c| {
            c.compare_to(RBX, 16);
            c.leave(Unless::NotAbove);
            c.load(RAX, at(RSI, 0x4d0));
            c.load(RAX, by(RAX, R13, 8, 0x80));
            for line in [0x31, 0xb4, 0xc8] {
                c.touch(at(RAX, line));
            }
            c.step();
        },
    },
    Site {
        at: 0x4f2ac9d,
        bytes: &[0x42, 0xf6, 0x44, 0x35, 0x0c, 0x01],
        free: RAX,
        ahead: |c| {
            c.address(RAX, at(R14, 0x100));
            c.compare(RAX, R13);
            c.leave(Unless::AtLeast);
            c.load(RAX, by(RBP, RAX, 1, 0));
            c.touch_to_write(at(RAX, 0x90));
            c.step();
        },
    },
    Site {
        at: 0x301731,
        bytes: &[0x4c, 0x8b, 0x46, 0x28, 0x89, 0xfa],
        free: RCX,
        ahead: |c| {
            c.address_u32(RCX, at(RDI, 2));
            c.multiply(RCX, at(RSI, 8));
            c.add(RCX, at(RSI, 0));
            for line in [
                0x41, 0x290, 0x2c4, 0x324, 0x354, 0x384, 0x3b4, 0x414, 0x444, 0xc45,
            ] {
                c.touch(at(RCX, line));
            }
        },
    },
    Site {
        at: 0x3d8ab78,
        bytes: &[0x49, 0x8b, 0x04, 0x24, 0x44, 0x0f, 0xb7, 0x34, 0x58],
        free: RAX,
        ahead: skeletons,
    },
    Site {
        at: 0x3d803c6,
        bytes: &[0x49, 0x8b, 0x07, 0x48, 0x8b, 0x15, 0x20, 0xaf, 0xc2, 0x05],
        free: RAX,
        ahead: movement,
    },
    Site {
        at: 0x3d90ac6,
        bytes: &[
            0x49, 0x8b, 0x45, 0x00, 0x48, 0x8b, 0x15, 0x0f, 0xa8, 0xc1, 0x05,
        ],
        free: RAX,
        ahead: attachments,
    },
    Site {
        at: 0x4e66e60,
        bytes: &[0x48, 0x8b, 0x47, 0x08, 0x48, 0x89, 0xf2],
        free: RAX,
        ahead: |c| {
            for ahead in [1, 2] {
                c.address_u32(RAX, at(RBX, ahead));
                c.compare_u32(RAX, at(RDI, 0x4));
                c.leave(Unless::AtLeast);
                c.load(RCX, at(RDI, 0x8));
                c.load(RCX, by(RCX, RAX, 8, 0));
                c.touch(at(RCX, 0));
                c.step();
            }
        },
    },
    Site {
        at: 0x4e66db4,
        bytes: &[0x48, 0x39, 0xcb, 0x73, 0x1c],
        free: R10,
        ahead: |c| {
            for (ahead, path, lines) in [
                (0x100, &[][..], &[0x28][..]),
                (0x80, &[0x28], &[0x18]),
                (0x40, &[0x28, 0x20], &[0]),
                (0x20, &[0x28, 0x20, 0], &[0]),
            ] {
                c.address(R10, at(RBX, ahead));
                c.compare(R10, RCX);
                c.leave(Unless::AtLeast);
                c.load(R10, at(R10, 0));
                for &field in path {
                    c.follow(R10, field);
                }
                for &line in lines {
                    c.touch(at(R10, line));
                }
                c.step();
            }
        },
    },
    Site {
        at: 0x2678675,
        bytes: &[0x48, 0x39, 0xf7, 0x73, 0x18],
        free: RAX,
        ahead: |c| {
            for (ahead, path, lines) in [
                (0xe0, &[][..], &[0x28][..]),
                (0x60, &[0x28], &[0]),
                (0x20, &[0x28, 0], &[0x20]),
            ] {
                c.address(RAX, at(RDI, ahead));
                c.compare(RAX, RSI);
                c.leave(Unless::AtLeast);
                c.load(RAX, at(RAX, 0));
                for &field in path {
                    c.follow(RAX, field);
                }
                for &line in lines {
                    c.touch(at(RAX, line));
                }
                c.step();
            }
        },
    },
    Site {
        at: 0x326ebd0,
        bytes: &[0x4c, 0x8b, 0x3c, 0x3e, 0x49, 0x8b, 0x47, 0x28],
        free: RAX,
        ahead: |c| {
            c.address(RAX, at(RDI, 0x60));
            c.compare(RAX, R13);
            c.leave(Unless::AtLeast);
            c.load(RCX, by(RSI, RAX, 1, 0));
            c.touch(at(RCX, 0x20));
            c.step();
            c.address(RAX, at(RDI, 0x30));
            c.compare(RAX, R13);
            c.leave(Unless::AtLeast);
            c.load(RCX, by(RSI, RAX, 1, 0));
            c.load(RDX, at(RCX, 0x28));
            c.touch(at(RDX, 0x12a));
            c.load(RDX, at(RCX, 0x20));
            c.touch(at(RDX, 0x5c));
            c.step();
        },
    },
    Site {
        at: 0x25f7a3f,
        bytes: &[0x49, 0x8b, 0x4f, 0x10, 0x48, 0xc1, 0xe9, 0x08],
        free: RCX,
        ahead: |c| visible(c, R15, RCX, Views::Stacked(0xd0), &[0x28, 0x90], &[0, 0xa4]),
    },
    Site {
        at: 0x2601bd0,
        bytes: &[0x49, 0x8b, 0x4d, 0x10, 0x48, 0xc1, 0xe9, 0x08],
        free: RCX,
        ahead: |c| visible(c, R13, RCX, Views::Held(RDI), &[0x28, 0x90], &[0x14, 0x138]),
    },
    Site {
        at: 0x25faeaf,
        bytes: &[0x49, 0x8b, 0x4e, 0x10, 0x48, 0xc1, 0xe9, 0x08],
        free: RCX,
        ahead: |c| {
            visible(
                c,
                R14,
                RCX,
                Views::Held(R10),
                &[0x28, 0x90],
                &[0x14, 0x138, 0x32c],
            )
        },
    },
    Site {
        at: 0x50ed100,
        bytes: &[0x49, 0x8b, 0x47, 0x28, 0x4c, 0x8b, 0x6c, 0x30, 0xea],
        free: RAX,
        ahead: |c| {
            c.address_u32(RAX, at(R14, 8));
            c.compare_u32(RAX, at(R15, 0x24));
            c.leave(Unless::NotLess);
            c.load(RCX, at(R15, 0x28));
            c.load(RDX, by(RCX, RSI, 1, 0xea));
            c.touch_to_write(at(RDX, 0x12b));
            c.load(RDX, by(RCX, RSI, 1, 0xe2));
            c.touch(at(RDX, 0x30));
            c.touch(at(RDX, 0x96));
            c.step();
        },
    },
    Site {
        at: 0x7405a5,
        bytes: &[0x4c, 0x8b, 0xbe, 0xc8, 0x00, 0x00, 0x00],
        free: RAX,
        ahead: |c| {
            c.compare_to(RDI, 2);
            c.leave(Unless::Below);
            c.load(RAX, at(RSI, 0xc8));
            c.load(RAX, by(RAX, RDI, 8, -0x10));
            c.touch(at(RAX, 0));
            c.step();
        },
    },
    Site {
        at: 0x42e95a,
        bytes: &[0x4b, 0x8b, 0x14, 0xf7, 0x48, 0x83, 0xec, 0x20],
        free: RAX,
        ahead: |c| {
            c.address(RAX, at(R14, 2));
            c.compare(RAX, RSI);
            c.leave(Unless::AtLeast);
            c.load(RAX, by(R15, RAX, 8, 0));
            for line in [0x10, 0x5c, 0x88, 0xd4] {
                c.touch(at(RAX, line));
            }
            c.step();
            c.address(RAX, at(R14, 1));
            c.compare(RAX, RSI);
            c.leave(Unless::AtLeast);
            c.load(RAX, by(R15, RAX, 8, 0));
            c.follow(RAX, 0x10);
            c.touch(at(RAX, 0x10));
            c.step();
        },
    },
    Site {
        at: 0xa5b76,
        bytes: &[0x48, 0x8b, 0x54, 0x24, 0x68],
        free: RAX,
        ahead: occluders,
    },
    Site {
        at: 0x5563cec,
        bytes: &[0x45, 0x89, 0xfb, 0x49, 0xc1, 0xe3, 0x05],
        free: R10,
        ahead: shown_groups,
    },
    Site {
        at: 0x545b2bc,
        bytes: &[0x48, 0x8b, 0x0d, 0xa5, 0x6f, 0x52, 0x03],
        free: RCX,
        ahead: sorted_boxes,
    },
    Site {
        at: 0x4e6e4fa,
        bytes: &[0x48, 0x8b, 0x47, 0x10, 0x89, 0xc9],
        free: RAX,
        ahead: conditions,
    },
    Site {
        at: 0x50b4787,
        bytes: &[0x4d, 0x8b, 0x64, 0x2e, 0x18],
        free: RAX,
        ahead: worn_parts,
    },
    Site {
        at: 0x16497de,
        bytes: &[0x48, 0x8b, 0x55, 0x18, 0x48, 0x8b, 0x45, 0xf8],
        free: RAX,
        ahead: wearer,
    },
    Site {
        at: 0x4da2de2,
        bytes: &[0x41, 0x0f, 0xb7, 0x4e, 0x2a],
        free: RCX,
        ahead: |c| {
            c.touch_to_write(at(RAX, 0x40));
            c.touch_to_write(at(RAX, 0x80));
        },
    },
    Site {
        at: 0x4dcee48,
        bytes: &[0x48, 0x89, 0xc7, 0x48, 0x63, 0x86, 0x40, 0x02, 0x00, 0x00],
        free: RCX,
        ahead: blended,
    },
    Site {
        at: 0x327de82,
        bytes: &[0x48, 0x8b, 0x05, 0x07, 0xde, 0x21, 0x05],
        free: RAX,
        ahead: lamps,
    },
    Site {
        at: 0x4a71066,
        bytes: &[0x48, 0x8b, 0x05, 0xa3, 0xdb, 0x5d, 0x05],
        free: RAX,
        ahead: members,
    },
    Site {
        at: 0x225289,
        bytes: &[0x48, 0x8b, 0x03, 0x48, 0x89, 0xf2],
        free: RAX,
        ahead: requests,
    },
    Site {
        at: 0x4d9c5f4,
        bytes: &[0x4c, 0x8b, 0x24, 0xd8, 0x4d, 0x85, 0xe4],
        free: RCX,
        ahead: fragments,
    },
    Site {
        at: 0x48adb2b,
        bytes: &[0x45, 0x31, 0xff, 0x8a, 0x48, 0x0c],
        free: R10,
        ahead: mirrored,
    },
    Site {
        at: 0x4f4fe95,
        bytes: &[0x41, 0x80, 0x7d, 0xdc, 0x01],
        free: R10,
        ahead: |c| {
            c.touch(at(R13, 0xc0));
            c.touch(at(R13, 0x100));
        },
    },
];

pub const KEPT_IN_L2: &[(usize, &[u8])] = &[
    (0x96909, &[0x41, 0x0f, 0x18, 0x40, 0x28]),
    (0x11100a, &[0x41, 0x0f, 0x18, 0x07]),
    (0x1111ce, &[0x41, 0x0f, 0x18, 0x07]),
    (0x221c283, &[0x0f, 0x18, 0x01]),
    (0x2570be0, &[0x0f, 0x18, 0x01]),
    (0x2628180, &[0x41, 0x0f, 0x18, 0x41, 0x20]),
    (0x267868e, &[0x0f, 0x18, 0x40, 0x20]),
    (0x35b726d, &[0x41, 0x0f, 0x18, 0x00]),
    (0x4e29753, &[0x0f, 0x18, 0x00]),
    (0x4e2975a, &[0x0f, 0x18, 0x00]),
    (0x4e66dd2, &[0x0f, 0x18, 0x01]),
    (0x4e67c26, &[0x0f, 0x18, 0x00]),
    (0x546c7ed, &[0x0f, 0x18, 0x00]),
];
