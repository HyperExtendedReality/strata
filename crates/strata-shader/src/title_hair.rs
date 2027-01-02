//! Three programs of the title that come to the same result with less work, put
//! in by `title_inserts`.
//!
//! - Hair search. One pass writes the index buffer of all hair, a lane for an
//!   index, and the wave asked the records (up to 1,024) one after the other
//!   whose range the index is in. The title appends them with a running total, so
//!   their starts ascend and no index is in two. Now the wave looks for the
//!   record of its first index together, a record a lane, and each lane halves
//!   what is left of those that start in the wave. Whether the record holds the
//!   index is asked as before.
//! - Hair shapes. The solves of the hair try each point against every shape of
//!   the body, near or not. The title has a way around a shape for lanes that it
//!   does not concern; points out of its reach take that now: of a capsule by a
//!   sphere around all of it, of a box where the point was and is beyond the same
//!   face. Both tests are wide, and what they let through is the title's own
//!   arithmetic.
//! - One fill. The pass that finds what the last picture did not show copied the
//!   same square of texels into group memory twice, the depth and then the marks.
//!   One loop brings both.
//!
//! GPL-3.0-or-later.

use std::ops::Range;

/// What goes in front of the instruction at `.0`, and the ones that go.
type Piece = (usize, Vec<u32>, Range<usize>);
/// The branch at word `.1` of the piece at `.0` goes to the title's `.2`.
pub(crate) type Link = (usize, usize, usize);
pub(crate) type Pieces = (Vec<Piece>, Vec<Link>);

const EXEC: u32 = 126;
const VCC: u32 = 106;
const ALL: u32 = 0xc1;
const ZERO: u32 = 0x80;
const LITERAL: u32 = 0xff;

fn v(n: u32) -> u32 {
    256 + n
}
fn int(n: u32) -> u32 {
    ZERO + n
}
fn sop1(op: u32, to: u32, from: u32) -> u32 {
    0xbe80_0000 | to << 16 | op << 8 | from
}
fn sop2(op: u32, to: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | to << 16 | b << 8 | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    0xbf00_0000 | op << 16 | b << 8 | a
}
fn vop1(op: u32, to: u32, from: u32) -> u32 {
    0x7e00_0000 | to << 17 | op << 9 | from
}
/// `b` is a vector register.
fn vop2(op: u32, to: u32, a: u32, b: u32) -> u32 {
    op << 25 | to << 17 | b << 9 | a
}
fn vopc(op: u32, a: u32, b: u32) -> u32 {
    0x7c00_0000 | op << 17 | b << 9 | a
}
/// `abs` and `neg` have a bit for each operand.
fn vop3(op: u32, to: u32, from: [u32; 3], abs: u32, neg: u32) -> [u32; 2] {
    [
        0xd400_0000 | op << 16 | abs << 8 | to,
        from[0] | from[1] << 9 | from[2] << 18 | neg << 29,
    ]
}
/// A branch from the word at `at` of a piece to another word of it.
fn branch(op: u32, at: usize, to: usize) -> u32 {
    0xbf80_0000 | op << 16 | u32::from((to as i32 - at as i32 - 1) as i16 as u16)
}

const S_MOV: u32 = 3;
const S_MOV_64: u32 = 4;
const S_COUNT: u32 = 16;
const S_ADD: u32 = 2;
const S_SUB: u32 = 3;
const S_MIN: u32 = 7;
const S_SELECT: u32 = 10;
const S_AND_64: u32 = 15;
const S_OR: u32 = 16;
const S_ANDN2_64: u32 = 21;
const S_SHL: u32 = 30;
const S_SHR: u32 = 32;
const S_MUL: u32 = 38;
const EQ: u32 = 6;
const GT: u32 = 8;
const IF_0: u32 = 4;
const IF_1: u32 = 5;
const IF_NONE: u32 = 8;
const V_SELECT: u32 = 1;
const V_ADD_F: u32 = 3;
const V_SUB_F: u32 = 4;
const V_MUL_F: u32 = 8;
const V_MUL_24: u32 = 0xb;
const V_MIN_F: u32 = 0xf;
const V_MAX_F: u32 = 0x10;
const V_MIN: u32 = 0x13;
const V_SHL: u32 = 0x1a;
const V_AND: u32 = 0x1b;
const V_ADD: u32 = 0x25;
const V_FMA: u32 = 0x14b;
const V_MOV: u32 = 1;
const V_RCP: u32 = 0x2a;
const LT_F: u32 = 1;
const ALL_NLT_F: u32 = 0x1e;
const LE: u32 = 0xc3;
const GT_V: u32 = 0xc4;
const GE: u32 = 0xc6;
/// As an instruction with three operands.
const LONG: u32 = 0x100;

/// `CSGenerateHairIB`.
pub(crate) const SEARCH: (usize, u64) = (704, 0x750a_badc_4844_4be0);
/// The loop over the records, and behind it, where `v1` is the record or -1.
const SEARCH_LOOP: [usize; 2] = [17, 46];

/// `s6` is the first record and `s7` how many there are, one or more; `v0` the
/// index, `s11` the group.
pub(crate) fn search() -> Pieces {
    const FROM: u32 = 20;
    const LEFT: u32 = 21;
    const STEP: u32 = 22;
    const N: u32 = 26;
    const COUNTS: u32 = 24;
    const LOW: u32 = 28;
    const HIGH: u32 = 29;
    const END: u32 = 30;
    const STARTS: u32 = 0x0fff_ffff;
    // buffer_load_dword from a record of s[12:15], by its index
    let load = |to: u32, at: u32, byte: u32| [0xe030_2000 | byte, 0x8003_0000 | to << 8 | at];
    let and = |to: u32, mask: u32| [vop2(V_AND, to, LITERAL, to), mask];
    let wait = 0xbf8c_3f70; // s_waitcnt vmcnt(0)
    let mut w = vec![
        // v5: the lane's number
        0xd765_0005,
        ALL | ZERO << 9,
        0xd766_0005,
        ALL | v(5) << 9,
        sop2(S_SHL, LOW, 11, int(6)),
        sop2(S_OR, HIGH, LOW, int(63)),
        sop1(S_MOV, FROM, ZERO),
        sop1(S_MOV, LEFT, 7),
    ];
    // How many lanes but the first hold a record below the end that starts at
    // or before `by`: lane n the one n steps on, or the last.
    let ask = |w: &mut Vec<u32>, lane: u32, by: u32| {
        w.extend([
            sop2(S_SUB, END, LEFT, int(1)),
            vop2(V_MIN, 3, END, lane),
            vop2(V_ADD, 3, FROM, 3),
            vop2(V_ADD, 3, 6, 3),
        ]);
        w.extend(load(4, 3, 8));
        w.extend(vop3(GT_V, COUNTS, [LEFT, v(lane), 0], 0, 0));
        w.push(wait);
        w.extend(and(4, STARTS));
        w.extend([
            vopc(GE, by, 4),
            sop2(S_AND_64, COUNTS, COUNTS, VCC),
            sop2(S_ANDN2_64, COUNTS, COUNTS, int(1)),
            sop1(S_COUNT, N, COUNTS),
        ]);
    };
    let turn = w.len();
    w.extend([
        sop2(S_ADD, STEP, LEFT, int(63)),
        sop2(S_SHR, STEP, STEP, int(6)),
        vop2(V_MUL_24, 2, STEP, 5),
    ]);
    ask(&mut w, 2, LOW);
    w.extend([
        sop2(S_MUL, N, N, STEP),
        sop2(S_ADD, FROM, FROM, N),
        sop2(S_SUB, LEFT, LEFT, N),
        sop2(S_MIN, LEFT, LEFT, STEP),
        sopc(GT, LEFT, int(1)),
    ]);
    w.push(branch(IF_1, w.len(), turn));
    // How many of the next ones start in the wave: if all do, there may be more.
    w.push(sop2(S_SUB, LEFT, 7, FROM));
    ask(&mut w, 5, HIGH);
    w.extend([
        sop2(S_ADD, END, N, int(1)),
        sopc(EQ, N, int(63)),
        sop2(S_SELECT, LEFT, LEFT, END),
        vop1(V_MOV, 1, FROM),
        sopc(GT, LEFT, int(1)),
    ]);
    let over = w.len();
    w.push(0);
    let half = w.len();
    w.extend([
        sop2(S_SHR, STEP, LEFT, int(1)),
        vop2(V_ADD, 2, STEP, 1),
        vop2(V_ADD, 3, 6, 2),
    ]);
    w.extend(load(4, 3, 8));
    w.extend([sop2(S_SUB, LEFT, LEFT, STEP), wait]);
    w.extend(and(4, STARTS));
    w.extend([
        vopc(GE, v(0), 4),
        vop2(V_SELECT, 1, v(1), 2),
        sopc(GT, LEFT, int(1)),
    ]);
    w.push(branch(IF_1, w.len(), half));
    w[over] = branch(IF_0, over, w.len());
    // The title's question to that record.
    w.push(vop2(V_ADD, 1, 6, 1));
    w.extend(load(3, 1, 8));
    w.extend(load(4, 1, 12));
    w.push(wait);
    w.extend(and(3, STARTS));
    w.extend(and(4, 0x01ff_ffff));
    w.extend([vop2(V_ADD, 4, v(3), 4), vopc(LE, v(3), 0)]);
    w.extend(vop3(GT_V, COUNTS, [v(4), v(0), 0], 0, 0));
    w.push(sop2(S_AND_64, VCC, VCC, COUNTS));
    w.push(vop2(V_SELECT, 1, ALL, 1));
    let [from, to] = SEARCH_LOOP;
    (vec![(from, w, from..to)], vec![])
}

/// Where a solve of the hair has what a shape is asked about.
pub(crate) struct Solve {
    /// `(length, FNV-1a)` of the code.
    pub key: (usize, u64),
    /// Where the lanes that a shape does not concern go on.
    past: usize,
    /// For these the title has set a weight of 0, and a depth and a direction
    /// that count for nothing.
    idle: [u32; 5],
    /// What the sizes grow by, and 1 over the band in front of the surface.
    more: u32,
    band: u32,
    /// The capsule: where the point from its centre is known, whether the scalar
    /// condition says so or the opposite, that point, the radii and half the
    /// length, and the first of the four scalars of the rotation.
    ball: (usize, bool, [u32; 3], [u32; 3], u32),
    /// The box: where the point is known as seen from it before and now, with
    /// the faces, grown already.
    cube: (usize, [[u32; 3]; 3]),
}

/// The four `CS_SolvePerVertConstraint` with the shapes of the body.
pub(crate) const SOLVES: [Solve; 4] = [
    Solve {
        key: (7296, 0x7e4d_c712_526e_f741),
        past: 1696,
        idle: [40, 38, 32, 34, 37],
        more: 20,
        band: 28,
        ball: (765, false, [27, 26, 25], [35, 36, 33], 8),
        cube: (1179, [[31, 26, 35], [29, 27, 37], [32, 25, 33]]),
    },
    Solve {
        key: (9280, 0x7725_4950_a07c_a3d1),
        past: 1990,
        idle: [45, 44, 38, 39, 40],
        more: 24,
        band: 34,
        ball: (1069, false, [33, 31, 32], [41, 43, 42], 8),
        cube: (1476, [[36, 32, 41], [35, 33, 38], [37, 31, 39]]),
    },
    Solve {
        key: (14720, 0x6f2c_cfef_a912_bda4),
        past: 3300,
        idle: [52, 51, 48, 49, 50],
        more: 24,
        band: 34,
        ball: (832, true, [43, 36, 44], [42, 39, 38], 16),
        cube: (1497, [[45, 44, 39], [40, 43, 42], [35, 36, 38]]),
    },
    Solve {
        key: (17216, 0x4581_61c5_31d8_c434),
        past: 3360,
        idle: [59, 58, 55, 56, 57],
        more: 29,
        band: 40,
        ball: (1130, true, [50, 43, 51], [49, 45, 46], 24),
        cube: (1791, [[52, 51, 45], [48, 50, 49], [44, 43, 53]]),
    },
];

/// Scalar pairs and vector registers that none of the four names.
const PAIR: [u32; 2] = [100, 102];
const T: u32 = 70;
const U: u32 = 71;
const MOST: u32 = 72;
const REACH: u32 = 73;

pub(crate) fn shapes(s: &Solve) -> Pieces {
    let (at, when, point, [one, two, half], turn) = s.ball;
    let mut ball = vec![0];
    // (the larger radius + half the length + more + band) * 1.03125 + 0.001
    ball.extend(vop3(LONG | V_MAX_F, REACH, [v(one), v(two), 0], 3, 0));
    ball.extend(vop3(LONG | V_ADD_F, REACH, [v(REACH), v(half), 0], 2, 0));
    ball.extend([
        vop1(V_RCP, T, v(s.band)),
        vop2(V_ADD_F, REACH, v(s.more), REACH),
        vop2(V_ADD_F, REACH, v(T), REACH),
        vop2(V_MUL_F, REACH, LITERAL, REACH),
        1.031_25f32.to_bits(),
        vop2(V_ADD_F, REACH, LITERAL, REACH),
        0.001f32.to_bits(),
        vop2(V_MUL_F, REACH, v(REACH), REACH),
        vop2(V_MUL_F, MOST, v(point[0]), point[0]),
    ]);
    for p in &point[1..] {
        ball.extend(vop3(V_FMA, MOST, [v(*p), v(*p), v(MOST)], 0, 0));
    }
    // No distance where the rotation is none: |q|^2 - 1 is 1/128 or more.
    ball.push(vop1(V_MOV, T, 0xf3)); // -1.0
    for q in turn..turn + 4 {
        ball.extend(vop3(V_FMA, T, [q, q, v(T)], 0, 0));
    }
    ball.extend([vop1(V_MOV, U, LITERAL), (1.0f32 / 128.0).to_bits()]);
    ball.extend(vop3(LT_F, PAIR[0], [v(T), v(U), 0], 1, 0));
    ball.extend(vop3(LONG | V_SELECT, MOST, [ZERO, v(MOST), PAIR[0]], 0, 0));
    // v_cmpx_nlt_f32: the lanes that are near stay, so does what is no number.
    ball.push(vopc(ALL_NLT_F, v(REACH), MOST));
    let mut links = vec![(at, ball.len(), s.past)];
    ball.push(0xbf80_0000 | IF_NONE << 16);
    ball[0] = branch(if when { IF_0 } else { IF_1 }, 0, ball.len());

    let (at, axes) = s.cube;
    let mut cube = vec![
        vop1(V_RCP, U, v(s.band)),
        vop2(V_ADD_F, U, LITERAL, U),
        2e-4f32.to_bits(),
    ];
    // How far outside the same face the point was and is, over all three.
    for (n, [old, now, face]) in axes.into_iter().enumerate() {
        cube.extend([
            vop2(V_MIN_F, T, v(old), now),
            vop2(V_MAX_F, REACH, v(old), now),
        ]);
        cube.extend(vop3(LONG | V_MAX_F, T, [v(T), v(REACH), 0], 0, 2));
        cube.extend([
            vop2(V_MUL_F, T, LITERAL, T),
            0.999f32.to_bits(),
            vop2(V_SUB_F, T, v(T), face),
        ]);
        cube.push(if n == 0 {
            vop1(V_MOV, MOST, v(T))
        } else {
            vop2(V_MAX_F, MOST, v(T), MOST)
        });
    }
    cube.extend(vop3(LT_F, PAIR[0], [v(U), v(MOST), 0], 0, 0));
    cube.extend([sop1(S_MOV_64, PAIR[1], EXEC), sop1(S_MOV_64, EXEC, PAIR[0])]);
    cube.extend(s.idle.map(|to| vop1(V_MOV, to, ZERO)));
    cube.push(sop2(S_ANDN2_64, EXEC, PAIR[1], PAIR[0]));
    links.push((at, cube.len(), s.past));
    cube.push(0xbf80_0000 | IF_NONE << 16);
    let at = s.ball.0;
    (
        vec![(at, ball, at..at), (s.cube.0, cube, s.cube.0..s.cube.0)],
        links,
    )
}

/// `CS_Disocclusion`.
pub(crate) const ONE_FILL: (usize, u64) = (2880, 0x23e5_bdac_98f9_85c4);

/// Both loops go over the same 10 by 10 texels: the first reads the depth of
/// `v[10:11]` as number `v4`, the second wrote the marks 400 bytes further on.
pub(crate) fn one_fill(words: &[u32]) -> Pieces {
    /// The second loop, with what stands around it, and its lines that make the
    /// marks out of `v8` and write them to `v10`.
    const SECOND: [usize; 2] = [389, 437];
    const MARKS: [usize; 2] = [417, 432];
    /// The view of the marks, in scalars that the program does not name.
    const VIEW: u32 = 72;
    let mut marks = vec![vop1(V_MOV, 8, v(12)), vop1(V_MOV, 10, v(13))];
    marks.extend(&words[MARKS[0]..MARKS[1]]);
    (
        vec![
            // s_load_dwordx8, the second loop's
            (45, vec![words[391] | VIEW << 6, words[392]], 45..45),
            (66, vec![vop2(V_SHL, 13, int(2), 4)], 66..66),
            // image_load, the second loop's
            (69, vec![words[412], VIEW / 4 << 16 | 12 << 8 | 10], 69..69),
            (79, marks, 79..79),
            (SECOND[0], vec![], SECOND[0]..SECOND[1]),
        ],
        vec![],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2;

    /// Every piece is whole instructions, and its branches go to one of them or
    /// to what follows it.
    #[test]
    fn the_pieces_are_programs() {
        // With the title's lines where the single fill copies them from.
        let mut words = vec![0xbf80_0000; ONE_FILL.0 / 4];
        words[391] = 0xf40c_001e; // s_load_dwordx8 s[0:7], s[60:61], 64
        words[392] = 0xfa00_0040;
        words[412] = 0xf000_0208; // image_load, green, 2D
        let all = SOLVES
            .iter()
            .map(shapes)
            .chain([search(), one_fill(&words)]);
        for (pieces, links) in all {
            for (at, piece, gone) in &pieces {
                assert_eq!(*at, gone.start);
                if piece.is_empty() {
                    continue;
                }
                let p = rdna2::decode_program(piece).unwrap();
                assert_eq!(p.iter().map(|i| i.len_dw).sum::<usize>(), piece.len());
                for i in &p {
                    if let Some(to) = rdna2::branch_target(&i.inst) {
                        assert!(to == piece.len() || p.iter().any(|i| i.pc == to));
                    }
                }
            }
            for (at, word, _) in links {
                let piece = pieces.iter().find(|p| p.0 == at).unwrap();
                assert_eq!(piece.1[word] >> 23, 0x17f);
            }
        }
    }
}
