//! `image_bvh64_intersect_ray` as the card runs it, against the CPU reference
//! ([`strata_shader::bvh::intersect_node`]), over random nodes of every kind.

use strata_shader::rdna2::encode;
use strata_shader::{bvh, opt, rdna2, spirv, ssa, wave};

/// xorshift: the same nodes every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as u32
    }
    /// In `-r..r`, in steps of 1/8: rays often pass exactly through edges.
    fn near(&mut self, r: f32) -> f32 {
        (self.next() % 1024) as f32 / 512.0 * r - r
    }
}

fn half(v: f32) -> u32 {
    let b = v.to_bits();
    if v == 0.0 {
        return b >> 16;
    }
    (b >> 16 & 0x8000) | ((b >> 13 & 0x3_ffff) - (112 << 10))
}

/// A node of `kind`, 32 dwords.
fn node(r: &mut Random, kind: u32) -> [u32; 32] {
    let mut n = [0u32; 32];
    if kind < 4 {
        for w in &mut n[..15] {
            *w = r.near(4.0).to_bits();
        }
        // Every byte names two different corners.
        n[15] = 0x0904_0609;
        return n;
    }
    for i in 0..4 {
        n[i] = if r.next() % 6 == 0 {
            u32::MAX
        } else {
            r.next() >> 3
        };
        let mut b = [0f32; 6];
        for a in 0..3 {
            let (x, y) = (r.near(8.0), r.near(8.0));
            (b[a], b[3 + a]) = (x.min(y), x.max(y));
        }
        // Turned inside out now and then: never entered.
        if r.next() % 8 == 0 {
            b.swap(0, 3);
        }
        for (k, v) in b.into_iter().enumerate() {
            if kind == 5 {
                n[4 + 6 * i + k] = v.to_bits();
            } else {
                n[4 + (6 * i + k) / 2] |= half(v) << (16 * (k % 2));
            }
        }
    }
    n
}

#[test]
fn the_card_tests_nodes_as_the_reference_does() {
    let Ok(runner) = strata_gpu::runner::ComputeRunner::new() else {
        eprintln!("no Vulkan device: not run");
        return;
    };
    // v0: the lane. A record of 64 bytes holds the instruction's operands.
    let mut code = vec![encode::v_lshlrev_b32_imm(1, 6, 0)];
    for k in 0..12u8 {
        code.extend(encode::global_load_dword(8 + k, 1, 0, 4 * u16::from(k)));
    }
    code.push(encode::s_waitcnt());
    // The descriptor is in s4-s7, the results' address in s2.
    code.extend(encode::image_bvh64_intersect_ray(20, 8, 4));
    code.push(encode::v_lshlrev_b32_imm(2, 4, 0));
    code.push(encode::s_waitcnt());
    for k in 0..4u8 {
        code.extend(encode::global_store_dword(2, 20 + k, 2, 4 * u16::from(k)));
    }
    code.push(encode::s_endpgm());
    let program = rdna2::decode_program(&code).unwrap();
    let live = wave::analyze_wave_liveness(&program);
    let mut module =
        ssa::build_ssa_with(&program, &live, [64, 1, 1], &ssa::BuildOptions::default()).unwrap();
    opt::optimize(&mut module);
    let words = spirv::emit_spirv(&module);

    const RAYS: usize = 1 << 16;
    let mut nodes = runner.alloc_bda_buffer((RAYS * 128) as u64).unwrap();
    let mut rays = runner.alloc_bda_buffer((RAYS * 64) as u64).unwrap();
    let mut results = runner.alloc_bda_buffer((RAYS * 16) as u64).unwrap();
    assert_eq!(nodes.bda % 256, 0);
    let mut random = Random(0x1234_5678_9abc_def1);
    for sort in [true, false] {
        let mut expected = Vec::with_capacity(RAYS);
        let mut kinds = Vec::with_capacity(RAYS);
        unsafe {
            let nodes = nodes.as_mut_slice::<[u32; 32]>(RAYS);
            let rays = rays.as_mut_slice::<[u32; 16]>(RAYS);
            results.as_mut_slice::<u32>(RAYS * 4).fill(0xdead_beef);
            for i in 0..RAYS {
                let kind = random.next() % 8;
                nodes[i] = node(&mut random, kind);
                // At the middle of the nodes, or most triangles are missed.
                let origin = [0; 3].map(|_| random.near(8.0));
                let mut dir = origin.map(|o| (random.near(2.0) - o) / 8.0);
                if random.next() % 4 == 0 {
                    dir[(random.next() % 3) as usize] = 0.0;
                }
                let ray = bvh::Ray {
                    t_max: (random.next() % 64) as f32,
                    origin,
                    dir,
                    inv_dir: dir.map(|d| 1.0 / d),
                };
                // One pointer in 32 lies past the structure's end.
                let index = if random.next() % 32 == 0 {
                    2 * RAYS + i
                } else {
                    2 * i
                };
                rays[i][0] = (index as u32) << 3 | kind;
                rays[i][1] = 0;
                rays[i][2] = ray.t_max.to_bits();
                for a in 0..3 {
                    rays[i][3 + a] = ray.origin[a].to_bits();
                    rays[i][6 + a] = ray.dir[a].to_bits();
                    rays[i][9 + a] = ray.inv_dir[a].to_bits();
                }
                let words: &[u32; 28] = nodes[i][..28].try_into().unwrap();
                let kind = if index >= 2 * RAYS { 7 } else { kind };
                expected.push(bvh::intersect_node(&ray, words, kind, sort));
                kinds.push(kind);
            }
        }
        let mut s = [0u32; 32];
        (s[0], s[1]) = (rays.bda as u32, (rays.bda >> 32) as u32);
        (s[2], s[3]) = (results.bda as u32, (results.bda >> 32) as u32);
        s[4] = (nodes.bda >> 8) as u32;
        s[5] = (nodes.bda >> 40) as u32 | if sort { bvh::BOX_SORT } else { 0 };
        s[6] = 2 * RAYS as u32 - 1;
        s[7] = 8 << 28 | 1 << 24;
        let push: Vec<u8> = s.iter().flat_map(|w| w.to_le_bytes()).collect();
        runner
            .dispatch_spirv(&words, &push, [(RAYS / 64) as u32, 1, 1])
            .unwrap();
        let got = unsafe { results.as_slice::<[u32; 4]>(RAYS) };
        let mut hits = [0usize; 8];
        let mut wrong = [0usize; 8];
        for i in 0..RAYS {
            let k = kinds[i] as usize;
            let same = got[i].iter().zip(&expected[i]).all(|(&g, &e)| {
                // (Zero has two signs, and no-numbers many forms.)
                let (x, y) = (f32::from_bits(g), f32::from_bits(e));
                g == e || k < 4 && (x == y || x.is_nan() && y.is_nan())
            });
            if !same {
                if wrong[k] < 2 {
                    eprintln!("kind {k}: {:x?} is not {:x?}", got[i], expected[i]);
                }
                wrong[k] += 1;
            }
            hits[k] += usize::from(match k {
                0..4 => f32::from_bits(expected[i][0]).is_finite(),
                _ => expected[i] != [u32::MAX; 4],
            });
        }
        eprintln!("sort {sort}: hits by kind {hits:?}, wrong {wrong:?}");
        assert!(hits[..6].iter().all(|&h| h > 500), "{hits:?}");
        assert_eq!(wrong, [0; 8]);
    }
}
