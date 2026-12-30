// No-API Non-RT Ambient GI & Volumetric Air Fallback (Slang -> SPIR-V 1.6, BDA-only).
//
// Replaces missing ray-traced diffuse screen-probe irradiance when hardware RT / ScreenProbes
// tracing is skipped on non-RT GPUs (e.g. Radeon RX 580). Cell/SH-probe algorithm: mode 0 = KEEP :
// Average screen-space radiance (RGBA32F) into 64x36 cells. mode 1 = MEAN : Reduce 64x36 cells into
// cells[CELLS] slow EMA mean (1 group). mode 2 = PLACE : Project 64x36 cell centers from R32F depth
// with sky area cap. mode 3 = GATHER : LDS-tiled (64-thread Wave64) gather into 160x90 1st-order SH
// points. mode 4 = RAISE : Raise/bound R9G9B9E5 (packed uint32) diffuse probes with crease AO. mode
// 5 = AIR : Bound RGBA32F volumetric air probes against room + view radiance. mode 6 = REFLECT: The
// light around along the reflected direction, where the title's reflection rays took the sky's
// (`CS_RayMiss`). mode 7 = LEARN : Note the lit surfaces the picture before showed in a store by
// their place in the world. mode 8 = SELECT : List those of the store the picture does not show
// now, for GATHER to read after the cells.
//
// The store holds surfaces by place and facing, their light without the pre-exposure, filled from
// the picture instead of by rays: a sunlit wall goes on lighting the room when the camera turns
// from it. mode 9 = SMOOTH: Each of the points GATHER made with those around it on its surface.

#include "ambient_common.slang"
#include "cortao_common.slang"

groupshared float4 sh_pos[GATHER_TILE];
groupshared float3 sh_lit[GATHER_TILE];
groupshared float3 sh_face[GATHER_TILE];
groupshared float4 sh_room[GATHER_TILE];
groupshared float3 sh_sm_pos[144];
groupshared float4 sh_sm_r[144];
groupshared float4 sh_sm_g[144];
groupshared float4 sh_sm_b[144];
groupshared float sh_raise_z[100];

// Precomputed sqrt((i + 0.5) / 12.0) radii for the 12-tap crease AO spiral.
static const float CREASE_RAD[12] = {
    0.20412415, 0.35355339, 0.45643546, 0.54006172,
    0.61237244, 0.67700320, 0.73598007, 0.79056942,
    0.84162541, 0.88975652, 0.93541435, 0.97894501
};

// The share of the light around below which a hit on screen found nothing.
static const float NOTHING_FOUND = 0.01;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    if (pc.cells_addr == 0ul || pc.points_addr == 0ul) {
        return;
    }
    float4 *cells = (float4 *)pc.cells_addr;
    float4 *points = (float4 *)pc.points_addr;
    bool safe_mode = (pc.flags & FLAG_SAFE_MODE) != 0u;
    float4 *store = (float4 *)pc.store_addr;
    bool sky_cap = (pc.flags & FLAG_SKY_CAP) != 0u;
    uint src_fmt = (pc.flags >> SRC_FMT_SHIFT) & SRC_FMT_MASK;

    if (pc.mode == 0u) {
        // KEEP: wave-cooperative 1-workgroup-per-cell reduction (64x36 groups of 64 threads).
        if (gid.x >= CX || gid.y >= CY || pc.src_addr == 0ul || pc.width == 0u || pc.height == 0u) {
            return;
        }
        uint2 cell = gid.xy;
        uint cell_idx = cell.y * CX + cell.x;
        // What lamps send beyond SAMPLED_MOST. None of it is the stand-in's own
        // light come back: that is never so bright. The sky's sun is not one.
        uint2 whole = uint2(pc.width, pc.height);
        uint2 from = cell * whole / uint2(CX, CY);
        uint2 to = (cell + 1u) * whole / uint2(CX, CY);
        uint span_x = max(to.x - from.x, 1u);
        uint span_y = max(to.y - from.y, 1u);
        uint area = span_x * span_y;
        uint lanes = WaveGetLaneCount();
        float3 over_part = float3(0.0, 0.0, 0.0);
        if (cells[CELLS + 1u + cell_idx].z <= 900.0) {
            for (uint idx = gi; idx < area; idx += GATHER_TILE) {
                uint px = from.x + (idx % span_x);
                uint py = from.y + (idx / span_x);
                float3 c = load_hdr(pc.src_addr, py * pc.width + px, src_fmt).xyz;
                float l = dot(c, LUMA);
                if (l > SAMPLED_MOST && !bad3(c)) {
                    over_part += max(c, float3(0.0, 0.0, 0.0)) * ((min(l, BRIGHTEST) - SAMPLED_MOST) / l);
                }
            }
            float3 sum_over = WaveActiveSum(over_part);
            if (lanes < GATHER_TILE) {
                if (WaveIsFirstLane()) {
                    sh_lit[gi / lanes] = sum_over;
                }
                GroupMemoryBarrierWithGroupSync();
                if (gi == 0u) {
                    sum_over = float3(0.0, 0.0, 0.0);
                    uint waves = GATHER_TILE / lanes;
                    for (uint w = 0u; w < waves; ++w) {
                        sum_over += sh_lit[w];
                    }
                    sh_pos[0] = float4(sum_over / float(area), 0.0);
                }
            } else if (gi == 0u) {
                sh_pos[0] = float4(sum_over / float(area), 0.0);
            }
        } else if (gi == 0u) {
            sh_pos[0] = float4(0.0, 0.0, 0.0, 0.0);
        }
        GroupMemoryBarrierWithGroupSync();
        float3 over = sh_pos[0].xyz;

        float3 sum_part = float3(0.0, 0.0, 0.0);
        float3 sent_part = float3(0.0, 0.0, 0.0);
        if (gi < 25u) {
            uint x = gi % 5u;
            uint y = gi / 5u;
            float2 uv = (float2(cell) + (float2(x, y) + 0.5) / 5.0) / float2(CX, CY);
            uint2 p = min(uint2(uv * float2(pc.width, pc.height)), uint2(pc.width - 1u, pc.height - 1u));
            float3 c = load_hdr(pc.src_addr, p.y * pc.width + p.x, src_fmt).xyz;
            if (bad3(c)) {
                c = float3(0.0, 0.0, 0.0);
            }
            // Not the stand-in's own light, reflected: fed back to itself
            // it climbed until a street at three at night was lit as by
            // day (run G284). All of the light left there is taken off,
            // not only what that frame added: the resolve's history hands
            // the stand-in's light back as the title's own, and a room
            // went deep red (run G294, red against blue 70 to 1).
            // Noted as what the surface sent of it.
            float4 noted = cells[ADDED + cell_idx * 25u + y * 5u + x];
            float3 added = noted.xyz;
            sent_part = unpack_share(noted.w);
            if (bad3(added)) {
                added = float3(0.0, 0.0, 0.0);
            }
            added = max(added, float3(0.0, 0.0, 0.0)) * pc.carry;
            c = max(c - added, float3(0.0, 0.0, 0.0));
            c /= max(1.0, dot(c, LUMA) / SAMPLED_MOST);
            sum_part = c;
            if (pc.store_addr != 0ul) {
                float4 *kept = (float4 *)pc.store_addr;
                uint k = (cell.y * 5u + y) * 5u * CX + cell.x * 5u + x;
                kept[k] = float4(c + over, kept[PLACES + 2u * k].w);
            }
        }
        float3 sum = WaveActiveSum(sum_part);
        float3 sent = WaveActiveSum(sent_part);
        if (lanes < GATHER_TILE) {
            if (WaveIsFirstLane()) {
                uint w = gi / lanes;
                sh_lit[w] = sum;
                sh_face[w] = sent;
            }
            GroupMemoryBarrierWithGroupSync();
            if (gi != 0u) {
                return;
            }
            sum = float3(0.0, 0.0, 0.0);
            sent = float3(0.0, 0.0, 0.0);
            uint waves = GATHER_TILE / lanes;
            for (uint w = 0u; w < waves; ++w) {
                sum += sh_lit[w];
                sent += sh_face[w];
            }
        } else if (gi != 0u) {
            return;
        }
        cells[cell_idx] = float4(sum / 25.0 + over, pack_share(sent / 25.0));
        cells[FACING + cell_idx].w = dot(over, LUMA);
    } else if (pc.mode == 1u) {
        // MEAN: parallel 64-thread tree reduction of 64x36 cells into slow EMA mean at cells[CELLS].
        // Dispatched with groups [1, 1, 1]; all 64 threads participate in the barriers.
        float3 partial = float3(0.0, 0.0, 0.0);
        float weight = 0.0;
        float lamps = 0.0;
        float sky = 0.0;
        float sky_counts = far_share(1.0e6, cells[OPEN_SKY].x);
        float3 sent = float3(0.0, 0.0, 0.0);
        float4 room = float4(0.0, 0.0, 0.0, 0.0);
        for (uint i = gi; i < CELLS; i += GATHER_TILE) {
            float3 c = cells[i].xyz;
            // Places as PLACE left them the frame before.
            bool is_sky = cells[CELLS + 1u + i].z > 900.0;
            if (cells[CELLS + 1u + i].w < 0.0 && !bad3(c)) {
                room += float4(max(c, float3(0.0, 0.0, 0.0)), 1.0);
            }
            float w = is_sky ? sky_counts : 1.0;
            sky += is_sky ? 1.0 : 0.0;
            weight += w;
            sent += unpack_share(cells[i].w);
            lamps += cells[FACING + i].w;
            if (!bad3(c)) {
                partial += w * max(c, float3(0.0, 0.0, 0.0));
            }
        }
        uint lanes = WaveGetLaneCount();
        float3 sum_lit = WaveActiveSum(partial);
        float3 sum_face = WaveActiveSum(sent);
        float3 sum_pos = WaveActiveSum(float3(weight, lamps, sky));
        float4 sum_room = WaveActiveSum(room);
        if (lanes < GATHER_TILE) {
            if (WaveIsFirstLane()) {
                uint w = gi / lanes;
                sh_lit[w] = sum_lit;
                sh_face[w] = sum_face;
                sh_pos[w] = float4(sum_pos, 0.0);
                sh_room[w] = sum_room;
            }
            GroupMemoryBarrierWithGroupSync();
            if (gi != 0u) {
                return;
            }
            sum_lit = float3(0.0, 0.0, 0.0);
            sum_face = float3(0.0, 0.0, 0.0);
            sum_pos = float3(0.0, 0.0, 0.0);
            sum_room = float4(0.0, 0.0, 0.0, 0.0);
            uint waves = GATHER_TILE / lanes;
            for (uint w = 0u; w < waves; ++w) {
                sum_lit += sh_lit[w];
                sum_face += sh_face[w];
                sum_pos += sh_pos[w].xyz;
                sum_room += sh_room[w];
            }
        } else if (gi != 0u) {
            return;
        }
        float3 sum = sum_lit;
        float4 was = cells[CELLS];
        if (safe_mode && bad4(was)) {
            was = float4(0.0, 0.0, 0.0, 0.0);
        }
        was.xyz *= pc.carry;
        float3 now = sum / max(sum_pos.x, 1.0);
        if (safe_mode && bad3(now)) {
            now = float3(0.0, 0.0, 0.0);
        }
        float a = max(dot(now, LUMA), 1e-5);
        float b = max(dot(was.xyz, LUMA), 1e-5);
        // Either way: only upwards, the light of a sky by day stayed over the
        // street at three at night shown after it (run G293: a hundred times
        // brighter, and a twentieth less a frame).
        bool jumped = pc.jump_factor > 0.0 && max(a / b, b / a) > pc.jump_factor;
        float follow = clamp(pc.follow, 0.0, 1.0);
        float age = (was.w > 0.0 && !jumped) ? (was.w + max(pc.dt, 0.0)) : 0.001;
        float3 updated = (was.w > 0.0) ? lerp(was.xyz, now, jumped ? 1.0 : follow) : now;
        cells[CELLS] = float4(updated, age);
        cells[OPEN_SKY] = float4(sum_pos.z / float(CELLS), 0.0, 0.0, 0.0);
        float4 room_was = cells[INSIDE];
        if (sum_room.w >= float(LEAST_INSIDE)) {
            float3 room_now = sum_room.xyz / sum_room.w;
            bool goes_on = room_was.w > 0.0 && !bad4(room_was) && !jumped;
            cells[INSIDE] = float4(goes_on ? lerp(room_was.xyz * pc.carry, room_now, follow) : room_now,
                sum_room.w / float(CELLS));
        } else {
            cells[INSIDE] = float4(0.0, 0.0, 0.0, 0.0);
        }
        // The sky sends nothing back: it counts as 0.
        float3 share = sum_face / float(CELLS);
        float4 held = cells[RETURNED];
        cells[RETURNED] = float4(held.w > 0.0 && !bad4(held) && !jumped ? lerp(held.xyz, share, follow) : share,
            1.0 + max(sum_pos.y, 0.0) / float(CELLS));
    } else if (pc.mode == 2u) {
        // PLACE: view-space cell center + area weight.
        if (at.x >= CX || at.y >= CY || pc.width == 0u || pc.height == 0u) {
            return;
        }
        float2 size = float2(pc.width, pc.height);
        int2 px = int2((float2(at.xy) + 0.5) * size / float2(CX, CY));
        float3 p = seen_point(px, size);
        float area_w = p.z * p.z * (sky_cap ? far_share(p.z * p.z, cells[OPEN_SKY].x) : 1.0);
        // Below 0: indoors.
        if (p.z <= 900.0 && indoors_at(px)) {
            area_w = -area_w;
        }
        cells[CELLS + 1u + at.y * CX + at.x] = float4(p, area_w);
        cells[FACING + at.y * CX + at.x] = float4(facing_at(px, p, size), 0.0);
    } else if (pc.mode == 3u) {
        // GATHER: LDS-tiled 64-thread reduction into 160x90 1st-order SH probes.
        float2 size = float2(max(pc.width, 1u), max(pc.height, 1u));
        bool valid = (at.x < PX && at.y < PY);
        uint2 safe_at = min(at.xy, uint2(PX - 1u, PY - 1u));
        float3 p = seen_point(int2((float2(safe_at) + 0.5) * size / float2(PX, PY)), size);
        float r2 = 0.25 + 0.0025 * p.z * p.z;
        float r2_q = 0.25 * r2;
        float whole = 0.0;
        float3 toward = float3(0.0, 0.0, 0.0);
        float3 light = float3(0.0, 0.0, 0.0);
        float3 red = float3(0.0, 0.0, 0.0);
        float3 green = float3(0.0, 0.0, 0.0);
        float3 blue = float3(0.0, 0.0, 0.0);
        for (uint base = 0u; base < CELLS; base += GATHER_TILE) {
            float4 cp = cells[CELLS + 1u + base + gi];
            sh_pos[gi] = float4(cp.xyz, abs(cp.w) * 2.0);
            sh_lit[gi] = cells[base + gi].xyz;
            sh_face[gi] = -cells[FACING + base + gi].xyz;
            GroupMemoryBarrierWithGroupSync();
            [unroll(8)]
            for (uint k = 0u; k < GATHER_TILE; ++k) {
                float4 c = sh_pos[k];
                float3 L = sh_lit[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float away = rsqrt(dd + r2_q);
                // As the store's below: ground beside this ground does not light
                // it, and dark ground outweighed the sky (run G297). The sky
                // faces everything.
                float faces = c.z > 900.0 ? 1.0 : max(saturate(dot(sh_face[k], d) * away), LEAST_FACING);
                float w = c.w * faces * rcp(dd + r2);
                float3 wdir = d * (w * away);
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.x * wdir;
                green += L.y * wdir;
                blue += L.z * wdir;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        // The lit surfaces the picture does not show.
        uint listed = pc.store_addr != 0ul ? min(((uint *)pc.store_addr)[0], LISTED) : 0u;
        for (uint base = 0u; base < listed; base += GATHER_TILE) {
            bool there = base + gi < listed;
            uint e = LISTED_AT + (base + gi) * 3u;
            float4 sp = there ? store[e] : float4(0.0, 0.0, 0.0, 0.0);
            sh_pos[gi] = float4(sp.xyz, sp.w * 2.0);
            sh_face[gi] = there ? -store[e + 1u].xyz : float3(0.0, 0.0, 0.0);
            sh_lit[gi] = there ? store[e + 2u].xyz : float3(0.0, 0.0, 0.0);
            GroupMemoryBarrierWithGroupSync();
            [unroll(8)]
            for (uint k = 0u; k < GATHER_TILE; ++k) {
                float4 c = sh_pos[k];
                float3 L = sh_lit[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float away = rsqrt(dd + r2_q);
                // Only what faces this way: a wall's outside does not light the
                // room behind it. Twice, for an even spread to come to one.
                float w = c.w * saturate(dot(sh_face[k], d) * away) * rcp(dd + r2);
                float3 wdir = d * (w * away);
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.x * wdir;
                green += L.y * wdir;
                blue += L.z * wdir;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (!valid) {
            return;
        }
        if ((pc.flags & FLAG_NEAR) != 0u && p.z <= 900.0 && whole > 1e-6) {
            // So far everything lights the point, whatever stands between. Look
            // around it in the depth: a direction that meets a surface has that
            // one's light, and only those left open have the light found above.
            // A plane's half circle is kept as bits, so what is thin hides no
            // more than itself. Neighbouring points turn their planes and shift
            // their steps: RAISE blends each 2x2.
            float far_inv = rcp(whole);
            float3 far_all = light * far_inv;
            float3 far_to = toward * far_inv;
            float3 far_r = red * far_inv - far_all.x * far_to;
            float3 far_g = green * far_inv - far_all.y * far_to;
            float3 far_b = blue * far_inv - far_all.z * far_to;
            int2 centre = int2((float2(safe_at) + 0.5) * size / float2(PX, PY));
            float3 n = facing_at(centre, p, size);
            float3 eye = -normalize(p);
            float3 from = p + n * (0.002 * p.z + 0.004);
            float reach = max(0.6 * size.y, 8.0);
            float thick = max(0.25, 0.06 * p.z);
            uint turn = (at.x & 1u) + 2u * (at.y & 1u);
            uint shift = (at.y & 1u) + 2u * ((at.x ^ at.y) & 1u);
            float3 mean = max(cells[CELLS].xyz, float3(0.0, 0.0, 0.0)) * SEEN_BEHIND;
            const float RCP_PI = 0.318309886;
            float2 inv_size = rcp(size);
            float step_mul = pow(0.5 * reach, rcp(float(NEAR_STEPS)));
            float dist_base = 2.0 * pow(0.5 * reach, ((float(shift) + 0.5) * 0.25) / float(NEAR_STEPS));
            Around got = {};
            for (uint k = 0u; k < NEAR_PLANES; ++k) {
                float a = (float(k) + (float(turn) + 0.5) * 0.25) * (3.14159265 / float(NEAR_PLANES));
                float2 along = float2(cos(a), sin(a));
                // The plane holds the line of sight and `side`; the picture's
                // y runs down.
                float3 side = float3(along.x, -along.y, 0.0);
                side = normalize(side - eye * dot(side, eye));
                float3 axis = cross(side, eye);
                float3 flat_n = n - axis * dot(n, axis);
                float lean = length(flat_n);
                if (lean < 1e-3) {
                    continue;
                }
                float turned = atan2(dot(flat_n, side), dot(flat_n, eye));
                uint hidden = 0u;
                float dist = dist_base;
                for (uint s_idx = 0u; s_idx < NEAR_STEPS; ++s_idx) {
                    for (uint side_i = 0u; side_i < 2u; ++side_i) {
                        float way = side_i != 0u ? -1.0 : 1.0;
                        float2 uv = float2(centre) + along * (way * dist);
                        if (any(uv < 0.0) || any(uv >= size)) {
                            continue;
                        }
                        float3 s = seen_point(int2(uv), size);
                        if (s.z > 900.0) {
                            continue;
                        }
                        float3 d = s - from;
                        float3 behind = d + normalize(s) * thick;
                        float near_a = atan2(dot(d, side), dot(d, eye));
                        float far_a = atan2(dot(behind, side), dot(behind, eye));
                        if (abs(far_a - near_a) > 3.14159265) {
                            continue;
                        }
                        uint bits = parts_between((near_a - turned) * RCP_PI + 0.5, (far_a - turned) * RCP_PI + 0.5)
                            & ~hidden;
                        if (bits == 0u) {
                            continue;
                        }
                        hidden |= bits;
                        uint2 cell = min(uint2(uv * inv_size * float2(CX, CY)), uint2(CX - 1u, CY - 1u));
                        uint ci = cell.y * CX + cell.x;
                        float3 dir = normalize(d);
                        bool faces_us = dot(cells[FACING + ci].xyz, dir) < 0.05;
                        float3 L = faces_us ? cells[ci].xyz : mean;
                        if (bad3(L)) {
                            L = float3(0.0, 0.0, 0.0);
                        }
                        // A part near the line of sight is a sliver of the sphere.
                        float w = float(countbits(bits)) * abs(sin(near_a));
                        got.add(w, dir, max(L, float3(0.0, 0.0, 0.0)));
                    }
                    dist *= step_mul;
                }
                // The open ones, four parts at a time.
                for (uint o = 0u; o < NEAR_PARTS / 4u; ++o) {
                    float open_parts = float(4u - countbits((hidden >> (4u * o)) & 15u));
                    if (open_parts == 0.0) {
                        continue;
                    }
                    float at_a = ((float(o) + 0.5) / float(NEAR_PARTS / 4u) - 0.5) * 3.14159265 + turned;
                    float3 dir = eye * cos(at_a) + side * sin(at_a);
                    float3 L = far_all + 2.0 * float3(dot(far_r, dir), dot(far_g, dir), dot(far_b, dir));
                    got.add(open_parts * abs(sin(at_a)), dir, clamp(L, 0.1 * far_all, 3.0 * far_all));
                }
            }
            if (got.whole > 1e-3 && !bad3(got.light) && !bad3(got.red + got.green + got.blue)) {
                whole = got.whole;
                toward = got.toward;
                light = got.light;
                red = got.red;
                green = got.green;
                blue = got.blue;
            }
        }
        float inv_w = rcp(max(whole, 1e-6));
        light *= inv_w;
        toward *= inv_w;
        // SMOOTH makes the points read of those behind them.
        uint at0 = (at.y * PX + at.x + ((pc.flags & FLAG_NEAR) != 0u ? PX * PY : 0u)) * 3u;
        points[at0] = float4(red * inv_w - light.x * toward, light.x);
        points[at0 + 1u] = float4(green * inv_w - light.y * toward, light.y);
        points[at0 + 2u] = float4(blue * inv_w - light.z * toward, light.z);
    } else if (pc.mode == 9u) {
        // SMOOTH: each point with those around it on the same surface. One
        // looks from a single pixel: on hair and leaves each its own way.
        // Cooperatively load the 12x12 tile into LDS before returning out-of-bounds lanes.
        float2 size = float2(max(pc.width, 1u), max(pc.height, 1u));
        float2 apart = size / float2(PX, PY);
        int2 tile0 = int2(gid.xy * 8u) - int2(2, 2);
        for (uint t = gi; t < 144u; t += GATHER_TILE) {
            int2 q = tile0 + int2(int(t % 12u), int(t / 12u));
            bool in_b = q.x >= 0 && q.y >= 0 && q.x < int(PX) && q.y < int(PY);
            if (in_b) {
                sh_sm_pos[t] = seen_point(int2((float2(q) + 0.5) * apart), size);
                uint from = (uint(q.y) * PX + uint(q.x) + PX * PY) * 3u;
                sh_sm_r[t] = points[from];
                sh_sm_g[t] = points[from + 1u];
                sh_sm_b[t] = points[from + 2u];
            } else {
                sh_sm_pos[t] = float3(0.0, 0.0, -1.0e9);
                sh_sm_r[t] = float4(0.0, 0.0, 0.0, 0.0);
                sh_sm_g[t] = float4(0.0, 0.0, 0.0, 0.0);
                sh_sm_b[t] = float4(0.0, 0.0, 0.0, 0.0);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (at.x >= PX || at.y >= PY) {
            return;
        }
        int2 px = int2((float2(at.xy) + 0.5) * apart);
        uint center_t = (gtid.y + 2u) * 12u + (gtid.x + 2u);
        float3 c = sh_sm_pos[center_t];
        float3 n = facing_at(px, c, size);
        float inv_sigma = rcp(max(0.03 * c.z, 0.02));
        float4 sr = float4(0.0, 0.0, 0.0, 0.0);
        float4 sg = float4(0.0, 0.0, 0.0, 0.0);
        float4 sb = float4(0.0, 0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (int y = -2; y <= 2; ++y) {
            uint row = uint(int(gtid.y) + 2 + y) * 12u;
            for (int x = -2; x <= 2; ++x) {
                uint t = row + uint(int(gtid.x) + 2 + x);
                float3 sp = sh_sm_pos[t];
                if (sp.z < -1.0e8) {
                    continue;
                }
                float4 fr = sh_sm_r[t];
                float4 fg = sh_sm_g[t];
                float4 fb = sh_sm_b[t];
                if (bad4(fr) || bad4(fg) || bad4(fb)) {
                    continue;
                }
                float3 v = sp - c;
                // Off this surface's plane, or far before or behind it.
                float off = min(abs(dot(v, n)), abs(v.z)) * inv_sigma;
                float w = exp2((-0.25 * float(x * x + y * y) - off * off) * 1.44269504);
                sr += w * fr;
                sg += w * fg;
                sb += w * fb;
                wsum += w;
            }
        }
        float by = wsum > 0.0 ? rcp(wsum) : 0.0;
        uint to = (at.y * PX + at.x) * 3u;
        points[to] = sr * by;
        points[to + 1u] = sg * by;
        points[to + 2u] = sb * by;
    } else if (pc.mode == 4u) {
        // RAISE: cooperatively load 10x10 depth tile into LDS for facing_at before returning OOB lanes.
        float near_p = max(pc.near_plane, 1e-4);
        int2 tile0 = int2(gid.xy * 8u) - int2(1, 1);
        for (uint t = gi; t < 100u; t += GATHER_TILE) {
            if (pc.depth_addr != 0ul && pc.width > 0u && pc.height > 0u) {
                int2 q = clamp(
                    tile0 + int2(int(t % 10u), int(t / 10u)),
                    int2(0, 0),
                    int2(int(pc.width) - 1, int(pc.height) - 1)
                );
                float d = ((float *)pc.depth_addr)[uint(q.y) * pc.width + uint(q.x)];
                if (isnan(d) || isinf(d)) {
                    d = 0.0;
                }
                sh_raise_z[t] = min(near_p / max(d, 1e-7), 1000.0);
            } else {
                sh_raise_z[t] = 10.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // RAISE: raise/bound diffuse R9G9B9E5 (packed uint32) screen-probe UAV.
        if (at.x >= pc.width || at.y >= pc.height || pc.src_addr == 0ul) {
            return;
        }
        // The title's light is packed RGB9E5 in 32_UINT, or, stored through a
        // 5_9_9_9 view the host cannot store to, held as RGBA16F.
        bool light_f16 = src_fmt == 1u;
        uint *light_buf = (uint *)pc.src_addr;
        uint idx = at.y * pc.width + at.x;
        float2 size = float2(pc.width, pc.height);
        float2 inv_size = rcp(size);
        float ty = max(pc.tan_y, 1e-4);
        float tx = ty * (size.x / max(size.y, 1.0));
        int2 p = int2(at.xy);
        int2 max_p = int2(int(pc.width) - 1, int(pc.height) - 1);
        uint lz_row = (gtid.y + 1u) * 10u;
        uint lz_col = gtid.x + 1u;
        float cz = sh_raise_z[lz_row + lz_col];
        float2 c_ndc = (float2(p) + 0.5) * inv_size * 2.0 - 1.0;
        float3 c = float3(c_ndc.x * tx * cz, -c_ndc.y * ty * cz, cz);
        float lz = sh_raise_z[lz_row + lz_col - 1u];
        float rz = sh_raise_z[lz_row + lz_col + 1u];
        float uz = sh_raise_z[lz_row - 10u + lz_col];
        float dz = sh_raise_z[lz_row + 10u + lz_col];
        int2 pl = clamp(p + int2(-1, 0), int2(0, 0), max_p);
        int2 pr = clamp(p + int2(1, 0), int2(0, 0), max_p);
        int2 pu = clamp(p + int2(0, -1), int2(0, 0), max_p);
        int2 pd = clamp(p + int2(0, 1), int2(0, 0), max_p);
        float2 l_ndc = (float2(pl) + 0.5) * inv_size * 2.0 - 1.0;
        float2 r_ndc = (float2(pr) + 0.5) * inv_size * 2.0 - 1.0;
        float2 u_ndc = (float2(pu) + 0.5) * inv_size * 2.0 - 1.0;
        float2 d_ndc = (float2(pd) + 0.5) * inv_size * 2.0 - 1.0;
        float3 l_pt = float3(l_ndc.x * tx * lz, -l_ndc.y * ty * lz, lz);
        float3 r_pt = float3(r_ndc.x * tx * rz, -r_ndc.y * ty * rz, rz);
        float3 u_pt = float3(u_ndc.x * tx * uz, -u_ndc.y * ty * uz, uz);
        float3 d_pt = float3(d_ndc.x * tx * dz, -d_ndc.y * ty * dz, dz);
        float3 dx = (abs(l_pt.z - c.z) < abs(r_pt.z - c.z)) ? (c - l_pt) : (r_pt - c);
        float3 dy = (abs(u_pt.z - c.z) < abs(d_pt.z - c.z)) ? (c - u_pt) : (d_pt - c);
        float3 n = normalize(cross(dy, dx) + float3(0.0, 0.0, -1e-9));
        n = dot(n, c) > 0.0 ? -n : n;
        float open = 1.0;
        float radius = max(pc.crease_radius, 0.01);
        float px_r = min(radius * size.y / max(2.0 * ty * c.z, 1e-4), 128.0);
        float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
        bool looked = (pc.flags & FLAG_OPEN) != 0u;
        float4 seen_open = looked && c.z <= 900.0 ? open_at(at.xy, c, n) : float4(n, 1.0);
        if (!looked && pc.crease_strength > 0.0 && px_r >= 1.5 && c.z < 400.0 && pc.depth_addr != 0ul) {
            float sum = 0.0;
            float inv_r2 = rcp(radius * radius);
            float inv_z_cap = rcp(max(0.12 * c.z, 0.20));
            float bias = 0.004 * c.z + 0.005;
            float a0 = noise * 6.2831853;
            float2 rot = float2(cos(a0), sin(a0));
            const float CG = -0.73736888;
            const float SG = 0.67549029;
            const float CG2 = CG * CG - SG * SG;
            const float SG2 = 2.0 * CG * SG;
            bool half_crease = (pc.flags & FLAG_HALF_CREASE) != 0u;
            if (half_crease) {
                [unroll]
                for (int i = 0; i < 6; ++i) {
                    float2 o = rot * (CREASE_RAD[i * 2] * px_r);
                    float3 v = seen_point(p + int2(round(o)), size) - c;
                    float vv = dot(v, v);
                    float over = dot(v, n) - bias;
                    float range_w = saturate(1.0 - vv * inv_r2);
                    if (sky_cap) {
                        range_w *= saturate(1.0 - abs(v.z) * inv_z_cap);
                    }
                    sum += max(over, 0.0) * rsqrt(vv + 1e-6) * range_w;
                    rot = float2(rot.x * CG2 - rot.y * SG2, rot.x * SG2 + rot.y * CG2);
                }
            } else {
                [unroll]
                for (int i = 0; i < 12; ++i) {
                    float2 o = rot * (CREASE_RAD[i] * px_r);
                    float3 v = seen_point(p + int2(round(o)), size) - c;
                    float vv = dot(v, v);
                    float over = dot(v, n) - bias;
                    float range_w = saturate(1.0 - vv * inv_r2);
                    if (sky_cap) {
                        range_w *= saturate(1.0 - abs(v.z) * inv_z_cap);
                    }
                    sum += max(over, 0.0) * rsqrt(vv + 1e-6) * range_w;
                    rot = float2(rot.x * CG - rot.y * SG, rot.x * SG + rot.y * CG);
                }
            }
            // Half of it where GATHER saw what is near: the rest is what is
            // smaller than its points are apart.
            float twice = (pc.flags & FLAG_NEAR) != 0u ? 1.0 : 2.0;
            open = saturate(1.0 - pc.crease_strength * twice * sum / (half_crease ? 6.0 : 12.0));
        }
        if ((pc.flags & FLAG_CONSTANT) != 0u) {
            float3 found = float3(1.0, 0.98, 0.94) * max(pc.level, 0.0) * open;
            if (light_f16) {
                store_hdr(pc.src_addr, idx, src_fmt, found, 1.0);
            } else {
                light_buf[idx] = pack_rgb9e5(found);
            }
            return;
        }
        float2 g = (float2(p) + 0.5) * inv_size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        float4 sr = float4(0.0, 0.0, 0.0, 0.0);
        float4 sg = float4(0.0, 0.0, 0.0, 0.0);
        float4 sb = float4(0.0, 0.0, 0.0, 0.0);
        float wsum = 0.0;
        float inv_c_z = rcp(max(c.z, 1e-4));
        for (int k = 0; k < 4; ++k) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
            float z = seen_point(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
            float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
            float w = (b.x * b.y + 1e-3) * rcp(0.02 + abs(z - c.z) * inv_c_z);
            uint at0 = (uint(q.y) * PX + uint(q.x)) * 3u;
            sr += w * points[at0];
            sg += w * points[at0 + 1u];
            sb += w * points[at0 + 2u];
            wsum += w;
        }
        float inv_wsum = rcp(max(wsum, 1e-6));
        float3 all = float3(sr.w, sg.w, sb.w) * inv_wsum;
        // Of a half sphere's directions twice the first moment is exact.
        float by_way = (pc.flags & FLAG_NEAR) != 0u ? 2.0 : 1.2;
        float3 way = n;
        // What hides light sends some of it on by its own colour, taken to be
        // this surface's (Jimenez and others 2016).
        float3 lets = float3(open, open, open);
        if (looked) {
            open = seen_open.w;
            float3 own = pc.albedo_addr != 0ul
                ? srgb8(((uint *)pc.albedo_addr)[idx])
                : float3(SENT_BACK, SENT_BACK, SENT_BACK);
            float3 ka = 2.0404 * own - 0.3324;
            float3 kb = -4.7951 * own + 0.6417;
            float3 kc = 2.7552 * own + 0.6903;
            lets = max(float3(open, open, open), ((open * ka + kb) * open + kc) * open);
            // The less is open, the more of its light comes one way.
            way = seen_open.xyz;
            by_way = lerp(2.0, by_way, open);
        }
        if ((pc.flags & FLAG_GLOSSY) != 0u) {
            float3 v = normalize(c);
            way = normalize(lerp(n, v - 2.0 * dot(v, n) * n, LOBE_MIRRORED));
            by_way = ((pc.flags & FLAG_NEAR) != 0u ? 2.0 : 1.2) * LOBE_NARROWER;
        }
        float3 found = all + by_way * float3(dot(sr.xyz, way), dot(sg.xyz, way), dot(sb.xyz, way)) * inv_wsum;
        found = clamp(found, 0.2 * all, 2.5 * all);
        float4 inside = cells[INSIDE];
        bool in_room = inside.w > 0.0 && !bad4(inside) && indoors_at(p);
        float3 room_mean = max(in_room ? inside.xyz : cells[CELLS].xyz, float3(0.0, 0.0, 0.0));
        found = lerp(found, room_mean, 0.2);
        if (in_room) {
            found = max(found, ROOM_LEAST * room_mean);
        }
        found *= bounces(cells) * pc.carry * max(pc.level, 0.0) * lets;
        if (pc.albedo_addr != 0ul) {
            // What the title takes off every surface alike is no occlusion of
            // this one: that is `open`.
            found /= TITLE_SHARE;
        }
        room_mean *= pc.carry;
        // No albedo to take out of what surfaces send, so their colour comes
        // back with the light: keep it within MOST_CHROMA, same luminance.
        float hi = max(found.x, max(found.y, found.z));
        float lo = min(found.x, min(found.y, found.z));
        if (hi > MOST_CHROMA * lo) {
            float y = dot(found, LUMA);
            float t = (hi - MOST_CHROMA * lo) / max((MOST_CHROMA - 1.0) * y + hi - MOST_CHROMA * lo, 1e-12);
            found = lerp(found, float3(y, y, y), saturate(t));
        }
        float least = max(pc.floor_level, 0.0);
        if (least > 0.0) {
            float ml = dot(room_mean, LUMA);
            float3 tint = (ml > 1e-5) ? clamp(room_mean / ml, 0.6, 1.6) : float3(1.0, 0.98, 0.94);
            found = max(found, tint * least * open);
        }
        if (safe_mode && bad3(found)) {
            found = float3(1.0, 0.98, 0.94) * least * open;
        }
        float3 was = light_f16
            ? load_hdr(pc.src_addr, idx, src_fmt).xyz
            : unpack_rgb9e5(light_buf[idx]);
        if (safe_mode && bad3(was)) {
            was = float3(0.0, 0.0, 0.0);
        }
        if (was.y < 0.5 * min(was.x, was.z) && max(was.x, was.z) > 0.02) {
            was = float3(0.0, 0.0, 0.0);
        }
        float bound = max(pc.most_mult, 1.0);
        float top = safe_mode
            ? max(max(dot(found, LUMA), least) * bound, 1e-6)
            : max(dot(found, LUMA) * bound, 1e-6);
        float has = dot(was, LUMA);
        was *= min(1.0, top / max(has, 1e-6));
        float3 written = max(was, found);
        if (safe_mode && bad3(written)) {
            written = found;
        }
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1u, CY - 1u));
        uint2 sub = min(uint2((gc - float2(cell)) * 5.0), uint2(4u, 4u));
        uint2 place = uint2((float2(cell) + (float2(sub) + 0.5) / 5.0) * size / float2(CX, CY));
        if (place.x == at.x && place.y == at.y && (pc.flags & FLAG_NOT_NOTED) == 0u) {
            // What the surface sends of it. The sky reflects nothing.
            float3 share = pc.albedo_addr != 0ul
                ? TITLE_SHARE * srgb8(((uint *)pc.albedo_addr)[idx])
                : float3(SENT_BACK, SENT_BACK, SENT_BACK);
            if (c.z > 900.0) {
                share = float3(0.0, 0.0, 0.0);
            }
            cells[ADDED + (cell.y * CX + cell.x) * 25u + sub.y * 5u + sub.x] =
                float4(share * written, pc.albedo_addr != 0ul ? pack_share(share) : 0.0);
        }
        if (light_f16) {
            store_hdr(pc.src_addr, idx, src_fmt, written, 1.0);
        } else {
            light_buf[idx] = pack_rgb9e5(written);
        }
    } else if (pc.mode == 6u) {
        // REFLECT: the image, half the picture's size, is `depth_slices` = width |
        // height << 16; `level` is the share of the estimate, `air_multiple` that
        // of the title's sky kept, no brighter than the estimate. Below 0 what is
        // held are hits found on screen: only those that found next to nothing
        // (metal that met itself, black) take the estimate.
        uint2 whole = uint2(pc.depth_slices & 0xffffu, pc.depth_slices >> 16);
        if (any(at.xy >= whole) || pc.src_addr == 0ul) {
            return;
        }
        float2 size = float2(pc.width, pc.height);
        int2 p = int2((float2(at.xy) + 0.5) * size / float2(whole));
        float3 c = seen_point(p, size);
        // Nothing is reflected by the sky.
        if (c.z >= 999.0) {
            return;
        }
        float3 n = facing_at(p, c, size);
        float3 v = normalize(c);
        float3 ray = v - 2.0 * dot(v, n) * n;
        float2 g = (float2(p) + 0.5) * rcp(size) * float2(PX, PY) - 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        float4 sr = float4(0.0, 0.0, 0.0, 0.0);
        float4 sg = float4(0.0, 0.0, 0.0, 0.0);
        float4 sb = float4(0.0, 0.0, 0.0, 0.0);
        float wsum = 0.0;
        float inv_c_z = rcp(max(c.z, 1e-4));
        for (int k = 0; k < 4; ++k) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
            float z = seen_point(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
            float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
            float w = (b.x * b.y + 1e-3) * rcp(0.02 + abs(z - c.z) * inv_c_z);
            uint at0 = (uint(q.y) * PX + uint(q.x)) * 3u;
            sr += w * points[at0];
            sg += w * points[at0 + 1u];
            sb += w * points[at0 + 2u];
            wsum += w;
        }
        float inv_wsum = rcp(max(wsum, 1e-6));
        float3 all = float3(sr.w, sg.w, sb.w) * inv_wsum;
        // Radiance from the first moments: three times the direction's share
        // for an even spread of directions, a little less for a smooth image.
        float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) * inv_wsum;
        found = clamp(found, 0.1 * all, 3.0 * all);
        found = lerp(found, max(cells[CELLS].xyz, float3(0.0, 0.0, 0.0)), 0.2) * bounces(cells) * pc.carry * max(pc.level, 0.0);
        found = bad3(found) ? float3(0.0, 0.0, 0.0) : max(found, float3(0.0, 0.0, 0.0));
        uint idx = at.y * whole.x + at.x;
        float4 held = load_hdr(pc.src_addr, idx, src_fmt);
        float3 was = bad3(held.xyz) ? float3(0.0, 0.0, 0.0) : max(held.xyz, float3(0.0, 0.0, 0.0));
        if (was.y < 0.5 * min(was.x, was.z) && max(was.x, was.z) > 0.02) {
            was = float3(0.0, 0.0, 0.0);
        }
        if (pc.air_multiple < 0.0) {
            float lit = dot(was, LUMA) / max(dot(found, LUMA), 1e-6);
            float nothing = 1.0 - smoothstep(NOTHING_FOUND, 5.0 * NOTHING_FOUND, lit);
            if (nothing > 0.0) {
                store_hdr(pc.src_addr, idx, src_fmt, lerp(was, found, nothing), held.w);
            }
            return;
        }
        was *= min(1.0, dot(found, LUMA) / max(dot(was, LUMA), 1e-6));
        // Temporal shading-gradient confidence (Remedy LrgLw8mgffo): shorten history on
        // rapid lighting changes, smooth more aggressively on static surfaces.
        float l_found = dot(found, LUMA);
        float l_was = dot(was, LUMA);
        float grad = abs(l_found - l_was) / max(max(l_found, l_was), 1e-4);
        float adaptive_share = saturate(pc.air_multiple * lerp(1.0, 0.35, saturate(grad * 1.5)));
        store_hdr(pc.src_addr, idx, src_fmt, lerp(found, was, adaptive_share), held.w);
    } else if (pc.mode == 7u) {
        // LEARN: before PLACE, so the places are still those of the picture the
        // cells' light was kept from.
        if (at.x >= CX || at.y >= CY || pc.src_addr == 0ul || pc.store_addr == 0ul) {
            return;
        }
        Cameras *cams = (Cameras *)pc.src_addr;
        uint i = at.y * CX + at.x;
        float4 place = cells[CELLS + 1u + i];
        float3 faces = cells[FACING + i].xyz;
        float3 c = cells[i].xyz;
        if (place.w == 0.0 || place.z <= 0.2 || place.z > HELD_FAR || bad3(c) || bad3(faces) || !(pc.pre > 0.0)) {
            return;
        }
        Camera cam = cams->before;
        float3 where = cam.at.xyz + cam.right.xyz * place.x + cam.up.xyz * place.y + cam.ahead.xyz * place.z;
        float3 n = cam.right.xyz * faces.x + cam.up.xyz * faces.y + cam.ahead.xyz * faces.z;
        uint key = held_key(int3(floor(where / HELD_WIDE)), n);
        uint e = HELD_AT + (key % HELD) * 3u;
        // Its place is taken as a number; 0 is none.
        float mark = float((key >> 8) | 1u);
        float now = cams->clock.x;
        float3 lit = max(c, float3(0.0, 0.0, 0.0)) / pc.pre;
        float4 had = store[e];
        if (had.w == mark) {
            float4 was = store[e + 2u];
            if (!bad3(was.xyz)) {
                lit = lerp(was.xyz, lit, 0.3);
            }
        } else if (had.w != 0.0 && now - store[e + 1u].w < 1.0) {
            // Another surface seen just now has the slot.
            return;
        }
        store[e] = float4(where, mark);
        store[e + 1u] = float4(n, now);
        store[e + 2u] = float4(lit, 0.0);
    } else if (pc.mode == 8u) {
        // SELECT: 64 surfaces a group; `depth_slices` is 0 for the pass before
        // it, which empties the list.
        if (pc.src_addr == 0ul || pc.store_addr == 0ul) {
            return;
        }
        if (pc.depth_slices == 0u) {
            if (gi == 0u && at.x == 0u) {
                ((uint *)pc.store_addr)[0] = 0u;
            }
            return;
        }
        uint i = (at.x / 8u) * 64u + gi;
        if (i >= HELD) {
            return;
        }
        uint e = HELD_AT + i * 3u;
        float4 there = store[e];
        if (there.w == 0.0) {
            return;
        }
        Cameras *cams = (Cameras *)pc.src_addr;
        float4 faces = store[e + 1u];
        float unseen = cams->clock.x - faces.w;
        if (!(unseen >= 0.0) || unseen > HELD_FOR || bad3(there.xyz)) {
            store[e].w = 0.0;
            return;
        }
        Camera cam = cams->now;
        float3 d = there.xyz - cam.at.xyz;
        float dd = dot(d, d);
        if (dd > HELD_FAR * HELD_FAR) {
            return;
        }
        float3 v = float3(dot(d, cam.right.xyz), dot(d, cam.up.xyz), dot(d, cam.ahead.xyz));
        if (v.z > 0.2 && abs(v.x) < v.z * cam.right.w && abs(v.y) < v.z * cam.at.w) {
            float2 size = float2(pc.width, pc.height);
            float2 uv = float2(v.x / (v.z * cam.right.w), -v.y / (v.z * cam.at.w)) * 0.5 + 0.5;
            float seen = seen_point(int2(uv * size), size).z;
            if (seen > v.z + 1.0 + 0.05 * v.z) {
                // Seen through: it is gone.
                store[e].w = 0.0;
                return;
            }
            if (seen > v.z - HELD_WIDE - 0.05 * v.z) {
                // On screen: the cells have it.
                return;
            }
        }
        uint slot;
        InterlockedAdd(((uint *)pc.store_addr)[0], 1u, slot);
        if (slot >= LISTED) {
            return;
        }
        // The cells' weights are places' areas over a cell's at one metre, those
        // beyond five metres less (PLACE).
        float cell = 4.0 * cam.right.w * cam.at.w / float(CELLS);
        float weight = HELD_WIDE * HELD_WIDE / max(cell, 1e-6) * min(1.0, MOST_AREA / max(dd, 1e-3))
            * saturate(5.0 * (1.0 - unseen / HELD_FOR));
        uint o = LISTED_AT + slot * 3u;
        store[o] = float4(v, weight);
        store[o + 1u] = float4(dot(faces.xyz, cam.right.xyz), dot(faces.xyz, cam.up.xyz), dot(faces.xyz, cam.ahead.xyz), 0.0);
        store[o + 2u] = float4(store[e + 2u].xyz * pc.pre, 0.0);
    } else if (pc.mode == 5u) {
        // AIR: bound volumetric air-probe volume against room + spot radiance.
        if (at.x >= pc.width || at.y >= pc.height || at.z >= max(pc.depth_slices, 1u) || pc.src_addr == 0ul) {
            return;
        }
        uint idx = (at.z * pc.height + at.y) * pc.width + at.x;
        float4 v = load_hdr(pc.src_addr, idx, src_fmt);
        float3 c = v.xyz;
        if (safe_mode && bad3(c)) {
            store_hdr(pc.src_addr, idx, src_fmt, float3(0.0, 0.0, 0.0), v.w);
            return;
        }
        if (pc.air_multiple <= 0.0) {
            return;
        }
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(pc.width, pc.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));
        uint at0 = (q.y * PX + q.x) * 3u;
        float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);
        // Henyey-Greenstein directional phase modulation along view ray vs local SH gradient
        // (Enshrouded FPPfbkN2W6I): preserves light shafts without lifting dark interior fog.
        float3 sh_dir = float3(
            dot(points[at0].xyz, LUMA),
            dot(points[at0 + 1u].xyz, LUMA),
            dot(points[at0 + 2u].xyz, LUMA)
        );
        float sh_len = length(sh_dir);
        float hg = 1.0;
        if (sh_len > 1e-5) {
            float cos_t = clamp(sh_dir.z / sh_len, -1.0, 1.0);
            float g = 0.45;
            float denom = max(1.0 + g * g - 2.0 * g * cos_t, 1e-3);
            hg = clamp((1.0 - g * g) / (denom * sqrt(denom)), 0.5, 2.0);
        }
        float far = float(at.z) / float(max(pc.depth_slices, 1u));
        float room = max(dot(cells[CELLS].xyz, LUMA) * pc.carry, 1e-4);
        float here = max(dot(seen_there, LUMA) * pc.carry * hg, 1e-4);
        float ref_luma = sky_cap ? lerp(min(room, here), here, far * far) : lerp(room, here, far);
        float cap = pc.air_multiple * ref_luma;
        float has = dot(c, LUMA);
        if (has > cap && has > 1e-6) {
            store_hdr(pc.src_addr, idx, src_fmt, c * (cap / has), v.w);
        }
    }
}
