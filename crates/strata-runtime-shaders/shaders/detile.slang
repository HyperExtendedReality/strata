// Generic Xbox tiled texture detiling & retiling compute shader using 64-bit BDA pointers.
// Supports 1, 2, 4, 8, and 16 byte elements (texels, or BC1-BC7 4x4 blocks).
//
// The swizzle families reproduce Strata's CPU texture model
// (`strata-gpu/src/texture.rs`, the one `strata-hle::xg` reports to titles),
// not AMD's full address equations:
//   mode & 0xFF == 0:  Linear, tightly packed rows (width * bpp)
//   mode & 0xFF == 2:  Linear, rows padded to 256 bytes (SW_MODE 0)
//   mode & 0xFF == 25: 8x8 Morton + 64KB_S_X bank XOR
//   mode & 0xFF == 26: 8x8 Morton + 64KB_D_X bank XOR
//   mode & 0xFF == 27: 8x8 Morton + 64KB_R_X bank XOR
//   any other value:   8x8 Morton micro-tiles (4KB_S/4KB_D/64KB_S/64KB_D)
//   mode & 0x100 != 0: Retile (linear -> tiled) instead of Detile (tiled -> linear)
// The host validates modes before dispatch (`gpu_decode::Gfx10SwizzleMode`).

#include "common.slang"

uint32_t morton8x8(uint32_t lx, uint32_t ly) {
    return ((lx & 1u) << 0) | ((ly & 1u) << 1)
         | ((lx & 2u) << 1) | ((ly & 2u) << 2)
         | ((lx & 4u) << 2) | ((ly & 4u) << 3);
}

uint64_t computeTiledOffset(uint32_t x, uint32_t y, uint32_t width, uint32_t bpp, uint32_t mode) {
    uint32_t sw = mode & 0xFFu;
    if (sw == 0u) {
        return (uint64_t(y) * uint64_t(width) + uint64_t(x)) * uint64_t(bpp);
    }
    if (sw == 2u) {
        uint64_t pitch = ((uint64_t(width) * uint64_t(bpp) + 255u) / 256u) * 256u;
        return uint64_t(y) * pitch + uint64_t(x) * uint64_t(bpp);
    }
    uint32_t tile_x = x >> 3;
    uint32_t tile_y = y >> 3;
    uint32_t tiles_per_row = (width + 7u) >> 3;
    uint32_t lx = x & 7u;
    uint32_t ly = y & 7u;
    if (sw >= 25u && sw <= 27u) {
        // Bank XOR on the micro-tile column, as in texture.rs `morton_xor_offset`.
        uint32_t bank_xor;
        if (sw == 26u) {
            bank_xor = (tile_y & 3u) ^ ((tile_x & 3u) << 1);
        } else if (sw == 27u) {
            bank_xor = (tile_y & 7u) ^ (tile_x & 3u);
        } else {
            bank_xor = tile_y & 3u;
        }
        lx ^= bank_xor & 7u;
    }
    uint32_t intra = morton8x8(lx, ly);
    uint64_t elem = ((uint64_t(tile_y) * uint64_t(tiles_per_row) + uint64_t(tile_x)) << 6) | uint64_t(intra);
    return elem * uint64_t(bpp);
}

void copyElement(uint64_t src_addr, uint64_t dst_addr, uint32_t bpp) {
    if (bpp == 4u) {
        uint32_t *s = (uint32_t *)src_addr;
        uint32_t *d = (uint32_t *)dst_addr;
        *d = *s;
    } else if (bpp == 8u) {
        uint2 *s = (uint2 *)src_addr;
        uint2 *d = (uint2 *)dst_addr;
        *d = *s;
    } else if (bpp == 16u) {
        uint4 *s = (uint4 *)src_addr;
        uint4 *d = (uint4 *)dst_addr;
        *d = *s;
    } else if (bpp == 2u) {
        uint16_t *s = (uint16_t *)src_addr;
        uint16_t *d = (uint16_t *)dst_addr;
        *d = *s;
    } else {
        uint8_t *s = (uint8_t *)src_addr;
        uint8_t *d = (uint8_t *)dst_addr;
        for (uint32_t i = 0u; i < bpp; ++i) {
            d[i] = s[i];
        }
    }
}

[[vk::push_constant]]
ConstantBuffer<DetilePush> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint2 p = dtid.xy;
    if (p.x >= pc.width || p.y >= pc.height || pc.src_addr == 0ul || pc.dst_addr == 0ul) {
        return;
    }
    uint64_t tiled_off = computeTiledOffset(p.x, p.y, pc.width, pc.bpp, pc.swizzle_mode);
    uint64_t linear_off = (uint64_t(p.y) * uint64_t(pc.width) + uint64_t(p.x)) * uint64_t(pc.bpp);
    bool retile = (pc.swizzle_mode & 0x100u) != 0u;
    uint64_t src = pc.src_addr + (retile ? linear_off : tiled_off);
    uint64_t dst = pc.dst_addr + (retile ? tiled_off : linear_off);
    copyElement(src, dst, pc.bpp);
}
