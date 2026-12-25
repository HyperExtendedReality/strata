//! Comprehensive DXGI / GFX10 texture-format table and RDNA2 (GFX10.3) tiled
//! surface addressing (1D/2D/3D, linear, 256B, 4KB, and 64KB swizzle modes,
//! mip chains, mip tails, and CPU detile/retile).

use std::sync::OnceLock;
use thiserror::Error;

/// Numeric interpretation of a texture format's channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChannelKind {
    Unorm,
    Snorm,
    Srgb,
    Uint,
    Sint,
    Float,
    DepthStencil,
    Typeless,
}

/// Complete metadata for a DXGI / console texture format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureFormatInfo {
    pub dxgi: u32,
    pub name: &'static str,
    /// Bytes per texel (uncompressed) or per 4x4 block (BC formats).
    pub element_bytes: u32,
    /// Block width/height in texels (1 for uncompressed, 4 for BC1..BC7).
    pub block_dim: u32,
    pub channels: u8,
    pub kind: ChannelKind,
    /// Corresponding GFX10 unified `IMG_FORMAT` code, if directly representable.
    pub gfx10_code: Option<u16>,
}

impl TextureFormatInfo {
    pub const fn is_compressed(&self) -> bool {
        self.block_dim > 1
    }

    pub const fn is_srgb(&self) -> bool {
        matches!(self.kind, ChannelKind::Srgb)
    }

    pub const fn is_depth_stencil(&self) -> bool {
        matches!(self.kind, ChannelKind::DepthStencil)
    }

    /// BC format number (1..=7) if this is a block-compressed format.
    pub const fn bc_number(&self) -> Option<u8> {
        match self.dxgi {
            70..=72 => Some(1),
            73..=75 => Some(2),
            76..=78 => Some(3),
            79..=81 => Some(4),
            82..=84 => Some(5),
            94..=96 => Some(6),
            97..=99 => Some(7),
            _ => None,
        }
    }
}

/// Full DXGI texture-format table covering uncompressed, packed, depth/stencil,
/// sRGB, and BC1-BC7 formats used by D3D12.X titles.
pub const FORMAT_TABLE: &[TextureFormatInfo] = &[
    // 128-bit formats
    TextureFormatInfo {
        dxgi: 1,
        name: "R32G32B32A32_TYPELESS",
        element_bytes: 16,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(77),
    },
    TextureFormatInfo {
        dxgi: 2,
        name: "R32G32B32A32_FLOAT",
        element_bytes: 16,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Float,
        gfx10_code: Some(77),
    },
    TextureFormatInfo {
        dxgi: 3,
        name: "R32G32B32A32_UINT",
        element_bytes: 16,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Uint,
        gfx10_code: Some(75),
    },
    TextureFormatInfo {
        dxgi: 4,
        name: "R32G32B32A32_SINT",
        element_bytes: 16,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Sint,
        gfx10_code: Some(76),
    },
    // 96-bit formats
    TextureFormatInfo {
        dxgi: 5,
        name: "R32G32B32_TYPELESS",
        element_bytes: 12,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(74),
    },
    TextureFormatInfo {
        dxgi: 6,
        name: "R32G32B32_FLOAT",
        element_bytes: 12,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Float,
        gfx10_code: Some(74),
    },
    TextureFormatInfo {
        dxgi: 7,
        name: "R32G32B32_UINT",
        element_bytes: 12,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Uint,
        gfx10_code: Some(72),
    },
    TextureFormatInfo {
        dxgi: 8,
        name: "R32G32B32_SINT",
        element_bytes: 12,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Sint,
        gfx10_code: Some(73),
    },
    // 64-bit formats
    TextureFormatInfo {
        dxgi: 9,
        name: "R16G16B16A16_TYPELESS",
        element_bytes: 8,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(71),
    },
    TextureFormatInfo {
        dxgi: 10,
        name: "R16G16B16A16_FLOAT",
        element_bytes: 8,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Float,
        gfx10_code: Some(71),
    },
    TextureFormatInfo {
        dxgi: 11,
        name: "R16G16B16A16_UNORM",
        element_bytes: 8,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(65),
    },
    TextureFormatInfo {
        dxgi: 12,
        name: "R16G16B16A16_UINT",
        element_bytes: 8,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Uint,
        gfx10_code: Some(69),
    },
    TextureFormatInfo {
        dxgi: 13,
        name: "R16G16B16A16_SNORM",
        element_bytes: 8,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(66),
    },
    TextureFormatInfo {
        dxgi: 14,
        name: "R16G16B16A16_SINT",
        element_bytes: 8,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Sint,
        gfx10_code: Some(70),
    },
    TextureFormatInfo {
        dxgi: 15,
        name: "R32G32_TYPELESS",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(64),
    },
    TextureFormatInfo {
        dxgi: 16,
        name: "R32G32_FLOAT",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Float,
        gfx10_code: Some(64),
    },
    TextureFormatInfo {
        dxgi: 17,
        name: "R32G32_UINT",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Uint,
        gfx10_code: Some(62),
    },
    TextureFormatInfo {
        dxgi: 18,
        name: "R32G32_SINT",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Sint,
        gfx10_code: Some(63),
    },
    TextureFormatInfo {
        dxgi: 19,
        name: "R32G8X24_TYPELESS",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 20,
        name: "D32_FLOAT_S8X24_UINT",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::DepthStencil,
        gfx10_code: None,
    },
    // 32-bit packed & RGBA8
    TextureFormatInfo {
        dxgi: 23,
        name: "R10G10B10A2_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(50),
    },
    TextureFormatInfo {
        dxgi: 24,
        name: "R10G10B10A2_UNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(50),
    },
    TextureFormatInfo {
        dxgi: 25,
        name: "R10G10B10A2_UINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Uint,
        gfx10_code: Some(54),
    },
    TextureFormatInfo {
        dxgi: 26,
        name: "R11G11B10_FLOAT",
        element_bytes: 4,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Float,
        gfx10_code: Some(36),
    },
    TextureFormatInfo {
        dxgi: 27,
        name: "R8G8B8A8_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(56),
    },
    TextureFormatInfo {
        dxgi: 28,
        name: "R8G8B8A8_UNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(56),
    },
    TextureFormatInfo {
        dxgi: 29,
        name: "R8G8B8A8_UNORM_SRGB",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Srgb,
        gfx10_code: Some(56),
    },
    TextureFormatInfo {
        dxgi: 30,
        name: "R8G8B8A8_UINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Uint,
        gfx10_code: Some(60),
    },
    TextureFormatInfo {
        dxgi: 31,
        name: "R8G8B8A8_SNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(57),
    },
    TextureFormatInfo {
        dxgi: 32,
        name: "R8G8B8A8_SINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Sint,
        gfx10_code: Some(61),
    },
    TextureFormatInfo {
        dxgi: 33,
        name: "R16G16_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(29),
    },
    TextureFormatInfo {
        dxgi: 34,
        name: "R16G16_FLOAT",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Float,
        gfx10_code: Some(29),
    },
    TextureFormatInfo {
        dxgi: 35,
        name: "R16G16_UNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(23),
    },
    TextureFormatInfo {
        dxgi: 36,
        name: "R16G16_UINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Uint,
        gfx10_code: Some(27),
    },
    TextureFormatInfo {
        dxgi: 37,
        name: "R16G16_SNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(24),
    },
    TextureFormatInfo {
        dxgi: 38,
        name: "R16G16_SINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Sint,
        gfx10_code: Some(28),
    },
    TextureFormatInfo {
        dxgi: 39,
        name: "R32_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(22),
    },
    TextureFormatInfo {
        dxgi: 40,
        name: "D32_FLOAT",
        element_bytes: 4,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::DepthStencil,
        gfx10_code: Some(22),
    },
    TextureFormatInfo {
        dxgi: 41,
        name: "R32_FLOAT",
        element_bytes: 4,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Float,
        gfx10_code: Some(22),
    },
    TextureFormatInfo {
        dxgi: 42,
        name: "R32_UINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Uint,
        gfx10_code: Some(20),
    },
    TextureFormatInfo {
        dxgi: 43,
        name: "R32_SINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Sint,
        gfx10_code: Some(21),
    },
    TextureFormatInfo {
        dxgi: 44,
        name: "R24G8_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 45,
        name: "D24_UNORM_S8_UINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::DepthStencil,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 67,
        name: "R9G9B9E5_SHAREDEXP",
        element_bytes: 4,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Float,
        gfx10_code: None,
    },
    // 16-bit formats
    TextureFormatInfo {
        dxgi: 48,
        name: "R8G8_TYPELESS",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(14),
    },
    TextureFormatInfo {
        dxgi: 49,
        name: "R8G8_UNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(14),
    },
    TextureFormatInfo {
        dxgi: 50,
        name: "R8G8_UINT",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Uint,
        gfx10_code: Some(18),
    },
    TextureFormatInfo {
        dxgi: 51,
        name: "R8G8_SNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(15),
    },
    TextureFormatInfo {
        dxgi: 52,
        name: "R8G8_SINT",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Sint,
        gfx10_code: Some(19),
    },
    TextureFormatInfo {
        dxgi: 53,
        name: "R16_TYPELESS",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(13),
    },
    TextureFormatInfo {
        dxgi: 54,
        name: "R16_FLOAT",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Float,
        gfx10_code: Some(13),
    },
    TextureFormatInfo {
        dxgi: 55,
        name: "D16_UNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::DepthStencil,
        gfx10_code: Some(7),
    },
    TextureFormatInfo {
        dxgi: 56,
        name: "R16_UNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(7),
    },
    TextureFormatInfo {
        dxgi: 57,
        name: "R16_UINT",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Uint,
        gfx10_code: Some(11),
    },
    TextureFormatInfo {
        dxgi: 58,
        name: "R16_SNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(8),
    },
    TextureFormatInfo {
        dxgi: 59,
        name: "R16_SINT",
        element_bytes: 2,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Sint,
        gfx10_code: Some(12),
    },
    TextureFormatInfo {
        dxgi: 85,
        name: "B5G6R5_UNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 3,
        kind: ChannelKind::Unorm,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 86,
        name: "B5G5R5A1_UNORM",
        element_bytes: 2,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: None,
    },
    // 8-bit formats
    TextureFormatInfo {
        dxgi: 60,
        name: "R8_TYPELESS",
        element_bytes: 1,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(1),
    },
    TextureFormatInfo {
        dxgi: 61,
        name: "R8_UNORM",
        element_bytes: 1,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(1),
    },
    TextureFormatInfo {
        dxgi: 62,
        name: "R8_UINT",
        element_bytes: 1,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Uint,
        gfx10_code: Some(5),
    },
    TextureFormatInfo {
        dxgi: 63,
        name: "R8_SNORM",
        element_bytes: 1,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(2),
    },
    TextureFormatInfo {
        dxgi: 64,
        name: "R8_SINT",
        element_bytes: 1,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Sint,
        gfx10_code: Some(6),
    },
    TextureFormatInfo {
        dxgi: 65,
        name: "A8_UNORM",
        element_bytes: 1,
        block_dim: 1,
        channels: 1,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(1),
    },
    // BGRA8
    TextureFormatInfo {
        dxgi: 87,
        name: "B8G8R8A8_UNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(56),
    },
    TextureFormatInfo {
        dxgi: 88,
        name: "B8G8R8X8_UNORM",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(56),
    },
    TextureFormatInfo {
        dxgi: 90,
        name: "B8G8R8A8_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(56),
    },
    TextureFormatInfo {
        dxgi: 91,
        name: "B8G8R8A8_UNORM_SRGB",
        element_bytes: 4,
        block_dim: 1,
        channels: 4,
        kind: ChannelKind::Srgb,
        gfx10_code: Some(56),
    },
    // Block-compressed BC1..BC7
    TextureFormatInfo {
        dxgi: 70,
        name: "BC1_TYPELESS",
        element_bytes: 8,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(80),
    },
    TextureFormatInfo {
        dxgi: 71,
        name: "BC1_UNORM",
        element_bytes: 8,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(80),
    },
    TextureFormatInfo {
        dxgi: 72,
        name: "BC1_UNORM_SRGB",
        element_bytes: 8,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Srgb,
        gfx10_code: Some(81),
    },
    TextureFormatInfo {
        dxgi: 73,
        name: "BC2_TYPELESS",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(82),
    },
    TextureFormatInfo {
        dxgi: 74,
        name: "BC2_UNORM",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(82),
    },
    TextureFormatInfo {
        dxgi: 75,
        name: "BC2_UNORM_SRGB",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Srgb,
        gfx10_code: Some(83),
    },
    TextureFormatInfo {
        dxgi: 76,
        name: "BC3_TYPELESS",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(84),
    },
    TextureFormatInfo {
        dxgi: 77,
        name: "BC3_UNORM",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(84),
    },
    TextureFormatInfo {
        dxgi: 78,
        name: "BC3_UNORM_SRGB",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Srgb,
        gfx10_code: Some(85),
    },
    TextureFormatInfo {
        dxgi: 79,
        name: "BC4_TYPELESS",
        element_bytes: 8,
        block_dim: 4,
        channels: 1,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(86),
    },
    TextureFormatInfo {
        dxgi: 80,
        name: "BC4_UNORM",
        element_bytes: 8,
        block_dim: 4,
        channels: 1,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(86),
    },
    TextureFormatInfo {
        dxgi: 81,
        name: "BC4_SNORM",
        element_bytes: 8,
        block_dim: 4,
        channels: 1,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(87),
    },
    TextureFormatInfo {
        dxgi: 82,
        name: "BC5_TYPELESS",
        element_bytes: 16,
        block_dim: 4,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(88),
    },
    TextureFormatInfo {
        dxgi: 83,
        name: "BC5_UNORM",
        element_bytes: 16,
        block_dim: 4,
        channels: 2,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(88),
    },
    TextureFormatInfo {
        dxgi: 84,
        name: "BC5_SNORM",
        element_bytes: 16,
        block_dim: 4,
        channels: 2,
        kind: ChannelKind::Snorm,
        gfx10_code: Some(89),
    },
    TextureFormatInfo {
        dxgi: 94,
        name: "BC6H_TYPELESS",
        element_bytes: 16,
        block_dim: 4,
        channels: 3,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(90),
    },
    TextureFormatInfo {
        dxgi: 95,
        name: "BC6H_UF16",
        element_bytes: 16,
        block_dim: 4,
        channels: 3,
        kind: ChannelKind::Float,
        gfx10_code: Some(90),
    },
    TextureFormatInfo {
        dxgi: 96,
        name: "BC6H_SF16",
        element_bytes: 16,
        block_dim: 4,
        channels: 3,
        kind: ChannelKind::Float,
        gfx10_code: Some(91),
    },
    TextureFormatInfo {
        dxgi: 97,
        name: "BC7_TYPELESS",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Typeless,
        gfx10_code: Some(92),
    },
    TextureFormatInfo {
        dxgi: 98,
        name: "BC7_UNORM",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Unorm,
        gfx10_code: Some(92),
    },
    TextureFormatInfo {
        dxgi: 99,
        name: "BC7_UNORM_SRGB",
        element_bytes: 16,
        block_dim: 4,
        channels: 4,
        kind: ChannelKind::Srgb,
        gfx10_code: Some(93),
    },
    // The remaining depth formats with a stencil plane; 118-120 are the
    // console's 16-bit ones.
    TextureFormatInfo {
        dxgi: 21,
        name: "R32_FLOAT_X8X24_TYPELESS",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 22,
        name: "X32_TYPELESS_G8X24_UINT",
        element_bytes: 8,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 46,
        name: "R24_UNORM_X8_TYPELESS",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 47,
        name: "X24_TYPELESS_G8_UINT",
        element_bytes: 4,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 118,
        name: "D16_UNORM_S8_UINT",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::DepthStencil,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 119,
        name: "R16_UNORM_X8_TYPELESS",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
    TextureFormatInfo {
        dxgi: 120,
        name: "X16_TYPELESS_G8_UINT",
        element_bytes: 2,
        block_dim: 1,
        channels: 2,
        kind: ChannelKind::Typeless,
        gfx10_code: None,
    },
];

/// Look up a texture format by DXGI format number.
pub fn lookup_dxgi(dxgi: u32) -> Option<&'static TextureFormatInfo> {
    FORMAT_TABLE.iter().find(|f| f.dxgi == dxgi)
}

/// Look up a texture format by GFX10 unified `IMG_FORMAT` code.
pub fn lookup_gfx10(code: u16) -> Option<&'static TextureFormatInfo> {
    FORMAT_TABLE.iter().find(|f| f.gfx10_code == Some(code))
}

// ============================================================================
// RDNA2 (GFX10.3) Swizzle Modes & Tiled Surface Addressing
// ============================================================================

/// RDNA2 hardware swizzle mode (`ADDR_SW_*` numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    pub const fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    pub const fn is_standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    pub const fn is_display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    pub const fn is_z_order(self) -> bool {
        self.0 == 24
    }

    pub const fn is_xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    #[error("invalid texture layout description")]
    Invalid,
    #[error("unsupported swizzle mode or dimension")]
    Unsupported,
    #[error("buffer too small for surface copy")]
    TooSmall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceDesc {
    pub dimension: Dimension,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mips: u32,
    pub element_bytes: u32,
    pub block_dim: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipLayout {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    pub offset: u64,
    pub size_bytes: u64,
    pub in_tail: bool,
    pub tail_offset: u32,
    pub tail_x: u32,
    pub tail_y: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sw4KbAddress {
    pub offset: u64,
    pub size: u64,
    pub pitch_blocks: u32,
    pub x_shift: u32,
    pub y_shift: u32,
    pub x_mask: u32,
    pub y_mask: u32,
    pub tail_x: u32,
    pub tail_y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceLayout {
    pub desc: SurfaceDesc,
    pub block: [u32; 3],
    pub thick: bool,
    pub slices: u32,
    pub slice_size: u64,
    pub total_size: u64,
    pub alignment: u64,
    pub first_tail_mip: u32,
    pub mips: Vec<MipLayout>,
    pattern: &'static SwizzlePattern,
    render_xor: Option<RenderPipeConfig>,
}

/// GFX10.3 pipe and packer configuration for console `SW_64KB_R_X` render-target
/// readback (e.g. 256×256 R32 ocean height-map): Series S has 8 pipes / 4 packers,
/// Series X has 32 pipes / 8 packers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPipeConfig {
    Pipes8Packers4,
    Pipes32Packers8,
}

// AMD addrlib, gfx10SwizzlePattern.h, GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO,
// 4 bytes/element. Contributions of X0..X7 and Y0..Y7 to the low 16 address bits.
const fn render_axis(bits: [u16; 8]) -> [u16; 256] {
    let mut offsets = [0u16; 256];
    let mut coord = 1usize;
    while coord < 256 {
        offsets[coord] = offsets[coord & (coord - 1)] ^ bits[coord.trailing_zeros() as usize];
        coord += 1;
    }
    offsets
}

impl RenderPipeConfig {
    /// Byte offset of texel `(x, y)` inside a 256×256 R32 `SW_64KB_R_X` plane.
    #[inline]
    pub fn offset(self, x: usize, y: usize) -> usize {
        static S: [[u16; 256]; 2] = [
            render_axis([4, 8, 0x40, 0x800, 0x200, 0x2400, 0x4100, 0x8000]),
            render_axis([0x10, 0x20, 0x80, 0x1000, 0x300, 0x400, 0x8100, 0x4000]),
        ];
        static X: [[u16; 256]; 2] = [
            render_axis([4, 8, 0x40, 0x2000, 0x200, 0x800, 0x1400, 0x8100]),
            render_axis([0x10, 0x20, 0x80, 0x4000, 0x300, 0x400, 0x8800, 0x100]),
        ];
        let axes = match self {
            Self::Pipes8Packers4 => &S,
            Self::Pipes32Packers8 => &X,
        };
        let block = (y / 128) * 2 + x / 128;
        block * 65536 + usize::from(axes[0][x] ^ axes[1][y])
    }
}

/// `SW_64KB_R_X` address terms of X and Y coordinate bits 0..9 and the
/// packed-tail level origins (Series X, non-v4), per element size: TuxBox
/// `runtime/xg-layout/src/element.rs` (Apache-2.0).
type RxTerms = (&'static [u64; 10], &'static [u64; 10], &'static [u64]);

fn r_x_terms(element_bytes: u32) -> Option<RxTerms> {
    Some(match element_bytes {
        1 => (
            &[1, 2, 4, 8, 0x200, 0x800, 0x1400, 0x4100, 0x9000, 0],
            &[
                0x10, 0x20, 0x40, 0x80, 0x300, 0x400, 0x2800, 0x8100, 0x1000, 0,
            ],
            &[
                0x4100, 0x8100, 0x1400, 0x2800, 0x800, 0x600, 0x700, 0x400, 0x100,
            ],
        ),
        2 => (
            &[2, 4, 8, 0x80, 0x200, 0x800, 0x1400, 0x8100, 0x1000, 0],
            &[
                0x10, 0x20, 0x40, 0x2000, 0x300, 0x400, 0x4800, 0x8100, 0x1000, 0,
            ],
            &[0x8100, 0x4800, 0x1400, 0x400, 0x800, 0x100, 0x2300, 0x300],
        ),
        4 => (
            &[4, 8, 0x40, 0x2000, 0x200, 0x800, 0x1400, 0x8100, 0x1000, 0],
            &[
                0x10, 0x20, 0x80, 0x4000, 0x300, 0x400, 0x8800, 0x100, 0x1000, 0,
            ],
            &[0x1400, 0x8800, 0x800, 0x400, 0x200, 0x2300, 0x4300, 0x300],
        ),
        8 => (
            &[
                8, 0x20, 0x40, 0x4000, 0x200, 0x800, 0x1400, 0x8100, 0x1000, 0,
            ],
            &[
                0x10, 0x80, 0x2000, 0x8000, 0x300, 0x400, 0x800, 0x100, 0x1000, 0,
            ],
            &[0x1400, 0x400, 0x800, 0x300, 0x200, 0xc000, 0xa000],
        ),
        16 => (
            &[
                0x10, 0x40, 0x2000, 0x1000, 0x200, 0x800, 0x8400, 0x100, 0x1000, 0,
            ],
            &[
                0x20, 0x80, 0x4000, 0x8000, 0x300, 0x400, 0x800, 0x100, 0x1000, 0,
            ],
            &[0x800, 0x400, 0x200, 0x300, 0x1000, 0xa000, 0xc000],
        ),
        _ => return None,
    })
}

type SwizzlePattern = [Vec<u32>; 3];
static EMPTY_PATTERN: SwizzlePattern = [const { Vec::new() }; 3];

/// 256-byte micro-tile bit patterns (thin S, thin D, thick S/D) for element_log2 in 0..=4.
const MICRO_PATTERNS: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

fn mip_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.checked_shr(mip).unwrap_or(0).max(1).div_ceil(block)
}

fn padded_mip_dim(texels: u32, mip: u32, block: u32) -> u32 {
    let div = 1u32.checked_shl(mip).unwrap_or(u32::MAX);
    texels.max(1).div_ceil(block).div_ceil(div)
}

fn build_pattern(kind: usize, element_log2: u32, block_log2: u32) -> SwizzlePattern {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO_PATTERNS[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let axis = match micro[2 * bit as usize] {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let idx = usize::from(micro[2 * bit as usize + 1] - b'0');
        if axes[axis].len() <= idx {
            axes[axis].resize(idx + 1, 0);
        }
        axes[axis][idx] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, &axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[axis].push(bit);
    }
    axes.map(|bits| {
        (0..1u32 << bits.len())
            .map(|c| {
                bits.iter()
                    .enumerate()
                    .map(|(i, &to)| ((c >> i) & 1) << to)
                    .sum()
            })
            .collect()
    })
}

fn shared_pattern(kind: usize, element_log2: u32, block_log2: u32) -> &'static SwizzlePattern {
    static PATTERNS: [[[OnceLock<SwizzlePattern>; 5]; 3]; 3] =
        [const { [const { [const { OnceLock::new() }; 5] }; 3] }; 3];
    let block_idx = ((block_log2 - 8) / 4) as usize;
    PATTERNS[kind][block_idx][element_log2 as usize]
        .get_or_init(|| build_pattern(kind, element_log2, block_log2))
}

impl SurfaceLayout {
    pub fn compute(desc: &SurfaceDesc) -> Result<Self, LayoutError> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(LayoutError::Invalid)?;
        let elem_log2 = d.element_bytes.trailing_zeros();
        let samples_log2 = d.samples.trailing_zeros();
        if d.width == 0
            || d.height == 0
            || d.depth == 0
            || d.mips == 0
            || d.mips > 16
            || d.width > 16384
            || d.height > 16384
            || d.depth > 16384
            || !d.element_bytes.is_power_of_two()
            || d.element_bytes > 16
            || !matches!(d.block_dim, 1 | 4)
            || !d.samples.is_power_of_two()
            || d.samples > 8
            || !(d.samples == 1 || (d.dimension == Dimension::Tex2d && d.mips == 1))
            || (d.dimension == Dimension::Tex1d && d.height != 1)
            || (d.dimension == Dimension::Tex3d
                && !matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27))
            || (block_log2 != 0 && block_log2 < elem_log2 + samples_log2)
        {
            return Err(LayoutError::Invalid);
        }

        let bpe = u64::from(d.element_bytes);
        let three_d = d.dimension == Dimension::Tex3d;

        if d.swizzle == Swizzle::LINEAR {
            let pitch_align = (256u32 / d.element_bytes).max(1);
            let mut mips = Vec::with_capacity(d.mips as usize);
            let mut offset = 0u64;
            for mip in (0..d.mips).rev() {
                let w = mip_dim(d.width, mip, d.block_dim);
                let h = padded_mip_dim(d.height, mip, d.block_dim);
                let pitch = padded_mip_dim(d.width, mip, d.block_dim).next_multiple_of(pitch_align);
                let z = if three_d { mip_dim(d.depth, mip, 1) } else { 1 };
                let size_bytes = u64::from(pitch) * u64::from(h) * bpe;
                mips.push(MipLayout {
                    width: w,
                    height: mip_dim(d.height, mip, d.block_dim),
                    depth: z,
                    pitch,
                    rows: h,
                    depth_pitch: if three_d { d.depth } else { 1 },
                    offset,
                    size_bytes,
                    in_tail: false,
                    tail_offset: 0,
                    tail_x: 0,
                    tail_y: 0,
                });
                offset += size_bytes;
            }
            mips.reverse();
            let slice_size = offset.max(256);
            return Ok(Self {
                desc: d,
                block: [pitch_align, 1, 1],
                thick: false,
                slices: d.depth,
                slice_size,
                total_size: slice_size * u64::from(d.depth),
                alignment: 256,
                first_tail_mip: d.mips,
                mips,
                pattern: &EMPTY_PATTERN,
                render_xor: None,
            });
        }

        let block_bytes = 1u64 << block_log2;
        let thick = three_d && (d.swizzle.is_standard() || d.swizzle.is_display());
        let kind = if thick {
            2
        } else if d.swizzle.is_display() {
            1
        } else {
            0
        };
        let pattern = shared_pattern(kind, elem_log2, block_log2);

        let block = if thick {
            if block_log2 < 10 {
                BLOCK_256_3D[elem_log2 as usize]
            } else {
                let amp = (block_log2 - 10) / 3;
                let rest = (block_log2 - 10) % 3;
                let b = BLOCK_1K_3D[elem_log2 as usize];
                [
                    b[0] << amp,
                    b[1] << (amp + rest / 2),
                    b[2] << (amp + u32::from(rest != 0)),
                ]
            }
        } else {
            let elements_log2 = block_log2 - elem_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };

        let slices_padded = d.depth.next_multiple_of(block[2]);
        let slab_depth = u64::from(block[2]);
        let mip_depth = |i: u32| {
            if thick {
                padded_mip_dim(d.depth, i, 1)
            } else {
                1
            }
        };
        let depth_of = |i: u32| if three_d { mip_dim(d.depth, i, 1) } else { 1 };

        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;

        if d.mips == 1 {
            let w = mip_dim(d.width, 0, d.block_dim);
            let h = mip_dim(d.height, 0, d.block_dim);
            let pitch = w.next_multiple_of(block[0]);
            let rows = h.next_multiple_of(block[1]);
            slice_size =
                u64::from(pitch) * u64::from(rows) * slab_depth * bpe * u64::from(d.samples);
            mips.push(MipLayout {
                width: w,
                height: h,
                depth: depth_of(0),
                pitch,
                rows,
                depth_pitch: if three_d { slices_padded } else { 1 },
                offset: 0,
                size_bytes: slice_size,
                in_tail: false,
                tail_offset: 0,
                tail_x: 0,
                tail_y: 0,
            });
        } else {
            // GetMipTailDim
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail.
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix
            let mut fixed = tail_max;
            if d.swizzle.is_z_order() && elem_log2 <= 1 {
                let b = BLOCK_256_2D[elem_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = [0u64; 16];
            for i in 0..d.mips {
                let pw = padded_mip_dim(d.width, i, d.block_dim);
                let ph = padded_mip_dim(d.height, i, d.block_dim);
                // addrlib `IsInMipTail` permits deep thick-3D mips to span several slabs.
                if pw <= fixed[0] && ph <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes;
                    break;
                }
                let pitch = pw.next_multiple_of(block[0]);
                let rows = ph.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                // Each thick slab repeats the whole mip chain.
                let size = one * slab_depth;
                slice_size += size;
                sizes[i as usize] = size;
                mips.push(MipLayout {
                    width: mip_dim(d.width, i, d.block_dim),
                    height: mip_dim(d.height, i, d.block_dim),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    size_bytes: size,
                    in_tail: false,
                    tail_offset: 0,
                    tail_x: 0,
                    tail_y: 0,
                });
            }
            // Place standard mips smallest-up after the tail block at offset 0.
            let mut off = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = off;
                off += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[elem_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[elem_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let tail_byte_off = if m > 6 { 16u32 << m } else { m << 8 };
                let bits = |from: u32| -> u32 {
                    (0..6)
                        .map(|b| ((tail_byte_off >> (from + 2 * b)) & 1) << b)
                        .sum()
                };
                let (mut x, mut y) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if elem_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                let tx = x * micro[0];
                let ty = y * micro[1];
                let tail_offset = if thick {
                    pattern[0].get(tx as usize).copied().unwrap_or(0)
                        | pattern[1].get(ty as usize).copied().unwrap_or(0)
                        | pattern[2].first().copied().unwrap_or(0)
                } else {
                    tail_byte_off
                };
                let depth_pitch = if thick {
                    mip_depth(i).next_multiple_of(BLOCK_256_3D[elem_log2 as usize][2])
                } else {
                    1
                };
                mips.push(MipLayout {
                    width: mip_dim(d.width, i, d.block_dim),
                    height: mip_dim(d.height, i, d.block_dim),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch,
                    offset: 0,
                    size_bytes: u64::from(pitch) * u64::from(rows) * bpe,
                    in_tail: true,
                    tail_offset,
                    tail_x: tx,
                    tail_y: ty,
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }

        let slices = slices_padded / block[2];
        Ok(Self {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            total_size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
            render_xor: None,
        })
    }

    /// Enables exact console `SW_64KB_R_X` addressing for a single 256×256 R32
    /// plane (e.g. ocean height-map readback) using the console's pipe config.
    pub fn configure_render_xor(&mut self, config: RenderPipeConfig) {
        let d = &self.desc;
        if d.dimension == Dimension::Tex2d
            && d.swizzle == Swizzle::SW_64KB_R_X
            && (d.width, d.height, d.depth, d.mips) == (256, 256, 1, 1)
            && (d.element_bytes, d.block_dim, d.samples) == (4, 1, 1)
            && self.block == [128, 128, 1]
            && self.total_size == 256 * 256 * 4
        {
            self.render_xor = Some(config);
        }
    }

    /// Whether [`SurfaceLayout::element_offset`] has exact hardware addressing
    /// for this surface (linear, non-XOR tiled, or configured `SW_64KB_R_X`).
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR
            || (!self.desc.swizzle.is_xor() && !self.pattern[0].is_empty())
            || self.render_xor.is_some()
            || self.exact_64k_xor()
    }

    /// `SW_64KB_S_T`, `SW_64KB_D_T` and `SW_64KB_R_X` thin single-sample
    /// surfaces, which [`Self::element_offset`] addresses with the console's
    /// own equations ([`Self::offset_64k_xor`]).
    fn exact_64k_xor(&self) -> bool {
        matches!(self.desc.swizzle.0, 17 | 18 | 27)
            && !self.thick
            && self.desc.dimension != Dimension::Tex3d
            && self.desc.samples == 1
            && !self.pattern[0].is_empty()
    }

    /// Byte offset of `(x, y)` in a [`Self::exact_64k_xor`] surface, from
    /// TuxBox `runtime/xg-layout/src/element.rs` with the Series X (non-v4)
    /// bank tables:
    /// - S_T/D_T body levels: the 64 KiB S/D pattern with the three upper
    ///   address bits folded into the bank bits;
    /// - R_X body levels: each X/Y coordinate bit XORs a fixed address term
    ///   (pipe/bank bits included), plus the array slice's bank terms;
    /// - every packed-tail level (S_T/D_T/R_X): the R_X terms of the
    ///   level-local coordinates, XORed onto the level's tail origin.
    fn offset_64k_xor(&self, m: &MipLayout, mip: u32, slice: u32, x: u32, y: u32) -> Option<u64> {
        let slice_base = u64::from(slice) * self.slice_size;
        if self.desc.swizzle.0 != 27 && !m.in_tail {
            let lx = (x % self.block[0]) as usize;
            let ly = (y % self.block[1]) as usize;
            let mut inner = self.pattern[0].get(lx).copied()? | self.pattern[1].get(ly).copied()?;
            inner ^= ((inner & 0x2000) >> 1) | ((inner & 0x4000) >> 3) | ((inner & 0x8000) >> 5);
            let tile = u64::from(y / self.block[1]) * u64::from((m.pitch / self.block[0]).max(1))
                + u64::from(x / self.block[0]);
            return Some(slice_base + m.offset + tile * 65536 + u64::from(inner));
        }
        let (x_terms, y_terms, tail_origins) = r_x_terms(self.desc.element_bytes)?;
        let mut inner = 0u64;
        for i in 0..10 {
            if x & (1 << i) != 0 {
                inner ^= x_terms[i];
            }
            if y & (1 << i) != 0 {
                inner ^= y_terms[i];
            }
        }
        if slice & 1 != 0 {
            inner ^= 0x800;
        }
        if slice & 2 != 0 {
            inner ^= 0x400;
        }
        if slice & 4 != 0 {
            inner ^= 0x200;
        }
        if m.in_tail {
            let origin = tail_origins.get(mip.checked_sub(self.first_tail_mip)? as usize)?;
            return Some(slice_base + (origin ^ inner));
        }
        let tile = u64::from(y / self.block[1]) * u64::from((m.pitch / self.block[0]).max(1))
            + u64::from(x / self.block[0]);
        Some(slice_base + m.offset + tile * 65536 + inner)
    }

    /// Exports the same block addressing used by the CPU walker for the
    /// host GPU's streamed-mip utility (`SW_4KB_S` 2D single-sample surfaces).
    pub fn sw4kb_address(&self, mip: u32, slice: u32) -> Option<Sw4KbAddress> {
        if self.desc.swizzle != Swizzle::SW_4KB_S
            || self.desc.dimension != Dimension::Tex2d
            || self.desc.samples != 1
            || self.thick
            || slice >= self.slices
        {
            return None;
        }
        let m = self.mips.get(mip as usize)?;
        let x_shift = self.block[0].trailing_zeros();
        let y_shift = self.block[1].trailing_zeros();
        let (tail_x, tail_y, size) = if m.in_tail {
            (m.tail_x, m.tail_y, self.alignment)
        } else {
            (
                0,
                0,
                u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            )
        };
        Some(Sw4KbAddress {
            offset: u64::from(slice) * self.slice_size + m.offset,
            size,
            pitch_blocks: m.pitch >> x_shift,
            x_shift,
            y_shift,
            x_mask: *self.pattern[0].last()?,
            y_mask: *self.pattern[1].last()?,
            tail_x,
            tail_y,
        })
    }

    /// Compute the byte offset of element `(x, y, z)` in `(mip, slice)`.
    pub fn element_offset(&self, mip: u32, slice: u32, x: u32, y: u32, z: u32) -> Option<u64> {
        let m = self.mips.get(mip as usize)?;
        if x >= m.width || y >= m.height || z >= m.depth {
            return None;
        }
        let logical_z = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return None;
            }
            z
        } else {
            if z != 0 {
                return None;
            }
            slice
        };
        let (phys_slice, inner_z) = if self.thick {
            (logical_z / self.block[2], logical_z % self.block[2])
        } else {
            if logical_z >= self.slices {
                return None;
            }
            (logical_z, 0)
        };
        if let Some(config) = self.render_xor {
            return Some(config.offset(x as usize, y as usize) as u64);
        }
        if self.exact_64k_xor() {
            return self.offset_64k_xor(m, mip, phys_slice, x, y);
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            let base = u64::from(phys_slice) * self.slice_size + m.offset;
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Some(base + row * u64::from(self.desc.element_bytes));
        }
        let base = u64::from(phys_slice) * self.slice_size + m.offset;
        let tx = x + m.tail_x;
        let ty = y + m.tail_y;
        let bx = tx / self.block[0];
        let by = ty / self.block[1];
        let lx = (tx % self.block[0]) as usize;
        let ly = (ty % self.block[1]) as usize;
        let lz = inner_z as usize;
        let blocks_x = m.pitch / self.block[0];
        let blocks_y = m.rows / self.block[1];
        let block_index = if m.in_tail {
            0
        } else {
            u64::from(by) * u64::from(blocks_x.max(1)) + u64::from(bx)
        };
        let _ = blocks_y;
        let mut in_block = self.pattern[0].get(lx).copied().unwrap_or(0)
            | self.pattern[1].get(ly).copied().unwrap_or(0)
            | self.pattern[2].get(lz).copied().unwrap_or(0);
        if self.desc.swizzle.is_xor() && self.alignment >= 4096 {
            // Not the console's equation (17/18/27 have theirs above): an
            // approximation kept for the X modes no title use has pinned.
            let bz = if self.thick { phys_slice } else { 0 };
            let pipe_bank_xor = ((bx ^ by ^ bz) & 3) << 8;
            if u64::from(in_block ^ pipe_bank_xor) < self.alignment {
                in_block ^= pipe_bank_xor;
            }
        }
        Some(base + block_index * self.alignment + u64::from(in_block))
    }

    /// Coalesced byte-copy run mapping tiled source offsets to tightly packed linear offsets,
    /// used by GPU detiling (`detile.slang`) and staging upload planners.
    pub fn copy_table(&self, mip: u32, slice: u32) -> Result<Vec<(u64, u64, u32)>, LayoutError> {
        let m = self.mips.get(mip as usize).ok_or(LayoutError::Invalid)?;
        let bpp = u64::from(self.desc.element_bytes);
        let mut runs: Vec<(u64, u64, u32)> = Vec::new();
        for z in 0..m.depth {
            for y in 0..m.height {
                for x in 0..m.width {
                    let src = self
                        .element_offset(mip, slice, x, y, z)
                        .ok_or(LayoutError::Invalid)?;
                    let dst = u64::from((z * m.height + y) * m.width + x) * bpp;
                    if let Some(last) = runs.last_mut() {
                        if last.0 + u64::from(last.2) == src
                            && last.1 + u64::from(last.2) == dst
                            && last.2.checked_add(bpp as u32).is_some()
                        {
                            last.2 += bpp as u32;
                            continue;
                        }
                    }
                    runs.push((src, dst, bpp as u32));
                }
            }
        }
        Ok(runs)
    }

    /// The column half of [`Self::element_offset`]. Every mode's address is
    /// `x.add + y.add + (x.xor ^ y.xor)`, so a mip needs one table per axis
    /// rather than the whole equation per element.
    fn x_term(&self, m: &MipLayout, x: u32) -> AxisTerm {
        let bpe = self.desc.element_bytes;
        if let Some(config) = self.render_xor {
            let at = config.offset(x as usize, 0) as u64;
            return AxisTerm {
                add: at & !0xffff,
                xor: (at & 0xffff) as u32,
            };
        }
        if self.exact_64k_xor() {
            let add = u64::from(x / self.block[0]) * 65536;
            if self.desc.swizzle.0 != 27 && !m.in_tail {
                let inner = self.pattern[0][(x % self.block[0]) as usize];
                return AxisTerm {
                    add,
                    xor: fold_bank_bits(inner),
                };
            }
            let terms = r_x_terms(bpe).map_or(0, |t| r_x_xor(t.0, x));
            // A packed tail is one block: no tile index.
            return AxisTerm {
                add: if m.in_tail { 0 } else { add },
                xor: terms,
            };
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            return AxisTerm {
                add: 0,
                xor: x * bpe,
            };
        }
        let tx = x + m.tail_x;
        let bx = tx / self.block[0];
        let mut xor = self.pattern[0]
            .get((tx % self.block[0]) as usize)
            .copied()
            .unwrap_or(0);
        if self.approximate_xor() {
            xor ^= (bx & 3) << 8;
        }
        AxisTerm {
            add: if m.in_tail {
                0
            } else {
                u64::from(bx) * self.alignment
            },
            xor,
        }
    }

    /// The row half of [`Self::x_term`], with the mip, slice and depth
    /// terms. `None` where [`Self::element_offset`] has no address.
    fn y_term(&self, mip: u32, slice: u32, y: u32, z: u32) -> Option<AxisTerm> {
        let m = self.mips.get(mip as usize)?;
        let logical_z = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return None;
            }
            z
        } else {
            if z != 0 {
                return None;
            }
            slice
        };
        let (phys_slice, inner_z) = if self.thick {
            (logical_z / self.block[2], logical_z % self.block[2])
        } else {
            if logical_z >= self.slices {
                return None;
            }
            (logical_z, 0)
        };
        if let Some(config) = self.render_xor {
            let at = config.offset(0, y as usize) as u64;
            return Some(AxisTerm {
                add: at & !0xffff,
                xor: (at & 0xffff) as u32,
            });
        }
        let slice_base = u64::from(phys_slice) * self.slice_size;
        if self.exact_64k_xor() {
            let row =
                u64::from(y / self.block[1]) * u64::from((m.pitch / self.block[0]).max(1)) * 65536;
            if self.desc.swizzle.0 != 27 && !m.in_tail {
                let inner = self.pattern[1].get((y % self.block[1]) as usize).copied()?;
                return Some(AxisTerm {
                    add: slice_base + m.offset + row,
                    xor: fold_bank_bits(inner),
                });
            }
            let (_, y_terms, tail_origins) = r_x_terms(self.desc.element_bytes)?;
            let mut xor = r_x_xor(y_terms, y) ^ slice_bank_xor(phys_slice);
            if m.in_tail {
                let origin = tail_origins.get(mip.checked_sub(self.first_tail_mip)? as usize)?;
                xor ^= *origin as u32;
                return Some(AxisTerm {
                    add: slice_base,
                    xor,
                });
            }
            return Some(AxisTerm {
                add: slice_base + m.offset + row,
                xor,
            });
        }
        let base = slice_base + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            return Some(AxisTerm {
                add: base + u64::from(y) * u64::from(m.pitch) * u64::from(self.desc.element_bytes),
                xor: 0,
            });
        }
        let ty = y + m.tail_y;
        let by = ty / self.block[1];
        let mut xor = self.pattern[1]
            .get((ty % self.block[1]) as usize)
            .copied()
            .unwrap_or(0)
            | self.pattern[2].get(inner_z as usize).copied().unwrap_or(0);
        if self.approximate_xor() {
            let bz = if self.thick { phys_slice } else { 0 };
            xor ^= ((by ^ bz) & 3) << 8;
        }
        let row = if m.in_tail {
            0
        } else {
            u64::from(by) * u64::from((m.pitch / self.block[0]).max(1)) * self.alignment
        };
        Some(AxisTerm {
            add: base + row,
            xor,
        })
    }

    /// The X modes [`Self::element_offset`] only approximates. Its bank bits
    /// (8, 9) stay inside a 4 or 64 KiB block, so the XOR always applies.
    fn approximate_xor(&self) -> bool {
        self.desc.swizzle.is_xor() && self.alignment >= 4096
    }

    /// Detile a single `(mip, slice)` from tiled surface bytes into tightly packed rows.
    pub fn detile_mip(
        &self,
        mip: u32,
        slice: u32,
        tiled: &[u8],
        linear: &mut [u8],
    ) -> Result<(), LayoutError> {
        self.detile_mip_simd(mip, slice, tiled, linear).map(drop)
    }

    /// Detile by runs of contiguous elements, on several threads for large mips.
    pub fn detile_mip_simd(
        &self,
        mip: u32,
        slice: u32,
        tiled: &[u8],
        linear: &mut [u8],
    ) -> Result<usize, LayoutError> {
        let m = self.mips.get(mip as usize).ok_or(LayoutError::Invalid)?;
        let bpp = self.desc.element_bytes as usize;
        let row = (m.width as usize)
            .checked_mul(bpp)
            .ok_or(LayoutError::Invalid)?;
        let rows = (m.height as usize)
            .checked_mul(m.depth as usize)
            .ok_or(LayoutError::Invalid)?;
        let bytes = row.checked_mul(rows).ok_or(LayoutError::Invalid)?;
        if bytes == 0 {
            return Err(LayoutError::Invalid);
        }
        let dst = linear.get_mut(..bytes).ok_or(LayoutError::TooSmall)?;
        let columns = Columns::new(self, m);
        // Split complete rows among workers. Each band writes only its own disjoint slice.
        let copy = |first: usize, band: &mut [u8]| -> Result<(), LayoutError> {
            for (i, out) in band.chunks_exact_mut(row).enumerate() {
                let y = ((first + i) % m.height as usize) as u32;
                let z = ((first + i) / m.height as usize) as u32;
                let y = self.y_term(mip, slice, y, z).ok_or(LayoutError::Invalid)?;
                columns.walk(y, |at, linear_at, len| {
                    copy_run(tiled, at, out, linear_at, len)
                })?;
            }
            Ok(())
        };
        let workers = if bytes >= 16 << 20 {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(bytes >> 21)
                .min(rows)
        } else {
            1
        };
        if workers == 1 {
            copy(0, dst)?;
        } else {
            let band_rows = rows.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut bands = dst.chunks_mut(band_rows * row);
                let first = bands.next().ok_or(LayoutError::Invalid)?;
                let mut pending = Vec::new();
                for (i, band) in bands.enumerate() {
                    let offset = (i + 1) * band_rows;
                    pending.push(scope.spawn(move || copy(offset, band)));
                }
                copy(0, first)?;
                for worker in pending {
                    worker.join().map_err(|_| LayoutError::Invalid)??;
                }
                Ok::<_, LayoutError>(())
            })?;
        }
        Ok(bytes)
    }

    /// Retile a single `(mip, slice)` from tightly packed rows into tiled surface bytes.
    pub fn retile_mip(
        &self,
        mip: u32,
        slice: u32,
        linear: &[u8],
        tiled: &mut [u8],
    ) -> Result<(), LayoutError> {
        let m = self.mips.get(mip as usize).ok_or(LayoutError::Invalid)?;
        let bpp = self.desc.element_bytes as usize;
        let need = (m.width as usize)
            .checked_mul(m.height as usize)
            .and_then(|v| v.checked_mul(m.depth as usize))
            .and_then(|v| v.checked_mul(bpp))
            .ok_or(LayoutError::Invalid)?;
        if linear.len() < need {
            return Err(LayoutError::TooSmall);
        }
        if need == 0 {
            return Ok(());
        }
        let columns = Columns::new(self, m);
        let row = m.width as usize * bpp;
        for (i, src) in linear[..need].chunks_exact(row).enumerate() {
            let y = (i % m.height as usize) as u32;
            let z = (i / m.height as usize) as u32;
            let y = self.y_term(mip, slice, y, z).ok_or(LayoutError::Invalid)?;
            columns.walk(y, |at, linear_at, len| {
                copy_run(src, linear_at, tiled, at, len)
            })?;
        }
        Ok(())
    }
}

/// One coordinate's part of an element address (`SurfaceLayout::x_term`).
#[derive(Debug, Clone, Copy)]
struct AxisTerm {
    add: u64,
    xor: u32,
}

impl AxisTerm {
    #[inline]
    fn at(self, y: AxisTerm) -> usize {
        (self.add + y.add + u64::from(self.xor ^ y.xor)) as usize
    }
}

/// The S_T/D_T bank fold; XOR-linear, so it can be applied per axis.
fn fold_bank_bits(inner: u32) -> u32 {
    inner ^ ((inner & 0x2000) >> 1) ^ ((inner & 0x4000) >> 3) ^ ((inner & 0x8000) >> 5)
}

fn r_x_xor(terms: &[u64; 10], coord: u32) -> u32 {
    terms
        .iter()
        .enumerate()
        .filter(|(i, _)| coord & (1 << i) != 0)
        .fold(0, |v, (_, &t)| v ^ t as u32)
}

fn slice_bank_xor(slice: u32) -> u32 {
    ((slice & 1) << 11) | ((slice & 2) << 9) | ((slice & 4) << 7)
}

/// A mip's column table, with the longest power-of-two run of elements that
/// is contiguous in every row whose terms leave the run's bits alone.
struct Columns {
    each: Vec<AxisTerm>,
    /// The first column of each whole run.
    heads: Vec<AxisTerm>,
    run: usize,
    bpp: usize,
}

impl Columns {
    fn new(layout: &SurfaceLayout, m: &MipLayout) -> Self {
        let bpp = layout.desc.element_bytes as usize;
        let each: Vec<_> = (0..m.width).map(|x| layout.x_term(m, x)).collect();
        let mut run = 256 / bpp;
        // Checked against the table itself, so no mode can be assumed wrong.
        while run > 1
            && !each.chunks_exact(run).all(|c| {
                c[0].xor as usize % (run * bpp) == 0
                    && c.iter()
                        .enumerate()
                        .all(|(i, t)| t.add == c[0].add && t.xor == c[0].xor + (i * bpp) as u32)
            })
        {
            run /= 2;
        }
        let heads = each.chunks_exact(run).map(|c| c[0]).collect();
        Self {
            each,
            heads,
            run,
            bpp,
        }
    }

    /// Calls `copy(tiled offset, row offset, bytes)` over one row.
    #[inline]
    fn walk(
        &self,
        y: AxisTerm,
        mut copy: impl FnMut(usize, usize, usize) -> Result<(), LayoutError>,
    ) -> Result<(), LayoutError> {
        let len = self.run * self.bpp;
        // A row term inside the run would reorder it: go element by element.
        let whole = if y.xor as usize % len == 0 {
            self.heads.len()
        } else {
            0
        };
        // Constant lengths, so each copy is a few moves and not a `memcpy`.
        macro_rules! runs {
            ($n:expr) => {
                for (i, x) in self.heads[..whole].iter().enumerate() {
                    copy(x.at(y), i * $n, $n)?;
                }
            };
        }
        match len {
            1 => runs!(1),
            2 => runs!(2),
            4 => runs!(4),
            8 => runs!(8),
            16 => runs!(16),
            32 => runs!(32),
            64 => runs!(64),
            128 => runs!(128),
            _ => runs!(256),
        }
        for (i, x) in self.each.iter().enumerate().skip(whole * self.run) {
            copy(x.at(y), i * self.bpp, self.bpp)?;
        }
        Ok(())
    }
}

#[inline(always)]
fn copy_run(
    src: &[u8],
    from: usize,
    dst: &mut [u8],
    to: usize,
    len: usize,
) -> Result<(), LayoutError> {
    let src = from
        .checked_add(len)
        .and_then(|end| src.get(from..end))
        .ok_or(LayoutError::TooSmall)?;
    let dst = to
        .checked_add(len)
        .and_then(|end| dst.get_mut(to..end))
        .ok_or(LayoutError::TooSmall)?;
    dst.copy_from_slice(src);
    Ok(())
}

/// Validates pitched 2D/3D volume copy geometry against overflow and
/// overlapping depth slices (`row_pitch >= row_bytes`, `depth > 1 => depth_pitch >= slice_bytes`).
/// Returns the total required byte span for the pitched volume buffer.
pub fn validate_volume_copy_pitches(
    width: u32,
    height: u32,
    depth: u32,
    bpp: usize,
    row_pitch: usize,
    depth_pitch: usize,
) -> Result<usize, LayoutError> {
    if width == 0 || height == 0 || depth == 0 || bpp == 0 {
        return Err(LayoutError::Invalid);
    }
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or(LayoutError::Invalid)?;
    if row_pitch < row_bytes {
        return Err(LayoutError::Invalid);
    }
    let slice_bytes = row_pitch
        .checked_mul(height as usize)
        .ok_or(LayoutError::Invalid)?;
    if depth > 1 {
        if depth_pitch < slice_bytes {
            return Err(LayoutError::Invalid);
        }
        depth_pitch
            .checked_mul((depth - 1) as usize)
            .and_then(|v| v.checked_add(slice_bytes))
            .ok_or(LayoutError::Invalid)
    } else {
        Ok(slice_bytes)
    }
}

/// Runtime-dispatched SIMD block copy (AVX-512 -> AVX2 -> scalar) for detile/streaming runs.
pub fn safe_copy_blocks(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 64 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected at runtime and bounds are clamped to `len`.
            unsafe {
                copy_blocks_avx512(src.as_ptr(), dst.as_mut_ptr(), len);
            }
            return;
        }
        if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime and bounds are clamped to `len`.
            unsafe {
                copy_blocks_avx2(src.as_ptr(), dst.as_mut_ptr(), len);
            }
            return;
        }
    }
    dst[..len].copy_from_slice(&src[..len]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn copy_blocks_avx512(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::*;
    let mut off = 0usize;
    while off + 64 <= len {
        let v = _mm512_loadu_si512(src.add(off) as *const __m512i);
        _mm512_storeu_si512(dst.add(off) as *mut __m512i, v);
        off += 64;
    }
    if off < len {
        std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_blocks_avx2(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::*;
    let mut off = 0usize;
    while off + 32 <= len {
        let v = _mm256_loadu_si256(src.add(off) as *const __m256i);
        _mm256_storeu_si256(dst.add(off) as *mut __m256i, v);
        off += 32;
    }
    if off < len {
        std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo test --release -p strata-formats bench_detile -- --ignored --nocapture`
    #[test]
    #[ignore = "timing"]
    fn bench_detile_and_retile() {
        for (name, sw, eb, w, h) in [
            ("64K_S  bpp4 ", Swizzle::SW_64KB_S, 4, 1024, 1024),
            ("64K_R_X bpp4", Swizzle::SW_64KB_R_X, 4, 1024, 1024),
            ("64K_S  bpp16", Swizzle::SW_64KB_S, 16, 512, 512),
            ("4K_S   bpp1 ", Swizzle::SW_4KB_S, 1, 1280, 720),
            ("LINEAR bpp4 ", Swizzle::LINEAR, 4, 1024, 1024),
        ] {
            let l = SurfaceLayout::compute(&SurfaceDesc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips: 1,
                element_bytes: eb,
                block_dim: 1,
                samples: 1,
                swizzle: sw,
            })
            .unwrap();
            let mut tiled = vec![1u8; l.total_size as usize];
            let mut linear = vec![2u8; (w * h * eb) as usize];
            let n = 20;
            let t = std::time::Instant::now();
            for _ in 0..n {
                l.detile_mip_simd(0, 0, &tiled, &mut linear).unwrap();
                std::hint::black_box(&linear);
            }
            let d = t.elapsed() / n;
            let t = std::time::Instant::now();
            for _ in 0..n {
                l.retile_mip(0, 0, &linear, &mut tiled).unwrap();
                std::hint::black_box(&tiled);
            }
            println!("{name} detile {d:?} retile {:?}", t.elapsed() / n);
        }
    }

    /// The per-axis copies against `element_offset`, over every mode, element
    /// size, mip (tails included), slice and odd dimension.
    #[test]
    fn run_copies_match_element_offset_everywhere() {
        let mut checked = 0;
        let noise: Vec<u8> = (0..16u32 << 20)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 21) as u8)
            .collect();
        for sw in [0, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 23, 24, 25, 26, 27] {
            for eb in [1u32, 2, 4, 8, 16] {
                for (dimension, width, height, depth, mips, samples) in [
                    (Dimension::Tex2d, 1, 1, 1, 1, 1),
                    (Dimension::Tex2d, 67, 35, 1, 1, 1),
                    (Dimension::Tex2d, 269, 261, 2, 1, 1),
                    (Dimension::Tex2d, 265, 135, 1, 9, 1),
                    (Dimension::Tex2d, 128, 128, 5, 8, 1),
                    (Dimension::Tex2d, 130, 70, 1, 1, 4),
                    (Dimension::Tex1d, 700, 1, 2, 10, 1),
                    (Dimension::Tex3d, 37, 41, 19, 1, 1),
                    (Dimension::Tex3d, 69, 38, 11, 7, 1),
                ] {
                    let Ok(mut l) = SurfaceLayout::compute(&SurfaceDesc {
                        dimension,
                        width,
                        height,
                        depth,
                        mips,
                        element_bytes: eb,
                        block_dim: 1,
                        samples,
                        swizzle: Swizzle(sw),
                    }) else {
                        continue;
                    };
                    check_runs(&l, &noise);
                    checked += 1;
                    // Block-compressed dimensions.
                    l.desc.block_dim = 4;
                    if let Ok(bc) = SurfaceLayout::compute(&l.desc) {
                        check_runs(&bc, &noise);
                    }
                }
            }
        }
        for config in [
            RenderPipeConfig::Pipes8Packers4,
            RenderPipeConfig::Pipes32Packers8,
        ] {
            let mut l = SurfaceLayout::compute(&SurfaceDesc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 256,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_R_X,
            })
            .unwrap();
            l.configure_render_xor(config);
            assert!(l.render_xor.is_some());
            check_runs(&l, &noise);
        }
        assert!(checked > 400, "{checked}");
    }

    fn check_runs(l: &SurfaceLayout, noise: &[u8]) {
        let bpp = l.desc.element_bytes as usize;
        for (mip, m) in l.mips.iter().enumerate() {
            let mip = mip as u32;
            let slices = if l.desc.dimension == Dimension::Tex3d {
                1
            } else {
                l.slices
            };
            for slice in 0..slices {
                let bytes = (m.width * m.height * m.depth) as usize * bpp;
                let mut offsets = Vec::with_capacity(bytes / bpp);
                for z in 0..m.depth {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            offsets.extend(
                                l.element_offset(mip, slice, x, y, z).map(|at| at as usize),
                            );
                        }
                    }
                }
                // Where the reference has no address, neither has a copy.
                if offsets.len() != bytes / bpp {
                    let (tiled, mut got) = (vec![0; 1 << 24], vec![0; bytes]);
                    assert!(l.detile_mip_simd(mip, slice, &tiled, &mut got).is_err());
                    continue;
                }
                let end = offsets.iter().max().unwrap() + bpp;
                // Two stretches of one noise buffer, made once: per case it
                // is most of an unoptimised run.
                let tiled = &noise[..end];
                let linear = &noise[noise.len() - bytes..];
                let mut want_linear = vec![0; bytes];
                let mut want_tiled = tiled.to_vec();
                for (i, &at) in offsets.iter().enumerate() {
                    want_linear[i * bpp..][..bpp].copy_from_slice(&tiled[at..at + bpp]);
                    want_tiled[at..at + bpp].copy_from_slice(&linear[i * bpp..][..bpp]);
                }
                let what = || format!("{:?} mip {mip} slice {slice}", l.desc);
                let mut got = vec![0; bytes];
                l.detile_mip_simd(mip, slice, tiled, &mut got).unwrap();
                assert!(got == want_linear, "detile {}", what());
                let mut got = tiled.to_vec();
                l.retile_mip(mip, slice, linear, &mut got).unwrap();
                assert!(got == want_tiled, "retile {}", what());
                // One byte short of the furthest element must still fail.
                assert_eq!(
                    l.detile_mip_simd(mip, slice, &tiled[..end - 1], &mut want_linear),
                    Err(LayoutError::TooSmall),
                    "{}",
                    what()
                );
            }
        }
    }

    #[test]
    fn format_table_covers_bc_and_uncompressed() {
        let bc7 = lookup_dxgi(98).unwrap();
        assert_eq!(bc7.name, "BC7_UNORM");
        assert_eq!(bc7.element_bytes, 16);
        assert_eq!(bc7.block_dim, 4);
        assert_eq!(bc7.bc_number(), Some(7));

        let rgba8 = lookup_dxgi(28).unwrap();
        assert_eq!(rgba8.gfx10_code, Some(56));
        assert_eq!(lookup_gfx10(56).unwrap().element_bytes, 4);
    }

    #[test]
    fn large_detile_keeps_partial_bands_and_checks_bounds() {
        let layout = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 2049,
            height: 2049,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let mut tiled = vec![0; layout.total_size as usize];
        let src: Vec<u8> = (0..2049 * 2049 * 4)
            .map(|i| (i ^ (i >> 13)) as u8)
            .collect();
        layout.retile_mip(0, 0, &src, &mut tiled).unwrap();
        let mut dst = vec![0; src.len()];
        assert_eq!(
            layout.detile_mip_simd(0, 0, &tiled, &mut dst).unwrap(),
            src.len()
        );
        assert_eq!(src, dst);
        assert!(
            layout
                .detile_mip_simd(0, 0, &tiled[..32], &mut dst)
                .is_err()
        );
    }

    #[test]
    fn tiled_64kb_s_roundtrips_detile_and_retile() {
        let desc = SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 3,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let layout = SurfaceLayout::compute(&desc).unwrap();
        assert_eq!(layout.alignment, 65536);
        let mut tiled = vec![0u8; layout.total_size as usize];
        let src: Vec<u8> = (0..(64 * 64 * 4)).map(|i| (i * 13 + 7) as u8).collect();
        layout.retile_mip(0, 0, &src, &mut tiled).unwrap();
        let mut dst = vec![0u8; src.len()];
        layout.detile_mip(0, 0, &tiled, &mut dst).unwrap();
        assert_eq!(src, dst);
    }

    #[test]
    fn sw_64kb_r_x_ocean_heightmap_readback_bijection_and_roundtrip() {
        let desc = SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_R_X,
        };
        for config in [
            RenderPipeConfig::Pipes8Packers4,
            RenderPipeConfig::Pipes32Packers8,
        ] {
            let mut layout = SurfaceLayout::compute(&desc).unwrap();
            // Series X (non-v4) R_X equation by default; a configured pipe
            // config takes over from it.
            assert!(layout.addressable());
            layout.configure_render_xor(config);
            assert!(layout.addressable());
            assert_eq!(layout.total_size, 256 * 256 * 4);

            // Verify every (x, y) maps to a unique 4-byte-aligned offset in 0..262144.
            let mut seen = vec![false; 256 * 256];
            for y in 0..256u32 {
                for x in 0..256u32 {
                    let off = layout.element_offset(0, 0, x, y, 0).unwrap() as usize;
                    assert_eq!(off % 4, 0);
                    assert!(off < 256 * 256 * 4);
                    let slot = off / 4;
                    assert!(!seen[slot], "duplicate SW_64KB_R_X offset at ({x}, {y})");
                    seen[slot] = true;
                }
            }
            assert!(seen.into_iter().all(|v| v));

            // Round-trip retile -> detile.
            let mut tiled = vec![0u8; layout.total_size as usize];
            let linear_src: Vec<u8> = (0..(256 * 256 * 4))
                .map(|i| ((i * 31 + 17) & 0xFF) as u8)
                .collect();
            layout.retile_mip(0, 0, &linear_src, &mut tiled).unwrap();
            let mut linear_dst = vec![0u8; linear_src.len()];
            layout.detile_mip(0, 0, &tiled, &mut linear_dst).unwrap();
            assert_eq!(linear_src, linear_dst);
        }
    }

    #[test]
    fn validate_volume_copy_pitches_rejects_overlap_and_overflow() {
        // Valid 3D volume: 16x8x4 @ 4 bpp -> row_bytes=64, slice_bytes=512
        assert_eq!(validate_volume_copy_pitches(16, 8, 4, 4, 64, 512), Ok(2048));
        // Row pitch smaller than row_bytes
        assert_eq!(
            validate_volume_copy_pitches(16, 8, 4, 4, 60, 512),
            Err(LayoutError::Invalid)
        );
        // Overlapping depth slices (depth > 1 and depth_pitch < slice_bytes)
        assert_eq!(
            validate_volume_copy_pitches(16, 8, 4, 4, 64, 256),
            Err(LayoutError::Invalid)
        );
        // Single slice ignores depth_pitch
        assert_eq!(validate_volume_copy_pitches(16, 8, 1, 4, 64, 0), Ok(512));
        // Overflow rejected
        assert_eq!(
            validate_volume_copy_pitches(u32::MAX, u32::MAX, 2, 16, usize::MAX, usize::MAX),
            Err(LayoutError::Invalid)
        );
    }

    #[test]
    fn gfx10_bc7_64kb_s_mip_tail_placement_and_roundtrip() {
        // 256x256 BC7 (9 mips): mip 0 is standard after the 64 KiB tail block; mips 1..8 fit in tail.
        let desc = SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 9,
            element_bytes: 16,
            block_dim: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let layout = SurfaceLayout::compute(&desc).unwrap();
        assert_eq!(layout.first_tail_mip, 1);
        assert_eq!(layout.mips[0].offset, 65536);
        assert!(!layout.mips[0].in_tail);
        assert_eq!(layout.mips[1].offset, 0);
        assert!(layout.mips[1].in_tail);
        assert_eq!(layout.total_size, 131072);

        let mut tiled = vec![0u8; layout.total_size as usize];
        for mip in [0u32, 1, 4, 8] {
            let m = &layout.mips[mip as usize];
            let linear_len = (m.width * m.height * desc.element_bytes) as usize;
            let src: Vec<u8> = (0..linear_len)
                .map(|i| ((i * 17 + mip as usize * 31) & 0xFF) as u8)
                .collect();
            layout.retile_mip(mip, 0, &src, &mut tiled).unwrap();
            let mut dst = vec![0u8; linear_len];
            layout.detile_mip(mip, 0, &tiled, &mut dst).unwrap();
            assert_eq!(src, dst, "roundtrip mismatch at mip {mip}");
        }

        // 128x128 BC7 (8 mips): entire mip chain fits in the 64 KiB tail block.
        let small = SurfaceDesc {
            width: 128,
            height: 128,
            mips: 8,
            ..desc
        };
        let small_layout = SurfaceLayout::compute(&small).unwrap();
        assert_eq!(small_layout.first_tail_mip, 0);
        assert_eq!(small_layout.total_size, 65536);
        assert!(small_layout.mips[0].in_tail);
    }

    fn scatter_bits(mut coord: u32, mut mask: u32) -> u32 {
        let mut out = 0u32;
        while mask != 0 {
            let lsb = mask.isolate_lowest_one();
            if coord & 1 != 0 {
                out |= lsb;
            }
            coord >>= 1;
            mask ^= lsb;
        }
        out
    }

    #[test]
    fn sw4kb_address_matches_element_offset_for_body_tail_and_slices() {
        for element_bytes in [1u32, 2, 4, 8, 16] {
            let layout = SurfaceLayout::compute(&SurfaceDesc {
                dimension: Dimension::Tex2d,
                width: 129,
                height: 67,
                depth: 3,
                mips: 6,
                element_bytes,
                block_dim: 1,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            })
            .unwrap();
            assert_eq!(layout.sw4kb_address(0, 3), None);
            assert_eq!(layout.sw4kb_address(6, 0), None);
            for slice in 0..3u32 {
                for (mip, m) in layout.mips.iter().enumerate() {
                    let addr = layout.sw4kb_address(mip as u32, slice).unwrap();
                    let block_w = 1u32 << addr.x_shift;
                    let block_h = 1u32 << addr.y_shift;
                    let expected_size = if m.in_tail {
                        4096
                    } else {
                        u64::from(m.pitch) * u64::from(m.rows) * u64::from(element_bytes)
                    };
                    assert_eq!(addr.size, expected_size);
                    for y in [0, m.height / 2, m.height - 1] {
                        for x in [0, m.width / 2, m.width - 1] {
                            let tx = x + addr.tail_x;
                            let ty = y + addr.tail_y;
                            let block = u64::from(ty / block_h) * u64::from(addr.pitch_blocks)
                                + u64::from(tx / block_w);
                            let in_block = scatter_bits(tx & (block_w - 1), addr.x_mask)
                                | scatter_bits(ty & (block_h - 1), addr.y_mask);
                            let computed = addr.offset + block * 4096 + u64::from(in_block);
                            assert_eq!(
                                computed,
                                layout.element_offset(mip as u32, slice, x, y, 0).unwrap(),
                                "eb={element_bytes} slice={slice} mip={mip} ({x},{y})"
                            );
                        }
                    }
                }
            }
        }
        // Reject non-SW_4KB_S and 3D layouts.
        let sw64 = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert_eq!(sw64.sw4kb_address(0, 0), None);
        let tex3d = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex3d,
            width: 32,
            height: 32,
            depth: 16,
            mips: 1,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        assert_eq!(tex3d.sw4kb_address(0, 0), None);
    }

    #[test]
    fn thick_3d_slabs_repeat_whole_mip_chain_and_match_gfx10_addresses() {
        // 64x64x32 RGBA8 full chain: 2 slabs of 16 slices.
        let full = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex3d,
            width: 64,
            height: 64,
            depth: 32,
            mips: 7,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert_eq!(full.block, [32, 32, 16]);
        assert_eq!(full.first_tail_mip, 2);
        assert_eq!(full.slices, 2);
        assert_eq!(full.slice_size, 0x60000);
        assert_eq!(full.total_size, 0xc0000);
        assert_eq!(full.element_offset(2, 0, 0, 0, 0), Some(0x8000));
        assert_eq!(full.element_offset(1, 0, 0, 0, 0), Some(0x10000));
        assert_eq!(full.element_offset(0, 0, 0, 0, 0), Some(0x20000));
        assert_eq!(full.element_offset(0, 0, 0, 0, 16), Some(0x80000));

        // 16x16x64 deep tail repeats in every 16-slice slab.
        let deep = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex3d,
            width: 16,
            height: 16,
            depth: 64,
            mips: 7,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert_eq!(deep.first_tail_mip, 0);
        assert_eq!(deep.slices, 4);
        assert_eq!(deep.slice_size, 0x10000);
        assert_eq!(deep.total_size, 0x40000);
        assert_eq!(deep.element_offset(0, 0, 0, 0, 16), Some(0x18000));
        assert_eq!(deep.element_offset(0, 0, 0, 0, 48), Some(0x38000));

        // 61x53x31 BC 16-byte blocks far corner.
        let bc = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex3d,
            width: 61,
            height: 53,
            depth: 31,
            mips: 6,
            element_bytes: 16,
            block_dim: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert_eq!(bc.element_offset(0, 0, 15, 13, 30), Some(0x3fee0));

        // Round-trip retile -> detile across slab boundary.
        let linear_len = (64 * 64 * 32 * 4) as usize;
        let src: Vec<u8> = (0..linear_len).map(|i| (i * 29 + 3) as u8).collect();
        let mut tiled = vec![0u8; full.total_size as usize];
        full.retile_mip(0, 0, &src, &mut tiled).unwrap();
        let mut dst = vec![0u8; linear_len];
        full.detile_mip(0, 0, &tiled, &mut dst).unwrap();
        assert_eq!(src, dst);
    }
}
