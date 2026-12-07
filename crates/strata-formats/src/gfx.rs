//! Scaleform GFX/SWF header parser and optional gamepad-to-PC-keycap tag rewriter.

use std::collections::HashMap;

/// SWF / Scaleform GFX container magic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwfKind {
    /// Uncompressed Scaleform GFX (`"GFX"`).
    Gfx,
    /// Zlib-compressed Scaleform CFX (`"CFX"`).
    Cfx,
    /// Uncompressed standard SWF (`"FWS"`).
    Fws,
    /// Zlib-compressed standard SWF (`"CWS"`).
    Cws,
}

/// Parsed SWF / Scaleform GFX header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwfHeader {
    pub kind: SwfKind,
    pub version: u8,
    pub file_length: u32,
}

/// SWF tag codes relevant to icon/keycap replacement.
pub const TAG_END: u16 = 0;
pub const TAG_DEFINE_SHAPE: u16 = 2;
pub const TAG_DEFINE_BITS_LOSSLESS: u16 = 20;
pub const TAG_DEFINE_SHAPE2: u16 = 22;
pub const TAG_DEFINE_SHAPE3: u16 = 32;
pub const TAG_DEFINE_BITS_LOSSLESS2: u16 = 36;
pub const TAG_DEFINE_SHAPE4: u16 = 83;

/// Parses a Scaleform GFX / SWF 8-byte header.
///
/// Rejects truncated buffers (< 8 bytes) and headers whose declared `file_length`
/// is smaller than the 8-byte header itself.
pub fn parse_header(data: &[u8]) -> Option<SwfHeader> {
    if data.len() < 8 {
        return None;
    }
    let kind = match &data[0..3] {
        b"GFX" => SwfKind::Gfx,
        b"CFX" => SwfKind::Cfx,
        b"FWS" => SwfKind::Fws,
        b"CWS" => SwfKind::Cws,
        _ => return None,
    };
    let version = data[3];
    let file_length = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if file_length < 8 {
        return None;
    }
    Some(SwfHeader {
        kind,
        version,
        file_length,
    })
}

/// Computes the byte offset where SWF tags begin after the variable-length `RECT`,
/// `FrameRate` (2 bytes), and `FrameCount` (2 bytes) in an uncompressed SWF/GFX body.
///
/// Rejects truncated headers where the `RECT` + `FrameRate` + `FrameCount` extend
/// beyond `data.len()`.
pub fn tag_stream_offset(data: &[u8]) -> Option<usize> {
    if data.len() < 13 {
        return None;
    }
    let nbits = (data[8] >> 3) as usize;
    let total_bits = 5 + nbits * 4;
    let rect_bytes = total_bits.div_ceil(8);
    let off = 8usize.checked_add(rect_bytes)?.checked_add(4)?;
    (off <= data.len()).then_some(off)
}

/// Parsed Scaleform GFX/SWF movie header and validated tag-stream slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Movie<'a> {
    pub header: SwfHeader,
    pub tag_offset: usize,
    pub tags: &'a [u8],
}

impl<'a> Movie<'a> {
    /// Parses an uncompressed GFX/FWS movie, rejecting truncated headers,
    /// truncated `RECT`/frame-rate fields, or buffers shorter than `file_length`.
    pub fn parse(data: &'a [u8]) -> Option<Self> {
        let header = parse_header(data)?;
        if !matches!(header.kind, SwfKind::Gfx | SwfKind::Fws) {
            return None;
        }
        let tag_offset = tag_stream_offset(data)?;
        if (header.file_length as usize) < tag_offset || data.len() < header.file_length as usize {
            return None;
        }
        let end = header.file_length as usize;
        Some(Self {
            header,
            tag_offset,
            tags: &data[tag_offset..end],
        })
    }
}

/// Rewrites matching `DefineShape*` / `DefineBitsLossless*` character payloads in an
/// uncompressed `GFX` or `FWS` buffer, replacing console gamepad prompt icons with
/// PC keyboard keycap payloads keyed by SWF character ID.
///
/// Returns `(rewritten_bytes, replaced_count)`.
pub fn rewrite_keycap_tags(
    data: &[u8],
    replacements: &HashMap<u16, Vec<u8>>,
) -> Option<(Vec<u8>, usize)> {
    let hdr = parse_header(data)?;
    if !matches!(hdr.kind, SwfKind::Gfx | SwfKind::Fws) {
        return None;
    }
    let tag_start = tag_stream_offset(data)?;
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&data[..tag_start]);

    let mut pos = tag_start;
    let mut replaced = 0usize;
    while pos + 2 <= data.len() {
        let code_and_len = u16::from_le_bytes([data[pos], data[pos + 1]]);
        let tag_code = code_and_len >> 6;
        let short_len = (code_and_len & 0x3F) as usize;
        pos += 2;
        let payload_len = if short_len == 0x3F {
            if pos + 4 > data.len() {
                return None;
            }
            let l = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 4;
            l
        } else {
            short_len
        };
        if pos + payload_len > data.len() {
            return None;
        }
        let payload = &data[pos..pos + payload_len];
        pos += payload_len;

        let is_replaceable = matches!(
            tag_code,
            TAG_DEFINE_SHAPE
                | TAG_DEFINE_SHAPE2
                | TAG_DEFINE_SHAPE3
                | TAG_DEFINE_SHAPE4
                | TAG_DEFINE_BITS_LOSSLESS
                | TAG_DEFINE_BITS_LOSSLESS2
        );

        let new_payload = if is_replaceable && payload.len() >= 2 {
            let char_id = u16::from_le_bytes([payload[0], payload[1]]);
            if let Some(rep) = replacements.get(&char_id) {
                replaced += 1;
                rep.as_slice()
            } else {
                payload
            }
        } else {
            payload
        };

        write_tag(&mut out, tag_code, new_payload);
        if tag_code == TAG_END {
            break;
        }
    }

    let final_len = out.len() as u32;
    out[4..8].copy_from_slice(&final_len.to_le_bytes());
    Some((out, replaced))
}

fn write_tag(out: &mut Vec<u8>, tag_code: u16, payload: &[u8]) {
    if payload.len() < 0x3F {
        let hdr = (tag_code << 6) | (payload.len() as u16);
        out.extend_from_slice(&hdr.to_le_bytes());
    } else {
        let hdr = (tag_code << 6) | 0x3F;
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(payload);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_gfx(tags: &[(u16, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GFX");
        buf.push(10); // version
        buf.extend_from_slice(&0u32.to_le_bytes()); // file_length patched below
        buf.push(0); // RECT with nbits = 0 (1 byte)
        buf.extend_from_slice(&0x3C00u16.to_le_bytes()); // 60 fps
        buf.extend_from_slice(&1u16.to_le_bytes()); // 1 frame
        for &(code, payload) in tags {
            write_tag(&mut buf, code, payload);
        }
        write_tag(&mut buf, TAG_END, &[]);
        let len = buf.len() as u32;
        buf[4..8].copy_from_slice(&len.to_le_bytes());
        buf
    }

    #[test]
    fn rewrites_matching_gamepad_shape_tag_to_keycap() {
        let orig_shape = [0x2Au8, 0x00, 0x11, 0x22, 0x33]; // char_id = 42
        let gfx = build_minimal_gfx(&[(TAG_DEFINE_SHAPE3, &orig_shape)]);
        let hdr = parse_header(&gfx).unwrap();
        assert_eq!(hdr.kind, SwfKind::Gfx);
        assert_eq!(hdr.file_length as usize, gfx.len());

        let mut map = HashMap::new();
        let keycap = vec![0x2Au8, 0x00, 0xAA, 0xBB, 0xCC, 0xDD];
        map.insert(42, keycap.clone());

        let (rewritten, count) = rewrite_keycap_tags(&gfx, &map).unwrap();
        assert_eq!(count, 1);
        assert_eq!(
            parse_header(&rewritten).unwrap().file_length as usize,
            rewritten.len()
        );
        assert!(
            rewritten
                .windows(keycap.len())
                .any(|w| w == keycap.as_slice())
        );
    }

    #[test]
    fn movie_parse_rejects_truncated_headers() {
        // Too short for 8-byte header
        assert!(Movie::parse(b"GFX\x0a\x00").is_none());
        // Valid 8-byte header but file_length < 8
        assert!(Movie::parse(b"GFX\x0a\x04\x00\x00\x00\x00\x00\x00\x00\x00").is_none());
        // Valid 8-byte header but truncated before RECT + FrameRate + FrameCount
        assert!(Movie::parse(b"GFX\x0a\x20\x00\x00\x00\x78\x00").is_none());
        // Valid minimal GFX movie parses cleanly
        let gfx = build_minimal_gfx(&[]);
        let movie = Movie::parse(&gfx).expect("valid minimal GFX should parse");
        assert_eq!(movie.header.kind, SwfKind::Gfx);
        assert!(!movie.tags.is_empty());
    }

    #[test]
    fn movie_rejects_truncated_declared_body() {
        let gfx = build_minimal_gfx(&[(TAG_DEFINE_SHAPE, &[1, 0, 2, 3])]);
        for len in 0..gfx.len() {
            assert!(Movie::parse(&gfx[..len]).is_none(), "accepted length {len}");
        }
        assert!(Movie::parse(&gfx).is_some());
        let mut oversized = gfx;
        oversized[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Movie::parse(&oversized).is_none());
    }
}
