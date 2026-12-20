//! The compile screen: a panel over the presented frame while pipelines are
//! being made (vodka `pipeline/make.rs` `progress_panel`: a headline,
//! "made / of" and a bar; Nextena's "COMPILING SHADERS: N LEFT"). Drawn
//! on the CPU from a 5x7 font and copied into the frame, so it needs no
//! shader of its own (a shader to build would wait behind the queue).

/// What the panel says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileBanner {
    pub headline: String,
    pub made: u64,
    pub of: u64,
}

/// 5x7 glyphs, one byte a row (low 5 bits, bit 4 the leftmost column).
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        _ => [0; 7],
    }
}

const BG: [u8; 4] = [16, 18, 24, 255];
const TEXT: [u8; 4] = [235, 235, 240, 255];
const TRACK: [u8; 4] = [48, 52, 64, 255];
const FILL: [u8; 4] = [90, 170, 255, 255];

/// The panel's rectangle in a `width`×`height` frame, and its glyph scale:
/// centred, near the bottom.
pub fn rect(width: u32, height: u32, chars: usize) -> Option<([u32; 4], u32)> {
    let mut scale = (height / 270).clamp(2, 6);
    // Wide enough for the headline (6 columns a glyph, 4-column margins).
    let cols = |chars: usize| (chars.max(25) as u32) * 6 + 8;
    while scale > 1 && cols(chars) * scale > width.saturating_sub(64) {
        scale -= 1;
    }
    let w = width.saturating_sub(64).min(cols(chars) * scale);
    let h = (7 + 6 + 4 + 8) * scale + 8 * scale;
    (w >= 80 && h + 32 <= height).then(|| {
        let x = (width - w) / 2;
        let y = height - h - height / 10;
        ([x, y, w, h], scale)
    })
}

/// The panel as RGBA8 (`bgra`: B and R swapped), `w`×`h`.
pub fn draw(b: &CompileBanner, w: u32, h: u32, scale: u32, bgra: bool) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let s = scale as usize;
    let mut px = vec![0u8; w * h * 4];
    let mut put = |px: &mut Vec<u8>, x: usize, y: usize, c: [u8; 4]| {
        if x < w && y < h {
            let i = (y * w + x) * 4;
            px[i..i + 4].copy_from_slice(&c);
        }
    };
    for y in 0..h {
        for x in 0..w {
            put(&mut px, x, y, BG);
        }
    }
    let pad = 4 * s;
    let text = |px: &mut Vec<u8>,
                put: &mut dyn FnMut(&mut Vec<u8>, usize, usize, [u8; 4]),
                at_x: usize,
                at_y: usize,
                t: &str| {
        for (k, ch) in t.chars().enumerate() {
            let g = glyph(ch);
            for (row, bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if bits & (0x10 >> col) != 0 {
                        for dy in 0..s {
                            for dx in 0..s {
                                put(px, at_x + (k * 6 + col) * s + dx, at_y + row * s + dy, TEXT);
                            }
                        }
                    }
                }
            }
        }
    };
    text(&mut px, &mut put, pad, pad, &b.headline);
    let count = format!("{} / {}", b.made, b.of);
    let count_w = count.len() * 6 * s;
    text(
        &mut px,
        &mut put,
        w.saturating_sub(pad + count_w),
        pad + 10 * s,
        &count,
    );
    text(&mut px, &mut put, pad, pad + 10 * s, "PIPELINES");
    let bar_y = pad + 20 * s;
    let bar_h = 3 * s;
    let bar_w = w.saturating_sub(2 * pad);
    let filled = if b.of == 0 {
        0
    } else {
        (bar_w as u128 * u128::from(b.made.min(b.of)) / u128::from(b.of)) as usize
    };
    for y in bar_y..bar_y + bar_h {
        for x in 0..bar_w {
            put(&mut px, pad + x, y, if x < filled { FILL } else { TRACK });
        }
    }
    if bgra {
        for p in px.chunks_exact_mut(4) {
            p.swap(0, 2);
        }
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_fits_and_fills_the_bar_in_proportion() {
        let (r, s) = rect(1920, 1080, 17).unwrap();
        assert!(r[0] + r[2] <= 1920 && r[1] + r[3] <= 1080);
        let b = CompileBanner {
            headline: "COMPILING SHADERS".into(),
            made: 1,
            of: 2,
        };
        let px = draw(&b, r[2], r[3], s, false);
        assert_eq!(px.len(), (r[2] * r[3] * 4) as usize);
        let pad = 4 * s as usize;
        let y = pad + 20 * s as usize + 1;
        let row = |x: usize| &px[(y * r[2] as usize + x) * 4..][..4];
        assert_eq!(row(pad + 1), &FILL);
        assert_eq!(row(r[2] as usize - pad - 2), &TRACK);
    }

    #[test]
    fn the_long_headline_fits_its_panel() {
        let h = "COMPILING SHADERS IN THE BACKGROUND";
        let (r, s) = rect(1920, 1080, h.len()).unwrap();
        assert!(8 * s + (h.len() as u32) * 6 * s <= r[2]);
        assert!(r[0] + r[2] <= 1920);
    }

    #[test]
    fn every_headline_letter_has_a_glyph() {
        for c in "COMPILING SHADERS IN THE BACKGROUND PIPELINES 0123456789/".chars() {
            assert!(c == ' ' || glyph(c) != [0; 7], "{c}");
        }
    }
}
