//! Where the parts of a PE32+ image lie.

/// What the checks here ask of an image.
#[derive(Debug, Clone)]
pub struct ImageInfo {
    pub size_of_image: u32,
    pub sections: Vec<SectionInfo>,
}

#[derive(Debug, Clone)]
pub struct SectionInfo {
    pub name: String,
    pub rva: u32,
    pub virtual_size: u32,
    pub file_offset: u32,
    pub file_size: u32,
    pub characteristics: u32,
}

impl ImageInfo {
    /// Reads the headers at the start of `bytes` (the file, or the image as
    /// it is mapped: both begin with them).
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let u16_at = |at: usize| {
            bytes
                .get(at..at + 2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .ok_or("cut short")
        };
        let u32_at = |at: usize| {
            bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or("cut short")
        };
        let pe = u32_at(0x3c)? as usize;
        if bytes.get(pe..pe.saturating_add(4)) != Some(b"PE\0\0") || u16_at(pe + 24)? != 0x20b {
            return Err("not a PE32+ image".into());
        }
        let count = u16_at(pe + 6)? as usize;
        let table = pe + 24 + u16_at(pe + 20)? as usize;
        let mut sections = Vec::with_capacity(count);
        for at in (0..count).map(|i| table + i * 40) {
            let name = bytes.get(at..at + 8).ok_or("cut short")?;
            let end = name.iter().position(|&b| b == 0).unwrap_or(8);
            sections.push(SectionInfo {
                name: String::from_utf8_lossy(&name[..end]).into_owned(),
                virtual_size: u32_at(at + 8)?,
                rva: u32_at(at + 12)?,
                file_size: u32_at(at + 16)?,
                file_offset: u32_at(at + 20)?,
                characteristics: u32_at(at + 36)?,
            });
        }
        Ok(Self {
            size_of_image: u32_at(pe + 24 + 56)?,
            sections,
        })
    }
}
