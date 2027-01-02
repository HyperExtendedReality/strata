pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

#[derive(Clone, Copy)]
pub enum Unless {
    Below = 0x82,
    AtLeast = 0x83,
    Zero = 0x84,
    Different = 0x85,
    NotAbove = 0x86,
    NotLess = 0x8d,
}

#[derive(Clone, Copy)]
pub enum Mem {
    At {
        base: u8,
        index: Option<(u8, u8)>,
        disp: i32,
    },
    Global(usize),
}

pub fn at(base: u8, disp: i32) -> Mem {
    Mem::At {
        base,
        index: None,
        disp,
    }
}

pub fn by(base: u8, index: u8, scale: u8, disp: i32) -> Mem {
    Mem::At {
        base,
        index: Some((index, scale)),
        disp,
    }
}

pub fn global(rva: usize) -> Mem {
    Mem::Global(rva)
}

pub struct Code {
    pub bytes: Vec<u8>,
    start: usize,
    image: usize,
    jumps: Vec<usize>,
    off: Vec<usize>,
    reached: bool,
}

impl Code {
    pub fn new(start: usize, image: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(1024),
            start,
            image,
            jumps: Vec::new(),
            off: Vec::new(),
            reached: true,
        }
    }

    pub fn finish(self) -> Option<Vec<u8>> {
        (self.reached && self.jumps.is_empty() && self.off.is_empty()).then_some(self.bytes)
    }

    pub fn place(&self) -> usize {
        self.start + self.bytes.len()
    }

    fn op(&mut self, wide: bool, opcode: &[u8], reg: u8, mem: Mem) {
        let (base, index) = match mem {
            Mem::At { base, index, .. } => (base, index.map_or(0, |(index, _)| index)),
            Mem::Global(_) => (0, 0),
        };
        let rex = 0x40 | u8::from(wide) << 3 | (reg >> 3) << 2 | (index >> 3) << 1 | base >> 3;
        if rex != 0x40 {
            self.bytes.push(rex);
        }
        self.bytes.extend_from_slice(opcode);
        let reg = (reg & 7) << 3;
        match mem {
            Mem::At { base, index, disp } => {
                let short = i8::try_from(disp);
                let mode = if short.is_ok() { 0x40 } else { 0x80 };
                match index {
                    Some((index, scale)) => {
                        self.bytes.push(mode | reg | 4);
                        self.bytes.push(
                            (scale.trailing_zeros() as u8) << 6 | (index & 7) << 3 | base & 7,
                        );
                    }
                    None if base & 7 == 4 => self.bytes.extend([mode | reg | 4, 0x24]),
                    None => self.bytes.push(mode | reg | base & 7),
                }
                match short {
                    Ok(short) => self.bytes.push(short as u8),
                    Err(_) => self.bytes.extend(disp.to_le_bytes()),
                }
            }
            Mem::Global(rva) => {
                self.bytes.push(reg | 5);
                let next = self.place() + 4;
                match i32::try_from((self.image + rva) as i64 - next as i64) {
                    Ok(disp) => self.bytes.extend(disp.to_le_bytes()),
                    Err(_) => self.reached = false,
                }
            }
        }
    }

    fn pair(&mut self, wide: bool, opcode: u8, reg: u8, other: u8) {
        let rex = 0x40 | u8::from(wide) << 3 | (reg >> 3) << 2 | other >> 3;
        if rex != 0x40 {
            self.bytes.push(rex);
        }
        self.bytes
            .extend([opcode, 0xc0 | (reg & 7) << 3 | other & 7]);
    }

    pub fn load(&mut self, to: u8, from: Mem) {
        self.op(true, &[0x8b], to, from);
    }

    pub fn load_u32(&mut self, to: u8, from: Mem) {
        self.op(false, &[0x8b], to, from);
    }

    pub fn load_u16(&mut self, to: u8, from: Mem) {
        self.op(false, &[0x0f, 0xb7], to, from);
    }

    pub fn address(&mut self, to: u8, of: Mem) {
        self.op(true, &[0x8d], to, of);
    }

    pub fn address_u32(&mut self, to: u8, of: Mem) {
        self.op(false, &[0x8d], to, of);
    }

    pub fn touch(&mut self, line: Mem) {
        self.op(false, &[0x0f, 0x18], 1, line);
    }

    pub fn touch_to_write(&mut self, line: Mem) {
        self.op(false, &[0x0f, 0x0d], 1, line);
    }

    pub fn multiply(&mut self, to: u8, by: Mem) {
        self.op(false, &[0x0f, 0xaf], to, by);
    }

    pub fn add(&mut self, to: u8, more: Mem) {
        self.op(true, &[0x03], to, more);
    }

    pub fn load_if_below(&mut self, to: u8, from: Mem) {
        self.op(true, &[0x0f, 0x42], to, from);
    }

    pub fn copy_if_below_u32(&mut self, to: u8, from: u8) {
        let rex = 0x40 | (to >> 3) << 2 | from >> 3;
        if rex != 0x40 {
            self.bytes.push(rex);
        }
        self.bytes
            .extend([0x0f, 0x42, 0xc0 | (to & 7) << 3 | from & 7]);
    }

    pub fn copy_u32(&mut self, to: u8, from: u8) {
        self.pair(false, 0x8b, to, from);
    }

    pub fn subtract_u32(&mut self, from: u8, value: u8) {
        self.pair(false, 0x2b, from, value);
    }

    pub fn compare_u32_with(&mut self, reg: u8, with: u8) {
        self.pair(false, 0x3b, reg, with);
    }

    pub fn compare_u32(&mut self, reg: u8, with: Mem) {
        self.op(false, &[0x3b], reg, with);
    }

    pub fn compare_mem(&mut self, reg: u8, with: Mem) {
        self.op(true, &[0x3b], reg, with);
    }

    pub fn compare(&mut self, reg: u8, with: u8) {
        self.pair(true, 0x3b, reg, with);
    }

    pub fn compare_to(&mut self, reg: u8, value: i8) {
        self.pair(false, 0x83, 7, reg);
        self.bytes.push(value as u8);
    }

    pub fn test_u64(&mut self, reg: u8) {
        self.pair(true, 0x85, reg, reg);
    }

    pub fn aligned(&mut self, reg: u8) {
        self.pair(true, 0x83, 4, reg);
        self.bytes.push(0xf0);
    }

    pub fn keep_bits(&mut self, reg: u8, bits: u32) {
        self.pair(false, 0x81, 4, reg);
        self.bytes.extend(bits.to_le_bytes());
    }

    pub fn compare_u32_to(&mut self, reg: u8, value: u32) {
        self.pair(false, 0x81, 7, reg);
        self.bytes.extend(value.to_le_bytes());
    }

    pub fn test_mem(&mut self, reg: u8, with: Mem) {
        self.op(true, &[0x85], reg, with);
    }

    pub fn lowest_bit(&mut self, reg: u8) {
        let rex = 0x40 | (reg >> 3) << 2 | reg >> 3;
        self.bytes
            .extend([0xf3, rex, 0x0f, 0xbc, 0xc0 | (reg & 7) << 3 | reg & 7]);
    }

    pub fn multiply_by(&mut self, to: u8, by: u8) {
        let rex = 0x40 | (to >> 3) << 2 | by >> 3;
        self.bytes
            .extend([rex, 0x0f, 0xaf, 0xc0 | (to & 7) << 3 | by & 7]);
    }

    pub fn shift_right(&mut self, reg: u8, bits: u8) {
        self.pair(false, 0xc1, 5, reg);
        self.bytes.push(bits);
    }

    pub fn shift_left(&mut self, reg: u8, bits: u8) {
        self.pair(true, 0xc1, 4, reg);
        self.bytes.push(bits);
    }

    pub fn shift_right_u64(&mut self, reg: u8, bits: u8) {
        self.pair(true, 0xc1, 5, reg);
        self.bytes.push(bits);
    }

    pub fn test_bits(&mut self, reg: u8, with: u8) {
        self.pair(true, 0x85, with, reg);
    }

    pub fn times_32(&mut self, reg: u8) {
        self.pair(true, 0xc1, 4, reg);
        self.bytes.push(5);
    }

    fn branch(&mut self, unless: Unless) -> usize {
        self.bytes.extend([0x0f, unless as u8]);
        self.bytes.extend([0; 4]);
        self.bytes.len()
    }

    fn land(&mut self, from: Vec<usize>) {
        for next in from {
            let rel = (self.bytes.len() - next) as u32;
            self.bytes[next - 4..next].copy_from_slice(&rel.to_le_bytes());
        }
    }

    pub fn leave(&mut self, unless: Unless) {
        let next = self.branch(unless);
        self.jumps.push(next);
    }

    pub fn stop(&mut self, unless: Unless) {
        let next = self.branch(unless);
        self.off.push(next);
    }

    pub fn needs(&mut self, reg: u8) {
        self.test_u64(reg);
        self.leave(Unless::Zero);
    }

    pub fn step(&mut self) {
        let jumps = std::mem::take(&mut self.jumps);
        self.land(jumps);
    }

    pub fn end(&mut self) {
        let off = std::mem::take(&mut self.off);
        self.land(off);
    }

    pub fn follow(&mut self, reg: u8, disp: i32) {
        self.pair(true, 0x85, reg, reg);
        self.leave(Unless::Zero);
        self.load(reg, at(reg, disp));
    }

    pub fn while_below(&mut self, count: usize, most: i32, reg: u8) {
        self.bytes.extend([0x48 | reg >> 3, 0xb8 | reg & 7]);
        self.bytes.extend(count.to_le_bytes());
        self.op(false, &[0x81], 7, at(reg, 0));
        self.bytes.extend(most.to_le_bytes());
        let next = self.branch(Unless::AtLeast);
        self.off.push(next);
    }
}
