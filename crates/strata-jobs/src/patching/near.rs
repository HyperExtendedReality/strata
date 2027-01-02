pub fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

const INSTRUCTION: usize = 15;

pub fn place_near(what: &str, at: usize, bytes: &[u8]) -> Option<usize> {
    place_near_reaching(what, at..at + INSTRUCTION, bytes)
}

pub fn place_near_reaching(
    what: &str,
    reach: std::ops::Range<usize>,
    bytes: &[u8],
) -> Option<usize> {
    let at = reach.start;
    let place = crate::host::mem::near(reach, bytes.len()).ok()?;
    // SAFETY: a fresh mapping of ours, writable and at least `bytes.len()` long.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), place.as_ptr(), bytes.len()) };
    if let Err(error) = crate::host::mem::seal(place, bytes.len()) {
        crate::log::error!(%error, "near: memory near the title could not be sealed");
        crate::host::mem::unmap_near(place);
        return None;
    }
    Some(place.as_ptr() as usize)
}

pub unsafe fn emit_near_stub(
    what: &str,
    at: usize,
    build: impl FnOnce(usize) -> Option<Vec<u8>>,
) -> Option<[u8; 5]> {
    emit_near_stub_reaching(what, at, at..at + 5, build)
}

pub fn emit_near_stub_reaching(
    what: &str,
    at: usize,
    reach: std::ops::Range<usize>,
    build: impl FnOnce(usize) -> Option<Vec<u8>>,
) -> Option<[u8; 5]> {
    let reach = reach.start.min(at)..reach.end.max(at + 5);
    let stubs = stubs();
    let stub = stubs.take(&reach)?;
    let body = build(stub).filter(|body| body.len() <= STUB_ROOM);
    let used = body.as_ref().map_or(0, Vec::len);
    let made = body
        .and_then(|body| Some((jump(at, stub)?, body)))
        .and_then(|(jmp, body)| {
            stubs.write(stub, &body).ok()?;
            Some(jmp)
        });
    stubs.keep(stub, if made.is_some() { used } else { 0 });
    if made.is_some() {}
    made
}

const STUB_ROOM: usize = 4096;
const STUB_BLOCK: usize = 128 << 10;
const STUB_ALIGN: usize = 64;

struct Block {
    base: usize,
    used: usize,
}

struct Stubs(std::sync::Mutex<Vec<Block>>);

#[cfg(not(test))]
fn stubs() -> &'static Stubs {
    static STUBS: Stubs = Stubs(std::sync::Mutex::new(Vec::new()));
    &STUBS
}

#[cfg(test)]
fn stubs() -> &'static Stubs {
    thread_local!(static STUBS: &'static Stubs = Box::leak(Box::new(Stubs(std::sync::Mutex::new(Vec::new())))));
    STUBS.with(|stubs| *stubs)
}

impl Stubs {
    fn blocks(&self) -> std::sync::MutexGuard<'_, Vec<Block>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn take(&self, reach: &std::ops::Range<usize>) -> Option<usize> {
        let reaches = |block: &Block| {
            let end = block.base + STUB_BLOCK;
            reach.end.max(end) - reach.start.min(block.base) < 1 << 31
        };
        let mut blocks = self.blocks();
        let free = blocks
            .iter()
            .position(|block| STUB_BLOCK - block.used >= STUB_ROOM && reaches(block));
        let slot = match free {
            Some(slot) => slot,
            None => {
                let place = crate::host::mem::near(reach.clone(), STUB_BLOCK).ok()?;
                if let Err(error) = crate::host::mem::seal(place, STUB_BLOCK) {
                    crate::log::error!(%error, "near: memory for the title's stubs could not be sealed");
                    crate::host::mem::unmap_near(place);
                    return None;
                }
                blocks.push(Block {
                    base: place.as_ptr() as usize,
                    used: 0,
                });
                blocks.len() - 1
            }
        };
        let block = &mut blocks[slot];
        let stub = block.base + block.used;
        block.used += STUB_ROOM;
        Some(stub)
    }

    fn write(&self, stub: usize, body: &[u8]) -> std::io::Result<()> {
        let _blocks = self.blocks();
        unsafe { crate::host::mem::patch(stub, body.len(), |code| code.copy_from_slice(body)) }
    }

    fn keep(&self, stub: usize, used: usize) {
        let mut blocks = self.blocks();
        if let Some(block) = blocks
            .iter_mut()
            .find(|block| block.base + block.used == stub + STUB_ROOM)
        {
            block.used = stub - block.base + used.next_multiple_of(STUB_ALIGN);
        }
    }
}

/// Builds a page of code within reach of `at` and `reach`, followed by a page of data that stays
/// writable and starts zeroed, so the code can jump through slots changed later by one store.
/// `build` gets the code's and the data's addresses. Answers both; nothing is ever given back.
pub fn emit_near_with_data(
    what: &str,
    at: usize,
    reach: std::ops::Range<usize>,
    build: impl FnOnce(usize, usize) -> Option<Vec<u8>>,
) -> Option<(usize, usize)> {
    let page = crate::host::mem::PAGE;
    let reach = reach.start.min(at)..reach.end.max(at + 5);
    let place = crate::host::mem::near(reach, 2 * page).ok()?;
    let code = place.as_ptr() as usize;
    let made = build(code, code + page)
        .filter(|body| body.len() <= page)
        .and_then(|body| {
            // SAFETY: the fresh mapping above, writable and two pages long, which nothing runs yet.
            unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), place.as_ptr(), body.len()) };
            crate::host::mem::seal(place, page).ok()
        });
    match made {
        Some(()) => Some((code, code + page)),
        None => {
            crate::host::mem::unmap_near(place);
            None
        }
    }
}

pub fn absolute_jump(to: usize) -> [u8; 14] {
    let mut jump = [0; 14];
    jump[..2].copy_from_slice(&[0xff, 0x25]);
    jump[6..].copy_from_slice(&to.to_le_bytes());
    jump
}

/// # Safety
/// The image is mapped at `base` for `size` bytes and can be written before it runs.
pub unsafe fn redirect_calls(
    base: usize,
    size: usize,
    calls: &[(usize, usize, usize)],
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};

    let mut sites = Vec::with_capacity(calls.len());
    for &(site, original, target) in calls {
        let expected = (site + 5 <= size && original < size)
            .then(|| jump(base + site, base + original))
            .flatten()
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "call outside the title image"))?;
        let at = base + site;
        let mut expected = expected;
        expected[0] = 0xe8;
        // SAFETY: this five-byte instruction is inside the idle image.
        if unsafe { (at as *const [u8; 5]).read() } != expected {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("unexpected title call at RVA {site:#x}"),
            ));
        }
        sites.push((at, expected, target));
    }

    let mut patches = Vec::with_capacity(sites.len());
    for (at, expected, target) in sites {
        // SAFETY: prepare a thunk reachable from the checked call.
        let mut replacement = unsafe {
            emit_near_stub("a redirected call's jump", at, |_| {
                Some(absolute_jump(target).to_vec())
            })
        }
        .ok_or_else(|| Error::other("no space for a title call thunk"))?;
        replacement[0] = 0xe8;
        patches.push((at, expected, replacement));
    }

    for (i, &(at, _, replacement)) in patches.iter().enumerate() {
        // SAFETY: the title call is still idle.
        if let Err(error) = unsafe {
            crate::host::mem::patch(at, replacement.len(), |bytes| {
                bytes.copy_from_slice(&replacement)
            })
        } {
            for &(site, original, _) in patches[..=i].iter().rev() {
                // SAFETY: restoring checked instructions in the idle image.
                if let Err(restore) = unsafe {
                    crate::host::mem::patch(site, original.len(), |bytes| {
                        bytes.copy_from_slice(&original)
                    })
                } {
                    crate::log::error!(site, %restore, "could not restore a title call");
                }
            }
            return Err(error);
        }
    }
    Ok(())
}
