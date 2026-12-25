//! Finds single black frames (`STRATA_BLACK_WATCH=0` turns it off). Each
//! Present records a copy of a few rows of the shown frame and of each plane,
//! and of the title's exposure texels, into cached memory. A later Present
//! reads what the card has finished: the CPU never waits for it.

use std::collections::VecDeque;

use ash::vk;

use crate::images::GpuImage;
use crate::runner::{BdaBuffer, ComputeRunner};

/// Rows copied from each image.
const ROWS: u32 = 16;
/// The longest run of black frames that is not the title's own cut.
const SHORT: usize = 2;

struct Shot {
    buf: BdaBuffer,
    /// Submissions below this hold the copy (`None`: not sent yet).
    mark: Option<u64>,
    /// Offset, width and format of each image's rows; the frame first.
    images: Vec<(u64, u32, vk::Format)>,
    /// The title's address and offset of each exposure texel.
    exposure: Vec<(u64, u64)>,
    note: String,
    frame: u64,
}

/// What a finished shot held.
struct Seen {
    frame: u64,
    text: String,
}

#[derive(Default)]
pub struct BlackWatch {
    pending: VecDeque<Shot>,
    free: Vec<BdaBuffer>,
    lit_before: Option<Seen>,
    dark: Vec<Seen>,
    /// The black run is too long to be the bug.
    cut: bool,
    last: [u64; 5],
    said: u32,
}

// SAFETY: used only by the presenting thread, behind its mutex.
unsafe impl Send for BlackWatch {}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_BLACK_WATCH").is_ok_and(|v| v.trim() == "0"))
}

/// The share of texels with a colour channel above 8 of 255, or `None` for a
/// format not read here.
fn lit(bytes: &[u8], format: vk::Format) -> Option<f32> {
    let (mut lit, mut all) = (0u32, 0u32);
    for t in bytes.chunks_exact(4).step_by(4) {
        let top = match format {
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB => u32::from(t[0].max(t[1]).max(t[2])),
            vk::Format::A2B10G10R10_UNORM_PACK32 => {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                (v & 0x3ff).max(v >> 10 & 0x3ff).max(v >> 20 & 0x3ff) >> 2
            }
            _ => return None,
        };
        lit += u32::from(top > 8);
        all += 1;
    }
    (all > 0).then(|| lit as f32 / all as f32)
}

impl BlackWatch {
    /// Records this Present's copies into the thread's batch. `images` is the
    /// shown frame and then the planes; `exposure` the title's 1x1 RGBA32F
    /// images with their addresses; `counts` running totals of draws
    /// recorded, left out, failed, dropped (mesh) and dropped (indirect).
    pub fn record(
        &mut self,
        runner: &ComputeRunner,
        images: &[&GpuImage],
        exposure: &[(u64, &GpuImage)],
        frame: u64,
        counts: [u64; 5],
        note: String,
    ) {
        if !on() || !crate::batch::enabled() {
            return;
        }
        self.poll(runner);
        let delta: [u64; 5] = std::array::from_fn(|i| counts[i].saturating_sub(self.last[i]));
        self.last = counts;
        // The card is behind: leave this frame out rather than wait.
        if self.pending.len() >= 6 {
            return;
        }
        let mut size = 0u64;
        let mut at = Vec::new();
        for image in images {
            at.push((size, image.width, image.format));
            size += u64::from(image.width) * u64::from(ROWS) * 4;
        }
        let mut exposure_at = Vec::new();
        for &(address, _) in exposure {
            size = size.next_multiple_of(16);
            exposure_at.push((address, size));
            size += 16;
        }
        let buf = match self.free.iter().position(|b| b.size >= size) {
            Some(i) => self.free.swap_remove(i),
            None => match runner.alloc_readback_buffer(size) {
                Ok(b) => b,
                Err(_) => return,
            },
        };
        let row = |offset: u64, x: u32, y: u32, width: u32| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height: 1,
                    depth: 1,
                })
        };
        runner.open_persistent_batch();
        let copied = runner.deferrable(|| {
            runner.one_shot(|dev, cmd| unsafe {
                let before = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&before),
                );
                for (image, &(offset, width, format)) in images.iter().zip(&at) {
                    // Other formats have other texel sizes.
                    if lit(&[0; 4], format).is_none() {
                        continue;
                    }
                    let regions: Vec<_> = (0..ROWS)
                        .map(|i| {
                            let y = (u64::from(image.height) * u64::from(2 * i + 1)
                                / u64::from(2 * ROWS)) as u32;
                            row(offset + u64::from(i * width * 4), 0, y, width)
                        })
                        .collect();
                    dev.cmd_copy_image_to_buffer(
                        cmd,
                        image.image,
                        vk::ImageLayout::GENERAL,
                        buf.buffer,
                        &regions,
                    );
                }
                for (&(_, image), &(_, offset)) in exposure.iter().zip(&exposure_at) {
                    dev.cmd_copy_image_to_buffer(
                        cmd,
                        image.image,
                        vk::ImageLayout::GENERAL,
                        buf.buffer,
                        &[row(offset, 0, 0, 1)],
                    );
                }
                let after = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&after),
                );
            })
        });
        if copied.is_err() {
            return;
        }
        self.pending.push_back(Shot {
            buf,
            mark: None,
            images: at,
            exposure: exposure_at,
            note: format!(
                "{note}; draws recorded/left out/failed/mesh dropped/indirect dropped {delta:?}"
            ),
            frame,
        });
    }

    /// The batch holding the last copies has been submitted.
    pub fn sent(&mut self, runner: &ComputeRunner) {
        let mark = runner.submission_mark();
        for shot in &mut self.pending {
            shot.mark.get_or_insert(mark);
        }
    }

    fn poll(&mut self, runner: &ComputeRunner) {
        while self
            .pending
            .front()
            .and_then(|s| s.mark)
            .is_some_and(|m| runner.submissions_done_before(m))
        {
            let Some(shot) = self.pending.pop_front() else {
                return;
            };
            self.judge(&shot);
            self.free.push(shot.buf);
        }
    }

    fn judge(&mut self, shot: &Shot) {
        // SAFETY: a mapped buffer the card has finished writing.
        let bytes = unsafe { shot.buf.as_slice::<u8>(shot.buf.size as usize) };
        let shares: Vec<Option<f32>> = shot
            .images
            .iter()
            .map(|&(offset, width, format)| {
                let len = width as usize * ROWS as usize * 4;
                lit(&bytes[offset as usize..][..len], format)
            })
            .collect();
        let exposure: Vec<String> = shot
            .exposure
            .iter()
            .map(|&(address, offset)| {
                let v: [f32; 4] = std::array::from_fn(|i| {
                    let p = offset as usize + i * 4;
                    f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]])
                });
                format!("{address:#x} = {v:?}")
            })
            .collect();
        let Some(Some(frame_lit)) = shares.first().copied() else {
            return;
        };
        let seen = Seen {
            frame: shot.frame,
            text: format!(
                "#{} lit frame then planes {shares:.3?}; exposure [{}]; {}",
                shot.frame,
                exposure.join(", "),
                shot.note
            ),
        };
        // How bright the title takes the scene to be, every few seconds.
        if shot.frame.is_multiple_of(16) && !shot.exposure.is_empty() {
            eprintln!("[strata-gpu] exposure at {}", seen.text);
        }
        if frame_lit < 0.005 {
            if self.dark.len() < SHORT && !self.cut {
                self.dark.push(seen);
            } else {
                self.dark.clear();
                self.cut = true;
            }
            return;
        }
        let dark = std::mem::take(&mut self.dark);
        self.cut = false;
        if frame_lit > 0.2
            && !dark.is_empty()
            && self.said < 40
            && let Some(before) = &self.lit_before
            // A frame left out above would make the run look shorter.
            && dark[0].frame == before.frame + 1
            && dark[dark.len() - 1].frame + 1 == seen.frame
        {
            self.said += 1;
            eprintln!("[strata-gpu] black blink: before {}", before.text);
            for d in &dark {
                eprintln!("[strata-gpu] black blink: BLACK {}", d.text);
            }
            eprintln!("[strata-gpu] black blink: after {}", seen.text);
        }
        self.lit_before = (frame_lit > 0.2).then_some(seen);
    }
}
