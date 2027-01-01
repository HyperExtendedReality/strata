//! Installation of the fixes. Each is on its own: all its rows are compared
//! with the image and every address resolved before its first write, and one
//! that does not fit is left out (and taken back) without touching the rest.
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicUsize, Ordering::Release};

use super::sites::SITES;
use super::title_lock::TitleLock;
use super::{
    Fix, WEATHER_UPDATE, broken_halves, detail, drop_fade, empty_request, exposure, file_type,
    first_move, fog, frame_pool, full_reflections, half_placed, lamp_maps, light_cache,
    missing_part, model_key, photo_flash, rain, reflections, reset_pass, rope_step, save_wait,
    script_end, unsubscribe, view_edges, water_step, weather,
};
use crate::Result;
use crate::detour::{call_site, call_stub, detour, far_jump, jump_stub, patch};

/// What a row is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// `to` is written over the bytes.
    Patch { to: &'static [u8] },
    /// A function whose entry goes to our hook.
    Detour,
    /// A direct call to `target` that goes to our hook.
    Call { target: usize },
    /// Instructions replaced by a jump to a stub of ours that does their work.
    Stub,
    /// Compared only: an instruction whose operand is `target`.
    Reaches { target: usize },
    /// Compared only: the first bytes of a function we call.
    Entry,
}

impl Form {
    pub fn writes(&self) -> bool {
        !matches!(self, Form::Reaches { .. } | Form::Entry)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Site {
    pub name: &'static str,
    pub fixes: &'static [Fix],
    pub rva: usize,
    pub bytes: &'static [u8],
    pub form: Form,
}

/// The address the 32-bit operand at `operand` of the instruction names,
/// `tail` bytes of it following the operand.
fn reached(rva: usize, bytes: &[u8], operand: usize, tail: usize) -> Option<usize> {
    let end = operand.checked_add(4)?;
    let displacement = i32::from_le_bytes(bytes.get(operand..end)?.try_into().ok()?);
    let next = rva.checked_add(bytes.len())?;
    (end.checked_add(tail)? == bytes.len())
        .then(|| next.checked_add_signed(displacement as isize))?
}

/// The rows in the image mapped at `base`.
#[derive(Clone, Copy)]
pub(super) struct Places {
    pub base: usize,
}

fn bad(name: &str) -> String {
    format!("the row {name} is not what the fix takes it for")
}

pub(super) fn site(name: &str) -> Result<&'static Site> {
    SITES
        .iter()
        .find(|site| site.name == name)
        .ok_or_else(|| bad(name))
}

impl Places {
    /// The address a row stands for: its target, or itself for a function.
    fn at(&self, name: &str) -> Result<usize> {
        let site = site(name)?;
        match site.form {
            Form::Call { target } | Form::Reaches { target } => Ok(self.base + target),
            Form::Entry => Ok(self.base + site.rva),
            Form::Patch { .. } | Form::Detour | Form::Stub => Err(bad(name)),
        }
    }

    fn weather(&self) -> Result<weather::At> {
        Ok(weather::At {
            on_mission: self.at("on_mission")?,
            preset_manager: self.at("preset_manager")?,
            override_type: self.at("override_type")?,
            forced_type: self.at("forced_type")?,
            frozen: self.at("frozen")?,
            transition_from: self.at("transition_from")?,
            over_type: self.at("over_type")?,
            release_pending: self.at("release_pending")?,
            hold_until: self.at("hold_until")?,
            active_set: self.at("active_set")?,
            active_cycle: self.at("active_cycle")?,
            sets: self.at("sets")?,
            set_count: self.at("set_count")?,
            day_patterns: self.at("day_patterns")?,
            day_pattern_count: self.at("day_pattern_count")?,
            clock: self.at("clock")?,
            hold_expired: self.at("hold_expired")?,
            release_weather: self.at("release_weather")?,
            set_season: self.at("set_season")?,
            flag_set: self.at("flag_set")?,
            lock: TitleLock {
                object: self.at("weather_lock")?,
                take: self.at("weather_lock_take")?,
                give: self.at("unlock")?,
            },
        })
    }

    fn rain(&self) -> Result<rain::At> {
        Ok(rain::At {
            on_mission: self.at("on_mission")?,
            preset_manager: self.at("preset_manager")?,
            override_type: self.at("override_type")?,
            forced_type: self.at("forced_type")?,
            type_count: self.at("type_count")?,
            types: self.at("types")?,
            prev_type: self.at("prev_type")?,
            next_type: self.at("next_type")?,
            interp: self.at("interp")?,
            rain_level: self.at("rain_level")?,
        })
    }

    fn full_reflections(&self) -> Result<full_reflections::At> {
        Ok(full_reflections::At {
            halved: self.at("reflections_halved")?,
            half: [
                self.at("reflection_half_first")?,
                self.at("reflection_half_second")?,
            ],
            full: [
                self.at("reflection_full_first")?,
                self.at("reflection_full_second")?,
            ],
            groups: self.same("reflection_filter_groups", "reflection_water_groups")?,
        })
    }

    /// What both rows name.
    fn same(&self, first: &str, second: &str) -> Result<usize> {
        let at = self.at(first)?;
        if self.at(second)? == at {
            Ok(at)
        } else {
            Err(bad(second))
        }
    }

    /// The stub of one of the two unsubscribes: it goes on behind the bytes
    /// it replaces, or to the function's end.
    fn unsubscribe(&self, name: &str) -> Result<Vec<u8>> {
        let site = site(name)?;
        let count = *site.bytes.get(3).ok_or_else(|| bad(name))?;
        let walk = self.base + site.rva + site.bytes.len();
        Ok(unsubscribe::stub(
            count,
            walk,
            self.at(&format!("{name}_end"))?,
        ))
    }

    /// The frame counter both reads of the save wait name.
    fn save_wait(&self) -> Result<usize> {
        let counter = |name: &str| {
            let site = site(name)?;
            reached(site.rva, site.bytes, 2, 0).ok_or_else(|| bad(name))
        };
        let named = counter("save_wait_begin")?;
        if counter("save_wait_over")? == named {
            Ok(self.base + named)
        } else {
            Err(bad("save_wait_over"))
        }
    }

    /// The stub of the empty request: it goes on behind the bytes it replaces,
    /// or to the loop's look at the request.
    fn empty_request(&self) -> Result<Vec<u8>> {
        let site = site("empty_request")?;
        Ok(empty_request::stub(
            self.base + site.rva + site.bytes.len(),
            self.at("empty_request_again")?,
        ))
    }

    /// The 32-bit operand of our own first instruction of `patch`, `len` bytes
    /// long with `tail` behind the operand, names what the row `named` does.
    fn patch_names(
        &self,
        patch: &str,
        len: usize,
        operand: usize,
        tail: usize,
        named: &str,
    ) -> Result<()> {
        let site = site(patch)?;
        let Form::Patch { to } = site.form else {
            return Err(bad(patch));
        };
        let ours = to
            .get(..len)
            .and_then(|first| reached(site.rva, first, operand, tail));
        if ours.map(|ours| self.base + ours) == Some(self.at(named)?) {
            Ok(())
        } else {
            Err(bad(patch))
        }
    }

    /// Gives the hooks of `fix` the addresses they use.
    pub fn ready(&self, fix: Fix) -> Result<()> {
        let store = |slot: &AtomicUsize, address: usize| slot.store(address, Release);
        macro_rules! once {
            ($cell:expr, $value:expr) => {
                $cell
                    .set($value)
                    .map_err(|_| "the fix was installed before".to_string())?
            };
        }
        match fix {
            Fix::RainFog => store(&fog::GETTER, self.same("fog_top_read", "fog_bottom_read")?),
            Fix::EarlyStart => once!(frame_pool::WORDS, self.at("pool_words")?),
            Fix::MenuIdle => store(&file_type::SEARCH, self.at("file_type_search")?),
            Fix::ReflectionReset => once!(
                reflections::AT,
                reflections::At {
                    buffers: [
                        self.at("reflections_first_buffers")?,
                        self.at("reflections_second_buffers")?,
                    ],
                    views: [
                        self.at("reflections_first_views")?,
                        self.at("reflections_second_views")?,
                    ],
                }
            ),
            Fix::ExposureWait => once!(
                exposure::AT,
                exposure::At {
                    dispatch: self.same("histogram_count", "histogram_average")?,
                    request: self.at("state_request")?,
                    views: [self.at("histogram_view")?, self.at("histogram_depth_view")?],
                    followed: self.at("followed_resources")?,
                }
            ),
            Fix::DetailPoints => once!(detail::CAMERAS, self.at("detail_cameras")?),
            Fix::BrokenHalves => store(&broken_halves::BONE, self.at("broken_half_bone")?),
            Fix::MissingPart => once!(
                missing_part::AT,
                missing_part::At {
                    part: self.at("part_lookup")?,
                    request: self.at("part_request")?,
                    maker: self.at("part_maker")?,
                }
            ),
            Fix::ResetPass => once!(
                reset_pass::AT,
                [self.at("reset_pass_target")?, self.at("reset_pass_effect")?]
            ),
            Fix::ScriptEnd => {
                store(&script_end::CALLBACKS, self.at("script_callbacks")?);
                store(&script_end::COLLECT, self.at("script_collect")?);
            }
            Fix::SaveWait => store(&save_wait::COUNTER, self.save_wait()?),
            Fix::NoModelKey => store(&model_key::KNOWN, self.at("no_model_key")?),
            Fix::PhotoFlash => {
                // The pass reads the white it lays over the picture where our
                // hook does.
                let read_at = site("photo_white")?.bytes.get(4..);
                if read_at != Some(&photo_flash::ALPHA.to_le_bytes()) {
                    return Err(bad("photo_white"));
                }
                store(&photo_flash::COPY, self.at("photo_copy")?);
                store(&photo_flash::STEP, self.at("photo_step")?);
            }
            Fix::FullReflections => once!(full_reflections::AT, self.full_reflections()?),
            Fix::SharedLampMaps => once!(
                lamp_maps::AT,
                lamp_maps::At {
                    count: self.same("lamp_map_count", "lamp_map_extra_count")?,
                    maps: self.at("lamp_map_tiers")?,
                }
            ),
            // The last step of the maker the call goes to is the one compared
            // as an entry.
            Fix::HalfPlaced => once!(
                half_placed::AT,
                half_placed::At {
                    pool: self.at("half_placed_pool")?,
                    store: self.same("half_placed_ready", "half_placed_store")?,
                }
            ),
            Fix::WaterStep => once!(
                water_step::AT,
                water_step::At {
                    constants: self.at("water_constants")?,
                    passes: self.at("water_passes")?,
                    before: self.at("water_before")?,
                    most: self.at("water_most_passes")?,
                    time: self.at("frame_seconds")?,
                }
            ),
            Fix::LightCache => {
                // The request goes one byte behind where the title put it.
                self.patch_names("light_cache_asked", 7, 2, 1, "light_cache_loading")?;
                once!(
                    light_cache::AT,
                    light_cache::At {
                        make: self.at("light_cache_make")?,
                        row: self.at("light_cache_row")?,
                        counts: [
                            self.at("light_cache_first")?,
                            self.at("light_cache_second")?,
                        ],
                    }
                );
            }
            Fix::DropFade => once!(
                drop_fade::AT,
                drop_fade::At {
                    copy: self.at("drop_constants")?,
                    time: self.at("frame_seconds")?,
                }
            ),
            Fix::Weather => once!(weather::AT, self.weather()?),
            Fix::DryRain => once!(rain::AT, self.rain()?),
            Fix::HairSunShadow => self.patch_names("hair_box_flag", 7, 3, 0, "sun_shadows")?,
            Fix::ShadowEffect => {
                self.patch_names("shadow_effect", 7, 3, 0, "shadow_effect_now")?;
            }
            Fix::ResetOrder => self.patch_names("reset_second_test", 10, 6, 0, "reset_byte")?,
            _ => {}
        }
        Ok(())
    }

    /// Writes one row.
    ///
    /// # Safety
    /// The row's bytes are in the image mapped at `base`, whose code does not
    /// run yet.
    unsafe fn write(&self, site: &Site) -> Result<()> {
        let at = self.base + site.rva;
        let old = site.bytes;
        macro_rules! address {
            ($hook:path) => {
                $hook as *const () as usize
            };
        }
        // SAFETY: by this function's contract. The detoured windows are whole
        // instructions without a relative operand, the hooks have the
        // functions' signatures.
        let written = unsafe {
            match (site.form, site.name) {
                (Form::Patch { to }, _) => patch(at, old, to),
                (Form::Call { .. }, name) => {
                    let hook = match name {
                        "fog_top_read" | "fog_bottom_read" => address!(fog::range_owner),
                        "top_pool_wait" | "bottom_pool_wait" => address!(frame_pool::word),
                        "file_type_search" => address!(file_type::plain),
                        "histogram_count" | "histogram_average" => address!(exposure::dispatch),
                        "script_collect" => address!(script_end::collect),
                        "broken_half_bone" => address!(broken_halves::bone),
                        "half_placed_ready" => address!(half_placed::ready),
                        "no_model_key" => address!(model_key::known),
                        "photo_copy" => address!(photo_flash::copy),
                        "reflection_filter_groups" | "reflection_water_groups" => {
                            address!(full_reflections::groups)
                        }
                        "lamp_map_count" | "lamp_map_extra_count" => address!(lamp_maps::count),
                        "drop_constants" => address!(drop_fade::copy),
                        "water_constants" => address!(water_step::constants),
                        "water_passes" => address!(water_step::passes),
                        "water_before" => address!(water_step::before),
                        "light_cache_make" => address!(light_cache::make),
                        _ => return Err(bad(name)),
                    };
                    call_site(at, old.try_into().map_err(|_| bad(name))?, hook)
                }
                (Form::Detour, name) => {
                    let (hook, original) = match name {
                        "fog_prepare" => (address!(fog::prepare), &fog::PREPARE),
                        "reflections_destroy" => {
                            (address!(reflections::destroy), &reflections::DESTROY)
                        }
                        "weather_update" => (address!(super::weather_update), &WEATHER_UPDATE),
                        "detail_points_reader" => (address!(detail::update), &detail::READER),
                        "deadly_hit" => (address!(missing_part::hit), &missing_part::HIT),
                        "later_hit" => (address!(missing_part::later), &missing_part::LATER),
                        "reset_pass" => (address!(reset_pass::states), &reset_pass::STATES),
                        "rope_step" => (address!(rope_step::step), &rope_step::STEP),
                        _ => return Err(bad(name)),
                    };
                    detour(at, old, &[], hook, original)
                }
                (Form::Stub, name) => match name {
                    "unsubscribe_first" | "unsubscribe_second" => {
                        jump_stub(at, old, &self.unsubscribe(name)?)
                    }
                    "view_corner" => jump_stub(at, old, &far_jump(address!(view_edges::corner))),
                    "empty_request" => jump_stub(at, old, &self.empty_request()?),
                    "reflection_filter_list" => call_stub(
                        at,
                        old,
                        &full_reflections::stub(address!(full_reflections::list)),
                    ),
                    "first_move" => call_stub(at, old, &first_move::STUB),
                    _ => {
                        let hook = match name {
                            "save_wait_begin" | "save_wait_over" => address!(save_wait::ticks),
                            "rope_air_drag" => address!(rope_step::air),
                            "rope_wind_push" => address!(rope_step::wind),
                            "rope_water_drag" => address!(rope_step::water),
                            "rope_contact_rub" => address!(rope_step::contact),
                            "rope_age" => address!(rope_step::age),
                            _ => return Err(bad(name)),
                        };
                        call_stub(at, old, &far_jump(hook))
                    }
                },
                _ => return Err(bad(site.name)),
            }
        };
        written.map_err(|e| format!("{}: {e}", site.name))
    }

    /// Puts one fix in, or leaves the image as it was. `done` are the rows
    /// written for earlier fixes, some of which it can share.
    ///
    /// # Safety
    /// As [`install`].
    unsafe fn put(&self, fix: Fix, done: &mut Vec<&'static str>) -> Result<()> {
        let rows = || {
            SITES
                .iter()
                .filter(|site| site.fixes.contains(&fix) && !done.contains(&site.name))
        };
        for site in rows() {
            // SAFETY: a place of the mapped image.
            let now = unsafe {
                std::slice::from_raw_parts((self.base + site.rva) as *const u8, site.bytes.len())
            };
            if now != site.bytes {
                crate::bail!(
                    "{} (title+{:#x}) holds other code: {now:02x?}",
                    site.name,
                    site.rva
                );
            }
        }
        self.ready(fix)?;
        let writes: Vec<&'static Site> = rows().filter(|site| site.form.writes()).collect();
        for (index, site) in writes.iter().enumerate() {
            // SAFETY: bytes just compared with the image, none of whose code
            // runs yet.
            if let Err(why) = unsafe { self.write(site) } {
                for site in writes[..index].iter().rev() {
                    // SAFETY: a row this function wrote, put back.
                    unsafe { restore(self.base + site.rva, site.bytes) };
                }
                return Err(why);
            }
        }
        done.extend(writes.iter().map(|site| site.name));
        Ok(())
    }
}

/// Puts `old` back over the bytes written at `at`.
///
/// # Safety
/// `at` is a place written here, `old.len()` bytes of mapped code.
unsafe fn restore(at: usize, old: &[u8]) {
    // SAFETY: by this function's contract.
    let written = unsafe { std::slice::from_raw_parts(at as *const u8, old.len()) }.to_vec();
    // SAFETY: the bytes just read, replaced by the row's own.
    let _ = unsafe { patch(at, &written, old) };
}

/// Puts the fixes in that are on.
///
/// # Safety
/// `base` is the mapped image of the build the rows are for (`hash`), and none
/// of its code has run.
pub(crate) unsafe fn install(hash: &str, base: usize) {
    if !hash.eq_ignore_ascii_case(crate::RETAIL_BUILD) {
        return;
    }
    let on: Vec<Fix> = Fix::ALL.into_iter().filter(|fix| fix.on()).collect();
    // SAFETY: by this function's contract.
    unsafe { install_these(base, &on) };
}

/// As [`install`], for the fixes named. Answers with those put in.
pub(super) unsafe fn install_these(base: usize, on: &[Fix]) -> Vec<Fix> {
    let (places, mut done, mut placed) = (Places { base }, Vec::new(), Vec::new());
    for &fix in on {
        if !SITES.iter().any(|site| site.fixes.contains(&fix)) {
            // One of the script fixes.
            continue;
        }
        // SAFETY: by this function's contract.
        match unsafe { places.put(fix, &mut done) } {
            Ok(()) => placed.push(fix),
            Err(why) => crate::log::warn!("title faults: {} left out: {why}", fix.switch()),
        }
    }
    if !placed.is_empty() {
        let names: Vec<&str> = placed
            .iter()
            .map(|fix| fix.switch().splitn(3, '_').last().unwrap_or_default())
            .collect();
        crate::log::info!(
            "title faults: {} fixes in: {}",
            names.len(),
            names.join(" ")
        );
    }
    placed
}
