//! The fixes and their switches. GPL-3.0-or-later.

/// One fault of the title, and what its fix does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Fix {
    /// Ground fog no longer jumps for one frame in rain.
    RainFog,
    /// Several slow frames in a row do not end the game (cards short of memory).
    SlowFrames,
    /// Work that starts before its memory is set up waits for it, does not end the game.
    EarlyStart,
    /// A file that is not in the game's tables has no type, does not end the game (seen in the
    /// main menu).
    MenuIdle,
    /// Changing a setting with ray tracing at Ultra frees its reflection buffers once, not
    /// twice.
    ReflectionReset,
    /// The picture's brightness is measured after the last measure is cleared, not while
    /// (possible flicker).
    ExposureWait,
    /// A list of points of an object is cut to what the game has room to read (possible crash
    /// after a pause or at high fps).
    DetailPoints,
    /// When an object breaks in two, a part fixed to a piece that is gone is left behind, does
    /// not end the game.
    BrokenHalves,
    /// A deadly hit on something the game is just taking away is left out, does not end the
    /// game.
    MissingPart,
    /// Changing the picture's size or quality before the map is set up skips the map's part,
    /// does not end the game.
    ResetPass,
    /// When you load a save or leave, the scripts' last objects are cleared too (possible end
    /// of the game at that moment).
    ScriptEnd,
    /// Two threads can no longer clash over a list of listeners that is just being taken down
    /// (possible crash, rare).
    LateUnsubscribe,
    /// Saving, photos and screen captures wait three seconds for memory at any frame rate, not
    /// 100 frames (a save could fail at high fps).
    SaveWait,
    /// Indirect light set lower after Ultra gets its own coarser probe grid at once; it kept
    /// the one of Ultra until a restart (lower fps).
    ProbeGrid,
    /// A person's queue of shape tests ends when it is empty itself, not when all queues are
    /// (possible crash in crowds).
    ProbeQueues,
    /// Glass drawn after the water shows what is behind it, not black.
    UnderwaterGlass,
    /// Ray-traced sun shadows fall from hair also when the lamps' ray-traced shadows are off.
    HairSunShadow,
    /// After a change of settings the shadows are drawn with their new effect, not with the one
    /// just freed (possible crash).
    ShadowEffect,
    /// A script's request to a person ends when its event has just gone, does not end the game.
    EmptyRequest,
    /// An object that has no model is passed over when models are loaded, does not end the
    /// game.
    NoModelKey,
    /// With global illumination at Ultra, reflections are filtered over the whole picture, not
    /// a part of it, and those on water get their last pass (dots on metal and wet ground).
    FullReflections,
    /// With trees at High or Ultra, the flat stand-ins of far trees start where the full trees
    /// end; between the two there was nothing.
    TreeGap,
    /// A change of settings that makes the picture's memory again waits until no frame is being
    /// prepared (possible crash after a change in the menu).
    ResetOrder,
    /// Ropes fall and swing at the same speed at any frame rate; at 60 fps they went twice as
    /// fast, at 120 four times.
    RopeStep,
    /// With many lamps in view, two of them no longer draw their shadows into the same map (a
    /// lamp goes dark, or its shadow is gone or wrong).
    SharedLampMaps,
    /// When a script moves you elsewhere, the clearing of the world passes over what is only
    /// half placed in it (possible crash at that moment).
    HalfPlaced,
    /// The game's countdowns in milliseconds last as long at any frame rate; they ran about 4 %
    /// slow at 120 fps and 14 % at 144.
    SlowTimers,
    /// With more than 256 doors and windows near you, all of them are looked at; the game went
    /// over the first 256 again and again (possible freeze).
    ManyDoors,
    /// Objects at the very edge of the screen no longer go missing for a frame while the camera
    /// moves; the game put that edge a few pixels too far in, at times forty.
    ViewEdges,
    /// An object put in its place while the list of its parts is being made no longer reads a
    /// list that is not there yet (possible crash).
    PartList,
    /// The waves that people, cars and boats make in shallow water run at the same speed at any
    /// frame rate; at 60 fps they went up to twice as fast, at 120 up to four times. The foam
    /// behind them lasts as long as at 30 fps. The breakers of the sea are not part of it.
    WaterStep,
    /// The drops that rain leaves on wet cars, streets and people are there as long at any
    /// frame rate; at 60 fps they were gone in half the time, at 120 in a quarter.
    DropFade,
    /// A photo of the phone is taken once its white flash has faded, at any frame rate (above
    /// some 50 fps it kept a white veil).
    PhotoFlash,
    /// Indirect light set higher than Low without a restart also gets its far levels, and
    /// starts without what the memory held before.
    LightCache,
    /// With ray tracing, the shadow on a thing that has just appeared is smooth at once; it
    /// could stay grainy until the thing moved.
    FirstMove,
    /// Stunt jumps no longer stay off after one mission when you leave its car at the wrong
    /// moment.
    StuntJumps,
    /// Spoken lines that never came are heard, and a few no longer repeat without end.
    LostLines,
    /// In missions, orders meant for one person, car or lift no longer go to another.
    MissionMixups,
    /// The twin-stick arcade shooter also aims and fires straight up and down.
    MinigameControls,
    /// Random picks of a line, a place or a move also give the last one of their list.
    FullPicks,
    /// Trains run again after one mission, and a partner you call comes.
    StuckMoments,
    /// Going to sleep shows its other scene, the one with the alarm, half the time.
    SleepScene,
    /// Meditation takes both triggers pressed to nine tenths, not only fully.
    SoftTriggers,
    /// At one more hideout a general remark is heard half the time.
    HideoutRemark,
    /// In one mission the middle lift waits when you leave your companion in it, not the lift
    /// beside it.
    MiddleLift,
    /// In story talks a third mood can come also when the two leads are not on good terms.
    ThirdMood,
    /// A water level chosen at random can also be the normal one, not only low or high.
    WaterLevel,
    /// When the furniture of the safehouse is moved, the old set goes at once, not at the end
    /// of that step.
    MovedFurniture,
    /// The television goes on as soon as a phone call ends.
    TvCall,
    /// After eight missions the wanted level stops at five stars again, not at six.
    WantedLimit,
    /// At six hideouts the talk starts half the time; as shipped it never does.
    HideoutTalks,
    /// In one encounter the player is set against a second group too, not twice against the
    /// first.
    SecondGroup,
    /// In one encounter with cars the second and third person end by their own dispute, not the
    /// first one's.
    OwnDispute,
    /// Weather stuck by a script is let go and the season follows the story.
    Weather,
    /// Shows falling drops in rainy weather that has none (changes the look).
    DryRain,
    /// Button prompts, waits and reactions in missions take as long at a high frame rate as at
    /// 30 fps.
    ScriptTime,
    /// Some more waits and steps of scripts last as long at a high frame rate as at 30 fps.
    UnsureTiming,
    /// In one fight challenge each button prompt starts as easy as the first.
    TiringPrompt,
}

impl Fix {
    pub const ALL: [Fix; 58] = [
        Fix::RainFog,
        Fix::SlowFrames,
        Fix::EarlyStart,
        Fix::MenuIdle,
        Fix::ReflectionReset,
        Fix::ExposureWait,
        Fix::DetailPoints,
        Fix::BrokenHalves,
        Fix::MissingPart,
        Fix::ResetPass,
        Fix::ScriptEnd,
        Fix::LateUnsubscribe,
        Fix::SaveWait,
        Fix::ProbeGrid,
        Fix::ProbeQueues,
        Fix::UnderwaterGlass,
        Fix::HairSunShadow,
        Fix::ShadowEffect,
        Fix::EmptyRequest,
        Fix::NoModelKey,
        Fix::FullReflections,
        Fix::TreeGap,
        Fix::ResetOrder,
        Fix::RopeStep,
        Fix::SharedLampMaps,
        Fix::HalfPlaced,
        Fix::SlowTimers,
        Fix::ManyDoors,
        Fix::ViewEdges,
        Fix::PartList,
        Fix::WaterStep,
        Fix::DropFade,
        Fix::PhotoFlash,
        Fix::LightCache,
        Fix::FirstMove,
        Fix::StuntJumps,
        Fix::LostLines,
        Fix::MissionMixups,
        Fix::MinigameControls,
        Fix::FullPicks,
        Fix::StuckMoments,
        Fix::SleepScene,
        Fix::SoftTriggers,
        Fix::HideoutRemark,
        Fix::MiddleLift,
        Fix::ThirdMood,
        Fix::WaterLevel,
        Fix::MovedFurniture,
        Fix::TvCall,
        Fix::WantedLimit,
        Fix::HideoutTalks,
        Fix::SecondGroup,
        Fix::OwnDispute,
        Fix::Weather,
        Fix::DryRain,
        Fix::ScriptTime,
        Fix::UnsureTiming,
        Fix::TiringPrompt,
    ];

    /// Off unless asked for: not proven to be a mistake of the title, or, for
    /// the weather, kept in saves made while it is on.
    pub const OPT_IN: &[Fix] = &[
        Fix::SleepScene,
        Fix::SoftTriggers,
        Fix::HideoutRemark,
        Fix::MiddleLift,
        Fix::ThirdMood,
        Fix::WaterLevel,
        Fix::MovedFurniture,
        Fix::TvCall,
        Fix::WantedLimit,
        Fix::HideoutTalks,
        Fix::SecondGroup,
        Fix::OwnDispute,
        Fix::UnsureTiming,
        Fix::TiringPrompt,
        Fix::Weather,
        Fix::DropFade,
    ];

    pub const fn switch(self) -> &'static str {
        match self {
            Fix::RainFog => "STRATA_FIX_RAIN_FOG",
            Fix::SlowFrames => "STRATA_FIX_SLOW_FRAMES",
            Fix::EarlyStart => "STRATA_FIX_EARLY_START",
            Fix::MenuIdle => "STRATA_FIX_MENU_IDLE",
            Fix::ReflectionReset => "STRATA_FIX_REFLECTION_RESET",
            Fix::ExposureWait => "STRATA_FIX_EXPOSURE_WAIT",
            Fix::DetailPoints => "STRATA_FIX_DETAIL_POINTS",
            Fix::BrokenHalves => "STRATA_FIX_BROKEN_HALVES",
            Fix::MissingPart => "STRATA_FIX_MISSING_PART",
            Fix::ResetPass => "STRATA_FIX_RESET_PASS",
            Fix::ScriptEnd => "STRATA_FIX_SCRIPT_END",
            Fix::LateUnsubscribe => "STRATA_FIX_LATE_UNSUBSCRIBE",
            Fix::SaveWait => "STRATA_FIX_SAVE_WAIT",
            Fix::ProbeGrid => "STRATA_FIX_PROBE_GRID",
            Fix::ProbeQueues => "STRATA_FIX_PROBE_QUEUES",
            Fix::UnderwaterGlass => "STRATA_FIX_UNDERWATER_GLASS",
            Fix::HairSunShadow => "STRATA_FIX_HAIR_SUN_SHADOW",
            Fix::ShadowEffect => "STRATA_FIX_SHADOW_EFFECT",
            Fix::EmptyRequest => "STRATA_FIX_EMPTY_REQUEST",
            Fix::NoModelKey => "STRATA_FIX_NO_MODEL_KEY",
            Fix::FullReflections => "STRATA_FIX_FULL_REFLECTIONS",
            Fix::TreeGap => "STRATA_FIX_TREE_GAP",
            Fix::ResetOrder => "STRATA_FIX_RESET_ORDER",
            Fix::RopeStep => "STRATA_FIX_ROPE_STEP",
            Fix::SharedLampMaps => "STRATA_FIX_SHARED_LAMP_MAPS",
            Fix::HalfPlaced => "STRATA_FIX_HALF_PLACED",
            Fix::SlowTimers => "STRATA_FIX_SLOW_TIMERS",
            Fix::ManyDoors => "STRATA_FIX_MANY_DOORS",
            Fix::ViewEdges => "STRATA_FIX_VIEW_EDGES",
            Fix::PartList => "STRATA_FIX_PART_LIST",
            Fix::WaterStep => "STRATA_FIX_WATER_STEP",
            Fix::DropFade => "STRATA_FIX_DROP_FADE",
            Fix::PhotoFlash => "STRATA_FIX_PHOTO_FLASH",
            Fix::LightCache => "STRATA_FIX_LIGHT_CACHE",
            Fix::FirstMove => "STRATA_FIX_FIRST_MOVE",
            Fix::StuntJumps => "STRATA_FIX_STUNT_JUMPS",
            Fix::LostLines => "STRATA_FIX_LOST_LINES",
            Fix::MissionMixups => "STRATA_FIX_MISSION_MIXUPS",
            Fix::MinigameControls => "STRATA_FIX_MINIGAME_CONTROLS",
            Fix::FullPicks => "STRATA_FIX_FULL_PICKS",
            Fix::StuckMoments => "STRATA_FIX_STUCK_MOMENTS",
            Fix::SleepScene => "STRATA_FIX_SLEEP_SCENE",
            Fix::SoftTriggers => "STRATA_FIX_SOFT_TRIGGERS",
            Fix::HideoutRemark => "STRATA_FIX_HIDEOUT_REMARK",
            Fix::MiddleLift => "STRATA_FIX_MIDDLE_LIFT",
            Fix::ThirdMood => "STRATA_FIX_THIRD_MOOD",
            Fix::WaterLevel => "STRATA_FIX_WATER_LEVEL",
            Fix::MovedFurniture => "STRATA_FIX_MOVED_FURNITURE",
            Fix::TvCall => "STRATA_FIX_TV_CALL",
            Fix::WantedLimit => "STRATA_FIX_WANTED_LIMIT",
            Fix::HideoutTalks => "STRATA_FIX_HIDEOUT_TALKS",
            Fix::SecondGroup => "STRATA_FIX_SECOND_GROUP",
            Fix::OwnDispute => "STRATA_FIX_OWN_DISPUTE",
            Fix::Weather => "STRATA_FIX_WEATHER",
            Fix::DryRain => "STRATA_FIX_DRY_RAIN",
            Fix::ScriptTime => "STRATA_FIX_SCRIPT_TIME",
            Fix::UnsureTiming => "STRATA_FIX_UNSURE_TIMING",
            Fix::TiringPrompt => "STRATA_FIX_TIRING_PROMPT",
        }
    }

    /// The fix a row names: the switch without `STRATA_`, in small letters.
    pub fn named(key: &str) -> Option<Fix> {
        let name = |fix: &Fix| fix.switch().trim_start_matches("STRATA_");
        Fix::ALL
            .into_iter()
            .find(|fix| name(fix).to_lowercase() == key)
    }

    /// Whether the switch is set to on, or not set and the fix is on by itself.
    pub fn on(self) -> bool {
        match std::env::var(self.switch()) {
            Ok(v) => !matches!(v.trim(), "0" | "off" | "false" | "no" | ""),
            Err(_) => !Fix::OPT_IN.contains(&self),
        }
    }
}
