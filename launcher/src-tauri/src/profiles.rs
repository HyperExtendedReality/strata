//! Multi-Player Profiles (Up to 4 Players with Isolated Saves & Settings, Item 88).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_PLAYER_PROFILES: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlayerProfile {
    pub slot: u8, // 1..=4
    pub name: String,
    pub saves_dir: String,
    pub settings_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStore {
    pub active_slot: u8,
    pub profiles: Vec<PlayerProfile>,
}

impl ProfileStore {
    pub fn default_for_root(root: &Path) -> Self {
        let p1 = make_profile(root, 1, "Player 1");
        Self {
            active_slot: 1,
            profiles: vec![p1],
        }
    }

    pub fn load_or_init(root: &Path) -> Result<Self, String> {
        let path = root.join("profiles.json");
        if !path.exists() {
            let store = Self::default_for_root(root);
            store.save(root)?;
            return Ok(store);
        }
        let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    }

    pub fn save(&self, root: &Path) -> Result<(), String> {
        fs::create_dir_all(root).map_err(|e| e.to_string())?;
        let body = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(root.join("profiles.json"), body).map_err(|e| e.to_string())
    }

    pub fn add_profile(&mut self, root: &Path, name: &str) -> Result<PlayerProfile, String> {
        if self.profiles.len() >= MAX_PLAYER_PROFILES {
            return Err(format!(
                "maximum of {MAX_PLAYER_PROFILES} player profiles reached"
            ));
        }
        let next_slot = (1..=MAX_PLAYER_PROFILES as u8)
            .find(|s| !self.profiles.iter().any(|p| p.slot == *s))
            .ok_or("no free profile slots")?;
        let profile = make_profile(root, next_slot, name);
        fs::create_dir_all(&profile.saves_dir).map_err(|e| e.to_string())?;
        self.profiles.push(profile.clone());
        self.save(root)?;
        Ok(profile)
    }

    pub fn switch_active(&mut self, root: &Path, slot: u8) -> Result<PlayerProfile, String> {
        let found = self
            .profiles
            .iter()
            .find(|p| p.slot == slot)
            .cloned()
            .ok_or_else(|| format!("profile slot {slot} does not exist"))?;
        self.active_slot = slot;
        self.save(root)?;
        Ok(found)
    }
}

fn make_profile(root: &Path, slot: u8, name: &str) -> PlayerProfile {
    let base: PathBuf = root.join("profiles").join(format!("player-{slot}"));
    PlayerProfile {
        slot,
        name: name.trim().to_string(),
        saves_dir: base.join("saves").to_string_lossy().to_string(),
        settings_path: base.join("settings.json").to_string_lossy().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_store_supports_up_to_four_isolated_players() {
        let root = std::env::temp_dir().join("strata_profiles_test");
        let _ = fs::remove_dir_all(&root);
        let mut store = ProfileStore::load_or_init(&root).unwrap();
        assert_eq!(store.profiles.len(), 1);

        store.add_profile(&root, "Player 2").unwrap();
        store.add_profile(&root, "Player 3").unwrap();
        store.add_profile(&root, "Player 4").unwrap();
        assert!(store.add_profile(&root, "Player 5").is_err());

        let active = store.switch_active(&root, 3).unwrap();
        assert_eq!(active.slot, 3);
        assert!(active.saves_dir.contains("player-3"));
        let _ = fs::remove_dir_all(&root);
    }
}
