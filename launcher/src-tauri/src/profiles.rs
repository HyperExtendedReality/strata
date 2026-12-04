//! Multi-Player Profiles (Up to 4 Players with Isolated Saves & Settings, Item 88).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_PLAYER_PROFILES: usize = 4;
const STORE_FILE: &str = "profiles.json";
const BACKUP_FILE: &str = "profiles.json.bak";
const MAX_STORE_BYTES: u64 = 64 * 1024;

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

    /// Loads `profiles.json`, falling back to the last good `profiles.json.bak`
    /// when the primary copy is damaged or inconsistent. A damaged store with no
    /// usable backup is an error; it is never silently replaced by defaults.
    pub fn load_or_init(root: &Path) -> Result<Self, String> {
        let path = root.join(STORE_FILE);
        let backup = root.join(BACKUP_FILE);
        if !path.exists() && !backup.exists() {
            let store = Self::default_for_root(root);
            store.save(root)?;
            return Ok(store);
        }
        let primary = Self::read_valid(&path);
        match primary {
            Ok(store) => Ok(store),
            Err(primary_err) => match Self::read_valid(&backup) {
                Ok(store) => {
                    // Rewrite the primary from the backup so the next save
                    // does not rotate the damaged file into the backup slot.
                    store.write_primary(root)?;
                    Ok(store)
                }
                Err(backup_err) => Err(format!(
                    "profile store {} is unusable ({primary_err}) and its backup is unusable ({backup_err})",
                    path.display()
                )),
            },
        }
    }

    fn read_valid(path: &Path) -> Result<Self, String> {
        let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() > MAX_STORE_BYTES {
            return Err("not a regular file within the size limit".into());
        }
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let store: Self = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        store.validate()?;
        Ok(store)
    }

    /// Checks slot range, uniqueness, profile count and the active slot.
    pub fn validate(&self) -> Result<(), String> {
        if self.profiles.is_empty() || self.profiles.len() > MAX_PLAYER_PROFILES {
            return Err(format!("profile count {} out of range", self.profiles.len()));
        }
        let mut seen = [false; MAX_PLAYER_PROFILES + 1];
        for p in &self.profiles {
            let slot = usize::from(p.slot);
            if !(1..=MAX_PLAYER_PROFILES).contains(&slot) || std::mem::replace(&mut seen[slot], true)
            {
                return Err(format!("invalid or duplicate profile slot {}", p.slot));
            }
        }
        if !self.profiles.iter().any(|p| p.slot == self.active_slot) {
            return Err(format!("active slot {} has no profile", self.active_slot));
        }
        Ok(())
    }

    /// Saves atomically: the new store is written to a temporary file and
    /// flushed, the previous good store becomes `profiles.json.bak`, then the
    /// temporary file replaces `profiles.json`.
    pub fn save(&self, root: &Path) -> Result<(), String> {
        self.validate()?;
        let path = root.join(STORE_FILE);
        if Self::read_valid(&path).is_ok() {
            fs::copy(&path, root.join(BACKUP_FILE)).map_err(|e| e.to_string())?;
        }
        self.write_primary(root)
    }

    fn write_primary(&self, root: &Path) -> Result<(), String> {
        use std::io::Write;
        fs::create_dir_all(root).map_err(|e| e.to_string())?;
        let body = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let tmp = root.join(format!("{STORE_FILE}.{}.tmp", std::process::id()));
        let result = (|| {
            let mut file = fs::File::create(&tmp).map_err(|e| e.to_string())?;
            file.write_all(body.as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(|e| e.to_string())?;
            drop(file);
            fs::rename(&tmp, root.join(STORE_FILE)).map_err(|e| e.to_string())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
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

    fn temp_root(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "strata_profiles_test_{tag}_{}_{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn damaged_store_recovers_from_last_good_backup() {
        let root = temp_root("recover");
        let mut store = ProfileStore::load_or_init(&root).unwrap();
        store.add_profile(&root, "Player 2").unwrap();
        store.switch_active(&root, 2).unwrap();

        // Interrupted or corrupt write of the primary file.
        fs::write(root.join(STORE_FILE), b"{\"active_slot\": 2, \"profi").unwrap();
        let recovered = ProfileStore::load_or_init(&root).unwrap();
        assert_eq!(recovered.profiles.len(), 2);
        assert!(recovered.validate().is_ok());
        // The primary was repaired from the backup.
        assert!(ProfileStore::read_valid(&root.join(STORE_FILE)).is_ok());

        // Semantically invalid content is treated like corruption.
        let bad = ProfileStore {
            active_slot: 9,
            profiles: recovered.profiles.clone(),
        };
        assert!(bad.validate().is_err());
        assert!(bad.save(&root).is_err());
        fs::write(root.join(STORE_FILE), serde_json::to_string(&bad).unwrap()).unwrap();
        assert!(ProfileStore::load_or_init(&root).unwrap().validate().is_ok());

        // Both copies damaged: report an error instead of resetting profiles.
        fs::write(root.join(STORE_FILE), b"garbage").unwrap();
        fs::write(root.join(BACKUP_FILE), b"garbage").unwrap();
        let err = ProfileStore::load_or_init(&root).unwrap_err();
        assert!(err.contains("unusable"), "{err}");
        assert_eq!(fs::read(root.join(STORE_FILE)).unwrap(), b"garbage");

        let dup = ProfileStore {
            active_slot: 1,
            profiles: vec![make_profile(&root, 1, "a"), make_profile(&root, 1, "b")],
        };
        assert!(dup.validate().is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn profile_store_supports_up_to_four_isolated_players() {
        let root = temp_root("four");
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
