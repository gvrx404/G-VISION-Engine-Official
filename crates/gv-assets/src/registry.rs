//! Portable asset IDs for project-relative paths.
use super::{AssetId, AssetRecord, AssetServer};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    path::{Component, Path, PathBuf},
};

const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRIES: usize = 100_000;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    version: u32,
    entries: Vec<Entry>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    id: AssetId,
    path: String,
}

fn reserved_component(part: &str) -> bool {
    let stem = part.split('.').next().unwrap_or("").to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && matches!(stem.as_bytes()[3], b'1'..=b'9'))
}

fn portable_path(path: &Path) -> Result<String, String> {
    let mut parts = Vec::new();
    parts.try_reserve_exact(path.components().count()).map_err(|_| "Unable to allocate asset path components")?;
    for component in path.components() {
        let Component::Normal(part) = component else { return Err("Expected a project-relative asset path".into()) };
        let part = part.to_str().ok_or("Asset paths must be UTF-8")?;
        if part.is_empty()
            || part.contains(['/', '\\', ':', '<', '>', '"', '|', '?', '*'])
            || part.chars().any(char::is_control)
            || part.ends_with(['.', ' '])
            || reserved_component(part)
        {
            return Err("Invalid asset path component".into());
        }
        parts.push(part);
    }
    if parts.is_empty() {
        return Err("Empty asset path".into());
    }
    let length = parts
        .iter()
        .try_fold(parts.len() - 1, |length, part| length.checked_add(part.len()))
        .ok_or("Asset path length overflow")?;
    let mut portable = String::new();
    portable.try_reserve_exact(length).map_err(|_| "Unable to allocate portable asset path")?;
    for (index, part) in parts.into_iter().enumerate() {
        if index > 0 {
            portable.push('/');
        }
        portable.push_str(part);
    }
    Ok(portable)
}

fn parse_path(path: &str) -> Result<PathBuf, String> {
    if path.split('/').any(|p| p.is_empty() || p == "." || p == ".." || p.contains(['\\', ':'])) {
        return Err("Invalid project-relative asset path".into());
    }
    let path = PathBuf::from(path);
    portable_path(&path)?;
    Ok(path)
}

fn folded_path(path: &str) -> Result<String, String> {
    let mut folded = String::new();
    folded.try_reserve_exact(path.len()).map_err(|_| "Unable to allocate folded asset path")?;
    folded.extend(path.chars().map(
        |character| {
            if character.is_ascii() {
                character.to_ascii_lowercase()
            } else {
                character
            }
        },
    ));
    Ok(folded)
}

impl AssetServer {
    /// Resolve a registered source path to a portable pack entry under a root.
    pub fn pack_entry_name(&self, id: AssetId, root: &Path) -> Result<String, String> {
        let record = self.records.get(&id).ok_or("Unknown asset ID")?;
        let relative = record.path.strip_prefix(root).map_err(|_| "Asset is outside the pack root")?;
        let name = portable_path(relative)?;
        if !crate::stream_pack::valid_name(&name) {
            return Err("Invalid pack entry name".into());
        }
        Ok(name)
    }

    /// Update the registered path after the caller moves an asset on disk.
    /// The ID is preserved. Invalid paths and collisions leave the registry unchanged.
    pub fn relocate(&mut self, id: AssetId, path: &Path) -> Result<(), String> {
        self.relocate_many(&[(id, path.to_owned())])
    }

    /// Relocate a batch of registered paths atomically, including path swaps.
    /// Files are moved by the caller. Asset IDs and dependency references stay stable.
    pub fn relocate_many(&mut self, moves: &[(AssetId, PathBuf)]) -> Result<(), String> {
        let mut ids = HashSet::new();
        ids.try_reserve(moves.len()).map_err(|_| "Unable to allocate asset relocation ID set")?;
        let mut planned = Vec::new();
        planned.try_reserve_exact(moves.len()).map_err(|_| "Unable to allocate asset relocation plan")?;
        for (id, path) in moves {
            if !ids.insert(*id) || !self.records.contains_key(id) {
                return Err("Duplicate or unknown asset ID".into());
            }
            let path = parse_path(&portable_path(path)?)?;
            planned.push((*id, path));
        }
        let mut paths = HashSet::new();
        paths
            .try_reserve(self.records.len().checked_add(planned.len()).ok_or("Asset path count overflow")?)
            .map_err(|_| "Unable to allocate asset relocation path set")?;
        for record in self.records.values().filter(|record| !ids.contains(&record.id)) {
            if let Ok(path) = portable_path(&record.path) {
                if !paths.insert(folded_path(&path)?) {
                    return Err("Asset paths differ only by ASCII case".into());
                }
            }
        }
        for (_, path) in &planned {
            if !paths.insert(folded_path(&portable_path(path)?)?) {
                return Err("Asset path is already registered".into());
            }
        }
        for (id, _) in &planned {
            let old = &self.records[id].path;
            self.by_path.remove(old);
        }
        for (id, path) in planned {
            let metadata = fs::metadata(&path).ok();
            let record = self.records.get_mut(&id).expect("validated asset ID");
            record.path = path.clone();
            record.modified = metadata.as_ref().and_then(|m| m.modified().ok());
            record.size = metadata.as_ref().map(|m| m.len());
            self.by_path.insert(path, id);
        }
        Ok(())
    }

    /// Serialize stable IDs and project-relative paths in deterministic order.
    pub fn registry_json(&self) -> Result<String, String> {
        if self.records.len() > MAX_ENTRIES {
            return Err("Asset registry exceeds entry limit".into());
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.records.len()).map_err(|_| "Unable to allocate asset registry entries")?;
        for record in self.records.values() {
            entries.push(Entry { id: record.id, path: portable_path(&record.path)? });
        }
        let mut paths = HashSet::new();
        paths.try_reserve(entries.len()).map_err(|_| "Unable to allocate asset registry path set")?;
        let mut estimated_bytes = 64usize;
        for entry in &entries {
            if !paths.insert(folded_path(&entry.path)?) {
                return Err("Asset paths differ only by ASCII case".into());
            }
            estimated_bytes = estimated_bytes
                .checked_add(96)
                .and_then(|bytes| bytes.checked_add(entry.path.len()))
                .ok_or("Asset registry size overflow")?;
            if estimated_bytes > MAX_BYTES {
                return Err("Asset registry exceeds size limit".into());
            }
        }
        entries.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        let json = serde_json::to_string_pretty(&Registry { version: 1, entries }).map_err(|e| e.to_string())?;
        if json.len() > MAX_BYTES {
            return Err("Asset registry exceeds size limit".into());
        }
        Ok(json)
    }

    /// Restore IDs without changing the process working directory. Paths are
    /// relative to the project root used by the caller.
    pub fn from_registry_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_BYTES {
            return Err("Asset registry exceeds size limit".into());
        }
        let registry: Registry = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if registry.version != 1 || registry.entries.len() > MAX_ENTRIES {
            return Err("Unsupported or oversized asset registry".into());
        }
        let mut server = Self::default();
        let mut ids = HashSet::new();
        ids.try_reserve(registry.entries.len()).map_err(|_| "Unable to allocate asset registry ID set")?;
        let mut paths = HashSet::new();
        paths.try_reserve(registry.entries.len()).map_err(|_| "Unable to allocate asset registry path set")?;
        server.records.try_reserve(registry.entries.len()).map_err(|_| "Unable to allocate asset registry records")?;
        server.by_path.try_reserve(registry.entries.len()).map_err(|_| "Unable to allocate asset registry paths")?;
        for entry in registry.entries {
            let path = parse_path(&entry.path)?;
            if !ids.insert(entry.id) || !paths.insert(folded_path(&entry.path)?) || server.by_path.contains_key(&path) {
                return Err("Duplicate asset ID or path".into());
            }
            let metadata = fs::metadata(&path).ok();
            let record = AssetRecord {
                id: entry.id,
                path: path.clone(),
                modified: metadata.as_ref().and_then(|m| m.modified().ok()),
                size: metadata.as_ref().map(|m| m.len()),
            };
            server.by_path.insert(path, entry.id);
            server.records.insert(entry.id, record);
        }
        Ok(server)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_relocation_supports_swaps_and_rejects_partial_changes() {
        let mut server = AssetServer::default();
        let a = server.register("assets/a.glb");
        let b = server.register("assets/b.glb");
        let c = server.register("assets/c.glb");
        assert!(server
            .relocate_many(&[(a, PathBuf::from("assets/b.glb")), (b, PathBuf::from("assets/C.glb")),])
            .is_err());
        assert_eq!(server.id_for_path(Path::new("assets/a.glb")), Some(a));
        server.relocate_many(&[(a, PathBuf::from("assets/b.glb")), (b, PathBuf::from("assets/a.glb"))]).unwrap();
        assert_eq!(server.id_for_path(Path::new("assets/a.glb")), Some(b));
        assert_eq!(server.id_for_path(Path::new("assets/b.glb")), Some(a));
        assert_eq!(server.id_for_path(Path::new("assets/c.glb")), Some(c));
        assert!(server.relocate_many(&[(a, PathBuf::from("x")), (a, PathBuf::from("y"))]).is_err());
    }

    #[test]
    fn pack_names_are_relative_and_reject_outside_paths() {
        let mut server = AssetServer::default();
        let root = Path::new("assets");
        let id = server.register(root.join("models").join("rock.glb"));
        assert_eq!(server.pack_entry_name(id, root).unwrap(), "models/rock.glb");
        assert!(server.pack_entry_name(id, Path::new("other")).is_err());
    }

    #[test]
    fn portable_registry_rejects_reserved_names_and_case_collisions() {
        for path in ["assets/CON.txt", "assets/lpt9", "assets/a?.glb", "assets/a.glb"] {
            assert!(parse_path(path).is_err(), "{path:?}");
        }
        let mut server = AssetServer::default();
        server.register("assets/Tree.glb");
        server.register("assets/tree.glb");
        assert!(server.registry_json().is_err());
        let other = server.register("assets/other.glb");
        assert!(server.relocate(other, Path::new("assets/TREE.glb")).is_err());
        assert_eq!(server.id_for_path(Path::new("assets/other.glb")), Some(other));

        let first = AssetId(uuid::Uuid::from_u128(1));
        let second = AssetId(uuid::Uuid::from_u128(2));
        let json = serde_json::to_string(&Registry {
            version: 1,
            entries: vec![
                Entry { id: first, path: "assets/Tree.glb".into() },
                Entry { id: second, path: "assets/tree.glb".into() },
            ],
        })
        .unwrap();
        assert!(AssetServer::from_registry_json(&json).is_err());
    }

    #[test]
    fn registry_round_trips_ids_and_rejects_invalid_paths() {
        let mut server = AssetServer::default();
        let id = server.register("assets/meshes/tree.glb");
        let json = server.registry_json().unwrap();
        let mut restored = AssetServer::from_registry_json(&json).unwrap();
        assert_eq!(restored.register("assets/meshes/tree.glb"), id);
        assert_eq!(restored.registry_json().unwrap(), json);
        for path in ["../escape", "/absolute", "C:/absolute", "a//b", "a\\b"] {
            assert!(parse_path(path).is_err(), "{path}");
        }
        let mut duplicate: Registry = serde_json::from_str(&json).unwrap();
        duplicate.entries.push(Entry { id, path: "other.glb".into() });
        assert!(AssetServer::from_registry_json(&serde_json::to_string(&duplicate).unwrap()).is_err());
        assert!(AssetServer::from_registry_json(r#"{"version":2,"entries":[]}"#).is_err());
        let other = restored.register("assets/meshes/other.glb");
        assert!(restored.relocate(id, Path::new("assets/meshes/other.glb")).is_err());
        restored.relocate(id, Path::new("assets/meshes/forest/tree.glb")).unwrap();
        assert_eq!(restored.register("assets/meshes/forest/tree.glb"), id);
        assert_eq!(restored.register("assets/meshes/other.glb"), other);
    }
}
