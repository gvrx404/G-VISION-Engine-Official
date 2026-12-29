use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};
use uuid::Uuid;
pub mod animation_events;
pub mod async_pack;
pub mod gltf_animation;
pub mod gltf_file;
pub mod gltf_mesh;
pub mod gltf_reimport;
pub mod gltf_settings;
pub mod gltf_skeleton;
pub mod material_texture;
pub mod mesh;
pub mod mesh_asset;
pub mod mesh_loader;
pub mod pack;
pub mod registry;
pub mod stream_pack;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct AssetId(Uuid);

impl std::fmt::Display for AssetId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::str::FromStr for AssetId {
    type Err = uuid::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Uuid::parse_str(value).map(Self)
    }
}

#[derive(Debug, Clone)]
pub struct AssetRecord {
    pub id: AssetId,
    pub path: PathBuf,
    pub modified: Option<SystemTime>,
    pub size: Option<u64>,
}

#[derive(Default)]
pub struct AssetServer {
    records: HashMap<AssetId, AssetRecord>,
    by_path: HashMap<PathBuf, AssetId>,
}

impl AssetServer {
    pub fn register(&mut self, path: impl Into<PathBuf>) -> AssetId {
        let path = path.into();
        if let Some(id) = self.by_path.get(&path) {
            return *id;
        }
        let id = AssetId(Uuid::new_v4());
        let metadata = fs::metadata(&path).ok();
        let modified = metadata.as_ref().and_then(|m| m.modified().ok());
        let size = metadata.as_ref().map(|m| m.len());
        self.by_path.insert(path.clone(), id);
        self.records.insert(id, AssetRecord { id, path, modified, size });
        id
    }
    pub fn get(&self, id: AssetId) -> Option<&AssetRecord> {
        self.records.get(&id)
    }
    /// Look up an existing registration without creating an ID.
    pub fn id_for_path(&self, path: &Path) -> Option<AssetId> {
        self.by_path.get(path).copied()
    }

    /// Remove a registration without deleting its file.
    pub fn unregister(&mut self, id: AssetId) -> Option<AssetRecord> {
        let record = self.records.remove(&id)?;
        self.by_path.remove(&record.path);
        Some(record)
    }
    /// Scan registered files and include their transitive dependency consumers.
    pub fn scan_changes_with_dependents(&mut self, graph: &dependencies::DependencyGraph) -> Vec<AssetId> {
        graph.affected_by(self.scan_changes())
    }

    /// Detect modification time, size and existence changes in path order.
    pub fn scan_changes(&mut self) -> Vec<AssetId> {
        let mut requested = Vec::new();
        if requested.try_reserve_exact(self.records.len()).is_err() {
            return Vec::new();
        }
        requested.extend(self.records.keys().copied());
        self.scan_requested(requested)
    }

    /// Scan only the requested assets. Other records retain their previous
    /// metadata until they are scanned. Unknown and duplicate IDs are ignored.
    pub fn scan_changes_for(&mut self, ids: impl IntoIterator<Item = AssetId>) -> Vec<AssetId> {
        let mut requested = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for id in ids {
            if seen.contains(&id) {
                continue;
            }
            if seen.try_reserve(1).is_err() {
                return Vec::new();
            }
            if requested.try_reserve(1).is_err() {
                return Vec::new();
            }
            seen.insert(id);
            requested.push(id);
        }
        self.scan_requested(requested)
    }

    fn scan_requested(&mut self, requested: Vec<AssetId>) -> Vec<AssetId> {
        let mut changed = Vec::new();
        if changed.try_reserve_exact(requested.len()).is_err() {
            return Vec::new();
        }
        for id in requested {
            let Some(record) = self.records.get_mut(&id) else { continue };
            let metadata = fs::metadata(Path::new(&record.path)).ok();
            let modified = metadata.as_ref().and_then(|m| m.modified().ok());
            let size = metadata.as_ref().map(|m| m.len());
            if (modified, size) != (record.modified, record.size) {
                record.modified = modified;
                record.size = size;
                changed.push(record.id);
            }
        }
        changed.sort_unstable_by(|a, b| self.records[a].path.cmp(&self.records[b].path));
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unregister_removes_both_indexes_without_creating_a_file() {
        let path = Path::new("assets/meshes").join(format!("{}.glb", Uuid::new_v4()));
        let mut server = AssetServer::default();
        assert_eq!(server.id_for_path(&path), None);
        let id = server.register(&path);
        assert_eq!(server.id_for_path(&path), Some(id));
        assert_eq!(server.unregister(id).unwrap().path, path);
        assert!(server.get(id).is_none());
        assert_eq!(server.id_for_path(&path), None);
        assert!(server.unregister(id).is_none());
        assert_ne!(server.register(&path), id);
    }

    #[test]
    fn scoped_scans_leave_other_changes_pending() {
        let dir = std::env::temp_dir().join(format!("gv-scoped-{}", Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let mut server = AssetServer::default();
        let a = server.register(dir.join("a"));
        let b = server.register(dir.join("b"));
        fs::write(dir.join("a"), b"a").unwrap();
        fs::write(dir.join("b"), b"b").unwrap();
        assert_eq!(server.scan_changes_for([a, a]), [a]);
        assert_eq!(server.scan_changes(), [b]);
        fs::remove_file(dir.join("a")).unwrap();
        fs::remove_file(dir.join("b")).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn scans_creation_size_and_removal_in_path_order() {
        let dir = std::env::temp_dir().join(format!("gv-assets-{}", Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let a = dir.join("a");
        let b = dir.join("b");
        let mut server = AssetServer::default();
        let b_id = server.register(&b);
        let a_id = server.register(&a);
        fs::write(&a, b"a").unwrap();
        fs::write(&b, b"b").unwrap();
        assert_eq!(server.scan_changes(), [a_id, b_id]);
        assert!(server.scan_changes().is_empty());
        fs::write(&a, b"longer").unwrap();
        fs::remove_file(&b).unwrap();
        assert_eq!(server.scan_changes(), [a_id, b_id]);
        assert_eq!(server.get(a_id).unwrap().size, Some(6));
        fs::remove_file(a).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}

pub mod dependencies;

pub mod cache;

pub mod reload;

pub mod cook;
