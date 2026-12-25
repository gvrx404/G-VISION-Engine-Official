//! Versioned settings for repeatable skinned glTF imports.
use serde::{Deserialize, Serialize};

const MAX_JSON_BYTES: usize = 64 * 1024;
const MAX_LEDGER_BYTES: usize = 16 * 1024 * 1024;

fn save_json(path: &std::path::Path, json: &str) -> Result<(), String> {
    use std::io::Write;
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let temp = parent.join(format!(".gv-settings-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp).map_err(|e| e.to_string())?;
    let result = file.write_all(json.as_bytes()).and_then(|()| file.sync_all());
    drop(file);
    let result = result.and_then(|()| std::fs::rename(&temp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result.map_err(|e| e.to_string())
}

fn load_json(path: &std::path::Path, limit: usize) -> Result<String, String> {
    use std::io::Read;
    let mut json = String::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(limit as u64 + 1)
        .read_to_string(&mut json)
        .map_err(|e| e.to_string())?;
    if json.len() > limit {
        return Err("JSON file exceeds size limit".into());
    }
    Ok(json)
}

/// SHA-256 of source bytes, named sidecars and import settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImportFingerprint(pub [u8; 32]);

/// Fingerprints of successfully published imports. Record a fingerprint only
/// after the cooked artifact has been written successfully.
#[derive(Default)]
pub struct ImportLedger {
    entries: std::collections::HashMap<crate::AssetId, ImportFingerprint>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LedgerFile {
    version: u32,
    entries: Vec<(crate::AssetId, ImportFingerprint)>,
}

impl ImportLedger {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        Self::from_json(&load_json(path, MAX_LEDGER_BYTES)?)
    }

    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        save_json(path, &self.to_json()?)
    }
    pub fn matches(&self, id: crate::AssetId, fingerprint: ImportFingerprint) -> bool {
        self.entries.get(&id) == Some(&fingerprint)
    }

    pub(crate) fn prepare_success(&mut self, id: crate::AssetId) -> Result<(), String> {
        if self.entries.contains_key(&id) {
            return Ok(());
        }
        if self.entries.len() >= 100_000 {
            return Err("Import ledger exceeds entry limit".into());
        }
        self.entries.try_reserve(1).map_err(|_| "Unable to grow import ledger".to_owned())
    }

    pub fn record_success(&mut self, id: crate::AssetId, fingerprint: ImportFingerprint) -> Result<(), String> {
        self.prepare_success(id)?;
        self.entries.insert(id, fingerprint);
        Ok(())
    }

    pub fn remove(&mut self, id: crate::AssetId) {
        self.entries.remove(&id);
    }

    pub fn to_json(&self) -> Result<String, String> {
        if self.entries.len() > 100_000 {
            return Err("Import ledger exceeds entry limit".into());
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.entries.len()).map_err(|_| "Unable to allocate import ledger entries")?;
        entries.extend(self.entries.iter().map(|(&id, &key)| (id, key)));
        entries.sort_unstable_by_key(|(id, _)| *id);
        let json = serde_json::to_string(&LedgerFile { version: 1, entries }).map_err(|e| e.to_string())?;
        if json.len() > MAX_LEDGER_BYTES {
            return Err("Import ledger exceeds size limit".into());
        }
        Ok(json)
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_LEDGER_BYTES {
            return Err("Import ledger exceeds size limit".into());
        }
        let file: LedgerFile = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if file.version != 1 || file.entries.len() > 100_000 {
            return Err("Unsupported import ledger".into());
        }
        let mut entries = std::collections::HashMap::new();
        entries.try_reserve(file.entries.len()).map_err(|_| "Unable to allocate import ledger map")?;
        for (id, fingerprint) in file.entries {
            if entries.insert(id, fingerprint).is_some() {
                return Err("Duplicate import ledger ID".into());
            }
        }
        Ok(Self { entries })
    }
}

/// A source snapshot and settings used for both fingerprinting and import.
pub struct PreparedSkinImport {
    source: Vec<u8>,
    settings: SkinImportSettings,
    fingerprint: ImportFingerprint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportOutcome {
    Reused,
    Published,
}

impl PreparedSkinImport {
    pub fn fingerprint(&self) -> ImportFingerprint {
        self.fingerprint
    }

    pub fn import(&self) -> Result<crate::gltf_animation::ImportedAnimatedPrimitive, String> {
        self.settings.import_source(&self.source)
    }

    /// A missing cooked artifact always requires an import, even if its
    /// fingerprint is recorded in the ledger.
    pub fn needs_import(&self, ledger: &ImportLedger, id: crate::AssetId, artifact_available: bool) -> bool {
        !artifact_available || !ledger.matches(id, self.fingerprint)
    }

    /// Return None when a matching cooked artifact can be reused.
    /// Publish the new artifact before recording success in the ledger.
    pub fn import_if_changed(
        &self,
        ledger: &ImportLedger,
        id: crate::AssetId,
        artifact_available: bool,
    ) -> Result<Option<crate::gltf_animation::ImportedAnimatedPrimitive>, String> {
        if self.needs_import(ledger, id, artifact_available) {
            self.import().map(Some)
        } else {
            Ok(None)
        }
    }

    /// Import and publish when required. A failed import or publication leaves
    /// the ledger unchanged. The publisher owns the cooked artifact format.
    pub fn publish_if_changed(
        &self,
        ledger: &mut ImportLedger,
        id: crate::AssetId,
        artifact_available: bool,
        publish: impl FnOnce(crate::gltf_animation::ImportedAnimatedPrimitive) -> Result<(), String>,
    ) -> Result<ImportOutcome, String> {
        if !self.needs_import(ledger, id, artifact_available) {
            return Ok(ImportOutcome::Reused);
        }
        let artifact = self.import()?;
        ledger.prepare_success(id)?;
        publish(artifact)?;
        ledger.record_success(id, self.fingerprint)?;
        Ok(ImportOutcome::Published)
    }
}

impl ImportFingerprint {
    pub fn hex(self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "indices", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClipSelection {
    All,
    Selected(Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkinImportSettings {
    version: u32,
    pub mesh: u32,
    pub primitive: u32,
    pub skin: u32,
    pub clips: ClipSelection,
}

impl SkinImportSettings {
    pub fn new(mesh: u32, primitive: u32, skin: u32, clips: ClipSelection) -> Result<Self, String> {
        let settings = Self { version: 1, mesh, primitive, skin, clips };
        settings.validate()?;
        Ok(settings)
    }

    fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err("Unsupported glTF import settings version".into());
        }
        if let ClipSelection::Selected(indices) = &self.clips {
            let unique: std::collections::HashSet<_> = indices.iter().collect();
            if indices.len() > 128 || unique.len() != indices.len() {
                return Err("Invalid glTF clip selection".into());
            }
        }
        Ok(())
    }

    fn canonicalized(&self) -> Self {
        let mut settings = self.clone();
        if let ClipSelection::Selected(indices) = &mut settings.clips {
            indices.sort_unstable();
        }
        settings
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string_pretty(&self.canonicalized()).map_err(|e| e.to_string())
    }

    /// Compute a repeatable cache key. Sidecar names are project-relative
    /// logical names, and their order does not affect the result.
    pub fn fingerprint(&self, source: &[u8], sidecars: &[(&str, &[u8])]) -> Result<ImportFingerprint, String> {
        use sha2::{Digest, Sha256};
        self.validate()?;
        let mut names = Vec::new();
        names.try_reserve_exact(sidecars.len()).map_err(|_| "Unable to allocate glTF sidecar fingerprint index")?;
        names.extend_from_slice(sidecars);
        names.sort_unstable_by_key(|(name, _)| *name);
        if names.iter().any(|(name, _)| name.is_empty()) || names.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err("Empty or duplicate glTF sidecar name".into());
        }
        let settings = self.canonicalized();
        let settings = serde_json::to_vec(&settings).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        hash.update(b"G-VISION glTF skin import v1");
        let mut field = |bytes: &[u8]| {
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        field(&settings);
        field(source);
        for (name, bytes) in names {
            field(name.as_bytes());
            field(bytes);
        }
        Ok(ImportFingerprint(hash.finalize().into()))
    }

    /// Fingerprint the same bounded, embedded source representation used by
    /// file imports. Changes to referenced buffers and images affect the key.
    pub fn fingerprint_file(&self, path: &std::path::Path) -> Result<ImportFingerprint, String> {
        let source = crate::gltf_file::read_gltf_file(path)?;
        self.fingerprint(&source, &[])
    }

    /// Capture the source and its sidecars once so the key describes the
    /// exact bytes subsequently imported.
    pub fn prepare_file(&self, path: &std::path::Path) -> Result<PreparedSkinImport, String> {
        self.validate()?;
        let source = crate::gltf_file::read_gltf_file(path)?;
        let fingerprint = self.fingerprint(&source, &[])?;
        Ok(PreparedSkinImport { source, settings: self.clone(), fingerprint })
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_JSON_BYTES {
            return Err("glTF import settings exceed size limit".into());
        }
        let settings: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        Self::from_json(&load_json(path, MAX_JSON_BYTES)?)
    }

    /// Write through a temporary file in the destination directory.
    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        save_json(path, &self.to_json()?)
    }

    /// Apply saved source indices to a local asset. Changed source files may
    /// require the caller to review the selection again.
    pub fn import_file(
        &self,
        path: &std::path::Path,
    ) -> Result<crate::gltf_animation::ImportedAnimatedPrimitive, String> {
        self.import_source(&crate::gltf_file::read_gltf_file(path)?)
    }

    pub fn import_source(&self, source: &[u8]) -> Result<crate::gltf_animation::ImportedAnimatedPrimitive, String> {
        self.validate()?;
        let (mesh, primitive, skin) = (self.mesh as usize, self.primitive as usize, self.skin as usize);
        match &self.clips {
            ClipSelection::All => crate::gltf_animation::import_animated_primitive(source, mesh, primitive, skin),
            ClipSelection::Selected(indices) => {
                let mut indices: Vec<_> = indices.iter().map(|&index| index as usize).collect();
                indices.sort_unstable();
                crate::gltf_animation::import_selected_primitive_clips(source, mesh, primitive, skin, &indices)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_tracks_successful_imports_and_round_trips() {
        let id = crate::AssetId(uuid::Uuid::new_v4());
        let settings = SkinImportSettings::new(0, 0, 0, ClipSelection::All).unwrap();
        let first = settings.fingerprint(b"first", &[]).unwrap();
        let changed = settings.fingerprint(b"changed", &[]).unwrap();
        let mut ledger = ImportLedger::default();
        assert!(!ledger.matches(id, first));
        ledger.record_success(id, first).unwrap();
        assert!(ledger.matches(id, first));
        assert!(!ledger.matches(id, changed));
        let mut restored = ImportLedger::from_json(&ledger.to_json().unwrap()).unwrap();
        assert!(restored.matches(id, first));
        let dir = std::env::temp_dir().join(format!("gv-ledger-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("ledger.json");
        ledger.save(&path).unwrap();
        assert!(ImportLedger::load(&path).unwrap().matches(id, first));
        restored.remove(id);
        assert!(!restored.matches(id, first));
        restored.save(&path).unwrap();
        assert!(!ImportLedger::load(&path).unwrap().matches(id, first));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn settings_round_trip_and_reject_invalid_selections() {
        let settings = SkinImportSettings::new(2, 1, 0, ClipSelection::Selected(vec![4, 7])).unwrap();
        assert_eq!(SkinImportSettings::from_json(&settings.to_json().unwrap()).unwrap(), settings);
        assert!(SkinImportSettings::new(0, 0, 0, ClipSelection::Selected(vec![2, 2])).is_err());
        assert!(SkinImportSettings::new(0, 0, 0, ClipSelection::Selected((0..129).collect())).is_err());
        assert!(SkinImportSettings::from_json(
            r#"{"version":2,"mesh":0,"primitive":0,"skin":0,"clips":{"mode":"all"}}"#
        )
        .is_err());
        assert!(SkinImportSettings::from_json(&" ".repeat(MAX_JSON_BYTES + 1)).is_err());
    }

    #[test]
    fn fingerprints_track_content_and_ignore_input_order() {
        let a = SkinImportSettings::new(0, 0, 0, ClipSelection::Selected(vec![2, 1])).unwrap();
        let b = SkinImportSettings::new(0, 0, 0, ClipSelection::Selected(vec![1, 2])).unwrap();
        let first = a.fingerprint(b"model", &[("a.bin", b"a"), ("b.bin", b"b")]).unwrap();
        assert_eq!(first, b.fingerprint(b"model", &[("b.bin", b"b"), ("a.bin", b"a")]).unwrap());
        assert_ne!(first, a.fingerprint(b"model", &[("a.bin", b"changed"), ("b.bin", b"b")]).unwrap());
        assert_ne!(first, a.fingerprint(b"other", &[("a.bin", b"a"), ("b.bin", b"b")]).unwrap());
        assert!(a.fingerprint(b"model", &[("a", b"1"), ("a", b"2")]).is_err());
        assert_eq!(first.hex().len(), 64);
    }

    #[test]
    fn file_fingerprint_tracks_external_buffer_changes() {
        let dir = std::env::temp_dir().join(format!("gv-fingerprint-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let model = dir.join("model.gltf");
        let buffer = dir.join("mesh.bin");
        std::fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#)
            .unwrap();
        std::fs::write(&buffer, [1, 2, 3, 4]).unwrap();
        let settings = SkinImportSettings::new(0, 0, 0, ClipSelection::All).unwrap();
        let first = settings.fingerprint_file(&model).unwrap();
        std::fs::write(&buffer, [4, 3, 2, 1]).unwrap();
        assert_ne!(first, settings.fingerprint_file(&model).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn settings_file_replaces_and_reloads() {
        let dir = std::env::temp_dir().join(format!("gv-settings-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("import.json");
        let first = SkinImportSettings::new(0, 0, 0, ClipSelection::All).unwrap();
        let second = SkinImportSettings::new(0, 0, 0, ClipSelection::Selected(vec![1])).unwrap();
        first.save(&path).unwrap();
        second.save(&path).unwrap();
        assert_eq!(SkinImportSettings::load(&path).unwrap(), second);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
