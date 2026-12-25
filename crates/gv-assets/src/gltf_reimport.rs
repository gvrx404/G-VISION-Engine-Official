//! Deterministic static glTF import fingerprints and incremental publication.

use crate::{
    gltf_settings::{ImportFingerprint, ImportLedger, ImportOutcome},
    mesh::Mesh,
};

/// Captures the exact embedded source bytes used by a static glTF import.
/// External buffers and images are included by `read_gltf_file` before the
/// fingerprint is computed, so a later source edit cannot race the import.
pub struct PreparedStaticMeshImport {
    source: Vec<u8>,
    fingerprint: ImportFingerprint,
}

impl PreparedStaticMeshImport {
    pub fn fingerprint(&self) -> ImportFingerprint {
        self.fingerprint
    }

    pub fn import(&self) -> Result<Mesh, String> {
        crate::gltf_mesh::import_gltf(&self.source)
    }

    /// A missing cooked artifact always requires importing, even when the
    /// ledger contains a matching fingerprint.
    pub fn needs_import(&self, ledger: &ImportLedger, id: crate::AssetId, artifact_available: bool) -> bool {
        !artifact_available || !ledger.matches(id, self.fingerprint)
    }

    /// Publish before recording success. Import or publication failure leaves
    /// the ledger unchanged; the callback owns cooked mesh serialization.
    pub fn publish_if_changed(
        &self,
        ledger: &mut ImportLedger,
        id: crate::AssetId,
        artifact_available: bool,
        publish: impl FnOnce(Mesh) -> Result<(), String>,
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

    /// Import and encode a checksummed cooked mesh before publishing it. The
    /// ledger advances only after the caller publishes the encoded artifact.
    pub fn cook_if_changed(
        &self,
        ledger: &mut ImportLedger,
        id: crate::AssetId,
        artifact_available: bool,
        publish: impl FnOnce(Vec<u8>) -> Result<(), String>,
    ) -> Result<ImportOutcome, String> {
        self.publish_if_changed(ledger, id, artifact_available, |mesh| publish(crate::mesh_asset::encode(&mesh)?))
    }
}

/// Hash static-import version and fully packaged source bytes with SHA-256.
/// The version tag intentionally invalidates cached meshes if importer output
/// semantics change in a future incompatible revision.
pub fn fingerprint_static_source(source: &[u8]) -> ImportFingerprint {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"G-VISION static glTF import v1");
    hash.update((source.len() as u64).to_le_bytes());
    hash.update(source);
    ImportFingerprint(hash.finalize().into())
}

/// Snapshot a local GLB or JSON glTF plus its sidecars for repeatable
/// incremental import. The captured bytes are the same bytes later imported.
pub fn prepare_static_file(path: &std::path::Path) -> Result<PreparedStaticMeshImport, String> {
    let source = crate::gltf_file::read_gltf_file(path)?;
    let fingerprint = fingerprint_static_source(&source);
    Ok(PreparedStaticMeshImport { source, fingerprint })
}

/// Reimport a source and atomically publish a `.gvm` only when its fingerprint
/// changed or its existing cooked artifact is missing or invalid. Persist the
/// ledger after artifact publication so a failed write never records success.
pub fn reimport_static_file(
    source_path: &std::path::Path,
    id: crate::AssetId,
    ledger_path: &std::path::Path,
    artifact_path: &std::path::Path,
) -> Result<ImportOutcome, String> {
    use std::{fs, io::Read};
    if destination_identity(ledger_path)? == destination_identity(artifact_path)? {
        return Err("Import ledger and cooked mesh paths must differ".into());
    }
    let source = source_path.canonicalize().map_err(|error| error.to_string())?;
    for destination in [ledger_path, artifact_path] {
        if destination.exists() && destination.canonicalize().map_err(|error| error.to_string())? == source {
            return Err("Import outputs must not overwrite the source asset".into());
        }
    }
    let mut ledger = if ledger_path.exists() { ImportLedger::load(ledger_path)? } else { ImportLedger::default() };
    let artifact_available = if artifact_path.exists() {
        let mut bytes = Vec::new();
        fs::File::open(artifact_path)
            .map_err(|error| error.to_string())?
            .take((256 * 1024 * 1024 + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        crate::mesh_asset::decode(&bytes).is_ok()
    } else {
        false
    };
    let prepared = prepare_static_file(source_path)?;
    let outcome =
        prepared.cook_if_changed(&mut ledger, id, artifact_available, |bytes| atomic_publish(artifact_path, &bytes))?;
    if outcome == ImportOutcome::Published {
        ledger.save(ledger_path)?;
    }
    Ok(outcome)
}

fn destination_identity(path: &std::path::Path) -> Result<std::path::PathBuf, String> {
    if path.exists() {
        return path.canonicalize().map_err(|error| error.to_string());
    }
    let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let file_name = path.file_name().ok_or("Import output path has no filename")?;
    Ok(parent.canonicalize().map_err(|error| error.to_string())?.join(file_name))
}

fn atomic_publish(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let temp = parent.join(format!(".gv-mesh-{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result.map_err(|error| error.to_string())
}
