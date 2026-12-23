//! Bounded, single-writer disk storage for water snapshots.
use crate::partition_water::{decode, WaterSnapshotStore};
use std::{
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// The directory must be private to this store. Concurrent writers are unsupported.
pub struct DiskWaterSnapshots {
    directory: PathBuf,
    max_snapshot_bytes: u64,
    max_total_bytes: u64,
}

struct TemporaryFile(PathBuf);
impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

const HEADER: usize = 12;

// Detect accidental corruption and snapshots copied under another asset name.
// This checksum is not intended to authenticate untrusted files.
fn checksum(name: &str, bytes: &[u8]) -> u64 {
    name.bytes()
        .chain(bytes.iter().copied())
        .fold(0xcbf29ce484222325, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3))
}

/// Snapshot metadata. Listing does not validate the payload checksum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaterSnapshotInfo {
    pub name: String,
    pub stored_bytes: u64,
}

impl DiskWaterSnapshots {
    /// List snapshot names and stored sizes in name order. Reject a listing
    /// larger than the supplied limit and malformed snapshot filenames.
    pub fn list(&self, max_entries: usize) -> io::Result<Vec<WaterSnapshotInfo>> {
        let mut snapshots = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let filename = entry.file_name();
            let Some(filename) = filename.to_str() else { continue };
            let Some(hex) = filename.strip_prefix("w-").and_then(|s| s.strip_suffix(".gws")) else { continue };
            if hex.is_empty() || hex.len() > 200 || hex.len() % 2 != 0 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(invalid("invalid snapshot filename"));
            }
            let mut bytes = Vec::with_capacity(hex.len() / 2);
            for pair in hex.as_bytes().as_chunks::<2>().0 {
                let pair = std::str::from_utf8(pair).map_err(|_| invalid("invalid snapshot filename"))?;
                bytes.push(u8::from_str_radix(pair, 16).map_err(|_| invalid("invalid snapshot filename"))?);
            }
            let name = String::from_utf8(bytes).map_err(|_| invalid("invalid snapshot name"))?;
            if self.path(&name)? != entry.path() {
                return Err(invalid("noncanonical snapshot filename"));
            }
            let Some(stored_bytes) = Self::size(&entry.path())? else { continue };
            if snapshots.len() >= max_entries {
                return Err(invalid("snapshot listing exceeds entry limit"));
            }
            snapshots.push(WaterSnapshotInfo { name, stored_bytes });
        }
        snapshots.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        Ok(snapshots)
    }

    /// Remove one explicitly selected snapshot. Returns false if it is absent.
    /// This also permits recovery from a corrupt snapshot after it is backed up.
    pub fn remove(&mut self, name: &str) -> io::Result<bool> {
        let path = self.path(name)?;
        if Self::size(&path)?.is_none() {
            return Ok(false);
        }
        fs::remove_file(path)?;
        Ok(true)
    }

    /// Upgrade one raw GWF1 snapshot in place. The caller must supply the
    /// corresponding source asset and confirm the legacy save belongs to this world.
    /// Returns false for a missing or already-current snapshot.
    pub fn migrate_legacy(&mut self, name: &str, source: &[u8]) -> io::Result<bool> {
        let path = self.path(name)?;
        let Some(size) = Self::size(&path)? else {
            return Ok(false);
        };
        if size > self.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds size limit"));
        }
        let mut bytes = Vec::new();
        fs::File::open(path)?.take(self.max_snapshot_bytes.saturating_add(1)).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > self.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds size limit"));
        }
        if bytes.starts_with(b"GVS1") {
            self.load(name)?;
            return Ok(false);
        }
        let invalid_data = || io::Error::new(io::ErrorKind::InvalidData, "invalid or mismatched legacy snapshot");
        let original = decode(source).ok_or_else(invalid_data)?;
        let snapshot = decode(&bytes).ok_or_else(invalid_data)?;
        if snapshot.corner != original.corner
            || snapshot.flow.grid_size() != original.flow.grid_size()
            || snapshot.flow.cell_meters() != original.flow.cell_meters()
            || snapshot.flow.ground() != original.flow.ground()
        {
            return Err(invalid_data());
        }
        self.save(name, &bytes)?;
        Ok(true)
    }

    /// Isolate snapshots by source-world revision. Use a new revision whenever
    /// the source assets change. Revision strings are encoded as directory names.
    pub fn for_revision(
        root: impl AsRef<Path>,
        revision: &str,
        max_snapshot_bytes: u64,
        max_total_bytes: u64,
    ) -> io::Result<Self> {
        if revision.is_empty() || revision.len() > 64 {
            return Err(invalid("revision must contain 1 to 64 UTF-8 bytes"));
        }
        use std::fmt::Write as _;
        let mut folder = String::from("revision-");
        for byte in revision.bytes() {
            write!(&mut folder, "{byte:02x}").map_err(|_| invalid("invalid revision"))?;
        }
        Self::new(root.as_ref().join(folder), max_snapshot_bytes, max_total_bytes)
    }

    pub fn new(directory: impl AsRef<Path>, max_snapshot_bytes: u64, max_total_bytes: u64) -> io::Result<Self> {
        if max_snapshot_bytes == 0 || max_snapshot_bytes > max_total_bytes {
            return Err(invalid("invalid snapshot limits"));
        }
        fs::create_dir_all(directory.as_ref())?;
        Ok(Self { directory: directory.as_ref().to_owned(), max_snapshot_bytes, max_total_bytes })
    }

    fn path(&self, name: &str) -> io::Result<PathBuf> {
        if name.is_empty() || name.len() > 100 {
            return Err(invalid("snapshot name must contain 1 to 100 UTF-8 bytes"));
        }
        let mut filename = String::from("w-");
        use std::fmt::Write as _;
        for byte in name.as_bytes() {
            write!(&mut filename, "{byte:02x}").map_err(|_| invalid("invalid snapshot name"))?;
        }
        filename.push_str(".gws");
        Ok(self.directory.join(filename))
    }

    fn usage(&self) -> io::Result<u64> {
        let mut total = 0u64;
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            if entry.path().extension().and_then(|s| s.to_str()) != Some("gws") {
                continue;
            }
            let meta = fs::symlink_metadata(entry.path())?;
            if !meta.is_file() {
                return Err(invalid("snapshot entry is not a regular file"));
            }
            total = total.checked_add(meta.len()).ok_or_else(|| invalid("snapshot size overflow"))?;
        }
        Ok(total)
    }

    fn size(path: &Path) -> io::Result<Option<u64>> {
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.is_file() => Ok(Some(meta.len())),
            Ok(_) => Err(invalid("snapshot entry is not a regular file")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl WaterSnapshotStore for DiskWaterSnapshots {
    type Error = io::Error;

    fn load(&mut self, name: &str) -> io::Result<Option<Vec<u8>>> {
        let path = self.path(name)?;
        let Some(size) = Self::size(&path)? else {
            return Ok(None);
        };
        if size > self.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds size limit"));
        }
        let mut bytes = Vec::new();
        fs::File::open(path)?.take(self.max_snapshot_bytes.saturating_add(1)).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > self.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds size limit"));
        }
        if bytes.len() < HEADER || &bytes[..4] != b"GVS1" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid snapshot header"));
        }
        let expected = u64::from_le_bytes(bytes[4..HEADER].try_into().unwrap());
        if checksum(name, &bytes[HEADER..]) != expected {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "snapshot checksum mismatch"));
        }
        Ok(Some(bytes.split_off(HEADER)))
    }

    fn save(&mut self, name: &str, bytes: &[u8]) -> io::Result<()> {
        let path = self.path(name)?;
        let size = (bytes.len() as u64).checked_add(HEADER as u64).ok_or_else(|| invalid("snapshot size overflow"))?;
        if size > self.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds size limit"));
        }
        let old = Self::size(&path)?.unwrap_or(0);
        let total = self
            .usage()?
            .checked_sub(old)
            .and_then(|n| n.checked_add(size))
            .ok_or_else(|| invalid("snapshot size overflow"))?;
        if total > self.max_total_bytes {
            return Err(invalid("snapshot store is full"));
        }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(io::Error::other)?.as_nanos();
        let temp = self.directory.join(format!(".water-{}-{stamp}.tmp", std::process::id()));
        let mut file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let guard = TemporaryFile(temp);
        let written = file
            .write_all(b"GVS1")
            .and_then(|()| file.write_all(&checksum(name, bytes).to_le_bytes()))
            .and_then(|()| file.write_all(bytes))
            .and_then(|()| file.sync_all());
        drop(file);
        written?;
        fs::rename(&guard.0, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listing_is_sorted_bounded_and_handles_utf8_names() {
        let dir = std::env::temp_dir()
            .join(format!("gv-list-{}", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        let mut store = DiskWaterSnapshots::new(&dir, 128, 512).unwrap();
        store.save("z", b"one").unwrap();
        store.save("unicode-\u{6c34}", b"two").unwrap();
        let entries = store.list(2).unwrap();
        assert_eq!(entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["unicode-\u{6c34}", "z"]);
        assert_eq!(entries[0].stored_bytes, 15);
        assert!(store.list(1).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn bounded_store_replaces_and_rejects_without_losing_data() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("gv-snapshots-{}-{stamp}", std::process::id()));
        let mut store = DiskWaterSnapshots::new(&dir, 16, 30).unwrap();
        assert!(store.load("../water").unwrap().is_none());
        assert!(store.load("").is_err());
        store.save("../water", b"1234").unwrap();
        store.save("other", b"12").unwrap();
        assert!(store.save("other", b"123").is_err());
        assert!(store.save("../water", b"12345").is_err());
        assert_eq!(store.load("../water").unwrap().unwrap(), b"1234");
        store.save("../water", b"ab").unwrap();
        store.save("other", b"1234").unwrap();
        drop(store);
        let mut reopened = DiskWaterSnapshots::new(&dir, 16, 30).unwrap();
        assert_eq!(reopened.load("../water").unwrap().unwrap(), b"ab");
        assert_eq!(reopened.load("other").unwrap().unwrap(), b"1234");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn revisions_are_isolated_and_corruption_is_detected() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("gv-revisions-{}-{stamp}", std::process::id()));
        let mut first = DiskWaterSnapshots::for_revision(&root, "world-v1", 128, 256).unwrap();
        first.save("water", b"depths").unwrap();
        let mut second = DiskWaterSnapshots::for_revision(&root, "world-v2", 128, 256).unwrap();
        assert!(second.load("water").unwrap().is_none());
        let path = first.path("water").unwrap();
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(path, bytes).unwrap();
        assert_eq!(first.load("water").unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(first.remove("water").unwrap());
        assert!(!first.remove("water").unwrap());
        assert!(first.load("water").unwrap().is_none());
        first.save("water", b"recovered").unwrap();
        assert_eq!(first.load("water").unwrap().unwrap(), b"recovered");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn explicit_legacy_migration_preserves_invalid_or_oversized_files() {
        use crate::partition_water::{encode, WaterTile};
        use glam::{DVec2, UVec2};
        use gv_terrain::water_flow::WaterFlow;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("gv-migrate-{}-{stamp}", std::process::id()));
        let tile = WaterTile {
            corner: DVec2::ZERO,
            flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![2., 0., 0., 0.]).unwrap(),
        };
        let source = encode(&tile).unwrap();
        let mut store = DiskWaterSnapshots::new(&dir, 512, 1024).unwrap();
        let path = store.path("water").unwrap();
        fs::write(&path, &source).unwrap();
        assert!(store.migrate_legacy("water", b"invalid").is_err());
        assert_eq!(fs::read(&path).unwrap(), source);
        let mut limited = DiskWaterSnapshots::new(&dir, source.len() as u64, 1024).unwrap();
        assert!(limited.migrate_legacy("water", &source).is_err());
        assert_eq!(fs::read(&path).unwrap(), source);
        assert!(store.migrate_legacy("water", &source).unwrap());
        assert_eq!(store.load("water").unwrap().unwrap(), source);
        assert!(!store.migrate_legacy("water", &source).unwrap());
        assert!(!store.migrate_legacy("missing", &source).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }
}
