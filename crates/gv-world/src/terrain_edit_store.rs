//! Single-writer storage for edited terrain regions.
use gv_terrain::{region_codec, RegionId, TerrainRegion};
use std::{
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub struct TerrainEditStore {
    directory: PathBuf,
    max_samples: usize,
    max_total_bytes: u64,
    used_bytes: u64,
}

struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3))
}

impl TerrainEditStore {
    /// Use a distinct revision when the underlying world assets change.
    /// The directory must be private to a single writer.
    pub fn for_revision(
        root: impl AsRef<Path>,
        revision: &str,
        max_samples: usize,
        max_total_bytes: u64,
    ) -> io::Result<Self> {
        if revision.is_empty() || revision.len() > 64 || max_samples < 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid terrain store limits or revision"));
        }
        let mut folder = String::from("revision-");
        use std::fmt::Write as _;
        for byte in revision.bytes() {
            write!(&mut folder, "{byte:02x}").map_err(io::Error::other)?;
        }
        let directory = root.as_ref().join(folder);
        fs::create_dir_all(&directory)?;
        let mut store = Self { directory, max_samples, max_total_bytes, used_bytes: 0 };
        store.used_bytes = store.usage()?;
        Ok(store)
    }

    fn path(&self, id: RegionId) -> PathBuf {
        self.directory.join(format!("r_{}_{}.gvt", id.0.x, id.0.y))
    }

    /// Bytes occupied by saved region files, including headers.
    pub fn usage(&self) -> io::Result<u64> {
        let mut total = 0u64;
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            if entry.path().extension().and_then(|v| v.to_str()) != Some("gvt") {
                continue;
            }
            let meta = fs::symlink_metadata(entry.path())?;
            if !meta.is_file() {
                return Err(invalid("terrain store entry is not a regular file"));
            }
            total = total.checked_add(meta.len()).ok_or_else(|| invalid("terrain store size overflow"))?;
        }
        Ok(total)
    }

    /// Enumerate saved region IDs in coordinate order for recovery.
    /// Invalid filenames or non-regular region files are reported as errors.
    pub fn saved_regions(&self) -> io::Result<Vec<RegionId>> {
        let mut regions = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let path = entry?.path();
            if path.extension().and_then(|v| v.to_str()) != Some("gvt") {
                continue;
            }
            Self::size(&path)?.ok_or_else(|| invalid("terrain store entry disappeared"))?;
            let name = path.file_stem().and_then(|v| v.to_str()).ok_or_else(|| invalid("invalid region filename"))?;
            let mut parts = name.strip_prefix("r_").ok_or_else(|| invalid("invalid region filename"))?.split('_');
            let x =
                parts.next().and_then(|v| v.parse::<i32>().ok()).ok_or_else(|| invalid("invalid region filename"))?;
            let y =
                parts.next().and_then(|v| v.parse::<i32>().ok()).ok_or_else(|| invalid("invalid region filename"))?;
            let id = RegionId(gv_terrain::IVec2Compat { x, y });
            if parts.next().is_some() || self.path(id) != path {
                return Err(invalid("invalid region filename"));
            }
            regions.try_reserve(1).map_err(io::Error::other)?;
            regions.push(id);
        }
        regions.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        Ok(regions)
    }

    fn size(path: &Path) -> io::Result<Option<u64>> {
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.is_file() => Ok(Some(meta.len())),
            Ok(_) => Err(invalid("terrain store entry is not a regular file")),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub fn save(&mut self, region: &TerrainRegion) -> io::Result<()> {
        let count = (region.resolution.x as usize)
            .checked_mul(region.resolution.y as usize)
            .ok_or_else(|| invalid("terrain sample count overflow"))?;
        if count > self.max_samples {
            return Err(invalid("terrain sample limit exceeded"));
        }
        let payload = region_codec::encode(region).ok_or_else(|| invalid("invalid terrain region"))?;
        let size = (payload.len() as u64).checked_add(12).ok_or_else(|| invalid("terrain size overflow"))?;
        let path = self.path(region.id);
        let old = Self::size(&path)?.unwrap_or(0);
        let total = self
            .used_bytes
            .checked_sub(old)
            .and_then(|n| n.checked_add(size))
            .ok_or_else(|| invalid("terrain store size overflow"))?;
        if total > self.max_total_bytes {
            return Err(invalid("terrain store is full"));
        }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(io::Error::other)?.as_nanos();
        let temp = self.directory.join(format!(".terrain-{}-{stamp}.tmp", std::process::id()));
        let mut file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let guard = TempFile(temp);
        let result = file
            .write_all(b"GVE1")
            .and_then(|()| file.write_all(&checksum(&payload).to_le_bytes()))
            .and_then(|()| file.write_all(&payload))
            .and_then(|()| file.sync_all());
        drop(file);
        result?;
        fs::rename(&guard.0, path)?;
        self.used_bytes = total;
        Ok(())
    }

    pub fn load(&self, id: RegionId) -> io::Result<Option<TerrainRegion>> {
        let path = self.path(id);
        let Some(size) = Self::size(&path)? else { return Ok(None) };
        let limit = self
            .max_samples
            .checked_mul(9)
            .and_then(|n| n.checked_add(32))
            .ok_or_else(|| invalid("terrain size limit overflow"))? as u64;
        if size > limit {
            return Err(invalid("terrain sample limit exceeded"));
        }
        let len = usize::try_from(size).map_err(|_| invalid("terrain snapshot size overflow"))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(io::Error::other)?;
        bytes.resize(len, 0);
        let mut file = fs::File::open(path)?;
        file.read_exact(&mut bytes)?;
        let mut extra = [0u8; 1];
        if file.read(&mut extra)? != 0 || bytes.len() < 12 || &bytes[..4] != b"GVE1" {
            return Err(invalid("invalid terrain snapshot header"));
        }
        let expected = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
        if checksum(&bytes[12..]) != expected {
            return Err(invalid("terrain snapshot checksum mismatch"));
        }
        let region = region_codec::decode(&bytes[12..], self.max_samples)
            .filter(|region| region.id == id)
            .ok_or_else(|| invalid("invalid terrain snapshot"))?;
        Ok(Some(region))
    }

    pub fn remove(&mut self, id: RegionId) -> io::Result<bool> {
        let path = self.path(id);
        let Some(size) = Self::size(&path)? else {
            return Ok(false);
        };
        fs::remove_file(path)?;
        self.used_bytes = self.used_bytes.saturating_sub(size);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::UVec2;
    use gv_terrain::IVec2Compat;

    #[test]
    fn snapshots_are_bounded_isolated_and_checked() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("gv-terrain-edits-{}-{stamp}", std::process::id()));
        let id = RegionId(IVec2Compat { x: -2, y: 4 });
        let other = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        let mut store = TerrainEditStore::for_revision(&root, "v1", 9, 113).unwrap();
        assert!(store.load(id).unwrap().is_none());
        assert!(store.saved_regions().unwrap().is_empty());
        assert_eq!(store.usage().unwrap(), 0);
        store.save(&region).unwrap();
        assert_eq!(store.saved_regions().unwrap(), [id]);
        assert!(store.usage().unwrap() > 0);
        region.heights[0] = 5.;
        store.save(&region).unwrap();
        assert_eq!(store.load(id).unwrap().unwrap().heights[0], 5.);
        assert!(store.save(&TerrainRegion::new(other, UVec2::splat(3))).is_err());
        region.heights[0] = f32::NAN;
        assert!(store.save(&region).is_err());
        assert_eq!(store.load(id).unwrap().unwrap().heights[0], 5.);
        let other_revision = TerrainEditStore::for_revision(&root, "v2", 9, 113).unwrap();
        assert!(other_revision.load(id).unwrap().is_none());
        let path = store.path(id);
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(path, bytes).unwrap();
        assert_eq!(store.load(id).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(store.remove(id).unwrap());
        assert!(!store.remove(id).unwrap());
        assert!(store.saved_regions().unwrap().is_empty());
        fs::write(store.directory.join("r_01_0.gvt"), []).unwrap();
        assert_eq!(store.saved_regions().unwrap_err().kind(), io::ErrorKind::InvalidData);
        fs::remove_dir_all(root).unwrap();
    }
}
