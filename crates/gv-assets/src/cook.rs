//! Cook a directory into a validated streaming asset pack.
use std::{
    fs::{self, OpenOptions},
    io::{self, Read},
    path::Path,
};

/// Read pack index metadata without decoding payloads.
pub fn inspect_pack(path: &Path) -> io::Result<std::collections::BTreeMap<String, crate::stream_pack::EntryInfo>> {
    let pack = crate::stream_pack::StreamPack::open_buffered(fs::File::open(path)?)?;
    Ok(pack.names().map(|name| (name.to_owned(), pack.entry_info(name).unwrap())).collect())
}

/// Validate the index and decode each entry within the supplied size limit.
pub fn verify_pack(path: &Path, entry_limit: usize) -> io::Result<usize> {
    let pack = crate::stream_pack::StreamPack::open_buffered(fs::File::open(path)?)?;
    verify_open(pack, entry_limit)
}

fn verify_open<R: io::Read + io::Seek>(
    mut pack: crate::stream_pack::StreamPack<R>,
    entry_limit: usize,
) -> io::Result<usize> {
    let index = pack.index();
    let names = index.names();
    let count = names.len();
    let mut output = Vec::new();
    let mut scratch = Vec::new();
    for name in names {
        let found = pack
            .read_entry_into_until(name, entry_limit, &mut output, &mut scratch, || false)
            .map_err(|error| io::Error::new(error.kind(), format!("Failed to verify entry {name}: {error}")))?;
        if !found {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Missing pack entry"));
        }
    }
    Ok(count)
}

/// Require checksums as well as successful decoding for release verification.
pub fn verify_checksummed_pack(path: &Path, entry_limit: usize) -> io::Result<usize> {
    let pack = crate::stream_pack::StreamPack::open_buffered(fs::File::open(path)?)?;
    if !pack.has_checksums() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Legacy pack has no entry checksums"));
    }
    validate_release_names(pack.names())?;
    verify_open(pack, entry_limit)
}

/// Verify a release pack after checking its declared aggregate storage limits.
/// The raw-byte budget excludes index and allocator overhead.
pub fn verify_pack_budget(
    path: &Path,
    entry_limit: usize,
    total_raw_limit: u64,
) -> io::Result<crate::stream_pack::PackStats> {
    let pack = crate::stream_pack::StreamPack::open_buffered(fs::File::open(path)?)?;
    let stats = pack.stats()?;
    if !stats.checksummed {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Legacy pack has no entry checksums"));
    }
    if stats.raw_bytes > total_raw_limit || stats.largest_raw_entry > entry_limit as u64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Pack exceeds raw byte budget"));
    }
    validate_release_names(pack.names())?;
    verify_open(pack, entry_limit)?;
    Ok(stats)
}

// Check directory components too, so packs behave consistently on case-insensitive filesystems.
fn validate_release_names<'a>(names: impl Iterator<Item = &'a str>) -> io::Result<()> {
    let mut paths = std::collections::HashMap::<String, (String, bool)>::new();
    for name in names {
        if !parts_are_portable(name) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Nonportable pack name"));
        }
        let mut prefix = String::new();
        let mut parts = name.split('/').peekable();
        while let Some(part) = parts.next() {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(part);
            let is_file = parts.peek().is_none();
            let key = prefix.to_ascii_lowercase();
            if let Some((existing, existing_file)) = paths.get(&key) {
                if existing != &prefix || *existing_file != is_file {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "Conflicting pack paths"));
                }
            } else {
                paths.insert(key, (prefix.clone(), is_file));
            }
        }
    }
    Ok(())
}

fn parts_are_portable(name: &str) -> bool {
    name.split('/').all(portable_component)
}

pub(crate) fn portable_component(part: &str) -> bool {
    if part.ends_with('.') {
        return false;
    }
    let stem = part.split('.').next().unwrap_or("").to_ascii_uppercase();
    !matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !(stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && matches!(stem.as_bytes()[3], b'1'..=b'9'))
}

/// Create a new pack without replacing an existing output.
pub fn cook_directory(source: &Path, output: &Path, entry_limit: usize) -> io::Result<()> {
    if fs::symlink_metadata(source)?.file_type().is_symlink()
        || !source.is_dir()
        || output.exists()
        || output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?
            .starts_with(source.canonicalize()?)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Expected a source directory and a new output outside it",
        ));
    }
    let mut names = Vec::new();
    let mut portable_paths = std::collections::HashSet::new();
    let mut directories = vec![source.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let path = entry.path();
            let kind = entry.file_type()?;
            let relative = path.strip_prefix(source).map_err(|_| io::Error::other("Invalid source path"))?;
            let parts: Result<Vec<_>, _> =
                relative.iter().map(|part| part.to_str().ok_or_else(|| io::Error::other("Invalid filename"))).collect();
            let name = parts?.join("/");
            if !crate::stream_pack::valid_name(&name)
                || !parts_are_portable(&name)
                || !portable_paths.insert(name.to_ascii_lowercase())
            {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "Invalid pack entry name"));
            }
            if kind.is_dir() {
                directories.push(path);
            } else if kind.is_file() {
                names.push(name);
                if names.len() > 65535 {
                    return Err(io::Error::other("Too many pack entries"));
                }
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Only regular files and directories are supported",
                ));
            }
        }
    }
    names.sort();
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let temp = parent.join(format!(".gv-cook-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new().read(true).write(true).create_new(true).open(&temp)?;
    let result = (|| {
        crate::stream_pack::write_generated(&mut file, &names, |name| {
            let input = source.join(name);
            if fs::symlink_metadata(&input)?.file_type().is_symlink() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "Symlink is not allowed"));
            }
            let mut bytes = Vec::new();
            fs::File::open(input)?.take((entry_limit as u64).saturating_add(1)).read_to_end(&mut bytes)?;
            if bytes.len() > entry_limit {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Asset exceeds entry limit"));
            }
            Ok(bytes)
        })?;
        file.sync_all()?;
        verify_checksummed_pack(&temp, entry_limit)?;
        // Linking publishes atomically and fails if the destination exists.
        fs::hard_link(&temp, output)
    })();
    drop(file);
    let _ = fs::remove_file(temp);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_budget_is_checked_before_payload_verification() {
        let path = std::env::temp_dir().join(format!("gv-budget-{}", uuid::Uuid::new_v4()));
        let entries = std::collections::BTreeMap::from([("a".to_owned(), vec![1; 10]), ("b".to_owned(), vec![2; 10])]);
        fs::write(&path, crate::stream_pack::encode(&entries).unwrap()).unwrap();
        assert!(verify_pack_budget(&path, 10, 19).is_err());
        assert!(verify_pack_budget(&path, 9, 20).is_err());
        assert_eq!(verify_pack_budget(&path, 10, 20).unwrap().raw_bytes, 20);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn release_names_reject_case_and_file_directory_conflicts() {
        assert!(validate_release_names(["Textures/a", "Textures/b"].into_iter()).is_ok());
        for names in [
            vec!["Textures/a", "textures/b"],
            vec!["mesh", "mesh/data"],
            vec!["A", "a"],
            vec!["CON.txt"],
            vec!["folder./asset"],
        ] {
            assert!(validate_release_names(names.into_iter()).is_err());
        }
    }

    #[test]
    fn portable_names_reject_windows_devices_and_trailing_dots() {
        for name in ["CON", "textures/nul.png", "COM1.bin", "folder./file"] {
            assert!(!parts_are_portable(name));
        }
        assert!(parts_are_portable("models/rock_01.glb"));
    }

    #[test]
    fn nested_assets_use_portable_names() {
        let dir = std::env::temp_dir().join(format!("gv-nested-{}", uuid::Uuid::new_v4()));
        let source = dir.join("source");
        fs::create_dir_all(source.join("models")).unwrap();
        fs::write(source.join("models/rock.bin"), [1, 2]).unwrap();
        let output = dir.join("pack");
        cook_directory(&source, &output, 32).unwrap();
        let mut pack = crate::stream_pack::StreamPack::open_buffered(fs::File::open(output).unwrap()).unwrap();
        assert_eq!(pack.read_entry("models/rock.bin", 32).unwrap(), Some(vec![1, 2]));
        assert!(cook_directory(&source, &source.join("nested.pack"), 32).is_err());
        drop(pack);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn release_verification_rejects_legacy_packs() {
        let path = std::env::temp_dir().join(format!("gv-legacy-{}", uuid::Uuid::new_v4()));
        fs::write(&path, b"GVS1\0\0\0\0").unwrap();
        assert_eq!(verify_pack(&path, 0).unwrap(), 0);
        assert!(verify_checksummed_pack(&path, 0).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn verify_rejects_corrupt_payload() {
        let path = std::env::temp_dir().join(format!("gv-corrupt-{}", uuid::Uuid::new_v4()));
        let mut bytes =
            crate::stream_pack::encode(&std::collections::BTreeMap::from([("a".into(), vec![42; 1024])])).unwrap();
        *bytes.last_mut().unwrap() ^= 0xff;
        fs::write(&path, bytes).unwrap();
        let error = verify_pack(&path, 2048).unwrap_err();
        assert!(error.to_string().contains("entry a"));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn cook_is_bounded_and_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("gv-cook-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/a.bin"), [1, 2, 3]).unwrap();
        let output = dir.join("pack");
        assert!(cook_directory(&dir.join("src"), &output, 2).is_err());
        assert!(!output.exists());
        cook_directory(&dir.join("src"), &output, 3).unwrap();
        let original = fs::read(&output).unwrap();
        assert!(cook_directory(&dir.join("src"), &output, 3).is_err());
        assert_eq!(fs::read(&output).unwrap(), original);
        let mut pack = crate::stream_pack::StreamPack::open_buffered(std::io::Cursor::new(original)).unwrap();
        assert_eq!(pack.read_entry("a.bin", 3).unwrap(), Some(vec![1, 2, 3]));
        fs::remove_dir_all(dir).unwrap();
    }
}
