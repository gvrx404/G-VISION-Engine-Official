//! Small crash-recovery store for authored scene snapshots.
//!
//! Each checkpoint gets a new filename, so publishing one never overwrites the
//! last good checkpoint on platforms where rename cannot replace a file.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const PREFIX: &str = "checkpoint-";
const MAX_CHECKPOINT_BYTES: u64 = 1_000_000;
const KEEP_CHECKPOINTS: usize = 3;

pub fn directory(project: Option<&Path>) -> std::io::Result<PathBuf> {
    let root = match project {
        Some(project) => project.to_owned(),
        None => std::env::current_dir()?,
    };
    Ok(root.join(".gvision").join("recovery"))
}

pub fn save(directory: &Path, scene: &str) -> std::io::Result<()> {
    if scene.len() as u64 > MAX_CHECKPOINT_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Recovery scene exceeds the 1 MB limit"));
    }
    std::fs::create_dir_all(directory)?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
    let id = uuid::Uuid::new_v4();
    let stem = format!("{PREFIX}{stamp:032}-{id}");
    let temporary = directory.join(format!("{stem}.tmp"));
    let published = directory.join(format!("{stem}.gvscene"));
    let result = (|| {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temporary)?;
        file.write_all(scene.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, &published)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
        return result;
    }
    trim(directory, KEEP_CHECKPOINTS);
    Ok(())
}

/// Return the newest valid checkpoint, falling back past interrupted or corrupt files.
pub fn latest(directory: &Path, mut valid: impl FnMut(&str) -> bool) -> Option<String> {
    let mut entries: Vec<_> = std::fs::read_dir(directory)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| is_checkpoint(path))
        .collect();
    entries.sort_unstable_by(|left, right| right.file_name().cmp(&left.file_name()));
    for path in entries {
        let Ok(metadata) = std::fs::metadata(&path) else { continue };
        if metadata.len() > MAX_CHECKPOINT_BYTES {
            continue;
        }
        let mut bytes = Vec::new();
        if std::fs::File::open(path)
            .and_then(|file| file.take(MAX_CHECKPOINT_BYTES + 1).read_to_end(&mut bytes))
            .is_err()
            || bytes.len() as u64 > MAX_CHECKPOINT_BYTES
        {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else { continue };
        if valid(&text) {
            return Some(text);
        }
    }
    None
}

pub fn clear(directory: &Path) -> std::io::Result<()> {
    let Ok(entries) = std::fs::read_dir(directory) else { return Ok(()) };
    for entry in entries {
        let path = entry?.path();
        if path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with(PREFIX)) {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn is_checkpoint(path: &Path) -> bool {
    path.extension().is_some_and(|extension| extension == "gvscene")
        && path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with(PREFIX))
}

fn trim(directory: &Path, keep: usize) {
    let mut entries: Vec<_> = std::fs::read_dir(directory)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| is_checkpoint(path))
        .collect();
    entries.sort_unstable_by(|left, right| right.file_name().cmp(&left.file_name()));
    for old in entries.into_iter().skip(keep) {
        let _ = std::fs::remove_file(old);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publishes_newest_valid_checkpoint_and_ignores_temp_files() {
        let root = std::env::temp_dir().join(format!("gv-recovery-{}", uuid::Uuid::new_v4()));
        save(&root, "scene one").unwrap();
        save(&root, "scene two").unwrap();
        std::fs::write(root.join(format!("{PREFIX}99999999999999999999999999999999-crash.tmp")), "partial").unwrap();
        std::fs::write(root.join("keep-note.txt"), "user data").unwrap();
        assert_eq!(latest(&root, |text| text.starts_with("scene")), Some("scene two".into()));
        assert!(save(&root, &"x".repeat(MAX_CHECKPOINT_BYTES as usize + 1)).is_err());
        assert_eq!(latest(&root, |text| text.starts_with("scene")), Some("scene two".into()));
        assert!(clear(&root).is_ok());
        assert_eq!(latest(&root, |_| true), None);
        assert!(!root.join(format!("{PREFIX}99999999999999999999999999999999-crash.tmp")).exists());
        assert_eq!(std::fs::read_to_string(root.join("keep-note.txt")).unwrap(), "user data");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn falls_back_from_invalid_latest_and_trims_old_checkpoints() {
        let root = std::env::temp_dir().join(format!("gv-recovery-{}", uuid::Uuid::new_v4()));
        save(&root, "valid old").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
        save(&root, "corrupt new").unwrap();
        assert_eq!(latest(&root, |text| text.starts_with("valid")), Some("valid old".into()));
        for index in 0..5 {
            save(&root, &format!("checkpoint {index}")).unwrap();
        }
        assert_eq!(
            std::fs::read_dir(&root)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|entry| is_checkpoint(&entry.path()))
                .count(),
            KEEP_CHECKPOINTS
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
