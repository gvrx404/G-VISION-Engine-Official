use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

const DESCRIPTOR: &str = "gvision.gvproject";
const LEGACY_VERSION: &str = "GVPJ1\n";
const CURRENT_VERSION: &str = "GVPJ2\n";
const DEFAULT_STARTUP_SCENE: &str = "studio-scene.gvscene";
const MAX_DESCRIPTOR_BYTES: u64 = 256;
const MAX_SCENE_BYTES: usize = 1_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectDescriptor {
    startup_scene: PathBuf,
}

impl ProjectDescriptor {
    fn parse(bytes: &[u8]) -> Result<(Self, bool), String> {
        let text = std::str::from_utf8(bytes).map_err(|error| error.to_string())?;
        let (body, needs_migration) = if text == LEGACY_VERSION || text == "GVPJ1\r\n" {
            (DEFAULT_STARTUP_SCENE, true)
        } else if let Some(body) = text.strip_prefix(CURRENT_VERSION) {
            (body.strip_suffix('\n').unwrap_or(body), false)
        } else if let Some(body) = text.strip_prefix("GVPJ2\r\n") {
            (body.strip_suffix("\r\n").unwrap_or(body), false)
        } else {
            return Err("Unsupported G-VISION project descriptor".into());
        };

        let startup_scene = if needs_migration {
            PathBuf::from(body)
        } else {
            let value = body.strip_prefix("startup_scene=").ok_or("Project descriptor is missing startup_scene")?;
            if value.is_empty() || value.contains(['\n', '\r', '\0']) {
                return Err("Project startup scene path is invalid".into());
            }
            PathBuf::from(value)
        };
        validate_scene_path(&startup_scene)?;
        Ok((Self { startup_scene }, needs_migration))
    }

    fn encode(&self) -> String {
        format!("{CURRENT_VERSION}startup_scene={}\n", self.startup_scene.display())
    }
}

pub fn create(path: &Path, scene: &str) -> Result<PathBuf, String> {
    if scene.len() > MAX_SCENE_BYTES {
        return Err("Scene exceeds the 1 MB project scene limit".into());
    }
    let root = absolute_path(path)?;
    if root.exists() {
        return Err("Choose a new, empty project folder".into());
    }
    let parent = root.parent().ok_or("Project folder needs a parent directory")?;
    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let name = root.file_name().ok_or("Project folder needs a name")?.to_string_lossy();
    let staging = parent.join(format!(".{name}-{}.tmp", uuid::Uuid::new_v4()));
    std::fs::create_dir(&staging).map_err(|error| error.to_string())?;
    let descriptor = ProjectDescriptor { startup_scene: PathBuf::from(DEFAULT_STARTUP_SCENE) };
    let result = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(staging.join("assets/meshes"))?;
        std::fs::create_dir_all(staging.join("assets/scenes"))?;
        std::fs::write(staging.join(DEFAULT_STARTUP_SCENE), scene)?;
        std::fs::write(staging.join(DESCRIPTOR), descriptor.encode())?;
        std::fs::rename(&staging, &root)
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(error.to_string());
    }
    Ok(root)
}

#[cfg(test)]
pub fn open(path: &Path) -> Result<PathBuf, String> {
    open_validated(path, |_| Ok(())).map(|(root, ())| root)
}

pub fn open_validated<T>(
    path: &Path,
    load_scene: impl FnOnce(&Path) -> Result<T, String>,
) -> Result<(PathBuf, T), String> {
    let root = absolute_path(path)?;
    let descriptor_path = root.join(DESCRIPTOR);
    let mut bytes = Vec::new();
    std::fs::File::open(&descriptor_path)
        .and_then(|file| file.take(MAX_DESCRIPTOR_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_DESCRIPTOR_BYTES {
        return Err("Project descriptor exceeds size limit".into());
    }
    let (descriptor, needs_migration) = ProjectDescriptor::parse(&bytes)?;
    if !root.join("assets/meshes").is_dir() || !root.join("assets/scenes").is_dir() {
        return Err("Project asset directories are missing".into());
    }
    let scene = root.join(&descriptor.startup_scene);
    let metadata = std::fs::metadata(&scene).map_err(|error| error.to_string())?;
    if !metadata.is_file() {
        return Err("Project startup scene is not a file".into());
    }
    if metadata.len() > MAX_SCENE_BYTES as u64 {
        return Err("Project scene exceeds the 1 MB size limit".into());
    }

    let loaded_scene = load_scene(&scene)?;

    if needs_migration {
        migrate_descriptor(&descriptor_path, &bytes, &descriptor.encode())?;
    }
    Ok((root, loaded_scene))
}

pub fn scene_path(root: &Path) -> PathBuf {
    let descriptor_path = root.join(DESCRIPTOR);
    let mut bytes = Vec::new();
    if std::fs::File::open(descriptor_path)
        .and_then(|file| file.take(MAX_DESCRIPTOR_BYTES + 1).read_to_end(&mut bytes))
        .is_ok()
    {
        if let Ok((descriptor, _)) = ProjectDescriptor::parse(&bytes) {
            return root.join(descriptor.startup_scene);
        }
    }
    root.join(DEFAULT_STARTUP_SCENE)
}

fn validate_scene_path(path: &Path) -> Result<(), String> {
    if path.is_absolute()
        || path.components().count() != 1
        || !matches!(path.components().next(), Some(Component::Normal(_)))
        || path.extension().is_none_or(|extension| extension != "gvscene")
    {
        return Err("Project startup scene must be a project-local .gvscene file name".into());
    }
    Ok(())
}

fn migrate_descriptor(path: &Path, original: &[u8], replacement: &str) -> Result<(), String> {
    let backup = path.with_file_name(format!("{DESCRIPTOR}.pre-migration.bak"));
    if backup.exists() {
        let existing = std::fs::read(&backup).map_err(|error| error.to_string())?;
        if existing != original {
            return Err(format!("Project descriptor backup already exists and differs: {}", backup.display()));
        }
    } else {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&backup)
            .map_err(|error| error.to_string())?;
        if let Err(error) = file.write_all(original).and_then(|()| file.sync_all()) {
            let _ = std::fs::remove_file(&backup);
            return Err(format!("Could not preserve the original project descriptor: {error}"));
        }
    }

    replace_descriptor(path, replacement.as_bytes()).map_err(|error| {
        format!("Could not migrate project descriptor; original backup is at {}: {error}", backup.display())
    })
}

fn replace_descriptor(path: &Path, replacement: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    let temp = parent.join(format!(".{DESCRIPTOR}-{}.tmp", uuid::Uuid::new_v4()));
    let rollback = parent.join(format!(".{DESCRIPTOR}-{}.rollback", uuid::Uuid::new_v4()));
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
    if let Err(error) = file.write_all(replacement).and_then(|()| file.sync_all()) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    drop(file);
    if let Err(error) = std::fs::rename(path, &rollback) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    match std::fs::rename(&temp, path) {
        Ok(()) => {
            std::fs::remove_file(rollback)?;
            Ok(())
        }
        Err(error) => match std::fs::rename(&rollback, path) {
            Ok(()) => {
                let _ = std::fs::remove_file(temp);
                Err(error)
            }
            Err(rollback_error) => Err(std::io::Error::other(format!(
                "replacement failed ({error}) and rollback failed ({rollback_error}); original remains at {}",
                rollback.display()
            ))),
        },
    }
}

fn absolute_path(path: &Path) -> Result<PathBuf, String> {
    if path.as_os_str().is_empty() {
        return Err("Enter a project folder".into());
    }
    let path = if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir().map_err(|error| error.to_string())?.join(path)
    };
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temporary_project(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("gv-project-{name}-{}", uuid::Uuid::new_v4()))
    }

    #[test]
    fn project_descriptor_and_scene_are_created_and_opened() {
        let root = temporary_project("create");
        let scene = "GVSC1\n0 0 0 1 1 1\n";
        let created = create(&root, scene).unwrap();
        assert_eq!(created, open(&root).unwrap());
        assert_eq!(std::fs::read_to_string(scene_path(&root)).unwrap(), scene);
        assert_eq!(
            std::fs::read_to_string(root.join(DESCRIPTOR)).unwrap(),
            "GVPJ2\nstartup_scene=studio-scene.gvscene\n"
        );
        assert!(create(&root, scene).is_err());
        std::fs::write(root.join(DESCRIPTOR), "GVPJ2\nstartup_scene=../outside.gvscene\n").unwrap();
        assert!(open(&root).unwrap_err().contains("project-local"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_project_descriptor_migrates_only_after_scene_validation_and_keeps_backup() {
        let root = temporary_project("migration");
        std::fs::create_dir_all(root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(root.join("assets/scenes")).unwrap();
        std::fs::write(root.join(DESCRIPTOR), "GVPJ1\n").unwrap();
        let scene = root.join(DEFAULT_STARTUP_SCENE);
        std::fs::write(&scene, "GVSC1\n").unwrap();

        open(&root).unwrap();

        let backup = root.join(format!("{DESCRIPTOR}.pre-migration.bak"));
        assert_eq!(std::fs::read(&backup).unwrap(), b"GVPJ1\n");
        assert_eq!(
            std::fs::read_to_string(root.join(DESCRIPTOR)).unwrap(),
            "GVPJ2\nstartup_scene=studio-scene.gvscene\n"
        );
        assert_eq!(scene_path(&root), scene);
        open(&root).unwrap();
        assert_eq!(std::fs::read(backup).unwrap(), b"GVPJ1\n");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_open_uses_the_descriptor_selected_startup_scene() {
        let root = temporary_project("custom-startup");
        std::fs::create_dir_all(root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(root.join("assets/scenes")).unwrap();
        std::fs::write(root.join(DESCRIPTOR), "GVPJ2\nstartup_scene=entry.gvscene\n").unwrap();
        let startup = root.join("entry.gvscene");
        std::fs::write(&startup, "GVSC1\n").unwrap();

        assert_eq!(open(&root).unwrap(), root);
        assert_eq!(scene_path(&root), startup);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn invalid_legacy_project_is_not_migrated_and_conflicting_backup_blocks_upgrade() {
        let missing_scene = temporary_project("missing-scene");
        std::fs::create_dir_all(missing_scene.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(missing_scene.join("assets/scenes")).unwrap();
        std::fs::write(missing_scene.join(DESCRIPTOR), "GVPJ1\n").unwrap();
        assert!(open(&missing_scene).is_err());
        assert_eq!(std::fs::read(missing_scene.join(DESCRIPTOR)).unwrap(), b"GVPJ1\n");
        assert!(!missing_scene.join(format!("{DESCRIPTOR}.pre-migration.bak")).exists());
        std::fs::remove_dir_all(missing_scene).unwrap();

        let conflict = temporary_project("backup-conflict");
        std::fs::create_dir_all(conflict.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(conflict.join("assets/scenes")).unwrap();
        std::fs::write(conflict.join(DESCRIPTOR), "GVPJ1\n").unwrap();
        std::fs::write(conflict.join(DEFAULT_STARTUP_SCENE), "GVSC1\n").unwrap();
        std::fs::write(conflict.join(format!("{DESCRIPTOR}.pre-migration.bak")), b"different backup").unwrap();
        assert!(open(&conflict).unwrap_err().contains("already exists and differs"));
        assert_eq!(std::fs::read(conflict.join(DESCRIPTOR)).unwrap(), b"GVPJ1\n");
        std::fs::remove_dir_all(conflict).unwrap();
    }
}
