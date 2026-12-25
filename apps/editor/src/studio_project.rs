use std::io::Read;
use std::path::{Path, PathBuf};

const DESCRIPTOR: &str = "gvision.gvproject";
const VERSION: &str = "GVPJ1\n";
const MAX_DESCRIPTOR_BYTES: u64 = 64;
const MAX_SCENE_BYTES: usize = 1_000_000;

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
    let result = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(staging.join("assets/meshes"))?;
        std::fs::create_dir_all(staging.join("assets/scenes"))?;
        std::fs::write(staging.join("studio-scene.gvscene"), scene)?;
        std::fs::write(staging.join(DESCRIPTOR), VERSION)?;
        std::fs::rename(&staging, &root)
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(error.to_string());
    }
    Ok(root)
}

pub fn open(path: &Path) -> Result<PathBuf, String> {
    let root = absolute_path(path)?;
    let descriptor_path = root.join(DESCRIPTOR);
    let mut bytes = Vec::new();
    std::fs::File::open(descriptor_path)
        .and_then(|file| file.take(MAX_DESCRIPTOR_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_DESCRIPTOR_BYTES {
        return Err("Project descriptor exceeds size limit".into());
    }
    let descriptor = String::from_utf8(bytes).map_err(|error| error.to_string())?;
    if descriptor != VERSION && descriptor != "GVPJ1\r\n" {
        return Err("Unsupported G-VISION project descriptor".into());
    }
    if !root.join("assets/meshes").is_dir() || !root.join("assets/scenes").is_dir() {
        return Err("Project asset directories are missing".into());
    }
    let scene = std::fs::metadata(scene_path(&root)).map_err(|error| error.to_string())?;
    if !scene.is_file() {
        return Err("Project scene is not a file".into());
    }
    if scene.len() > MAX_SCENE_BYTES as u64 {
        return Err("Project scene exceeds the 1 MB size limit".into());
    }
    Ok(root)
}

pub fn scene_path(root: &Path) -> PathBuf {
    root.join("studio-scene.gvscene")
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

    #[test]
    fn project_descriptor_and_scene_are_created_and_opened() {
        let root = std::env::temp_dir().join(format!("gv-project-{}", uuid::Uuid::new_v4()));
        let scene = "GVSC1\n0 0 0 1 1 1\n";
        let created = create(&root, scene).unwrap();
        assert_eq!(created, open(&root).unwrap());
        assert_eq!(std::fs::read_to_string(scene_path(&root)).unwrap(), scene);
        assert!(create(&root, scene).is_err());
        std::fs::write(root.join(DESCRIPTOR), "GVPJ1\r\n").unwrap();
        assert_eq!(open(&root).unwrap(), root);
        std::fs::write(root.join(DESCRIPTOR), "GVPJ2\n").unwrap();
        assert!(open(&root).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
