use std::path::{Path, PathBuf};

const DESCRIPTOR: &str = "gvision.gvproject";
const VERSION: &str = "GVPJ1\n";

pub fn create(path: &Path, scene: &str) -> Result<PathBuf, String> {
    let root = absolute_path(path)?;
    if root.exists() {
        return Err("Choose a new, empty project folder".into());
    }
    std::fs::create_dir_all(root.join("assets/meshes")).map_err(|error| error.to_string())?;
    std::fs::create_dir_all(root.join("assets/scenes")).map_err(|error| error.to_string())?;
    std::fs::write(root.join("studio-scene.gvscene"), scene).map_err(|error| error.to_string())?;
    std::fs::write(root.join(DESCRIPTOR), VERSION).map_err(|error| error.to_string())?;
    Ok(root)
}

pub fn open(path: &Path) -> Result<PathBuf, String> {
    let root = absolute_path(path)?;
    let descriptor = std::fs::read_to_string(root.join(DESCRIPTOR)).map_err(|error| error.to_string())?;
    if descriptor != VERSION && descriptor != "GVPJ1\r\n" {
        return Err("Unsupported G-VISION project descriptor".into());
    }
    if !root.join("assets/meshes").is_dir() || !root.join("assets/scenes").is_dir() {
        return Err("Project asset directories are missing".into());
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
