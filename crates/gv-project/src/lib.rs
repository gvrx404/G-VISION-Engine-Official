use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

const DESCRIPTOR: &str = "gvision.gvproject";
const LEGACY_VERSION: &str = "GVPJ1\n";
const CURRENT_VERSION: &str = "GVPJ2\n";
const DEFAULT_STARTUP_SCENE: &str = "studio-scene.gvscene";
const MAX_DESCRIPTOR_BYTES: u64 = 256;
const MAX_SCENE_BYTES: usize = gv_core::scene::MAX_SCENE_DOCUMENT_BYTES;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectDescriptor {
    startup_scene: PathBuf,
}

/// Project root and decoded startup scene returned by a successful open.
#[derive(Debug)]
pub struct OpenedProject {
    pub root: PathBuf,
    /// Descriptor-selected, project-relative startup scene path.
    pub startup_scene: PathBuf,
    pub scene: gv_core::scene::SceneDocument,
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

/// Validate and create a new project folder with its starter scene and descriptor.
pub fn create(path: &Path, scene: &str) -> Result<PathBuf, String> {
    if scene.len() > MAX_SCENE_BYTES {
        return Err("Scene exceeds the 1 MB project scene limit".into());
    }
    let document =
        gv_core::scene::decode_document(scene).map_err(|error| format!("Project scene is invalid: {error}"))?;
    if !gv_core::scene::validate_hierarchy(&document.objects) {
        return Err("Project scene has an invalid object hierarchy".into());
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

/// Validate the descriptor and startup scene, then migrate a valid legacy descriptor.
pub fn open(path: &Path) -> Result<PathBuf, String> {
    open_document(path).map(|project| project.root)
}

/// Open a project and return the same bounded scene document used to validate it.
pub fn open_document(path: &Path) -> Result<OpenedProject, String> {
    open_document_inner(path, true)
}

/// Open and validate a project without migrating its descriptor on disk.
pub fn open_document_readonly(path: &Path) -> Result<OpenedProject, String> {
    open_document_inner(path, false)
}

fn open_document_inner(path: &Path, migrate: bool) -> Result<OpenedProject, String> {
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
    let scene = load_document(&root, &descriptor)?;

    if needs_migration && migrate {
        migrate_descriptor(&descriptor_path, &bytes, &descriptor.encode())?;
    }
    Ok(OpenedProject { root, startup_scene: descriptor.startup_scene, scene })
}

/// Load the descriptor-selected scene using the same bounded decoder as Studio.
/// Decode a project's descriptor-selected scene with the shared bounded scene codec.
pub fn load_scene(root: &Path) -> std::io::Result<gv_core::scene::SceneDocument> {
    let descriptor_path = root.join(DESCRIPTOR);
    let mut bytes = Vec::new();
    std::fs::File::open(descriptor_path)?.take(MAX_DESCRIPTOR_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_DESCRIPTOR_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Project descriptor exceeds size limit"));
    }
    let (descriptor, _) = ProjectDescriptor::parse(&bytes).map_err(|error| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("Invalid project descriptor: {error}"))
    })?;
    load_document(root, &descriptor).map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
}

/// Resolve an existing project-relative asset and reject traversal or symlinks outside the project.
pub fn resolve_asset(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    if relative.as_os_str().is_empty()
        || relative.components().any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err("Project asset path must contain only relative name components".into());
    }
    let canonical_root = root.canonicalize().map_err(|error| error.to_string())?;
    let candidate = canonical_root.join(relative);
    let canonical_asset = candidate.canonicalize().map_err(|error| error.to_string())?;
    if !canonical_asset.starts_with(&canonical_root) {
        return Err("Project asset resolves outside the project folder".into());
    }
    if !canonical_asset.is_file() {
        return Err("Project asset is not a file".into());
    }
    Ok(canonical_asset)
}

/// Validate every unique mesh referenced by a decoded project scene.
/// Missing, unsafe, unsupported and malformed files are all returned in stable order.
pub fn validate_scene_assets(root: &Path, document: &gv_core::scene::SceneDocument) -> Vec<String> {
    let mut issues = std::collections::BTreeSet::new();
    let canonical_root = match root.canonicalize() {
        Ok(path) => path,
        Err(error) => return vec![format!("Project root → {error}")],
    };
    let names =
        document.objects.iter().filter_map(|object| object.mesh.as_deref()).collect::<std::collections::BTreeSet<_>>();
    for name in names {
        if !gv_core::scene::valid_mesh_name(name) {
            issues.insert(format!("{name} → invalid project mesh name"));
            continue;
        }
        let relative = Path::new("assets/meshes").join(name);
        let path = match resolve_asset(root, &relative) {
            Ok(path) => path,
            Err(error) => {
                issues.insert(format!("{name} → {error}"));
                continue;
            }
        };
        if path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("gltf")) {
            match gv_assets::gltf_file::gltf_dependencies(&path) {
                Ok(dependencies) => {
                    for dependency in dependencies {
                        let dependency_name = dependency
                            .strip_prefix(&canonical_root)
                            .map(|path| path.to_string_lossy().replace('\\', "/"))
                            .unwrap_or_else(|_| dependency.to_string_lossy().into_owned());
                        let validation = dependency
                            .strip_prefix(&canonical_root)
                            .map_err(|_| "glTF dependency resolves outside the project folder".to_owned())
                            .and_then(|relative| resolve_asset(root, relative).map(|_| ()))
                            .map_err(|error| format!("{name} → {dependency_name}: {error}"));
                        if let Err(error) = validation {
                            issues.insert(error);
                        }
                    }
                }
                Err(error) => {
                    issues.insert(format!("{name} → glTF dependency scan failed: {error}"));
                }
            }
        }
        let validation = if path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("gvc")) {
            read_bounded_asset(&path).and_then(|bytes| {
                gv_terrain::cell::decode_mesh(&bytes)
                    .ok_or_else(|| "Terrain cell is invalid or has no visible geometry".into())
            })
        } else {
            gv_assets::mesh_loader::load_mesh_file(&path)
        };
        if let Err(error) = validation {
            issues.insert(format!("{name} → {error}"));
        }
    }
    issues.into_iter().collect()
}

fn read_bounded_asset(path: &Path) -> Result<Vec<u8>, String> {
    const LIMIT: usize = 256 * 1024 * 1024;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|error| error.to_string())?
        .take(LIMIT as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() > LIMIT {
        Err("Terrain cell exceeds 256 MiB".into())
    } else {
        Ok(bytes)
    }
}

fn load_document(root: &Path, descriptor: &ProjectDescriptor) -> Result<gv_core::scene::SceneDocument, String> {
    let canonical_scene = resolve_asset(root, &descriptor.startup_scene)
        .map_err(|error| format!("Project startup scene is invalid: {error}"))?;
    let mut bytes = Vec::new();
    std::fs::File::open(canonical_scene)
        .and_then(|file| file.take(MAX_SCENE_BYTES as u64 + 1).read_to_end(&mut bytes))
        .map_err(|error| error.to_string())?;
    if bytes.len() > MAX_SCENE_BYTES {
        return Err("Project scene exceeds the 1 MB size limit".into());
    }
    let text = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
    let document =
        gv_core::scene::decode_document(text).map_err(|error| format!("Project startup scene is invalid: {error}"))?;
    if !gv_core::scene::validate_hierarchy(&document.objects) {
        return Err("Project startup scene has an invalid object hierarchy".into());
    }
    Ok(document)
}

/// Return the descriptor-selected startup path, falling back to the conventional name.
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
        let loaded = load_scene(&root).unwrap();
        assert_eq!(loaded.objects.len(), 1);
        assert_eq!(loaded.objects[0].name, "Cube 01");
        assert_eq!(
            resolve_asset(&root, Path::new(DEFAULT_STARTUP_SCENE)).unwrap(),
            scene_path(&root).canonicalize().unwrap()
        );
        assert!(resolve_asset(&root, Path::new("../outside.gvscene")).is_err());
        assert!(create(&root, scene).is_err());
        std::fs::write(root.join(DESCRIPTOR), "GVPJ2\nstartup_scene=../outside.gvscene\n").unwrap();
        assert!(open(&root).unwrap_err().contains("project-local"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn invalid_scene_blocks_creation_and_legacy_migration() {
        let create_root = temporary_project("invalid-create");
        assert!(create(&create_root, "not a scene").unwrap_err().contains("scene is invalid"));
        assert!(!create_root.exists());

        let open_root = temporary_project("invalid-scene");
        std::fs::create_dir_all(open_root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(open_root.join("assets/scenes")).unwrap();
        std::fs::write(open_root.join(DESCRIPTOR), LEGACY_VERSION).unwrap();
        std::fs::write(open_root.join(DEFAULT_STARTUP_SCENE), "not a scene").unwrap();
        assert!(open(&open_root).unwrap_err().contains("startup scene is invalid"));
        assert_eq!(std::fs::read(open_root.join(DESCRIPTOR)).unwrap(), LEGACY_VERSION.as_bytes());
        assert!(!open_root.join(format!("{DESCRIPTOR}.pre-migration.bak")).exists());
        std::fs::remove_dir_all(open_root).unwrap();
    }

    #[test]
    fn invalid_hierarchy_blocks_project_creation_and_legacy_migration() {
        use glam::{Quat, Vec3};
        use gv_core::scene::{
            encode_document, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
        };

        let object_id = uuid::Uuid::from_u128(20);
        let document = SceneDocument {
            objects: vec![SceneObject {
                id: object_id,
                parent: Some(uuid::Uuid::from_u128(21)),
                name: "Orphaned child".into(),
                position: Vec3::ZERO,
                size: Vec3::ONE,
                rotation: Quat::IDENTITY,
                mesh: None,
                material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
                pbr_override: None,
                dynamic_body: true,
                script: SceneProgram::default(),
                camera: None,
            }],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        let scene = encode_document(&document);
        let create_root = temporary_project("orphan-create");
        assert!(create(&create_root, &scene).unwrap_err().contains("invalid object hierarchy"));
        assert!(!create_root.exists());

        let open_root = temporary_project("orphan-migration");
        std::fs::create_dir_all(open_root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(open_root.join("assets/scenes")).unwrap();
        std::fs::write(open_root.join(DESCRIPTOR), LEGACY_VERSION).unwrap();
        std::fs::write(open_root.join(DEFAULT_STARTUP_SCENE), scene).unwrap();
        assert!(open(&open_root).unwrap_err().contains("invalid object hierarchy"));
        assert_eq!(std::fs::read(open_root.join(DESCRIPTOR)).unwrap(), LEGACY_VERSION.as_bytes());
        assert!(!open_root.join(format!("{DESCRIPTOR}.pre-migration.bak")).exists());
        std::fs::remove_dir_all(open_root).unwrap();
    }

    #[test]
    fn legacy_project_descriptor_migrates_only_after_scene_validation_and_keeps_backup() {
        let root = temporary_project("migration");
        std::fs::create_dir_all(root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(root.join("assets/scenes")).unwrap();
        std::fs::write(root.join(DESCRIPTOR), "GVPJ1\n").unwrap();
        let scene = root.join(DEFAULT_STARTUP_SCENE);
        std::fs::write(&scene, "GVSC1\n0 0 0 1 1 1\n").unwrap();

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
    fn readonly_project_open_does_not_migrate_legacy_descriptor() {
        let root = temporary_project("readonly-legacy");
        std::fs::create_dir_all(root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(root.join("assets/scenes")).unwrap();
        std::fs::write(root.join(DESCRIPTOR), LEGACY_VERSION).unwrap();
        std::fs::write(root.join(DEFAULT_STARTUP_SCENE), "GVSC1\n0 0 0 1 1 1\n").unwrap();

        let opened = open_document_readonly(&root).unwrap();

        assert_eq!(opened.scene.objects.len(), 1);
        assert_eq!(std::fs::read(root.join(DESCRIPTOR)).unwrap(), LEGACY_VERSION.as_bytes());
        assert!(!root.join(format!("{DESCRIPTOR}.pre-migration.bak")).exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_open_uses_the_descriptor_selected_startup_scene() {
        let root = temporary_project("custom-startup");
        std::fs::create_dir_all(root.join("assets/meshes")).unwrap();
        std::fs::create_dir_all(root.join("assets/scenes")).unwrap();
        std::fs::write(root.join(DESCRIPTOR), "GVPJ2\nstartup_scene=entry.gvscene\n").unwrap();
        let startup = root.join("entry.gvscene");
        std::fs::write(&startup, "GVSC1\n0 0 0 1 1 1\n").unwrap();

        assert_eq!(open(&root).unwrap(), root);
        assert_eq!(scene_path(&root), startup);
        assert_eq!(load_scene(&root).unwrap().objects.len(), 1);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn opened_project_scene_runs_in_the_shared_headless_playback() {
        use glam::{Quat, Vec3};
        use gv_core::scene::{
            encode_document, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
            DEFAULT_SCENE_MATERIAL,
        };
        use gv_core::visual_script::playback::{Playback, TickResult};
        use gv_core::visual_script::{Action, Condition, Event, Link, Script};
        use std::time::Duration;

        let root = temporary_project("shared-playback");
        let object = SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Runtime target".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: DEFAULT_SCENE_MATERIAL,
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::Links(
                Script::compile(&[Link {
                    event: Event::Start,
                    condition: Condition::Always,
                    action: Action::Emission(0.75),
                }])
                .unwrap(),
            ),
            camera: None,
        };
        let scene = encode_document(&SceneDocument {
            objects: vec![object],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        });
        create(&root, &scene).unwrap();

        let mut project = open_document(&root).unwrap();
        let mut playback = Playback::prepare(&project.scene.objects).unwrap();
        assert_eq!(playback.tick_debug(&mut project.scene.objects, Duration::ZERO, |_, _| false), TickResult::Complete);
        assert_eq!(project.scene.objects[0].material[3], 0.75);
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
        std::fs::write(conflict.join(DEFAULT_STARTUP_SCENE), "GVSC1\n0 0 0 1 1 1\n").unwrap();
        std::fs::write(conflict.join(format!("{DESCRIPTOR}.pre-migration.bak")), b"different backup").unwrap();
        assert!(open(&conflict).unwrap_err().contains("already exists and differs"));
        assert_eq!(std::fs::read(conflict.join(DESCRIPTOR)).unwrap(), b"GVPJ1\n");
        std::fs::remove_dir_all(conflict).unwrap();
    }

    #[test]
    fn scene_asset_preflight_reports_unique_missing_and_corrupt_assets_in_stable_order() {
        use glam::{Quat, Vec3};
        use gv_core::scene::{
            encode_document, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
        };

        let object = |name: &str, mesh: &str| SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: name.into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: Some(mesh.into()),
            material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
            pbr_override: None,
            dynamic_body: false,
            script: SceneProgram::default(),
            camera: None,
        };
        let root = temporary_project("asset-preflight");
        let scene = encode_document(&SceneDocument {
            objects: vec![
                object("Missing A", "a_missing.obj"),
                object("Corrupt", "broken.obj"),
                object("Missing B", "a_missing.obj"),
            ],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        });
        create(&root, &scene).unwrap();
        std::fs::write(root.join("assets/meshes/broken.obj"), "v NaN 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();

        let project = open_document(&root).unwrap();
        let issues = validate_scene_assets(&project.root, &project.scene);
        assert_eq!(issues.len(), 2);
        assert!(issues[0].starts_with("a_missing.obj →"));
        assert!(issues[1].starts_with("broken.obj →"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn scene_asset_preflight_reports_missing_gltf_sidecars() {
        use glam::{Quat, Vec3};
        use gv_core::scene::{
            encode_document, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
        };

        let root = temporary_project("gltf-sidecar-preflight");
        let object = SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "External buffer mesh".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: Some("external.gltf".into()),
            material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
            pbr_override: None,
            dynamic_body: false,
            script: SceneProgram::default(),
            camera: None,
        };
        let scene = encode_document(&SceneDocument {
            objects: vec![object],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        });
        create(&root, &scene).unwrap();
        let source = include_str!("../../../assets/meshes/Tetrahedron.gltf")
            .replace("data:application/octet-stream;base64,", "missing_buffer.bin");
        std::fs::write(root.join("assets/meshes/external.gltf"), source).unwrap();

        let project = open_document(&root).unwrap();
        let issues = validate_scene_assets(&project.root, &project.scene);
        assert!(issues.iter().any(|issue| issue.contains("missing_buffer.bin")), "{issues:?}");
        std::fs::remove_dir_all(root).unwrap();
    }
}
