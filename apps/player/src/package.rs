use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::Read,
    path::{Component, Path, PathBuf},
};

const MAX_PACKAGE_ENTRIES: usize = 100_000;
const MAX_PACKAGE_BYTES: u64 = 20 * 1024 * 1024 * 1024;
const MAX_PACKAGE_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
const PACKAGE_MANIFEST: &str = "PACKAGE.json";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PackageManifest {
    schema_version: u32,
    files: Vec<PackageFile>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PackageFile {
    path: String,
    bytes: u64,
    sha256: String,
}

/// Build a standalone folder containing the player executable and a complete validated project.
/// The destination must not exist; staging and publication happen in its parent directory.
pub fn package_project(project_root: &Path, output: &Path, executable: &Path) -> Result<PathBuf, String> {
    let project = gv_project::open_document_readonly(project_root)?;
    let canonical_project_root = project.root.canonicalize().map_err(|error| format!("Project root: {error}"))?;
    gv_viewport::prepare_project_scene(&project.root, &project.scene)?;
    let executable = executable.canonicalize().map_err(|error| format!("Player executable: {error}"))?;
    if !executable.is_file() {
        return Err("Player executable is not a regular file".into());
    }

    let requested = if output.is_absolute() {
        output.to_owned()
    } else {
        std::env::current_dir().map_err(|error| error.to_string())?.join(output)
    };
    let name = requested.file_name().ok_or("Package destination needs a folder name")?;
    let parent = requested
        .parent()
        .ok_or("Package destination needs a parent folder")?
        .canonicalize()
        .map_err(|error| format!("Package destination parent: {error}"))?;
    let destination = parent.join(name);
    match std::fs::symlink_metadata(&destination) {
        Ok(_) => return Err("Package destination already exists; choose a new folder".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Inspect package destination: {error}")),
    }
    if destination.starts_with(&canonical_project_root) || canonical_project_root.starts_with(&destination) {
        return Err("Package destination must be outside the source project".into());
    }

    let (entry_count, file_count, byte_count) = measure_tree(&canonical_project_root)?;
    if entry_count > MAX_PACKAGE_ENTRIES || byte_count > MAX_PACKAGE_BYTES {
        return Err(format!(
            "Project package exceeds limits ({entry_count} entries, {file_count} files, {byte_count} bytes; limits are {MAX_PACKAGE_ENTRIES} entries and {MAX_PACKAGE_BYTES} bytes)"
        ));
    }

    let staging = parent.join(format!(".gv-player-package-{}.tmp", uuid::Uuid::new_v4()));
    std::fs::create_dir(&staging).map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        let packaged_project = staging.join("project");
        copy_tree(&canonical_project_root, &packaged_project)?;
        let staged_project = gv_project::open_document_readonly(&packaged_project)
            .map_err(|error| format!("Staged project validation: {error}"))?;
        gv_viewport::prepare_project_scene(&staged_project.root, &staged_project.scene)
            .map_err(|error| format!("Staged project render preparation: {error}"))?;
        preflight_player_play(&staged_project.root)
            .map_err(|error| format!("Staged Player Play validation: {error}"))?;
        let player_name = if cfg!(windows) { "gv-player.exe" } else { "gv-player" };
        std::fs::copy(executable, staging.join(player_name))
            .map_err(|error| format!("Copy player executable: {error}"))?;
        let run_instructions = if cfg!(windows) {
            format!("Run .\\{player_name} --project .\\project\r\n")
        } else {
            format!("Run ./{player_name} --project ./project\n")
        };
        std::fs::write(staging.join("RUN.txt"), run_instructions)
            .map_err(|error| format!("Write package manifest: {error}"))?;
        let manifest = make_manifest(&staging)?;
        let manifest_bytes = encode_manifest(&manifest)?;
        std::fs::write(staging.join(PACKAGE_MANIFEST), manifest_bytes)
            .map_err(|error| format!("Write package inventory: {error}"))?;
        std::fs::rename(&staging, &destination).map_err(|error| format!("Publish package: {error}"))?;
        Ok(())
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(error);
    }
    Ok(destination)
}

/// Verify the package's bounded file inventory and SHA-256 checksums.
/// Paths and the complete tree are checked so an unlisted file cannot silently ship.
pub fn verify_package(root: &Path) -> Result<usize, String> {
    let root = root.canonicalize().map_err(|error| format!("Package folder: {error}"))?;
    if !root.is_dir() {
        return Err("Package path is not a folder".into());
    }
    let manifest_path = root.join(PACKAGE_MANIFEST);
    let bytes = read_bounded_file(&manifest_path, MAX_PACKAGE_MANIFEST_BYTES)?;
    let manifest: PackageManifest =
        serde_json::from_slice(&bytes).map_err(|error| format!("Package inventory: {error}"))?;
    if manifest.schema_version != 1 {
        return Err(format!("Unsupported package inventory schema {}", manifest.schema_version));
    }
    if manifest.files.len() > MAX_PACKAGE_ENTRIES {
        return Err("Package inventory exceeds the file limit".into());
    }
    let mut expected = BTreeMap::new();
    let mut total = 0u64;
    for file in manifest.files {
        let relative = Path::new(&file.path);
        if relative.as_os_str().is_empty()
            || relative.is_absolute()
            || relative.components().any(|component| !matches!(component, Component::Normal(_)))
            || file.path.contains('\\')
            || file.sha256.len() != 64
            || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(format!("Invalid package inventory entry: {:?}", file.path));
        }
        if expected.insert(file.path.clone(), (file.bytes, file.sha256)).is_some() {
            return Err(format!("Duplicate package inventory path: {}", file.path));
        }
        total = total.checked_add(file.bytes).ok_or("Package inventory byte count overflow")?;
        if total > MAX_PACKAGE_BYTES {
            return Err("Package inventory exceeds the byte limit".into());
        }
    }
    let actual = inventory_files(&root, true)?;
    if expected.len() != actual.len() {
        return Err(format!("Package file count mismatch: inventory {}, folder {}", expected.len(), actual.len()));
    }
    for (path, (length, digest)) in actual {
        match expected.get(&path) {
            Some((expected_length, expected_digest)) if *expected_length == length && *expected_digest == digest => {}
            Some(_) => return Err(format!("Package file checksum or size mismatch: {path}")),
            None => return Err(format!("File is absent from package inventory: {path}")),
        }
    }
    let player_name = if cfg!(windows) { "gv-player.exe" } else { "gv-player" };
    for required in [player_name, "RUN.txt", "project/gvision.gvproject"] {
        if !expected.contains_key(required) {
            return Err(format!("Package is missing required file: {required}"));
        }
    }
    let project = gv_project::open_document_readonly(&root.join("project"))
        .map_err(|error| format!("Packaged project is invalid: {error}"))?;
    gv_viewport::prepare_project_scene(&project.root, &project.scene)
        .map_err(|error| format!("Packaged project render preparation failed: {error}"))?;
    preflight_player_play(&project.root).map_err(|error| format!("Packaged Player Play validation failed: {error}"))?;
    Ok(expected.len())
}

fn preflight_player_play(root: &Path) -> Result<(), String> {
    let mut player = super::Player::open(root, None)?;
    player.start_play();
    if let Some(error) = player.simulation_error.as_ref() {
        return Err(error.clone());
    }
    if player.simulation.is_none() {
        return Err("Player did not create a PlaySession".into());
    }
    Ok(())
}

fn make_manifest(root: &Path) -> Result<PackageManifest, String> {
    let files = inventory_files(root, false)?
        .into_iter()
        .map(|(path, (bytes, sha256))| PackageFile { path, bytes, sha256 })
        .collect();
    Ok(PackageManifest { schema_version: 1, files })
}

fn encode_manifest(manifest: &PackageManifest) -> Result<Vec<u8>, String> {
    let bytes = serde_json::to_vec_pretty(manifest).map_err(|error| error.to_string())?;
    if bytes.len() > MAX_PACKAGE_MANIFEST_BYTES {
        return Err("Package inventory exceeds 16 MiB".into());
    }
    Ok(bytes)
}

fn inventory_files(root: &Path, require_manifest: bool) -> Result<BTreeMap<String, (u64, String)>, String> {
    let mut directories = vec![root.to_owned()];
    let mut files = BTreeMap::new();
    let mut entries = 0usize;
    let mut bytes = 0u64;
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(&directory).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            entries = entries.checked_add(1).ok_or("Package entry count overflow")?;
            if entries > MAX_PACKAGE_ENTRIES {
                return Err("Package exceeds the entry limit".into());
            }
            let kind = entry.file_type().map_err(|error| error.to_string())?;
            if kind.is_symlink() {
                return Err(format!("Package refuses symlink: {}", entry.path().display()));
            }
            if kind.is_dir() {
                directories.push(entry.path());
                continue;
            }
            if !kind.is_file() {
                return Err(format!("Package refuses special file: {}", entry.path().display()));
            }
            let relative = entry.path().strip_prefix(root).map_err(|error| error.to_string())?.to_owned();
            let name = relative.to_str().ok_or("Package path is not valid UTF-8")?.replace('\\', "/");
            if name == PACKAGE_MANIFEST {
                if require_manifest {
                    continue;
                }
                return Err("Package inventory file already exists in staging folder".into());
            }
            let metadata_length = entry.metadata().map_err(|error| error.to_string())?.len();
            if metadata_length > MAX_PACKAGE_BYTES.saturating_sub(bytes) {
                return Err("Package exceeds the byte limit".into());
            }
            let (length, digest) = hash_file(&entry.path())?;
            if length != metadata_length {
                return Err(format!("Package file changed during inventory: {name}"));
            }
            bytes = bytes.checked_add(length).ok_or("Package byte count overflow")?;
            if bytes > MAX_PACKAGE_BYTES {
                return Err("Package exceeds the byte limit".into());
            }
            files.insert(name, (length, digest));
        }
    }
    Ok(files)
}

fn hash_file(path: &Path) -> Result<(u64, String), String> {
    let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut hasher = Sha256::new();
    let mut length = 0u64;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut chunk).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        length = length.checked_add(read as u64).ok_or("Package file size overflow")?;
        if length > MAX_PACKAGE_BYTES {
            return Err("Package file exceeds the byte limit".into());
        }
        hasher.update(&chunk[..read]);
    }
    let digest = hasher.finalize();
    let hex = digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    Ok((length, hex))
}

fn read_bounded_file(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let metadata = std::fs::symlink_metadata(path).map_err(|error| error.to_string())?;
    if !metadata.file_type().is_file() || metadata.len() > limit as u64 {
        return Err("Package inventory is not a regular file or exceeds 16 MiB".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|error| error.to_string())?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() > limit {
        return Err("Package inventory exceeds 16 MiB".into());
    }
    Ok(bytes)
}

fn measure_tree(root: &Path) -> Result<(usize, usize, u64), String> {
    let mut directories = vec![root.to_owned()];
    let mut entries = 0usize;
    let mut files = 0usize;
    let mut bytes = 0u64;
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(&directory).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            entries = entries.checked_add(1).ok_or("Project entry count overflow")?;
            if entries > MAX_PACKAGE_ENTRIES {
                return Ok((entries, files, bytes));
            }
            let kind = entry.file_type().map_err(|error| error.to_string())?;
            if kind.is_symlink() {
                return Err(format!("Project package refuses symlink: {}", entry.path().display()));
            }
            if kind.is_dir() {
                directories.push(entry.path());
            } else if kind.is_file() {
                files = files.checked_add(1).ok_or("Project file count overflow")?;
                bytes = bytes
                    .checked_add(entry.metadata().map_err(|error| error.to_string())?.len())
                    .ok_or("Project package byte count overflow")?;
                if bytes > MAX_PACKAGE_BYTES {
                    return Ok((entries, files, bytes));
                }
            } else {
                return Err(format!("Project package refuses special file: {}", entry.path().display()));
            }
        }
    }
    Ok((entries, files, bytes))
}

fn copy_tree(source: &Path, destination: &Path) -> Result<(), String> {
    let mut directories = vec![(source.to_owned(), destination.to_owned())];
    let mut entries = 0usize;
    let mut bytes = 0u64;
    while let Some((source_dir, destination_dir)) = directories.pop() {
        std::fs::create_dir(&destination_dir).map_err(|error| error.to_string())?;
        for entry in std::fs::read_dir(&source_dir).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            entries = entries.checked_add(1).ok_or("Project entry count overflow")?;
            if entries > MAX_PACKAGE_ENTRIES {
                return Err("Project changed during packaging and exceeded the entry limit".into());
            }
            let kind = entry.file_type().map_err(|error| error.to_string())?;
            if kind.is_symlink() {
                return Err(format!("Project changed during packaging; found symlink {}", entry.path().display()));
            }
            let target = destination_dir.join(entry.file_name());
            if kind.is_dir() {
                directories.push((entry.path(), target));
            } else if kind.is_file() {
                let expected_size = entry.metadata().map_err(|error| error.to_string())?.len();
                bytes = bytes.checked_add(expected_size).ok_or("Project package byte count overflow")?;
                if bytes > MAX_PACKAGE_BYTES {
                    return Err("Project changed during packaging and exceeded package limits".into());
                }
                let copied_size = std::fs::copy(entry.path(), target).map_err(|error| error.to_string())?;
                if copied_size != expected_size {
                    return Err(format!("Project changed during packaging: {} changed size", entry.path().display()));
                }
            } else {
                return Err(format!("Project changed during packaging; found special file {}", entry.path().display()));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refresh_manifest(root: &Path) {
        let files = inventory_files(root, true)
            .expect("the package files should be inventoryable")
            .into_iter()
            .map(|(path, (bytes, sha256))| PackageFile { path, bytes, sha256 })
            .collect();
        let manifest = PackageManifest { schema_version: 1, files };
        std::fs::write(root.join(PACKAGE_MANIFEST), encode_manifest(&manifest).expect("manifest should encode"))
            .expect("package manifest should update");
    }

    #[test]
    fn valid_project_packages_atomically_and_existing_output_is_preserved() {
        let base = std::env::temp_dir().join(format!("gv-player-package-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("source-project");
        let output = base.join("package");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        std::fs::write(project_root.join("assets/meshes/readme.asset"), "project asset payload").unwrap();

        let executable = std::env::current_exe().unwrap();
        assert_eq!(package_project(&project_root, &output, &executable).unwrap(), output.canonicalize().unwrap());
        assert!(output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" }).is_file());
        assert!(output.join("project/gvision.gvproject").is_file());
        let run_instructions = std::fs::read_to_string(output.join("RUN.txt")).unwrap();
        assert!(run_instructions.contains(if cfg!(windows) {
            "gv-player.exe --project .\\project"
        } else {
            "./gv-player --project ./project"
        }));
        assert_eq!(
            std::fs::read_to_string(output.join("project/assets/meshes/readme.asset")).unwrap(),
            "project asset payload"
        );
        assert_eq!(gv_project::open_document(&output.join("project")).unwrap().scene.objects.len(), 1);
        assert_eq!(verify_package(&output).unwrap(), 5);
        let manifest: PackageManifest =
            serde_json::from_slice(&std::fs::read(output.join(PACKAGE_MANIFEST)).unwrap()).unwrap();
        assert_eq!(manifest.schema_version, 1);
        assert!(manifest.files.iter().any(|file| file.path == "project/assets/meshes/readme.asset"));

        std::fs::write(output.join("keep.txt"), "do not replace").unwrap();
        assert!(package_project(&project_root, &output, &executable).unwrap_err().contains("already exists"));
        assert_eq!(std::fs::read_to_string(output.join("keep.txt")).unwrap(), "do not replace");
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn repeated_packaging_has_a_deterministic_file_inventory() {
        let base = std::env::temp_dir().join(format!("gv-player-package-repeat-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("source-project");
        let first = base.join("first-package");
        let second = base.join("second-package");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        std::fs::write(project_root.join("assets/meshes/stable.asset"), "same source bytes").unwrap();
        let executable = std::env::current_exe().unwrap();

        package_project(&project_root, &first, &executable).unwrap();
        package_project(&project_root, &second, &executable).unwrap();

        assert_eq!(
            std::fs::read(first.join(PACKAGE_MANIFEST)).unwrap(),
            std::fs::read(second.join(PACKAGE_MANIFEST)).unwrap()
        );
        assert_eq!(verify_package(&first).unwrap(), verify_package(&second).unwrap());
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn package_verification_detects_tampering_and_unlisted_files() {
        let base = std::env::temp_dir().join(format!("gv-player-package-verify-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("project-source");
        let output = base.join("package");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap();

        std::fs::write(output.join("RUN.txt"), "modified instructions").unwrap();
        assert!(verify_package(&output).unwrap_err().contains("RUN.txt"));
        std::fs::write(output.join("RUN.txt"), "restored").unwrap();
        assert!(verify_package(&output).unwrap_err().contains("RUN.txt"));
        std::fs::remove_file(output.join("RUN.txt")).unwrap();
        std::fs::write(output.join("unlisted.txt"), "extra").unwrap();
        assert!(verify_package(&output).unwrap_err().contains("absent from package inventory"));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn package_verification_rejects_an_inventory_missing_required_runtime_files() {
        let base = std::env::temp_dir().join(format!("gv-player-package-required-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("project-source");
        let output = base.join("package");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        let executable = std::env::current_exe().unwrap();
        package_project(&project_root, &output, &executable).unwrap();

        let player_name = if cfg!(windows) { "gv-player.exe" } else { "gv-player" };
        std::fs::remove_file(output.join(player_name)).unwrap();
        refresh_manifest(&output);
        assert!(verify_package(&output).unwrap_err().contains("Package is missing required file"));

        std::fs::copy(&executable, output.join(player_name)).unwrap();
        std::fs::remove_file(output.join("project/gvision.gvproject")).unwrap();
        refresh_manifest(&output);
        assert!(verify_package(&output).unwrap_err().contains("project/gvision.gvproject"));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn package_verification_rejects_a_rehashed_project_with_an_invalid_mesh() {
        let base = std::env::temp_dir().join(format!("gv-player-package-invalid-mesh-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("project-source");
        let output = base.join("package");
        let scene = gv_core::scene::SceneDocument {
            objects: vec![gv_core::scene::SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "Referenced mesh".into(),
                position: glam::Vec3::ZERO,
                size: glam::Vec3::ONE,
                rotation: glam::Quat::IDENTITY,
                mesh: Some("triangle.obj".into()),
                material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
                pbr_override: None,
                dynamic_body: false,
                script: gv_core::scene::SceneProgram::default(),
                camera: None,
            }],
            sun: gv_core::scene::SunSettings::default(),
            point: gv_core::scene::PointSettings::default(),
            spot: gv_core::scene::SpotSettings::default(),
        };
        gv_project::create(&project_root, &gv_core::scene::encode_document(&scene)).unwrap();
        std::fs::write(project_root.join("assets/meshes/triangle.obj"), "v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n")
            .unwrap();
        package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap();

        std::fs::write(output.join("project/assets/meshes/triangle.obj"), "not a mesh").unwrap();
        refresh_manifest(&output);
        let error = verify_package(&output).unwrap_err();
        assert!(error.contains("Packaged project render preparation failed"), "{error}");
        assert!(error.contains("triangle.obj"), "{error}");
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn package_verification_rejects_traversal_in_inventory_paths() {
        let base = std::env::temp_dir().join(format!("gv-player-package-path-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("project-source");
        let output = base.join("package");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap();

        let manifest_path = output.join(PACKAGE_MANIFEST);
        let mut manifest: PackageManifest = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        manifest.files[0].path = "../outside.txt".into();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_package(&output).unwrap_err().contains("Invalid package inventory entry"));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn packaging_rejects_an_inventory_larger_than_the_verifier_limit() {
        let long_path = "x".repeat(512);
        let manifest = PackageManifest {
            schema_version: 1,
            files: (0..33_000)
                .map(|_| PackageFile { path: long_path.clone(), bytes: 0, sha256: "0".repeat(64) })
                .collect(),
        };

        assert!(encode_manifest(&manifest).unwrap_err().contains("exceeds 16 MiB"));
    }

    #[test]
    fn invalid_project_fails_before_creating_staging_or_output() {
        let base = std::env::temp_dir().join(format!("gv-player-package-invalid-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("source-project");
        let output = base.join("package");
        std::fs::create_dir_all(&base).unwrap();
        let invalid_scene = gv_core::scene::SceneDocument {
            objects: vec![gv_core::scene::SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "Missing mesh".into(),
                position: glam::Vec3::ZERO,
                size: glam::Vec3::ONE,
                rotation: glam::Quat::IDENTITY,
                mesh: Some("missing.obj".into()),
                material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
                pbr_override: None,
                dynamic_body: false,
                script: gv_core::scene::SceneProgram::default(),
                camera: None,
            }],
            sun: gv_core::scene::SunSettings::default(),
            point: gv_core::scene::PointSettings::default(),
            spot: gv_core::scene::SpotSettings::default(),
        };
        gv_project::create(&project_root, &gv_core::scene::encode_document(&invalid_scene)).unwrap();

        let error = package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap_err();
        assert!(error.contains("missing.obj"), "{error}");
        assert!(!output.exists());
        assert!(std::fs::read_dir(&base).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn packaging_rejects_a_project_that_cannot_start_its_shared_play_session() {
        let base = std::env::temp_dir().join(format!("gv-player-package-invalid-play-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("source-project");
        let output = base.join("package");
        let script = gv_core::visual_script::Script::compile(&[gv_core::visual_script::Link {
            event: gv_core::visual_script::Event::Start,
            condition: Default::default(),
            action: gv_core::visual_script::Action::Impulse([0.0, 5.0, 0.0]),
        }])
        .unwrap();
        let scene = gv_core::scene::SceneDocument {
            objects: vec![gv_core::scene::SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "Static target".into(),
                position: glam::Vec3::ZERO,
                size: glam::Vec3::ONE,
                rotation: glam::Quat::IDENTITY,
                mesh: None,
                material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
                pbr_override: None,
                dynamic_body: false,
                script: gv_core::scene::SceneProgram::Links(script),
                camera: None,
            }],
            sun: gv_core::scene::SunSettings::default(),
            point: gv_core::scene::PointSettings::default(),
            spot: gv_core::scene::SpotSettings::default(),
        };
        gv_project::create(&project_root, &gv_core::scene::encode_document(&scene)).unwrap();

        let error = package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap_err();
        assert!(error.contains("Apply impulse needs a dynamic primitive"), "{error}");
        assert!(!output.exists());
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn package_destination_inside_project_is_rejected() {
        let base = std::env::temp_dir().join(format!("gv-player-package-nested-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("source-project");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(
            &project_root,
            &gv_core::scene::encode_document(&gv_core::scene::SceneDocument {
                objects: vec![gv_core::scene::SceneObject {
                    id: uuid::Uuid::new_v4(),
                    parent: None,
                    name: "Primitive".into(),
                    position: glam::Vec3::ZERO,
                    size: glam::Vec3::ONE,
                    rotation: glam::Quat::IDENTITY,
                    mesh: None,
                    material: gv_core::scene::DEFAULT_SCENE_MATERIAL,
                    pbr_override: None,
                    dynamic_body: false,
                    script: gv_core::scene::SceneProgram::default(),
                    camera: None,
                }],
                sun: gv_core::scene::SunSettings::default(),
                point: gv_core::scene::PointSettings::default(),
                spot: gv_core::scene::SpotSettings::default(),
            }),
        )
        .unwrap();

        let output = project_root.join("build");
        let error = package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap_err();
        assert!(error.contains("outside the source project"), "{error}");
        assert!(!output.exists());
        std::fs::remove_dir_all(base).unwrap();
    }
}
