use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::Read,
    path::{Component, Path, PathBuf},
};

const MAX_PACKAGE_ENTRIES: usize = 100_000;
const MAX_PACKAGE_BYTES: u64 = 20 * 1024 * 1024 * 1024;
const PACKAGE_MANIFEST: &str = "PACKAGE.json";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PackageManifest {
    schema_version: u32,
    player_version: String,
    target: String,
    dependencies: Vec<String>,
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
    let issues = gv_project::validate_scene_assets(&project.root, &project.scene);
    if !issues.is_empty() {
        return Err(format!("Project asset preflight failed: {}", issues.join("; ")));
    }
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
        let copied_inputs = copy_runtime_project_inputs(&project, &packaged_project)?;
        let copied_project = gv_project::open_document_readonly(&packaged_project)
            .map_err(|error| format!("Staged project validation: {error}"))?;
        let copied_issues = gv_project::validate_scene_assets(&copied_project.root, &copied_project.scene);
        if !copied_issues.is_empty() {
            return Err(format!("Staged project asset preflight failed: {}", copied_issues.join("; ")));
        }
        let mut packaged_scene = copied_project.scene;
        let startup_scene = gv_project::resolve_asset(&copied_project.root, &copied_project.startup_scene)?;
        let legacy_bytes = read_bounded_file(&startup_scene, gv_core::scene::MAX_SCENE_DOCUMENT_BYTES)?;
        if legacy_bytes.starts_with(b"GVSC1\n") || legacy_bytes.starts_with(b"GVSC2\n") {
            assign_stable_legacy_object_ids(&mut packaged_scene);
        }
        cook_referenced_meshes(&copied_project.root, &mut packaged_scene)?;
        std::fs::write(startup_scene, gv_core::scene::encode_document(&packaged_scene))
            .map_err(|error| format!("Write cooked startup scene: {error}"))?;
        let staged_project = gv_project::open_document_readonly(&packaged_project)
            .map_err(|error| format!("Cooked project validation: {error}"))?;
        let staged_issues = gv_project::validate_scene_assets(&staged_project.root, &staged_project.scene);
        if !staged_issues.is_empty() {
            return Err(format!("Cooked project asset preflight failed: {}", staged_issues.join("; ")));
        }
        gv_viewport::prepare_project_scene(&staged_project.root, &staged_project.scene)
            .map_err(|error| format!("Cooked project render preparation: {error}"))?;
        let dependencies = project_dependencies(&staged_project.root, &staged_project.scene)?;
        let retained = dependencies
            .iter()
            .filter_map(|dependency| dependency.strip_prefix("project/"))
            .map(PathBuf::from)
            .collect::<std::collections::BTreeSet<_>>();
        for relative in copied_inputs {
            if relative != Path::new("gvision.gvproject")
                && relative != staged_project.startup_scene
                && !retained.contains(&relative)
            {
                std::fs::remove_file(packaged_project.join(relative))
                    .map_err(|error| format!("Remove cooked source from runtime package: {error}"))?;
            }
        }
        let player_name = if cfg!(windows) { "gv-player.exe" } else { "gv-player" };
        std::fs::copy(executable, staging.join(player_name))
            .map_err(|error| format!("Copy player executable: {error}"))?;
        let run_instructions = if cfg!(windows) {
            format!(
                "Verify .\\{player_name} --verify-package .\r\nRun .\\{player_name} --project .\\project\r\nControls: RMB orbit, MMB pan, wheel zoom, WASD/QE fly, Shift fast, Space interact (focus viewport first).\r\n"
            )
        } else {
            format!(
                "Verify ./{player_name} --verify-package .\nRun ./{player_name} --project ./project\nControls: RMB orbit, MMB pan, wheel zoom, WASD/QE fly, Shift fast, Space interact (focus viewport first).\n"
            )
        };
        std::fs::write(staging.join("RUN.txt"), run_instructions)
            .map_err(|error| format!("Write package manifest: {error}"))?;
        let manifest = make_manifest(&staging, dependencies)?;
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?;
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
    let metadata = std::fs::symlink_metadata(root).map_err(|error| format!("Package folder: {error}"))?;
    if !metadata.file_type().is_dir() {
        return Err("Package path must be a real folder, not a symlink".into());
    }
    let root = root.canonicalize().map_err(|error| format!("Package folder: {error}"))?;
    let manifest_path = root.join(PACKAGE_MANIFEST);
    let bytes = read_bounded_file(&manifest_path, 16 * 1024 * 1024)?;
    let manifest: PackageManifest =
        serde_json::from_slice(&bytes).map_err(|error| format!("Package inventory: {error}"))?;
    if manifest.schema_version != 1 {
        return Err(format!("Unsupported package inventory schema {}", manifest.schema_version));
    }
    if manifest.player_version != env!("CARGO_PKG_VERSION") {
        return Err(format!("Package Player version {} does not match this executable", manifest.player_version));
    }
    let target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    if manifest.target != target {
        return Err(format!("Package target {} does not match this executable target {target}", manifest.target));
    }
    if manifest.dependencies.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("Package dependencies must be uniquely sorted".into());
    }
    if manifest.files.windows(2).any(|pair| pair[0].path >= pair[1].path) {
        return Err("Package files must be uniquely sorted".into());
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
    for dependency in manifest.dependencies {
        let relative = Path::new(&dependency);
        if relative.is_absolute()
            || relative.components().any(|component| !matches!(component, Component::Normal(_)))
            || dependency.contains('\\')
            || !dependency.starts_with("project/")
            || !expected.contains_key(&dependency)
        {
            return Err(format!("Invalid or missing project dependency: {dependency:?}"));
        }
    }
    Ok(expected.len())
}

fn make_manifest(root: &Path, dependencies: Vec<String>) -> Result<PackageManifest, String> {
    let files = inventory_files(root, false)?
        .into_iter()
        .map(|(path, (bytes, sha256))| PackageFile { path, bytes, sha256 })
        .collect();
    Ok(PackageManifest {
        schema_version: 1,
        player_version: env!("CARGO_PKG_VERSION").into(),
        target: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        dependencies,
        files,
    })
}

fn project_dependencies(root: &Path, document: &gv_core::scene::SceneDocument) -> Result<Vec<String>, String> {
    let canonical_root = root.canonicalize().map_err(|error| error.to_string())?;
    let names =
        document.objects.iter().filter_map(|object| object.mesh.clone()).collect::<std::collections::BTreeSet<_>>();
    let mut dependencies = std::collections::BTreeSet::new();
    for name in names {
        let mesh = gv_project::resolve_asset(root, &Path::new("assets/meshes").join(name))?;
        let relative = mesh.strip_prefix(&canonical_root).map_err(|_| "Mesh resolves outside the project")?;
        dependencies
            .insert(format!("project/{}", relative.to_str().ok_or("Mesh path is not UTF-8")?.replace('\\', "/")));
        if mesh.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("gltf")) {
            for sidecar in gv_assets::gltf_file::gltf_dependencies(&mesh)? {
                let sidecar = gv_project::resolve_asset(
                    root,
                    sidecar.strip_prefix(&canonical_root).map_err(|_| "glTF sidecar resolves outside the project")?,
                )?;
                let relative =
                    sidecar.strip_prefix(&canonical_root).map_err(|_| "Sidecar resolves outside the project")?;
                dependencies.insert(format!(
                    "project/{}",
                    relative.to_str().ok_or("Sidecar path is not UTF-8")?.replace('\\', "/")
                ));
            }
        }
    }
    Ok(dependencies.into_iter().collect())
}

fn cook_referenced_meshes(root: &Path, document: &mut gv_core::scene::SceneDocument) -> Result<usize, String> {
    let names =
        document.objects.iter().filter_map(|object| object.mesh.clone()).collect::<std::collections::BTreeSet<_>>();
    let mut remap = BTreeMap::new();
    for name in names {
        let extension = Path::new(&name).extension().and_then(|extension| extension.to_str()).unwrap_or_default();
        if !["obj", "gltf", "glb"].iter().any(|supported| extension.eq_ignore_ascii_case(supported)) {
            continue;
        }
        let source = gv_project::resolve_asset(root, &Path::new("assets/meshes").join(&name))?;
        let mesh =
            gv_assets::mesh_loader::load_mesh_file(&source).map_err(|error| format!("Cook mesh {name}: {error}"))?;
        let bytes = gv_assets::mesh_asset::encode(&mesh).map_err(|error| format!("Cook mesh {name}: {error}"))?;
        gv_assets::mesh_asset::decode(&bytes).map_err(|error| format!("Verify cooked mesh {name}: {error}"))?;
        let mut hasher = Sha256::new();
        hasher.update(name.as_bytes());
        let digest = hasher.finalize();
        let suffix = digest.iter().take(12).map(|byte| format!("{byte:02x}")).collect::<String>();
        let cooked_name = format!("mesh_{suffix}.gvm");
        let cooked_path = root.join("assets/meshes").join(&cooked_name);
        if cooked_path.exists() && std::fs::read(&cooked_path).map_err(|error| error.to_string())? != bytes {
            return Err(format!("Cooked mesh destination already contains different data: {cooked_name}"));
        }
        std::fs::write(&cooked_path, bytes).map_err(|error| format!("Write cooked mesh {cooked_name}: {error}"))?;
        remap.insert(name, cooked_name);
    }
    for object in &mut document.objects {
        if let Some(cooked_name) = object.mesh.as_ref().and_then(|name| remap.get(name.as_str())) {
            object.mesh = Some(cooked_name.clone());
        }
    }
    Ok(remap.len())
}

fn assign_stable_legacy_object_ids(document: &mut gv_core::scene::SceneDocument) {
    for (index, object) in document.objects.iter_mut().enumerate() {
        let mut hasher = Sha256::new();
        hasher.update(b"G-VISION legacy packaged object ID v1");
        hasher.update((index as u64).to_le_bytes());
        hasher.update(object.name.as_bytes());
        for value in object.position.to_array().into_iter().chain(object.size.to_array()) {
            hasher.update(value.to_bits().to_le_bytes());
        }
        for value in object.rotation.to_array() {
            hasher.update(value.to_bits().to_le_bytes());
        }
        for value in object.material {
            hasher.update(value.to_bits().to_le_bytes());
        }
        if let Some(mesh) = &object.mesh {
            hasher.update(mesh.as_bytes());
        }
        let digest = hasher.finalize();
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest[..16]);
        id[6] = (id[6] & 0x0f) | 0x50;
        id[8] = (id[8] & 0x3f) | 0x80;
        object.id = uuid::Uuid::from_bytes(id);
    }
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

fn copy_runtime_project_inputs(
    project: &gv_project::OpenedProject,
    destination: &Path,
) -> Result<Vec<PathBuf>, String> {
    let canonical_root = project.root.canonicalize().map_err(|error| error.to_string())?;
    let mut inputs =
        std::collections::BTreeSet::from([PathBuf::from("gvision.gvproject"), project.startup_scene.clone()]);
    let names = project
        .scene
        .objects
        .iter()
        .filter_map(|object| object.mesh.clone())
        .collect::<std::collections::BTreeSet<_>>();
    for name in names {
        let mesh = gv_project::resolve_asset(&project.root, &Path::new("assets/meshes").join(name))?;
        let relative = mesh.strip_prefix(&canonical_root).map_err(|_| "Mesh resolves outside the project")?.to_owned();
        inputs.insert(relative.clone());
        if mesh.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("gltf")) {
            for sidecar in gv_assets::gltf_file::gltf_dependencies(&mesh)? {
                let relative_sidecar =
                    sidecar.strip_prefix(&canonical_root).map_err(|_| "glTF sidecar resolves outside the project")?;
                let sidecar = gv_project::resolve_asset(&project.root, relative_sidecar)?;
                let relative = sidecar
                    .strip_prefix(&canonical_root)
                    .map_err(|_| "glTF sidecar resolves outside the project")?
                    .to_owned();
                inputs.insert(relative);
            }
        }
    }
    if inputs.len() > MAX_PACKAGE_ENTRIES {
        return Err("Runtime project dependency count exceeds the package limit".into());
    }
    let mut copied_bytes = 0u64;
    for relative in &inputs {
        let source = gv_project::resolve_asset(&project.root, relative)?;
        let metadata = std::fs::symlink_metadata(project.root.join(relative)).map_err(|error| error.to_string())?;
        if !metadata.file_type().is_file() {
            return Err(format!("Runtime project input is not a regular file: {}", relative.display()));
        }
        if metadata.len() > MAX_PACKAGE_BYTES.saturating_sub(copied_bytes) {
            return Err("Runtime project inputs exceed the package byte limit".into());
        }
        let parent = relative.parent().ok_or("Runtime project input needs a parent directory")?;
        std::fs::create_dir_all(destination.join(parent)).map_err(|error| error.to_string())?;
        let copied_size = std::fs::copy(&source, destination.join(relative)).map_err(|error| error.to_string())?;
        if copied_size != metadata.len() {
            return Err(format!("Project changed during packaging: {} changed size", relative.display()));
        }
        copied_bytes = copied_bytes.checked_add(copied_size).ok_or("Runtime project byte count overflow")?;
    }
    std::fs::create_dir_all(destination.join("assets/meshes")).map_err(|error| error.to_string())?;
    std::fs::create_dir_all(destination.join("assets/scenes")).map_err(|error| error.to_string())?;
    Ok(inputs.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(run_instructions.contains("--verify-package ."));
        assert!(run_instructions.contains("RMB orbit, MMB pan, wheel zoom, WASD/QE fly, Shift fast"));
        assert!(run_instructions.contains("focus viewport first"));
        assert!(run_instructions.contains(if cfg!(windows) {
            "gv-player.exe --project .\\project"
        } else {
            "./gv-player --project ./project"
        }));
        assert!(!output.join("project/assets/meshes/readme.asset").exists());
        assert_eq!(gv_project::open_document(&output.join("project")).unwrap().scene.objects.len(), 1);
        assert_eq!(verify_package(&output).unwrap(), 4);
        let manifest: PackageManifest =
            serde_json::from_slice(&std::fs::read(output.join(PACKAGE_MANIFEST)).unwrap()).unwrap();
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(manifest.player_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(manifest.target, format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS));
        assert!(manifest.dependencies.is_empty());
        assert!(!manifest.files.iter().any(|file| file.path == "project/assets/meshes/readme.asset"));
        assert!(manifest.files.windows(2).all(|pair| pair[0].path < pair[1].path));

        let repeated = base.join("package-repeat");
        package_project(&project_root, &repeated, &executable).unwrap();
        assert_eq!(
            std::fs::read(output.join(PACKAGE_MANIFEST)).unwrap(),
            std::fs::read(repeated.join(PACKAGE_MANIFEST)).unwrap()
        );
        std::fs::remove_dir_all(repeated).unwrap();

        std::fs::write(output.join("keep.txt"), "do not replace").unwrap();
        assert!(package_project(&project_root, &output, &executable).unwrap_err().contains("already exists"));
        assert_eq!(std::fs::read_to_string(output.join("keep.txt")).unwrap(), "do not replace");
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
    fn package_verification_rejects_traversal_in_inventory_paths() {
        let base = std::env::temp_dir().join(format!("gv-player-package-path-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("project-source");
        let output = base.join("package");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap();

        let manifest_path = output.join(PACKAGE_MANIFEST);
        let mut manifest: PackageManifest = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        let original_path = manifest.files[0].path.clone();
        manifest.files.swap(0, 1);
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_package(&output).unwrap_err().contains("must be uniquely sorted"));
        manifest.files.swap(0, 1);
        manifest.files[0].path = "../outside.txt".into();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_package(&output).unwrap_err().contains("Invalid package inventory entry"));
        manifest.files[0].path = original_path;
        manifest.dependencies.push("project/../../outside.txt".into());
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_package(&output).unwrap_err().contains("Invalid or missing project dependency"));
        manifest.dependencies.clear();
        manifest.target = "other-platform".into();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_package(&output).unwrap_err().contains("does not match this executable target"));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn project_dependencies_include_gltf_mesh_buffers_and_images() {
        let root = std::env::temp_dir().join(format!("gv-player-package-deps-{}", uuid::Uuid::new_v4()));
        gv_project::create(&root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        std::fs::write(
            root.join("assets/meshes/model.gltf"),
            br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}],"images":[{"uri":"textures/albedo.png"}]}"#,
        )
        .unwrap();
        std::fs::create_dir(root.join("assets/meshes/textures")).unwrap();
        std::fs::write(root.join("assets/meshes/mesh.bin"), [0; 4]).unwrap();
        std::fs::write(root.join("assets/meshes/textures/albedo.png"), b"image").unwrap();
        let mut project = gv_project::open_document_readonly(&root).unwrap();
        project.scene.objects[0].mesh = Some("model.gltf".into());

        assert_eq!(
            project_dependencies(&root, &project.scene).unwrap(),
            [
                "project/assets/meshes/mesh.bin",
                "project/assets/meshes/model.gltf",
                "project/assets/meshes/textures/albedo.png"
            ]
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn package_verification_rejects_a_symlink_as_the_package_root() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!("gv-player-package-symlink-{}", uuid::Uuid::new_v4()));
        let project_root = base.join("project-source");
        let output = base.join("package");
        let alias = base.join("package-link");
        std::fs::create_dir_all(&base).unwrap();
        gv_project::create(&project_root, "GVSC1\n0 0 0 1 1 1\n").unwrap();
        package_project(&project_root, &output, &std::env::current_exe().unwrap()).unwrap();
        symlink(&output, &alias).unwrap();

        assert!(verify_package(&alias).unwrap_err().contains("real folder, not a symlink"));
        std::fs::remove_dir_all(base).unwrap();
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
