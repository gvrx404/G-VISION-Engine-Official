use super::{Object, Transform};
use glam::Vec3;
use gv_assets::{
    gltf_file::{read_gltf_file, read_mesh_source},
    gltf_mesh::import_gltf,
    mesh::{import_obj, AlphaMode, Mesh, MeshSection},
};
use gv_render_wgpu::MeshVertex;
use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;

const DEFAULT_COLLISION_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;

pub fn valid_mesh_name(name: &str) -> bool {
    let Some((stem, extension)) = name.rsplit_once('.') else { return false };
    matches!(extension, "obj" | "glb" | "gltf" | "gvc" | "gvm")
        && !stem.is_empty()
        && name.len() <= 80
        && stem.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

fn read_source(path: &std::path::Path) -> Result<Vec<u8>, String> {
    read_mesh_source(path)
}

fn read_asset_source(path: &std::path::Path) -> Result<Vec<u8>, String> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("gltf" | "glb") => read_gltf_file(path),
        Some("gvm") => {
            let mut bytes = Vec::new();
            std::fs::File::open(path)
                .map_err(|error| error.to_string())?
                .take((256 * 1024 * 1024 + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|error| error.to_string())?;
            if bytes.len() > 256 * 1024 * 1024 {
                return Err("Cooked mesh exceeds 256 MiB".into());
            }
            Ok(bytes)
        }
        _ => read_source(path),
    }
}

fn decode_mesh(name: &str, bytes: &[u8]) -> Result<Mesh, String> {
    let mesh = if name.ends_with(".gvc") {
        let cell = gv_editor::Cell::decode(bytes).ok_or("Invalid World Editor cell")?;
        cell.mesh().ok_or_else(|| "Terrain cell contains no visible surface or blocks".into())
    } else if name.ends_with(".gvm") {
        gv_assets::mesh_asset::decode(bytes)
    } else if name.ends_with(".obj") {
        import_obj(std::str::from_utf8(bytes).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    } else {
        import_gltf(bytes)
    }?;
    validate_mesh(&mesh)?;
    Ok(mesh)
}

fn validate_mesh(mesh: &Mesh) -> Result<(), String> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
        return Err("Mesh must contain vertices and complete triangles".into());
    }
    if mesh.sections.len() > gv_assets::mesh::MAX_MESH_SECTIONS {
        return Err("Mesh exceeds the material section limit".into());
    }
    if mesh.indices.iter().any(|&index| index as usize >= mesh.vertices.len()) {
        return Err("Mesh index is outside the vertex array".into());
    }
    if !mesh.bounds_min.is_finite() || !mesh.bounds_max.is_finite() || mesh.bounds_min.cmpgt(mesh.bounds_max).any() {
        return Err("Mesh bounds are non-finite or inverted".into());
    }
    for vertex in &mesh.vertices {
        if !vertex.position.is_finite()
            || !vertex.normal.is_finite()
            || !vertex.uv.is_finite()
            || !vertex.uv_mr.is_finite()
            || !vertex.uv_emissive.is_finite()
            || !vertex.uv_normal.is_finite()
            || !vertex.uv_occlusion.is_finite()
            || vertex.map_factors.iter().any(|value| !value.is_finite())
            || !vertex.color.is_finite()
            || vertex.alpha.iter().any(|value| !value.is_finite())
            || !vertex.emissive.is_finite()
            || vertex.pbr.iter().any(|value| !value.is_finite())
        {
            return Err("Mesh contains non-finite vertex data".into());
        }
        if vertex.position.cmplt(mesh.bounds_min).any() || vertex.position.cmpgt(mesh.bounds_max).any() {
            return Err("Mesh bounds do not contain every vertex".into());
        }
    }
    let mut section_end = 0;
    for section in &mesh.sections {
        if section.indices.start != section_end
            || section.indices.end <= section.indices.start
            || section.indices.end as usize > mesh.indices.len()
            || !section.indices.start.is_multiple_of(3)
            || !section.indices.end.is_multiple_of(3)
        {
            return Err("Mesh sections do not form contiguous triangle ranges".into());
        }
        for texture in [
            &section.base_color,
            &section.metallic_roughness,
            &section.emissive,
            &section.normal_map,
            &section.ambient_occlusion,
        ]
        .into_iter()
        .flatten()
        {
            let [width, height] = texture.size;
            let expected_bytes =
                u64::from(width).checked_mul(u64::from(height)).and_then(|pixels| pixels.checked_mul(4));
            if width == 0 || height == 0 || expected_bytes.is_none_or(|bytes| bytes != texture.rgba.len() as u64) {
                return Err("Mesh contains an invalid material texture".into());
            }
        }
        section_end = section.indices.end;
    }
    if !mesh.sections.is_empty() && section_end as usize != mesh.indices.len() {
        return Err("Mesh sections do not cover the index array".into());
    }
    Ok(())
}

fn trim_scene_scratch<T>(values: &mut Vec<T>, retained_floor: usize) {
    // Keep a small warm buffer for ordinary edits and shrink only after the
    // allocation is more than twice the new scene's working-set target.
    let target = values.len().max(retained_floor);
    if values.capacity() > target.saturating_mul(2) {
        values.shrink_to(target);
    }
}

fn valid_mesh_transform(transform: Transform) -> bool {
    transform.position.is_finite()
        && transform.position.abs().max_element() <= 1_000_000.
        && transform.scale.is_finite()
        && transform.scale.min_element() >= 0.000001
        && transform.scale.max_element() <= 1_000_000.
        && transform.rotation.is_finite()
        && (transform.rotation.length_squared() - 1.).abs() <= 0.001
}

fn valid_mesh_material(object: &Object) -> bool {
    object.material.iter().all(|value| value.is_finite())
        && object
            .pbr_override
            .is_none_or(|factors| factors.iter().all(|value| value.is_finite() && (0. ..=1.).contains(value)))
}

#[cfg(feature = "native")]
pub fn terrain_route(name: &str, start: glam::UVec2, goal: glam::UVec2) -> Result<Vec<[f32; 3]>, String> {
    load_terrain(name)?.route_between(start, goal).ok_or_else(|| "No complete route between cell endpoints".into())
}

pub fn load_terrain(name: &str) -> Result<gv_editor::Cell, String> {
    if !valid_mesh_name(name) || !name.ends_with(".gvc") {
        return Err("Select a World Editor terrain cell".into());
    }
    let bytes = read_source(&std::path::Path::new("assets/meshes").join(name))?;
    gv_editor::Cell::decode(&bytes).ok_or_else(|| "Invalid World Editor cell".into())
}

pub fn save_terrain(name: &str, cell: &gv_editor::Cell) -> Result<(), String> {
    if !valid_mesh_name(name) || !name.ends_with(".gvc") {
        return Err("Use letters, numbers, hyphens or underscores in the terrain name".into());
    }
    if cell.mesh().is_none() {
        return Err("Add a surface or block before saving the terrain".into());
    }
    write_asset(name, &cell.encode())
}

pub fn import_file(path: &std::path::Path) -> Result<String, String> {
    import_file_into(path, std::path::Path::new("assets/meshes"))
}

/// Import into the active project when a root is supplied. The stored mesh
/// name stays project-relative, so moving the project keeps the reference.
pub fn import_file_for_project(
    path: &std::path::Path,
    project_root: Option<&std::path::Path>,
) -> Result<String, String> {
    match project_root {
        Some(root) => import_file_into(path, &root.join("assets/meshes")),
        None => import_file(path),
    }
}

/// Replace an existing project mesh only after its source decodes and validates.
pub fn reimport_file_for_project(
    path: &std::path::Path,
    project_root: Option<&std::path::Path>,
) -> Result<String, String> {
    let directory = project_root.map_or_else(|| PathBuf::from("assets/meshes"), |root| root.join("assets/meshes"));
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| valid_mesh_name(name))
        .ok_or("Use an OBJ, GLB, glTF or GVC filename with ASCII letters, numbers, hyphens or underscores")?;
    let source = read_asset_source(path)?;
    decode_mesh(name, &source)?;
    replace_file(&directory.join(name), &source).map_err(|error| error.to_string())?;
    Ok(name.to_owned())
}

fn import_file_into(path: &std::path::Path, directory: &std::path::Path) -> Result<String, String> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| valid_mesh_name(n))
        .ok_or("Use an OBJ, GLB, glTF or GVC filename with ASCII letters, numbers, hyphens or underscores")?;
    let source = read_asset_source(path)?;
    decode_mesh(name, &source)?;
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    write_new_file(&directory.join(name), &source).map_err(|e| e.to_string())?;
    Ok(name.to_owned())
}

fn write_asset(name: &str, bytes: &[u8]) -> Result<(), String> {
    let directory = std::path::Path::new("assets/meshes");
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    write_new_file(&directory.join(name), bytes).map_err(|e| e.to_string())
}

fn write_new_file(destination: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(destination)?;
    let result = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    if result.is_err() {
        let _ = std::fs::remove_file(destination);
    }
    result
}

fn replace_file(destination: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if !destination.is_file() {
        return Err(std::io::ErrorKind::NotFound.into());
    }
    let temp = destination.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    let backup = destination.with_extension(format!("{}.bak", uuid::Uuid::new_v4()));
    let stage = (|| {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()
    })();
    if let Err(error) = stage {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(destination, &backup) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&temp, destination) {
        let _ = std::fs::remove_file(&temp);
        return match std::fs::rename(&backup, destination) {
            Ok(()) => Err(error),
            Err(restore) => Err(std::io::Error::other(format!(
                "Replacement failed ({error}) and original asset restoration failed ({restore}); backup remains at {}",
                backup.display()
            ))),
        };
    }
    let _ = std::fs::remove_file(backup);
    Ok(())
}

#[test]
fn local_gltf_source_embeds_sidecars_on_reload() {
    let dir = std::env::temp_dir().join(format!("gv-sidecar-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    let model = dir.join("mesh.gltf");
    let buffer = dir.join("mesh.bin");
    std::fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#).unwrap();
    std::fs::write(&buffer, [1, 2, 3, 4]).unwrap();
    let result = read_asset_source(&model).unwrap();
    assert!(std::str::from_utf8(&result).unwrap().contains("data:application/octet-stream;base64,"));
    std::fs::remove_file(&buffer).unwrap();
    assert!(read_asset_source(&model).is_err());
    std::fs::remove_file(model).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn a_new_asset_cannot_replace_an_existing_terrain_file() {
    let path = std::env::temp_dir().join(format!("gv-terrain-{}.gvc", uuid::Uuid::new_v4()));
    let original = gv_editor::Cell::default().encode();
    write_new_file(&path, &original).unwrap();
    let overwrite = write_new_file(&path, b"other asset");
    let saved = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(overwrite.unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(saved, original);
}

#[test]
fn mesh_import_validates_source_and_never_overwrites_project_asset() {
    let root = std::env::temp_dir().join(format!("gv-import-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&root).unwrap();
    let source = root.join("sample.obj");
    let destination = root.join("assets/meshes");
    let mesh = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    std::fs::write(&source, mesh).unwrap();
    assert_eq!(import_file_into(&source, &destination).unwrap(), "sample.obj");
    assert_eq!(std::fs::read(destination.join("sample.obj")).unwrap(), mesh);
    assert!(import_file_into(&source, &destination).is_err());
    assert_eq!(std::fs::read(destination.join("sample.obj")).unwrap(), mesh);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn project_import_remains_loadable_after_moving_project_root() {
    let workspace = std::env::temp_dir().join(format!("gv-move-project-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&workspace).unwrap();
    let source = workspace.join("source.obj");
    let project = workspace.join("Project");
    let moved = workspace.join("MovedProject");
    let mesh = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    std::fs::write(&source, mesh).unwrap();

    assert_eq!(import_file_for_project(&source, Some(&project)).unwrap(), "source.obj");
    std::fs::rename(&project, &moved).unwrap();
    let moved_mesh = moved.join("assets/meshes/source.obj");
    assert_eq!(std::fs::read(&moved_mesh).unwrap(), mesh);
    assert!(decode_mesh("source.obj", &std::fs::read(moved_mesh).unwrap()).is_ok());
    std::fs::remove_dir_all(workspace).unwrap();
}

#[test]
fn project_gltf_import_embeds_external_buffer_and_survives_relocation() {
    let workspace = std::env::temp_dir().join(format!("gv-gltf-project-{}", uuid::Uuid::new_v4()));
    let project = workspace.join("Project");
    let moved = workspace.join("MovedProject");
    std::fs::create_dir_all(&workspace).unwrap();
    let source = workspace.join("mesh.gltf");
    let buffer = workspace.join("mesh.bin");
    let mut binary = Vec::new();
    for value in [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    for value in [0u16, 1, 2] {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&buffer, binary).unwrap();
    std::fs::write(
        &source,
        br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":42}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}"#,
    )
    .unwrap();

    assert_eq!(import_file_for_project(&source, Some(&project)).unwrap(), "mesh.gltf");
    std::fs::rename(&project, &moved).unwrap();
    let imported = moved.join("assets/meshes/mesh.gltf");
    let bytes = std::fs::read(&imported).unwrap();
    assert!(std::str::from_utf8(&bytes).unwrap().contains("data:application/octet-stream;base64,"));
    assert_eq!(decode_mesh("mesh.gltf", &bytes).unwrap().indices.len(), 3);
    std::fs::remove_dir_all(workspace).unwrap();
}

#[derive(Default)]
pub struct MeshLibrary {
    project_root: Option<PathBuf>,
    cache: HashMap<String, Mesh>,
    collision: HashMap<String, gv_physics::triangle_mesh::TriangleMesh>,
    pending_reload: std::collections::HashSet<String>,
    scene: Vec<Object>,
    scene_transforms: Vec<Transform>,
    dirty: bool,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub sections: Vec<MeshSection>,
    pub revision: u64,
    pub error: Option<String>,
    decoded_cache_bytes: usize,
    collision_cache_bytes: usize,
    scene_scratch_bytes: usize,
}

impl MeshLibrary {
    /// Bind filename-based scene references to the active project root.
    pub fn set_project_root(&mut self, root: Option<PathBuf>) {
        if self.project_root != root {
            self.project_root = root;
            self.refresh();
        }
    }

    fn mesh_path(&self, name: &str) -> PathBuf {
        self.project_root
            .as_ref()
            .map_or_else(|| PathBuf::from("assets/meshes"), |root| root.join("assets/meshes"))
            .join(name)
    }

    /// Retained decoded mesh capacities and shared image payloads.
    /// Allocator and hash-map bookkeeping are excluded.
    pub fn decoded_mesh_cache_bytes(&self) -> usize {
        self.decoded_cache_bytes
    }

    /// Retained collision acceleration structure capacities, excluding allocator bookkeeping.
    pub fn collision_cache_bytes(&self) -> usize {
        self.collision_cache_bytes
    }

    /// Retained BVH memory limit. The default is 256 MiB.
    pub fn collision_cache_budget_bytes(&self) -> usize {
        DEFAULT_COLLISION_CACHE_BUDGET_BYTES
    }

    /// Retained scene-assembly storage, including cloned object strings but
    /// excluding decoded mesh payloads, collision structures, allocator
    /// bookkeeping and GPU allocations.
    pub fn scene_scratch_capacity_bytes(&self) -> usize {
        self.scene_scratch_bytes
    }

    fn refresh_memory_stats(&mut self) {
        let mut seen_textures = std::collections::HashSet::new();
        self.decoded_cache_bytes = self.cache.values().fold(0usize, |bytes, mesh| {
            let mut bytes = bytes
                .saturating_add(mesh.vertices.capacity().saturating_mul(std::mem::size_of::<gv_assets::mesh::Vertex>()))
                .saturating_add(mesh.indices.capacity().saturating_mul(std::mem::size_of::<u32>()))
                .saturating_add(mesh.sections.capacity().saturating_mul(std::mem::size_of::<MeshSection>()));
            for section in &mesh.sections {
                for texture in [
                    &section.base_color,
                    &section.metallic_roughness,
                    &section.emissive,
                    &section.normal_map,
                    &section.ambient_occlusion,
                ]
                .into_iter()
                .flatten()
                {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    if seen_textures.insert(key) {
                        bytes = bytes
                            .saturating_add(std::mem::size_of_val(texture.as_ref()))
                            .saturating_add(texture.rgba.capacity());
                    }
                }
            }
            bytes
        });
        let object_storage = self.scene.capacity().saturating_mul(std::mem::size_of::<Object>());
        let object_strings = self.scene.iter().fold(0usize, |bytes, object| {
            bytes
                .saturating_add(object.name.capacity())
                .saturating_add(object.mesh.as_ref().map_or(0, String::capacity))
        });
        let transform_storage = self.scene_transforms.capacity().saturating_mul(std::mem::size_of::<Transform>());
        let vertex_storage = self.vertices.capacity().saturating_mul(std::mem::size_of::<MeshVertex>());
        let index_storage = self.indices.capacity().saturating_mul(std::mem::size_of::<u32>());
        let section_storage = self.sections.capacity().saturating_mul(std::mem::size_of::<MeshSection>());
        self.scene_scratch_bytes =
            [object_storage, object_strings, transform_storage, vertex_storage, index_storage, section_storage]
                .into_iter()
                .fold(0usize, usize::saturating_add);
        self.collision_cache_bytes =
            self.collision.values().fold(0usize, |bytes, mesh| bytes.saturating_add(mesh.memory_bytes()));
    }

    #[cfg(feature = "native")]
    pub fn get(&self, name: &str) -> Option<&Mesh> {
        self.cache.get(name)
    }
    pub fn refresh(&mut self) {
        self.cache = HashMap::new();
        self.collision = HashMap::new();
        self.pending_reload = std::collections::HashSet::new();
        self.refresh_memory_stats();
        self.dirty = true;
    }

    /// Invalidate a single cached mesh after its source changes.
    pub fn invalidate(&mut self, name: &str) {
        self.pending_reload.insert(name.to_owned());
        if let Some(mesh) = self.collision.remove(name) {
            self.collision_cache_bytes = self.collision_cache_bytes.saturating_sub(mesh.memory_bytes());
        }
        self.dirty = true;
    }

    fn reload_mesh_from(&mut self, name: &str, path: &std::path::Path) -> Result<(), String> {
        let mesh = read_asset_source(path)
            .and_then(|bytes| decode_mesh(name, &bytes))
            .map_err(|error| format!("{}: {error}", path.display()))?;
        self.cache.insert(name.to_owned(), mesh);
        if let Some(collision) = self.collision.remove(name) {
            self.collision_cache_bytes = self.collision_cache_bytes.saturating_sub(collision.memory_bytes());
        }
        Ok(())
    }

    /// Query the same geometry used by the viewport. Distances are in world units.
    pub fn raycast_object(&mut self, object: &Object, transform: Transform, ray: gv_physics::Ray) -> Option<f32> {
        if !valid_mesh_transform(transform)
            || !ray.origin.is_finite()
            || !ray.direction.is_finite()
            || !ray.max_distance.is_finite()
            || ray.max_distance < 0.
        {
            return None;
        }
        let inverse = transform.rotation.inverse();
        let origin = (inverse * (ray.origin - transform.position)) / transform.scale;
        let direction = (inverse * ray.direction) / transform.scale;
        let world_length = ray.direction.as_dvec3().length();
        let local_length = direction.as_dvec3().length();
        if !world_length.is_finite() || !local_length.is_finite() || world_length == 0. || local_length == 0. {
            return None;
        }
        let ratio = local_length / world_length;
        let local_max = (f64::from(ray.max_distance) * ratio) as f32;
        let local = gv_physics::Ray { origin, direction, max_distance: local_max };
        let distance = if let Some(name) = &object.mesh {
            if let Some(collision) = self.collision.get(name) {
                collision.raycast(local)?.distance
            } else {
                let mesh = self.cache.get(name)?;
                let collision = gv_physics::triangle_mesh::TriangleMesh::from_iter(
                    mesh.vertices.iter().map(|vertex| vertex.position),
                    &mesh.indices,
                )
                .ok()?;
                let bytes = collision.memory_bytes();
                let budget = self.collision_cache_budget_bytes();
                if bytes <= budget {
                    if self.collision_cache_bytes.checked_add(bytes).is_none_or(|total| total > budget) {
                        self.collision = HashMap::new();
                        self.collision_cache_bytes = 0;
                    }
                    self.collision_cache_bytes = self.collision_cache_bytes.saturating_add(bytes);
                    self.collision.insert(name.clone(), collision);
                    self.collision.get(name)?.raycast(local)?.distance
                } else {
                    collision.raycast(local)?.distance
                }
            }
        } else {
            gv_physics::Bounds { center: Vec3::ZERO, half: Vec3::splat(0.5) }.hit(local)?
        };
        Some((f64::from(distance) / ratio) as f32)
    }

    pub fn update(&mut self, objects: &[Object], transforms: &[Transform]) {
        let matching_meshes = objects.len() == transforms.len()
            && self
                .scene
                .iter()
                .zip(&self.scene_transforms)
                .eq(objects.iter().zip(transforms).filter(|(object, _)| object.mesh.is_some()));
        if !self.dirty && matching_meshes {
            return;
        }
        self.dirty = false;
        self.scene.clear();
        self.scene_transforms.clear();
        self.error = None;
        for (object, transform) in objects.iter().zip(transforms).filter(|(object, _)| object.mesh.is_some()) {
            self.scene.push(object.clone());
            self.scene_transforms.push(*transform);
            if !valid_mesh_transform(*transform) || !valid_mesh_material(object) {
                self.error = Some(format!("{}: invalid mesh transform or material values", object.name));
                continue;
            }
        }
        let active_meshes: std::collections::HashSet<_> =
            objects.iter().filter_map(|object| object.mesh.as_deref()).collect();
        self.cache.retain(|name, _| active_meshes.contains(name.as_str()));
        self.collision.retain(|name, _| active_meshes.contains(name.as_str()));
        self.pending_reload.retain(|name| active_meshes.contains(name.as_str()));
        self.vertices.clear();
        self.indices.clear();
        self.sections.clear();
        self.revision += 1;
        if objects.len() != transforms.len() {
            self.trim_scene_scratch();
            self.refresh_memory_stats();
            self.dirty = true;
            self.error = Some("Scene transform count does not match objects".into());
            return;
        }
        for (object, transform) in objects.iter().zip(transforms) {
            let Some(name) = &object.mesh else { continue };
            if !valid_mesh_transform(*transform) || !valid_mesh_material(object) {
                continue;
            }
            if !valid_mesh_name(name) {
                continue;
            }
            if self.pending_reload.remove(name) {
                let path = self.mesh_path(name);
                if let Err(error) = self.reload_mesh_from(name, &path) {
                    self.error = Some(format!("{name}: reload failed, keeping previous mesh: {error}"));
                }
            }
            if !self.cache.contains_key(name) {
                let path = self.mesh_path(name);
                let mesh = read_asset_source(&path)
                    .and_then(|bytes| decode_mesh(name, &bytes))
                    .map_err(|error| format!("{}: {error}", path.display()));
                match mesh {
                    Ok(mesh) => {
                        self.cache.insert(name.clone(), mesh);
                    }
                    Err(error) => {
                        self.error = Some(error);
                        continue;
                    }
                }
            }
            let mesh = &self.cache[name];
            let new_sections = if mesh.sections.is_empty() {
                usize::from(!self.sections.last().is_some_and(|section| {
                    section.alpha_mode == AlphaMode::Opaque
                        && section.base_color.is_none()
                        && section.metallic_roughness.is_none()
                        && section.emissive.is_none()
                        && section.normal_map.is_none()
                        && section.ambient_occlusion.is_none()
                }))
            } else {
                mesh.sections.len()
            };
            if self.vertices.len() + mesh.vertices.len() > 2_000_000
                || self.indices.len() + mesh.indices.len() > 6_000_000
                || self.sections.len().saturating_add(new_sections) > gv_assets::mesh::MAX_MESH_SECTIONS
            {
                self.error = Some("Scene mesh batch exceeds GPU geometry or draw limits".into());
                continue;
            }
            let offset = self.vertices.len() as u32;
            let first_index = self.indices.len() as u32;
            let [r, g, b, emission] = object.material;
            let tint = Vec3::new(r, g, b);
            for vertex in &mesh.vertices {
                let position = transform.position + transform.rotation * (vertex.position * transform.scale);
                let normal = (transform.rotation * (vertex.normal / transform.scale)).normalize_or_zero();
                let [r, g, b] = (vertex.color * tint).to_array();
                self.vertices.push(MeshVertex {
                    position: position.to_array(),
                    normal: normal.to_array(),
                    material: [r, g, b, emission],
                    uv: vertex.uv.to_array(),
                    uv_mr: vertex.uv_mr.to_array(),
                    uv_emissive: vertex.uv_emissive.to_array(),
                    uv_normal: vertex.uv_normal.to_array(),
                    uv_occlusion: vertex.uv_occlusion.to_array(),
                    map_factors: vertex.map_factors,
                    alpha: vertex.alpha,
                    double_sided: u32::from(vertex.double_sided),
                    emissive: vertex.emissive.to_array(),
                    pbr: object.pbr_override.unwrap_or(vertex.pbr),
                });
            }
            self.indices.extend(mesh.indices.iter().map(|&i| i + offset));
            if mesh.sections.is_empty() {
                let end = self.indices.len() as u32;
                if let Some(last) = self.sections.last_mut().filter(|section| {
                    section.alpha_mode == AlphaMode::Opaque
                        && section.base_color.is_none()
                        && section.metallic_roughness.is_none()
                        && section.emissive.is_none()
                        && section.normal_map.is_none()
                        && section.ambient_occlusion.is_none()
                }) {
                    last.indices.end = end;
                } else {
                    self.sections.push(MeshSection {
                        indices: first_index..end,
                        alpha_mode: AlphaMode::Opaque,
                        base_color: None,
                        metallic_roughness: None,
                        emissive: None,
                        normal_map: None,
                        ambient_occlusion: None,
                    });
                }
            } else {
                self.sections.extend(mesh.sections.iter().map(|section| MeshSection {
                    indices: first_index + section.indices.start..first_index + section.indices.end,
                    alpha_mode: section.alpha_mode,
                    base_color: section.base_color.clone(),
                    metallic_roughness: section.metallic_roughness.clone(),
                    emissive: section.emissive.clone(),
                    normal_map: section.normal_map.clone(),
                    ambient_occlusion: section.ambient_occlusion.clone(),
                }));
            }
        }
        self.trim_scene_scratch();
        self.refresh_memory_stats();
    }

    fn trim_scene_scratch(&mut self) {
        trim_scene_scratch(&mut self.scene, 128);
        trim_scene_scratch(&mut self.scene_transforms, 128);
        trim_scene_scratch(&mut self.vertices, 4096);
        trim_scene_scratch(&mut self.indices, 12_288);
        trim_scene_scratch(&mut self.sections, 128);
    }

    pub fn bounds(&self, object: &Object, transform: Transform) -> Option<Transform> {
        let mesh = self.cache.get(object.mesh.as_ref()?)?;
        let center = (mesh.bounds_min + mesh.bounds_max) * 0.5;
        let extent = (mesh.bounds_max - mesh.bounds_min).max(Vec3::splat(0.0001));
        Some(Transform {
            position: transform.position + transform.rotation * (center * transform.scale),
            scale: extent * transform.scale,
            rotation: transform.rotation,
        })
    }
}

#[test]
fn object_pbr_override_reaches_gpu_mesh_and_can_be_cleared() {
    let mut library = MeshLibrary::default();
    let mesh = import_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    library.cache.insert("test.obj".into(), mesh);
    let mut object = Object {
        id: uuid::Uuid::new_v4(),
        parent: None,
        name: "Test".into(),
        position: Vec3::ZERO,
        size: Vec3::ONE,
        rotation: glam::Quat::IDENTITY,
        mesh: Some("test.obj".into()),
        material: super::DEFAULT_MATERIAL,
        pbr_override: Some([0.8, 0.2]),
        dynamic_body: false,
        script: Default::default(),
        camera: None,
    };
    library.update(&[object.clone()], &[Transform::IDENTITY]);
    assert!(library.error.is_none());
    assert_eq!(library.vertices[0].pbr, [0.8, 0.2]);
    let original = library.vertices[0].position;
    let moved = Transform { position: Vec3::X * 3., ..Transform::IDENTITY };
    let revision = library.revision;
    library.update(&[object.clone()], &[moved]);
    assert!(library.revision > revision);
    assert_eq!(library.vertices[0].position[0], original[0] + 3.);
    let revision = library.revision;
    let mut primitive = object.clone();
    primitive.id = uuid::Uuid::new_v4();
    primitive.mesh = None;
    library.update(&[object.clone(), primitive], &[moved, Transform::IDENTITY]);
    assert_eq!(library.revision, revision);
    library.update(&[object.clone()], &[]);
    assert!(library.error.is_some() && library.vertices.is_empty());
    library.update(&[object.clone()], &[moved]);
    assert!(library.error.is_none() && !library.vertices.is_empty());
    object.pbr_override = None;
    library.update(&[object], &[Transform::IDENTITY]);
    assert_eq!(library.vertices[0].pbr, [0., 1.]);
    library.refresh();
    library.update(&[], &[]);
    assert!(library.vertices.is_empty() && library.indices.is_empty() && library.sections.is_empty());
}

#[test]
fn imported_mesh_bounds_follow_geometry_and_object_scale() {
    let mut library = MeshLibrary::default();
    library.cache.insert("bounds.obj".into(), import_obj("v -2 -1 0\nv 2 -1 0\nv 0 3 2\nf 1 2 3\n").unwrap());
    let object = Object {
        id: uuid::Uuid::new_v4(),
        parent: None,
        name: "Bounds test".into(),
        position: Vec3::ZERO,
        size: Vec3::ONE,
        rotation: glam::Quat::IDENTITY,
        mesh: Some("bounds.obj".into()),
        material: super::DEFAULT_MATERIAL,
        pbr_override: None,
        dynamic_body: false,
        script: Default::default(),
        camera: None,
    };
    let transform = Transform { scale: Vec3::new(2., 3., 4.), ..Transform::IDENTITY };
    let bounds = library.bounds(&object, transform).unwrap();
    assert!(bounds.scale.abs_diff_eq(Vec3::new(8., 12., 8.), 1e-6));
    assert!(bounds.position.abs_diff_eq(Vec3::new(0., 3., 4.), 1e-6));
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AssetKind {
    #[default]
    Mesh,
    Scene,
}

#[derive(Clone, Debug)]
pub struct AssetEntry {
    pub id: gv_assets::AssetId,
    pub name: String,
    pub kind: AssetKind,
    pub path: PathBuf,
    pub size: u64,
    pub modified: Option<std::time::SystemTime>,
}

fn matches_asset_size(size: u64, filter: &str) -> bool {
    if let Some(value) = filter.strip_prefix('>') {
        value.parse::<u64>().is_ok_and(|limit| size > limit)
    } else if let Some(value) = filter.strip_prefix('<') {
        value.parse::<u64>().is_ok_and(|limit| size < limit)
    } else {
        filter.parse::<u64>().is_ok_and(|limit| size == limit)
    }
}

/// Match words and optional type, extension and byte-size filters in the asset browser.
pub fn asset_matches(entry: &AssetEntry, query: &str) -> bool {
    let name = entry.name.to_ascii_lowercase();
    let kind = match entry.kind {
        AssetKind::Mesh => "mesh",
        AssetKind::Scene => "scene",
    };
    let extension = entry.path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    query.split_whitespace().all(|word| {
        let word = word.to_ascii_lowercase();
        if let Some(value) = word.strip_prefix("type:") {
            kind == value
        } else if let Some(value) = word.strip_prefix("size:") {
            matches_asset_size(entry.size, value)
        } else if let Some(value) = word.strip_prefix("ext:") {
            extension == value.trim_start_matches('.')
        } else {
            name.contains(&word)
        }
    })
}

#[test]
fn asset_search_combines_type_extension_and_name() {
    let path = PathBuf::from("assets/meshes/Pine.glb");
    let id = gv_assets::AssetServer::default().register(&path);
    let entry = AssetEntry { id, name: "Pine.glb".into(), kind: AssetKind::Mesh, path, size: 0, modified: None };
    assert!(asset_matches(&entry, "PINE type:mesh ext:.glb"));
    assert!(!asset_matches(&entry, "type:scene"));
    assert!(!asset_matches(&entry, "ext:obj"));
    assert!(asset_matches(&entry, ""));
    assert!(asset_matches(&entry, "size:0 size:<1"));
    assert!(!asset_matches(&entry, "size:>0"));
    assert!(!asset_matches(&entry, "size:invalid"));
}

/// Scanned catalog of mesh and scene assets under assets/meshes and assets/scenes.
/// Re-scan on demand to pick up newly dropped or deleted files.
pub struct AssetIndex {
    project_root: Option<PathBuf>,
    entries: Vec<AssetEntry>,
    registry: gv_assets::AssetServer,
    registry_error: Option<String>,
    registry_baseline: Option<String>,
    last_poll: std::time::Instant,
    dependencies: HashMap<String, Vec<WatchedFile>>,
    directory_stamps: [Option<std::time::SystemTime>; 2],
}

fn rooted_path(root: Option<&std::path::Path>, relative: &str) -> PathBuf {
    root.map_or_else(|| PathBuf::from(relative), |root| root.join(relative))
}

fn registry_asset_path(path: &std::path::Path, project_root: Option<&std::path::Path>) -> PathBuf {
    project_root.map_or_else(|| path.to_owned(), |root| path.strip_prefix(root).unwrap_or(path).to_owned())
}

fn catalog_directory_stamps(root: Option<&std::path::Path>) -> [Option<std::time::SystemTime>; 2] {
    ["assets/meshes", "assets/scenes"]
        .map(|path| std::fs::metadata(rooted_path(root, path)).ok().and_then(|metadata| metadata.modified().ok()))
}

type FileStamp = Option<(u64, Option<std::time::SystemTime>)>;

struct WatchedFile {
    path: PathBuf,
    stamp: FileStamp,
}

fn file_stamp(path: &std::path::Path) -> FileStamp {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.len(), metadata.modified().ok()))
}

const ASSET_REGISTRY: &str = "assets/asset-registry.json";

#[test]
fn sidecar_changes_invalidate_the_referencing_mesh() {
    let path = std::env::temp_dir().join(format!("gv-sidecar-watch-{}", uuid::Uuid::new_v4()));
    std::fs::write(&path, b"a").unwrap();
    let now = std::time::Instant::now();
    let mut index = AssetIndex {
        project_root: None,
        entries: Vec::new(),
        registry: gv_assets::AssetServer::default(),
        registry_error: None,
        registry_baseline: None,
        directory_stamps: catalog_directory_stamps(None),
        last_poll: now - std::time::Duration::from_secs(2),
        dependencies: HashMap::from([(
            "model.gltf".into(),
            vec![WatchedFile { stamp: file_stamp(&path), path: path.clone() }],
        )]),
    };
    std::fs::write(&path, b"changed buffer").unwrap();
    assert_eq!(index.poll_changed_meshes(now), ["model.gltf"]);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn source_poll_detects_changes_and_throttles_checks() {
    let path = std::env::temp_dir().join(format!("gv-poll-{}.obj", uuid::Uuid::new_v4()));
    std::fs::write(&path, b"a").unwrap();
    let mut registry = gv_assets::AssetServer::default();
    let id = registry.register(&path);
    let now = std::time::Instant::now();
    let mut index = AssetIndex {
        project_root: None,
        entries: vec![AssetEntry {
            id,
            name: "test.obj".into(),
            kind: AssetKind::Mesh,
            path: path.clone(),
            size: 1,
            modified: None,
        }],
        registry,
        registry_error: None,
        registry_baseline: None,
        last_poll: now - std::time::Duration::from_secs(2),
        dependencies: HashMap::new(),
        directory_stamps: catalog_directory_stamps(None),
    };
    std::fs::write(&path, b"changed").unwrap();
    assert_eq!(index.poll_changed_meshes(now), ["test.obj"]);
    assert!(index.poll_changed_meshes(now).is_empty());
    std::fs::remove_file(path).unwrap();
}

fn read_asset_registry(path: &std::path::Path) -> Result<Option<String>, String> {
    use std::io::Read;
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    let mut json = String::new();
    file.take(16 * 1024 * 1024 + 1).read_to_string(&mut json).map_err(|e| e.to_string())?;
    if json.len() > 16 * 1024 * 1024 {
        return Err("Asset registry exceeds size limit".into());
    }
    Ok(Some(json))
}

impl Default for AssetIndex {
    fn default() -> Self {
        Self::scan()
    }
}

impl AssetIndex {
    pub fn scan() -> Self {
        Self::scan_at(None)
    }

    pub fn for_project(root: PathBuf) -> Self {
        Self::scan_at(Some(root))
    }

    fn scan_at(project_root: Option<PathBuf>) -> Self {
        let registry_path = rooted_path(project_root.as_deref(), ASSET_REGISTRY);
        let loaded = read_asset_registry(&registry_path).and_then(|baseline| {
            let registry = match &baseline {
                Some(json) => gv_assets::AssetServer::from_registry_json(json)?,
                None => gv_assets::AssetServer::default(),
            };
            Ok((registry, baseline))
        });
        let (registry, registry_baseline, registry_error) = match loaded {
            Ok((registry, baseline)) => (registry, baseline, None),
            Err(error) => (gv_assets::AssetServer::default(), None, Some(error)),
        };
        let mut index = Self {
            project_root,
            entries: Vec::new(),
            registry,
            registry_error,
            registry_baseline,
            last_poll: std::time::Instant::now(),
            dependencies: HashMap::new(),
            directory_stamps: [None; 2],
        };
        index.refresh();
        index
    }

    /// Refresh the catalog while retaining IDs assigned during this session.
    pub fn refresh(&mut self) {
        self.entries = Self::scan_entries(&mut self.registry, self.project_root.as_deref());
        self.directory_stamps = catalog_directory_stamps(self.project_root.as_deref());
        self.dependencies.clear();
        for entry in self.entries.iter().filter(|e| e.kind == AssetKind::Mesh && e.name.ends_with(".gltf")) {
            if let Ok(paths) = gv_assets::gltf_file::gltf_dependencies(&entry.path) {
                self.dependencies.insert(
                    entry.name.clone(),
                    paths
                        .into_iter()
                        .map(|path| {
                            let stamp = file_stamp(&path);
                            WatchedFile { path, stamp }
                        })
                        .collect(),
                );
            }
        }
    }

    /// Poll source files and catalog directories at most once per second.
    pub fn poll_changed_meshes(&mut self, now: std::time::Instant) -> Vec<String> {
        if now.saturating_duration_since(self.last_poll) < std::time::Duration::from_secs(1) {
            return Vec::new();
        }
        self.last_poll = now;
        let changed: std::collections::HashSet<_> =
            self.registry.scan_changes_for(self.entries.iter().map(|entry| entry.id)).into_iter().collect();
        let mut meshes: std::collections::BTreeSet<_> = self
            .entries
            .iter()
            .filter(|entry| entry.kind == AssetKind::Mesh && changed.contains(&entry.id))
            .map(|entry| entry.name.clone())
            .collect();
        for (name, paths) in &self.dependencies {
            if paths.iter().any(|file| file_stamp(&file.path) != file.stamp) {
                meshes.insert(name.clone());
            }
        }
        if changed.is_empty()
            && meshes.is_empty()
            && self.directory_stamps == catalog_directory_stamps(self.project_root.as_deref())
        {
            return Vec::new();
        }
        let previous: std::collections::HashSet<_> = self.entries.iter().map(|entry| entry.id).collect();
        self.refresh();
        for entry in &self.entries {
            if entry.kind == AssetKind::Mesh && !previous.contains(&entry.id) {
                meshes.insert(entry.name.clone());
            }
        }
        meshes.into_iter().collect()
    }

    /// Save the catalog explicitly. An unreadable existing registry is never overwritten.
    pub fn save_registry(&mut self) -> Result<(), String> {
        use std::io::Write;
        if let Some(error) = &self.registry_error {
            return Err(format!("Existing asset registry could not be loaded: {error}"));
        }
        let path = rooted_path(self.project_root.as_deref(), ASSET_REGISTRY);
        if read_asset_registry(&path)? != self.registry_baseline {
            return Err("Asset registry changed on disk. Restart Studio to reload it before saving.".into());
        }
        let json = self.registry.registry_json()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let temp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
        let result = (|| -> std::io::Result<()> {
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        result.map_err(|e| e.to_string())?;
        self.registry_baseline = Some(json);
        Ok(())
    }

    fn scan_entries(registry: &mut gv_assets::AssetServer, project_root: Option<&std::path::Path>) -> Vec<AssetEntry> {
        let mut entries: Vec<AssetEntry> = Vec::new();
        let mesh_dir = rooted_path(project_root, "assets/meshes");
        if mesh_dir.is_dir() {
            for entry in std::fs::read_dir(mesh_dir).into_iter().flatten().filter_map(Result::ok) {
                let path = entry.path();
                if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()).map(String::from) else {
                    continue;
                };
                if !valid_mesh_name(&name) {
                    continue;
                }
                let Ok(metadata) = entry.metadata() else { continue };
                entries.push(AssetEntry {
                    id: registry.register(registry_asset_path(&path, project_root)),
                    name,
                    kind: AssetKind::Mesh,
                    path,
                    size: metadata.len(),
                    modified: metadata.modified().ok(),
                });
            }
        }
        let scene_dir = rooted_path(project_root, "assets/scenes");
        if scene_dir.is_dir() {
            for entry in std::fs::read_dir(scene_dir).into_iter().flatten().filter_map(Result::ok) {
                let path = entry.path();
                if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
                    continue;
                }
                if path.extension().is_none() || path.extension().unwrap() != "gvscene" {
                    continue;
                }
                let Some(name) = path.file_stem().and_then(|n| n.to_str()).map(String::from) else {
                    continue;
                };
                if name.is_empty() {
                    continue;
                }
                let Ok(metadata) = entry.metadata() else { continue };
                entries.push(AssetEntry {
                    id: registry.register(registry_asset_path(&path, project_root)),
                    name,
                    kind: AssetKind::Scene,
                    path,
                    size: metadata.len(),
                    modified: metadata.modified().ok(),
                });
            }
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        entries
    }

    pub fn meshes(&self) -> Vec<&AssetEntry> {
        self.entries.iter().filter(|e| e.kind == AssetKind::Mesh).collect()
    }

    /// Return unique scene mesh filenames that are invalid or absent from the
    /// current project catalog, in stable order.
    pub fn missing_mesh_references(&self, objects: &[Object]) -> Vec<String> {
        let available: std::collections::HashSet<&str> =
            self.meshes().into_iter().map(|entry| entry.name.as_str()).collect();
        let mut missing = std::collections::BTreeSet::new();
        for name in objects.iter().filter_map(|object| object.mesh.as_deref()) {
            if !valid_mesh_name(name) || !available.contains(name) {
                missing.insert(name.to_owned());
            }
        }
        missing.into_iter().collect()
    }

    /// Validate every unique mesh referenced by a scene, including decoding
    /// JSON glTF sidecars and checking mesh data before an export is started.
    pub fn export_asset_preflight(&self, objects: &[Object]) -> Vec<String> {
        let mut issues = self.missing_mesh_references(objects).into_iter().collect::<std::collections::BTreeSet<_>>();
        let available: HashMap<&str, &AssetEntry> =
            self.meshes().into_iter().map(|entry| (entry.name.as_str(), entry)).collect();
        let referenced =
            objects.iter().filter_map(|object| object.mesh.as_deref()).collect::<std::collections::BTreeSet<_>>();
        for name in referenced {
            let Some(entry) = available.get(name) else { continue };
            let path = match entry.path.canonicalize() {
                Ok(path) => path,
                Err(error) => {
                    issues.insert(format!("{name} → {error}"));
                    continue;
                }
            };
            if let Some(project) = &self.project_root {
                let root = match project.canonicalize() {
                    Ok(root) => root,
                    Err(error) => {
                        issues.insert(format!("{name} → project root: {error}"));
                        continue;
                    }
                };
                if !path.starts_with(root) {
                    issues.insert(format!("{name} → asset resolves outside the project"));
                    continue;
                }
            }
            let validation = read_asset_source(&path).and_then(|bytes| decode_mesh(&entry.name, &bytes).map(|_| ()));
            if let Err(error) = validation {
                issues.insert(format!("{name} → {error}"));
            }
        }
        issues.into_iter().collect()
    }

    pub fn scenes(&self) -> Vec<&AssetEntry> {
        self.entries.iter().filter(|e| e.kind == AssetKind::Scene).collect()
    }
}

#[cfg(test)]
mod collision_tests {
    use super::*;
    use glam::Quat;

    fn object(mesh: Option<&str>) -> Object {
        Object {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "test".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: mesh.map(str::to_owned),
            material: [1.; 4],
            pbr_override: None,
            dynamic_body: false,
            script: Default::default(),
            camera: None,
        }
    }

    #[test]
    fn asset_validation_reports_unique_missing_and_invalid_mesh_references() {
        let mut registry = gv_assets::AssetServer::default();
        let available_path = PathBuf::from("assets/meshes/present.obj");
        let available = AssetEntry {
            id: registry.register(&available_path),
            name: "present.obj".into(),
            kind: AssetKind::Mesh,
            path: available_path,
            size: 128,
            modified: None,
        };
        let index = AssetIndex {
            project_root: None,
            entries: vec![available],
            registry,
            registry_error: None,
            registry_baseline: None,
            last_poll: std::time::Instant::now(),
            dependencies: HashMap::new(),
            directory_stamps: [None; 2],
        };
        let objects = vec![
            object(Some("present.obj")),
            object(Some("missing.obj")),
            object(Some("missing.obj")),
            object(Some("../escape.obj")),
            object(None),
        ];
        assert_eq!(index.missing_mesh_references(&objects), ["../escape.obj", "missing.obj"]);
    }

    #[test]
    fn export_asset_preflight_decodes_only_referenced_project_assets() {
        let workspace = std::env::temp_dir().join(format!("gv-export-preflight-{}", uuid::Uuid::new_v4()));
        let directory = workspace.join("Project");
        std::fs::create_dir_all(&directory).unwrap();
        let valid_path = directory.join("valid.obj");
        let invalid_path = directory.join("invalid.obj");
        let unused_path = directory.join("unused.obj");
        let outside_path = workspace.join("outside.obj");
        std::fs::write(&valid_path, b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        std::fs::write(&invalid_path, b"not a mesh").unwrap();
        std::fs::write(&unused_path, b"not a mesh either").unwrap();
        std::fs::write(&outside_path, b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let mut registry = gv_assets::AssetServer::default();
        let entries = [
            (&valid_path, "valid.obj"),
            (&invalid_path, "invalid.obj"),
            (&unused_path, "unused.obj"),
            (&outside_path, "escape.obj"),
        ]
        .into_iter()
        .map(|(path, name)| AssetEntry {
            id: registry.register(path),
            name: name.into(),
            kind: AssetKind::Mesh,
            path: path.clone(),
            size: std::fs::metadata(path).unwrap().len(),
            modified: None,
        })
        .collect();
        let index = AssetIndex {
            project_root: Some(directory.clone()),
            entries,
            registry,
            registry_error: None,
            registry_baseline: None,
            last_poll: std::time::Instant::now(),
            dependencies: HashMap::new(),
            directory_stamps: [None; 2],
        };
        let objects = vec![
            object(Some("valid.obj")),
            object(Some("invalid.obj")),
            object(Some("missing.obj")),
            object(Some("escape.obj")),
        ];
        let issues = index.export_asset_preflight(&objects);
        assert_eq!(issues.len(), 3);
        assert!(issues.iter().any(|issue| issue == "missing.obj"));
        assert!(issues.iter().any(|issue| issue.starts_with("invalid.obj →")));
        assert!(issues.iter().any(|issue| issue == "escape.obj → asset resolves outside the project"));
        std::fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn export_preflight_reports_missing_and_unsafe_gltf_dependencies() {
        let directory = std::env::temp_dir().join(format!("gv-asset-validation-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("mesh.gltf");
        std::fs::write(&path, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#).unwrap();
        let mut registry = gv_assets::AssetServer::default();
        let entry = AssetEntry {
            id: registry.register(&path),
            name: "mesh.gltf".into(),
            kind: AssetKind::Mesh,
            path: path.clone(),
            size: 80,
            modified: None,
        };
        let index = AssetIndex {
            project_root: None,
            entries: vec![entry],
            registry,
            registry_error: None,
            registry_baseline: None,
            last_poll: std::time::Instant::now(),
            dependencies: HashMap::new(),
            directory_stamps: [None; 2],
        };
        let objects = [object(Some("mesh.gltf"))];
        assert!(index.export_asset_preflight(&objects)[0].contains("mesh.bin"));

        std::fs::write(&path, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"../escape.bin","byteLength":4}]}"#)
            .unwrap();
        assert!(index.export_asset_preflight(&objects)[0].contains("Unsupported glTF resource path"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn asset_index_scans_saves_ids_and_reopens_after_project_relocation() {
        let workspace = std::env::temp_dir().join(format!("gv-asset-index-root-{}", uuid::Uuid::new_v4()));
        let project = workspace.join("Project");
        let moved = workspace.join("MovedProject");
        let meshes = project.join("assets/meshes");
        std::fs::create_dir_all(&meshes).unwrap();
        std::fs::write(meshes.join("sample.obj"), b"mesh bytes").unwrap();

        let mut index = AssetIndex::for_project(project.clone());
        assert_eq!(index.meshes().iter().map(|entry| entry.name.as_str()).collect::<Vec<_>>(), ["sample.obj"]);
        std::fs::write(meshes.join("second.obj"), b"second mesh").unwrap();
        let now = std::time::Instant::now() + std::time::Duration::from_secs(2);
        index.directory_stamps = [None; 2];
        assert_eq!(index.poll_changed_meshes(now), ["second.obj"]);
        let ids_before_move: Vec<_> = index.meshes().into_iter().map(|entry| entry.id).collect();
        index.save_registry().unwrap();
        assert!(project.join("assets/asset-registry.json").is_file());

        std::fs::rename(&project, &moved).unwrap();
        let mut index = AssetIndex::for_project(moved.clone());
        assert_eq!(index.meshes().len(), 2);
        assert_eq!(index.meshes().iter().map(|entry| entry.id).collect::<Vec<_>>(), ids_before_move);
        assert_eq!(index.meshes()[0].path, moved.join("assets/meshes/sample.obj"));
        assert_eq!(index.meshes()[1].path, moved.join("assets/meshes/second.obj"));
        assert!(index.registry_error.is_none());
        assert!(index.save_registry().is_ok());
        std::fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn asset_registry_save_creates_missing_project_asset_directory() {
        let project = std::env::temp_dir().join(format!("gv-empty-project-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&project).unwrap();
        let mut index = AssetIndex::for_project(project.clone());
        index.save_registry().unwrap();
        assert!(project.join("assets/asset-registry.json").is_file());
        std::fs::remove_dir_all(project).unwrap();
    }

    #[test]
    fn failed_mesh_reload_preserves_previous_geometry() {
        let path = std::env::temp_dir().join(format!("gv-mesh-reload-{}.obj", uuid::Uuid::new_v4()));
        let mut library = MeshLibrary::default();
        std::fs::write(&path, b"v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();
        library.reload_mesh_from("test.obj", &path).unwrap();
        let count = library.cache["test.obj"].indices.len();
        std::fs::write(&path, b"invalid mesh").unwrap();
        assert!(library.reload_mesh_from("test.obj", &path).is_err());
        assert_eq!(library.cache["test.obj"].indices.len(), count);
        std::fs::write(&path, b"v 0 0 0\nv 2 0 0\nv 0 0 2\nf 1 2 3\n").unwrap();
        library.reload_mesh_from("test.obj", &path).unwrap();
        assert_eq!(library.cache["test.obj"].bounds_max.x, 2.);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn mesh_library_reopens_project_mesh_after_project_relocation() {
        let workspace = std::env::temp_dir().join(format!("gv-mesh-project-{}", uuid::Uuid::new_v4()));
        let project = workspace.join("Project");
        let moved = workspace.join("MovedProject");
        std::fs::create_dir_all(&workspace).unwrap();
        let source = workspace.join("source.obj");
        std::fs::write(&source, b"v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();

        let mut library = MeshLibrary::default();
        library.set_project_root(Some(project.clone()));
        let object = object(Some("source.obj"));
        library.update(std::slice::from_ref(&object), &[crate::Transform::IDENTITY]);
        assert!(library.error.as_deref().is_some_and(|error| error.contains("source.obj")));
        assert!(library.vertices.is_empty());

        import_file_for_project(&source, Some(&project)).unwrap();
        library.refresh();
        library.update(std::slice::from_ref(&object), &[crate::Transform::IDENTITY]);
        assert!(!library.vertices.is_empty(), "mesh loads from the original project root");
        assert!(library.error.is_none(), "importing the missing filename repairs its scene reference");

        std::fs::rename(&project, &moved).unwrap();
        library.set_project_root(Some(moved));
        library.update(&[object], &[crate::Transform::IDENTITY]);
        assert!(!library.vertices.is_empty(), "same scene mesh reference resolves after project relocation");
        assert!(library.error.is_none());
        std::fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn collision_uses_mesh_triangles_and_world_distance_after_scaling() {
        let mut library = MeshLibrary::default();
        let mesh = decode_mesh("triangle.obj", b"v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();
        library.cache.insert("triangle.obj".into(), mesh);
        let transform =
            Transform { position: Vec3::new(4., 2., 0.), scale: Vec3::new(2., 3., 4.), rotation: Quat::IDENTITY };
        let ray = gv_physics::Ray { origin: Vec3::new(4.5, 8., 0.5), direction: -Vec3::Y, max_distance: 10. };
        let object = object(Some("triangle.obj"));
        assert_eq!(library.raycast_object(&object, transform, ray), Some(6.));
        assert_eq!(
            library.raycast_object(&object, transform, gv_physics::Ray { origin: Vec3::new(5.8, 8., 3.6), ..ray }),
            None
        );
        assert_eq!(library.collision.len(), 1);
        library.invalidate("triangle.obj");
        assert!(library.collision.is_empty());
    }

    #[test]
    fn box_collision_respects_rotation_and_distance_limit() {
        let mut library = MeshLibrary::default();
        let transform = Transform {
            rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            scale: Vec3::new(4., 2., 2.),
            ..Transform::IDENTITY
        };
        let ray = gv_physics::Ray { origin: Vec3::new(0., 5., 0.), direction: -Vec3::Y, max_distance: 10. };
        let distance = library.raycast_object(&object(None), transform, ray).unwrap();
        assert!((distance - 3.).abs() < 0.0001);
        assert!(library
            .raycast_object(&object(None), transform, gv_physics::Ray { max_distance: 2., ..ray })
            .is_none());
    }
}
