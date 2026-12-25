//! Bounded local glTF file loading with embedded external resources.
use crate::gltf_mesh::{embed_gltf_resources, embedded_payload, MAX_SOURCE};
use base64::Engine;
use gltf::buffer::Source;
use std::{io::Read, path::Path};

pub(crate) fn load_document(source: &[u8]) -> Result<(gltf::Document, Vec<Vec<u8>>), String> {
    if source.len() > MAX_SOURCE {
        return Err("glTF source exceeds 32 MiB".into());
    }
    let gltf::Gltf { document, mut blob } = gltf::Gltf::from_slice(source).map_err(|e| e.to_string())?;
    let mut buffers = Vec::new();
    buffers.try_reserve_exact(document.buffers().size_hint().0).map_err(|_| "Unable to allocate glTF buffer table")?;
    let mut remaining = MAX_SOURCE;
    for buffer in document.buffers() {
        if buffer.length() > remaining {
            return Err("glTF buffers exceed 32 MiB".into());
        }
        let data = match buffer.source() {
            Source::Bin => blob.take().ok_or("Missing GLB binary chunk")?,
            Source::Uri(uri) => {
                let payload = embedded_payload(uri).ok_or("External glTF buffers must be embedded")?;
                base64::engine::general_purpose::STANDARD.decode(payload).map_err(|e| e.to_string())?
            }
        };
        if data.len() < buffer.length() || data.len() > remaining {
            return Err("Invalid glTF buffer length".into());
        }
        remaining -= data.len();
        buffers.push(data);
    }
    for view in document.views() {
        if view.offset().checked_add(view.length()).is_none_or(|end| end > view.buffer().length()) {
            return Err("Invalid glTF buffer view".into());
        }
    }
    Ok((document, buffers))
}

pub fn read_mesh_source(path: &Path) -> Result<Vec<u8>, String> {
    read_bounded(path, MAX_SOURCE)
}

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let mut reader = std::fs::File::open(path).map_err(|e| e.to_string())?.take(limit as u64 + 1);
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let read = reader.read(&mut chunk).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        if bytes.len().checked_add(read).is_none_or(|size| size > limit) {
            return Err("File exceeds the mesh import size limit".into());
        }
        bytes.try_reserve(read).map_err(|_| "Unable to allocate glTF source bytes")?;
        bytes.extend_from_slice(&chunk[..read]);
    }
    Ok(bytes)
}

fn sidecar_path(directory: &Path, uri: &str) -> Result<std::path::PathBuf, String> {
    let decoded = percent_encoding::percent_decode_str(uri).decode_utf8().map_err(|e| e.to_string())?;
    if decoded.split('/').any(|component| {
        component.is_empty()
            || component == "."
            || component == ".."
            || component.ends_with(['.', ' '])
            || !crate::cook::portable_component(component)
            || !component.bytes().all(|c| c.is_ascii_alphanumeric() || b"_.- ".contains(&c))
    }) {
        return Err(format!("Unsupported glTF resource path {uri:?}"));
    }
    let path = directory.join(decoded.as_ref());
    // Check the closest existing ancestor so missing files can be watched too.
    let ancestor = path.ancestors().find(|p| p.exists()).ok_or("Missing glTF source directory")?;
    let resolved = ancestor.canonicalize().map_err(|e| format!("{uri}: {e}"))?;
    if !resolved.starts_with(directory) {
        return Err(format!("glTF resource {uri:?} must be inside the source folder"));
    }
    Ok(path)
}

fn read_sidecar(directory: &Path, uri: &str, limit: usize) -> Result<Vec<u8>, String> {
    let path = sidecar_path(directory, uri)?.canonicalize().map_err(|e| format!("{uri}: {e}"))?;
    if !path.starts_with(directory) || !path.is_file() {
        return Err(format!("glTF resource {uri:?} must be a file inside the source folder"));
    }
    read_bounded(&path, limit)
}

/// List local resources referenced by a JSON glTF, including missing files.
/// Embedded data and GLB resources require no separate file watch.
pub fn gltf_dependencies(path: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    if !path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gltf")) {
        return Ok(Vec::new());
    }
    let source = read_mesh_source(path)?;
    let document = gltf::Gltf::from_slice(&source).map_err(|e| e.to_string())?.document;
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let mut paths = Vec::new();
    let buffers = document.buffers().filter_map(|b| match b.source() {
        gltf::buffer::Source::Uri(uri) => Some(uri),
        _ => None,
    });
    let images = document.images().filter_map(|i| match i.source() {
        gltf::image::Source::Uri { uri, .. } => Some(uri),
        _ => None,
    });
    for uri in buffers.chain(images).filter(|uri| !uri.starts_with("data:")) {
        paths.try_reserve(1).map_err(|_| "Unable to allocate glTF dependency paths")?;
        paths.push(sidecar_path(&directory, uri)?);
    }
    paths.sort_unstable();
    paths.dedup();
    Ok(paths)
}

impl crate::AssetServer {
    /// Refresh a registered glTF's dependency edges, including missing sidecars.
    /// Existing sidecar registrations and their own dependency edges are preserved.
    pub fn refresh_gltf_dependencies(
        &mut self,
        root: crate::AssetId,
        graph: &mut crate::dependencies::DependencyGraph,
    ) -> Result<Vec<crate::AssetId>, String> {
        let source = self.get(root).ok_or("Unknown glTF asset ID")?.path.clone();
        if !source.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gltf")) {
            return Err("Expected a JSON glTF asset".into());
        }
        let parent = source.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let canonical = parent.canonicalize().map_err(|e| e.to_string())?;
        let paths = gltf_dependencies(&source)?
            .into_iter()
            .map(|path| {
                let relative = path.strip_prefix(&canonical).map_err(|_| "Resource outside glTF folder")?;
                let path = parent.join(relative);
                if path.canonicalize().ok() == source.canonicalize().ok() {
                    return Err("glTF cannot reference itself".to_owned());
                }
                Ok(path)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(paths.len()).map_err(|_| "Unable to allocate glTF dependency IDs")?;
        for path in paths {
            let id = self.register(path);
            if !graph.contains(id) {
                graph.insert(id, vec![]);
            }
            ids.push(id);
        }
        graph.insert(root, ids.clone());
        Ok(ids)
    }
}

/// Read a local GLB or package a local JSON glTF and its resources for import.
/// Call `gltf_mesh::import_gltf` to validate and decode the returned bytes.
pub fn read_gltf_file(path: &Path) -> Result<Vec<u8>, String> {
    let source = read_mesh_source(path)?;
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("glb") => Ok(source),
        Some("gltf") => {
            let directory = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .canonicalize()
                .map_err(|e| e.to_string())?;
            embed_gltf_resources(source, |uri, limit| read_sidecar(&directory, uri, limit))
        }
        _ => Err("Expected a glTF or GLB file".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecars_reject_windows_device_names_and_encoded_traversal() {
        let directory = std::env::temp_dir().canonicalize().unwrap();
        for uri in ["CON.png", "textures/NUL.bin", "COM1.jpg", "%2e%2e/file.png", "folder./a.png"] {
            assert!(sidecar_path(&directory, uri).is_err(), "{uri}");
        }
        assert!(sidecar_path(&directory, "textures/leaf%20color.png").is_ok());
    }

    #[test]
    fn refresh_registers_sidecars_and_updates_dependency_edges() {
        let dir = std::env::temp_dir().join(format!("gv-gltf-graph-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let model = dir.join("model.gltf");
        std::fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#)
            .unwrap();
        let mut server = crate::AssetServer::default();
        let root = server.register(&model);
        let mut graph = crate::dependencies::DependencyGraph::default();
        let first = server.refresh_gltf_dependencies(root, &mut graph).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(server.id_for_path(&dir.join("mesh.bin")), Some(first[0]));
        assert_eq!(graph.load_order(root).unwrap(), [first[0], root]);
        std::fs::write(dir.join("mesh.bin"), [1, 2, 3, 4]).unwrap();
        let changed = server.scan_changes_with_dependents(&graph);
        assert!(changed.contains(&first[0]) && changed.contains(&root));
        std::fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"other.bin","byteLength":4}]}"#)
            .unwrap();
        let second = server.refresh_gltf_dependencies(root, &mut graph).unwrap();
        assert_ne!(first, second);
        assert_eq!(graph.load_order(root).unwrap(), [second[0], root]);
        std::fs::write(&model, b"invalid").unwrap();
        assert!(server.refresh_gltf_dependencies(root, &mut graph).is_err());
        assert_eq!(graph.load_order(root).unwrap(), [second[0], root]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dependencies_include_missing_local_buffers_and_reject_traversal() {
        let dir = std::env::temp_dir().join(format!("gv-deps-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let model = dir.join("model.gltf");
        std::fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#)
            .unwrap();
        let paths = gltf_dependencies(&model).unwrap();
        assert_eq!(paths, vec![dir.canonicalize().unwrap().join("mesh.bin")]);
        std::fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"../mesh.bin","byteLength":4}]}"#)
            .unwrap();
        assert!(gltf_dependencies(&model).is_err());
        std::fs::remove_file(model).unwrap();
        let uppercase = dir.join("model.GLTF");
        std::fs::write(&uppercase, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#)
            .unwrap();
        assert_eq!(gltf_dependencies(&uppercase).unwrap(), paths);
        std::fs::remove_file(uppercase).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn sidecars_are_bounded_and_confined_to_the_model_folder() {
        let dir = std::env::temp_dir().join(format!("gv-gltf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("base color.png"), [1, 2, 3]).unwrap();
        let root = dir.canonicalize().unwrap();
        let valid = read_sidecar(&root, "base%20color.png", 3);
        let too_large = read_sidecar(&root, "base%20color.png", 2);
        let traversal = read_sidecar(&root, "%2e%2e/base.png", 3);
        let absolute = read_sidecar(&root, "C%3a%5cbase.png", 3);
        std::fs::remove_file(dir.join("base color.png")).unwrap();
        std::fs::remove_dir(dir).unwrap();
        assert_eq!(valid.unwrap(), [1, 2, 3]);
        assert!(too_large.is_err() && traversal.is_err() && absolute.is_err());
    }
}
