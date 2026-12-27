//! Shared bounded loading and validation for project mesh source formats.
//! World Editor terrain-cell decoding stays in the editor crate.
use crate::mesh::{import_obj, Mesh};
use std::{io::Read, path::Path};

const MAX_COOKED_BYTES: usize = 256 * 1024 * 1024;

/// Read a supported mesh file with format-specific size and resource bounds.
pub fn read_mesh_file(path: &Path) -> Result<Vec<u8>, String> {
    let extension = path.extension().and_then(|extension| extension.to_str()).map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("gltf" | "glb") => crate::gltf_file::read_gltf_file(path),
        Some("gvm") => read_bounded(path, MAX_COOKED_BYTES),
        Some("obj") => crate::gltf_file::read_mesh_source(path),
        _ => Err("Unsupported mesh source extension".into()),
    }
}

/// Decode and validate a supported mesh source using the same rules for editor and runtime hosts.
pub fn decode_mesh(name: &str, bytes: &[u8]) -> Result<Mesh, String> {
    let extension = Path::new(name).extension().and_then(|extension| extension.to_str()).map(str::to_ascii_lowercase);
    let mesh = match extension.as_deref() {
        Some("gvm") => crate::mesh_asset::decode(bytes)?,
        Some("obj") => import_obj(std::str::from_utf8(bytes).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?,
        Some("gltf" | "glb") => crate::gltf_mesh::import_gltf(bytes)?,
        _ => return Err("Unsupported mesh source extension".into()),
    };
    validate_mesh(&mesh)?;
    Ok(mesh)
}

/// Decode a supported mesh source directly from disk.
pub fn load_mesh_file(path: &Path) -> Result<Mesh, String> {
    let name = path.file_name().and_then(|name| name.to_str()).ok_or("Mesh filename is not valid UTF-8")?;
    decode_mesh(name, &read_mesh_file(path)?)
}

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut reader = file.take(limit as u64 + 1);
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let read = reader.read(&mut chunk).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        if bytes.len().checked_add(read).is_none_or(|size| size > limit) {
            return Err("Cooked mesh exceeds 256 MiB".into());
        }
        bytes.try_reserve(read).map_err(|_| "Unable to allocate mesh source bytes")?;
        bytes.extend_from_slice(&chunk[..read]);
    }
    Ok(bytes)
}

fn validate_mesh(mesh: &Mesh) -> Result<(), String> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
        return Err("Mesh must contain vertices and complete triangles".into());
    }
    if mesh.sections.len() > crate::mesh::MAX_MESH_SECTIONS {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_and_validates_supported_source_mesh() {
        let mesh = decode_mesh("shape.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, [0, 1, 2]);
    }

    #[test]
    fn rejects_unsupported_and_malformed_mesh_sources() {
        assert!(decode_mesh("terrain.gvc", b"not a mesh").is_err());
        assert!(decode_mesh("broken.obj", b"v 0 0 0\nf 1 2 3").is_err());
    }

    #[test]
    fn decodes_gltf_and_cooked_mesh_through_the_shared_loader() {
        let gltf = include_bytes!("../../../assets/meshes/Tetrahedron.gltf");
        let imported = decode_mesh("tetrahedron.gltf", gltf).unwrap();
        assert!(!imported.vertices.is_empty());
        assert!(!imported.indices.is_empty());

        let source = import_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let cooked = crate::mesh_asset::encode(&source).unwrap();
        let decoded = decode_mesh("triangle.gvm", &cooked).unwrap();
        assert_eq!(decoded.indices, source.indices);
        assert_eq!(decoded.vertices.len(), source.vertices.len());
    }

    #[test]
    fn supported_mesh_extensions_are_case_insensitive() {
        let gltf = include_bytes!("../../../assets/meshes/Tetrahedron.gltf");
        assert!(!decode_mesh("TETRAHEDRON.GLTF", gltf).unwrap().indices.is_empty());
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        assert_eq!(decode_mesh("TRIANGLE.OBJ", obj).unwrap().indices, [0, 1, 2]);

        let gltf_path = std::env::temp_dir().join(format!("gv-mesh-loader-{}.GLTF", uuid::Uuid::new_v4()));
        std::fs::write(&gltf_path, gltf).unwrap();
        assert!(!load_mesh_file(&gltf_path).unwrap().indices.is_empty());
        std::fs::remove_file(gltf_path).unwrap();

        let path = std::env::temp_dir().join(format!("gv-mesh-loader-{}.OBJ", uuid::Uuid::new_v4()));
        std::fs::write(&path, obj).unwrap();
        assert_eq!(load_mesh_file(&path).unwrap().indices, [0, 1, 2]);
        std::fs::remove_file(path).unwrap();
    }
}
