//! Versioned binary format for cooked static meshes.

use crate::mesh::{AlphaMode, MaterialTexture, Mesh, MeshSection, Vertex, Wrap};
use glam::{Vec2, Vec3};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

const MAGIC: &[u8; 4] = b"GVM1";
const MAX_FILE_BYTES: usize = 256 * 1024 * 1024;
const MAX_VERTICES: usize = 2_000_000;
const MAX_INDICES: usize = 6_000_000;
const MAX_TEXTURE_BYTES: usize = 128 * 1024 * 1024;

/// Encode a validated static mesh as a versioned, checksummed cooked asset.
pub fn encode(mesh: &Mesh) -> Result<Vec<u8>, String> {
    validate_with_cancellation(mesh, &mut || false)?;
    let mut textures: Vec<Arc<MaterialTexture>> = Vec::new();
    let mut texture_ids = HashMap::new();
    for section in &mesh.sections {
        for texture in section_textures(section).into_iter().flatten() {
            let key = Arc::as_ptr(texture) as usize;
            if !texture_ids.contains_key(&key) {
                textures.try_reserve(1).map_err(|_| "Unable to allocate mesh texture table")?;
                texture_ids.try_reserve(1).map_err(|_| "Unable to allocate mesh texture index")?;
                texture_ids.insert(key, textures.len() as u32);
                textures.push(Arc::clone(texture));
            }
        }
    }
    let texture_bytes =
        textures.iter().try_fold(0usize, |total, texture| total.checked_add(18)?.checked_add(texture.rgba.len()));
    let estimate = mesh
        .vertices
        .len()
        .checked_mul(113)
        .and_then(|bytes| bytes.checked_add(mesh.indices.len().checked_mul(4)?))
        .and_then(|bytes| bytes.checked_add(mesh.sections.len().checked_mul(29)?))
        .and_then(|bytes| bytes.checked_add(texture_bytes?))
        .and_then(|bytes| bytes.checked_add(48))
        .ok_or_else(|| "Cooked mesh size overflow".to_owned())?;
    if estimate > MAX_FILE_BYTES {
        return Err("Cooked mesh exceeds 256 MiB".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(estimate).map_err(|_| "Unable to allocate cooked mesh")?;
    out.extend_from_slice(MAGIC);
    put_u32(&mut out, mesh.vertices.len() as u32);
    put_u32(&mut out, mesh.indices.len() as u32);
    put_u32(&mut out, mesh.sections.len() as u32);
    put_u32(&mut out, textures.len() as u32);
    put_vec3(&mut out, mesh.bounds_min);
    put_vec3(&mut out, mesh.bounds_max);
    for texture in &textures {
        put_u32(&mut out, texture.size[0]);
        put_u32(&mut out, texture.size[1]);
        out.push(u8::from(texture.srgb));
        out.push(texture.wrap[0] as u8);
        out.push(texture.wrap[1] as u8);
        out.push(u8::from(texture.linear_min));
        out.push(u8::from(texture.linear_mag));
        out.push(match texture.linear_mip {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
        put_u32(&mut out, texture.rgba.len() as u32);
        out.extend_from_slice(&texture.rgba);
    }
    for vertex in &mesh.vertices {
        put_vec3(&mut out, vertex.position);
        put_vec3(&mut out, vertex.normal);
        for uv in [vertex.uv, vertex.uv_mr, vertex.uv_emissive, vertex.uv_normal, vertex.uv_occlusion] {
            put_vec2(&mut out, uv);
        }
        for value in vertex.map_factors {
            put_f32(&mut out, value);
        }
        put_vec3(&mut out, vertex.color);
        for value in vertex.alpha {
            put_f32(&mut out, value);
        }
        out.push(u8::from(vertex.double_sided));
        put_vec3(&mut out, vertex.emissive);
        for value in vertex.pbr {
            put_f32(&mut out, value);
        }
    }
    for &index in &mesh.indices {
        put_u32(&mut out, index);
    }
    for section in &mesh.sections {
        put_u32(&mut out, section.indices.start);
        put_u32(&mut out, section.indices.end);
        out.push(match section.alpha_mode {
            AlphaMode::Opaque => 0,
            AlphaMode::Mask => 1,
            AlphaMode::Blend => 2,
        });
        for texture in section_textures(section) {
            let id = match texture {
                Some(texture) => texture_ids
                    .get(&(Arc::as_ptr(texture) as usize))
                    .copied()
                    .ok_or("Mesh texture table changed while encoding")?,
                None => u32::MAX,
            };
            put_u32(&mut out, id);
        }
    }
    let checksum = crc32fast::hash(&out);
    put_u32(&mut out, checksum);
    if out.len() > MAX_FILE_BYTES {
        return Err("Cooked mesh exceeds 256 MiB".into());
    }
    Ok(out)
}

/// Decode a bounded cooked mesh and reject malformed values before returning it.
pub fn decode(bytes: &[u8]) -> Result<Mesh, String> {
    decode_with_cancellation(bytes, || false)
}

/// Decode a cooked mesh while periodically checking cancellation between
/// bounded checksum, texture and geometry operations.
pub fn decode_with_cancellation(bytes: &[u8], mut is_cancelled: impl FnMut() -> bool) -> Result<Mesh, String> {
    if is_cancelled() {
        return Err("Cooked mesh decode cancelled".into());
    }
    if bytes.len() < 52 || bytes.len() > MAX_FILE_BYTES {
        return Err("Invalid cooked mesh size".into());
    }
    let payload_len = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_len..].try_into().map_err(|_| "Invalid cooked mesh checksum")?);
    let mut checksum = crc32fast::Hasher::new();
    for chunk in bytes[..payload_len].chunks(1024 * 1024) {
        if is_cancelled() {
            return Err("Cooked mesh decode cancelled".into());
        }
        checksum.update(chunk);
    }
    if checksum.finalize() != expected {
        return Err("Cooked mesh checksum mismatch".into());
    }
    let mut input = Reader { bytes: &bytes[..payload_len], cursor: 0 };
    if input.take(4)? != MAGIC {
        return Err("Unsupported cooked mesh version".into());
    }
    let vertex_count = input.count(MAX_VERTICES, "vertex")?;
    let index_count = input.count(MAX_INDICES, "index")?;
    let section_count = input.count(crate::mesh::MAX_MESH_SECTIONS, "section")?;
    let texture_count = input.count(crate::mesh::MAX_MESH_SECTIONS.saturating_mul(5), "texture")?;
    if vertex_count == 0 || index_count == 0 || !index_count.is_multiple_of(3) {
        return Err("Cooked mesh has no complete triangle geometry".into());
    }
    let minimum_payload = vertex_count
        .checked_mul(113)
        .and_then(|n| n.checked_add(index_count.checked_mul(4)?))
        .and_then(|n| n.checked_add(section_count.checked_mul(29)?))
        .and_then(|n| n.checked_add(texture_count.checked_mul(18)?))
        .and_then(|n| n.checked_add(44))
        .ok_or("Cooked mesh count overflow")?;
    if minimum_payload > payload_len {
        return Err("Cooked mesh counts exceed available payload".into());
    }
    let bounds_min = input.vec3()?;
    let bounds_max = input.vec3()?;
    if !bounds_min.is_finite() || !bounds_max.is_finite() || bounds_min.cmpgt(bounds_max).any() {
        return Err("Invalid cooked mesh bounds".into());
    }
    let mut textures = Vec::new();
    textures.try_reserve_exact(texture_count).map_err(|_| "Unable to allocate cooked mesh textures")?;
    let mut decoded_bytes = 0usize;
    for texture_index in 0..texture_count {
        if texture_index.is_multiple_of(32) && is_cancelled() {
            return Err("Cooked mesh decode cancelled".into());
        }
        let width = input.u32()?;
        let height = input.u32()?;
        let srgb = input.boolean()?;
        let wrap = [input.wrap()?, input.wrap()?];
        let linear_min = input.boolean()?;
        let linear_mag = input.boolean()?;
        let linear_mip = match input.byte()? {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            _ => return Err("Invalid cooked mesh mip filter".into()),
        };
        let length = input.count(MAX_TEXTURE_BYTES, "texture byte")?;
        let expected_len = u64::from(width).checked_mul(u64::from(height)).and_then(|n| n.checked_mul(4));
        if width == 0 || height == 0 || width > 4096 || height > 4096 || expected_len != Some(length as u64) {
            return Err("Invalid cooked mesh texture dimensions".into());
        }
        decoded_bytes = decoded_bytes
            .checked_add(length)
            .filter(|&n| n <= MAX_TEXTURE_BYTES)
            .ok_or("Cooked mesh texture budget exceeded")?;
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(length).map_err(|_| "Unable to allocate cooked mesh texture pixels")?;
        rgba.extend_from_slice(input.take(length)?);
        textures.push(Arc::new(MaterialTexture {
            size: [width, height],
            rgba,
            srgb,
            wrap,
            linear_min,
            linear_mag,
            linear_mip,
        }));
    }
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(vertex_count).map_err(|_| "Unable to allocate cooked mesh vertices")?;
    for vertex_index in 0..vertex_count {
        if vertex_index.is_multiple_of(1024) && is_cancelled() {
            return Err("Cooked mesh decode cancelled".into());
        }
        let position = input.vec3()?;
        let normal = input.vec3()?;
        let uv = input.vec2()?;
        let uv_mr = input.vec2()?;
        let uv_emissive = input.vec2()?;
        let uv_normal = input.vec2()?;
        let uv_occlusion = input.vec2()?;
        let map_factors = [input.f32()?, input.f32()?];
        let color = input.vec3()?;
        let alpha = [input.f32()?, input.f32()?];
        let double_sided = input.boolean()?;
        let emissive = input.vec3()?;
        let pbr = [input.f32()?, input.f32()?];
        let values = [
            position.x,
            position.y,
            position.z,
            normal.x,
            normal.y,
            normal.z,
            uv.x,
            uv.y,
            uv_mr.x,
            uv_mr.y,
            uv_emissive.x,
            uv_emissive.y,
            uv_normal.x,
            uv_normal.y,
            uv_occlusion.x,
            uv_occlusion.y,
            map_factors[0],
            map_factors[1],
            color.x,
            color.y,
            color.z,
            alpha[0],
            alpha[1],
            emissive.x,
            emissive.y,
            emissive.z,
            pbr[0],
            pbr[1],
        ];
        if values.iter().any(|v| !v.is_finite()) {
            return Err("Cooked mesh contains non-finite vertex data".into());
        }
        vertices.push(Vertex {
            position,
            normal,
            uv,
            uv_mr,
            uv_emissive,
            uv_normal,
            uv_occlusion,
            map_factors,
            color,
            alpha,
            double_sided,
            emissive,
            pbr,
        });
    }
    let mut indices = Vec::new();
    indices.try_reserve_exact(index_count).map_err(|_| "Unable to allocate cooked mesh indices")?;
    for index_offset in 0..index_count {
        if index_offset.is_multiple_of(4096) && is_cancelled() {
            return Err("Cooked mesh decode cancelled".into());
        }
        let index = input.u32()?;
        if index as usize >= vertex_count {
            return Err("Cooked mesh index is out of range".into());
        }
        indices.push(index);
    }
    let mut sections = Vec::new();
    sections.try_reserve_exact(section_count).map_err(|_| "Unable to allocate cooked mesh sections")?;
    let mut next_index = 0u32;
    for section_index in 0..section_count {
        if section_index.is_multiple_of(128) && is_cancelled() {
            return Err("Cooked mesh decode cancelled".into());
        }
        let start = input.u32()?;
        let end = input.u32()?;
        if start != next_index
            || end <= start
            || end as usize > index_count
            || !start.is_multiple_of(3)
            || !end.is_multiple_of(3)
        {
            return Err("Invalid cooked mesh section range".into());
        }
        next_index = end;
        let alpha_mode = match input.byte()? {
            0 => AlphaMode::Opaque,
            1 => AlphaMode::Mask,
            2 => AlphaMode::Blend,
            _ => return Err("Invalid cooked mesh alpha mode".into()),
        };
        let mut maps: [Option<Arc<MaterialTexture>>; 5] = std::array::from_fn(|_| None);
        for map in &mut maps {
            let id = input.u32()?;
            *map = if id == u32::MAX {
                None
            } else {
                Some(Arc::clone(textures.get(id as usize).ok_or("Invalid cooked mesh texture reference")?))
            };
        }
        let [base_color, metallic_roughness, emissive, normal_map, ambient_occlusion] = maps;
        sections.push(MeshSection {
            indices: start..end,
            alpha_mode,
            base_color,
            metallic_roughness,
            emissive,
            normal_map,
            ambient_occlusion,
        });
    }
    if input.cursor != input.bytes.len() || (!sections.is_empty() && next_index as usize != index_count) {
        return Err("Cooked mesh has trailing data or uncovered indices".into());
    }
    let mesh = Mesh { vertices, indices, bounds_min, bounds_max, sections };
    validate_with_cancellation(&mesh, &mut is_cancelled)?;
    Ok(mesh)
}

fn validate_with_cancellation(mesh: &Mesh, is_cancelled: &mut impl FnMut() -> bool) -> Result<(), String> {
    if mesh.vertices.is_empty()
        || mesh.vertices.len() > MAX_VERTICES
        || mesh.indices.is_empty()
        || mesh.indices.len() > MAX_INDICES
        || !mesh.indices.len().is_multiple_of(3)
        || mesh.sections.len() > crate::mesh::MAX_MESH_SECTIONS
        || !mesh.bounds_min.is_finite()
        || !mesh.bounds_max.is_finite()
        || mesh.bounds_min.cmpgt(mesh.bounds_max).any()
    {
        return Err("Invalid cooked mesh geometry".into());
    }
    for (index_offset, &index) in mesh.indices.iter().enumerate() {
        if index_offset.is_multiple_of(4096) && is_cancelled() {
            return Err("Cooked mesh validation cancelled".into());
        }
        if index as usize >= mesh.vertices.len() {
            return Err("Cooked mesh index is out of range".into());
        }
    }
    let mut texture_bytes = 0usize;
    let mut checked_textures = HashSet::new();
    checked_textures
        .try_reserve(mesh.sections.len().saturating_mul(5))
        .map_err(|_| "Unable to allocate cooked mesh texture validation index")?;
    for (vertex_index, vertex) in mesh.vertices.iter().enumerate() {
        if vertex_index.is_multiple_of(1024) && is_cancelled() {
            return Err("Cooked mesh validation cancelled".into());
        }
        let values = [
            vertex.position.x,
            vertex.position.y,
            vertex.position.z,
            vertex.normal.x,
            vertex.normal.y,
            vertex.normal.z,
            vertex.uv.x,
            vertex.uv.y,
            vertex.uv_mr.x,
            vertex.uv_mr.y,
            vertex.uv_emissive.x,
            vertex.uv_emissive.y,
            vertex.uv_normal.x,
            vertex.uv_normal.y,
            vertex.uv_occlusion.x,
            vertex.uv_occlusion.y,
            vertex.map_factors[0],
            vertex.map_factors[1],
            vertex.color.x,
            vertex.color.y,
            vertex.color.z,
            vertex.alpha[0],
            vertex.alpha[1],
            vertex.emissive.x,
            vertex.emissive.y,
            vertex.emissive.z,
            vertex.pbr[0],
            vertex.pbr[1],
        ];
        if values.iter().any(|v| !v.is_finite())
            || vertex.position.abs().max_element() > 1_000_000.
            || !(0.5..=1.5).contains(&vertex.normal.length_squared())
            || !vertex.normal.length_squared().is_finite()
            || vertex.color.min_element() < 0.
            || vertex.alpha.iter().any(|value| !(0. ..=1.).contains(value))
            || vertex.pbr.iter().any(|value| !(0. ..=1.).contains(value))
            || vertex.map_factors[0].abs() > 100.
            || !(0. ..=1.).contains(&vertex.map_factors[1])
        {
            return Err("Cooked mesh contains non-finite vertex data".into());
        }
        if vertex.position.cmplt(mesh.bounds_min).any() || vertex.position.cmpgt(mesh.bounds_max).any() {
            return Err("Cooked mesh bounds do not contain all vertices".into());
        }
    }
    let mut next = 0u32;
    for (section_index, section) in mesh.sections.iter().enumerate() {
        if section_index.is_multiple_of(128) && is_cancelled() {
            return Err("Cooked mesh validation cancelled".into());
        }
        if section.indices.start != next
            || section.indices.end <= next
            || section.indices.end as usize > mesh.indices.len()
            || !section.indices.start.is_multiple_of(3)
            || !section.indices.end.is_multiple_of(3)
        {
            return Err("Invalid cooked mesh section range".into());
        }
        next = section.indices.end;
        for texture in section_textures(section).into_iter().flatten() {
            let len = u64::from(texture.size[0]).checked_mul(u64::from(texture.size[1])).and_then(|n| n.checked_mul(4));
            if texture.size[0] == 0
                || texture.size[1] == 0
                || texture.size[0] > 4096
                || texture.size[1] > 4096
                || len != Some(texture.rgba.len() as u64)
                || texture.rgba.len() > MAX_TEXTURE_BYTES
            {
                return Err("Invalid cooked mesh texture".into());
            }
            if checked_textures.insert(Arc::as_ptr(texture) as usize) {
                texture_bytes = texture_bytes
                    .checked_add(texture.rgba.len())
                    .filter(|&bytes| bytes <= MAX_TEXTURE_BYTES)
                    .ok_or("Cooked mesh texture budget exceeded")?;
            }
        }
    }
    if !mesh.sections.is_empty() && next as usize != mesh.indices.len() {
        return Err("Cooked mesh sections do not cover indices".into());
    }
    Ok(())
}

fn section_textures(section: &MeshSection) -> [Option<&Arc<MaterialTexture>>; 5] {
    [
        section.base_color.as_ref(),
        section.metallic_roughness.as_ref(),
        section.emissive.as_ref(),
        section.normal_map.as_ref(),
        section.ambient_occlusion.as_ref(),
    ]
}
fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn put_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn put_vec2(out: &mut Vec<u8>, value: Vec2) {
    put_f32(out, value.x);
    put_f32(out, value.y);
}
fn put_vec3(out: &mut Vec<u8>, value: Vec3) {
    put_f32(out, value.x);
    put_f32(out, value.y);
    put_f32(out, value.z);
}

struct Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}
impl Reader<'_> {
    fn take(&mut self, length: usize) -> Result<&[u8], String> {
        let end = self.cursor.checked_add(length).ok_or("Invalid cooked mesh range")?;
        let value = self.bytes.get(self.cursor..end).ok_or("Truncated cooked mesh")?;
        self.cursor = end;
        Ok(value)
    }
    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn boolean(&mut self) -> Result<bool, String> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("Invalid cooked mesh boolean".into()),
        }
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "Truncated cooked mesh")?))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "Truncated cooked mesh")?))
    }
    fn vec2(&mut self) -> Result<Vec2, String> {
        Ok(Vec2::new(self.f32()?, self.f32()?))
    }
    fn vec3(&mut self) -> Result<Vec3, String> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    fn count(&mut self, limit: usize, what: &str) -> Result<usize, String> {
        let count = self.u32()? as usize;
        if count > limit {
            return Err(format!("Cooked mesh {what} count exceeds limit"));
        }
        Ok(count)
    }
    fn wrap(&mut self) -> Result<Wrap, String> {
        match self.byte()? {
            0 => Ok(Wrap::Repeat),
            1 => Ok(Wrap::Mirror),
            2 => Ok(Wrap::Clamp),
            _ => Err("Invalid cooked mesh texture wrap".into()),
        }
    }
}
