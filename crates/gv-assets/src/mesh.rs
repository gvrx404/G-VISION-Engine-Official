//! Bounded Wavefront OBJ geometry import. Materials and external references are ignored.
use glam::{Vec2, Vec3};
use std::{ops::Range, sync::Arc};

/// Maximum material sections accepted in one imported or rendered mesh batch.
pub const MAX_MESH_SECTIONS: usize = 16_384;

#[derive(Clone, Debug, PartialEq)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
    pub uv_mr: Vec2,
    pub uv_emissive: Vec2,
    pub uv_normal: Vec2,
    pub uv_occlusion: Vec2,
    /// Normal-map scale and occlusion strength.
    pub map_factors: [f32; 2],
    /// Linear RGB modulation applied to the object's base color.
    pub color: Vec3,
    /// Base alpha multiplied by vertex alpha, and the MASK cutoff.
    pub alpha: [f32; 2],
    pub double_sided: bool,
    /// Linear RGB light emitted by the imported material.
    pub emissive: Vec3,
    /// Metallic and perceptual roughness factors from glTF.
    pub pbr: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// An empty list uses the object's material for all triangles.
    pub sections: Vec<MeshSection>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Repeat,
    Mirror,
    Clamp,
}

#[derive(Debug)]
pub struct MaterialTexture {
    pub size: [u32; 2],
    pub rgba: Vec<u8>,
    pub srgb: bool,
    pub wrap: [Wrap; 2],
    pub linear_min: bool,
    pub linear_mag: bool,
    /// None selects level zero. Some selects nearest or linear sampling across levels.
    pub linear_mip: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct MeshSection {
    pub indices: Range<u32>,
    pub alpha_mode: AlphaMode,
    pub base_color: Option<Arc<MaterialTexture>>,
    pub metallic_roughness: Option<Arc<MaterialTexture>>,
    pub emissive: Option<Arc<MaterialTexture>>,
    pub normal_map: Option<Arc<MaterialTexture>>,
    pub ambient_occlusion: Option<Arc<MaterialTexture>>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ImportError {
    pub line: usize,
    pub message: &'static str,
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OBJ line {}: {}", self.line, self.message)
    }
}
impl std::error::Error for ImportError {}

fn index(value: &str, count: usize) -> Option<usize> {
    let n: i64 = value.parse().ok()?;
    let i = if n > 0 {
        n - 1
    } else if n < 0 {
        count as i64 + n
    } else {
        return None;
    };
    (i >= 0 && (i as usize) < count).then_some(i as usize)
}

/// Imports triangles and planar convex polygons. Rejects unsupported face geometry.
pub fn import_obj(source: &str) -> Result<Mesh, ImportError> {
    import_obj_with_cancellation(source, || false)
}

/// Imports OBJ geometry while periodically checking whether the caller still
/// needs the result. Cancellation returns the same structured error shape as
/// other bounded import failures.
pub fn import_obj_with_cancellation(source: &str, mut is_cancelled: impl FnMut() -> bool) -> Result<Mesh, ImportError> {
    let error = |line, message| ImportError { line, message };
    if source.len() > 32 * 1024 * 1024 {
        return Err(error(0, "source exceeds 32 MiB"));
    }
    let (mut positions, mut uvs, mut normals) = (Vec::new(), Vec::new(), Vec::new());
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for (line, text) in source.lines().enumerate() {
        let line = line + 1;
        if line.is_multiple_of(256) && is_cancelled() {
            return Err(error(line, "import cancelled"));
        }
        let mut fields = text.split('#').next().unwrap_or("").split_whitespace();
        let Some(kind) = fields.next() else { continue };
        let parse = |s: &str| s.parse::<f32>().ok().filter(|v| v.is_finite() && v.abs() <= 1_000_000.);
        match kind {
            "v" | "vn" => {
                let xyz: Vec<_> = fields.take(3).map(parse).collect();
                if xyz.len() != 3 || xyz.iter().any(Option::is_none) {
                    return Err(error(line, "invalid vector"));
                }
                let v = Vec3::new(xyz[0].unwrap(), xyz[1].unwrap(), xyz[2].unwrap());
                if kind == "v" {
                    positions.push(v);
                } else {
                    if v.length_squared() < 1e-12 {
                        return Err(error(line, "zero normal"));
                    }
                    normals.push(v.normalize());
                }
            }
            "vt" => {
                let u = fields.next().and_then(parse).ok_or_else(|| error(line, "invalid UV"))?;
                let v = fields.next().and_then(parse).ok_or_else(|| error(line, "invalid UV"))?;
                uvs.push(Vec2::new(u, v));
            }
            "f" => {
                let mut face = Vec::new();
                for token in fields {
                    if face.len() >= 256 {
                        return Err(error(line, "face exceeds 256 corners"));
                    }
                    let mut parts = token.split('/');
                    let p = parts
                        .next()
                        .and_then(|s| index(s, positions.len()))
                        .ok_or_else(|| error(line, "invalid position index"))?;
                    let uv = parts
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(|s| index(s, uvs.len()).ok_or_else(|| error(line, "invalid UV index")))
                        .transpose()?;
                    let normal = parts
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(|s| index(s, normals.len()).ok_or_else(|| error(line, "invalid normal index")))
                        .transpose()?;
                    if parts.next().is_some() {
                        return Err(error(line, "invalid face corner"));
                    }
                    face.push((p, uv, normal));
                }
                if face.len() < 3 {
                    return Err(error(line, "face needs three corners"));
                }
                let origin = positions[face[0].0];
                let normal = (positions[face[1].0] - origin).cross(positions[face[2].0] - origin).normalize_or_zero();
                if normal == Vec3::ZERO {
                    return Err(error(line, "degenerate face"));
                }
                let tolerance = face.iter().map(|f| (positions[f.0] - origin).length()).fold(1., f32::max) * 0.0001;
                for i in 0..face.len() {
                    let a = positions[face[i].0];
                    let b = positions[face[(i + 1) % face.len()].0];
                    let c = positions[face[(i + 2) % face.len()].0];
                    if (a - origin).dot(normal).abs() > tolerance || (b - a).cross(c - b).dot(normal) <= 1e-10 {
                        return Err(error(line, "face must be planar and strictly convex"));
                    }
                }
                if vertices.len() + face.len() > 2_000_000 {
                    return Err(error(line, "vertex limit exceeded"));
                }
                let start = vertices.len() as u32;
                for (p, uv, n) in &face {
                    vertices.push(Vertex {
                        color: Vec3::ONE,
                        alpha: [1., 0.],
                        double_sided: false,
                        emissive: Vec3::ZERO,
                        pbr: [0., 1.],
                        position: positions[*p],
                        uv: uv.map_or(Vec2::ZERO, |i| uvs[i]),
                        uv_mr: uv.map_or(Vec2::ZERO, |i| uvs[i]),
                        uv_emissive: uv.map_or(Vec2::ZERO, |i| uvs[i]),
                        uv_normal: uv.map_or(Vec2::ZERO, |i| uvs[i]),
                        uv_occlusion: uv.map_or(Vec2::ZERO, |i| uvs[i]),
                        map_factors: [0., 0.],
                        normal: n.map_or(normal, |i| normals[i]),
                    });
                }
                for i in 1..face.len() - 1 {
                    indices.extend_from_slice(&[start, start + i as u32, start + i as u32 + 1]);
                }
            }
            _ => {}
        }
        if positions.len() + uvs.len() + normals.len() > 2_000_000 {
            return Err(error(line, "source attribute limit exceeded"));
        }
    }
    if vertices.is_empty() {
        return Err(error(0, "no faces"));
    }
    if is_cancelled() {
        return Err(error(0, "import cancelled"));
    }
    let bounds_min = vertices.iter().fold(Vec3::splat(f32::INFINITY), |a, v| a.min(v.position));
    let bounds_max = vertices.iter().fold(Vec3::splat(f32::NEG_INFINITY), |a, v| a.max(v.position));
    Ok(Mesh { vertices, indices, bounds_min, bounds_max, sections: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_quad_with_negative_indices_and_uvs() {
        let mesh =
            import_obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf -4/1 -3/2 -2/3 -1/4\n")
                .unwrap();
        assert_eq!(mesh.indices, [0, 1, 2, 0, 2, 3]);
        assert_eq!(mesh.vertices[0].normal, Vec3::Z);
        assert_eq!(mesh.bounds_max, Vec3::new(1., 1., 0.));
    }

    #[test]
    fn rejects_bad_indices_and_nonfinite_data() {
        assert!(import_obj("v NaN 0 0").is_err());
        assert!(import_obj("v 0 0 0\nf 1 2 3").is_err());
        assert!(import_obj("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3").is_err());
        assert!(import_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3").is_err());
    }

    #[test]
    fn bundled_pyramid_imports() {
        let mesh = import_obj(include_str!("../../../assets/meshes/Pyramid.obj")).unwrap();
        assert_eq!(mesh.indices.len(), 18);
    }

    #[test]
    fn rejects_concave_polygons() {
        let source = "v 0 0 0\nv 2 0 0\nv 1 0.5 0\nv 2 2 0\nv 0 2 0\nf 1 2 3 4 5";
        assert!(import_obj(source).is_err());
    }
}
