//! Forward-renderer batches for terrain-conforming spline ribbons.
use crate::{terrain_mesh::TerrainMaterial, ForwardRenderer, GpuError, MeshDraw, MeshVertex};
use glam::Vec3;
use gv_terrain::spline::PathMesh;
use std::ops::Range;

pub struct PathBatch {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub paths: Vec<Range<u32>>,
}

impl PathBatch {
    /// Positions must already be relative to the scene's floating origin.
    /// Longitudinal UVs use distance in meters and transverse UVs span 0–1.
    pub fn build(paths: &[PathMesh], material: TerrainMaterial, uv_meters: f32) -> Option<Self> {
        if !uv_meters.is_finite()
            || uv_meters <= 0.
            || material.color.iter().any(|v| !v.is_finite() || *v < 0.)
            || !(0. ..=1.).contains(&material.metallic)
            || !(0. ..=1.).contains(&material.roughness)
        {
            return None;
        }
        let mut batch = Self { vertices: Vec::new(), indices: Vec::new(), paths: Vec::new() };
        for path in paths {
            if path.positions.len() != path.distance.len()
                || !path.positions.len().is_multiple_of(2)
                || !path.indices.len().is_multiple_of(3)
                || path.indices.iter().any(|&i| i as usize >= path.positions.len())
                || path.positions.iter().flatten().chain(path.distance.iter()).any(|v| !v.is_finite())
                || batch.vertices.len().checked_add(path.positions.len())? > 2_000_000
                || batch.indices.len().checked_add(path.indices.len())? > 6_000_000
            {
                return None;
            }
            if path.indices.is_empty() {
                continue;
            }
            batch.vertices.try_reserve_exact(path.positions.len()).ok()?;
            batch.indices.try_reserve_exact(path.indices.len()).ok()?;
            batch.paths.try_reserve(1).ok()?;
            let mut normals = Vec::new();
            normals.try_reserve_exact(path.positions.len()).ok()?;
            normals.resize(path.positions.len(), Vec3::ZERO);
            for tri in path.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(path.positions[i as usize]));
                let n = (b - a).cross(c - a);
                for &i in tri {
                    normals[i as usize] += n;
                }
            }
            let base = batch.vertices.len() as u32;
            for (i, (&position, normal)) in path.positions.iter().zip(normals).enumerate() {
                let u = path.distance[i] / uv_meters;
                if !normal.is_finite() || !u.is_finite() {
                    return None;
                }
                batch.vertices.push(MeshVertex {
                    position,
                    normal: normal.try_normalize().unwrap_or(Vec3::Y).to_array(),
                    material: [material.color[0], material.color[1], material.color[2], 0.],
                    uv: [u, (i % 2) as f32],
                    alpha: [1., 0.],
                    pbr: [material.metallic, material.roughness],
                    ..bytemuck::Zeroable::zeroed()
                });
            }
            let start = batch.indices.len() as u32;
            batch.indices.extend(path.indices.iter().map(|i| i + base));
            batch.paths.push(start..batch.indices.len() as u32);
        }
        Some(batch)
    }

    /// Replace the current forward mesh batch with the path draws.
    pub fn upload(&self, renderer: &mut ForwardRenderer) -> Result<(), GpuError> {
        let mut draws = Vec::new();
        draws.try_reserve_exact(self.paths.len()).map_err(|_| GpuError::Frame("unable to allocate path draw list"))?;
        draws.extend(self.paths.iter().map(|indices| MeshDraw {
            indices: indices.clone(),
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: None,
            metallic_roughness: None,
            emissive: None,
            normal_map: None,
            ambient_occlusion: None,
        }));
        renderer.upload_mesh_draws(&self.vertices, &self.indices, draws)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DVec2, DVec3};
    use gv_terrain::spline::{ribbon, Bezier};

    #[test]
    fn ribbon_builds_lit_draw_with_distance_uvs() {
        let path = Bezier { points: [DVec2::ZERO, DVec2::X, DVec2::X * 2., DVec2::X * 3.], width: [2., 2.] };
        let mesh = ribbon(path, 1., DVec3::ZERO, |_, _| 0.).unwrap();
        let material = TerrainMaterial { color: [0.3; 3], metallic: 0., roughness: 0.9 };
        let batch = PathBatch::build(&[mesh], material, 2.).unwrap();
        assert_eq!(batch.paths, vec![0..18]);
        assert_eq!(batch.vertices[0].normal, [0., 1., 0.]);
        assert_eq!(batch.vertices[0].uv, [0., 0.]);
        assert_eq!(batch.vertices.last().unwrap().uv, [1.5, 1.]);
    }
}
