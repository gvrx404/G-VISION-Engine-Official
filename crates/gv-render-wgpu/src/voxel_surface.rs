//! Convert voxel surface meshes into forward-renderer draw batches.
use crate::{ForwardRenderer, GpuError, MeshDraw, MeshVertex};
use glam::{DVec3, Vec3};
use gv_voxel::surface::{LodChunk, SurfaceMesh};
use std::ops::Range;

#[derive(Clone, Copy)]
pub struct VoxelMaterial {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub uv_meters: f64,
}

pub struct VoxelBatch {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub chunks: Vec<(LodChunk, Range<u32>)>,
}

impl VoxelBatch {
    /// Sample the signed-distance gradient in world space for consistent
    /// normals across chunks and LODs. A zero gradient keeps the mesh normal.
    pub fn build_with_field_normals(
        meshes: &[(LodChunk, SurfaceMesh)],
        render_origin: DVec3,
        material: VoxelMaterial,
        step: f64,
        field: impl Fn(DVec3) -> f64,
    ) -> Option<Self> {
        if !step.is_finite() || step <= 0. {
            return None;
        }
        let mut batch = Self::build(meshes, render_origin, material)?;
        let mut index = 0;
        let mut normals = std::collections::HashMap::<[u64; 3], Option<DVec3>>::new();
        for (chunk, mesh) in meshes.iter().filter(|(_, mesh)| !mesh.indices.is_empty()) {
            normals.try_reserve(mesh.positions.len()).ok()?;
            let origin = chunk.origin.as_dvec3();
            for &position in &mesh.positions {
                let world = origin + DVec3::from_array(position.map(f64::from));
                let key = world.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
                let normal = if let Some(normal) = normals.get(&key) {
                    *normal
                } else {
                    let gradient = DVec3::new(
                        field(world + DVec3::X * step) - field(world - DVec3::X * step),
                        field(world + DVec3::Y * step) - field(world - DVec3::Y * step),
                        field(world + DVec3::Z * step) - field(world - DVec3::Z * step),
                    );
                    if !gradient.is_finite() {
                        return None;
                    }
                    let normal = gradient.try_normalize();
                    normals.insert(key, normal);
                    normal
                };
                if let Some(normal) = normal {
                    batch.vertices[index].normal = normal.as_vec3().to_array();
                }
                index += 1;
            }
        }
        Some(batch)
    }

    /// Build a batch with area-weighted normals shared across coincident
    /// world-space vertices, including vertices in different chunks.
    pub fn build_smoothed(
        meshes: &[(LodChunk, SurfaceMesh)],
        render_origin: DVec3,
        material: VoxelMaterial,
    ) -> Option<Self> {
        let mut batch = Self::build(meshes, render_origin, material)?;
        let key = |origin: DVec3, position: [f32; 3]| {
            let world = origin + DVec3::from_array(position.map(f64::from));
            world.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() })
        };
        let mut sums = std::collections::HashMap::<[u64; 3], Vec3>::new();
        for (chunk, mesh) in meshes.iter().filter(|(_, mesh)| !mesh.indices.is_empty()) {
            sums.try_reserve(mesh.positions.len()).ok()?;
            let origin = chunk.origin.as_dvec3();
            for tri in mesh.indices.as_chunks::<3>().0 {
                let points = tri.map(|i| Vec3::from_array(mesh.positions[i as usize]));
                let normal = (points[1] - points[0]).cross(points[2] - points[0]);
                for &index in tri {
                    let sum = sums.entry(key(origin, mesh.positions[index as usize])).or_default();
                    *sum += normal;
                    if !sum.is_finite() {
                        return None;
                    }
                }
            }
        }
        let mut offset = 0;
        for (chunk, mesh) in meshes.iter().filter(|(_, mesh)| !mesh.indices.is_empty()) {
            for &position in &mesh.positions {
                if let Some(normal) = sums.get(&key(chunk.origin.as_dvec3(), position)) {
                    batch.vertices[offset].normal = normal.try_normalize().unwrap_or(Vec3::Y).to_array();
                }
                offset += 1;
            }
        }
        Some(batch)
    }

    /// Build positions relative to a floating render origin. Normals are
    /// area-weighted per chunk. Empty surfaces do not create draw ranges.
    pub fn build(meshes: &[(LodChunk, SurfaceMesh)], render_origin: DVec3, material: VoxelMaterial) -> Option<Self> {
        if !render_origin.is_finite()
            || material.color.iter().any(|v| !v.is_finite() || *v < 0.)
            || !(0. ..=1.).contains(&material.metallic)
            || !(0. ..=1.).contains(&material.roughness)
            || !material.uv_meters.is_finite()
            || material.uv_meters <= 0.
        {
            return None;
        }
        let mut batch = Self { vertices: Vec::new(), indices: Vec::new(), chunks: Vec::new() };
        for (chunk, mesh) in meshes {
            if !mesh.indices.len().is_multiple_of(3)
                || batch.vertices.len().checked_add(mesh.positions.len())? > 2_000_000
                || batch.indices.len().checked_add(mesh.indices.len())? > 6_000_000
                || mesh.indices.iter().any(|&i| i as usize >= mesh.positions.len())
                || mesh.positions.iter().flatten().any(|v| !v.is_finite())
            {
                return None;
            }
            if mesh.indices.is_empty() {
                continue;
            }
            batch.vertices.try_reserve_exact(mesh.positions.len()).ok()?;
            batch.indices.try_reserve_exact(mesh.indices.len()).ok()?;
            batch.chunks.try_reserve(1).ok()?;
            let mut normals = Vec::new();
            normals.try_reserve_exact(mesh.positions.len()).ok()?;
            normals.resize(mesh.positions.len(), Vec3::ZERO);
            for tri in mesh.indices.as_chunks::<3>().0 {
                let a = Vec3::from_array(mesh.positions[tri[0] as usize]);
                let b = Vec3::from_array(mesh.positions[tri[1] as usize]);
                let c = Vec3::from_array(mesh.positions[tri[2] as usize]);
                let normal = (b - a).cross(c - a);
                if !normal.is_finite() {
                    return None;
                }
                for &index in tri {
                    normals[index as usize] += normal;
                }
            }
            let base = batch.vertices.len() as u32;
            let world_origin = chunk.origin.as_dvec3();
            let offset = world_origin - render_origin;
            for (position, normal) in mesh.positions.iter().zip(normals) {
                let local = DVec3::from_array(position.map(f64::from));
                let position = (offset + local).as_vec3();
                let uv = [
                    ((local.x + world_origin.x.rem_euclid(material.uv_meters)) / material.uv_meters) as f32,
                    ((local.z + world_origin.z.rem_euclid(material.uv_meters)) / material.uv_meters) as f32,
                ];
                if !position.is_finite() || !normal.is_finite() || uv.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                batch.vertices.push(MeshVertex {
                    position: position.to_array(),
                    normal: normal.try_normalize().unwrap_or(Vec3::Y).to_array(),
                    material: [material.color[0], material.color[1], material.color[2], 0.],
                    uv,
                    alpha: [1., 0.],
                    pbr: [material.metallic, material.roughness],
                    ..bytemuck::Zeroable::zeroed()
                });
            }
            let start = batch.indices.len() as u32;
            batch.indices.extend(mesh.indices.iter().map(|i| i + base));
            batch.chunks.push((*chunk, start..batch.indices.len() as u32));
        }
        Some(batch)
    }

    /// Replace the forward renderer's current mesh batch.
    pub fn upload(&self, renderer: &mut ForwardRenderer) -> Result<(), GpuError> {
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(self.chunks.len())
            .map_err(|_| GpuError::Frame("unable to allocate voxel draw list"))?;
        draws.extend(self.chunks.iter().map(|(_, indices)| MeshDraw {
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
    use glam::I64Vec3;

    #[test]
    fn field_normals_match_across_different_lod_vertices() {
        let fine = LodChunk { origin: I64Vec3::ZERO, level: 0 };
        let coarse = LodChunk { origin: I64Vec3::new(4, 0, 0), level: 1 };
        let meshes = [
            (fine, SurfaceMesh { positions: vec![[4., 0., 1.], [3., 0., 1.], [4., 0., 2.]], indices: vec![0, 1, 2] }),
            (coarse, SurfaceMesh { positions: vec![[0., 0., 1.], [0., 0., 3.], [2., 1., 1.]], indices: vec![0, 1, 2] }),
        ];
        let material = VoxelMaterial { color: [0.5; 3], metallic: 0., roughness: 0.8, uv_meters: 4. };
        let samples = std::cell::Cell::new(0);
        let batch = VoxelBatch::build_with_field_normals(&meshes, DVec3::ZERO, material, 0.25, |p| {
            samples.set(samples.get() + 1);
            p.y - p.x * 0.5
        })
        .unwrap();
        assert_eq!(samples.get(), 30);
        assert_eq!(batch.vertices[0].normal, batch.vertices[3].normal);
        let normal = Vec3::from_array(batch.vertices[0].normal);
        assert!(normal.x < 0. && normal.y > 0.);
        assert!(VoxelBatch::build_with_field_normals(&meshes, DVec3::ZERO, material, 0., |_| 0.).is_none());
        assert!(VoxelBatch::build_with_field_normals(&meshes, DVec3::ZERO, material, 1., |_| f64::NAN).is_none());
    }

    #[test]
    fn smooths_shared_positions_across_chunks() {
        let a = LodChunk { origin: I64Vec3::ZERO, level: 0 };
        let b = LodChunk { origin: I64Vec3::new(4, 0, 0), level: 0 };
        let meshes = [
            (a, SurfaceMesh { positions: vec![[4., 0., 0.], [3., 0., 0.], [4., 0., 1.]], indices: vec![0, 1, 2] }),
            (b, SurfaceMesh { positions: vec![[0., 0., 0.], [0., 0., 1.], [1., 1., 0.]], indices: vec![0, 1, 2] }),
        ];
        let material = VoxelMaterial { color: [0.5; 3], metallic: 0., roughness: 0.8, uv_meters: 4. };
        let batch = VoxelBatch::build_smoothed(&meshes, DVec3::ZERO, material).unwrap();
        assert_eq!(batch.vertices[0].normal, batch.vertices[3].normal);
        let normal = Vec3::from_array(batch.vertices[0].normal);
        assert!(normal.x < 0. && normal.y > 0. && (normal.length() - 1.).abs() < 1e-5);
        let local = VoxelBatch::build(&meshes, DVec3::ZERO, material).unwrap();
        assert_ne!(local.vertices[0].normal, local.vertices[3].normal);
    }

    #[test]
    fn builds_rebased_draws_and_rejects_invalid_indices() {
        let chunk = LodChunk { origin: I64Vec3::new(1_000_000, 0, 0), level: 0 };
        let mesh = || SurfaceMesh { positions: vec![[0., 0., 0.], [0., 0., 1.], [1., 0., 0.]], indices: vec![0, 1, 2] };
        let material = VoxelMaterial { color: [0.5; 3], metallic: 0., roughness: 0.8, uv_meters: 4. };
        let batch = VoxelBatch::build(&[(chunk, mesh())], DVec3::new(999_999., 0., 0.), material).unwrap();
        assert_eq!(batch.vertices[0].position, [1., 0., 0.]);
        assert_eq!(batch.vertices[0].normal, [0., 1., 0.]);
        assert_eq!(batch.chunks[0].1, 0..3);
        let mut bad = mesh();
        bad.indices[0] = 3;
        assert!(VoxelBatch::build(&[(chunk, bad)], DVec3::ZERO, material).is_none());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn uploads_voxel_batch_to_forward_renderer() {
        let gpu = crate::GpuContext::headless().unwrap();
        let mut renderer = ForwardRenderer::new(gpu, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
        let chunk = LodChunk { origin: glam::I64Vec3::ZERO, level: 0 };
        let mesh = SurfaceMesh { positions: vec![[0., 0., 0.], [0., 0., 1.], [1., 0., 0.]], indices: vec![0, 1, 2] };
        let material = VoxelMaterial { color: [0.5; 3], metallic: 0., roughness: 0.8, uv_meters: 4. };
        let batch = VoxelBatch::build(&[(chunk, mesh)], DVec3::ZERO, material).unwrap();
        batch.upload(&mut renderer).unwrap();
    }
}
