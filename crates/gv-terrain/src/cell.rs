//! Runtime-safe codec and render-mesh construction for one terrain/voxel cell.
use crate::{IVec2Compat, RegionId, TerrainRegion};
use glam::{IVec3, UVec2, Vec2, Vec3};
use gv_assets::mesh::{Mesh, Vertex};
use gv_voxel::{ChunkId, VoxelChunk, VoxelMode, VoxelWorld};

pub const CELL_SIDE: u32 = 32;
pub const BLOCK_COLOR: Vec3 = Vec3::new(0.72, 0.43, 0.18);

/// Encode the editor cell format without requiring editor UI or navigation code.
pub fn encode(terrain: &TerrainRegion, blocks: &VoxelChunk) -> Vec<u8> {
    let mut data = b"GVC1".to_vec();
    for index in 0..CELL_SIDE * CELL_SIDE {
        data.extend(terrain.heights[index as usize].to_le_bytes());
        data.extend(terrain.control[index as usize]);
        data.push(terrain.holes[index as usize] as u8);
        data.push((blocks.get(IVec3::new((index % CELL_SIDE) as i32, 0, (index / CELL_SIDE) as i32)) == Some(1)) as u8);
    }
    data
}

/// Decode a bounded cell payload into shared terrain and voxel data.
pub fn decode(bytes: &[u8]) -> Option<(TerrainRegion, VoxelChunk)> {
    if bytes.len() != 4 + 10 * (CELL_SIDE * CELL_SIDE) as usize || &bytes[..4] != b"GVC1" {
        return None;
    }
    let mut terrain = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(CELL_SIDE));
    let mut blocks = VoxelChunk::new(ChunkId(IVec3::ZERO), VoxelMode::Block);
    for (index, sample) in bytes[4..].as_chunks::<10>().0.iter().enumerate() {
        let height = f32::from_le_bytes(sample[..4].try_into().ok()?);
        if !(-8.0..=8.0).contains(&height) || sample[8] > 1 || sample[9] > 1 {
            return None;
        }
        terrain.heights[index] = height;
        terrain.control[index].copy_from_slice(&sample[4..8]);
        terrain.holes[index] = sample[8] != 0;
        blocks.set(IVec3::new(index as i32 % CELL_SIDE as i32, 0, index as i32 / CELL_SIDE as i32), sample[9] as i16);
    }
    Some((terrain, blocks))
}

/// Build the visible terrain surface and exposed voxel faces as validated mesh data.
pub fn build_mesh(terrain: &TerrainRegion, blocks: &VoxelChunk) -> Option<Mesh> {
    let (positions, faces) = terrain.geometry();
    let mut mesh = Mesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        bounds_min: Vec3::splat(f32::INFINITY),
        bounds_max: Vec3::splat(f32::NEG_INFINITY),
        sections: Vec::new(),
    };
    let mut append = |points: [Vec3; 3], color: Vec3| {
        let normal = (points[1] - points[0]).cross(points[2] - points[0]).normalize_or_zero();
        for position in points {
            mesh.indices.push(mesh.vertices.len() as u32);
            mesh.vertices.push(Vertex {
                position,
                normal,
                uv: Vec2::new(position.x, position.z),
                uv_mr: Vec2::new(position.x, position.z),
                uv_emissive: Vec2::new(position.x, position.z),
                uv_normal: Vec2::new(position.x, position.z),
                uv_occlusion: Vec2::new(position.x, position.z),
                map_factors: [0., 0.],
                color,
                alpha: [1., 0.],
                double_sided: false,
                emissive: Vec3::ZERO,
                pbr: [0., 1.],
            });
            mesh.bounds_min = mesh.bounds_min.min(position);
            mesh.bounds_max = mesh.bounds_max.max(position);
        }
    };
    for face in faces {
        append(face.map(|index| Vec3::from(positions[index as usize])), surface_color(terrain, face[0] as usize));
    }
    let mut world = VoxelWorld::default();
    let id = blocks.id;
    world.insert(blocks.clone());
    world.faces(id, |quad, _| {
        let [a, b, c, d] = quad.map(Vec3::from);
        append([a, b, c], BLOCK_COLOR);
        append([a, c, d], BLOCK_COLOR);
    });
    (!mesh.indices.is_empty()).then_some(mesh)
}

pub fn surface_color(terrain: &TerrainRegion, index: usize) -> Vec3 {
    let [grass, stone, _, _] = terrain.control[index];
    let grass = f32::from(grass) / 255.;
    let stone = f32::from(stone) / 255.;
    let weight = (grass + stone).max(1.);
    Vec3::new(0.29, 0.32, 0.27) * (1. - grass - stone).max(0.)
        + (Vec3::new(0.15, 0.36, 0.12) * grass + Vec3::new(0.44, 0.46, 0.5) * stone) / weight
}

/// Decode and build the render mesh for one encoded cell.
pub fn decode_mesh(bytes: &[u8]) -> Option<Mesh> {
    let (terrain, blocks) = decode(bytes)?;
    build_mesh(&terrain, &blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_roundtrip_and_runtime_mesh_decode_preserve_geometry() {
        let mut terrain = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(CELL_SIDE));
        terrain.heights[10] = 2.5;
        terrain.control[10] = [255, 0, 0, 0];
        let mut blocks = VoxelChunk::new(ChunkId(IVec3::ZERO), VoxelMode::Block);
        blocks.set(IVec3::new(4, 0, 5), 1);
        let bytes = encode(&terrain, &blocks);
        let (decoded_terrain, decoded_blocks) = decode(&bytes).unwrap();
        assert_eq!(decoded_terrain.heights[10], 2.5);
        assert_eq!(decoded_blocks.get(IVec3::new(4, 0, 5)), Some(1));
        assert!(decode_mesh(&bytes).is_some());
    }

    #[test]
    fn invalid_cell_payloads_are_rejected() {
        assert!(decode(&[]).is_none());
        let mut bytes = encode(
            &TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(CELL_SIDE)),
            &VoxelChunk::new(ChunkId(IVec3::ZERO), VoxelMode::Block),
        );
        bytes[4 + 8] = 2;
        assert!(decode(&bytes).is_none());
    }
}
