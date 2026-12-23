use glam::{IVec3, UVec2};
use gv_nav::NavMesh;
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use gv_voxel::{ChunkId, VoxelChunk, VoxelMode, VoxelWorld};

fn main() {
    let terrain = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(17));
    let (mut vertices, mut faces) = terrain.geometry();
    let mut scene = VoxelWorld::default();
    let chunk = ChunkId(IVec3::ZERO);
    scene.insert(VoxelChunk::new(chunk, VoxelMode::Block));
    for y in 0..3 {
        for z in 4..12 {
            scene.edit_sphere(IVec3::new(8, y, z), 0, 1);
        }
    }
    scene.faces(chunk, |quad, _| {
        let a = vertices.len() as i32;
        vertices.extend(quad);
        faces.extend([[a, a + 1, a + 2], [a, a + 2, a + 3]]);
    });
    let mut nav = NavMesh::bake(&vertices, &faces, 0.4).unwrap();
    let mut scratch = [[0.; 3]; 32];
    let path = nav.path([2., 0., 8.], [14., 0., 8.], &mut scratch).unwrap();
    println!("Route around voxel wall {path:?}");
    assert!(path.iter().any(|p| p[2] < 4. || p[2] > 12.));
}
