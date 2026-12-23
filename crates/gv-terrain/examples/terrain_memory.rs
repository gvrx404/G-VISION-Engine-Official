//! Compare resident terrain capacity and generated collision payload sizes.
use glam::UVec2;
use gv_terrain::{collision, memory, region_codec, IVec2Compat, RegionId, TerrainRegion};

fn main() {
    for side in [65, 129, 257, 513] {
        let region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(side));
        let memory = memory::region_memory(&region).unwrap();
        let mesh = collision::build(&region).unwrap();
        let collision_bytes = mesh.vertices.capacity() * std::mem::size_of::<[f32; 3]>()
            + mesh.indices.capacity() * std::mem::size_of::<u32>();
        let packed = region_codec::encode_compact(&region).unwrap();
        println!(
            "side={side} resident_heap={} heights={} controls={} holes={} collision_heap={collision_bytes} packed_bytes={}",
            memory.total().unwrap(), memory.heights, memory.controls, memory.holes, packed.len()
        );
    }
}
