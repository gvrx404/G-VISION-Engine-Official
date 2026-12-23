//! CPU geometry generation benchmark for streamed terrain regions.
use glam::DVec3;
use gv_render_wgpu::partition_scene::build_partition_terrain_mesh;
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::{hint::black_box, time::Instant};

fn main() {
    let count = std::env::args().nth(1).map(|s| s.parse::<usize>().expect("region count")).unwrap_or(64);
    assert!((1..=256).contains(&count), "region count must be 1..=256");
    let mut regions = Vec::with_capacity(count);
    for i in 0..count {
        let id = RegionId(IVec2Compat { x: (i % 16) as i32, y: (i / 16) as i32 });
        let mut region = TerrainRegion::new(id, glam::UVec2::splat(65));
        for (j, height) in region.heights.iter_mut().enumerate() {
            *height = (((j % 65 * 13 + j / 65 * 7 + i * 3) % 101) as f32 - 50.) * 0.1;
        }
        regions.push(region);
    }
    for stride in [1, 2, 4, 8] {
        let mut samples = Vec::new();
        let mut geometry = (0usize, 0usize);
        for iteration in 0..7 {
            let start = Instant::now();
            let mut vertices = 0;
            let mut indices = 0;
            for region in &regions {
                let (v, i) = build_partition_terrain_mesh(black_box(region), DVec3::ZERO, stride, 2.).unwrap();
                vertices += v.len();
                indices += i.len();
                black_box((v, i));
            }
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            geometry = (vertices, indices);
            if iteration >= 2 {
                samples.push(elapsed);
            }
        }
        samples.sort_by(f64::total_cmp);
        println!("{{\"regions\":{count},\"stride\":{stride},\"vertices\":{},\"triangles\":{},\"median_ms\":{:.4},\"max_ms\":{:.4}}}",
            geometry.0, geometry.1 / 3, samples[2], samples[4]);
    }
}
