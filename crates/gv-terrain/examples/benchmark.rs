//! Deterministic CPU terrain workload. Output is consumed by tools/benchmarks/run.py.
use glam::UVec2;
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::hint::black_box;
use std::time::Instant;

fn workload() -> usize {
    let mut triangles = 0;
    for z in 0..8 {
        for x in 0..8 {
            let mut region = TerrainRegion::new(RegionId(IVec2Compat { x, y: z }), UVec2::splat(65));
            for (i, height) in region.heights.iter_mut().enumerate() {
                let local_x = i as i32 % 65;
                let local_z = i as i32 / 65;
                *height = ((x * 64 + local_x + (z * 64 + local_z) * 3).rem_euclid(101) - 50) as f32 * 0.1;
            }
            let (vertices, faces) = black_box(&region).geometry();
            triangles += faces.len();
            black_box((vertices, faces));
        }
    }
    triangles
}

fn main() {
    for _ in 0..2 {
        black_box(workload());
    }
    let mut samples = Vec::new();
    let mut triangles = 0;
    for _ in 0..10 {
        let start = Instant::now();
        triangles = black_box(workload());
        samples.push(start.elapsed().as_secs_f64() * 1000.);
    }
    let samples = samples.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
    println!("{{\"workload\":\"terrain-64-regions-65-v1\",\"triangles\":{triangles},\"terrain_ms\":[{samples}]}}");
}
