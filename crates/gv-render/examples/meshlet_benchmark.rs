//! Build bounded meshlets for a fixed grid.
use glam::Vec3;
use gv_render::meshlets::build_meshlets;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let positions: Vec<_> = (0..129 * 129).map(|i| Vec3::new((i % 129) as f32, 0., (i / 129) as f32)).collect();
    let mut indices = Vec::new();
    for y in 0..128 {
        for x in 0..128 {
            let a = y * 129 + x;
            indices.extend([a, a + 129, a + 130, a, a + 130, a + 1]);
        }
    }
    black_box(build_meshlets(&positions, &indices, 64, 126).unwrap());
    let mut samples = Vec::new();
    let mut count = 0;
    for _ in 0..10 {
        let start = Instant::now();
        let meshlets = build_meshlets(black_box(&positions), black_box(&indices), 64, 126).unwrap();
        count = meshlets.len();
        black_box(meshlets);
        samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
    }
    println!(
        "{{\"workload\":\"meshlet-grid-128-v1\",\"meshlets\":{count},\"triangles\":{},\"build_ms\":[{}]}}",
        indices.len() / 3,
        samples.join(",")
    );
}
