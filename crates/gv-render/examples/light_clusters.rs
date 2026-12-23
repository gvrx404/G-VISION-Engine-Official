//! Measure conservative CPU light assignment for a fixed camera and light distribution.
use glam::{Mat4, Vec3};
use gv_render::light_clusters::{ClusterConfig, ClusterLight, LightClusters};
use std::time::Instant;

fn main() {
    let config = ClusterConfig {
        width: 1920,
        height: 1080,
        tile_size: 16,
        depth_slices: 24,
        near: 0.1,
        far: 200.,
        max_links: 8_000_000,
    };
    let projection = Mat4::perspective_rh(1.2, 16. / 9., config.near, config.far);
    let lights: Vec<_> = (0..1024)
        .map(|i| ClusterLight {
            position: Vec3::new((i % 32) as f32 - 16., ((i / 32) % 8) as f32 - 4., -5. - (i / 256) as f32 * 15.),
            radius: 2.5,
        })
        .collect();
    let mut samples = Vec::new();
    let mut links = 0;
    for frame in 0..13 {
        let start = Instant::now();
        let grid = LightClusters::build(config, Mat4::IDENTITY, projection, &lights).expect("cluster assignment");
        links = grid.light_indices.len();
        std::hint::black_box(&grid);
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    println!("{{\"workload\":\"cpu-light-clusters-1024-v1\",\"links\":{links},\"wall_ms\":[{}]}}", samples.join(","));
}
