//! Measure stable directional-shadow projection construction.
use glam::{Mat4, Vec3};
use gv_render::shadow_cascades::{build_cascades, CascadeConfig};
use std::time::Instant;

fn main() {
    let config =
        CascadeConfig { near: 0.1, far: 150., count: 4, resolution: 2048, split_lambda: 0.7, caster_padding: 30. };
    let projection = Mat4::perspective_rh(1.1, 16. / 9., config.near, config.far);
    let start = Instant::now();
    for i in 0..10_000 {
        let view = Mat4::look_at_rh(Vec3::new(i as f32 * 0.001, 4., 7.), Vec3::ZERO, Vec3::Y);
        std::hint::black_box(build_cascades(config, view, projection, Vec3::new(-0.5, 0.8, 0.4)).unwrap());
    }
    println!(
        "{{\"workload\":\"four-shadow-cascades-v1\",\"iterations\":10000,\"wall_ms\":{:.6}}}",
        start.elapsed().as_secs_f64() * 1000.
    );
}
