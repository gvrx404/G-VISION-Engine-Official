//! Compute-only frustum benchmark. This does not render the instances.
use glam::{Mat4, Vec3};
use gv_render_wgpu::{gpu_culling::GpuFrustumCuller, GpuContext};
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let count: u32 = std::env::args().nth(1).map_or(Ok(100_000), |v| v.parse())?;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let culler = GpuFrustumCuller::new(&gpu.device, count)?;
    let bounds: Vec<_> = (0..count)
        .map(|i| {
            let center = Vec3::new((i % 1000) as f32 * 0.0018 - 0.9, ((i / 1000) % 1000) as f32 * 0.0018 - 0.9, 0.5);
            (center - Vec3::splat(0.0001), center + Vec3::splat(0.0001))
        })
        .collect();
    culler.upload_bounds(&gpu.queue, &bounds)?;
    let mut samples = Vec::new();
    for step in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, count, 36)?;
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if step >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    println!("{{\"workload\":\"gpu-frustum-grid-v1\",\"bounds\":{count},\"submit_wait_ms\":[{}]}}", samples.join(","));
    Ok(())
}
