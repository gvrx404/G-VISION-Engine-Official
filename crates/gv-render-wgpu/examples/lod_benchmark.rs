//! GPU LOD classification and frustum submit-and-wait benchmark.
use glam::{Mat4, Vec3};
use gv_render_wgpu::{gpu_culling::GpuFrustumCuller, gpu_lod::GpuLodSelector, GpuContext};
use std::time::{Duration, Instant};
use wgpu::PollType;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const COUNT: u32 = 100_000;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let culler = GpuFrustumCuller::new(&gpu.device, COUNT)?;
    let bounds: Vec<_> = (0..COUNT)
        .map(|i| {
            let center = Vec3::new((i % 500) as f32 / 500. * 1.8 - 0.9, (i / 500) as f32 / 200. * 1.8 - 0.9, 0.5);
            (center - Vec3::splat(0.001), center + Vec3::splat(0.001))
        })
        .collect();
    culler.upload_bounds(&gpu.queue, &bounds)?;
    let lod = GpuLodSelector::new(&gpu.device, &culler);
    let mut samples = Vec::new();
    for frame in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, COUNT, 36)?;
        assert!(lod.encode(&gpu.queue, &mut encoder, Vec3::new(0., 0., 0.5), 0.4, 0.6, [36, 6]));
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    println!("{{\"workload\":\"lod-100k-v1\",\"submit_wait_ms\":[{}]}}", samples.join(","));
    Ok(())
}
