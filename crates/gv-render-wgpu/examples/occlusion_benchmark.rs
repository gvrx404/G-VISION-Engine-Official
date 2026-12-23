//! Conservative occlusion filter benchmark with synthetic depth.
use glam::{Mat4, Vec3};
use gv_render_wgpu::{
    depth_pyramid::DepthPyramid, gpu_culling::GpuFrustumCuller, occlusion::OcclusionFilter, GpuContext,
};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const COUNT: u32 = 100_000;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let depth = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d { width: 1920, height: 1080, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = depth.create_view(&Default::default());
    let pyramid = DepthPyramid::new(&gpu.device, &view, 1920, 1080).ok_or("unsupported depth size")?;
    let culler = GpuFrustumCuller::new(&gpu.device, COUNT)?;
    let bounds: Vec<_> = (0..COUNT)
        .map(|i| {
            let center = Vec3::new(
                (i % 500) as f32 / 500. * 1.8 - 0.9,
                (i / 500) as f32 / 200. * 1.8 - 0.9,
                if i % 2 == 0 { 0.1 } else { 0.8 },
            );
            (center - Vec3::splat(0.001), center + Vec3::splat(0.001))
        })
        .collect();
    culler.upload_bounds(&gpu.queue, &bounds)?;
    let filter = OcclusionFilter::new(&gpu.device, &culler, &pyramid, 4).ok_or("missing pyramid level")?;
    let mut samples = Vec::new();
    for frame in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(0.3), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, COUNT, 3)?;
        pyramid.encode(&mut encoder);
        filter.encode(&gpu.queue, &mut encoder, Mat4::IDENTITY, 3);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    println!("{{\"workload\":\"occlusion-100k-1080-v1\",\"submit_wait_ms\":[{}]}}", samples.join(","));
    Ok(())
}
