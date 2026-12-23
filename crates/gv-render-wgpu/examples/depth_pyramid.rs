//! Depth pyramid submit-and-wait benchmark at 1920 by 1080.
use gv_render_wgpu::{depth_pyramid::DepthPyramid, GpuContext};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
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
    let pyramid = DepthPyramid::new(&gpu.device, &view, 1920, 1080).ok_or("unsupported dimensions")?;
    let mut samples = Vec::new();
    for frame in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(0.5), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        pyramid.encode(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    println!(
        "{{\"workload\":\"depth-pyramid-1080-v1\",\"levels\":{},\"submit_wait_ms\":[{}]}}",
        pyramid.level_count(),
        samples.join(",")
    );
    Ok(())
}
