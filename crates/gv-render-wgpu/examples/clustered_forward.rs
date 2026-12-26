//! Measure clustered mesh lighting with a moving camera.
use glam::{Mat4, Vec3};
use gv_render::{light_clusters::ClusterConfig, Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{ForwardRenderer, GpuContext, MeshVertex, PointLight};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let device = gpu.device.clone();
    eprintln!("Adapter: {}", gpu.adapter_name());
    let output = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 256, 256)?;
    let config = ClusterConfig {
        width: 256,
        height: 256,
        tile_size: 16,
        depth_slices: 16,
        near: 0.1,
        far: 100.,
        max_links: 1_000_000,
    };
    let lights = (0..1024)
        .map(|i| PointLight {
            position: Vec3::new(
                (i % 32) as f32 / 8. - 2.,
                ((i / 32) % 32) as f32 / 8. - 2.,
                -1. - (i % 5) as f32 * 0.2,
            ),
            radius: 1.5,
            radiance: Vec3::splat(0.02),
        })
        .collect();
    renderer.set_clustered_lights(Some(config), lights)?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            let px = x as f32 / 8. - 1.;
            let py = y as f32 / 8. - 1.;
            let start = vertices.len() as u32;
            for position in [[px, py, 0.5], [px + 0.11, py, 0.5], [px, py + 0.11, 0.5]] {
                vertices.push(MeshVertex {
                    position,
                    normal: [0., 0., -1.],
                    material: [1., 1., 1., 0.],
                    alpha: [1., 0.],
                    pbr: [0., 1.],
                    ..bytemuck::Zeroable::zeroed()
                });
            }
            indices.extend([start, start + 1, start + 2]);
        }
    }
    renderer.upload_mesh(&vertices, &indices)?;
    let mut samples = Vec::new();
    for frame_index in 0..15 {
        let start = Instant::now();
        let translation = Vec3::new(frame_index as f32 * 0.001, 0., -1.);
        {
            let mut frame = renderer.frame(&view);
            frame.begin_frame(Camera {
                view: Mat4::from_translation(translation),
                projection: Mat4::from_translation(-translation),
                position: -translation,
            })?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
        }
        device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame_index >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    let (clustered_light_gpu_bytes, clustered_light_cpu_bytes) = renderer.clustered_light_memory_bytes();
    println!(
        "{{\"workload\":\"clustered-forward-1024-lights-v1\",\"clustered_light_gpu_bytes\":{clustered_light_gpu_bytes},\"clustered_light_cpu_bytes\":{clustered_light_cpu_bytes},\"wall_ms\":[{}]}}",
        samples.join(",")
    );
    Ok(())
}
