//! Offscreen forward terrain wall-time benchmark with GPU synchronization.
use glam::{DVec3, Mat4, UVec2, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{partition_scene::build_partition_terrain_mesh, ForwardRenderer, GpuContext};
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let size = Extent3d { width: 512, height: 512, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("terrain benchmark"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 512, 512)?;
    renderer.set_sun_light(Vec3::new(-0.4, 0.8, 0.3).normalize(), Vec3::splat(2.))?;
    let mut regions = Vec::new();
    for z in 0..2 {
        for x in 0..2 {
            let mut region = TerrainRegion::new(RegionId(IVec2Compat { x, y: z }), UVec2::splat(65));
            for (i, height) in region.heights.iter_mut().enumerate() {
                let wx = x * 64 + (i % 65) as i32;
                let wz = z * 64 + (i / 65) as i32;
                *height = (wx as f32 * 0.08).sin() * 2. + (wz as f32 * 0.07).cos() * 2.;
            }
            regions.push(region);
        }
    }
    for stride in [1, 2, 4, 8] {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for region in &regions {
            let (v, i) = build_partition_terrain_mesh(region, DVec3::ZERO, stride, 2.)?;
            let offset = vertices.len() as u32;
            vertices.extend(v);
            indices.extend(i.into_iter().map(|n| n + offset));
        }
        renderer.upload_mesh(&vertices, &indices)?;
        let eye = Vec3::new(64., 55., 155.);
        let camera = Camera {
            view: Mat4::look_at_rh(eye, Vec3::new(64., 0., 64.), Vec3::Y),
            projection: Mat4::perspective_rh(0.9, 1., 0.1, 500.),
            position: eye,
        };
        let mut samples = Vec::new();
        for frame_index in 0..15 {
            let start = Instant::now();
            let mut frame = renderer.frame(&view);
            frame.begin_frame(camera)?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
            renderer
                .gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
            if frame_index >= 3 {
                samples.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{{\"stride\":{stride},\"regions\":4,\"triangles\":{},\"wall_p50_ms\":{:.3},\"wall_p95_ms\":{:.3}}}",
            indices.len() / 3,
            (samples[5] + samples[6]) * 0.5,
            samples[11]
        );
    }
    Ok(())
}
