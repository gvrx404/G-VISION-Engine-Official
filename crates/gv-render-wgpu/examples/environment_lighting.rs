//! Render three procedural PBR spheres under a baked HDR environment.
use glam::{Mat4, Vec3};
use gv_render::{
    environment::{EnvironmentBake, EnvironmentConfig},
    Camera, RenderBackend, RenderGraph,
};
use gv_render_wgpu::{ForwardRenderer, GpuContext, MeshVertex};
use std::{
    io::BufWriter,
    time::{Duration, Instant},
};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let start = Instant::now();
    let bake = EnvironmentBake::from_fn(EnvironmentConfig::default(), |d| {
        let sky = (d.y * 0.5 + 0.5).max(0.);
        let sun = d.dot(Vec3::new(-0.4, 0.8, 0.4).normalize()).max(0.).powf(256.);
        Vec3::new(0.12, 0.16, 0.22) + Vec3::new(0.3, 0.5, 0.9) * sky + Vec3::splat(12.) * sun
    })
    .map_err(|_| "environment bake failed")?;
    let bake_ms = start.elapsed().as_secs_f64() * 1000.;
    let size = Extent3d { width: 512, height: 256, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("environment sample"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, size.width, size.height)?;
    renderer.set_sun_light(Vec3::Y, Vec3::ZERO)?;
    renderer.set_environment(Some(&bake), 1.)?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let rings = 24u32;
    let segments = 48u32;
    for (sphere, roughness) in [0.1, 0.45, 0.9].into_iter().enumerate() {
        let base = vertices.len() as u32;
        let center = Vec3::new((sphere as f32 - 1.) * 2.2, 0., 0.);
        for y in 0..=rings {
            let theta = std::f32::consts::PI * y as f32 / rings as f32;
            for x in 0..=segments {
                let phi = std::f32::consts::TAU * x as f32 / segments as f32;
                let n = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
                vertices.push(MeshVertex {
                    position: (center + n * 0.9).to_array(),
                    normal: n.to_array(),
                    material: [0.85, 0.55, 0.25, 0.],
                    uv: [x as f32 / segments as f32, y as f32 / rings as f32],
                    alpha: [1., 0.],
                    double_sided: 0,
                    emissive: [0.; 3],
                    pbr: [1., roughness],
                    uv_mr: [0.; 2],
                    uv_emissive: [0.; 2],
                    uv_normal: [0.; 2],
                    uv_occlusion: [0.; 2],
                    map_factors: [0., 0.],
                });
            }
        }
        for y in 0..rings {
            for x in 0..segments {
                let a = base + y * (segments + 1) + x;
                let b = a + segments + 1;
                indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }
    renderer.upload_mesh(&vertices, &indices)?;
    let eye = Vec3::new(0., 1.4, 7.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y),
        projection: Mat4::perspective_rh(0.65, 2., 0.1, 100.),
        position: eye,
    };
    let mut times = Vec::new();
    for i in 0..140 {
        let start = Instant::now();
        let mut frame = renderer.frame(&view);
        frame.begin_frame(camera)?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
        renderer.gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
        if i >= 20 {
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
    }
    times.sort_by(f64::total_cmp);
    println!("{{\"workload\":\"environment-spheres-v1\",\"bake_ms\":{bake_ms:.4},\"wall_p50_ms\":{:.4},\"wall_p95_ms\":{:.4},\"samples\":120}}",
        times[59], times[113]);
    if let Some(path) = std::env::args_os().nth(1) {
        let gpu = &renderer.gpu;
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 512 * 256 * 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2048), rows_per_image: None },
            },
            size,
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
        rx.recv_timeout(Duration::from_secs(20))??;
        let bytes = read.slice(..).get_mapped_range()?;
        let file = BufWriter::new(std::fs::File::create(path)?);
        let mut png = png::Encoder::new(file, 512, 256);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        png.write_header()?.write_image_data(&bytes)?;
    }
    Ok(())
}
