//! Fixed-camera lighting and temporal quality capture.
use glam::{Mat4, Vec3};
use gv_render::{
    environment::{EnvironmentBake, EnvironmentConfig},
    shadow_cascades::CascadeConfig,
    Camera, RenderBackend, RenderGraph,
};
use gv_render_wgpu::{
    AmbientOcclusionConfig, ForwardRenderer, GpuContext, MeshVertex, PointLight, ReflectionConfig, SpotLight,
    TemporalConfig,
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
use wgpu::*;

fn vertex(position: Vec3, normal: Vec3, color: [f32; 3], metallic: f32, roughness: f32) -> MeshVertex {
    MeshVertex {
        position: position.to_array(),
        normal: normal.to_array(),
        material: [color[0], color[1], color[2], 0.],
        uv: [0.; 2],
        alpha: [1., 0.],
        double_sided: 1,
        emissive: [0.; 3],
        pbr: [metallic, roughness],
        uv_mr: [0.; 2],
        uv_emissive: [0.; 2],
        uv_normal: [0.; 2],
        uv_occlusion: [0.; 2],
        map_factors: [0.; 2],
    }
}

fn scene() -> (Vec<MeshVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for z in 0..24 {
        for x in 0..24 {
            let x0 = x as f32 * 0.5 - 6.;
            let z0 = z as f32 * 0.5 - 6.;
            let color = if (x + z) % 2 == 0 { [0.38, 0.42, 0.46] } else { [0.12, 0.16, 0.20] };
            let i = vertices.len() as u32;
            for p in [
                Vec3::new(x0, -1., z0),
                Vec3::new(x0 + 0.5, -1., z0),
                Vec3::new(x0 + 0.5, -1., z0 + 0.5),
                Vec3::new(x0, -1., z0 + 0.5),
            ] {
                vertices.push(vertex(p, Vec3::Y, color, 0.25, 0.18));
            }
            indices.extend_from_slice(&[i, i + 2, i + 1, i, i + 3, i + 2]);
        }
    }
    let rings = 20u32;
    let segments = 40u32;
    for (sphere, roughness) in [0.08, 0.35, 0.75].into_iter().enumerate() {
        let base = vertices.len() as u32;
        let center = Vec3::new((sphere as f32 - 1.) * 2., 0., 0.);
        for y in 0..=rings {
            let theta = std::f32::consts::PI * y as f32 / rings as f32;
            for x in 0..=segments {
                let phi = std::f32::consts::TAU * x as f32 / segments as f32;
                let n = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
                vertices.push(vertex(center + n * 0.9, n, [0.85, 0.48, 0.20], 1., roughness));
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
    (vertices, indices)
}

fn capture(
    renderer: &ForwardRenderer,
    image: &Texture,
    read: &Buffer,
    path: PathBuf,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu = &renderer.gpu;
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let size = Extent3d { width: 256, height: 256, depth_or_array_layers: 1 };
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: read,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1024), rows_per_image: None },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = read.slice(..).get_mapped_range()?;
    std::fs::write(&path, &bytes[..])?;
    if path.file_name().is_some_and(|name| name == "frame-87.rgba") {
        let file = std::io::BufWriter::new(std::fs::File::create(path.with_extension("png"))?);
        let mut png = png::Encoder::new(file, 256, 256);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        png.write_header()?.write_image_data(&bytes)?;
    }
    drop(bytes);
    read.unmap();
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(std::env::args_os().nth(1).ok_or("provide output directory")?);
    std::fs::create_dir_all(&directory)?;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("lighting quality output"),
        size: Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 256, 256)?;
    let bake = EnvironmentBake::from_fn(EnvironmentConfig::default(), |d| {
        let sun = d.dot(Vec3::new(-0.4, 0.8, 0.4).normalize()).max(0.).powf(128.);
        Vec3::new(0.12, 0.16, 0.22) + Vec3::new(0.3, 0.5, 0.9) * (d.y * 0.5 + 0.5) + Vec3::splat(8.) * sun
    })
    .map_err(|_| "environment bake failed")?;
    renderer.set_environment(Some(&bake), 1.)?;
    if std::env::var_os("GV_QUALITY_PHOTOMETRIC").is_some() {
        renderer.set_sun_light_lux(Vec3::new(-0.4, 0.8, 0.4), Vec3::ONE, 100_000.)?;
        renderer.set_camera_ev100(15.)?;
        renderer.set_environment(Some(&bake), 80.)?;
        renderer.set_point_light(Some(PointLight::from_lumens(Vec3::new(-3., 2., 2.), Vec3::ONE, 1200., 8.)?))?;
        renderer.set_spot_light(Some(SpotLight::from_lumens(
            Vec3::new(3., 3., 2.),
            Vec3::new(-0.5, -1., -0.5),
            Vec3::ONE,
            2000.,
            10.,
            0.3,
            0.6,
        )?))?;
    }
    if std::env::var_os("GV_QUALITY_NO_SHADOWS").is_none() {
        renderer.set_cascaded_shadows(
            Some(CascadeConfig {
                near: 0.1,
                far: 40.,
                count: 3,
                resolution: 256,
                split_lambda: 0.7,
                caster_padding: 10.,
            }),
            0.15,
        )?;
    }
    renderer.set_ambient_occlusion(Some(AmbientOcclusionConfig::default()))?;
    if std::env::var_os("GV_QUALITY_NO_SSR").is_none() {
        renderer.set_screen_reflections(Some(ReflectionConfig::default()))?;
    }
    if std::env::var_os("GV_QUALITY_NO_TAA").is_none() {
        renderer.set_temporal_aa(Some(TemporalConfig::default()))?;
    }
    let (vertices, indices) = scene();
    renderer.upload_mesh(&vertices, &indices)?;
    let read = renderer.gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 256 * 256 * 4,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut times = Vec::new();
    for index in 0..=96 {
        let eye = if index == 96 { Vec3::new(4., 2.5, 6.) } else { Vec3::new(3., 2.5, 6.) };
        let camera = Camera {
            view: Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y),
            projection: Mat4::perspective_rh(0.9, 1., 0.1, 40.),
            position: eye,
        };
        let start = Instant::now();
        {
            let mut frame = renderer.frame(&view);
            frame.begin_frame(camera)?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
        }
        renderer.gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if (80..96).contains(&index) {
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        if (87..=96).contains(&index) {
            capture(&renderer, &image, &read, directory.join(format!("frame-{index:02}.rgba")))?;
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{{\"workload\":\"lighting-quality-v1\",\"samples\":{},\"wall_p50_ms\":{:.4},\"wall_p95_ms\":{:.4}}}",
        times.len(),
        times[7],
        times[15]
    );
    Ok(())
}
