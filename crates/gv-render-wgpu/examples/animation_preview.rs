//! Render a procedural, GPU-skinned character to a PNG.
mod animation_support;
use glam::{Mat4, Vec3};
use gv_animation::Playback;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{skinning::GpuSkinning, ForwardRenderer, GpuContext};
use std::{path::PathBuf, time::Duration};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output =
        std::env::args_os().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("target/animation-preview.png"));
    let rig = animation_support::build()?;
    let gpu = GpuContext::headless()?;
    let size = Extent3d { width: 512, height: 512, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("animation preview"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 512, 512)?;
    renderer.upload_mesh(&rig.vertices, &rig.indices)?;
    let initial = rig.binding.palette(&rig.skeleton, &rig.skeleton.rest_pose())?;
    let skin = GpuSkinning::new(&renderer.gpu, &rig.skin_vertices, &initial)?;
    let eye = Vec3::new(4., 3.2, 6.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 1.3, 0.), Vec3::Y),
        projection: Mat4::perspective_rh(0.72, 1., 0.1, 50.),
        position: eye,
    };
    for frame_index in 0..45 {
        let pose = rig.clip.sample(&rig.skeleton, frame_index as f32 / 60., Playback::Loop)?;
        skin.update_palette(&renderer.gpu.queue, &rig.binding.palette(&rig.skeleton, &pose)?)?;
        renderer.update_skinned_mesh(&skin, (Vec3::new(-4., -1., -4.), Vec3::new(4., 4., 4.)))?;
        let mut frame = renderer.frame(&view);
        frame.begin_frame(camera)?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
    }
    let gpu = &renderer.gpu;
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: Some("preview readback"),
        size: 512 * 512 * 4,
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
    let timeout = Duration::from_secs(20);
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(timeout) })?;
    rx.recv_timeout(timeout)??;
    let pixels = read.slice(..).get_mapped_range()?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut encoder = png::Encoder::new(std::fs::File::create(&output)?, 512, 512);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&pixels)?;
    println!("Wrote {}", output.display());
    Ok(())
}
