//! Capture a fixed directional-shadow camera path as tightly packed RGBA8.
use glam::{Mat4, Vec3};
use gv_render::{shadow_cascades::CascadeConfig, Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{BoxInstance, ForwardRenderer, GpuContext};
use std::{path::PathBuf, time::Duration};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(std::env::args_os().nth(1).ok_or("provide an output directory")?);
    std::fs::create_dir_all(&directory)?;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("cascade visual output"),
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
    renderer.set_cascaded_shadows(
        Some(CascadeConfig { near: 0.1, far: 60., count: 4, resolution: 512, split_lambda: 0.7, caster_padding: 20. }),
        0.15,
    )?;
    let mut boxes = vec![BoxInstance {
        center: [0., -0.2, 0.],
        half_size: [20., 0.2, 20.],
        material: [0.45, 0.48, 0.42, 0.],
        rotation: [0., 0., 0., 1.],
    }];
    for z in 0..5 {
        for x in 0..5 {
            let height = 0.5 + ((x * 3 + z * 7) % 6) as f32 * 0.25;
            boxes.push(BoxInstance {
                center: [x as f32 * 2. - 4., height, z as f32 * 2. - 4.],
                half_size: [0.55, height, 0.55],
                material: [0.35 + x as f32 * 0.08, 0.5, 0.7, 0.],
                rotation: [0., 0., 0., 1.],
            });
        }
    }
    renderer.upload(&boxes)?;
    let read = renderer.gpu.device.create_buffer(&BufferDescriptor {
        label: Some("cascade visual readback"),
        size: 256 * 256 * 4,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let path = [Vec3::new(8., 6., 12.); 8].into_iter().chain([Vec3::new(0., 3., 10.), Vec3::new(-8., 5., 12.)]);
    for (index, eye) in path.enumerate() {
        {
            let mut frame = renderer.frame(&view);
            frame.begin_frame(Camera {
                view: Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y),
                projection: Mat4::perspective_rh(1., 1., 0.1, 60.),
                position: eye,
            })?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
        }
        let gpu = &renderer.gpu;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1024), rows_per_image: None },
            },
            Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        rx.recv_timeout(Duration::from_secs(30))??;
        let bytes = read.slice(..).get_mapped_range()?;
        std::fs::write(directory.join(format!("frame-{index:02}.rgba")), &bytes[..])?;
        drop(bytes);
        read.unmap();
    }
    Ok(())
}
