//! Render a fixed grid through GPU-c culled meshlet draws.
use glam::{Mat4, Vec3};
use gv_render::meshlets::build_meshlets;
use gv_render_wgpu::{meshlet_draw::MeshletDraw, GpuContext};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let positions: Vec<_> = (0..129 * 129)
        .map(|i| Vec3::new((i % 129) as f32 / 128. * 1.8 - 0.9, (i / 129) as f32 / 128. * 1.8 - 0.9, 0.5))
        .collect();
    let mut indices = Vec::new();
    for y in 0..128 {
        for x in 0..128 {
            let a = y * 129 + x;
            indices.extend([a, a + 129, a + 130, a, a + 130, a + 1]);
        }
    }
    let clusters = build_meshlets(&positions, &indices, 64, 126).map_err(|_| "invalid mesh")?;
    let mesh = MeshletDraw::new(&gpu, &positions, &clusters, TextureFormat::Rgba8Unorm).ok_or("unsupported mesh")?;
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d { width: 512, height: 512, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut samples = Vec::new();
    for frame in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        mesh.prepare(&gpu.queue, &mut encoder, Mat4::IDENTITY);
        {
            let attachments = [Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
            })];
            let mut pass = encoder
                .begin_render_pass(&RenderPassDescriptor { color_attachments: &attachments, ..Default::default() });
            mesh.draw(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: &image,
            mip_level: 0,
            origin: Origin3d { x: 256, y: 256, z: 0 },
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &read,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let pixel = read.slice(..).get_mapped_range()?;
    assert!(pixel[0] > 50 && pixel[1] > 100, "meshlet output missing");
    drop(pixel);
    read.unmap();
    println!(
        "{{\"workload\":\"meshlet-render-grid-128-v1\",\"clusters\":{},\"triangles\":{},\"submit_wait_ms\":[{}]}}",
        clusters.len(),
        indices.len() / 3,
        samples.join(",")
    );
    Ok(())
}
