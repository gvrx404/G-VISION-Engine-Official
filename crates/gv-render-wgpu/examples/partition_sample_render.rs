//! Render an existing partition terrain sample to a PNG.
use glam::{DVec3, Mat4, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{partition_scene::build_partition_terrain_mesh, ForwardRenderer, GpuContext};
use gv_world::{
    partition::{Cell, WorldPartition},
    partition_stream::PartitionStream,
    partition_terrain::PartitionTerrain,
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let manifest = PathBuf::from(args.next().ok_or("usage: partition_sample_render MANIFEST PACK NEW_PNG")?);
    let pack = PathBuf::from(args.next().ok_or("missing pack")?);
    let output = PathBuf::from(args.next().ok_or("missing output")?);
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let partition = WorldPartition::decode(&std::fs::read(manifest)?).ok_or("invalid manifest")?;
    let roots = partition.camera_roots(glam::DVec2::new(8., 8.), 2, 2, &[]).ok_or("invalid roots")?;
    if roots.is_empty() || !roots.contains(&Cell { x: 0, z: 0 }) {
        return Err("expected sample centered at origin".into());
    }
    let mut stream =
        PartitionStream::new(partition, pack, 2, 64, 64 * 1024 * 1024, 8 * 1024 * 1024).ok_or("invalid stream")?;
    let mut terrain = PartitionTerrain::new(17).ok_or("invalid terrain size")?;
    let start = Instant::now();
    while terrain.regions().count() < roots.len() {
        if start.elapsed() > Duration::from_secs(15) {
            return Err("terrain stream timed out".into());
        }
        let changes = stream.update(&roots, 64, 64).ok_or("stream failed")?;
        if !changes.missing.is_empty() || !changes.failed.is_empty() {
            return Err("asset read failed".into());
        }
        if !terrain.sync(&stream, 64).rejected.is_empty() {
            return Err("terrain rejected".into());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for region in terrain.regions() {
        let (mut v, i) = build_partition_terrain_mesh(region, DVec3::ZERO, 1, 1.)?;
        for vertex in &mut v {
            let [x, y, z] = vertex.position;
            let height = ((y + 7.) / 14.).clamp(0., 1.);
            let variation = 0.9 + 0.1 * (x * 1.7).sin() * (z * 1.3).cos();
            vertex.material = [
                (0.07 + 0.20 * height) * variation,
                (0.19 + 0.20 * height) * variation,
                (0.06 + 0.10 * height) * variation,
                0.,
            ];
        }
        let offset = u32::try_from(vertices.len())?;
        vertices.extend(v);
        indices.extend(i.into_iter().map(|index| index + offset));
    }
    let gpu = GpuContext::headless()?;
    let size = Extent3d { width: 512, height: 512, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("partition sample"),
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
    renderer.set_sun_light(Vec3::new(-0.4, 0.8, 0.3).normalize(), Vec3::splat(2.))?;
    renderer.set_distance_fog_density(0.000003)?;
    renderer.set_shadow_bias(0.003)?;
    renderer.upload_mesh(&vertices, &indices)?;
    let eye = Vec3::new(32., 30., 42.);
    {
        let mut frame = renderer.frame(&view);
        frame.begin_frame(Camera {
            view: Mat4::look_at_rh(eye, Vec3::new(0., 0., 0.), Vec3::Y),
            projection: Mat4::perspective_rh(0.9, 1., 0.1, 500.),
            position: eye,
        })?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
    }
    let gpu = &renderer.gpu;
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 512 * 512 * 4,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &read,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512 * 4), rows_per_image: None },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = read.slice(..).get_mapped_range()?;
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&output)?;
    let mut png = png::Encoder::new(std::io::BufWriter::new(file), 512, 512);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.write_header()?.write_image_data(&bytes)?;
    drop(bytes);
    read.unmap();
    println!("Rendered {} terrain regions to {}", terrain.regions().count(), output.display());
    Ok(())
}
