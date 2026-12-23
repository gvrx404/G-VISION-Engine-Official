//! Render a streamed, editable terrain world to a PNG using the forward renderer.
use glam::{DVec3, Mat4, UVec2, Vec3};
use gv_assets::stream_pack;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    terrain_mesh::{TerrainBuildOptions, TerrainMaterial, TerrainMeshCache},
    ForwardRenderer, GpuContext,
};
use gv_terrain::{
    quadtree::{self, LodConfig},
    region_codec, IVec2Compat, RegionId, TerrainRegion,
};
use gv_world::{region_entry, WorldStream};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::*;

mod world_support;
use world_support::{noise, terrain_height};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("streamed-terrain.png"));
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let pack = std::env::temp_dir().join(format!("gv-demo-{stamp}.gvs"));
    let result = run(&pack, &output);
    let _ = std::fs::remove_file(pack);
    result
}

fn run(pack: &std::path::Path, output: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut entries = BTreeMap::new();
    for z in -5..=5 {
        for x in -5..=5 {
            let id = RegionId(IVec2Compat { x, y: z });
            let mut region = TerrainRegion::new(id, UVec2::splat(65));
            for (i, h) in region.heights.iter_mut().enumerate() {
                let wx = f64::from(x) * 64. + (i % 65) as f64;
                let wz = f64::from(z) * 64. + (i / 65) as f64;
                *h = terrain_height(wx, wz) as f32;
            }
            entries.insert(region_entry(id), region_codec::encode(&region).ok_or("encode region")?);
        }
    }
    std::fs::write(pack, stream_pack::encode(&entries)?)?;
    drop(entries);
    let mut world = WorldStream::new(pack.to_owned(), 65, 3, 3, 2, 49).ok_or("world stream")?;
    let eye = DVec3::new(32., 16., 72.);
    let deadline = Instant::now() + Duration::from_secs(15);
    while world.resident_count() < 49 {
        if Instant::now() > deadline {
            return Err("world loading timed out".into());
        }
        world.update(eye, 49, 49).ok_or("invalid camera")?;
        std::thread::sleep(Duration::from_millis(1));
    }
    let config = LodConfig {
        origin_xz: [-64., -64.],
        size: 256.,
        min_height: -14.,
        max_height: 14.,
        max_level: 4,
        error_ratio: 0.01,
        viewport_height: 540,
        vertical_fov: 0.9,
        pixel_error: 5.,
        max_leaves: 256,
    };
    let tiles = quadtree::select(config, eye).ok_or("LOD selection")?;
    let options = TerrainBuildOptions {
        config,
        resolution: 17,
        skirt_depth: 3.,
        origin: DVec3::ZERO,
        normal_step: 1.,
        uv_meters: 8.,
    };
    let mut cache = TerrainMeshCache::new(options, 256).ok_or("mesh cache")?;
    let (batch, stats) = cache
        .update(
            &tiles,
            |x, z| world.height(x, z).unwrap_or(f64::NAN),
            |p, n| {
                let rock = ((1. - n.y) * 5. + (p.y - 4.) * 0.08).clamp(0., 1.) as f32;
                let variation = noise(p.x * 0.065 + 13., p.z * 0.065) as f32;
                let grass = Vec3::new(0.055, 0.12, 0.025).lerp(Vec3::new(0.24, 0.37, 0.085), variation);
                let color = grass.lerp(Vec3::new(0.32, 0.29, 0.25), rock);
                TerrainMaterial { color: color.to_array(), metallic: 0., roughness: 0.9 }
            },
        )
        .ok_or("terrain mesh")?;
    let gpu = GpuContext::headless()?;
    eprintln!(
        "Adapter {} | regions {} | tiles {} | generated {}",
        gpu.adapter_name(),
        world.resident_count(),
        tiles.len(),
        stats.generated
    );
    let size = Extent3d { width: 960, height: 540, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("streamed terrain"),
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
    renderer.set_sun_light(Vec3::new(-0.4, 0.8, 0.3).normalize(), Vec3::splat(2.))?;
    renderer.set_distance_fog_density(0.000003)?;
    renderer.set_shadow_bias(0.003)?;
    renderer.set_shadow_filter_radius(2)?;
    let mut texels = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128u32 {
        for x in 0..128u32 {
            let mut h = x.wrapping_mul(374761393).wrapping_add(y.wrapping_mul(668265263));
            h = (h ^ (h >> 13)).wrapping_mul(1274126177);
            let v = 165 + ((h ^ (h >> 16)) % 91) as u8;
            texels.extend([v, v, v, 255]);
        }
    }
    let texture = renderer.create_mesh_texture(
        [128, 128],
        &texels,
        &SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        },
    )?;
    batch.upload_with_texture(&mut renderer, Some(&texture))?;
    {
        let eye = eye.as_vec3();
        let mut frame = renderer.frame(&view);
        frame.begin_frame(Camera {
            view: Mat4::look_at_rh(eye, Vec3::new(32., 2., 10.), Vec3::Y),
            projection: Mat4::perspective_rh(0.9, 960. / 540., 0.1, 500.),
            position: eye,
        })?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
    }
    let gpu = &renderer.gpu;
    let row = size.width * 4;
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: u64::from(row) * u64::from(size.height),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &read,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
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
    let file = std::io::BufWriter::new(std::fs::File::create(output)?);
    let mut png = png::Encoder::new(file, size.width, size.height);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.write_header()?.write_image_data(&bytes)?;
    drop(bytes);
    read.unmap();
    println!("Saved {}", output.display());
    Ok(())
}
