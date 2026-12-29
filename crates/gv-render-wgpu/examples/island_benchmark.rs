//! Headless native island-material preview with a real engine-rendered PNG.
#[path = "character_support/island.rs"]
mod island;
#[path = "character_support/water.rs"]
mod water;

use glam::{DVec3, I64Vec3};
use glam::{Mat4, Vec3};
use gv_assets::{material_texture::decode_material_texture, mesh::Wrap};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    instanced_mesh::{FoliageWind, InstanceVertex, InstancedMesh, MeshInstance},
    voxel_surface::{VoxelBatch, VoxelMaterial},
    ForwardRenderer, GpuContext, MeshDraw,
};
use gv_voxel::surface::{mesh_stitched_indexed, select_lod, stitch_plan, LodChunk};
use std::{io::BufWriter, path::Path, time::Duration};
use wgpu::*;

fn texture(path: &Path, srgb: bool) -> Result<gv_assets::mesh::MaterialTexture, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    decode_material_texture(&bytes, srgb, [Wrap::Repeat; 2])
        .map_err(|error| format!("{}: {error}", path.display()).into())
}

fn voxel_terrain(camera: DVec3) -> Result<VoxelBatch, Box<dyn std::error::Error>> {
    const CELLS: u32 = 16;
    let mut meshes = Vec::new();
    for z in [-128, 0] {
        for x in [-128, 0] {
            let root = LodChunk { origin: I64Vec3::new(x, -128, z), level: 3 };
            let chunks = select_lod(root, CELLS, camera, 0.025, 256).ok_or("voxel terrain LOD selection failed")?;
            let stitches = stitch_plan(&chunks, CELLS).ok_or("voxel terrain stitch plan failed")?;
            for (chunk, boundaries) in chunks.into_iter().zip(stitches) {
                let stride = 1_u32 << chunk.level;
                let mesh = mesh_stitched_indexed(chunk.origin, CELLS, stride, &boundaries, |x, y, z| {
                    (y as f32 - island::height(x as f32, z as f32)).max((x as f32).hypot(z as f32) - 42.0)
                })
                .ok_or("voxel terrain surface extraction failed")?;
                meshes.push((chunk, mesh));
            }
        }
    }
    VoxelBatch::build(
        &meshes,
        DVec3::ZERO,
        VoxelMaterial { color: [1.0; 3], metallic: 0.0, roughness: 0.85, uv_meters: 4.0 },
    )
    .ok_or_else(|| "voxel terrain batch conversion failed".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let asset_root =
        arguments.next().map_or_else(|| Path::new("assets/source/polyhaven").to_owned(), std::path::PathBuf::from);
    let output_path =
        arguments.next().map_or_else(|| Path::new("target/island-benchmark.png").to_owned(), std::path::PathBuf::from);
    if arguments.next().is_some() {
        return Err("usage: island_benchmark [polyhaven-root] [output.png]".into());
    }

    let material_root = asset_root.join("terrain/grass_ground");
    let base_color = texture(&material_root.join("grass_ground_diff_4k.png"), true)?;
    let normal = texture(&material_root.join("grass_ground_nor_gl_4k.png"), false)?;
    let metallic_roughness = texture(&material_root.join("grass_ground_arm_4k.png"), false)?;
    let ambient_occlusion = texture(&material_root.join("grass_ground_ao_4k.png"), false)?;
    let sky_path =
        asset_root.join("sky/kloofendal_48d_partly_cloudy_puresky/kloofendal_48d_partly_cloudy_puresky_4k.hdr");
    let sky = image::ImageReader::open(&sky_path)
        .map_err(|error| format!("{}: {error}", sky_path.display()))?
        .with_guessed_format()?
        .decode()
        .map_err(|error| format!("{}: {error}", sky_path.display()))?
        .into_rgba32f();
    let (sky_width, sky_height) = sky.dimensions();
    let sky_pixels: Vec<[f32; 4]> = sky
        .pixels()
        .map(|pixel| {
            [pixel.0[0].clamp(0.0, 65_504.0), pixel.0[1].clamp(0.0, 65_504.0), pixel.0[2].clamp(0.0, 65_504.0), 1.0]
        })
        .collect();
    let sapling_path = asset_root.join("trees/pine_sapling_small/pine_sapling_small_1k.gltf");
    let sapling = gv_assets::mesh_loader::load_mesh_file(&sapling_path)
        .map_err(|error| format!("{}: {error}", sapling_path.display()))?;
    eprintln!(
        "Pine sapling: {} vertices, {} triangles, {} material sections, bounds {:?}..{:?}",
        sapling.vertices.len(),
        sapling.indices.len() / 3,
        sapling.sections.len(),
        sapling.bounds_min,
        sapling.bounds_max
    );

    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let width = 1280;
    let height = 720;
    let output = gpu.device.create_texture(&TextureDescriptor {
        label: Some("G-VISION island benchmark color"),
        size: Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, width, height)?;
    renderer.set_sun_light(Vec3::new(0.45, 0.78, 0.42).normalize(), Vec3::new(1.2, 1.1, 0.95))?;
    renderer.set_exposure_ev(-0.5)?;
    renderer.set_sky_panorama([sky_width, sky_height], &sky_pixels)?;

    let base_color = renderer.create_mesh_texture(
        base_color.size,
        &base_color.rgba,
        &SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        },
    )?;
    let sampler = SamplerDescriptor {
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        min_filter: FilterMode::Linear,
        mag_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Linear,
        ..Default::default()
    };
    let normal = renderer.create_material_data_texture(normal.size, &normal.rgba, &sampler)?;
    let metallic_roughness =
        renderer.create_material_data_texture(metallic_roughness.size, &metallic_roughness.rgba, &sampler)?;
    let ambient_occlusion =
        renderer.create_material_data_texture(ambient_occlusion.size, &ambient_occlusion.rgba, &sampler)?;

    let island = island::Island::build();
    let camera_eye = Vec3::new(28.0, 5.0, 28.0);
    let voxel = voxel_terrain(DVec3::new(camera_eye.x as f64, camera_eye.y as f64, camera_eye.z as f64))?;
    let voxel_triangles = voxel.indices.len() / 3;
    let mut foliage_meshes = Vec::new();
    let mut instances = Vec::new();
    for row in 0..7 {
        for column in 0..7 {
            let x = -24.0 + column as f32 * 8.0 + ((row * 17 + column * 13) % 5) as f32 - 2.0;
            let z = -24.0 + row as f32 * 8.0 + ((row * 11 + column * 19) % 5) as f32 - 2.0;
            let surface = island::surface(f64::from(x), f64::from(z));
            if (x * x + z * z).sqrt() > 32.0 || surface.mask == 0.0 || surface.height < -2.6 || surface.normal_y < 0.78
            {
                continue;
            }
            let yaw = ((row * 31 + column * 47) % 360) as f32 * std::f32::consts::PI / 180.0;
            let scale = 2.2 + ((row * 7 + column * 5) % 7) as f32 * 0.12;
            if instances.len() >= 6 {
                continue;
            }
            instances.push(MeshInstance {
                position: [x, surface.height as f32, z],
                scale,
                rotation: glam::Quat::from_rotation_y(yaw).to_array(),
            });
        }
    }
    for section in &sapling.sections {
        let vertices: Vec<_> = sapling
            .vertices
            .iter()
            .map(|vertex| InstanceVertex {
                position: vertex.position.to_array(),
                normal: vertex.normal.to_array(),
                color: [vertex.color.x, vertex.color.y, vertex.color.z, vertex.alpha[0]],
                uv: vertex.uv.to_array(),
            })
            .collect();
        let indices = &sapling.indices[section.indices.start as usize..section.indices.end as usize];
        let mut mesh = InstancedMesh::new(
            &renderer.gpu,
            &vertices,
            indices,
            instances.len().max(1) as u32,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )?;
        if let Some(color) = &section.base_color {
            mesh.set_texture(
                &renderer.gpu,
                color.size[0],
                color.size[1],
                &color.rgba,
                if section.alpha_mode == gv_assets::mesh::AlphaMode::Mask { 0.48 } else { 0.0 },
            )?;
        }
        mesh.upload(&renderer.gpu.queue, &instances)?;
        mesh.set_wind(
            &renderer.gpu.queue,
            FoliageWind { direction_xz: [0.8, 0.6], strength: 0.15, time_seconds: 1.2 },
        )?;
        foliage_meshes.push(mesh);
    }
    let foliage_instance_count = instances.len();
    let mut ocean = water::IslandWater::new().ok_or("island ocean mesh generation failed")?;
    ocean.update(4.0).ok_or("island ocean update failed")?;
    let water_offset = island.vertices.len();
    let mut vertices = island.vertices.clone();
    for vertex in &mut vertices {
        vertex.material = [1.0, 1.0, 1.0, 0.0];
        vertex.map_factors = [1.0, 1.0];
    }
    vertices.extend_from_slice(&ocean.vertices);
    let mut indices = island.indices.clone();
    let terrain_end = indices.len() as u32;
    indices.extend(ocean.indices.iter().map(|&index| index + water_offset as u32));
    renderer.upload_mesh_draws(
        &vertices,
        &indices,
        vec![
            MeshDraw {
                indices: 0..terrain_end,
                alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                base_color: Some(base_color),
                normal_map: Some(normal),
                metallic_roughness: Some(metallic_roughness),
                emissive: None,
                ambient_occlusion: Some(ambient_occlusion),
            },
            MeshDraw {
                indices: terrain_end..indices.len() as u32,
                alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                base_color: None,
                normal_map: None,
                metallic_roughness: None,
                emissive: None,
                ambient_occlusion: None,
            },
        ],
    )?;

    let eye = camera_eye;
    let target = Vec3::new(-10.0, -2.0, -8.0);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, target, Vec3::Y),
        projection: Mat4::perspective_rh(0.78, width as f32 / height as f32, 0.1, 180.0),
        position: eye,
    };
    let mut frame = renderer.frame(&view);
    frame.set_foliage(foliage_meshes.iter())?;
    frame.begin_frame(camera)?;
    frame.execute(&RenderGraph::forward())?;
    frame.end_frame()?;
    renderer.gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;

    let bytes_per_row = width * 4;
    let readback = renderer.gpu.device.create_buffer(&BufferDescriptor {
        label: Some("G-VISION island benchmark readback"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = renderer.gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &readback,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        Extent3d { width, height, depth_or_array_layers: 1 },
    );
    renderer.gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    renderer.gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let pixels = readback.slice(..).get_mapped_range()?;
    if let Some(parent) = output_path.parent().filter(|path| !path.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = BufWriter::new(std::fs::File::create(&output_path)?);
    let mut png = png::Encoder::new(file, width, height);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.write_header()?.write_image_data(&pixels)?;
    drop(pixels);
    readback.unmap();
    println!("{{\"scene\":\"G-VISION Island Benchmark\",\"adapter\":\"{}\",\"resolution\":[{width},{height}],\"reference_terrain_vertices\":{},\"reference_terrain_triangles\":{},\"voxel_terrain_triangles\":{voxel_triangles},\"voxel_terrain_chunks\":{},\"foliage_instances\":{foliage_instance_count},\"foliage_mesh_sections\":{},\"foliage_source_triangles_per_instance\":{},\"asset\":\"Poly Haven grass_ground 4k + pine_sapling_small 1k + Kloofendal HDRI 4k\",\"output\":\"{}\"}}", renderer.gpu.adapter_name(), island.vertices.len().max(island.positions.len()), island.indices.len() / 3, voxel.chunks.len(), foliage_meshes.len(), sapling.indices.len() / 3, output_path.display());
    Ok(())
}
