//! Headless native island-material preview with a real engine-rendered PNG.
#[path = "character_support/island.rs"]
mod island;
#[path = "character_support/water.rs"]
mod water;
use glam::{DVec3, I64Vec3};
use glam::{Mat4, Vec3};
use gv_assets::{
    material_texture::decode_material_texture,
    mesh::{MaterialTexture, Vertex as ImportedVertex, Wrap},
};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    instanced_mesh::{FoliageWind, InstanceVertex, InstancedMesh, MeshInstance},
    voxel_surface::{VoxelBatch, VoxelMaterial},
    ForwardRenderer, GpuContext, GpuError, MeshDraw, MeshTexture, MeshVertex,
};
use gv_voxel::surface::{mesh_stitched_indexed, select_lod, stitch_plan, LodChunk};
use std::{io::BufWriter, path::Path, sync::Arc, time::Duration};
use wgpu::*;

fn texture(path: &Path, srgb: bool) -> Result<gv_assets::mesh::MaterialTexture, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    decode_material_texture(&bytes, srgb, [Wrap::Repeat; 2])
        .map_err(|error| format!("{}: {error}", path.display()).into())
}

fn upload_material_texture(renderer: &ForwardRenderer, source: &MaterialTexture) -> Result<MeshTexture, GpuError> {
    let [address_mode_u, address_mode_v] = source.wrap.map(|mode| match mode {
        Wrap::Repeat => AddressMode::Repeat,
        Wrap::Mirror => AddressMode::MirrorRepeat,
        Wrap::Clamp => AddressMode::ClampToEdge,
    });
    let filter = |linear| if linear { FilterMode::Linear } else { FilterMode::Nearest };
    let sampler = SamplerDescriptor {
        address_mode_u,
        address_mode_v,
        min_filter: filter(source.linear_min),
        mag_filter: filter(source.linear_mag),
        mipmap_filter: if source.linear_mip == Some(true) {
            MipmapFilterMode::Linear
        } else {
            MipmapFilterMode::Nearest
        },
        lod_max_clamp: if source.linear_mip.is_some() { 32.0 } else { 0.0 },
        ..Default::default()
    };
    if source.srgb {
        renderer.create_mesh_texture(source.size, &source.rgba, &sampler)
    } else {
        renderer.create_material_data_texture(source.size, &source.rgba, &sampler)
    }
}

fn transform_imported_tree_vertex(
    vertex: &ImportedVertex,
    origin: Vec3,
    rotation: glam::Quat,
    scale: f32,
) -> MeshVertex {
    MeshVertex {
        position: (origin + rotation * (vertex.position * scale)).to_array(),
        normal: (rotation * vertex.normal).normalize_or_zero().to_array(),
        material: [vertex.color.x, vertex.color.y, vertex.color.z, 1.0],
        uv: vertex.uv.to_array(),
        alpha: vertex.alpha,
        double_sided: u32::from(vertex.double_sided),
        emissive: vertex.emissive.to_array(),
        pbr: vertex.pbr,
        uv_mr: vertex.uv_mr.to_array(),
        uv_emissive: vertex.uv_emissive.to_array(),
        uv_normal: vertex.uv_normal.to_array(),
        uv_occlusion: vertex.uv_occlusion.to_array(),
        map_factors: vertex.map_factors,
    }
}

fn apply_external_alpha(
    mesh: &mut gv_assets::mesh::Mesh,
    alpha: &MaterialTexture,
) -> Result<(), Box<dyn std::error::Error>> {
    for section in &mut mesh.sections {
        let base_color = section.base_color.as_ref().ok_or("grass material has no base-color texture")?;
        if base_color.size != alpha.size || base_color.rgba.len() != alpha.rgba.len() {
            return Err("grass base-color and alpha texture dimensions do not match".into());
        }
        let mut rgba = base_color.rgba.clone();
        let (base_pixels, _) = rgba.as_chunks_mut::<4>();
        let (alpha_pixels, _) = alpha.rgba.as_chunks::<4>();
        for (pixel, alpha_pixel) in base_pixels.iter_mut().zip(alpha_pixels) {
            pixel[3] = alpha_pixel[0];
        }
        section.base_color = Some(Arc::new(MaterialTexture {
            size: base_color.size,
            rgba,
            srgb: base_color.srgb,
            wrap: base_color.wrap,
            linear_min: base_color.linear_min,
            linear_mag: base_color.linear_mag,
            linear_mip: base_color.linear_mip,
        }));
    }
    Ok(())
}

fn instanced_model_sections(
    gpu: &GpuContext,
    mesh: &gv_assets::mesh::Mesh,
    instances: &[MeshInstance],
    wind: FoliageWind,
) -> Result<Vec<InstancedMesh>, Box<dyn std::error::Error>> {
    let vertices: Vec<InstanceVertex> = mesh
        .vertices
        .iter()
        .map(|vertex| InstanceVertex {
            position: vertex.position.to_array(),
            normal: vertex.normal.normalize_or_zero().to_array(),
            color: [vertex.color.x, vertex.color.y, vertex.color.z, 1.0],
            uv: vertex.uv.to_array(),
        })
        .collect();
    let mut sections = Vec::with_capacity(mesh.sections.len());
    for section in &mesh.sections {
        let foliage_vertices = section.alpha_mode.eq(&gv_assets::mesh::AlphaMode::Blend).then(|| {
            vertices
                .iter()
                .map(|vertex| InstanceVertex {
                    color: [vertex.color[0] * 2.0, vertex.color[1] * 2.4, vertex.color[2] * 1.5, vertex.color[3]],
                    ..*vertex
                })
                .collect::<Vec<_>>()
        });
        let section_vertices = foliage_vertices.as_deref().unwrap_or(&vertices);
        let section_indices = &mesh.indices[section.indices.start as usize..section.indices.end as usize];
        let mut foliage = InstancedMesh::new(
            gpu,
            section_vertices,
            section_indices,
            instances.len().max(1) as u32,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )?;
        foliage.upload(&gpu.queue, instances)?;
        if let Some(base_color) = &section.base_color {
            let has_transparent_texels = base_color.rgba.as_chunks::<4>().0.iter().any(|pixel| pixel[3] < 255);
            foliage.set_texture(
                gpu,
                base_color.size[0],
                base_color.size[1],
                &base_color.rgba,
                if section.alpha_mode == gv_assets::mesh::AlphaMode::Blend || has_transparent_texels {
                    0.35
                } else {
                    0.0
                },
            )?;
        }
        if let (Some(normal), Some(orm)) = (&section.normal_map, &section.metallic_roughness) {
            if normal.size == orm.size {
                foliage.set_pbr_maps(gpu, normal.size[0], normal.size[1], &normal.rgba, &orm.rgba)?;
            }
        }
        foliage.set_wind(&gpu.queue, wind)?;
        sections.push(foliage);
    }
    Ok(sections)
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

fn coastal_rock_mesh() -> (Vec<InstanceVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let sides = 9;
    let mut triangle = |points: [[f32; 3]; 3], tint: f32| {
        let a = Vec3::from_array(points[0]);
        let b = Vec3::from_array(points[1]);
        let c = Vec3::from_array(points[2]);
        let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
        let color = [0.42 * tint, 0.39 * tint, 0.33 * tint, 1.0];
        for position in points {
            indices.push(vertices.len() as u32);
            vertices.push(InstanceVertex { position, normal, color, uv: [position[0], position[2]] });
        }
    };
    let mut rings = [[[0.0; 3]; 9]; 3];
    for (ring, (height, radius)) in [(0.0, 0.68), (0.34, 1.0), (0.82, 0.56)].into_iter().enumerate() {
        for (side, point) in rings[ring].iter_mut().enumerate() {
            let angle = std::f32::consts::TAU * side as f32 / sides as f32;
            let jitter = 0.82 + ((side * 37 % 11) as f32 / 30.0);
            *point = [angle.cos() * radius * jitter, height, angle.sin() * radius * jitter];
        }
    }
    for side in 0..sides {
        let next = (side + 1) % sides;
        let tint = 0.82 + (side % 4) as f32 * 0.07;
        triangle([rings[0][side], rings[1][side], rings[0][next]], tint);
        triangle([rings[0][next], rings[1][side], rings[1][next]], tint);
        triangle([rings[1][side], rings[2][side], rings[1][next]], tint + 0.04);
        triangle([rings[1][next], rings[2][side], rings[2][next]], tint + 0.04);
    }
    (vertices, indices)
}

fn landscape_height(x: f32, z: f32) -> f32 {
    let radius = x.hypot(z);
    let edge_fade = ((40.0 - radius) / 12.0).clamp(0.0, 1.0);
    let ridge_profile = (-((z + 23.0) / 10.0).powi(2)).exp();
    let mountain_peaks = 8.0 + 1.4 * (x * 0.12).sin() + 0.9 * (x * 0.27 + z * 0.04).cos();
    let lower_ridge_profile = (-((z + 10.0 + 2.0 * (x * 0.11).sin()) / 8.0).powi(2)).exp();
    let lower_ridge = 3.4 + 0.8 * (x * 0.21 + 0.5).cos();
    let rolling_hills = 1.1 * (x * 0.11 + z * 0.04).sin() * (z * 0.09).cos();
    island::height(x, z)
        + edge_fade * (ridge_profile * mountain_peaks + lower_ridge_profile * lower_ridge + rolling_hills)
}

fn terrain_mesh(scale: f32) -> (Vec<MeshVertex>, Vec<u32>, Vec<u32>) {
    const SIDE: u32 = 257;
    const EXTENT: f32 = 40.0;
    let mut vertices = Vec::with_capacity((SIDE * SIDE) as usize);
    let mut inland_indices = Vec::with_capacity(((SIDE - 1) * (SIDE - 1) * 6) as usize);
    let mut beach_indices = Vec::new();
    let world_height = |x: f32, z: f32| landscape_height(x / scale, z / scale) * scale;
    for z_index in 0..SIDE {
        for x_index in 0..SIDE {
            let x = (x_index as f32 / (SIDE - 1) as f32 * 2.0 - 1.0) * EXTENT * scale;
            let z = (z_index as f32 / (SIDE - 1) as f32 * 2.0 - 1.0) * EXTENT * scale;
            let y = world_height(x, z);
            let normal = Vec3::new(
                world_height(x - 2.0, z) - world_height(x + 2.0, z),
                4.0,
                world_height(x, z - 2.0) - world_height(x, z + 2.0),
            )
            .normalize();
            let slope = ((1.0 - normal.y) * 2.2).clamp(0.0, 1.0);
            let elevation = ((y + 70.0) / 100.0).clamp(0.0, 1.0);
            let grass = Vec3::new(0.58, 0.72, 0.34).lerp(Vec3::new(0.36, 0.52, 0.28), elevation * 0.35);
            let rock = Vec3::new(0.48, 0.46, 0.40);
            let snow = Vec3::splat(0.88);
            let shore = ((x.hypot(z) / scale - 29.0) / 6.0).clamp(0.0, 1.0);
            let color = grass
                .lerp(rock, slope)
                .lerp(snow, ((y - 72.0) / 26.0).clamp(0.0, 1.0))
                .lerp(Vec3::new(0.72, 0.61, 0.43), shore);
            let uv = [x / 4.0, z / 4.0];
            vertices.push(MeshVertex {
                position: [x, y, z],
                normal: normal.to_array(),
                material: [color.x, color.y, color.z, 0.0],
                uv,
                uv_normal: uv,
                alpha: [1.0, 0.0],
                double_sided: 1,
                emissive: [0.02, 0.035, 0.008],
                pbr: [0.0, 0.88],
                map_factors: [0.0, 0.0],
                ..bytemuck::Zeroable::zeroed()
            });
        }
    }
    for z in 0..SIDE - 1 {
        for x in 0..SIDE - 1 {
            let a = z * SIDE + x;
            let b = a + SIDE;
            let center_x = (x as f32 + 0.5 - (SIDE - 1) as f32 * 0.5) * (2.0 * EXTENT / (SIDE - 1) as f32);
            let center_z = (z as f32 + 0.5 - (SIDE - 1) as f32 * 0.5) * (2.0 * EXTENT / (SIDE - 1) as f32);
            let indices = if center_x.hypot(center_z) >= 30.0 { &mut beach_indices } else { &mut inland_indices };
            indices.extend([a, b + 1, b, a, a + 1, b + 1]);
        }
    }
    (vertices, inland_indices, beach_indices)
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
    let beach_root = asset_root.join("terrain/coast_sand_01");
    let beach_color = texture(&beach_root.join("coast_sand_01_diff_2k.png"), true)?;
    let beach_normal = texture(&beach_root.join("coast_sand_01_nor_gl_2k.png"), false)?;
    let beach_mr = texture(&beach_root.join("coast_sand_01_arm_2k.png"), false)?;
    let beach_ao = texture(&beach_root.join("coast_sand_01_ao_2k.png"), false)?;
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
    renderer.set_sun_light(Vec3::new(0.45, 0.78, 0.42).normalize(), Vec3::new(2.2, 2.0, 1.7))?;
    renderer.set_ambient_intensity(1.35)?;
    renderer.set_exposure_ev(0.0)?;
    renderer.set_distance_fog_density(0.00000025)?;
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
    let beach_color = renderer.create_mesh_texture(beach_color.size, &beach_color.rgba, &sampler)?;
    let beach_normal = renderer.create_material_data_texture(beach_normal.size, &beach_normal.rgba, &sampler)?;
    let beach_mr = renderer.create_material_data_texture(beach_mr.size, &beach_mr.rgba, &sampler)?;
    let beach_ao = renderer.create_material_data_texture(beach_ao.size, &beach_ao.rgba, &sampler)?;

    const WORLD_SCALE: f32 = 12.5;
    let reference_island = island::Island::build();
    let reference_terrain_vertex_count = reference_island.vertices.len();
    let reference_terrain_position_count = reference_island.positions.len();
    let (terrain_vertices, terrain_indices, beach_indices) = terrain_mesh(WORLD_SCALE);
    let voxel = voxel_terrain(DVec3::new(28.0, 5.0, 28.0))?;
    let voxel_triangles = voxel.indices.len() / 3;
    let mut instances = Vec::new();
    let mut random = 0x71c3_95a7_u32;
    for _ in 0..5000 {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let x = (random & 0xffff) as f32 / 65535.0 * 68.0 - 34.0;
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let z = (random & 0xffff) as f32 / 65535.0 * 68.0 - 34.0;
        if !(6.0..34.0).contains(&x.hypot(z)) {
            continue;
        }
        let surface = island::surface(f64::from(x), f64::from(z));
        if (x * x + z * z).sqrt() > 32.0 || surface.mask == 0.0 || surface.height < -2.6 || surface.normal_y < 0.78 {
            continue;
        }
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let yaw = (random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        let scale = 3.5 + ((random >> 16) & 0xffff) as f32 / 65535.0 * 1.5;
        instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(yaw).to_array(),
        });
    }
    let pine_path = asset_root.join("trees/fir_sapling_medium/fir_sapling_medium_lod1.gltf");
    let pine_source = gv_assets::gltf_file::read_gltf_file(&pine_path).map_err(|error| {
        format!("{}: {error}; run tools/assets/fetch_polyhaven.py and optimize_gltf_mesh.py", pine_path.display())
    })?;
    let pine_mesh =
        gv_assets::gltf_mesh::import_gltf(&pine_source).map_err(|error| format!("{}: {error}", pine_path.display()))?;
    let fir_triangles_each = pine_mesh.indices.len() / 3;
    let pine_forest = instanced_model_sections(
        &renderer.gpu,
        &pine_mesh,
        &instances,
        FoliageWind { direction_xz: [0.8, 0.6], strength: 0.22, time_seconds: 1.2 },
    )?;
    let mut rock_instances = Vec::new();
    let mut rock_random = 0xa317_45c9_u32;
    for _ in 0..700 {
        rock_random ^= rock_random << 13;
        rock_random ^= rock_random >> 17;
        rock_random ^= rock_random << 5;
        let angle = (rock_random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        rock_random ^= rock_random << 13;
        rock_random ^= rock_random >> 17;
        rock_random ^= rock_random << 5;
        let radius = 29.0 + ((rock_random & 0xffff) as f32 / 65535.0) * 9.0;
        let x = angle.cos() * radius;
        let z = angle.sin() * radius;
        let surface = island::surface(f64::from(x), f64::from(z));
        if surface.mask == 0.0 || surface.height < -5.8 {
            continue;
        }
        rock_random ^= rock_random << 13;
        rock_random ^= rock_random >> 17;
        rock_random ^= rock_random << 5;
        let scale = 1.8 + ((rock_random & 0xffff) as f32 / 65535.0) * 3.8;
        rock_instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(angle * 1.7).to_array(),
        });
    }
    let (rock_vertices, rock_indices) = coastal_rock_mesh();
    let mut rocks = InstancedMesh::new(
        &renderer.gpu,
        &rock_vertices,
        &rock_indices,
        rock_instances.len().max(1) as u32,
        TextureFormat::Rgba16Float,
        TextureFormat::Depth32Float,
    )?;
    rocks.upload(&renderer.gpu.queue, &rock_instances)?;
    let mut grass_instances = Vec::new();
    let mut grass_random = 0xd13a_24ef_u32;
    for _ in 0..15000 {
        grass_random ^= grass_random << 13;
        grass_random ^= grass_random >> 17;
        grass_random ^= grass_random << 5;
        let x = (grass_random & 0xffff) as f32 / 65535.0 * 64.0 - 32.0;
        grass_random ^= grass_random << 13;
        grass_random ^= grass_random >> 17;
        grass_random ^= grass_random << 5;
        let z = (grass_random & 0xffff) as f32 / 65535.0 * 64.0 - 32.0;
        let surface = island::surface(f64::from(x), f64::from(z));
        if x > -12.0 || x.hypot(z) < 8.0 || x.hypot(z) > 32.0 || surface.mask == 0.0 || surface.normal_y < 0.86 {
            continue;
        }
        grass_random ^= grass_random << 13;
        grass_random ^= grass_random >> 17;
        grass_random ^= grass_random << 5;
        let yaw = (grass_random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        let scale = 10.0 + ((grass_random >> 16) & 0xffff) as f32 / 65535.0 * 6.0;
        grass_instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(yaw).to_array(),
        });
    }
    let grass_path = asset_root.join("grass/grass_medium_01/grass_medium_01_lod0.gltf");
    let grass_source = gv_assets::gltf_file::read_gltf_file(&grass_path)
        .map_err(|error| format!("{}: {error}; fetch grass_medium_01 and optimize it", grass_path.display()))?;
    let mut grass_mesh = gv_assets::gltf_mesh::import_gltf(&grass_source)
        .map_err(|error| format!("{}: {error}", grass_path.display()))?;
    let alpha_path = asset_root.join("grass/grass_medium_01/textures/grass_medium_01_alpha_1k.png");
    let grass_alpha = texture(&alpha_path, false)?;
    apply_external_alpha(&mut grass_mesh, &grass_alpha)?;
    let grass_triangles_each = grass_mesh.indices.len() / 3;
    let grass_forest = instanced_model_sections(
        &renderer.gpu,
        &grass_mesh,
        &grass_instances,
        FoliageWind { direction_xz: [0.6, 0.8], strength: 0.18, time_seconds: 1.2 },
    )?;
    let optimized_tree_path = asset_root.join("trees/island_tree_01/island_tree_01_lod0.gltf");
    let optimized_tree_source = gv_assets::gltf_file::read_gltf_file(&optimized_tree_path).map_err(|error| {
        format!(
            "{}: {error}; run tools/assets/optimize_gltf_mesh.py after fetching island_tree_01",
            optimized_tree_path.display()
        )
    })?;
    let tree_mesh = gv_assets::gltf_mesh::import_gltf(&optimized_tree_source)
        .map_err(|error| format!("{}: {error}", optimized_tree_path.display()))?;
    let tree_triangles = tree_mesh.indices.len() / 3;
    let tree_origin = Vec3::new(-250.0, landscape_height(-250.0 / WORLD_SCALE, 0.0) * WORLD_SCALE, 0.0);
    let tree_rotation = glam::Quat::from_rotation_y(-0.35);
    let tree_scale = 8.0;
    let imported_tree_vertices: Vec<MeshVertex> = tree_mesh
        .vertices
        .iter()
        .map(|vertex| transform_imported_tree_vertex(vertex, tree_origin, tree_rotation, tree_scale))
        .collect();
    let ocean_source = {
        let mut ocean = water::IslandWater::new().ok_or("island ocean mesh generation failed")?;
        ocean.update(4.0).ok_or("island ocean update failed")?;
        ocean
    };
    let terrain_vertex_count = terrain_vertices.len();
    let water_offset = terrain_vertex_count;
    let mut vertices = terrain_vertices;
    vertices.extend(ocean_source.vertices.iter().map(|vertex| {
        let mut vertex = *vertex;
        vertex.position.iter_mut().for_each(|position| *position *= WORLD_SCALE);
        vertex.position[1] = -6.0 * WORLD_SCALE;
        vertex.material = [0.16, 0.42, 0.62, 0.0];
        vertex.emissive = [0.04, 0.10, 0.18];
        vertex.pbr = [0.02, 0.24];
        vertex
    }));
    let tree_vertex_offset = vertices.len() as u32;
    vertices.extend(imported_tree_vertices);
    let mut indices = terrain_indices;
    let terrain_end = indices.len() as u32;
    indices.extend(beach_indices);
    let beach_end = indices.len() as u32;
    indices.extend(ocean_source.indices.iter().map(|&index| index + water_offset as u32));
    let ocean_end = indices.len() as u32;
    let tree_index_offset = ocean_end;
    indices.extend(tree_mesh.indices.iter().map(|index| index + tree_vertex_offset));
    let tree_index_end = indices.len() as u32;
    let mut draws = vec![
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
            indices: terrain_end..beach_end,
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: Some(beach_color),
            normal_map: Some(beach_normal),
            metallic_roughness: Some(beach_mr),
            emissive: None,
            ambient_occlusion: Some(beach_ao),
        },
        MeshDraw {
            indices: beach_end..ocean_end,
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: None,
            normal_map: None,
            metallic_roughness: None,
            emissive: None,
            ambient_occlusion: None,
        },
    ];
    for section in &tree_mesh.sections {
        draws.push(MeshDraw {
            indices: tree_index_offset + section.indices.start..tree_index_offset + section.indices.end,
            alpha_mode: section.alpha_mode,
            base_color: section
                .base_color
                .as_deref()
                .map(|texture| upload_material_texture(&renderer, texture))
                .transpose()?,
            metallic_roughness: section
                .metallic_roughness
                .as_deref()
                .map(|texture| upload_material_texture(&renderer, texture))
                .transpose()?,
            emissive: section
                .emissive
                .as_deref()
                .map(|texture| upload_material_texture(&renderer, texture))
                .transpose()?,
            normal_map: section
                .normal_map
                .as_deref()
                .map(|texture| upload_material_texture(&renderer, texture))
                .transpose()?,
            ambient_occlusion: section
                .ambient_occlusion
                .as_deref()
                .map(|texture| upload_material_texture(&renderer, texture))
                .transpose()?,
        });
    }
    if tree_mesh.sections.is_empty() && tree_index_offset < tree_index_end {
        draws.push(MeshDraw {
            indices: tree_index_offset..tree_index_end,
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: None,
            normal_map: None,
            metallic_roughness: None,
            emissive: None,
            ambient_occlusion: None,
        });
    }
    renderer.upload_mesh_draws(&vertices, &indices, draws)?;

    let eye = Vec3::new(-400.0, 145.0, 160.0);
    let target = Vec3::new(125.0, -25.0, -100.0);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, target, Vec3::Y),
        projection: Mat4::perspective_rh(0.78, width as f32 / height as f32, 1.0, 2500.0),
        position: eye,
    };
    let mut frame = renderer.frame(&view);
    let mut foliage: Vec<&InstancedMesh> = vec![&rocks];
    foliage.extend(grass_forest.iter());
    foliage.extend(pine_forest.iter());
    frame.set_foliage(foliage)?;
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
    println!("{{\"scene\":\"G-VISION Island Benchmark\",\"adapter\":\"{}\",\"resolution\":[{width},{height}],\"terrain_scale_meters\":1000,\"terrain_vertices\":{terrain_vertex_count},\"terrain_triangles\":{},\"reference_vertices\":{reference_terrain_vertex_count},\"reference_positions\":{reference_terrain_position_count},\"reference_triangles\":{},\"voxel_probe_triangles\":{voxel_triangles},\"voxel_probe_chunks\":{},\"polyhaven_fir_instances\":{},\"polyhaven_fir_triangles_each\":{fir_triangles_each},\"coastal_rocks\":{},\"rock_triangles_each\":{},\"polyhaven_grass_instances\":{},\"polyhaven_grass_triangles_each\":{grass_triangles_each},\"polyhaven_island_trees\":1,\"polyhaven_tree_triangles\":{tree_triangles},\"fog_density\":0.00000025,\"asset\":\"Poly Haven fir_sapling_medium, grass_medium_01 and island_tree_01; coast sand + HDR sky; procedural rock proxies\",\"output\":\"{}\"}}", renderer.gpu.adapter_name(), beach_end as usize / 3, reference_island.indices.len() / 3, voxel.chunks.len(), instances.len(), rock_instances.len(), rock_indices.len() / 3, grass_instances.len(), output_path.display());
    Ok(())
}
