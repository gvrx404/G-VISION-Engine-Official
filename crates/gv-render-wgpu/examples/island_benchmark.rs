//! Headless native island-material preview with a real engine-rendered PNG.
#[path = "character_support/island.rs"]
mod island;
#[path = "character_support/island_foliage.rs"]
mod island_foliage;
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
    water_surface::WaterReflectionConfig,
    ForwardRenderer, GpuContext, GpuError, MeshDraw, MeshTexture, MeshVertex, TemporalConfig,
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
        alpha: [vertex.alpha[0], vertex.alpha[1].max(0.35)],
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
        if !matches!(section.alpha_mode, gv_assets::mesh::AlphaMode::Blend | gv_assets::mesh::AlphaMode::Mask) {
            continue;
        }
        let base_color = section.base_color.as_ref().ok_or("alpha-tested material has no base-color texture")?;
        if base_color.size != alpha.size || base_color.rgba.len() != alpha.rgba.len() {
            return Err("base-color and external alpha texture dimensions do not match".into());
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
        let has_transparent_texels = section
            .base_color
            .as_ref()
            .is_some_and(|texture| texture.rgba.as_chunks::<4>().0.iter().any(|pixel| pixel[3] < 255));
        let is_foliage = section.alpha_mode == gv_assets::mesh::AlphaMode::Blend || has_transparent_texels;
        let foliage_vertices = is_foliage.then(|| {
            vertices
                .iter()
                .map(|vertex| InstanceVertex {
                    color: [vertex.color[0] * 1.3, vertex.color[1] * 1.45, vertex.color[2] * 1.05, vertex.color[3]],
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
            foliage.set_texture(
                gpu,
                base_color.size[0],
                base_color.size[1],
                &base_color.rgba,
                if is_foliage { 0.08 } else { 0.0 },
            )?;
        }
        if let Some(normal) = &section.normal_map {
            let default_orm;
            let orm = match &section.metallic_roughness {
                Some(orm) if normal.size == orm.size => orm.rgba.as_slice(),
                _ => {
                    let pixel_count = normal.size[0] as usize * normal.size[1] as usize;
                    default_orm = [255, 230, 0, 255].repeat(pixel_count);
                    default_orm.as_slice()
                }
            };
            foliage.set_pbr_maps(gpu, normal.size[0], normal.size[1], &normal.rgba, orm)?;
        }
        foliage.set_wind(&gpu.queue, wind)?;
        sections.push(foliage);
    }
    Ok(sections)
}

fn bake_tree_impostor(
    mesh: &gv_assets::mesh::Mesh,
    width: u32,
    height: u32,
    azimuth: f32,
    tint: [f32; 3],
) -> Result<(Vec<u8>, [f32; 4]), Box<dyn std::error::Error>> {
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    let (sin, cos) = azimuth.sin_cos();
    for vertex in &mesh.vertices {
        let rotated = Vec3::new(
            cos * vertex.position.x + sin * vertex.position.z,
            vertex.position.y,
            -sin * vertex.position.x + cos * vertex.position.z,
        );
        minimum = minimum.min(rotated);
        maximum = maximum.max(rotated);
    }
    if !minimum.is_finite() || !maximum.is_finite() || maximum.x <= minimum.x || maximum.y <= minimum.y {
        return Err("pine impostor source has invalid bounds".into());
    }
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))?;
    let mut rgba = vec![0; pixel_count * 4];
    let mut depth = vec![f32::NEG_INFINITY; pixel_count];
    let sx = (width.saturating_sub(1)) as f32 / (maximum.x - minimum.x);
    let sy = (height.saturating_sub(1)) as f32 / (maximum.y - minimum.y);
    let edge = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0]);
    for section in &mesh.sections {
        let source = section.base_color.as_deref();
        let start = section.indices.start as usize;
        let end = section.indices.end as usize;
        for triangle in (start..end).step_by(3) {
            let Some(indices) = mesh.indices.get(triangle..triangle + 3) else { continue };
            let Some(v0) = mesh.vertices.get(indices[0] as usize) else { continue };
            let Some(v1) = mesh.vertices.get(indices[1] as usize) else { continue };
            let Some(v2) = mesh.vertices.get(indices[2] as usize) else { continue };
            let vertices = [v0, v1, v2];
            let project = |vertex: &ImportedVertex| {
                let x = cos * vertex.position.x + sin * vertex.position.z;
                [(x - minimum.x) * sx, (maximum.y - vertex.position.y) * sy]
            };
            let p = [project(vertices[0]), project(vertices[1]), project(vertices[2])];
            let area = edge(p[0], p[1], p[2]);
            if area.abs() < 1e-5 {
                continue;
            }
            let min_x = p.iter().map(|point| point[0]).fold(f32::INFINITY, f32::min).floor().max(0.) as u32;
            let max_x =
                p.iter().map(|point| point[0]).fold(f32::NEG_INFINITY, f32::max).ceil().min(width as f32 - 1.) as u32;
            let min_y = p.iter().map(|point| point[1]).fold(f32::INFINITY, f32::min).floor().max(0.) as u32;
            let max_y =
                p.iter().map(|point| point[1]).fold(f32::NEG_INFINITY, f32::max).ceil().min(height as f32 - 1.) as u32;
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let point = [x as f32 + 0.5, y as f32 + 0.5];
                    let weights = [
                        edge(p[1], p[2], point) / area,
                        edge(p[2], p[0], point) / area,
                        edge(p[0], p[1], point) / area,
                    ];
                    if weights.iter().any(|weight| *weight < 0.) {
                        continue;
                    }
                    let z = (0..3)
                        .map(|i| (-sin * vertices[i].position.x + cos * vertices[i].position.z) * weights[i])
                        .sum::<f32>();
                    let pixel = y as usize * width as usize + x as usize;
                    if z <= depth[pixel] {
                        continue;
                    }
                    let uv = (0..3).fold(glam::Vec2::ZERO, |sum, i| sum + vertices[i].uv * weights[i]);
                    let vertex_color = (0..3).fold(Vec3::ZERO, |sum, i| sum + vertices[i].color * weights[i]);
                    let vertex_alpha = (0..3).map(|i| vertices[i].alpha[0] * weights[i]).sum::<f32>();
                    let mut color = [255u8; 4];
                    if let Some(texture) = source {
                        let u = uv.x.rem_euclid(1.);
                        let v = uv.y.rem_euclid(1.);
                        let tx = (u * texture.size[0].saturating_sub(1) as f32) as u32;
                        let ty = (v * texture.size[1].saturating_sub(1) as f32) as u32;
                        let offset = (ty as usize * texture.size[0] as usize + tx as usize) * 4;
                        if let Some(sample) = texture.rgba.get(offset..offset + 4) {
                            color.copy_from_slice(sample);
                        }
                    }
                    let alpha = f32::from(color[3]) / 255. * vertex_alpha;
                    if alpha < 0.08 {
                        continue;
                    }
                    for channel in 0..3 {
                        color[channel] = (f32::from(color[channel]) * vertex_color[channel] * tint[channel])
                            .round()
                            .clamp(0., 255.) as u8;
                    }
                    depth[pixel] = z;
                    let offset = pixel * 4;
                    rgba[offset..offset + 3].copy_from_slice(&color[..3]);
                    rgba[offset + 3] = 255;
                }
            }
        }
    }
    for y in 0..height {
        let from_ground = (height.saturating_sub(1 + y)) as f32 / height.saturating_sub(1).max(1) as f32;
        let fade = ((from_ground - 0.06) / 0.40).clamp(0., 1.);
        let fade = fade * fade * (3. - 2. * fade);
        for x in 0..width {
            let alpha = &mut rgba[(y as usize * width as usize + x as usize) * 4 + 3];
            *alpha = (f32::from(*alpha) * fade).round() as u8;
        }
    }
    Ok((rgba, [minimum.x, minimum.y, maximum.x, maximum.y]))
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

fn terrain_value_noise(x: f32, z: f32) -> f32 {
    let lattice = |x: i32, z: i32| {
        let mut value = (x as u32).wrapping_mul(0x8da6_b343) ^ (z as u32).wrapping_mul(0xd816_3841);
        value = (value ^ (value >> 13)).wrapping_mul(0x85eb_ca6b);
        value ^= value >> 16;
        (value & 0x00ff_ffff) as f32 / 8_388_607.5 - 1.0
    };
    let smooth = |value: f32| value * value * (3.0 - 2.0 * value);
    let (x0, z0) = (x.floor() as i32, z.floor() as i32);
    let (u, v) = (smooth(x - x.floor()), smooth(z - z.floor()));
    let low = lattice(x0, z0) + (lattice(x0 + 1, z0) - lattice(x0, z0)) * u;
    let high = lattice(x0, z0 + 1) + (lattice(x0 + 1, z0 + 1) - lattice(x0, z0 + 1)) * u;
    low + (high - low) * v
}

fn landscape_height(x: f32, z: f32) -> f32 {
    let terrain_x = x * 0.72;
    let radius = terrain_x.hypot(z);
    let edge_fade = ((40.0 - radius) / 12.0).clamp(0.0, 1.0);
    let coast_t = ((radius - 24.0) / 10.0).clamp(0.0, 1.0);
    let coast_lift = 1.3 * coast_t * coast_t * (3.0 - 2.0 * coast_t);
    let warp_x = x + terrain_value_noise(x * 0.09 + 11.0, z * 0.09 - 7.0) * 1.8;
    let warp_z = z + terrain_value_noise(x * 0.09 - 23.0, z * 0.09 + 17.0) * 1.8;
    let peak = |cx: f32, cz: f32, rx: f32, rz: f32, height: f32| {
        height * (-((warp_x - cx) / rx).powi(2) - ((warp_z - cz) / rz).powi(2)).exp()
    };
    let mountain_range =
        peak(12.0, -16.0, 18.0, 11.0, 3.5) + peak(25.0, -16.0, 22.0, 12.0, 4.2) + peak(37.0, -14.0, 15.0, 10.0, 3.0);
    let mountain_roughness = 1.3 * terrain_value_noise(warp_x * 0.22, warp_z * 0.22)
        + 0.70 * terrain_value_noise(warp_x * 0.48 + 5.0, warp_z * 0.48 - 3.0);
    let ridge_noise = 1.0 - terrain_value_noise(warp_x * 0.16 - 9.0, warp_z * 0.16 + 4.0).abs();
    let lower_ridge_profile = (-((warp_z + 10.0 + 2.0 * (warp_x * 0.11).sin()) / 8.0).powi(2)).exp();
    let lower_ridge = 3.0 + 0.9 * terrain_value_noise(warp_x * 0.2, warp_z * 0.12);
    let rolling_hills = 1.0 * terrain_value_noise(warp_x * 0.12, warp_z * 0.12)
        + 0.40 * terrain_value_noise(warp_x * 0.32 + 13.0, warp_z * 0.32 - 8.0)
        + 0.55 * (ridge_noise * ridge_noise - 0.24);
    let coast_detail_t = ((radius - 28.0) / 8.0).clamp(0.0, 1.0);
    let coast_detail_fade = 1.0 - coast_detail_t * coast_detail_t * (3.0 - 2.0 * coast_detail_t);
    let terrain_detail = edge_fade
        * coast_detail_fade
        * 1.5
        * (mountain_range
            + mountain_roughness * mountain_range / 10.0
            + lower_ridge_profile * lower_ridge
            + rolling_hills);
    island::height(terrain_x, z) * 0.12 + coast_lift + terrain_detail
}

fn landscape_normal_y(x: f32, z: f32) -> f32 {
    const STEP: f32 = 0.25;
    let dx = (landscape_height(x + STEP, z) - landscape_height(x - STEP, z)) / (2.0 * STEP);
    let dz = (landscape_height(x, z + STEP) - landscape_height(x, z - STEP)) / (2.0 * STEP);
    1.0 / (1.0 + dx * dx + dz * dz).sqrt()
}

struct TerrainMesh {
    vertices: Vec<MeshVertex>,
    inland_indices: Vec<u32>,
    beach_indices: Vec<u32>,
    rock_indices: Vec<u32>,
    cliff_indices: Vec<u32>,
}

fn terrain_mesh(scale: f32, cliff_displacement: &MaterialTexture) -> TerrainMesh {
    const SIDE: u32 = 513;
    const EXTENT: f32 = 40.0;
    let mut vertices = Vec::with_capacity((SIDE * SIDE) as usize);
    let mut inland_indices = Vec::with_capacity(((SIDE - 1) * (SIDE - 1) * 6) as usize);
    let mut beach_indices = Vec::new();
    let mut rock_indices = Vec::new();
    let mut cliff_indices = Vec::new();
    let base_height = |x: f32, z: f32| landscape_height(x / scale, z / scale) * scale;
    let world_height = |x: f32, z: f32| {
        let base = base_height(x, z);
        let normal_y = Vec3::new(
            base_height(x - 2.0, z) - base_height(x + 2.0, z),
            4.0,
            base_height(x, z - 2.0) - base_height(x, z + 2.0),
        )
        .normalize()
        .y;
        let cliff_weight = ((0.88 - normal_y) / 0.3).clamp(0.0, 1.0);
        let u = (x / 64.0).rem_euclid(1.0);
        let v = (z / 64.0).rem_euclid(1.0);
        let px = (u * cliff_displacement.size[0] as f32) as u32 % cliff_displacement.size[0];
        let py = (v * cliff_displacement.size[1] as f32) as u32 % cliff_displacement.size[1];
        let offset = ((py * cliff_displacement.size[0] + px) * 4) as usize;
        let relief = cliff_displacement.rgba[offset] as f32 / 255.0 - 0.5;
        base + relief * 0.9 * cliff_weight
    };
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
            let grass = Vec3::new(0.92, 0.96, 0.84).lerp(Vec3::new(0.72, 0.86, 0.64), elevation * 0.35);
            let rock = Vec3::new(0.48, 0.46, 0.40);
            let snow = Vec3::splat(0.88);
            let shore_t = ((x.hypot(z) / scale - 34.0) / 2.0).clamp(0.0, 1.0);
            let shore = shore_t * shore_t * (3.0 - 2.0 * shore_t);
            let color = grass.lerp(rock, slope).lerp(snow, ((y - 72.0) / 26.0).clamp(0.0, 1.0)).lerp(Vec3::ONE, shore);
            let uv = [x / 16.0, z / 16.0];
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
                map_factors: [1.0, 1.0],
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
            let radius = center_x.hypot(center_z);
            if radius > 40.0 {
                continue;
            }
            let slope =
                1.0 - [a, a + 1, b, b + 1].iter().map(|&index| vertices[index as usize].normal[1]).sum::<f32>() * 0.25;
            let indices = if radius >= 34.0 {
                &mut beach_indices
            } else if slope > 0.35 {
                &mut cliff_indices
            } else if slope > 0.07 {
                &mut rock_indices
            } else {
                &mut inland_indices
            };
            indices.extend([a, b + 1, b, a, a + 1, b + 1]);
        }
    }
    let source_cliff_indices = std::mem::take(&mut cliff_indices);
    let mut projected_cliff_indices = Vec::with_capacity(source_cliff_indices.len());
    for triangle in source_cliff_indices.chunks_exact(3) {
        let face_normal = triangle
            .iter()
            .filter_map(|index| vertices.get(*index as usize))
            .fold(Vec3::ZERO, |sum, vertex| sum + Vec3::from_array(vertex.normal))
            .normalize_or_zero();
        let project_x = face_normal.x.abs() > face_normal.z.abs();
        for index in triangle {
            let Some(mut vertex) = vertices.get(*index as usize).copied() else { continue };
            let uv = if project_x {
                [vertex.position[2] / 8.0, vertex.position[1] / 8.0]
            } else {
                [vertex.position[0] / 8.0, vertex.position[1] / 8.0]
            };
            vertex.uv = uv;
            vertex.uv_normal = uv;
            projected_cliff_indices.push(vertices.len() as u32);
            vertices.push(vertex);
        }
    }
    cliff_indices = projected_cliff_indices;
    TerrainMesh { vertices, inland_indices, beach_indices, rock_indices, cliff_indices }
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
    let slope_root = asset_root.join("terrain/forest_ground_04");
    let slope_color = texture(&slope_root.join("forest_ground_04_diff_2k.png"), true)?;
    let slope_normal = texture(&slope_root.join("forest_ground_04_nor_gl_2k.png"), false)?;
    let slope_mr = texture(&slope_root.join("forest_ground_04_arm_2k.png"), false)?;
    let slope_ao = texture(&slope_root.join("forest_ground_04_ao_2k.png"), false)?;
    let cliff_root = asset_root.join("rocks/rock_face_03");
    let cliff_color = texture(&cliff_root.join("rock_face_03_diff_4k.png"), true)?;
    let cliff_displacement = texture(&cliff_root.join("rock_face_03_disp_4k.png"), false)?;
    let cliff_normal = texture(&cliff_root.join("rock_face_03_nor_gl_4k.png"), false)?;
    let cliff_mr = texture(&cliff_root.join("rock_face_03_arm_4k.png"), false)?;
    let cliff_ao = texture(&cliff_root.join("rock_face_03_ao_4k.png"), false)?;
    let beach_root = asset_root.join("terrain/coast_sand_01");
    let mut beach_color = texture(&beach_root.join("coast_sand_01_diff_2k.png"), true)?;
    for pixel in beach_color.rgba.chunks_exact_mut(4) {
        pixel[0] = (f32::from(pixel[0]) * 1.25).min(255.0) as u8;
        pixel[1] = (f32::from(pixel[1]) * 1.10).min(255.0) as u8;
        pixel[2] = (f32::from(pixel[2]) * 0.86).min(255.0) as u8;
    }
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
    let mut sky_pixels: Vec<[f32; 4]> = sky
        .pixels()
        .map(|pixel| {
            let color = Vec3::new(
                pixel.0[0].clamp(0.0, 65_504.0),
                pixel.0[1].clamp(0.0, 65_504.0),
                pixel.0[2].clamp(0.0, 65_504.0),
            );
            let luminance = color.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            let saturated = Vec3::splat(luminance) + (color - Vec3::splat(luminance)) * 2.2;
            [saturated.x.clamp(0.0, 65_504.0), saturated.y.clamp(0.0, 65_504.0), saturated.z.clamp(0.0, 65_504.0), 1.0]
        })
        .collect();
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let width = 1680;
    let height = 945;
    let sky_rotation = sky_width as usize * 3 / 8;
    for row in sky_pixels.chunks_exact_mut(sky_width as usize) {
        row.rotate_left(sky_rotation);
    }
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
    renderer.set_sun_light(Vec3::new(0.45, 0.78, 0.42).normalize(), Vec3::new(3.0, 2.8, 2.4))?;
    renderer.set_ambient_intensity(3.2)?;
    renderer.set_exposure_ev(0.0)?;
    let fog_density = 0.0000003;
    renderer.set_distance_fog_density(fog_density)?;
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
    let slope_color = renderer.create_mesh_texture(slope_color.size, &slope_color.rgba, &sampler)?;
    let slope_normal = renderer.create_material_data_texture(slope_normal.size, &slope_normal.rgba, &sampler)?;
    let slope_mr = renderer.create_material_data_texture(slope_mr.size, &slope_mr.rgba, &sampler)?;
    let slope_ao = renderer.create_material_data_texture(slope_ao.size, &slope_ao.rgba, &sampler)?;
    let cliff_color = renderer.create_mesh_texture(cliff_color.size, &cliff_color.rgba, &sampler)?;
    let cliff_normal = renderer.create_material_data_texture(cliff_normal.size, &cliff_normal.rgba, &sampler)?;
    let cliff_mr = renderer.create_material_data_texture(cliff_mr.size, &cliff_mr.rgba, &sampler)?;
    let cliff_ao = renderer.create_material_data_texture(cliff_ao.size, &cliff_ao.rgba, &sampler)?;
    let beach_color = renderer.create_mesh_texture(beach_color.size, &beach_color.rgba, &sampler)?;
    let beach_normal = renderer.create_material_data_texture(beach_normal.size, &beach_normal.rgba, &sampler)?;
    let beach_mr = renderer.create_material_data_texture(beach_mr.size, &beach_mr.rgba, &sampler)?;
    let beach_ao = renderer.create_material_data_texture(beach_ao.size, &beach_ao.rgba, &sampler)?;

    const WORLD_SCALE: f32 = 12.5;
    let reference_island = island::Island::build();
    let reference_terrain_vertex_count = reference_island.vertices.len();
    let reference_terrain_position_count = reference_island.positions.len();
    let TerrainMesh {
        vertices: terrain_vertices,
        inland_indices: terrain_indices,
        beach_indices,
        rock_indices,
        cliff_indices,
    } = terrain_mesh(WORLD_SCALE, &cliff_displacement);
    let voxel = voxel_terrain(DVec3::new(28.0, 5.0, 28.0))?;
    let voxel_triangles = voxel.indices.len() / 3;
    let mut instances = Vec::new();
    let mut random = 0x71c3_95a7_u32;
    for _ in 0..10000 {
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
        if x.hypot(z) > 32.0 || surface.mask == 0.0 || landscape_height(x, z) < -5.8 || landscape_normal_y(x, z) < 0.55
        {
            continue;
        }
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let yaw = (random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        let scale = 2.0 + ((random >> 16) & 0xffff) as f32 / 65535.0 * 0.5;
        instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(yaw).to_array(),
        });
    }
    let fir_path = asset_root.join("trees/fir_tree_01/fir_tree_01_lod_ultra.gltf");
    let fir_source = gv_assets::gltf_file::read_gltf_file(&fir_path).map_err(|error| {
        format!("{}: {error}; run the ultra fir-tree cook command in docs/ISLAND_BENCHMARK.md", fir_path.display())
    })?;
    let mut fir_mesh =
        gv_assets::gltf_mesh::import_gltf(&fir_source).map_err(|error| format!("{}: {error}", fir_path.display()))?;
    let fir_alpha_path = asset_root.join("trees/fir_tree_01/textures/fir_tree_01_twig_alpha_1k.png");
    let fir_alpha = texture(&fir_alpha_path, false)?;
    apply_external_alpha(&mut fir_mesh, &fir_alpha)?;
    let fir_triangles_each = fir_mesh.indices.len() / 3;
    let camera_eye = Vec3::new(220.0, 100.0, 400.0);
    let camera_target = Vec3::new(500.0, 75.0, -400.0);
    let view_forward = (camera_target - camera_eye).normalize_or_zero();
    let view_right = view_forward.cross(Vec3::Y).normalize_or_zero();
    let view_up = view_right.cross(view_forward).normalize_or_zero();
    let tan_half_vertical = (1.2_f32 * 0.5).tan();
    let aspect = width as f32 / height as f32;
    let mut visible_fir_instances: Vec<(f32, MeshInstance)> = instances
        .iter()
        .copied()
        .filter_map(|instance| {
            let relative = Vec3::from_array(instance.position) - camera_eye;
            let depth = relative.dot(view_forward);
            let horizontal = relative.dot(view_right);
            let vertical = relative.dot(view_up);
            let half_height = depth * tan_half_vertical;
            let half_width = half_height * aspect;
            (depth > 0.0 && horizontal.abs() <= half_width && vertical.abs() <= half_height)
                .then_some((depth, instance))
        })
        .collect();
    visible_fir_instances.sort_by(|(left_depth, _), (right_depth, _)| left_depth.total_cmp(right_depth));
    visible_fir_instances.truncate(80);
    let near_fir_instances: Vec<MeshInstance> =
        visible_fir_instances.into_iter().map(|(_, instance)| instance).collect();
    let far_instances: Vec<MeshInstance> = instances
        .iter()
        .copied()
        .filter(|instance| !near_fir_instances.iter().any(|near| near.position == instance.position))
        .collect();
    let pine_path = asset_root.join("trees/pine_tree_01/pine_tree_01_lod_impostor_source.gltf");
    let pine_source = gv_assets::gltf_file::read_gltf_file(&pine_path)
        .map_err(|error| format!("{}: {error}; fetch the pine_tree_01 model from Poly Haven", pine_path.display()))?;
    let mut pine_mesh =
        gv_assets::gltf_mesh::import_gltf(&pine_source).map_err(|error| format!("{}: {error}", pine_path.display()))?;
    // The deterministic Poly Haven cook retains twig leaves as the third section.
    let pine_twig_section = pine_mesh.sections.get_mut(2).ok_or("pine cook is missing its twig material section")?;
    pine_twig_section.alpha_mode = gv_assets::mesh::AlphaMode::Mask;
    let pine_alpha_path = asset_root.join("trees/pine_tree_01/textures/pine_tree_01_twig_alpha_1k.png");
    let pine_alpha = texture(&pine_alpha_path, false)?;
    apply_external_alpha(&mut pine_mesh, &pine_alpha)?;
    let pine_ground_offset = pine_mesh.vertices.iter().map(|vertex| vertex.position.y).fold(f32::INFINITY, f32::min);
    if !pine_ground_offset.is_finite() {
        return Err("pine impostor source has invalid vertical bounds".into());
    }
    for vertex in &mut pine_mesh.vertices {
        vertex.position.y -= pine_ground_offset;
    }
    let pine_source_triangles = pine_mesh.indices.len() / 3;
    let mut visible_pine_instances: Vec<(f32, MeshInstance)> = far_instances
        .iter()
        .copied()
        .filter_map(|instance| {
            let relative = Vec3::from_array(instance.position) - camera_eye;
            let depth = relative.dot(view_forward);
            let horizontal = relative.dot(view_right);
            let vertical = relative.dot(view_up);
            let half_height = depth * tan_half_vertical;
            let half_width = half_height * aspect;
            (depth > 0.0 && horizontal.abs() <= half_width && vertical.abs() <= half_height)
                .then_some((depth, instance))
        })
        .collect();
    visible_pine_instances.sort_by(|(left_depth, _), (right_depth, _)| left_depth.total_cmp(right_depth));
    visible_pine_instances.truncate(128);
    let near_pine_instances: Vec<MeshInstance> =
        visible_pine_instances.into_iter().map(|(_, instance)| instance).collect();
    let far_pine_instances: Vec<MeshInstance> = far_instances
        .into_iter()
        .filter(|instance| !near_pine_instances.iter().any(|near| near.position == instance.position))
        .collect();
    let near_pine_forest = instanced_model_sections(
        &renderer.gpu,
        &pine_mesh,
        &near_pine_instances,
        FoliageWind { direction_xz: [0.6, 0.8], strength: 0.18, time_seconds: 1.2 },
    )?;
    let impostor_size = [256, 768];
    const IMPOSTOR_VIEWS: usize = 8;
    let mut billboard_groups: [Vec<MeshInstance>; IMPOSTOR_VIEWS] = std::array::from_fn(|_| Vec::new());
    for instance in &far_pine_instances {
        let source_yaw = glam::Quat::from_array(instance.rotation).to_euler(glam::EulerRot::YXZ).0;
        let direction = camera_eye - Vec3::from_array(instance.position);
        let billboard_yaw = direction.x.atan2(direction.z);
        let relative_yaw = (billboard_yaw - source_yaw).rem_euclid(std::f32::consts::TAU);
        let view = ((relative_yaw / std::f32::consts::TAU * IMPOSTOR_VIEWS as f32).round() as usize) % IMPOSTOR_VIEWS;
        billboard_groups[view]
            .push(MeshInstance { rotation: glam::Quat::from_rotation_y(billboard_yaw).to_array(), ..*instance });
    }
    let mut pine_forest = Vec::with_capacity(IMPOSTOR_VIEWS);
    for (view, billboard_instances) in billboard_groups.into_iter().enumerate() {
        let azimuth = view as f32 * std::f32::consts::TAU / IMPOSTOR_VIEWS as f32;
        let (pine_impostor, pine_bounds) =
            bake_tree_impostor(&pine_mesh, impostor_size[0], impostor_size[1], azimuth, [1.25, 1.8, 1.25])?;
        let vertices = [
            InstanceVertex {
                position: [pine_bounds[0], pine_bounds[1], 0.],
                normal: [0., 0., 1.],
                color: [1.; 4],
                uv: [0., 1.],
            },
            InstanceVertex {
                position: [pine_bounds[2], pine_bounds[1], 0.],
                normal: [0., 0., 1.],
                color: [1.; 4],
                uv: [1., 1.],
            },
            InstanceVertex {
                position: [pine_bounds[2], pine_bounds[3], 0.],
                normal: [0., 0., 1.],
                color: [1.; 4],
                uv: [1., 0.],
            },
            InstanceVertex {
                position: [pine_bounds[0], pine_bounds[3], 0.],
                normal: [0., 0., 1.],
                color: [1.; 4],
                uv: [0., 0.],
            },
        ];
        let mut billboard = InstancedMesh::new(
            &renderer.gpu,
            &vertices,
            &[0, 1, 2, 0, 2, 3],
            billboard_instances.len().max(1) as u32,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )?;
        billboard.upload(&renderer.gpu.queue, &billboard_instances)?;
        billboard.set_texture(&renderer.gpu, impostor_size[0], impostor_size[1], &pine_impostor, 0.08)?;
        pine_forest.push(billboard);
    }
    let pine_triangles_each = 2;
    let near_pine_triangles_each = pine_source_triangles;
    let near_fir_triangles_each = fir_mesh.indices.len() / 3;
    let near_fir_forest = instanced_model_sections(
        &renderer.gpu,
        &fir_mesh,
        &near_fir_instances,
        FoliageWind { direction_xz: [0.8, 0.6], strength: 0.22, time_seconds: 1.2 },
    )?;
    let mut broadleaf_instances: Vec<MeshInstance> = instances
        .iter()
        .step_by(4)
        .enumerate()
        .map(|(index, instance)| MeshInstance {
            position: instance.position,
            scale: 4.5 + (index % 3) as f32 * 0.75,
            rotation: instance.rotation,
        })
        .collect();
    broadleaf_instances.sort_by(|left, right| {
        Vec3::from_array(left.position)
            .distance_squared(camera_eye)
            .total_cmp(&Vec3::from_array(right.position).distance_squared(camera_eye))
    });
    let near_broadleaf_instances: Vec<MeshInstance> =
        broadleaf_instances.drain(..24.min(broadleaf_instances.len())).collect();
    let far_broadleaf_instances = broadleaf_instances;
    let broadleaf_near_path = asset_root.join("trees/island_tree_02/island_tree_02_lod_near.gltf");
    let broadleaf_near_source = gv_assets::gltf_file::read_gltf_file(&broadleaf_near_path).map_err(|error| {
        format!(
            "{}: {error}; run the near island-tree cook command in docs/ISLAND_BENCHMARK.md",
            broadleaf_near_path.display()
        )
    })?;
    let mut broadleaf_near_mesh = gv_assets::gltf_mesh::import_gltf(&broadleaf_near_source)
        .map_err(|error| format!("{}: {error}", broadleaf_near_path.display()))?;
    let broadleaf_leaves =
        broadleaf_near_mesh.sections.get_mut(1).ok_or("broadleaf cook is missing its leaf section")?;
    broadleaf_leaves.alpha_mode = gv_assets::mesh::AlphaMode::Mask;
    let near_broadleaf_triangles_each = broadleaf_near_mesh.indices.len() / 3;
    let near_broadleaf_forest = instanced_model_sections(
        &renderer.gpu,
        &broadleaf_near_mesh,
        &near_broadleaf_instances,
        FoliageWind { direction_xz: [0.4, 0.9], strength: 0.12, time_seconds: 1.2 },
    )?;
    let broadleaf_impostor_size = [256, 768];
    let mut broadleaf_forest = Vec::with_capacity(IMPOSTOR_VIEWS);
    for (view, source_yaw) in
        (0..IMPOSTOR_VIEWS).map(|view| (view, view as f32 * std::f32::consts::TAU / IMPOSTOR_VIEWS as f32))
    {
        let (impostor_rgba, bounds) = bake_tree_impostor(
            &broadleaf_near_mesh,
            broadleaf_impostor_size[0],
            broadleaf_impostor_size[1],
            source_yaw,
            [1.25, 1.8, 1.25],
        )?;
        let mut billboard_instances = Vec::new();
        for instance in &far_broadleaf_instances {
            let instance_yaw = glam::Quat::from_array(instance.rotation).to_euler(glam::EulerRot::YXZ).0;
            let direction = camera_eye - Vec3::from_array(instance.position);
            let billboard_yaw = direction.x.atan2(direction.z);
            let relative_yaw = (billboard_yaw - instance_yaw).rem_euclid(std::f32::consts::TAU);
            let selected =
                ((relative_yaw / std::f32::consts::TAU * IMPOSTOR_VIEWS as f32).round() as usize) % IMPOSTOR_VIEWS;
            if selected == view {
                billboard_instances.push(MeshInstance {
                    rotation: glam::Quat::from_rotation_y(billboard_yaw).to_array(),
                    ..*instance
                });
            }
        }
        let vertices = [
            InstanceVertex { position: [bounds[0], bounds[1], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [0., 1.] },
            InstanceVertex { position: [bounds[2], bounds[1], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [1., 1.] },
            InstanceVertex { position: [bounds[2], bounds[3], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [1., 0.] },
            InstanceVertex { position: [bounds[0], bounds[3], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [0., 0.] },
        ];
        let mut billboard = InstancedMesh::new(
            &renderer.gpu,
            &vertices,
            &[0, 1, 2, 0, 2, 3],
            billboard_instances.len().max(1) as u32,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )?;
        billboard.upload(&renderer.gpu.queue, &billboard_instances)?;
        billboard.set_texture(
            &renderer.gpu,
            broadleaf_impostor_size[0],
            broadleaf_impostor_size[1],
            &impostor_rgba,
            0.08,
        )?;
        broadleaf_forest.push(billboard);
    }
    let broadleaf_far_triangles_each = 2;
    let mut rock_instances = Vec::new();
    let mut rock_random = 0xa317_45c9_u32;
    for _ in 0..320 {
        rock_random ^= rock_random << 13;
        rock_random ^= rock_random >> 17;
        rock_random ^= rock_random << 5;
        let angle = (rock_random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        rock_random ^= rock_random << 13;
        rock_random ^= rock_random >> 17;
        rock_random ^= rock_random << 5;
        let radius = 18.0 + ((rock_random & 0xffff) as f32 / 65535.0) * 15.0;
        let x = angle.cos() * radius;
        let z = angle.sin() * radius;
        let surface = island::surface(f64::from(x), f64::from(z));
        if surface.mask == 0.0 || landscape_height(x, z) < -5.8 {
            continue;
        }
        rock_random ^= rock_random << 13;
        rock_random ^= rock_random >> 17;
        rock_random ^= rock_random << 5;
        let scale = 9.0 + ((rock_random & 0xffff) as f32 / 65535.0) * 7.0;
        rock_instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(angle * 1.7).to_array(),
        });
    }
    let camera_forward_xz = Vec3::new(view_forward.x, 0.0, view_forward.z).normalize_or_zero();
    let camera_right_xz = Vec3::new(view_right.x, 0.0, view_right.z).normalize_or_zero();
    for (index, (distance, lateral)) in
        [(110.0, -70.0), (145.0, 65.0), (185.0, -105.0), (230.0, 90.0), (275.0, -145.0), (315.0, 120.0)]
            .into_iter()
            .enumerate()
    {
        let point = camera_eye + camera_forward_xz * distance + camera_right_xz * lateral;
        let x = point.x / WORLD_SCALE;
        let z = point.z / WORLD_SCALE;
        let surface = island::surface(f64::from(x), f64::from(z));
        let height = landscape_height(x, z);
        if surface.mask == 0.0 || x.hypot(z) > 34.0 || height < -5.8 {
            continue;
        }
        rock_instances.push(MeshInstance {
            position: [point.x, height * WORLD_SCALE, point.z],
            scale: 11.0 + index as f32,
            rotation: glam::Quat::from_rotation_y(index as f32 * 1.71).to_array(),
        });
    }
    let mut visible_rock_instances: Vec<(f32, MeshInstance)> = rock_instances
        .into_iter()
        .filter_map(|instance| {
            let relative = Vec3::from_array(instance.position) - camera_eye;
            let depth = relative.dot(view_forward);
            let horizontal = relative.dot(view_right);
            let vertical = relative.dot(view_up);
            let half_height = depth * tan_half_vertical + instance.scale;
            let half_width = half_height * aspect;
            (depth > 0.0 && horizontal.abs() <= half_width && vertical.abs() <= half_height)
                .then_some((relative.length_squared(), instance))
        })
        .collect();
    visible_rock_instances.sort_by(|(left_distance, _), (right_distance, _)| left_distance.total_cmp(right_distance));
    visible_rock_instances.truncate(200);
    let rock_instances: Vec<MeshInstance> = visible_rock_instances.into_iter().map(|(_, instance)| instance).collect();
    let rock_path = asset_root.join("rocks/boulder_01/boulder_01_1k.gltf");
    let rock_source = gv_assets::gltf_file::read_gltf_file(&rock_path)
        .map_err(|error| format!("{}: {error}; fetch boulder_01 and optimize it", rock_path.display()))?;
    let rock_mesh =
        gv_assets::gltf_mesh::import_gltf(&rock_source).map_err(|error| format!("{}: {error}", rock_path.display()))?;
    let rock_triangles_each = rock_mesh.indices.len() / 3;
    let rocks = instanced_model_sections(
        &renderer.gpu,
        &rock_mesh,
        &rock_instances,
        FoliageWind { direction_xz: [0.0, 1.0], strength: 0.0, time_seconds: 0.0 },
    )?;
    let cliff_path = asset_root.join("cliffs/namaqualand_cliff_02/namaqualand_cliff_02_1k.gltf");
    let cliff_source = gv_assets::gltf_file::read_gltf_file(&cliff_path)
        .map_err(|error| format!("{}: {error}; fetch namaqualand_cliff_02", cliff_path.display()))?;
    let mut cliff_mesh = gv_assets::gltf_mesh::import_gltf(&cliff_source)
        .map_err(|error| format!("{}: {error}", cliff_path.display()))?;
    let cliff_ground_offset = cliff_mesh.vertices.iter().map(|vertex| vertex.position.y).fold(f32::INFINITY, f32::min);
    if !cliff_ground_offset.is_finite() {
        return Err("Poly Haven coastal cliff has invalid vertical bounds".into());
    }
    for vertex in &mut cliff_mesh.vertices {
        vertex.position.y -= cliff_ground_offset;
    }
    let cliff_triangles_each = cliff_mesh.indices.len() / 3;
    let mut cliff_instances = Vec::new();
    for (theta, radius, scale) in [
        (-1.16_f32, 38.0, 5.2),
        (-1.01, 37.3, 3.6),
        (-0.86, 38.4, 4.8),
        (-0.72, 37.1, 3.4),
        (-0.55, 38.1, 5.4),
        (-0.42, 37.4, 4.0),
        (-0.27, 38.5, 3.8),
        (-0.12, 37.6, 5.0),
        (0.04, 38.2, 3.6),
        (0.19, 37.2, 4.6),
    ] {
        let x = radius * theta.cos();
        let z = radius * theta.sin();
        let surface = island::surface(f64::from(x), f64::from(z));
        if surface.mask == 0.0 || landscape_height(x, z) < -5.8 {
            continue;
        }
        cliff_instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(theta + std::f32::consts::FRAC_PI_2).to_array(),
        });
    }
    let coastal_cliffs = instanced_model_sections(
        &renderer.gpu,
        &cliff_mesh,
        &cliff_instances,
        FoliageWind { direction_xz: [0.0, 1.0], strength: 0.0, time_seconds: 0.0 },
    )?;
    let mut grass_instances = Vec::new();
    let mut grass_random = 0xd13a_24ef_u32;
    for _ in 0..45000 {
        grass_random ^= grass_random << 13;
        grass_random ^= grass_random >> 17;
        grass_random ^= grass_random << 5;
        let x = (grass_random & 0xffff) as f32 / 65535.0 * 64.0 - 32.0;
        grass_random ^= grass_random << 13;
        grass_random ^= grass_random >> 17;
        grass_random ^= grass_random << 5;
        let z = (grass_random & 0xffff) as f32 / 65535.0 * 64.0 - 32.0;
        let surface = island::surface(f64::from(x), f64::from(z));
        if x.hypot(z) < 8.0 || x.hypot(z) > 29.5 || surface.mask == 0.0 || surface.normal_y < 0.86 {
            continue;
        }
        grass_random ^= grass_random << 13;
        grass_random ^= grass_random >> 17;
        grass_random ^= grass_random << 5;
        let yaw = (grass_random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        let scale = 4.0 + ((grass_random >> 16) & 0xffff) as f32 / 65535.0 * 3.0;
        grass_instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(yaw).to_array(),
        });
    }
    let (
        near_grass_forest,
        far_grass_forest,
        near_grass_instances,
        far_grass_instances,
        near_grass_triangles_each,
        far_grass_triangles_each,
    ) = island_foliage::grass_lods(&renderer.gpu, &asset_root, &grass_instances, camera_eye)?;
    let flower_path = asset_root.join("plants/celandine_01/celandine_01_2k.gltf");
    let flower_source = gv_assets::gltf_file::read_gltf_file(&flower_path)
        .map_err(|error| format!("{}: {error}; fetch celandine_01", flower_path.display()))?;
    let mut flower_mesh = gv_assets::gltf_mesh::import_gltf(&flower_source)
        .map_err(|error| format!("{}: {error}", flower_path.display()))?;
    let flower_alpha_path = asset_root.join("plants/celandine_01/textures/celandine_01_alpha_2k.png");
    let flower_alpha = texture(&flower_alpha_path, false)?;
    apply_external_alpha(&mut flower_mesh, &flower_alpha)?;
    let flower_triangles_each = flower_mesh.indices.len() / 3;
    let flower_instances: Vec<MeshInstance> = grass_instances
        .iter()
        .filter(|instance| {
            let x = instance.position[0] / WORLD_SCALE;
            let z = instance.position[2] / WORLD_SCALE;
            (-27.0..-17.0).contains(&x) && (8.0..21.0).contains(&z)
        })
        .step_by(8)
        .enumerate()
        .map(|(index, instance)| MeshInstance {
            position: instance.position,
            scale: 2.5 + (index % 4) as f32 * 0.4,
            rotation: instance.rotation,
        })
        .collect();
    let flowers = instanced_model_sections(
        &renderer.gpu,
        &flower_mesh,
        &flower_instances,
        FoliageWind { direction_xz: [0.5, 0.8], strength: 0.12, time_seconds: 1.2 },
    )?;
    let fern_path = asset_root.join("plants/fern_02/fern_02_2k.gltf");
    let fern_source = gv_assets::gltf_file::read_gltf_file(&fern_path)
        .map_err(|error| format!("{}: {error}; fetch fern_02", fern_path.display()))?;
    let mut fern_mesh =
        gv_assets::gltf_mesh::import_gltf(&fern_source).map_err(|error| format!("{}: {error}", fern_path.display()))?;
    let fern_alpha_path = asset_root.join("plants/fern_02/textures/fern_02_alpha_2k.png");
    let fern_alpha = texture(&fern_alpha_path, false)?;
    apply_external_alpha(&mut fern_mesh, &fern_alpha)?;
    let fern_triangles_each = fern_mesh.indices.len() / 3;
    let fern_instances: Vec<MeshInstance> = grass_instances
        .iter()
        .filter(|instance| {
            let x = instance.position[0] / WORLD_SCALE;
            let z = instance.position[2] / WORLD_SCALE;
            (-30.0..-18.0).contains(&x) && (9.0..24.0).contains(&z)
        })
        .step_by(12)
        .enumerate()
        .map(|(index, instance)| MeshInstance {
            position: instance.position,
            scale: 1.8 + (index % 5) as f32 * 0.35,
            rotation: instance.rotation,
        })
        .collect();
    let ferns = instanced_model_sections(
        &renderer.gpu,
        &fern_mesh,
        &fern_instances,
        FoliageWind { direction_xz: [0.4, 0.7], strength: 0.1, time_seconds: 1.2 },
    )?;
    let shrub_path = asset_root.join("plants/shrub_02/shrub_02_2k.gltf");
    let shrub_source = gv_assets::gltf_file::read_gltf_file(&shrub_path)
        .map_err(|error| format!("{}: {error}; fetch shrub_02", shrub_path.display()))?;
    let mut shrub_mesh = gv_assets::gltf_mesh::import_gltf(&shrub_source)
        .map_err(|error| format!("{}: {error}", shrub_path.display()))?;
    let shrub_alpha_path = asset_root.join("plants/shrub_02/textures/shrub_02_alpha_2k.png");
    let shrub_alpha = texture(&shrub_alpha_path, false)?;
    apply_external_alpha(&mut shrub_mesh, &shrub_alpha)?;
    let shrub_triangles_each = shrub_mesh.indices.len() / 3;
    let shrub_instances: Vec<MeshInstance> = grass_instances
        .iter()
        .filter(|instance| {
            let x = instance.position[0] / WORLD_SCALE;
            let z = instance.position[2] / WORLD_SCALE;
            (-26.0..-15.0).contains(&x) && (11.0..25.0).contains(&z)
        })
        .step_by(20)
        .enumerate()
        .map(|(index, instance)| MeshInstance {
            position: instance.position,
            scale: 0.55 + (index % 4) as f32 * 0.15,
            rotation: instance.rotation,
        })
        .collect();
    let shrubs = instanced_model_sections(
        &renderer.gpu,
        &shrub_mesh,
        &shrub_instances,
        FoliageWind { direction_xz: [0.3, 0.8], strength: 0.08, time_seconds: 1.2 },
    )?;
    let mut grass02_instances = Vec::new();
    let mut grass02_random = 0x8b72_3e51_u32;
    for _ in 0..2600 {
        grass02_random ^= grass02_random << 13;
        grass02_random ^= grass02_random >> 17;
        grass02_random ^= grass02_random << 5;
        let x = (grass02_random & 0xffff) as f32 / 65535.0 * 64.0 - 32.0;
        grass02_random ^= grass02_random << 13;
        grass02_random ^= grass02_random >> 17;
        grass02_random ^= grass02_random << 5;
        let z = (grass02_random & 0xffff) as f32 / 65535.0 * 64.0 - 32.0;
        let surface = island::surface(f64::from(x), f64::from(z));
        if x > 12.0 || x.hypot(z) < 8.0 || x.hypot(z) > 29.5 || surface.mask == 0.0 || surface.normal_y < 0.86 {
            continue;
        }
        grass02_random ^= grass02_random << 13;
        grass02_random ^= grass02_random >> 17;
        grass02_random ^= grass02_random << 5;
        let yaw = (grass02_random & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
        let scale = 4.0 + ((grass02_random >> 16) & 0xffff) as f32 / 65535.0 * 2.0;
        grass02_instances.push(MeshInstance {
            position: [x * WORLD_SCALE, landscape_height(x, z) * WORLD_SCALE, z * WORLD_SCALE],
            scale,
            rotation: glam::Quat::from_rotation_y(yaw).to_array(),
        });
    }
    let grass02_path = asset_root.join("grass/grass_medium_02/grass_medium_02_1k.gltf");
    let grass02_source = gv_assets::gltf_file::read_gltf_file(&grass02_path)
        .map_err(|error| format!("{}: {error}; fetch grass_medium_02", grass02_path.display()))?;
    let mut grass02_mesh = gv_assets::gltf_mesh::import_gltf(&grass02_source)
        .map_err(|error| format!("{}: {error}", grass02_path.display()))?;
    let grass02_alpha_path = asset_root.join("grass/grass_medium_02/textures/grass_medium_02_alpha_1k.png");
    let grass02_alpha = texture(&grass02_alpha_path, false)?;
    apply_external_alpha(&mut grass02_mesh, &grass02_alpha)?;
    let grass02_triangles_each = grass02_mesh.indices.len() / 3;
    let grass02_forest = instanced_model_sections(
        &renderer.gpu,
        &grass02_mesh,
        &grass02_instances,
        FoliageWind { direction_xz: [0.4, 0.9], strength: 0.14, time_seconds: 1.2 },
    )?;
    let hero_tree_path = asset_root.join("trees/island_tree_02/island_tree_02_lod_hero.gltf");
    let hero_tree_source = gv_assets::gltf_file::read_gltf_file(&hero_tree_path).map_err(|error| {
        format!(
            "{}: {error}; run the island-tree hero cook command in docs/ISLAND_BENCHMARK.md",
            hero_tree_path.display()
        )
    })?;
    let mut tree_mesh = gv_assets::gltf_mesh::import_gltf(&hero_tree_source)
        .map_err(|error| format!("{}: {error}", hero_tree_path.display()))?;
    let tree_texture_root = asset_root.join("trees/island_tree_02/textures");
    let tree_diffuse_paths = [
        tree_texture_root.join("island_tree_02_diff_4k.jpg"),
        tree_texture_root.join("island_tree_02_leaves_diff_4k.png"),
        tree_texture_root.join("island_tree_02_branches_diff_4k.png"),
    ];
    for (section_index, diffuse_path) in tree_diffuse_paths.iter().enumerate() {
        let mut diffuse = texture(diffuse_path, true)?;
        if section_index != 1 {
            for pixel in diffuse.rgba.chunks_exact_mut(4) {
                pixel[0] = (f32::from(pixel[0]) * 0.82).min(255.0) as u8;
                pixel[1] = (f32::from(pixel[1]) * 0.66).min(255.0) as u8;
                pixel[2] = (f32::from(pixel[2]) * 0.48).min(255.0) as u8;
            }
        }
        let section = tree_mesh
            .sections
            .get_mut(section_index)
            .ok_or("Poly Haven island_tree_02 hero tree is missing a material section")?;
        section.base_color = Some(Arc::new(diffuse));
    }
    let tree_alpha_path = tree_texture_root.join("island_tree_02_leaves_alpha_4k.png");
    let tree_alpha = texture(&tree_alpha_path, false)?;
    apply_external_alpha(&mut tree_mesh, &tree_alpha)?;
    let tree_triangles = tree_mesh.indices.len() / 3;
    let camera_forward_xz = Vec3::new(view_forward.x, 0.0, view_forward.z).normalize_or_zero();
    let foreground_tree_xz =
        camera_eye + camera_forward_xz * 300.0 - Vec3::new(view_right.x, 0.0, view_right.z) * 280.0;
    let tree_origin = Vec3::new(
        foreground_tree_xz.x,
        landscape_height(foreground_tree_xz.x / WORLD_SCALE, foreground_tree_xz.z / WORLD_SCALE) * WORLD_SCALE,
        foreground_tree_xz.z,
    );
    let tree_rotation = glam::Quat::from_rotation_y(-0.35);
    let tree_scale = 100.0;
    let imported_tree_vertices: Vec<MeshVertex> = tree_mesh
        .vertices
        .iter()
        .map(|vertex| transform_imported_tree_vertex(vertex, tree_origin, tree_rotation, tree_scale))
        .collect();
    let ocean_source = {
        let mut ocean = water::IslandWater::at_level(0.0).ok_or("island ocean mesh generation failed")?;
        ocean.update(4.0).ok_or("island ocean update failed")?;
        ocean
    };
    let water_mesh = gv_terrain::water::WaterMesh {
        positions: ocean_source
            .vertices
            .iter()
            .map(|vertex| vertex.position.map(|position| position * WORLD_SCALE))
            .collect(),
        normals: ocean_source.vertices.iter().map(|vertex| vertex.normal).collect(),
        indices: ocean_source.indices.clone(),
    };
    let terrain_vertex_count = terrain_vertices.len();
    let mut vertices = terrain_vertices;
    let ocean_backdrop_offset = vertices.len() as u32;
    let ocean_extent = 100_000.0;
    let ocean_depth = -6.0 * WORLD_SCALE - 0.5;
    for position in [
        [-ocean_extent, ocean_depth, -ocean_extent],
        [ocean_extent, ocean_depth, -ocean_extent],
        [ocean_extent, ocean_depth, ocean_extent],
        [-ocean_extent, ocean_depth, ocean_extent],
    ] {
        vertices.push(MeshVertex {
            position,
            normal: Vec3::Y.to_array(),
            material: [0.015, 0.07, 0.18, 0.0],
            uv: [position[0] * 0.0002, position[2] * 0.0002],
            alpha: [1.0, 0.0],
            double_sided: 1,
            pbr: [0.02, 0.28],
            emissive: [0.0, 0.008, 0.035],
            map_factors: [1.0, 0.0],
            ..bytemuck::Zeroable::zeroed()
        });
    }
    let tree_vertex_offset = vertices.len() as u32;
    vertices.extend(imported_tree_vertices);
    let mut indices = terrain_indices;
    let terrain_end = indices.len() as u32;
    indices.extend(rock_indices);
    let rock_end = indices.len() as u32;
    indices.extend(cliff_indices);
    let cliff_end = indices.len() as u32;
    indices.extend(beach_indices);
    let beach_end = indices.len() as u32;
    indices.extend([
        ocean_backdrop_offset,
        ocean_backdrop_offset + 2,
        ocean_backdrop_offset + 1,
        ocean_backdrop_offset,
        ocean_backdrop_offset + 3,
        ocean_backdrop_offset + 2,
    ]);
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
            indices: terrain_end..rock_end,
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: Some(slope_color),
            normal_map: Some(slope_normal),
            metallic_roughness: Some(slope_mr),
            emissive: None,
            ambient_occlusion: Some(slope_ao),
        },
        MeshDraw {
            indices: rock_end..cliff_end,
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: Some(cliff_color),
            normal_map: Some(cliff_normal),
            metallic_roughness: Some(cliff_mr),
            emissive: None,
            ambient_occlusion: Some(cliff_ao),
        },
        MeshDraw {
            indices: cliff_end..beach_end,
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
            alpha_mode: if section.alpha_mode == gv_assets::mesh::AlphaMode::Blend {
                gv_assets::mesh::AlphaMode::Mask
            } else {
                section.alpha_mode
            },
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
    let water_id = renderer.add_water(&water_mesh, [0.025, 0.14, 0.22, 0.98], 3.0)?;
    renderer.set_water_absorption(water_id, Some([0.018, 0.008, 0.003]))?;
    let shoreline_depths = water_mesh
        .shoreline_depths(DVec3::ZERO, |x, z| {
            let x = x as f32 / WORLD_SCALE;
            let z = z as f32 / WORLD_SCALE;
            let ground = if x.abs() <= 40.0 && z.abs() <= 40.0 { landscape_height(x, z) * WORLD_SCALE } else { -75.0 };
            Some(f64::from(ground))
        })
        .ok_or("island shoreline depth sampling failed")?;
    let water_surface = renderer.water_surface(water_id).ok_or("island water surface registration failed")?;
    water_surface.set_shoreline_depths(&renderer.gpu.queue, &shoreline_depths, 2.5)?;
    let foam: Vec<f32> = shoreline_depths.iter().map(|depth| 0.4 * (1.0 - depth / 2.5).clamp(0.0, 1.0)).collect();
    water_surface.set_foam_mask(&renderer.gpu.queue, &foam)?;
    water_surface.set_reflections(
        &renderer.gpu.queue,
        Some(WaterReflectionConfig { strength: 0.3, ..WaterReflectionConfig::default() }),
    )?;
    renderer.set_environment_time(4.0)?;

    let eye = camera_eye;
    let target = camera_target;
    let camera = Camera {
        view: Mat4::look_at_rh(eye, target, Vec3::Y),
        projection: Mat4::perspective_rh(1.2, width as f32 / height as f32, 1.0, 60_000.0),
        position: eye,
    };
    renderer.set_temporal_aa(Some(TemporalConfig::default()))?;
    let mut foliage: Vec<&InstancedMesh> = rocks.iter().chain(coastal_cliffs.iter()).collect();
    foliage.extend(near_grass_forest.iter());
    foliage.extend(far_grass_forest.iter());
    foliage.extend(flowers.iter());
    foliage.extend(ferns.iter());
    foliage.extend(shrubs.iter());
    foliage.extend(grass02_forest.iter());
    foliage.extend(pine_forest.iter());
    foliage.extend(near_pine_forest.iter());
    foliage.extend(near_fir_forest.iter());
    foliage.extend(near_broadleaf_forest.iter());
    foliage.extend(broadleaf_forest.iter());
    for _ in 0..8 {
        let mut frame = renderer.frame(&view);
        frame.set_foliage(foliage.iter().copied())?;
        frame.begin_frame(camera)?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
    }
    renderer.gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;

    let tight_bytes_per_row = width * 4;
    let row_alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let bytes_per_row = tight_bytes_per_row.div_ceil(row_alignment) * row_alignment;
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
    let padded_pixels = readback.slice(..).get_mapped_range()?;
    let mut pixels = Vec::with_capacity((tight_bytes_per_row * height) as usize);
    for row in padded_pixels.chunks_exact(bytes_per_row as usize) {
        pixels.extend_from_slice(&row[..tight_bytes_per_row as usize]);
    }
    drop(padded_pixels);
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
    println!(
        "{{\"scene\":\"G-VISION Island Benchmark\",\"adapter\":\"{}\",\"resolution\":[{width},{height}],\"terrain_scale_meters\":1000,\"terrain_vertices\":{terrain_vertex_count},\"terrain_triangles\":{},\"rock_slope_triangles\":{},\"cliff_triangles\":{},\"reference_vertices\":{reference_terrain_vertex_count},\"reference_positions\":{reference_terrain_position_count},\"reference_triangles\":{},\"voxel_probe_triangles\":{voxel_triangles},\"voxel_probe_chunks\":{},\"polyhaven_fir_instances\":{},\"polyhaven_fir_triangles_each\":{fir_triangles_each},\"polyhaven_fir_near_instances\":{},\"polyhaven_fir_near_triangles_each\":{near_fir_triangles_each},\"polyhaven_fir_far_instances\":0,\"polyhaven_fir_far_triangles_each\":0,\"polyhaven_pine_instances\":{},\"polyhaven_pine_near_instances\":{},\"polyhaven_pine_near_triangles_each\":{near_pine_triangles_each},\"polyhaven_pine_far_instances\":{},\"polyhaven_pine_far_triangles_each\":{pine_triangles_each},\"polyhaven_pine_source_triangles\":{pine_source_triangles},\"polyhaven_rocks\":{},\"polyhaven_rock_triangles_each\":{rock_triangles_each},\"polyhaven_coastal_cliffs\":{},\"polyhaven_cliff_triangles_each\":{cliff_triangles_each},\"polyhaven_grass_01_instances\":{},\"polyhaven_grass_01_near_instances\":{},\"polyhaven_grass_01_near_triangles_each\":{near_grass_triangles_each},\"polyhaven_grass_01_far_instances\":{},\"polyhaven_grass_01_far_triangles_each\":{far_grass_triangles_each},\"polyhaven_celandine_instances\":{},\"polyhaven_celandine_triangles_each\":{flower_triangles_each},\"polyhaven_fern_02_instances\":{},\"polyhaven_fern_02_triangles_each\":{fern_triangles_each},\"polyhaven_shrub_02_instances\":{},\"polyhaven_shrub_02_triangles_each\":{shrub_triangles_each},\"polyhaven_grass_02_instances\":{},\"polyhaven_grass_02_triangles_each\":{grass02_triangles_each},\"polyhaven_island_trees\":1,\"polyhaven_tree_triangles\":{tree_triangles},\"polyhaven_broadleaf_instances\":{},\"polyhaven_broadleaf_near_instances\":{},\"polyhaven_broadleaf_near_triangles_each\":{near_broadleaf_triangles_each},\"polyhaven_broadleaf_far_instances\":{},\"polyhaven_broadleaf_far_triangles_each\":{broadleaf_far_triangles_each},\"fog_density\":{fog_density},\"asset\":\"Poly Haven fir_tree_01, pine_tree_01, grass_medium_01, grass_medium_02, celandine_01, fern_02, shrub_02, boulder_01, namaqualand_cliff_02, island_tree_02; grass_ground, forest_ground_04, rock_face_03, coast sand + Kloofendal 48d partly cloudy sky\",\"output\":\"{}\"}}",
        renderer.gpu.adapter_name(),
        beach_end as usize / 3,
        (rock_end - terrain_end) as usize / 3,
        (cliff_end - rock_end) as usize / 3,
        reference_island.indices.len() / 3,
        voxel.chunks.len(),
        near_fir_instances.len(),
        near_fir_instances.len(),
        far_pine_instances.len() + near_pine_instances.len(),
        near_pine_instances.len(),
        far_pine_instances.len(),
        rock_instances.len(),
        cliff_instances.len(),
        grass_instances.len(), near_grass_instances, far_grass_instances,
        flower_instances.len(),
        fern_instances.len(),
        shrub_instances.len(),
        grass02_instances.len(),
        near_broadleaf_instances.len() + far_broadleaf_instances.len(),
        near_broadleaf_instances.len(),
        far_broadleaf_instances.len(),
        output_path.display()
    );
    Ok(())
}
