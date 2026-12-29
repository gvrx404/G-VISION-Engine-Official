//! Integrated partition streaming, native collision and forward rendering smoke benchmark.
use glam::{DVec2, DVec3, Mat4, UVec2, Vec3};
use gv_ecs::{Transform, World};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    partition_scene::{PartitionScene, PartitionTerrainLod},
    AmbientOcclusionConfig, BloomConfig, ForwardRenderer, GpuContext, ReflectionConfig, TemporalConfig,
};
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_entities::MeshAsset,
    partition_stream::PartitionStream,
    partition_terrain::PartitionTerrain,
    physics::{Physics, WorldPhysics},
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::*;

#[path = "world_support/process_memory.rs"]
mod process_memory;
use process_memory::resident_bytes;

struct BenchmarkOptions {
    mesh_cache_budget: Option<usize>,
    mesh_gpu_texture_cache_budget: Option<usize>,
    decode_staging_budget: Option<usize>,
    mesh_upload_byte_budget: Option<usize>,
    instance_scratch_budget: Option<usize>,
    mesh_variants: usize,
    route_regions: usize,
    water_surfaces: usize,
    background_decode: bool,
    all_screen_effects: bool,
    renderer_payload_budget_bytes: Option<u64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut mesh_cache_budget = None;
    let mut mesh_gpu_texture_cache_budget = None;
    let mut decode_staging_budget = None;
    let mut mesh_upload_byte_budget = None;
    let mut instance_scratch_budget = None;
    let mut mesh_variants = 1usize;
    let mut route_regions = 4usize;
    let mut water_surfaces = 0usize;
    let mut background_decode = false;
    let mut all_screen_effects = false;
    let mut renderer_payload_budget_bytes = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mesh-cache-budget" => {
                let bytes = args.next().ok_or("--mesh-cache-budget requires BYTES")?;
                mesh_cache_budget = Some(bytes.parse::<usize>()?);
            }
            "--mesh-gpu-texture-cache-budget" => {
                let bytes = args.next().ok_or("--mesh-gpu-texture-cache-budget requires BYTES")?;
                mesh_gpu_texture_cache_budget = Some(bytes.parse::<usize>()?);
            }
            "--decode-staging-budget" => {
                let bytes = args.next().ok_or("--decode-staging-budget requires BYTES")?;
                decode_staging_budget = Some(bytes.parse::<usize>()?);
            }
            "--mesh-upload-byte-budget" => {
                let bytes = args.next().ok_or("--mesh-upload-byte-budget requires BYTES")?;
                mesh_upload_byte_budget = Some(bytes.parse::<usize>()?);
            }
            "--instance-scratch-budget" => {
                let bytes = args.next().ok_or("--instance-scratch-budget requires BYTES")?;
                instance_scratch_budget = Some(bytes.parse::<usize>()?);
            }
            "--mesh-variants" => {
                mesh_variants = args.next().ok_or("--mesh-variants requires COUNT")?.parse::<usize>()?.clamp(1, 16);
            }
            "--route-regions" => {
                route_regions = args.next().ok_or("--route-regions requires COUNT")?.parse::<usize>()?.clamp(2, 32);
            }
            "--water-surfaces" => {
                water_surfaces = args.next().ok_or("--water-surfaces requires COUNT")?.parse::<usize>()?.clamp(0, 32);
            }
            "--background-decode" => background_decode = true,
            "--all-screen-effects" => all_screen_effects = true,
            "--renderer-payload-budget" => {
                let bytes = args.next().ok_or("--renderer-payload-budget requires BYTES")?;
                renderer_payload_budget_bytes = Some(bytes.parse::<u64>()?);
            }
            _ => {
                return Err("usage: integrated_world_benchmark [--mesh-cache-budget BYTES] [--mesh-gpu-texture-cache-budget BYTES] [--decode-staging-budget BYTES] [--mesh-upload-byte-budget BYTES] [--instance-scratch-budget BYTES] [--mesh-variants COUNT] [--route-regions COUNT] [--water-surfaces COUNT] [--background-decode] [--all-screen-effects] [--renderer-payload-budget BYTES]".into())
            }
        }
    }
    background_decode |= decode_staging_budget.is_some() || mesh_upload_byte_budget.is_some();
    let path = std::env::temp_dir().join(format!(
        "gv-integrated-{}-{}.gvs",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let options = BenchmarkOptions {
        mesh_cache_budget,
        mesh_gpu_texture_cache_budget,
        decode_staging_budget,
        mesh_upload_byte_budget,
        instance_scratch_budget,
        mesh_variants,
        route_regions,
        water_surfaces,
        background_decode,
        all_screen_effects,
        renderer_payload_budget_bytes,
    };
    let result = run(&path, options);
    let _ = std::fs::remove_file(path);
    result
}

fn run(path: &std::path::Path, options: BenchmarkOptions) -> Result<(), Box<dyn std::error::Error>> {
    let BenchmarkOptions {
        mesh_cache_budget,
        mesh_gpu_texture_cache_budget,
        decode_staging_budget,
        mesh_upload_byte_budget,
        instance_scratch_budget,
        mesh_variants,
        route_regions,
        water_surfaces,
        background_decode,
        all_screen_effects,
        renderer_payload_budget_bytes,
    } = options;
    let mesh_bytes = include_bytes!("../../../assets/meshes/CheckerPanel.gltf").to_vec();
    let mut entries = BTreeMap::new();
    let mut cells = Vec::new();
    let mesh_asset_names: Vec<_> = (0..mesh_variants).map(|index| format!("benchmark_mesh_{index}.gltf")).collect();
    for name in &mesh_asset_names {
        entries.insert(name.clone(), mesh_bytes.clone());
    }
    for z in 0..route_regions {
        for x in 0..route_regions {
            let id = RegionId(IVec2Compat { x: x as i32, y: z as i32 });
            let mut region = TerrainRegion::new(id, UVec2::splat(17));
            for (i, h) in region.heights.iter_mut().enumerate() {
                let wx = x as i32 * 16 + (i % 17) as i32;
                let wz = z as i32 * 16 + (i / 17) as i32;
                *h = (wx as f32 * 0.1).sin() + (wz as f32 * 0.1).cos();
            }
            let name = format!("terrain_{x}_{z}");
            entries.insert(name.clone(), region_codec::encode(&region).ok_or("encode")?);
            let variant = (z * route_regions + x) % mesh_asset_names.len();
            cells.push((
                Cell { x: x as i32, z: z as i32 },
                CellManifest { assets: vec![name, mesh_asset_names[variant].clone()], ..Default::default() },
            ));
        }
    }
    std::fs::write(path, gv_assets::stream_pack::encode(&entries)?)?;
    drop(entries);
    let partition = WorldPartition::new(DVec2::ZERO, 16., cells).ok_or("partition")?;
    let mut stream = PartitionStream::new(partition, path.to_owned(), 2, 16, 1_000_000, 4096).ok_or("stream")?;
    let mut terrain = PartitionTerrain::new(17).ok_or("terrain")?;
    let mut physics = Physics::new().ok_or("physics")?;
    let mut bridge = WorldPhysics::new(DVec3::ZERO).ok_or("bridge")?;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let size = Extent3d { width: 256, height: 256, depth_or_array_layers: 1 };
    let output = gpu.device.create_texture(&TextureDescriptor {
        label: Some("integrated benchmark"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 256, 256)?;
    if all_screen_effects {
        let base_attachment_bytes = renderer.attachment_pool_bytes()?;
        renderer.set_attachment_budget(Some(base_attachment_bytes))?;
        if renderer.set_bloom(Some(BloomConfig::default())).is_ok()
            || renderer.attachment_pool_bytes()? != base_attachment_bytes
        {
            return Err("attachment budget did not reject and roll back bloom allocation".into());
        }
        renderer.set_attachment_budget(None)?;
        renderer.set_bloom(Some(BloomConfig::default()))?;
        renderer.set_ambient_occlusion(Some(AmbientOcclusionConfig::default()))?;
        renderer.set_screen_reflections(Some(ReflectionConfig::default()))?;
        renderer.set_temporal_aa(Some(TemporalConfig::default()))?;
        renderer.set_bloom(None)?;
        renderer.set_ambient_occlusion(None)?;
        renderer.set_screen_reflections(None)?;
        renderer.set_temporal_aa(None)?;
        renderer.set_bloom(Some(BloomConfig::default()))?;
        renderer.set_ambient_occlusion(Some(AmbientOcclusionConfig::default()))?;
        renderer.set_screen_reflections(Some(ReflectionConfig::default()))?;
        renderer.set_temporal_aa(Some(TemporalConfig::default()))?;
    }
    if let Some(budget) = renderer_payload_budget_bytes {
        renderer.set_tracked_gpu_payload_budget(Some(budget))?;
    }
    let mut active_water = HashMap::<RegionId, usize>::new();
    let mut free_water = Vec::with_capacity(water_surfaces);
    let hidden_water = gv_terrain::water::WaterMesh {
        positions: vec![[1_000_000., -100_000., 1_000_000.]; 3],
        normals: vec![[0., 1., 0.]; 3],
        indices: vec![0, 2, 1],
    };
    for _ in 0..water_surfaces {
        free_water.push(renderer.add_water(&hidden_water, [0.04, 0.12, 0.18, 0.8], 0.)?);
    }
    let mut water_activated = 0usize;
    let mut water_deactivated = 0usize;
    let mut peak_active_water = 0usize;
    let mut scene = PartitionScene::default();
    if let Some(budget) = mesh_cache_budget {
        scene.set_mesh_cache_budget(budget);
    }
    if let Some(budget) = mesh_gpu_texture_cache_budget {
        scene.set_mesh_cache_gpu_texture_budget(budget);
    }
    if background_decode {
        scene.enable_background_mesh_decoding(1, 2);
    }
    if let Some(budget) = decode_staging_budget {
        scene.set_background_mesh_staging_budget(budget);
    }
    if let Some(budget) = mesh_upload_byte_budget {
        scene.set_background_mesh_upload_byte_budget(budget);
    }
    if let Some(budget) = instance_scratch_budget {
        scene.set_scene_instance_scratch_budget(budget);
    }
    let mut world = World::new();
    let mut mesh_instances = 0;
    for z in 0..route_regions {
        for x in 0..route_regions {
            let entity = world.spawn();
            let _ = world.insert(
                entity,
                Transform {
                    translation: Vec3::new(x as f32 * 16. + 8., 0., z as f32 * 16. + 8.),
                    ..Default::default()
                },
            );
            let variant = (z * route_regions + x) % mesh_asset_names.len();
            let _ = world.insert(entity, MeshAsset(mesh_asset_names[variant].clone()));
            mesh_instances += 1;
        }
    }
    let excluded = HashSet::new();
    let lod = PartitionTerrainLod { first_distance: 20., max_stride: 4, skirt_depth: 1. };
    let mut samples = Vec::new();
    let mut stream_samples = Vec::new();
    let mut physics_samples = Vec::new();
    let mut scene_samples = Vec::new();
    let mut render_samples = Vec::new();
    let mut peak_rss = None::<u64>;
    let mut hits = 0;
    let mut installs = 0;
    let mut scene_rebuilds = 0;
    let mut scene_full_uploads = 0;
    let mut scene_full_upload_bytes = 0;
    let mut scene_partial_upload_bytes = 0;
    let mut scene_vertex_updates = 0;
    let mut scene_index_updates = 0;
    let mut scene_unchanged = 0;
    let mut mesh_uploads = 0;
    let mut peak_pending_mesh_decodes = 0;
    let mut peak_deferred_mesh_decodes = 0;
    let mut peak_stream_bytes = 0;
    let mut peak_stream_capacity_bytes = 0;
    let mut peak_stream_retained_evicted_bytes = 0;
    let mut peak_stream_retained_evicted_capacity_bytes = 0;
    let mut peak_stream_retired_metadata_capacity_bytes = 0;
    let mut peak_stream_manifest_bytes = 0;
    let mut peak_stream_accounted_bytes = 0;
    let mut peak_terrain_cache_bytes = 0;
    let mut peak_snapshot_bytes = 0;
    let mut peak_scene_cpu_bytes = 0;
    let mut peak_previous_scene_instances_bytes = 0;
    let mut peak_scene_instance_scratch_bytes = 0;
    let mut peak_active_asset_scratch_bytes = 0;
    let mut peak_asset_name_cache_bytes = 0;
    let mut peak_mesh_cache_bytes = 0;
    let mut peak_instance_cache_bytes = 0;
    let mut peak_mesh_gpu_buffer_bytes = 0u64;
    let mut peak_fallback_mesh_texture_bytes = 0u64;
    let mut peak_visibility_gpu_bytes = 0u64;
    let mut peak_visibility_cpu_bytes = 0usize;
    let mut peak_virtual_material_gpu_bytes = 0u64;
    let mut peak_virtual_material_cpu_bytes = 0usize;
    let mut peak_cached_mesh_gpu_texture_bytes = 0usize;
    let mut peak_screen_attachment_bytes = 0u64;
    let mut peak_sky_texture_bytes = 0u64;
    let mut peak_shadow_texture_bytes = 0u64;
    let mut peak_shadow_buffer_bytes = 0u64;
    let mut peak_shadow_cpu_buffer_bytes = 0usize;
    let mut peak_bloom_cpu_bytes = 0usize;
    let mut peak_water_geometry_buffer_bytes = 0u64;
    let mut peak_water_parameter_buffer_bytes = 0u64;
    let mut peak_clustered_light_gpu_bytes = 0u64;
    let mut peak_environment_gpu_bytes = 0u64;
    let mut peak_renderer_parameter_buffer_bytes = 0u64;
    let mut peak_tracked_gpu_bytes = 0u64;
    let mut peak_renderer_gpu_bytes = 0u64;
    let mut peak_renderer_cpu_bytes = 0usize;
    let mut peak_renderer_shader_source_bytes = 0usize;
    let mut peak_mesh_upload_payload_bytes = 0usize;
    let mut peak_decoded_mesh_staging_bytes = 0;
    let mut instance_cache_budget_bytes = 0;
    let mut terrain_cache_budget_bytes = 0;
    let mut scene_snapshot_budget_bytes = 0;
    let mut scene_instance_scratch_budget_bytes = 0;
    let mut decoded_mesh_staging_budget_bytes = None;
    let mut mesh_upload_payload_budget_bytes = None;
    let mut mesh_gpu_texture_cache_budget_bytes = None;
    let mut mesh_cache_evictions = 0;
    let mut instance_cache_evictions = 0;
    let mut terrain_cache_evictions = 0;
    let frame_count = route_regions * 20;
    for frame_index in 0..frame_count {
        let start = Instant::now();
        let x = (frame_index / 20) as f64 * 16. + 8.;
        let z = 8. + (frame_index % 20) as f64 * 2.;
        let camera_world = DVec3::new(x, 8., z);
        stream.update_camera(glam::DVec2::new(x, z), 1, 2, 8, 8).ok_or("stream update")?;
        let changes = terrain.sync(&stream, 4);
        for region in &changes.released {
            if let Some(surface) = active_water.remove(region) {
                renderer.water_surface(surface).ok_or("water surface disappeared")?.update_vertices(
                    &renderer.gpu.queue,
                    &hidden_water.positions,
                    &hidden_water.normals,
                )?;
                free_water.push(surface);
                water_deactivated += 1;
            }
        }
        for region in &changes.activated {
            let Some(surface) = free_water.pop() else {
                break;
            };
            let x = region.0.x as f32 * 16.;
            let z = region.0.y as f32 * 16.;
            let positions = [[x, 0., z], [x + 4., 0., z], [x, 0., z + 4.]];
            renderer.water_surface(surface).ok_or("water surface disappeared")?.update_vertices(
                &renderer.gpu.queue,
                &positions,
                &[[0., 1., 0.]; 3],
            )?;
            active_water.insert(*region, surface);
            water_activated += 1;
        }
        peak_active_water = peak_active_water.max(active_water.len());
        let stream_end = Instant::now();
        let physics_stats = bridge.update_partition(&terrain, &mut physics, &changes, 2);
        installs += physics_stats.installed;
        if physics_stats.failed != 0 {
            return Err("collision installation failed".into());
        }
        if physics.ray(Vec3::new(x as f32, 5., z as f32), -Vec3::Y * 10.).is_some() {
            hits += 1;
        }
        let physics_end = Instant::now();
        let scene_update = scene.sync_with_terrain_lod_hysteresis(
            &mut renderer,
            &stream,
            &world,
            &excluded,
            &terrain,
            DVec3::ZERO,
            camera_world,
            lod,
            0.1,
        )?;
        if !scene_update.rejected.is_empty() {
            return Err("scene rejected streamed assets".into());
        }
        scene_rebuilds += usize::from(scene_update.rebuilt);
        scene_full_uploads += usize::from(scene_update.full_upload);
        scene_full_upload_bytes += scene_update.full_upload_bytes;
        scene_partial_upload_bytes += scene_update.partial_upload_bytes;
        scene_vertex_updates += usize::from(scene_update.vertex_update);
        scene_index_updates += usize::from(scene_update.index_update);
        scene_unchanged += usize::from(!scene_update.rebuilt);
        mesh_uploads += scene_update.mesh_uploads;
        peak_mesh_upload_payload_bytes = peak_mesh_upload_payload_bytes.max(scene_update.mesh_upload_payload_bytes);
        peak_pending_mesh_decodes = peak_pending_mesh_decodes.max(scene_update.pending_mesh_decodes);
        peak_deferred_mesh_decodes = peak_deferred_mesh_decodes.max(scene_update.deferred_mesh_decodes);
        peak_decoded_mesh_staging_bytes = peak_decoded_mesh_staging_bytes.max(scene_update.decoded_mesh_staging_bytes);
        let stream_memory = stream.payload_memory();
        peak_stream_bytes = peak_stream_bytes.max(stream_memory.resident);
        peak_stream_capacity_bytes = peak_stream_capacity_bytes.max(stream_memory.resident_capacity);
        peak_stream_retained_evicted_bytes = peak_stream_retained_evicted_bytes.max(stream_memory.retained_evicted);
        peak_stream_retained_evicted_capacity_bytes =
            peak_stream_retained_evicted_capacity_bytes.max(stream_memory.retained_evicted_capacity);
        peak_stream_retired_metadata_capacity_bytes =
            peak_stream_retired_metadata_capacity_bytes.max(stream_memory.retired_metadata_capacity);
        peak_stream_manifest_bytes = peak_stream_manifest_bytes.max(stream_memory.partition_manifest);
        peak_stream_accounted_bytes = peak_stream_accounted_bytes.max(stream_memory.accounted_upper_bound());
        peak_terrain_cache_bytes = peak_terrain_cache_bytes.max(scene.terrain_cache_bytes());
        peak_snapshot_bytes = peak_snapshot_bytes.max(scene.scene_snapshot_bytes());
        let scene_memory = scene.memory_usage();
        peak_scene_cpu_bytes = peak_scene_cpu_bytes.max(scene_memory.total_tracked_cpu_payload);
        peak_previous_scene_instances_bytes =
            peak_previous_scene_instances_bytes.max(scene_memory.previous_scene_instances);
        peak_scene_instance_scratch_bytes = peak_scene_instance_scratch_bytes.max(scene_memory.scene_instance_scratch);
        peak_active_asset_scratch_bytes = peak_active_asset_scratch_bytes.max(scene_memory.active_asset_scratch);
        peak_asset_name_cache_bytes = peak_asset_name_cache_bytes.max(scene_memory.asset_name_cache);
        peak_mesh_cache_bytes = peak_mesh_cache_bytes.max(scene_memory.decoded_mesh_assets);
        peak_instance_cache_bytes = peak_instance_cache_bytes.max(scene_memory.transformed_instances);
        let mesh_gpu_bytes = renderer.mesh_buffer_memory().total_bytes();
        let mesh_cpu_bytes = renderer.mesh_cpu_buffer_bytes();
        let visibility_gpu_bytes = renderer.visibility_buffer_bytes();
        let visibility_cpu_bytes = renderer.visibility_cpu_buffer_bytes();
        let virtual_material_gpu_bytes = renderer.virtual_material_memory_bytes();
        let virtual_material_cpu_bytes = renderer.virtual_material_cpu_memory_bytes();
        let screen_attachment_bytes = renderer.attachment_pool_bytes()?;
        let sky_texture_bytes = renderer.sky_texture_bytes();
        let shadow_texture_bytes = renderer.shadow_texture_bytes();
        let shadow_buffer_bytes = renderer.shadow_buffer_bytes();
        let shadow_cpu_buffer_bytes = renderer.shadow_cpu_buffer_bytes();
        let bloom_cpu_bytes = renderer.bloom_cpu_memory_bytes();
        let water_geometry_buffer_bytes = renderer.water_geometry_buffer_bytes();
        let water_parameter_buffer_bytes = renderer.water_parameter_buffer_bytes();
        let (clustered_light_gpu_bytes, clustered_light_cpu_bytes) = renderer.clustered_light_memory_bytes();
        let water_cpu_bytes = renderer.water_cpu_update_capacity_bytes()?;
        let shader_source_cpu_bytes = renderer.renderer_shader_source_bytes();
        let environment_gpu_bytes = renderer.environment_memory_bytes();
        let renderer_parameter_buffer_bytes = renderer.renderer_parameter_buffer_bytes();
        let renderer_gpu_bytes = renderer.tracked_gpu_memory_bytes()?;
        let renderer_cpu_bytes = renderer.tracked_cpu_memory_bytes()?;
        let indexed_material_bytes = renderer.indexed_material_storage_bytes();
        let fallback_mesh_texture_bytes = renderer.fallback_mesh_texture_bytes();
        let component_total = mesh_gpu_bytes
            .saturating_add(visibility_gpu_bytes)
            .saturating_add(virtual_material_gpu_bytes)
            .saturating_add(screen_attachment_bytes)
            .saturating_add(sky_texture_bytes)
            .saturating_add(shadow_texture_bytes)
            .saturating_add(shadow_buffer_bytes)
            .saturating_add(water_geometry_buffer_bytes)
            .saturating_add(water_parameter_buffer_bytes)
            .saturating_add(clustered_light_gpu_bytes)
            .saturating_add(environment_gpu_bytes)
            .saturating_add(renderer_parameter_buffer_bytes)
            .saturating_add(indexed_material_bytes)
            .saturating_add(fallback_mesh_texture_bytes);
        if component_total != renderer_gpu_bytes {
            return Err(format!("renderer GPU accounting mismatch: {component_total} != {renderer_gpu_bytes}").into());
        }
        let cpu_component_total = mesh_cpu_bytes
            .saturating_add(visibility_cpu_bytes)
            .saturating_add(shadow_cpu_buffer_bytes)
            .saturating_add(virtual_material_cpu_bytes)
            .saturating_add(water_cpu_bytes)
            .saturating_add(shader_source_cpu_bytes)
            .saturating_add(bloom_cpu_bytes)
            .saturating_add(usize::try_from(clustered_light_cpu_bytes).unwrap_or(usize::MAX));
        if cpu_component_total != renderer_cpu_bytes {
            return Err(
                format!("renderer CPU accounting mismatch: {cpu_component_total} != {renderer_cpu_bytes}").into()
            );
        }
        peak_cached_mesh_gpu_texture_bytes =
            peak_cached_mesh_gpu_texture_bytes.max(scene_memory.cached_mesh_gpu_texture_bytes);
        peak_mesh_gpu_buffer_bytes = peak_mesh_gpu_buffer_bytes.max(mesh_gpu_bytes);
        peak_fallback_mesh_texture_bytes = peak_fallback_mesh_texture_bytes.max(fallback_mesh_texture_bytes);
        peak_visibility_gpu_bytes = peak_visibility_gpu_bytes.max(visibility_gpu_bytes);
        peak_visibility_cpu_bytes = peak_visibility_cpu_bytes.max(visibility_cpu_bytes);
        peak_virtual_material_gpu_bytes = peak_virtual_material_gpu_bytes.max(virtual_material_gpu_bytes);
        peak_virtual_material_cpu_bytes = peak_virtual_material_cpu_bytes.max(virtual_material_cpu_bytes);
        peak_screen_attachment_bytes = peak_screen_attachment_bytes.max(screen_attachment_bytes);
        peak_sky_texture_bytes = peak_sky_texture_bytes.max(sky_texture_bytes);
        peak_shadow_texture_bytes = peak_shadow_texture_bytes.max(shadow_texture_bytes);
        peak_shadow_buffer_bytes = peak_shadow_buffer_bytes.max(shadow_buffer_bytes);
        peak_shadow_cpu_buffer_bytes = peak_shadow_cpu_buffer_bytes.max(shadow_cpu_buffer_bytes);
        peak_bloom_cpu_bytes = peak_bloom_cpu_bytes.max(bloom_cpu_bytes);
        peak_water_geometry_buffer_bytes = peak_water_geometry_buffer_bytes.max(water_geometry_buffer_bytes);
        peak_water_parameter_buffer_bytes = peak_water_parameter_buffer_bytes.max(water_parameter_buffer_bytes);
        peak_clustered_light_gpu_bytes = peak_clustered_light_gpu_bytes.max(clustered_light_gpu_bytes);
        peak_environment_gpu_bytes = peak_environment_gpu_bytes.max(environment_gpu_bytes);
        peak_renderer_parameter_buffer_bytes =
            peak_renderer_parameter_buffer_bytes.max(renderer_parameter_buffer_bytes);
        peak_renderer_gpu_bytes = peak_renderer_gpu_bytes.max(renderer_gpu_bytes);
        peak_renderer_cpu_bytes = peak_renderer_cpu_bytes.max(renderer_cpu_bytes);
        peak_renderer_shader_source_bytes = peak_renderer_shader_source_bytes.max(shader_source_cpu_bytes);
        peak_tracked_gpu_bytes = peak_tracked_gpu_bytes
            .max(renderer_gpu_bytes.saturating_add(scene_memory.cached_mesh_gpu_texture_bytes as u64));
        peak_decoded_mesh_staging_bytes =
            peak_decoded_mesh_staging_bytes.max(scene_memory.decoded_meshes_waiting_upload);
        instance_cache_budget_bytes = scene_memory.instance_cache_budget_bytes;
        terrain_cache_budget_bytes = scene_memory.terrain_cache_budget_bytes;
        scene_snapshot_budget_bytes = scene_memory.scene_snapshot_budget_bytes;
        scene_instance_scratch_budget_bytes = scene_memory.scene_instance_scratch_budget_bytes;
        decoded_mesh_staging_budget_bytes = scene_memory.decoded_mesh_staging_budget_bytes;
        mesh_upload_payload_budget_bytes = scene_memory.mesh_upload_payload_budget_bytes;
        mesh_gpu_texture_cache_budget_bytes = scene_memory.mesh_cache_gpu_texture_budget_bytes;
        mesh_cache_evictions = scene.mesh_cache_evictions();
        instance_cache_evictions = scene_memory.instance_cache_evictions;
        terrain_cache_evictions = scene_memory.terrain_cache_evictions;
        let scene_end = Instant::now();
        let eye = camera_world.as_vec3();
        let mut frame = renderer.frame(&view);
        frame.begin_frame(Camera {
            view: Mat4::look_at_rh(eye, eye + Vec3::new(0., -0.3, 1.), Vec3::Y),
            projection: Mat4::perspective_rh(0.9, 1., 0.1, 200.),
            position: eye,
        })?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
        renderer.gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame_index >= 5 {
            let end = Instant::now();
            let ms = |d: Duration| d.as_secs_f64() * 1000.;
            samples.push(ms(end - start));
            stream_samples.push(ms(stream_end - start));
            physics_samples.push(ms(physics_end - stream_end));
            scene_samples.push(ms(scene_end - physics_end));
            render_samples.push(ms(end - scene_end));
        }
        if let Some(bytes) = resident_bytes() {
            peak_rss = Some(peak_rss.unwrap_or(0).max(bytes));
        }
    }
    for surface in active_water.values().copied().collect::<Vec<_>>() {
        renderer.remove_water(surface)?;
    }
    scene.clear(&mut renderer)?;
    bridge.clear(&mut physics);
    if hits == 0 || installs == 0 || scene_rebuilds == 0 || peak_terrain_cache_bytes == 0 || mesh_uploads == 0 {
        return Err("missing collision, terrain or streamed mesh coverage".into());
    }
    let p95 = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[(values.len() as f64 * 0.95).ceil() as usize - 1]
    };
    let wall_p95 = p95(&mut samples);
    let stream_p95 = p95(&mut stream_samples);
    let physics_p95 = p95(&mut physics_samples);
    let scene_p95 = p95(&mut scene_samples);
    let render_p95 = p95(&mut render_samples);
    println!(
        "{{\"frames\":{frame_count},\"route_regions\":{route_regions},\"water_surfaces\":{water_surfaces},\"water_activated\":{water_activated},\"water_deactivated\":{water_deactivated},\"peak_active_water_surfaces\":{peak_active_water},\"measured_frames\":{},\"mesh_instances\":{mesh_instances},\"mesh_variants\":{mesh_variants},\"mesh_uploads\":{mesh_uploads},\"mesh_cache_evictions\":{mesh_cache_evictions},\"instance_cache_evictions\":{instance_cache_evictions},\"terrain_cache_evictions\":{terrain_cache_evictions},\"mesh_cache_budget_bytes\":{},\"mesh_gpu_texture_cache_budget_bytes\":{},\"decoded_mesh_staging_budget_bytes\":{},\"mesh_upload_payload_budget_bytes\":{},\"peak_mesh_upload_payload_bytes_per_sync\":{peak_mesh_upload_payload_bytes},\"instance_cache_budget_bytes\":{instance_cache_budget_bytes},\"terrain_cache_budget_bytes\":{terrain_cache_budget_bytes},\"scene_snapshot_budget_bytes\":{scene_snapshot_budget_bytes},\"scene_instance_scratch_budget_bytes\":{scene_instance_scratch_budget_bytes},\"background_decode\":{background_decode},\"all_screen_effects\":{all_screen_effects},\"renderer_payload_budget_bytes\":{},\"screen_effect_toggle_smoke\":{all_screen_effects},\"effect_budget_rejection_smoke\":{all_screen_effects},\"peak_pending_mesh_decodes\":{peak_pending_mesh_decodes},\"peak_deferred_mesh_decodes\":{peak_deferred_mesh_decodes},\"peak_decoded_mesh_staging_bytes\":{peak_decoded_mesh_staging_bytes},\"peak_mesh_gpu_buffer_bytes\":{peak_mesh_gpu_buffer_bytes},\"peak_fallback_mesh_texture_bytes\":{peak_fallback_mesh_texture_bytes},\"peak_visibility_gpu_bytes\":{peak_visibility_gpu_bytes},\"peak_visibility_cpu_bytes\":{peak_visibility_cpu_bytes},\"peak_virtual_material_gpu_bytes\":{peak_virtual_material_gpu_bytes},\"peak_virtual_material_cpu_bytes\":{peak_virtual_material_cpu_bytes},\"peak_cached_mesh_gpu_texture_bytes\":{peak_cached_mesh_gpu_texture_bytes},\"peak_screen_attachment_bytes\":{peak_screen_attachment_bytes},\"peak_sky_texture_bytes\":{peak_sky_texture_bytes},\"peak_shadow_texture_bytes\":{peak_shadow_texture_bytes},\"peak_shadow_buffer_bytes\":{peak_shadow_buffer_bytes},\"peak_shadow_cpu_buffer_bytes\":{peak_shadow_cpu_buffer_bytes},\"peak_bloom_cpu_bytes\":{peak_bloom_cpu_bytes},\"peak_water_geometry_buffer_bytes\":{peak_water_geometry_buffer_bytes},\"peak_water_parameter_buffer_bytes\":{peak_water_parameter_buffer_bytes},\"peak_clustered_light_gpu_bytes\":{peak_clustered_light_gpu_bytes},\"peak_environment_gpu_bytes\":{peak_environment_gpu_bytes},\"peak_renderer_parameter_buffer_bytes\":{peak_renderer_parameter_buffer_bytes},\"peak_renderer_gpu_bytes\":{peak_renderer_gpu_bytes},\"peak_renderer_cpu_bytes\":{peak_renderer_cpu_bytes},\"peak_renderer_shader_source_bytes\":{peak_renderer_shader_source_bytes},\"peak_tracked_gpu_bytes\":{peak_tracked_gpu_bytes},\"peak_previous_scene_instances_bytes\":{peak_previous_scene_instances_bytes},\"peak_scene_instance_scratch_bytes\":{peak_scene_instance_scratch_bytes},\"peak_active_asset_scratch_bytes\":{peak_active_asset_scratch_bytes},\"peak_asset_name_cache_bytes\":{peak_asset_name_cache_bytes},\"collision_hits\":{hits},\"collider_installs\":{installs},\"scene_rebuilds\":{scene_rebuilds},\"scene_full_uploads\":{scene_full_uploads},\"scene_full_upload_bytes\":{scene_full_upload_bytes},\"scene_partial_upload_bytes\":{scene_partial_upload_bytes},\"scene_vertex_updates\":{scene_vertex_updates},\"scene_index_updates\":{scene_index_updates},\"scene_unchanged_frames\":{scene_unchanged},\"peak_stream_bytes\":{peak_stream_bytes},\"peak_stream_capacity_bytes\":{peak_stream_capacity_bytes},\"peak_stream_retained_evicted_bytes\":{peak_stream_retained_evicted_bytes},\"peak_stream_retained_evicted_capacity_bytes\":{peak_stream_retained_evicted_capacity_bytes},\"peak_stream_retired_metadata_capacity_bytes\":{peak_stream_retired_metadata_capacity_bytes},\"peak_stream_manifest_bytes\":{peak_stream_manifest_bytes},\"peak_stream_accounted_bytes\":{peak_stream_accounted_bytes},\"peak_terrain_cache_bytes\":{peak_terrain_cache_bytes},\"peak_snapshot_bytes\":{peak_snapshot_bytes},\"peak_scene_cpu_bytes\":{peak_scene_cpu_bytes},\"peak_mesh_cache_bytes\":{peak_mesh_cache_bytes},\"peak_instance_cache_bytes\":{peak_instance_cache_bytes},\"peak_process_rss_bytes\":{},\"wall_p95_ms\":{wall_p95:.3},\"stream_p95_ms\":{stream_p95:.3},\"physics_p95_ms\":{physics_p95:.3},\"scene_p95_ms\":{scene_p95:.3},\"render_p95_ms\":{render_p95:.3},\"wall_max_ms\":{:.3}}}",
        samples.len(),
        mesh_cache_budget.map_or("null".to_owned(), |n| n.to_string()),
        mesh_gpu_texture_cache_budget_bytes.map_or("null".to_owned(), |n| n.to_string()),
        decoded_mesh_staging_budget_bytes.map_or("null".to_owned(), |n| n.to_string()),
        mesh_upload_payload_budget_bytes.map_or("null".to_owned(), |n| n.to_string()),
        renderer_payload_budget_bytes.map_or("null".to_owned(), |n| n.to_string()),
        peak_rss.map_or("null".to_owned(), |n| n.to_string()),
        samples.last().unwrap()
    );
    Ok(())
}
