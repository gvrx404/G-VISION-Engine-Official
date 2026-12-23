//! Integrated partition streaming, native collision and forward rendering smoke benchmark.
use glam::{DVec2, DVec3, Mat4, UVec2, Vec3};
use gv_ecs::World;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    partition_scene::{PartitionScene, PartitionTerrainLod},
    ForwardRenderer, GpuContext,
};
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_stream::PartitionStream,
    partition_terrain::PartitionTerrain,
    physics::{Physics, WorldPhysics},
};
use std::{
    collections::{BTreeMap, HashSet},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::*;

#[path = "world_support/process_memory.rs"]
mod process_memory;
use process_memory::resident_bytes;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!(
        "gv-integrated-{}-{}.gvs",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let result = run(&path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut entries = BTreeMap::new();
    let mut cells = Vec::new();
    for z in 0..4 {
        for x in 0..4 {
            let id = RegionId(IVec2Compat { x, y: z });
            let mut region = TerrainRegion::new(id, UVec2::splat(17));
            for (i, h) in region.heights.iter_mut().enumerate() {
                let wx = x * 16 + (i % 17) as i32;
                let wz = z * 16 + (i / 17) as i32;
                *h = (wx as f32 * 0.1).sin() + (wz as f32 * 0.1).cos();
            }
            let name = format!("terrain_{x}_{z}");
            entries.insert(name.clone(), region_codec::encode(&region).ok_or("encode")?);
            cells.push((Cell { x, z }, CellManifest { assets: vec![name], ..Default::default() }));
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
    let mut scene = PartitionScene::default();
    let world = World::new();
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
    let mut peak_stream_bytes = 0;
    let mut peak_terrain_cache_bytes = 0;
    let mut peak_snapshot_bytes = 0;
    for frame_index in 0..80 {
        let start = Instant::now();
        let x = (frame_index / 20) as f64 * 16. + 8.;
        let z = 8. + (frame_index % 20) as f64 * 2.;
        let camera_world = DVec3::new(x, 8., z);
        stream.update_camera(glam::DVec2::new(x, z), 1, 2, 8, 8).ok_or("stream update")?;
        let changes = terrain.sync(&stream, 4);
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
        peak_stream_bytes = peak_stream_bytes.max(stream.resident_bytes());
        peak_terrain_cache_bytes = peak_terrain_cache_bytes.max(scene.terrain_cache_bytes());
        peak_snapshot_bytes = peak_snapshot_bytes.max(scene.scene_snapshot_bytes());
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
    scene.clear(&mut renderer)?;
    bridge.clear(&mut physics);
    if hits == 0 || installs == 0 || scene_rebuilds == 0 || peak_terrain_cache_bytes == 0 {
        return Err("missing collision or terrain rendering coverage".into());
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
    println!("{{\"frames\":80,\"measured_frames\":{},\"collision_hits\":{hits},\"collider_installs\":{installs},\"scene_rebuilds\":{scene_rebuilds},\"scene_full_uploads\":{scene_full_uploads},\"scene_full_upload_bytes\":{scene_full_upload_bytes},\"scene_partial_upload_bytes\":{scene_partial_upload_bytes},\"scene_vertex_updates\":{scene_vertex_updates},\"scene_index_updates\":{scene_index_updates},\"scene_unchanged_frames\":{scene_unchanged},\"peak_stream_bytes\":{peak_stream_bytes},\"peak_terrain_cache_bytes\":{peak_terrain_cache_bytes},\"peak_snapshot_bytes\":{peak_snapshot_bytes},\"peak_process_rss_bytes\":{},\"wall_p95_ms\":{wall_p95:.3},\"stream_p95_ms\":{stream_p95:.3},\"physics_p95_ms\":{physics_p95:.3},\"scene_p95_ms\":{scene_p95:.3},\"render_p95_ms\":{render_p95:.3},\"wall_max_ms\":{:.3}}}",
        samples.len(), peak_rss.map_or("null".to_owned(), |n| n.to_string()), samples.last().unwrap());
    Ok(())
}
