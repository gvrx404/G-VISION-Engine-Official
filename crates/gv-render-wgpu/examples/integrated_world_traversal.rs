//! Paced integrated open-world traversal. Use --side 250 for 16 km and
//! --width/--height to select the render target dimensions (default 256x256).
use glam::{DVec2, DVec3, Mat4, UVec2, Vec3};
use gv_ecs::World;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    partition_scene::{PartitionScene, PartitionTerrainLod},
    ForwardRenderer, GpuContext,
};
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{
    async_physics::AsyncWorldPhysics,
    camera_prediction::{CameraPredictor, PredictionConfig},
    partition::{Cell, CellManifest, WorldPartition},
    partition_stream::PartitionStream,
    partition_terrain::PartitionTerrain,
    physics::Physics,
};
use std::{
    collections::HashSet,
    io::Write,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::*;
#[path = "world_support/process_memory.rs"]
mod process_memory;

fn traversal_position(frame: usize, side: usize, steps_per_cell: usize) -> DVec2 {
    let center = |index: usize| {
        let row = index / side;
        let col = index % side;
        let x = if row.is_multiple_of(2) { col } else { side - 1 - col };
        DVec2::new(x as f64 * 64. + 32., row as f64 * 64. + 32.)
    };
    let last = side * side - 1;
    let index = (frame / steps_per_cell).min(last);
    let fraction = (frame % steps_per_cell) as f64 / steps_per_cell as f64;
    center(index).lerp(center((index + 1).min(last)), fraction)
}

fn accept_movement(committed: &mut DVec2, requested: DVec2, ready: Option<bool>) -> bool {
    if ready == Some(true) {
        *committed = requested;
        true
    } else {
        false
    }
}

fn follow_heading(yaw: f32, movement: DVec2) -> f32 {
    if movement.length_squared() < 1e-12 {
        return yaw;
    }
    let target = movement.x.atan2(movement.y) as f32;
    let delta = (target - yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    yaw + delta.clamp(-std::f32::consts::PI / 60., std::f32::consts::PI / 60.)
}

struct GpuFrameProfiler {
    queries: QuerySet,
    resolve: Buffer,
    readback: Buffer,
}

impl GpuFrameProfiler {
    fn new(gpu: &GpuContext) -> Result<Self, Box<dyn std::error::Error>> {
        if !gpu.device.features().contains(Features::TIMESTAMP_QUERY) {
            return Err("GPU timestamp queries unavailable on this adapter".into());
        }
        let queries = gpu.device.create_query_set(&QuerySetDescriptor {
            label: Some("integrated traversal timestamps"),
            ty: QueryType::Timestamp,
            count: 2,
        });
        let resolve = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("integrated traversal timestamp resolve"),
            size: 16,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("integrated traversal timestamp readback"),
            size: 16,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { queries, resolve, readback })
    }

    fn read(&self, gpu: &GpuContext) -> Result<f64, Box<dyn std::error::Error>> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, 16);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        self.readback.slice(..).map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let timeout = Duration::from_secs(20);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(timeout) })?;
        rx.recv_timeout(timeout)??;
        let data = self.readback.slice(..).get_mapped_range()?;
        let ticks = bytemuck::cast_slice::<u8, u64>(&data);
        let timing = gpu.timestamp_duration(ticks[0], ticks[1]).ok_or("invalid GPU timestamp measurement")?;
        drop(data);
        self.readback.unmap();
        Ok(timing.as_secs_f64() * 1000.)
    }
}

#[cfg(test)]
mod traversal_tests {
    use super::*;

    #[test]
    fn movement_waits_for_known_ready_resources() {
        let mut committed = DVec2::ZERO;
        let target = DVec2::new(10., 2.);
        assert!(!accept_movement(&mut committed, target, Some(false)));
        assert_eq!(committed, DVec2::ZERO);
        assert!(!accept_movement(&mut committed, target, None));
        assert_eq!(committed, DVec2::ZERO);
        assert!(accept_movement(&mut committed, target, Some(true)));
        assert_eq!(committed, target);
    }

    #[test]
    fn heading_turns_at_bounded_speed_and_holds_when_still() {
        let step = std::f32::consts::PI / 60.;
        assert_eq!(follow_heading(0.5, DVec2::ZERO), 0.5);
        assert!((follow_heading(0., DVec2::X) - step).abs() < 1e-6);
        let yaw = std::f32::consts::PI - 0.01;
        let next = follow_heading(yaw, DVec2::new(-0.01, -1.));
        assert!(next > yaw && next - yaw <= step + 1e-6);
    }

    #[test]
    fn interpolates_across_row_turns_without_diagonal_jumps() {
        assert_eq!(traversal_position(2, 2, 2), DVec2::new(96., 32.));
        assert_eq!(traversal_position(3, 2, 2), DVec2::new(96., 64.));
        assert_eq!(traversal_position(6, 2, 2), DVec2::new(32., 96.));
        assert_eq!(traversal_position(0, 1, 64), DVec2::splat(32.));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut side = 8i32;
    let mut width = 256u32;
    let mut height = 256u32;
    let mut gpu_timestamps = false;
    let mut reuse_pack = None;
    let mut physics_only = false;
    let mut workers = 2usize;
    let mut unpaced = false;
    let mut steps_per_cell = 1usize;
    let mut prefetch_frames = 0usize;
    let mut velocity_prefetch = false;
    let mut corridor_prefetch = false;
    let mut guard_traversal = false;
    let mut rotate_camera = false;
    let mut lod_interval = 1u32;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--side" => side = args.next().ok_or("missing side")?.parse()?,
            "--width" => width = args.next().ok_or("missing width")?.parse()?,
            "--height" => height = args.next().ok_or("missing height")?.parse()?,
            "--gpu-timestamps" => gpu_timestamps = true,
            "--reuse-pack" => reuse_pack = Some(std::path::PathBuf::from(args.next().ok_or("missing pack path")?)),
            "--physics-only" => physics_only = true,
            "--workers" => workers = args.next().ok_or("missing workers")?.parse()?,
            "--unpaced" => unpaced = true,
            "--steps-per-cell" => steps_per_cell = args.next().ok_or("missing steps per cell")?.parse()?,
            "--prefetch-frames" => prefetch_frames = args.next().ok_or("missing prefetch frames")?.parse()?,
            "--velocity-prefetch" => velocity_prefetch = true,
            "--corridor-prefetch" => {
                corridor_prefetch = true;
                velocity_prefetch = true;
            }
            "--guard-traversal" => guard_traversal = true,
            "--follow-heading" => rotate_camera = true,
            "--lod-interval" => lod_interval = args.next().ok_or("missing LOD interval")?.parse()?,
            _ => return Err("use --side 1..250 [--width 64..4096 --height 64..4096] [--gpu-timestamps]".into()),
        }
    }
    if !(1..=250).contains(&side)
        || !(1..=64).contains(&steps_per_cell)
        || prefetch_frames > 256
        || !(1..=60).contains(&lod_interval)
        || !(64..=4096).contains(&width)
        || !(64..=4096).contains(&height)
        || (gpu_timestamps && physics_only)
        || (velocity_prefetch && prefetch_frames > 0)
    {
        return Err("invalid side".into());
    }
    let path = reuse_pack.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!(
            "gv-integrated-traverse-{}-{}.gvs",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()
        ))
    });
    let result = run(
        &path,
        side,
        width,
        height,
        gpu_timestamps,
        reuse_pack.is_some(),
        physics_only,
        workers,
        unpaced,
        steps_per_cell,
        prefetch_frames,
        velocity_prefetch,
        corridor_prefetch,
        guard_traversal,
        rotate_camera,
        lod_interval,
    );
    if reuse_pack.is_none() {
        let _ = std::fs::remove_file(path);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn run(
    path: &std::path::Path,
    side: i32,
    width: u32,
    height: u32,
    gpu_timestamps: bool,
    reuse_pack: bool,
    physics_only: bool,
    workers: usize,
    unpaced: bool,
    steps_per_cell: usize,
    prefetch_frames: usize,
    velocity_prefetch: bool,
    corridor_prefetch: bool,
    guard_traversal: bool,
    rotate_camera: bool,
    lod_interval: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut names = Vec::new();
    let mut cells = Vec::new();
    for z in 0..side {
        for x in 0..side {
            let name = format!("terrain_{x:03}_{z:03}");
            names.push(name.clone());
            cells.push((Cell { x, z }, CellManifest { assets: vec![name], ..Default::default() }));
        }
    }
    names.sort_unstable();
    if !reuse_pack {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        gv_assets::stream_pack::write_generated(&mut file, &names, |name| {
            let mut parts = name.split('_').skip(1);
            let x: i32 = parts.next().unwrap().parse().unwrap();
            let z: i32 = parts.next().unwrap().parse().unwrap();
            let mut region = TerrainRegion::new(RegionId(IVec2Compat { x, y: z }), UVec2::splat(65));
            for (i, h) in region.heights.iter_mut().enumerate() {
                let wx = x * 64 + (i % 65) as i32;
                let wz = z * 64 + (i / 65) as i32;
                *h = (wx as f32 * 0.03).sin() * 2. + (wz as f32 * 0.04).cos() * 2.;
            }
            region_codec::encode(&region).ok_or_else(|| std::io::Error::other("encode"))
        })?;
        file.flush()?;
    }
    eprintln!("{} {} regions", if reuse_pack { "Reusing pack for" } else { "Generated" }, names.len());
    drop(names);
    let partition = WorldPartition::new(DVec2::ZERO, 64., cells).ok_or("partition")?;
    let mut stream = PartitionStream::new(partition, path.to_owned(), 4, 64, 8_000_000, 64_000).ok_or("stream")?;
    let mut terrain = PartitionTerrain::new(65).ok_or("terrain")?;
    let mut physics = Physics::new().ok_or("physics")?;
    let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, workers, 32).ok_or("bridge")?;
    let render = if physics_only {
        None
    } else {
        let gpu = if gpu_timestamps { GpuContext::headless_profiled()? } else { GpuContext::headless()? };
        eprintln!("Adapter: {}", gpu.adapter_name());
        let profiler = gpu_timestamps.then(|| GpuFrameProfiler::new(&gpu)).transpose()?;
        let size = Extent3d { width, height, depth_or_array_layers: 1 };
        let output = gpu.device.create_texture(&TextureDescriptor {
            label: Some("integrated traversal"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, width, height)?;
        Some((renderer, view, profiler))
    };
    let mut render = render;
    let mut scene = PartitionScene::default();
    scene.set_terrain_lod_update_interval(lod_interval);
    let world = World::new();
    let excluded = HashSet::new();
    let lod = PartitionTerrainLod { first_distance: 16., max_stride: 8, skirt_depth: 2. };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        stream.update_camera(DVec2::splat(32.), 2, 2, 32, 32).ok_or("camera")?;
        let changes = terrain.sync(&stream, 16);
        let stats = bridge.update_partition(&terrain, &mut physics, &changes, 16, 16, None);
        if !physics.step(60) {
            return Err("physics update failed".into());
        }
        if stats.failed > 0 {
            return Err("warmup collision failed".into());
        }
        if terrain.regions().count() >= (side.min(3) as usize).pow(2) && stats.queued == 0 && stats.outstanding == 0 {
            break;
        }
        if Instant::now() >= deadline {
            return Err("warmup timeout".into());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let budget = Duration::from_micros(16667);
    let frames = ((side as usize).pow(2) - 1) * steps_per_cell + 1;
    let mut times = Vec::with_capacity(frames);
    let mut gpu_times = Vec::with_capacity(frames);
    let mut missing = 0usize;
    let mut misses = 0usize;
    let mut hitches = 0usize;
    let mut peak_regions = 0;
    let mut peak_rss = None::<u64>;
    let mut peak_stream_resident_bytes = 0;
    let mut peak_stream_evicted_bytes = 0;
    let mut peak_stream_reserved_bytes = 0;
    let mut installs = 0usize;
    let mut scene_full_uploads = 0usize;
    let mut scene_vertex_updates = 0usize;
    let mut blocked_steps = 0usize;
    let mut last_blocked = false;
    let mut committed = DVec2::splat(32.);
    let mut yaw = 0f32;
    let mut stage_ms = [0.0f64; 4];
    let mut max_stage_ms = [0.0f64; 4];
    let mut predictor = CameraPredictor::new(PredictionConfig {
        horizon_seconds: 0.5,
        max_distance: 128.,
        teleport_distance: 256.,
        smoothing_seconds: 0.15,
        max_sample_seconds: 0.25,
    })
    .ok_or("prediction config")?;
    let start = Instant::now();
    let mut next_deadline = start;
    let mut step = 0usize;
    let mut blocked_retries = 0usize;
    while step < frames {
        let frame_start = Instant::now();
        let position = traversal_position(step, side as usize, steps_per_cell);
        let (wx, wz) = (position.x, position.y);
        let (x, z) = ((wx / 64.).floor() as i32, (wz / 64.).floor() as i32);
        let stage_start = Instant::now();
        if corridor_prefetch && guard_traversal && last_blocked {
            // The requested position has not been reached. Keep the accepted
            // position and the corridor to the requested position resident.
            predictor.sample(committed, 1. / 60.).ok_or("camera sample")?;
            stream.update_camera_with_corridor(position, committed, 2, 2, 32, 32).ok_or("camera")?;
        } else if corridor_prefetch {
            stream
                .update_camera_predicted_corridor(&mut predictor, position, 1. / 60., 2, 2, 32, 32)
                .ok_or("camera")?;
        } else if velocity_prefetch && !(guard_traversal && last_blocked) {
            stream.update_camera_predicted(&mut predictor, position, 1. / 60., 2, 2, 32, 32).ok_or("camera")?;
        } else {
            // Keep the last accepted position resident while a guarded move waits.
            let predicted = if velocity_prefetch {
                let _ = predictor.sample(position, 1. / 60.).ok_or("camera sample")?;
                None
            } else {
                (prefetch_frames > 0)
                    .then(|| traversal_position(step.saturating_add(prefetch_frames), side as usize, steps_per_cell))
            };
            let stream_prediction = if guard_traversal && last_blocked { Some(committed) } else { predicted };
            stream.update_camera_with_prefetch(position, stream_prediction, 2, 2, 32, 32).ok_or("camera")?;
        }
        let changes = terrain.sync(&stream, 16);
        peak_stream_resident_bytes = peak_stream_resident_bytes.max(stream.resident_bytes());
        peak_stream_evicted_bytes = peak_stream_evicted_bytes.max(stream.retained_evicted_bytes());
        peak_stream_reserved_bytes = peak_stream_reserved_bytes.max(stream.in_flight_reserved_bytes());
        let stream_done = Instant::now();
        stage_ms[0] += stream_done.duration_since(stage_start).as_secs_f64() * 1000.;
        let stats =
            bridge.update_partition(&terrain, &mut physics, &changes, 16, 16, Some(RegionId(IVec2Compat { x, y: z })));
        if stats.failed > 0 {
            return Err("collision installation failed".into());
        }
        let previous = committed;
        if guard_traversal {
            let ready = stream.segment_physics_ready(committed, position, &bridge, |cell| {
                Some(vec![RegionId(IVec2Compat { x: cell.x, y: cell.z })])
            });
            last_blocked = !accept_movement(&mut committed, position, ready);
            if last_blocked {
                blocked_steps += 1;
            }
        } else {
            committed = position;
        }
        let (wx, wz) = (committed.x, committed.y);
        if rotate_camera {
            yaw = follow_heading(yaw, committed - previous);
        }
        let camera = DVec3::new(wx, 12., wz);
        // Jolt maintains its broadphase during Update, including when all bodies are static.
        if !physics.step(60) {
            return Err("physics update failed".into());
        }
        installs += stats.installed;
        let id = RegionId(IVec2Compat { x: (wx / 64.).floor() as i32, y: (wz / 64.).floor() as i32 });
        if terrain.region(id).is_none() {
            missing += 1;
        }
        if physics.ray(Vec3::new(wx as f32, 10., wz as f32), -Vec3::Y * 20.).is_none() {
            misses += 1;
        }
        let physics_done = Instant::now();
        stage_ms[1] += physics_done.duration_since(stream_done).as_secs_f64() * 1000.;
        peak_regions = peak_regions.max(terrain.regions().count());
        if let Some((renderer, _, _)) = render.as_mut() {
            let update = scene.sync_with_terrain_lod_range(
                renderer,
                &stream,
                &world,
                &excluded,
                &terrain,
                DVec3::ZERO,
                camera,
                lod,
                0.1,
                64.,
            )?;
            if update.rebuilt {
                if update.vertex_update {
                    scene_vertex_updates += 1;
                } else {
                    scene_full_uploads += 1;
                }
            }
        }
        let scene_done = Instant::now();
        stage_ms[2] += scene_done.duration_since(physics_done).as_secs_f64() * 1000.;
        if let Some((renderer, view, profiler)) = render.as_mut() {
            let eye = camera.as_vec3();
            let mut frame = renderer.frame(view);
            if let Some(profiler) = profiler {
                frame.set_timestamps(&profiler.queries)?;
            }
            frame.begin_frame(Camera {
                view: Mat4::look_at_rh(eye, eye + Vec3::new(yaw.sin(), -0.3, yaw.cos()), Vec3::Y),
                projection: Mat4::perspective_rh(0.9, width as f32 / height as f32, 0.1, 300.),
                position: eye,
            })?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
            if let Some(profiler) = profiler {
                gpu_times.push(profiler.read(&renderer.gpu)?);
            } else {
                renderer
                    .gpu
                    .device
                    .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
            }
        }
        let render_done = Instant::now();
        stage_ms[3] += render_done.duration_since(scene_done).as_secs_f64() * 1000.;
        let stages = [
            stream_done.duration_since(stage_start),
            physics_done.duration_since(stream_done),
            scene_done.duration_since(physics_done),
            render_done.duration_since(scene_done),
        ];
        for (max, stage) in max_stage_ms.iter_mut().zip(stages) {
            *max = max.max(stage.as_secs_f64() * 1000.);
        }
        let work = frame_start.elapsed();
        if work > budget {
            hitches += 1;
            eprintln!(
                "Hitch frame {step}: stage ms [stream, physics, scene, render] {:?}",
                stages.map(|d| d.as_secs_f64() * 1000.)
            );
        }
        times.push(work.as_secs_f64() * 1000.);
        if times.len() == 1 || times.len().is_multiple_of(60) {
            if let Some(bytes) = process_memory::resident_bytes() {
                peak_rss = Some(peak_rss.unwrap_or(0).max(bytes));
            }
        }
        if !unpaced {
            next_deadline = next_deadline.checked_add(budget).ok_or("frame deadline overflow")?;
            if let Some(rest) = next_deadline.checked_duration_since(Instant::now()) {
                std::thread::sleep(rest);
            }
        }
        if !last_blocked && (step + 1).is_multiple_of((side as usize * 10).max(1)) {
            eprintln!("Frames {}/{} | missing={missing} collision_misses={misses} hitches={hitches}", step + 1, frames);
        }
        if last_blocked {
            blocked_retries += 1;
            if blocked_retries > 5000 {
                return Err("guarded traversal timed out waiting for streamed resources".into());
            }
            // Unpaced diagnostics must still allow background reads to finish.
            if unpaced {
                std::thread::sleep(Duration::from_millis(1));
            }
        } else {
            step += 1;
            blocked_retries = 0;
        }
    }
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    if let Some((renderer, _, _)) = render.as_mut() {
        scene.clear(renderer)?;
    }
    bridge.clear(&mut physics);
    times.sort_by(f64::total_cmp);
    let p95 = times[(times.len() as f64 * 0.95).ceil() as usize - 1];
    gpu_times.sort_by(f64::total_cmp);
    let gpu_p95 = gpu_times.get(((gpu_times.len() as f64 * 0.95).ceil() as usize).saturating_sub(1));
    let gpu_max = gpu_times.last();
    eprintln!("Mean stage ms [stream, physics, scene, render]: {:?}", stage_ms.map(|v| v / times.len() as f64));
    eprintln!("Max stage ms [stream, physics, scene, render]: {max_stage_ms:?}");
    eprintln!("Scene full uploads: {scene_full_uploads}, vertex updates: {scene_vertex_updates}");
    let region_limit = if prefetch_frames > 0 || velocity_prefetch { 50 } else { 25 };
    let reached_end = committed == traversal_position(frames - 1, side as usize, steps_per_cell);
    let pass = missing == 0 && misses == 0 && reached_end && (unpaced || hitches == 0) && peak_regions <= region_limit;
    let mode = match (physics_only, unpaced) {
        (false, false) => "paced integrated",
        (true, false) => "paced physics-only",
        (false, true) => "unpaced integrated diagnostic",
        (true, true) => "unpaced physics-only diagnostic",
    };
    println!("{{\"mode\":\"{mode}\",\"side\":{side},\"width\":{width},\"height\":{height},\"steps_per_cell\":{steps_per_cell},\"prefetch_frames\":{prefetch_frames},\"velocity_prefetch\":{velocity_prefetch},\"corridor_prefetch\":{corridor_prefetch},\"guard_traversal\":{guard_traversal},\"follow_heading\":{rotate_camera},\"blocked_steps\":{blocked_steps},\"scene_full_uploads\":{scene_full_uploads},\"scene_vertex_updates\":{scene_vertex_updates},\"reached_end\":{reached_end},\"span_m\":{},\"frames\":{frames},\"measured_frames\":{},\"missing_terrain\":{missing},\"collision_misses\":{misses},\"hitches\":{hitches},\"peak_regions\":{peak_regions},\"collider_installs\":{installs},\"peak_stream_resident_bytes\":{peak_stream_resident_bytes},\"peak_stream_evicted_bytes\":{peak_stream_evicted_bytes},\"peak_stream_reserved_bytes\":{peak_stream_reserved_bytes},\"peak_sampled_rss_bytes\":{},\"p95_wall_ms\":{p95:.3},\"max_wall_ms\":{:.3},\"gpu_timestamp_samples\":{},\"gpu_p95_ms\":{},\"gpu_max_ms\":{},\"elapsed_ms\":{elapsed:.3},\"pass\":{pass}}}",
        side * 64,
        times.len(),
        peak_rss.map_or("null".to_owned(), |n| n.to_string()),
        times.last().unwrap(),
        gpu_times.len(),
        gpu_p95.map_or("null".to_owned(), |v| format!("{v:.3}")),
        gpu_max.map_or("null".to_owned(), |v| format!("{v:.3}")));
    if !pass {
        return Err("traversal exceeded acceptance thresholds".into());
    }
    Ok(())
}
