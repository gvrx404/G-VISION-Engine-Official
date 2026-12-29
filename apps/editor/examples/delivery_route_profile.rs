//! Profile a fixed native delivery traversal and 1080p forward-render samples.
use glam::{Mat4, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{asset_skinning::ImportedSkinning, ForwardRenderer, GpuContext};
use std::{
    path::Path,
    sync::mpsc,
    time::{Duration, Instant},
};
use wgpu::*;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const TICKS_PER_SAMPLE: usize = 128;
const MAX_SAMPLES: usize = 360;
const WARMUP_SAMPLES: usize = 15;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let project_path = std::env::args_os()
        .nth(1)
        .map_or_else(|| Path::new("Game-engine/Delivery-Slice").to_path_buf(), |path| Path::new(&path).to_path_buf());
    let project = gv_project::open_document(&project_path)?;
    let mut scene = gv_viewport::prepare_project_scene(&project.root, &project.scene)?;
    let route = gv_runtime::DeliverySettings::read_file(&project.root.join("assets/delivery.json"))?;
    let water = gv_runtime::water_config::WaterProjectSettings::read_file(&project.root.join("assets/water.gvwater"))?;
    let mut objects = project.scene.objects;
    let box_world = gv_runtime::box_world_for_scene(&objects, &scene.mesh_local_half_extents)
        .ok_or("could not create sample box physics")?;
    let positions = scene.mesh_vertices.iter().map(|vertex| Vec3::from_array(vertex.position)).collect::<Vec<_>>();
    let native = gv_runtime::jolt::world_for_scene(&objects, &positions, &scene.mesh_indices)?;
    let step = Duration::from_nanos(7_812_500);
    let mut session = gv_runtime::PlaySession::new(&objects, box_world, step, 8)?.with_jolt_backend(
        native.physics,
        native.bodies,
        native.character_index,
        native.character_motion,
    )?;
    session.start_delivery(route.clone())?;
    session.configure_water(water.clone())?;
    if let Some(transforms) = gv_core::scene::scene_world_transforms(&objects) {
        for (index, region) in &scene.terrain_surfaces {
            if let Some(transform) = transforms.get(*index).copied() {
                if !session.register_terrain_surface(region.clone(), transform) {
                    return Err("could not register sample terrain surface".into());
                }
            }
        }
    }
    if !session.interact_delivery(objects[0].position)? {
        return Err("could not pick up sample cargo".into());
    }

    let animated = scene.skinned_primitives.pop().ok_or("sample player skin is missing")?.2;
    if !scene.skinned_primitives.is_empty() {
        return Err("route profile expects one skinned character".into());
    }
    let gpu = GpuContext::headless_profiled()?;
    println!("Adapter: {}", gpu.adapter_name());
    let timestamp_queries = gpu.device.features().contains(Features::TIMESTAMP_QUERY);
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, WIDTH, HEIGHT)?;
    renderer.set_sun_light(Vec3::new(-0.55, 0.83, 0.42), Vec3::new(1.85, 1.52, 1.18))?;

    let imported_skin = ImportedSkinning::new(&renderer.gpu, animated.geometry)?;
    let skin_first_vertex = scene.mesh_vertices.len();
    let skin_vertices = imported_skin.render_vertices();
    let vertex_offset = u32::try_from(skin_first_vertex)?;
    scene.mesh_vertices.extend_from_slice(&skin_vertices);
    let skin_indices = imported_skin
        .mesh
        .indices
        .iter()
        .map(|index| index.checked_add(vertex_offset).ok_or("skinned mesh index overflow"))
        .collect::<Result<Vec<_>, _>>()?;
    scene.mesh_indices.extend(skin_indices);
    renderer.upload_mesh(&scene.mesh_vertices, &scene.mesh_indices)?;
    let water_body = water.water_bodies()?.into_iter().next().ok_or("sample river is missing")?;
    let water_id =
        renderer.add_water_body(&water_body, [64, 32], glam::DVec3::ZERO, 0.0, [0.04, 0.2, 0.26, 0.58], 3.0)?;

    let target = renderer.gpu.device.create_texture(&TextureDescriptor {
        label: Some("delivery route profile target"),
        size: Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let query_set = timestamp_queries.then(|| {
        renderer.gpu.device.create_query_set(&QuerySetDescriptor {
            label: Some("delivery route frame timestamps"),
            ty: QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve = timestamp_queries.then(|| {
        renderer.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("delivery route timestamp resolve"),
            size: 16,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let readback = timestamp_queries.then(|| {
        renderer.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("delivery route timestamp readback"),
            size: 16,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let mut tick_ms = Vec::new();
    let mut submit_ms = Vec::new();
    let mut gpu_ms = Vec::new();
    let mut pending_steps = Vec::new();
    let mut route_sample_count = 0usize;
    for sample_index in 0..MAX_SAMPLES {
        for _ in 0..TICKS_PER_SAMPLE {
            let tick_start = Instant::now();
            session.set_character_input(Vec3::X, true, false, false);
            if session.tick_fixed(&mut objects, step) != gv_core::visual_script::playback::TickResult::Complete {
                return Err(format!("fixed route tick failed at {}", session.ticks()).into());
            }
            session.take_footstep_events(&mut pending_steps);
            if sample_index >= WARMUP_SAMPLES {
                tick_ms.push(tick_start.elapsed().as_secs_f64() * 1000.0);
            }
            if objects[0].position.distance(Vec3::from_array(route.delivery_position)) <= route.delivery_radius_m {
                let _ = session.interact_delivery(objects[0].position)?;
                break;
            }
        }
        route_sample_count += 1;
        let Some(transforms) = gv_core::scene::scene_world_transforms(&objects) else {
            return Err("route scene transforms became invalid".into());
        };
        let character = transforms[0];
        let root = Mat4::from_scale_rotation_translation(character.scale, character.rotation, character.position);
        let skeleton = imported_skin.skeleton();
        let mut models = skeleton.model_matrices(&skeleton.rest_pose())?;
        for model in &mut models {
            *model = root * *model;
        }
        imported_skin.update_model_matrices(&renderer.gpu.queue, skeleton, &models)?;
        renderer.update_imported_skin_range(&imported_skin, skin_first_vertex)?;
        renderer.upload(&gv_viewport::scene_box_instances(&objects).ok_or("could not build scene boxes")?)?;
        renderer.update_water_body(water_id, session.ticks() as f64 * step.as_secs_f64())?;

        let target_position = character.position + Vec3::Y * 0.8;
        let eye = target_position + Vec3::new(-8.0, 4.0, 0.0);
        let camera = Camera {
            view: Mat4::look_at_rh(eye, target_position, Vec3::Y),
            projection: Mat4::perspective_rh(62.0_f32.to_radians(), WIDTH as f32 / HEIGHT as f32, 0.1, 10_000.0),
            position: eye,
        };
        let submit_start = Instant::now();
        {
            let mut frame = renderer.frame(&view);
            if let Some(query_set) = &query_set {
                frame.set_timestamps(query_set)?;
            }
            frame.begin_frame(camera)?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
        }
        let submit = submit_start.elapsed().as_secs_f64() * 1000.0;
        if sample_index >= WARMUP_SAMPLES {
            submit_ms.push(submit);
        }
        if let (Some(query_set), Some(resolve), Some(readback)) = (&query_set, &resolve, &readback) {
            let mut encoder = renderer.gpu.device.create_command_encoder(&Default::default());
            encoder.resolve_query_set(query_set, 0..2, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 16);
            renderer.gpu.queue.submit([encoder.finish()]);
            let (sender, receiver) = mpsc::channel();
            readback.slice(..).map_async(MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            renderer
                .gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
            receiver.recv_timeout(Duration::from_secs(20))??;
            let mapped = readback.slice(..).get_mapped_range()?;
            let start = u64::from_ne_bytes(mapped[0..8].try_into()?);
            let end = u64::from_ne_bytes(mapped[8..16].try_into()?);
            drop(mapped);
            readback.unmap();
            if sample_index >= WARMUP_SAMPLES {
                if let Some(duration) = renderer.gpu.timestamp_duration(start, end) {
                    gpu_ms.push(duration.as_secs_f64() * 1000.0);
                }
            }
        }
        if session.delivery_phase() == Some(gv_runtime::DeliveryPhase::Delivered) {
            break;
        }
    }

    let (tick_p50, tick_p95, tick_max) = summary(&tick_ms);
    let (submit_p50, submit_p95, submit_max) = summary(&submit_ms);
    let (gpu_p50, gpu_p95, gpu_max) = summary(&gpu_ms);
    let renderer_gpu_bytes = renderer.tracked_gpu_memory_bytes()?;
    let renderer_cpu_bytes = renderer.tracked_cpu_memory_bytes()?;
    let result = session.delivery_result();
    println!("Workload: delivery-slice-native-v1");
    println!("Resolution: {WIDTH}x{HEIGHT}; route samples: {route_sample_count}; measured after {WARMUP_SAMPLES} warmup samples");
    println!(
        "Delivery: {:?}; ticks: {}; score: {:?}",
        session.delivery_phase(),
        session.ticks(),
        result.map(|score| score.score)
    );
    println!("Fixed simulation tick ms p50/p95/max: {:.4}/{:.4}/{:.4}", tick_p50, tick_p95, tick_max);
    println!("CPU render submission ms p50/p95/max: {:.4}/{:.4}/{:.4}", submit_p50, submit_p95, submit_max);
    if gpu_ms.is_empty() {
        println!("GPU render pass ms p50/p95/max: unavailable (adapter has no timestamp query support)");
    } else {
        println!("GPU render pass ms p50/p95/max: {:.4}/{:.4}/{:.4}", gpu_p50, gpu_p95, gpu_max);
    }
    println!(
        "Renderer tracked GPU payload: {renderer_gpu_bytes} bytes; offscreen color target: {} bytes",
        u64::from(WIDTH) * u64::from(HEIGHT) * 4
    );
    println!("Renderer tracked CPU payload: {renderer_cpu_bytes} bytes; process working set: unavailable");
    Ok(())
}

fn summary(samples: &[f64]) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let percentile = |fraction: f64| sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize];
    (percentile(0.50), percentile(0.95), *sorted.last().unwrap_or(&0.0))
}
