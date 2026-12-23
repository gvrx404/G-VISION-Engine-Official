//! Fixed headless render path. GPU timings cover opaque through tonemap.
use glam::{Mat4, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    AmbientOcclusionConfig, AutoExposureConfig, BloomConfig, BoxInstance, ColorGrade, ForwardRenderer, GpuContext,
    PointLight, PointShadowConfig, ReflectionConfig, SpotLight, SpotShadowConfig, TemporalConfig,
};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let enabled = gpu.device.features().contains(Features::TIMESTAMP_QUERY);
    let size = Extent3d { width: 256, height: 256, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("benchmark output"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let queries = enabled.then(|| {
        gpu.device.create_query_set(&QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: QueryType::Timestamp,
            count: 4,
        })
    });
    let resolve = gpu.device.create_buffer(&BufferDescriptor {
        label: Some("query resolve"),
        size: 32,
        usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: Some("query readback"),
        size: 32,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 256, 256)?;
    let sky = std::env::var_os("GV_SKY").is_some() || std::env::var_os("GV_CLOUDS").is_some();
    let clouds = std::env::var_os("GV_CLOUDS").is_some();
    let fog = std::env::var_os("GV_FOG").is_some();
    let wet = std::env::var_os("GV_WET").is_some();
    let precipitation = std::env::var_os("GV_PRECIPITATION").is_some();
    if wet {
        renderer.set_surface_wetness(1.)?;
    }
    if precipitation {
        renderer.update_precipitation(gv_render::precipitation::Precipitation::default(), Vec3::ZERO, 0.)?;
    }
    if sky {
        renderer.set_atmosphere(Some((gv_render::atmosphere::Atmosphere::default(), 2., glam::DVec3::Y)))?;
    }
    if clouds {
        renderer.set_volumetric_clouds(Some(gv_render_wgpu::CloudConfig {
            base_height: 12.,
            thickness: 8.,
            frequency: 0.08,
            extinction: 0.3,
            max_distance: 80.,
            ..Default::default()
        }))?;
    }
    if fog {
        renderer.set_volumetric_fog(Some(gv_render_wgpu::FogConfig::default()))?;
    }
    let auto_exposure = std::env::var_os("GV_AUTO_EXPOSURE").is_some();
    let ao = std::env::var_os("GV_AO").is_some();
    if std::env::var_os("GV_SSR").is_some() {
        renderer.set_screen_reflections(Some(ReflectionConfig::default()))?;
    }
    if std::env::var_os("GV_TAA").is_some() {
        renderer.set_temporal_aa(Some(TemporalConfig::default()))?;
    }
    if ao {
        renderer.set_ambient_occlusion(Some(AmbientOcclusionConfig::default()))?;
    }
    let bloom = std::env::var_os("GV_BLOOM").is_some();
    let color_grade = std::env::var_os("GV_COLOR_GRADE").is_some();
    if color_grade {
        renderer.set_color_grade(Some(ColorGrade {
            slope: Vec3::new(1.05, 1., 0.95),
            saturation: 1.1,
            ..Default::default()
        }))?;
    }
    if bloom {
        renderer.set_bloom(Some(BloomConfig::default()))?;
    }
    if auto_exposure {
        renderer.set_auto_exposure(Some(AutoExposureConfig::default()))?;
        renderer.set_exposure_delta_seconds(1. / 60.)?;
    }
    let spot_shadows = std::env::var("GV_SPOT_SHADOW").unwrap_or_default();
    let point_shadows = std::env::var("GV_POINT_SHADOW").unwrap_or_default();
    let points = [
        PointLight { position: Vec3::new(-4., 6., 0.), radius: 20., radiance: Vec3::splat(30.) },
        PointLight { position: Vec3::new(4., 6., 0.), radius: 20., radiance: Vec3::splat(30.) },
    ];
    if !point_shadows.is_empty() {
        renderer.set_clustered_lights(
            Some(gv_render::light_clusters::ClusterConfig {
                width: 256,
                height: 256,
                tile_size: 16,
                depth_slices: 8,
                near: 0.1,
                far: 100.,
                max_links: 4096,
            }),
            points.to_vec(),
        )?;
        if point_shadows != "unshadowed" {
            renderer.set_point_shadows(Some(PointShadowConfig { atlas_size: 512, ..Default::default() }), &[0, 1])?;
        }
    }
    let spot = SpotLight {
        position: Vec3::new(0., 8., 3.),
        direction: Vec3::new(0., -1., -0.3),
        radiance: Vec3::splat(30.),
        range: 30.,
        inner_angle: 0.5,
        outer_angle: 0.8,
    };
    if !spot_shadows.is_empty() {
        renderer.set_spot_light(Some(spot))?;
        renderer.set_spot_shadows(Some(SpotShadowConfig::default()))?;
    }
    let cascades = std::env::var_os("GV_CASCADES").is_some();
    if cascades {
        renderer.set_cascaded_shadows(
            Some(gv_render::shadow_cascades::CascadeConfig {
                near: 0.1,
                far: 100.,
                count: 4,
                resolution: 512,
                split_lambda: 0.7,
                caster_padding: 30.,
            }),
            0.1,
        )?;
    }
    let gpu_occlusion = std::env::var_os("GV_GPU_OCCLUSION").is_some();
    let lod_crossfade = std::env::var_os("GV_GPU_LOD_CROSSFADE").is_some();
    let lod_band = lod_crossfade || std::env::var_os("GV_GPU_LOD_BAND").is_some();
    let gpu_lod = lod_band || std::env::var_os("GV_GPU_LOD").is_some();
    let gpu_culling = gpu_occlusion || gpu_lod || std::env::var_os("GV_GPU_CULLING").is_some();
    renderer.set_gpu_culling(gpu_culling)?;
    renderer.set_gpu_occlusion(gpu_occlusion)?;
    if gpu_lod {
        renderer.set_gpu_lod(Some(if lod_band { (15., 22.) } else { (8., 12.) }))?;
        renderer.set_gpu_lod_crossfade(lod_crossfade)?;
    }
    let water_enabled =
        ["GV_WATER", "GV_WATER_REFLECTIONS", "GV_WATER_ABSORPTION"].iter().any(|key| std::env::var_os(key).is_some());
    let water_reflections = std::env::var_os("GV_WATER_REFLECTIONS").is_some();
    let water_id = if water_enabled {
        use gv_terrain::water::{WaterBody, WaterSurface, Wave};
        let surface = WaterSurface::new(
            0.25,
            vec![
                Wave { direction: glam::DVec2::new(1., 0.4), amplitude: 0.12, wavelength: 5., speed: 1.5, phase: 0. },
                Wave { direction: glam::DVec2::new(-0.3, 1.), amplitude: 0.05, wavelength: 2., speed: 2., phase: 1. },
            ],
        )
        .ok_or("invalid benchmark waves")?;
        let body = WaterBody::new(glam::DVec2::splat(-9.), glam::DVec2::splat(9.), surface)
            .ok_or("invalid benchmark bounds")?;
        let id = renderer.add_water_body(&body, [64, 64], glam::DVec3::ZERO, 0., [0.03, 0.2, 0.25, 0.6], 3.)?;
        if std::env::var_os("GV_WATER_ABSORPTION").is_some() {
            renderer.set_water_absorption(id, Some([0.45, 0.19, 0.12]))?;
        }
        if water_reflections {
            renderer.water_surface(id).ok_or("missing benchmark water")?.set_reflections(
                &renderer.gpu.queue,
                Some(gv_render_wgpu::water_surface::WaterReflectionConfig::default()),
            )?;
        }
        Some(id)
    } else {
        None
    };
    let boxes: Vec<_> = (0..256)
        .map(|i| BoxInstance {
            center: [(i % 16) as f32 - 8., 0., (i / 16) as f32 - 8.],
            half_size: [0.4; 3],
            material: [0.4, 0.6, 0.8, 0.],
            rotation: [0., 0., 0., 1.],
        })
        .collect();
    renderer.upload(&boxes)?;
    let mut cpu_ms = Vec::new();
    let mut gpu_ms = Vec::new();
    let mut wall_ms = Vec::new();
    let mut water_gpu_ms = Vec::new();
    for frame_index in 0..330 {
        let step = frame_index % 33;
        let atmosphere_view = sky || fog || std::env::var_os("GV_ATMOSPHERE_BENCH").is_some();
        let eye = Vec3::new(step as f32 * 0.05 - 5., if atmosphere_view { 2. } else { 10. }, 15.);
        let camera = Camera {
            view: Mat4::look_at_rh(eye, if atmosphere_view { Vec3::new(0., 5., 0.) } else { Vec3::ZERO }, Vec3::Y),
            projection: Mat4::perspective_rh(1.0, 1., 0.1, 100.),
            position: eye,
        };
        let start = Instant::now();
        if let Some(id) = water_id {
            renderer.update_water_body(id, f64::from(frame_index) / 60.)?;
        }
        if spot_shadows == "dynamic" {
            renderer
                .set_spot_light(Some(SpotLight { position: spot.position + Vec3::X * (step as f32 * 0.01), ..spot }))?;
        }
        if point_shadows == "dynamic" {
            let mut moving = points;
            moving[0].position.x += step as f32 * 0.01;
            renderer.update_clustered_lights(&moving)?;
        }
        {
            let mut frame = renderer.frame(&view);
            if let Some(q) = &queries {
                frame.set_timestamps(q)?;
                if water_enabled {
                    frame.set_water_timestamps(q)?;
                }
            }
            frame.begin_frame(camera)?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
        }
        let cpu = start.elapsed().as_secs_f64() * 1000.;
        if let Some(q) = &queries {
            let gpu = &renderer.gpu;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let query_count = if water_enabled { 4 } else { 2 };
            encoder.resolve_query_set(q, 0..query_count, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, u64::from(query_count) * 8);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
            rx.recv_timeout(Duration::from_secs(20))??;
            let data = read.slice(..).get_mapped_range()?;
            let ticks = bytemuck::cast_slice::<u8, u64>(&data);
            let timing = gpu.timestamp_duration(ticks[0], ticks[1]);
            let water_timing = water_enabled.then(|| gpu.timestamp_duration(ticks[2], ticks[3])).flatten();
            drop(data);
            read.unmap();
            let ms = timing.ok_or("invalid GPU timestamp measurement")?.as_secs_f64() * 1000.;
            if water_enabled && frame_index >= 33 {
                water_gpu_ms.push(water_timing.ok_or("invalid water timestamp measurement")?.as_secs_f64() * 1000.);
            }
            if frame_index >= 33 {
                gpu_ms.push(ms);
            }
        } else {
            renderer
                .gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
        }
        if frame_index >= 33 {
            cpu_ms.push(cpu);
            wall_ms.push(start.elapsed().as_secs_f64() * 1000.);
        }
    }
    if let Some(path) = std::env::args_os().nth(1) {
        let gpu = &renderer.gpu;
        let pixels = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("visual readback"),
            size: 256 * 256 * 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &pixels,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1024), rows_per_image: None },
            },
            size,
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        pixels.slice(..).map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
        rx.recv_timeout(Duration::from_secs(20))??;
        let mapped = pixels.slice(..).get_mapped_range()?;
        std::fs::write(path, &mapped[..])?;
        drop(mapped);
        pixels.unmap();
    }
    let workload = if precipitation {
        "boxes-256-precipitation-v1"
    } else if wet {
        "boxes-256-wet-v1"
    } else if clouds {
        "boxes-256-sky-clouds-v1"
    } else if fog {
        "boxes-256-fog-v1"
    } else if sky {
        "boxes-256-sky-v1"
    } else if ao {
        "boxes-256-path-33-horizon-ao-v1"
    } else if color_grade {
        "boxes-256-path-33-color-grade-v1"
    } else if bloom {
        "boxes-256-path-33-bloom-v1"
    } else if auto_exposure {
        "boxes-256-path-33-auto-exposure-v1"
    } else if point_shadows == "dynamic" {
        "boxes-256-path-33-point-shadow-dynamic-v1"
    } else if point_shadows == "unshadowed" {
        "boxes-256-path-33-point-unshadowed-v1"
    } else if !point_shadows.is_empty() {
        "boxes-256-path-33-point-shadow-cached-v1"
    } else if spot_shadows == "dynamic" {
        "boxes-256-path-33-spot-dynamic-v1"
    } else if !spot_shadows.is_empty() {
        "boxes-256-path-33-spot-cached-v1"
    } else if cascades {
        "boxes-256-path-33-cascades-512-v1"
    } else if gpu_lod {
        "boxes-256-path-33-lod-v1"
    } else if gpu_occlusion {
        "boxes-256-path-33-hiz-v1"
    } else if gpu_culling {
        "boxes-256-path-33-gpu-cull-v1"
    } else {
        "boxes-256-path-33-v2"
    };
    let workload = if lod_band { format!("lod-band-{workload}") } else { workload.to_owned() };
    let workload = if lod_crossfade { format!("crossfade-{workload}") } else { workload };
    let workload = if water_reflections {
        format!("water-ssr-{workload}")
    } else if water_enabled {
        format!("water-{workload}")
    } else {
        workload.to_owned()
    };
    println!(
        "{}",
        serde_json_output(
            &cpu_ms,
            &wall_ms,
            enabled.then_some(gpu_ms.as_slice()),
            (enabled && water_enabled).then_some(water_gpu_ms.as_slice()),
            &workload
        )
    );
    Ok(())
}

fn serde_json_output(cpu: &[f64], wall: &[f64], gpu: Option<&[f64]>, water: Option<&[f64]>, workload: &str) -> String {
    let values = |v: &[f64]| v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(",");
    let gpu = gpu.map_or_else(|| "null".to_owned(), |v| format!("[{}]", values(v)));
    let water = water.map_or_else(|| "null".to_owned(), |v| format!("[{}]", values(v)));
    format!(
        "{{\"workload\":\"{workload}\",\"cpu_submit_ms\":[{}],\"wall_ms\":[{}],\"gpu_pass_ms\":{gpu},\"water_draw_gpu_ms\":{water}}}",
        values(cpu),
        values(wall)
    )
}
