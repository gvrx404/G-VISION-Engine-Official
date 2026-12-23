use crate::{BoxInstance, ForwardRenderer, GpuContext};
use glam::{DVec3, Mat4, Vec3};
use gv_render::{
    atmosphere::{sun_direction, Atmosphere},
    Camera, RenderBackend, RenderGraph,
};
use std::time::Duration;
use wgpu::*;

fn capture(renderer: &mut ForwardRenderer, camera: Camera) -> Vec<u8> {
    let gpu = &renderer.gpu;
    let output = gpu.device.create_texture(&TextureDescriptor {
        label: Some("sky test output"),
        size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    {
        let mut frame = renderer.frame(&view);
        frame.begin_frame(camera).unwrap();
        frame.execute(&RenderGraph::forward()).unwrap();
        frame.end_frame().unwrap();
    }
    let gpu = &renderer.gpu;
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64 * 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &read,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) }).unwrap();
    rx.recv_timeout(Duration::from_secs(30)).unwrap().unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
    read.unmap();
    bytes
}

#[test]
#[ignore = "requires a GPU adapter"]
fn atmosphere_background_tracks_sun_and_preserves_geometry() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 2., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1.0, 1., 0.1, 100.),
        position: eye,
    };
    renderer
        .upload(&[BoxInstance {
            center: [0., 2., 0.],
            half_size: [0.5; 3],
            material: [0.6, 0.2, 0.1, 0.],
            rotation: [0., 0., 0., 1.],
        }])
        .unwrap();
    let original = capture(&mut renderer, camera);
    let atmosphere = Atmosphere { solar_irradiance: DVec3::splat(15.), ..Default::default() };
    let sun = sun_direction(45., 0., 12.).unwrap();
    renderer.set_atmosphere(Some((atmosphere, 2., sun))).unwrap();
    let day = capture(&mut renderer, camera);
    assert_ne!(&original[..4], &day[..4], "sky must change");
    let center = (32 * 64 + 32) * 4;
    assert_eq!(&original[center..center + 4], &day[center..center + 4], "sky must remain behind geometry");
    renderer.set_atmosphere(Some((atmosphere, 2., -DVec3::Y))).unwrap();
    let night = capture(&mut renderer, camera);
    assert_ne!(&day[..4], &night[..4], "sun position must affect sky");
    renderer.set_atmosphere(None).unwrap();
    assert_eq!(original, capture(&mut renderer, camera));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn solar_cycle_interpolates_and_wraps() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 0.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, eye + Vec3::new(0., 0.3, 1.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    let atmosphere = Atmosphere { solar_irradiance: DVec3::splat(15.), ..Default::default() };
    assert!(renderer.set_solar_hour(1.).is_err());
    assert!(renderer.set_atmosphere_cycle(atmosphere, 2., 45., 0., 1).is_err());
    renderer.set_atmosphere_cycle(atmosphere, 2., 45., 0., 4).unwrap();
    renderer.set_solar_hour(12.).unwrap();
    let noon = capture(&mut renderer, camera);
    renderer.set_atmosphere(Some((atmosphere, 2., sun_direction(45., 0., 12.).unwrap()))).unwrap();
    assert_eq!(noon, capture(&mut renderer, camera), "sample endpoint must match a static bake");
    renderer.set_atmosphere_cycle(atmosphere, 2., 45., 0., 4).unwrap();
    renderer.set_solar_hour(23.999).unwrap();
    let before = capture(&mut renderer, camera);
    renderer.set_solar_hour(24.001).unwrap();
    let after = capture(&mut renderer, camera);
    assert!(before.iter().zip(after).all(|(&a, b)| a.abs_diff(b) <= 1), "midnight must be continuous");
    assert!(renderer.set_solar_hour(f64::NAN).is_err());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn volumetric_fog_changes_geometry_and_preserves_background() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 2., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    renderer
        .upload(&[BoxInstance {
            center: [0., 2., 0.],
            half_size: [0.5; 3],
            material: [0.6, 0.2, 0.1, 0.],
            rotation: [0., 0., 0., 1.],
        }])
        .unwrap();
    let original = capture(&mut renderer, camera);
    let fog = crate::FogConfig { density: 0.3, height_falloff: 0., ..Default::default() };
    assert!(renderer.set_volumetric_fog(Some(crate::FogConfig { density: f32::NAN, ..fog })).is_err());
    renderer.set_volumetric_fog(Some(fog)).unwrap();
    let fogged = capture(&mut renderer, camera);
    let center = (32 * 64 + 32) * 4;
    assert_ne!(&original[center..center + 4], &fogged[center..center + 4]);
    assert_eq!(&original[..4], &fogged[..4], "background must remain unchanged");
    renderer.set_render_quality(crate::RenderQuality::High);
    let mut adaptive =
        crate::AdaptiveQuality::new(crate::RenderQuality::High, std::time::Duration::from_millis(16), 1, 0).unwrap();
    assert_eq!(
        renderer.update_adaptive_quality(&mut adaptive, Some(std::time::Duration::from_millis(30))),
        Some(crate::RenderQuality::Balanced)
    );
    assert_eq!(renderer.render_sampling(), crate::RenderQuality::Balanced.into());
    renderer.set_render_quality(crate::RenderQuality::Low);
    assert_eq!(renderer.render_sampling().reflections, crate::ReflectionQuality::Low);
    renderer.set_occlusion_quality(crate::OcclusionQuality::High);
    assert_eq!(renderer.render_sampling().occlusion, crate::OcclusionQuality::High);
    assert_eq!(renderer.render_sampling().fog, crate::VolumeQuality::Low);
    for quality in [crate::VolumeQuality::Low, crate::VolumeQuality::High] {
        renderer.set_volume_quality(quality);
        assert_eq!(renderer.render_sampling().clouds, quality);
        assert_eq!(renderer.render_sampling().fog, quality);
        let image = capture(&mut renderer, camera);
        assert_ne!(&original[center..center + 4], &image[center..center + 4]);
        assert_eq!(&original[..4], &image[..4]);
    }
    renderer.set_volumetric_fog(None).unwrap();
    assert_eq!(original, capture(&mut renderer, camera));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn clouds_advect_over_atmosphere() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 0.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, eye + Vec3::new(0., 0.6, 1.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    let clouds = crate::CloudConfig {
        base_height: 5.,
        thickness: 4.,
        frequency: 0.2,
        extinction: 0.5,
        coverage: 0.9,
        max_distance: 50.,
        wind: Vec3::new(1., 0., 0.),
        seed: 42,
    };
    assert!(renderer.set_volumetric_clouds(Some(clouds)).is_err());
    renderer.set_atmosphere(Some((Atmosphere::default(), 2., DVec3::Y))).unwrap();
    let clear = capture(&mut renderer, camera);
    renderer.set_volumetric_clouds(Some(clouds)).unwrap();
    let first = capture(&mut renderer, camera);
    assert_ne!(clear, first);
    for quality in [crate::VolumeQuality::Low, crate::VolumeQuality::High] {
        renderer.set_volume_quality(quality);
        assert_ne!(clear, capture(&mut renderer, camera));
    }
    renderer.set_volume_quality(crate::VolumeQuality::Medium);
    assert!(renderer.set_cirrus_strength(f32::NAN).is_err());
    renderer.set_cirrus_strength(1.).unwrap();
    let with_cirrus = capture(&mut renderer, camera);
    assert_ne!(first, with_cirrus, "high cloud layer should contribute");
    renderer.set_cirrus_strength(0.).unwrap();
    let first = capture(&mut renderer, camera);
    let stable = capture(&mut renderer, camera);
    assert!(first.iter().zip(&stable).all(|(&a, &b)| a.abs_diff(b) <= 1));
    renderer.resize(64, 64).unwrap();
    assert_eq!(first, capture(&mut renderer, camera), "resize resets cloud history");
    renderer.set_cloud_time(1.).unwrap();
    let moved = capture(&mut renderer, camera);
    assert_ne!(first, moved);
    renderer.set_cloud_time(100.).unwrap();
    let before_wind = capture(&mut renderer, camera);
    renderer.update_cloud_weather(clouds.coverage, Vec3::new(20., 0., 0.)).unwrap();
    let after_wind = capture(&mut renderer, camera);
    assert!(
        before_wind.iter().zip(&after_wind).all(|(&a, &b)| a.abs_diff(b) <= 1),
        "changing wind must preserve the current cloud position"
    );
    assert!(renderer.set_cloud_time(f32::NAN).is_err());
    renderer.set_volumetric_clouds(None).unwrap();
    assert_eq!(clear, capture(&mut renderer, camera));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn wet_surfaces_respond_to_weather() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 2., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    renderer
        .upload(&[BoxInstance {
            center: [0., 2., 0.],
            half_size: [0.5; 3],
            material: [0.6, 0.2, 0.1, 0.],
            rotation: [0., 0., 0., 1.],
        }])
        .unwrap();
    let dry = capture(&mut renderer, camera);
    assert!(renderer.set_surface_wetness(f32::NAN).is_err());
    renderer.set_surface_wetness(1.).unwrap();
    let wet = capture(&mut renderer, camera);
    assert_ne!(dry, wet);
    renderer.set_surface_wetness(0.).unwrap();
    assert_eq!(dry, capture(&mut renderer, camera));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn precipitation_sprites_render_and_clear() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 2., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    let clear = capture(&mut renderer, camera);
    let rain = gv_render::precipitation::Precipitation { count: 2048, extent: Vec3::splat(3.), ..Default::default() };
    renderer.update_precipitation(rain, Vec3::new(0., 2., 0.), 1.).unwrap();
    assert_ne!(clear, capture(&mut renderer, camera));
    renderer.upload_sprites(&[]).unwrap();
    assert_eq!(clear, capture(&mut renderer, camera));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn solar_day_sweep_is_continuous() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 0.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, eye + Vec3::new(0., 0.25, 1.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    let atmosphere = Atmosphere { solar_irradiance: DVec3::splat(15.), ..Default::default() };
    renderer.set_atmosphere_cycle(atmosphere, 2., 45., 0., 8).unwrap();
    let mut previous: Option<Vec<u8>> = None;
    let mut first = Vec::new();
    let mut max_step = 0u8;
    for five_minutes in 0..=288 {
        renderer.set_solar_hour(five_minutes as f64 / 12.).unwrap();
        let image = capture(&mut renderer, camera);
        if five_minutes == 0 {
            first = image.clone();
        }
        if let Some(old) = previous {
            max_step = max_step.max(old.iter().zip(&image).map(|(&a, &b)| a.abs_diff(b)).max().unwrap());
        }
        previous = Some(image);
    }
    assert_eq!(first, previous.unwrap(), "24h must wrap to midnight");
    eprintln!("solar sweep maximum 5-minute channel step {max_step}");
    assert!(max_step <= 12, "unexpected discontinuity {max_step}");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn solar_time_updates_scene_lighting() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    // At latitude +45 and zero declination, noon sunlight comes from -Z.
    let eye = Vec3::new(0., 2., -5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 2., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    renderer
        .upload(&[BoxInstance {
            center: [0., 2., 0.],
            half_size: [0.5; 3],
            material: [0.6, 0.2, 0.1, 0.],
            rotation: [0., 0., 0., 1.],
        }])
        .unwrap();
    assert!(renderer.set_solar_time(12., Vec3::ONE).is_err());
    renderer.set_atmosphere_cycle(Atmosphere::default(), 2., 45., 0., 4).unwrap();
    renderer.set_solar_time(12., Vec3::splat(3.)).unwrap();
    let noon = capture(&mut renderer, camera);
    renderer.set_solar_time(0., Vec3::splat(3.)).unwrap();
    let midnight = capture(&mut renderer, camera);
    let center = (32 * 64 + 32) * 4;
    assert_ne!(&noon[center..center + 4], &midnight[center..center + 4]);
    renderer.set_solar_time(24., Vec3::splat(3.)).unwrap();
    assert_eq!(midnight, capture(&mut renderer, camera));
    assert!(renderer.set_solar_time(f64::NAN, Vec3::ONE).is_err());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn weather_scene_day_sweep() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let eye = Vec3::new(0., 2., 5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 3., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    renderer
        .upload(&[BoxInstance {
            center: [0., 2., 0.],
            half_size: [0.5; 3],
            material: [0.6, 0.2, 0.1, 0.],
            rotation: [0., 0., 0., 1.],
        }])
        .unwrap();
    renderer
        .set_atmosphere_cycle(Atmosphere { solar_irradiance: DVec3::splat(15.), ..Default::default() }, 2., 45., 0., 8)
        .unwrap();
    renderer
        .set_volumetric_clouds(Some(crate::CloudConfig {
            base_height: 5.,
            thickness: 4.,
            frequency: 0.2,
            extinction: 0.5,
            coverage: 0.9,
            max_distance: 50.,
            wind: Vec3::ZERO,
            seed: 42,
        }))
        .unwrap();
    renderer.set_volumetric_fog(Some(crate::FogConfig::default())).unwrap();
    renderer.set_surface_wetness(0.5).unwrap();
    let mut previous: Option<Vec<u8>> = None;
    let mut max_step = 0u8;
    for five_minutes in 0..=288 {
        renderer.set_solar_time(five_minutes as f64 / 12., Vec3::splat(3.)).unwrap();
        let image = capture(&mut renderer, camera);
        if let Some(old) = previous {
            max_step = max_step.max(old.iter().zip(&image).map(|(&a, &b)| a.abs_diff(b)).max().unwrap());
        }
        previous = Some(image);
    }
    eprintln!("weather scene maximum 5-minute channel step {max_step}");
    assert!(max_step <= 32, "unexpected discontinuity {max_step}");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn hdr_panorama_is_visible_and_can_be_replaced() {
    let gpu = GpuContext::headless().unwrap();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
    let camera = Camera {
        view: Mat4::look_at_rh(Vec3::ZERO, Vec3::Z, Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: Vec3::ZERO,
    };
    let original = capture(&mut renderer, camera);
    renderer.set_sky_panorama([2, 2], &[[2., 0.1, 0.1, 1.]; 4]).unwrap();
    let red = capture(&mut renderer, camera);
    assert_ne!(original, red);
    assert!(renderer.set_sky_panorama([2, 2], &[[f32::NAN; 4]; 4]).is_err());
    assert_eq!(red, capture(&mut renderer, camera));
    renderer.set_atmosphere(None).unwrap();
    assert_eq!(original, capture(&mut renderer, camera));
}
