use glam::{Mat4, Vec3};
use gv_net::{
    weather::{WeatherSample, WeatherTransition},
    Tick,
};
use gv_render::{atmosphere::Atmosphere, precipitation::Precipitation, Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{CloudConfig, FogConfig, ForwardRenderer, GpuContext};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let transition = WeatherTransition {
        start: Tick(0),
        duration_ticks: 120,
        seed: 42,
        from: WeatherSample { cloud: 12000, temperature: 1800, ..Default::default() },
        to: WeatherSample {
            cloud: 58000,
            fog: 18000,
            precipitation: 40000,
            wetness: 50000,
            wind_east: 300,
            temperature: 800,
            ..Default::default()
        },
    };
    let weather = WeatherTransition::decode(&transition.encode()).ok_or("invalid weather packet")?;
    let gpu = GpuContext::headless()?;
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("weather preview"),
        size: Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 128, 128)?;
    renderer.set_atmosphere_cycle(Atmosphere::default(), 2., 45., 0., 4)?;
    renderer.set_volumetric_clouds(Some(CloudConfig {
        base_height: 5.,
        thickness: 4.,
        frequency: 0.2,
        extinction: 0.5,
        max_distance: 50.,
        seed: weather.seed,
        ..Default::default()
    }))?;
    let eye = Vec3::new(0., 2., 5.);
    let camera = Camera {
        view: Mat4::look_at_rh(eye, Vec3::new(0., 4., 0.), Vec3::Y),
        projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        position: eye,
    };
    for tick in 0..=120 {
        let sample = weather.sample(Tick(tick));
        let unit = |v: u16| f32::from(v) / 65535.;
        let wind = Vec3::new(f32::from(sample.wind_east) * 0.01, 0., f32::from(sample.wind_north) * 0.01);
        renderer.set_solar_time(6. + tick as f64 / 20., Vec3::ONE)?;
        renderer.update_cloud_weather(unit(sample.cloud), wind)?;
        renderer.set_cloud_time(tick as f32 / 60.)?;
        renderer.set_volumetric_fog(Some(FogConfig { density: unit(sample.fog) * 0.05, ..Default::default() }))?;
        renderer.set_surface_wetness(unit(sample.wetness))?;
        renderer.update_precipitation(
            Precipitation {
                intensity: unit(sample.precipitation),
                snow_fraction: unit(sample.snow_fraction),
                wind,
                seed: weather.seed,
                ..Default::default()
            },
            eye,
            tick as f64 / 60.,
        )?;
        let mut frame = renderer.frame(&view);
        frame.begin_frame(camera)?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
    }
    renderer
        .gpu
        .device
        .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(30)) })?;
    println!("Rendered 121 authoritative weather samples");
    Ok(())
}
