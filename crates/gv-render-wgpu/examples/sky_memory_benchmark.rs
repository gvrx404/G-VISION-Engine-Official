//! Verify that sky panorama storage grows only for an active solar cycle.
use glam::DVec3;
use gv_render::atmosphere::Atmosphere;
use gv_render_wgpu::{ForwardRenderer, GpuContext};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 32, 32)?;
    let disabled = renderer.sky_texture_bytes();
    let panorama_pixels = [[0.1, 0.2, 0.3, 1.]; 4];
    renderer.set_sky_panorama([2, 2], &panorama_pixels)?;
    let imported_panorama = renderer.sky_texture_bytes();
    renderer.set_atmosphere(Some((Atmosphere::default(), 2., DVec3::Y)))?;
    let normal = renderer.sky_texture_bytes();
    renderer.set_atmosphere_cycle(Atmosphere::default(), 2., 37., 0.2, 48)?;
    let cycle = renderer.sky_texture_bytes();
    renderer.set_atmosphere(Some((Atmosphere::default(), 2., DVec3::Y)))?;
    let after_cycle = renderer.sky_texture_bytes();
    let passed = disabled == 8
        && imported_panorama == 8 + 2 * 2 * 8
        && normal == 128 * 64 * 8
        && cycle == normal * 48
        && after_cycle == normal;
    println!(
        "{{\"adapter\":\"{adapter}\",\"disabled_bytes\":{disabled},\"imported_panorama_bytes\":{imported_panorama},\"normal_bytes\":{normal},\"cycle_48_bytes\":{cycle},\"after_cycle_bytes\":{after_cycle},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("sky storage did not track the active cycle layer count".into());
    }
    Ok(())
}
