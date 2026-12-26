//! Verify retained water-body and generated-grid CPU payload accounting.
use glam::{DVec2, DVec3};
use gv_render_wgpu::{ForwardRenderer, GpuContext};
use gv_terrain::water::{WaterBody, WaterSurface, Wave};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 128, 128)?;
    let baseline = renderer.tracked_cpu_memory_bytes()?;
    let surface =
        WaterSurface::new(0., vec![Wave { direction: DVec2::X, amplitude: 0.2, wavelength: 4., speed: 1., phase: 0. }])
            .ok_or("failed to create benchmark water surface")?;
    let body =
        WaterBody::new(DVec2::splat(-8.), DVec2::splat(8.), surface).ok_or("failed to create benchmark water body")?;
    let id = renderer.add_water_body(&body, [32, 32], DVec3::ZERO, 0., [0.1, 0.2, 0.3, 0.6], 0.)?;
    let registered = renderer.tracked_cpu_memory_bytes()?;
    renderer.update_water_body(id, 0.5)?;
    let sampled_grid = renderer.tracked_cpu_memory_bytes()?;
    renderer.remove_water(id)?;
    let released = renderer.tracked_cpu_memory_bytes()?;
    let passed = registered > baseline && sampled_grid > registered && released == baseline;
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_cpu_bytes\":{baseline},\"registered_cpu_bytes\":{registered},\"sampled_grid_cpu_bytes\":{sampled_grid},\"released_cpu_bytes\":{released},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("water retained CPU payload accounting failed".into());
    }
    Ok(())
}
