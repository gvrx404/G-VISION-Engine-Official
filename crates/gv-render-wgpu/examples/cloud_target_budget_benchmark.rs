//! Smoke-test cloud-history budgeting and lazy target allocation on a headless GPU.
use glam::DVec3;
use gv_render::atmosphere::Atmosphere;
use gv_render_wgpu::{CloudConfig, ForwardRenderer, GpuContext};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 128, 128)?;
    let baseline = renderer.screen_attachment_memory()?.total;
    renderer.set_attachment_budget(Some(baseline))?;
    renderer.set_atmosphere(Some((Atmosphere::default(), 2., DVec3::Y)))?;
    let budget_rejected = renderer.set_volumetric_clouds(Some(CloudConfig::default())).is_err();
    let after_rejection = renderer.screen_attachment_memory()?.total;
    renderer.set_attachment_budget(None)?;
    renderer.set_volumetric_clouds(Some(CloudConfig::default()))?;
    let enabled = renderer.screen_attachment_memory()?;
    renderer.set_volumetric_clouds(None)?;
    let disabled = renderer.screen_attachment_memory()?.total;
    let passed = budget_rejected && after_rejection == baseline && enabled.clouds > 16 && disabled == baseline;
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_bytes\":{baseline},\"cloud_history_bytes\":{},\"enabled_total_bytes\":{},\"disabled_total_bytes\":{disabled},\"budget_rejected\":{budget_rejected},\"passed\":{passed}}}",
        enabled.clouds, enabled.total
    );
    if !passed {
        return Err("cloud target budget or toggle smoke failed".into());
    }
    Ok(())
}
