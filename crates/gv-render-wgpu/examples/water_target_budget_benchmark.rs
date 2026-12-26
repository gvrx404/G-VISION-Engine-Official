//! Smoke-test water refraction target accounting and first-surface budget rejection.
use gv_render_wgpu::{ForwardRenderer, GpuContext};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 128, 128)?;
    let baseline = renderer.screen_attachment_memory()?.total;
    let baseline_gpu = renderer.tracked_gpu_memory_bytes()?;
    let fallback = renderer.screen_attachment_memory()?.water_refraction;
    renderer.set_attachment_budget(Some(baseline))?;
    let mesh = gv_terrain::water::WaterMesh {
        positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
        normals: vec![[0., 0., 1.]; 3],
        indices: vec![0, 1, 2],
    };
    let budget_rejected = renderer.add_water(&mesh, [0.1, 0.2, 0.3, 0.7], 4.).is_err();
    let after_rejection = renderer.screen_attachment_memory()?.total;
    renderer.set_attachment_budget(None)?;
    let id = renderer.add_water(&mesh, [0.1, 0.2, 0.3, 0.7], 4.)?;
    let enabled = renderer.screen_attachment_memory()?;
    let enabled_gpu = renderer.tracked_gpu_memory_bytes()?;
    let water_parameters = renderer.water_parameter_buffer_bytes();
    renderer.remove_water(id)?;
    let disabled = renderer.screen_attachment_memory()?;
    let released_gpu = renderer.tracked_gpu_memory_bytes()?;
    let released_parameters = renderer.water_parameter_buffer_bytes();
    let passed = budget_rejected
        && after_rejection == baseline
        && enabled.water_refraction == 128 * 128 * 8
        && enabled.total - disabled.total == enabled.water_refraction - fallback
        && water_parameters > 0
        && released_parameters == 0
        && enabled_gpu > baseline_gpu
        && released_gpu == baseline_gpu
        && disabled.total == baseline;
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_bytes\":{baseline},\"fallback_bytes\":{fallback},\"water_scene_bytes\":{},\"water_parameters_bytes\":{water_parameters},\"released_parameters_bytes\":{released_parameters},\"enabled_total_bytes\":{},\"disabled_total_bytes\":{},\"baseline_gpu_bytes\":{baseline_gpu},\"enabled_gpu_bytes\":{enabled_gpu},\"released_gpu_bytes\":{released_gpu},\"budget_rejected\":{budget_rejected},\"passed\":{passed}}}",
        enabled.water_refraction, enabled.total, disabled.total
    );
    if !passed {
        return Err("water target budget or lifecycle smoke failed".into());
    }
    Ok(())
}
