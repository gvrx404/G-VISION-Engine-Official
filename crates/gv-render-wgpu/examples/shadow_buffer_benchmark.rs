//! Verify cascade caster and matrix buffer accounting and release.
use gv_render::shadow_cascades::CascadeConfig;
use gv_render_wgpu::{ForwardRenderer, GpuContext};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 128, 64)?;
    let baseline = renderer.shadow_buffer_bytes();
    renderer.set_cascaded_shadows(
        Some(CascadeConfig { near: 0.1, far: 100., count: 2, resolution: 128, split_lambda: 0.5, caster_padding: 10. }),
        0.2,
    )?;
    let enabled = renderer.shadow_buffer_bytes();
    renderer.set_cascaded_shadows(None, 0.)?;
    let released = renderer.shadow_buffer_bytes();
    let passed = baseline > 0 && enabled > baseline && released == baseline;
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_bytes\":{baseline},\"two_cascade_bytes\":{enabled},\"released_bytes\":{released},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("shadow buffer accounting or release smoke failed".into());
    }
    Ok(())
}
