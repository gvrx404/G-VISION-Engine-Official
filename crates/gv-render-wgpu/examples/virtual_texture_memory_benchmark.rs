//! Verify physical page, table, and feedback memory accounting and release.
use gv_render_wgpu::{virtual_texture::VirtualTexture, ForwardRenderer, GpuContext};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let root = vec![255; 64 * 64 * 4];
    let virtual_texture = VirtualTexture::new(&gpu, 4, 8, 64, &root)?;
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 128, 64)?;
    let baseline = renderer.virtual_material_memory_bytes();
    let baseline_cpu = renderer.virtual_material_cpu_memory_bytes();
    renderer.set_virtual_material(Some(virtual_texture))?;
    let enabled = renderer.virtual_material_memory_bytes();
    let enabled_cpu = renderer.virtual_material_cpu_memory_bytes();
    renderer.set_virtual_material(None)?;
    let released = renderer.virtual_material_memory_bytes();
    let released_cpu = renderer.virtual_material_cpu_memory_bytes();
    let passed = baseline == 0
        && baseline_cpu == 0
        && enabled > 8 * 64 * 64 * 4
        && enabled_cpu > 0
        && released == baseline
        && released_cpu == baseline_cpu;
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_bytes\":{baseline},\"enabled_bytes\":{enabled},\"released_bytes\":{released},\"baseline_cpu_bytes\":{baseline_cpu},\"enabled_cpu_bytes\":{enabled_cpu},\"released_cpu_bytes\":{released_cpu},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("virtual material memory accounting or release smoke failed".into());
    }
    Ok(())
}
