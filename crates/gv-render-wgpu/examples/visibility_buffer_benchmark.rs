//! Verify persistent draw, culling, Hi-Z and LOD buffer accounting on a headless GPU.
use gv_render_wgpu::{ForwardRenderer, GpuContext};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 128, 64)?;
    let baseline = renderer.visibility_buffer_bytes();
    let baseline_cpu = renderer.visibility_cpu_buffer_bytes();
    let boxes = (0..64)
        .map(|index| gv_render_wgpu::BoxInstance {
            center: [index as f32, 0., 0.],
            half_size: [0.5; 3],
            material: [0.7, 0.7, 0.7, 0.],
            rotation: [0., 0., 0., 1.],
        })
        .collect::<Vec<_>>();
    renderer.upload(&boxes)?;
    let populated_cpu = renderer.visibility_cpu_buffer_bytes();
    renderer.set_gpu_culling(true)?;
    let culling = renderer.visibility_buffer_bytes();
    let culling_cpu = renderer.visibility_cpu_buffer_bytes();
    renderer.set_gpu_occlusion(true)?;
    let occlusion = renderer.visibility_buffer_bytes();
    renderer.set_gpu_occlusion(false)?;
    let after_occlusion_release = renderer.visibility_buffer_bytes();
    renderer.set_gpu_lod(Some((20., 80.)))?;
    let lod = renderer.visibility_buffer_bytes();
    renderer.set_gpu_lod(None)?;
    let after_lod_release = renderer.visibility_buffer_bytes();
    renderer.set_gpu_culling(false)?;
    let released = renderer.visibility_buffer_bytes();
    renderer.upload(&[])?;
    let retained_cpu = renderer.visibility_cpu_buffer_bytes();
    let passed = baseline > 0
        && culling > baseline
        && occlusion > culling
        && after_occlusion_release == culling
        && lod > culling
        && after_lod_release == culling
        && released == baseline
        && populated_cpu > baseline_cpu
        && culling_cpu >= populated_cpu
        && retained_cpu >= populated_cpu;
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_bytes\":{baseline},\"culling_bytes\":{culling},\"occlusion_bytes\":{occlusion},\"lod_bytes\":{lod},\"released_bytes\":{released},\"baseline_cpu_bytes\":{baseline_cpu},\"populated_cpu_bytes\":{populated_cpu},\"culling_cpu_bytes\":{culling_cpu},\"retained_cpu_bytes\":{retained_cpu},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("visibility buffer accounting or release smoke failed".into());
    }
    Ok(())
}
