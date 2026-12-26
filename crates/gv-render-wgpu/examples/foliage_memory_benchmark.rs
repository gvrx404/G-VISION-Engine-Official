//! Measure retained GPU texture/buffer payload and CPU upload scratch for foliage assets.
use gv_render_wgpu::{
    instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance},
    ForwardRenderer, GpuContext,
};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let vertices = [
        InstanceVertex { position: [0., 0., 0.], normal: [0., 1., 0.], color: [1.; 4], uv: [0., 0.] },
        InstanceVertex { position: [1., 0., 0.], normal: [0., 1., 0.], color: [1.; 4], uv: [1., 0.] },
        InstanceVertex { position: [0., 1., 0.], normal: [0., 1., 0.], color: [1.; 4], uv: [0., 1.] },
    ];
    let mut mesh =
        InstancedMesh::new(&gpu, &vertices, &[0, 1, 2], 128, TextureFormat::Rgba16Float, TextureFormat::Depth32Float)?;
    let baseline = mesh.gpu_memory_bytes();
    let cpu_baseline = mesh.cpu_memory_bytes();
    let instances = [MeshInstance { position: [0., 0., 0.], scale: 1., rotation: [0., 0., 0., 1.] }; 96];
    mesh.upload_with_validity(&gpu.queue, &instances, &instances, &[true; 96])?;
    let populated = mesh.gpu_memory_bytes();
    let cpu_populated = mesh.cpu_memory_bytes();
    let normal = vec![128; 64 * 32 * 4];
    let orm = vec![192; 64 * 32 * 4];
    mesh.set_pbr_maps(&gpu, 64, 32, &normal, &orm)?;
    let pbr = mesh.gpu_memory_bytes();
    let color = vec![255; 128 * 64 * 4];
    mesh.set_texture(&gpu, 128, 64, &color, 0.5)?;
    let textured = mesh.gpu_memory_bytes();
    mesh.set_texture(&gpu, 1, 1, &[255; 4], 0.5)?;
    mesh.set_pbr_maps(&gpu, 1, 1, &[128, 128, 255, 255], &[255, 230, 0, 255])?;
    let replaced = mesh.gpu_memory_bytes();
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("foliage accounting output"),
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let output_view = output.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64)?;
    let renderer_gpu = renderer.tracked_gpu_memory_bytes()?;
    let renderer_cpu = renderer.tracked_cpu_memory_bytes()?;
    let mut frame = renderer.frame(&output_view);
    frame.set_foliage([&mesh])?;
    let frame_gpu = frame.tracked_gpu_memory_bytes()?;
    let frame_cpu = frame.tracked_cpu_memory_bytes()?;
    let passed = baseline > 0
        && populated == baseline
        && pbr > populated
        && textured > pbr
        && replaced == populated
        && cpu_populated > cpu_baseline
        && frame_gpu == renderer_gpu.saturating_add(mesh.gpu_memory_bytes())
        && frame_cpu == renderer_cpu.saturating_add(mesh.cpu_memory_bytes() as usize);
    println!(
        "{{\"adapter\":\"{adapter}\",\"baseline_gpu_bytes\":{baseline},\"populated_gpu_bytes\":{populated},\"pbr_gpu_bytes\":{pbr},\"textured_gpu_bytes\":{textured},\"replaced_gpu_bytes\":{replaced},\"baseline_cpu_bytes\":{cpu_baseline},\"populated_cpu_bytes\":{cpu_populated},\"frame_gpu_bytes\":{frame_gpu},\"frame_cpu_bytes\":{frame_cpu},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("foliage memory accounting smoke failed".into());
    }
    Ok(())
}
