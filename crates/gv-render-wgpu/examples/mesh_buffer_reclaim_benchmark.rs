//! Confirm that a large retained mesh batch releases excess GPU buffer capacity after shrinking.
use gv_render_wgpu::{ForwardRenderer, GpuContext, MeshVertex};
use wgpu::TextureFormat;

fn vertex(position: [f32; 3]) -> MeshVertex {
    MeshVertex {
        position,
        normal: [0., 1., 0.],
        material: [1.; 4],
        uv: [0.; 2],
        alpha: [1., 0.],
        double_sided: 0,
        emissive: [0.; 3],
        pbr: [0.5, 0.5],
        uv_mr: [0.; 2],
        uv_emissive: [0.; 2],
        uv_normal: [0.; 2],
        uv_occlusion: [0.; 2],
        map_factors: [0.; 2],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 32, 32)?;
    let large_vertices = vec![vertex([0., 0., 0.]); 131_072];
    renderer.upload_mesh(&large_vertices, &[0, 1, 2])?;
    let large_bytes = renderer.mesh_buffer_bytes();
    let large_cpu_bytes = renderer.mesh_cpu_buffer_bytes();
    renderer.upload_mesh(&large_vertices[..90_000], &[0, 1, 2])?;
    let moderate_bytes = renderer.mesh_buffer_bytes();
    let moderate_cpu_bytes = renderer.mesh_cpu_buffer_bytes();
    renderer.upload_mesh(&large_vertices[..3], &[0, 1, 2])?;
    let shrunk_bytes = renderer.mesh_buffer_bytes();
    let shrunk_cpu_bytes = renderer.mesh_cpu_buffer_bytes();
    let released_bytes = large_bytes.saturating_sub(shrunk_bytes);
    let released_cpu_bytes = large_cpu_bytes.saturating_sub(shrunk_cpu_bytes);
    let passed = moderate_bytes == large_bytes
        && moderate_cpu_bytes == large_cpu_bytes
        && large_bytes > shrunk_bytes.saturating_mul(2)
        && large_cpu_bytes > shrunk_cpu_bytes.saturating_mul(2)
        && released_bytes > 8_000_000;
    println!(
        "{{\"adapter\":\"{adapter}\",\"large_mesh_buffer_bytes\":{large_bytes},\"moderate_mesh_buffer_bytes\":{moderate_bytes},\"shrunk_mesh_buffer_bytes\":{shrunk_bytes},\"released_bytes\":{released_bytes},\"large_mesh_cpu_buffer_bytes\":{large_cpu_bytes},\"moderate_mesh_cpu_buffer_bytes\":{moderate_cpu_bytes},\"shrunk_mesh_cpu_buffer_bytes\":{shrunk_cpu_bytes},\"released_cpu_bytes\":{released_cpu_bytes},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("mesh buffers retained excessive capacity after shrinking".into());
    }
    Ok(())
}
