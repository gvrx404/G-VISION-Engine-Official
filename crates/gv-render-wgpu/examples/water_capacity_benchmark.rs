//! Verify explicit release of retained water index-buffer and diff-scratch capacity.
use gv_render_wgpu::{water_surface::WaterRenderer, GpuContext};
use gv_terrain::water::WaterMesh;
use wgpu::TextureFormat;

fn grid_mesh(side: usize) -> WaterMesh {
    let mut positions = Vec::with_capacity(side * side);
    let normals = vec![[0., 1., 0.]; side * side];
    for z in 0..side {
        for x in 0..side {
            positions.push([x as f32, 0., z as f32]);
        }
    }
    let mut indices = Vec::with_capacity((side - 1) * (side - 1) * 6);
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let a = (z * side + x) as u32;
            let b = a + 1;
            let c = a + side as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    WaterMesh { positions, normals, indices }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let initial = grid_mesh(128);
    let mut water = WaterRenderer::new(&gpu, &initial, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float)?;
    let compact =
        WaterMesh { positions: initial.positions.clone(), normals: initial.normals.clone(), indices: vec![0, 128, 1] };
    water.update_mesh(&gpu, &compact)?;

    let gpu_before = water.geometry_buffer_bytes();
    let cpu_before = water.retained_cpu_update_capacity_bytes()?;
    let (gpu_released, cpu_released) = water.trim_geometry_capacity(&gpu)?;
    let gpu_after = water.geometry_buffer_bytes();
    let cpu_after = water.retained_cpu_update_capacity_bytes()?;
    let passed = gpu_released > 0 && cpu_released > 0 && gpu_after < gpu_before && cpu_after < cpu_before;
    println!(
        "{{\"adapter\":\"{}\",\"gpu_before\":{},\"gpu_after\":{},\"gpu_released\":{},\"cpu_before\":{},\"cpu_after\":{},\"cpu_released\":{},\"passed\":{}}}",
        gpu.adapter_name(), gpu_before, gpu_after, gpu_released, cpu_before, cpu_after, cpu_released, passed
    );
    if !passed {
        return Err("water capacity trim did not release both GPU and CPU memory".into());
    }
    Ok(())
}
