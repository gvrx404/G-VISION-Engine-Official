//! Measure CPU submission and GPU synchronization for mesh vertex updates.
use gv_render_wgpu::{ForwardRenderer, GpuContext, MeshVertex};
use std::time::{Duration, Instant};
use wgpu::{PollType, TextureFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 64, 64)?;
    let count = 99_999usize;
    let mut vertices = vec![<MeshVertex as bytemuck::Zeroable>::zeroed(); count];
    for (i, v) in vertices.iter_mut().enumerate() {
        v.position = [(i % 1000) as f32, 0., (i / 1000) as f32];
    }
    let indices: Vec<_> = (0..count as u32).collect();
    renderer.upload_mesh(&vertices, &indices)?;
    let mut measure = |partial: bool| -> Result<f64, Box<dyn std::error::Error>> {
        let mut samples = Vec::new();
        for iteration in 0..23 {
            vertices[1000].position[1] = (iteration % 2) as f32;
            let start = Instant::now();
            if partial {
                renderer.update_mesh_vertex_range(1000, &vertices[1000..1256])?;
            } else {
                renderer.update_mesh_vertices(&vertices)?;
            }
            renderer.gpu.queue.submit([]);
            renderer
                .gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
            if iteration >= 3 {
                samples.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[18])
    };
    let full = measure(false)?;
    let partial = measure(true)?;
    println!("{{\"vertices\":{count},\"partial_vertices\":256,\"samples\":20,\"full_p95_ms\":{full:.4},\"partial_p95_ms\":{partial:.4}}}");
    Ok(())
}
