//! Benchmark reuse of frame graph buffer slots.
use gv_render::frame_graph::{FrameGraph, ResourceDesc};
use gv_render_wgpu::{transient_buffers::TransientBuffers, GpuContext};
use std::hint::black_box;
use std::time::Instant;
use wgpu::BufferUsages;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let mut graph = FrameGraph::default();
    let mut previous = graph.resource(ResourceDesc { bytes: 4096, class: 0 }, true);
    for _ in 0..32 {
        let next = graph.resource(ResourceDesc { bytes: 4096, class: 0 }, false);
        graph.pass(&[previous], &[next]);
        previous = next;
    }
    let compiled = graph.compile().map_err(|e| format!("{e:?}"))?;
    let classes = [BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC];
    let mut pool = TransientBuffers::default();
    pool.prepare(&gpu.device, &compiled, &classes)?;
    let start = Instant::now();
    for _ in 0..10_000 {
        pool.prepare(&gpu.device, &compiled, &classes)?;
        black_box(&pool);
    }
    println!(
        "{{\"workload\":\"transient-reuse-32-v1\",\"prepares\":10000,\"slots\":{},\"elapsed_ms\":{:.6}}}",
        pool.slot_count(),
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}
