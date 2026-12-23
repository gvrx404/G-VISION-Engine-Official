//! Benchmark reuse checks for graph texture slots.
use gv_render::frame_graph::{FrameGraph, ResourceDesc};
use gv_render_wgpu::{
    transient_textures::{TextureClass, TransientTextures},
    GpuContext,
};
use std::hint::black_box;
use std::time::Instant;
use wgpu::{TextureFormat, TextureUsages};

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
    let classes = [TextureClass {
        width: 32,
        height: 32,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
    }];
    let mut pool = TransientTextures::default();
    pool.prepare(&gpu.device, &compiled, &classes)?;
    let start = Instant::now();
    for _ in 0..10_000 {
        pool.prepare(&gpu.device, &compiled, &classes)?;
        black_box(&pool);
    }
    println!(
        "{{\"workload\":\"transient-texture-reuse-32-v1\",\"prepares\":10000,\"slots\":{},\"elapsed_ms\":{:.6}}}",
        pool.slot_count(),
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}
