//! Run with cargo run --release -p gv-render --example frame_graph.
use gv_render::frame_graph::{FrameGraph, ResourceDesc};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let mut graph = FrameGraph::default();
    let desc = ResourceDesc { bytes: 1920 * 1080 * 8, class: 1 };
    let mut previous = graph.resource(desc, true);
    for _ in 0..32 {
        let next = graph.resource(desc, false);
        graph.pass(&[previous], &[next]);
        previous = next;
    }
    let start = Instant::now();
    for _ in 0..1000 {
        black_box(graph.compile().unwrap());
    }
    let compiled = graph.compile().unwrap();
    println!(
        "{{\"workload\":\"frame-graph-chain-32-v1\",\"compilations\":1000,\"elapsed_ms\":{:.6},\"slots\":{}}}",
        start.elapsed().as_secs_f64() * 1000.,
        compiled.slots.len()
    );
}
