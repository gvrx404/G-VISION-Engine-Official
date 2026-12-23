//! CPU-only traversal benchmark. No disk or GPU work is included.
use gv_terrain::streaming::RegionStreamer;
use gv_terrain::{IVec2Compat, RegionId};
use std::hint::black_box;
use std::time::Instant;

fn workload() -> (usize, usize) {
    let mut stream = RegionStreamer::new(4, 6).unwrap();
    let mut loads = 0;
    let mut unloads = 0;
    for step in 0..256 {
        let center = RegionId(IVec2Compat { x: step / 4, y: (step / 16) % 4 });
        black_box(stream.cancel_outside(center));
        let plan = stream.plan(center, 32);
        for region in plan.unload {
            stream.mark_unloaded(region);
            unloads += 1;
        }
        for ticket in stream.reserve(center, 32, 32) {
            assert!(stream.complete(ticket, true));
            loads += 1;
        }
    }
    (loads, unloads)
}

fn main() {
    for _ in 0..2 {
        black_box(workload());
    }
    let mut samples = Vec::new();
    let mut counts = (0, 0);
    for _ in 0..10 {
        let start = Instant::now();
        counts = black_box(workload());
        samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
    }
    println!(
        "{{\"workload\":\"terrain-stream-planning-256-v1\",\"loads\":{},\"unloads\":{},\"planning_ms\":[{}]}}",
        counts.0,
        counts.1,
        samples.join(",")
    );
}
