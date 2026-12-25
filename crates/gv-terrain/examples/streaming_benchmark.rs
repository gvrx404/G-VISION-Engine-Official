//! CPU-only traversal benchmark. No disk or GPU work is included.
use gv_terrain::streaming::RegionStreamer;
use gv_terrain::{IVec2Compat, RegionId};
use std::hint::black_box;
use std::time::Instant;

fn reused_workload() -> (usize, usize, usize) {
    let mut stream = RegionStreamer::new(4, 6).unwrap();
    let mut loads = 0;
    let mut unloads = 0;
    let mut cancelled = Vec::new();
    let mut candidates = Vec::new();
    let mut tickets = Vec::new();
    for step in 0..256 {
        let center = RegionId(IVec2Compat { x: step / 4, y: (step / 16) % 4 });
        stream.cancel_outside_into(center, &mut cancelled);
        black_box(&cancelled);
        stream.unload_candidates_into(center, &mut candidates);
        for region in candidates.iter().copied() {
            stream.mark_unloaded(region);
            unloads += 1;
        }
        stream.reserve_into(center, 32, 32, &mut tickets);
        for ticket in tickets.iter().copied() {
            assert!(stream.complete(ticket, true));
            loads += 1;
        }
    }
    let output_capacity_bytes = cancelled
        .capacity()
        .saturating_mul(std::mem::size_of::<gv_terrain::streaming::LoadTicket>())
        .saturating_add(candidates.capacity().saturating_mul(std::mem::size_of::<RegionId>()))
        .saturating_add(tickets.capacity().saturating_mul(std::mem::size_of::<gv_terrain::streaming::LoadTicket>()))
        .saturating_add(stream.scratch_capacity_bytes());
    (loads, unloads, output_capacity_bytes)
}

fn allocating_workload() -> (usize, usize) {
    let mut stream = RegionStreamer::new(4, 6).unwrap();
    let mut loads = 0;
    let mut unloads = 0;
    for step in 0..256 {
        let center = RegionId(IVec2Compat { x: step / 4, y: (step / 16) % 4 });
        black_box(stream.cancel_outside(center));
        for region in stream.unload_candidates(center) {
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
        black_box(allocating_workload());
        black_box(reused_workload());
    }
    let mut allocating_samples = Vec::new();
    let mut reused_samples = Vec::new();
    let allocating_counts = black_box(allocating_workload());
    let reused_counts = black_box(reused_workload());
    assert_eq!(allocating_counts, (reused_counts.0, reused_counts.1));
    for _ in 0..10 {
        let start = Instant::now();
        assert_eq!(black_box(allocating_workload()), allocating_counts);
        allocating_samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        let start = Instant::now();
        let reused = black_box(reused_workload());
        assert_eq!((reused.0, reused.1), allocating_counts);
        assert_eq!(reused.2, reused_counts.2);
        reused_samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
    }
    println!(
        "{{\"workload\":\"terrain-stream-planning-256-v2\",\"loads\":{},\"unloads\":{},\"reused_output_capacity_bytes\":{},\"allocating_ms\":[{}],\"reused_ms\":[{}]}}",
        allocating_counts.0,
        allocating_counts.1,
        reused_counts.2,
        allocating_samples.join(","),
        reused_samples.join(",")
    );
}
