//! Compare bounded planning with the former full-sort strategy on an empty stream.
use gv_terrain::{streaming::RegionStreamer, IVec2Compat, RegionId};
use std::{hint::black_box, time::Instant};

fn legacy(radius: i32, budget: usize) -> Vec<RegionId> {
    let mut candidates = Vec::new();
    for y in -radius..=radius {
        for x in -radius..=radius {
            candidates.push((x * x + y * y, x, y));
        }
    }
    candidates.sort_unstable();
    candidates.into_iter().take(budget).map(|(_, x, y)| RegionId(IVec2Compat { x, y })).collect()
}

fn main() {
    let center = RegionId(IVec2Compat { x: 0, y: 0 });
    let stream = RegionStreamer::new(64, 64).unwrap();
    let iterations = 100;
    for budget in [0, 8, 64] {
        assert_eq!(stream.plan(center, budget).load, legacy(64, budget));
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(legacy(64, black_box(budget)));
        }
        let legacy_ms = start.elapsed().as_secs_f64() * 1000. / f64::from(iterations);
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(stream.plan(center, black_box(budget)));
        }
        let bounded_ms = start.elapsed().as_secs_f64() * 1000. / f64::from(iterations);
        println!("{{\"budget\":{budget},\"legacy_ms\":{legacy_ms:.6},\"bounded_ms\":{bounded_ms:.6}}}");
    }
}
