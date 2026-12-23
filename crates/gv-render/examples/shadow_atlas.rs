//! Exercise stable local-shadow atlas allocations over a changing light set.
use gv_render::shadow_atlas::{LocalShadowKind, ShadowAtlas, ShadowRequest};
use std::time::Instant;

fn main() {
    let mut atlas = ShadowAtlas::new(4096, 64, 2).unwrap();
    let mut requests: Vec<_> = (0..256)
        .map(|id| ShadowRequest {
            light_id: id,
            kind: if id % 8 == 0 { LocalShadowKind::Point } else { LocalShadowKind::Spot },
            tile_size: if id % 4 == 0 { 128 } else { 64 },
        })
        .collect();
    let start = Instant::now();
    let mut allocations = 0;
    for frame in 0..120 {
        requests[255].light_id = 255 + frame;
        let changes = atlas.reconcile(&requests).unwrap();
        allocations += changes.allocated.len();
        std::hint::black_box(&atlas);
    }
    println!(
        "{{\"workload\":\"local-shadow-atlas-256-v1\",\"frames\":120,\"allocations\":{allocations},\"wall_ms\":{:.6}}}",
        start.elapsed().as_secs_f64() * 1000.
    );
}
