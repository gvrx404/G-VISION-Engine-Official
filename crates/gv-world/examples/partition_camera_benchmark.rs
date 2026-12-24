use glam::DVec2;
use gv_world::partition::{Cell, CellManifest, WorldPartition};
use std::{
    collections::{BTreeMap, HashSet},
    hint::black_box,
    time::Instant,
};

fn column_scan(
    cells: &BTreeMap<Cell, ()>,
    center: Cell,
    load_radius: u32,
    keep_radius: u32,
    previous: &[Cell],
) -> Vec<Cell> {
    let previous: HashSet<_> = previous.iter().copied().collect();
    let mut selected = Vec::new();
    let low = Cell { x: center.x.saturating_sub(keep_radius as i32), z: i32::MIN };
    let high = Cell { x: center.x.saturating_add(keep_radius as i32), z: i32::MAX };
    for (&cell, _) in cells.range(low..=high) {
        let dx = (i64::from(cell.x) - i64::from(center.x)).abs();
        let dz = (i64::from(cell.z) - i64::from(center.z)).abs();
        let distance = dx.max(dz);
        if distance <= i64::from(load_radius) || (distance <= i64::from(keep_radius) && previous.contains(&cell)) {
            selected.push((i128::from(dx).pow(2) + i128::from(dz).pow(2), cell));
        }
    }
    selected.sort_unstable();
    selected.into_iter().map(|(_, cell)| cell).collect()
}

fn percentile(samples: &[u128], percent: usize) -> u128 {
    samples[(samples.len() * percent).div_ceil(100) - 1]
}

fn measure(mut sample: impl FnMut()) -> (u128, u128) {
    const BATCH: usize = 64;
    for _ in 0..8 {
        for _ in 0..BATCH {
            sample();
        }
    }
    let mut times = Vec::with_capacity(128);
    for _ in 0..128 {
        let start = Instant::now();
        for _ in 0..BATCH {
            sample();
        }
        times.push(start.elapsed().as_nanos() / BATCH as u128);
    }
    times.sort_unstable();
    (percentile(&times, 50), percentile(&times, 95))
}

fn main() {
    let cells: Vec<_> = (0..500).flat_map(|x| (0..200).map(move |z| Cell { x, z })).collect();
    let cell_index: BTreeMap<_, _> = cells.iter().copied().map(|cell| (cell, ())).collect();
    let partition = WorldPartition::new(
        DVec2::ZERO,
        1.,
        cells.iter().copied().map(|cell| (cell, CellManifest::default())).collect(),
    )
    .expect("valid benchmark partition");
    let center = Cell { x: 250, z: 100 };
    let previous = partition.camera_roots(DVec2::new(249.5, 100.5), 2, 4, &[]).expect("valid roots");
    let reference = column_scan(&cell_index, center, 2, 4, &previous);
    let bounded = partition.camera_roots(DVec2::new(250.5, 100.5), 2, 4, &previous).expect("valid roots");
    assert_eq!(bounded, reference, "camera query changed root selection");

    let (scan_p50, scan_p95) = measure(|| {
        black_box(column_scan(&cell_index, center, 2, 4, &previous));
    });
    let (range_p50, range_p95) = measure(|| {
        black_box(partition.camera_roots(DVec2::new(250.5, 100.5), 2, 4, &previous));
    });
    println!(
        "{{\"cells\":{},\"load_radius\":2,\"keep_radius\":4,\"samples_per_method\":128,\"queries_per_sample\":64,\"warmup_queries_per_method\":512,\"column_scan_p50_ns\":{},\"column_scan_p95_ns\":{},\"bounded_query_p50_ns\":{},\"bounded_query_p95_ns\":{}}}",
        cells.len(), scan_p50, scan_p95, range_p50, range_p95
    );
}
