//! CPU-only water grid sampling benchmark. No GPU upload or rendering.
use glam::{DVec2, DVec3};
use gv_terrain::water::{WaterSurface, WaterVertices, Wave};
use std::{hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let parse = |index: usize, default: u32| -> u32 {
        args.get(index).map(|s| s.parse().expect("expected positive integer")).unwrap_or(default)
    };
    let cells = parse(0, 256);
    let frames = parse(1, 60);
    assert!((1..=700).contains(&cells) && (2..=1000).contains(&frames));
    let waves = (0..8)
        .map(|i| Wave {
            direction: DVec2::new(1. + f64::from(i), 3. - f64::from(i)),
            amplitude: 0.3 / (1. + f64::from(i)),
            wavelength: 8. + f64::from(i) * 4.,
            speed: 0.5 + f64::from(i) * 0.2,
            phase: f64::from(i),
        })
        .collect();
    let water = WaterSurface::new(10., waves).unwrap();
    let min = DVec2::new(1000., -1000.);
    let max = min + DVec2::splat(256.);
    let origin = DVec3::new(1000., 0., -1000.);
    let mut scratch = WaterVertices::default();
    let mut allocating = Vec::new();
    let mut reused = Vec::new();
    let mut checksum = 0f64;
    // Warm both paths before collecting samples.
    for frame in 0..3 {
        let t = f64::from(frame) / 60.;
        black_box(water.grid_vertices(min, max, [cells; 2], origin, t).unwrap());
        water.grid_vertices_into(min, max, [cells; 2], origin, t, &mut scratch).unwrap();
    }
    let reference = water.grid_vertices(min, max, [cells; 2], origin, 0.).unwrap();
    water.grid_vertices_into(min, max, [cells; 2], origin, 0., &mut scratch).unwrap();
    assert_eq!(reference.positions, scratch.positions);
    assert_eq!(reference.normals, scratch.normals);
    let positions_ptr = scratch.positions.as_ptr();
    let normals_ptr = scratch.normals.as_ptr();
    for frame in 0..frames {
        let t = f64::from(frame) / 60.;
        // Alternate ordering to reduce systematic warm-cache bias.
        let measure_alloc = || {
            let start = Instant::now();
            let data = water.grid_vertices(min, max, [cells; 2], origin, black_box(t)).unwrap();
            black_box(&data);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            (ms, f64::from(data.positions[0][1]))
        };
        let mut measure_reuse = || {
            let start = Instant::now();
            water.grid_vertices_into(min, max, [cells; 2], origin, black_box(t), &mut scratch).unwrap();
            black_box(&scratch);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            (ms, f64::from(scratch.positions[0][1]))
        };
        let (a, b) = if frame % 2 == 0 {
            (measure_alloc(), measure_reuse())
        } else {
            let b = measure_reuse();
            (measure_alloc(), b)
        };
        assert!((a.1 - b.1).abs() < 1e-6);
        checksum += a.1;
        allocating.push(a.0);
        reused.push(b.0);
    }
    assert_eq!(positions_ptr, scratch.positions.as_ptr());
    assert_eq!(normals_ptr, scratch.normals.as_ptr());
    let report = |name: &str, mut samples: Vec<f64>| {
        samples.sort_by(f64::total_cmp);
        let percentile = |p: f64| samples[((samples.len() as f64 * p).ceil() as usize).saturating_sub(1)];
        println!("{name}: p50={:.4} ms p95={:.4} ms", percentile(0.5), percentile(0.95));
    };
    println!("cells={cells}x{cells} vertices={} waves=8 frames={frames}", scratch.positions.len());
    report("allocating", allocating);
    report("reused", reused);
    println!("reused_storage_stable=true checksum={checksum:.6}");
}
