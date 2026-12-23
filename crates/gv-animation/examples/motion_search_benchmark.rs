//! Compare exact indexed and linear motion matching on synthetic locomotion.
use glam::{Vec2, Vec3};
use gv_animation::motion_matching::{FeatureWeights, MotionDatabase, MotionFeatures, MotionFrame};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let count: usize = std::env::args().nth(1).unwrap_or_else(|| "100000".into()).parse()?;
    let queries: usize = std::env::args().nth(2).unwrap_or_else(|| "256".into()).parse()?;
    if !(2..=1_000_000).contains(&count) || !(1..=100_000).contains(&queries) {
        return Err("invalid frame or query count".into());
    }
    let frames: Vec<_> = (0..count)
        .map(|i| {
            let phase = (i % 360) as f32 * std::f32::consts::TAU / 360.;
            let speed = 0.5 + (i / 360 % 100) as f32 * 0.04;
            let turn = (i / 36_000 % 11) as f32 * 0.05 - 0.25;
            let features = MotionFeatures {
                trajectory: [0.2, 0.4, 0.6].map(|t| Vec2::new(turn * t * t, speed * t)),
                foot_positions: [1., -1.]
                    .map(|sign| Vec3::new(sign * 0.15, sign * phase.sin() * 0.08, sign * phase.cos() * 0.3)),
                foot_velocities: [1., -1.]
                    .map(|sign| Vec3::new(0., sign * phase.cos() * speed, -sign * phase.sin() * speed)),
            };
            MotionFrame { clip: (i / 360) as u32, seconds: (i % 360) as f32 / 60., features }
        })
        .collect();
    let targets: Vec<_> = (0..queries)
        .map(|i| {
            let mut query = frames[i.wrapping_mul(7919) % count].features;
            query.trajectory[0].x += 0.001;
            query
        })
        .collect();
    let database = MotionDatabase::new(frames)?;
    let start = Instant::now();
    let index = database.index();
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    let weights = FeatureWeights::default();
    let start = Instant::now();
    let indexed: Vec<_> =
        targets.iter().map(|q| index.search(black_box(q), weights, |_| false)).collect::<Result<_, _>>()?;
    let indexed_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let linear: Vec<_> =
        targets.iter().map(|q| database.search(black_box(q), weights, |_| false)).collect::<Result<_, _>>()?;
    let linear_ms = start.elapsed().as_secs_f64() * 1000.;
    if indexed != linear {
        return Err("indexed search differs from linear search".into());
    }
    println!("{{\"frames\":{count},\"queries\":{queries},\"build_ms\":{build_ms:.3},\"indexed_ms\":{indexed_ms:.3},\"linear_ms\":{linear_ms:.3},\"pass\":true}}");
    Ok(())
}
