//! Measure reusable large-world CPU frustum classification.
use glam::{DVec3, Mat4};
use gv_render::frustum::Frustum;
use std::{hint::black_box, time::Instant};

const BOUNDS: usize = 65_536;
const SAMPLES: usize = 32;

fn percentile(samples: &[f64], percentile: usize) -> f64 {
    samples[(samples.len() - 1) * percentile / 100]
}

fn intersects_world_planes(bounds: (DVec3, DVec3), planes: &[glam::DVec4; 6]) -> Option<bool> {
    if !bounds.0.is_finite() || !bounds.1.is_finite() || bounds.0.cmpgt(bounds.1).any() {
        return None;
    }
    for plane in planes {
        let normal = plane.truncate();
        if !plane.is_finite() || normal.length_squared() == 0. {
            return None;
        }
    }
    Some(planes.iter().all(|plane| {
        let normal = plane.truncate();
        let positive = DVec3::select(normal.cmpge(DVec3::ZERO), bounds.1, bounds.0);
        normal.dot(positive) + plane.w >= -1.0e-5
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frustum = Frustum::from_matrix(
        Mat4::perspective_rh(1.05, 16. / 9., 0.1, 512.)
            * Mat4::look_at_rh(glam::Vec3::new(0., 8., 18.), glam::Vec3::ZERO, glam::Vec3::Y),
    )
    .ok_or("benchmark frustum is invalid")?;
    let origin = DVec3::splat(1.0e12);
    let mut bounds = Vec::new();
    bounds.try_reserve_exact(BOUNDS)?;
    for i in 0..BOUNDS {
        let x = ((i * 37 % 20_003) as f64 / 100.) - 100.;
        let y = ((i * 71 % 10_007) as f64 / 100.) - 50.;
        let z = -((i * 97 % 60_001) as f64 / 100.);
        let extent = 0.25 + (i % 8) as f64 * 0.125;
        let center = origin + DVec3::new(x, y, z);
        bounds.push((center - DVec3::splat(extent), center + DVec3::splat(extent)));
    }
    let mut output = Vec::new();
    output.try_reserve_exact(BOUNDS)?;
    let mut batch_timings = Vec::new();
    batch_timings.try_reserve_exact(SAMPLES)?;
    let mut scalar_timings = Vec::new();
    scalar_timings.try_reserve_exact(SAMPLES)?;
    let mut scalar_output = Vec::<Option<bool>>::new();
    scalar_output.try_reserve_exact(BOUNDS)?;
    let world_planes = frustum.world_planes(origin).ok_or("benchmark world planes are invalid")?;
    let mut visible = 0usize;
    for sample in 0..SAMPLES + 2 {
        let start = Instant::now();
        if !frustum.try_classify_world_batch_into(black_box(&bounds), origin, &mut output) {
            return Err("frustum batch allocation failed".into());
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        if sample >= 2 {
            batch_timings.push(elapsed);
            scalar_output.clear();
            let scalar_start = Instant::now();
            for &(min, max) in &bounds {
                scalar_output.push(intersects_world_planes((min, max), &world_planes));
            }
            scalar_timings.push(scalar_start.elapsed().as_secs_f64() * 1000.);
            if !output.iter().map(Option::is_some).eq(scalar_output.iter().map(|visible| visible.unwrap_or(true))) {
                return Err("batched classification disagrees with scalar world-plane reference".into());
            }
            visible = scalar_output.iter().filter(|&&result| result.unwrap_or(true)).count();
        }
        black_box(&output);
    }
    batch_timings.sort_unstable_by(f64::total_cmp);
    scalar_timings.sort_unstable_by(f64::total_cmp);
    println!(
        "{{\"bounds\":{BOUNDS},\"samples\":{SAMPLES},\"visible\":{visible},\
         \"input_bytes\":{},\"output_bytes\":{},\"batch_p50_ms\":{:.3},\"batch_p95_ms\":{:.3},\
         \"scalar_p50_ms\":{:.3},\"scalar_p95_ms\":{:.3},\"batch_p99_ms\":{:.3},\"batch_max_ms\":{:.3}}}",
        bounds.capacity() * std::mem::size_of::<(DVec3, DVec3)>(),
        output.capacity() * std::mem::size_of::<Option<u8>>(),
        percentile(&batch_timings, 50),
        percentile(&batch_timings, 95),
        percentile(&scalar_timings, 50),
        percentile(&scalar_timings, 95),
        percentile(&batch_timings, 99),
        batch_timings[batch_timings.len() - 1],
    );
    Ok(())
}
