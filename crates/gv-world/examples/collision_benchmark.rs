//! Measure synchronous terrain mesh creation, native installation and removal.
use glam::{DVec3, UVec2};
use gv_jolt::{terrain::TerrainColliders, Physics};
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::time::Instant;

fn summary(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_unstable_by(f64::total_cmp);
    (samples[(samples.len() - 1) * 95 / 100], samples[samples.len() - 1])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut physics = Physics::new().ok_or("physics initialization failed")?;
    let mut colliders = TerrainColliders::new(DVec3::ZERO).ok_or("invalid origin")?;
    for side in [65, 129] {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(side));
        for (i, h) in region.heights.iter_mut().enumerate() {
            let x = (i % side as usize) as f32;
            let z = (i / side as usize) as f32;
            *h = (x * 0.09).sin() * (z * 0.07).cos() * 3.;
        }
        let mut installs = Vec::new();
        let mut replacements = Vec::new();
        let mut removals = Vec::new();
        for iteration in 0..34 {
            let start = Instant::now();
            if !colliders.install(&mut physics, &region) {
                return Err("collision installation failed".into());
            }
            let install = start.elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            if !colliders.install(&mut physics, &region) {
                return Err("collision replacement failed".into());
            }
            let replace = start.elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            if !colliders.unload(&mut physics, id) {
                return Err("collision removal failed".into());
            }
            let remove = start.elapsed().as_secs_f64() * 1000.;
            if iteration >= 2 {
                installs.push(install);
                replacements.push(replace);
                removals.push(remove);
            }
        }
        let (install_p95, install_max) = summary(installs);
        let (replace_p95, replace_max) = summary(replacements);
        let (remove_p95, remove_max) = summary(removals);
        println!(
            "{{\"side\":{side},\"samples\":32,\"install_p95_ms\":{install_p95:.3},\"install_max_ms\":{install_max:.3},\"replace_p95_ms\":{replace_p95:.3},\"replace_max_ms\":{replace_max:.3},\"remove_p95_ms\":{remove_p95:.3},\"remove_max_ms\":{remove_max:.3}}}"
        );
    }
    colliders.clear(&mut physics);
    Ok(())
}
