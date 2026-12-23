//! Measure budgeted vegetation rebuilds on a deterministic synthetic world.
//! Run with `cargo run --locked --release -p gv-world --example vegetation_stream_benchmark -- 4 2 5`.
//! Arguments select region radius, rebuild budget per update, and trial count.
//! Timings include CPU cache invalidation and rebuilds, with streaming setup excluded.
//! The update percentile pools individual update times across all trials.
use glam::{DVec3, UVec2};
use gv_terrain::{
    region_codec,
    scatter::{ScatterConfig, ScatterRules},
    IVec2Compat, RegionId, TerrainRegion,
};
use gv_world::{region_entry, vegetation::VegetationCache, WorldChanges, WorldStream};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let radius: i32 = std::env::args().nth(1).unwrap_or_else(|| "4".into()).parse()?;
    if !(1..=8).contains(&radius) {
        return Err("radius must be 1..=8".into());
    }
    let budget: usize = std::env::args().nth(2).unwrap_or_else(|| "2".into()).parse()?;
    let trials: usize = std::env::args().nth(3).unwrap_or_else(|| "5".into()).parse()?;
    let json = match std::env::args().nth(4).as_deref() {
        None => false,
        Some("--json") => true,
        _ => return Err("expected --json as fourth argument".into()),
    };
    if !(1..=289).contains(&budget) || !(1..=30).contains(&trials) {
        return Err("budget must be 1..=289 and trials 1..=30".into());
    }
    let path = std::env::temp_dir().join(format!(
        "gv-vegetation-bench-{}-{}.gvs",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let result = run(radius, budget, trials, json, &path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(
    radius: i32,
    budget: usize,
    trials: usize,
    json: bool,
    path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    const SIDE: u32 = 17;
    let mut pack = BTreeMap::new();
    for z in -radius..=radius {
        for x in -radius..=radius {
            let id = RegionId(IVec2Compat { x, y: z });
            let region = TerrainRegion::new(id, UVec2::splat(SIDE));
            pack.insert(region_entry(id), region_codec::encode(&region).ok_or("encode")?);
        }
    }
    std::fs::write(path, gv_assets::stream_pack::encode(&pack)?)?;
    let mut world = WorldStream::new(path.to_owned(), SIDE, radius as u32, radius as u32, 4, 64).ok_or("world")?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while world.resident_count() < pack.len() {
        if Instant::now() > deadline {
            return Err("stream timeout".into());
        }
        let update = world.update(DVec3::ZERO, 64, 64).ok_or("update")?;
        if !update.failed.is_empty() {
            return Err("stream failed".into());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let config = ScatterConfig {
        cell_size: 2.,
        minimum_spacing: 1.,
        minimum_scale: 1.,
        maximum_scale: 1.,
        max_candidates: 4096,
        seed: 42,
    };
    let mut cache = VegetationCache::new(config, ScatterRules::default(), 3);
    let mut totals = Vec::new();
    let mut updates = Vec::new();
    let changes = WorldChanges::default();
    for _ in 0..trials {
        let start = Instant::now();
        cache.invalidate_all(&world);
        let mut rebuilt = 0;
        loop {
            let tick = Instant::now();
            let stats = cache.update_near(&world, &changes, &[], budget, DVec3::ZERO, |_, _| 1.);
            updates.push(tick.elapsed().as_secs_f64() * 1000.);
            if stats.failed != 0 {
                return Err("vegetation rebuild failed".into());
            }
            rebuilt += stats.rebuilt;
            if stats.pending == 0 {
                break;
            }
        }
        if rebuilt != pack.len() {
            return Err("incomplete rebuild".into());
        }
        totals.push(start.elapsed().as_secs_f64() * 1000.);
    }
    totals.sort_by(f64::total_cmp);
    updates.sort_by(f64::total_cmp);
    let p95 = (updates.len() as f64 * 0.95).ceil() as usize - 1;
    let median = (totals[(trials - 1) / 2] + totals[trials / 2]) * 0.5;
    if json {
        println!("{{\"workload\":\"vegetation_stream_v1\",\"regions\":{},\"budget\":{budget},\"trials\":{trials},\"updates\":{},\"median_total_ms\":{median:.6},\"p95_update_ms\":{:.6},\"peak_update_ms\":{:.6},\"terrain_bytes\":{}}}",
            pack.len(), updates.len(), updates[p95], updates[updates.len() - 1], world.resident_terrain_bytes());
        return Ok(());
    }
    println!("regions={} budget={budget} trials={trials} updates={} median_total_ms={median:.3} p95_update_ms={:.3} peak_update_ms={:.3} terrain_bytes={}",
        pack.len(), updates.len(), updates[p95], updates[updates.len() - 1], world.resident_terrain_bytes());
    Ok(())
}
