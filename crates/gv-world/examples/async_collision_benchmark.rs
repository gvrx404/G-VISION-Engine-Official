//! Compare synchronous collision bursts with bounded background cooking.
use glam::{DVec3, UVec2};
use gv_assets::stream_pack;
use gv_jolt::Physics;
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{async_physics::AsyncWorldPhysics, physics::WorldPhysics, WorldChanges, WorldStream};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let completion_time = match args.next().as_deref() {
        None => None,
        Some("--completion-budget-ms") => {
            let ms: f64 = args.next().ok_or("missing budget in milliseconds")?.parse()?;
            if !ms.is_finite() || !(0.0..=1000.0).contains(&ms) {
                return Err("completion budget must be between 0 and 1000 ms".into());
            }
            Some(Duration::from_secs_f64(ms / 1000.))
        }
        Some(_) => return Err("use --completion-budget-ms <0..1000>".into()),
    };
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    if completion_time == Some(Duration::ZERO) {
        return Err("a zero budget cannot drain collision work".into());
    }
    for side in [65, 129] {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!("gv-collision-burst-{stamp}.gvs"));
        let mut pack = BTreeMap::new();
        for y in -2..=2 {
            for x in -2..=2 {
                let id = RegionId(IVec2Compat { x, y });
                let mut region = TerrainRegion::new(id, UVec2::splat(side));
                for (i, h) in region.heights.iter_mut().enumerate() {
                    *h = ((i % side as usize) as f32 * 0.09).sin() * ((i / side as usize) as f32 * 0.07).cos() * 3.;
                }
                pack.insert(gv_world::region_entry(id), region_codec::encode(&region).ok_or("encode failed")?);
            }
        }
        std::fs::write(&path, stream_pack::encode(&pack)?)?;
        let mut world = WorldStream::new(path.clone(), side, 2, 2, 2, 25).ok_or("world failed")?;
        let mut changes = WorldChanges::default();
        let deadline = Instant::now() + Duration::from_secs(30);
        while changes.loaded.len() < 25 {
            if Instant::now() > deadline {
                return Err("stream warmup timed out".into());
            }
            changes.loaded.extend(world.update(DVec3::ZERO, 25, 25).ok_or("update failed")?.loaded);
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut physics = Physics::new().ok_or("physics failed")?;
        let mut sync = WorldPhysics::new(DVec3::ZERO).ok_or("origin failed")?;
        let start = Instant::now();
        let result = sync.update(&world, &mut physics, &changes, &[], 25);
        let sync_ms = start.elapsed().as_secs_f64() * 1000.;
        if result.installed != 25 {
            return Err("sync install failed".into());
        }
        sync.clear(&mut physics);
        let mut asynchronous = AsyncWorldPhysics::new(DVec3::ZERO, 2, 8).ok_or("queue failed")?;
        let start = Instant::now();
        let mut samples = Vec::new();
        let mut installed = 0;
        let mut peak_outstanding = 0;
        let mut first = true;
        while installed < 25 {
            if start.elapsed() > Duration::from_secs(60) {
                return Err("collision drain timed out".into());
            }
            let tick = Instant::now();
            let empty = WorldChanges::default();
            let updates = if first { &changes } else { &empty };
            let stats = if let Some(budget) = completion_time {
                let center = RegionId(IVec2Compat { x: 0, y: 0 });
                asynchronous.update_near_with_time_budget(&world, &mut physics, updates, &[], 4, 1, center, budget)
            } else {
                asynchronous.update(&world, &mut physics, updates, &[], 4, 1)
            };
            let work_ms = tick.elapsed().as_secs_f64() * 1000.;
            first = false;
            if stats.failed != 0 {
                return Err("async install failed".into());
            }
            installed += stats.installed;
            peak_outstanding = peak_outstanding.max(stats.outstanding);
            if stats.submitted != 0 || stats.installed != 0 {
                samples.push(work_ms);
            }
            if installed < 25 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let drain_ms = start.elapsed().as_secs_f64() * 1000.;
        samples.sort_unstable_by(f64::total_cmp);
        let p95 = samples[(samples.len() - 1) * 95 / 100];
        let max = samples[samples.len() - 1];
        let budget_json =
            completion_time.map_or_else(|| "null".to_owned(), |d| d.as_secs_f64().mul_add(1000., 0.).to_string());
        println!("{{\"side\":{side},\"regions\":25,\"workers\":2,\"capacity\":8,\"submit_budget\":4,\"completion_budget\":1,\"completion_time_ms\":{budget_json},\"sync_burst_ms\":{sync_ms:.3},\"async_active_updates\":{},\"async_update_p95_ms\":{p95:.3},\"async_update_max_ms\":{max:.3},\"async_drain_ms\":{drain_ms:.3},\"peak_outstanding\":{peak_outstanding}}}", samples.len());
        asynchronous.clear(&mut physics);
        drop(world);
        std::fs::remove_file(path)?;
    }
    Ok(())
}
