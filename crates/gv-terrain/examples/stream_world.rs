use glam::UVec2;
use gv_assets::{
    async_pack::{AsyncPackLoader, Outcome},
    stream_pack,
};
use gv_terrain::{
    deformation::HeightEdits, region_codec, streaming::RegionStreamer, IVec2Compat, RegionId, TerrainRegion,
};
use std::{
    collections::{BTreeMap, HashMap},
    time::{Duration, Instant},
};

fn id(x: i32, z: i32) -> RegionId {
    RegionId(IVec2Compat { x, y: z })
}
fn name(id: RegionId) -> String {
    format!("t_{}_{}", id.0.x, id.0.y)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!("gv-world-{}.gvs", std::process::id()));
    let mut entries = BTreeMap::new();
    for x in -1..=256 {
        for z in -1..=1 {
            let mut region = TerrainRegion::new(id(x, z), UVec2::splat(65));
            for (i, h) in region.heights.iter_mut().enumerate() {
                let wx = f64::from(x) * 64. + (i % 65) as f64;
                let wz = f64::from(z) * 64. + (i / 65) as f64;
                *h = ((wx * 0.01).sin() + (wz * 0.02).cos()) as f32;
            }
            entries.insert(name(region.id), region_codec::encode(&region).ok_or("encode")?);
        }
    }
    std::fs::write(&path, stream_pack::encode(&entries)?)?;
    drop(entries);
    let result = run(&path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut io = AsyncPackLoader::new(path.to_owned(), 2, 12).ok_or("loader")?;
    let mut stream = RegionStreamer::new(1, 2).ok_or("streamer")?;
    let mut pending = HashMap::new();
    let mut resident: HashMap<RegionId, TerrainRegion> = HashMap::new();
    let edits = HeightEdits::default();
    let center = id(0, 0);
    for ticket in stream.reserve(center, 9, 12) {
        let key = io.request(name(ticket.region), 100_000).ok_or("queue full")?;
        pending.insert(key, (ticket.region, ticket));
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while !pending.is_empty() {
        if Instant::now() > deadline {
            return Err("warmup timeout".into());
        }
        if let Some(done) = io.poll() {
            let (region, ticket) = pending.remove(&done.ticket).ok_or("unknown ticket")?;
            let data = decode_outcome(done.outcome, region)?;
            if !stream.complete(ticket, true) {
                return Err("stale warmup".into());
            }
            resident.insert(region, data);
        } else {
            std::thread::yield_now();
        }
    }
    let mut peak = 0usize;
    let mut worst = Duration::ZERO;
    let mut misses = 0;
    let mut hitches = 0;
    let budget = Duration::from_micros(16667);
    let start = Instant::now();
    for x in 0..256 {
        let frame = Instant::now();
        let center = id(x, 0);
        for region in stream.plan(center, 0).unload {
            resident.remove(&region);
            stream.mark_unloaded(region);
        }
        for ticket in stream.cancel_outside(center) {
            for (&key, &(_, t)) in &pending {
                if t == ticket {
                    io.cancel(key);
                }
            }
        }
        // Bound work applied to the frame. Remaining completions stay queued.
        for _ in 0..4 {
            let Some(done) = io.poll() else { break };
            if let Some((region, ticket)) = pending.remove(&done.ticket) {
                match done.outcome {
                    Outcome::Cancelled => {
                        stream.complete(ticket, false);
                    }
                    outcome => {
                        let data = decode_outcome(outcome, region)?;
                        if stream.complete(ticket, true) {
                            let mut data = data;
                            edits.apply(&mut data).ok_or("edits")?;
                            resident.insert(region, data);
                        }
                    }
                }
            }
        }
        for ticket in stream.reserve(center, 4, 12) {
            if let Some(key) = io.request(name(ticket.region), 100_000) {
                pending.insert(key, (ticket.region, ticket));
            } else {
                stream.complete(ticket, false);
            }
        }
        if !resident.contains_key(&center) {
            misses += 1;
        }
        peak = peak.max(resident.len() * 65 * 65 * 9);
        let work = frame.elapsed();
        worst = worst.max(work);
        if work > budget {
            hitches += 1;
        }
        if let Some(rest) = budget.checked_sub(work) {
            std::thread::sleep(rest);
        }
    }
    println!("{{\"distance_m\":16320,\"steps\":256,\"peak_payload_bytes\":{peak},\"max_work_ms\":{:.3},\"hitches\":{hitches},\"missing_center\":{misses},\"elapsed_ms\":{:.3}}}",
        worst.as_secs_f64()*1000.,start.elapsed().as_secs_f64()*1000.);
    Ok(())
}
fn decode_outcome(outcome: Outcome, region: RegionId) -> Result<TerrainRegion, Box<dyn std::error::Error>> {
    match outcome {
        Outcome::Loaded(bytes) => {
            region_codec::decode(&bytes, 65 * 65).filter(|r| r.id == region).ok_or("invalid region".into())
        }
        Outcome::Failed(e) => Err(e.into()),
        _ => Err("region unavailable".into()),
    }
}
