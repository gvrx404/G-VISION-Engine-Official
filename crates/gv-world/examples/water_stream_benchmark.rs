//! Measure streamed water tiles and aligned edge exchange.
use glam::{DVec2, UVec2};
use gv_terrain::water_flow::WaterFlow;
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_stream::PartitionStream,
    partition_water::{encode, PartitionWater, WaterTile},
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct PackFile(std::path::PathBuf);
impl Drop for PackFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() as f64 * p).ceil() as usize).saturating_sub(1)]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut side = 8usize;
    let mut resolution = 32usize;
    let mut frames = 120usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value: usize = args.next().ok_or("missing option value")?.parse()?;
        match arg.as_str() {
            "--side" => side = value,
            "--resolution" => resolution = value,
            "--frames" => frames = value,
            _ => return Err("expected --side, --resolution or --frames".into()),
        }
    }
    if !(1..=32).contains(&side)
        || !(2..=128).contains(&resolution)
        || !(5..=10_000).contains(&frames)
        || side * side * resolution * resolution > 2_000_000
    {
        return Err("benchmark dimensions exceed limits".into());
    }
    let mut entries = BTreeMap::new();
    let mut manifests = Vec::new();
    let mut cells = Vec::new();
    let mut payload_bytes = 0usize;
    for z in 0..side {
        for x in 0..side {
            let name = format!("water-{z:04}-{x:04}");
            let count = resolution * resolution;
            let ground: Vec<_> = (0..count)
                .map(|i| {
                    let world_x = x * resolution + i % resolution;
                    let world_z = z * resolution + i / resolution;
                    (world_x as f64 * 0.003).sin() + (world_z as f64 * 0.004).cos()
                })
                .collect();
            let depth: Vec<_> = ground
                .iter()
                .enumerate()
                .map(|(i, &g)| {
                    let world_x = x * resolution + i % resolution;
                    (1.5 - g).max(0.) * (0.75 + 0.2 * (world_x as f64 * 0.015).sin())
                })
                .collect();
            let tile = WaterTile {
                corner: DVec2::new((x * resolution) as f64, (z * resolution) as f64),
                flow: WaterFlow::new(UVec2::splat(resolution as u32), 1., ground, depth).ok_or("invalid tile")?,
            };
            let bytes = encode(&tile).ok_or("encode failed")?;
            payload_bytes += bytes.len();
            entries.insert(name.clone(), bytes);
            let cell = Cell { x: x as i32, z: z as i32 };
            cells.push(cell);
            manifests.push((cell, CellManifest { assets: vec![name], ..Default::default() }));
        }
    }
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = PackFile(std::env::temp_dir().join(format!("gv-water-bench-{}-{stamp}.pack", std::process::id())));
    std::fs::write(&path.0, gv_assets::stream_pack::encode(&entries)?)?;
    drop(entries);
    let partition = WorldPartition::new(DVec2::ZERO, resolution as f64, manifests).ok_or("invalid partition")?;
    let mut stream =
        PartitionStream::new(partition, path.0.clone(), 2, 64, payload_bytes + 1024, 36 + resolution * resolution * 16)
            .ok_or("invalid stream budget")?;
    let mut water = PartitionWater::default();
    let load_start = Instant::now();
    while water.tiles().count() < cells.len() {
        if load_start.elapsed() > Duration::from_secs(60) {
            return Err("water streaming timed out".into());
        }
        stream.update(&cells, 64, 64).ok_or("stream update failed")?;
        let changes = water.sync(&stream, 64);
        if !changes.rejected.is_empty() {
            return Err("water tile rejected".into());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.;
    let initial_volume: f64 = water.tiles().map(|(_, tile)| tile.flow.volume()).sum();
    for _ in 0..3 {
        let tick = water.tick(1. / 60., 1., cells.len()).ok_or("invalid warmup tick")?;
        let edges = water.tick_exchanges(1. / 60., 1., cells.len() * 2).ok_or("invalid warmup exchange")?;
        if !tick.failed.is_empty() || !edges.failed.is_empty() {
            return Err("water warmup failed".into());
        }
    }
    let mut times = Vec::with_capacity(frames);
    let mut stepped = 0;
    let mut exchanged = 0;
    for _ in 0..frames {
        let start = Instant::now();
        let tick = water.tick(1. / 60., 1., cells.len()).ok_or("invalid tick")?;
        let edges = water.tick_exchanges(1. / 60., 1., cells.len() * 2).ok_or("invalid exchange")?;
        if !tick.failed.is_empty() || !edges.failed.is_empty() {
            return Err("water simulation failed".into());
        }
        stepped += tick.stepped.len();
        exchanged += edges.exchanged.len();
        times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    let final_volume: f64 = water.tiles().map(|(_, tile)| tile.flow.volume()).sum();
    if (final_volume - initial_volume).abs() > initial_volume.max(1.) * 1e-9 {
        return Err("water volume conservation failed".into());
    }
    let p50 = percentile(&mut times, 0.50);
    let p95 = percentile(&mut times, 0.95);
    let p99 = percentile(&mut times, 0.99);
    println!("{{\"tiles\":{},\"resolution\":{},\"frames\":{},\"payload_bytes\":{},\"load_ms\":{load_ms:.3},\"p50_ms\":{p50:.4},\"p95_ms\":{p95:.4},\"p99_ms\":{p99:.4},\"stepped\":{stepped},\"exchanged_edges\":{exchanged},\"volume_drift\":{:.9}}}",
        cells.len(), resolution, frames, payload_bytes, final_volume - initial_volume);
    drop(stream);
    Ok(())
}
