//! Compare indexed world water queries with a resident-tile scan.
use glam::{DVec2, UVec2};
use gv_terrain::water_flow::WaterFlow;
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_stream::PartitionStream,
    partition_water::{self, PartitionWater, WaterTile},
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let side: usize = std::env::args().nth(1).unwrap_or_else(|| "32".into()).parse()?;
    if !(1..=64).contains(&side) {
        return Err("side must be 1..=64".into());
    }
    let path = std::env::temp_dir().join(format!(
        "gv-water-bench-{}-{}.gvs",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let result = run(side, &path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(side: usize, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut pack = BTreeMap::new();
    for x in 0..side {
        for z in 0..side {
            let tile = WaterTile {
                corner: DVec2::new(x as f64 * 4., z as f64 * 4.),
                flow: WaterFlow::new(UVec2::splat(4), 1., vec![(x + z) as f64; 16], vec![1.; 16]).ok_or("flow")?,
            };
            pack.insert(format!("water{x:02}_{z:02}"), partition_water::encode(&tile).ok_or("encode")?);
        }
    }
    let names: Vec<_> = pack.keys().cloned().collect();
    std::fs::write(path, gv_assets::stream_pack::encode(&pack)?)?;
    let cell = Cell { x: 0, z: 0 };
    let partition = WorldPartition::new(
        DVec2::ZERO,
        1.,
        vec![(cell, CellManifest { assets: names.clone(), ..Default::default() })],
    )
    .ok_or("partition")?;
    let mut stream = PartitionStream::new(partition, path.to_owned(), 4, 64, 4_000_000, 512).ok_or("stream")?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while stream.stats().resident < names.len() {
        if Instant::now() >= deadline {
            return Err("stream timeout".into());
        }
        stream.update(&[cell], 64, 64).ok_or("update")?;
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut water = PartitionWater::default();
    let changes = water.sync(&stream, names.len());
    if changes.activated.len() != names.len() || !changes.rejected.is_empty() {
        return Err("water activation failed".into());
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut coordinate = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % (side as u64 * 4)) as f64 + 0.75
    };
    let points: Vec<_> = (0..10_000).map(|_| DVec2::new(coordinate(), coordinate())).collect();
    let start = Instant::now();
    let _ = water.surface_at_world(points[0], 0.).ok_or("warmup")?;
    let index_build_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let indexed: Vec<_> =
        points.iter().map(|&p| water.surface_at_world(p, 0.).map(|(name, s)| (name, s.height))).collect();
    let indexed_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let scanned: Vec<_> = points
        .iter()
        .map(|&p| {
            water
                .tiles()
                .filter_map(|(name, tile)| Some((name, tile.flow.sample_surface(tile.corner, p, 0.)?.height)))
                .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
        })
        .collect();
    let scan_ms = start.elapsed().as_secs_f64() * 1000.;
    if indexed != scanned {
        return Err("indexed query mismatch".into());
    }
    println!("{{\"tiles\":{},\"queries\":{},\"index_build_ms\":{index_build_ms:.3},\"indexed_ms\":{indexed_ms:.3},\"scan_ms\":{scan_ms:.3},\"pass\":true}}", names.len(), points.len());
    Ok(())
}
