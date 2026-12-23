//! Compare resident terrain content scans with cached fingerprints.
use glam::{DVec2, UVec2};
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_stream::PartitionStream,
    partition_terrain::PartitionTerrain,
};
use std::{
    collections::{hash_map::DefaultHasher, BTreeMap},
    hash::{Hash, Hasher},
    hint::black_box,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir()
        .join(format!("gv-signature-{}.gvs", SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()));
    let result = run(&path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut entries = BTreeMap::new();
    for i in 0..64 {
        let region = TerrainRegion::new(RegionId(IVec2Compat { x: i % 8, y: i / 8 }), UVec2::splat(65));
        entries.insert(format!("terrain_{i:02}"), region_codec::encode(&region).ok_or("encode")?);
    }
    std::fs::write(path, gv_assets::stream_pack::encode(&entries)?)?;
    let cell = Cell { x: 0, z: 0 };
    let partition = WorldPartition::new(
        DVec2::ZERO,
        64.,
        vec![(cell, CellManifest { assets: entries.keys().cloned().collect(), ..Default::default() })],
    )
    .ok_or("partition")?;
    let mut stream = PartitionStream::new(partition, path.to_owned(), 4, 64, 4_000_000, 64_000).ok_or("stream")?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while stream.assets().count() < 64 {
        if Instant::now() > deadline {
            return Err("timeout".into());
        }
        stream.update(&[cell], 64, 64).ok_or("update")?;
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut terrain = PartitionTerrain::new(65).ok_or("terrain")?;
    if terrain.sync(&stream, 64).activated.len() != 64 {
        return Err("activation".into());
    }
    let iterations = 100;
    let start = Instant::now();
    for _ in 0..iterations {
        let mut hash = DefaultHasher::new();
        for region in terrain.regions() {
            region.id.hash(&mut hash);
            region.resolution.hash(&mut hash);
            for h in &region.heights {
                h.to_bits().hash(&mut hash);
            }
            region.holes.hash(&mut hash);
        }
        black_box(hash.finish());
    }
    let scan_ms = start.elapsed().as_secs_f64() * 1000. / f64::from(iterations);
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(terrain.fingerprint());
    }
    let cached_ms = start.elapsed().as_secs_f64() * 1000. / f64::from(iterations);
    println!("{{\"regions\":64,\"iterations\":{iterations},\"scan_ms\":{scan_ms:.6},\"cached_ms\":{cached_ms:.6}}}");
    Ok(())
}
