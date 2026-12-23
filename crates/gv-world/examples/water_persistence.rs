//! Demonstrate water state surviving stream eviction and runtime restart.
use glam::{DVec2, UVec2};
use gv_terrain::water_flow::WaterFlow;
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_stream::PartitionStream,
    partition_water::{encode, PartitionWater, WaterTile},
    water_snapshot_store::DiskWaterSnapshots,
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct DemoDirectory(std::path::PathBuf);
impl Drop for DemoDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let directory = std::env::temp_dir().join(format!("gv-water-demo-{}-{stamp}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let directory = DemoDirectory(directory);
    let tile = WaterTile {
        corner: DVec2::ZERO,
        flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![2., 0., 0., 0.]).ok_or("invalid tile")?,
    };
    let pack =
        gv_assets::stream_pack::encode(&BTreeMap::from([("water".to_owned(), encode(&tile).ok_or("encode failed")?)]))?;
    let path = directory.0.join("world.pack");
    std::fs::write(&path, pack)?;
    let cell = Cell { x: 0, z: 0 };
    let partition = WorldPartition::new(
        DVec2::ZERO,
        1.,
        vec![(cell, CellManifest { assets: vec!["water".into()], ..Default::default() })],
    )
    .ok_or("invalid partition")?;
    let mut stream = PartitionStream::new(partition, path, 1, 2, 1024, 512).ok_or("invalid stream")?;
    let activate = |stream: &mut PartitionStream| -> Result<(), &'static str> {
        let start = Instant::now();
        while stream.assets().count() == 0 {
            if start.elapsed() > Duration::from_secs(5) {
                return Err("stream timed out");
            }
            stream.update(&[cell], 2, 2).ok_or("stream update failed")?;
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    };
    let mut disk = DiskWaterSnapshots::new(directory.0.join("snapshots"), 512, 1024)?;
    let mut water = PartitionWater::default();
    activate(&mut stream)?;
    water.sync_with_store(&stream, 1, &mut disk).map_err(|e| format!("{e:?}"))?;
    water.step("water", 1., 0.25).ok_or("step failed")?;
    let expected = water.tile("water").ok_or("missing tile")?.flow.depths().to_vec();
    stream.update(&[], 0, 0).ok_or("eviction failed")?;
    water.sync_with_store(&stream, 0, &mut disk).map_err(|e| format!("{e:?}"))?;
    drop(water);
    drop(disk);
    let mut disk = DiskWaterSnapshots::new(directory.0.join("snapshots"), 512, 1024)?;
    let mut water = PartitionWater::default();
    activate(&mut stream)?;
    water.sync_with_store(&stream, 1, &mut disk).map_err(|e| format!("{e:?}"))?;
    let actual = water.tile("water").ok_or("missing restored tile")?.flow.depths();
    if actual != expected {
        return Err("restored depths differ".into());
    }
    println!("Water restored after eviction and restart: {actual:?}");
    drop(stream);
    Ok(())
}
