//! Generate a small terrain pack and partition manifest for partition_inspect.
use glam::{DVec2, UVec2};
use gv_assets::stream_pack;
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    region_entry,
};
use std::{collections::BTreeMap, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(args.next().ok_or("usage: generate_partition_sample NEW_DIRECTORY")?);
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let mut assets = BTreeMap::new();
    let mut cells = Vec::new();
    for z in -2..=2 {
        for x in -2..=2 {
            let id = RegionId(IVec2Compat { x, y: z });
            let name = region_entry(id);
            let mut terrain = TerrainRegion::new(id, UVec2::splat(17));
            for (i, height) in terrain.heights.iter_mut().enumerate() {
                let wx = x * 16 + (i % 17) as i32;
                let wz = z * 16 + (i / 17) as i32;
                *height = (4. * (f64::from(wx) * 0.08).sin() + 3. * (f64::from(wz) * 0.06).cos()) as f32;
            }
            assets.insert(name.clone(), region_codec::encode(&terrain).ok_or("terrain encode failed")?);
            cells.push((Cell { x, z }, CellManifest { assets: vec![name], ..Default::default() }));
        }
    }
    let manifest =
        WorldPartition::new(DVec2::ZERO, 16., cells).and_then(|p| p.encode()).ok_or("manifest encode failed")?;
    let pack = stream_pack::encode(&assets)?;
    // Refuse existing directories to protect user files.
    std::fs::create_dir(&directory)?;
    std::fs::write(directory.join("world.gwp"), manifest)?;
    std::fs::write(directory.join("world.pack"), pack)?;
    println!("Generated 25 terrain cells in {}", directory.display());
    Ok(())
}
