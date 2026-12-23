use glam::UVec2;
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn heightfield_cli_roundtrip_protects_existing_output() {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("gv-heightfield-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let base = dir.join("base.gvt");
    let pgm = dir.join("out.pgm");
    let output = dir.join("new.gvt");
    let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
    region.heights = vec![0., 1., 2., 3.];
    region.control[1] = [0, 255, 0, 0];
    let encoded = region_codec::encode(&region).unwrap();
    fs::write(&base, &encoded).unwrap();
    let exe = env!("CARGO_BIN_EXE_heightfield");
    assert!(Command::new(exe).arg("export").arg(&base).arg(&pgm).args(["0", "3"]).status().unwrap().success());
    assert!(Command::new(exe)
        .arg("import")
        .arg(&base)
        .arg(&pgm)
        .arg(&output)
        .args(["0", "3"])
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read(output).unwrap(), encoded);
    let preview = dir.join("light.pgm");
    assert!(Command::new(exe)
        .arg("light-preview")
        .arg(&base)
        .arg(&preview)
        .args(["0", "1", "0", "0.1", "0.5"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(fs::read(preview).unwrap().starts_with(b"P5\n1 1\n255\n"));
    let neighbor = dir.join("neighbor.gvt");
    let mut adjacent = TerrainRegion::new(RegionId(IVec2Compat { x: 1, y: 0 }), UVec2::splat(2));
    adjacent.heights[0] = region.heights[1];
    adjacent.heights[2] = region.heights[3];
    adjacent.control[0] = region.control[1];
    adjacent.control[2] = region.control[3];
    fs::write(&neighbor, region_codec::encode(&adjacent).unwrap()).unwrap();
    assert!(Command::new(exe).arg("seam").arg(&base).arg(&neighbor).arg("0").output().unwrap().status.success());
    adjacent.heights[0] += 1.;
    fs::write(&neighbor, region_codec::encode(&adjacent).unwrap()).unwrap();
    assert!(!Command::new(exe).arg("seam").arg(&base).arg(&neighbor).arg("0").output().unwrap().status.success());
    let inspection = Command::new(exe).arg("inspect").arg(&base).output().unwrap();
    assert!(inspection.status.success());
    let report = String::from_utf8(inspection.stdout).unwrap();
    assert!(report.contains("size=2x2 samples=4 height=[0, 3] holes=0 unnormalized=3"));
    let invalid = dir.join("invalid.gvt");
    fs::write(&invalid, b"bad").unwrap();
    assert!(!Command::new(exe).arg("inspect").arg(&invalid).output().unwrap().status.success());
    let compact = dir.join("compact");
    assert!(Command::new(exe).arg("pack").arg(&base).arg(&compact).status().unwrap().success());
    assert_eq!(region_codec::decode(&fs::read(compact).unwrap(), 4).unwrap().heights, region.heights);
    let packed = dir.join("packed.gvz");
    let unpacked = dir.join("unpacked.gvt");
    assert!(Command::new(exe).arg("compress").arg(&base).arg(&packed).status().unwrap().success());
    assert!(Command::new(exe).arg("decompress").arg(&packed).arg(&unpacked).status().unwrap().success());
    assert_eq!(fs::read(unpacked).unwrap(), encoded);

    assert!(!Command::new(exe).arg("export").arg(&base).arg(&pgm).args(["0", "3"]).output().unwrap().status.success());
    fs::remove_dir_all(dir).unwrap();
}
