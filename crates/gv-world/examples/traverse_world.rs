//! Traverse a square grid of streamed regions in a continuous serpentine route.
use glam::{DVec3, UVec2};
use gv_assets::stream_pack;
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use gv_world::{region_entry, WorldStream};
use std::{
    io::BufWriter,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn progress(message: &str) {
    eprintln!("{message}");
    if let Some(path) = std::env::var_os("GV_TRAVERSAL_LOG") {
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "{message}");
        }
    }
}

fn id(x: i32, z: i32) -> RegionId {
    RegionId(IVec2Compat { x, y: z })
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut side = 250i32;
    let mut paced = true;
    let mut prefetch = false;
    let mut laps = 1usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--side" => side = args.next().ok_or("missing side")?.parse()?,
            "--fast" => paced = false,
            "--prefetch" => prefetch = true,
            "--laps" => laps = args.next().ok_or("missing laps")?.parse()?,
            _ => return Err("use --side 1..250, --laps 1..40, --fast or --prefetch".into()),
        }
    }
    if !(1..=250).contains(&side) || !(1..=40).contains(&laps) {
        return Err("invalid side or laps".into());
    }
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = std::env::temp_dir().join(format!("gv-traversal-{stamp}.gvs"));
    let result = run(&path, side, paced, prefetch, laps);
    let _ = std::fs::remove_file(path);
    result
}

fn run(
    path: &std::path::Path,
    side: i32,
    paced: bool,
    prefetch: bool,
    laps: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut names = Vec::new();
    for z in -1..=side {
        for x in -1..=side {
            names.push(region_entry(id(x, z)));
        }
    }
    names.sort_unstable();
    {
        let mut writer = BufWriter::new(std::fs::File::create(path)?);
        let mut generated = 0usize;
        stream_pack::write_generated(&mut writer, &names, |name| {
            generated += 1;
            if generated.is_multiple_of(5000) {
                progress(&format!("Generated {generated}/{} regions", names.len()));
            }
            let mut parts = name.split('_');
            let _ = parts.next();
            let x: i32 = parts.next().unwrap().parse().unwrap();
            let z: i32 = parts.next().unwrap().parse().unwrap();
            let mut region = TerrainRegion::new(id(x, z), UVec2::splat(65));
            for (i, h) in region.heights.iter_mut().enumerate() {
                let wx = i64::from(x) * 64 + (i % 65) as i64;
                let wz = i64::from(z) * 64 + (i / 65) as i64;
                *h = ((wx.rem_euclid(128) - 64).abs() + (wz.rem_euclid(128) - 64).abs()) as f32 * 0.02;
            }
            region_codec::encode(&region).ok_or_else(|| std::io::Error::other("region encode"))
        })?;
        use std::io::Write;
        writer.flush()?;
    }
    let mut world = WorldStream::new(path.to_owned(), 65, 1, 2, 4, 64).ok_or("world configuration")?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while world.resident_count() < 9 {
        if Instant::now() >= deadline {
            return Err("warmup timeout".into());
        }
        world.update(DVec3::new(32., 0., 32.), 16, 16).ok_or("camera")?;
        std::thread::sleep(Duration::from_millis(1));
    }
    let frame_budget = Duration::from_micros(16667);
    let mut times = Vec::new();
    let mut misses = 0usize;
    let mut hitches = 0usize;
    let mut peak = 0usize;
    let start = Instant::now();
    let cells = (side as usize).pow(2);
    let route = |index: usize| {
        let z = (index / side as usize) as i32;
        let i = (index % side as usize) as i32;
        (if z % 2 == 0 { i } else { side - 1 - i }, z)
    };
    for lap in 0..laps {
        for step in 0..cells {
            let index = if lap % 2 == 0 { step } else { cells - 1 - step };
            let (x, z) = route(index);
            let frame = Instant::now();
            let position = |x: i32, z: i32| DVec3::new(f64::from(x) * 64. + 32., 0., f64::from(z) * 64. + 32.);
            let next =
                if step + 1 < cells { Some(route(if lap % 2 == 0 { index + 1 } else { index - 1 })) } else { None };
            world
                .update_with_prefetch(
                    position(x, z),
                    if prefetch { next.map(|(nx, nz)| position(nx, nz)) } else { None },
                    16,
                    16,
                )
                .ok_or("camera")?;
            if world.region(id(x, z)).is_none() {
                misses += 1;
            }
            peak = peak.max(world.resident_count());
            let work = frame.elapsed();
            if work > frame_budget {
                hitches += 1;
            }
            times.push(work.as_secs_f64() * 1000.);
            if paced {
                if let Some(rest) = frame_budget.checked_sub(work) {
                    std::thread::sleep(rest);
                }
            }
            if (step + 1) % (side as usize * 10) == 0 {
                progress(&format!(
                    "Lap {}/{} traversed {}/{} rows | frames={} missing_center={misses} hitches={hitches} peak_regions={peak}",
                    lap + 1,
                    laps,
                    (step + 1) / side as usize,
                    side,
                    times.len()
                ));
            }
        }
    }
    times.sort_unstable_by(f64::total_cmp);
    let p95 = times[((times.len() - 1) as f64 * 0.95) as usize];
    let max = times.last().copied().unwrap_or(0.);
    println!("{{\"regions_per_side\":{side},\"laps\":{laps},\"span_m\":{},\"frames\":{},\"paced\":{paced},\"prefetch\":{prefetch},\"missing_center\":{misses},\"hitches\":{hitches},\"peak_regions\":{peak},\"p95_work_ms\":{p95:.3},\"max_work_ms\":{max:.3},\"elapsed_ms\":{:.3}}}",
        side*64,times.len(),start.elapsed().as_secs_f64()*1000.);
    Ok(())
}
