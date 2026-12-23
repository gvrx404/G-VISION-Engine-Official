//! Inspect streaming state for one cell in a GWP1 manifest and immutable pack.
use gv_world::{
    partition::{Cell, WorldPartition},
    partition_stream::{AssetStreamState, PartitionStream},
};
use std::{
    io::BufRead,
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};

fn diagnostics(stream: &PartitionStream) -> String {
    use std::fmt::Write as _;
    let stats = stream.stats();
    let mut text = format!(
        "Stream: {} resident bytes, {} pending, {} stalled frames",
        stats.resident_bytes, stats.pending, stats.stalled_frames
    );
    if let Some(latency) = stream.latency() {
        let _ = write!(
            text,
            " | read p50 {:.2} ms, p95 {:.2} ms ({} samples)",
            latency.p50.as_secs_f64() * 1000.,
            latency.p95.as_secs_f64() * 1000.,
            latency.samples
        );
    }
    for read in stream.pending_ages(5) {
        let _ = write!(
            text,
            "\n  {}: {:.2} ms, wanted={}, cancelling={}",
            read.asset,
            read.age.as_secs_f64() * 1000.,
            read.wanted,
            read.cancelled
        );
    }
    text
}

fn cell_symbol(states: impl Iterator<Item = AssetStreamState>) -> char {
    let states: Vec<_> = states.collect();
    for (state, symbol) in [
        (AssetStreamState::Missing, 'X'),
        (AssetStreamState::BudgetBlocked, 'B'),
        (AssetStreamState::Retrying, 'R'),
        (AssetStreamState::Cancelling, '!'),
        (AssetStreamState::Loading, '~'),
        (AssetStreamState::Queued, '.'),
        (AssetStreamState::Unrequested, '-'),
    ] {
        if states.contains(&state) {
            return symbol;
        }
    }
    '#'
}

fn map_cells(stream: &PartitionStream, cell: Cell, radius: i32) -> (Vec<Cell>, Vec<Option<Cell>>) {
    let mut roots = Vec::new();
    let mut map = Vec::new();
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            let known = cell
                .x
                .checked_add(dx)
                .zip(cell.z.checked_add(dz))
                .map(|(x, z)| Cell { x, z })
                .filter(|&c| stream.cell_report(c).is_some());
            if let Some(c) = known {
                roots.push(c);
            }
            map.push(known);
        }
    }
    roots.sort_by_key(|c| {
        ((i64::from(c.x) - i64::from(cell.x)).abs().max((i64::from(c.z) - i64::from(cell.z)).abs()), *c)
    });
    (roots, map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stream_diagnostics_are_readable() {
        let partition = WorldPartition::new(glam::DVec2::ZERO, 10., vec![]).unwrap();
        let stream = PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let report = diagnostics(&stream);
        assert!(report.contains("0 resident bytes, 0 pending"));
        assert!(!report.contains("p95"));
    }

    #[test]
    fn blockers_take_precedence_over_loading_and_resident() {
        assert_eq!(cell_symbol([AssetStreamState::Resident].into_iter()), '#');
        assert_eq!(cell_symbol([AssetStreamState::Loading, AssetStreamState::BudgetBlocked].into_iter()), 'B');
        assert_eq!(cell_symbol([AssetStreamState::BudgetBlocked, AssetStreamState::Missing].into_iter()), 'X');
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let manifest = PathBuf::from(args.next().ok_or("usage: partition_inspect MANIFEST PACK CELL_X CELL_Z")?);
    let pack = PathBuf::from(args.next().ok_or("missing pack")?);
    let mut cell =
        Cell { x: args.next().ok_or("missing cell x")?.parse()?, z: args.next().ok_or("missing cell z")?.parse()? };
    let mut watch = false;
    let radius = match args.next().as_deref() {
        None => None,
        Some(mode @ ("--map" | "--watch")) => {
            watch = mode == "--watch";
            let radius: i32 = args.next().unwrap_or_else(|| "2".into()).parse()?;
            if !(0..=8).contains(&radius) {
                return Err("map radius must be 0..=8".into());
            }
            Some(radius)
        }
        _ => return Err("use --map [RADIUS]".into()),
    };
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let partition = WorldPartition::decode(&std::fs::read(manifest)?).ok_or("invalid GWP1 manifest")?;
    let mut stream = PartitionStream::new(partition, pack, 2, 32, 64 * 1024 * 1024, 8 * 1024 * 1024)
        .ok_or("invalid stream configuration")?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let (mut roots, mut map) = radius.map_or_else(|| (vec![cell], Vec::new()), |r| map_cells(&stream, cell, r));
    let commands = if watch {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        println!("Enter w/a/s/d to move, q to quit.");
        Some(rx)
    } else {
        None
    };
    let mut previous = None;
    let mut previous_map = None;
    let mut last_diagnostics = Instant::now();
    loop {
        if let Some(commands) = &commands {
            loop {
                let command = match commands.try_recv() {
                    Ok(command) => command,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return Ok(()),
                };
                let (dx, dz) = match command.trim() {
                    "w" => (0, -1),
                    "s" => (0, 1),
                    "a" => (-1, 0),
                    "d" => (1, 0),
                    "q" => return Ok(()),
                    _ => continue,
                };
                if let Some(next) = cell.x.checked_add(dx).zip(cell.z.checked_add(dz)).map(|(x, z)| Cell { x, z }) {
                    if stream.cell_report(next).is_some() {
                        cell = next;
                        (roots, map) = map_cells(&stream, cell, radius.unwrap());
                        previous_map = None;
                    }
                }
            }
        }
        stream.update(&roots, 32, 32).ok_or("unknown cell")?;
        let report = stream.cell_report(cell).ok_or("unknown cell")?;
        if let Some(radius) = radius {
            let symbols: String = map
                .iter()
                .map(|c| {
                    c.and_then(|c| stream.cell_report(c))
                        .map_or(' ', |r| cell_symbol(r.assets.into_iter().map(|(_, state)| state)))
                })
                .collect();
            if previous_map.as_ref() != Some(&symbols) {
                println!("Cell map around ({}, {})", cell.x, cell.z);
                for row in symbols.as_bytes().chunks((radius * 2 + 1) as usize) {
                    println!("{}", std::str::from_utf8(row)?);
                }
                println!(
                    "# ready | ~ loading | . queued | B budget | X missing | R retry | - unrequested | space unknown"
                );
                previous_map = Some(symbols);
            }
            if watch {
                if last_diagnostics.elapsed() >= Duration::from_secs(1) {
                    println!("{}", diagnostics(&stream));
                    last_diagnostics = Instant::now();
                }
                std::thread::sleep(Duration::from_millis(16));
                continue;
            }
            if roots.iter().all(|&c| stream.cell_report(c).is_some_and(|r| r.is_ready())) {
                println!("{}", diagnostics(&stream));
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err("map inspection timed out".into());
            }
            if roots.iter().filter_map(|&c| stream.cell_report(c)).any(|r| {
                r.assets.iter().any(|(_, s)| matches!(s, AssetStreamState::Missing | AssetStreamState::BudgetBlocked))
            }) {
                return Err("map has blocked assets".into());
            }
            std::thread::sleep(Duration::from_millis(16));
            continue;
        }
        if previous.as_ref() != Some(&report.assets) {
            println!("Cell ({}, {})", cell.x, cell.z);
            for (name, state) in &report.assets {
                println!("  {name}: {state:?}");
            }
            previous = Some(report.assets.clone());
        }
        if report.is_ready() {
            println!("{}", diagnostics(&stream));
            println!("Ready");
            return Ok(());
        }
        if report
            .assets
            .iter()
            .any(|(_, state)| matches!(state, AssetStreamState::Missing | AssetStreamState::BudgetBlocked))
        {
            return Err("cell has blocked assets".into());
        }
        if Instant::now() >= deadline {
            return Err("stream inspection timed out".into());
        }
        std::thread::sleep(Duration::from_millis(16));
    }
}
