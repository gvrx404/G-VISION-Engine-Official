//! Measure bounded asynchronous pack reads with payload verification.
use gv_assets::{
    async_pack::{AsyncPackLoader, Outcome, Ticket},
    stream_pack,
};
use std::{
    collections::HashMap,
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const ENTRIES: usize = 1024;
const BYTES: usize = 16 * 1024;
const CAPACITY: usize = 64;

fn payload(id: usize, compressible: bool) -> Vec<u8> {
    let mut state = (id as u32 + 1).wrapping_mul(0x9e3779b9);
    (0..BYTES)
        .map(|i| {
            if compressible {
                return ((i / 64 + id) % 32) as u8;
            }
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect()
}

fn generate(path: &Path, compressible: bool) -> std::io::Result<()> {
    let names: Vec<_> = (0..ENTRIES).map(|i| format!("entry_{i:04}")).collect();
    let mut writer = BufWriter::new(std::fs::File::create(path)?);
    stream_pack::write_generated(&mut writer, &names, |name| {
        let id = name[6..].parse::<usize>().map_err(std::io::Error::other)?;
        Ok(payload(id, compressible))
    })?;
    writer.flush()
}

fn measure(path: &Path, compressible: bool, workers: usize) -> Result<(), Box<dyn std::error::Error>> {
    let expected: Vec<_> = (0..ENTRIES).map(|id| payload(id, compressible)).collect();
    let mut loader = AsyncPackLoader::new(path.to_owned(), workers, CAPACITY).ok_or("loader")?;
    let mut pending: HashMap<Ticket, (usize, Instant)> = HashMap::new();
    let mut latencies = Vec::with_capacity(ENTRIES);
    let mut submitted = 0;
    let start = Instant::now();
    while latencies.len() < ENTRIES {
        if start.elapsed() > Duration::from_secs(60) {
            return Err("read timeout".into());
        }
        while submitted < ENTRIES && pending.len() < CAPACITY {
            let id = submitted * 73 % ENTRIES;
            let now = Instant::now();
            let Some(ticket) = loader.request(format!("entry_{id:04}"), BYTES) else { break };
            pending.insert(ticket, (id, now));
            submitted += 1;
        }
        let mut completed = false;
        while let Some(done) = loader.poll() {
            completed = true;
            let (id, sent) = pending.remove(&done.ticket).ok_or("unknown ticket")?;
            let elapsed = sent.elapsed().as_secs_f64() * 1000.;
            match done.outcome {
                Outcome::Loaded(bytes) if bytes == expected[id] => (),
                _ => return Err("invalid payload".into()),
            }
            latencies.push(elapsed);
        }
        if !completed {
            std::thread::yield_now();
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    latencies.sort_unstable_by(f64::total_cmp);
    let percentile = |p: f64| latencies[((latencies.len() as f64 * p).ceil() as usize).saturating_sub(1)];
    println!("{{\"compressible\":{compressible},\"workers\":{workers},\"entries\":{ENTRIES},\"elapsed_ms\":{:.3},\"logical_mib_s\":{:.3},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"p99_ms\":{:.3}}}",
        elapsed * 1000., (ENTRIES * BYTES) as f64 / (1024. * 1024.) / elapsed,
        percentile(0.50), percentile(0.95), percentile(0.99));
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = std::env::temp_dir().join(format!("gv-pack-bench-{}-{stamp}.gvs", std::process::id()));
    let result = (|| {
        for compressible in [false, true] {
            generate(&path, compressible)?;
            for workers in [1, 4] {
                measure(&path, compressible, workers)?;
            }
        }
        Ok(())
    })();
    let _ = std::fs::remove_file(path);
    result
}
