use gv_assets::pack::Pack;
use gv_render_wgpu::validate_wgsl;
use std::{fs, io::Write, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let output = args.next().ok_or("usage: cook OUTPUT INPUT...")?;
    let mut assets = Vec::new();
    for path in args.map(PathBuf::from) {
        let name = path.file_name().and_then(|s| s.to_str()).ok_or("expected a UTF-8 filename")?.to_owned();
        let data = fs::read(&path)?;
        if name.ends_with(".wgsl") {
            validate_wgsl(std::str::from_utf8(&data)?).map_err(|e| format!("{name}: {e}"))?;
        }
        assets.push((name, data));
    }
    if assets.is_empty() {
        return Err("specify at least one input file".into());
    }
    let mut pack = Pack::default();
    for (name, bytes) in &assets {
        pack.insert(name, bytes)?
    }
    let encoded = pack.encode();
    let mut f = fs::File::create_new(&output)?;
    f.write_all(&encoded)?;
    f.sync_all()?;
    let bytes = fs::read(&output)?;
    let read = Pack::open(&bytes)?;
    for (name, data) in &assets {
        if read.get(name) != Some(data.as_slice()) {
            return Err("pack verification failed".into());
        }
    }
    println!("Verified {} assets in {} bytes", assets.len(), encoded.len());
    Ok(())
}
