//! Convert GVT1 terrain regions and binary PGM heightfields.
use gv_terrain::{
    heightfield::{HeightField, HeightRange},
    region_codec,
};
use std::{
    env,
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::Path,
    process::ExitCode,
};

const MAX_SAMPLES: usize = 1025 * 1025;
const MAX_INPUT_BYTES: u64 = (MAX_SAMPLES * 9 + 131_072) as u64;

fn read_bounded(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(MAX_INPUT_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "input exceeds size limit"));
    }
    Ok(bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn number(value: &OsString) -> io::Result<f32> {
    value.to_str().and_then(|v| v.parse().ok()).ok_or_else(|| invalid("expected a numeric height"))
}

fn run(args: &[OsString]) -> io::Result<()> {
    let command = args.first().and_then(|v| v.to_str()).ok_or_else(|| invalid("missing command"))?;
    match command {
        "light-preview" if args.len() == 8 => {
            let region = region_codec::decode(&read_bounded(Path::new(&args[1]))?, MAX_SAMPLES)
                .ok_or_else(|| invalid("invalid terrain region"))?;
            let direction = glam::DVec3::new(
                f64::from(number(&args[3])?), f64::from(number(&args[4])?), f64::from(number(&args[5])?));
            let light = gv_terrain::preview_light::PreviewLight::new(
                direction, f64::from(number(&args[6])?), f64::from(number(&args[7])?))
                .ok_or_else(|| invalid("invalid preview light"))?;
            let pixels = light.image(&region).ok_or_else(|| invalid("invalid preview terrain"))?;
            let mut image = format!("P5\n{} {}\n255\n", region.resolution.x - 1, region.resolution.y - 1).into_bytes();
            image.extend(pixels);
            write_new(Path::new(&args[2]), &image)
        }
        "seam" if args.len() == 4 => {
            let read_region = |path: &OsString| -> io::Result<_> {
                region_codec::decode(&read_bounded(Path::new(path))?, MAX_SAMPLES)
                    .ok_or_else(|| invalid("invalid terrain region"))
            };
            let a = read_region(&args[1])?;
            let b = read_region(&args[2])?;
            let report = gv_terrain::seam::compare(&a, &b, number(&args[3])?)
                .ok_or_else(|| invalid("regions must be adjacent and equally sized, with a valid tolerance"))?;
            println!("samples={} height_mismatches={} control_mismatches={}",
                report.samples, report.height_mismatches, report.control_mismatches);
            if report.is_stitched() { Ok(()) } else { Err(invalid("terrain seam mismatch")) }
        }
        "inspect" if args.len() == 2 => {
            let region = region_codec::decode(&read_bounded(Path::new(&args[1]))?, MAX_SAMPLES)
                .ok_or_else(|| invalid("invalid terrain region"))?;
            let report = gv_terrain::validation::inspect(&region)
                .ok_or_else(|| invalid("invalid terrain region"))?;
            println!("region=({}, {}) size={}x{} samples={} height=[{}, {}] holes={} unnormalized={}",
                region.id.0.x, region.id.0.y, region.resolution.x, region.resolution.y,
                report.samples, report.min_height, report.max_height, report.holes, report.unnormalized_samples);
            Ok(())
        }
        "compress" | "decompress" | "pack" if args.len() == 3 => {
            let region = region_codec::decode(&read_bounded(Path::new(&args[1]))?, MAX_SAMPLES)
                .ok_or_else(|| invalid("invalid terrain region"))?;
            let bytes = match command {
                "compress" => region_codec::encode_compressed(&region),
                "pack" => region_codec::encode_compact(&region),
                _ => region_codec::encode(&region),
            }.ok_or_else(|| invalid("invalid terrain region"))?;
            write_new(Path::new(&args[2]), &bytes)
        }
        "export" if args.len() == 5 => {
            let range = HeightRange { min: number(&args[3])?, max: number(&args[4])? };
            let region = region_codec::decode(&read_bounded(Path::new(&args[1]))?, MAX_SAMPLES)
                .ok_or_else(|| invalid("invalid GVT1 region"))?;
            let field = HeightField::from_region(&region).ok_or_else(|| invalid("invalid heightfield"))?;
            let bytes = field.to_pgm(range).ok_or_else(|| invalid("invalid range or height outside range"))?;
            write_new(Path::new(&args[2]), &bytes)
        }
        "import" if args.len() == 6 => {
            let range = HeightRange { min: number(&args[4])?, max: number(&args[5])? };
            let mut region = region_codec::decode(&read_bounded(Path::new(&args[1]))?, MAX_SAMPLES)
                .ok_or_else(|| invalid("invalid base GVT1 region"))?;
            let field = HeightField::from_pgm(&read_bounded(Path::new(&args[2]))?, range, MAX_SAMPLES)
                .ok_or_else(|| invalid("invalid PGM or height range"))?;
            field.apply_to(&mut region).ok_or_else(|| invalid("heightfield dimensions differ from base region"))?;
            let bytes = region_codec::encode(&region).ok_or_else(|| invalid("invalid output region"))?;
            write_new(Path::new(&args[3]), &bytes)
        }
        _ => Err(invalid(
            "usage: light-preview <region> <new.pgm> <dx> <dy> <dz> <ambient> <intensity> | seam <region-a> <region-b> <tolerance> | inspect <region> | export <region.gvt> <new.pgm> <min> <max> | import <base.gvt> <input.pgm> <new.gvt> <min> <max> | compress <input> <new.gvz> | decompress <input> <new.gvt> | pack <input> <new>",
        )),
    }
}

fn main() -> ExitCode {
    match run(&env::args_os().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
