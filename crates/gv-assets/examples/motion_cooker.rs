//! Cook a motion database from a local glTF or GLB.
use gv_animation::{motion_matching::MotionBakeSettings, Playback};
use std::{path::PathBuf, str::FromStr};

fn parse_list<T: FromStr>(value: &str) -> Result<Vec<T>, String> {
    value.split(',').map(|part| part.parse().map_err(|_| format!("Invalid value: {part}"))).collect()
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 9 {
        return Err("Usage: motion_cooker INPUT OUTPUT SKIN ROOT LEFT_FOOT RIGHT_FOOT HZ HORIZONS ANIMATIONS\nHORIZONS and ANIMATIONS are comma-separated lists.".into());
    }
    let number = |i: usize| args[i].parse::<usize>().map_err(|_| format!("Invalid index: {}", args[i]));
    let horizons: [f32; 3] = parse_list(&args[7])?.try_into().map_err(|_| "Expected three horizons")?;
    let settings = MotionBakeSettings {
        root: number(3)?,
        feet: [number(4)?, number(5)?],
        sample_hz: args[6].parse().map_err(|_| "Invalid sample rate")?,
        horizons,
        playback: Playback::Loop,
    };
    let animations = parse_list::<usize>(&args[8])?;
    let bytes = gv_assets::gltf_animation::cook_motion_database_file(
        &PathBuf::from(&args[0]),
        number(2)?,
        &animations,
        settings,
    )?;
    std::fs::write(&args[1], &bytes).map_err(|e| e.to_string())?;
    println!("Wrote {} bytes to {}", bytes.len(), args[1]);
    Ok(())
}
