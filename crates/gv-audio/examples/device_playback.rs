#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use gv_audio::{device::DeviceOutput, PcmClip, VoiceSettings};
    use std::time::Duration;
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--list") {
        for name in DeviceOutput::available_devices()? {
            println!("{name}");
        }
        return Ok(());
    }
    let output = DeviceOutput::open_named(16, args.first().map(String::as_str))?;
    println!("Output device {}", output.name());
    let rate = output.mixer().lock().map_err(|_| "mixer lock poisoned")?.sample_rate();
    let samples = (0..rate)
        .map(|i| {
            let t = i as f32 / rate as f32;
            (t * 440. * std::f32::consts::TAU).sin() * 0.15 * (t * 20.).min(1.).min((1. - t) * 20.)
        })
        .collect();
    let clip = PcmClip::new(samples, rate, 1)?;
    output.mixer().lock().map_err(|_| "mixer lock poisoned")?.play(clip, VoiceSettings::default())?;
    std::thread::sleep(Duration::from_millis(1200));
    println!("Output errors or lock misses {}", output.error_count());
    Ok(())
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Device playback example currently supports Windows.");
}
