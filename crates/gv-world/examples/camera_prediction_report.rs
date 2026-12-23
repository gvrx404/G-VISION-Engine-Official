//! Evaluate a seconds,x,z camera CSV or a built-in synthetic trajectory.
use glam::DVec2;
use gv_world::camera_prediction::{evaluate_prediction, CameraSample, PredictionConfig};
use std::io::{self, Read};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = if let Some(path) = std::env::args().nth(1) {
        let mut source = String::new();
        if path == "-" {
            io::stdin().read_to_string(&mut source)?;
        } else {
            source = std::fs::read_to_string(path)?;
        }
        let mut lines = source.lines();
        if lines.next().map(str::trim) != Some("seconds,x,z") {
            return Err("expected seconds,x,z header".into());
        }
        let mut samples = Vec::new();
        for line in lines.filter(|s| !s.trim().is_empty()) {
            let values: Vec<f64> = line.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>()?;
            if values.len() != 3 {
                return Err("expected three values per sample".into());
            }
            samples.push(CameraSample { seconds: values[0], position: DVec2::new(values[1], values[2]) });
        }
        samples
    } else {
        (0..=600)
            .map(|i| {
                let t = i as f64 / 60.;
                let position = if t < 3. {
                    DVec2::new(t * 12., 0.)
                } else if t < 6. {
                    DVec2::new(36., (t - 3.) * 12.)
                } else if t < 8. {
                    DVec2::new(36., 36.)
                } else {
                    DVec2::new(500. + (t - 8.) * 8., 36.)
                };
                CameraSample { seconds: t, position }
            })
            .collect()
    };
    let config = PredictionConfig {
        horizon_seconds: 0.5,
        max_distance: 128.,
        teleport_distance: 256.,
        smoothing_seconds: 0.15,
        max_sample_seconds: 0.25,
    };
    let report = evaluate_prediction(config, &samples).ok_or("invalid camera samples")?;
    if report.evaluated == 0 {
        return Err("no comparable forecasts".into());
    }
    println!("{{\"samples\":{},\"evaluated\":{},\"skipped\":{},\"mean_error_m\":{:.6},\"p95_error_m\":{:.6},\"max_error_m\":{:.6}}}",
        samples.len(), report.evaluated, report.skipped, report.mean, report.p95, report.maximum);
    Ok(())
}
