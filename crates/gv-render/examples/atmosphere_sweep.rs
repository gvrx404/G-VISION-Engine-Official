use glam::DVec3;
use gv_render::atmosphere::{sun_direction, Atmosphere};
use std::time::Instant;

fn main() {
    let atmosphere = Atmosphere::default();
    let start = Instant::now();
    let mut previous: Option<DVec3> = None;
    let mut max_step: f64 = 0.0;
    let mut checksum = DVec3::ZERO;
    for minute in 0..=1440 {
        let sun = sun_direction(45.0, 0.0, minute as f64 / 60.0).unwrap();
        let sky = atmosphere.sky_radiance(2.0, DVec3::new(0.0, 0.3, 1.0), sun).unwrap();
        assert!(sky.is_finite() && sky.min_element() >= 0.0);
        if let Some(last) = previous {
            max_step = max_step.max((sky - last).length());
        }
        previous = Some(sky);
        checksum += sky;
    }
    println!("{{\"samples\":1441,\"max_minute_radiance_step\":{max_step:.8},\"checksum\":[{:.6},{:.6},{:.6}],\"cpu_ms\":{:.3}}}",
        checksum.x, checksum.y, checksum.z, start.elapsed().as_secs_f64() * 1000.0);
}
