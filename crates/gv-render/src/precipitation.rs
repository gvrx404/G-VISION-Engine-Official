//! Deterministic camera-local precipitation particles.
use glam::Vec3;

#[derive(Debug, Clone, Copy)]
pub struct Precipitation {
    pub count: usize,
    /// Half extents of the camera-local volume in meters.
    pub extent: Vec3,
    pub wind: Vec3,
    pub snow_fraction: f32,
    pub intensity: f32,
    pub seed: u32,
}

impl Default for Precipitation {
    fn default() -> Self {
        Self {
            count: 1024,
            extent: Vec3::new(15., 10., 15.),
            wind: Vec3::ZERO,
            snow_fraction: 0.,
            intensity: 1.,
            seed: 1,
        }
    }
}

fn random(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    (x >> 8) as f32 / 16_777_216.
}

/// Generate sprite instances for a camera-local volume. Negative size marks
/// rain streaks, positive size marks snow billboards. Time is in seconds.
pub fn particles(config: Precipitation, center: Vec3, time: f64) -> Option<Vec<[f32; 8]>> {
    if config.count > 4096
        || !config.extent.is_finite()
        || config.extent.min_element() <= 0.
        || !config.wind.is_finite()
        || !center.is_finite()
        || !time.is_finite()
        || !config.snow_fraction.is_finite()
        || !(0. ..=1.).contains(&config.snow_fraction)
        || !config.intensity.is_finite()
        || !(0. ..=1.).contains(&config.intensity)
    {
        return None;
    }
    let mut result = Vec::with_capacity(config.count);
    for i in 0..config.count {
        let seed = (i as u32).wrapping_mul(0x9e3779b9) ^ config.seed;
        if random(seed ^ 0x13579bdf) >= config.intensity {
            continue;
        }
        let snow = random(seed ^ 0x23456789) < config.snow_fraction;
        let speed = if snow { 0.8 + random(seed ^ 0x35791246) * 1.2 } else { 12. + random(seed ^ 0x35791246) * 8. };
        let origin = Vec3::new(random(seed ^ 0x456789ab), random(seed ^ 0x56789abc), random(seed ^ 0x6789abcd));
        let velocity = config.wind + Vec3::new(0., -speed, 0.);
        let wrap = |axis: usize| {
            let extent = f64::from(config.extent[axis]);
            let initial = (f64::from(origin[axis]) * 2. - 1.) * extent;
            let travel = f64::from(velocity[axis]) * time;
            ((initial + travel + extent).rem_euclid(extent * 2.) - extent) as f32
        };
        let mut p = center + Vec3::new(wrap(0), wrap(1), wrap(2));
        if snow {
            p.x += (time as f32 * 1.5 + origin.x * 20.).sin() * 0.15;
        }
        let size = if snow { 0.045 + origin.y * 0.045 } else { -(0.18 + origin.y * 0.12) };
        result.push([p.x, p.y, p.z, size, 0.75, 0.85, 1., if snow { 0.8 } else { 0.45 }]);
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_bounded_and_separates_types() {
        let rain = Precipitation { count: 200, ..Default::default() };
        let a = particles(rain, Vec3::ZERO, 12.).unwrap();
        assert_eq!(a, particles(rain, Vec3::ZERO, 12.).unwrap());
        assert!(a.iter().all(|p| p[3] < 0.
            && p[0].abs() <= rain.extent.x
            && p[1].abs() <= rain.extent.y
            && p[2].abs() <= rain.extent.z));
        let snow = particles(Precipitation { snow_fraction: 1., ..rain }, Vec3::ZERO, 12.).unwrap();
        assert!(snow.iter().all(|p| p[3] > 0.));
        assert_ne!(a, particles(rain, Vec3::ZERO, 13.).unwrap());
        assert!(particles(Precipitation { count: 4097, ..rain }, Vec3::ZERO, 0.).is_none());
        assert!(particles(Precipitation { intensity: 0., ..rain }, Vec3::ZERO, 0.).unwrap().is_empty());
    }
}
