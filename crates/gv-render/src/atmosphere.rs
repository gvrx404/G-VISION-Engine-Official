//! Single-scattering spherical atmosphere reference. Distances are in meters.

use glam::DVec3;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct Atmosphere {
    pub planet_radius: f64,
    pub atmosphere_height: f64,
    pub rayleigh_scale_height: f64,
    pub mie_scale_height: f64,
    pub rayleigh_scattering: DVec3,
    pub mie_scattering: DVec3,
    pub mie_extinction: DVec3,
    pub mie_g: f64,
    pub solar_irradiance: DVec3,
}

impl Default for Atmosphere {
    fn default() -> Self {
        Self {
            planet_radius: 6_360_000.0,
            atmosphere_height: 100_000.0,
            rayleigh_scale_height: 8_000.0,
            mie_scale_height: 1_200.0,
            rayleigh_scattering: DVec3::new(5.8e-6, 13.5e-6, 33.1e-6),
            mie_scattering: DVec3::splat(21e-6),
            mie_extinction: DVec3::splat(23.1e-6),
            mie_g: 0.8,
            solar_irradiance: DVec3::ONE,
        }
    }
}

impl Atmosphere {
    pub fn is_valid(&self) -> bool {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let nonnegative = |v: DVec3| v.is_finite() && v.min_element() >= 0.0;
        positive(self.planet_radius)
            && positive(self.atmosphere_height)
            && positive(self.rayleigh_scale_height)
            && positive(self.mie_scale_height)
            && nonnegative(self.rayleigh_scattering)
            && nonnegative(self.mie_scattering)
            && nonnegative(self.mie_extinction)
            && self.mie_extinction.cmpge(self.mie_scattering).all()
            && self.mie_g.is_finite()
            && self.mie_g.abs() < 1.0
            && nonnegative(self.solar_irradiance)
    }

    fn density(&self, position: DVec3) -> (f64, f64) {
        let height = (position.length() - self.planet_radius).max(0.0);
        ((-height / self.rayleigh_scale_height).exp(), (-height / self.mie_scale_height).exp())
    }

    fn top_distance(&self, position: DVec3, direction: DVec3) -> f64 {
        sphere_roots(position, direction, self.planet_radius + self.atmosphere_height)
            .map_or(0.0, |(_, far)| far.max(0.0))
    }

    fn ground_distance(&self, position: DVec3, direction: DVec3) -> Option<f64> {
        let (near, far) = sphere_roots(position, direction, self.planet_radius)?;
        // Ignore the zero-distance intersection when leaving the surface.
        if near >= 0.0 && far > 0.0 {
            Some(near)
        } else if position.length() <= self.planet_radius + 1e-5 && position.dot(direction) < 0.0 && far > 0.0 {
            Some(0.0)
        } else {
            None
        }
    }

    /// Radiance toward a normalized view direction from an observer at the
    /// planet's north pole. Sun direction points from the observer to the sun.
    /// Returns None for invalid inputs. Ground reflection and multiple scattering
    /// are intentionally excluded from this reference.
    pub fn sky_radiance(&self, altitude: f64, view: DVec3, sun: DVec3) -> Option<DVec3> {
        if !self.is_valid()
            || !altitude.is_finite()
            || altitude < 0.0
            || altitude >= self.atmosphere_height
            || !view.is_finite()
            || !sun.is_finite()
            || view.length_squared() < 1e-20
            || sun.length_squared() < 1e-20
        {
            return None;
        }
        let view = view.normalize();
        let sun = sun.normalize();
        let origin = DVec3::Y * (self.planet_radius + altitude);
        let mut distance = self.top_distance(origin, view);
        if let Some(ground) = self.ground_distance(origin, view) {
            distance = distance.min(ground);
        }
        const VIEW_STEPS: usize = 32;
        const SUN_STEPS: usize = 16;
        let step = distance / VIEW_STEPS as f64;
        let mu = view.dot(sun).clamp(-1.0, 1.0);
        let rayleigh_phase = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
        let g = self.mie_g;
        let mie_phase = (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * mu).powf(1.5));
        let mut view_r = 0.0;
        let mut view_m = 0.0;
        let mut result = DVec3::ZERO;
        for i in 0..VIEW_STEPS {
            let point = origin + view * ((i as f64 + 0.5) * step);
            let (r, m) = self.density(point);
            let mid_r = view_r + r * step * 0.5;
            let mid_m = view_m + m * step * 0.5;
            if self.ground_distance(point, sun).is_none() {
                let sun_step = self.top_distance(point, sun) / SUN_STEPS as f64;
                let mut sun_r = 0.0;
                let mut sun_m = 0.0;
                for j in 0..SUN_STEPS {
                    let sample = point + sun * ((j as f64 + 0.5) * sun_step);
                    let (sr, sm) = self.density(sample);
                    sun_r += sr * sun_step;
                    sun_m += sm * sun_step;
                }
                let extinction = self.rayleigh_scattering * (mid_r + sun_r) + self.mie_extinction * (mid_m + sun_m);
                let transmission = (-extinction).exp();
                let scattering =
                    self.rayleigh_scattering * (r * rayleigh_phase) + self.mie_scattering * (m * mie_phase);
                result += transmission * scattering * step;
            }
            view_r += r * step;
            view_m += m * step;
        }
        Some(result * self.solar_irradiance)
    }

    /// Equirectangular HDR pixels, with north at +Z and up at +Y.
    pub fn sky_panorama(&self, width: u32, height: u32, altitude: f64, sun: DVec3) -> Option<Vec<[f32; 4]>> {
        if width == 0 || height == 0 || width > 2048 || height > 1024 {
            return None;
        }
        let mut pixels = Vec::with_capacity(width as usize * height as usize);
        for y in 0..height {
            let elevation = PI * (0.5 - (y as f64 + 0.5) / height as f64);
            for x in 0..width {
                let azimuth = 2.0 * PI * (x as f64 + 0.5) / width as f64;
                let direction =
                    DVec3::new(elevation.cos() * azimuth.sin(), elevation.sin(), elevation.cos() * azimuth.cos());
                let c = self.sky_radiance(altitude, direction, sun)?;
                pixels.push([c.x as f32, c.y as f32, c.z as f32, 1.0]);
            }
        }
        Some(pixels)
    }
}

/// Approximate direct sunlight at ground level with a smooth horizon transition.
pub fn solar_lighting(latitude: f64, declination: f64, hour: f64, noon: DVec3) -> Option<(DVec3, DVec3)> {
    if !noon.is_finite() || noon.min_element() < 0.0 {
        return None;
    }
    let direction = sun_direction(latitude, declination, hour)?;
    let elevation = direction.y.clamp(-1.0, 1.0).asin().to_degrees();
    let smooth = |low: f64, high: f64| {
        let t = ((elevation - low) / (high - low)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let daylight = smooth(-6.0, 3.0);
    let white = smooth(0.0, 25.0);
    let warm = DVec3::new(1.0, 0.48, 0.22);
    Some((direction, noon * warm.lerp(DVec3::ONE, white) * daylight))
}

fn sphere_roots(origin: DVec3, direction: DVec3, radius: f64) -> Option<(f64, f64)> {
    let b = origin.dot(direction);
    // Factoring the difference of squares reduces cancellation near the surface.
    let length = origin.length();
    let c = (length - radius) * (length + radius);
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    Some((-b - root, -b + root))
}

/// Geometric sun direction in an east/up/north coordinate system. Hours are
/// local solar time. Longitude, refraction and equation-of-time are excluded.
pub fn sun_direction(latitude_degrees: f64, declination_degrees: f64, solar_hour: f64) -> Option<DVec3> {
    if !latitude_degrees.is_finite()
        || latitude_degrees.abs() > 90.0
        || !declination_degrees.is_finite()
        || declination_degrees.abs() > 90.0
        || !solar_hour.is_finite()
    {
        return None;
    }
    let lat = latitude_degrees.to_radians();
    let dec = declination_degrees.to_radians();
    let hour = ((solar_hour.rem_euclid(24.0) - 12.0) * 15.0).to_radians();
    Some(DVec3::new(
        -dec.cos() * hour.sin(),
        lat.sin() * dec.sin() + lat.cos() * dec.cos() * hour.cos(),
        lat.cos() * dec.sin() - lat.sin() * dec.cos() * hour.cos(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solar_lighting_fades_and_wraps() {
        let noon = DVec3::splat(2.0);
        assert_eq!(solar_lighting(45., 0., 12., noon).unwrap().1, noon);
        assert_eq!(solar_lighting(45., 0., 0., noon).unwrap().1, DVec3::ZERO);
        assert_eq!(solar_lighting(45., 0., 0., noon), solar_lighting(45., 0., 24., noon));
        let sunrise = solar_lighting(45., 0., 6., noon).unwrap().1;
        assert!(sunrise.x > sunrise.z && sunrise.z > 0.);
        assert!(solar_lighting(45., 0., 12., DVec3::splat(f64::NAN)).is_none());
    }

    #[test]
    fn solar_cycle_is_periodic_and_oriented() {
        let morning = sun_direction(45.0, 0.0, 6.0).unwrap();
        let noon = sun_direction(45.0, 0.0, 12.0).unwrap();
        let night = sun_direction(45.0, 0.0, 0.0).unwrap();
        assert!(morning.x > 0.99 && noon.y > 0.7 && night.y < -0.7);
        assert!((sun_direction(45.0, 0.0, 24.0).unwrap() - night).length() < 1e-12);
        assert!(sun_direction(91.0, 0.0, 12.0).is_none());
    }

    #[test]
    fn daylight_is_blue_and_night_is_dark() {
        let atmosphere = Atmosphere::default();
        let sun = sun_direction(45.0, 0.0, 12.0).unwrap();
        let day = atmosphere.sky_radiance(2.0, DVec3::Y, sun).unwrap();
        let night = atmosphere.sky_radiance(2.0, DVec3::Y, -DVec3::Y).unwrap();
        assert!(day.z > day.x && day.x > 0.0);
        assert!(night.length() < day.length() * 0.01);
    }

    #[test]
    fn ground_and_invalid_inputs_are_handled() {
        let atmosphere = Atmosphere::default();
        assert_eq!(atmosphere.sky_radiance(0.0, -DVec3::Y, DVec3::Y), Some(DVec3::ZERO));
        assert!(atmosphere.sky_radiance(-1.0, DVec3::Y, DVec3::Y).is_none());
        assert!(atmosphere.sky_radiance(0.0, DVec3::ZERO, DVec3::Y).is_none());
        assert!(Atmosphere { mie_g: 1.0, ..atmosphere }.sky_radiance(0.0, DVec3::Y, DVec3::Y).is_none());
    }

    #[test]
    fn panorama_is_finite() {
        let pixels = Atmosphere::default().sky_panorama(16, 8, 2.0, DVec3::Y).unwrap();
        assert_eq!(pixels.len(), 128);
        assert!(pixels.iter().flatten().all(|v| v.is_finite() && *v >= 0.0));
    }
}
