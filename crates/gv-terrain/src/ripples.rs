//! Localized, time-limited water ripple events.
use glam::DVec2;

#[derive(Debug, Clone, Copy)]
pub struct Ripple {
    pub center: DVec2,
    pub start: f64,
    pub amplitude: f64,
    pub wavelength: f64,
    pub speed: f64,
    pub radius: f64,
    pub lifetime: f64,
}

impl Ripple {
    fn valid(self) -> bool {
        self.center.is_finite()
            && self.start.is_finite()
            && self.amplitude.is_finite()
            && self.wavelength.is_finite()
            && self.wavelength >= 0.01
            && self.speed.is_finite()
            && self.speed >= 0.
            && self.radius.is_finite()
            && self.radius > 0.
            && self.lifetime.is_finite()
            && self.lifetime > 0.
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RippleSample {
    pub height: f64,
    pub gradient: DVec2,
    pub velocity: f64,
}

#[derive(Default)]
pub struct Ripples {
    events: Vec<Ripple>,
}

impl Ripples {
    pub const CAPACITY: usize = 64;

    /// Insert a validated event, evicting the oldest insertion at capacity.
    pub fn push(&mut self, ripple: Ripple) -> bool {
        if !ripple.valid() {
            return false;
        }
        if self.events.len() == Self::CAPACITY {
            self.events.remove(0);
        }
        self.events.push(ripple);
        true
    }

    pub fn expire(&mut self, seconds: f64) -> bool {
        if !seconds.is_finite() {
            return false;
        }
        self.events.retain(|r| seconds < r.start + r.lifetime);
        true
    }

    /// Evaluate radial height, spatial derivatives and vertical velocity.
    pub fn sample(&self, point: DVec2, seconds: f64) -> Option<RippleSample> {
        if !point.is_finite() || !seconds.is_finite() {
            return None;
        }
        let mut result = RippleSample::default();
        for r in &self.events {
            let age = seconds - r.start;
            let delta = point - r.center;
            let distance = delta.length();
            if age < 0. || age >= r.lifetime || distance >= r.radius {
                continue;
            }
            // Smooth the radial coordinate at the center.
            let soft = (distance * distance + 0.0001).sqrt();
            let radial = soft - 0.01;
            let t = (distance / r.radius).clamp(0., 1.);
            let spatial = 1. - t * t * (3. - 2. * t);
            let spatial_derivative = -6. * t * (1. - t) / r.radius;
            let time = 1. - age / r.lifetime;
            let k = std::f64::consts::TAU / r.wavelength;
            let phase = k * (radial - r.speed * age);
            let (sin, cos) = phase.sin_cos();
            let amplitude = r.amplitude * time * time;
            result.height += amplitude * spatial * sin;
            let derivative = amplitude * (spatial_derivative * sin + spatial * cos * k * distance / soft);
            if distance > 0. {
                result.gradient += delta / distance * derivative;
            }
            result.velocity +=
                r.amplitude * spatial * (-2. * time / r.lifetime * sin - time * time * cos * k * r.speed);
        }
        (result.height.is_finite() && result.gradient.is_finite() && result.velocity.is_finite()).then_some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> Ripple {
        Ripple { center: DVec2::ZERO, start: 1., amplitude: 0.1, wavelength: 2., speed: 1., radius: 5., lifetime: 4. }
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let mut ripples = Ripples::default();
        assert!(ripples.push(event()));
        let p = DVec2::new(0.8, 0.4);
        let t = 2.;
        let sample = ripples.sample(p, t).unwrap();
        let e = 1e-5;
        let dx = (ripples.sample(p + DVec2::X * e, t).unwrap().height
            - ripples.sample(p - DVec2::X * e, t).unwrap().height)
            / (2. * e);
        let dt = (ripples.sample(p, t + e).unwrap().height - ripples.sample(p, t - e).unwrap().height) / (2. * e);
        assert!((sample.gradient.x - dx).abs() < 1e-6);
        assert!((sample.velocity - dt).abs() < 1e-6);
        assert_eq!(ripples.sample(DVec2::ZERO, t).unwrap().gradient, DVec2::ZERO);
    }

    #[test]
    fn bounds_events_and_lifetime() {
        let mut ripples = Ripples::default();
        assert!(!ripples.push(Ripple { radius: 0., ..event() }));
        for _ in 0..100 {
            assert!(ripples.push(event()));
        }
        assert_eq!(ripples.events.len(), Ripples::CAPACITY);
        assert_eq!(ripples.sample(DVec2::ZERO, 0.).unwrap().height, 0.);
        assert!(ripples.expire(5.));
        assert!(ripples.events.is_empty());
        assert!(ripples.sample(DVec2::NAN, 0.).is_none());
    }
}
