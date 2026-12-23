//! World-space vegetation exclusion areas.
use glam::DVec2;

#[derive(Debug, Clone, Copy)]
pub enum Shape {
    Circle { center: DVec2, radius: f64 },
    Box { min: DVec2, max: DVec2 },
}

#[derive(Debug, Clone, Copy)]
pub struct Exclusion {
    shape: Shape,
    fade: f64,
}

impl Exclusion {
    /// Fade is the distance outside the shape over which density returns to one.
    pub fn new(shape: Shape, fade: f64) -> Option<Self> {
        let valid = match shape {
            Shape::Circle { center, radius } => center.is_finite() && radius.is_finite() && radius > 0.,
            Shape::Box { min, max } => min.is_finite() && max.is_finite() && min.x < max.x && min.y < max.y,
        };
        (valid && fade.is_finite() && fade >= 0.).then_some(Self { shape, fade })
    }

    /// Density multiplier at a world position. Invalid positions are excluded.
    pub fn multiplier(self, point: DVec2) -> f64 {
        if !point.is_finite() {
            return 0.;
        }
        let distance = match self.shape {
            Shape::Circle { center, radius } => (point.distance(center) - radius).max(0.),
            Shape::Box { min, max } => (min - point).max(DVec2::ZERO).max(point - max).length(),
        };
        if distance == 0. {
            0.
        } else if self.fade == 0. {
            1.
        } else {
            let t = (distance / self.fade).clamp(0., 1.);
            t * t * (3. - 2. * t)
        }
    }
}

/// Overlapping exclusions use the strongest reduction.
pub fn multiplier(exclusions: &[Exclusion], point: DVec2) -> f64 {
    if !point.is_finite() {
        return 0.;
    }
    exclusions.iter().fold(1.0_f64, |value, exclusion| value.min(exclusion.multiplier(point)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fades_and_combines_shapes() {
        let circle = Exclusion::new(Shape::Circle { center: DVec2::ZERO, radius: 2. }, 2.).unwrap();
        let square = Exclusion::new(Shape::Box { min: DVec2::splat(10.), max: DVec2::splat(12.) }, 0.).unwrap();
        assert_eq!(circle.multiplier(DVec2::ZERO), 0.);
        assert_eq!(circle.multiplier(DVec2::new(3., 0.)), 0.5);
        assert_eq!(multiplier(&[circle, square], DVec2::splat(11.)), 0.);
        assert_eq!(multiplier(&[], DVec2::NAN), 0.);
        assert!(Exclusion::new(Shape::Circle { center: DVec2::ZERO, radius: -1. }, 0.).is_none());
    }
}
