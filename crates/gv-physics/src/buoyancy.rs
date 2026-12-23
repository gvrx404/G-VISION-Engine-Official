//! Approximate rigid-body buoyancy using spherical displacement samples.
use glam::{Quat, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct Pontoon {
    /// Center in body-local meters.
    pub center: Vec3,
    pub radius: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct FluidSample {
    /// World-space water elevation.
    pub height: f32,
    pub velocity: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct BuoyancyConfig {
    pub density: f32,
    pub gravity: f32,
    /// Linear drag rate in inverse seconds.
    pub drag: f32,
}

impl Default for BuoyancyConfig {
    fn default() -> Self {
        Self { density: 1000., gravity: 9.81, drag: 1. }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Wrench {
    pub force: Vec3,
    pub torque: Vec3,
    pub displaced_volume: f32,
}

/// Linear and angular impulses about the center of mass.
#[derive(Debug, Default, Clone, Copy)]
pub struct Impulse {
    pub linear: Vec3,
    pub angular: Vec3,
}

impl Wrench {
    /// Integrate a constant force over a physics step.
    /// Invalid durations or overflowing results are rejected.
    pub fn impulse(self, seconds: f32) -> Option<Impulse> {
        if !seconds.is_finite() || seconds < 0. || !self.force.is_finite() || !self.torque.is_finite() {
            return None;
        }
        let impulse = Impulse { linear: self.force * seconds, angular: self.torque * seconds };
        (impulse.linear.is_finite() && impulse.angular.is_finite()).then_some(impulse)
    }
}

/// Volume and centroid height relative to the center of a sphere cut by a horizontal plane.
pub fn submerged_sphere(radius: f32, water_above_center: f32) -> Option<(f32, f32)> {
    if !radius.is_finite() || radius <= 0. || !water_above_center.is_finite() {
        return None;
    }
    let r = f64::from(radius);
    let y = f64::from(water_above_center).clamp(-r, r);
    let h = y + r;
    let volume = std::f64::consts::PI * h * h * (r - h / 3.);
    let centroid = if volume > 0. { -std::f64::consts::PI * (r * r - y * y).powi(2) / (4. * volume) } else { 0. };
    let result = (volume as f32, centroid as f32);
    (result.0.is_finite() && result.1.is_finite()).then_some(result)
}

/// Evaluate forces about the body center of mass. Pontoons should not overlap.
/// Missing water samples contribute no force. Water is locally approximated as horizontal.
pub fn evaluate(
    pontoons: &[Pontoon],
    center_of_mass: Vec3,
    rotation: Quat,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
    config: BuoyancyConfig,
    water: impl Fn(f32, f32) -> Option<FluidSample>,
) -> Option<Wrench> {
    if !center_of_mass.is_finite()
        || !rotation.is_finite()
        || (rotation.length_squared() - 1.).abs() > 0.001
        || !linear_velocity.is_finite()
        || !angular_velocity.is_finite()
        || !config.density.is_finite()
        || config.density <= 0.
        || !config.gravity.is_finite()
        || config.gravity < 0.
        || !config.drag.is_finite()
        || config.drag < 0.
    {
        return None;
    }
    let mut result = Wrench::default();
    for pontoon in pontoons {
        if !pontoon.center.is_finite() || !pontoon.radius.is_finite() || pontoon.radius <= 0. {
            return None;
        }
        let center = center_of_mass + rotation * pontoon.center;
        if !center.is_finite() {
            return None;
        }
        let Some(fluid) = water(center.x, center.z) else { continue };
        if !fluid.height.is_finite() || !fluid.velocity.is_finite() {
            return None;
        }
        let (volume, centroid_y) = submerged_sphere(pontoon.radius, fluid.height - center.y)?;
        if volume == 0. {
            continue;
        }
        let application = center + Vec3::Y * centroid_y;
        let lever = application - center_of_mass;
        let point_velocity = linear_velocity + angular_velocity.cross(lever);
        let force = Vec3::Y * (config.density * config.gravity * volume)
            + (fluid.velocity - point_velocity) * (config.drag * config.density * volume);
        result.force += force;
        result.torque += lever.cross(force);
        result.displaced_volume += volume;
    }
    (result.force.is_finite() && result.torque.is_finite() && result.displaced_volume.is_finite()).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wrench_integrates_with_validated_step() {
        let wrench = Wrench { force: Vec3::Y * 10., torque: Vec3::Z * 4., displaced_volume: 1. };
        let impulse = wrench.impulse(0.25).unwrap();
        assert_eq!(impulse.linear, Vec3::Y * 2.5);
        assert_eq!(impulse.angular, Vec3::Z);
        assert!(wrench.impulse(-1.).is_none());
        assert!(wrench.impulse(f32::NAN).is_none());
        assert!(wrench.impulse(f32::MAX).is_none());
    }

    #[test]
    fn sphere_volume_and_centroid() {
        assert_eq!(submerged_sphere(1., -1.).unwrap(), (0., 0.));
        let (v, y) = submerged_sphere(1., 0.).unwrap();
        assert!((v - 2. * std::f32::consts::PI / 3.).abs() < 1e-5);
        assert!((y + 0.375).abs() < 1e-5);
        let (v, y) = submerged_sphere(1., 2.).unwrap();
        assert!((v - 4. * std::f32::consts::PI / 3.).abs() < 1e-5);
        assert_eq!(y, 0.);
        assert!(submerged_sphere(0., 0.).is_none());
    }
    #[test]
    fn asymmetric_water_generates_torque_and_drag_opposes_motion() {
        let pontoons = [Pontoon { center: Vec3::X, radius: 1. }];
        let w =
            evaluate(&pontoons, Vec3::ZERO, Quat::IDENTITY, Vec3::X, Vec3::ZERO, BuoyancyConfig::default(), |_, _| {
                Some(FluidSample { height: 0., velocity: Vec3::ZERO })
            })
            .unwrap();
        assert!(w.force.y > 0. && w.force.x < 0. && w.torque.z > 0.);
        let dry = evaluate(
            &pontoons,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
            Vec3::ZERO,
            BuoyancyConfig::default(),
            |_, _| None,
        )
        .unwrap();
        assert_eq!(dry.force, Vec3::ZERO);
    }
}
