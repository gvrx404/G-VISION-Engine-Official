//! Kinematic capsule movement in Jolt's local coordinate frame.
use crate::{Physics, RigidBody, SweepContact, SweepError};
use glam::{Quat, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct CapsuleMotion {
    pub radius: f32,
    pub half_height: f32,
    /// Distance kept before a hit surface.
    pub skin: f32,
    /// Minimum upward component of a walkable surface normal.
    pub min_ground_normal_y: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct MotionResult {
    pub position: Vec3,
    pub grounded: bool,
    pub last_contact: Option<SweepContact>,
}

#[derive(Debug, Clone, Copy)]
pub struct RecoveryResult {
    pub position: Vec3,
    pub resolved: bool,
    pub iterations: u8,
}

/// A support body and its pose at the time the character was grounded.
#[derive(Debug, Clone, Copy)]
pub struct PlatformAnchor {
    body: RigidBody,
    position: Vec3,
    rotation: Quat,
}

impl CapsuleMotion {
    fn valid(&self) -> bool {
        (0.001..=1000.).contains(&self.radius)
            && (0.0..=1000.).contains(&self.half_height)
            && (0.0001..=1.).contains(&self.skin)
            && (0.0..=1.).contains(&self.min_ground_normal_y)
    }

    /// Capture the walkable support under the capsule before the world steps.
    pub fn platform_anchor(
        &self,
        physics: &Physics,
        position: Vec3,
        probe_distance: f32,
        ignored: Option<RigidBody>,
    ) -> Result<Option<PlatformAnchor>, SweepError> {
        let Some(hit) = self.ground_probe(physics, position, probe_distance, ignored)? else { return Ok(None) };
        let position = physics.position(hit.body).ok_or(SweepError::InvalidHandle)?;
        let rotation = physics.rotation(hit.body).ok_or(SweepError::InvalidHandle)?;
        Ok(Some(PlatformAnchor { body: hit.body, position, rotation }))
    }

    /// Carry the capsule by the support's translation and rotation since capture.
    /// Sweep short chords along the interpolated arc and stop at an obstruction.
    /// Capture a fresh anchor after moving.
    pub fn carry_with_platform(
        &self,
        physics: &Physics,
        anchor: PlatformAnchor,
        position: Vec3,
        ignored: Option<RigidBody>,
    ) -> Result<MotionResult, SweepError> {
        let new_position = physics.position(anchor.body).ok_or(SweepError::InvalidHandle)?;
        let new_rotation = physics.rotation(anchor.body).ok_or(SweepError::InvalidHandle)?;
        if !self.valid() || !position.is_finite() {
            return Err(SweepError::InvalidInput);
        }
        let local = anchor.rotation.inverse() * (position - anchor.position);
        let relative = anchor.rotation.inverse() * new_rotation;
        let angle = 2. * Vec3::new(relative.x, relative.y, relative.z).length().atan2(relative.w.abs());
        // A chord's maximum deviation is r * (1 - cos(theta / 2)).
        // Use the full local distance as a conservative rotation radius.
        let radius = local.length();
        if !angle.is_finite() || !radius.is_finite() {
            return Err(SweepError::InvalidInput);
        }
        let mut steps = 1usize;
        let deviation = |steps: usize| 2. * radius * (angle / (4. * steps as f32)).sin().powi(2);
        while angle / steps as f32 > 0.08726646 || deviation(steps) > self.skin * 0.5 {
            if steps >= 128 {
                return Err(SweepError::InvalidInput);
            }
            steps += 1;
        }
        // Inflate the sweep by the chord's maximum deviation so a thin
        // obstacle between the chord and the arc is also queried.
        let padding = deviation(steps);
        if self.radius + padding > 1000. {
            return Err(SweepError::InvalidInput);
        }
        let mut result = MotionResult { position, grounded: false, last_contact: None };
        for step in 1..=steps {
            let t = step as f32 / steps as f32;
            let target = anchor.position.lerp(new_position, t) + anchor.rotation.slerp(new_rotation, t) * local;
            let part = self.slide_with_padding(
                physics,
                result.position,
                target - result.position,
                [ignored, Some(anchor.body)],
                padding,
                false,
            )?;
            result.position = part.position;
            result.grounded |= part.grounded;
            if part.last_contact.is_some() {
                result.last_contact = part.last_contact;
                break;
            }
        }
        Ok(result)
    }

    /// Resolve overlaps by moving along the deepest contact normal. Total
    /// correction and iteration count are bounded. Check resolved before
    /// accepting the position in a movement controller.
    pub fn recover_penetration(
        &self,
        physics: &Physics,
        position: Vec3,
        max_correction: f32,
        ignored: Option<RigidBody>,
    ) -> Result<RecoveryResult, SweepError> {
        if !self.valid()
            || !position.is_finite()
            || !max_correction.is_finite()
            || !(0.001..=10.).contains(&max_correction)
        {
            return Err(SweepError::InvalidInput);
        }
        let mut position = position;
        let mut budget = max_correction;
        let mut iterations = 0;
        for _ in 0..8 {
            let Some(hit) = physics.capsule_overlap(position, self.radius, self.half_height, ignored)? else {
                return Ok(RecoveryResult { position, resolved: true, iterations });
            };
            let distance = (hit.depth + self.skin).min(budget);
            if distance <= 0. {
                break;
            }
            position += hit.normal * distance;
            budget = (budget - distance).max(0.);
            iterations += 1;
        }
        let resolved = physics.capsule_overlap(position, self.radius, self.half_height, ignored)?.is_none();
        Ok(RecoveryResult { position, resolved, iterations })
    }

    /// Move through up to four contacts, projecting remaining displacement onto
    /// each hit plane. Reported zero-fraction contacts stop movement. Jolt may
    /// allow movement out of an initial overlap. The caller supplies gravity.
    pub fn move_and_slide(
        &self,
        physics: &Physics,
        position: Vec3,
        displacement: Vec3,
        ignored: Option<RigidBody>,
    ) -> Result<MotionResult, SweepError> {
        self.slide_excluding(physics, position, displacement, [ignored, None], false)
    }

    fn move_and_slide_with_slope_limit(
        &self,
        physics: &Physics,
        position: Vec3,
        displacement: Vec3,
        ignored: Option<RigidBody>,
    ) -> Result<MotionResult, SweepError> {
        self.slide_excluding(physics, position, displacement, [ignored, None], true)
    }

    fn slide_excluding(
        &self,
        physics: &Physics,
        position: Vec3,
        displacement: Vec3,
        ignored: [Option<RigidBody>; 2],
        reject_steep_uphill: bool,
    ) -> Result<MotionResult, SweepError> {
        self.slide_with_padding(physics, position, displacement, ignored, 0., reject_steep_uphill)
    }

    fn slide_with_padding(
        &self,
        physics: &Physics,
        position: Vec3,
        displacement: Vec3,
        ignored: [Option<RigidBody>; 2],
        padding: f32,
        reject_steep_uphill: bool,
    ) -> Result<MotionResult, SweepError> {
        if !self.valid() || !crate::valid(position) || !crate::valid(displacement) {
            return Err(SweepError::InvalidInput);
        }
        // Even a zero-length move must reject stale exclusions.
        for body in ignored.into_iter().flatten() {
            if physics.position(body).is_none() {
                return Err(SweepError::InvalidHandle);
            }
        }
        let mut position = position;
        let mut remaining = displacement;
        let mut grounded = false;
        let mut last_contact = None;
        for _ in 0..4 {
            let distance = remaining.length();
            if distance < 0.00001 {
                break;
            }
            let Some(hit) = physics.sweep_capsule_contact_excluding(
                position,
                remaining,
                self.radius + padding,
                self.half_height,
                ignored,
            )?
            else {
                position += remaining;
                break;
            };
            let normal = if reject_steep_uphill && hit.normal.y > 0. && hit.normal.y < self.min_ground_normal_y {
                Vec3::new(hit.normal.x, 0., hit.normal.z).normalize_or_zero()
            } else {
                hit.normal
            };
            grounded |= hit.normal.y >= self.min_ground_normal_y && hit.normal.y > 0.;
            last_contact = Some(hit);
            if hit.fraction <= 0. {
                let into = remaining.dot(normal);
                if into >= -0.00001 {
                    break;
                }
                remaining -= normal * into;
                continue;
            }
            let travel = (hit.fraction - self.skin / distance).clamp(0., 1.);
            position += remaining * travel;
            remaining *= 1. - travel;
            let into = remaining.dot(normal);
            if into >= -0.00001 {
                break;
            }
            remaining -= normal * into;
        }
        // A valid origin and displacement can still leave the local frame.
        if !crate::valid(position) {
            return Err(SweepError::InvalidInput);
        }
        Ok(MotionResult { position, grounded, last_contact })
    }

    /// Try stepping over a low obstacle during horizontal movement.
    /// The character must start on walkable ground. A blocked upward sweep
    /// or missing walkable landing leaves the ordinary slide result intact.
    pub fn move_with_step(
        &self,
        physics: &Physics,
        position: Vec3,
        displacement: Vec3,
        max_step: f32,
        ignored: Option<RigidBody>,
    ) -> Result<MotionResult, SweepError> {
        if !max_step.is_finite() || !(0.001..=2.).contains(&max_step) {
            return Err(SweepError::InvalidInput);
        }
        let baseline = self.move_and_slide_with_slope_limit(physics, position, displacement, ignored)?;
        if displacement.y.abs() > 0.00001
            || baseline.last_contact.is_none()
            || displacement.length_squared() < 1e-8
            || self.ground_probe(physics, position, self.skin * 3., ignored)?.is_none()
        {
            return Ok(baseline);
        }
        let up = Vec3::Y * max_step;
        let raised = position + up;
        // An optional step must not invalidate an otherwise valid slide.
        if !crate::valid(raised) {
            return Ok(baseline);
        }
        if physics.sweep_capsule_contact(position, up, self.radius, self.half_height, ignored)?.is_some() {
            return Ok(baseline);
        }
        if !crate::valid(raised + displacement) {
            return Ok(baseline);
        }
        let forward = self.move_and_slide_with_slope_limit(physics, raised, displacement, ignored)?;
        let down = -Vec3::Y * (max_step + self.skin * 3.);
        let Some(landing) =
            physics.sweep_capsule_contact(forward.position, down, self.radius, self.half_height, ignored)?
        else {
            return Ok(baseline);
        };
        if landing.normal.y <= 0. || landing.normal.y < self.min_ground_normal_y {
            return Ok(baseline);
        }
        let landed = forward.position + down * (landing.fraction - self.skin / down.length()).max(0.);
        if !crate::valid(landed) {
            return Ok(baseline);
        }
        let direction = displacement.normalize();
        if (landed - position).dot(direction) <= (baseline.position - position).dot(direction) + self.skin {
            return Ok(baseline);
        }
        Ok(MotionResult { position: landed, grounded: true, last_contact: Some(landing) })
    }

    /// Probe downward for a walkable surface within the supplied distance.
    pub fn ground_probe(
        &self,
        physics: &Physics,
        position: Vec3,
        distance: f32,
        ignored: Option<RigidBody>,
    ) -> Result<Option<SweepContact>, SweepError> {
        if !self.valid() || !distance.is_finite() || distance <= 0. {
            return Err(SweepError::InvalidInput);
        }
        let hit =
            physics.sweep_capsule_contact(position, -Vec3::Y * distance, self.radius, self.half_height, ignored)?;
        Ok(hit.filter(|h| h.normal.y > 0. && h.normal.y >= self.min_ground_normal_y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controller() -> CapsuleMotion {
        CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 }
    }

    #[test]
    fn stationary_motion_rejects_out_of_frame_coordinates() {
        let physics = Physics::new().unwrap();
        let motion = controller();
        assert!(motion.move_and_slide(&physics, Vec3::X * 100_001., Vec3::ZERO, None).is_err());
        assert!(motion.move_and_slide(&physics, Vec3::ZERO, Vec3::X * 100_001., None).is_err());
        assert_eq!(motion.move_and_slide(&physics, Vec3::ZERO, Vec3::ZERO, None).unwrap().position, Vec3::ZERO);
    }

    #[test]
    fn stationary_motion_rejects_stale_ignored_body() {
        let mut physics = Physics::new().unwrap();
        let body = physics.add_box(Vec3::ZERO, Vec3::ONE, false).unwrap();
        assert!(physics.remove(body));
        assert!(matches!(
            controller().move_and_slide(&physics, Vec3::ZERO, Vec3::ZERO, Some(body)),
            Err(SweepError::InvalidHandle)
        ));
    }

    #[test]
    fn optional_step_falls_back_at_frame_boundary() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(99_998., -0.5, 0.), Vec3::new(4., 0.5, 4.), false).unwrap();
        physics.add_box(Vec3::new(99_999.5, 0.2, 0.), Vec3::new(0.2, 0.2, 1.), false).unwrap();
        let motion = controller();
        let start = Vec3::new(99_998.5, 0.92, 0.);
        let delta = Vec3::X * 2.;
        let baseline = motion.move_and_slide(&physics, start, delta, None).unwrap();
        assert!(baseline.last_contact.is_some());
        let stepped = motion.move_with_step(&physics, start, delta, 0.5, None).unwrap();
        assert_eq!(stepped.position, baseline.position);
    }

    #[test]
    fn movement_cannot_return_a_position_outside_the_local_frame() {
        let physics = Physics::new().unwrap();
        let motion = controller();
        assert!(motion.move_and_slide(&physics, Vec3::X * 99_999., Vec3::X * 2., None).is_err());
        assert_eq!(motion.move_and_slide(&physics, Vec3::X * 99_999., Vec3::X, None).unwrap().position.x, 100_000.);
    }

    #[test]
    fn carries_from_translating_and_rotating_platform() {
        let mut physics = Physics::new().unwrap();
        let platform =
            physics.add_kinematic_box(Vec3::new(0., -0.5, 0.), Vec3::new(2., 0.5, 2.), Quat::IDENTITY).unwrap();
        let motion = controller();
        let start = Vec3::new(0.5, 0.92, 0.);
        let anchor = motion.platform_anchor(&physics, start, 0.1, None).unwrap().unwrap();
        let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        assert!(physics.move_kinematic(platform, Vec3::new(1., -0.5, 0.), rotation, 1. / 60.));
        assert!(physics.step(60));
        let carried = motion.carry_with_platform(&physics, anchor, start, None).unwrap();
        assert!((carried.position - Vec3::new(1., 0.92, -0.5)).length() < 0.01, "{carried:?}");
        assert!(physics.remove(platform));
        assert!(motion.carry_with_platform(&physics, anchor, start, None).is_err());
    }

    #[test]
    fn platform_carry_stops_at_other_obstacles() {
        let mut physics = Physics::new().unwrap();
        let platform =
            physics.add_kinematic_box(Vec3::new(0., -0.5, 0.), Vec3::new(2., 0.5, 2.), Quat::IDENTITY).unwrap();
        physics.add_box(Vec3::new(2., 1., 0.), Vec3::new(0.2, 2., 2.), false).unwrap();
        let motion = controller();
        let start = Vec3::new(0., 0.92, 0.);
        let anchor = motion.platform_anchor(&physics, start, 0.1, None).unwrap().unwrap();
        assert!(physics.move_kinematic(platform, Vec3::new(3., -0.5, 0.), Quat::IDENTITY, 1. / 60.));
        assert!(physics.step(60));
        let carried = motion.carry_with_platform(&physics, anchor, start, None).unwrap();
        assert!(carried.position.x < 1.51 && carried.position.x > 1.4, "{carried:?}");
    }

    #[test]
    fn rotating_platform_detects_obstacle_on_arc() {
        let mut physics = Physics::new().unwrap();
        let platform =
            physics.add_kinematic_box(Vec3::new(0., -0.5, 0.), Vec3::new(2., 0.5, 2.), Quat::IDENTITY).unwrap();
        physics.add_box(Vec3::new(1.06066, 0.92, -1.06066), Vec3::splat(0.08), false).unwrap();
        let motion = controller();
        let start = Vec3::new(1.5, 0.92, 0.);
        let anchor = motion.platform_anchor(&physics, start, 0.1, None).unwrap().unwrap();
        assert!(physics.move_kinematic(
            platform,
            Vec3::new(0., -0.5, 0.),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            1. / 60.
        ));
        assert!(physics.step(60));
        let carried = motion.carry_with_platform(&physics, anchor, start, None).unwrap();
        assert!(carried.last_contact.is_some(), "{carried:?}");
        assert!((carried.position - Vec3::new(0., 0.92, -1.5)).length() > 0.2, "{carried:?}");
    }

    #[test]
    fn recovers_overlap_with_bounded_correction() {
        let mut physics = Physics::new().unwrap();
        let body = physics.add_box(Vec3::ZERO, Vec3::ONE, false).unwrap();
        let start = Vec3::X * 1.1;
        let overlap = physics.capsule_overlap(start, 0.3, 0.6, None).unwrap().unwrap();
        assert_eq!(overlap.body, body);
        assert!(overlap.normal.x > 0.9 && overlap.depth > 0.19);
        let motion = controller();
        let limited = motion.recover_penetration(&physics, start, 0.05, None).unwrap();
        assert!(!limited.resolved);
        assert!((limited.position - start).length() <= 0.05001);
        let recovered = motion.recover_penetration(&physics, start, 1., None).unwrap();
        assert!(recovered.resolved && recovered.position.x > 1.3);
        assert!(physics.capsule_overlap(recovered.position, 0.3, 0.6, None).unwrap().is_none());
        let ignored = motion.recover_penetration(&physics, start, 1., Some(body)).unwrap();
        assert!(ignored.resolved && ignored.iterations == 0);
        assert!(physics.remove(body));
        assert!(motion.recover_penetration(&physics, start, 1., Some(body)).is_err());
    }

    #[test]
    fn recovery_handles_two_surfaces() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(10., 0.5, 10.), false).unwrap();
        physics.add_box(Vec3::new(-1., 0., 0.), Vec3::new(0.5, 10., 10.), false).unwrap();
        let start = Vec3::new(-0.3, 0.2, 0.);
        let result = controller().recover_penetration(&physics, start, 2., None).unwrap();
        assert!(result.resolved, "{result:?}");
        assert!(result.iterations >= 2 && result.iterations <= 8);
        assert!(result.position.x > -0.2 && result.position.y > 0.4);
    }

    #[test]
    fn steps_onto_low_obstacle_and_rejects_low_ceiling() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(10., 0.5, 10.), false).unwrap();
        physics.add_box(Vec3::new(2., -0.35, 0.), Vec3::new(0.6, 0.15, 2.), false).unwrap();
        let motion = controller();
        let start = Vec3::new(0., 0.42, 0.);
        let displacement = Vec3::X * 2.;
        let result = motion.move_with_step(&physics, start, displacement, 0.4, None).unwrap();
        assert!(result.position.x > 1.95 && result.position.y > 0.7, "{result:?}");
        assert!(result.grounded);
        physics.add_box(Vec3::new(0., 1.6, 0.), Vec3::new(1., 0.1, 2.), false).unwrap();
        let blocked = motion.move_with_step(&physics, start, displacement, 0.4, None).unwrap();
        assert!(blocked.position.x < 1.5, "{blocked:?}");
        assert!(motion.move_with_step(&physics, start, displacement, f32::NAN, None).is_err());
    }

    #[test]
    fn step_requires_ground_and_respects_height_limit() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(10., 0.5, 10.), false).unwrap();
        physics.add_box(Vec3::new(2., 0., 0.), Vec3::new(0.6, 0.5, 2.), false).unwrap();
        let motion = controller();
        let start = Vec3::new(0., 0.42, 0.);
        let delta = Vec3::X * 2.;
        let result = motion.move_with_step(&physics, start, delta, 0.4, None).unwrap();
        assert!(result.position.x < 1.2, "{result:?}");
        let airborne = start + Vec3::Y * 2.;
        let result = motion.move_with_step(&physics, airborne, delta, 0.4, None).unwrap();
        assert_eq!(result.position, airborne + delta);
    }

    #[test]
    fn slides_along_wall_and_probes_floor() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(3., 0., 0.), Vec3::new(0.5, 5., 10.), false).unwrap();
        let floor = physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(10., 0.5, 10.), false).unwrap();
        let motion = controller();
        let result = motion.move_and_slide(&physics, Vec3::new(0., 0.45, 0.), Vec3::new(5., 0., 3.), None).unwrap();
        assert!(result.position.x < 2.21 && result.position.x > 2.1);
        assert!(result.position.z > 2.9);
        let ground = motion.ground_probe(&physics, result.position, 0.1, None).unwrap().unwrap();
        assert_eq!(ground.body, floor);
        assert!(ground.normal.y > 0.99);
    }

    #[test]
    fn capsule_moves_up_walkable_static_mesh_slope() {
        let mut physics = Physics::new().unwrap();
        let vertices =
            [Vec3::new(-4., 0., -3.), Vec3::new(4., 4.619, -3.), Vec3::new(4., 4.619, 3.), Vec3::new(-4., 0., 3.)];
        physics.add_static_mesh(Vec3::ZERO, Quat::IDENTITY, &vertices, &[0, 2, 1, 0, 3, 2]).unwrap();
        let motion = CapsuleMotion { min_ground_normal_y: 0.7, ..controller() };
        let mut position = Vec3::new(-3., 0.577 + 0.95, 0.);
        assert!(motion.ground_probe(&physics, position, 0.2, None).unwrap().is_some());
        let initial_height = position.y;
        for _ in 0..30 {
            let result = motion.move_and_slide(&physics, position, Vec3::X * 0.1, None).unwrap();
            position = result.position;
        }
        assert!(position.x > -0.8, "capsule did not make forward progress: {position:?}");
        assert!(position.y > initial_height + 1.1, "capsule did not climb the slope: {position:?}");
        assert!(motion.ground_probe(&physics, position, 0.2, None).unwrap().is_some());
    }

    #[test]
    fn capsule_does_not_climb_unwalkable_static_mesh_slope() {
        let mut physics = Physics::new().unwrap();
        let vertices =
            [Vec3::new(-4., 0., -3.), Vec3::new(4., 16., -3.), Vec3::new(4., 16., 3.), Vec3::new(-4., 0., 3.)];
        physics.add_static_mesh(Vec3::ZERO, Quat::IDENTITY, &vertices, &[0, 2, 1, 0, 3, 2]).unwrap();
        let motion = CapsuleMotion { min_ground_normal_y: 0.7, ..controller() };
        let mut position = Vec3::new(-3., 2. + 1.3, 0.);
        assert!(motion.ground_probe(&physics, position, 0.8, None).unwrap().is_none());
        let initial_height = position.y;
        for _ in 0..20 {
            position = motion.move_with_step(&physics, position, Vec3::X * 0.1, 0.35, None).unwrap().position;
        }
        assert!(position.y < initial_height + 0.1, "capsule climbed an unwalkable slope: {position:?}");
    }

    #[test]
    fn rejects_invalid_motion_and_allows_escape_from_overlap() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::ZERO, Vec3::ONE, false).unwrap();
        let motion = controller();
        assert!(motion.move_and_slide(&physics, Vec3::ZERO, Vec3::NAN, None).is_err());
        let result = motion.move_and_slide(&physics, Vec3::ZERO, Vec3::X, None).unwrap();
        assert_eq!(result.position, Vec3::X);
    }
}
