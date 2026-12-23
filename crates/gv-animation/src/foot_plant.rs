//! World-space foot contact anchors for model-space leg IK.
use crate::AnimationError;
use glam::{Mat4, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct FootTarget {
    pub world_position: Vec3,
    pub weight: f32,
}

impl FootTarget {
    /// Build a model-space leg constraint for the two-bone solver.
    pub fn two_bone_constraint(
        self,
        model_to_world: Mat4,
        chain: [usize; 3],
        pole_model: Vec3,
    ) -> Result<crate::ik::Constraint, AnimationError> {
        if !pole_model.is_finite() || !self.weight.is_finite() || !(0. ..=1.).contains(&self.weight) {
            return Err(AnimationError::Transform);
        }
        let [root, middle, tip] = chain;
        Ok(crate::ik::Constraint::TwoBone {
            root,
            middle,
            tip,
            target: self.model_position(model_to_world)?,
            pole: pole_model,
            weight: self.weight,
        })
    }

    /// Align a foot's local up axis with the sampled world-space surface normal.
    /// Apply after the leg constraint so the foot follows the final leg pose.
    pub fn surface_alignment(
        self,
        model_to_world: Mat4,
        tip: usize,
        local_up: Vec3,
        normal_world: Vec3,
    ) -> Result<crate::ik::Constraint, AnimationError> {
        let determinant = model_to_world.determinant();
        if !model_to_world.is_finite()
            || !determinant.is_finite()
            || determinant.abs() < 1e-8
            || !self.weight.is_finite()
            || !(0. ..=1.).contains(&self.weight)
            || !local_up.is_finite()
            || local_up.try_normalize().is_none()
        {
            return Err(AnimationError::Transform);
        }
        let direction = model_to_world
            .transpose()
            .transform_vector3(normal_world)
            .try_normalize()
            .ok_or(AnimationError::Transform)?;
        Ok(crate::ik::Constraint::AlignAxis { joint: tip, local_axis: local_up, direction, weight: self.weight })
    }

    /// Convert the anchor into the coordinate system used by the IK solver.
    pub fn model_position(self, model_to_world: Mat4) -> Result<Vec3, AnimationError> {
        let determinant = model_to_world.determinant();
        if !model_to_world.is_finite() || !determinant.is_finite() || determinant.abs() < 1e-8 {
            return Err(AnimationError::Transform);
        }
        let position = model_to_world.inverse().transform_point3(self.world_position);
        if !position.is_finite() {
            return Err(AnimationError::Transform);
        }
        Ok(position)
    }
}

/// Contact thresholds in world units and seconds. Exit thresholds must be
/// at least as large as entry thresholds to prevent rapid switching.
#[derive(Debug, Clone, Copy)]
pub struct ContactSettings {
    pub enter_height: f32,
    pub exit_height: f32,
    pub enter_speed: f32,
    pub exit_speed: f32,
    pub enter_seconds: f32,
    pub exit_seconds: f32,
}

#[derive(Debug, Clone)]
pub struct ContactDetector {
    settings: ContactSettings,
    previous: Option<Vec3>,
    contact: bool,
    candidate_seconds: f32,
}

impl ContactDetector {
    pub fn new(settings: ContactSettings) -> Result<Self, AnimationError> {
        let values = [
            settings.enter_height,
            settings.exit_height,
            settings.enter_speed,
            settings.exit_speed,
            settings.enter_seconds,
            settings.exit_seconds,
        ];
        if values.iter().any(|v| !v.is_finite() || *v < 0.)
            || settings.exit_height < settings.enter_height
            || settings.exit_speed < settings.enter_speed
        {
            return Err(AnimationError::Transform);
        }
        Ok(Self { settings, previous: None, contact: false, candidate_seconds: 0. })
    }

    pub fn can_shift_origin(&self, shift: Vec3) -> bool {
        shift.is_finite() && self.previous.is_none_or(|point| (point + shift).is_finite())
    }

    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        if !self.can_shift_origin(shift) {
            return Err(AnimationError::Transform);
        }
        self.previous = self.previous.map(|point| point + shift);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.previous = None;
        self.contact = false;
        self.candidate_seconds = 0.;
    }

    /// Estimate contact using height above the sampled surface and foot speed
    /// relative to that surface. The first sample establishes velocity history.
    pub fn update(
        &mut self,
        foot_world: Vec3,
        ground_height: f32,
        surface_velocity: Vec3,
        seconds: f32,
    ) -> Result<bool, AnimationError> {
        if !foot_world.is_finite()
            || !ground_height.is_finite()
            || !surface_velocity.is_finite()
            || !seconds.is_finite()
            || seconds <= 0.
        {
            return Err(AnimationError::Transform);
        }
        let Some(previous) = self.previous else {
            self.previous = Some(foot_world);
            return Ok(self.contact);
        };
        let speed = ((foot_world - previous) / seconds - surface_velocity).length();
        let height = (foot_world.y - ground_height).abs();
        if !speed.is_finite() || !height.is_finite() {
            return Err(AnimationError::Transform);
        }
        let candidate = if self.contact {
            height > self.settings.exit_height || speed > self.settings.exit_speed
        } else {
            height <= self.settings.enter_height && speed <= self.settings.enter_speed
        };
        let threshold = if self.contact { self.settings.exit_seconds } else { self.settings.enter_seconds };
        if candidate {
            self.candidate_seconds = (self.candidate_seconds + seconds).min(threshold);
            if self.candidate_seconds >= threshold {
                self.contact = !self.contact;
                self.candidate_seconds = 0.;
            }
        } else {
            self.candidate_seconds = 0.;
        }
        self.previous = Some(foot_world);
        Ok(self.contact)
    }
}

/// Retains a world-space contact anchor while blending IK in and out.
#[derive(Debug, Clone)]
pub struct FootPlant {
    enter_seconds: f32,
    exit_seconds: f32,
    anchor: Option<Vec3>,
    weight: f32,
}

impl FootPlant {
    pub fn new(enter_seconds: f32, exit_seconds: f32) -> Result<Self, AnimationError> {
        if !enter_seconds.is_finite() || !exit_seconds.is_finite() || enter_seconds < 0. || exit_seconds < 0. {
            return Err(AnimationError::Clip);
        }
        Ok(Self { enter_seconds, exit_seconds, anchor: None, weight: 0. })
    }

    pub fn can_shift_origin(&self, shift: Vec3) -> bool {
        shift.is_finite() && self.anchor.is_none_or(|point| (point + shift).is_finite())
    }

    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        if !self.can_shift_origin(shift) {
            return Err(AnimationError::Transform);
        }
        self.anchor = self.anchor.map(|point| point + shift);
        Ok(())
    }

    /// Release the anchor immediately, for example after a teleport.
    pub fn reset(&mut self) {
        self.anchor = None;
        self.weight = 0.;
    }

    /// Capture the first contact position and keep it through the release fade.
    /// The caller supplies contact detection and the animated foot's world position.
    pub fn update(
        &mut self,
        foot_world: Vec3,
        contact: bool,
        seconds: f32,
    ) -> Result<Option<FootTarget>, AnimationError> {
        self.update_on_surface(foot_world, contact, seconds, Vec3::ZERO)
    }

    /// Move an existing anchor by the supporting surface's world displacement
    /// during this frame. Reset the plant when switching to a different surface.
    pub fn update_on_surface(
        &mut self,
        foot_world: Vec3,
        contact: bool,
        seconds: f32,
        surface_displacement: Vec3,
    ) -> Result<Option<FootTarget>, AnimationError> {
        if !foot_world.is_finite() || !seconds.is_finite() || seconds < 0. || !surface_displacement.is_finite() {
            return Err(AnimationError::Transform);
        }
        let anchor = self.anchor.map(|point| point + surface_displacement);
        if anchor.is_some_and(|point| !point.is_finite()) {
            return Err(AnimationError::Transform);
        }
        self.anchor = anchor;
        if contact {
            self.anchor.get_or_insert(foot_world);
            self.weight =
                if self.enter_seconds == 0. { 1. } else { (self.weight + seconds / self.enter_seconds).min(1.) };
        } else {
            self.weight =
                if self.exit_seconds == 0. { 0. } else { (self.weight - seconds / self.exit_seconds).max(0.) };
            if self.weight == 0. {
                self.anchor = None;
            }
        }
        Ok(self.anchor.map(|world_position| FootTarget { world_position, weight: self.weight }))
    }
}

/// Combined contact detection and support-relative foot locking.
#[derive(Clone)]
pub struct FootContact {
    detector: ContactDetector,
    plant: FootPlant,
}

impl FootContact {
    pub fn new(settings: ContactSettings, enter_seconds: f32, exit_seconds: f32) -> Result<Self, AnimationError> {
        Ok(Self { detector: ContactDetector::new(settings)?, plant: FootPlant::new(enter_seconds, exit_seconds)? })
    }

    pub fn can_shift_origin(&self, shift: Vec3) -> bool {
        self.detector.can_shift_origin(shift) && self.plant.can_shift_origin(shift)
    }

    /// Translate cached world positions without changing contact timing.
    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        if !self.can_shift_origin(shift) {
            return Err(AnimationError::Transform);
        }
        self.detector.shift_origin(shift)?;
        self.plant.shift_origin(shift)
    }

    /// Reset when teleporting or changing supporting surfaces.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.plant.reset();
    }

    /// Sample the animated foot and a surface under it. Surface velocity is
    /// assumed constant over this frame. The returned target can drive leg IK.
    pub fn update(
        &mut self,
        foot_world: Vec3,
        ground_height: f32,
        surface_velocity: Vec3,
        seconds: f32,
    ) -> Result<Option<FootTarget>, AnimationError> {
        self.update_with_sole_height(foot_world, ground_height, surface_velocity, seconds, None)
    }

    /// Optionally project the foot joint onto the surface plus its sole height.
    pub fn update_with_sole_height(
        &mut self,
        foot_world: Vec3,
        ground_height: f32,
        surface_velocity: Vec3,
        seconds: f32,
        sole_height: Option<f32>,
    ) -> Result<Option<FootTarget>, AnimationError> {
        if sole_height.is_some_and(|height| !height.is_finite() || height < 0.) {
            return Err(AnimationError::Transform);
        }
        let joint_height = ground_height + sole_height.unwrap_or(0.);
        if !joint_height.is_finite() {
            return Err(AnimationError::Transform);
        }
        let displacement = surface_velocity * seconds;
        if !displacement.is_finite() {
            return Err(AnimationError::Transform);
        }
        let mut detector = self.detector.clone();
        let contact = detector.update(foot_world, joint_height, surface_velocity, seconds)?;
        let anchor =
            if sole_height.is_some() { Vec3::new(foot_world.x, joint_height, foot_world.z) } else { foot_world };
        let mut plant = self.plant.clone();
        let target = plant.update_on_surface(anchor, contact, seconds, displacement)?;
        self.detector = detector;
        self.plant = plant;
        Ok(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sole_height_projects_joint_anchor_and_validates_offset() {
        let settings = ContactSettings {
            enter_height: 0.1,
            exit_height: 0.2,
            enter_speed: 1.,
            exit_speed: 2.,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        let mut contact = FootContact::new(settings, 0., 0.).unwrap();
        assert!(contact.update_with_sole_height(Vec3::Y * 0.24, 0., Vec3::ZERO, 0.1, Some(0.2)).unwrap().is_none());
        let target = contact.update_with_sole_height(Vec3::Y * 0.24, 0., Vec3::ZERO, 0.1, Some(0.2)).unwrap().unwrap();
        assert_eq!(target.world_position.y, 0.2);
        assert!(contact.update_with_sole_height(Vec3::ZERO, 0., Vec3::ZERO, 0.1, Some(f32::NAN)).is_err());
    }

    #[test]
    fn combined_contact_tracks_moving_platform_and_resets() {
        let settings = ContactSettings {
            enter_height: 0.05,
            exit_height: 0.1,
            enter_speed: 0.2,
            exit_speed: 0.4,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        let mut contact = FootContact::new(settings, 0., 0.).unwrap();
        assert!(contact.update(Vec3::ZERO, 0., Vec3::X, 0.1).unwrap().is_none());
        let first = contact.update(Vec3::X * 0.1, 0., Vec3::X, 0.1).unwrap().unwrap();
        let next = contact.update(Vec3::X * 0.2, 0., Vec3::X, 0.1).unwrap().unwrap();
        assert!((next.world_position - first.world_position - Vec3::X * 0.1).length() < 1e-6);
        assert!(contact.update(Vec3::NAN, 0., Vec3::X, 0.1).is_err());
        contact.reset();
        assert!(contact.update(Vec3::ZERO, 0., Vec3::ZERO, 0.1).unwrap().is_none());
    }

    #[test]
    fn contact_detection_hysteresis_and_moving_surface() {
        let settings = ContactSettings {
            enter_height: 0.05,
            exit_height: 0.15,
            enter_speed: 0.2,
            exit_speed: 0.5,
            enter_seconds: 0.1,
            exit_seconds: 0.2,
        };
        let mut detector = ContactDetector::new(settings).unwrap();
        assert!(!detector.update(Vec3::ZERO, 0., Vec3::X, 0.1).unwrap());
        assert!(detector.update(Vec3::X * 0.1, 0., Vec3::X, 0.1).unwrap());
        assert!(detector.update(Vec3::new(0.2, 0.1, 0.), 0., Vec3::new(1., 1., 0.), 0.1).unwrap());
        assert!(detector.update(Vec3::new(0.3, 0.3, 0.), 0., Vec3::X, 0.1).unwrap());
        assert!(!detector.update(Vec3::new(0.4, 0.3, 0.), 0., Vec3::X, 0.1).unwrap());
        assert!(detector.update(Vec3::NAN, 0., Vec3::ZERO, 0.1).is_err());
        detector.reset();
        assert!(!detector.update(Vec3::ZERO, 0., Vec3::ZERO, 0.1).unwrap());
        assert!(ContactDetector::new(ContactSettings { exit_height: 0., ..settings }).is_err());
    }

    #[test]
    fn anchor_follows_support_during_contact_and_release() {
        let mut plant = FootPlant::new(0., 1.).unwrap();
        let first = plant.update_on_surface(Vec3::X, true, 0.1, Vec3::Y).unwrap().unwrap();
        assert_eq!(first.world_position, Vec3::X);
        let moved = plant.update_on_surface(Vec3::ZERO, true, 0.1, Vec3::Y).unwrap().unwrap();
        assert_eq!(moved.world_position, Vec3::X + Vec3::Y);
        assert!(plant.update_on_surface(Vec3::ZERO, false, 0.1, Vec3::NAN).is_err());
        let release = plant.update_on_surface(Vec3::ZERO, false, 0.5, Vec3::Y).unwrap().unwrap();
        assert_eq!(release.world_position, Vec3::X + Vec3::Y * 2.);
        assert_eq!(release.weight, 0.5);
    }

    #[test]
    fn anchor_stays_fixed_until_release_and_converts_to_model_space() {
        let mut plant = FootPlant::new(0.2, 0.4).unwrap();
        let target = plant.update(Vec3::X, true, 0.1).unwrap().unwrap();
        assert_eq!(target.weight, 0.5);
        let target = plant.update(Vec3::X * 4., true, 0.1).unwrap().unwrap();
        assert_eq!(target.world_position, Vec3::X);
        assert_eq!(target.weight, 1.);
        assert_eq!(target.model_position(Mat4::from_translation(Vec3::Y)).unwrap(), Vec3::X - Vec3::Y);
        assert!(target.model_position(Mat4::ZERO).is_err());
        assert_eq!(plant.update(Vec3::ZERO, false, 0.2).unwrap().unwrap().weight, 0.5);
        assert!(plant.update(Vec3::ZERO, false, 0.2).unwrap().is_none());
        assert_eq!(plant.update(Vec3::Z, true, 0.2).unwrap().unwrap().world_position, Vec3::Z);
        plant.reset();
        assert!(plant.update(Vec3::ZERO, false, 0.).unwrap().is_none());
    }

    #[test]
    fn foot_alignment_respects_world_rotation() {
        use crate::{Joint, Skeleton, Transform};
        let skeleton =
            Skeleton::new(vec![Joint { name: "foot".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let rotation = glam::Quat::from_rotation_z(0.5);
        let world = Mat4::from_rotation_translation(rotation, Vec3::X);
        let target = FootTarget { world_position: Vec3::X, weight: 1. };
        let normal = Vec3::new(0.3, 1., 0.).normalize();
        let constraint = target.surface_alignment(world, 0, Vec3::Y, normal).unwrap();
        let pose = crate::ik::apply_constraints(&skeleton, &skeleton.rest_pose(), &[constraint]).unwrap();
        let matrix = skeleton.model_matrices(&pose).unwrap()[0];
        let up = world.transform_vector3(matrix.transform_vector3(Vec3::Y)).normalize();
        assert!(up.distance(normal) < 1e-5);
        assert!(target.surface_alignment(world, 0, Vec3::Y, Vec3::ZERO).is_err());
    }

    #[test]
    fn planted_target_drives_model_space_leg_ik() {
        use crate::{Joint, Skeleton, Transform};
        let skeleton = Skeleton::new(vec![
            Joint { name: "hip".into(), parent: None, rest: Transform::IDENTITY },
            Joint {
                name: "knee".into(),
                parent: Some(0),
                rest: Transform { translation: Vec3::Y, ..Transform::IDENTITY },
            },
            Joint {
                name: "foot".into(),
                parent: Some(1),
                rest: Transform { translation: Vec3::Y, ..Transform::IDENTITY },
            },
        ])
        .unwrap();
        let world = Mat4::from_translation(Vec3::X * 10.);
        let mut plant = FootPlant::new(0., 0.).unwrap();
        let target = plant.update(Vec3::new(11., 1., 0.), true, 0.).unwrap().unwrap();
        let constraint = target.two_bone_constraint(world, [0, 1, 2], Vec3::Z).unwrap();
        let pose = crate::ik::apply_constraints(&skeleton, &skeleton.rest_pose(), &[constraint]).unwrap();
        let matrices = skeleton.model_matrices(&pose).unwrap();
        let foot = world.transform_point3(matrices[2].transform_point3(Vec3::ZERO));
        assert!(foot.abs_diff_eq(target.world_position, 1e-4));
        assert!(target.two_bone_constraint(world, [0, 1, 2], Vec3::NAN).is_err());
    }

    #[test]
    fn origin_shift_preserves_contact_and_velocity_history() {
        let settings = ContactSettings {
            enter_height: 0.1,
            exit_height: 0.2,
            enter_speed: 0.1,
            exit_speed: 0.2,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        let mut contact = FootContact::new(settings, 0., 0.).unwrap();
        let foot = Vec3::new(100., 3., 10.);
        contact.update(foot, 3., Vec3::ZERO, 0.1).unwrap();
        assert!(contact.update(foot, 3., Vec3::ZERO, 0.1).unwrap().is_some());
        let shift = Vec3::new(-100., -2., 0.);
        assert!(contact.shift_origin(Vec3::NAN).is_err());
        contact.shift_origin(shift).unwrap();
        let target = contact.update(foot + shift, 1., Vec3::ZERO, 0.1).unwrap().unwrap();
        assert_eq!(target.world_position, foot + shift);
    }

    #[test]
    fn invalid_updates_preserve_the_anchor() {
        let mut plant = FootPlant::new(0., 0.).unwrap();
        plant.update(Vec3::X, true, 0.).unwrap();
        assert!(plant.update(Vec3::NAN, false, 1.).is_err());
        assert!(plant.update(Vec3::ZERO, false, -1.).is_err());
        assert_eq!(plant.update(Vec3::Y, true, 0.).unwrap().unwrap().world_position, Vec3::X);
        assert!(plant.update(Vec3::ZERO, false, 0.).unwrap().is_none());
    }
}
