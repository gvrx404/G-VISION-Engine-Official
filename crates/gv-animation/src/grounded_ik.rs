//! Ground contact detection and ordered leg IK for a character.
use crate::{
    foot_plant::{ContactSettings, FootContact},
    ik::{self, Constraint, ConstraintScratch},
    AnimationError, Skeleton, Transform,
};
use glam::{Mat4, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct Leg {
    pub chain: [usize; 3],
    pub pole_model: Vec3,
    pub local_up: Vec3,
}

impl Leg {
    fn validate(self, skeleton: &Skeleton) -> Result<(), AnimationError> {
        let [root, middle, tip] = self.chain;
        let joints = skeleton.joints();
        if root >= joints.len()
            || joints.get(middle).and_then(|j| j.parent) != Some(root)
            || joints.get(tip).and_then(|j| j.parent) != Some(middle)
        {
            return Err(AnimationError::Hierarchy);
        }
        if !self.pole_model.is_finite() || self.local_up.try_normalize().is_none() {
            return Err(AnimationError::Transform);
        }
        Ok(())
    }
}

/// Surface sample under one animated foot, in world coordinates.
#[derive(Debug, Clone, Copy)]
pub struct GroundSample {
    pub height: f32,
    pub normal: Vec3,
    pub velocity: Vec3,
}

#[derive(Default)]
pub struct GroundedScratch {
    matrices: Vec<Mat4>,
    constraints: Vec<Constraint>,
    ik: ConstraintScratch,
    contacts: Vec<FootContact>,
    targets: Vec<(usize, Vec3)>,
}

impl GroundedScratch {
    /// Measure world-space distance from the last solved foot positions to
    /// their contact anchors. Call with the output of the last successful solve.
    pub fn foot_errors_into(
        &mut self,
        skeleton: &Skeleton,
        pose: &[Transform],
        model_to_world: Mat4,
        output: &mut Vec<(usize, f32)>,
    ) -> Result<(), AnimationError> {
        output.clear();
        let result = (|| {
            if !model_to_world.is_finite() {
                return Err(AnimationError::Transform);
            }
            skeleton.model_matrices_into(pose, &mut self.matrices)?;
            for &(tip, target) in &self.targets {
                let matrix = self.matrices.get(tip).ok_or(AnimationError::Hierarchy)?;
                let foot = model_to_world.transform_point3(matrix.transform_point3(Vec3::ZERO));
                let error = foot.distance(target);
                if !error.is_finite() {
                    return Err(AnimationError::Transform);
                }
                output.push((tip, error));
            }
            Ok(())
        })();
        if result.is_err() {
            output.clear();
        }
        result
    }
}

/// Inputs for one grounded animation evaluation.
pub struct GroundedFrame<'a> {
    pub skeleton: &'a Skeleton,
    pub pose: &'a [Transform],
    pub model_to_world: Mat4,
    pub surfaces: &'a [Option<GroundSample>],
    pub seconds: f32,
    /// Global procedural IK blend, from zero to one.
    pub weight: f32,
}

/// In-memory contact state for replay or rollback of one grounded solver.
#[derive(Clone)]
pub struct GroundedCheckpoint {
    owner: std::sync::Arc<()>,
    contacts: Vec<FootContact>,
    sole_heights: Vec<Option<f32>>,
}

impl GroundedCheckpoint {
    /// Translate saved world-space contact history to a new local origin.
    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        if !shift.is_finite() || !self.contacts.iter().all(|contact| contact.can_shift_origin(shift)) {
            return Err(AnimationError::Transform);
        }
        for contact in &mut self.contacts {
            contact.shift_origin(shift)?;
        }
        Ok(())
    }
}

pub struct GroundedLegs {
    owner: std::sync::Arc<()>,
    legs: Vec<Leg>,
    joint_names: Vec<[String; 3]>,
    contacts: Vec<FootContact>,
    sole_heights: Vec<Option<f32>>,
}

impl GroundedLegs {
    pub fn new(
        skeleton: &Skeleton,
        legs: Vec<Leg>,
        settings: ContactSettings,
        enter_seconds: f32,
        exit_seconds: f32,
    ) -> Result<Self, AnimationError> {
        let mut contacts = Vec::with_capacity(legs.len());
        let mut occupied = std::collections::HashSet::new();
        for leg in &legs {
            leg.validate(skeleton)?;
            if leg.chain.iter().any(|joint| !occupied.insert(*joint)) {
                return Err(AnimationError::Hierarchy);
            }
            contacts.push(FootContact::new(settings, enter_seconds, exit_seconds)?);
        }
        let sole_heights = vec![None; legs.len()];
        let joint_names = legs.iter().map(|leg| leg.chain.map(|index| skeleton.joints()[index].name.clone())).collect();
        Ok(Self { owner: std::sync::Arc::new(()), legs, joint_names, contacts, sole_heights })
    }

    fn validate_skeleton(&self, skeleton: &Skeleton) -> Result<(), AnimationError> {
        for (leg, names) in self.legs.iter().zip(&self.joint_names) {
            leg.validate(skeleton)?;
            if leg.chain.iter().zip(names).any(|(&index, name)| skeleton.joints()[index].name != *name) {
                return Err(AnimationError::Hierarchy);
            }
        }
        Ok(())
    }

    pub fn checkpoint(&self) -> GroundedCheckpoint {
        GroundedCheckpoint {
            owner: self.owner.clone(),
            contacts: self.contacts.clone(),
            sole_heights: self.sole_heights.clone(),
        }
    }

    /// Reuse checkpoint storage across frames.
    pub fn checkpoint_into(&self, checkpoint: &mut GroundedCheckpoint) {
        checkpoint.owner.clone_from(&self.owner);
        checkpoint.contacts.clone_from(&self.contacts);
        checkpoint.sole_heights.clone_from(&self.sole_heights);
    }

    /// Whether this solver created the checkpoint.
    pub fn accepts_checkpoint(&self, checkpoint: &GroundedCheckpoint) -> bool {
        std::sync::Arc::ptr_eq(&self.owner, &checkpoint.owner)
    }

    /// Restore only into the solver that created the checkpoint.
    pub fn restore(&mut self, checkpoint: &GroundedCheckpoint) -> Result<(), AnimationError> {
        if !self.accepts_checkpoint(checkpoint) {
            return Err(AnimationError::Hierarchy);
        }
        self.contacts.clone_from(&checkpoint.contacts);
        self.sole_heights.clone_from(&checkpoint.sole_heights);
        Ok(())
    }

    /// Set the vertical distance from a foot joint to its sole. None keeps
    /// the animated joint height. Changing the offset resets that contact.
    pub fn set_sole_height(&mut self, tip: usize, height: Option<f32>) -> Result<(), AnimationError> {
        if height.is_some_and(|h| !h.is_finite() || h < 0.) {
            return Err(AnimationError::Transform);
        }
        let index = self.legs.iter().position(|leg| leg.chain[2] == tip).ok_or(AnimationError::Hierarchy)?;
        if self.sole_heights[index] != height {
            self.sole_heights[index] = height;
            self.contacts[index].reset();
        }
        Ok(())
    }

    pub fn can_shift_origin(&self, shift: Vec3) -> bool {
        shift.is_finite() && self.contacts.iter().all(|contact| contact.can_shift_origin(shift))
    }

    /// Shift contact history and anchors at a world-origin rebase boundary.
    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        if !self.can_shift_origin(shift) {
            return Err(AnimationError::Transform);
        }
        for contact in &mut self.contacts {
            contact.shift_origin(shift)?;
        }
        Ok(())
    }

    /// Release every anchor after a teleport or support change.
    pub fn reset(&mut self) {
        for contact in &mut self.contacts {
            contact.reset();
        }
    }

    /// Sample the ground under each animated foot in leg order. The callback
    /// receives the tip joint index and its world position for a terrain query.
    pub fn sample_surfaces_into(
        &self,
        skeleton: &Skeleton,
        pose: &[Transform],
        model_to_world: Mat4,
        output: &mut Vec<Option<GroundSample>>,
        scratch: &mut GroundedScratch,
        mut sample: impl FnMut(usize, Vec3) -> Option<GroundSample>,
    ) -> Result<(), AnimationError> {
        output.clear();
        let result = (|| {
            if !model_to_world.is_finite() {
                return Err(AnimationError::Transform);
            }
            self.validate_skeleton(skeleton)?;
            skeleton.model_matrices_into(pose, &mut scratch.matrices)?;
            for leg in &self.legs {
                let tip = leg.chain[2];
                let position = model_to_world.transform_point3(scratch.matrices[tip].transform_point3(Vec3::ZERO));
                if !position.is_finite() {
                    return Err(AnimationError::Transform);
                }
                output.push(sample(tip, position));
            }
            Ok(())
        })();
        if result.is_err() {
            output.clear();
        }
        result
    }

    /// Solve using one surface sample per leg. A missing sample releases that
    /// leg immediately. Failed frames leave contacts unchanged and clear output.
    pub fn solve_into(
        &mut self,
        frame: GroundedFrame<'_>,
        output: &mut Vec<Transform>,
        scratch: &mut GroundedScratch,
    ) -> Result<(), AnimationError> {
        let GroundedFrame { skeleton, pose, model_to_world, surfaces, seconds, weight } = frame;
        output.clear();
        let result = (|| {
            let determinant = model_to_world.determinant();
            if surfaces.len() != self.legs.len()
                || !weight.is_finite()
                || !(0. ..=1.).contains(&weight)
                || !seconds.is_finite()
                || seconds <= 0.
                || !model_to_world.is_finite()
                || !determinant.is_finite()
                || determinant.abs() < 1e-8
            {
                return Err(AnimationError::Transform);
            }
            self.validate_skeleton(skeleton)?;
            skeleton.model_matrices_into(pose, &mut scratch.matrices)?;
            scratch.constraints.clear();
            scratch.targets.clear();
            scratch.contacts.clone_from(&self.contacts);
            for (index, ((leg, contact), surface)) in
                self.legs.iter().zip(&mut scratch.contacts).zip(surfaces).enumerate()
            {
                let Some(surface) = surface else {
                    contact.reset();
                    continue;
                };
                let tip = *leg.chain.get(2).ok_or(AnimationError::Hierarchy)?;
                let matrix = scratch.matrices.get(tip).ok_or(AnimationError::Hierarchy)?;
                let foot = model_to_world.transform_point3(matrix.transform_point3(Vec3::ZERO));
                if let Some(mut target) = contact.update_with_sole_height(
                    foot,
                    surface.height,
                    surface.velocity,
                    seconds,
                    self.sole_heights[index],
                )? {
                    target.weight *= weight;
                    if target.weight == 0. {
                        if !surface.normal.is_finite() || surface.normal.try_normalize().is_none() {
                            return Err(AnimationError::Transform);
                        }
                        continue;
                    }
                    scratch.targets.push((tip, target.world_position));
                    scratch.constraints.push(target.two_bone_constraint(model_to_world, leg.chain, leg.pole_model)?);
                    scratch.constraints.push(target.surface_alignment(
                        model_to_world,
                        tip,
                        leg.local_up,
                        surface.normal,
                    )?);
                } else if !surface.normal.is_finite() || surface.normal.try_normalize().is_none() {
                    return Err(AnimationError::Transform);
                }
            }
            ik::apply_constraints_into(skeleton, pose, &scratch.constraints, output, &mut scratch.ik)?;
            std::mem::swap(&mut self.contacts, &mut scratch.contacts);
            Ok(())
        })();
        if result.is_err() {
            output.clear();
            scratch.targets.clear();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Joint;

    fn skeleton() -> Skeleton {
        Skeleton::new(vec![
            Joint { name: "hip".into(), parent: None, rest: Transform::IDENTITY },
            Joint {
                name: "knee".into(),
                parent: Some(0),
                rest: Transform { translation: -Vec3::Y, ..Transform::IDENTITY },
            },
            Joint {
                name: "foot".into(),
                parent: Some(1),
                rest: Transform { translation: -Vec3::Y, ..Transform::IDENTITY },
            },
        ])
        .unwrap()
    }

    #[test]
    fn checkpoint_restores_contact_anchors_and_sole_offsets() {
        let skeleton = skeleton();
        let leg = Leg { chain: [0, 1, 2], pole_model: Vec3::Z, local_up: Vec3::Y };
        let settings = ContactSettings {
            enter_height: 0.1,
            exit_height: 0.2,
            enter_speed: 1.,
            exit_speed: 2.,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        let mut legs = GroundedLegs::new(&skeleton, vec![leg], settings, 0., 0.).unwrap();
        let other = GroundedLegs::new(&skeleton, vec![leg], settings, 0., 0.).unwrap();
        legs.set_sole_height(2, Some(0.1)).unwrap();
        let pose = skeleton.rest_pose();
        let ground = [Some(GroundSample { height: 0., normal: Vec3::Y, velocity: Vec3::ZERO })];
        let world = Mat4::from_translation(Vec3::Y * 2.1);
        let mut output = Vec::new();
        let mut scratch = GroundedScratch::default();
        let frame = || GroundedFrame {
            skeleton: &skeleton,
            pose: &pose,
            model_to_world: world,
            surfaces: &ground,
            seconds: 0.1,
            weight: 1.,
        };
        legs.solve_into(frame(), &mut output, &mut scratch).unwrap();
        legs.solve_into(frame(), &mut output, &mut scratch).unwrap();
        let checkpoint = legs.checkpoint();
        let mut expected = Vec::new();
        scratch.foot_errors_into(&skeleton, &output, world, &mut expected).unwrap();
        legs.set_sole_height(2, Some(0.2)).unwrap();
        assert!(legs.restore(&other.checkpoint()).is_err());
        legs.restore(&checkpoint).unwrap();
        legs.solve_into(frame(), &mut output, &mut scratch).unwrap();
        let mut actual = Vec::new();
        scratch.foot_errors_into(&skeleton, &output, world, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(legs.sole_heights[0], Some(0.1));
    }

    #[test]
    fn samples_animated_feet_in_world_space_and_leg_order() {
        let joint = |name: &str, parent, translation| Joint {
            name: name.into(),
            parent,
            rest: Transform { translation, ..Transform::IDENTITY },
        };
        let skeleton = Skeleton::new(vec![
            joint("pelvis", None, Vec3::ZERO),
            joint("left hip", Some(0), -Vec3::X),
            joint("left knee", Some(1), -Vec3::Y),
            joint("left foot", Some(2), -Vec3::Y),
            joint("right hip", Some(0), Vec3::X),
            joint("right knee", Some(4), -Vec3::Y),
            joint("right foot", Some(5), -Vec3::Y),
        ])
        .unwrap();
        let leg = |chain| Leg { chain, pole_model: Vec3::Z, local_up: Vec3::Y };
        let settings = ContactSettings {
            enter_height: 0.1,
            exit_height: 0.2,
            enter_speed: 1.,
            exit_speed: 2.,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        let legs = GroundedLegs::new(&skeleton, vec![leg([1, 2, 3]), leg([4, 5, 6])], settings, 0., 0.).unwrap();
        let mut surfaces = Vec::new();
        let mut scratch = GroundedScratch::default();
        let mut positions = Vec::new();
        legs.sample_surfaces_into(
            &skeleton,
            &skeleton.rest_pose(),
            Mat4::from_translation(Vec3::Y * 2.),
            &mut surfaces,
            &mut scratch,
            |tip, position| {
                positions.push((tip, position));
                (tip == 3).then_some(GroundSample { height: 0., normal: Vec3::Y, velocity: Vec3::ZERO })
            },
        )
        .unwrap();
        assert_eq!(positions, [(3, -Vec3::X), (6, Vec3::X)]);
        assert!(surfaces[0].is_some() && surfaces[1].is_none());
        assert!(legs
            .sample_surfaces_into(&skeleton, &skeleton.rest_pose(), Mat4::NAN, &mut surfaces, &mut scratch, |_, _| None)
            .is_err());
        assert!(surfaces.is_empty());
    }

    #[test]
    fn overlapping_chains_and_changed_hierarchy_are_rejected() {
        let mut joints = skeleton().joints().to_vec();
        joints.push(Joint { name: "other foot".into(), parent: Some(1), rest: Transform::IDENTITY });
        let skeleton = Skeleton::new(joints).unwrap();
        let leg = Leg { chain: [0, 1, 2], pole_model: Vec3::Z, local_up: Vec3::Y };
        let other = Leg { chain: [0, 1, 3], ..leg };
        let settings = ContactSettings {
            enter_height: 0.1,
            exit_height: 0.2,
            enter_speed: 1.,
            exit_speed: 2.,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        assert!(GroundedLegs::new(&skeleton, vec![leg, other], settings, 0., 0.).is_err());
        let mut legs = GroundedLegs::new(&skeleton, vec![other], settings, 0., 0.).unwrap();
        let changed = self::skeleton();
        let mut output = Vec::new();
        let mut scratch = GroundedScratch::default();
        let frame = GroundedFrame {
            skeleton: &changed,
            pose: &changed.rest_pose(),
            model_to_world: Mat4::IDENTITY,
            surfaces: &[None],
            seconds: 0.1,
            weight: 1.,
        };
        assert!(legs.solve_into(frame, &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
        let mut renamed = changed.joints().to_vec();
        renamed[2].name = "different foot".into();
        let renamed = Skeleton::new(renamed).unwrap();
        let mut bound = GroundedLegs::new(&changed, vec![leg], settings, 0., 0.).unwrap();
        let frame = GroundedFrame {
            skeleton: &renamed,
            pose: &renamed.rest_pose(),
            model_to_world: Mat4::IDENTITY,
            surfaces: &[None],
            seconds: 0.1,
            weight: 1.,
        };
        assert!(bound.solve_into(frame, &mut output, &mut scratch).is_err());
    }

    #[test]
    fn grounded_frames_validate_and_reuse_contacts() {
        let skeleton = skeleton();
        let leg = Leg { chain: [0, 1, 2], pole_model: Vec3::Z, local_up: Vec3::Y };
        let settings = ContactSettings {
            enter_height: 0.05,
            exit_height: 0.1,
            enter_speed: 0.2,
            exit_speed: 0.4,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        assert!(GroundedLegs::new(&skeleton, vec![leg, leg], settings, 0., 0.).is_err());
        let mut legs = GroundedLegs::new(&skeleton, vec![leg], settings, 0., 0.).unwrap();
        assert!(legs.set_sole_height(99, Some(0.1)).is_err());
        assert!(legs.set_sole_height(2, Some(-1.)).is_err());
        legs.set_sole_height(2, Some(0.1)).unwrap();
        legs.set_sole_height(2, None).unwrap();
        let pose = skeleton.rest_pose();
        let world = Mat4::from_translation(Vec3::Y * 2.);
        let ground = GroundSample { height: 0., normal: Vec3::Y, velocity: Vec3::ZERO };
        let mut output = Vec::new();
        let mut scratch = GroundedScratch::default();
        let valid = [Some(ground)];
        let invalid = [Some(GroundSample { normal: Vec3::NAN, ..ground })];
        let missing = [None];
        let frame = |surface| GroundedFrame {
            skeleton: &skeleton,
            pose: &pose,
            model_to_world: world,
            surfaces: surface,
            seconds: 0.1,
            weight: 1.,
        };
        legs.solve_into(frame(&valid), &mut output, &mut scratch).unwrap();
        legs.solve_into(frame(&valid), &mut output, &mut scratch).unwrap();
        assert_eq!(scratch.constraints.len(), 2);
        let mut errors = Vec::new();
        scratch.foot_errors_into(&skeleton, &output, world, &mut errors).unwrap();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].0, 2);
        assert!(errors[0].1 < 1e-4);
        let mut disabled = frame(&valid);
        disabled.weight = 0.;
        legs.solve_into(disabled, &mut output, &mut scratch).unwrap();
        assert!(scratch.constraints.is_empty());
        let mut invalid_weight = frame(&valid);
        invalid_weight.weight = f32::NAN;
        assert!(legs.solve_into(invalid_weight, &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
        assert!(legs.solve_into(frame(&invalid), &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
        scratch.foot_errors_into(&skeleton, &pose, world, &mut errors).unwrap();
        assert!(errors.is_empty());
        legs.solve_into(frame(&valid), &mut output, &mut scratch).unwrap();
        assert_eq!(scratch.constraints.len(), 2);
        legs.solve_into(frame(&missing), &mut output, &mut scratch).unwrap();
        assert!(scratch.constraints.is_empty());
    }
}
