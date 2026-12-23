//! Optional grounded render poses for locomotion characters.
use crate::{
    locomotion::{CharacterLocomotion, CharacterLocomotionCheckpoint, LocomotionAssets},
    streamed_character::{
        solve_grounded_collision_into, solve_grounded_terrain_into, FootGroundProbe, GroundedTerrainFrame,
    },
    CharacterMotor,
};
use glam::{Mat4, Vec3};
use gv_animation::{
    grounded_ik::{GroundSample, GroundedCheckpoint, GroundedLegs, GroundedScratch},
    AnimationError, Transform,
};
use gv_physics::triangle_mesh::MeshQueryScratch;
use gv_world::{partition_collision::PartitionCollision, partition_terrain::PartitionTerrain};

/// Per-character grounding status for rendering and diagnostics.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum GroundingStatus {
    #[default]
    Uninitialized,
    Ready,
    MissingAsset,
    MissingMotor,
    MissingAnimation,
    MissingPose,
    Failed(String),
}

/// Render outputs remain separate from the authored locomotion pose.
pub struct CharacterGrounding {
    pub legs: GroundedLegs,
    pub probe: FootGroundProbe,
    /// Offset from the motor center to the animation model origin, in facing space.
    pub model_offset: Vec3,
    pub weight: f32,
    pub status: GroundingStatus,
    pub pose: Vec<Transform>,
    pub model_matrices: Vec<Mat4>,
    pub skin_palette: Vec<Mat4>,
    surfaces: Vec<Option<GroundSample>>,
    scratch: GroundedScratch,
    checkpoint: Option<GroundedCheckpoint>,
    observed_asset: Option<(u64, u64)>,
    budget: gv_animation::tick_budget::TickBudget,
}

/// In-memory snapshot of grounding state, including the held render pose.
#[derive(Clone)]
pub struct CharacterGroundingCheckpoint {
    legs: GroundedCheckpoint,
    budget: gv_animation::tick_budget::TickBudgetState,
    observed_asset: Option<(u64, u64)>,
    pose: Vec<Transform>,
    model_matrices: Vec<Mat4>,
    skin_palette: Vec<Mat4>,
    status: GroundingStatus,
    probe: FootGroundProbe,
    model_offset: Vec3,
    weight: f32,
}

impl CharacterGrounding {
    pub fn new(legs: GroundedLegs, probe: FootGroundProbe, model_offset: Vec3) -> Result<Self, AnimationError> {
        if !model_offset.is_finite() {
            return Err(AnimationError::Transform);
        }
        Ok(Self {
            legs,
            probe,
            model_offset,
            weight: 1.,
            status: GroundingStatus::Uninitialized,
            pose: Vec::new(),
            model_matrices: Vec::new(),
            skin_palette: Vec::new(),
            surfaces: Vec::new(),
            scratch: GroundedScratch::default(),
            checkpoint: None,
            observed_asset: None,
            budget: gv_animation::tick_budget::TickBudget::new(0.)?,
        })
    }

    /// Translate world-space contacts after a world-origin rebase.
    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        self.legs.shift_origin(shift)?;
        self.surfaces.clear();
        Ok(())
    }

    /// Set the grounding evaluation interval in seconds. Zero evaluates every frame.
    pub fn set_interval(&mut self, seconds: f64) -> Result<(), AnimationError> {
        self.budget.set_interval(seconds)
    }

    pub fn request_update(&mut self) {
        self.budget.request_update();
    }

    fn clear_outputs(&mut self) {
        self.pose.clear();
        self.model_matrices.clear();
        self.skin_palette.clear();
        self.surfaces.clear();
    }

    pub fn checkpoint(&self) -> CharacterGroundingCheckpoint {
        CharacterGroundingCheckpoint {
            legs: self.legs.checkpoint(),
            budget: self.budget.state(),
            observed_asset: self.observed_asset,
            pose: self.pose.clone(),
            model_matrices: self.model_matrices.clone(),
            skin_palette: self.skin_palette.clone(),
            status: self.status.clone(),
            probe: self.probe,
            model_offset: self.model_offset,
            weight: self.weight,
        }
    }

    /// Reuse snapshot storage for frequent rollback checkpoints.
    pub fn checkpoint_into(&self, snapshot: &mut CharacterGroundingCheckpoint) {
        self.legs.checkpoint_into(&mut snapshot.legs);
        snapshot.budget = self.budget.state();
        snapshot.observed_asset = self.observed_asset;
        snapshot.pose.clone_from(&self.pose);
        snapshot.model_matrices.clone_from(&self.model_matrices);
        snapshot.skin_palette.clone_from(&self.skin_palette);
        snapshot.status.clone_from(&self.status);
        snapshot.probe = self.probe;
        snapshot.model_offset = self.model_offset;
        snapshot.weight = self.weight;
    }

    pub(crate) fn validate_checkpoint(&self, snapshot: &CharacterGroundingCheckpoint) -> Result<(), AnimationError> {
        if !self.legs.accepts_checkpoint(&snapshot.legs) {
            return Err(AnimationError::Hierarchy);
        }
        gv_animation::tick_budget::TickBudget::from_state(snapshot.budget)?;
        Ok(())
    }

    /// Restore alongside the matching motor and locomotion state.
    pub fn restore(&mut self, snapshot: &CharacterGroundingCheckpoint) -> Result<(), AnimationError> {
        self.validate_checkpoint(snapshot)?;
        let budget = gv_animation::tick_budget::TickBudget::from_state(snapshot.budget)?;
        self.legs.restore(&snapshot.legs)?;
        self.budget = budget;
        self.observed_asset = snapshot.observed_asset;
        self.pose.clone_from(&snapshot.pose);
        self.model_matrices.clone_from(&snapshot.model_matrices);
        self.skin_palette.clone_from(&snapshot.skin_palette);
        self.status.clone_from(&snapshot.status);
        self.probe = snapshot.probe;
        self.model_offset = snapshot.model_offset;
        self.weight = snapshot.weight;
        self.surfaces.clear();
        Ok(())
    }

    /// Restore contact state alongside the character's locomotion checkpoint.
    pub fn restore_contacts(&mut self, checkpoint: &GroundedCheckpoint) -> Result<(), AnimationError> {
        self.legs.restore(checkpoint)?;
        self.clear_outputs();
        self.budget.reset();
        Ok(())
    }
}

/// A local rollback frame for a motor and its matching animation components.
/// Restore with the same asset revisions. Shift the snapshot if the origin changes.
#[derive(Clone)]
pub struct GroundedCharacterCheckpoint {
    motor: CharacterMotor,
    locomotion: CharacterLocomotionCheckpoint,
    grounding: CharacterGroundingCheckpoint,
}

impl GroundedCharacterCheckpoint {
    pub fn capture(motor: &CharacterMotor, locomotion: &CharacterLocomotion, grounding: &CharacterGrounding) -> Self {
        Self { motor: *motor, locomotion: locomotion.checkpoint(), grounding: grounding.checkpoint() }
    }

    pub fn capture_into(
        &mut self,
        motor: &CharacterMotor,
        locomotion: &CharacterLocomotion,
        grounding: &CharacterGrounding,
    ) {
        self.motor = *motor;
        locomotion.checkpoint_into(&mut self.locomotion);
        grounding.checkpoint_into(&mut self.grounding);
    }

    /// Move this saved frame into the new origin's local coordinate system.
    /// Model-space poses and palettes remain unchanged.
    pub fn shift_origin(&mut self, shift: Vec3) -> Result<(), AnimationError> {
        let position = self.motor.position + shift;
        if !shift.is_finite() || !position.is_finite() {
            return Err(AnimationError::Transform);
        }
        self.grounding.legs.shift_origin(shift)?;
        self.motor.position = position;
        Ok(())
    }

    /// Validate both animation components before changing any component.
    pub fn restore(
        &self,
        motor: &mut CharacterMotor,
        locomotion: &mut CharacterLocomotion,
        grounding: &mut CharacterGrounding,
    ) -> Result<(), AnimationError> {
        locomotion.validate_checkpoint(&self.locomotion)?;
        grounding.validate_checkpoint(&self.grounding)?;
        locomotion.restore(&self.locomotion)?;
        grounding.restore(&self.grounding)?;
        *motor = self.motor;
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct GroundingResults {
    pub evaluated: usize,
    pub skipped: usize,
    pub missing: usize,
    pub failed: usize,
}

/// Run after locomotion. A missing collision region releases its foot anchor.
/// The caller can render CharacterGrounding's palette when evaluation succeeds.
pub fn step_grounded_locomotion(
    world: &mut gv_ecs::World,
    assets: &LocomotionAssets,
    terrain: &PartitionTerrain,
    collision: Option<&PartitionCollision>,
    seconds: f32,
    query: &mut MeshQueryScratch,
) -> Result<GroundingResults, AnimationError> {
    if !seconds.is_finite() || seconds <= 0. {
        return Err(AnimationError::Clip);
    }
    let mut results = GroundingResults::default();
    // Only allocate for incomplete entities. The normal join uses component stores directly.
    let incomplete: Vec<_> = world
        .components::<CharacterGrounding>()
        .filter_map(|(entity, _)| {
            if world.get::<CharacterLocomotion>(entity).is_none() {
                Some((entity, GroundingStatus::MissingAnimation))
            } else if world.get::<CharacterMotor>(entity).is_none() {
                Some((entity, GroundingStatus::MissingMotor))
            } else {
                None
            }
        })
        .collect();
    for (entity, status) in incomplete {
        let grounding = world.get_mut::<CharacterGrounding>(entity).unwrap();
        grounding.clear_outputs();
        grounding.legs.reset();
        grounding.budget.reset();
        grounding.status = status;
        results.missing += 1;
    }
    world.for_each_read_read_write::<CharacterMotor, CharacterLocomotion, CharacterGrounding>(
        |_, motor, animation, grounding| {
            let revision = assets.revision(animation.asset).map(|revision| (animation.asset, revision));
            if grounding.observed_asset != revision {
                grounding.legs.reset();
                grounding.checkpoint = None;
                grounding.budget.reset();
                grounding.observed_asset = revision;
                grounding.clear_outputs();
            }
            let Some(asset) = assets.get(animation.asset) else {
                grounding.clear_outputs();
                grounding.legs.reset();
                grounding.budget.reset();
                grounding.status = GroundingStatus::MissingAsset;
                results.missing += 1;
                return;
            };
            let position = motor.position;
            if animation.pose.is_empty() {
                grounding.clear_outputs();
                grounding.legs.reset();
                grounding.budget.reset();
                grounding.status = GroundingStatus::MissingPose;
                results.missing += 1;
                return;
            }
            let mut next_budget = grounding.budget;
            let elapsed = match next_budget.advance(f64::from(seconds)) {
                Ok(Some(elapsed)) if elapsed <= f64::from(f32::MAX) => elapsed as f32,
                Ok(None) => {
                    grounding.budget = next_budget;
                    results.skipped += 1;
                    return;
                }
                _ => {
                    grounding.clear_outputs();
                    grounding.status = GroundingStatus::Failed("invalid grounding interval".into());
                    results.failed += 1;
                    return;
                }
            };
            if let Some(checkpoint) = &mut grounding.checkpoint {
                grounding.legs.checkpoint_into(checkpoint);
            } else {
                grounding.checkpoint = Some(grounding.legs.checkpoint());
            }
            if !position.is_finite()
                || !grounding.model_offset.is_finite()
                || !animation.facing.is_finite()
                || !animation.facing.is_normalized()
            {
                grounding.clear_outputs();
                grounding.budget.request_update();
                grounding.status = GroundingStatus::Failed("invalid motor or facing transform".into());
                results.failed += 1;
                return;
            }
            let origin = position + animation.facing * grounding.model_offset;
            let model_to_world = Mat4::from_rotation_translation(animation.facing, origin);
            let frame = GroundedTerrainFrame {
                terrain,
                skeleton: &asset.skeleton,
                pose: &animation.pose,
                model_to_world,
                seconds: elapsed,
                weight: grounding.weight,
                probe: grounding.probe,
            };
            let result = if let Some(collision) = collision {
                solve_grounded_collision_into(
                    &mut grounding.legs,
                    frame,
                    collision,
                    &mut grounding.surfaces,
                    &mut grounding.pose,
                    &mut grounding.scratch,
                    query,
                )
            } else {
                solve_grounded_terrain_into(
                    &mut grounding.legs,
                    frame,
                    &mut grounding.surfaces,
                    &mut grounding.pose,
                    &mut grounding.scratch,
                )
            };
            let result = result
                .and_then(|()| asset.skeleton.model_matrices_into(&grounding.pose, &mut grounding.model_matrices))
                .and_then(|()| {
                    if let Some(binding) = &asset.skin_binding {
                        binding.palette_from_models_into(
                            &asset.skeleton,
                            &grounding.model_matrices,
                            &mut grounding.skin_palette,
                        )
                    } else {
                        grounding.skin_palette.clear();
                        Ok(())
                    }
                });
            match result {
                Ok(()) => {
                    grounding.budget = next_budget;
                    grounding.status = GroundingStatus::Ready;
                    results.evaluated += 1;
                }
                Err(error) => {
                    let _ = grounding.legs.restore(grounding.checkpoint.as_ref().unwrap());
                    let _ = grounding.budget.defer(f64::from(seconds));
                    grounding.budget.request_update();
                    grounding.clear_outputs();
                    grounding.status = GroundingStatus::Failed(error.to_string());
                    results.failed += 1;
                }
            }
        },
    );
    Ok(results)
}

/// Register after the locomotion system and streamed world update.
#[cfg(feature = "async-streamed-collision")]
pub fn register_grounded_locomotion_system(schedule: &mut gv_ecs::schedule::Schedule) -> bool {
    use crate::streamed_character::StreamedWorldHandle;
    let mut query = MeshQueryScratch::default();
    schedule.add("grounded character locomotion", move |world, _| {
        let seconds = match (world.resource::<crate::CharacterFrame>(), world.resource::<crate::CharacterActions>()) {
            (Some(frame), None) => frame.dt,
            (None, Some(actions)) => actions.dt,
            (None, None) => return Err("missing character frame or actions".into()),
            (Some(_), Some(_)) => return Err("ambiguous character time step".into()),
        };
        let handle = world.resource::<StreamedWorldHandle>().ok_or("missing streamed world")?.clone();
        let streamed = handle.0.lock().map_err(|_| "streamed world lock poisoned")?;
        let assets = world.remove_resource::<LocomotionAssets>().ok_or("missing locomotion assets")?;
        let result = step_grounded_locomotion(
            world,
            &assets,
            streamed.terrain(),
            Some(streamed.collision()),
            seconds,
            &mut query,
        );
        world.insert_resource(assets);
        match result {
            Ok(results) => {
                world.insert_resource(results);
                Ok(())
            }
            Err(error) => Err(error.to_string()),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::locomotion::{LocomotionAsset, LocomotionPlayer};
    use gv_animation::{
        blend_space::{BlendSample2D, BlendSpace2D},
        foot_plant::ContactSettings,
        grounded_ik::Leg,
        AnimationClip, Joint, Skeleton,
    };

    #[test]
    fn ecs_grounding_preserves_base_pose_and_clears_missing_assets() {
        let skeleton = Skeleton::new(vec![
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
        .unwrap();
        let space = BlendSpace2D::new(
            [glam::Vec2::ZERO, glam::Vec2::X, glam::Vec2::Y]
                .map(|position| BlendSample2D {
                    position,
                    clip: AnimationClip::new(1., vec![vec![], vec![], vec![]]).unwrap(),
                })
                .into(),
            vec![[0, 1, 2]],
            &skeleton,
        )
        .unwrap();
        let settings = ContactSettings {
            enter_height: 0.1,
            exit_height: 0.2,
            enter_speed: 1.,
            exit_speed: 2.,
            enter_seconds: 0.,
            exit_seconds: 0.,
        };
        let legs = GroundedLegs::new(
            &skeleton,
            vec![Leg { chain: [0, 1, 2], pole_model: Vec3::Z, local_up: Vec3::Y }],
            settings,
            0.,
            0.,
        )
        .unwrap();
        let base = skeleton.rest_pose();
        let mut assets = LocomotionAssets::default();
        assets.insert(7, LocomotionAsset { skeleton, space, skin_binding: None });
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 1., jump_speed: 1., grounded: true },
        );
        let mut animation = CharacterLocomotion::new(7, LocomotionPlayer::new(1.).unwrap());
        animation.pose.clone_from(&base);
        world.insert(entity, animation);
        world.insert(
            entity,
            CharacterGrounding::new(
                legs,
                FootGroundProbe { max_drop: 0.5, max_rise: 0.2, min_normal_y: 0.7 },
                Vec3::ZERO,
            )
            .unwrap(),
        );
        let terrain = PartitionTerrain::new(5).unwrap();
        let mut query = MeshQueryScratch::default();
        let result = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(result.evaluated, 1);
        assert_eq!(world.get::<CharacterGrounding>(entity).unwrap().status, GroundingStatus::Ready);

        assert_eq!(world.get::<CharacterGrounding>(entity).unwrap().pose.len(), 3);
        assert_eq!(world.get::<CharacterLocomotion>(entity).unwrap().pose[2].translation, base[2].translation);
        world.get_mut::<CharacterGrounding>(entity).unwrap().weight = f32::NAN;
        let failed = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(failed.failed, 1);
        let grounding = world.get_mut::<CharacterGrounding>(entity).unwrap();
        assert!(matches!(grounding.status, GroundingStatus::Failed(_)));
        assert!(grounding.pose.is_empty() && grounding.skin_palette.is_empty());
        grounding.weight = 1.;
        let recovered = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(recovered.evaluated, 1);
        assert_eq!(world.get::<CharacterGrounding>(entity).unwrap().status, GroundingStatus::Ready);
        let revision = assets.revision(7).unwrap();
        let old = assets.remove(7).unwrap();
        assets.insert(7, old);
        assert_ne!(assets.revision(7), Some(revision));
        let result = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(result.evaluated, 1);
        assert_eq!(
            world.get::<CharacterGrounding>(entity).unwrap().observed_asset,
            Some((7, assets.revision(7).unwrap()))
        );
        world.get_mut::<CharacterGrounding>(entity).unwrap().set_interval(0.5).unwrap();
        let skipped = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(skipped.skipped, 1);
        assert_eq!(world.get::<CharacterGrounding>(entity).unwrap().pose.len(), 3);
        world.get_mut::<CharacterGrounding>(entity).unwrap().request_update();
        let requested = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(requested.evaluated, 1);
        let grounding = world.get_mut::<CharacterGrounding>(entity).unwrap();
        let mut snapshot = grounding.checkpoint();
        grounding.weight = 0.25;
        grounding.request_update();
        grounding.checkpoint_into(&mut snapshot);
        grounding.weight = 0.;
        grounding.pose.clear();
        grounding.restore(&snapshot).unwrap();
        assert_eq!(grounding.weight, 0.25);
        assert_eq!(grounding.pose.len(), 3);
        assert_eq!(
            step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap().evaluated,
            1
        );
        let mut motor_copy = *world.get::<CharacterMotor>(entity).unwrap();
        let mut snapshot = GroundedCharacterCheckpoint::capture(
            &motor_copy,
            world.get::<CharacterLocomotion>(entity).unwrap(),
            world.get::<CharacterGrounding>(entity).unwrap(),
        );
        snapshot.capture_into(
            &motor_copy,
            world.get::<CharacterLocomotion>(entity).unwrap(),
            world.get::<CharacterGrounding>(entity).unwrap(),
        );
        assert!(snapshot.shift_origin(Vec3::NAN).is_err());
        snapshot.shift_origin(Vec3::new(-10., 2., 0.)).unwrap();
        motor_copy.position = Vec3::X;
        let mut wrong_animation = CharacterLocomotion::new(99, LocomotionPlayer::new(1.).unwrap());
        let grounding = world.get_mut::<CharacterGrounding>(entity).unwrap();
        assert!(snapshot.restore(&mut motor_copy, &mut wrong_animation, grounding).is_err());
        assert_eq!(motor_copy.position, Vec3::X);
        snapshot.restore(&mut motor_copy, &mut wrong_animation, grounding).unwrap_err();
        let mut animation_copy = CharacterLocomotion::new(7, LocomotionPlayer::new(1.).unwrap());
        snapshot.restore(&mut motor_copy, &mut animation_copy, grounding).unwrap();
        assert_eq!(motor_copy.position, Vec3::new(-10., 2., 0.));
        assert_eq!(animation_copy.pose.len(), 3);
        let motor = world.remove::<CharacterMotor>(entity).unwrap();
        let missing_motor = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(missing_motor.missing, 1);
        assert_eq!(world.get::<CharacterGrounding>(entity).unwrap().status, GroundingStatus::MissingMotor);
        world.insert(entity, motor);
        assets.remove(7);
        let result = step_grounded_locomotion(&mut world, &assets, &terrain, None, 0.1, &mut query).unwrap();
        assert_eq!(result.missing, 1);
        assert_eq!(world.get::<CharacterGrounding>(entity).unwrap().status, GroundingStatus::MissingAsset);

        assert!(world.get::<CharacterGrounding>(entity).unwrap().pose.is_empty());
    }
}
