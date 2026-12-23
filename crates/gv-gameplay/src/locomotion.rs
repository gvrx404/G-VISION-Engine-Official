//! Convert character movement into animation blend parameters.
use crate::CharacterMotor;
use glam::{Mat4, Quat, Vec2};
use gv_animation::{
    blend_space::{BlendSpace2D, BlendSpaceScratch},
    AnimationError, Playback, Skeleton, SkinBinding, Transform,
};

/// Runtime state for rollback or synchronized character playback.
/// Restore using the same locomotion configuration and blend space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocomotionState {
    pub phase: f32,
    pub direction: Option<Vec2>,
}

impl LocomotionState {
    fn valid(self) -> bool {
        self.phase.is_finite()
            && (0. ..1.).contains(&self.phase)
            && self.direction.is_none_or(|direction| direction.is_finite())
    }

    /// Encode a versioned little-endian checkpoint.
    pub fn to_bytes(self) -> Result<[u8; 17], AnimationError> {
        if !self.valid() {
            return Err(AnimationError::Clip);
        }
        let mut bytes = [0; 17];
        bytes[..4].copy_from_slice(b"GVL1");
        bytes[4..8].copy_from_slice(&self.phase.to_le_bytes());
        if let Some(direction) = self.direction {
            bytes[8] = 1;
            bytes[9..13].copy_from_slice(&direction.x.to_le_bytes());
            bytes[13..17].copy_from_slice(&direction.y.to_le_bytes());
        }
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        if bytes.len() != 17 || &bytes[..4] != b"GVL1" || bytes[8] > 1 {
            return Err(AnimationError::Clip);
        }
        let number = |start| -> Result<f32, AnimationError> {
            Ok(f32::from_le_bytes(bytes[start..start + 4].try_into().map_err(|_| AnimationError::Clip)?))
        };
        let direction = Vec2::new(number(9)?, number(13)?);
        if bytes[8] == 0 && direction != Vec2::ZERO {
            return Err(AnimationError::Clip);
        }
        let state = Self { phase: number(4)?, direction: (bytes[8] == 1).then_some(direction) };
        if !state.valid() {
            return Err(AnimationError::Clip);
        }
        Ok(state)
    }
}

pub struct LocomotionPlayer {
    phase: f32,
    cycles_per_second: f32,
    reference_speed: Option<f32>,
    smoothing_seconds: f32,
    direction: Option<Vec2>,
}

impl LocomotionPlayer {
    pub fn new(cycles_per_second: f32) -> Result<Self, AnimationError> {
        if !cycles_per_second.is_finite() || cycles_per_second <= 0. {
            return Err(AnimationError::Clip);
        }
        Ok(Self { phase: 0., cycles_per_second, reference_speed: None, smoothing_seconds: 0., direction: None })
    }

    pub fn state(&self) -> LocomotionState {
        LocomotionState { phase: self.phase, direction: self.direction }
    }

    /// Restore a captured state. Invalid input leaves playback unchanged.
    pub fn restore(&mut self, state: LocomotionState) -> Result<(), AnimationError> {
        if !state.valid() {
            return Err(AnimationError::Clip);
        }
        self.phase = state.phase;
        self.direction = state.direction;
        Ok(())
    }

    /// Set the exponential response time for directional blending. Zero disables smoothing.
    pub fn with_direction_smoothing(mut self, seconds: f32) -> Result<Self, AnimationError> {
        if !seconds.is_finite() || seconds < 0. {
            return Err(AnimationError::Clip);
        }
        self.smoothing_seconds = seconds;
        Ok(self)
    }

    /// Match cadence to horizontal speed at the authored reference speed.
    pub fn with_reference_speed(mut self, speed: f32) -> Result<Self, AnimationError> {
        if !speed.is_finite() || speed <= 0. {
            return Err(AnimationError::Clip);
        }
        self.reference_speed = Some(speed);
        Ok(self)
    }

    /// Sample local X/Z velocity relative to facing. Phase advances while moving.
    pub fn step(
        &mut self,
        motor: &CharacterMotor,
        facing: Quat,
        dt: f32,
        space: &BlendSpace2D,
        skeleton: &Skeleton,
    ) -> Result<Vec<Transform>, AnimationError> {
        let mut pose = Vec::new();
        self.step_into(motor, facing, dt, space, skeleton, &mut pose, &mut BlendSpaceScratch::default())?;
        Ok(pose)
    }

    /// Evaluate with reusable buffers. Errors clear the pose and preserve phase and direction.
    #[allow(clippy::too_many_arguments)]
    pub fn step_into(
        &mut self,
        motor: &CharacterMotor,
        facing: Quat,
        dt: f32,
        space: &BlendSpace2D,
        skeleton: &Skeleton,
        pose: &mut Vec<Transform>,
        scratch: &mut BlendSpaceScratch,
    ) -> Result<(), AnimationError> {
        pose.clear();
        if !dt.is_finite() || dt < 0. || !facing.is_normalized() || !motor.velocity.is_finite() {
            return Err(AnimationError::Clip);
        }
        let local = facing.inverse() * motor.velocity;
        let target = Vec2::new(local.x, local.z);
        let direction = match self.direction {
            Some(previous) if self.smoothing_seconds > 0. => {
                let alpha = 1. - (-dt / self.smoothing_seconds).exp();
                previous.lerp(target, alpha)
            }
            _ => target,
        };
        let cadence = self.reference_speed.map_or(1., |speed| (direction.length() / speed).clamp(0., 4.));
        let phase = if direction.length_squared() > 0.0001 {
            (f64::from(self.phase) + f64::from(dt) * f64::from(self.cycles_per_second) * f64::from(cadence))
                .rem_euclid(1.) as f32
        } else {
            self.phase
        };
        // Casting a value just below one to f32 can round up to one.
        let phase = if phase >= 1. { 0. } else { phase };
        space.sample_into(skeleton, direction, phase, Playback::Loop, pose, scratch)?;
        self.phase = phase;
        self.direction = Some(direction);
        Ok(())
    }
}

/// Shared authored data for characters using the same blend space.
pub struct LocomotionAsset {
    pub skeleton: Skeleton,
    pub space: BlendSpace2D,
    pub skin_binding: Option<SkinBinding>,
}

#[derive(Default)]
pub struct LocomotionAssets {
    entries: std::collections::HashMap<u64, (u64, LocomotionAsset)>,
    revision: u64,
}

impl LocomotionAssets {
    /// Publish a new revision, including when replacing an existing ID.
    pub fn insert(&mut self, id: u64, asset: LocomotionAsset) -> Option<LocomotionAsset> {
        self.revision = self.revision.checked_add(1).expect("locomotion revision exhausted");
        self.entries.insert(id, (self.revision, asset)).map(|(_, old)| old)
    }

    pub fn remove(&mut self, id: u64) -> Option<LocomotionAsset> {
        self.entries.remove(&id).map(|(_, asset)| asset)
    }

    /// Return the current revision for invalidating derived character state.
    pub fn revision(&self, id: u64) -> Option<u64> {
        self.entries.get(&id).map(|(revision, _)| *revision)
    }

    pub fn get(&self, id: u64) -> Option<&LocomotionAsset> {
        self.entries.get(&id).map(|(_, asset)| asset)
    }
}

/// Per-entity playback state and reusable evaluation storage.
pub struct CharacterLocomotion {
    pub asset: u64,
    pub facing: Quat,
    pub player: LocomotionPlayer,
    pub pose: Vec<Transform>,
    pub model_matrices: Vec<Mat4>,
    pub skin_palette: Vec<Mat4>,
    scratch: BlendSpaceScratch,
    budget: gv_animation::tick_budget::TickBudget,
    evaluated_asset: Option<(u64, u64)>,
    observed_asset: Option<(u64, u64)>,
}

/// In-memory rollback checkpoint, including the held pose and evaluation cadence.
/// Restore with the same player configuration and asset revisions.
#[derive(Clone)]
pub struct CharacterLocomotionCheckpoint {
    asset: u64,
    facing: Quat,
    player: LocomotionState,
    budget: gv_animation::tick_budget::TickBudgetState,
    pose: Vec<Transform>,
    model_matrices: Vec<Mat4>,
    skin_palette: Vec<Mat4>,
    evaluated_asset: Option<(u64, u64)>,
    observed_asset: Option<(u64, u64)>,
}

impl CharacterLocomotion {
    pub fn checkpoint(&self) -> CharacterLocomotionCheckpoint {
        CharacterLocomotionCheckpoint {
            asset: self.asset,
            facing: self.facing,
            player: self.player.state(),
            budget: self.budget.state(),
            pose: self.pose.clone(),
            model_matrices: self.model_matrices.clone(),
            skin_palette: self.skin_palette.clone(),
            evaluated_asset: self.evaluated_asset,
            observed_asset: self.observed_asset,
        }
    }

    /// Reuse snapshot storage for repeated rollback captures.
    pub fn checkpoint_into(&self, snapshot: &mut CharacterLocomotionCheckpoint) {
        snapshot.asset = self.asset;
        snapshot.facing = self.facing;
        snapshot.player = self.player.state();
        snapshot.budget = self.budget.state();
        snapshot.pose.clone_from(&self.pose);
        snapshot.model_matrices.clone_from(&self.model_matrices);
        snapshot.skin_palette.clone_from(&self.skin_palette);
        snapshot.evaluated_asset = self.evaluated_asset;
        snapshot.observed_asset = self.observed_asset;
    }

    pub(crate) fn validate_checkpoint(&self, checkpoint: &CharacterLocomotionCheckpoint) -> Result<(), AnimationError> {
        if checkpoint.asset != self.asset
            || !checkpoint.facing.is_finite()
            || !checkpoint.facing.is_normalized()
            || !checkpoint.player.valid()
        {
            return Err(AnimationError::Clip);
        }
        gv_animation::tick_budget::TickBudget::from_state(checkpoint.budget)?;
        Ok(())
    }

    /// Restore held outputs and timing together. A different asset is rejected.
    pub fn restore(&mut self, checkpoint: &CharacterLocomotionCheckpoint) -> Result<(), AnimationError> {
        self.validate_checkpoint(checkpoint)?;
        let budget = gv_animation::tick_budget::TickBudget::from_state(checkpoint.budget)?;
        self.player.restore(checkpoint.player)?;
        self.facing = checkpoint.facing;
        self.budget = budget;
        self.pose.clone_from(&checkpoint.pose);
        self.model_matrices.clone_from(&checkpoint.model_matrices);
        self.skin_palette.clone_from(&checkpoint.skin_palette);
        self.evaluated_asset = checkpoint.evaluated_asset;
        self.observed_asset = checkpoint.observed_asset;
        Ok(())
    }

    pub fn new(asset: u64, player: LocomotionPlayer) -> Self {
        Self {
            asset,
            facing: Quat::IDENTITY,
            player,
            pose: Vec::new(),
            model_matrices: Vec::new(),
            skin_palette: Vec::new(),
            scratch: BlendSpaceScratch::default(),
            budget: gv_animation::tick_budget::TickBudget::new(0.).unwrap(),
            evaluated_asset: None,
            observed_asset: None,
        }
    }
    /// Set evaluation frequency in seconds. Zero evaluates every frame.
    pub fn set_interval(&mut self, seconds: f64) -> Result<(), AnimationError> {
        self.budget.set_interval(seconds)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct LocomotionResults {
    pub evaluated: usize,
    pub skipped: usize,
    pub failed: usize,
}

/// Optional global evaluation cap with deterministic round-robin selection.
pub struct LocomotionFrameBudget {
    pub max_evaluations: usize,
    cursor: Option<u64>,
}

/// Shared evaluation budget state for deterministic rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocomotionFrameBudgetState {
    pub max_evaluations: usize,
    pub cursor: Option<u64>,
}

impl LocomotionFrameBudget {
    pub fn new(max_evaluations: usize) -> Self {
        Self { max_evaluations, cursor: None }
    }

    pub fn state(&self) -> LocomotionFrameBudgetState {
        LocomotionFrameBudgetState { max_evaluations: self.max_evaluations, cursor: self.cursor }
    }

    pub fn restore(&mut self, state: LocomotionFrameBudgetState) {
        self.max_evaluations = state.max_evaluations;
        self.cursor = state.cursor;
    }

    fn select(&mut self, mut due: Vec<u64>) -> std::collections::HashSet<u64> {
        due.sort_unstable();
        if let Some(cursor) = self.cursor {
            let split = due.partition_point(|id| *id <= cursor);
            due.rotate_left(split);
        }
        due.truncate(self.max_evaluations);
        if let Some(&last) = due.last() {
            self.cursor = Some(last);
        }
        due.into_iter().collect()
    }
}

/// Evaluate characters with a shared frame cap. Deferred characters retain their
/// elapsed time and held pose until selected on a later frame.
pub fn step_locomotion_limited(
    world: &mut gv_ecs::World,
    assets: &LocomotionAssets,
    dt: f32,
    limit: &mut LocomotionFrameBudget,
) -> Result<LocomotionResults, AnimationError> {
    if !dt.is_finite() || dt < 0. {
        return Err(AnimationError::Clip);
    }
    let mut due = Vec::new();
    for (entity, _, animation) in world.pairs::<CharacterMotor, CharacterLocomotion>() {
        let Some((revision, _)) = assets.entries.get(&animation.asset) else { continue };
        let mut budget = animation.budget;
        if animation.observed_asset != Some((animation.asset, *revision)) {
            if animation.evaluated_asset.is_some_and(|(id, _)| id == animation.asset) {
                budget.request_update();
            } else {
                budget.reset();
            }
        }
        if matches!(budget.advance(f64::from(dt)), Ok(Some(_))) {
            due.push(entity.0);
        }
    }
    let selected = limit.select(due);
    step_locomotion_selected(world, assets, dt, Some(&selected))
}

/// Evaluate matching ECS characters. Missing assets and invalid poses clear
/// that character's output and leave its playback state unchanged.
pub fn step_locomotion(
    world: &mut gv_ecs::World,
    assets: &LocomotionAssets,
    dt: f32,
) -> Result<LocomotionResults, AnimationError> {
    step_locomotion_selected(world, assets, dt, None)
}

fn step_locomotion_selected(
    world: &mut gv_ecs::World,
    assets: &LocomotionAssets,
    dt: f32,
    selected: Option<&std::collections::HashSet<u64>>,
) -> Result<LocomotionResults, AnimationError> {
    if !dt.is_finite() || dt < 0. {
        return Err(AnimationError::Clip);
    }
    let mut results = LocomotionResults::default();
    world.for_each_read_write::<CharacterMotor, CharacterLocomotion>(|entity, motor, animation| {
        let Some((revision, asset)) = assets.entries.get(&animation.asset) else {
            animation.pose.clear();
            animation.model_matrices.clear();
            animation.skin_palette.clear();
            animation.evaluated_asset = None;
            animation.observed_asset = None;
            animation.budget.reset();
            results.failed += 1;
            return;
        };
        if animation.observed_asset != Some((animation.asset, *revision)) {
            animation.pose.clear();
            animation.model_matrices.clear();
            animation.skin_palette.clear();
            if animation.evaluated_asset.is_some_and(|(id, _)| id == animation.asset) {
                animation.budget.request_update();
            } else {
                animation.budget.reset();
            }
        }
        animation.observed_asset = Some((animation.asset, *revision));
        if selected.is_some_and(|ids| !ids.contains(&entity.0)) {
            if animation.budget.defer(f64::from(dt)).is_err() {
                results.failed += 1;
            } else {
                results.skipped += 1;
            }
            return;
        }
        let mut budget = animation.budget;
        let elapsed = match budget.advance(f64::from(dt)) {
            Ok(Some(seconds)) if seconds <= f64::from(f32::MAX) => seconds as f32,
            Ok(None) => {
                animation.budget = budget;
                results.skipped += 1;
                return;
            }
            _ => {
                animation.pose.clear();
                animation.model_matrices.clear();
                animation.skin_palette.clear();
                results.failed += 1;
                return;
            }
        };
        let previous = animation.player.state();
        let result = animation.player.step_into(
            motor,
            animation.facing,
            elapsed,
            &asset.space,
            &asset.skeleton,
            &mut animation.pose,
            &mut animation.scratch,
        );
        let result =
            result.and_then(|()| asset.skeleton.model_matrices_into(&animation.pose, &mut animation.model_matrices));
        let result = result.and_then(|()| {
            if let Some(binding) = &asset.skin_binding {
                binding.palette_from_models_into(
                    &asset.skeleton,
                    &animation.model_matrices,
                    &mut animation.skin_palette,
                )
            } else {
                animation.skin_palette.clear();
                Ok(())
            }
        });
        if result.is_ok() {
            animation.budget = budget;
            animation.evaluated_asset = Some((animation.asset, *revision));
            results.evaluated += 1;
        } else {
            // Restore the valid playback state if matrix evaluation failed.
            let _ = animation.player.restore(previous);
            // Keep elapsed time for a later successful evaluation.
            let _ = animation.budget.defer(f64::from(dt));
            animation.pose.clear();
            animation.model_matrices.clear();
            animation.skin_palette.clear();
            results.failed += 1;
        }
    });
    Ok(results)
}

/// Register after character movement in the schedule.
pub fn register_locomotion_system(schedule: &mut gv_ecs::schedule::Schedule) -> bool {
    schedule.add("character locomotion", |world, _| {
        let dt = match (world.resource::<crate::CharacterFrame>(), world.resource::<crate::CharacterActions>()) {
            (Some(frame), None) => frame.dt,
            (None, Some(actions)) => actions.dt,
            (None, None) => return Err("missing character frame or actions".into()),
            (Some(_), Some(_)) => return Err("ambiguous character time step".into()),
        };
        let assets = world.remove_resource::<LocomotionAssets>().ok_or("missing locomotion assets")?;
        let result = if let Some(mut budget) = world.remove_resource::<LocomotionFrameBudget>() {
            let result = step_locomotion_limited(world, &assets, dt, &mut budget);
            world.insert_resource(budget);
            result
        } else {
            step_locomotion(world, &assets, dt)
        };
        world.insert_resource(assets);
        let result = result.map_err(|_| "invalid locomotion time step")?;
        world.insert_resource(result);
        if result.failed > 0 {
            Err("character locomotion evaluation failed".into())
        } else {
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use gv_animation::{blend_space::BlendSample2D, AnimationClip, Joint, Keyframe};

    #[test]
    fn shared_budget_checkpoint_replays_selection() {
        let mut budget = LocomotionFrameBudget::new(1);
        assert!(budget.select(vec![3, 1, 2]).contains(&1));
        let checkpoint = budget.state();
        let expected = budget.select(vec![3, 1, 2]);
        budget.max_evaluations = 3;
        budget.select(vec![3, 1, 2]);
        budget.restore(checkpoint);
        assert_eq!(budget.select(vec![3, 1, 2]), expected);
    }

    #[test]
    fn checkpoint_restores_held_pose_and_budget() {
        let mut animation = CharacterLocomotion::new(7, LocomotionPlayer::new(1.).unwrap());
        animation.set_interval(0.5).unwrap();
        animation.budget.advance(0.125).unwrap();
        animation.budget.advance(0.25).unwrap();
        animation.pose.push(Transform::IDENTITY);
        animation.model_matrices.push(Mat4::IDENTITY);
        let mut checkpoint = animation.checkpoint();
        animation.set_interval(0.25).unwrap();
        animation.checkpoint_into(&mut checkpoint);

        animation.budget.advance(0.5).unwrap();
        animation.pose.clear();
        animation.model_matrices.clear();
        animation.restore(&checkpoint).unwrap();
        assert_eq!(animation.pose.len(), 1);
        assert_eq!(animation.model_matrices, [Mat4::IDENTITY]);
        assert_eq!(animation.budget.advance(0.25).unwrap(), Some(0.5));
        animation.asset = 8;
        assert!(animation.restore(&checkpoint).is_err());
    }

    #[test]
    fn missing_or_changed_assets_invalidate_held_poses_immediately() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut assets = LocomotionAssets::default();
        assets.insert(1, LocomotionAsset { skeleton, space, skin_binding: None });
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
        );
        let mut animation = CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap());
        animation.set_interval(1.).unwrap();
        world.insert(entity, animation);
        assert_eq!(step_locomotion(&mut world, &assets, 0.).unwrap().evaluated, 1);
        world.for_each_pair_mut::<CharacterMotor, CharacterLocomotion>(|_, _, animation| animation.asset = 2);
        assert_eq!(step_locomotion(&mut world, &assets, 0.1).unwrap().failed, 1);
        let asset = assets.remove(1).unwrap();
        assets.insert(2, asset);
        assert_eq!(step_locomotion(&mut world, &assets, 0.1).unwrap().evaluated, 1);
    }

    #[test]
    fn limited_crowd_rotates_and_preserves_deferred_time() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut assets = LocomotionAssets::default();
        assets.insert(1, LocomotionAsset { skeleton, space, skin_binding: None });
        let mut world = gv_ecs::World::new();
        let mut entities = Vec::new();
        for _ in 0..3 {
            let entity = world.spawn();
            world.insert(
                entity,
                CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
            );
            world.insert(entity, CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap()));
            entities.push(entity);
        }
        let cursor = world.revision();
        let mut budget = LocomotionFrameBudget::new(1);
        for (i, &entity) in entities.iter().enumerate() {
            let result = step_locomotion_limited(&mut world, &assets, 0.125, &mut budget).unwrap();
            assert_eq!((result.evaluated, result.skipped, result.failed), (1, 2, 0));
            assert_eq!(world.get::<CharacterLocomotion>(entity).unwrap().player.state().phase, (i + 1) as f32 * 0.125);
        }
        assert_eq!(world.components_changed_since::<CharacterMotor>(cursor).count(), 0);
        budget.max_evaluations = 0;
        assert_eq!(step_locomotion_limited(&mut world, &assets, 0.125, &mut budget).unwrap().evaluated, 0);
        assert!(step_locomotion_limited(&mut world, &assets, f32::NAN, &mut budget).is_err());
        world.get_mut::<CharacterLocomotion>(entities[0]).unwrap().facing = Quat::from_xyzw(0., 0., 0., 0.);
        assert_eq!(step_locomotion(&mut world, &assets, 0.125).unwrap().failed, 1);
        world.get_mut::<CharacterLocomotion>(entities[0]).unwrap().facing = Quat::IDENTITY;
        assert_eq!(step_locomotion(&mut world, &assets, 0.125).unwrap().failed, 0);
        assert_eq!(world.get::<CharacterLocomotion>(entities[0]).unwrap().player.state().phase, 0.75);
    }

    #[test]
    fn phase_remains_restorable_at_loop_boundary() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true };
        let mut player = LocomotionPlayer::new(1.).unwrap();
        player.restore(LocomotionState { phase: f32::from_bits(1.0f32.to_bits() - 1), direction: None }).unwrap();
        player.step(&motor, Quat::IDENTITY, 0.00000004, &space, &skeleton).unwrap();
        assert!(player.state().phase < 1.);
        player.restore(player.state()).unwrap();
    }

    #[test]
    fn ecs_produces_skin_palette_for_bound_assets() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut assets = LocomotionAssets::default();
        assets.insert(1, LocomotionAsset { skeleton, space, skin_binding: Some(binding) });
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
        );
        world.insert(entity, CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap()));
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().evaluated, 1);
        world.for_each_pair_mut::<CharacterMotor, CharacterLocomotion>(|_, _, animation| {
            assert_eq!(animation.skin_palette, [Mat4::IDENTITY]);
            assert_eq!(animation.model_matrices, [Mat4::IDENTITY]);
        });
    }

    #[test]
    fn replacing_same_id_refreshes_budgeted_pose() {
        let make_asset = || {
            let skeleton =
                Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
            let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
                .into_iter()
                .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
                .collect();
            let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
            LocomotionAsset { skeleton, space, skin_binding: None }
        };
        let mut assets = LocomotionAssets::default();
        assets.insert(1, make_asset());
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
        );
        let mut animation = CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap());
        animation.set_interval(1.).unwrap();
        world.insert(entity, animation);
        assert_eq!(step_locomotion(&mut world, &assets, 0.).unwrap().evaluated, 1);
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().skipped, 1);
        assert!(assets.insert(1, make_asset()).is_some());
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().evaluated, 1);
        world.for_each_pair_mut::<CharacterMotor, CharacterLocomotion>(|_, _, animation| {
            assert_eq!(animation.player.state().phase, 0.5);
        });
    }

    #[test]
    fn ecs_budget_retains_pose_and_accumulates_time() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut assets = LocomotionAssets::default();
        assets.insert(1, LocomotionAsset { skeleton, space, skin_binding: None });
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
        );
        let mut animation = CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap());
        animation.set_interval(0.5).unwrap();
        world.insert(entity, animation);
        assert_eq!(step_locomotion(&mut world, &assets, 0.).unwrap().evaluated, 1);
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().skipped, 1);
        world.for_each_pair_mut::<CharacterMotor, CharacterLocomotion>(|_, _, animation| {
            assert_eq!(animation.pose.len(), 1);
            assert_eq!(animation.model_matrices.len(), 1);
            assert_eq!(animation.player.state().phase, 0.);
        });
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().evaluated, 1);
        world.for_each_pair_mut::<CharacterMotor, CharacterLocomotion>(|_, _, animation| {
            assert_eq!(animation.player.state().phase, 0.5);
        });
    }

    #[test]
    fn scheduled_locomotion_accepts_action_frames() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut assets = LocomotionAssets::default();
        assets.insert(1, LocomotionAsset { skeleton, space, skin_binding: None });
        let mut world = gv_ecs::World::new();
        world.insert_resource(assets);
        world.insert_resource(crate::CharacterActions { dt: 0.25, frames: Default::default() });
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
        );
        world.insert(entity, CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap()));
        let mut schedule = gv_ecs::schedule::Schedule::default();
        assert!(register_locomotion_system(&mut schedule));
        schedule.run(&mut world).unwrap();
        assert_eq!(world.resource::<LocomotionResults>().unwrap().evaluated, 1);
        world.insert_resource(LocomotionFrameBudget::new(0));
        schedule.run(&mut world).unwrap();
        assert_eq!(world.resource::<LocomotionResults>().unwrap().skipped, 1);
        world.resource_mut::<LocomotionFrameBudget>().unwrap().max_evaluations = 1;
        schedule.run(&mut world).unwrap();
        assert_eq!(world.resource::<LocomotionResults>().unwrap().evaluated, 1);
        assert!(world.resource::<LocomotionFrameBudget>().is_some());
        world.insert_resource(crate::CharacterFrame { dt: 0.25, inputs: Default::default() });
        assert!(schedule.run(&mut world).is_err());
        assert!(world.resource::<LocomotionAssets>().is_some());
    }

    #[test]
    fn ecs_evaluates_assets_and_clears_missing_poses() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut assets = LocomotionAssets::default();
        assets.insert(1, LocomotionAsset { skeleton, space, skin_binding: None });
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true },
        );
        world.insert(entity, CharacterLocomotion::new(1, LocomotionPlayer::new(1.).unwrap()));
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().evaluated, 1);
        assets.remove(1);
        assert_eq!(step_locomotion(&mut world, &assets, 0.25).unwrap().failed, 1);
        world.for_each_pair_mut::<CharacterMotor, CharacterLocomotion>(|_, _, animation| {
            assert!(animation.pose.is_empty());
            assert_eq!(animation.player.state().phase, 0.25);
        });
    }

    #[test]
    fn restore_rejects_invalid_state_without_mutation() {
        let mut player = LocomotionPlayer::new(1.).unwrap();
        let state = LocomotionState { phase: 0.75, direction: Some(Vec2::X) };
        player.restore(state).unwrap();
        assert!(player.restore(LocomotionState { phase: 1., ..state }).is_err());
        assert!(player.restore(LocomotionState { direction: Some(Vec2::splat(f32::NAN)), ..state }).is_err());
        let bytes = state.to_bytes().unwrap();
        assert_eq!(LocomotionState::from_bytes(&bytes).unwrap(), state);
        let moving = LocomotionState { phase: 0.75, direction: Some(Vec2::new(2., -1.)) };
        assert_eq!(LocomotionState::from_bytes(&moving.to_bytes().unwrap()).unwrap(), moving);
        assert!(LocomotionState::from_bytes(&bytes[..16]).is_err());
        let mut corrupt = bytes;
        corrupt[8] = 2;
        assert!(LocomotionState::from_bytes(&corrupt).is_err());
        corrupt = bytes;
        corrupt[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(LocomotionState::from_bytes(&corrupt).is_err());
        assert_eq!(player.state(), state);
    }

    #[test]
    fn reusable_pose_preserves_state_on_failure() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [Vec2::ZERO, Vec2::X, Vec2::Y]
            .into_iter()
            .map(|position| BlendSample2D { position, clip: AnimationClip::new(1., vec![vec![]]).unwrap() })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X, speed: 1., jump_speed: 1., grounded: true };
        let mut player = LocomotionPlayer::new(1.).unwrap();
        let mut pose = Vec::with_capacity(8);
        let pointer = pose.as_ptr();
        let mut scratch = BlendSpaceScratch::default();
        player.step_into(&motor, Quat::IDENTITY, 0.25, &space, &skeleton, &mut pose, &mut scratch).unwrap();
        assert_eq!(pose.as_ptr(), pointer);
        assert!(player
            .step_into(&motor, Quat::IDENTITY, f32::NAN, &space, &skeleton, &mut pose, &mut scratch)
            .is_err());
        assert!(pose.is_empty());
        assert_eq!(player.phase, 0.25);
    }

    #[test]
    fn blends_local_velocity_and_preserves_phase_on_error() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [(Vec2::ZERO, 0.), (Vec2::X, 1.), (Vec2::Y, 2.)]
            .into_iter()
            .map(|(position, x)| BlendSample2D {
                position,
                clip: AnimationClip::new(
                    1.,
                    vec![vec![Keyframe {
                        time: 0.,
                        local: Transform { translation: Vec3::X * x, ..Transform::IDENTITY },
                    }]],
                )
                .unwrap(),
            })
            .collect();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let mut player = LocomotionPlayer::new(1.).unwrap();
        let motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::X * 0.5, speed: 1., jump_speed: 1., grounded: true };
        let pose = player.step(&motor, Quat::IDENTITY, 0.25, &space, &skeleton).unwrap();
        assert!((pose[0].translation.x - 0.5).abs() < 0.001);
        assert_eq!(player.phase, 0.25);
        let mut paced = LocomotionPlayer::new(1.).unwrap().with_reference_speed(2.).unwrap();
        paced.step(&motor, Quat::IDENTITY, 0.25, &space, &skeleton).unwrap();
        assert_eq!(paced.phase, 0.0625);
        let mut smooth = LocomotionPlayer::new(1.).unwrap().with_direction_smoothing(0.5).unwrap();
        smooth.step(&motor, Quat::IDENTITY, 0.25, &space, &skeleton).unwrap();
        let stopped = CharacterMotor { velocity: Vec3::ZERO, ..motor };
        smooth.step(&stopped, Quat::IDENTITY, 0.25, &space, &skeleton).unwrap();
        let direction = smooth.direction.unwrap();
        assert!(direction.x > 0. && direction.x < 0.5);
        assert!(player.step(&motor, Quat::IDENTITY, f32::NAN, &space, &skeleton).is_err());
        assert_eq!(player.phase, 0.25);
    }
}
