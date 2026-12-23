//! Distance-based visual animation for ECS characters.
use glam::Mat4;
use gv_animation::{skeleton_lod::AnimationLodSet, AnimationError, Playback, Transform};
use std::sync::Arc;

/// Per-character playback and the latest successfully evaluated skin palette.
/// Root motion and animation events remain under the gameplay controller.
pub struct LodAnimator {
    source: Arc<AnimationLodSet>,
    publication: Arc<()>,
    revision: u64,
    timing_epoch: u64,
    level: usize,
    time: f64,
    speed: f64,
    interval: f64,
    lod_intervals: Option<Vec<f64>>,
    pose: Vec<Transform>,
    previous_pose: Vec<Transform>,
    palette: Vec<Mat4>,
    pose_scratch: Vec<Transform>,
    palette_scratch: Vec<Mat4>,
}

/// In-memory visual playback checkpoint tied to its source asset.
#[derive(Clone)]
pub struct LodAnimatorCheckpoint {
    source: Arc<AnimationLodSet>,
    level: usize,
    time: f64,
    speed: f64,
    interval: f64,
    lod_intervals: Option<Vec<f64>>,
    pose: Vec<Transform>,
    previous_pose: Vec<Transform>,
    palette: Vec<Mat4>,
}

impl LodAnimator {
    /// Interval is the minimum evaluation cadence in seconds. Zero evaluates
    /// every time the scheduler selects this character.
    pub fn new(source: Arc<AnimationLodSet>, interval: f64) -> Result<Self, AnimationError> {
        if !interval.is_finite() || interval < 0. {
            return Err(AnimationError::Clip);
        }
        Ok(Self {
            source,
            publication: Arc::new(()),
            revision: 0,
            timing_epoch: 0,
            level: 0,
            time: 0.,
            speed: 1.,
            interval,
            lod_intervals: None,
            pose: Vec::new(),
            previous_pose: Vec::new(),
            palette: Vec::new(),
            pose_scratch: Vec::new(),
            palette_scratch: Vec::new(),
        })
    }

    pub fn checkpoint(&self) -> LodAnimatorCheckpoint {
        LodAnimatorCheckpoint {
            source: Arc::clone(&self.source),
            level: self.level,
            time: self.time,
            speed: self.speed,
            interval: self.interval,
            lod_intervals: self.lod_intervals.clone(),
            pose: self.pose.clone(),
            previous_pose: self.previous_pose.clone(),
            palette: self.palette.clone(),
        }
    }

    /// Restore a checkpoint from the same source. Publish a new identity so
    /// render caches and deferred scheduler time cannot reuse the old state.
    pub fn restore(&mut self, checkpoint: &LodAnimatorCheckpoint) -> Result<(), AnimationError> {
        if !Arc::ptr_eq(&self.source, &checkpoint.source) {
            return Err(AnimationError::Clip);
        }
        self.level = checkpoint.level;
        self.time = checkpoint.time;
        self.speed = checkpoint.speed;
        self.interval = checkpoint.interval;
        self.lod_intervals.clone_from(&checkpoint.lod_intervals);
        self.pose.clone_from(&checkpoint.pose);
        self.previous_pose.clone_from(&checkpoint.previous_pose);
        self.palette.clone_from(&checkpoint.palette);
        self.publication = Arc::new(());
        self.revision = 0;
        self.timing_epoch = self.timing_epoch.wrapping_add(1);
        Ok(())
    }

    /// Identity and revision of the last published pose, for upload caches.
    pub fn publication(&self) -> (&Arc<()>, u64) {
        (&self.publication, self.revision)
    }

    pub fn source(&self) -> &Arc<AnimationLodSet> {
        &self.source
    }

    /// Layout corresponding to the currently published palette.
    pub fn layout(&self) -> &gv_animation::skeleton_lod::SkeletonLod {
        &self.source.level(self.level).expect("validated LOD level").layout
    }

    pub fn level(&self) -> usize {
        self.level
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn interval(&self) -> f64 {
        self.interval
    }
    pub fn palette(&self) -> &[Mat4] {
        &self.palette
    }
    pub fn pose(&self) -> &[Transform] {
        &self.pose
    }

    /// Interpolate the last two published poses. After a seek or LOD
    /// change, return the current pose until another evaluation is available.
    pub fn interpolated_pose(&self, alpha: f32, output: &mut Vec<Transform>) -> Result<(), AnimationError> {
        output.clear();
        if !alpha.is_finite() || !(0. ..=1.).contains(&alpha) || self.pose.is_empty() {
            return Err(AnimationError::Clip);
        }
        if self.previous_pose.len() != self.pose.len() {
            output.extend_from_slice(&self.pose);
            return Ok(());
        }
        gv_animation::blend_poses_into(&self.previous_pose, &self.pose, alpha, None, output)
    }

    pub fn set_speed(&mut self, speed: f64) -> Result<(), AnimationError> {
        if !speed.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.speed = speed;
        Ok(())
    }

    pub fn set_interval(&mut self, interval: f64) -> Result<(), AnimationError> {
        if !interval.is_finite() || interval < 0. {
            return Err(AnimationError::Clip);
        }
        self.interval = interval;
        Ok(())
    }

    /// Set evaluation intervals in seconds, ordered by LOD. A level change
    /// requests an immediate evaluation subject to the frame budget.
    pub fn set_lod_intervals(&mut self, intervals: Option<Vec<f64>>) -> Result<(), AnimationError> {
        if let Some(values) = &intervals {
            if values.is_empty()
                || self.source.level(values.len() - 1).is_none()
                || self.source.level(values.len()).is_some()
                || values.iter().any(|v| !v.is_finite() || *v < 0.)
                || values.windows(2).any(|pair| pair[0] > pair[1])
            {
                return Err(AnimationError::Clip);
            }
        }
        self.lod_intervals = intervals;
        Ok(())
    }

    /// Seek to an absolute clip time and publish the pose. Deferred time
    /// accumulated by the ECS scheduler before this seek is discarded.
    pub fn seek(&mut self, time: f64, distance: f32) -> Result<(), AnimationError> {
        self.evaluate_time(distance, time)?;
        self.previous_pose.clear();
        self.timing_epoch = self.timing_epoch.wrapping_add(1);
        Ok(())
    }

    /// Advance by elapsed evaluation time and select a level using camera
    /// distance. Invalid input leaves the published pose and clock unchanged.
    pub fn evaluate(&mut self, distance: f32, elapsed: f64) -> Result<(), AnimationError> {
        if !elapsed.is_finite() || elapsed < 0. {
            return Err(AnimationError::Clip);
        }
        let next = self.time + elapsed * self.speed;
        self.evaluate_time(distance, next)
    }

    fn evaluate_time(&mut self, distance: f32, next: f64) -> Result<(), AnimationError> {
        if !next.is_finite() {
            return Err(AnimationError::Clip);
        }
        let level = self.source.select(self.level, distance)?;
        let duration = f64::from(self.source.level(level).ok_or(AnimationError::Clip)?.clip.duration());
        let time = next.rem_euclid(duration);
        if level == self.level && time == self.time && !self.pose.is_empty() {
            self.previous_pose.clear();
            return Ok(());
        }
        self.source.palette_into(
            level,
            time as f32,
            Playback::Loop,
            &mut self.pose_scratch,
            &mut self.palette_scratch,
        )?;
        std::mem::swap(&mut self.previous_pose, &mut self.pose);
        std::mem::swap(&mut self.pose, &mut self.pose_scratch);
        if level != self.level {
            self.previous_pose.clear();
        }
        std::mem::swap(&mut self.palette, &mut self.palette_scratch);
        self.time = time;
        self.level = level;
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }
}

/// Counters from the most recent successful scheduling step.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AnimationLodStats {
    pub characters: usize,
    pub scheduled: usize,
    pub evaluated: usize,
    pub published: usize,
    pub level_changes: usize,
    pub failed: usize,
}

struct DeferredMotion {
    identity: Arc<()>,
    epoch: u64,
    seconds: f64,
}

impl DeferredMotion {
    fn matches(&self, animator: &LodAnimator) -> bool {
        Arc::ptr_eq(&self.identity, &animator.publication) && self.epoch == animator.timing_epoch
    }
}

/// Count-limited ECS evaluation. A system instance belongs to one world.
#[derive(Default)]
pub struct AnimationLodSystem {
    scheduler: gv_animation::tick_budget::AnimationScheduler,
    stats: AnimationLodStats,
    hierarchy: gv_ecs::hierarchy::HierarchyCache,
    registered: std::collections::HashSet<gv_ecs::Entity>,
    motion: std::collections::HashMap<gv_ecs::Entity, DeferredMotion>,
    present: std::collections::HashSet<gv_ecs::Entity>,
    distances: std::collections::HashMap<gv_ecs::Entity, f32>,
    scheduled: Vec<(u64, f64)>,
    failed: Vec<gv_ecs::Entity>,
}

/// In-memory checkpoint of visual poses, scheduling and deferred playback.
#[derive(Clone)]
pub struct AnimationLodCheckpoint {
    scheduler: gv_animation::tick_budget::AnimationSchedulerState,
    characters: std::collections::HashMap<gv_ecs::Entity, (LodAnimatorCheckpoint, f64)>,
}

impl AnimationLodSystem {
    /// Capture after a successful step. Registration must match the world.
    pub fn checkpoint(&self, world: &gv_ecs::World) -> Result<AnimationLodCheckpoint, AnimationError> {
        let mut characters = std::collections::HashMap::new();
        for (entity, animator) in world.components::<LodAnimator>() {
            let motion = self.motion.get(&entity).filter(|m| m.matches(animator)).ok_or(AnimationError::Clip)?;
            if !self.registered.contains(&entity) {
                return Err(AnimationError::Clip);
            }
            characters.insert(entity, (animator.checkpoint(), motion.seconds));
        }
        if characters.len() != self.registered.len() {
            return Err(AnimationError::Clip);
        }
        Ok(AnimationLodCheckpoint { scheduler: self.scheduler.state(), characters })
    }

    /// Restore matching characters and scheduling together. Validate the
    /// complete world before changing any published poses.
    pub fn restore(
        &mut self,
        world: &mut gv_ecs::World,
        snapshot: &AnimationLodCheckpoint,
    ) -> Result<(), AnimationError> {
        if world.components::<LodAnimator>().count() != snapshot.characters.len() {
            return Err(AnimationError::Clip);
        }
        for (entity, (checkpoint, _)) in &snapshot.characters {
            let animator = world.get::<LodAnimator>(*entity).ok_or(AnimationError::Clip)?;
            if !Arc::ptr_eq(&animator.source, &checkpoint.source) {
                return Err(AnimationError::Clip);
            }
        }
        let mut scheduler = gv_animation::tick_budget::AnimationScheduler::default();
        for &(id, budget) in &snapshot.scheduler.characters {
            scheduler.insert(id, budget.interval)?;
        }
        scheduler.restore(&snapshot.scheduler)?;
        let mut motion = std::collections::HashMap::new();
        for (entity, (checkpoint, seconds)) in &snapshot.characters {
            let animator = world.get_mut::<LodAnimator>(*entity).expect("validated animator");
            animator.restore(checkpoint)?;
            motion.insert(
                *entity,
                DeferredMotion {
                    identity: Arc::clone(&animator.publication),
                    epoch: animator.timing_epoch,
                    seconds: *seconds,
                },
            );
        }
        *self =
            Self { scheduler, registered: snapshot.characters.keys().copied().collect(), motion, ..Self::default() };
        Ok(())
    }

    /// Clear scheduling history before reusing this system with another world.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Interpolation fraction for the last scheduled evaluation interval.
    pub fn interpolation_alpha(&self, entity: gv_ecs::Entity) -> Option<f32> {
        self.scheduler.interpolation_alpha(entity.0)
    }

    pub fn stats(&self) -> AnimationLodStats {
        self.stats
    }

    pub fn failed(&self) -> &[gv_ecs::Entity] {
        &self.failed
    }

    /// Evaluate up to `limit` due characters. Failed characters retain their
    /// elapsed time for a later retry. Positions include parent transforms.
    pub fn step(
        &mut self,
        world: &mut gv_ecs::World,
        camera: glam::Vec3,
        delta: f64,
        limit: usize,
    ) -> Result<usize, AnimationError> {
        if !camera.is_finite() || !delta.is_finite() || delta < 0. {
            return Err(AnimationError::Clip);
        }
        for (entity, animator) in world.components::<LodAnimator>() {
            let pending =
                self.motion.get(&entity).filter(|motion| motion.matches(animator)).map_or(0., |motion| motion.seconds);
            let next = pending + delta * animator.speed;
            if !next.is_finite() || !(animator.time + next).is_finite() {
                return Err(AnimationError::Clip);
            }
        }
        self.distances.clear();
        if world.components::<LodAnimator>().any(|(_, animator)| animator.lod_intervals.is_some()) {
            let matrices = self.hierarchy.update(world);
            for (entity, animator) in world.components::<LodAnimator>() {
                if animator.lod_intervals.is_some() {
                    if let Some(matrix) = matrices
                        .and_then(|all| all.get(&entity).copied())
                        .or_else(|| gv_ecs::hierarchy::world_matrix(world, entity))
                    {
                        let distance = matrix.transform_point3(glam::Vec3::ZERO).distance(camera);
                        if distance.is_finite() {
                            self.distances.insert(entity, distance);
                        }
                    }
                }
            }
        }
        self.present.clear();
        for (entity, animator) in world.components::<LodAnimator>() {
            self.present.insert(entity);
            let replaced = self.motion.get(&entity).is_some_and(|motion| !motion.matches(animator));
            if replaced {
                self.scheduler.remove(entity.0);
                self.motion.remove(&entity);
            }
            if self.registered.insert(entity) || replaced {
                self.scheduler.insert(entity.0, animator.interval())?;
            } else {
                self.scheduler.set_interval(entity.0, animator.interval())?;
            }
            if let Some(intervals) = &animator.lod_intervals {
                let level = self
                    .distances
                    .get(&entity)
                    .and_then(|&distance| animator.source.select(animator.level, distance).ok());
                let interval = level.map_or(animator.interval(), |level| intervals[level]);
                self.scheduler.set_interval(entity.0, interval)?;
                if level.is_some_and(|level| level != animator.level) {
                    self.scheduler.request_update(entity.0);
                }
            }
        }
        for entity in self.registered.difference(&self.present) {
            self.scheduler.remove(entity.0);
            self.motion.remove(entity);
        }
        std::mem::swap(&mut self.registered, &mut self.present);
        self.scheduler.schedule_into(delta, limit, &mut self.scheduled)?;
        // Keep deferred time outside the component so skipped frames do not
        // mark every published animator as changed.
        for (entity, animator) in world.components::<LodAnimator>() {
            let motion = self.motion.entry(entity).or_insert_with(|| DeferredMotion {
                identity: Arc::clone(&animator.publication),
                epoch: animator.timing_epoch,
                seconds: 0.,
            });
            motion.seconds += delta * animator.speed;
        }
        self.failed.clear();
        self.stats = AnimationLodStats {
            characters: self.registered.len(),
            scheduled: self.scheduled.len(),
            ..Default::default()
        };
        let mut evaluated = 0;
        if self.scheduled.is_empty() {
            return Ok(0);
        }
        // Resolve shared ancestors once. A malformed unrelated hierarchy must
        // not prevent valid characters from being evaluated.
        let matrices = self.hierarchy.update(world);
        for &(id, elapsed) in &self.scheduled {
            let entity = gv_ecs::Entity(id);
            let result = matrices
                .and_then(|all| all.get(&entity).copied())
                .or_else(|| gv_ecs::hierarchy::world_matrix(world, entity))
                .map(|matrix| matrix.transform_point3(glam::Vec3::ZERO).distance(camera))
                .ok_or(AnimationError::Transform)
                .and_then(|distance| {
                    let motion = self.motion.get(&entity).ok_or(AnimationError::Clip)?.seconds;
                    let animator = world.get_mut::<LodAnimator>(entity).ok_or(AnimationError::JointCount)?;
                    let (revision, level) = (animator.revision, animator.level);
                    animator.evaluate_time(distance, animator.time + motion)?;
                    self.stats.published += usize::from(animator.revision != revision);
                    self.stats.level_changes += usize::from(animator.level != level);
                    Ok(())
                });
            if result.is_ok() {
                if let Some(motion) = self.motion.get_mut(&entity) {
                    motion.seconds = 0.;
                }
                evaluated += 1;
            } else {
                self.scheduler.retry(id, elapsed)?;
                self.failed.push(entity);
            }
        }
        self.stats.evaluated = evaluated;
        self.stats.failed = self.failed.len();
        Ok(evaluated)
    }
}

/// Inputs supplied by the game loop before running the ECS schedule.
#[derive(Debug, Clone, Copy)]
pub struct AnimationLodFrame {
    pub camera: glam::Vec3,
    pub delta: f64,
    pub max_evaluations: usize,
}

/// Register visual animation evaluation. Keep the system resource in the
/// world to retain scheduling history and inspect failed entities.
pub fn register_animation_lod_system(schedule: &mut gv_ecs::schedule::Schedule) -> bool {
    schedule.add("animation LOD", |world, _| {
        let frame = *world.resource::<AnimationLodFrame>().ok_or("missing animation LOD frame")?;
        let mut system = world.remove_resource::<AnimationLodSystem>().unwrap_or_default();
        let result = system.step(world, frame.camera, frame.delta, frame.max_evaluations);
        world.insert_resource(system);
        result.map(|_| ()).map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use gv_animation::{skeleton_lod::LodDistances, AnimationClip, Joint, Keyframe, Skeleton, SkinBinding};

    fn source() -> Arc<AnimationLodSet> {
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "child".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![Keyframe { time: 0., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } }], vec![]],
        )
        .unwrap();
        Arc::new(
            AnimationLodSet::new(
                &skeleton,
                &clip,
                &binding,
                &[vec![0, 1], vec![0]],
                LodDistances::new(vec![(20., 15.)]).unwrap(),
            )
            .unwrap(),
        )
    }

    #[test]
    fn system_checkpoint_replays_deferred_time_and_rejects_world_changes() {
        let mut world = gv_ecs::World::new();
        let asset = source();
        let mut entities = Vec::new();
        for _ in 0..2 {
            let entity = world.spawn();
            world.insert(entity, gv_ecs::Transform::default());
            world.insert(entity, LodAnimator::new(Arc::clone(&asset), 0.).unwrap());
            entities.push(entity);
        }
        let mut system = AnimationLodSystem::default();
        system.step(&mut world, Vec3::ZERO, 0.1, 1).unwrap();
        let checkpoint = system.checkpoint(&world).unwrap();
        system.step(&mut world, Vec3::ZERO, 0.2, 2).unwrap();
        let times: Vec<_> = entities.iter().map(|&e| world.get::<LodAnimator>(e).unwrap().time()).collect();
        system.restore(&mut world, &checkpoint).unwrap();
        system.step(&mut world, Vec3::ZERO, 0.2, 2).unwrap();
        for (&entity, time) in entities.iter().zip(times) {
            assert_eq!(world.get::<LodAnimator>(entity).unwrap().time(), time);
        }
        let extra = world.spawn();
        world.insert(extra, LodAnimator::new(asset, 0.).unwrap());
        let before = world.get::<LodAnimator>(entities[0]).unwrap().time();
        assert!(system.restore(&mut world, &checkpoint).is_err());
        assert_eq!(world.get::<LodAnimator>(entities[0]).unwrap().time(), before);
    }

    #[test]
    fn checkpoint_restores_pose_and_invalidates_publication() {
        let asset = source();
        let mut animator = LodAnimator::new(Arc::clone(&asset), 0.1).unwrap();
        animator.evaluate(0., 0.25).unwrap();
        let checkpoint = animator.checkpoint();
        let identity = Arc::clone(animator.publication().0);
        let pose = animator.pose().to_vec();
        let palette = animator.palette().to_vec();
        animator.evaluate(30., 0.25).unwrap();
        animator.set_speed(2.).unwrap();
        animator.restore(&checkpoint).unwrap();
        assert_eq!(animator.time(), 0.25);
        assert_eq!(animator.level(), 0);
        assert_eq!(animator.pose(), pose);
        assert_eq!(animator.palette(), palette);
        assert!(!Arc::ptr_eq(&identity, animator.publication().0));
        let foreign = LodAnimator::new(source(), 0.).unwrap().checkpoint();
        assert!(animator.restore(&foreign).is_err());
        assert_eq!(animator.time(), 0.25);
        animator.evaluate(0., 0.25).unwrap();
        assert_eq!(animator.time(), 0.5);
    }

    #[test]
    fn interpolation_blends_local_transforms() {
        let mut animator = LodAnimator::new(source(), 0.).unwrap();
        animator.evaluate(0., 0.).unwrap();
        animator.previous_pose = animator.pose.clone();
        animator.previous_pose[0].translation = Vec3::ZERO;
        let mut output = Vec::new();
        animator.interpolated_pose(0.25, &mut output).unwrap();
        assert_eq!(output[0].translation, Vec3::X * 0.25);
        animator.set_speed(0.).unwrap();
        animator.evaluate(0., 1.).unwrap();
        animator.interpolated_pose(0., &mut output).unwrap();
        assert_eq!(output[0].translation, Vec3::X);
    }

    #[test]
    fn interpolation_clears_history_on_seek_and_lod_changes() {
        let mut animator = LodAnimator::new(source(), 0.).unwrap();
        let mut output = Vec::new();
        assert!(animator.interpolated_pose(0.5, &mut output).is_err());
        animator.evaluate(0., 0.).unwrap();
        animator.evaluate(0., 0.25).unwrap();
        animator.interpolated_pose(0.5, &mut output).unwrap();
        assert_eq!(output.len(), 2);
        animator.evaluate(25., 0.).unwrap();
        animator.interpolated_pose(0., &mut output).unwrap();
        assert_eq!(output.len(), 1);
        animator.seek(0.5, 0.).unwrap();
        animator.interpolated_pose(0., &mut output).unwrap();
        assert_eq!(output.len(), 2);
        assert!(animator.interpolated_pose(f32::NAN, &mut output).is_err());
        assert!(output.is_empty());
    }

    #[test]
    fn seek_discards_deferred_time_and_rejects_invalid_input() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        world.insert(entity, LodAnimator::new(source(), 1.).unwrap());
        let mut system = AnimationLodSystem::default();
        system.step(&mut world, Vec3::ZERO, 0., 1).unwrap();
        system.step(&mut world, Vec3::ZERO, 0.75, 0).unwrap();
        let animator = world.get_mut::<LodAnimator>(entity).unwrap();
        animator.seek(0.5, 0.).unwrap();
        assert!(animator.seek(f64::NAN, 0.).is_err());
        system.step(&mut world, Vec3::ZERO, 0.25, 1).unwrap();
        assert_eq!(world.get::<LodAnimator>(entity).unwrap().time(), 0.75);
    }

    #[test]
    fn statistics_distinguish_evaluation_publication_and_budget() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let mut animator = LodAnimator::new(source(), 0.).unwrap();
        animator.set_speed(0.).unwrap();
        world.insert(entity, animator);
        let mut system = AnimationLodSystem::default();
        system.step(&mut world, Vec3::ZERO, 0., 1).unwrap();
        assert_eq!(system.stats().published, 1);
        system.step(&mut world, Vec3::ZERO, 1., 1).unwrap();
        assert_eq!(system.stats().evaluated, 1);
        assert_eq!(system.stats().published, 0);
        system.step(&mut world, Vec3::ZERO, 1., 0).unwrap();
        assert_eq!(system.stats().characters, 1);
        assert_eq!(system.stats().scheduled, 0);
    }

    #[test]
    fn distance_cadence_requests_updates_on_level_changes() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let mut animator = LodAnimator::new(source(), 0.).unwrap();
        assert!(animator.set_lod_intervals(Some(vec![1.])).is_err());
        assert!(animator.set_lod_intervals(Some(vec![1., 0.])).is_err());
        animator.set_lod_intervals(Some(vec![0., 10.])).unwrap();
        world.insert(entity, animator);
        let mut system = AnimationLodSystem::default();
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0., 1).unwrap(), 1);
        world.get_mut::<gv_ecs::Transform>(entity).unwrap().translation = Vec3::X * 30.;
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.1, 1).unwrap(), 1);
        assert_eq!(world.get::<LodAnimator>(entity).unwrap().level(), 1);
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.1, 1).unwrap(), 0);
        world.get_mut::<gv_ecs::Transform>(entity).unwrap().translation = Vec3::ZERO;
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.1, 1).unwrap(), 1);
        assert_eq!(world.get::<LodAnimator>(entity).unwrap().level(), 0);
    }

    #[test]
    fn paused_animation_keeps_publication_until_lod_changes() {
        let mut animator = LodAnimator::new(source(), 0.).unwrap();
        animator.set_speed(0.).unwrap();
        animator.evaluate(0., 0.).unwrap();
        let revision = animator.publication().1;
        animator.evaluate(0., 1.).unwrap();
        assert_eq!(animator.publication().1, revision);
        animator.evaluate(25., 1.).unwrap();
        assert_eq!(animator.publication().1, revision + 1);
        assert_eq!(animator.palette().len(), 1);
    }

    #[test]
    fn replacing_animator_discards_old_deferred_time() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        world.insert(entity, LodAnimator::new(source(), 1.).unwrap());
        let mut system = AnimationLodSystem::default();
        system.step(&mut world, Vec3::ZERO, 0., 1).unwrap();
        system.step(&mut world, Vec3::ZERO, 0.75, 0).unwrap();
        world.insert(entity, LodAnimator::new(source(), 1.).unwrap());
        system.step(&mut world, Vec3::ZERO, 0.25, 1).unwrap();
        assert_eq!(world.get::<LodAnimator>(entity).unwrap().time(), 0.25);
    }

    #[test]
    fn deferred_animation_respects_speed_changes() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        world.insert(entity, LodAnimator::new(source(), 0.5).unwrap());
        let mut system = AnimationLodSystem::default();
        system.step(&mut world, Vec3::ZERO, 0., 1).unwrap();
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.25, 1).unwrap(), 0);
        world.get_mut::<LodAnimator>(entity).unwrap().set_speed(2.).unwrap();
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.25, 1).unwrap(), 1);
        assert_eq!(world.get::<LodAnimator>(entity).unwrap().time(), 0.75);
    }

    #[test]
    fn unrelated_invalid_hierarchy_does_not_block_valid_animation() {
        let mut world = gv_ecs::World::new();
        let broken = world.spawn();
        world.insert(broken, gv_ecs::Transform::default());
        world.insert(broken, gv_ecs::hierarchy::Parent(gv_ecs::Entity(u64::MAX)));
        let good = world.spawn();
        world.insert(good, gv_ecs::Transform::default());
        world.insert(good, LodAnimator::new(source(), 0.).unwrap());
        let mut system = AnimationLodSystem::default();
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0., 1).unwrap(), 1);
        assert!(system.failed().is_empty());
        world.remove::<gv_ecs::hierarchy::Parent>(broken);
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.5, 1).unwrap(), 1);
    }

    #[test]
    fn schedule_retains_system_state_and_rejects_invalid_frames() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        world.insert(entity, LodAnimator::new(source(), 1.).unwrap());
        let mut schedule = gv_ecs::schedule::Schedule::default();
        assert!(register_animation_lod_system(&mut schedule));
        assert!(!register_animation_lod_system(&mut schedule));
        assert!(schedule.run(&mut world).is_err());
        world.insert_resource(AnimationLodFrame { camera: Vec3::ZERO, delta: 0.25, max_evaluations: 1 });
        schedule.run(&mut world).unwrap();
        schedule.run(&mut world).unwrap();
        assert_eq!(world.get::<LodAnimator>(entity).unwrap().time(), 0.25);
        world.insert_resource(AnimationLodFrame { camera: Vec3::NAN, delta: 0., max_evaluations: 1 });
        assert!(schedule.run(&mut world).is_err());
        assert!(world.resource::<AnimationLodSystem>().is_some());
    }

    #[test]
    fn ecs_budget_tracks_parent_positions_and_retries_missing_transforms() {
        let mut world = gv_ecs::World::new();
        let parent = world.spawn();
        world.insert(parent, gv_ecs::Transform { translation: Vec3::X * 30., ..Default::default() });
        let child = world.spawn();
        world.insert(child, gv_ecs::Transform::default());
        world.insert(child, LodAnimator::new(source(), 1.).unwrap());
        assert!(gv_ecs::hierarchy::set_parent(&mut world, child, Some(parent)));
        let mut system = AnimationLodSystem::default();
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0.25, 1).unwrap(), 1);
        assert_eq!(world.get::<LodAnimator>(child).unwrap().level(), 1);
        world.remove::<gv_ecs::Transform>(parent);
        assert_eq!(system.step(&mut world, Vec3::ZERO, 1., 1).unwrap(), 0);
        assert_eq!(system.failed(), &[child]);
        world.insert(parent, gv_ecs::Transform::default());
        assert_eq!(system.step(&mut world, Vec3::ZERO, 0., 1).unwrap(), 1);
        assert_eq!(world.get::<LodAnimator>(child).unwrap().time(), 0.25);
        world.despawn(child);
        assert_eq!(system.step(&mut world, Vec3::ZERO, 1., 1).unwrap(), 0);
    }

    #[test]
    fn evaluates_levels_and_preserves_state_on_failure() {
        let mut animator = LodAnimator::new(source(), 0.1).unwrap();
        animator.evaluate(0., 0.25).unwrap();
        assert_eq!(animator.palette().len(), 2);
        animator.evaluate(25., 0.5).unwrap();
        assert_eq!(animator.level(), 1);
        assert_eq!(animator.palette().len(), 1);
        let before = animator.palette().to_vec();
        assert!(animator.evaluate(f32::NAN, 1.).is_err());
        assert_eq!(animator.time(), 0.75);
        assert_eq!(animator.palette(), before);
        animator.set_speed(-1.).unwrap();
        animator.evaluate(10., 1.).unwrap();
        assert_eq!(animator.time(), 0.75);
        assert_eq!(animator.level(), 0);
    }
}
