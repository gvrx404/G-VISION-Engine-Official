//! Runtime motion matching with bounded search frequency and live pose transitions.
use gv_animation::{
    motion_matching::{FeatureWeights, MotionFeatures, MotionIndex, MotionMatchPlayer, MotionSearchStats},
    AnimationClip, AnimationError, Playback, RootMotion, Skeleton, SkinBinding, Transform,
};
use std::collections::{BinaryHeap, HashMap};

#[derive(Debug, Clone, Copy)]
pub struct MotionMatchingSettings {
    pub search_interval: f64,
    pub exclusion_radius: f32,
    pub min_relative_improvement: f32,
    pub blend_seconds: f64,
    pub weights: FeatureWeights,
    pub playback: Playback,
}

impl MotionMatchingSettings {
    fn valid(self) -> bool {
        self.search_interval.is_finite()
            && self.search_interval > 0.
            && self.exclusion_radius.is_finite()
            && self.exclusion_radius >= 0.
            && (0. ..=1.).contains(&self.min_relative_improvement)
            && self.blend_seconds.is_finite()
            && self.blend_seconds >= 0.
            && [self.weights.trajectory, self.weights.foot_position, self.weights.foot_velocity]
                .into_iter()
                .all(|w| w.is_finite() && w >= 0.)
    }
}

#[derive(Clone, Default)]
pub struct MotionMatchingController {
    player: MotionMatchPlayer,
    until_search: f64,
    last_search_stats: Option<MotionSearchStats>,
}

impl MotionMatchingController {
    pub fn playback_position(&self) -> Option<(u32, f32)> {
        self.player.playback_position()
    }

    /// Counters from the most recent successful search.
    pub fn last_search_stats(&self) -> Option<MotionSearchStats> {
        self.last_search_stats
    }

    /// Discard playback and any blend after replacing the clip library or skeleton.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether this character needs a search on its next step.
    pub fn search_due(&self) -> bool {
        self.player.active_clip().is_none() || self.until_search <= 0.
    }

    /// Search on the next step while preserving the current playback and blend.
    pub fn request_search(&mut self) {
        self.until_search = 0.;
    }

    /// Search when due, then advance the selected clip. On error the controller
    /// retains its previous state. The caller applies the returned root motion.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f64,
        query: &MotionFeatures,
        index: &MotionIndex<'_>,
        clips: &HashMap<u32, AnimationClip>,
        skeleton: &Skeleton,
        root: usize,
        settings: MotionMatchingSettings,
    ) -> Result<(Vec<Transform>, RootMotion), AnimationError> {
        self.step_with_search_permission(dt, query, index, clips, skeleton, root, settings, true)
    }

    /// Defer a due search when the crowd budget is exhausted. Playback and
    /// root motion continue. An uninitialized controller always searches.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_search_permission(
        &mut self,
        dt: f64,
        query: &MotionFeatures,
        index: &MotionIndex<'_>,
        clips: &HashMap<u32, AnimationClip>,
        skeleton: &Skeleton,
        root: usize,
        settings: MotionMatchingSettings,
        allow_search: bool,
    ) -> Result<(Vec<Transform>, RootMotion), AnimationError> {
        if !dt.is_finite() || dt < 0. || !settings.valid() {
            return Err(AnimationError::Clip);
        }
        if self.player.active_clip().is_some() && (self.until_search > 0. || !allow_search) {
            let active = self.player.active_clip().ok_or(AnimationError::Clip)?;
            let clip = clips.get(&active).ok_or(AnimationError::Clip)?;
            let outgoing =
                self.player.outgoing_clip().map(|id| clips.get(&id).ok_or(AnimationError::Clip)).transpose()?;
            let result = self.player.advance_with_source(dt, clip, outgoing, skeleton, root)?;
            self.until_search -= dt;
            return Ok(result);
        }
        let mut player = self.player.clone();
        let mut until_search = self.until_search;
        let mut next_stats = self.last_search_stats;
        if player.active_clip().is_none() || until_search <= 0. {
            let exclusion = player.temporal_exclusion(settings.exclusion_radius)?;
            let excluded = |i: usize| exclusion.is_some_and(|e| e.excludes(&index.frames()[i]));
            let current = player.playback_position().and_then(|(clip, time)| {
                let duration = player.loop_duration();
                index.nearest_frame(clip, time, duration)
            });
            let (selected, stats) = match current {
                Some(i) => {
                    let (selected, stats) = index.search_stable_with_stats(
                        query,
                        settings.weights,
                        i,
                        settings.min_relative_improvement,
                        excluded,
                    )?;
                    (Some(selected), stats)
                }
                None => index.search_with_stats(query, settings.weights, excluded)?,
            };
            let selected = selected.ok_or(AnimationError::Clip)?;
            next_stats = Some(stats);
            if current != Some(selected.frame_index) {
                let clip = clips.get(&selected.clip).ok_or(AnimationError::Clip)?;
                if let Some(active) = player.active_clip() {
                    let outgoing = clips.get(&active).ok_or(AnimationError::Clip)?;
                    player.select_live_blended(
                        selected,
                        clip,
                        settings.playback,
                        settings.blend_seconds,
                        outgoing,
                        skeleton,
                        root,
                    )?;
                } else {
                    player.select(selected, clip, settings.playback)?;
                }
            }
            // Preserve the search cadence across variable frame times. At most
            // one search runs per step even when several intervals elapsed.
            let remainder = until_search.rem_euclid(settings.search_interval);
            until_search = if remainder == 0. { settings.search_interval } else { remainder };
        }
        let active = player.active_clip().ok_or(AnimationError::Clip)?;
        let clip = clips.get(&active).ok_or(AnimationError::Clip)?;
        let outgoing = player.outgoing_clip().map(|id| clips.get(&id).ok_or(AnimationError::Clip)).transpose()?;
        let result = player.advance_with_source(dt, clip, outgoing, skeleton, root)?;
        self.player = player;
        self.until_search = until_search - dt;
        self.last_search_stats = next_stats;
        Ok(result)
    }
}

/// Shared round-robin budget for due motion searches.
/// Initial playback still requires a search when no clip has been selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionSearchBudget {
    pub max_searches: usize,
    cursor: Option<u64>,
}

impl MotionSearchBudget {
    pub fn new(max_searches: usize) -> Self {
        Self { max_searches, cursor: None }
    }

    /// Select due character IDs. IDs must be unique within a frame.
    /// The output is sorted for inexpensive membership checks. Returns false
    /// if the bounded selection buffer cannot grow; no searches are selected.
    pub fn select_into<'a>(
        &mut self,
        characters: impl IntoIterator<Item = (u64, &'a MotionMatchingController)>,
        output: &mut Vec<u64>,
    ) -> bool {
        output.clear();
        if self.max_searches == 0 {
            return true;
        }
        let order = |id: u64| self.cursor.map_or((false, id), |cursor| (id <= cursor, id));
        let mut bounded = BinaryHeap::new();
        for (id, controller) in characters {
            if !controller.search_due() {
                continue;
            }
            let candidate = order(id);
            if bounded.len() < self.max_searches {
                if bounded.len() == bounded.capacity() && bounded.try_reserve(1).is_err() {
                    return false;
                }
                bounded.push(candidate);
            } else if bounded.peek().is_some_and(|worst| candidate < *worst) {
                *bounded.peek_mut().expect("nonempty bounded search selection") = candidate;
            }
        }
        let ordered = bounded.into_sorted_vec();
        if output.try_reserve(ordered.len()).is_err() {
            return false;
        }
        if let Some(&(_, last)) = ordered.last() {
            self.cursor = Some(last);
        }
        output.extend(ordered.into_iter().map(|(_, id)| id));
        output.sort_unstable();
        true
    }
}

/// ECS component for characters sharing a motion library and skeleton.
pub struct MotionMatchingCharacter {
    pub controller: MotionMatchingController,
    pub query: MotionFeatures,
    pub settings: MotionMatchingSettings,
    pub root: usize,
    pub pose: Vec<Transform>,
    pub model_matrices: Vec<glam::Mat4>,
    pub skin_palette: Vec<glam::Mat4>,
    /// Motion produced by the latest step. Consume before the next step.
    pub root_motion: RootMotion,
    pub error: Option<String>,
}

impl MotionMatchingCharacter {
    fn clear_render_outputs(&mut self) {
        self.pose.clear();
        self.model_matrices.clear();
        self.skin_palette.clear();
        self.root_motion = RootMotion::NONE;
    }

    /// Build a skin palette from the latest evaluated pose for rendering.
    pub fn update_skin_palette(&mut self, skeleton: &Skeleton, binding: &SkinBinding) -> Result<(), AnimationError> {
        let result = binding.palette_from_models_into(skeleton, &self.model_matrices, &mut self.skin_palette);
        if result.is_err() {
            self.skin_palette.clear();
        }
        result
    }

    pub fn new(query: MotionFeatures, settings: MotionMatchingSettings, root: usize) -> Self {
        Self {
            controller: MotionMatchingController::default(),
            query,
            settings,
            root,
            pose: Vec::new(),
            model_matrices: Vec::new(),
            skin_palette: Vec::new(),
            root_motion: RootMotion::NONE,
            error: None,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MotionMatchingResults {
    pub advanced: usize,
    pub waiting_for_initial_search: usize,
    pub failed: usize,
}

/// Resolve the latest motion against the world and synchronize the motor.
/// A rejected move retains the delta for retry. A successful move consumes it.
pub fn apply_motion_matching_root(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    resolve: impl FnOnce(gv_ecs::Entity, glam::Vec3, glam::Vec3) -> Option<(glam::Vec3, bool)>,
) -> Result<(), crate::root_motion::ApplyError> {
    let motion =
        world.get::<MotionMatchingCharacter>(entity).ok_or(crate::root_motion::ApplyError::Rejected)?.root_motion;
    crate::root_motion::apply_with_resolver(world, entity, motion, resolve)?;
    world.get_mut::<MotionMatchingCharacter>(entity).unwrap().root_motion = RootMotion::NONE;
    Ok(())
}

/// Advance a group using one shared index and clip library. Build the index
/// once when loading the database and reuse it across frames.
#[allow(clippy::too_many_arguments)]
pub fn step_motion_matching(
    world: &mut gv_ecs::World,
    dt: f64,
    index: &MotionIndex<'_>,
    clips: &HashMap<u32, AnimationClip>,
    skeleton: &Skeleton,
    budget: &mut MotionSearchBudget,
    selected: &mut Vec<u64>,
) -> Result<MotionMatchingResults, AnimationError> {
    if !dt.is_finite() || dt < 0. {
        return Err(AnimationError::Clip);
    }
    if !budget.select_into(
        world.components::<MotionMatchingCharacter>().map(|(entity, character)| (entity.0, &character.controller)),
        selected,
    ) {
        return Err(AnimationError::Clip);
    }
    let mut results = MotionMatchingResults::default();
    for (entity, character) in world.components_mut::<MotionMatchingCharacter>() {
        let allowed = selected.binary_search(&entity.0).is_ok();
        character.root_motion = RootMotion::NONE;
        if !allowed && character.controller.playback_position().is_none() {
            character.clear_render_outputs();
            results.waiting_for_initial_search += 1;
            continue;
        }
        match character.controller.step_with_search_permission(
            dt,
            &character.query,
            index,
            clips,
            skeleton,
            character.root,
            character.settings,
            allowed,
        ) {
            Ok((pose, motion)) => {
                character.pose = pose;
                match skeleton.model_matrices_into(&character.pose, &mut character.model_matrices) {
                    Ok(()) => {
                        character.skin_palette.clear();
                        character.root_motion = motion;
                        character.error = None;
                        results.advanced += 1;
                    }
                    Err(error) => {
                        character.clear_render_outputs();
                        character.error = Some(error.to_string());
                        results.failed += 1;
                    }
                }
            }
            Err(error) => {
                character.clear_render_outputs();
                character.error = Some(error.to_string());
                results.failed += 1;
            }
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gv_animation::{
        motion_matching::{MotionDatabase, MotionFrame},
        Joint,
    };

    #[test]
    fn root_motion_is_consumed_only_after_resolution() {
        let query = MotionFeatures {
            trajectory: [glam::Vec2::ZERO; 3],
            foot_positions: [glam::Vec3::ZERO; 2],
            foot_velocities: [glam::Vec3::ZERO; 2],
        };
        let settings = MotionMatchingSettings {
            search_interval: 1.,
            exclusion_radius: 0.,
            min_relative_improvement: 0.,
            blend_seconds: 0.,
            weights: FeatureWeights::default(),
            playback: Playback::Loop,
        };
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let mut character = MotionMatchingCharacter::new(query, settings, 0);
        character.root_motion.translation = glam::Vec3::X;
        world.insert(entity, character);
        assert!(apply_motion_matching_root(&mut world, entity, |_, _, _| None).is_err());
        assert_eq!(world.get::<MotionMatchingCharacter>(entity).unwrap().root_motion.translation, glam::Vec3::X);
        apply_motion_matching_root(&mut world, entity, |_, _, to| Some((to, true))).unwrap();
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, glam::Vec3::X);
        assert_eq!(world.get::<MotionMatchingCharacter>(entity).unwrap().root_motion.translation, glam::Vec3::ZERO);
    }

    #[test]
    fn ecs_search_budget_initializes_crowd_over_multiple_frames() {
        let query = MotionFeatures {
            trajectory: [glam::Vec2::ZERO; 3],
            foot_positions: [glam::Vec3::ZERO; 2],
            foot_velocities: [glam::Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![MotionFrame { clip: 1, seconds: 0., features: query }]).unwrap();
        let index = db.index();
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clips = HashMap::from([(1, AnimationClip::new(1., vec![vec![]]).unwrap())]);
        let settings = MotionMatchingSettings {
            search_interval: 1.,
            exclusion_radius: 0.,
            min_relative_improvement: 0.,
            blend_seconds: 0.,
            weights: FeatureWeights::default(),
            playback: Playback::Loop,
        };
        let mut world = gv_ecs::World::new();
        for _ in 0..3 {
            let entity = world.spawn();
            world.insert(entity, MotionMatchingCharacter::new(query, settings, 0));
        }
        let mut budget = MotionSearchBudget::new(1);
        let mut selected = Vec::new();
        for expected in 1..=3 {
            let result =
                step_motion_matching(&mut world, 0.1, &index, &clips, &skeleton, &mut budget, &mut selected).unwrap();
            assert_eq!(result.advanced, expected);
            assert_eq!(result.waiting_for_initial_search, 3 - expected);
            assert_eq!(result.failed, 0);
            for (_, character) in world.components::<MotionMatchingCharacter>() {
                if !character.pose.is_empty() {
                    assert_eq!(character.model_matrices.len(), skeleton.joints().len());
                } else {
                    assert!(character.model_matrices.is_empty());
                }
            }
        }
        assert!(
            step_motion_matching(&mut world, f64::NAN, &index, &clips, &skeleton, &mut budget, &mut selected).is_err()
        );
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        for (_, character) in world.components_mut::<MotionMatchingCharacter>() {
            character.update_skin_palette(&skeleton, &binding).unwrap();
            assert_eq!(character.skin_palette.len(), 1);
        }
    }

    #[test]
    fn shared_search_budget_rotates_and_handles_zero_capacity() {
        let controllers = [
            MotionMatchingController::default(),
            MotionMatchingController::default(),
            MotionMatchingController::default(),
        ];
        let mut budget = MotionSearchBudget::new(1);
        let mut selected = Vec::new();
        for expected in [10, 20, 30, 10] {
            budget.select_into([(30, &controllers[2]), (10, &controllers[0]), (20, &controllers[1])], &mut selected);
            assert_eq!(selected, [expected]);
        }
        budget.max_searches = 0;
        budget.select_into([(10, &controllers[0])], &mut selected);
        assert!(selected.is_empty());
        budget.max_searches = 2;
        budget.select_into([(30, &controllers[2]), (10, &controllers[0]), (20, &controllers[1])], &mut selected);
        assert_eq!(selected, [20, 30]);
    }

    #[test]
    fn search_cadence_preserves_frame_overrun() {
        let features = MotionFeatures {
            trajectory: [glam::Vec2::ZERO; 3],
            foot_positions: [glam::Vec3::ZERO; 2],
            foot_velocities: [glam::Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![MotionFrame { clip: 1, seconds: 0., features }]).unwrap();
        let index = db.index();
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clips = HashMap::from([(1, AnimationClip::new(1., vec![vec![]]).unwrap())]);
        let settings = MotionMatchingSettings {
            search_interval: 0.1,
            exclusion_radius: 0.1,
            min_relative_improvement: 0.1,
            blend_seconds: 0.,
            weights: FeatureWeights::default(),
            playback: Playback::Loop,
        };
        let mut controller = MotionMatchingController::default();
        controller.step(0.16, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        assert!((controller.until_search + 0.06).abs() < 1e-9);
        assert_eq!(controller.last_search_stats().unwrap().scored_frames, 1);
        controller.request_search();
        assert!(controller.search_due());
        let stats = controller.last_search_stats();
        let before = controller.playback_position().unwrap().1;
        controller.step_with_search_permission(0.01, &features, &index, &clips, &skeleton, 0, settings, false).unwrap();
        assert!(controller.search_due());
        assert!(controller.playback_position().unwrap().1 > before);
        assert_eq!(controller.last_search_stats(), stats);
        controller.step(0., &features, &index, &clips, &skeleton, 0, settings).unwrap();
        controller.reset();
        controller.step_with_search_permission(0., &features, &index, &clips, &skeleton, 0, settings, false).unwrap();
        assert!(controller.playback_position().is_some());
        controller.reset();
        controller.step(0.16, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        controller.step(0.01, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        assert!((controller.until_search - 0.03).abs() < 1e-9);
        controller.step(0.04, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        controller.step(0.01, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        assert!((controller.until_search - 0.08).abs() < 1e-9);
    }

    #[test]
    fn reset_discards_playback_and_search_schedule() {
        let features = MotionFeatures {
            trajectory: [glam::Vec2::ZERO; 3],
            foot_positions: [glam::Vec3::ZERO; 2],
            foot_velocities: [glam::Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![MotionFrame { clip: 1, seconds: 0., features }]).unwrap();
        let index = db.index();
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clips = HashMap::from([(1, AnimationClip::new(1., vec![vec![]]).unwrap())]);
        let settings = MotionMatchingSettings {
            search_interval: 1.,
            exclusion_radius: 0.1,
            min_relative_improvement: 0.1,
            blend_seconds: 0.1,
            weights: FeatureWeights::default(),
            playback: Playback::Loop,
        };
        let mut controller = MotionMatchingController::default();
        controller.step(0.1, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        controller.request_search();
        assert!(controller.playback_position().is_some());
        assert_eq!(controller.until_search, 0.);
        controller.reset();
        assert!(controller.playback_position().is_none());
        assert_eq!(controller.until_search, 0.);
        controller.step(0.1, &features, &index, &clips, &skeleton, 0, settings).unwrap();
    }

    #[test]
    fn controller_switches_clips_and_blends_without_a_seek_jump() {
        use gv_animation::Keyframe;
        let features = |x| MotionFeatures {
            trajectory: [glam::Vec2::splat(x); 3],
            foot_positions: [glam::Vec3::ZERO; 2],
            foot_velocities: [glam::Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![
            MotionFrame { clip: 1, seconds: 0., features: features(0.) },
            MotionFrame { clip: 2, seconds: 0., features: features(2.) },
        ])
        .unwrap();
        let index = db.index();
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "hand".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let clip = |height: f32| {
            AnimationClip::new(
                1.,
                vec![
                    vec![],
                    vec![Keyframe {
                        time: 0.,
                        local: Transform { translation: glam::Vec3::Y * height, ..Transform::IDENTITY },
                    }],
                ],
            )
            .unwrap()
        };
        let clips = HashMap::from([(1, clip(0.)), (2, clip(2.))]);
        let settings = MotionMatchingSettings {
            search_interval: 0.1,
            exclusion_radius: 0.05,
            min_relative_improvement: 0.1,
            blend_seconds: 1.,
            weights: FeatureWeights::default(),
            playback: Playback::Loop,
        };
        let mut controller = MotionMatchingController::default();
        controller.step(0.1, &features(0.), &index, &clips, &skeleton, 0, settings).unwrap();
        let (pose, _) = controller.step(0.5, &features(2.), &index, &clips, &skeleton, 0, settings).unwrap();
        assert_eq!(controller.playback_position().unwrap().0, 2);
        assert!((pose[1].translation.y - 1.).abs() < 1e-5);
        let (pose, _) = controller.step(0.5, &features(2.), &index, &clips, &skeleton, 0, settings).unwrap();
        assert!((pose[1].translation.y - 2.).abs() < 1e-5);
    }

    #[test]
    fn controller_selects_and_preserves_state_on_missing_assets() {
        let features = MotionFeatures {
            trajectory: [glam::Vec2::ZERO; 3],
            foot_positions: [glam::Vec3::ZERO; 2],
            foot_velocities: [glam::Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![MotionFrame { clip: 7, seconds: 0., features }]).unwrap();
        let index = db.index();
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let settings = MotionMatchingSettings {
            search_interval: 0.2,
            exclusion_radius: 0.1,
            min_relative_improvement: 0.1,
            blend_seconds: 0.1,
            weights: FeatureWeights::default(),
            playback: Playback::Loop,
        };
        let mut clips = HashMap::new();
        let mut controller = MotionMatchingController::default();
        assert!(controller.step(0.1, &features, &index, &clips, &skeleton, 0, settings).is_err());
        assert!(controller.playback_position().is_none());
        clips.insert(7, AnimationClip::new(1., vec![vec![]]).unwrap());
        let (pose, _) = controller.step(0.1, &features, &index, &clips, &skeleton, 0, settings).unwrap();
        assert_eq!(pose.len(), 1);
        let before = controller.playback_position();
        assert!(controller.step(f64::NAN, &features, &index, &clips, &skeleton, 0, settings).is_err());
        assert_eq!(controller.playback_position(), before);
        clips.remove(&7);
        assert!(controller.step(0.05, &features, &index, &clips, &skeleton, 0, settings).is_err());
        assert_eq!(controller.playback_position(), before);
    }
}
