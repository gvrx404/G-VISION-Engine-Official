//! Root-relative locomotion features and deterministic motion matching.
use crate::{
    blend_poses, player::PlaybackClock, AnimationClip, AnimationError, Playback, RootMotion, Skeleton, Transform,
};
use glam::{Quat, Vec2, Vec3};

/// Three future root positions in the horizontal plane and two foot samples.
#[derive(Debug, Clone, Copy)]
pub struct MotionFeatures {
    pub trajectory: [Vec2; 3],
    pub foot_positions: [Vec3; 2],
    pub foot_velocities: [Vec3; 2],
}

impl MotionFeatures {
    fn from_components(values: [f32; 18]) -> Self {
        Self {
            trajectory: std::array::from_fn(|i| Vec2::new(values[i * 2], values[i * 2 + 1])),
            foot_positions: std::array::from_fn(|i| Vec3::from_slice(&values[6 + i * 3..9 + i * 3])),
            foot_velocities: std::array::from_fn(|i| Vec3::from_slice(&values[12 + i * 3..15 + i * 3])),
        }
    }

    fn components(&self) -> [f32; 18] {
        let mut result = [0.; 18];
        for (i, point) in self.trajectory.iter().enumerate() {
            result[i * 2..i * 2 + 2].copy_from_slice(&point.to_array());
        }
        for (i, point) in self.foot_positions.iter().chain(&self.foot_velocities).enumerate() {
            result[6 + i * 3..9 + i * 3].copy_from_slice(&point.to_array());
        }
        result
    }

    // Search only needs the split axis for its branch bound.
    fn component(&self, axis: usize) -> f32 {
        match axis {
            0..=5 => self.trajectory[axis / 2][axis % 2],
            6..=11 => self.foot_positions[(axis - 6) / 3][(axis - 6) % 3],
            12..=17 => self.foot_velocities[(axis - 12) / 3][(axis - 12) % 3],
            _ => unreachable!("motion feature axis"),
        }
    }

    /// Convert world-space samples into the root's coordinate system.
    /// Trajectory entries contain local X and Z. Foot velocities are world
    /// velocities rotated into root space, in meters per second.
    pub fn from_world(
        root: Vec3,
        rotation: Quat,
        future_roots: [Vec3; 3],
        feet: [Vec3; 2],
        velocities: [Vec3; 2],
    ) -> Result<Self, AnimationError> {
        if !root.is_finite()
            || !rotation.is_finite()
            || !rotation.is_normalized()
            || future_roots.iter().chain(&feet).chain(&velocities).any(|v| !v.is_finite())
        {
            return Err(AnimationError::Transform);
        }
        let inverse = rotation.conjugate();
        let result = Self {
            trajectory: future_roots.map(|p| {
                let local = inverse * (p - root);
                Vec2::new(local.x, local.z)
            }),
            foot_positions: feet.map(|p| inverse * (p - root)),
            foot_velocities: velocities.map(|v| inverse * v),
        };
        result.valid().then_some(result).ok_or(AnimationError::Transform)
    }

    fn valid(&self) -> bool {
        self.trajectory.iter().all(|v| v.is_finite())
            && self.foot_positions.iter().chain(&self.foot_velocities).all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FeatureWeights {
    pub trajectory: f32,
    pub foot_position: f32,
    pub foot_velocity: f32,
}

impl Default for FeatureWeights {
    fn default() -> Self {
        Self { trajectory: 1., foot_position: 1., foot_velocity: 1. }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MotionFrame {
    pub clip: u32,
    pub seconds: f32,
    pub features: MotionFeatures,
}

/// Joint indices, sample rate and trajectory horizons in seconds.
#[derive(Clone, Copy)]
pub struct MotionBakeSettings {
    pub root: usize,
    pub feet: [usize; 2],
    pub sample_hz: f32,
    pub horizons: [f32; 3],
    pub playback: Playback,
}

// Evaluate only the joint's ancestor chain when baking foot positions.
fn sample_joint_position(
    clip: &AnimationClip,
    skeleton: &Skeleton,
    joint: usize,
    time: f32,
) -> Result<Vec3, AnimationError> {
    let mut point = Vec3::ZERO;
    let mut current = Some(joint);
    while let Some(index) = current {
        let local = clip.sample_joint(skeleton, index, time)?;
        point = local.matrix().transform_point3(point);
        if !point.is_finite() {
            return Err(AnimationError::Transform);
        }
        current = skeleton.joints()[index].parent;
    }
    Ok(point)
}

/// Bake root-relative features from a clip at a fixed sampling rate.
/// Foot velocities use finite differences in model space. Trajectory horizons
/// follow the supplied playback mode.
pub fn bake_clip(
    clip_id: u32,
    clip: &AnimationClip,
    skeleton: &Skeleton,
    settings: MotionBakeSettings,
) -> Result<Vec<MotionFrame>, AnimationError> {
    let MotionBakeSettings { root, feet, sample_hz, horizons, playback } = settings;
    if skeleton.joints().get(root).is_none_or(|joint| joint.parent.is_some())
        || feet[0] == feet[1]
        || feet.iter().any(|&foot| foot >= skeleton.joints().len())
        || !sample_hz.is_finite()
        || !(0.1..=240.).contains(&sample_hz)
        || horizons.iter().any(|v| !v.is_finite() || *v <= 0.)
        || horizons.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(AnimationError::Clip);
    }
    let duration = f64::from(clip.duration());
    let count = (duration * f64::from(sample_hz)).ceil();
    if !count.is_finite() || count > 100_000. || count < 1. {
        return Err(AnimationError::Clip);
    }
    let mut frames = Vec::with_capacity(count as usize);
    let foot_positions = |time: f64| -> Result<[Vec3; 2], AnimationError> {
        Ok([
            sample_joint_position(clip, skeleton, feet[0], time as f32)?,
            sample_joint_position(clip, skeleton, feet[1], time as f32)?,
        ])
    };
    for i in 0..count as usize {
        let time = (i as f64 / f64::from(sample_hz)).min(duration);
        let root_pose = clip.sample_joint(skeleton, root, time as f32)?;
        let inverse = root_pose.rotation.conjugate();
        let positions = foot_positions(time)?;
        let before = (time - 1. / f64::from(sample_hz)).max(0.);
        let after = (time + 1. / f64::from(sample_hz)).min(duration);
        let a = foot_positions(before)?;
        let b = foot_positions(after)?;
        let velocities = [0, 1].map(|foot| inverse * ((b[foot] - a[foot]) / (after - before) as f32));
        let mut trajectory = [Vec2::ZERO; 3];
        for (point, horizon) in trajectory.iter_mut().zip(horizons) {
            let motion = clip.root_motion_precise(skeleton, root, time, time + f64::from(horizon), playback)?;
            *point = Vec2::new(motion.translation.x, motion.translation.z);
        }
        let features = MotionFeatures {
            trajectory,
            foot_positions: positions.map(|p| inverse * (p - root_pose.translation)),
            foot_velocities: velocities,
        };
        if !features.valid() {
            return Err(AnimationError::Transform);
        }
        frames.push(MotionFrame { clip: clip_id, seconds: time as f32, features });
    }
    Ok(frames)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionMatch {
    pub frame_index: usize,
    pub clip: u32,
    pub seconds: f32,
    pub cost: f64,
}

/// Suppress frames near the current playback time in the same clip.
/// An optional duration measures distance across a looping clip's boundary.
#[derive(Debug, Clone, Copy)]
pub struct TemporalExclusion {
    clip: u32,
    seconds: f64,
    radius: f64,
    duration: Option<f64>,
}

impl TemporalExclusion {
    pub fn new(clip: u32, seconds: f32, radius: f32, loop_duration: Option<f32>) -> Result<Self, AnimationError> {
        if !seconds.is_finite()
            || seconds < 0.
            || !radius.is_finite()
            || radius < 0.
            || loop_duration.is_some_and(|d| !d.is_finite() || d <= 0. || seconds > d)
        {
            return Err(AnimationError::Clip);
        }
        Ok(Self { clip, seconds: seconds.into(), radius: radius.into(), duration: loop_duration.map(f64::from) })
    }

    pub fn excludes(&self, frame: &MotionFrame) -> bool {
        if frame.clip != self.clip {
            return false;
        }
        let mut distance = (f64::from(frame.seconds) - self.seconds).abs();
        if let Some(duration) = self.duration {
            distance = distance.rem_euclid(duration);
            distance = distance.min(duration - distance);
        }
        distance <= self.radius
    }
}

pub struct MotionDatabase {
    frames: Vec<MotionFrame>,
}

struct SearchNode {
    frame: usize,
    axis: usize,
    left: Option<Box<SearchNode>>,
    right: Option<Box<SearchNode>>,
}

/// Per-query counters for measuring motion matching search cost.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MotionSearchStats {
    pub visited_nodes: usize,
    pub scored_frames: usize,
    pub pruned_branches: usize,
}

/// Balanced search tree borrowing the database. Weights may change per query.
pub struct MotionIndex<'a> {
    database: &'a MotionDatabase,
    root: Option<Box<SearchNode>>,
    by_clip: std::collections::HashMap<u32, Vec<usize>>,
}

fn feature_cost(a: &[f32; 18], b: &MotionFeatures, weights: FeatureWeights) -> f64 {
    let b = b.components();
    let group = |start: usize| (start..start + 6).map(|i| (f64::from(a[i]) - f64::from(b[i])).powi(2)).sum::<f64>();
    group(0) * f64::from(weights.trajectory)
        + group(6) * f64::from(weights.foot_position)
        + group(12) * f64::from(weights.foot_velocity)
}

impl MotionIndex<'_> {
    pub fn frames(&self) -> &[MotionFrame] {
        self.database.frames()
    }

    /// Find the closest sampled time in a clip. Looping considers the wrap
    /// boundary when a duration is supplied. Ties prefer the lower frame index.
    pub fn nearest_frame(&self, clip: u32, seconds: f32, loop_duration: Option<f32>) -> Option<usize> {
        if !seconds.is_finite()
            || seconds < 0.
            || loop_duration.is_some_and(|d| !d.is_finite() || d <= 0. || seconds > d)
        {
            return None;
        }
        let indices = self.by_clip.get(&clip)?;
        if loop_duration.is_some_and(|d| self.database.frames[*indices.last().unwrap()].seconds > d) {
            return None;
        }
        let split = indices.partition_point(|&i| self.database.frames[i].seconds < seconds);
        let distance = |i: usize| {
            let delta = (f64::from(self.database.frames[i].seconds) - f64::from(seconds)).abs();
            loop_duration.map_or(delta, |d| {
                let d = f64::from(d);
                delta.min((d - delta).abs())
            })
        };
        let before = split.checked_sub(1).map(|i| {
            let time = self.database.frames[indices[i]].seconds;
            let first = indices.partition_point(|&j| self.database.frames[j].seconds < time);
            indices[first]
        });
        let after = indices.get(split).copied();
        let wrap_first = loop_duration.and_then(|_| indices.first().copied());
        let wrap_last = loop_duration.map(|_| {
            let time = self.database.frames[*indices.last().unwrap()].seconds;
            let first = indices.partition_point(|&i| self.database.frames[i].seconds < time);
            indices[first]
        });
        [before, after, wrap_first, wrap_last]
            .into_iter()
            .flatten()
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)).then(a.cmp(&b)))
    }

    /// Keep the current frame unless a candidate improves its cost by the
    /// requested fraction. Exclusion applies to candidates, and the current
    /// frame remains available as a fallback.
    pub fn search_stable(
        &self,
        query: &MotionFeatures,
        weights: FeatureWeights,
        current: usize,
        min_relative_improvement: f32,
        excluded: impl Fn(usize) -> bool,
    ) -> Result<MotionMatch, AnimationError> {
        self.search_stable_with_stats(query, weights, current, min_relative_improvement, excluded)
            .map(|(result, _)| result)
    }

    pub fn search_stable_with_stats(
        &self,
        query: &MotionFeatures,
        weights: FeatureWeights,
        current: usize,
        min_relative_improvement: f32,
        excluded: impl Fn(usize) -> bool,
    ) -> Result<(MotionMatch, MotionSearchStats), AnimationError> {
        if !(0. ..=1.).contains(&min_relative_improvement) {
            return Err(AnimationError::Weight);
        }
        let frame = self.database.frames.get(current).ok_or(AnimationError::Clip)?;
        let (candidate, stats) = self.search_with_stats(query, weights, excluded)?;
        let cost = feature_cost(&query.components(), &frame.features, weights);
        let current = MotionMatch { frame_index: current, clip: frame.clip, seconds: frame.seconds, cost };
        let selected = match candidate {
            Some(best) if best.cost < cost && best.cost <= cost * (1. - f64::from(min_relative_improvement)) => best,
            _ => current,
        };
        Ok((selected, stats))
    }

    pub fn search(
        &self,
        query: &MotionFeatures,
        weights: FeatureWeights,
        excluded: impl Fn(usize) -> bool,
    ) -> Result<Option<MotionMatch>, AnimationError> {
        self.search_with_stats(query, weights, excluded).map(|(result, _)| result)
    }

    /// Find up to `limit` candidates in ascending cost order. Equal costs
    /// follow database order. With `distinct_clips`, return at most one frame
    /// per clip. Invalid input clears the output.
    pub fn search_candidates_into(
        &self,
        query: &MotionFeatures,
        weights: FeatureWeights,
        limit: usize,
        distinct_clips: bool,
        excluded: impl Fn(usize) -> bool,
        output: &mut Vec<MotionMatch>,
    ) -> Result<(), AnimationError> {
        output.clear();
        if !query.valid()
            || [weights.trajectory, weights.foot_position, weights.foot_velocity]
                .iter()
                .any(|w| !w.is_finite() || *w < 0.)
        {
            return Err(AnimationError::Weight);
        }
        if limit == 0 {
            return Ok(());
        }
        output
            .try_reserve(limit.min(self.database.frames.len()).saturating_sub(output.len()))
            .map_err(|_| AnimationError::Clip)?;
        #[allow(clippy::too_many_arguments)]
        fn visit(
            node: &SearchNode,
            frames: &[MotionFrame],
            query: &[f32; 18],
            weights: FeatureWeights,
            limit: usize,
            distinct: bool,
            excluded: &impl Fn(usize) -> bool,
            output: &mut Vec<MotionMatch>,
        ) {
            let frame = &frames[node.frame];
            if !excluded(node.frame) {
                let cost = feature_cost(query, &frame.features, weights);
                let candidate = MotionMatch { frame_index: node.frame, clip: frame.clip, seconds: frame.seconds, cost };
                let order = |a: &MotionMatch, b: &MotionMatch| {
                    a.cost.total_cmp(&b.cost).then(a.frame_index.cmp(&b.frame_index))
                };
                let existing = distinct.then(|| output.iter().position(|m| m.clip == frame.clip)).flatten();
                if let Some(i) = existing {
                    if order(&candidate, &output[i]).is_lt() {
                        output.remove(i);
                    } else {
                        return visit_children(node, frames, query, weights, limit, distinct, excluded, output);
                    }
                }
                let position = output.partition_point(|m| order(m, &candidate).is_lt());
                if position < limit {
                    output.insert(position, candidate);
                    if output.len() > limit {
                        output.pop();
                    }
                }
            }
            visit_children(node, frames, query, weights, limit, distinct, excluded, output);
        }
        #[allow(clippy::too_many_arguments)]
        fn visit_children(
            node: &SearchNode,
            frames: &[MotionFrame],
            query: &[f32; 18],
            weights: FeatureWeights,
            limit: usize,
            distinct: bool,
            excluded: &impl Fn(usize) -> bool,
            output: &mut Vec<MotionMatch>,
        ) {
            let difference = f64::from(query[node.axis]) - f64::from(frames[node.frame].features.component(node.axis));
            let weight = match node.axis / 6 {
                0 => weights.trajectory,
                1 => weights.foot_position,
                _ => weights.foot_velocity,
            };
            let (near, far) = if difference < 0. { (&node.left, &node.right) } else { (&node.right, &node.left) };
            if let Some(near) = near.as_deref() {
                visit(near, frames, query, weights, limit, distinct, excluded, output);
            }
            let bound = difference * difference * f64::from(weight);
            let can_improve =
                output.len() < limit || output.last().is_none_or(|m| bound <= m.cost + m.cost.abs() * 1e-12);
            if can_improve {
                if let Some(far) = far.as_deref() {
                    visit(far, frames, query, weights, limit, distinct, excluded, output);
                }
            }
        }
        if let Some(root) = self.root.as_deref() {
            visit(root, &self.database.frames, &query.components(), weights, limit, distinct_clips, &excluded, output);
        }
        Ok(())
    }

    /// Search multiple character queries into reusable storage. Results retain
    /// input order. On invalid input the output is cleared.
    pub fn search_batch_into(
        &self,
        queries: &[(MotionFeatures, FeatureWeights)],
        output: &mut Vec<Option<MotionMatch>>,
        excluded: impl Fn(usize, usize) -> bool,
    ) -> Result<MotionSearchStats, AnimationError> {
        output.try_reserve(queries.len().saturating_sub(output.len())).map_err(|_| AnimationError::Clip)?;
        output.clear();
        let mut total = MotionSearchStats::default();
        for (query_index, (query, weights)) in queries.iter().enumerate() {
            let result = self.search_with_stats(query, *weights, |frame| excluded(query_index, frame));
            let (matched, stats) = match result {
                Ok(result) => result,
                Err(error) => {
                    output.clear();
                    return Err(error);
                }
            };
            output.push(matched);
            total.visited_nodes = total.visited_nodes.saturating_add(stats.visited_nodes);
            total.scored_frames = total.scored_frames.saturating_add(stats.scored_frames);
            total.pruned_branches = total.pruned_branches.saturating_add(stats.pruned_branches);
        }
        Ok(total)
    }

    /// Search with counters suitable for runtime profiling.
    pub fn search_with_stats(
        &self,
        query: &MotionFeatures,
        weights: FeatureWeights,
        excluded: impl Fn(usize) -> bool,
    ) -> Result<(Option<MotionMatch>, MotionSearchStats), AnimationError> {
        if !query.valid()
            || [weights.trajectory, weights.foot_position, weights.foot_velocity]
                .iter()
                .any(|w| !w.is_finite() || *w < 0.)
        {
            return Err(AnimationError::Weight);
        }
        fn visit(
            node: &SearchNode,
            frames: &[MotionFrame],
            components: &[f32; 18],
            weights: FeatureWeights,
            excluded: &impl Fn(usize) -> bool,
            best: &mut Option<MotionMatch>,
            stats: &mut MotionSearchStats,
        ) {
            stats.visited_nodes += 1;
            let frame = &frames[node.frame];
            if !excluded(node.frame) {
                stats.scored_frames += 1;
                let cost = feature_cost(components, &frame.features, weights);
                if best.is_none_or(|m| cost < m.cost || (cost == m.cost && node.frame < m.frame_index)) {
                    *best =
                        Some(MotionMatch { frame_index: node.frame, clip: frame.clip, seconds: frame.seconds, cost });
                }
            }
            let difference = f64::from(components[node.axis]) - f64::from(frame.features.component(node.axis));
            let weight = match node.axis / 6 {
                0 => weights.trajectory,
                1 => weights.foot_position,
                _ => weights.foot_velocity,
            };
            let (near, far) = if difference < 0. { (&node.left, &node.right) } else { (&node.right, &node.left) };
            if let Some(near) = near.as_deref() {
                visit(near, frames, components, weights, excluded, best, stats);
            }
            // Recheck the bound after visiting the near side.
            let bound = difference * difference * f64::from(weight);
            if best.is_none_or(|m| bound <= m.cost + m.cost.abs() * 1e-12) {
                if let Some(far) = far.as_deref() {
                    visit(far, frames, components, weights, excluded, best, stats);
                }
            } else if far.is_some() {
                stats.pruned_branches += 1;
            }
        }
        let mut best = None;
        let mut stats = MotionSearchStats::default();
        if let Some(root) = self.root.as_deref() {
            visit(root, &self.database.frames, &query.components(), weights, &excluded, &mut best, &mut stats);
        }
        Ok((best, stats))
    }
}

/// Playback state for a selected database frame. Selecting a frame seeks
/// without extracting motion across the discontinuity.
#[derive(Clone, Default)]
pub struct MotionMatchPlayer {
    active: Option<(u32, PlaybackClock)>,
    transition: Option<PoseTransition>,
}

#[derive(Clone)]
struct PoseTransition {
    source: Vec<Transform>,
    live: Option<(u32, PlaybackClock)>,
    elapsed: f64,
    duration: f64,
}

/// In-memory playback snapshot, including any active blend and its clocks.
/// Restore with the same clip and skeleton assets used when capturing it.
#[derive(Clone)]
pub struct MotionMatchCheckpoint {
    player: MotionMatchPlayer,
}

impl MotionMatchPlayer {
    pub fn checkpoint(&self) -> MotionMatchCheckpoint {
        MotionMatchCheckpoint { player: self.clone() }
    }

    pub fn restore(&mut self, checkpoint: &MotionMatchCheckpoint) {
        *self = checkpoint.player.clone();
    }

    /// The caller resolves `matched.clip` to the supplied clip.
    pub fn select(&mut self, matched: MotionMatch, clip: &AnimationClip, mode: Playback) -> Result<(), AnimationError> {
        let seconds = f64::from(matched.seconds);
        let duration = f64::from(clip.duration());
        if !seconds.is_finite() || seconds < 0. || seconds > duration {
            return Err(AnimationError::Clip);
        }
        let mut clock = PlaybackClock::new(duration, mode)?;
        clock.seek(seconds)?;
        self.active = Some((matched.clip, clock));
        self.transition = None;
        Ok(())
    }

    /// Blend from the currently displayed in-place pose to a new match.
    /// Interrupted blends use the current blended pose as their source.
    /// Root motion after selection comes from the target clip.
    #[allow(clippy::too_many_arguments)]
    pub fn select_blended(
        &mut self,
        matched: MotionMatch,
        clip: &AnimationClip,
        mode: Playback,
        duration: f64,
        outgoing_clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<(), AnimationError> {
        if !duration.is_finite() || duration < 0. {
            return Err(AnimationError::Clip);
        }
        if duration == 0. || self.active.is_none() {
            return self.select(matched, clip, mode);
        }
        let (_, clock) = self.active.as_ref().unwrap();
        let target = clock.sample_in_place(outgoing_clip, skeleton, root)?;
        let source = if let Some(transition) = &self.transition {
            blend_poses(
                &transition.source,
                &target,
                (transition.elapsed / transition.duration).clamp(0., 1.) as f32,
                None,
            )?
        } else {
            target
        };
        // Validate the target pose before replacing the active playback.
        let mut next = PlaybackClock::new(f64::from(clip.duration()), mode)?;
        if !matched.seconds.is_finite()
            || matched.seconds < 0.
            || f64::from(matched.seconds) > f64::from(clip.duration())
        {
            return Err(AnimationError::Clip);
        }
        next.seek(f64::from(matched.seconds))?;
        next.sample_in_place(clip, skeleton, root)?;
        self.active = Some((matched.clip, next));
        self.transition = Some(PoseTransition { source, live: None, elapsed: 0., duration });
        Ok(())
    }

    /// Advance the outgoing clip during the blend. Interrupted blends retain
    /// the displayed pose as a frozen source until the next selection.
    #[allow(clippy::too_many_arguments)]
    pub fn select_live_blended(
        &mut self,
        matched: MotionMatch,
        clip: &AnimationClip,
        mode: Playback,
        duration: f64,
        outgoing_clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<(), AnimationError> {
        let live = if self.transition.is_none() && duration > 0. { self.active.clone() } else { None };
        self.select_blended(matched, clip, mode, duration, outgoing_clip, skeleton, root)?;
        if let Some(transition) = &mut self.transition {
            transition.live = live;
        }
        Ok(())
    }

    pub fn outgoing_clip(&self) -> Option<u32> {
        self.transition.as_ref()?.live.as_ref().map(|(id, _)| *id)
    }

    /// Exclude frames near the active playback position during a new search.
    /// Looping clips measure distance across the wrap boundary.
    pub fn temporal_exclusion(&self, radius: f32) -> Result<Option<TemporalExclusion>, AnimationError> {
        if !radius.is_finite() || radius < 0. {
            return Err(AnimationError::Clip);
        }
        let Some((id, clock)) = &self.active else { return Ok(None) };
        let duration = clock.duration() as f32;
        let seconds = (clock.sample_time() as f32).min(duration);
        let looping = matches!(clock.mode(), Playback::Loop).then_some(duration);
        TemporalExclusion::new(*id, seconds, radius, looping).map(Some)
    }

    pub fn active_clip(&self) -> Option<u32> {
        self.active.as_ref().map(|(clip, _)| *clip)
    }

    /// Active clip and sampled time in seconds.
    pub fn playback_position(&self) -> Option<(u32, f32)> {
        self.active.as_ref().map(|(id, clock)| (*id, clock.sample_time() as f32))
    }

    /// Duration of the active clip when its current clock loops.
    pub fn loop_duration(&self) -> Option<f32> {
        let (_, clock) = self.active.as_ref()?;
        (clock.mode() == Playback::Loop).then_some(clock.duration() as f32)
    }

    /// Advance using the clip identified by `active_clip`. Return an in-place
    /// pose and root motion for this interval. Errors preserve playback time.
    pub fn advance(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<(Vec<Transform>, RootMotion), AnimationError> {
        self.advance_with_source(delta, clip, None, skeleton, root)
    }

    /// Supply the clip identified by `outgoing_clip` for a live transition.
    /// Root motion is blended at the fade interval midpoint.
    pub fn advance_with_source(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        outgoing: Option<&AnimationClip>,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<(Vec<Transform>, RootMotion), AnimationError> {
        let (_, clock) = self.active.as_mut().ok_or(AnimationError::Clip)?;
        let previous = clock.clone();
        let result = (|| {
            let mut motion = clock.advance_with_root_motion(delta, clip, skeleton, root)?;
            let mut pose = clock.sample_in_place(clip, skeleton, root)?;
            let mut live_update = None;
            if let Some(transition) = &self.transition {
                let weight = ((transition.elapsed + delta) / transition.duration).clamp(0., 1.) as f32;
                let source = if let Some((id, source_clock)) = &transition.live {
                    let outgoing = outgoing.ok_or(AnimationError::Clip)?;
                    let mut source_clock = source_clock.clone();
                    // Split at the blend boundary so the rest of a long step uses only target motion.
                    let blend_step = delta.min((transition.duration - transition.elapsed).max(0.));
                    let source_motion = source_clock.advance_with_root_motion(blend_step, outgoing, skeleton, root)?;
                    let mut target_clock = previous.clone();
                    let target_motion = target_clock.advance_with_root_motion(blend_step, clip, skeleton, root)?;
                    let tail = target_clock.advance_with_root_motion(delta - blend_step, clip, skeleton, root)?;
                    let source_pose = source_clock.sample_in_place(outgoing, skeleton, root)?;
                    let motion_weight =
                        ((transition.elapsed + blend_step * 0.5) / transition.duration).clamp(0., 1.) as f32;
                    let rotation = if source_motion.rotation.dot(target_motion.rotation) < 0. {
                        -target_motion.rotation
                    } else {
                        target_motion.rotation
                    };
                    motion = RootMotion {
                        translation: source_motion.translation.lerp(target_motion.translation, motion_weight),
                        rotation: source_motion.rotation.slerp(rotation, motion_weight).normalize(),
                    }
                    .compose(tail);
                    live_update = Some((*id, source_clock, source_pose.clone()));
                    source_pose
                } else {
                    // A frozen source contributes no root motion. Blend the
                    // target delta during the fade, then compose its full tail.
                    let blend_step = delta.min((transition.duration - transition.elapsed).max(0.));
                    let mut target_clock = previous.clone();
                    let target = target_clock.advance_with_root_motion(blend_step, clip, skeleton, root)?;
                    let tail = target_clock.advance_with_root_motion(delta - blend_step, clip, skeleton, root)?;
                    let weight = ((transition.elapsed + blend_step * 0.5) / transition.duration).clamp(0., 1.) as f32;
                    let rotation = if target.rotation.w < 0. { -target.rotation } else { target.rotation };
                    motion = RootMotion {
                        translation: target.translation * weight,
                        rotation: Quat::IDENTITY.slerp(rotation, weight).normalize(),
                    }
                    .then(tail)?;
                    transition.source.clone()
                };
                pose = blend_poses(&source, &pose, weight, None)?;
            }
            Ok((pose, motion, live_update))
        })();
        match result {
            Err(error) => {
                *clock = previous;
                Err(error)
            }
            Ok((pose, motion, live_update)) => {
                if let Some(transition) = &mut self.transition {
                    if let Some((id, clock, source)) = live_update {
                        transition.live = Some((id, clock));
                        transition.source = source;
                    }
                    transition.elapsed = (transition.elapsed + delta).min(transition.duration);
                    if transition.elapsed >= transition.duration {
                        self.transition = None;
                    }
                }
                Ok((pose, motion))
            }
        }
    }
}

impl MotionDatabase {
    /// Frames in search index order. Exclusion callbacks receive indices into this slice.
    pub fn frames(&self) -> &[MotionFrame] {
        &self.frames
    }

    /// Validate cooked frame references against the runtime clip library.
    pub fn validate_clips<'a>(
        &self,
        skeleton: &Skeleton,
        resolve: impl Fn(u32) -> Option<&'a AnimationClip>,
    ) -> Result<(), AnimationError> {
        for frame in &self.frames {
            let clip = resolve(frame.clip).ok_or(AnimationError::Clip)?;
            if clip.joint_count() != skeleton.joints().len() {
                return Err(AnimationError::JointCount);
            }
            if frame.seconds > clip.duration() {
                return Err(AnimationError::Clip);
            }
        }
        Ok(())
    }

    /// Encode a bounded, versioned little-endian database for cooked assets.
    pub fn to_bytes(&self) -> Result<Vec<u8>, AnimationError> {
        if self.frames.len() > 1_000_000 {
            return Err(AnimationError::Clip);
        }
        let mut bytes = Vec::with_capacity(8 + self.frames.len() * 80);
        bytes.extend_from_slice(b"GMM1");
        bytes.extend_from_slice(&(self.frames.len() as u32).to_le_bytes());
        for frame in &self.frames {
            bytes.extend_from_slice(&frame.clip.to_le_bytes());
            bytes.extend_from_slice(&frame.seconds.to_le_bytes());
            for value in frame.features.components() {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    /// Decode a cooked database. Unknown versions, malformed lengths and
    /// nonfinite feature values are rejected.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        if bytes.len() < 8 || &bytes[..4] != b"GMM1" {
            return Err(AnimationError::Clip);
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        if count == 0 || count > 1_000_000 || bytes.len() != 8 + count * 80 {
            return Err(AnimationError::Clip);
        }
        let frames = bytes[8..]
            .as_chunks::<80>()
            .0
            .iter()
            .map(|record| {
                let clip = u32::from_le_bytes(record[..4].try_into().unwrap());
                let seconds = f32::from_le_bytes(record[4..8].try_into().unwrap());
                let values = std::array::from_fn(|i| {
                    let offset = 8 + i * 4;
                    f32::from_le_bytes(record[offset..offset + 4].try_into().unwrap())
                });
                MotionFrame { clip, seconds, features: MotionFeatures::from_components(values) }
            })
            .collect();
        Self::new(frames)
    }

    /// Build a balanced tree for repeated exact weighted searches.
    pub fn index(&self) -> MotionIndex<'_> {
        fn build(indices: &mut [usize], components: &[[f32; 18]]) -> Option<Box<SearchNode>> {
            if indices.is_empty() {
                return None;
            }
            let mut low = [f32::INFINITY; 18];
            let mut high = [f32::NEG_INFINITY; 18];
            for &index in indices.iter() {
                for axis in 0..18 {
                    low[axis] = low[axis].min(components[index][axis]);
                    high[axis] = high[axis].max(components[index][axis]);
                }
            }
            let axis = (0..18)
                .max_by(|&a, &b| {
                    (f64::from(high[a]) - f64::from(low[a])).total_cmp(&(f64::from(high[b]) - f64::from(low[b])))
                })
                .unwrap();
            let middle = indices.len() / 2;
            indices.select_nth_unstable_by(middle, |&a, &b| {
                components[a][axis].total_cmp(&components[b][axis]).then(a.cmp(&b))
            });
            let (left, rest) = indices.split_at_mut(middle);
            let (frame, right) = rest.split_first_mut().unwrap();
            Some(Box::new(SearchNode {
                frame: *frame,
                axis,
                left: build(left, components),
                right: build(right, components),
            }))
        }
        let components: Vec<_> = self.frames.iter().map(|frame| frame.features.components()).collect();
        let mut indices: Vec<_> = (0..self.frames.len()).collect();
        let mut by_clip: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
        for (i, frame) in self.frames.iter().enumerate() {
            by_clip.entry(frame.clip).or_default().push(i);
        }
        for indices in by_clip.values_mut() {
            indices
                .sort_unstable_by(|&a, &b| self.frames[a].seconds.total_cmp(&self.frames[b].seconds).then(a.cmp(&b)));
        }
        MotionIndex { database: self, root: build(&mut indices, &components), by_clip }
    }

    pub fn new(frames: Vec<MotionFrame>) -> Result<Self, AnimationError> {
        if frames.is_empty() || frames.iter().any(|f| !f.seconds.is_finite() || f.seconds < 0. || !f.features.valid()) {
            return Err(AnimationError::Clip);
        }
        Ok(Self { frames })
    }

    /// Find the minimum weighted squared distance. Ties select the first
    /// database frame. `excluded` can suppress the currently playing frames.
    pub fn search(
        &self,
        query: &MotionFeatures,
        weights: FeatureWeights,
        excluded: impl Fn(usize) -> bool,
    ) -> Result<Option<MotionMatch>, AnimationError> {
        let weights_array = [weights.trajectory, weights.foot_position, weights.foot_velocity];
        if !query.valid() || weights_array.iter().any(|w| !w.is_finite() || *w < 0.) {
            return Err(AnimationError::Weight);
        }
        let components = query.components();
        let mut best: Option<MotionMatch> = None;
        for (frame_index, frame) in self.frames.iter().enumerate().filter(|(i, _)| !excluded(*i)) {
            let cost = feature_cost(&components, &frame.features, weights);
            if best.is_none_or(|m| cost < m.cost) {
                best = Some(MotionMatch { frame_index, clip: frame.clip, seconds: frame.seconds, cost });
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_index_matches_exhaustive_search() {
        let features = |i: usize| MotionFeatures {
            trajectory: [Vec2::new((i % 13) as f32, (i % 7) as f32); 3],
            foot_positions: [Vec3::splat((i % 11) as f32); 2],
            foot_velocities: [Vec3::splat((i % 5) as f32); 2],
        };
        let db = MotionDatabase::new(
            (0..137).map(|i| MotionFrame { clip: (i % 9) as u32, seconds: i as f32, features: features(i) }).collect(),
        )
        .unwrap();
        let index = db.index();
        for q in 0..12 {
            for distinct in [false, true] {
                for weights in
                    [FeatureWeights::default(), FeatureWeights { trajectory: 0., foot_position: 1., foot_velocity: 0. }]
                {
                    let query = features(q);
                    let mut expected: Vec<_> = db
                        .frames
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % 4 != 0)
                        .map(|(i, f)| MotionMatch {
                            frame_index: i,
                            clip: f.clip,
                            seconds: f.seconds,
                            cost: feature_cost(&query.components(), &f.features, weights),
                        })
                        .collect();
                    expected.sort_by(|a, b| a.cost.total_cmp(&b.cost).then(a.frame_index.cmp(&b.frame_index)));
                    if distinct {
                        let mut seen = std::collections::HashSet::new();
                        expected.retain(|m| seen.insert(m.clip));
                    }
                    expected.truncate(6);
                    let mut actual = Vec::new();
                    index.search_candidates_into(&query, weights, 6, distinct, |i| i % 4 == 0, &mut actual).unwrap();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn indexed_candidates_are_ordered_and_can_diversify_clips() {
        let features = |x: f32| MotionFeatures {
            trajectory: [Vec2::new(x, 0.); 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![
            MotionFrame { clip: 7, seconds: 0., features: features(1.) },
            MotionFrame { clip: 7, seconds: 0.5, features: features(0.) },
            MotionFrame { clip: 8, seconds: 0., features: features(-1.) },
            MotionFrame { clip: 9, seconds: 0., features: features(2.) },
        ])
        .unwrap();
        let index = db.index();
        let mut results = Vec::new();
        index
            .search_candidates_into(&features(0.), FeatureWeights::default(), 4, true, |_| false, &mut results)
            .unwrap();
        assert_eq!(results.iter().map(|m| m.frame_index).collect::<Vec<_>>(), [1, 2, 3]);
        index
            .search_candidates_into(&features(0.), FeatureWeights::default(), 2, false, |i| i == 1, &mut results)
            .unwrap();
        assert_eq!(results.iter().map(|m| m.frame_index).collect::<Vec<_>>(), [0, 2]);
        let mut invalid = features(0.);
        invalid.trajectory[0].x = f32::NAN;
        assert!(index
            .search_candidates_into(&invalid, FeatureWeights::default(), 0, false, |_| false, &mut results)
            .is_err());
        assert!(results.is_empty());
    }

    #[test]
    fn database_validates_clip_references_and_duration() {
        let skeleton =
            Skeleton::new(vec![crate::Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let features = MotionFeatures {
            trajectory: [Vec2::ZERO; 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![MotionFrame { clip: 7, seconds: 0.8, features }]).unwrap();
        let valid = AnimationClip::new(1., vec![vec![]]).unwrap();
        let short = AnimationClip::new(0.5, vec![vec![]]).unwrap();
        let wrong = AnimationClip::new(1., vec![vec![], vec![]]).unwrap();
        assert!(db.validate_clips(&skeleton, |id| (id == 7).then_some(&valid)).is_ok());
        assert!(db.validate_clips(&skeleton, |_| None).is_err());
        assert!(db.validate_clips(&skeleton, |_| Some(&short)).is_err());
        assert!(matches!(db.validate_clips(&skeleton, |_| Some(&wrong)), Err(AnimationError::JointCount)));
    }

    #[test]
    fn nearest_frame_handles_clip_boundaries() {
        let features = MotionFeatures {
            trajectory: [Vec2::ZERO; 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![
            MotionFrame { clip: 1, seconds: 0.9, features },
            MotionFrame { clip: 1, seconds: 0.2, features },
            MotionFrame { clip: 2, seconds: 0., features },
        ])
        .unwrap();
        let index = db.index();
        assert_eq!(index.nearest_frame(1, 0.01, None), Some(1));
        assert_eq!(index.nearest_frame(1, 0.01, Some(1.)), Some(0));
        assert_eq!(index.nearest_frame(3, 0., None), None);
        assert_eq!(index.nearest_frame(1, 0., Some(0.5)), None);
    }

    #[test]
    fn split_axis_matches_feature_vector() {
        let values = std::array::from_fn(|i| i as f32 - 9.);
        let features = MotionFeatures::from_components(values);
        for (axis, value) in values.into_iter().enumerate() {
            assert_eq!(features.component(axis), value);
        }
    }

    #[test]
    fn temporal_exclusion_handles_loop_boundaries_and_other_clips() {
        let features = MotionFeatures {
            trajectory: [Vec2::ZERO; 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let frame = MotionFrame { clip: 7, seconds: 0.9375, features };
        let looping = TemporalExclusion::new(7, 0.0625, 0.125, Some(1.)).unwrap();
        assert!(looping.excludes(&frame));
        assert!(!looping.excludes(&MotionFrame { clip: 8, ..frame }));
        assert!(!TemporalExclusion::new(7, 0.0625, 0.125, None).unwrap().excludes(&frame));
        assert!(TemporalExclusion::new(7, 0., -1., None).is_err());
        assert!(TemporalExclusion::new(7, 2., 0., Some(1.)).is_err());
        assert!(TemporalExclusion::new(7, 0., 0., Some(f32::NAN)).is_err());
    }

    #[test]
    fn cooked_database_round_trips_and_rejects_invalid_data() {
        let features = MotionFeatures {
            trajectory: [Vec2::new(1., 2.); 3],
            foot_positions: [Vec3::new(3., 4., 5.); 2],
            foot_velocities: [Vec3::new(-1., 0., 2.); 2],
        };
        let db = MotionDatabase::new(vec![MotionFrame { clip: 17, seconds: 0.25, features }]).unwrap();
        assert_eq!(db.frames()[0].clip, 17);
        assert_eq!(db.frames()[0].seconds, 0.25);
        let bytes = db.to_bytes().unwrap();
        let decoded = MotionDatabase::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.to_bytes().unwrap(), bytes);
        assert_eq!(
            decoded.index().search(&features, FeatureWeights::default(), |_| false).unwrap(),
            db.search(&features, FeatureWeights::default(), |_| false).unwrap()
        );
        assert!(MotionDatabase::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut invalid = bytes.clone();
        invalid[3] = b'2';
        assert!(MotionDatabase::from_bytes(&invalid).is_err());
        invalid = bytes;
        invalid[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(MotionDatabase::from_bytes(&invalid).is_err());
    }

    #[test]
    fn batch_search_matches_individual_queries_and_clears_on_error() {
        let features = |x: f32| MotionFeatures {
            trajectory: [Vec2::splat(x); 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let db = MotionDatabase::new(vec![
            MotionFrame { clip: 1, seconds: 0., features: features(0.) },
            MotionFrame { clip: 1, seconds: 1., features: features(2.) },
        ])
        .unwrap();
        let index = db.index();
        let queries = [(features(0.), FeatureWeights::default()), (features(2.), FeatureWeights::default())];
        let mut output = Vec::new();
        let stats = index.search_batch_into(&queries, &mut output, |q, f| q == f).unwrap();
        assert_eq!(output[0].unwrap().frame_index, 1);
        assert_eq!(output[1].unwrap().frame_index, 0);
        assert_eq!(stats.scored_frames, 2);
        let invalid = [(features(0.), FeatureWeights::default()), (features(f32::NAN), FeatureWeights::default())];
        assert!(index.search_batch_into(&invalid, &mut output, |_, _| false).is_err());
        assert!(output.is_empty());
    }

    #[test]
    fn search_stats_count_scored_and_excluded_frames() {
        let frames: Vec<_> = (0..64)
            .map(|i| {
                let mut features = MotionFeatures {
                    trajectory: [Vec2::ZERO; 3],
                    foot_positions: [Vec3::ZERO; 2],
                    foot_velocities: [Vec3::ZERO; 2],
                };
                features.trajectory[0].x = i as f32;
                MotionFrame { clip: i, seconds: 0., features }
            })
            .collect();
        let db = MotionDatabase::new(frames).unwrap();
        let query = db.frames()[0].features;
        let index = db.index();
        let (best, stats) = index.search_with_stats(&query, FeatureWeights::default(), |i| i == 0).unwrap();
        assert_ne!(best.unwrap().frame_index, 0);
        assert!(stats.visited_nodes > stats.scored_frames);
        assert!(stats.pruned_branches > 0);
        let (stable, stable_stats) =
            index.search_stable_with_stats(&query, FeatureWeights::default(), 0, 0., |_| true).unwrap();
        assert_eq!(stable.frame_index, 0);
        assert_eq!(stable_stats.scored_frames, 0);
        assert_eq!(stable_stats.visited_nodes, 64);
    }

    #[test]
    fn stable_search_keeps_current_until_improvement_is_sufficient() {
        let query = MotionFeatures {
            trajectory: [Vec2::ZERO; 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let mut worse = query;
        worse.trajectory[0].x = 2.;
        let db = MotionDatabase::new(vec![
            MotionFrame { clip: 0, seconds: 0., features: worse },
            MotionFrame { clip: 1, seconds: 0., features: query },
        ])
        .unwrap();
        let mut marginal = query;
        marginal.trajectory[0].x = 1.9;
        let close = MotionDatabase::new(vec![
            MotionFrame { clip: 0, seconds: 0., features: worse },
            MotionFrame { clip: 1, seconds: 0., features: marginal },
        ])
        .unwrap();
        assert_eq!(
            close.index().search_stable(&query, FeatureWeights::default(), 0, 0.5, |_| false).unwrap().frame_index,
            0
        );
        assert_eq!(
            close.index().search_stable(&query, FeatureWeights::default(), 0, 0.05, |_| false).unwrap().frame_index,
            1
        );
        let index = db.index();
        let weights = FeatureWeights::default();
        assert_eq!(index.search_stable(&query, weights, 0, 0.5, |_| false).unwrap().frame_index, 1);
        assert_eq!(index.search_stable(&query, weights, 0, 0.5, |_| true).unwrap().frame_index, 0);
        assert!(index.search_stable(&query, weights, 2, 0., |_| false).is_err());
        assert!(index.search_stable(&query, weights, 0, f32::NAN, |_| false).is_err());
    }

    #[test]
    fn indexed_search_matches_linear_with_dynamic_weights_and_exclusions() {
        let mut seed = 12345u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32 % 1000) as f32 / 100. - 5.
        };
        let mut features = || MotionFeatures {
            trajectory: std::array::from_fn(|_| Vec2::new(random(), random())),
            foot_positions: std::array::from_fn(|_| Vec3::new(random(), random(), random())),
            foot_velocities: std::array::from_fn(|_| Vec3::new(random(), random(), random())),
        };
        let frames: Vec<_> =
            (0..1000).map(|i| MotionFrame { clip: i % 4, seconds: i as f32, features: features() }).collect();
        let db = MotionDatabase::new(frames).unwrap();
        let index = db.index();
        for i in 0..100 {
            let query = features();
            let weights = FeatureWeights {
                trajectory: if i % 2 == 0 { 0. } else { 2. },
                foot_position: 0.5,
                foot_velocity: if i % 3 == 0 { 0. } else { 1. },
            };
            let excluded = |frame: usize| frame % 7 == i % 7;
            assert_eq!(index.search(&query, weights, excluded).unwrap(), db.search(&query, weights, excluded).unwrap());
        }
        let query = MotionFeatures {
            trajectory: [Vec2::ZERO; 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        let tied = MotionDatabase::new(vec![MotionFrame { clip: 0, seconds: 0., features: query }; 10]).unwrap();
        assert_eq!(tied.index().search(&query, FeatureWeights::default(), |_| false).unwrap().unwrap().frame_index, 0);
        assert!(index.search(&query, FeatureWeights::default(), |_| true).unwrap().is_none());
    }

    #[test]
    fn bakes_clip_features_with_model_space_feet() {
        use crate::{Joint, Keyframe};
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint {
                name: "left".into(),
                parent: Some(0),
                rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
            },
            Joint {
                name: "right".into(),
                parent: Some(0),
                rest: Transform { translation: -Vec3::X, ..Transform::IDENTITY },
            },
        ])
        .unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![
                vec![
                    Keyframe { time: 0., local: Transform::IDENTITY },
                    Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
                ],
                vec![],
                vec![],
            ],
        )
        .unwrap();
        let settings = MotionBakeSettings {
            root: 0,
            feet: [1, 2],
            sample_hz: 2.,
            horizons: [0.1, 0.2, 0.3],
            playback: Playback::Loop,
        };
        let frames = bake_clip(42, &clip, &skeleton, settings).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].clip, 42);
        assert_eq!(frames[1].seconds, 0.5);
        assert!((frames[1].features.trajectory[2].x - 0.3).abs() < 1e-5);
        assert!((frames[1].features.foot_positions[0] - Vec3::X).length() < 1e-5);
        assert!((frames[0].features.foot_velocities[0] - Vec3::X).length() < 1e-5);
        assert!(bake_clip(0, &clip, &skeleton, MotionBakeSettings { feet: [1, 1], ..settings }).is_err());
        assert!(MotionDatabase::new(frames).is_ok());
    }

    #[test]
    fn sampled_joint_positions_match_full_hierarchy() {
        use crate::Joint;
        let skeleton = Skeleton::new(vec![
            Joint {
                name: "root".into(),
                parent: None,
                rest: Transform {
                    translation: Vec3::new(2., 1., -3.),
                    rotation: Quat::from_rotation_y(0.7),
                    scale: Vec3::new(2., 1., 0.5),
                },
            },
            Joint {
                name: "leg".into(),
                parent: Some(0),
                rest: Transform { translation: Vec3::Y, rotation: Quat::from_rotation_z(0.3), ..Transform::IDENTITY },
            },
            Joint {
                name: "foot".into(),
                parent: Some(1),
                rest: Transform { translation: Vec3::new(0.2, -1., 0.4), ..Transform::IDENTITY },
            },
        ])
        .unwrap();
        let clip = AnimationClip::new(1., vec![vec![], vec![], vec![]]).unwrap();
        let pose = clip.sample(&skeleton, 0.5, Playback::Clamp).unwrap();
        let matrices = skeleton.model_matrices(&pose).unwrap();
        for (joint, matrix) in matrices.iter().enumerate() {
            let point = sample_joint_position(&clip, &skeleton, joint, 0.5).unwrap();
            assert!((point - matrix.transform_point3(Vec3::ZERO)).length() < 1e-5);
        }
    }

    #[test]
    fn live_blend_advances_source_and_blends_root_motion() {
        use crate::{Joint, Keyframe};
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "child".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let clip = |speed| {
            AnimationClip::new(
                1.,
                vec![
                    vec![
                        Keyframe { time: 0., local: Transform::IDENTITY },
                        Keyframe { time: 1., local: Transform { translation: Vec3::X * speed, ..Transform::IDENTITY } },
                    ],
                    vec![
                        Keyframe { time: 0., local: Transform::IDENTITY },
                        Keyframe { time: 1., local: Transform { translation: Vec3::Y * speed, ..Transform::IDENTITY } },
                    ],
                ],
            )
            .unwrap()
        };
        let (a, b) = (clip(1.), clip(3.));
        let matched = |clip| MotionMatch { frame_index: 0, clip, seconds: 0., cost: 0. };
        let mut player = MotionMatchPlayer::default();
        player.select(matched(0), &a, Playback::Loop).unwrap();
        player.select_live_blended(matched(1), &b, Playback::Loop, 1., &a, &skeleton, 0).unwrap();
        assert_eq!(player.outgoing_clip(), Some(0));
        assert!(player.advance(0.5, &b, &skeleton, 0).is_err());
        let (pose, motion) = player.advance_with_source(0.5, &b, Some(&a), &skeleton, 0).unwrap();
        assert!((pose[1].translation.y - 1.).abs() < 0.001);
        assert!((motion.translation.x - 0.75).abs() < 0.001);
        let checkpoint = player.checkpoint();
        let (expected_pose, expected_motion) = player.advance_with_source(0.25, &b, Some(&a), &skeleton, 0).unwrap();
        player.restore(&checkpoint);
        let (actual_pose, actual_motion) = player.advance_with_source(0.25, &b, Some(&a), &skeleton, 0).unwrap();
        assert!((actual_pose[1].translation - expected_pose[1].translation).length() < 1e-6);
        assert!((actual_motion.translation - expected_motion.translation).length() < 1e-6);
        assert!(actual_motion.rotation.dot(expected_motion.rotation).abs() > 0.999999);
        let _ = player.advance_with_source(0.25, &b, Some(&a), &skeleton, 0).unwrap();
        assert_eq!(player.outgoing_clip(), None);
        assert!(player.advance(0.1, &b, &skeleton, 0).is_ok());

        let mut crossing = MotionMatchPlayer::default();
        crossing.select(matched(0), &a, Playback::Loop).unwrap();
        crossing.select_live_blended(matched(1), &b, Playback::Loop, 1., &a, &skeleton, 0).unwrap();
        let (_, motion) = crossing.advance_with_source(1.5, &b, Some(&a), &skeleton, 0).unwrap();
        assert!((motion.translation.x - 3.5).abs() < 0.001);
        assert_eq!(crossing.outgoing_clip(), None);

        let mut frozen = MotionMatchPlayer::default();
        frozen.select(matched(0), &a, Playback::Loop).unwrap();
        frozen.select_blended(matched(1), &b, Playback::Loop, 1., &a, &skeleton, 0).unwrap();
        let (_, motion) = frozen.advance(1.5, &b, &skeleton, 0).unwrap();
        assert!((motion.translation.x - 3.).abs() < 0.001);
    }

    #[test]
    fn interrupted_pose_blend_starts_from_displayed_pose() {
        use crate::{Joint, Keyframe};
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "child".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let clip = |x| {
            AnimationClip::new(
                1.,
                vec![
                    vec![Keyframe { time: 0., local: Transform::IDENTITY }],
                    vec![Keyframe { time: 0., local: Transform { translation: Vec3::X * x, ..Transform::IDENTITY } }],
                ],
            )
            .unwrap()
        };
        let (a, b, c) = (clip(0.), clip(10.), clip(20.));
        let matched = |clip| MotionMatch { frame_index: 0, clip, seconds: 0., cost: 0. };
        let mut player = MotionMatchPlayer::default();
        player.select(matched(0), &a, Playback::Loop).unwrap();
        player.select_blended(matched(1), &b, Playback::Loop, 1., &a, &skeleton, 0).unwrap();
        let (pose, _) = player.advance(0.5, &b, &skeleton, 0).unwrap();
        assert!((pose[1].translation.x - 5.).abs() < 0.001);
        player.select_blended(matched(2), &c, Playback::Loop, 1., &b, &skeleton, 0).unwrap();
        let (pose, _) = player.advance(0., &c, &skeleton, 0).unwrap();
        assert!((pose[1].translation.x - 5.).abs() < 0.001);
        let (pose, _) = player.advance(0.5, &c, &skeleton, 0).unwrap();
        assert!((pose[1].translation.x - 12.5).abs() < 0.001);
    }

    #[test]
    fn selected_frame_seeks_without_root_motion_jump() {
        use crate::{Joint, Keyframe};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let end = Transform { translation: Vec3::X, ..Transform::IDENTITY };
        let clip = AnimationClip::new(
            1.,
            vec![vec![Keyframe { time: 0., local: Transform::IDENTITY }, Keyframe { time: 1., local: end }]],
        )
        .unwrap();
        let matched = MotionMatch { frame_index: 2, clip: 7, seconds: 0.5, cost: 0. };
        let mut player = MotionMatchPlayer::default();
        assert!(player.advance(0.25, &clip, &skeleton, 0).is_err());
        player.select(matched, &clip, Playback::Loop).unwrap();
        let exclusion = player.temporal_exclusion(0.125).unwrap().unwrap();
        let features = MotionFeatures {
            trajectory: [Vec2::ZERO; 3],
            foot_positions: [Vec3::ZERO; 2],
            foot_velocities: [Vec3::ZERO; 2],
        };
        assert!(exclusion.excludes(&MotionFrame { clip: 7, seconds: 0.5, features }));
        assert!(!exclusion.excludes(&MotionFrame { clip: 7, seconds: 0., features }));
        assert!(player.temporal_exclusion(-1.).is_err());
        assert!(player.select(MotionMatch { seconds: 2., ..matched }, &clip, Playback::Loop).is_err());
        assert_eq!(player.active_clip(), Some(7));
        assert!(player.advance(0.25, &clip, &skeleton, 1).is_err());
        let (pose, motion) = player.advance(0.25, &clip, &skeleton, 0).unwrap();
        assert_eq!(pose[0].translation, Vec3::ZERO);
        assert!((motion.translation.x - 0.25).abs() < 0.001);
    }

    #[test]
    fn features_are_root_relative_and_search_is_stable() {
        let root = Vec3::new(10., 2., -4.);
        let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let local = Vec3::new(1., 0., 2.);
        let features = MotionFeatures::from_world(
            root,
            rotation,
            [root + rotation * local; 3],
            [root + rotation * local; 2],
            [rotation * Vec3::X; 2],
        )
        .unwrap();
        assert!((features.trajectory[0] - Vec2::new(1., 2.)).length() < 1e-5);
        assert!((features.foot_velocities[0] - Vec3::X).length() < 1e-5);
        let db = MotionDatabase::new(vec![
            MotionFrame { clip: 7, seconds: 0., features },
            MotionFrame { clip: 8, seconds: 1., features },
        ])
        .unwrap();
        assert_eq!(db.search(&features, FeatureWeights::default(), |_| false).unwrap().unwrap().clip, 7);
        assert_eq!(db.search(&features, FeatureWeights::default(), |i| i == 0).unwrap().unwrap().clip, 8);
        assert!(db.search(&features, FeatureWeights::default(), |_| true).unwrap().is_none());
        assert!(db
            .search(&features, FeatureWeights { trajectory: f32::NAN, ..Default::default() }, |_| false)
            .is_err());
    }
}
