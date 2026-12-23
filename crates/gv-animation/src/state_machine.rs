//! Runtime animation state transitions.
use crate::{blend_poses_into, AnimationClip, AnimationError, Playback, Skeleton, Transform};

/// Reusable temporary pose storage for state-machine evaluation.
#[derive(Default)]
pub struct PoseScratch {
    source: Vec<Transform>,
    target: Vec<Transform>,
}

pub struct AnimationState {
    pub clip: AnimationClip,
    pub playback: Playback,
    pub speed: f32,
}

fn advance_state_time(time: f32, seconds: f32, state: &AnimationState) -> f32 {
    let next = f64::from(time) + f64::from(seconds) * f64::from(state.speed);
    let duration = f64::from(state.clip.duration());
    match state.playback {
        Playback::Loop => {
            let wrapped = next.rem_euclid(duration) as f32;
            // Rounding to f32 can land on the exclusive end of the loop.
            if wrapped >= state.clip.duration() {
                0.
            } else {
                wrapped
            }
        }
        Playback::Clamp => next.clamp(0., duration) as f32,
    }
}

// Average the linear crossfade weight over an update, including any time
// after the transition completes.
fn average_transition_weight(elapsed: f32, duration: f32, seconds: f32) -> f32 {
    let duration = f64::from(duration);
    let elapsed = f64::from(elapsed).clamp(0., duration);
    let seconds = f64::from(seconds);
    if seconds == 0. {
        return (elapsed / duration) as f32;
    }
    let ramp = seconds.min(duration - elapsed);
    let ramp_area = ramp * (elapsed + ramp * 0.5) / duration;
    ((ramp_area + seconds - ramp) / seconds).clamp(0., 1.) as f32
}

#[derive(Clone)]
enum Source {
    Live { state: usize, time: f32 },
    Frozen(Vec<Transform>),
}

#[derive(Clone)]
struct Transition {
    source: Source,
    elapsed: f32,
    duration: f32,
}

/// In-memory snapshot of playback, transitions and state speeds.
#[derive(Clone)]
pub struct AnimationMachineCheckpoint {
    owner: std::sync::Arc<()>,
    current: usize,
    time: f32,
    transition: Option<Transition>,
    speeds: Vec<f32>,
}

/// Event tracks indexed by the states of one animation machine.
pub struct StateEventTracks {
    owner: std::sync::Arc<()>,
    tracks: Vec<crate::events::EventTrack>,
}

impl StateEventTracks {
    /// Validate durations once when binding tracks to a machine.
    pub fn new(machine: &AnimationMachine, tracks: Vec<crate::events::EventTrack>) -> Result<Self, AnimationError> {
        if tracks.len() != machine.states.len()
            || tracks
                .iter()
                .zip(&machine.states)
                .any(|(track, state)| track.duration() != f64::from(state.clip.duration()))
        {
            return Err(AnimationError::Clip);
        }
        Ok(Self { owner: machine.owner.clone(), tracks })
    }

    fn current<'a>(&'a self, machine: &AnimationMachine) -> Result<&'a crate::events::EventTrack, AnimationError> {
        if !std::sync::Arc::ptr_eq(&self.owner, &machine.owner) {
            return Err(AnimationError::Clip);
        }
        Ok(&self.tracks[machine.current])
    }
}

pub struct AnimationMachine {
    owner: std::sync::Arc<()>,
    states: Vec<AnimationState>,
    current: usize,
    time: f32,
    transition: Option<Transition>,
}

impl AnimationMachine {
    pub fn new(states: Vec<AnimationState>, initial: usize, skeleton: &Skeleton) -> Result<Self, AnimationError> {
        if initial >= states.len() || states.iter().any(|s| !s.speed.is_finite()) {
            return Err(AnimationError::Clip);
        }
        for state in &states {
            state.clip.sample(skeleton, 0., state.playback)?;
        }
        Ok(Self { owner: std::sync::Arc::new(()), states, current: initial, time: 0., transition: None })
    }

    pub fn checkpoint(&self) -> AnimationMachineCheckpoint {
        AnimationMachineCheckpoint {
            owner: self.owner.clone(),
            current: self.current,
            time: self.time,
            transition: self.transition.clone(),
            speeds: self.states.iter().map(|state| state.speed).collect(),
        }
    }

    /// Restore only into the machine that created the checkpoint.
    pub fn restore(&mut self, checkpoint: &AnimationMachineCheckpoint) -> Result<(), AnimationError> {
        if !std::sync::Arc::ptr_eq(&self.owner, &checkpoint.owner) {
            return Err(AnimationError::Clip);
        }
        self.current = checkpoint.current;
        self.time = checkpoint.time;
        self.transition = checkpoint.transition.clone();
        for (state, speed) in self.states.iter_mut().zip(&checkpoint.speeds) {
            state.speed = *speed;
        }
        Ok(())
    }

    pub fn current(&self) -> usize {
        self.current
    }

    /// Current target playback time in clip seconds.
    pub fn current_time(&self) -> f32 {
        self.time
    }

    /// Set the target state's playback rate. Negative rates play in reverse.
    pub fn set_current_speed(&mut self, speed: f32) -> Result<(), AnimationError> {
        if !speed.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.states[self.current].speed = speed;
        Ok(())
    }

    /// Current target clip phase in the range zero to one.
    pub fn current_phase(&self) -> f64 {
        (f64::from(self.time) / f64::from(self.states[self.current].clip.duration())).clamp(0., 1.)
    }

    /// Seek by normalized phase. A looping phase of one wraps to zero.
    /// Seeking ends any crossfade and emits no events or root motion.
    pub fn seek_phase(&mut self, phase: f64) -> Result<(), AnimationError> {
        if !(0. ..=1.).contains(&phase) {
            return Err(AnimationError::Clip);
        }
        let duration = f64::from(self.states[self.current].clip.duration());
        self.seek_current(phase * duration)
    }

    /// Seek in clip seconds and end any active crossfade. Seeking emits no events
    /// and extracts no motion. Looping clips wrap and clamped clips stop at their ends.
    pub fn seek_current(&mut self, time: f64) -> Result<(), AnimationError> {
        if !time.is_finite() {
            return Err(AnimationError::Clip);
        }
        let state = &self.states[self.current];
        let duration = f64::from(state.clip.duration());
        self.time = match state.playback {
            Playback::Loop => {
                let wrapped = time.rem_euclid(duration) as f32;
                if wrapped >= state.clip.duration() {
                    0.
                } else {
                    wrapped
                }
            }
            Playback::Clamp => time.clamp(0., duration) as f32,
        };
        self.transition = None;
        Ok(())
    }

    pub fn pose(&self, skeleton: &Skeleton) -> Result<Vec<Transform>, AnimationError> {
        let mut output = Vec::new();
        self.pose_into(skeleton, &mut output, &mut PoseScratch::default())?;
        Ok(output)
    }

    /// Evaluate using reusable buffers. The output is cleared on error.
    pub fn pose_into(
        &self,
        skeleton: &Skeleton,
        output: &mut Vec<Transform>,
        scratch: &mut PoseScratch,
    ) -> Result<(), AnimationError> {
        let result = self.pose_into_inner(skeleton, output, scratch);
        if result.is_err() {
            output.clear();
        }
        result
    }

    fn pose_into_inner(
        &self,
        skeleton: &Skeleton,
        output: &mut Vec<Transform>,
        scratch: &mut PoseScratch,
    ) -> Result<(), AnimationError> {
        let state = &self.states[self.current];
        let Some(transition) = &self.transition else {
            return state.clip.sample_into(skeleton, self.time, state.playback, output);
        };
        state.clip.sample_into(skeleton, self.time, state.playback, &mut scratch.target)?;
        let source = match &transition.source {
            Source::Live { state, time } => {
                let state = &self.states[*state];
                state.clip.sample_into(skeleton, *time, state.playback, &mut scratch.source)?;
                &scratch.source[..]
            }
            Source::Frozen(pose) => &pose[..],
        };
        blend_poses_into(
            source,
            &scratch.target,
            (transition.elapsed / transition.duration).clamp(0., 1.),
            None,
            output,
        )
    }

    /// Start a target at time zero. Interrupted transitions retain the current
    /// blended pose as their source to avoid a discontinuity.
    pub fn transition_to(&mut self, target: usize, duration: f32, skeleton: &Skeleton) -> Result<(), AnimationError> {
        if target >= self.states.len() || !duration.is_finite() || duration < 0. {
            return Err(AnimationError::Clip);
        }
        if target == self.current {
            return Ok(());
        }
        self.states[target].clip.sample(skeleton, 0., self.states[target].playback)?;
        let source = if duration == 0. {
            None
        } else if self.transition.is_some() {
            Some(Source::Frozen(self.pose(skeleton)?))
        } else {
            Some(Source::Live { state: self.current, time: self.time })
        };
        self.current = target;
        self.time = 0.;
        self.transition = source.map(|source| Transition { source, elapsed: 0., duration });
        Ok(())
    }

    /// Transition to the target at the current state's normalized clip phase.
    /// This aligns looping locomotion clips with different durations.
    pub fn transition_synced_to(
        &mut self,
        target: usize,
        duration: f32,
        skeleton: &Skeleton,
    ) -> Result<(), AnimationError> {
        if target >= self.states.len() || !duration.is_finite() || duration < 0. {
            return Err(AnimationError::Clip);
        }
        if target == self.current {
            return Ok(());
        }
        let phase = self.current_phase();
        let target_state = &self.states[target];
        let duration_seconds = f64::from(target_state.clip.duration());
        let time = match target_state.playback {
            Playback::Loop => (phase * duration_seconds).rem_euclid(duration_seconds),
            Playback::Clamp => phase * duration_seconds,
        } as f32;
        self.transition_to(target, duration, skeleton)?;
        self.time = if self.states[target].playback == Playback::Loop && time >= self.states[target].clip.duration() {
            0.
        } else {
            time
        };
        Ok(())
    }

    /// Advance both live states. Invalid advances leave the machine unchanged.
    pub fn advance(&mut self, seconds: f32, skeleton: &Skeleton) -> Result<Vec<Transform>, AnimationError> {
        let mut output = Vec::new();
        self.advance_into(seconds, skeleton, &mut output, &mut PoseScratch::default())?;
        Ok(output)
    }

    /// Advance and collect markers from the current target state. During a
    /// crossfade only target markers are emitted. Errors preserve the machine
    /// and clear both output buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_events_into<'a>(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        events: &'a crate::events::EventTrack,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<(), AnimationError> {
        output.clear();
        markers.clear();
        let state = &self.states[self.current];
        if !seconds.is_finite() || seconds < 0. || events.duration() != f64::from(state.clip.duration()) {
            return Err(AnimationError::Clip);
        }
        let from = f64::from(self.time);
        let to = from + f64::from(seconds) * f64::from(state.speed);
        events.between_into(from, to, state.playback, limit, markers)?;
        if let Err(error) = self.advance_into(seconds, skeleton, output, scratch) {
            markers.clear();
            return Err(error);
        }
        Ok(())
    }

    /// Evaluate only when the budget is due. Skipped frames clear both outputs.
    /// A failed evaluation preserves the budget and machine for retry.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_budgeted_with_events_into<'a>(
        &mut self,
        delta: f64,
        budget: &mut crate::tick_budget::TickBudget,
        skeleton: &Skeleton,
        events: &'a crate::events::EventTrack,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<bool, AnimationError> {
        output.clear();
        markers.clear();
        let mut next = *budget;
        let Some(seconds) = next.advance(delta)? else {
            *budget = next;
            return Ok(false);
        };
        if seconds > f64::from(f32::MAX) {
            return Err(AnimationError::Clip);
        }
        self.advance_with_events_into(seconds as f32, skeleton, events, limit, output, markers, scratch)?;
        *budget = next;
        Ok(true)
    }

    /// Advance and extract blended root motion over the same interval.
    /// Transition weights are averaged over the interval. The returned pose retains
    /// its authored root; remove it before applying motion to an entity.
    /// Frozen transition sources contribute zero motion.
    pub fn advance_with_root_motion_into(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        root: usize,
        output: &mut Vec<Transform>,
        scratch: &mut PoseScratch,
    ) -> Result<crate::RootMotion, AnimationError> {
        output.clear();
        let motion = self.root_motion_for_step(seconds, skeleton, root)?;
        self.advance_into(seconds, skeleton, output, scratch)?;
        Ok(motion)
    }

    fn root_motion_for_step(
        &self,
        seconds: f32,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<crate::RootMotion, AnimationError> {
        if !seconds.is_finite() || seconds < 0. {
            return Err(AnimationError::Clip);
        }
        let extract = |state: usize, time: f32, offset: f64, step: f64| {
            let state = &self.states[state];
            let from = f64::from(time) + offset * f64::from(state.speed);
            let to = from + step * f64::from(state.speed);
            state.clip.root_motion_precise(skeleton, root, from, to, state.playback)
        };
        let Some(transition) = &self.transition else {
            return extract(self.current, self.time, 0., f64::from(seconds));
        };
        // Blend only the interval in which both states are active. Compose the
        // remaining target motion in its own local frame after the fade ends.
        let blend_seconds = seconds.min((transition.duration - transition.elapsed).max(0.));
        let mut motion = extract(self.current, self.time, 0., f64::from(blend_seconds))?;
        let source = match transition.source {
            Source::Live { state, time } => extract(state, time, 0., f64::from(blend_seconds))?,
            Source::Frozen(_) => crate::RootMotion::NONE,
        };
        let weight = average_transition_weight(transition.elapsed, transition.duration, blend_seconds);
        if source.rotation.dot(motion.rotation) < 0. {
            motion.rotation = -motion.rotation;
        }
        let blended = crate::RootMotion {
            translation: source.translation.lerp(motion.translation, weight),
            rotation: source.rotation.slerp(motion.rotation, weight).normalize(),
        };
        let tail = f64::from(seconds) - f64::from(blend_seconds);
        if tail == 0. {
            return blended.then(crate::RootMotion::NONE);
        }
        blended.then(extract(self.current, self.time, f64::from(blend_seconds), tail)?)
    }

    /// Advance once, collecting target-state events and extracting motion while
    /// holding the pose root at rest. Errors preserve the machine and clear outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_in_place_with_root_motion_and_events_into<'a>(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<crate::RootMotion, AnimationError> {
        output.clear();
        markers.clear();
        let joint =
            skeleton.joints().get(root).filter(|joint| joint.parent.is_none()).ok_or(AnimationError::Hierarchy)?;
        let motion = self.root_motion_for_step(seconds, skeleton, root)?;
        self.advance_with_events_into(seconds, skeleton, events, limit, output, markers, scratch)?;
        output[root].translation = joint.rest.translation;
        output[root].rotation = joint.rest.rotation;
        Ok(motion)
    }

    /// Advance using the event track bound to the current target state.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_state_events_into<'a>(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        events: &'a StateEventTracks,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<(), AnimationError> {
        output.clear();
        markers.clear();
        let track = events.current(self)?;
        self.advance_with_events_into(seconds, skeleton, track, limit, output, markers, scratch)
    }

    /// Extract root motion and target-state markers using the bound event tracks.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_in_place_with_state_events_into<'a>(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        root: usize,
        events: &'a StateEventTracks,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<crate::RootMotion, AnimationError> {
        output.clear();
        markers.clear();
        let track = events.current(self)?;
        self.advance_in_place_with_root_motion_and_events_into(
            seconds, skeleton, root, track, limit, output, markers, scratch,
        )
    }

    /// Evaluate accumulated time only when due. Skipped frames clear outputs.
    /// A failed evaluation preserves the budget and machine for retry.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_budgeted_in_place_with_root_motion_and_events_into<'a>(
        &mut self,
        delta: f64,
        budget: &mut crate::tick_budget::TickBudget,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<Option<crate::RootMotion>, AnimationError> {
        output.clear();
        markers.clear();
        let mut next = *budget;
        let Some(seconds) = next.advance(delta)? else {
            *budget = next;
            return Ok(None);
        };
        if seconds > f64::from(f32::MAX) {
            return Err(AnimationError::Clip);
        }
        let motion = self.advance_in_place_with_root_motion_and_events_into(
            seconds as f32,
            skeleton,
            root,
            events,
            limit,
            output,
            markers,
            scratch,
        )?;
        *budget = next;
        Ok(Some(motion))
    }

    /// Budgeted in-place evaluation using the current state's bound markers.
    /// Failed evaluation leaves the budget and machine unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_budgeted_with_state_events_into<'a>(
        &mut self,
        delta: f64,
        budget: &mut crate::tick_budget::TickBudget,
        skeleton: &Skeleton,
        root: usize,
        events: &'a StateEventTracks,
        limit: usize,
        output: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
        scratch: &mut PoseScratch,
    ) -> Result<Option<crate::RootMotion>, AnimationError> {
        output.clear();
        markers.clear();
        let track = events.current(self)?;
        self.advance_budgeted_in_place_with_root_motion_and_events_into(
            delta, budget, skeleton, root, track, limit, output, markers, scratch,
        )
    }

    /// Extract motion and hold the pose root at the skeleton's rest transform
    /// for translation and rotation. Apply the returned motion to the entity.
    pub fn advance_in_place_with_root_motion_into(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        root: usize,
        output: &mut Vec<Transform>,
        scratch: &mut PoseScratch,
    ) -> Result<crate::RootMotion, AnimationError> {
        output.clear();
        let joint =
            skeleton.joints().get(root).filter(|joint| joint.parent.is_none()).ok_or(AnimationError::Hierarchy)?;
        let motion = self.advance_with_root_motion_into(seconds, skeleton, root, output, scratch)?;
        output[root].translation = joint.rest.translation;
        output[root].rotation = joint.rest.rotation;
        Ok(motion)
    }

    /// Advance and evaluate into reusable pose buffers. Errors preserve the machine and clear output.
    pub fn advance_into(
        &mut self,
        seconds: f32,
        skeleton: &Skeleton,
        output: &mut Vec<Transform>,
        scratch: &mut PoseScratch,
    ) -> Result<(), AnimationError> {
        output.clear();
        if !seconds.is_finite() || seconds < 0. {
            return Err(AnimationError::Clip);
        }
        let time = advance_state_time(self.time, seconds, &self.states[self.current]);
        // Keep frozen poses in place throughout a transition. Only scalar values
        // need to be saved to roll back a failed evaluation.
        let previous_transition = self.transition.as_ref().map(|t| {
            let live_time = match &t.source {
                Source::Live { time, .. } => Some(*time),
                Source::Frozen(_) => None,
            };
            (t.elapsed, live_time)
        });
        if let Some(t) = &mut self.transition {
            t.elapsed = (f64::from(t.elapsed) + f64::from(seconds)).min(f64::from(t.duration)) as f32;
            if let Source::Live { state, time } = &mut t.source {
                *time = advance_state_time(*time, seconds, &self.states[*state]);
            }
        }
        let completed = if self.transition.as_ref().is_some_and(|t| t.elapsed >= t.duration) {
            self.transition.take()
        } else {
            None
        };
        let old_time = self.time;
        self.time = time;
        match self.pose_into(skeleton, output, scratch) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.time = old_time;
                if let Some(completed) = completed {
                    self.transition = Some(completed);
                }
                if let (Some(t), Some((elapsed, live_time))) = (&mut self.transition, previous_transition) {
                    t.elapsed = elapsed;
                    if let (Source::Live { time, .. }, Some(old)) = (&mut t.source, live_time) {
                        *time = old;
                    }
                }
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Joint, Keyframe};
    use glam::Vec3;

    #[test]
    fn checkpoint_replays_interrupted_blends_and_speeds() {
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "child".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let states = [0., 2., 4.]
            .map(|x| AnimationState {
                clip: AnimationClip::new(
                    1.,
                    vec![
                        vec![],
                        vec![Keyframe {
                            time: 0.,
                            local: Transform { translation: Vec3::X * x, ..Transform::IDENTITY },
                        }],
                    ],
                )
                .unwrap(),
                playback: Playback::Loop,
                speed: 1.,
            })
            .into();
        let mut machine = AnimationMachine::new(states, 0, &skeleton).unwrap();
        machine.transition_to(1, 1., &skeleton).unwrap();
        machine.advance(0.25, &skeleton).unwrap();
        machine.transition_to(2, 1., &skeleton).unwrap();
        let checkpoint = machine.checkpoint();
        let expected = machine.advance(0.25, &skeleton).unwrap();
        machine.set_current_speed(-2.).unwrap();
        machine.seek_current(0.75).unwrap();
        machine.restore(&checkpoint).unwrap();
        assert_eq!(machine.states[2].speed, 1.);
        let actual = machine.advance(0.25, &skeleton).unwrap();
        assert!((actual[1].translation - expected[1].translation).length() < 1e-6);
        let mut other = AnimationMachine::new(
            vec![AnimationState {
                clip: AnimationClip::new(1., vec![vec![], vec![]]).unwrap(),
                playback: Playback::Loop,
                speed: 1.,
            }],
            0,
            &skeleton,
        )
        .unwrap();
        assert!(other.restore(&checkpoint).is_err());
        assert_eq!(other.current_time(), 0.);
    }

    #[test]
    fn phase_seeking_respects_playback_and_preserves_invalid_state() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = [Playback::Loop, Playback::Clamp]
            .map(|playback| AnimationState { clip: AnimationClip::new(2., vec![vec![]]).unwrap(), playback, speed: 1. })
            .into();
        let mut machine = AnimationMachine::new(states, 0, &skeleton).unwrap();
        machine.seek_phase(0.25).unwrap();
        assert_eq!(machine.current_time(), 0.5);
        assert_eq!(machine.current_phase(), 0.25);
        machine.seek_phase(1.).unwrap();
        assert_eq!(machine.current_phase(), 0.);
        machine.transition_to(1, 1., &skeleton).unwrap();
        assert!(machine.seek_phase(f64::NAN).is_err());
        assert!(machine.transition.is_some());
        machine.seek_phase(1.).unwrap();
        assert_eq!(machine.current_phase(), 1.);
        assert!(machine.transition.is_none());
    }

    #[test]
    fn synchronized_transition_preserves_phase_and_crossfade() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = [1., 2., 3.]
            .map(|duration| AnimationState {
                clip: AnimationClip::new(duration, vec![vec![]]).unwrap(),
                playback: Playback::Loop,
                speed: 1.,
            })
            .into();
        let mut machine = AnimationMachine::new(states, 0, &skeleton).unwrap();
        machine.seek_current(0.25).unwrap();
        assert!(machine.transition_synced_to(10, 1., &skeleton).is_err());
        assert_eq!(machine.current_time(), 0.25);
        machine.transition_synced_to(1, 0.5, &skeleton).unwrap();
        assert_eq!(machine.current_time(), 0.5);
        assert!(machine.transition.is_some());
        machine.advance(0.25, &skeleton).unwrap();
        machine.transition_synced_to(2, 0.5, &skeleton).unwrap();
        assert_eq!(machine.current_time(), 1.125);
        assert!(matches!(machine.transition.as_ref().unwrap().source, Source::Frozen(_)));
    }

    #[test]
    fn bound_events_follow_transition_target_and_reject_other_machines() {
        use crate::events::{AnimationEvent, EventTrack};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = || {
            [1., 2.]
                .map(|duration| AnimationState {
                    clip: AnimationClip::new(duration, vec![vec![]]).unwrap(),
                    playback: Playback::Loop,
                    speed: 1.,
                })
                .into()
        };
        let mut machine = AnimationMachine::new(states(), 0, &skeleton).unwrap();
        assert!(StateEventTracks::new(&machine, vec![]).is_err());
        let events = StateEventTracks::new(
            &machine,
            vec![
                EventTrack::new(1., vec![AnimationEvent { time: 0.25, name: "idle".into() }]).unwrap(),
                EventTrack::new(2., vec![AnimationEvent { time: 0.25, name: "walk".into() }]).unwrap(),
            ],
        )
        .unwrap();
        let (mut pose, mut markers, mut scratch) = (Vec::new(), Vec::new(), PoseScratch::default());
        machine.transition_to(1, 1., &skeleton).unwrap();
        machine
            .advance_in_place_with_state_events_into(
                0.5,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(markers[0].event.name, "walk");
        let mut budget = crate::tick_budget::TickBudget::new(0.5).unwrap();
        machine
            .advance_budgeted_with_state_events_into(
                0.,
                &mut budget,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap();
        assert!(machine
            .advance_budgeted_with_state_events_into(
                0.25,
                &mut budget,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap()
            .is_none());
        let before = machine.current_time();
        let budget_before = budget.state();
        assert!(machine
            .advance_budgeted_with_state_events_into(
                1.75,
                &mut budget,
                &skeleton,
                0,
                &events,
                0,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .is_err());
        assert_eq!(machine.current_time(), before);
        assert_eq!(budget.state(), budget_before);
        assert!(pose.is_empty() && markers.is_empty());
        assert!(machine
            .advance_budgeted_with_state_events_into(
                1.75,
                &mut budget,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap()
            .is_some());
        assert_eq!(markers[0].event.name, "walk");

        let mut other = AnimationMachine::new(states(), 0, &skeleton).unwrap();
        assert!(other
            .advance_with_state_events_into(0.5, &skeleton, &events, 1, &mut pose, &mut markers, &mut scratch)
            .is_err());
        assert!(pose.is_empty() && markers.is_empty());
        assert_eq!(other.current_time(), 0.);
    }

    #[test]
    fn budgeted_evaluation_preserves_markers_and_retries_failures() {
        use crate::{
            events::{AnimationEvent, EventTrack},
            tick_budget::TickBudget,
        };
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let mut machine =
            AnimationMachine::new(vec![AnimationState { clip, playback: Playback::Loop, speed: 1. }], 0, &skeleton)
                .unwrap();
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.25, name: "step".into() }]).unwrap();
        let mut budget = TickBudget::new(0.5).unwrap();
        let (mut pose, mut markers, mut scratch) = (Vec::new(), Vec::new(), PoseScratch::default());
        assert!(machine
            .advance_budgeted_with_events_into(
                0.,
                &mut budget,
                &skeleton,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch
            )
            .unwrap());
        assert!(!machine
            .advance_budgeted_with_events_into(
                0.25,
                &mut budget,
                &skeleton,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch
            )
            .unwrap());
        assert!(pose.is_empty());
        assert!(machine
            .advance_budgeted_with_events_into(
                0.25,
                &mut budget,
                &skeleton,
                &events,
                0,
                &mut pose,
                &mut markers,
                &mut scratch
            )
            .is_err());
        assert_eq!(machine.current_time(), 0.);
        assert!(machine
            .advance_budgeted_with_events_into(
                0.25,
                &mut budget,
                &skeleton,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch
            )
            .unwrap());
        assert_eq!(machine.current_time(), 0.5);
        assert_eq!(markers[0].event.name, "step");
    }

    #[test]
    fn seeking_wraps_or_clamps_and_reverse_events_follow_the_target() {
        use crate::events::{AnimationEvent, EventTrack};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = [Playback::Loop, Playback::Clamp]
            .map(|playback| AnimationState { clip: AnimationClip::new(1., vec![vec![]]).unwrap(), playback, speed: 1. })
            .into();
        let mut machine = AnimationMachine::new(states, 0, &skeleton).unwrap();
        machine.transition_to(1, 2., &skeleton).unwrap();
        assert!(machine.seek_current(f64::NAN).is_err());
        assert!(machine.transition.is_some());
        machine.seek_current(3.).unwrap();
        assert_eq!(machine.current_time(), 1.);
        assert!(machine.transition.is_none());
        machine.transition_to(0, 1., &skeleton).unwrap();
        machine.seek_current(-0.25).unwrap();
        assert_eq!(machine.current_time(), 0.75);
        assert!(machine.set_current_speed(f32::INFINITY).is_err());
        machine.set_current_speed(-1.).unwrap();
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let (mut pose, mut markers, mut scratch) = (Vec::new(), Vec::new(), PoseScratch::default());
        machine.advance_with_events_into(0.5, &skeleton, &events, 1, &mut pose, &mut markers, &mut scratch).unwrap();
        assert_eq!(machine.current_time(), 0.25);
        assert_eq!(markers[0].event.name, "step");
    }

    #[test]
    fn in_place_motion_and_events_advance_together() {
        use crate::events::{AnimationEvent, EventTrack};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![
                Keyframe { time: 0., local: Transform::IDENTITY },
                Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
            ]],
        )
        .unwrap();
        let mut machine =
            AnimationMachine::new(vec![AnimationState { clip, playback: Playback::Loop, speed: 1. }], 0, &skeleton)
                .unwrap();
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.25, name: "step".into() }]).unwrap();
        let mut pose = Vec::new();
        let mut markers = Vec::new();
        let mut scratch = PoseScratch::default();
        assert!(machine
            .advance_in_place_with_root_motion_and_events_into(
                0.5,
                &skeleton,
                0,
                &events,
                0,
                &mut pose,
                &mut markers,
                &mut scratch
            )
            .is_err());
        assert!(pose.is_empty() && markers.is_empty());
        let motion = machine
            .advance_in_place_with_root_motion_and_events_into(
                0.5,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap();
        assert!((motion.translation.x - 0.5).abs() < 1e-5);
        assert_eq!(pose[0].translation, Vec3::ZERO);
        assert_eq!(markers[0].event.name, "step");
    }

    #[test]
    fn state_events_follow_target_and_roll_back_on_failure() {
        use crate::events::{AnimationEvent, EventTrack};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = (0..2)
            .map(|_| AnimationState {
                clip: AnimationClip::new(1., vec![vec![]]).unwrap(),
                playback: Playback::Loop,
                speed: 1.,
            })
            .collect();
        let mut machine = AnimationMachine::new(states, 0, &skeleton).unwrap();
        machine.transition_to(1, 2., &skeleton).unwrap();
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.25, name: "step".into() }]).unwrap();
        let wrong = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "child".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let mut pose = Vec::new();
        let mut markers = Vec::new();
        let mut scratch = PoseScratch::default();
        assert!(machine
            .advance_with_events_into(0.5, &skeleton, &events, 0, &mut pose, &mut markers, &mut scratch)
            .is_err());
        assert!(machine
            .advance_with_events_into(0.5, &wrong, &events, 1, &mut pose, &mut markers, &mut scratch)
            .is_err());
        assert!(pose.is_empty() && markers.is_empty());
        machine.advance_with_events_into(0.5, &skeleton, &events, 1, &mut pose, &mut markers, &mut scratch).unwrap();
        assert_eq!(markers.len(), 1);
        assert_eq!(markers[0].event.name, "step");
    }

    #[test]
    fn budgeted_motion_preserves_time_and_retries_event_overflow() {
        use crate::{
            events::{AnimationEvent, EventTrack},
            tick_budget::TickBudget,
        };
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![
                Keyframe { time: 0., local: Transform::IDENTITY },
                Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
            ]],
        )
        .unwrap();
        let mut machine =
            AnimationMachine::new(vec![AnimationState { clip, playback: Playback::Loop, speed: 1. }], 0, &skeleton)
                .unwrap();
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.25, name: "step".into() }]).unwrap();
        let mut budget = TickBudget::new(0.5).unwrap();
        let (mut pose, mut markers, mut scratch) = (Vec::new(), Vec::new(), PoseScratch::default());
        machine
            .advance_budgeted_in_place_with_root_motion_and_events_into(
                0.,
                &mut budget,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap();
        assert!(machine
            .advance_budgeted_in_place_with_root_motion_and_events_into(
                0.25,
                &mut budget,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap()
            .is_none());
        assert!(machine
            .advance_budgeted_in_place_with_root_motion_and_events_into(
                0.25,
                &mut budget,
                &skeleton,
                0,
                &events,
                0,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .is_err());
        assert_eq!(machine.current_time(), 0.);
        let motion = machine
            .advance_budgeted_in_place_with_root_motion_and_events_into(
                0.25,
                &mut budget,
                &skeleton,
                0,
                &events,
                1,
                &mut pose,
                &mut markers,
                &mut scratch,
            )
            .unwrap()
            .unwrap();
        assert!(motion.translation.abs_diff_eq(Vec3::X * 0.5, 1e-5));
        assert_eq!(markers.len(), 1);
        assert_eq!(pose[0].translation, Vec3::ZERO);
    }

    #[test]
    fn reverse_step_rounding_stays_inside_loop() {
        let state = AnimationState {
            clip: AnimationClip::new(1., vec![vec![]]).unwrap(),
            playback: Playback::Loop,
            speed: -1e-8,
        };
        let time = advance_state_time(0., 1., &state);
        assert!((0. ..1.).contains(&time));
        assert_eq!(time, 0.);
    }

    #[test]
    fn crossing_fade_composes_target_tail_in_local_frame() {
        use glam::Quat;
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let make_machine = || {
            let states = [0.3, 1.2].map(|angle| AnimationState {
                clip: AnimationClip::new(
                    1.,
                    vec![vec![
                        Keyframe { time: 0., local: Transform::IDENTITY },
                        Keyframe {
                            time: 1.,
                            local: Transform {
                                translation: Vec3::X * 2.,
                                rotation: Quat::from_rotation_y(angle),
                                ..Transform::IDENTITY
                            },
                        },
                    ]],
                )
                .unwrap(),
                playback: Playback::Loop,
                speed: 1.,
            });
            let mut machine = AnimationMachine::new(states.into(), 0, &skeleton).unwrap();
            machine.transition_to(1, 0.5, &skeleton).unwrap();
            machine
        };
        let (mut whole, mut split) = (make_machine(), make_machine());
        let (mut pose, mut scratch) = (Vec::new(), PoseScratch::default());
        let a = whole.advance_with_root_motion_into(1.25, &skeleton, 0, &mut pose, &mut scratch).unwrap();
        let b = split.advance_with_root_motion_into(0.5, &skeleton, 0, &mut pose, &mut scratch).unwrap();
        let c = split.advance_with_root_motion_into(0.75, &skeleton, 0, &mut pose, &mut scratch).unwrap();
        let expected = b.then(c).unwrap();
        assert!(a.translation.abs_diff_eq(expected.translation, 1e-5));
        assert!(a.rotation.abs_diff_eq(expected.rotation, 1e-5));
    }

    #[test]
    fn root_motion_blends_live_states_and_preserves_machine_on_error() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = [1., 3.].map(|distance| AnimationState {
            clip: AnimationClip::new(
                1.,
                vec![vec![
                    Keyframe { time: 0., local: Transform::IDENTITY },
                    Keyframe { time: 1., local: Transform { translation: Vec3::X * distance, ..Transform::IDENTITY } },
                ]],
            )
            .unwrap(),
            playback: Playback::Loop,
            speed: 1.,
        });
        let mut machine = AnimationMachine::new(states.into(), 0, &skeleton).unwrap();
        machine.transition_to(1, 2., &skeleton).unwrap();
        let mut output = Vec::new();
        let mut scratch = PoseScratch::default();
        assert!(machine.advance_with_root_motion_into(0.5, &skeleton, 1, &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
        let motion = machine.advance_with_root_motion_into(0.5, &skeleton, 0, &mut output, &mut scratch).unwrap();
        assert!((motion.translation.x - 0.625).abs() < 1e-5);
        let crossing = machine.advance_with_root_motion_into(3., &skeleton, 0, &mut output, &mut scratch).unwrap();
        assert!((crossing.translation.x - 7.875).abs() < 1e-5);
        let in_place =
            machine.advance_in_place_with_root_motion_into(0.25, &skeleton, 0, &mut output, &mut scratch).unwrap();
        assert!((in_place.translation.x - 0.75).abs() < 1e-5);
        assert_eq!(output[0].translation, skeleton.joints()[0].rest.translation);
        assert_eq!(output[0].rotation, skeleton.joints()[0].rest.rotation);
    }

    #[test]
    fn looping_states_preserve_small_steps_after_long_playback() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![
                Keyframe { time: 0., local: Transform::IDENTITY },
                Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
            ]],
        )
        .unwrap();
        let mut machine =
            AnimationMachine::new(vec![AnimationState { clip, playback: Playback::Loop, speed: 1. }], 0, &skeleton)
                .unwrap();
        machine.advance(16_777_216., &skeleton).unwrap();
        let pose = machine.advance(0.25, &skeleton).unwrap();
        assert_eq!(pose[0].translation, Vec3::X * 0.25);
    }

    #[test]
    fn interrupted_crossfade_keeps_pose_continuous() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let states = [0., 4., 8.]
            .map(|x| AnimationState {
                clip: AnimationClip::new(
                    1.,
                    vec![vec![Keyframe {
                        time: 0.,
                        local: Transform { translation: Vec3::X * x, ..Transform::IDENTITY },
                    }]],
                )
                .unwrap(),
                playback: Playback::Loop,
                speed: 1.,
            })
            .into();
        let mut machine = AnimationMachine::new(states, 0, &skeleton).unwrap();
        machine.transition_to(1, 2., &skeleton).unwrap();
        let halfway = machine.advance(1., &skeleton).unwrap();
        assert_eq!(halfway[0].translation, Vec3::X * 2.);
        let mut output = Vec::with_capacity(8);
        let pointer = output.as_ptr();
        let mut scratch = PoseScratch::default();
        machine.pose_into(&skeleton, &mut output, &mut scratch).unwrap();
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(output[0].translation, halfway[0].translation);
        machine.transition_to(2, 2., &skeleton).unwrap();
        assert_eq!(machine.pose(&skeleton).unwrap()[0].translation, halfway[0].translation);
        let wrong = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "child".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        for delta in [0.5, 3.] {
            assert!(machine.advance_into(delta, &wrong, &mut output, &mut scratch).is_err());
            assert!(output.is_empty());
            assert_eq!(machine.pose(&skeleton).unwrap()[0].translation, halfway[0].translation);
        }
        machine.advance_into(2., &skeleton, &mut output, &mut scratch).unwrap();
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(output[0].translation, Vec3::X * 8.);
        assert!(machine.advance_into(f32::NAN, &skeleton, &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
        assert!(machine.advance(f32::NAN, &skeleton).is_err());
        assert_eq!(machine.current(), 2);
    }
}
