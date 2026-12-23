//! Playback clock for independently controlled animation instances.
use crate::{AnimationClip, AnimationError, Playback, Skeleton, Transform};

#[derive(Clone)]
pub struct PlaybackClock {
    duration: f64,
    mode: Playback,
    time: f64,
    speed: f64,
    paused: bool,
}

/// Playback state for replay and rollback. Loop time remains unwrapped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaybackState {
    pub duration: f64,
    pub mode: Playback,
    pub time: f64,
    pub speed: f64,
    pub paused: bool,
}

impl PlaybackState {
    fn valid(self) -> bool {
        self.duration.is_finite()
            && self.duration > 0.
            && self.time.is_finite()
            && self.speed.is_finite()
            && (self.mode != Playback::Clamp || (0. ..=self.duration).contains(&self.time))
    }

    /// Encode a versioned little-endian replay checkpoint.
    pub fn to_bytes(self) -> Result<[u8; 30], AnimationError> {
        if !self.valid() {
            return Err(AnimationError::Clip);
        }
        let mut bytes = [0; 30];
        bytes[..4].copy_from_slice(b"GVP1");
        bytes[4] = match self.mode {
            Playback::Clamp => 0,
            Playback::Loop => 1,
        };
        bytes[5] = u8::from(self.paused);
        bytes[6..14].copy_from_slice(&self.duration.to_le_bytes());
        bytes[14..22].copy_from_slice(&self.time.to_le_bytes());
        bytes[22..30].copy_from_slice(&self.speed.to_le_bytes());
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        if bytes.len() != 30 || &bytes[..4] != b"GVP1" || bytes[4] > 1 || bytes[5] > 1 {
            return Err(AnimationError::Clip);
        }
        let number = |range: std::ops::Range<usize>| -> Result<f64, AnimationError> {
            Ok(f64::from_le_bytes(bytes[range].try_into().map_err(|_| AnimationError::Clip)?))
        };
        let state = Self {
            duration: number(6..14)?,
            time: number(14..22)?,
            speed: number(22..30)?,
            mode: if bytes[4] == 0 { Playback::Clamp } else { Playback::Loop },
            paused: bytes[5] != 0,
        };
        if !state.valid() {
            return Err(AnimationError::Clip);
        }
        Ok(state)
    }
}

impl PlaybackClock {
    pub fn state(&self) -> PlaybackState {
        PlaybackState {
            duration: self.duration,
            mode: self.mode,
            time: self.time,
            speed: self.speed,
            paused: self.paused,
        }
    }

    /// Restore a compatible checkpoint. Invalid state leaves the clock unchanged.
    pub fn restore(&mut self, state: PlaybackState) -> Result<(), AnimationError> {
        if !state.valid() || state.duration != self.duration || state.mode != self.mode {
            return Err(AnimationError::Clip);
        }
        self.time = state.time;
        self.speed = state.speed;
        self.paused = state.paused;
        Ok(())
    }
    /// Advance once, extracting motion, markers and an in-place pose together.
    /// Any failure restores the playback clock.
    pub fn advance_character_frame<'a>(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
    ) -> Result<(Vec<Transform>, crate::RootMotion, Vec<crate::events::EventOccurrence<'a>>), AnimationError> {
        let mut pose = Vec::new();
        let (motion, markers) =
            self.advance_character_frame_into(delta, clip, skeleton, root, events, limit, &mut pose)?;
        Ok((pose, motion, markers))
    }

    /// Advance into a reusable pose buffer. On error the clock is restored
    /// and the buffer is cleared.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_character_frame_into<'a>(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
        pose: &mut Vec<Transform>,
    ) -> Result<(crate::RootMotion, Vec<crate::events::EventOccurrence<'a>>), AnimationError> {
        let mut markers = Vec::new();
        let motion =
            self.advance_character_frame_with_buffers(delta, clip, skeleton, root, events, limit, pose, &mut markers)?;
        Ok((motion, markers))
    }

    /// Advance with reusable pose and marker buffers. Errors restore the
    /// clock and clear both buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_character_frame_with_buffers<'a>(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
        pose: &mut Vec<Transform>,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
    ) -> Result<crate::RootMotion, AnimationError> {
        let previous = self.time;
        let result = (|| {
            let motion =
                self.advance_with_motion_and_events_into(delta, clip, skeleton, root, events, limit, markers)?;
            self.sample_in_place_into(clip, skeleton, root, pose)?;
            Ok(motion)
        })();
        if result.is_err() {
            self.time = previous;
            pose.clear();
            markers.clear();
        }
        result
    }

    /// Sample into caller-owned storage, clearing it on error.
    pub fn sample_into(
        &self,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        output: &mut Vec<Transform>,
    ) -> Result<(), AnimationError> {
        if f64::from(clip.duration()) != self.duration {
            output.clear();
            return Err(AnimationError::Clip);
        }
        clip.sample_into(skeleton, self.sample_time() as f32, self.mode, output)
    }

    /// Sample a pose with root translation and rotation held at the clip start.
    /// Apply extracted root motion to the character entity separately.
    pub fn sample_in_place(
        &self,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<Vec<Transform>, AnimationError> {
        let mut pose = Vec::new();
        self.sample_in_place_into(clip, skeleton, root, &mut pose)?;
        Ok(pose)
    }

    /// Sample an in-place pose into reusable storage. Errors clear the buffer.
    pub fn sample_in_place_into(
        &self,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
        pose: &mut Vec<Transform>,
    ) -> Result<(), AnimationError> {
        let result = (|| {
            if skeleton.joints().get(root).is_none_or(|joint| joint.parent.is_some()) {
                return Err(AnimationError::Hierarchy);
            }
            self.sample_into(clip, skeleton, pose)?;
            let start = clip.sample_joint(skeleton, root, 0.)?;
            pose[root].translation = start.translation;
            pose[root].rotation = start.rotation;
            Ok(())
        })();
        if result.is_err() {
            pose.clear();
        }
        result
    }

    /// Advance once for both root motion and markers. Errors preserve the clock.
    pub fn advance_with_motion_and_events<'a>(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
    ) -> Result<(crate::RootMotion, Vec<crate::events::EventOccurrence<'a>>), AnimationError> {
        let mut markers = Vec::new();
        let motion =
            self.advance_with_motion_and_events_into(delta, clip, skeleton, root, events, limit, &mut markers)?;
        Ok((motion, markers))
    }

    /// Advance with reusable marker storage. Errors restore the clock and
    /// clear the marker buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_motion_and_events_into<'a>(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
        events: &'a crate::events::EventTrack,
        limit: usize,
        markers: &mut Vec<crate::events::EventOccurrence<'a>>,
    ) -> Result<crate::RootMotion, AnimationError> {
        markers.clear();
        if f64::from(clip.duration()) != self.duration || events.duration() != self.duration {
            return Err(AnimationError::Clip);
        }
        let (from, to) = self.advance(delta)?;
        let result = (|| {
            let motion = clip.root_motion_precise(skeleton, root, from, to, self.mode)?;
            events.between_into(from, to, self.mode, limit, markers)?;
            Ok(motion)
        })();
        if result.is_err() {
            self.time = from;
        }
        result
    }

    /// Advance and extract root motion over the same unwrapped interval.
    pub fn advance_with_root_motion(
        &mut self,
        delta: f64,
        clip: &AnimationClip,
        skeleton: &Skeleton,
        root: usize,
    ) -> Result<crate::RootMotion, AnimationError> {
        if f64::from(clip.duration()) != self.duration {
            return Err(AnimationError::Clip);
        }
        let (from, to) = self.advance(delta)?;
        match clip.root_motion_precise(skeleton, root, from, to, self.mode) {
            Ok(motion) => Ok(motion),
            Err(error) => {
                self.time = from;
                Err(error)
            }
        }
    }

    /// Advance and collect crossed markers. An event error leaves the clock unchanged.
    pub fn advance_with_events<'a>(
        &mut self,
        delta: f64,
        events: &'a crate::events::EventTrack,
        limit: usize,
    ) -> Result<Vec<crate::events::EventOccurrence<'a>>, AnimationError> {
        if events.duration() != self.duration {
            return Err(AnimationError::Clip);
        }
        let (from, to) = self.advance(delta)?;
        match events.between(from, to, self.mode, limit) {
            Ok(markers) => Ok(markers),
            Err(error) => {
                self.time = from;
                Err(error)
            }
        }
    }

    /// Advance and collect selected markers. A traversal or event-limit error
    /// restores the clock and clears the output.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_filtered_events_into<'a>(
        &mut self,
        delta: f64,
        events: &'a crate::events::EventTrack,
        limit: usize,
        max_cycle_span: u32,
        output: &mut Vec<crate::events::EventOccurrence<'a>>,
        include: impl FnMut(&crate::events::AnimationEvent) -> bool,
    ) -> Result<(), AnimationError> {
        output.clear();
        if events.duration() != self.duration {
            return Err(AnimationError::Clip);
        }
        let (from, to) = self.advance(delta)?;
        let result = events.between_filtered_into(from, to, self.mode, limit, max_cycle_span, output, include);
        if result.is_err() {
            self.time = from;
        }
        result
    }

    pub fn for_clip(clip: &AnimationClip, mode: Playback) -> Result<Self, AnimationError> {
        Self::new(f64::from(clip.duration()), mode)
    }

    /// Sample a clip with the same duration as this clock.
    pub fn sample(&self, clip: &AnimationClip, skeleton: &Skeleton) -> Result<Vec<Transform>, AnimationError> {
        let mut output = Vec::new();
        self.sample_into(clip, skeleton, &mut output)?;
        Ok(output)
    }

    pub fn new(duration: f64, mode: Playback) -> Result<Self, AnimationError> {
        if !duration.is_finite() || duration <= 0. {
            return Err(AnimationError::Clip);
        }
        Ok(Self { duration, mode, time: 0., speed: 1., paused: false })
    }

    pub fn set_speed(&mut self, speed: f64) -> Result<(), AnimationError> {
        if !speed.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.speed = speed;
        Ok(())
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn seek(&mut self, time: f64) -> Result<(), AnimationError> {
        if !time.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.time = match self.mode {
            Playback::Clamp => time.clamp(0., self.duration),
            Playback::Loop => time,
        };
        Ok(())
    }

    /// Align this clock's normalized clip phase with another clock.
    /// Speed and pause state are preserved. Looping clocks restart at the
    /// corresponding phase of their first cycle.
    pub fn sync_phase_from(&mut self, source: &PlaybackClock) -> Result<(), AnimationError> {
        let phase = source.sample_time() / source.duration;
        self.seek(phase * self.duration)
    }

    /// Return the traversed unwrapped interval for event and root motion sampling.
    pub fn advance(&mut self, delta: f64) -> Result<(f64, f64), AnimationError> {
        if !delta.is_finite() || delta < 0. {
            return Err(AnimationError::Clip);
        }
        let from = self.time;
        if !self.paused {
            self.seek(from + delta * self.speed)?;
        }
        Ok((from, self.time))
    }

    /// Clip duration in seconds.
    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Playback mode used for wrapping and clamping.
    pub fn mode(&self) -> Playback {
        self.mode
    }

    pub fn sample_time(&self) -> f64 {
        match self.mode {
            Playback::Clamp => self.time,
            Playback::Loop => self.time.rem_euclid(self.duration),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::{AnimationEvent, EventTrack};

    #[test]
    fn phase_sync_handles_reverse_and_different_durations() {
        let mut source = PlaybackClock::new(2., Playback::Loop).unwrap();
        source.seek(-0.5).unwrap();
        let mut target = PlaybackClock::new(4., Playback::Loop).unwrap();
        target.set_speed(-2.).unwrap();
        target.set_paused(true);
        target.sync_phase_from(&source).unwrap();
        assert_eq!(target.state().time, 3.);
        assert_eq!(target.state().speed, -2.);
        assert!(target.state().paused);
        let mut clamped = PlaybackClock::new(2., Playback::Clamp).unwrap();
        clamped.seek(2.).unwrap();
        target.sync_phase_from(&clamped).unwrap();
        assert_eq!(target.sample_time(), 0.);
        let mut clamped_target = PlaybackClock::new(4., Playback::Clamp).unwrap();
        clamped_target.sync_phase_from(&clamped).unwrap();
        assert_eq!(clamped_target.sample_time(), 4.);
    }

    #[test]
    fn filtered_event_advance_rolls_back_on_limit() {
        use crate::events::{AnimationEvent, EventTrack};
        let events = EventTrack::new(2., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let mut clock = PlaybackClock::new(2., Playback::Loop).unwrap();
        let before = clock.state();
        let mut output = Vec::new();
        assert!(clock.advance_with_filtered_events_into(1., &events, 0, 1, &mut output, |_| true).is_err());
        assert_eq!(clock.state(), before);
        assert!(output.is_empty());
        clock.advance_with_filtered_events_into(1., &events, 1, 1, &mut output, |_| true).unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(clock.state().time, 1.);
    }

    #[test]
    fn checkpoint_restores_unwrapped_reverse_playback() {
        let mut clock = PlaybackClock::new(2., Playback::Loop).unwrap();
        clock.seek(-5.5).unwrap();
        clock.set_speed(-2.).unwrap();
        clock.set_paused(true);
        let checkpoint = clock.state();
        let bytes = checkpoint.to_bytes().unwrap();
        assert_eq!(PlaybackState::from_bytes(&bytes).unwrap(), checkpoint);
        assert!(PlaybackState::from_bytes(&bytes[..29]).is_err());
        let mut corrupt = bytes;
        corrupt[4] = 2;
        assert!(PlaybackState::from_bytes(&corrupt).is_err());
        corrupt = bytes;
        corrupt[22..30].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(PlaybackState::from_bytes(&corrupt).is_err());
        clock.seek(10.).unwrap();
        clock.set_speed(1.).unwrap();
        clock.set_paused(false);
        clock.restore(checkpoint).unwrap();
        assert_eq!(clock.state(), checkpoint);
        assert_eq!(clock.advance(1.).unwrap(), (-5.5, -5.5));
        clock.set_paused(false);
        assert_eq!(clock.advance(1.).unwrap(), (-5.5, -7.5));
        let previous = clock.state();
        assert!(clock.restore(PlaybackState { speed: f64::NAN, ..checkpoint }).is_err());
        assert!(clock.restore(PlaybackState { mode: Playback::Clamp, ..checkpoint }).is_err());
        assert_eq!(clock.state(), previous);
        let mut clamped = PlaybackClock::new(2., Playback::Clamp).unwrap();
        assert!(clamped.restore(PlaybackState { mode: Playback::Clamp, ..checkpoint }).is_err());
        assert_eq!(clamped.sample_time(), 0.);
    }

    #[test]
    fn combined_step_rolls_back_when_events_exceed_limit() {
        use crate::{Joint, Keyframe, Vec3};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let end = Transform { translation: Vec3::X, ..Transform::IDENTITY };
        let clip = AnimationClip::new(
            1.,
            vec![vec![Keyframe { time: 0., local: Transform::IDENTITY }, Keyframe { time: 1., local: end }]],
        )
        .unwrap();
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop).unwrap();
        assert!(clock.advance_with_motion_and_events(1.5, &clip, &skeleton, 0, &events, 1).is_err());
        assert_eq!(clock.sample_time(), 0.);
        let (motion, markers) = clock.advance_with_motion_and_events(1.5, &clip, &skeleton, 0, &events, 2).unwrap();
        assert!((motion.translation.x - 1.5).abs() < 0.001);
        assert_eq!(markers.len(), 2);
        clock.seek(0.).unwrap();
        assert!(clock.advance_character_frame(1.5, &clip, &skeleton, 0, &events, 1).is_err());
        assert_eq!(clock.sample_time(), 0.);
        let (pose, motion, markers) = clock.advance_character_frame(1.5, &clip, &skeleton, 0, &events, 2).unwrap();
        assert_eq!(pose[0].translation, Vec3::ZERO);
        assert!((motion.translation.x - 1.5).abs() < 0.001);
        assert_eq!(markers.len(), 2);
        clock.seek(0.).unwrap();
        let mut reusable = Vec::with_capacity(8);
        let pointer = reusable.as_ptr();
        clock.advance_with_motion_and_events_into(1.5, &clip, &skeleton, 0, &events, 2, &mut reusable).unwrap();
        assert_eq!(reusable.as_ptr(), pointer);
        assert_eq!(reusable.len(), 2);
        clock.seek(0.).unwrap();
        assert!(clock
            .advance_with_motion_and_events_into(1.5, &clip, &skeleton, 0, &events, 1, &mut reusable)
            .is_err());
        assert!(reusable.is_empty());
        assert_eq!(clock.sample_time(), 0.);
        clock.seek(0.5).unwrap();
        let mut buffer = Vec::with_capacity(8);
        let pointer = buffer.as_ptr();
        clock.sample_into(&clip, &skeleton, &mut buffer).unwrap();
        assert_eq!(buffer.as_ptr(), pointer);
        assert_eq!(buffer[0].translation, Vec3::X * 0.5);
        clock.sample_in_place_into(&clip, &skeleton, 0, &mut buffer).unwrap();
        assert_eq!(buffer.as_ptr(), pointer);
        assert_eq!(buffer[0].translation, Vec3::ZERO);
        assert!(clock.sample_in_place_into(&clip, &skeleton, 1, &mut buffer).is_err());
        assert!(buffer.is_empty());
        clock.seek(0.).unwrap();
        let marker_pointer = reusable.as_ptr();
        let motion = clock
            .advance_character_frame_with_buffers(1.5, &clip, &skeleton, 0, &events, 2, &mut buffer, &mut reusable)
            .unwrap();
        assert_eq!(buffer.as_ptr(), pointer);
        assert_eq!(reusable.as_ptr(), marker_pointer);
        assert!((motion.translation.x - 1.5).abs() < 0.001);
        clock.seek(0.).unwrap();
        assert!(clock
            .advance_character_frame_with_buffers(1.5, &clip, &skeleton, 0, &events, 1, &mut buffer, &mut reusable,)
            .is_err());
        assert!(buffer.is_empty() && reusable.is_empty());
        assert_eq!(clock.sample_time(), 0.);
        clock.seek(0.).unwrap();
        assert!(clock.advance_character_frame_into(1.5, &clip, &skeleton, 0, &events, 1, &mut buffer).is_err());
        assert_eq!(clock.sample_time(), 0.);
        assert!(buffer.is_empty());
        let (motion, markers) =
            clock.advance_character_frame_into(1.5, &clip, &skeleton, 0, &events, 2, &mut buffer).unwrap();
        assert_eq!(buffer.as_ptr(), pointer);
        assert_eq!(buffer[0].translation, Vec3::ZERO);
        assert!((motion.translation.x - 1.5).abs() < 0.001);
        assert_eq!(markers.len(), 2);
    }

    #[test]
    fn root_motion_advances_and_rolls_back_on_invalid_root() {
        use crate::{Joint, Keyframe, Vec3};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let end = Transform { translation: Vec3::X, ..Transform::IDENTITY };
        let clip = AnimationClip::new(
            1.,
            vec![vec![Keyframe { time: 0., local: Transform::IDENTITY }, Keyframe { time: 1., local: end }]],
        )
        .unwrap();
        let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop).unwrap();
        assert!(clock.advance_with_root_motion(0.5, &clip, &skeleton, 1).is_err());
        assert_eq!(clock.sample_time(), 0.);
        let motion = clock.advance_with_root_motion(2.5, &clip, &skeleton, 0).unwrap();
        assert!((motion.translation.x - 2.5).abs() < 0.001);
    }

    #[test]
    fn root_motion_retains_small_steps_after_many_loops() {
        use crate::{Joint, Keyframe, Vec3};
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
        let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop).unwrap();
        clock.seek(100_000.25).unwrap();
        let motion = clock.advance_with_root_motion(0.001, &clip, &skeleton, 0).unwrap();
        assert!((motion.translation.x - 0.001).abs() < 1e-6);
        clock.set_speed(-1.).unwrap();
        let reverse = clock.advance_with_root_motion(0.001, &clip, &skeleton, 0).unwrap();
        assert!((reverse.translation.x + 0.001).abs() < 1e-6);
    }

    #[test]
    fn looping_reverse_and_pause() {
        let mut clock = PlaybackClock::new(2., Playback::Loop).unwrap();
        assert_eq!(clock.advance(2.5).unwrap(), (0., 2.5));
        assert_eq!(clock.sample_time(), 0.5);
        clock.set_speed(-1.).unwrap();
        clock.advance(1.).unwrap();
        assert_eq!(clock.sample_time(), 1.5);
        clock.set_paused(true);
        assert_eq!(clock.advance(10.).unwrap(), (1.5, 1.5));
    }

    #[test]
    fn event_limit_rolls_back_clock() {
        let track = EventTrack::new(2., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let mut clock = PlaybackClock::new(2., Playback::Loop).unwrap();
        assert!(clock.advance_with_events(3., &track, 1).is_err());
        assert_eq!(clock.sample_time(), 0.);
        assert_eq!(clock.advance_with_events(3., &track, 2).unwrap().len(), 2);
    }
}
