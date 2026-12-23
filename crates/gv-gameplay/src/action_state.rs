//! Input transitions retained until the next simulation tick.
use crate::{Action, InputMap};
use std::collections::HashSet;

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ActionFrame {
    pub held: Vec<Action>,
    pub pressed: Vec<Action>,
    pub released: Vec<Action>,
}

/// Tick-indexed input recording for deterministic simulation replays.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ActionRecording {
    frames: Vec<ActionFrame>,
}

/// Seekable playback over a fixed-tick input recording.
pub struct ActionReplay<'a> {
    recording: &'a ActionRecording,
    next_tick: usize,
}

impl<'a> ActionReplay<'a> {
    pub fn new(recording: &'a ActionRecording) -> Self {
        Self { recording, next_tick: 0 }
    }

    pub fn next_tick(&self) -> u64 {
        self.next_tick as u64
    }

    pub fn remaining(&self) -> usize {
        self.recording.len() - self.next_tick
    }

    /// Seek to the next tick to be consumed. The end position is valid.
    pub fn seek(&mut self, tick: u64) -> Result<(), &'static str> {
        let tick = usize::try_from(tick).map_err(|_| "Replay tick out of range")?;
        if tick > self.recording.len() {
            return Err("Replay tick out of range");
        }
        self.next_tick = tick;
        Ok(())
    }

    /// Consume a tick only after the simulation accepts it. Failed steps
    /// can be retried with the same input.
    pub fn step<T, E>(&mut self, apply: impl FnOnce(u64, &ActionFrame) -> Result<T, E>) -> Result<Option<T>, E> {
        let Some(frame) = self.recording.frames.get(self.next_tick) else { return Ok(None) };
        let result = apply(self.next_tick as u64, frame)?;
        self.next_tick += 1;
        Ok(Some(result))
    }
}

impl<'a> Iterator for ActionReplay<'a> {
    type Item = (u64, &'a ActionFrame);

    fn next(&mut self) -> Option<Self::Item> {
        let tick = self.next_tick;
        let frame = self.recording.frames.get(tick)?;
        self.next_tick += 1;
        Some((tick as u64, frame))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = self.remaining();
        (count, Some(count))
    }
}

impl ExactSizeIterator for ActionReplay<'_> {}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn replay_seeks_and_rewinds_without_skipping_ticks() {
        let mut recording = ActionRecording::default();
        recording.record(0, ActionFrame::default()).unwrap();
        recording.record(1, ActionFrame { pressed: vec![Action::Jump], ..Default::default() }).unwrap();
        let mut replay = ActionReplay::new(&recording);
        assert_eq!(replay.len(), 2);
        assert_eq!(replay.next().unwrap().0, 0);
        assert!(replay.seek(3).is_err());
        assert_eq!(replay.next_tick(), 1);
        assert_eq!(replay.next().unwrap().1.pressed, [Action::Jump]);
        assert!(replay.next().is_none());
        replay.seek(0).unwrap();
        assert_eq!(replay.next().unwrap().0, 0);
        replay.seek(2).unwrap();
        assert_eq!(replay.remaining(), 0);
        replay.seek(1).unwrap();
        assert_eq!(replay.step(|_, _| Err::<(), _>("blocked")), Err("blocked"));
        assert_eq!(replay.next_tick(), 1);
        assert_eq!(
            replay.step(|tick, frame| Ok::<_, &str>((tick, frame.pressed.clone()))).unwrap(),
            Some((1, vec![Action::Jump]))
        );
        assert_eq!(replay.step(|_, _| Ok::<_, &str>(())).unwrap(), None);
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordingFile {
    version: u32,
    frames: Vec<ActionFrame>,
}

const MAX_RECORDING_BYTES: usize = 32 * 1024 * 1024;
const MAX_RECORDING_TICKS: usize = 1_000_000;

fn valid_frame(frame: &ActionFrame) -> bool {
    [&frame.held, &frame.pressed, &frame.released].iter().all(|actions| {
        let unique: HashSet<_> = actions.iter().copied().collect();
        unique.len() == actions.len()
    })
}

impl ActionRecording {
    /// Encode a versioned recording for storage.
    pub fn to_json(&self) -> Result<String, String> {
        let file = RecordingFile { version: 1, frames: self.frames.clone() };
        let json = serde_json::to_string(&file).map_err(|e| e.to_string())?;
        if json.len() > MAX_RECORDING_BYTES {
            return Err("Recording exceeds byte limit".into());
        }
        Ok(json)
    }

    /// Load a bounded recording and reject unsupported versions or duplicate actions.
    pub fn from_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_RECORDING_BYTES {
            return Err("Recording exceeds byte limit".into());
        }
        let file: RecordingFile = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if file.version != 1 || file.frames.len() > MAX_RECORDING_TICKS || !file.frames.iter().all(valid_frame) {
            return Err("Invalid input recording".into());
        }
        Ok(Self { frames: file.frames })
    }

    pub fn record(&mut self, tick: u64, frame: ActionFrame) -> Result<(), &'static str> {
        if usize::try_from(tick).ok() != Some(self.frames.len()) {
            return Err("Input ticks must be contiguous from zero");
        }
        if self.frames.len() >= MAX_RECORDING_TICKS || !valid_frame(&frame) {
            return Err("Invalid frame or recording limit exceeded");
        }
        self.frames.push(frame);
        Ok(())
    }

    pub fn frame(&self, tick: u64) -> Option<&ActionFrame> {
        self.frames.get(usize::try_from(tick).ok()?)
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

impl ActionFrame {
    /// Map digital actions to a world-space character command. Forward is -Z.
    pub fn movement(&self) -> crate::MovementInput {
        let axis = |positive, negative| {
            i32::from(self.held.contains(&positive)) as f32 - i32::from(self.held.contains(&negative)) as f32
        };
        let direction =
            glam::Vec3::new(axis(Action::MoveRight, Action::MoveLeft), 0., axis(Action::MoveBack, Action::MoveForward))
                .clamp_length_max(1.);
        crate::MovementInput { wish_direction: direction, jump: self.pressed.contains(&Action::Jump) }
    }
}

#[derive(Default)]
pub struct ActionState {
    physical: HashSet<String>,
    held: HashSet<Action>,
    pressed: HashSet<Action>,
    released: HashSet<Action>,
}

impl ActionState {
    /// Reconcile after a physical event or a change to the input map.
    fn reconcile(&mut self, map: &InputMap) {
        let next: HashSet<_> = self.physical.iter().filter_map(|key| map.action_for(key)).collect();
        self.pressed.extend(next.difference(&self.held).copied());
        self.released.extend(self.held.difference(&next).copied());
        self.held = next;
    }

    pub fn set_key(&mut self, map: &InputMap, key: &str, down: bool) {
        if down {
            self.physical.insert(key.to_owned());
        } else {
            self.physical.remove(key);
        }
        self.reconcile(map);
    }

    pub fn remap(&mut self, map: &InputMap) {
        self.reconcile(map);
    }

    /// Release held inputs when the window loses focus.
    pub fn clear(&mut self, map: &InputMap) {
        self.physical.clear();
        self.reconcile(map);
    }

    /// Consume edges once per fixed tick. A tap between ticks can appear in
    /// both pressed and released.
    pub fn take_frame(&mut self) -> ActionFrame {
        let mut frame = ActionFrame::default();
        self.take_frame_into(&mut frame);
        frame
    }

    /// Consume transitions into reusable frame storage.
    pub fn take_frame_into(&mut self, frame: &mut ActionFrame) {
        fn drain_sorted(set: &mut HashSet<Action>, output: &mut Vec<Action>) {
            output.clear();
            output.extend(set.drain());
            output.sort_unstable();
        }
        frame.held.clear();
        frame.held.extend(self.held.iter().copied());
        frame.held.sort_unstable();
        drain_sorted(&mut self.pressed, &mut frame.pressed);
        drain_sorted(&mut self.released, &mut frame.released);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recording_roundtrip_rejects_invalid_versions_and_actions() {
        let mut recording = ActionRecording::default();
        recording.record(0, ActionFrame { held: vec![Action::Jump], ..Default::default() }).unwrap();
        let json = recording.to_json().unwrap();
        let restored = ActionRecording::from_json(&json).unwrap();
        assert_eq!(restored.frame(0), recording.frame(0));
        assert!(ActionRecording::from_json(r#"{"version":2,"frames":[]}"#).is_err());
        let duplicate = r#"{"version":1,"frames":[{"held":["Jump","Jump"],"pressed":[],"released":[]}]}"#;
        assert!(ActionRecording::from_json(duplicate).is_err());
    }

    #[test]
    fn recording_rejects_missing_or_duplicate_ticks() {
        let mut recording = ActionRecording::default();
        assert!(recording.record(1, ActionFrame::default()).is_err());
        recording.record(0, ActionFrame::default()).unwrap();
        assert!(recording.record(0, ActionFrame::default()).is_err());
        assert_eq!(recording.len(), 1);
        assert!(recording.frame(0).is_some());
        assert!(recording.frame(1).is_none());
    }

    #[test]
    fn movement_normalizes_diagonals_and_uses_jump_edge() {
        let frame = ActionFrame {
            held: vec![Action::MoveForward, Action::MoveRight, Action::Jump],
            pressed: vec![Action::Jump],
            released: vec![],
        };
        let movement = frame.movement();
        assert!((movement.wish_direction.length() - 1.).abs() < 0.0001);
        assert!(movement.wish_direction.z < 0.);
        assert!(movement.jump);
        assert!(!ActionFrame { pressed: vec![], ..frame }.movement().jump);
    }

    #[test]
    fn taps_and_multiple_bindings_survive_fixed_ticks() {
        let mut map = InputMap::default();
        map.bind("Space", Action::Jump);
        map.bind("J", Action::Jump);
        let mut state = ActionState::default();
        state.set_key(&map, "Space", true);
        state.set_key(&map, "J", true);
        state.set_key(&map, "Space", false);
        let frame = state.take_frame();
        assert_eq!(frame.held, vec![Action::Jump]);
        assert_eq!(frame.pressed, vec![Action::Jump]);
        assert!(frame.released.is_empty());
        state.clear(&map);
        state.set_key(&map, "Space", true);
        state.set_key(&map, "Space", false);
        let frame = state.take_frame();
        assert_eq!(frame.pressed, vec![Action::Jump]);
        assert_eq!(frame.released, vec![Action::Jump]);
        assert_eq!(state.take_frame(), ActionFrame::default());
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;

    #[test]
    fn reused_frame_clears_old_edges_and_preserves_capacity() {
        let mut state = ActionState::default();
        state.held.insert(Action::Jump);
        state.pressed.insert(Action::Jump);
        let mut frame =
            ActionFrame { held: Vec::with_capacity(8), pressed: Vec::with_capacity(8), released: vec![Action::Jump] };
        state.take_frame_into(&mut frame);
        assert_eq!(frame.held, [Action::Jump]);
        assert_eq!(frame.pressed, [Action::Jump]);
        assert!(frame.released.is_empty());
        state.take_frame_into(&mut frame);
        assert!(frame.pressed.is_empty());
        assert!(frame.held.capacity() >= 8 && frame.pressed.capacity() >= 8);
    }
}
