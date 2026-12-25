//! Per-character animation update scheduling with elapsed-time accumulation.
use crate::AnimationError;

#[derive(Debug, Clone, Copy)]
pub struct TickBudget {
    interval: f64,
    pending: f64,
    first: bool,
}

/// Checkpoint for a character's evaluation cadence and accumulated time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickBudgetState {
    pub interval: f64,
    pub pending: f64,
    pub first: bool,
}

impl TickBudget {
    /// Fraction of the current evaluation interval elapsed.
    pub fn interpolation_alpha(self) -> f32 {
        if self.first || self.interval == 0. {
            1.
        } else {
            (self.pending / self.interval).clamp(0., 1.) as f32
        }
    }

    pub fn state(self) -> TickBudgetState {
        TickBudgetState { interval: self.interval, pending: self.pending, first: self.first }
    }

    pub fn from_state(state: TickBudgetState) -> Result<Self, AnimationError> {
        if !state.interval.is_finite() || state.interval < 0. || !state.pending.is_finite() || state.pending < 0. {
            return Err(AnimationError::Clip);
        }
        Ok(Self { interval: state.interval, pending: state.pending, first: state.first })
    }

    /// Interval in seconds. Zero updates every frame.
    pub fn new(interval: f64) -> Result<Self, AnimationError> {
        if !interval.is_finite() || interval < 0. {
            return Err(AnimationError::Clip);
        }
        Ok(Self { interval, pending: 0., first: true })
    }

    /// Change the update rate without losing elapsed time.
    pub fn set_interval(&mut self, interval: f64) -> Result<(), AnimationError> {
        if !interval.is_finite() || interval < 0. {
            return Err(AnimationError::Clip);
        }
        self.interval = interval;
        Ok(())
    }

    /// Return elapsed seconds when evaluation is due. Pass this duration to
    /// playback so skipped frames still advance animation and event tracks.
    pub fn advance(&mut self, delta: f64) -> Result<Option<f64>, AnimationError> {
        let pending = self.pending + delta;
        if !delta.is_finite() || delta < 0. || !pending.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.pending = pending;
        if self.first || self.pending >= self.interval {
            self.first = false;
            return Ok(Some(std::mem::take(&mut self.pending)));
        }
        Ok(None)
    }

    /// Accumulate time without evaluating, even when an update is due.
    pub fn defer(&mut self, delta: f64) -> Result<(), AnimationError> {
        let pending = self.pending + delta;
        if !delta.is_finite() || delta < 0. || !pending.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.pending = pending;
        Ok(())
    }

    /// Evaluate on the next frame while retaining accumulated elapsed time.
    pub fn request_update(&mut self) {
        self.first = true;
    }

    /// Discard accumulated time and request evaluation on the next frame.
    pub fn reset(&mut self) {
        self.pending = 0.;
        self.first = true;
    }
}

/// A deterministic, count-limited scheduler for independently paced characters.
/// Deferred characters retain elapsed time until selected for evaluation.
#[derive(Default)]
pub struct AnimationScheduler {
    characters: std::collections::BTreeMap<u64, TickBudget>,
    cursor: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnimationSchedulerState {
    pub characters: Vec<(u64, TickBudgetState)>,
    pub cursor: Option<u64>,
}

impl AnimationSchedulerState {
    /// Encode a bounded, versioned checkpoint in sorted character order.
    pub fn to_bytes(&self) -> Result<Vec<u8>, AnimationError> {
        self.to_bytes_bounded(usize::MAX)
    }

    /// Encode within an explicit total size limit, including the header.
    pub fn to_bytes_bounded(&self, max_bytes: usize) -> Result<Vec<u8>, AnimationError> {
        self.validate()?;
        let total = 17usize
            .checked_add(self.characters.len().checked_mul(25).ok_or(AnimationError::Clip)?)
            .ok_or(AnimationError::Clip)?;
        if total > max_bytes {
            return Err(AnimationError::Clip);
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(total).map_err(|_| AnimationError::Clip)?;
        bytes.extend_from_slice(b"GAS1");
        bytes.extend_from_slice(&(self.characters.len() as u32).to_le_bytes());
        bytes.push(u8::from(self.cursor.is_some()));
        bytes.extend_from_slice(&self.cursor.unwrap_or_default().to_le_bytes());
        for &(id, state) in &self.characters {
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.extend_from_slice(&state.interval.to_le_bytes());
            bytes.extend_from_slice(&state.pending.to_le_bytes());
            bytes.push(u8::from(state.first));
        }
        Ok(bytes)
    }

    fn validate(&self) -> Result<(), AnimationError> {
        if self.characters.len() > 1_000_000 || self.characters.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(AnimationError::Clip);
        }
        for &(_, state) in &self.characters {
            TickBudget::from_state(state)?;
        }
        Ok(())
    }

    /// Decode a complete checkpoint, rejecting malformed or trailing data.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        if bytes.len() < 17 || &bytes[..4] != b"GAS1" || bytes[8] > 1 {
            return Err(AnimationError::Clip);
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().map_err(|_| AnimationError::Clip)?) as usize;
        if count > 1_000_000 || bytes.len() != 17 + count * 25 {
            return Err(AnimationError::Clip);
        }
        let cursor = u64::from_le_bytes(bytes[9..17].try_into().map_err(|_| AnimationError::Clip)?);
        if bytes[8] == 0 && cursor != 0 {
            return Err(AnimationError::Clip);
        }
        let mut characters = Vec::new();
        characters.try_reserve_exact(count).map_err(|_| AnimationError::Clip)?;
        for entry in bytes[17..].as_chunks::<25>().0 {
            if entry[24] > 1 {
                return Err(AnimationError::Clip);
            }
            let id = u64::from_le_bytes(entry[..8].try_into().map_err(|_| AnimationError::Clip)?);
            let interval = f64::from_le_bytes(entry[8..16].try_into().map_err(|_| AnimationError::Clip)?);
            let pending = f64::from_le_bytes(entry[16..24].try_into().map_err(|_| AnimationError::Clip)?);
            characters.push((id, TickBudgetState { interval, pending, first: entry[24] != 0 }));
        }
        let state = Self { characters, cursor: (bytes[8] != 0).then_some(cursor) };
        state.validate()?;
        Ok(state)
    }
}

impl AnimationScheduler {
    /// Render interpolation fraction for a registered character.
    pub fn interpolation_alpha(&self, id: u64) -> Option<f32> {
        self.characters.get(&id).map(|budget| budget.interpolation_alpha())
    }

    pub fn state(&self) -> AnimationSchedulerState {
        AnimationSchedulerState {
            characters: self.characters.iter().map(|(&id, budget)| (id, budget.state())).collect(),
            cursor: self.cursor,
        }
    }

    /// Restore timing for the same registered characters. Invalid checkpoints
    /// leave the scheduler unchanged.
    pub fn restore(&mut self, state: &AnimationSchedulerState) -> Result<(), AnimationError> {
        if state.characters.len() != self.characters.len()
            || !state.characters.iter().map(|(id, _)| id).eq(self.characters.keys())
        {
            return Err(AnimationError::Clip);
        }
        for &(_, budget) in &state.characters {
            TickBudget::from_state(budget)?;
        }
        for &(id, budget) in &state.characters {
            *self.characters.get_mut(&id).expect("validated scheduler character") =
                TickBudget { interval: budget.interval, pending: budget.pending, first: budget.first };
        }
        self.cursor = state.cursor;
        Ok(())
    }

    /// Register a character. Existing entries are left unchanged.
    pub fn insert(&mut self, id: u64, interval: f64) -> Result<bool, AnimationError> {
        let budget = TickBudget::new(interval)?;
        if let std::collections::btree_map::Entry::Vacant(entry) = self.characters.entry(id) {
            entry.insert(budget);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn remove(&mut self, id: u64) -> bool {
        self.characters.remove(&id).is_some()
    }

    pub fn set_interval(&mut self, id: u64, interval: f64) -> Result<bool, AnimationError> {
        let Some(budget) = self.characters.get_mut(&id) else { return Ok(false) };
        budget.set_interval(interval)?;
        Ok(true)
    }

    /// Apply animation LOD intervals together. Unknown or duplicate IDs and
    /// invalid intervals leave all characters unchanged. Pending time is retained.
    pub fn set_intervals(&mut self, intervals: &[(u64, f64)]) -> Result<(), AnimationError> {
        let mut seen = Vec::new();
        seen.try_reserve_exact(intervals.len()).map_err(|_| AnimationError::Clip)?;
        for &(id, interval) in intervals {
            if !interval.is_finite() || interval < 0. || !self.characters.contains_key(&id) {
                return Err(AnimationError::Clip);
            }
            seen.push(id);
        }
        seen.sort_unstable();
        if seen.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(AnimationError::Clip);
        }
        for &(id, interval) in intervals {
            self.characters.get_mut(&id).expect("validated character").interval = interval;
        }
        Ok(())
    }

    pub fn request_update(&mut self, id: u64) -> bool {
        let Some(budget) = self.characters.get_mut(&id) else { return false };
        budget.request_update();
        true
    }

    /// Return elapsed time from a scheduled evaluation that failed.
    /// Call once per failed result before scheduling again. Missing IDs are ignored.
    pub fn retry(&mut self, id: u64, elapsed: f64) -> Result<bool, AnimationError> {
        if !elapsed.is_finite() || elapsed < 0. {
            return Err(AnimationError::Clip);
        }
        let Some(budget) = self.characters.get_mut(&id) else { return Ok(false) };
        let pending = budget.pending + elapsed;
        if !pending.is_finite() {
            return Err(AnimationError::Clip);
        }
        budget.pending = pending;
        budget.request_update();
        Ok(true)
    }

    /// Return failed evaluation times together. Duplicate or unknown IDs,
    /// invalid elapsed times and overflow leave the scheduler unchanged.
    pub fn retry_many(&mut self, failures: &[(u64, f64)]) -> Result<(), AnimationError> {
        let mut seen = Vec::new();
        seen.try_reserve_exact(failures.len()).map_err(|_| AnimationError::Clip)?;
        for &(id, elapsed) in failures {
            let budget = self.characters.get(&id).ok_or(AnimationError::Clip)?;
            if !elapsed.is_finite() || elapsed < 0. || !(budget.pending + elapsed).is_finite() {
                return Err(AnimationError::Clip);
            }
            seen.push(id);
        }
        seen.sort_unstable();
        if seen.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(AnimationError::Clip);
        }
        for &(id, elapsed) in failures {
            let budget = self.characters.get_mut(&id).expect("validated character");
            budget.pending += elapsed;
            budget.request_update();
        }
        Ok(())
    }

    /// Accumulate time for every character and return at most `limit` due
    /// evaluations in round-robin order. Each result contains elapsed seconds
    /// since that character's previous evaluation. Invalid deltas change nothing.
    pub fn schedule(&mut self, delta: f64, limit: usize) -> Result<Vec<(u64, f64)>, AnimationError> {
        let mut output = Vec::new();
        self.schedule_into(delta, limit, &mut output)?;
        Ok(output)
    }

    /// Schedule and evaluate due characters. Return failed IDs in reusable
    /// storage and retain their elapsed time for the next evaluation.
    pub fn evaluate_into(
        &mut self,
        delta: f64,
        limit: usize,
        scheduled: &mut Vec<(u64, f64)>,
        failed: &mut Vec<u64>,
        mut evaluate: impl FnMut(u64, f64) -> bool,
    ) -> Result<(), AnimationError> {
        let maximum = limit.min(self.characters.len());
        failed.try_reserve(maximum.saturating_sub(failed.len())).map_err(|_| AnimationError::Clip)?;
        self.schedule_into(delta, limit, scheduled)?;
        failed.clear();
        for &(id, elapsed) in scheduled.iter() {
            if !evaluate(id, elapsed) {
                self.retry(id, elapsed)?;
                failed.push(id);
            }
        }
        Ok(())
    }

    /// Write scheduled evaluations into reusable storage.
    pub fn schedule_into(
        &mut self,
        delta: f64,
        limit: usize,
        output: &mut Vec<(u64, f64)>,
    ) -> Result<(), AnimationError> {
        if !delta.is_finite() || delta < 0. || self.characters.values().any(|b| !(b.pending + delta).is_finite()) {
            return Err(AnimationError::Clip);
        }
        let maximum = limit.min(self.characters.len());
        output.try_reserve(maximum.saturating_sub(output.len())).map_err(|_| AnimationError::Clip)?;
        output.clear();
        for budget in self.characters.values_mut() {
            budget.pending += delta;
        }
        use std::ops::Bound::{Excluded, Included, Unbounded};
        let cursor = self.cursor;
        let mut selected = None;
        // Start after the cursor, then wrap to the beginning. Stop scanning
        // as soon as the requested number of evaluations is selected.
        let first = cursor.map_or(Unbounded, Excluded);
        for (id, budget) in self.characters.range_mut((first, Unbounded)) {
            if output.len() >= limit {
                break;
            }
            if budget.first || budget.pending >= budget.interval {
                budget.first = false;
                output.push((*id, std::mem::take(&mut budget.pending)));
                selected = Some(*id);
            }
        }
        if let Some(cursor) = cursor {
            for (id, budget) in self.characters.range_mut((Unbounded, Included(cursor))) {
                if output.len() >= limit {
                    break;
                }
                if budget.first || budget.pending >= budget.interval {
                    budget.first = false;
                    output.push((*id, std::mem::take(&mut budget.pending)));
                    selected = Some(*id);
                }
            }
        }
        if selected.is_some() {
            self.cursor = selected;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_batch_is_atomic_and_retains_elapsed_time() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(1, 1.).unwrap();
        scheduler.insert(2, 1.).unwrap();
        scheduler.schedule(0.5, 2).unwrap();
        let before = scheduler.state();
        assert!(scheduler.retry_many(&[(1, 0.5), (2, f64::NAN)]).is_err());
        assert!(scheduler.retry_many(&[(1, 0.5), (1, 0.5)]).is_err());
        assert!(scheduler.retry_many(&[(1, 0.5), (3, 0.5)]).is_err());
        assert_eq!(scheduler.state(), before);
        scheduler.retry_many(&[(1, 0.5), (2, 0.5)]).unwrap();
        let mut due = scheduler.schedule(0., 2).unwrap();
        due.sort_unstable_by_key(|entry| entry.0);
        assert_eq!(due, [(1, 0.5), (2, 0.5)]);
    }

    #[test]
    fn scheduler_checkpoint_encoding_obeys_total_size_budget() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(4, 0.25).unwrap();
        let state = scheduler.state();
        assert!(state.to_bytes_bounded(41).is_err());
        let bytes = state.to_bytes_bounded(42).unwrap();
        assert_eq!(bytes.len(), 42);
        assert_eq!(AnimationSchedulerState::from_bytes(&bytes).unwrap(), state);
    }

    #[test]
    fn serialized_scheduler_checkpoint_replays_and_rejects_corruption() {
        let mut scheduler = AnimationScheduler::default();
        for id in [0, 4, 9] {
            scheduler.insert(id, 0.5).unwrap();
        }
        scheduler.schedule(0.125, 1).unwrap();
        let bytes = scheduler.state().to_bytes().unwrap();
        let checkpoint = AnimationSchedulerState::from_bytes(&bytes).unwrap();
        let expected = scheduler.schedule(0.25, 2).unwrap();
        scheduler.restore(&checkpoint).unwrap();
        assert_eq!(scheduler.schedule(0.25, 2).unwrap(), expected);
        assert!(AnimationSchedulerState::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut invalid = bytes.clone();
        invalid[17 + 24] = 2;
        assert!(AnimationSchedulerState::from_bytes(&invalid).is_err());
        let mut invalid = bytes;
        invalid[17 + 8..17 + 16].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(AnimationSchedulerState::from_bytes(&invalid).is_err());
    }

    #[test]
    fn interpolation_fraction_tracks_deferred_time() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(1, 1.).unwrap();
        assert_eq!(scheduler.interpolation_alpha(1), Some(1.));
        scheduler.schedule(0., 1).unwrap();
        assert_eq!(scheduler.interpolation_alpha(1), Some(0.));
        scheduler.schedule(0.25, 0).unwrap();
        assert_eq!(scheduler.interpolation_alpha(1), Some(0.25));
        scheduler.schedule(2., 0).unwrap();
        assert_eq!(scheduler.interpolation_alpha(1), Some(1.));
        assert_eq!(scheduler.interpolation_alpha(2), None);
    }

    #[test]
    fn scheduler_checkpoint_replays_selection_and_rejects_invalid_state() {
        let mut scheduler = AnimationScheduler::default();
        for id in 1..=3 {
            scheduler.insert(id, 0.5).unwrap();
        }
        scheduler.schedule(0.125, 1).unwrap();
        let checkpoint = scheduler.state();
        let expected = scheduler.schedule(0.25, 2).unwrap();
        scheduler.restore(&checkpoint).unwrap();
        assert_eq!(scheduler.schedule(0.25, 2).unwrap(), expected);
        let before = scheduler.state();
        let mut invalid = checkpoint.clone();
        invalid.characters[0].1.pending = f64::NAN;
        assert!(scheduler.restore(&invalid).is_err());
        assert_eq!(scheduler.state(), before);
        scheduler.remove(2);
        assert!(scheduler.restore(&checkpoint).is_err());
    }

    #[test]
    fn accumulates_time_across_skipped_frames_and_rate_changes() {
        let mut budget = TickBudget::new(0.25).unwrap();
        assert_eq!(budget.advance(0.125).unwrap(), Some(0.125));
        assert_eq!(budget.advance(0.125).unwrap(), None);
        budget.set_interval(0.125).unwrap();
        assert_eq!(budget.advance(0.125).unwrap(), Some(0.25));
        budget.reset();
        assert_eq!(budget.advance(0.).unwrap(), Some(0.));
    }

    #[test]
    fn lod_intervals_apply_atomically_and_keep_elapsed_time() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(1, 1.).unwrap();
        scheduler.insert(2, 1.).unwrap();
        scheduler.schedule(0.25, 2).unwrap();
        scheduler.schedule(0.25, 0).unwrap();
        let before = scheduler.state();
        for updates in [vec![(1, 0.), (2, f64::NAN)], vec![(1, 0.), (3, 0.)], vec![(1, 0.), (1, 1.)]] {
            assert!(scheduler.set_intervals(&updates).is_err());
            assert_eq!(scheduler.state(), before);
        }
        scheduler.set_intervals(&[(1, 0.), (2, 1.)]).unwrap();
        assert_eq!(scheduler.schedule(0., 2).unwrap(), [(1, 0.25)]);
        assert_eq!(scheduler.schedule(0.75, 2).unwrap(), [(2, 1.), (1, 0.75)]);
    }

    #[test]
    fn invalid_frame_preserves_reusable_outputs() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(1, 1.).unwrap();
        let (mut scheduled, mut failed) = (vec![(9, 0.5)], vec![9]);
        assert!(scheduler.evaluate_into(f64::NAN, 1, &mut scheduled, &mut failed, |_, _| true).is_err());
        assert_eq!(scheduled, [(9, 0.5)]);
        assert_eq!(failed, [9]);
    }

    #[test]
    fn requested_update_preserves_pending_time() {
        let mut budget = TickBudget::new(1.).unwrap();
        budget.advance(0.).unwrap();
        assert_eq!(budget.advance(0.25).unwrap(), None);
        budget.request_update();
        assert_eq!(budget.advance(0.25).unwrap(), Some(0.5));
    }

    #[test]
    fn failed_scheduled_evaluations_can_retry_without_losing_time() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(7, 1.).unwrap();
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(7, 0.25)]);
        assert!(scheduler.retry(7, 0.25).unwrap());
        assert!(scheduler.retry(7, f64::NAN).is_err());
        assert!(!scheduler.retry(99, 0.25).unwrap());
        assert_eq!(scheduler.schedule(0.125, 1).unwrap(), [(7, 0.375)]);
        assert!(scheduler.schedule(0.25, 1).unwrap().is_empty());
    }

    #[test]
    fn evaluation_failures_are_requeued() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(1, 1.).unwrap();
        scheduler.insert(2, 1.).unwrap();
        let (mut scheduled, mut failed) = (Vec::new(), Vec::new());
        scheduler.evaluate_into(0.25, 2, &mut scheduled, &mut failed, |id, _| id != 1).unwrap();
        assert_eq!(failed, [1]);
        scheduler.evaluate_into(0.25, 2, &mut scheduled, &mut failed, |_, _| true).unwrap();
        assert_eq!(scheduled, [(1, 0.5)]);
        assert!(failed.is_empty());
    }

    #[test]
    fn scheduler_wraps_after_cursor_removal_and_insertion() {
        let mut scheduler = AnimationScheduler::default();
        for id in [2, 5, 9] {
            scheduler.insert(id, 0.).unwrap();
        }
        assert_eq!(scheduler.schedule(0., 2).unwrap(), [(2, 0.), (5, 0.)]);
        scheduler.remove(5);
        scheduler.insert(4, 0.).unwrap();
        assert_eq!(scheduler.schedule(0.25, 2).unwrap(), [(9, 0.25), (2, 0.25)]);
        assert_eq!(scheduler.schedule(0.25, 2).unwrap(), [(4, 0.5), (9, 0.25)]);
    }

    #[test]
    fn scheduler_rotates_and_preserves_deferred_time() {
        let mut scheduler = AnimationScheduler::default();
        for id in 1..=3 {
            assert!(scheduler.insert(id, 0.).unwrap());
        }
        assert!(!scheduler.insert(1, 5.).unwrap());
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(1, 0.25)]);
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(2, 0.5)]);
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(3, 0.75)]);
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(1, 0.75)]);
    }

    #[test]
    fn scheduler_handles_zero_budget_rate_changes_and_invalid_delta() {
        let mut scheduler = AnimationScheduler::default();
        scheduler.insert(9, 1.).unwrap();
        assert!(scheduler.schedule(0.25, 0).unwrap().is_empty());
        assert!(scheduler.schedule(f64::NAN, 1).is_err());
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(9, 0.5)]);
        assert!(scheduler.schedule(0.25, 1).unwrap().is_empty());
        assert!(scheduler.set_interval(9, 0.5).unwrap());
        assert_eq!(scheduler.schedule(0.25, 1).unwrap(), [(9, 0.5)]);
        assert!(scheduler.request_update(9));
        assert_eq!(scheduler.schedule(0., 1).unwrap(), [(9, 0.)]);
        assert!(scheduler.remove(9));
        assert!(!scheduler.remove(9));
    }

    #[test]
    fn invalid_inputs_preserve_state() {
        assert!(TickBudget::new(f64::NAN).is_err());
        let mut budget = TickBudget::new(1.).unwrap();
        budget.advance(0.).unwrap();
        budget.advance(0.5).unwrap();
        assert!(budget.advance(-1.).is_err());
        assert!(budget.set_interval(f64::INFINITY).is_err());
        assert_eq!(budget.advance(0.5).unwrap(), Some(1.));
        budget.set_interval(0.).unwrap();
        assert_eq!(budget.advance(0.25).unwrap(), Some(0.25));
    }
}
