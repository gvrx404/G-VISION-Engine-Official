//! Bounded tick-indexed storage for caller-owned simulation snapshots.
use crate::EngineError;
use std::collections::VecDeque;

pub struct RollbackHistory<T> {
    capacity: usize,
    snapshots: VecDeque<(u64, T)>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ReplayError<E> {
    MissingCheckpoint,
    StepLimit,
    Step(E),
}

impl<T> RollbackHistory<T> {
    pub fn new(capacity: usize) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Configuration("Rollback history requires positive capacity".into()));
        }
        Ok(Self { capacity, snapshots: VecDeque::new() })
    }

    /// Encode checkpoints in tick order using the caller's snapshot codec.
    pub fn encode(&self, encode: impl FnMut(&T) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
        self.encode_bounded(usize::MAX, encode)
    }

    /// Encode within a total byte limit, including headers. The caller's
    /// snapshot encoder remains responsible for its own temporary allocation.
    pub fn encode_bounded(&self, max_bytes: usize, mut encode: impl FnMut(&T) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
        if max_bytes < 12 {
            return None;
        }
        let mut bytes = b"GVRH".to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(self.snapshots.len()).ok()?.to_le_bytes());
        for (tick, snapshot) in &self.snapshots {
            let data = encode(snapshot)?;
            let len = u32::try_from(data.len()).ok()?;
            let total = bytes.len().checked_add(12)?.checked_add(data.len())?;
            if total > max_bytes {
                return None;
            }
            bytes.try_reserve(total - bytes.len()).ok()?;
            bytes.extend_from_slice(&tick.to_le_bytes());
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(&data);
        }
        Some(bytes)
    }

    /// Decode a bounded history. Reject unordered ticks and oversized
    /// snapshots before invoking the caller's decoder.
    pub fn decode(
        mut bytes: &[u8],
        capacity: usize,
        max_snapshot_bytes: usize,
        mut decode: impl FnMut(&[u8]) -> Option<T>,
    ) -> Option<Self> {
        fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
            let (head, tail) = bytes.split_at_checked(count)?;
            *bytes = tail;
            Some(head)
        }
        if capacity == 0
            || take(&mut bytes, 4)? != b"GVRH"
            || u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?) != 1
        {
            return None;
        }
        let count = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?) as usize;
        if count > capacity || count > bytes.len() / 12 {
            return None;
        }
        let mut history = Self { capacity, snapshots: VecDeque::new() };
        for _ in 0..count {
            let tick = u64::from_le_bytes(take(&mut bytes, 8)?.try_into().ok()?);
            if history.snapshots.back().is_some_and(|(last, _)| tick <= *last) {
                return None;
            }
            let len = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?) as usize;
            if len > max_snapshot_bytes {
                return None;
            }
            let snapshot = decode(take(&mut bytes, len)?)?;
            history.snapshots.push_back((tick, snapshot));
        }
        bytes.is_empty().then_some(history)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Resize the rollback window and return discarded checkpoints in tick order.
    /// Invalid capacities leave the history intact.
    pub fn set_capacity(&mut self, capacity: usize) -> Result<Vec<(u64, T)>, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Configuration("Rollback history requires positive capacity".into()));
        }
        let count = self.snapshots.len().saturating_sub(capacity);
        let discarded = self.snapshots.drain(..count).collect();
        self.capacity = capacity;
        self.snapshots.shrink_to(capacity);
        Ok(discarded)
    }

    /// Append a snapshot after the latest tick. The oldest snapshot is
    /// returned when the capacity is reached.
    pub fn record(&mut self, tick: u64, snapshot: T) -> Result<Option<(u64, T)>, EngineError> {
        if self.snapshots.back().is_some_and(|(last, _)| tick <= *last) {
            return Err(EngineError::Configuration("Rollback ticks must increase".into()));
        }
        let evicted = if self.snapshots.len() == self.capacity { self.snapshots.pop_front() } else { None };
        self.snapshots.push_back((tick, snapshot));
        Ok(evicted)
    }

    pub fn get(&self, tick: u64) -> Option<&T> {
        let index = self.snapshots.binary_search_by_key(&tick, |(tick, _)| *tick).ok()?;
        Some(&self.snapshots[index].1)
    }

    /// Iterate saved checkpoints within an inclusive tick range.
    /// Reversed ranges are empty.
    pub fn range(&self, ticks: std::ops::RangeInclusive<u64>) -> impl Iterator<Item = (u64, &T)> {
        let start = self.snapshots.partition_point(|(tick, _)| tick < ticks.start());
        let end = self.snapshots.partition_point(|(tick, _)| tick <= ticks.end()).max(start);
        self.snapshots.range(start..end).map(|(tick, state)| (*tick, state))
    }

    /// Find the latest checkpoint at or before a target tick. Sparse
    /// histories can replay the remaining ticks from this checkpoint.
    pub fn at_or_before(&self, tick: u64) -> Option<(u64, &T)> {
        let end = self.snapshots.partition_point(|(saved, _)| *saved <= tick);
        let (saved, snapshot) = self.snapshots.get(end.checked_sub(1)?)?;
        Some((*saved, snapshot))
    }

    /// Replay a cloned checkpoint through the target tick. The stored
    /// checkpoints remain unchanged, including when a step fails.
    pub fn replay_to<E>(
        &self,
        target: u64,
        max_steps: u64,
        mut step: impl FnMut(&mut T, u64) -> Result<(), E>,
    ) -> Result<T, ReplayError<E>>
    where
        T: Clone,
    {
        let (start, snapshot) = self.at_or_before(target).ok_or(ReplayError::MissingCheckpoint)?;
        if target - start > max_steps {
            return Err(ReplayError::StepLimit);
        }
        let mut state = snapshot.clone();
        let mut tick = start;
        while tick < target {
            tick += 1;
            step(&mut state, tick).map_err(ReplayError::Step)?;
        }
        Ok(state)
    }

    /// Replay from a checkpoint and replace the future with the resulting
    /// checkpoint. A failed replay leaves the history unchanged.
    pub fn replay_branch<E>(
        &mut self,
        target: u64,
        max_steps: u64,
        step: impl FnMut(&mut T, u64) -> Result<(), E>,
    ) -> Result<(), ReplayError<E>>
    where
        T: Clone,
    {
        let state = self.replay_to(target, max_steps, step)?;
        self.discard_after(target);
        if self.get(target).is_some() {
            self.snapshots.back_mut().unwrap().1 = state;
        } else {
            // The preceding checkpoint is older than target by construction.
            let _ = self.record(target, state);
        }
        Ok(())
    }

    /// Resimulate from an exact checkpoint and replace the future with each
    /// resulting tick. Only the newest capacity checkpoints are retained.
    /// A failed step leaves the history unchanged.
    pub fn resimulate<E>(
        &mut self,
        start: u64,
        target: u64,
        max_steps: u64,
        mut step: impl FnMut(&mut T, u64) -> Result<(), E>,
    ) -> Result<(), ReplayError<E>>
    where
        T: Clone,
    {
        let mut state = self.get(start).ok_or(ReplayError::MissingCheckpoint)?.clone();
        let steps = target.checked_sub(start).ok_or(ReplayError::StepLimit)?;
        if steps > max_steps {
            return Err(ReplayError::StepLimit);
        }
        let mut generated = VecDeque::new();
        let mut tick = start;
        while tick < target {
            tick += 1;
            step(&mut state, tick).map_err(ReplayError::Step)?;
            if generated.len() == self.capacity {
                generated.pop_front();
            }
            generated.push_back((tick, state.clone()));
        }
        self.discard_after(start);
        for (tick, snapshot) in generated {
            // Ticks are strictly increasing after the retained checkpoint.
            if self.snapshots.len() == self.capacity {
                self.snapshots.pop_front();
            }
            self.snapshots.push_back((tick, snapshot));
        }
        Ok(())
    }

    /// Replace an exact checkpoint with authoritative state and replay its
    /// future. Failed steps leave the original history untouched.
    pub fn reconcile<E>(
        &mut self,
        tick: u64,
        authoritative: T,
        target: u64,
        max_steps: u64,
        step: impl FnMut(&mut T, u64) -> Result<(), E>,
    ) -> Result<(), ReplayError<E>>
    where
        T: Clone,
    {
        if self.get(tick).is_none() {
            return Err(ReplayError::MissingCheckpoint);
        }
        self.reconcile_sparse(tick, authoritative, target, max_steps, step)
    }

    /// Reconcile an authoritative tick inside the retained window, including
    /// ticks between sparse checkpoints. Failed steps preserve the history.
    pub fn reconcile_sparse<E>(
        &mut self,
        tick: u64,
        authoritative: T,
        target: u64,
        max_steps: u64,
        mut step: impl FnMut(&mut T, u64) -> Result<(), E>,
    ) -> Result<(), ReplayError<E>>
    where
        T: Clone,
    {
        let (oldest, newest) = self.bounds().ok_or(ReplayError::MissingCheckpoint)?;
        if tick < oldest || tick > newest {
            return Err(ReplayError::MissingCheckpoint);
        }
        let steps = target.checked_sub(tick).ok_or(ReplayError::StepLimit)?;
        if steps > max_steps {
            return Err(ReplayError::StepLimit);
        }
        let mut generated = VecDeque::new();
        let mut state = authoritative;
        generated.push_back((tick, state.clone()));
        let mut current = tick;
        while current < target {
            current += 1;
            step(&mut state, current).map_err(ReplayError::Step)?;
            if generated.len() == self.capacity {
                generated.pop_front();
            }
            generated.push_back((current, state.clone()));
        }
        self.discard_after(tick);
        if self.get(tick).is_some() {
            self.snapshots.pop_back();
        }
        for checkpoint in generated {
            if self.snapshots.len() == self.capacity {
                self.snapshots.pop_front();
            }
            self.snapshots.push_back(checkpoint);
        }
        Ok(())
    }

    pub fn bounds(&self) -> Option<(u64, u64)> {
        Some((self.snapshots.front()?.0, self.snapshots.back()?.0))
    }

    /// Discard the future after restoring a snapshot for a new simulation branch.
    pub fn discard_after(&mut self, tick: u64) {
        while self.snapshots.back().is_some_and(|(last, _)| *last > tick) {
            self.snapshots.pop_back();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_journal_roundtrip_enforces_limits_and_order() {
        let mut history = RollbackHistory::new(3).unwrap();
        history.record(4, 7u32).unwrap();
        history.record(8, 9u32).unwrap();
        let bytes = history.encode(|value| Some(value.to_le_bytes().to_vec())).unwrap();
        let decode = |data: &[u8]| Some(u32::from_le_bytes(data.try_into().ok()?));
        let restored = RollbackHistory::decode(&bytes, 3, 4, decode).unwrap();
        assert_eq!(restored.get(4), Some(&7));
        assert_eq!(restored.get(8), Some(&9));
        assert!(RollbackHistory::decode(&bytes, 1, 4, decode).is_none());
        assert!(RollbackHistory::decode(&bytes, 3, 3, decode).is_none());
        assert!(RollbackHistory::decode(&bytes[..bytes.len() - 1], 3, 4, decode).is_none());
        let mut unordered = bytes;
        unordered[28..36].copy_from_slice(&4u64.to_le_bytes());
        assert!(RollbackHistory::decode(&unordered, 3, 4, decode).is_none());
    }

    #[test]
    fn sparse_reconciliation_preserves_older_checkpoints_and_is_atomic() {
        let mut history = RollbackHistory::new(5).unwrap();
        history.record(2, 2).unwrap();
        history.record(6, 6).unwrap();
        let failed = history.reconcile_sparse(4, 40, 6, 2, |_, tick| if tick == 6 { Err(()) } else { Ok(()) });
        assert_eq!(failed, Err(ReplayError::Step(())));
        assert_eq!(history.get(6), Some(&6));
        history
            .reconcile_sparse(4, 40, 6, 2, |state, _| {
                *state += 1;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(history.get(2), Some(&2));
        assert_eq!(history.get(4), Some(&40));
        assert_eq!(history.get(6), Some(&42));
        assert_eq!(history.reconcile_sparse(1, 0, 2, 2, |_, _| Ok::<_, ()>(())), Err(ReplayError::MissingCheckpoint));
    }

    #[test]
    fn reconciliation_replaces_prediction_only_after_success() {
        let mut history = RollbackHistory::new(3).unwrap();
        for tick in 1..=3 {
            history.record(tick, tick).unwrap();
        }
        assert_eq!(
            history.reconcile(2, 100, 4, 2, |_, t| if t == 4 { Err("failed") } else { Ok(()) }),
            Err(ReplayError::Step("failed"))
        );
        assert_eq!(history.get(2), Some(&2));
        assert_eq!(history.get(3), Some(&3));
        history
            .reconcile(2, 100, 4, 2, |state, _| {
                *state += 1;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(history.bounds(), Some((2, 4)));
        assert_eq!(history.get(2), Some(&100));
        assert_eq!(history.get(4), Some(&102));
        assert_eq!(history.reconcile(1, 0, 4, 4, |_, _| Ok::<_, ()>(())), Err(ReplayError::MissingCheckpoint));
    }

    #[test]
    fn resimulation_replaces_future_atomically_and_bounds_retention() {
        let mut history = RollbackHistory::new(3).unwrap();
        history.record(1, 10).unwrap();
        history.record(4, 40).unwrap();
        assert_eq!(history.resimulate(1, 5, 3, |_, _| Ok::<_, ()>(())), Err(ReplayError::StepLimit));
        assert_eq!(
            history.resimulate(1, 5, 4, |_, tick| if tick == 3 { Err("failed") } else { Ok(()) }),
            Err(ReplayError::Step("failed"))
        );
        assert_eq!(history.bounds(), Some((1, 4)));
        history
            .resimulate(1, 5, 4, |state, _| {
                *state += 1;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(history.bounds(), Some((3, 5)));
        assert_eq!(history.get(4), Some(&13));
        assert_eq!(history.get(5), Some(&14));
        assert_eq!(history.resimulate(4, 3, 1, |_, _| Ok::<_, ()>(())), Err(ReplayError::StepLimit));
    }

    #[test]
    fn range_handles_sparse_and_reversed_ticks() {
        let mut history = RollbackHistory::new(4).unwrap();
        for tick in [2, 5, 9, u64::MAX] {
            history.record(tick, tick).unwrap();
        }
        assert_eq!(history.range(3..=9).map(|(tick, _)| tick).collect::<Vec<_>>(), [5, 9]);
        assert_eq!(history.range(u64::MAX..=u64::MAX).count(), 1);
        let (start, end) = (9, 2);
        assert_eq!(history.range(start..=end).count(), 0);
    }

    #[test]
    fn replay_branch_is_atomic_on_failure() {
        let mut history = RollbackHistory::new(3).unwrap();
        history.record(10, 100u64).unwrap();
        history.record(20, 200).unwrap();
        assert_eq!(
            history.replay_branch(15, 5, |_, tick| if tick == 13 { Err("failed") } else { Ok(()) }),
            Err(ReplayError::Step("failed"))
        );
        assert_eq!(history.bounds(), Some((10, 20)));
        history
            .replay_branch(15, 5, |state, _| {
                *state += 1;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(history.bounds(), Some((10, 15)));
        assert_eq!(history.get(15), Some(&105));
        assert!(history.get(20).is_none());
    }

    #[test]
    fn resizing_returns_discarded_checkpoints_and_preserves_order() {
        let mut history = RollbackHistory::new(4).unwrap();
        for tick in 1..=4 {
            history.record(tick, tick * 10).unwrap();
        }
        assert!(history.set_capacity(0).is_err());
        assert_eq!(history.capacity(), 4);
        assert_eq!(history.set_capacity(2).unwrap(), [(1, 10), (2, 20)]);
        assert_eq!(history.bounds(), Some((3, 4)));
        assert!(history.set_capacity(5).unwrap().is_empty());
        history.record(5, 50).unwrap();
        assert_eq!(history.get(3), Some(&30));
    }

    #[test]
    fn bounds_eviction_and_branching() {
        assert!(RollbackHistory::<u32>::new(0).is_err());
        let mut history = RollbackHistory::new(3).unwrap();
        for tick in 1..=3 {
            assert!(history.record(tick, tick * 10).unwrap().is_none());
        }
        assert_eq!(history.record(4, 40).unwrap(), Some((1, 10)));
        assert_eq!(history.bounds(), Some((2, 4)));
        assert_eq!(history.get(3), Some(&30));
        assert!(history.record(3, 99).is_err());
        history.discard_after(3);
        history.record(4, 99).unwrap();
        assert_eq!(history.get(4), Some(&99));
        history.discard_after(0);
        assert_eq!(history.bounds(), None);
    }

    #[test]
    fn sparse_checkpoints_find_the_previous_tick() {
        let mut history = RollbackHistory::new(3).unwrap();
        history.record(10, "a").unwrap();
        history.record(20, "b").unwrap();
        history.record(35, "c").unwrap();
        assert_eq!(history.at_or_before(9), None);
        assert_eq!(history.at_or_before(10), Some((10, &"a")));
        assert_eq!(history.at_or_before(29), Some((20, &"b")));
        assert_eq!(history.at_or_before(u64::MAX), Some((35, &"c")));
    }

    #[test]
    fn replay_is_bounded_and_preserves_history_on_failure() {
        let mut history = RollbackHistory::new(2).unwrap();
        history.record(10, 100u64).unwrap();
        assert_eq!(history.replay_to(9, 5, |_, _| Ok::<_, ()>(())), Err(ReplayError::MissingCheckpoint));
        assert_eq!(history.replay_to(14, 3, |_, _| Ok::<_, ()>(())), Err(ReplayError::StepLimit));
        assert_eq!(
            history.replay_to(13, 3, |state, tick| {
                *state += tick;
                Ok::<_, ()>(())
            }),
            Ok(136)
        );
        assert_eq!(
            history.replay_to(13, 3, |state, tick| {
                *state += tick;
                if tick == 12 {
                    Err("failed")
                } else {
                    Ok(())
                }
            }),
            Err(ReplayError::Step("failed"))
        );
        assert_eq!(history.get(10), Some(&100));
    }
}

#[cfg(test)]
mod bounded_encoding_tests {
    use super::*;

    #[test]
    fn encoded_history_respects_total_wire_budget() {
        let mut history = RollbackHistory::new(2).unwrap();
        history.record(3, 7u8).unwrap();
        history.record(4, 8u8).unwrap();
        let encode = |value: &u8| Some(vec![*value]);
        assert!(history.encode_bounded(11, encode).is_none());
        assert!(history.encode_bounded(37, encode).is_none());
        let bytes = history.encode_bounded(38, encode).unwrap();
        assert_eq!(bytes.len(), 38);
        let restored = RollbackHistory::decode(&bytes, 2, 1, |data| data.first().copied()).unwrap();
        assert_eq!(restored.get(4), Some(&8));
    }
}
