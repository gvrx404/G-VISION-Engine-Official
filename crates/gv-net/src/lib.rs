use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
pub mod ack;
pub mod fragment;
pub mod interest;
pub mod replication;
pub mod simulation;
pub mod transform_codec;
pub mod weather;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Tick(pub u64);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputCommand {
    pub tick: Tick,
    pub buttons: u32,
    pub move_x: i16,
    pub move_y: i16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityDelta {
    pub entity: u64,
    pub component_type: u16,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub tick: Tick,
    pub base: Option<Tick>,
    pub entities: Vec<EntityDelta>,
}

#[derive(Debug)]
pub struct RewindHistory<T> {
    capacity: usize,
    frames: VecDeque<(Tick, T)>,
}

impl<T> RewindHistory<T> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self { capacity, frames: VecDeque::with_capacity(capacity) }
    }
    pub fn push(&mut self, tick: Tick, value: T) {
        if self.frames.len() == self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back((tick, value));
    }

    /// Change the rollback window. Shrinking discards the oldest frames.
    /// A zero capacity is rejected without changing the history.
    pub fn set_capacity(&mut self, capacity: usize) -> bool {
        if capacity == 0 {
            return false;
        }
        while self.frames.len() > capacity {
            self.frames.pop_front();
        }
        self.capacity = capacity;
        if self.frames.capacity() > capacity {
            self.frames.shrink_to(capacity);
        }
        true
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Borrow a historical value without copying its payload.
    pub fn get_ref(&self, tick: Tick) -> Option<&T> {
        self.frames.iter().rev().find(|(t, _)| *t == tick).map(|(_, value)| value)
    }

    /// Discard frames after the most recent occurrence of this tick.
    /// Returns false and preserves history when the tick is absent.
    pub fn rewind_to(&mut self, tick: Tick) -> bool {
        let Some(index) = self.frames.iter().rposition(|(t, _)| *t == tick) else { return false };
        self.frames.truncate(index + 1);
        true
    }

    pub fn latest_tick(&self) -> Option<Tick> {
        self.frames.back().map(|(tick, _)| *tick)
    }
}

impl<T: Clone> RewindHistory<T> {
    pub fn get(&self, tick: Tick) -> Option<T> {
        self.get_ref(tick).cloned()
    }
}

pub trait ServerAuthority {
    fn validate_input(&self, input: &InputCommand) -> bool;
    fn build_snapshot(&self, client_id: u64, tick: Tick) -> Snapshot;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resizing_history_preserves_newest_frames() {
        let mut history = RewindHistory::new(4);
        for tick in 1..=4 {
            history.push(Tick(tick), tick);
        }
        assert!(!history.set_capacity(0));
        assert_eq!(history.capacity(), 4);
        assert!(history.set_capacity(2));
        assert_eq!(history.get_ref(Tick(2)), None);
        assert_eq!(history.get_ref(Tick(3)), Some(&3));
        assert_eq!(history.latest_tick(), Some(Tick(4)));
        assert!(history.set_capacity(5));
        history.push(Tick(5), 5);
        assert_eq!(history.get_ref(Tick(3)), Some(&3));
    }
    #[test]
    fn history_is_bounded_and_rewindable() {
        let mut history = RewindHistory::new(2);
        history.push(Tick(1), 10);
        history.push(Tick(2), 20);
        history.push(Tick(3), 30);
        assert_eq!(history.get(Tick(1)), None);
        assert_eq!(history.get(Tick(2)), Some(20));
    }

    #[test]
    fn history_can_borrow_nonclone_payloads() {
        struct NonClone(u32);
        let mut history = RewindHistory::new(2);
        history.push(Tick(1), NonClone(42));
        assert_eq!(history.get_ref(Tick(1)).map(|v| v.0), Some(42));
    }

    #[test]
    fn rewind_discards_future_before_resimulation() {
        let mut history = RewindHistory::new(4);
        assert_eq!(history.latest_tick(), None);
        for tick in 1..=4 {
            history.push(Tick(tick), tick * 10);
        }
        assert!(!history.rewind_to(Tick(0)));
        assert_eq!(history.latest_tick(), Some(Tick(4)));
        assert!(history.rewind_to(Tick(2)));
        assert_eq!(history.get(Tick(3)), None);
        history.push(Tick(3), 99);
        assert_eq!(history.get(Tick(3)), Some(99));
        assert_eq!(history.latest_tick(), Some(Tick(3)));
        history.push(Tick(3), 100);
        assert!(history.rewind_to(Tick(3)));
        assert_eq!(history.get(Tick(3)), Some(100));
    }
}
