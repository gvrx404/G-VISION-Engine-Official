//! Bounded undo and redo history for streamed terrain editing.
use crate::{partition_terrain::HeightTransaction, streamed_collision_world::StreamedCollisionWorld};
use std::collections::VecDeque;

pub struct TerrainHistory {
    undo: VecDeque<HeightTransaction>,
    redo: Vec<HeightTransaction>,
    samples: usize,
    max_samples: usize,
    max_transactions: usize,
}

impl TerrainHistory {
    pub fn new(max_samples: usize, max_transactions: usize) -> Option<Self> {
        if max_samples == 0 || max_transactions == 0 {
            return None;
        }
        Some(Self { undo: VecDeque::new(), redo: Vec::new(), samples: 0, max_samples, max_transactions })
    }

    /// Record an already applied edit. Oversized transactions are returned
    /// to the caller. Recording a new edit clears the redo branch.
    pub fn record(&mut self, transaction: HeightTransaction) -> Result<(), HeightTransaction> {
        let count = transaction.sample_count();
        if count > self.max_samples {
            return Err(transaction);
        }
        if transaction.is_empty() {
            return Ok(());
        }
        if self.undo.try_reserve(1).is_err() {
            return Err(transaction);
        }
        for entry in self.redo.drain(..) {
            self.samples -= entry.sample_count();
        }
        while self.undo.len() >= self.max_transactions || self.samples > self.max_samples - count {
            let Some(oldest) = self.undo.pop_front() else { break };
            self.samples -= oldest.sample_count();
        }
        self.samples += count;
        self.undo.push_back(transaction);
        Ok(())
    }

    /// Discard both branches and release their sample storage.
    pub fn clear(&mut self) {
        self.undo.clear();
        self.undo.shrink_to_fit();
        self.redo.clear();
        self.redo.shrink_to_fit();
        self.samples = 0;
    }

    /// Record an already-applied edit, clearing stale history if it exceeds
    /// the budget. Returns false when the edit cannot be retained.
    pub fn record_applied(&mut self, transaction: HeightTransaction) -> bool {
        match self.record(transaction) {
            Ok(()) => true,
            Err(_) => {
                self.clear();
                false
            }
        }
    }

    /// Encode both branches in their existing stack order.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let mut len = 16usize;
        u32::try_from(self.undo.len()).ok()?;
        u32::try_from(self.redo.len()).ok()?;
        for entry in self.undo.iter().chain(&self.redo) {
            len = len.checked_add(4)?.checked_add(entry.encoded_len()?)?;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).ok()?;
        bytes.extend_from_slice(b"GVHS");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(self.undo.len()).ok()?.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(self.redo.len()).ok()?.to_le_bytes());
        for entry in self.undo.iter().chain(&self.redo) {
            bytes.extend_from_slice(&u32::try_from(entry.encoded_len()?).ok()?.to_le_bytes());
            entry.encode_into(&mut bytes)?;
        }
        Some(bytes)
    }

    /// Restore a journal within caller-supplied storage limits. Entries are
    /// validated against the current world when undo or redo is requested.
    pub fn decode(mut bytes: &[u8], side: u32, max_samples: usize, max_transactions: usize) -> Option<Self> {
        fn take_u32(bytes: &mut &[u8]) -> Option<u32> {
            let (head, tail) = bytes.split_at_checked(4)?;
            *bytes = tail;
            Some(u32::from_le_bytes(head.try_into().ok()?))
        }
        let (magic, rest) = bytes.split_at_checked(4)?;
        if magic != b"GVHS" || !(2..=1025).contains(&side) {
            return None;
        }
        bytes = rest;
        if take_u32(&mut bytes)? != 1 {
            return None;
        }
        let undo_count = take_u32(&mut bytes)? as usize;
        let redo_count = take_u32(&mut bytes)? as usize;
        let count = undo_count.checked_add(redo_count)?;
        if count > max_transactions || count > bytes.len() / 4 {
            return None;
        }
        let mut history = Self::new(max_samples, max_transactions)?;
        history.undo.try_reserve(undo_count).ok()?;
        history.redo.try_reserve(redo_count).ok()?;
        for i in 0..count {
            let len = take_u32(&mut bytes)? as usize;
            let (entry, tail) = bytes.split_at_checked(len)?;
            bytes = tail;
            let transaction = HeightTransaction::decode(entry, side, max_samples - history.samples)?;
            if transaction.is_empty() {
                return None;
            }
            history.samples += transaction.sample_count();
            if i < undo_count {
                history.undo.push_back(transaction);
            } else {
                history.redo.push(transaction);
            }
        }
        bytes.is_empty().then_some(history)
    }

    pub fn depths(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }

    /// Total stored samples across undo and redo transactions.
    pub fn sample_count(&self) -> usize {
        self.samples
    }

    /// Retained undo, redo and transaction payload capacities, excluding allocator metadata.
    pub fn memory_bytes(&self) -> usize {
        self.undo
            .capacity()
            .saturating_mul(std::mem::size_of::<HeightTransaction>())
            .saturating_add(self.redo.capacity().saturating_mul(std::mem::size_of::<HeightTransaction>()))
            .saturating_add(
                self.undo
                    .iter()
                    .chain(&self.redo)
                    .fold(0usize, |total, entry| total.saturating_add(entry.memory_bytes())),
            )
    }

    /// Change storage limits. Discard oldest undo entries first, then the
    /// farthest redo entries if needed. Invalid limits preserve the history.
    pub fn set_limits(&mut self, max_samples: usize, max_transactions: usize) -> Option<usize> {
        if max_samples == 0 || max_transactions == 0 {
            return None;
        }
        self.max_samples = max_samples;
        self.max_transactions = max_transactions;
        let mut discarded = 0;
        while self.samples > max_samples || self.undo.len().saturating_add(self.redo.len()) > max_transactions {
            if let Some(oldest) = self.undo.pop_front() {
                self.samples -= oldest.sample_count();
                discarded += 1;
                continue;
            }
            // Redo is a stack, so discard its farthest-future prefix in one
            // drain instead of shifting the remaining entries repeatedly.
            let mut remove = 0;
            while remove < self.redo.len()
                && (self.samples > max_samples
                    || self.undo.len().saturating_add(self.redo.len() - remove) > max_transactions)
            {
                self.samples -= self.redo[remove].sample_count();
                remove += 1;
            }
            if remove == 0 {
                break;
            }
            self.redo.drain(..remove);
            discarded += remove;
        }
        self.undo.shrink_to_fit();
        self.redo.shrink_to_fit();
        Some(discarded)
    }

    pub fn undo(&mut self, world: &mut StreamedCollisionWorld) -> Result<bool, &'static str> {
        let Some(transaction) = self.undo.back() else { return Ok(false) };
        self.redo.try_reserve(1).map_err(|_| "terrain history allocation failed")?;
        let (_, inverse) = world.swap_height_transaction(transaction)?;
        self.undo.pop_back();
        self.redo.push(inverse);
        Ok(true)
    }

    pub fn redo(&mut self, world: &mut StreamedCollisionWorld) -> Result<bool, &'static str> {
        let Some(transaction) = self.redo.last() else { return Ok(false) };
        self.undo.try_reserve(1).map_err(|_| "terrain history allocation failed")?;
        let (_, inverse) = world.swap_height_transaction(transaction)?;
        self.redo.pop();
        self.undo.push_back(inverse);
        Ok(true)
    }
}
