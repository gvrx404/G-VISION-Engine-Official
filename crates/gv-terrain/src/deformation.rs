//! Sparse, persistent terrain height edits on a shared world sample grid.
use crate::{IVec2Compat, RegionId, TerrainRegion};
use glam::UVec2;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Default)]
pub struct HeightEdits {
    samples: HashMap<(i64, i64), f32>,
}

#[derive(Debug)]
pub struct EditTransaction {
    before: Vec<((i64, i64), Option<f32>)>,
}

impl EditTransaction {
    /// Combine already-applied transactions in chronological order into one
    /// undo step. For overlapping samples, retain the first previous value.
    pub fn merge(transactions: impl IntoIterator<Item = Self>) -> Self {
        let mut before = HashMap::new();
        for transaction in transactions {
            for (key, value) in transaction.before {
                before.entry(key).or_insert(value);
            }
        }
        let mut before: Vec<_> = before.into_iter().collect();
        before.sort_unstable_by_key(|(key, _)| *key);
        Self { before }
    }

    /// Encode undo data in sorted coordinate order for an editor journal.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let count = u32::try_from(self.before.len()).ok()?;
        let size = 12usize.checked_add(self.before.len().checked_mul(21)?)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).ok()?;
        bytes.extend_from_slice(b"GVET");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.before.len()).ok()?;
        entries.extend(self.before.iter());
        entries.sort_unstable_by_key(|(key, _)| *key);
        for ((x, z), value) in entries {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&z.to_le_bytes());
            bytes.push(u8::from(value.is_some()));
            bytes.extend_from_slice(&value.unwrap_or(0.).to_le_bytes());
        }
        Some(bytes)
    }

    /// Decode a bounded journal entry. Coordinates must be strictly sorted.
    pub fn decode(bytes: &[u8], max_samples: usize) -> Option<Self> {
        if bytes.len() < 12 || &bytes[..4] != b"GVET" || u32::from_le_bytes(bytes[4..8].try_into().ok()?) != 1 {
            return None;
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        if count > max_samples || bytes.len() != 12usize.checked_add(count.checked_mul(21)?)? {
            return None;
        }
        let mut before = Vec::new();
        before.try_reserve_exact(count).ok()?;
        for entry in bytes[12..].as_chunks::<21>().0 {
            let key =
                (i64::from_le_bytes(entry[..8].try_into().ok()?), i64::from_le_bytes(entry[8..16].try_into().ok()?));
            let value = f32::from_le_bytes(entry[17..21].try_into().ok()?);
            if entry[16] > 1
                || !value.is_finite()
                || (entry[16] == 0 && value != 0.)
                || (entry[16] == 1 && value == 0.)
                || before.last().is_some_and(|(previous, _)| *previous >= key)
            {
                return None;
            }
            before.push((key, (entry[16] == 1).then_some(value)));
        }
        Some(Self { before })
    }

    pub fn is_empty(&self) -> bool {
        self.before.is_empty()
    }
}

/// Bounded undo/redo history for already-applied terrain edits.
#[derive(Debug)]
pub struct EditHistory {
    undo: VecDeque<EditTransaction>,
    redo: Vec<EditTransaction>,
    samples: usize,
    max_steps: usize,
    max_samples: usize,
}

impl EditHistory {
    pub fn new(max_steps: usize, max_samples: usize) -> Self {
        Self { undo: VecDeque::new(), redo: Vec::new(), samples: 0, max_steps, max_samples }
    }

    /// Record an applied edit. An oversized edit clears history because older
    /// entries may no longer describe the current state.
    pub fn record(&mut self, edit: EditTransaction) {
        if edit.is_empty() {
            return;
        }
        self.samples -= self.redo.iter().map(|e| e.before.len()).sum::<usize>();
        self.redo.clear();
        let count = edit.before.len();
        if self.max_steps == 0 || count > self.max_samples {
            self.undo.clear();
            self.samples = 0;
            return;
        }
        while self.undo.len() >= self.max_steps || self.samples > self.max_samples - count {
            let oldest = self.undo.pop_front().expect("nonempty bounded history");
            self.samples -= oldest.before.len();
        }
        if self.undo.try_reserve(1).is_err() {
            self.undo.clear();
            self.samples = 0;
            return;
        }
        self.samples += count;
        self.undo.push_back(edit);
    }

    pub fn undo(&mut self, terrain: &mut HeightEdits) -> bool {
        let Some(edit) = self.undo.back() else { return false };
        if self.redo.try_reserve(1).is_err() {
            return false;
        }
        let Some(inverse) = terrain.try_swap_transaction(edit) else { return false };
        self.undo.pop_back();
        self.redo.push(inverse);
        true
    }

    pub fn redo(&mut self, terrain: &mut HeightEdits) -> bool {
        let Some(edit) = self.redo.last() else { return false };
        if self.undo.try_reserve(1).is_err() {
            return false;
        }
        let Some(inverse) = terrain.try_swap_transaction(edit) else { return false };
        self.redo.pop();
        self.undo.push_back(inverse);
        true
    }

    /// Undo and return all regions that need rebuilding, including shared borders.
    /// Invalid resolution leaves the history and terrain unchanged.
    pub fn undo_with_regions(&mut self, terrain: &mut HeightEdits, resolution: UVec2) -> Option<Vec<RegionId>> {
        if resolution.min_element() < 2 {
            return None;
        }
        let edit = self.undo.back()?;
        let regions = HeightEdits::try_affected(edit, resolution)?;
        self.redo.try_reserve(1).ok()?;
        let inverse = terrain.try_swap_transaction(edit)?;
        self.undo.pop_back();
        self.redo.push(inverse);
        Some(regions)
    }

    /// Redo and return the regions affected by the restored edit.
    pub fn redo_with_regions(&mut self, terrain: &mut HeightEdits, resolution: UVec2) -> Option<Vec<RegionId>> {
        if resolution.min_element() < 2 {
            return None;
        }
        let edit = self.redo.last()?;
        let regions = HeightEdits::try_affected(edit, resolution)?;
        self.undo.try_reserve(1).ok()?;
        let inverse = terrain.try_swap_transaction(edit)?;
        self.redo.pop();
        self.undo.push_back(inverse);
        Some(regions)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

impl HeightEdits {
    /// Replace sparse deltas atomically. Duplicate coordinates must agree.
    pub fn set_deltas(&mut self, deltas: &[((i64, i64), f32)]) -> Option<EditTransaction> {
        let mut unique = HashMap::new();
        unique.try_reserve(deltas.len()).ok()?;
        for &(key, value) in deltas {
            if !value.is_finite() || unique.insert(key, value).is_some_and(|old| old != value) {
                return None;
            }
        }
        let mut before = Vec::new();
        before.try_reserve_exact(unique.len()).ok()?;
        for (&key, &value) in &unique {
            let old = self.samples.get(&key).copied();
            if old.unwrap_or(0.) == value {
                continue;
            }
            before.push((key, old));
        }
        self.samples.try_reserve(before.len()).ok()?;
        for &(key, _) in &before {
            let value = unique[&key];
            if value == 0. {
                self.samples.remove(&key);
            } else {
                self.samples.insert(key, value);
            }
        }
        before.sort_unstable_by_key(|(key, _)| *key);
        Some(EditTransaction { before })
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Whether this region contains an edited sample, including shared borders.
    pub fn intersects(&self, id: RegionId, resolution: UVec2) -> Option<bool> {
        if resolution.min_element() < 2 {
            return None;
        }
        let x0 = i64::from(id.0.x).checked_mul(i64::from(resolution.x - 1))?;
        let z0 = i64::from(id.0.y).checked_mul(i64::from(resolution.y - 1))?;
        let x1 = x0.checked_add(i64::from(resolution.x - 1))?;
        let z1 = z0.checked_add(i64::from(resolution.y - 1))?;
        let count = u64::from(resolution.x) * u64::from(resolution.y);
        if self.samples.len() as u64 <= count {
            return Some(self.samples.keys().any(|&(x, z)| x >= x0 && x <= x1 && z >= z0 && z <= z1));
        }
        for z in z0..=z1 {
            for x in x0..=x1 {
                if self.samples.contains_key(&(x, z)) {
                    return Some(true);
                }
            }
        }
        Some(false)
    }

    pub fn get(&self, x: i64, z: i64) -> f32 {
        self.samples.get(&(x, z)).copied().unwrap_or(0.)
    }

    /// Apply a radial height delta in sample units. Return an undo transaction.
    pub fn brush(&mut self, center: (i64, i64), radius: u32, lift: f32) -> Option<EditTransaction> {
        if radius > 128 || !lift.is_finite() {
            return None;
        }
        let r = i64::from(radius);
        let mut changes = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let distance = ((dx * dx + dz * dz) as f32).sqrt();
                if distance > radius as f32 {
                    continue;
                }
                let key = (center.0.checked_add(dx)?, center.1.checked_add(dz)?);
                let old = self.samples.get(&key).copied();
                let next = old.unwrap_or(0.) + lift * (1. - distance / (radius as f32 + 1.));
                if !next.is_finite() {
                    return None;
                }
                if old.unwrap_or(0.) == next {
                    continue;
                }
                changes.try_reserve(1).ok()?;
                changes.push((key, old, next));
            }
        }
        let mut before = Vec::new();
        before.try_reserve_exact(changes.len()).ok()?;
        before.extend(changes.iter().map(|&(key, old, _)| (key, old)));
        self.samples.try_reserve(changes.len()).ok()?;
        for (key, _, next) in changes {
            if next == 0. {
                self.samples.remove(&key);
            } else {
                self.samples.insert(key, next);
            }
        }
        Some(EditTransaction { before })
    }

    /// Undo transactions in reverse application order.
    pub fn undo(&mut self, transaction: EditTransaction) {
        for (key, old) in transaction.before {
            if let Some(value) = old {
                self.samples.insert(key, value);
            } else {
                self.samples.remove(&key);
            }
        }
    }

    /// Restore a transaction and return the inverse for redo.
    pub fn swap_transaction(&mut self, transaction: EditTransaction) -> EditTransaction {
        self.try_swap_transaction(&transaction).expect("terrain transaction allocation failed")
    }

    /// Restore a transaction and return its inverse, leaving terrain unchanged on allocation failure.
    pub fn try_swap_transaction(&mut self, transaction: &EditTransaction) -> Option<EditTransaction> {
        let mut before = Vec::new();
        before.try_reserve_exact(transaction.before.len()).ok()?;
        before.extend(transaction.before.iter().map(|&(key, _)| (key, self.samples.get(&key).copied())));
        let inserts =
            transaction.before.iter().filter(|(key, value)| value.is_some() && !self.samples.contains_key(key)).count();
        self.samples.try_reserve(inserts).ok()?;
        for &(key, value) in &transaction.before {
            if let Some(value) = value {
                self.samples.insert(key, value);
            } else {
                self.samples.remove(&key);
            }
        }
        Some(EditTransaction { before })
    }

    /// Apply edits to a freshly loaded base region. Both copies of a shared
    /// border sample receive the same delta.
    pub fn apply(&self, region: &mut TerrainRegion) -> Option<()> {
        let [w, h] = region.resolution.to_array();
        if w < 2 || h < 2 || region.heights.len() != (w as usize).checked_mul(h as usize)? {
            return None;
        }
        let x0 = i64::from(region.id.0.x) * i64::from(w - 1);
        let z0 = i64::from(region.id.0.y) * i64::from(h - 1);
        let mut heights = Vec::new();
        heights.try_reserve_exact(region.heights.len()).ok()?;
        for z in 0..h {
            for x in 0..w {
                let i = z as usize * w as usize + x as usize;
                let value = region.heights[i] + self.get(x0 + i64::from(x), z0 + i64::from(z));
                if !value.is_finite() {
                    return None;
                }
                heights.push(value);
            }
        }
        region.heights = heights;
        Some(())
    }

    /// Regions touched by an undo transaction, including shared borders.
    pub fn affected(transaction: &EditTransaction, resolution: UVec2) -> Vec<RegionId> {
        if resolution.min_element() < 2 {
            return vec![];
        }
        Self::try_affected(transaction, resolution).unwrap_or_default()
    }

    fn try_affected(transaction: &EditTransaction, resolution: UVec2) -> Option<Vec<RegionId>> {
        if resolution.min_element() < 2 {
            return None;
        }
        let sx = i64::from(resolution.x - 1);
        let sz = i64::from(resolution.y - 1);
        let mut ids = HashSet::new();
        ids.try_reserve(transaction.before.len().checked_mul(4)?).ok()?;
        for &((x, z), _) in &transaction.before {
            let rx = x.div_euclid(sx);
            let rz = z.div_euclid(sz);
            for xx in [Some(rx), if x.rem_euclid(sx) == 0 { rx.checked_sub(1) } else { None }].into_iter().flatten() {
                for zz in [Some(rz), if z.rem_euclid(sz) == 0 { rz.checked_sub(1) } else { None }].into_iter().flatten()
                {
                    if let (Ok(x), Ok(y)) = (i32::try_from(xx), i32::try_from(zz)) {
                        ids.insert(RegionId(IVec2Compat { x, y }));
                    }
                }
            }
        }
        let mut result = Vec::new();
        result.try_reserve_exact(ids.len()).ok()?;
        result.extend(ids);
        result.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        Some(result)
    }

    /// Stable little-endian format GVHE, version 1, count, then x/z/delta.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let count = u32::try_from(self.samples.len()).ok()?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.samples.len()).ok()?;
        entries.extend(self.samples.iter());
        entries.sort_unstable_by_key(|(key, _)| **key);
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(12usize.checked_add(self.samples.len().checked_mul(20)?)?).ok()?;
        bytes.extend_from_slice(b"GVHE");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        for (&(x, z), &v) in entries {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&z.to_le_bytes());
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Some(bytes)
    }

    pub fn decode(bytes: &[u8], max_samples: usize) -> Option<Self> {
        if bytes.len() < 12 || &bytes[..4] != b"GVHE" || u32::from_le_bytes(bytes[4..8].try_into().ok()?) != 1 {
            return None;
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        if count > max_samples || bytes.len() != 12usize.checked_add(count.checked_mul(20)?)? {
            return None;
        }
        let mut samples = HashMap::new();
        samples.try_reserve(count).ok()?;
        for entry in bytes[12..].as_chunks::<20>().0 {
            let x = i64::from_le_bytes(entry[..8].try_into().ok()?);
            let z = i64::from_le_bytes(entry[8..16].try_into().ok()?);
            let value = f32::from_le_bytes(entry[16..20].try_into().ok()?);
            if !value.is_finite() || samples.insert((x, z), value).is_some() {
                return None;
            }
        }
        samples.retain(|_, value| *value != 0.);
        Some(Self { samples })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn undo_redo_report_shared_border_regions() {
        let mut terrain = HeightEdits::default();
        let mut history = EditHistory::new(4, 100);
        history.record(terrain.brush((0, 0), 0, 2.).unwrap());
        assert!(history.undo_with_regions(&mut terrain, UVec2::ONE).is_none());
        assert!(history.can_undo());
        let regions = history.undo_with_regions(&mut terrain, UVec2::splat(5)).unwrap();
        assert_eq!(regions.len(), 4);
        assert_eq!(terrain.get(0, 0), 0.);
        assert_eq!(history.redo_with_regions(&mut terrain, UVec2::splat(5)).unwrap(), regions);
        assert_eq!(terrain.get(0, 0), 2.);
    }

    #[test]
    fn history_bounds_and_branches() {
        let mut terrain = HeightEdits::default();
        let mut history = EditHistory::new(2, 2);
        for x in 0..3 {
            history.record(terrain.brush((x, 0), 0, 1.).unwrap());
        }
        assert!(history.undo(&mut terrain));
        assert!(history.undo(&mut terrain));
        assert!(!history.undo(&mut terrain));
        assert_eq!(terrain.get(0, 0), 1.);
        assert!(history.redo(&mut terrain));
        history.record(terrain.brush((8, 0), 0, 2.).unwrap());
        assert!(!history.can_redo());
        history.record(terrain.brush((0, 0), 1, 1.).unwrap());
        assert!(!history.can_undo());
    }

    #[test]
    fn journal_roundtrip_restores_previous_samples_and_rejects_invalid_data() {
        let mut edits = HeightEdits::default();
        edits.brush((0, 0), 0, 2.).unwrap();
        let change = edits.brush((0, 0), 1, 3.).unwrap();
        let bytes = change.encode().unwrap();
        assert!(EditTransaction::decode(&bytes, 1).is_none());
        let mut invalid = bytes.clone();
        invalid[28] = 2;
        assert!(EditTransaction::decode(&invalid, 100).is_none());
        edits.undo(EditTransaction::decode(&bytes, 100).unwrap());
        assert_eq!(edits.get(0, 0), 2.);
        assert_eq!(edits.get(1, 0), 0.);
    }

    #[test]
    fn merged_brush_stroke_undoes_and_redoes_overlapping_samples() {
        let mut edits = HeightEdits::default();
        let first = edits.brush((0, 0), 1, 2.).unwrap();
        let second = edits.brush((1, 0), 1, 3.).unwrap();
        let final_value = edits.get(1, 0);
        let stroke = EditTransaction::merge([first, second]);
        let redo = edits.swap_transaction(stroke);
        assert!(edits.is_empty());
        edits.swap_transaction(redo);
        assert_eq!(edits.get(1, 0), final_value);
        assert!(EditTransaction::merge([]).is_empty());
    }

    #[test]
    fn shared_borders_persist_and_undo() {
        let mut edits = HeightEdits::default();
        assert_eq!(edits.intersects(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3)), Some(false));
        let tx = edits.brush((0, 0), 1, 4.).unwrap();
        assert_eq!(edits.intersects(RegionId(IVec2Compat { x: -1, y: -1 }), UVec2::splat(3)), Some(true));
        assert_eq!(edits.intersects(RegionId(IVec2Compat { x: 20, y: 20 }), UVec2::splat(3)), Some(false));
        assert_eq!(edits.intersects(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::ONE), None);
        assert_eq!(HeightEdits::affected(&tx, UVec2::splat(3)).len(), 4);
        let bytes = edits.encode().unwrap();
        let restored = HeightEdits::decode(&bytes, 100).unwrap();
        let mut a = TerrainRegion::new(RegionId(IVec2Compat { x: -1, y: 0 }), UVec2::splat(3));
        let mut b = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3));
        restored.apply(&mut a).unwrap();
        restored.apply(&mut b).unwrap();
        assert_eq!(a.heights[2], b.heights[0]);
        assert_eq!(b.heights[0], 4.);
        edits.undo(tx);
        assert_eq!(edits.get(0, 0), 0.);
        assert!(HeightEdits::decode(&bytes, 1).is_none());
        assert!(HeightEdits::decode(&bytes[..bytes.len() - 1], 100).is_none());
    }
    #[test]
    fn overflow_does_not_partially_apply() {
        let mut edits = HeightEdits::default();
        assert!(edits.brush((i64::MAX, 0), 1, 1.).is_none());
        assert!(edits.samples.is_empty());
    }

    #[test]
    fn zero_and_opposing_brushes_leave_no_sparse_samples() {
        let mut edits = HeightEdits::default();
        assert!(edits.brush((0, 0), 3, 0.).unwrap().is_empty());
        let up = edits.brush((0, 0), 3, 2.).unwrap();
        let down = edits.brush((0, 0), 3, -2.).unwrap();
        assert!(edits.is_empty());
        assert_eq!(edits.encode().unwrap().len(), 12);
        let redo = edits.swap_transaction(down);
        assert_eq!(edits.get(0, 0), 2.);
        edits.undo(redo);
        edits.undo(up);
        assert!(edits.is_empty());
    }
}
