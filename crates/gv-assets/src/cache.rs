//! Resident asset bytes with atomic batch replacement.
use crate::AssetId;
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

/// Payload accounting excludes allocator overhead and temporary load buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetCacheStats {
    pub resident_bytes: usize,
    pub pinned_resident_bytes: usize,
    pub retired_bytes: usize,
    pub total_payload_bytes: usize,
    pub resident_budget: usize,
    pub total_budget: Option<usize>,
    pub over_budget_bytes: usize,
    pub generation: u64,
}

/// Results of releasing a set of streamed assets.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AssetEviction {
    pub removed: usize,
    pub pinned: usize,
    pub missing: usize,
    pub bytes_released: usize,
}

/// Result of trimming resident and externally retained payloads to their limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetTrim {
    pub evicted: usize,
    pub resident_bytes: usize,
    pub retired_bytes: usize,
    /// Bytes still over either limit after all eligible entries were evicted.
    pub over_budget: usize,
}

/// Outcome and memory snapshot for a dependency load admitted with LRU eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetLoadReport {
    pub evicted_entries: usize,
    pub changed_entries: usize,
    pub stats: AssetCacheStats,
}

/// An acquired payload and its asset identifier.
#[derive(Debug, Clone)]
pub struct ResidentAsset {
    pub id: AssetId,
    pub data: Arc<[u8]>,
}

pub struct AssetCache {
    entries: HashMap<AssetId, Arc<[u8]>>,
    bytes: usize,
    budget: usize,
    generation: u64,
    retired: Vec<(Weak<[u8]>, usize)>,
    total_budget: Option<usize>,
    last_used: HashMap<AssetId, u64>,
    access_clock: u64,
}

impl AssetCache {
    pub fn new(budget: usize) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            budget,
            generation: 0,
            retired: Vec::new(),
            total_budget: None,
            last_used: HashMap::new(),
            access_clock: 0,
        }
    }

    /// Bound resident bytes plus replaced allocations still held by external handles.
    pub fn with_total_budget(resident_budget: usize, total_budget: usize) -> Self {
        Self { total_budget: Some(total_budget), ..Self::new(resident_budget) }
    }

    pub fn get(&self, id: AssetId) -> Option<Arc<[u8]>> {
        self.entries.get(&id).cloned()
    }

    /// Acquire an asset and record its use for least-recently-used eviction.
    /// Plain get calls leave the eviction order unchanged.
    pub fn get_recent(&mut self, id: AssetId) -> Option<Arc<[u8]>> {
        let data = self.entries.get(&id)?.clone();
        self.record_use(id);
        Some(data)
    }

    /// Acquire a complete set of resident assets in caller order.
    /// Missing entries leave access history unchanged.
    pub fn acquire_many(&mut self, ids: &[AssetId]) -> Option<Vec<Arc<[u8]>>> {
        let mut output = Vec::new();
        self.acquire_many_into(ids, &mut output)?;
        Some(output)
    }

    /// Reuse output storage for a complete acquisition. Missing entries leave
    /// both the output and eviction history unchanged.
    pub fn acquire_many_into(&mut self, ids: &[AssetId], output: &mut Vec<Arc<[u8]>>) -> Option<()> {
        if ids.iter().any(|id| !self.entries.contains_key(id)) {
            return None;
        }
        output.try_reserve(ids.len().saturating_sub(output.len())).ok()?;
        output.clear();
        for &id in ids {
            output.push(Arc::clone(&self.entries[&id]));
            self.record_use(id);
        }
        Some(())
    }

    /// Acquire complete dependency trees in load order.
    /// Missing resident payloads leave access history unchanged.
    pub fn acquire_roots(
        &mut self,
        graph: &crate::dependencies::DependencyGraph,
        roots: impl IntoIterator<Item = AssetId>,
    ) -> Result<Option<Vec<ResidentAsset>>, crate::dependencies::DependencyError> {
        let order = graph.load_order_many(roots)?;
        if order.iter().any(|id| !self.entries.contains_key(id)) {
            return Ok(None);
        }
        let mut assets = Vec::new();
        if assets.try_reserve_exact(order.len()).is_err() {
            return Ok(None);
        }
        for id in order {
            let data = Arc::clone(&self.entries[&id]);
            self.record_use(id);
            assets.push(ResidentAsset { id, data });
        }
        Ok(Some(assets))
    }

    fn record_use(&mut self, id: AssetId) {
        if self.access_clock == u64::MAX {
            let mut ages: Vec<_> = self.last_used.iter().map(|(&id, &age)| (age, id)).collect();
            ages.sort_unstable();
            for (index, (_, asset)) in ages.iter().enumerate() {
                self.last_used.insert(*asset, index as u64 + 1);
            }
            self.access_clock = ages.len() as u64;
        }
        self.access_clock += 1;
        self.last_used.insert(id, self.access_clock);
    }

    pub fn resident_bytes(&self) -> usize {
        self.bytes
    }

    pub fn stats(&self) -> AssetCacheStats {
        let retired_bytes = self.retired_bytes();
        let total_payload_bytes = self.bytes.saturating_add(retired_bytes);
        let resident_over = self.bytes.saturating_sub(self.budget);
        let total_over = self.total_budget.map_or(0, |total| total_payload_bytes.saturating_sub(total));
        AssetCacheStats {
            resident_bytes: self.bytes,
            pinned_resident_bytes: self
                .entries
                .values()
                .filter(|data| Arc::strong_count(data) > 1)
                .fold(0usize, |sum, data| sum.saturating_add(data.len())),
            retired_bytes,
            total_payload_bytes,
            resident_budget: self.budget,
            total_budget: self.total_budget,
            over_budget_bytes: resident_over.max(total_over),
            generation: self.generation,
        }
    }

    /// Bytes held by replaced allocations that still have external strong handles.
    pub fn retired_bytes(&self) -> usize {
        self.retired
            .iter()
            .filter(|(data, _)| data.strong_count() != 0)
            .fold(0usize, |sum, (_, len)| sum.saturating_add(*len))
    }

    /// Release bookkeeping and allocations whose external handles have been dropped.
    pub fn collect_retired(&mut self) {
        self.retired.retain(|(data, _)| data.strong_count() != 0);
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Release a dependency tree while preserving assets used by retained roots.
    /// Invalid graphs leave the cache unchanged.
    pub fn release_roots(
        &mut self,
        graph: &crate::dependencies::DependencyGraph,
        released: impl IntoIterator<Item = AssetId>,
        retained: impl IntoIterator<Item = AssetId>,
    ) -> Result<AssetEviction, crate::dependencies::DependencyError> {
        let candidates = graph.release_order(released, retained)?;
        let pinned: Vec<_> = candidates
            .iter()
            .copied()
            .filter(|id| self.entries.get(id).is_some_and(|bytes| Arc::strong_count(bytes) > 1))
            .collect();
        // A live consumer also keeps its dependency tree resident.
        let live = self
            .entries
            .iter()
            .filter_map(|(&id, bytes)| (Arc::strong_count(bytes) > 1 && graph.contains(id)).then_some(id));
        let protected: std::collections::HashSet<_> = graph.load_order_many(live)?.into_iter().collect();
        let mut result = self.evict_ids(candidates.into_iter().filter(|id| !protected.contains(id)));
        result.pinned += pinned.len();
        Ok(result)
    }

    /// Release only the requested assets. Live handles pin their entries.
    /// Duplicate IDs are counted once and a successful batch advances generation once.
    pub fn evict_ids(&mut self, ids: impl IntoIterator<Item = AssetId>) -> AssetEviction {
        let mut result = AssetEviction::default();
        let mut seen = std::collections::HashSet::new();
        for id in ids {
            if !seen.insert(id) {
                continue;
            }
            match self.entries.get(&id) {
                None => result.missing += 1,
                Some(bytes) if Arc::strong_count(bytes) > 1 => result.pinned += 1,
                Some(_) => {
                    let bytes = self.entries.remove(&id).unwrap();
                    self.last_used.remove(&id);
                    self.bytes -= bytes.len();
                    result.bytes_released += bytes.len();
                    result.removed += 1;
                }
            }
        }
        if result.removed > 0 {
            self.generation = self.generation.saturating_add(1);
        }
        result
    }

    /// Remove unreferenced entries in deterministic ID order until the
    /// requested resident byte target is reached. Outstanding handles pin data.
    pub fn evict_unused(&mut self, target_bytes: usize) -> usize {
        self.collect_retired();
        let mut candidates = Vec::new();
        for (&id, bytes) in &self.entries {
            if Arc::strong_count(bytes) == 1 {
                if candidates.try_reserve(1).is_err() {
                    return 0;
                }
                candidates.push(id);
            }
        }
        candidates.sort_unstable();
        let mut removed = 0;
        for id in candidates {
            if self.bytes <= target_bytes {
                break;
            }
            if let Some(bytes) = self.entries.remove(&id) {
                self.bytes -= bytes.len();
                self.last_used.remove(&id);
                removed += 1;
            }
        }
        if removed > 0 {
            self.generation = self.generation.saturating_add(1);
        }
        removed
    }

    /// Evict unpinned assets from least to most recently used. Equal ages
    /// are ordered by ID for deterministic results.
    pub fn evict_lru(&mut self, target_bytes: usize) -> usize {
        self.evict_lru_protected(target_bytes, &std::collections::HashSet::new())
    }

    /// Trim in LRU order while preserving every dependency of retained roots
    /// and of externally pinned assets. Invalid graphs leave the cache unchanged.
    pub fn evict_lru_with_roots(
        &mut self,
        target_bytes: usize,
        graph: &crate::dependencies::DependencyGraph,
        roots: impl IntoIterator<Item = AssetId>,
    ) -> Result<usize, crate::dependencies::DependencyError> {
        let pinned = self
            .entries
            .iter()
            .filter_map(|(&id, data)| (Arc::strong_count(data) > 1 && graph.contains(id)).then_some(id));
        let protected = graph.load_order_many(roots.into_iter().chain(pinned))?.into_iter().collect();
        Ok(self.evict_lru_protected(target_bytes, &protected))
    }

    fn evict_lru_protected(&mut self, target_bytes: usize, protected: &std::collections::HashSet<AssetId>) -> usize {
        self.collect_retired();
        let mut candidates = Vec::new();
        for (&id, data) in &self.entries {
            if Arc::strong_count(data) == 1 && !protected.contains(&id) {
                if candidates.try_reserve(1).is_err() {
                    return 0;
                }
                candidates.push((self.last_used.get(&id).copied().unwrap_or(0), id));
            }
        }
        candidates.sort_unstable_by_key(|(age, id)| (*age, *id));
        let mut removed = 0;
        for (_, id) in candidates {
            if self.bytes <= target_bytes {
                break;
            }
            if let Some(data) = self.entries.remove(&id) {
                self.bytes -= data.len();
                self.last_used.remove(&id);
                removed += 1;
            }
        }
        if removed > 0 {
            self.generation = self.generation.saturating_add(1);
        }
        removed
    }

    /// Apply new runtime limits and trim eligible entries immediately.
    /// The report identifies any excess held by outstanding handles.
    pub fn set_budgets(&mut self, resident: usize, total: Option<usize>) -> AssetTrim {
        self.budget = resident;
        self.total_budget = total;
        self.trim_to_budget()
    }

    /// Evict unpinned entries in LRU order until both configured limits fit.
    /// Outstanding external handles may prevent the total limit from being met.
    pub fn trim_to_budget(&mut self) -> AssetTrim {
        self.collect_retired();
        let retired = self.retired_bytes();
        let target = self.total_budget.map_or(self.budget, |total| self.budget.min(total.saturating_sub(retired)));
        let evicted = self.evict_lru(target);
        let resident_bytes = self.bytes;
        let retired_bytes = self.retired_bytes();
        let resident_over = resident_bytes.saturating_sub(self.budget);
        let total_over =
            self.total_budget.map_or(0, |total| resident_bytes.saturating_add(retired_bytes).saturating_sub(total));
        AssetTrim { evicted, resident_bytes, retired_bytes, over_budget: resident_over.max(total_over) }
    }

    /// Apply only successful dependency loads. Failed loads leave the cache intact.
    pub fn apply_load(&mut self, load: crate::dependencies::DependencyLoad) -> Result<(), String> {
        match load {
            crate::dependencies::DependencyLoad::Complete(batch) => self.replace_batch(batch).map_err(str::to_owned),
            crate::dependencies::DependencyLoad::Failed(id, outcome) => Err(format!("Asset {id} failed: {outcome:?}")),
        }
    }

    /// Apply a successful load while retaining identical resident allocations.
    /// Returns the number of changed entries. Failed loads remain atomic.
    pub fn apply_load_if_changed(&mut self, load: crate::dependencies::DependencyLoad) -> Result<usize, String> {
        match load {
            crate::dependencies::DependencyLoad::Complete(batch) => {
                self.replace_batch_if_changed(batch).map_err(str::to_owned)
            }
            crate::dependencies::DependencyLoad::Failed(id, outcome) => Err(format!("Asset {id} failed: {outcome:?}")),
        }
    }

    /// Apply a completed dependency load while evicting eligible entries to fit.
    /// Failed loads and batches that cannot fit leave resident entries unchanged.
    pub fn apply_load_with_lru_eviction(
        &mut self,
        load: crate::dependencies::DependencyLoad,
        protected: &std::collections::HashSet<AssetId>,
    ) -> Result<AssetLoadReport, String> {
        match load {
            crate::dependencies::DependencyLoad::Complete(batch) => {
                self.replace_batch_with_lru_eviction(batch, protected).map_err(str::to_owned)
            }
            crate::dependencies::DependencyLoad::Failed(id, outcome) => Err(format!("Asset {id} failed: {outcome:?}")),
        }
    }

    /// Admit a batch by evicting least-recently-used unpinned entries as needed.
    /// Protected IDs are preserved. If the batch cannot fit, no resident entry is removed.
    pub fn replace_batch_with_lru_eviction(
        &mut self,
        mut batch: HashMap<AssetId, Vec<u8>>,
        protected: &std::collections::HashSet<AssetId>,
    ) -> Result<AssetLoadReport, &'static str> {
        // Reload batches commonly contain unchanged dependencies. Preserve their
        // resident allocations and external handles instead of charging the
        // total budget for duplicate old/new payloads.
        batch.retain(|id, data| self.entries.get(id).is_none_or(|old| old.as_ref() != data.as_slice()));
        let changed_entries = batch.len();
        if batch.is_empty() {
            return Ok(AssetLoadReport { evicted_entries: 0, changed_entries: 0, stats: self.stats() });
        }
        self.collect_retired();

        let mut resident_after = self.bytes;
        let mut replaced_pinned_bytes = 0usize;
        for (&id, data) in &batch {
            if let Some(old) = self.entries.get(&id) {
                resident_after = resident_after.checked_sub(old.len()).ok_or("Asset cache size underflow")?;
                if Arc::strong_count(old) > 1 {
                    replaced_pinned_bytes =
                        replaced_pinned_bytes.checked_add(old.len()).ok_or("Asset cache size overflow")?;
                }
            }
            resident_after = resident_after.checked_add(data.len()).ok_or("Asset cache size overflow")?;
        }

        let retired_after =
            self.retired_bytes().checked_add(replaced_pinned_bytes).ok_or("Asset cache size overflow")?;
        if self.total_budget.is_some_and(|total| retired_after > total) {
            return Err("Asset cache total budget exceeded");
        }
        let resident_limit =
            self.total_budget.map_or(self.budget, |total| self.budget.min(total.saturating_sub(retired_after)));
        let mut candidates = Vec::new();
        for (&id, data) in &self.entries {
            if !batch.contains_key(&id) && !protected.contains(&id) && Arc::strong_count(data) == 1 {
                candidates.try_reserve(1).map_err(|_| "Asset cache eviction planning allocation failed")?;
                candidates.push((self.last_used.get(&id).copied().unwrap_or(0), id, data.len()));
            }
        }
        candidates.sort_unstable_by_key(|&(age, id, _)| (age, id));

        let mut resident_after_eviction = resident_after;
        let mut victim_count = 0usize;
        for &(_, _, bytes) in &candidates {
            if resident_after_eviction <= resident_limit {
                break;
            }
            resident_after_eviction = resident_after_eviction.saturating_sub(bytes);
            victim_count += 1;
        }
        if resident_after_eviction > resident_limit {
            return if resident_after_eviction > self.budget {
                Err("Asset cache budget exceeded")
            } else {
                Err("Asset cache total budget exceeded")
            };
        }
        let generation = self.generation.checked_add(1).ok_or("Asset cache generation exhausted")?;
        let entries = self.prepare_batch(batch)?;
        let mut victim_ids = Vec::new();
        victim_ids.try_reserve_exact(victim_count).map_err(|_| "Asset cache eviction plan allocation failed")?;
        victim_ids.extend(candidates.into_iter().take(victim_count).map(|(_, id, _)| id));

        for id in &victim_ids {
            if let Some(data) = self.entries.remove(id) {
                self.bytes = self.bytes.saturating_sub(data.len());
                self.last_used.remove(id);
            }
        }
        self.commit_batch(entries, resident_after_eviction, generation);
        Ok(AssetLoadReport { evicted_entries: victim_ids.len(), changed_entries, stats: self.stats() })
    }

    /// Commit only changed payloads. Equal bytes preserve handles and do not
    /// advance the generation or consume retired-allocation budget.
    pub fn replace_batch_if_changed(&mut self, mut batch: HashMap<AssetId, Vec<u8>>) -> Result<usize, &'static str> {
        batch.retain(|id, data| self.entries.get(id).is_none_or(|old| old.as_ref() != data.as_slice()));
        let changed = batch.len();
        self.replace_batch(batch)?;
        Ok(changed)
    }

    /// Commit a completed dependency load as one generation. On failure all
    /// existing entries remain available. Existing handles retain old bytes.
    pub fn replace_batch(&mut self, batch: HashMap<AssetId, Vec<u8>>) -> Result<(), &'static str> {
        if batch.is_empty() {
            return Ok(());
        }
        let mut bytes = self.bytes;
        for id in batch.keys() {
            if let Some(old) = self.entries.get(id) {
                bytes -= old.len();
            }
        }
        for data in batch.values() {
            bytes = bytes.checked_add(data.len()).ok_or("Asset cache size overflow")?;
        }
        if bytes > self.budget {
            return Err("Asset cache budget exceeded");
        }
        self.collect_retired();
        if let Some(limit) = self.total_budget {
            let mut total = bytes.checked_add(self.retired_bytes()).ok_or("Asset cache size overflow")?;
            for id in batch.keys() {
                if let Some(old) = self.entries.get(id).filter(|old| Arc::strong_count(old) > 1) {
                    total = total.checked_add(old.len()).ok_or("Asset cache size overflow")?;
                }
            }
            if total > limit {
                return Err("Asset cache total budget exceeded");
            }
        }
        let generation = self.generation.checked_add(1).ok_or("Asset cache generation exhausted")?;
        let entries = self.prepare_batch(batch)?;
        self.commit_batch(entries, bytes, generation);
        Ok(())
    }

    fn prepare_batch(&mut self, batch: HashMap<AssetId, Vec<u8>>) -> Result<Vec<(AssetId, Vec<u8>)>, &'static str> {
        let mut entries = Vec::new();
        entries.try_reserve_exact(batch.len()).map_err(|_| "Asset cache batch allocation failed")?;
        entries.extend(batch);
        entries.sort_unstable_by_key(|(id, _)| *id);

        let mut new_entries = 0usize;
        let mut pinned_replacements = 0usize;
        for (id, _) in &entries {
            match self.entries.get(id) {
                None => new_entries += 1,
                Some(old) if Arc::strong_count(old) > 1 => pinned_replacements += 1,
                Some(_) => {}
            }
        }
        self.entries.try_reserve(new_entries).map_err(|_| "Asset cache index allocation failed")?;
        self.last_used.try_reserve(entries.len()).map_err(|_| "Asset cache LRU index allocation failed")?;
        self.retired.try_reserve(pinned_replacements).map_err(|_| "Asset cache retirement allocation failed")?;
        Ok(entries)
    }

    fn commit_batch(&mut self, entries: Vec<(AssetId, Vec<u8>)>, bytes: usize, generation: u64) {
        for (id, data) in entries {
            self.record_use(id);
            if let Some(old) = self.entries.insert(id, Arc::from(data)) {
                if Arc::strong_count(&old) > 1 {
                    self.retired.push((Arc::downgrade(&old), old.len()));
                }
            }
        }
        self.bytes = bytes;
        self.generation = generation;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn id(n: u128) -> AssetId {
        AssetId(uuid::Uuid::from_u128(n))
    }

    #[test]
    fn reusable_acquisition_preserves_output_on_missing_assets() {
        let mut cache = AssetCache::new(16);
        let a = id(1);
        let b = id(2);
        cache.replace_batch(HashMap::from([(a, vec![1]), (b, vec![2])])).unwrap();
        let mut output = Vec::with_capacity(4);
        cache.acquire_many_into(&[b, a, b], &mut output).unwrap();
        assert_eq!(output.iter().map(|data| data[0]).collect::<Vec<_>>(), [2, 1, 2]);
        let before = cache.access_clock;
        assert!(cache.acquire_many_into(&[a, id(3)], &mut output).is_none());
        assert_eq!(cache.access_clock, before);
        assert_eq!(output.len(), 3);
        assert_eq!(output.capacity(), 4);
        cache.acquire_many_into(&[], &mut output).unwrap();
        assert!(output.is_empty());
    }

    #[test]
    fn acquire_roots_validates_graph_and_residency_before_touching() {
        let mut graph = crate::dependencies::DependencyGraph::default();
        graph.insert(id(1), vec![]);
        graph.insert(id(2), vec![id(1)]);
        graph.insert(id(3), vec![id(1)]);
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1]), (id(2), vec![2])])).unwrap();
        let clock = cache.access_clock;
        assert!(cache.acquire_roots(&graph, [id(2), id(3)]).unwrap().is_none());
        assert_eq!(cache.access_clock, clock);
        assert!(matches!(cache.acquire_roots(&graph, [id(4)]), Err(crate::dependencies::DependencyError::Missing(_))));
        cache.replace_batch(HashMap::from([(id(3), vec![3])])).unwrap();
        let assets = cache.acquire_roots(&graph, [id(2), id(3)]).unwrap().unwrap();
        assert_eq!(assets.iter().map(|asset| asset.id).collect::<Vec<_>>(), [id(1), id(2), id(3)]);
        assert_eq!(cache.evict_lru(0), 0);
    }

    #[test]
    fn trim_reports_pinned_and_retired_bytes() {
        let mut cache = AssetCache::with_total_budget(12, 16);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4]), (id(2), vec![2; 4])])).unwrap();
        let retired = cache.get(id(1)).unwrap();
        cache.replace_batch(HashMap::from([(id(1), vec![3; 4])])).unwrap();
        let pinned = cache.get(id(1)).unwrap();
        let trim = cache.set_budgets(12, Some(3));
        assert_eq!(trim, AssetTrim { evicted: 1, resident_bytes: 4, retired_bytes: 4, over_budget: 5 });
        drop(retired);
        drop(pinned);
        assert_eq!(
            cache.trim_to_budget(),
            AssetTrim { evicted: 1, resident_bytes: 0, retired_bytes: 0, over_budget: 0 }
        );
    }

    #[test]
    fn unchanged_reload_keeps_pinned_handles_and_generation() {
        let mut cache = AssetCache::with_total_budget(8, 8);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4])])).unwrap();
        let pinned = cache.get(id(1)).unwrap();
        assert_eq!(cache.replace_batch_if_changed(HashMap::from([(id(1), vec![1; 4]), (id(2), vec![2; 4])])), Ok(1));
        assert!(Arc::ptr_eq(&pinned, &cache.get(id(1)).unwrap()));
        assert_eq!(cache.generation(), 2);
        assert_eq!(cache.replace_batch_if_changed(HashMap::from([(id(1), vec![1; 4])])), Ok(0));
        assert_eq!(cache.generation(), 2);
        assert!(cache.replace_batch_if_changed(HashMap::from([(id(1), vec![3; 4])])).is_err());
        assert_eq!(cache.generation(), 2);
    }

    #[test]
    fn access_clock_renormalization_preserves_lru_order() {
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4]), (id(2), vec![2; 4]), (id(3), vec![3; 4])])).unwrap();
        drop(cache.get_recent(id(1)));
        cache.access_clock = u64::MAX;
        drop(cache.get_recent(id(2)));
        assert_eq!(cache.evict_lru(8), 1);
        assert!(cache.get(id(3)).is_none());
        assert!(cache.get(id(1)).is_some());
        assert!(cache.get(id(2)).is_some());
    }

    #[test]
    fn batch_acquisition_is_atomic_and_preserves_order() {
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1]), (id(2), vec![2])])).unwrap();
        let clock = cache.access_clock;
        assert!(cache.acquire_many(&[id(1), id(3)]).is_none());
        assert_eq!(cache.access_clock, clock);
        let handles = cache.acquire_many(&[id(2), id(1), id(2)]).unwrap();
        assert_eq!(handles.iter().map(|data| data[0]).collect::<Vec<_>>(), [2, 1, 2]);
        assert_eq!(cache.evict_lru(0), 0);
        drop(handles);
        assert_eq!(cache.evict_lru(0), 2);
    }

    #[test]
    fn lru_eviction_preserves_recent_and_pinned_assets() {
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4]), (id(2), vec![2; 4]), (id(3), vec![3; 4])])).unwrap();
        let pinned = cache.get(id(3)).unwrap();
        drop(cache.get_recent(id(1)).unwrap());
        assert_eq!(cache.evict_lru(8), 1);
        assert!(cache.get(id(2)).is_none());
        assert!(cache.get(id(1)).is_some());
        assert_eq!(cache.evict_lru(0), 1);
        assert!(cache.get(id(3)).is_some());
        drop(pinned);
        assert_eq!(cache.evict_lru(0), 1);
    }

    #[test]
    fn total_budget_accounts_for_pinned_generations() {
        let mut cache = AssetCache::with_total_budget(8, 10);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4])])).unwrap();
        let old = cache.get(id(1)).unwrap();
        assert_eq!(cache.stats().pinned_resident_bytes, 4);
        assert_eq!(cache.stats().total_budget, Some(10));
        assert!(cache.replace_batch(HashMap::from([(id(1), vec![2; 8])])).is_err());
        assert_eq!(cache.generation(), 1);
        assert_eq!(&*cache.get(id(1)).unwrap(), &[1; 4]);
        drop(old);
        cache.replace_batch(HashMap::from([(id(1), vec![2; 8])])).unwrap();
        assert_eq!(cache.resident_bytes(), 8);
        assert_eq!(cache.retired_bytes(), 0);
    }

    #[test]
    fn releasing_roots_preserves_shared_assets_atomically() {
        let mut graph = crate::dependencies::DependencyGraph::default();
        graph.insert(id(1), vec![id(3)]);
        graph.insert(id(2), vec![id(3)]);
        graph.insert(id(3), vec![]);
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1]), (id(2), vec![2]), (id(3), vec![3])])).unwrap();
        assert!(cache.release_roots(&graph, [id(1)], [id(9)]).is_err());
        assert_eq!(cache.generation(), 1);
        assert_eq!(cache.release_roots(&graph, [id(1)], [id(2)]).unwrap().removed, 1);
        assert!(cache.get(id(1)).is_none());
        assert!(cache.get(id(3)).is_some());
    }

    #[test]
    fn releasing_roots_keeps_dependencies_of_pinned_consumers() {
        let mut graph = crate::dependencies::DependencyGraph::default();
        graph.insert(id(1), vec![id(2)]);
        graph.insert(id(2), vec![id(3)]);
        graph.insert(id(3), vec![]);
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1]), (id(2), vec![2]), (id(3), vec![3])])).unwrap();
        let handle = cache.get(id(1)).unwrap();
        let result = cache.release_roots(&graph, [id(1)], []).unwrap();
        assert_eq!(result.removed, 0);
        assert_eq!(result.pinned, 1);
        assert!(cache.get(id(2)).is_some());
        assert!(cache.get(id(3)).is_some());
        drop(handle);
        assert_eq!(cache.release_roots(&graph, [id(1)], []).unwrap().removed, 3);
    }

    #[test]
    fn release_preserves_dependencies_of_live_consumers_outside_the_release_tree() {
        let mut graph = crate::dependencies::DependencyGraph::default();
        graph.insert(id(1), vec![id(2)]);
        graph.insert(id(2), vec![]);
        graph.insert(id(3), vec![id(2)]);
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1]), (id(2), vec![2]), (id(3), vec![3])])).unwrap();
        let handle = cache.get(id(3)).unwrap();
        assert_eq!(cache.release_roots(&graph, [id(1)], []).unwrap().removed, 1);
        assert!(cache.get(id(2)).is_some());
        drop(handle);
        assert_eq!(cache.release_roots(&graph, [id(2)], []).unwrap().removed, 1);
    }

    #[test]
    fn scoped_eviction_preserves_unrelated_and_pinned_assets() {
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4]), (id(2), vec![2; 3]), (id(3), vec![3; 2])])).unwrap();
        let pinned = cache.get(id(2)).unwrap();
        assert_eq!(
            cache.evict_ids([id(1), id(1), id(2), id(4)]),
            AssetEviction { removed: 1, pinned: 1, missing: 1, bytes_released: 4 }
        );
        assert_eq!(cache.generation(), 2);
        assert_eq!(cache.resident_bytes(), 5);
        assert!(cache.get(id(3)).is_some());
        drop(pinned);
        assert_eq!(cache.evict_ids([id(2)]).removed, 1);
        assert_eq!(cache.generation(), 3);
        assert_eq!(cache.evict_ids([id(2)]).missing, 1);
        assert_eq!(cache.generation(), 3);
    }

    #[test]
    fn eviction_keeps_live_handles() {
        let mut cache = AssetCache::new(16);
        cache.replace_batch(HashMap::from([(id(1), vec![1; 4]), (id(2), vec![2; 4])])).unwrap();
        let pinned = cache.get(id(1)).unwrap();
        assert_eq!(cache.evict_unused(0), 1);
        assert_eq!(cache.resident_bytes(), 4);
        assert!(cache.get(id(2)).is_none());
        drop(pinned);
        assert_eq!(cache.evict_unused(0), 1);
        assert_eq!(cache.resident_bytes(), 0);
    }

    #[test]
    fn failed_reload_preserves_cache_and_old_handles() {
        let mut cache = AssetCache::new(4);
        cache.replace_batch(HashMap::from([(id(1), vec![1, 2])])).unwrap();
        assert!(cache
            .apply_load(crate::dependencies::DependencyLoad::Failed(id(1), crate::async_pack::Outcome::Missing))
            .is_err());
        let old = cache.get(id(1)).unwrap();
        assert!(cache.replace_batch(HashMap::from([(id(1), vec![3; 5])])).is_err());
        assert_eq!(cache.generation(), 1);
        assert_eq!(&*cache.get(id(1)).unwrap(), &[1, 2]);
        cache.replace_batch(HashMap::from([(id(1), vec![4; 4])])).unwrap();
        assert_eq!(&*old, &[1, 2]);
        assert_eq!(cache.resident_bytes(), 4);
        assert_eq!(cache.retired_bytes(), 2);
        assert_eq!(cache.stats().pinned_resident_bytes, 0);
        cache.collect_retired();
        assert_eq!(cache.retired_bytes(), 2);
        drop(old);
        cache.collect_retired();
        assert_eq!(cache.retired_bytes(), 0);
        assert_eq!(cache.generation(), 2);
    }
}

#[cfg(test)]
mod protected_trim_tests {
    use super::*;
    use crate::dependencies::DependencyGraph;

    fn id(n: u128) -> AssetId {
        AssetId(uuid::Uuid::from_u128(n))
    }

    #[test]
    fn trim_preserves_root_and_pinned_dependencies() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2)]);
        graph.insert(id(2), vec![]);
        graph.insert(id(3), vec![id(4)]);
        graph.insert(id(4), vec![]);
        graph.insert(id(5), vec![]);
        let mut cache = AssetCache::new(100);
        cache.replace_batch((1..=5).map(|n| (id(n), vec![0; 4])).collect()).unwrap();
        let pin = cache.get(id(3)).unwrap();
        assert_eq!(cache.evict_lru_with_roots(0, &graph, [id(1)]), Ok(1));
        assert!(cache.get(id(2)).is_some());
        assert!(cache.get(id(4)).is_some());
        drop(pin);
        assert_eq!(cache.evict_lru_with_roots(0, &graph, []), Ok(4));
    }

    #[test]
    fn invalid_root_leaves_cache_untouched() {
        let graph = DependencyGraph::default();
        let mut cache = AssetCache::new(100);
        cache.replace_batch([(id(1), vec![0; 4])].into_iter().collect()).unwrap();
        let generation = cache.generation();
        assert!(cache.evict_lru_with_roots(0, &graph, [id(9)]).is_err());
        assert_eq!(cache.resident_bytes(), 4);
        assert_eq!(cache.generation(), generation);
    }
}
