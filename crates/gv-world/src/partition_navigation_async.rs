use super::{
    partition_navigation::LINK_MAGIC, ActiveTile, NavMesh, NavigationTile, PartitionNavigation, PartitionStream, MAGIC,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    time::{Duration, Instant},
};

fn try_clone_name(name: &str) -> Option<String> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).ok()?;
    copy.push_str(name);
    Some(copy)
}

struct Completion {
    name: String,
    generation: u64,
    tile: Option<ActiveTile>,
    source_bytes: usize,
}

#[derive(Debug, Default)]
pub struct NavigationBakeUpdates {
    pub submitted: usize,
    pub submitted_bytes: usize,
    /// Eligible sources skipped because they exceeded this update's byte budget.
    pub byte_deferred: usize,
    pub activated: Vec<String>,
    pub released: Vec<String>,
    pub rejected: Vec<String>,
    pub stale: usize,
    pub outstanding: usize,
    /// Source payload bytes reserved until completions are collected.
    pub outstanding_bytes: usize,
}

/// Retained encoded terrain sources, excluding native mesh allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainSourceStats {
    pub count: usize,
    pub bytes: usize,
    pub max_count: usize,
    pub max_bytes: usize,
}

/// Bounded background baking. Native meshes move to the caller after baking.
pub struct AsyncNavigation {
    navigation: PartitionNavigation,
    jobs: gv_jobs::group::JobGroup,
    done: Sender<Completion>,
    completions: Receiver<Completion>,
    pending: HashMap<String, (u64, Arc<AtomicBool>)>,
    generation: u64,
    outstanding: usize,
    outstanding_bytes: usize,
    capacity: usize,
    terrain_sources: BTreeMap<String, Arc<Vec<u8>>>,
    terrain_capacity: usize,
    terrain_byte_capacity: usize,
    terrain_bytes: usize,
    released_terrain: BTreeSet<String>,
    submission_cursor: Option<String>,
    stream_id: Option<u64>,
}

/// Runtime tile names can be referenced by navigation links.
pub fn terrain_navigation_name(id: gv_terrain::RegionId) -> String {
    format!("terrain.{}.{}", id.0.x, id.0.y)
}

impl AsyncNavigation {
    pub fn new(workers: usize, capacity: usize) -> Option<Self> {
        if !(1..=4).contains(&workers) || !(1..=256).contains(&capacity) {
            return None;
        }
        let pool = Arc::new(gv_jobs::JobPool::try_with_capacity(workers, capacity).ok()?);
        Self::with_pool(pool, capacity)
    }

    /// Use a shared pool while retaining independent navigation shutdown.
    pub fn with_pool(pool: Arc<gv_jobs::JobPool>, capacity: usize) -> Option<Self> {
        if !(1..=256).contains(&capacity) {
            return None;
        }
        let jobs = gv_jobs::group::JobGroup::with_pending_limit(pool, capacity)?;
        let (done, completions) = mpsc::channel();
        Some(Self {
            navigation: PartitionNavigation::default(),
            jobs,
            done,
            completions,
            pending: HashMap::new(),
            generation: 0,
            outstanding: 0,
            outstanding_bytes: 0,
            capacity,
            terrain_sources: BTreeMap::new(),
            terrain_capacity: 256,
            terrain_byte_capacity: 64 * 1024 * 1024,
            terrain_bytes: 0,
            released_terrain: BTreeSet::new(),
            submission_cursor: None,
            stream_id: None,
        })
    }

    /// Set the maximum number of encoded terrain sources retained for baking.
    /// Existing sources are preserved if the requested capacity is too small.
    pub fn set_terrain_capacity(&mut self, capacity: usize) -> bool {
        if !(1..=4096).contains(&capacity) || capacity < self.terrain_sources.len() {
            return false;
        }
        self.terrain_capacity = capacity;
        true
    }

    /// Limit retained encoded source bytes. Existing sources remain intact
    /// when the new limit cannot accommodate them.
    pub fn set_terrain_byte_capacity(&mut self, capacity: usize) -> bool {
        if capacity == 0 || capacity < self.terrain_bytes {
            return false;
        }
        self.terrain_byte_capacity = capacity;
        true
    }

    /// Number and encoded byte size of retained terrain navigation sources.
    pub fn terrain_source_usage(&self) -> (usize, usize) {
        (self.terrain_sources.len(), self.terrain_bytes)
    }

    pub fn terrain_source_stats(&self) -> TerrainSourceStats {
        TerrainSourceStats {
            count: self.terrain_sources.len(),
            bytes: self.terrain_bytes,
            max_count: self.terrain_capacity,
            max_bytes: self.terrain_byte_capacity,
        }
    }

    /// Local pending jobs and aggregate activity of the shared pool.
    pub fn job_stats(&self) -> gv_jobs::group::GroupStats {
        self.jobs.stats()
    }

    fn invalidate_terrain(&mut self, name: &str) {
        if self.navigation.active.remove(name).is_some() {
            self.released_terrain.insert(name.to_owned());
            self.navigation.invalidate_topology();
        }
        self.navigation.rejected.remove(name);
        if let Some((_, cancelled)) = self.pending.remove(name) {
            cancelled.store(true, Ordering::Release);
        }
    }

    /// Invalidate a terrain tile immediately, even when regeneration is deferred.
    /// Paths through the previous tile are invalidated and queued work is cancelled.
    pub fn invalidate_terrain_region(&mut self, id: gv_terrain::RegionId) -> bool {
        let name = terrain_navigation_name(id);
        let existed = self.terrain_sources.remove(&name);
        if let Some(bytes) = &existed {
            self.terrain_bytes -= bytes.len();
        }
        self.invalidate_terrain(&name);
        existed.is_some()
    }

    /// Queue changed resident terrain for baking on the next sync. Unloaded
    /// regions are removed. Existing paths through changed tiles become invalid.
    pub fn update_terrain(
        &mut self,
        world: &crate::WorldStream,
        changed: &[gv_terrain::RegionId],
        radius: f32,
    ) -> Option<usize> {
        if !radius.is_finite() || !(0. ..=5.).contains(&radius) {
            return None;
        }
        let mut staged = BTreeMap::new();
        let mut resulting_count = self.terrain_sources.len();
        let mut resulting_bytes = self.terrain_bytes;
        for &id in changed {
            let name = terrain_navigation_name(id);
            if staged.contains_key(&name) {
                continue;
            }
            let source = if let Some(region) = world.region(id) {
                let [w, h] = region.resolution.to_array();
                let has_surface =
                    w >= 2 && h >= 2 && (0..h - 1).any(|z| (0..w - 1).any(|x| !region.holes[(z * w + x) as usize]));
                if has_surface {
                    Some(world.navigation_tile(id, radius)?.encode()?)
                } else {
                    None
                }
            } else {
                None
            };
            self.stage_terrain_source(&mut staged, name, source, &mut resulting_count, &mut resulting_bytes)?;
        }
        self.apply_terrain_sources(staged)
    }

    /// Queue navigation tiles from the currently active partition terrain.
    /// Activated and released IDs are resolved against the current terrain.
    pub fn update_partition_terrain(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        changes: &crate::partition_terrain::TerrainChanges,
        radius: f32,
    ) -> Option<usize> {
        if !radius.is_finite() || !(0. ..=5.).contains(&radius) {
            return None;
        }
        let mut staged = BTreeMap::new();
        let mut resulting_count = self.terrain_sources.len();
        let mut resulting_bytes = self.terrain_bytes;
        for &id in changes.activated.iter().chain(&changes.released) {
            let name = terrain_navigation_name(id);
            if staged.contains_key(&name) {
                continue;
            }
            let source = if let Some(region) = terrain.region(id) {
                let [w, h] = region.resolution.to_array();
                let has_surface =
                    w >= 2 && h >= 2 && (0..h - 1).any(|z| (0..w - 1).any(|x| !region.holes[(z * w + x) as usize]));
                if has_surface {
                    Some(NavigationTile::from_terrain(region, radius)?.encode()?)
                } else {
                    None
                }
            } else {
                None
            };
            self.stage_terrain_source(&mut staged, name, source, &mut resulting_count, &mut resulting_bytes)?;
        }
        self.apply_terrain_sources(staged)
    }

    fn stage_terrain_source(
        &self,
        staged: &mut BTreeMap<String, Option<Vec<u8>>>,
        name: String,
        source: Option<Vec<u8>>,
        resulting_count: &mut usize,
        resulting_bytes: &mut usize,
    ) -> Option<()> {
        let old = self.terrain_sources.get(&name);
        let old_len = old.map_or(0, |bytes| bytes.len());
        let new_len = source.as_ref().map_or(0, Vec::len);
        let next_count = resulting_count
            .checked_sub(usize::from(old.is_some() && source.is_none()))?
            .checked_add(usize::from(old.is_none() && source.is_some()))?;
        let next_bytes = resulting_bytes.checked_sub(old_len)?.checked_add(new_len)?;
        if next_count > self.terrain_capacity || next_bytes > self.terrain_byte_capacity {
            return None;
        }
        staged.insert(name, source);
        *resulting_count = next_count;
        *resulting_bytes = next_bytes;
        Some(())
    }

    fn apply_terrain_sources(&mut self, staged: BTreeMap<String, Option<Vec<u8>>>) -> Option<usize> {
        let resulting_count = self.terrain_sources.len()
            - staged
                .iter()
                .filter(|(name, source)| source.is_none() && self.terrain_sources.contains_key(*name))
                .count()
            + staged
                .iter()
                .filter(|(name, source)| source.is_some() && !self.terrain_sources.contains_key(*name))
                .count();
        if resulting_count > self.terrain_capacity {
            return None;
        }
        let mut resulting_bytes = self.terrain_bytes;
        for (name, source) in &staged {
            resulting_bytes = resulting_bytes.checked_sub(self.terrain_sources.get(name).map_or(0, |old| old.len()))?;
            resulting_bytes = resulting_bytes.checked_add(source.as_ref().map_or(0, Vec::len))?;
        }
        if resulting_bytes > self.terrain_byte_capacity {
            return None;
        }
        let mut count = 0;
        for (name, source) in staged {
            if self.terrain_sources.get(&name).map(|bytes| bytes.as_slice()) == source.as_deref() {
                continue;
            }
            self.invalidate_terrain(&name);
            if let Some(bytes) = source {
                self.terrain_sources.insert(name, Arc::new(bytes));
            } else {
                self.terrain_sources.remove(&name);
            }
            count += 1;
        }
        self.terrain_bytes = resulting_bytes;
        Some(count)
    }

    fn bind_stream(&mut self, id: u64) -> Option<Vec<String>> {
        if self.stream_id == Some(id) {
            return Some(Vec::new());
        }
        let mut released = Vec::new();
        released.try_reserve_exact(self.navigation.active.len().checked_add(self.navigation.links.len())?).ok()?;
        for name in self.navigation.active.keys().chain(self.navigation.links.keys()) {
            released.push(try_clone_name(name)?);
        }
        released.sort_unstable();
        released.dedup();
        self.stream_id = Some(id);
        self.navigation.residency_revision = None;
        self.navigation.active.clear();
        self.navigation.links.clear();
        self.navigation.rejected.clear();
        self.navigation.invalidate_topology();
        for (_, (_, cancelled)) in self.pending.drain() {
            cancelled.store(true, Ordering::Release);
        }
        // Outstanding reservations remain until their completions are collected.
        self.submission_cursor = None;
        Some(released)
    }

    /// Release removed assets, collect completed bakes and submit bounded work.
    /// Cancelled jobs remain counted until their completion is collected.
    pub fn sync(&mut self, stream: &PartitionStream, submit: usize, complete: usize) -> NavigationBakeUpdates {
        self.sync_with_byte_budget(stream, submit, complete, usize::MAX)
    }

    /// Also bound the total source bytes submitted during this update.
    /// Sources larger than the remaining budget are deferred to later updates.
    pub fn sync_with_byte_budget(
        &mut self,
        stream: &PartitionStream,
        submit: usize,
        complete: usize,
        max_submit_bytes: usize,
    ) -> NavigationBakeUpdates {
        self.sync_with_budgets(stream, submit, complete, max_submit_bytes, usize::MAX)
    }

    /// Bound both source payloads per update and outstanding source reservations.
    /// Cancelled jobs retain their reservation until their completion is collected.
    /// Native mesh allocations are outside these source-byte budgets.
    pub fn sync_with_budgets(
        &mut self,
        stream: &PartitionStream,
        submit: usize,
        complete: usize,
        max_submit_bytes: usize,
        max_outstanding_bytes: usize,
    ) -> NavigationBakeUpdates {
        self.sync_with_time_budget(stream, submit, complete, max_submit_bytes, max_outstanding_bytes, None)
    }

    /// Limit completion installation time as well as count and source bytes.
    /// A single installation may exceed the time limit.
    pub fn sync_with_time_budget(
        &mut self,
        stream: &PartitionStream,
        submit: usize,
        complete: usize,
        max_submit_bytes: usize,
        max_outstanding_bytes: usize,
        completion_time: Option<Duration>,
    ) -> NavigationBakeUpdates {
        let mut updates = NavigationBakeUpdates::default();
        let stream_asset_count = stream.resident_asset_count();
        let residency_revision = stream.residency_revision();
        let residency_changed =
            self.stream_id != Some(stream.id()) || self.navigation.residency_revision != Some(residency_revision);
        let link_asset_count = if residency_changed {
            stream.assets().filter(|(_, bytes)| bytes.starts_with(LINK_MAGIC)).count()
        } else {
            0
        };
        let completion_capacity = complete.min(self.pending.len());
        let Some(change_capacity) = link_asset_count.checked_add(completion_capacity) else { return updates };
        let Some(release_capacity) = self
            .navigation
            .active
            .len()
            .checked_add(self.navigation.links.len())
            .and_then(|count| count.checked_add(self.released_terrain.len()))
        else {
            return updates;
        };
        if updates.released.try_reserve_exact(release_capacity).is_err()
            || updates.activated.try_reserve(change_capacity).is_err()
            || updates.rejected.try_reserve(change_capacity).is_err()
            || self.navigation.active.try_reserve(completion_capacity).is_err()
            || self.navigation.rejected.try_reserve(change_capacity).is_err()
        {
            return updates;
        }
        let Some(released) = self.bind_stream(stream.id()) else { return updates };
        updates.released.extend(released);
        updates.released.extend(std::mem::take(&mut self.released_terrain));
        if residency_changed {
            self.navigation.active.retain(|name, _| {
                if self.terrain_sources.contains_key(name) || stream.asset(name).is_some() {
                    true
                } else {
                    updates.released.push(name.clone());
                    false
                }
            });
            self.navigation
                .rejected
                .retain(|name| self.terrain_sources.contains_key(name) || stream.asset(name).is_some());
            let Some(links) = self.navigation.sync_links(stream, link_asset_count) else { return updates };
            updates.activated.extend(links.activated);
            updates.released.extend(links.released);
            updates.rejected.extend(links.rejected);
            self.pending.retain(|name, (_, cancelled)| {
                if self.terrain_sources.contains_key(name) || stream.asset(name).is_some() {
                    true
                } else {
                    cancelled.store(true, Ordering::Release);
                    false
                }
            });
            self.navigation.residency_revision = Some(residency_revision);
        }
        let completion_start = Instant::now();
        for _ in 0..complete {
            if completion_time.is_some_and(|limit| completion_start.elapsed() >= limit) {
                break;
            }
            let Ok(done) = self.completions.try_recv() else { break };
            self.outstanding -= 1;
            self.outstanding_bytes -= done.source_bytes;
            if self.pending.get(&done.name).map(|p| p.0) != Some(done.generation) {
                updates.stale += 1;
                continue;
            }
            self.pending.remove(&done.name);
            if let Some(tile) = done.tile {
                updates.activated.push(done.name.clone());
                self.navigation.active.insert(done.name, tile);
            } else {
                self.navigation.rejected.insert(done.name.clone());
                updates.rejected.push(done.name);
            }
        }
        let Some(candidate_capacity) = self.terrain_sources.len().checked_add(stream_asset_count) else {
            return updates;
        };
        let mut candidates = Vec::new();
        if candidates.try_reserve_exact(candidate_capacity).is_err() {
            return updates;
        }
        let mut terrain_sources =
            self.terrain_sources.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())).peekable();
        let mut streamed = stream.assets().peekable();
        loop {
            let terrain_name = terrain_sources.peek().map(|(name, _)| *name);
            let stream_name = streamed.peek().map(|(name, _)| *name);
            let next = match (terrain_name, stream_name) {
                (Some(terrain_name), Some(stream_name)) if terrain_name <= stream_name => {
                    let source = terrain_sources.next();
                    if terrain_name == stream_name {
                        streamed.next();
                    }
                    source
                }
                (Some(_), Some(_)) => streamed.next(),
                (Some(_), None) => terrain_sources.next(),
                (None, Some(_)) => streamed.next(),
                (None, None) => break,
            };
            if let Some((name, bytes)) = next {
                if bytes.starts_with(MAGIC)
                    && !self.navigation.active.contains_key(name)
                    && !self.navigation.rejected.contains(name)
                    && !self.pending.contains_key(name)
                {
                    candidates.push((name, bytes));
                }
            }
        }
        if let Some(cursor) = &self.submission_cursor {
            let start = candidates.partition_point(|(name, _)| *name <= cursor.as_str());
            candidates.rotate_left(start);
        }
        for (name, bytes) in candidates {
            if updates.submitted >= submit || self.outstanding >= self.capacity {
                break;
            }
            if bytes.len() > max_submit_bytes.saturating_sub(updates.submitted_bytes)
                || bytes.len() > max_outstanding_bytes.saturating_sub(self.outstanding_bytes)
            {
                updates.byte_deferred += 1;
                continue;
            }
            let Some(generation) = self.generation.checked_add(1) else { break };
            if self.pending.try_reserve(1).is_err() {
                break;
            }
            let cancelled = Arc::new(AtomicBool::new(false));
            let source = self
                .terrain_sources
                .get(name)
                .cloned()
                .or_else(|| stream.shared_asset(name))
                .expect("candidate source remains resident during sync");
            let done = self.done.clone();
            let Some(job_name) = try_clone_name(name) else { break };
            let Some(pending_name) = try_clone_name(name) else { break };
            let Some(cursor_name) = try_clone_name(name) else { break };
            let token = Arc::clone(&cancelled);
            if self
                .jobs
                .try_submit(move || {
                    let tile = if token.load(Ordering::Acquire) {
                        None
                    } else {
                        // Always report completion so a failed bake cannot retain a reservation.
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            NavigationTile::decode(&source).and_then(|tile| {
                                let mesh = NavMesh::bake(&tile.vertices, &tile.triangles, tile.radius)?;
                                Some(ActiveTile { origin: tile.origin, mesh })
                            })
                        }))
                        .ok()
                        .flatten()
                    };
                    let _ = done.send(Completion { name: job_name, generation, tile, source_bytes: source.len() });
                })
                .is_err()
            {
                break;
            }
            self.generation = generation;
            self.pending.insert(pending_name, (generation, cancelled));
            self.submission_cursor = Some(cursor_name);
            self.outstanding += 1;
            self.outstanding_bytes += bytes.len();
            updates.submitted += 1;
            updates.submitted_bytes += bytes.len();
        }
        if !updates.activated.is_empty() || !updates.released.is_empty() {
            self.navigation.invalidate_topology();
        }
        updates.outstanding = self.outstanding;
        updates.outstanding_bytes = self.outstanding_bytes;
        updates
    }

    pub fn navigation(&mut self) -> &mut PartitionNavigation {
        &mut self.navigation
    }
}

impl Drop for AsyncNavigation {
    fn drop(&mut self) {
        for (_, cancelled) in self.pending.values() {
            cancelled.store(true, Ordering::Release);
        }
        self.jobs.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{Cell, CellManifest, WorldPartition};
    use crate::{region_entry, WorldStream};
    use glam::{DVec2, DVec3, UVec2};
    use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
    use std::{
        thread,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn switching_streams_cancels_pending_without_releasing_reservations_early() {
        let mut navigation = AsyncNavigation::new(1, 2).unwrap();
        navigation.bind_stream(1).unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));
        navigation.pending.insert("tile".into(), (1, Arc::clone(&cancelled)));
        navigation.navigation.rejected.insert("bad".into());
        navigation.outstanding = 1;
        navigation.outstanding_bytes = 32;
        assert!(navigation.bind_stream(1).unwrap().is_empty());
        assert!(!cancelled.load(Ordering::Acquire));
        navigation.bind_stream(2).unwrap();
        assert!(cancelled.load(Ordering::Acquire));
        assert!(navigation.pending.is_empty());
        assert!(navigation.navigation.rejected.is_empty());
        assert_eq!((navigation.outstanding, navigation.outstanding_bytes), (1, 32));
    }

    #[test]
    fn terrain_capacity_preserves_sources_on_rejected_updates() {
        let mut nav = AsyncNavigation::new(1, 4).unwrap();
        assert!(nav.set_terrain_capacity(1));
        assert_eq!(nav.apply_terrain_sources(BTreeMap::from([("a".into(), Some(vec![1, 2]))])), Some(1));
        assert_eq!(nav.terrain_source_usage(), (1, 2));
        assert_eq!(
            nav.terrain_source_stats(),
            TerrainSourceStats { count: 1, bytes: 2, max_count: 1, max_bytes: 64 * 1024 * 1024 }
        );
        assert!(!nav.set_terrain_byte_capacity(1));
        assert!(nav.set_terrain_byte_capacity(2));
        assert_eq!(nav.apply_terrain_sources(BTreeMap::from([("a".into(), Some(vec![1, 2, 3]))])), None);
        assert_eq!(nav.terrain_source_usage(), (1, 2));
        assert!(nav.set_terrain_byte_capacity(3));
        assert_eq!(nav.apply_terrain_sources(BTreeMap::from([("b".into(), Some(vec![3]))])), None);
        assert_eq!(nav.terrain_source_usage(), (1, 2));
        assert!(!nav.set_terrain_capacity(0));
        assert!(nav.set_terrain_capacity(2));
        assert_eq!(nav.apply_terrain_sources(BTreeMap::from([("b".into(), Some(vec![3]))])), Some(1));
        assert!(!nav.set_terrain_capacity(1));
        assert_eq!(nav.apply_terrain_sources(BTreeMap::from([("a".into(), None)])), Some(1));
        assert!(nav.set_terrain_capacity(1));
    }

    #[test]
    fn partition_terrain_updates_remove_stale_navigation_sources() {
        let terrain = crate::partition_terrain::PartitionTerrain::new(17).unwrap();
        let id = gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 2, y: 3 });
        let mut nav = AsyncNavigation::new(1, 4).unwrap();
        let name = terrain_navigation_name(id);
        nav.apply_terrain_sources(BTreeMap::from([(name.clone(), Some(MAGIC.to_vec()))])).unwrap();
        let changes = crate::partition_terrain::TerrainChanges { released: vec![id], ..Default::default() };
        assert_eq!(nav.update_partition_terrain(&terrain, &changes, f32::NAN), None);
        assert!(nav.terrain_sources.contains_key(&name));
        assert_eq!(nav.update_partition_terrain(&terrain, &changes, 0.4), Some(1));
        assert!(!nav.terrain_sources.contains_key(&name));
    }

    #[test]
    fn zero_completion_time_keeps_ready_jobs_for_later() {
        let partition = WorldPartition::new(DVec2::ZERO, 16., Vec::<(Cell, CellManifest)>::new()).unwrap();
        let stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4096, 4096).unwrap();
        let mut nav = AsyncNavigation::new(1, 4).unwrap();
        nav.apply_terrain_sources(BTreeMap::from([("bad".into(), Some(MAGIC.to_vec()))])).unwrap();
        assert_eq!(nav.sync(&stream, 1, 0).submitted, 1);
        nav.jobs.wait();
        let deferred = nav.sync_with_time_budget(&stream, 0, 1, usize::MAX, usize::MAX, Some(Duration::ZERO));
        assert_eq!(deferred.outstanding, 1);
        let completed = nav.sync(&stream, 0, 1);
        assert_eq!(completed.outstanding, 0);
        assert_eq!(completed.rejected, ["bad"]);
    }

    #[test]
    fn navigation_shutdown_keeps_shared_pool_available() {
        let pool = Arc::new(gv_jobs::JobPool::new(1));
        let nav = AsyncNavigation::with_pool(Arc::clone(&pool), 4).unwrap();
        drop(nav);
        let (tx, rx) = mpsc::channel();
        pool.submit(move || tx.send(42).unwrap()).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 42);
    }

    #[test]
    fn bake_submission_respects_byte_budget_without_blocking_smaller_sources() {
        let partition = WorldPartition::new(DVec2::ZERO, 16., Vec::<(Cell, CellManifest)>::new()).unwrap();
        let stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4096, 4096).unwrap();
        let mut nav = AsyncNavigation::new(1, 4).unwrap();
        let mut large = MAGIC.to_vec();
        large.extend_from_slice(&[0; 16]);
        nav.apply_terrain_sources(BTreeMap::from([("a".into(), Some(large))])).unwrap();
        nav.apply_terrain_sources(BTreeMap::from([("b".into(), Some(MAGIC.to_vec()))])).unwrap();
        let update = nav.sync_with_byte_budget(&stream, 4, 0, MAGIC.len());
        assert_eq!(update.submitted, 1);
        assert_eq!(update.submitted_bytes, MAGIC.len());
        assert_eq!(update.byte_deferred, 1);
        assert!(nav.pending.contains_key("b"));
        nav.invalidate_terrain("b");
        nav.apply_terrain_sources(BTreeMap::from([("b".into(), None)])).unwrap();
        let update = nav.sync_with_budgets(&stream, 4, 0, usize::MAX, MAGIC.len() + 16);
        assert_eq!(update.submitted, 0);
        assert_eq!(update.outstanding_bytes, MAGIC.len());
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let update = nav.sync_with_budgets(&stream, 0, 1, 0, 0);
            if update.outstanding == 0 {
                assert_eq!(update.outstanding_bytes, 0);
                break;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        let update = nav.sync_with_budgets(&stream, 4, 0, MAGIC.len() + 16, MAGIC.len() + 16);
        assert_eq!(update.submitted, 1);
        assert_eq!(update.outstanding_bytes, MAGIC.len() + 16);
        assert!(nav.pending.contains_key("a"));
    }

    #[test]
    fn bake_submission_rotates_when_a_source_changes_repeatedly() {
        let partition = WorldPartition::new(DVec2::ZERO, 16., Vec::<(Cell, CellManifest)>::new()).unwrap();
        let stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4096, 4096).unwrap();
        let mut nav = AsyncNavigation::new(1, 4).unwrap();
        for name in ["a", "b", "c"] {
            nav.apply_terrain_sources(BTreeMap::from([(name.into(), Some(MAGIC.to_vec()))])).unwrap();
        }
        assert_eq!(nav.sync(&stream, 1, 0).submitted, 1);
        assert!(nav.pending.contains_key("a"));
        nav.invalidate_terrain("a");
        assert_eq!(nav.sync(&stream, 1, 0).submitted, 1);
        assert!(nav.pending.contains_key("b"));
        nav.invalidate_terrain("b");
        assert_eq!(nav.sync(&stream, 1, 0).submitted, 1);
        assert!(nav.pending.contains_key("c"));
    }

    #[test]
    fn edited_terrain_replaces_async_navigation() {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(17));
        let entries = BTreeMap::from([(region_entry(id), gv_terrain::region_codec::encode(&region).unwrap())]);
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-terrain-nav-{stamp}.gvs"));
        std::fs::write(&path, gv_assets::stream_pack::encode(&entries).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 17, 0, 0, 1, 1).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while world.region(id).is_none() {
            assert!(Instant::now() < deadline);
            world.update(DVec3::ZERO, 1, 1).unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        let partition = WorldPartition::new(DVec2::ZERO, 16., Vec::<(Cell, CellManifest)>::new()).unwrap();
        let stream = PartitionStream::new(partition, path.clone(), 1, 1, 4096, 4096).unwrap();
        let mut nav = AsyncNavigation::new(1, 1).unwrap();
        assert_eq!(nav.update_terrain(&world, &[id], 0.4), Some(1));
        assert_eq!(nav.update_terrain(&world, &[id], 0.4), Some(0));
        let name = terrain_navigation_name(id);
        loop {
            assert!(Instant::now() < deadline);
            let update = nav.sync(&stream, 1, 1);
            assert!(update.rejected.is_empty());
            if update.activated.contains(&name) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let (_, changed) = world.brush((8, 8), 1, 1.).unwrap();
        assert_eq!(nav.update_terrain(&world, &changed, 0.4), Some(1));
        let update = nav.sync(&stream, 1, 0);
        assert_eq!(update.released, vec![name.clone()]);
        assert_eq!(update.submitted, 1);
        let (_, changed) = world.brush((8, 8), 1, 1.).unwrap();
        assert_eq!(nav.update_terrain(&world, &changed, 0.4), Some(1));
        let mut stale = 0;
        loop {
            assert!(Instant::now() < deadline);
            let update = nav.sync(&stream, 1, 1);
            stale += update.stale;
            assert!(update.rejected.is_empty());
            if update.activated.contains(&name) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        world.resident.get_mut(&id).unwrap().edited.as_mut().unwrap().holes.fill(true);
        assert_eq!(nav.update_terrain(&world, &[id], 0.4), Some(1));
        let update = nav.sync(&stream, 1, 1);
        assert_eq!(update.released, vec![name]);
        assert_eq!(update.submitted, 0);
        drop(nav);
        drop(stream);
        drop(world);
        std::fs::remove_file(path).unwrap();
    }
}
