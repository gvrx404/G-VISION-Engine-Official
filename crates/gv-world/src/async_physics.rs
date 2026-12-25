//! Bounded background collision cooking with revision checks on the physics thread.
use crate::{
    partition_terrain::{PartitionTerrain, TerrainChanges},
    WorldChanges, WorldStream,
};
use glam::DVec3;
use gv_jolt::{
    terrain::{PreparedCollider, TerrainColliders},
    Physics,
};
use gv_terrain::{RegionId, TerrainRegion};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    time::{Duration, Instant},
};

type Key = (i32, i32);
struct Revision {
    number: u64,
    cancelled: Arc<AtomicBool>,
}
struct Completion {
    key: Key,
    revision: u64,
    collider: Option<PreparedCollider>,
}

#[derive(Default, Debug)]
pub struct AsyncPhysicsUpdates {
    pub submitted: usize,
    pub installed: usize,
    pub failed: usize,
    pub stale: usize,
    pub deferred: usize,
    pub queued: usize,
    pub outstanding: usize,
}

pub struct AsyncWorldPhysics {
    colliders: TerrainColliders,
    jobs: gv_jobs::group::JobGroup,
    done: Sender<Completion>,
    completions: Receiver<Completion>,
    ready: VecDeque<Completion>,
    deferred: VecDeque<Completion>,
    queued: BTreeMap<Key, u64>,
    latest: HashMap<Key, Revision>,
    installed_current: HashSet<Key>,
    known_regions: HashSet<Key>,
    partition_snapshot: Option<HashMap<Key, u64>>,
    failed: HashSet<Key>,
    revision: u64,
    outstanding: usize,
    capacity: usize,
}

impl AsyncWorldPhysics {
    pub fn new(origin: DVec3, workers: usize, capacity: usize) -> Option<Self> {
        if !(1..=8).contains(&workers) || capacity == 0 || capacity > 1024 {
            return None;
        }
        let pool = Arc::new(gv_jobs::JobPool::try_with_capacity(workers, capacity).ok()?);
        Self::with_pool(origin, pool, capacity)
    }

    /// Use a shared pool. Stopping physics drains only its own cooking jobs.
    pub fn with_pool(origin: DVec3, pool: Arc<gv_jobs::JobPool>, capacity: usize) -> Option<Self> {
        if capacity == 0 || capacity > 1024 {
            return None;
        }
        let colliders = TerrainColliders::new(origin)?;
        let jobs = gv_jobs::group::JobGroup::with_pending_limit(pool, capacity)?;
        let (done, completions) = mpsc::channel();
        let mut ready = VecDeque::new();
        ready.try_reserve_exact(capacity).ok()?;
        let mut deferred = VecDeque::new();
        deferred.try_reserve_exact(capacity).ok()?;
        Some(Self {
            colliders,
            jobs,
            done,
            completions,
            ready,
            deferred,
            queued: BTreeMap::new(),
            latest: HashMap::new(),
            installed_current: HashSet::new(),
            known_regions: HashSet::new(),
            partition_snapshot: None,
            failed: HashSet::new(),
            revision: 0,
            outstanding: 0,
            capacity,
        })
    }

    /// Local pending jobs and aggregate activity of the shared pool.
    pub fn job_stats(&self) -> gv_jobs::group::GroupStats {
        self.jobs.stats()
    }

    /// Whether the latest notified region revision has an installed collider.
    /// An older collider may remain active while an edited region is being cooked.
    pub fn region_ready(&self, id: RegionId) -> bool {
        self.installed_current.contains(&(id.0.x, id.0.y))
    }

    /// Regions whose latest collider could not be prepared or installed.
    pub fn failed_regions(&self) -> impl Iterator<Item = RegionId> + '_ {
        self.failed.iter().copied().map(region_id)
    }

    /// Queue failed regions for another attempt. The next update checks that
    /// each region is still resident and applies the usual submission budget.
    pub fn retry_failed(&mut self) -> usize {
        let failed = std::mem::take(&mut self.failed);
        let count = failed.len();
        for key in failed {
            self.queue_revision(key);
        }
        count
    }

    fn queue_revision(&mut self, key: Key) {
        self.revision = self.revision.checked_add(1).expect("collision revision exhausted");
        self.installed_current.remove(&key);
        self.failed.remove(&key);
        let revision = Revision { number: self.revision, cancelled: Arc::new(AtomicBool::new(false)) };
        if let Some(old) = self.latest.insert(key, revision) {
            old.cancelled.store(true, Ordering::Release);
        }
        self.queued.insert(key, self.revision);
    }

    /// World-space origin used to install colliders into the physics world.
    pub fn world_origin(&self) -> DVec3 {
        self.colliders.world_origin()
    }

    /// Notify every load, unload and edit before calling this update. Budgets
    /// limit submissions and completion processing separately. Cooking happens
    /// on workers and body creation remains on the physics thread.
    pub fn update(
        &mut self,
        world: &WorldStream,
        physics: &mut Physics,
        changes: &WorldChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
    ) -> AsyncPhysicsUpdates {
        self.update_prioritized(world, physics, changes, edited, submit_budget, completion_budget, None)
    }

    /// Prioritize queued regions nearest the current camera region. Already
    /// submitted work is not preempted. Priority selection scans the queue.
    #[allow(clippy::too_many_arguments)]
    pub fn update_near(
        &mut self,
        world: &WorldStream,
        physics: &mut Physics,
        changes: &WorldChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera_region: RegionId,
    ) -> AsyncPhysicsUpdates {
        self.update_prioritized(world, physics, changes, edited, submit_budget, completion_budget, Some(camera_region))
    }

    /// Limit physics-thread completion work by count and elapsed time. The time
    /// limit is checked between installations, so one installation may exceed it.
    #[allow(clippy::too_many_arguments)]
    pub fn update_near_with_time_budget(
        &mut self,
        world: &WorldStream,
        physics: &mut Physics,
        changes: &WorldChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera_region: RegionId,
        completion_time: Duration,
    ) -> AsyncPhysicsUpdates {
        self.update_source_with_edits(
            physics,
            &changes.loaded,
            edited,
            &changes.unloaded,
            submit_budget,
            completion_budget,
            Some(camera_region),
            Some(completion_time),
            |id| world.region(id),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_prioritized(
        &mut self,
        world: &WorldStream,
        physics: &mut Physics,
        changes: &WorldChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
    ) -> AsyncPhysicsUpdates {
        self.update_source_with_edits(
            physics,
            &changes.loaded,
            edited,
            &changes.unloaded,
            submit_budget,
            completion_budget,
            camera_region,
            None,
            |id| world.region(id),
        )
    }

    /// Cook partition terrain on workers and install completed shapes on the physics thread.
    pub fn update_partition(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        changes: &TerrainChanges,
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
    ) -> AsyncPhysicsUpdates {
        self.update_source(
            physics,
            &changes.activated,
            &changes.released,
            submit_budget,
            completion_budget,
            camera_region,
            None,
            |id| terrain.region(id),
        )
    }

    /// Reconcile resident terrain fingerprints, including edits, without requiring
    /// the caller to retain every TerrainChanges event. Use this each frame when
    /// working from a partition snapshot. Switching from event-based updates
    /// rebuilds the known regions on the first snapshot.
    pub fn update_partition_snapshot(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
    ) -> AsyncPhysicsUpdates {
        self.update_partition_snapshot_with_time_budget(
            terrain,
            physics,
            submit_budget,
            completion_budget,
            camera_region,
            None,
        )
    }

    /// Snapshot reconciliation with an optional soft completion time limit.
    pub fn update_partition_snapshot_with_time_budget(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
        completion_time: Option<Duration>,
    ) -> AsyncPhysicsUpdates {
        let mut current = HashMap::new();
        if current.try_reserve(terrain.regions_with_fingerprints().count()).is_err() {
            return AsyncPhysicsUpdates::default();
        }
        current
            .extend(terrain.regions_with_fingerprints().map(|(region, hash)| ((region.id.0.x, region.id.0.y), hash)));
        let Some((loaded, unloaded)) =
            crate::partition_terrain::snapshot_changes(&current, self.partition_snapshot.as_ref(), &self.known_regions)
        else {
            return AsyncPhysicsUpdates::default();
        };
        let stats = self.update_source(
            physics,
            &loaded,
            &unloaded,
            submit_budget,
            completion_budget,
            camera_region,
            completion_time,
            |id| terrain.region(id),
        );
        self.partition_snapshot = Some(current);
        stats
    }

    /// Apply a time budget to completion processing for partition terrain.
    /// A single body installation may exceed the budget.
    #[allow(clippy::too_many_arguments)]
    pub fn update_partition_with_time_budget(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        changes: &TerrainChanges,
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
        completion_time: Duration,
    ) -> AsyncPhysicsUpdates {
        self.update_source(
            physics,
            &changes.activated,
            &changes.released,
            submit_budget,
            completion_budget,
            camera_region,
            Some(completion_time),
            |id| terrain.region(id),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_source<'a>(
        &mut self,
        physics: &mut Physics,
        loaded: &[RegionId],
        unloaded: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
        completion_time: Option<Duration>,
        region_at: impl Fn(RegionId) -> Option<&'a TerrainRegion>,
    ) -> AsyncPhysicsUpdates {
        self.update_source_with_edits(
            physics,
            loaded,
            &[],
            unloaded,
            submit_budget,
            completion_budget,
            camera_region,
            completion_time,
            region_at,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_source_with_edits<'a>(
        &mut self,
        physics: &mut Physics,
        loaded: &[RegionId],
        edited: &[RegionId],
        unloaded: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera_region: Option<RegionId>,
        completion_time: Option<Duration>,
        region_at: impl Fn(RegionId) -> Option<&'a TerrainRegion>,
    ) -> AsyncPhysicsUpdates {
        let Some(input_count) = loaded.len().checked_add(edited.len()) else {
            return AsyncPhysicsUpdates::default();
        };
        let mut changed = Vec::new();
        if changed.try_reserve_exact(input_count).is_err() {
            return AsyncPhysicsUpdates::default();
        }
        let mut seen = HashSet::new();
        if seen.try_reserve(input_count).is_err() {
            return AsyncPhysicsUpdates::default();
        }
        for id in loaded.iter().chain(edited) {
            let key = (id.0.x, id.0.y);
            if seen.insert(key) {
                changed.push(key);
            }
        }
        if self.known_regions.try_reserve(changed.len()).is_err() || self.latest.try_reserve(changed.len()).is_err() {
            return AsyncPhysicsUpdates::default();
        }
        self.partition_snapshot = None;
        for &id in unloaded {
            let key = (id.0.x, id.0.y);
            self.known_regions.remove(&key);
            self.installed_current.remove(&key);
            self.failed.remove(&key);
            self.queued.remove(&key);
            if let Some(old) = self.latest.remove(&key) {
                old.cancelled.store(true, Ordering::Release);
            }
            self.colliders.unload(physics, id);
        }
        for key in changed {
            self.known_regions.insert(key);
            self.queue_revision(key);
        }
        let mut stats = AsyncPhysicsUpdates::default();
        for _ in 0..completion_budget.min(self.capacity - self.ready.len()) {
            let Ok(done) = self.completions.try_recv() else { break };
            self.ready.push_back(done);
        }
        let completion_start = Instant::now();
        self.deferred.clear();
        for _ in 0..completion_budget.min(self.ready.len()) {
            if completion_time.is_some_and(|limit| completion_start.elapsed() >= limit) {
                break;
            }
            let Some(done) = self.pop_ready(camera_region) else { break };
            if self.latest.get(&done.key).map(|r| r.number) != Some(done.revision) {
                self.outstanding -= 1;
                stats.stale += 1;
                continue;
            }
            let (count, capacity) = physics.body_usage();
            if done.collider.as_ref().is_some_and(PreparedCollider::needs_body) && count >= capacity {
                // Keep it out of this pass so nearby blocked work cannot starve
                // other completions that need no body slot.
                self.deferred.push_back(done);
                stats.deferred += 1;
                continue;
            }
            self.outstanding -= 1;
            self.latest.remove(&done.key);
            let id = region_id(done.key);
            if region_at(id).is_none() {
                stats.stale += 1;
            } else if done.collider.as_ref().is_some_and(|c| self.colliders.install_prepared(physics, c)) {
                self.installed_current.insert(done.key);
                stats.installed += 1;
            } else {
                self.failed.insert(done.key);
                stats.failed += 1;
            }
        }
        self.ready.append(&mut self.deferred);
        for _ in 0..submit_budget.min(self.capacity - self.outstanding) {
            let Some((key, revision)) = self.next_queued(camera_region) else { break };
            let Some(region) = region_at(region_id(key)) else {
                self.queued.remove(&key);
                self.latest.remove(&key);
                continue;
            };
            let Some(current) = self.latest.get(&key) else {
                self.queued.remove(&key);
                continue;
            };
            let region = region.clone();
            let cancelled = Arc::clone(&current.cancelled);
            let done = self.done.clone();
            if self
                .jobs
                .try_submit(move || {
                    let collider = if cancelled.load(Ordering::Acquire) {
                        None
                    } else {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| PreparedCollider::prepare(&region)))
                            .ok()
                            .flatten()
                    };
                    let _ = done.send(Completion { key, revision, collider });
                })
                .is_err()
            {
                break;
            }
            self.queued.remove(&key);
            self.outstanding += 1;
            stats.submitted += 1;
        }
        stats.queued = self.queued.len();
        stats.outstanding = self.outstanding;
        stats
    }

    fn next_queued(&self, camera: Option<RegionId>) -> Option<(Key, u64)> {
        if let Some(center) = camera {
            self.queued
                .iter()
                .min_by_key(|(key, revision)| {
                    let dx = (i64::from(key.0) - i64::from(center.0.x)).abs();
                    let dy = (i64::from(key.1) - i64::from(center.0.y)).abs();
                    (dx.max(dy), **revision, **key)
                })
                .map(|(&key, &revision)| (key, revision))
        } else {
            self.queued.first_key_value().map(|(&key, &revision)| (key, revision))
        }
    }

    fn pop_ready(&mut self, camera: Option<RegionId>) -> Option<Completion> {
        let Some(center) = camera else { return self.ready.pop_front() };
        let index = self
            .ready
            .iter()
            .enumerate()
            .min_by_key(|(_, done)| {
                let stale = self.latest.get(&done.key).map(|r| r.number) != Some(done.revision);
                let dx = (i64::from(done.key.0) - i64::from(center.0.x)).abs();
                let dy = (i64::from(done.key.1) - i64::from(center.0.y)).abs();
                (!stale, dx.max(dy), done.revision)
            })?
            .0;
        self.ready.remove(index)
    }

    /// Stop workers before releasing all installed bodies from the owning world.
    pub fn clear(mut self, physics: &mut Physics) {
        self.stop();
        self.colliders.clear(physics);
    }

    fn stop(&mut self) {
        for revision in self.latest.values() {
            revision.cancelled.store(true, Ordering::Release);
        }
        self.jobs.wait();
    }
}

impl Drop for AsyncWorldPhysics {
    fn drop(&mut self) {
        self.stop();
    }
}

fn region_id((x, y): Key) -> RegionId {
    RegionId(gv_terrain::IVec2Compat { x, y })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{UVec2, Vec3};
    use gv_assets::stream_pack;
    use gv_terrain::region_codec;
    use std::thread;
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn snapshot_diff_tracks_edits_removals_and_source_switches() {
        let previous = HashMap::from([((0, 0), 10), ((1, 0), 20)]);
        let current = HashMap::from([((0, 0), 11), ((2, 0), 30)]);
        let known = HashSet::from([(0, 0), (1, 0)]);
        let (loaded, unloaded) = crate::partition_terrain::snapshot_changes(&current, Some(&previous), &known).unwrap();
        assert_eq!(loaded, vec![region_id((0, 0)), region_id((2, 0))]);
        assert_eq!(unloaded, vec![region_id((1, 0))]);
        let (loaded, unloaded) = crate::partition_terrain::snapshot_changes(&current, None, &known).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(unloaded, vec![region_id((0, 0)), region_id((1, 0))]);
        assert!(crate::partition_terrain::snapshot_changes(&current, Some(&current), &known).unwrap().0.is_empty());
    }

    #[test]
    fn physics_shutdown_keeps_shared_pool_available() {
        let pool = Arc::new(gv_jobs::JobPool::new(1));
        let physics = AsyncWorldPhysics::with_pool(DVec3::ZERO, Arc::clone(&pool), 4).unwrap();
        drop(physics);
        let (tx, rx) = mpsc::channel();
        pool.submit(move || tx.send(42).unwrap()).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 42);
    }

    #[test]
    fn failed_collider_can_be_retried_or_cancelled() {
        let region = TerrainRegion::new(region_id((0, 0)), UVec2::splat(3));
        let mut physics = Physics::new().unwrap();
        let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 2).unwrap();
        bridge.latest.insert((0, 0), Revision { number: 1, cancelled: Arc::new(AtomicBool::new(false)) });
        bridge.revision = 1;
        bridge.ready.push_back(Completion { key: (0, 0), revision: 1, collider: None });
        bridge.outstanding = 1;
        let stats = bridge.update_source(&mut physics, &[], &[], 0, 1, None, None, |_| Some(&region));
        assert_eq!(stats.failed, 1);
        assert_eq!(bridge.failed_regions().collect::<Vec<_>>(), vec![region.id]);
        assert_eq!(bridge.retry_failed(), 1);
        assert!(!bridge.region_ready(region.id));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !bridge.region_ready(region.id) {
            assert!(Instant::now() < deadline);
            let stats = bridge.update_source(&mut physics, &[], &[], 1, 2, None, None, |_| Some(&region));
            assert_eq!(stats.failed, 0);
            thread::sleep(Duration::from_millis(1));
        }
        bridge.failed.insert((0, 0));
        bridge.update_source(&mut physics, &[], &[region.id], 0, 0, None, None, |_| None);
        assert_eq!(bridge.retry_failed(), 0);
        bridge.clear(&mut physics);
    }

    #[test]
    fn camera_priority_selects_nearest_then_oldest() {
        let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 2).unwrap();
        bridge.queued.extend([((i32::MIN, i32::MAX), 1), ((4, 5), 3), ((6, 5), 2), ((5, 5), 4)]);
        assert_eq!(bridge.next_queued(Some(region_id((5, 5)))), Some(((5, 5), 4)));
        bridge.queued.remove(&(5, 5));
        assert_eq!(bridge.next_queued(Some(region_id((5, 5)))), Some(((6, 5), 2)));
        assert_eq!(bridge.next_queued(None), Some(((i32::MIN, i32::MAX), 1)));
        let mut physics = Physics::new().unwrap();
        bridge.clear(&mut physics);
    }

    #[test]
    fn ready_completions_prioritize_stale_cleanup_then_camera_distance() {
        let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 4).unwrap();
        for (key, revision) in [((8, 0), 1), ((0, 0), 2), ((3, 0), 3)] {
            bridge.latest.insert(key, Revision { number: revision, cancelled: Arc::new(AtomicBool::new(false)) });
            bridge.ready.push_back(Completion { key, revision, collider: None });
        }
        bridge.ready.push_back(Completion { key: (9, 0), revision: 4, collider: None });
        assert_eq!(bridge.pop_ready(Some(region_id((0, 0)))).unwrap().key, (9, 0));
        assert_eq!(bridge.pop_ready(Some(region_id((0, 0)))).unwrap().key, (0, 0));
        assert_eq!(bridge.pop_ready(None).unwrap().key, (8, 0));
        let mut physics = Physics::new().unwrap();
        bridge.clear(&mut physics);
    }

    #[test]
    fn blocked_nearby_collider_does_not_starve_empty_regions() {
        let near = TerrainRegion::new(region_id((0, 0)), UVec2::splat(3));
        let mut far = TerrainRegion::new(region_id((1, 0)), UVec2::splat(3));
        far.holes.fill(true);
        let mut physics = Physics::with_capacity(16).unwrap();
        for i in 0..16 {
            physics.add_box(Vec3::new(10. + i as f32 * 3., 0., 0.), Vec3::splat(0.5), false).unwrap();
        }
        let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 2).unwrap();
        for (key, revision, region) in [((0, 0), 1, &near), ((1, 0), 2, &far)] {
            bridge.latest.insert(key, Revision { number: revision, cancelled: Arc::new(AtomicBool::new(false)) });
            bridge.ready.push_back(Completion { key, revision, collider: PreparedCollider::prepare(region) });
        }
        bridge.outstanding = 2;
        let stats = bridge.update_source(&mut physics, &[], &[], 0, 2, Some(near.id), None, |id| {
            if id == near.id {
                Some(&near)
            } else if id == far.id {
                Some(&far)
            } else {
                None
            }
        });
        assert_eq!((stats.deferred, stats.installed, stats.outstanding), (1, 1, 1));
        assert!(bridge.region_ready(far.id));
        bridge.clear(&mut physics);
    }

    #[test]
    fn full_world_defers_cooked_shape_until_a_slot_is_free() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-collision-capacity-{stamp}.gvs"));
        let id = region_id((0, 0));
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let empty_id = region_id((1, 0));
        let mut empty = TerrainRegion::new(empty_id, UVec2::splat(3));
        empty.holes.fill(true);
        let pack = BTreeMap::from([
            (crate::region_entry(id), region_codec::encode(&region).unwrap()),
            (crate::region_entry(empty_id), region_codec::encode(&empty).unwrap()),
        ]);
        std::fs::write(&path, stream_pack::encode(&pack).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 1, 1, 1, 9).unwrap();
        let mut physics = Physics::with_capacity(16).unwrap();
        let bodies: Vec<_> = (0..16)
            .map(|i| physics.add_box(Vec3::new(10. + i as f32 * 3., 0., 0.), Vec3::ONE * 0.5, false).unwrap())
            .collect();
        let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 2).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut loaded = WorldChanges::default();
        while loaded.loaded.len() < 2 {
            assert!(Instant::now() < deadline);
            loaded.loaded.extend(world.update(DVec3::ZERO, 9, 9).unwrap().loaded);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(bridge.update(&world, &mut physics, &loaded, &[], 2, 0).submitted, 2);
        let paused = bridge.update_near_with_time_budget(
            &world,
            &mut physics,
            &WorldChanges::default(),
            &[],
            0,
            2,
            id,
            Duration::ZERO,
        );
        assert_eq!(paused.installed, 0);
        assert_eq!(paused.outstanding, 2);
        let mut installed = 0;
        let mut deferred = 0;
        while installed == 0 || deferred == 0 {
            assert!(Instant::now() < deadline);
            let stats = bridge.update(&world, &mut physics, &WorldChanges::default(), &[], 0, 2);
            assert_eq!(stats.failed, 0);
            installed += stats.installed;
            deferred += stats.deferred;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(installed, 1);
        assert!(physics.remove(bodies[0]));
        let stats = bridge.update(&world, &mut physics, &WorldChanges::default(), &[], 0, 1);
        assert_eq!(stats.installed, 1);
        assert_eq!(stats.outstanding, 0);
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_some());
        bridge.clear(&mut physics);
        drop(world);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn edited_and_unloaded_jobs_cannot_install_stale_shapes() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-async-collision-{stamp}.gvs"));
        let id = region_id((0, 0));
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let pack = BTreeMap::from([(crate::region_entry(id), region_codec::encode(&region).unwrap())]);
        std::fs::write(&path, stream_pack::encode(&pack).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 0, 0, 1, 1).unwrap();
        let mut physics = Physics::new().unwrap();
        let mut bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 2).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let loaded = loop {
            assert!(Instant::now() < deadline);
            let changes = world.update(DVec3::ZERO, 1, 1).unwrap();
            if !changes.loaded.is_empty() {
                break changes;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(bridge.update(&world, &mut physics, &loaded, &[], 1, 0).submitted, 1);
        assert!(!bridge.region_ready(id));
        let original = Arc::clone(&bridge.latest[&(0, 0)].cancelled);
        let (_, edited) = world.brush((1, 1), 0, 1.).unwrap();
        bridge.update(&world, &mut physics, &WorldChanges::default(), &edited, 1, 0);
        assert!(original.load(Ordering::Acquire));
        let mut stale = 0;
        let mut installed = 0;
        while installed == 0 {
            assert!(Instant::now() < deadline);
            let stats = bridge.update(&world, &mut physics, &WorldChanges::default(), &[], 1, 2);
            stale += stats.stale;
            installed += stats.installed;
            assert_eq!(stats.failed, 0);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        assert!(bridge.region_ready(id));
        let hit = physics.ray(Vec3::new(0.75, 2., 0.75), -Vec3::Y * 4.).unwrap().1;
        assert!((hit - 0.3125).abs() < 1e-4);
        let (_, edited) = world.brush((1, 1), 0, 1.).unwrap();
        assert_eq!(bridge.update(&world, &mut physics, &WorldChanges::default(), &edited, 1, 0).submitted, 1);
        assert!(!bridge.region_ready(id));
        let unloading = Arc::clone(&bridge.latest[&(0, 0)].cancelled);
        let unloaded = world.update(DVec3::new(10., 0., 10.), 0, 0).unwrap();
        bridge.update(&world, &mut physics, &unloaded, &[], 0, 0);
        assert!(!bridge.region_ready(id));
        assert!(unloading.load(Ordering::Acquire));
        assert!(physics.ray(Vec3::new(0.75, 2., 0.75), -Vec3::Y * 4.).is_none());
        loop {
            assert!(Instant::now() < deadline);
            let stats = bridge.update(&world, &mut physics, &WorldChanges::default(), &[], 0, 2);
            assert_eq!(stats.installed, 0);
            if stats.outstanding == 0 {
                assert_eq!(stats.stale, 1);
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        bridge.clear(&mut physics);
        drop(world);
        std::fs::remove_file(path).unwrap();
    }
}
