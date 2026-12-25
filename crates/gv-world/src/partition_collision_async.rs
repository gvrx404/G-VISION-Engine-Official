//! Background cooking for engine-owned partition collision.
use super::{cook, key, mesh_id, PartitionCollision};
use crate::partition_terrain::{PartitionTerrain, TerrainChanges};
use glam::DVec3;
use gv_physics::triangle_mesh::TriangleMesh;
use gv_terrain::{IVec2Compat, RegionId};
use std::{
    collections::{BTreeMap, BTreeSet, BinaryHeap},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        mpsc::{self, Receiver, Sender},
        Arc,
    },
};

type Key = (i32, i32);
/// Default estimated resident-plus-cook payload budget for async collision jobs.
pub const DEFAULT_ASYNC_COLLISION_MEMORY_BUDGET_BYTES: usize = 256 * 1024 * 1024;

fn collision_snapshot(region: &gv_terrain::TerrainRegion) -> Result<gv_terrain::TerrainRegion, &'static str> {
    let mut heights = Vec::new();
    heights.try_reserve_exact(region.heights.len()).map_err(|_| "collision snapshot allocation failed")?;
    heights.extend_from_slice(&region.heights);
    let mut holes = Vec::new();
    holes.try_reserve_exact(region.holes.len()).map_err(|_| "collision snapshot allocation failed")?;
    holes.extend_from_slice(&region.holes);
    Ok(gv_terrain::TerrainRegion { id: region.id, resolution: region.resolution, heights, control: Vec::new(), holes })
}

struct Completion {
    key: Key,
    revision: u64,
    result: Result<Option<TriangleMesh>, &'static str>,
}

#[derive(Debug, Default)]
pub struct AsyncCollisionUpdates {
    pub submitted: usize,
    pub installed: usize,
    pub failed: usize,
    pub stale: usize,
    pub queued: usize,
    pub outstanding: usize,
    pub budget_blocked: usize,
    /// Estimated region-copy and cooked-mesh bytes reserved by workers.
    pub in_flight_bytes: usize,
}

/// Mesh construction runs on a bounded shared worker pool. Scene updates
/// remain on the calling thread. Readiness is invalidated on every edit.
pub struct AsyncPartitionCollision {
    collision: PartitionCollision,
    pool: Arc<gv_jobs::JobPool>,
    sender: Sender<Completion>,
    receiver: Receiver<Completion>,
    revisions: BTreeMap<Key, u64>,
    queued: BTreeSet<Key>,
    running: BTreeMap<(Key, u64), usize>,
    running_reserved_bytes: usize,
    submit_order: Vec<Key>,
    submit_heap: BinaryHeap<(i128, u64, Key)>,
    revision: u64,
    cursor: Option<Key>,
    capacity: usize,
    memory_budget_bytes: usize,
}

impl AsyncPartitionCollision {
    pub fn new(origin: DVec3, pool: Arc<gv_jobs::JobPool>, capacity: usize) -> Option<Self> {
        Self::new_with_memory_budget(origin, pool, capacity, DEFAULT_ASYNC_COLLISION_MEMORY_BUDGET_BYTES)
    }

    /// Create collision workers with explicit job and estimated payload budgets.
    pub fn new_with_memory_budget(
        origin: DVec3,
        pool: Arc<gv_jobs::JobPool>,
        capacity: usize,
        memory_budget_bytes: usize,
    ) -> Option<Self> {
        if !(1..=1024).contains(&capacity) || memory_budget_bytes == 0 {
            return None;
        }
        let (sender, receiver) = mpsc::channel();
        Some(Self {
            collision: PartitionCollision::new(origin)?,
            pool,
            sender,
            receiver,
            revisions: BTreeMap::new(),
            queued: BTreeSet::new(),
            running: BTreeMap::new(),
            running_reserved_bytes: 0,
            submit_order: Vec::new(),
            submit_heap: BinaryHeap::new(),
            revision: 0,
            cursor: None,
            capacity,
            memory_budget_bytes,
        })
    }

    pub fn collision(&self) -> &PartitionCollision {
        &self.collision
    }

    /// Configured upper bound for estimated worker input and mesh payloads.
    pub fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    /// Tracked collision payloads, estimated worker reservations and async
    /// scratch. BTree node overhead and channel internals are excluded.
    pub fn memory_bytes(&self) -> usize {
        let key_bytes = std::mem::size_of::<Key>();
        self.collision
            .memory_bytes()
            .saturating_add(self.revisions.len().saturating_mul(std::mem::size_of::<(Key, u64)>()))
            .saturating_add(self.queued.len().saturating_mul(key_bytes))
            .saturating_add(self.running.len().saturating_mul(std::mem::size_of::<((Key, u64), usize)>()))
            .saturating_add(self.running_reserved_bytes)
            .saturating_add(self.submit_order.capacity().saturating_mul(key_bytes))
            .saturating_add(self.submit_heap.capacity().saturating_mul(std::mem::size_of::<(i128, u64, Key)>()))
    }

    /// Switch to a new local frame and queue resident regions for rebuilding.
    /// Queries remain unavailable until their new collision has been installed.
    /// In-flight results from the previous frame are discarded on completion.
    pub fn rebase(&mut self, origin: DVec3) -> Result<(), &'static str> {
        if !origin.is_finite() {
            return Err("invalid collision origin");
        }
        if origin == self.collision.origin {
            return Ok(());
        }
        let replacement = PartitionCollision::new(origin).ok_or("invalid collision origin")?;
        let revision_count = u64::try_from(self.revisions.len()).map_err(|_| "collision revision exhausted")?;
        let final_revision = self.revision.checked_add(revision_count).ok_or("collision revision exhausted")?;
        self.collision = replacement;
        for (&id, revision) in &mut self.revisions {
            self.revision += 1;
            *revision = self.revision;
            self.queued.insert(id);
            self.collision.pending.insert(id);
        }
        debug_assert_eq!(self.revision, final_revision);
        Ok(())
    }

    /// Notify changes before processing completions. Older results are ignored.
    /// Submission never waits for space in the worker queue.
    pub fn update(
        &mut self,
        terrain: &PartitionTerrain,
        changes: &TerrainChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
    ) -> AsyncCollisionUpdates {
        self.update_prioritized(terrain, changes, edited, submit_budget, completion_budget, None)
    }

    /// Prefer regions closest to the camera in region coordinates. Continuous
    /// nearby edits can delay distant regions. Already submitted jobs are not preempted.
    pub fn update_near(
        &mut self,
        terrain: &PartitionTerrain,
        changes: &TerrainChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera: RegionId,
    ) -> AsyncCollisionUpdates {
        self.update_prioritized(terrain, changes, edited, submit_budget, completion_budget, Some(camera))
    }

    fn update_prioritized(
        &mut self,
        terrain: &PartitionTerrain,
        changes: &TerrainChanges,
        edited: &[RegionId],
        submit_budget: usize,
        completion_budget: usize,
        camera: Option<RegionId>,
    ) -> AsyncCollisionUpdates {
        let mut report = AsyncCollisionUpdates::default();
        let removals = &mut self.collision.removals;
        removals.clear();
        let mut readiness_changed = false;
        for id in changes.released.iter().copied().map(key) {
            self.revisions.remove(&id);
            self.queued.remove(&id);
            readiness_changed |= self.collision.pending.remove(&id);
            readiness_changed |= self.collision.installed.remove(&id);
            if self.collision.meshes.remove(&id) {
                removals.push(mesh_id(id));
            }
        }
        for id in changes.activated.iter().chain(edited).copied().map(key) {
            self.revision = self.revision.checked_add(1).expect("collision revision exhausted");
            self.revisions.insert(id, self.revision);
            self.queued.insert(id);
            readiness_changed |= self.collision.pending.insert(id);
        }
        let upserts = &mut self.collision.upserts;
        for _ in 0..completion_budget {
            let Ok(done) = self.receiver.try_recv() else { break };
            if let Some(reserved) = self.running.remove(&(done.key, done.revision)) {
                self.running_reserved_bytes = self.running_reserved_bytes.saturating_sub(reserved);
            }
            if self.revisions.get(&done.key) != Some(&done.revision) {
                report.stale += 1;
                continue;
            }
            match done.result {
                Ok(Some(mesh)) => {
                    upserts.push((mesh_id(done.key), mesh));
                    self.collision.meshes.insert(done.key);
                }
                Ok(None) => {
                    if self.collision.meshes.remove(&done.key) {
                        removals.push(mesh_id(done.key));
                    }
                }
                Err(_) => {
                    report.failed += 1;
                    self.queued.insert(done.key);
                    continue;
                }
            }
            readiness_changed |= self.collision.pending.remove(&done.key);
            readiness_changed |= self.collision.installed.insert(done.key);
            report.installed += 1;
        }
        let mut limit = submit_budget.min(self.capacity.saturating_sub(self.running.len()));
        self.submit_order.clear();
        self.submit_heap.clear();
        if self.submit_order.try_reserve(limit).is_err() || self.submit_heap.try_reserve(limit).is_err() {
            limit = 0;
        }
        if limit > 0 {
            if let Some(camera) = camera {
                let (cx, cz) = key(camera);
                let rank = |&(x, z): &Key| {
                    let dx = i128::from(x) - i128::from(cx);
                    let dz = i128::from(z) - i128::from(cz);
                    (dx * dx + dz * dz, self.revisions.get(&(x, z)).copied().unwrap_or(0))
                };
                for &id in &self.queued {
                    let (distance, revision) = rank(&id);
                    let candidate = (distance, revision, id);
                    if self.submit_heap.len() < limit {
                        self.submit_heap.push(candidate);
                    } else if self.submit_heap.peek().is_some_and(|worst| candidate < *worst) {
                        self.submit_heap.pop();
                        self.submit_heap.push(candidate);
                    }
                }
                self.submit_order.extend(self.submit_heap.iter().map(|candidate| candidate.2));
                self.submit_order.sort_unstable_by_key(|id| rank(id));
            } else if let Some(cursor) = self.cursor {
                use std::ops::Bound::{Excluded, Included, Unbounded};
                self.submit_order.extend(
                    self.queued
                        .range((Excluded(cursor), Unbounded))
                        .chain(self.queued.range((Unbounded, Included(cursor))))
                        .copied()
                        .take(limit),
                );
            } else {
                self.submit_order.extend(self.queued.iter().copied().take(limit));
            }
        }
        for id @ (x, z) in self.submit_order.iter().copied() {
            if self.running.len() >= self.capacity {
                break;
            }
            self.cursor = Some(id);
            let Some(&revision) = self.revisions.get(&id) else {
                self.queued.remove(&id);
                continue;
            };
            if self.running.contains_key(&(id, revision)) {
                self.queued.remove(&id);
                continue;
            }
            let Some(region) = terrain.region(RegionId(IVec2Compat { x, y: z })) else {
                self.queued.remove(&id);
                self.revisions.remove(&id);
                readiness_changed |= self.collision.pending.remove(&id);
                readiness_changed |= self.collision.installed.remove(&id);
                if self.collision.meshes.remove(&id) {
                    removals.push(mesh_id(id));
                }
                continue;
            };
            let region_bytes = region
                .heights
                .capacity()
                .saturating_mul(std::mem::size_of::<f32>())
                .saturating_add(region.holes.capacity().saturating_mul(std::mem::size_of::<bool>()));
            let Some(triangles) = gv_terrain::collision::maximum_triangle_count(region) else {
                report.failed += 1;
                continue;
            };
            let mesh_bytes = if triangles == 0 {
                0
            } else if let Some(bytes) = TriangleMesh::estimated_memory_bytes(region.heights.len(), triangles) {
                bytes
            } else {
                report.failed += 1;
                continue;
            };
            let Some(reserved) = region_bytes.checked_add(mesh_bytes) else {
                report.failed += 1;
                continue;
            };
            if reserved > self.memory_budget_bytes || self.running_reserved_bytes > self.memory_budget_bytes - reserved
            {
                report.budget_blocked += 1;
                break;
            }
            let Ok(region) = collision_snapshot(region) else {
                report.failed += 1;
                continue;
            };
            let sender = self.sender.clone();
            let origin = self.collision.origin;
            let job = move || {
                let result =
                    catch_unwind(AssertUnwindSafe(|| cook(&region, origin))).unwrap_or(Err("collision cook panicked"));
                let _ = sender.send(Completion { key: id, revision, result });
            };
            if self.pool.try_submit(job).is_err() {
                break;
            }
            self.running.insert((id, revision), reserved);
            self.running_reserved_bytes = self.running_reserved_bytes.saturating_add(reserved);
            self.queued.remove(&id);
            report.submitted += 1;
        }
        upserts.sort_unstable_by_key(|(id, _)| *id);
        removals.retain(|removed| upserts.binary_search_by_key(removed, |(id, _)| *id).is_err());
        self.collision.scene.update_drain(upserts, removals).expect("unique collision completions");
        if readiness_changed {
            self.collision.readiness_revision = self.collision.readiness_revision.wrapping_add(1);
        }
        self.submit_order.clear();
        self.submit_heap.clear();
        report.queued = self.queued.len();
        report.outstanding = self.running.len();
        report.in_flight_bytes = self.running_reserved_bytes;
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        partition::{Cell, CellManifest, WorldPartition},
        partition_stream::PartitionStream,
    };
    use glam::{DVec2, UVec2, Vec3};
    use gv_terrain::TerrainRegion;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    fn camera_priority_selection_keeps_scratch_bounded_by_submit_budget() {
        let pool = Arc::new(gv_jobs::JobPool::new(1));
        let mut collision = AsyncPartitionCollision::new(DVec3::ZERO, pool, 2).unwrap();
        for x in 0..4096 {
            collision.revision += 1;
            collision.revisions.insert((x, 0), collision.revision);
            collision.queued.insert((x, 0));
            collision.collision.pending.insert((x, 0));
        }

        let report = collision.update_near(
            &PartitionTerrain::new(3).unwrap(),
            &TerrainChanges::default(),
            &[],
            1,
            0,
            RegionId(IVec2Compat { x: 0, y: 0 }),
        );

        assert_eq!(report.queued, 4095);
        assert_eq!(report.submitted, 0);
        assert!(collision.submit_heap.capacity() < 64);
        assert!(collision.submit_order.capacity() < 64);
        assert!(collision.memory_bytes() >= collision.submit_heap.capacity() * std::mem::size_of::<(i128, u64, Key)>());
    }

    #[test]
    fn background_results_cannot_resurrect_released_regions() {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        region.heights.fill(3.);
        let path = std::env::temp_dir()
            .join(format!("gv-async-{}.pack", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([(
            "terrain".to_owned(),
            gv_terrain::region_codec::encode(&region).unwrap(),
        )]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["terrain".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 2048, 1024).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() == 0 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut terrain = PartitionTerrain::new(3).unwrap();
        let changes = terrain.sync(&stream, 1);
        assert_eq!(changes.activated, [id]);
        let pool = Arc::new(gv_jobs::JobPool::with_capacity(1, 4));
        assert!(AsyncPartitionCollision::new(DVec3::ZERO, Arc::clone(&pool), 0).is_none());
        let mut collision = AsyncPartitionCollision::new(DVec3::ZERO, pool, 2).unwrap();
        let distant = RegionId(IVec2Compat { x: -10, y: 0 });
        let prioritized = TerrainChanges { activated: vec![distant, id], ..Default::default() };
        assert_eq!(collision.update_near(&terrain, &prioritized, &[], 1, 0, id).submitted, 1);
        let submit_order_capacity = collision.submit_order.capacity();
        assert!(submit_order_capacity >= 2);
        assert!(collision.memory_bytes() >= collision.collision.memory_bytes());
        assert!(collision.running.keys().any(|(key, _)| *key == super::key(id)));
        assert!(!collision.collision().ready(id));
        let released = TerrainChanges { released: vec![id], ..Default::default() };
        collision.update(&terrain, &released, &[], 0, 0);
        assert_eq!(collision.submit_order.capacity(), submit_order_capacity);
        let mut stale = 0;
        while !collision.running.is_empty() && Instant::now() < deadline {
            stale += collision.update(&terrain, &TerrainChanges::default(), &[], 0, 1).stale;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        assert!(!collision.collision().ready(id));
        let activated = TerrainChanges { activated: vec![id], ..Default::default() };
        collision.update(&terrain, &activated, &[], 1, 0);
        while !collision.collision().ready(id) && Instant::now() < deadline {
            collision.update(&terrain, &TerrainChanges::default(), &[], 1, 1);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(collision.collision().ready(id));
        assert!(collision
            .collision()
            .scene()
            .sweep_sphere(Vec3::new(1., 4., 1.), Vec3::new(1., 0., 1.), 0.5, &mut Default::default())
            .is_some());
        let edited = collision.update(&terrain, &TerrainChanges::default(), &[id], 1, 0);
        assert_eq!(edited.submitted, 1);
        assert!(!collision.collision().ready(id));
        assert!(collision.rebase(DVec3::splat(f64::NAN)).is_err());
        assert_eq!(collision.collision().origin(), DVec3::ZERO);
        collision.rebase(DVec3::X * 10.).unwrap();
        assert_eq!(collision.submit_order.capacity(), submit_order_capacity);
        assert!(!collision.collision().ready(id));
        let mut stale_after_rebase = 0;
        while !collision.collision().ready(id) && Instant::now() < deadline {
            stale_after_rebase += collision.update(&terrain, &TerrainChanges::default(), &[], 1, 1).stale;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(collision.collision().ready(id));
        assert_eq!(stale_after_rebase, 1);
        assert!(collision
            .collision()
            .scene()
            .sweep_sphere(Vec3::new(-9., 4., 1.), Vec3::new(-9., 0., 1.), 0.5, &mut Default::default())
            .is_some());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
