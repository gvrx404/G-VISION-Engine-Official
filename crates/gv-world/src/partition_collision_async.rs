//! Background cooking for engine-owned partition collision.
use super::{cook, key, mesh_id, PartitionCollision};
use crate::partition_terrain::{PartitionTerrain, TerrainChanges};
use glam::DVec3;
use gv_physics::triangle_mesh::TriangleMesh;
use gv_terrain::{IVec2Compat, RegionId};
use std::{
    collections::{BTreeMap, BTreeSet},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        mpsc::{self, Receiver, Sender},
        Arc,
    },
};

type Key = (i32, i32);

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
    running: BTreeSet<(Key, u64)>,
    submit_order: Vec<Key>,
    revision: u64,
    cursor: Option<Key>,
    capacity: usize,
}

impl AsyncPartitionCollision {
    pub fn new(origin: DVec3, pool: Arc<gv_jobs::JobPool>, capacity: usize) -> Option<Self> {
        if !(1..=1024).contains(&capacity) {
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
            running: BTreeSet::new(),
            submit_order: Vec::new(),
            revision: 0,
            cursor: None,
            capacity,
        })
    }

    pub fn collision(&self) -> &PartitionCollision {
        &self.collision
    }

    /// Tracked collision payloads and async key/scratch storage. BTree node
    /// overhead, channel internals and completed worker messages are excluded.
    pub fn memory_bytes(&self) -> usize {
        let key_bytes = std::mem::size_of::<Key>();
        self.collision
            .memory_bytes()
            .saturating_add(self.revisions.len().saturating_mul(std::mem::size_of::<(Key, u64)>()))
            .saturating_add(self.queued.len().saturating_mul(key_bytes))
            .saturating_add(self.running.len().saturating_mul(std::mem::size_of::<(Key, u64)>()))
            .saturating_add(self.submit_order.capacity().saturating_mul(key_bytes))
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
        let keys: Vec<_> = self.revisions.keys().copied().collect();
        let final_revision = self.revision.checked_add(keys.len() as u64).ok_or("collision revision exhausted")?;
        self.collision = replacement;
        for id in keys {
            self.revision += 1;
            self.revisions.insert(id, self.revision);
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
        let released: Vec<_> = changes.released.iter().copied().map(key).collect();
        let mut removals = Vec::new();
        for id in released {
            self.revisions.remove(&id);
            self.queued.remove(&id);
            self.collision.pending.remove(&id);
            self.collision.installed.remove(&id);
            if self.collision.meshes.remove(&id) {
                removals.push(mesh_id(id));
            }
        }
        self.collision.scene.update(Vec::new(), &removals).expect("tracked collision meshes");
        for id in changes.activated.iter().chain(edited).copied().map(key) {
            self.revision = self.revision.checked_add(1).expect("collision revision exhausted");
            self.revisions.insert(id, self.revision);
            self.queued.insert(id);
            self.collision.pending.insert(id);
        }
        let mut upserts = Vec::new();
        let mut empty = Vec::new();
        for _ in 0..completion_budget {
            let Ok(done) = self.receiver.try_recv() else { break };
            self.running.remove(&(done.key, done.revision));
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
                        empty.push(mesh_id(done.key));
                    }
                }
                Err(_) => {
                    report.failed += 1;
                    self.queued.insert(done.key);
                    continue;
                }
            }
            self.collision.pending.remove(&done.key);
            self.collision.installed.insert(done.key);
            report.installed += 1;
        }
        self.collision.scene.update(upserts, &empty).expect("unique collision completions");
        let limit = submit_budget.min(self.capacity.saturating_sub(self.running.len()));
        self.submit_order.clear();
        if limit > 0 {
            if let Some(camera) = camera {
                let (cx, cz) = key(camera);
                self.submit_order.extend(self.queued.iter().copied());
                let rank = |&(x, z): &Key| {
                    let dx = i128::from(x) - i128::from(cx);
                    let dz = i128::from(z) - i128::from(cz);
                    (dx * dx + dz * dz, self.revisions.get(&(x, z)).copied().unwrap_or(0))
                };
                if self.submit_order.len() > limit {
                    self.submit_order.select_nth_unstable_by_key(limit, rank);
                    self.submit_order.truncate(limit);
                }
                self.submit_order.sort_unstable_by_key(rank);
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
            if self.running.contains(&(id, revision)) {
                self.queued.remove(&id);
                continue;
            }
            let Some(region) = terrain.region(RegionId(IVec2Compat { x, y: z })).cloned() else {
                self.queued.remove(&id);
                self.revisions.remove(&id);
                self.collision.pending.remove(&id);
                self.collision.installed.remove(&id);
                if self.collision.meshes.remove(&id) {
                    self.collision.scene.update(Vec::new(), &[mesh_id(id)]).expect("tracked collision mesh");
                }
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
            self.running.insert((id, revision));
            self.queued.remove(&id);
            report.submitted += 1;
        }
        self.submit_order.clear();
        report.queued = self.queued.len();
        report.outstanding = self.running.len();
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
        assert!(collision.running.iter().any(|(key, _)| *key == super::key(id)));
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
