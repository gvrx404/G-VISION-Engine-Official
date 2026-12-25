//! Synchronize streamed world regions with native collision bodies.
use crate::{
    partition_terrain::{PartitionTerrain, TerrainChanges},
    WorldChanges, WorldStream,
};
use glam::DVec3;
use gv_jolt::terrain::TerrainColliders;
pub use gv_jolt::Physics;
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Bound::{Excluded, Unbounded};
use std::time::{Duration, Instant};

pub struct WorldPhysics {
    colliders: TerrainColliders,
    pending: BTreeSet<(i32, i32)>,
    last_attempt: Option<(i32, i32)>,
    attempt_scratch: Vec<(i32, i32)>,
    known_regions: HashSet<(i32, i32)>,
    partition_snapshot: Option<HashMap<(i32, i32), u64>>,
}

#[derive(Debug, Default)]
pub struct PhysicsUpdates {
    pub installed: usize,
    pub failed: usize,
    pub pending: usize,
}

impl WorldPhysics {
    pub fn new(origin: DVec3) -> Option<Self> {
        Some(Self {
            colliders: TerrainColliders::new(origin)?,
            pending: BTreeSet::new(),
            last_attempt: None,
            attempt_scratch: Vec::new(),
            known_regions: HashSet::new(),
            partition_snapshot: None,
        })
    }

    /// Whether the latest notified terrain revision has collision installed.
    /// Empty terrain counts as ready. An older collider may remain active
    /// while a replacement is pending.
    pub fn region_ready(&self, id: RegionId) -> bool {
        self.colliders.contains(id) && !self.pending.contains(&(id.0.x, id.0.y))
    }

    /// Queue loaded or edited regions and release unloaded colliders immediately.
    /// Failed installs remain queued and preserve any previous collider.
    pub fn update(
        &mut self,
        world: &WorldStream,
        physics: &mut Physics,
        changes: &WorldChanges,
        edited: &[RegionId],
        budget: usize,
    ) -> PhysicsUpdates {
        self.queue_world(physics, changes, edited);
        self.process(physics, budget, None, |id| world.region(id))
    }

    /// Bound synchronous collision work by count and elapsed time. A single
    /// installation can exceed the time limit and unfinished work stays queued.
    pub fn update_with_time_budget(
        &mut self,
        world: &WorldStream,
        physics: &mut Physics,
        changes: &WorldChanges,
        edited: &[RegionId],
        budget: usize,
        time_budget: Duration,
    ) -> PhysicsUpdates {
        self.queue_world(physics, changes, edited);
        self.process(physics, budget, Some(time_budget), |id| world.region(id))
    }

    fn queue_world(&mut self, physics: &mut Physics, changes: &WorldChanges, edited: &[RegionId]) {
        self.partition_snapshot = None;
        for &id in &changes.unloaded {
            self.known_regions.remove(&(id.0.x, id.0.y));
            self.pending.remove(&(id.0.x, id.0.y));
            self.colliders.unload(physics, id);
        }
        self.pending.extend(changes.loaded.iter().chain(edited).map(|id| (id.0.x, id.0.y)));
        self.known_regions.extend(changes.loaded.iter().chain(edited).map(|id| (id.0.x, id.0.y)));
    }

    /// Synchronize terrain activated through a partition stream.
    pub fn update_partition(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        changes: &TerrainChanges,
        budget: usize,
    ) -> PhysicsUpdates {
        self.queue_partition(physics, changes);
        self.process(physics, budget, None, |id| terrain.region(id))
    }

    /// Reconcile resident partition fingerprints, including edits, each frame.
    /// The first snapshot replaces regions previously supplied through events.
    pub fn update_partition_snapshot(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        budget: usize,
    ) -> PhysicsUpdates {
        let mut current = HashMap::new();
        if current.try_reserve(terrain.regions_with_fingerprints().count()).is_err() {
            return PhysicsUpdates::default();
        }
        current
            .extend(terrain.regions_with_fingerprints().map(|(region, hash)| ((region.id.0.x, region.id.0.y), hash)));
        let Some((activated, released)) =
            crate::partition_terrain::snapshot_changes(&current, self.partition_snapshot.as_ref(), &self.known_regions)
        else {
            return PhysicsUpdates::default();
        };
        self.queue_partition(physics, &TerrainChanges { activated, released, ..Default::default() });
        self.partition_snapshot = Some(current);
        self.process(physics, budget, None, |id| terrain.region(id))
    }

    /// Apply a count and time budget to synchronous partition collision updates.
    pub fn update_partition_with_time_budget(
        &mut self,
        terrain: &PartitionTerrain,
        physics: &mut Physics,
        changes: &TerrainChanges,
        budget: usize,
        time_budget: Duration,
    ) -> PhysicsUpdates {
        self.queue_partition(physics, changes);
        self.process(physics, budget, Some(time_budget), |id| terrain.region(id))
    }

    fn queue_partition(&mut self, physics: &mut Physics, changes: &TerrainChanges) {
        self.partition_snapshot = None;
        for &id in &changes.released {
            self.known_regions.remove(&(id.0.x, id.0.y));
            self.pending.remove(&(id.0.x, id.0.y));
            self.colliders.unload(physics, id);
        }
        self.pending.extend(changes.activated.iter().map(|id| (id.0.x, id.0.y)));
        self.known_regions.extend(changes.activated.iter().map(|id| (id.0.x, id.0.y)));
    }

    fn collect_attempts(&self, queue: &mut Vec<(i32, i32)>, budget: usize) -> bool {
        queue.clear();
        if queue.try_reserve_exact(budget.min(self.pending.len())).is_err() {
            return false;
        }
        if let Some(last) = self.last_attempt {
            queue.extend(
                self.pending
                    .range((Excluded(last), Unbounded))
                    .chain(self.pending.range(..=last))
                    .take(budget)
                    .copied(),
            );
        } else {
            queue.extend(self.pending.iter().take(budget).copied());
        }
        true
    }

    fn process<'a>(
        &mut self,
        physics: &mut Physics,
        budget: usize,
        time_budget: Option<Duration>,
        region_at: impl Fn(RegionId) -> Option<&'a TerrainRegion>,
    ) -> PhysicsUpdates {
        let mut queue = std::mem::take(&mut self.attempt_scratch);
        if !self.collect_attempts(&mut queue, budget) {
            self.attempt_scratch = queue;
            return PhysicsUpdates { pending: self.pending.len(), ..Default::default() };
        }
        let mut stats = PhysicsUpdates::default();
        let start = Instant::now();
        for key @ (x, y) in queue.drain(..) {
            if time_budget.is_some_and(|limit| start.elapsed() >= limit) {
                break;
            }
            self.last_attempt = Some(key);
            let id = RegionId(IVec2Compat { x, y });
            let Some(region) = region_at(id) else {
                self.pending.remove(&key);
                continue;
            };
            if self.colliders.install(physics, region) {
                self.pending.remove(&key);
                stats.installed += 1;
            } else {
                stats.failed += 1;
            }
        }
        stats.pending = self.pending.len();
        self.attempt_scratch = queue;
        stats
    }

    pub fn clear(mut self, physics: &mut Physics) {
        self.colliders.clear(physics);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{UVec2, Vec3};
    use gv_assets::stream_pack;
    use gv_terrain::{region_codec, IVec2Compat, TerrainRegion};
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn collision_queue_rotates_with_bounded_work() {
        let mut bridge = WorldPhysics::new(DVec3::ZERO).unwrap();
        bridge.pending.extend([(0, 0), (1, 0), (2, 0), (3, 0)]);
        let mut attempts = Vec::new();
        assert!(bridge.collect_attempts(&mut attempts, 0));
        assert!(attempts.is_empty());
        assert!(bridge.collect_attempts(&mut attempts, 2));
        assert_eq!(attempts, [(0, 0), (1, 0)]);
        bridge.last_attempt = Some((2, 0));
        assert!(bridge.collect_attempts(&mut attempts, 3));
        assert_eq!(attempts, [(3, 0), (0, 0), (1, 0)]);
        assert!(bridge.collect_attempts(&mut attempts, 20));
        assert_eq!(attempts.len(), 4);
        let mut physics = Physics::new().unwrap();
        bridge.clear(&mut physics);
    }

    #[test]
    fn streamed_edits_refresh_native_collision() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-world-physics-{stamp}.gvs"));
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let pack = BTreeMap::from([(crate::region_entry(id), region_codec::encode(&region).unwrap())]);
        std::fs::write(&path, stream_pack::encode(&pack).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 0, 0, 1, 1).unwrap();
        let mut physics = Physics::new().unwrap();
        let mut bridge = WorldPhysics::new(DVec3::ZERO).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while world.resident_count() == 0 && Instant::now() < deadline {
            let changes = world.update(DVec3::ZERO, 1, 1).unwrap();
            bridge.update(&world, &mut physics, &changes, &[], 1);
            std::thread::sleep(Duration::from_millis(1));
        }
        let ray = |p: &Physics| p.ray(Vec3::new(0.75, 2., 0.75), -Vec3::Y * 4.).unwrap().1;
        assert!((ray(&physics) - 0.5).abs() < 1e-4);
        assert!(bridge.region_ready(id));
        let (_, edited) = world.brush((1, 1), 0, 1.).unwrap();
        let paused =
            bridge.update_with_time_budget(&world, &mut physics, &WorldChanges::default(), &edited, 1, Duration::ZERO);
        assert_eq!((paused.installed, paused.pending), (0, 1));
        assert!(!bridge.region_ready(id));
        assert!((ray(&physics) - 0.5).abs() < 1e-4);
        assert_eq!(bridge.update(&world, &mut physics, &WorldChanges::default(), &[], 1).installed, 1);
        assert!(bridge.region_ready(id));
        assert!((ray(&physics) - 0.3125).abs() < 1e-4);
        let changes = world.update(DVec3::new(10., 0., 10.), 0, 0).unwrap();
        bridge.update(&world, &mut physics, &changes, &[], 1);
        assert!(!bridge.region_ready(id));
        assert!(physics.ray(Vec3::new(0.75, 2., 0.75), -Vec3::Y * 4.).is_none());
        bridge.clear(&mut physics);
        drop(world);
        std::fs::remove_file(path).unwrap();
    }
}
