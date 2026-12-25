//! Shared worker ownership for world collision and navigation cooking.
use crate::{
    async_physics::{AsyncPhysicsUpdates, AsyncWorldPhysics},
    partition_navigation::{AsyncNavigation, NavigationBakeUpdates, TerrainSourceStats},
    partition_stream::PartitionStream,
    partition_terrain::{PartitionTerrain, TerrainChanges},
    physics::Physics,
};
use glam::DVec3;
use gv_jobs::{JobPool, PoolStats};
use gv_terrain::RegionId;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

#[derive(Debug, Clone, Copy)]
pub struct BackgroundConfig {
    pub workers: usize,
    pub queue_capacity: usize,
    pub physics_capacity: usize,
    pub navigation_capacity: usize,
    /// Generate navigation tiles from partition terrain when set.
    pub terrain_navigation_radius: Option<f32>,
    pub terrain_navigation_capacity: usize,
    pub terrain_navigation_bytes: usize,
}

/// Per-frame limits for submitting and installing background work.
#[derive(Debug, Clone, Copy)]
pub struct BackgroundBudget {
    pub physics_submit: usize,
    pub physics_complete: usize,
    /// Optional soft time limit for installing completed colliders.
    pub physics_completion_time: Option<Duration>,
    /// Maximum terrain regions to encode for navigation this frame.
    pub terrain_navigation_updates: usize,
    pub navigation_submit: usize,
    pub navigation_complete: usize,
    /// Optional soft time limit for installing navigation results.
    pub navigation_completion_time: Option<Duration>,
    pub navigation_submit_bytes: usize,
    pub navigation_outstanding_bytes: usize,
}

#[derive(Debug)]
pub struct BackgroundUpdates {
    pub physics: AsyncPhysicsUpdates,
    pub navigation: NavigationBakeUpdates,
    /// None when terrain navigation is disabled. Failed changes are retried.
    pub terrain_navigation: Result<Option<usize>, &'static str>,
    pub pending_terrain_navigation: usize,
    pub terrain_sources: TerrainSourceStats,
}

/// Owns the two cooking services and their shared worker pool.
/// Call clear with the owning physics world before destroying that world.
pub struct WorldBackground {
    pub physics: AsyncWorldPhysics,
    pub navigation: AsyncNavigation,
    pool: Arc<JobPool>,
    terrain_navigation_radius: Option<f32>,
    pending_terrain: HashSet<RegionId>,
    resident_seed: HashSet<RegionId>,
    terrain_cursor: Option<(i32, i32)>,
    terrain_fingerprints: HashMap<RegionId, u64>,
    change_scratch: TerrainChanges,
    terrain_selection: Vec<RegionId>,
}

impl WorldBackground {
    pub fn new(origin: DVec3, config: BackgroundConfig) -> Option<Self> {
        if !(1..=8).contains(&config.workers)
            || !(1..=1024).contains(&config.queue_capacity)
            || !(1..=1024).contains(&config.physics_capacity)
            || !(1..=256).contains(&config.navigation_capacity)
            || !(1..=4096).contains(&config.terrain_navigation_capacity)
            || config.terrain_navigation_bytes == 0
            || config.terrain_navigation_radius.is_some_and(|r| !r.is_finite() || !(0. ..=5.).contains(&r))
            || !origin.is_finite()
        {
            return None;
        }
        let pool = Arc::new(JobPool::try_with_capacity(config.workers, config.queue_capacity).ok()?);
        let physics = AsyncWorldPhysics::with_pool(origin, Arc::clone(&pool), config.physics_capacity)?;
        let mut navigation = AsyncNavigation::with_pool(Arc::clone(&pool), config.navigation_capacity)?;
        if !navigation.set_terrain_capacity(config.terrain_navigation_capacity)
            || !navigation.set_terrain_byte_capacity(config.terrain_navigation_bytes)
        {
            return None;
        }
        Some(Self {
            physics,
            navigation,
            pool,
            terrain_navigation_radius: config.terrain_navigation_radius,
            pending_terrain: HashSet::new(),
            resident_seed: HashSet::new(),
            terrain_cursor: None,
            terrain_fingerprints: HashMap::new(),
            change_scratch: TerrainChanges::default(),
            terrain_selection: Vec::new(),
        })
    }

    /// Attach to terrain that was already resident before this service started.
    /// Call once after construction or after replacing the terrain source.
    /// Work is queued on the next update and respects the normal frame budgets.
    pub fn queue_resident_terrain(&mut self, terrain: &PartitionTerrain) {
        self.resident_seed.extend(terrain.regions().map(|region| region.id));
    }

    /// Install completed collision shapes on the physics thread and synchronize
    /// navigation with the current partition stream under separate budgets.
    pub fn update_partition(
        &mut self,
        stream: &PartitionStream,
        terrain: &PartitionTerrain,
        input_changes: &TerrainChanges,
        physics: &mut Physics,
        camera_region: Option<RegionId>,
        budget: BackgroundBudget,
    ) -> BackgroundUpdates {
        // A region can unload between attachment and the next frame.
        let changes = &mut self.change_scratch;
        changes.activated.clear();
        changes.released.clear();
        changes.rejected.clear();
        let terrain_enabled = self.terrain_navigation_radius.is_some();
        if !terrain_enabled {
            self.terrain_fingerprints.clear();
        }
        let mut terrain_staging_failed = false;
        if terrain_enabled {
            let region_count = terrain.regions().count();
            let activated_capacity = input_changes
                .activated
                .len()
                .checked_add(region_count)
                .and_then(|count| count.checked_add(self.resident_seed.len()));
            let released_capacity = input_changes.released.len().checked_add(self.terrain_fingerprints.len());
            let pending_capacity = activated_capacity.and_then(|a| released_capacity.and_then(|r| a.checked_add(r)));
            terrain_staging_failed = activated_capacity
                .is_none_or(|count| changes.activated.try_reserve_exact(count).is_err())
                || released_capacity.is_none_or(|count| changes.released.try_reserve_exact(count).is_err())
                || pending_capacity.is_none_or(|count| self.pending_terrain.try_reserve(count).is_err())
                || self.terrain_fingerprints.try_reserve(region_count).is_err();
        }
        if terrain_enabled && !terrain_staging_failed {
            changes.activated.extend(input_changes.activated.iter().copied());
            changes.released.extend(input_changes.released.iter().copied());
            for (region, fingerprint) in terrain.regions_with_fingerprints() {
                if self.terrain_fingerprints.get(&region.id) != Some(&fingerprint) {
                    changes.activated.push(region.id);
                    self.terrain_fingerprints.insert(region.id, fingerprint);
                }
            }
            self.terrain_fingerprints.retain(|id, _| {
                if terrain.region_fingerprint(*id).is_some() {
                    true
                } else {
                    changes.released.push(*id);
                    false
                }
            });
            changes.activated.extend(self.resident_seed.drain().filter(|id| terrain.region(*id).is_some()));
            changes.activated.sort_unstable_by_key(|id| (id.0.x, id.0.y));
            changes.activated.dedup();
            changes.released.sort_unstable_by_key(|id| (id.0.x, id.0.y));
            changes.released.dedup();
        }
        let terrain_navigation = if terrain_staging_failed {
            Err("terrain navigation change staging failed")
        } else if let Some(radius) = self.terrain_navigation_radius {
            for &id in changes.activated.iter().chain(&changes.released) {
                self.navigation.invalidate_terrain_region(id);
                self.pending_terrain.insert(id);
            }
            // Release absent regions first. Rotate within each priority class
            // so a failed region cannot block unrelated updates.
            let selected = &mut self.terrain_selection;
            selected.clear();
            let mut failed = selected.try_reserve(self.pending_terrain.len()).is_err();
            if !failed {
                selected.extend(self.pending_terrain.iter().copied());
            }
            let cursor = self.terrain_cursor;
            selected.sort_unstable_by_key(|id| {
                let key = (id.0.x, id.0.y);
                (terrain.region(*id).is_some(), cursor.is_some_and(|c| key <= c), key)
            });
            selected.truncate(budget.terrain_navigation_updates);
            let mut count = 0;
            let mut pending = TerrainChanges::default();
            if !selected.is_empty() {
                failed |= pending.activated.try_reserve(1).is_err();
            }
            for &id in selected.iter() {
                if failed {
                    break;
                }
                self.terrain_cursor = Some((id.0.x, id.0.y));
                pending.activated.clear();
                pending.activated.push(id);
                match self.navigation.update_partition_terrain(terrain, &pending, radius) {
                    Some(changed) => {
                        count += changed;
                        self.pending_terrain.remove(&id);
                    }
                    None => failed = true,
                }
            }
            if failed {
                Err("terrain navigation source update failed")
            } else {
                Ok(Some(count))
            }
        } else {
            Ok(None)
        };
        let physics = self.physics.update_partition_snapshot_with_time_budget(
            terrain,
            physics,
            budget.physics_submit,
            budget.physics_complete,
            camera_region,
            budget.physics_completion_time,
        );
        let navigation = self.navigation.sync_with_time_budget(
            stream,
            budget.navigation_submit,
            budget.navigation_complete,
            budget.navigation_submit_bytes,
            budget.navigation_outstanding_bytes,
            budget.navigation_completion_time,
        );
        BackgroundUpdates {
            physics,
            navigation,
            terrain_navigation,
            pending_terrain_navigation: self.pending_terrain.len(),
            terrain_sources: self.navigation.terrain_source_stats(),
        }
    }

    pub fn stats(&self) -> PoolStats {
        self.pool.stats()
    }

    /// Drain navigation and collision jobs, then remove installed collision bodies.
    pub fn clear(self, physics: &mut Physics) {
        drop(self.navigation);
        self.physics.clear(physics);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> BackgroundConfig {
        BackgroundConfig {
            workers: 2,
            queue_capacity: 8,
            physics_capacity: 4,
            navigation_capacity: 4,
            terrain_navigation_radius: Some(0.4),
            terrain_navigation_capacity: 256,
            terrain_navigation_bytes: 64 * 1024 * 1024,
        }
    }

    #[test]
    fn terrain_changes_install_and_release_collision_and_navigation() {
        use crate::partition::{Cell, CellManifest, WorldPartition};
        use crate::partition_navigation::terrain_navigation_name;
        use glam::{DVec2, UVec2};
        use gv_terrain::{region_codec, IVec2Compat, TerrainRegion};
        use std::{
            collections::BTreeMap,
            time::{Instant, SystemTime, UNIX_EPOCH},
        };
        let path = std::env::temp_dir().join(format!(
            "gv-background-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(17));
        let bytes = region_codec::encode(&region).unwrap();
        std::fs::write(&path, gv_assets::stream_pack::encode(&BTreeMap::from([("terrain".into(), bytes)])).unwrap())
            .unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            16.,
            vec![(cell, CellManifest { assets: vec!["terrain".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 65536, 65536).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while stream.assets().count() == 0 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stream.assets().count(), 1);
        let mut terrain = PartitionTerrain::new(17).unwrap();
        let changes = terrain.sync(&stream, 1);
        assert_eq!(changes.activated, [id]);
        let mut physics = Physics::new().unwrap();
        let mut background = WorldBackground::new(DVec3::ZERO, config()).unwrap();
        let budget = BackgroundBudget {
            physics_submit: 4,
            physics_complete: 4,
            physics_completion_time: None,
            terrain_navigation_updates: 4,
            navigation_submit: 4,
            navigation_complete: 4,
            navigation_completion_time: None,
            navigation_submit_bytes: 65536,
            navigation_outstanding_bytes: 65536,
        };
        let deferred = background.update_partition(
            &stream,
            &terrain,
            &changes,
            &mut physics,
            Some(id),
            BackgroundBudget { terrain_navigation_updates: 0, ..budget },
        );
        assert_eq!(deferred.terrain_navigation, Ok(Some(0)));
        assert_eq!(deferred.pending_terrain_navigation, 1);
        let first =
            background.update_partition(&stream, &terrain, &TerrainChanges::default(), &mut physics, Some(id), budget);
        assert_eq!(first.terrain_navigation, Ok(Some(1)));
        assert_eq!(first.terrain_sources.count, 1);
        assert!(first.terrain_sources.bytes > 0);
        let mut nav_ready = !first.navigation.activated.is_empty();
        while (!background.physics.region_ready(id) || !nav_ready) && Instant::now() < deadline {
            let update = background.update_partition(
                &stream,
                &terrain,
                &TerrainChanges::default(),
                &mut physics,
                Some(id),
                budget,
            );
            assert!(update.navigation.rejected.is_empty());
            nav_ready |= update.navigation.activated.contains(&terrain_navigation_name(id));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(background.physics.region_ready(id) && nav_ready);
        // Editing terrain without an activation event must invalidate both services.
        terrain.edit_region(id, |region| region.heights[0] += 1.).unwrap();
        let edited = background.update_partition(
            &stream,
            &terrain,
            &TerrainChanges::default(),
            &mut physics,
            Some(id),
            BackgroundBudget { physics_submit: 0, terrain_navigation_updates: 0, ..budget },
        );
        assert!(!background.physics.region_ready(id));
        assert_eq!(edited.pending_terrain_navigation, 1);
        assert!(edited.navigation.released.contains(&terrain_navigation_name(id)));
        let mut rebuilt_navigation = false;
        while (!background.physics.region_ready(id) || !rebuilt_navigation) && Instant::now() < deadline {
            let update = background.update_partition(
                &stream,
                &terrain,
                &TerrainChanges::default(),
                &mut physics,
                Some(id),
                budget,
            );
            assert!(update.navigation.rejected.is_empty());
            rebuilt_navigation |= update.navigation.activated.contains(&terrain_navigation_name(id));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(background.physics.region_ready(id) && rebuilt_navigation);

        // A restarted background service must discover already resident terrain.
        let mut restarted_physics = Physics::new().unwrap();
        let mut restarted = WorldBackground::new(DVec3::ZERO, config()).unwrap();
        restarted.queue_resident_terrain(&terrain);
        let seeded = restarted.update_partition(
            &stream,
            &terrain,
            &TerrainChanges::default(),
            &mut restarted_physics,
            Some(id),
            BackgroundBudget { physics_submit: 0, terrain_navigation_updates: 0, ..budget },
        );
        assert_eq!(seeded.pending_terrain_navigation, 1);
        assert_eq!(seeded.physics.queued, 1);
        while !restarted.physics.region_ready(id) && Instant::now() < deadline {
            restarted.update_partition(
                &stream,
                &terrain,
                &TerrainChanges::default(),
                &mut restarted_physics,
                Some(id),
                budget,
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(restarted.physics.region_ready(id));
        restarted.clear(&mut restarted_physics);

        stream.update(&[], 0, 0).unwrap();
        let released = terrain.sync(&stream, 0);
        let update = background.update_partition(
            &stream,
            &terrain,
            &released,
            &mut physics,
            None,
            BackgroundBudget { terrain_navigation_updates: 0, ..budget },
        );
        assert!(!background.physics.region_ready(id));
        assert_eq!(update.pending_terrain_navigation, 1);
        assert_eq!(update.terrain_sources.count, 0);
        assert_eq!(update.terrain_sources.bytes, 0);
        assert!(update.navigation.released.contains(&terrain_navigation_name(id)));
        background.clear(&mut physics);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn empty_partition_updates_respect_zero_budgets() {
        use crate::partition::{Cell, CellManifest, WorldPartition};
        use glam::DVec2;
        let partition = WorldPartition::new(DVec2::ZERO, 16., Vec::<(Cell, CellManifest)>::new()).unwrap();
        let stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4096, 4096).unwrap();
        let terrain = PartitionTerrain::new(17).unwrap();
        let mut physics = Physics::new().unwrap();
        let mut background = WorldBackground::new(DVec3::ZERO, config()).unwrap();
        let budget = BackgroundBudget {
            physics_submit: 0,
            physics_complete: 0,
            physics_completion_time: Some(Duration::ZERO),
            terrain_navigation_updates: 0,
            navigation_submit: 0,
            navigation_complete: 0,
            navigation_completion_time: Some(Duration::ZERO),
            navigation_submit_bytes: 0,
            navigation_outstanding_bytes: 0,
        };
        let updates =
            background.update_partition(&stream, &terrain, &TerrainChanges::default(), &mut physics, None, budget);
        assert_eq!(updates.terrain_navigation, Ok(Some(0)));
        assert_eq!(updates.physics.submitted, 0);
        assert_eq!(updates.navigation.submitted, 0);
        let first = RegionId(gv_terrain::IVec2Compat { x: 1, y: 0 });
        let second = RegionId(gv_terrain::IVec2Compat { x: 2, y: 0 });
        background.pending_terrain.extend([first, second]);
        let one = BackgroundBudget { terrain_navigation_updates: 1, ..budget };
        background.update_partition(&stream, &terrain, &TerrainChanges::default(), &mut physics, None, one);
        assert!(!background.pending_terrain.contains(&first));
        // Simulate a failed update that must be retried.
        background.pending_terrain.insert(first);
        background.update_partition(&stream, &terrain, &TerrainChanges::default(), &mut physics, None, one);
        assert!(background.pending_terrain.contains(&first));
        assert!(!background.pending_terrain.contains(&second));
        background.clear(&mut physics);
    }

    #[test]
    fn validates_configuration_and_clears_services() {
        assert!(WorldBackground::new(DVec3::ZERO, BackgroundConfig { workers: 0, ..config() }).is_none());
        assert!(WorldBackground::new(DVec3::NAN, config()).is_none());
        let mut physics = Physics::new().unwrap();
        let background = WorldBackground::new(DVec3::ZERO, config()).unwrap();
        assert_eq!(background.stats().submitted, 0);
        background.clear(&mut physics);
    }
}
