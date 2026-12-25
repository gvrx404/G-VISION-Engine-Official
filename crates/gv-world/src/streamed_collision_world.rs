//! Frame-level coordination of partition streaming and collision readiness.
use crate::{
    partition::Cell,
    partition_collision::{AsyncCollisionUpdates, AsyncPartitionCollision, PartitionCollision},
    partition_stream::{PartitionChanges, PartitionStream, PartitionStreamStats, StreamPayloadMemory},
    partition_terrain::{BrushFalloff, HeightTransaction, PartitionTerrain, TerrainChanges},
    terrain_edit_store::TerrainEditStore,
};
use glam::DVec3;
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::{
    collections::BTreeSet,
    io,
    ops::Bound::{Excluded, Included, Unbounded},
};

type RegionKey = (i32, i32);

/// Return the next key after the cursor, wrapping once when a cursor exists.
fn next_rotating_key(
    keys: &BTreeSet<RegionKey>,
    cursor: Option<RegionKey>,
    wrapped: bool,
    last: Option<RegionKey>,
) -> Option<RegionKey> {
    match (cursor, wrapped, last) {
        (Some(cursor), false, last) => keys.range((Excluded(last.unwrap_or(cursor)), Unbounded)).next().copied(),
        (Some(cursor), true, Some(last)) => keys.range((Excluded(last), Included(cursor))).next().copied(),
        (Some(cursor), true, None) => keys.range((Unbounded, Included(cursor))).next().copied(),
        (None, _, Some(last)) => keys.range((Excluded(last), Unbounded)).next().copied(),
        (None, _, None) => keys.first().copied(),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StreamedCollisionBudgets {
    pub asset_submit: usize,
    pub asset_complete: usize,
    pub terrain_decode: usize,
    pub collision_submit: usize,
    pub collision_complete: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct TerrainPersistenceBudgets {
    pub save: usize,
    pub restore: usize,
}

#[derive(Debug)]
pub struct TerrainSaveBlocked {
    pub remaining: usize,
    pub failures: Vec<(RegionId, io::Error)>,
}

#[derive(Debug, Default)]
pub struct TerrainRestoreReport {
    pub restored: usize,
    pub pending: usize,
    pub failures: Vec<(RegionId, io::Error)>,
}

#[derive(Debug)]
pub struct StreamedCollisionFrame {
    pub assets: PartitionChanges,
    pub terrain: TerrainChanges,
    pub collision: AsyncCollisionUpdates,
    pub streaming: PartitionStreamStats,
    pub restores: TerrainRestoreReport,
    /// Edited regions released before they were saved.
    pub unsaved_releases: Vec<RegionId>,
}

/// Payload-level memory breakdown for a streamed terrain and collision world.
/// Container nodes, allocator metadata and worker completion messages are excluded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamedCollisionMemory {
    pub stream: StreamPayloadMemory,
    pub terrain_region_capacity: usize,
    pub collision: usize,
    pub pending_region_keys: usize,
    pub tracked_total: usize,
}

/// Owns the update order so collision changes are applied before completed
/// jobs can be installed. The caller supplies budgets for each frame.
pub struct StreamedCollisionWorld {
    stream: PartitionStream,
    terrain: PartitionTerrain,
    collision: AsyncPartitionCollision,
    restore_pending: BTreeSet<(i32, i32)>,
    restore_cursor: Option<(i32, i32)>,
    dirty: BTreeSet<(i32, i32)>,
    save_cursor: Option<(i32, i32)>,
}

impl StreamedCollisionWorld {
    pub fn new(stream: PartitionStream, terrain: PartitionTerrain, collision: AsyncPartitionCollision) -> Self {
        Self {
            stream,
            terrain,
            collision,
            restore_pending: BTreeSet::new(),
            restore_cursor: None,
            dirty: BTreeSet::new(),
            save_cursor: None,
        }
    }

    pub fn terrain(&self) -> &PartitionTerrain {
        &self.terrain
    }

    pub fn collision(&self) -> &PartitionCollision {
        self.collision.collision()
    }

    /// Snapshot tracked payload capacities across the stream, terrain and collision layers.
    pub fn memory(&self) -> StreamedCollisionMemory {
        let stream = self.stream.payload_memory();
        let terrain_region_capacity = self.terrain.region_payload_capacity_bytes();
        let collision = self.collision.memory_bytes();
        let pending_region_keys = self
            .restore_pending
            .len()
            .saturating_add(self.dirty.len())
            .saturating_mul(std::mem::size_of::<(i32, i32)>());
        let tracked_total = stream
            .accounted_upper_bound()
            .saturating_add(terrain_region_capacity)
            .saturating_add(collision)
            .saturating_add(pending_region_keys);
        StreamedCollisionMemory { stream, terrain_region_capacity, collision, pending_region_keys, tracked_total }
    }

    /// Advance a sphere-center agent using this world's current collision state.
    /// Pending or invalidated regions block movement until rebuilt.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_sphere(
        &self,
        follower: &mut crate::navigation_agent::PathFollower,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        clearance: f64,
        max_waypoints: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<(DVec3, crate::navigation_agent::FollowStatus, f64)> {
        follower.advance_on_partition_sphere(
            &self.terrain,
            self.collision(),
            position,
            speed,
            seconds,
            radius,
            clearance,
            max_waypoints,
            scratch,
        )
    }

    /// Check a route against the current resident collision without moving it.
    pub fn check_sphere_route(
        &self,
        follower: &crate::navigation_agent::PathFollower,
        position: DVec3,
        radius: f32,
        clearance: f64,
        max_segments: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<crate::navigation_agent::RouteCheckReport> {
        follower.check_partition_sphere_route(
            &self.terrain,
            self.collision(),
            position,
            radius,
            clearance,
            max_segments,
            scratch,
        )
    }

    /// Advance with explicit budget, distance and obstruction reporting.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_sphere_detailed(
        &self,
        follower: &mut crate::navigation_agent::PathFollower,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        clearance: f64,
        max_waypoints: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<crate::navigation_agent::FollowStep> {
        follower.advance_detailed_on_partition_sphere(
            &self.terrain,
            self.collision(),
            position,
            speed,
            seconds,
            radius,
            clearance,
            max_waypoints,
            scratch,
        )
    }

    /// Simplify a sphere-center route against currently resident collision.
    #[cfg(feature = "navigation")]
    pub fn simplify_sphere_route(
        &self,
        follower: &mut crate::navigation_agent::PathFollower,
        radius: f32,
        clearance: f64,
        max_checks: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<gv_nav::SimplificationStats> {
        follower.simplify_on_partition_sphere(&self.terrain, self.collision(), radius, clearance, max_checks, scratch)
    }

    pub fn stream(&self) -> &PartitionStream {
        &self.stream
    }

    /// Edit resident terrain and immediately invalidate its collision.
    /// The edit is discarded when the underlying asset is unloaded.
    pub fn edit_region(&mut self, id: RegionId, edit: impl FnOnce(&mut TerrainRegion)) -> Result<(), &'static str> {
        if self.restore_pending.contains(&(id.0.x, id.0.y)) {
            return Err("terrain restore is pending");
        }
        self.terrain.edit_region(id, edit)?;
        self.dirty.insert((id.0.x, id.0.y));
        self.collision.update(&self.terrain, &TerrainChanges::default(), &[id], 0, 0);
        Ok(())
    }

    /// Update material weights. Material changes do not rebuild collision.
    pub fn set_control_samples(&mut self, samples: &[(i64, i64, [u8; 4])]) -> Result<Vec<RegionId>, &'static str> {
        self.ensure_samples_ready(samples.iter().map(|&(x, z, _)| (x, z)))?;
        let changed = self.terrain.set_control_samples(samples)?;
        for id in &changed {
            self.dirty.insert((id.0.x, id.0.y));
        }
        Ok(changed)
    }

    /// Paint one material layer with radial falloff. Marks changed regions
    /// dirty without rebuilding their collision.
    pub fn paint_layer(
        &mut self,
        center: (i64, i64),
        radius: u32,
        layer: usize,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.terrain.paint_samples(center, radius, layer, strength, falloff)?;
        self.set_control_samples(&samples)
    }

    /// Edit world-space unit quad holes and invalidate their collision.
    pub fn set_hole_cells(&mut self, cells: &[(i64, i64, bool)]) -> Result<Vec<RegionId>, &'static str> {
        let span = i64::from(self.terrain.side() - 1);
        for &(x, z, _) in cells {
            let rx = i32::try_from(x.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let rz = i32::try_from(z.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            if self.restore_pending.contains(&(rx, rz)) {
                return Err("terrain restore is pending");
            }
        }
        let changed = self.terrain.set_hole_cells(cells)?;
        self.record_height_changes(&changed);
        Ok(changed)
    }

    /// Apply world-space height samples to all resident copies of shared
    /// borders, marking affected regions dirty and invalidating collision.
    pub fn set_height_samples(&mut self, samples: &[(i64, i64, f32)]) -> Result<Vec<RegionId>, &'static str> {
        self.ensure_samples_ready(samples.iter().map(|&(x, z, _)| (x, z)))?;
        let changed = self.terrain.set_height_samples(samples)?;
        self.record_height_changes(&changed);
        Ok(changed)
    }

    fn ensure_samples_ready(&self, samples: impl IntoIterator<Item = (i64, i64)>) -> Result<(), &'static str> {
        let span = i64::from(self.terrain.side() - 1);
        for (x, z) in samples {
            let (rx, rz) = (x.div_euclid(span), z.div_euclid(span));
            for dz in 0..=i64::from(z.rem_euclid(span) == 0) {
                for dx in 0..=i64::from(x.rem_euclid(span) == 0) {
                    if let (Some(rx), Some(rz)) = (rx.checked_sub(dx), rz.checked_sub(dz)) {
                        if let (Ok(rx), Ok(rz)) = (i32::try_from(rx), i32::try_from(rz)) {
                            if self.restore_pending.contains(&(rx, rz)) {
                                return Err("terrain restore is pending");
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn record_height_changes(&mut self, changed: &[RegionId]) {
        if changed.is_empty() {
            return;
        }
        for id in changed {
            self.dirty.insert((id.0.x, id.0.y));
        }
        self.collision.update(&self.terrain, &TerrainChanges::default(), changed, 0, 0);
    }

    /// Apply samples and capture an undo transaction.
    pub fn height_transaction(
        &mut self,
        samples: &[(i64, i64, f32)],
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        self.ensure_samples_ready(samples.iter().map(|&(x, z, _)| (x, z)))?;
        let (changed, transaction) = self.terrain.height_transaction(samples)?;
        self.record_height_changes(&changed);
        Ok((changed, transaction))
    }

    /// Undo or redo a transaction and return its inverse.
    pub fn swap_height_transaction(
        &mut self,
        transaction: &HeightTransaction,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        if transaction.regions().any(|id| self.restore_pending.contains(&(id.0.x, id.0.y))) {
            return Err("terrain restore is pending");
        }
        let (changed, inverse) = self.terrain.swap_height_transaction(transaction)?;
        self.record_height_changes(&changed);
        Ok((changed, inverse))
    }

    /// Erode a resident region through the normal dirty and collision paths.
    pub fn erosion_transaction(
        &mut self,
        id: RegionId,
        config: gv_terrain::erosion::Erosion,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        if self.restore_pending.contains(&(id.0.x, id.0.y)) {
            return Err("terrain restore is pending");
        }
        let samples = self.terrain.erosion_samples(id, config)?;
        self.height_transaction(&samples)
    }

    /// Import a heightfield as an undoable shared-border edit.
    pub fn import_heightfield_transaction(
        &mut self,
        id: RegionId,
        field: &gv_terrain::heightfield::HeightField,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let samples = self.terrain.heightfield_samples(id, field)?;
        self.height_transaction(&samples)
    }

    /// Sculpt through the shared sample grid and invalidate affected collision.
    pub fn sculpt_brush(&mut self, center: (i64, i64), radius: u32, lift: f32) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.terrain.brush_samples(center, radius, lift)?;
        self.set_height_samples(&samples)
    }

    /// Sculpt and capture a transaction for undo or redo.
    pub fn sculpt_transaction(
        &mut self,
        center: (i64, i64),
        radius: u32,
        lift: f32,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let samples = self.terrain.brush_samples(center, radius, lift)?;
        self.height_transaction(&samples)
    }

    /// Apply an undoable brush stroke with a selected falloff preset.
    pub fn sculpt_transaction_with_falloff(
        &mut self,
        center: (i64, i64),
        radius: u32,
        lift: f32,
        falloff: BrushFalloff,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let samples = self.terrain.brush_samples_with_falloff(center, radius, lift, falloff)?;
        self.height_transaction(&samples)
    }

    /// Flatten terrain with an undoable stroke.
    pub fn flatten_transaction(
        &mut self,
        center: (i64, i64),
        radius: u32,
        target: f32,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let samples = self.terrain.flatten_samples(center, radius, target, strength, falloff)?;
        self.height_transaction(&samples)
    }

    /// Smooth terrain with an undoable stroke.
    pub fn smooth_transaction(
        &mut self,
        center: (i64, i64),
        radius: u32,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let samples = self.terrain.smooth_samples(center, radius, strength, falloff)?;
        self.height_transaction(&samples)
    }

    /// Save the current resident region to the caller's revision-scoped store.
    pub fn save_region(&mut self, id: RegionId, store: &mut TerrainEditStore) -> std::io::Result<()> {
        if self.restore_pending.contains(&(id.0.x, id.0.y)) {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "terrain restore is pending"));
        }
        let region = self
            .terrain
            .region(id)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "terrain region is not resident"))?;
        store.save(region)?;
        self.dirty.remove(&(id.0.x, id.0.y));
        Ok(())
    }

    /// Number of resident regions edited since their last successful save.
    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    /// Save at most `budget` dirty regions. Failed saves remain dirty and
    /// selection rotates so one failing region cannot starve the others.
    pub fn save_dirty(&mut self, store: &mut TerrainEditStore, budget: usize) -> Vec<(RegionId, io::Error)> {
        let mut failures = Vec::new();
        let cursor = self.save_cursor;
        let mut wrapped = cursor.is_none();
        let mut last = cursor;
        let mut attempted = 0;
        while attempted < budget {
            let Some(key @ (x, y)) = next_rotating_key(&self.dirty, cursor, wrapped, last) else {
                if !wrapped {
                    wrapped = true;
                    last = None;
                    continue;
                }
                break;
            };
            self.save_cursor = Some(key);
            let id = RegionId(IVec2Compat { x, y });
            if let Err(error) = self.save_region(id, store) {
                failures.push((id, error));
            }
            last = Some(key);
            attempted += 1;
        }
        failures
    }

    /// Restore a saved region if present. Collision is invalidated on success.
    pub fn restore_region(&mut self, id: RegionId, store: &TerrainEditStore) -> std::io::Result<bool> {
        let Some(region) = store.load(id)? else { return Ok(false) };
        if self.restore_pending.contains(&(id.0.x, id.0.y)) {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "terrain restore is pending"));
        }
        self.terrain
            .replace_region(id, region)
            .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidData, message))?;
        self.collision.update(&self.terrain, &TerrainChanges::default(), &[id], 0, 0);
        self.dirty.remove(&(id.0.x, id.0.y));
        Ok(true)
    }

    pub fn rebase(&mut self, origin: DVec3) -> Result<(), &'static str> {
        self.collision.rebase(origin)
    }

    /// `edited` can notify additional resident changes made outside this service.
    /// Invalid root selections leave the world unchanged.
    pub fn update(
        &mut self,
        roots: &[Cell],
        edited: &[RegionId],
        budgets: StreamedCollisionBudgets,
        camera: Option<RegionId>,
    ) -> Option<StreamedCollisionFrame> {
        self.update_inner(roots, edited, budgets, camera, None)
    }

    /// Restore saved snapshots on activation before enabling collision.
    /// Use the same revision store across updates. Failed reads remain pending
    /// and are retried within the restore budget on subsequent calls.
    pub fn update_with_store(
        &mut self,
        roots: &[Cell],
        edited: &[RegionId],
        budgets: StreamedCollisionBudgets,
        camera: Option<RegionId>,
        store: &TerrainEditStore,
        restore_budget: usize,
    ) -> Option<StreamedCollisionFrame> {
        self.update_inner(roots, edited, budgets, camera, Some((store, restore_budget)))
    }

    /// Save dirty regions before advancing streaming. If the save budget is
    /// exhausted or a save fails, streaming is held and the caller can retry.
    /// Invalid roots are rejected before any saves are attempted.
    /// This conservatively flushes all dirty regions, including retained ones.
    pub fn update_preserving_edits(
        &mut self,
        roots: &[Cell],
        edited: &[RegionId],
        budgets: StreamedCollisionBudgets,
        camera: Option<RegionId>,
        store: &mut TerrainEditStore,
        persistence: TerrainPersistenceBudgets,
    ) -> Result<Option<StreamedCollisionFrame>, TerrainSaveBlocked> {
        if roots != self.stream.roots() && self.stream.partition().prioritized_cells(roots).is_none() {
            return Ok(None);
        }
        let failures = self.save_dirty(store, persistence.save);
        if self.dirty_count() != 0 {
            return Err(TerrainSaveBlocked { remaining: self.dirty_count(), failures });
        }
        Ok(self.update_with_store(roots, edited, budgets, camera, store, persistence.restore))
    }

    fn update_inner(
        &mut self,
        roots: &[Cell],
        edited: &[RegionId],
        budgets: StreamedCollisionBudgets,
        camera: Option<RegionId>,
        store: Option<(&TerrainEditStore, usize)>,
    ) -> Option<StreamedCollisionFrame> {
        let assets = self.stream.update(roots, budgets.asset_submit, budgets.asset_complete)?;
        let mut terrain = self.terrain.sync(&self.stream, budgets.terrain_decode);
        let mut unsaved_releases = Vec::new();
        for id in &terrain.released {
            self.restore_pending.remove(&(id.0.x, id.0.y));
            if self.dirty.remove(&(id.0.x, id.0.y)) {
                unsaved_releases.push(*id);
            }
        }
        let mut activated = Vec::new();
        let mut restores = TerrainRestoreReport::default();
        for &id in &terrain.activated {
            if store.is_some() {
                self.restore_pending.insert((id.0.x, id.0.y));
            } else {
                activated.push(id);
            }
        }
        if let Some((store, budget)) = store {
            let cursor = self.restore_cursor;
            let mut wrapped = cursor.is_none();
            let mut last = cursor;
            let mut attempted = 0;
            while attempted < budget {
                let Some(key @ (x, y)) = next_rotating_key(&self.restore_pending, cursor, wrapped, last) else {
                    if !wrapped {
                        wrapped = true;
                        last = None;
                        continue;
                    }
                    break;
                };
                self.restore_cursor = Some(key);
                let id = RegionId(IVec2Compat { x, y });
                let result = store.load(id).and_then(|snapshot| {
                    if let Some(region) = snapshot {
                        self.terrain
                            .replace_region(id, region)
                            .map_err(|message| io::Error::new(io::ErrorKind::InvalidData, message))?;
                        restores.restored += 1;
                    }
                    Ok(())
                });
                match result {
                    Ok(()) => {
                        self.restore_pending.remove(&key);
                        activated.push(id);
                    }
                    Err(error) => restores.failures.push((id, error)),
                }
                last = Some(key);
                attempted += 1;
            }
        }
        restores.pending = self.restore_pending.len();
        let mut collision_changes =
            TerrainChanges { activated, released: std::mem::take(&mut terrain.released), ..Default::default() };
        let changed: BTreeSet<_> = edited
            .iter()
            .copied()
            .filter(|id| self.terrain.region(*id).is_some() && !self.restore_pending.contains(&(id.0.x, id.0.y)))
            .map(|id| (id.0.x, id.0.y))
            .collect();
        let changed: Vec<_> = changed.into_iter().map(|(x, y)| RegionId(IVec2Compat { x, y })).collect();
        let collision = match camera {
            Some(camera) => self.collision.update_near(
                &self.terrain,
                &collision_changes,
                &changed,
                budgets.collision_submit,
                budgets.collision_complete,
                camera,
            ),
            None => self.collision.update(
                &self.terrain,
                &collision_changes,
                &changed,
                budgets.collision_submit,
                budgets.collision_complete,
            ),
        };
        terrain.released = std::mem::take(&mut collision_changes.released);
        Some(StreamedCollisionFrame {
            assets,
            terrain,
            collision,
            streaming: self.stream.stats(),
            restores,
            unsaved_releases,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{CellManifest, WorldPartition};
    use glam::{DVec2, UVec2};
    use gv_terrain::{IVec2Compat, TerrainRegion};
    use std::{
        collections::BTreeMap,
        sync::Arc,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn streaming_frame_installs_and_releases_collision() {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        region.heights.fill(2.);
        let path = std::env::temp_dir()
            .join(format!("gv-stream-world-{}.pack", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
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
        let stream = PartitionStream::new(partition, path.clone(), 1, 2, 2048, 1024).unwrap();
        let terrain = PartitionTerrain::new(3).unwrap();
        let collision = AsyncPartitionCollision::new(DVec3::ZERO, Arc::new(gv_jobs::JobPool::new(1)), 2).unwrap();
        let mut world = StreamedCollisionWorld::new(stream, terrain, collision);
        let budgets = StreamedCollisionBudgets {
            asset_submit: 2,
            asset_complete: 2,
            terrain_decode: 1,
            collision_submit: 1,
            collision_complete: 1,
        };
        assert!(world.update(&[Cell { x: 9, z: 9 }], &[], budgets, None).is_none());
        let deadline = Instant::now() + Duration::from_secs(5);
        while !world.collision().ready(id) && Instant::now() < deadline {
            world.update(&[cell], &[], budgets, Some(id)).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(world.collision().ready(id));
        let memory = world.memory();
        assert!(memory.stream.resident_capacity > 0);
        assert!(memory.terrain_region_capacity > 0);
        assert!(memory.collision > 0);
        assert!(memory.tracked_total >= memory.stream.accounted_upper_bound());
        let missing = RegionId(IVec2Compat { x: 99, y: 99 });
        let frame = world.update(&[cell], &[missing, missing], budgets, None).unwrap();
        assert_eq!(frame.collision.queued, 0);
        let memory = world.memory();
        assert!(memory.tracked_total > 0);
        assert!(memory.collision > 0);
        assert_eq!(
            memory.tracked_total,
            memory
                .stream
                .accounted_upper_bound()
                .saturating_add(memory.terrain_region_capacity)
                .saturating_add(memory.collision)
                .saturating_add(memory.pending_region_keys)
        );
        assert!(world.collision().ready(id));
        assert!(world
            .collision()
            .sweep_sphere(DVec3::new(1., 4., 1.), DVec3::new(1., 0., 1.), 0.5, &mut Default::default(),)
            .is_some());
        let mut follower = crate::navigation_agent::PathFollower::default();
        let start = DVec3::new(0.5, 2.5, 0.5);
        let goal = DVec3::new(1.5, 2.5, 0.5);
        assert!(follower.set_path(&[goal]));
        let (position, status, _) =
            world.advance_sphere(&mut follower, start, 1., 1., 0.25, 0.05, 4, &mut Default::default()).unwrap();
        assert_eq!(position, goal);
        assert_eq!(status, crate::navigation_agent::FollowStatus::Arrived);
        assert!(follower.set_path(&[DVec3::new(1., 2.5, 0.5), goal]));
        let step = world
            .advance_sphere_detailed(&mut follower, start, 2., 1., 0.25, 0.05, 1, &mut Default::default())
            .unwrap();
        assert_eq!(step.stop, crate::navigation_agent::FollowStop::WaypointBudget);
        assert_eq!(step.waypoints_checked, 1);
        assert_eq!(step.unused_distance, 1.5);
        let step = world
            .advance_sphere_detailed(&mut follower, step.position, 2., 1., 0.25, 0.05, 1, &mut Default::default())
            .unwrap();
        assert_eq!(step.stop, crate::navigation_agent::FollowStop::Arrived);
        assert_eq!(step.position, goal);
        let empty = world.check_sphere_route(&follower, goal, 0.25, 0.05, 1, &mut Default::default()).unwrap();
        assert_eq!(empty.result, crate::navigation_agent::RouteCheck::Empty);

        assert!(follower.set_path(&[DVec3::new(1., 2.5, 0.5), goal]));
        let check = |f: &crate::navigation_agent::PathFollower, budget| {
            world.check_sphere_route(f, start, 0.25, 0.05, budget, &mut Default::default()).unwrap()
        };
        assert_eq!(check(&follower, 0).result, crate::navigation_agent::RouteCheck::BudgetExhausted);
        assert_eq!(check(&follower, 1).segments_checked, 1);
        assert_eq!(check(&follower, 1).result, crate::navigation_agent::RouteCheck::BudgetExhausted);
        assert_eq!(check(&follower, 2).result, crate::navigation_agent::RouteCheck::Clear);
        let mut incremental = follower.begin_sphere_route_check(start, 0.25, 0.05).unwrap();
        let mut scratch = Default::default();
        assert_eq!(incremental.next_waypoint(), Some(0));
        assert_eq!(
            incremental.check_next(world.terrain(), world.collision(), 1, &mut scratch).result,
            crate::navigation_agent::RouteCheck::BudgetExhausted
        );
        assert_eq!(incremental.next_waypoint(), Some(1));
        let finished = incremental.check_next(world.terrain(), world.collision(), 1, &mut scratch);
        assert_eq!(finished.result, crate::navigation_agent::RouteCheck::Clear);
        assert_eq!(finished.segments_checked, 1);
        assert_eq!(incremental.next_waypoint(), None);
        let repeated = incremental.check_next(world.terrain(), world.collision(), 0, &mut scratch);
        assert_eq!(repeated.result, crate::navigation_agent::RouteCheck::Clear);
        assert_eq!(repeated.segments_checked, 0);

        assert!(follower.set_path(&[DVec3::new(3., 2.5, 0.5)]));
        assert_eq!(check(&follower, 2).result, crate::navigation_agent::RouteCheck::NotReady { waypoint: 0 });
        assert!(follower.set_path(&[DVec3::new(1., 1., 0.5)]));
        assert_eq!(check(&follower, 2).result, crate::navigation_agent::RouteCheck::Blocked { waypoint: 0 });
        assert!(world.check_sphere_route(&follower, start, f32::NAN, 0.05, 2, &mut Default::default()).is_none());

        let store_root = path.with_extension("edits");
        let mut store = TerrainEditStore::for_revision(&store_root, "test", 9, 1024).unwrap();
        world.save_region(id, &mut store).unwrap();
        world.paint_layer((1, 1), 0, 1, 1., BrushFalloff::Linear).unwrap();
        assert!(world.collision().ready(id));
        assert_eq!(world.dirty_count(), 1);
        world.save_region(id, &mut store).unwrap();
        assert!(world.edit_region(id, |r| r.heights[0] = f32::NAN).is_err());
        assert!(world.collision().ready(id));
        let mut retry_follower = crate::navigation_agent::PathFollower::default();
        assert!(retry_follower.set_path(&[goal]));
        let mut retry_check = retry_follower.begin_sphere_route_check(start, 0.25, 0.05).unwrap();
        world.edit_region(id, |r| r.heights.fill(3.)).unwrap();
        assert!(!world.collision().ready(id));
        assert_eq!(
            retry_check.check_next(world.terrain(), world.collision(), 1, &mut Default::default()).result,
            crate::navigation_agent::RouteCheck::NotReady { waypoint: 0 }
        );
        assert!(follower.set_path(&[goal]));
        let (position, status, _) =
            world.advance_sphere(&mut follower, start, 1., 1., 0.25, 0.05, 4, &mut Default::default()).unwrap();
        assert_eq!(position, start);
        assert_eq!(status, crate::navigation_agent::FollowStatus::Blocked);
        assert_eq!(
            world.check_sphere_route(&follower, start, 0.25, 0.05, 4, &mut Default::default()).unwrap().result,
            crate::navigation_agent::RouteCheck::NotReady { waypoint: 0 }
        );
        while !world.collision().ready(id) && Instant::now() < deadline {
            world.update(&[cell], &[], budgets, Some(id)).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(world.collision().ready(id));
        assert_eq!(
            retry_check.check_next(world.terrain(), world.collision(), 1, &mut Default::default()).result,
            crate::navigation_agent::RouteCheck::Blocked { waypoint: 0 }
        );
        let hit = world
            .collision()
            .sweep_sphere(DVec3::new(1., 5., 1.), DVec3::new(1., 0., 1.), 0.5, &mut Default::default())
            .unwrap();
        assert!((hit.point.y - 3.).abs() < 1e-5);
        let erosion = gv_terrain::erosion::Erosion { iterations: 1, talus: 0., rate: 0.2 };
        let (_, no_change) = world.erosion_transaction(id, erosion).unwrap();
        assert!(no_change.is_empty());
        assert!(world.erosion_transaction(missing, erosion).is_err());
        assert!(world.erosion_transaction(id, gv_terrain::erosion::Erosion { rate: f64::NAN, ..erosion }).is_err());
        assert!(world.restore_region(id, &store).unwrap());
        assert!(!world.collision().ready(id));
        while !world.collision().ready(id) && Instant::now() < deadline {
            world.update(&[cell], &[], budgets, Some(id)).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(world.collision().ready(id));
        let restored = world
            .collision()
            .sweep_sphere(DVec3::new(1., 5., 1.), DVec3::new(1., 0., 1.), 0.5, &mut Default::default())
            .unwrap();
        assert!((restored.point.y - 2.).abs() < 1e-5);
        let frame = world.update(&[], &[], budgets, None).unwrap();
        assert_eq!(frame.terrain.released, [id]);
        assert!(!world.collision().ready(id));
        assert!(world.restore_region(id, &store).is_err());
        while !world.collision().ready(id) && Instant::now() < deadline {
            world.update(&[cell], &[], budgets, Some(id)).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(world.collision().ready(id));
        world.edit_region(id, |region| region.heights.fill(4.)).unwrap();
        assert_eq!(world.dirty_count(), 1);
        let mut full_store = TerrainEditStore::for_revision(&store_root, "full", 9, 1).unwrap();
        match world.update_preserving_edits(
            &[],
            &[],
            budgets,
            None,
            &mut full_store,
            TerrainPersistenceBudgets { save: 1, restore: 1 },
        ) {
            Err(blocked) => {
                assert_eq!(blocked.remaining, 1);
                assert_eq!(blocked.failures.len(), 1);
            }
            other => panic!("unexpected update: {other:?}"),
        }
        assert!(world.terrain().region(id).is_some());
        assert_eq!(world.dirty_count(), 1);
        assert!(matches!(
            world.update_preserving_edits(
                &[],
                &[],
                budgets,
                None,
                &mut store,
                TerrainPersistenceBudgets { save: 0, restore: 1 }
            ),
            Err(TerrainSaveBlocked { remaining: 1, .. })
        ));
        assert!(world.terrain().region(id).is_some());
        match world.update_preserving_edits(
            &[cell],
            &[],
            budgets,
            None,
            &mut store,
            TerrainPersistenceBudgets { save: 1, restore: 1 },
        ) {
            Ok(Some(_)) => {}
            other => panic!("unexpected update: {other:?}"),
        }
        assert_eq!(world.dirty_count(), 0);
        world.edit_region(id, |region| region.heights[0] = 5.).unwrap();
        let released = world.update(&[], &[], budgets, None).unwrap();
        assert_eq!(released.unsaved_releases, [id]);
        let snapshot_path = std::fs::read_dir(&store_root)
            .unwrap()
            .map(|entry| entry.unwrap().path().join("r_0_0.gvt"))
            .find(|path| path.is_file())
            .unwrap();
        let good = std::fs::read(&snapshot_path).unwrap();
        std::fs::write(&snapshot_path, b"corrupt").unwrap();
        while world.terrain().region(id).is_none() && Instant::now() < deadline {
            world.update_with_store(&[cell], &[], budgets, Some(id), &store, 0).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!world.collision().ready(id));
        assert!(world.edit_region(id, |_| {}).is_err());
        assert!(world.set_height_samples(&[(1, 1, 9.)]).is_err());
        assert_eq!(world.save_region(id, &mut store).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let failed = world.update_with_store(&[cell], &[id], budgets, Some(id), &store, 1).unwrap();
        assert_eq!(failed.restores.pending, 1);
        assert_eq!(failed.restores.failures.len(), 1);
        assert!(!world.collision().ready(id));
        std::fs::write(&snapshot_path, good).unwrap();
        let restored_frame = world.update_with_store(&[cell], &[], budgets, Some(id), &store, 1).unwrap();
        assert_eq!(restored_frame.restores.restored, 1);
        while !world.collision().ready(id) && Instant::now() < deadline {
            world.update_with_store(&[cell], &[], budgets, Some(id), &store, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let reloaded = world
            .collision()
            .sweep_sphere(DVec3::new(1., 6., 1.), DVec3::new(1., 0., 1.), 0.5, &mut Default::default())
            .unwrap();
        assert!((reloaded.point.y - 4.).abs() < 1e-5);
        assert_eq!(world.set_height_samples(&[(1, 1, 7.)]).unwrap(), [id]);
        let (_, undo) = world.height_transaction(&[(1, 1, 9.)]).unwrap();
        let (_, redo) = world.swap_height_transaction(&undo).unwrap();
        world.swap_height_transaction(&redo).unwrap();
        world.swap_height_transaction(&undo).unwrap();
        assert_eq!(world.dirty_count(), 1);
        let saved_before = std::fs::read(&snapshot_path).unwrap();
        let invalid_roots = [Cell { x: 99, z: 99 }];
        assert!(world
            .update_preserving_edits(
                &invalid_roots,
                &[],
                budgets,
                Some(id),
                &mut store,
                TerrainPersistenceBudgets { save: 1, restore: 1 },
            )
            .unwrap()
            .is_none());
        assert_eq!(world.dirty_count(), 1);
        assert_eq!(std::fs::read(&snapshot_path).unwrap(), saved_before);
        assert!(!world.collision().ready(id));
        assert_eq!(world.sculpt_brush((1, 1), 0, 1.).unwrap(), [id]);
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 8.);
        let (_, brush_undo) = world.sculpt_transaction((1, 1), 0, 2.).unwrap();
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 10.);
        let (_, brush_redo) = world.swap_height_transaction(&brush_undo).unwrap();
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 8.);
        world.swap_height_transaction(&brush_redo).unwrap();
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 10.);
        let mut history = crate::terrain_history::TerrainHistory::new(8, 2).unwrap();
        history.record(brush_undo).unwrap();
        assert_eq!(history.depths(), (1, 0));
        assert!(history.undo(&mut world).unwrap());
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 8.);
        assert!(history.redo(&mut world).unwrap());
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 10.);
        world.set_height_samples(&[(1, 1, 11.)]).unwrap();
        assert!(history.undo(&mut world).is_err());
        assert_eq!(history.depths(), (1, 0));
        world.set_height_samples(&[(1, 1, 10.)]).unwrap();
        assert!(history.undo(&mut world).unwrap());
        let (_, preset) = world.sculpt_transaction_with_falloff((1, 1), 0, 1., BrushFalloff::Constant).unwrap();
        let (_, inverse) = world.swap_height_transaction(&preset).unwrap();
        world.swap_height_transaction(&inverse).unwrap();
        let exported = world.terrain().export_heightfield(id).unwrap();
        assert!(world.import_heightfield_transaction(id, &exported).is_err());
        assert!(world.smooth_transaction((1, 1), 0, f32::NAN, BrushFalloff::Linear).is_err());
        let old_height = world.terrain().region(id).unwrap().heights[4];
        let (_, flatten) = world.flatten_transaction((1, 1), 0, 20., 0.5, BrushFalloff::Linear).unwrap();
        assert_eq!(world.terrain().region(id).unwrap().heights[4], old_height * 0.5 + 10.);
        world.swap_height_transaction(&flatten).unwrap();
        assert_eq!(world.terrain().region(id).unwrap().heights[4], old_height);
        let mut bounded = crate::terrain_history::TerrainHistory::new(1, 1).unwrap();
        let (_, first) = world.height_transaction(&[(1, 1, 12.)]).unwrap();
        bounded.record(first).unwrap();
        let (_, second) = world.height_transaction(&[(1, 1, 13.)]).unwrap();
        bounded.record(second).unwrap();
        assert_eq!(bounded.depths(), (1, 0));
        assert!(bounded.undo(&mut world).unwrap());
        assert_eq!(world.terrain().region(id).unwrap().heights[4], 12.);
        assert!(!bounded.undo(&mut world).unwrap());
        let (_, branch) = world.height_transaction(&[(1, 1, 14.)]).unwrap();
        bounded.record(branch).unwrap();
        assert_eq!(bounded.depths(), (1, 0));
        assert!(!bounded.redo(&mut world).unwrap());
        assert_eq!(bounded.sample_count(), 1);
        assert_eq!(bounded.set_limits(0, 1), None);
        assert_eq!(bounded.set_limits(2, 2), Some(0));
        let (_, next) = world.height_transaction(&[(1, 1, 15.)]).unwrap();
        bounded.record(next).unwrap();
        assert!(bounded.undo(&mut world).unwrap());
        assert_eq!(bounded.depths(), (1, 1));
        assert_eq!(bounded.set_limits(1, 1), Some(1));
        assert_eq!(bounded.depths(), (0, 1));
        assert!(bounded.redo(&mut world).unwrap());
        assert_eq!(world.set_control_samples(&[(1, 1, [0, 255, 0, 0])]).unwrap(), [id]);
        assert_eq!(world.paint_layer((1, 1), 0, 2, 1., BrushFalloff::Linear).unwrap(), [id]);
        assert_eq!(world.terrain().region(id).unwrap().control[4], [0, 0, 255, 0]);
        assert!(world.paint_layer((1, 1), 0, 4, 1., BrushFalloff::Linear).is_err());
        assert_eq!(world.set_hole_cells(&[(0, 0, true)]).unwrap(), [id]);
        assert!(!world.collision().ready(id));
        while !world.collision().ready(id) && Instant::now() < deadline {
            world.update_with_store(&[cell], &[], budgets, Some(id), &store, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(world.collision().ready(id));
        assert!(world
            .collision()
            .sweep_sphere(DVec3::new(0.5, 20., 0.5), DVec3::new(0.5, -2., 0.5), 0.1, &mut Default::default())
            .is_none());
        assert!(world.set_height_samples(&[(0, 0, 8.)]).is_err());
        assert_eq!(world.dirty_count(), 1);
        drop(world);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir_all(store_root).unwrap();
    }
}
