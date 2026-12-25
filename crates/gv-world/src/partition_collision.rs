//! Engine-owned static collision for streamed terrain partitions.
#[cfg(feature = "async-collision")]
#[path = "partition_collision_async.rs"]
mod asynchronous;
#[cfg(feature = "async-collision")]
pub use asynchronous::{AsyncCollisionUpdates, AsyncPartitionCollision, DEFAULT_ASYNC_COLLISION_MEMORY_BUDGET_BYTES};

use crate::partition_terrain::{PartitionTerrain, TerrainChanges};
use glam::{DVec3, Vec3};
use gv_physics::{
    sphere_motion::{SphereMotion, SphereQueries},
    static_scene::StaticMeshScene,
    triangle_mesh::{MeshQueryScratch, MeshSweepHit, SphereContact, TriangleMesh},
};
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

#[derive(Debug, Default)]
pub struct CollisionUpdates {
    pub installed: usize,
    pub failed: usize,
    pub pending: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WorldClosestPoint {
    pub region: RegionId,
    pub point: DVec3,
    pub distance: f32,
    pub triangle: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WorldRayHit {
    pub region: RegionId,
    pub distance: f32,
    pub point: DVec3,
    pub normal: Vec3,
}

fn region_from_mesh(id: u64) -> RegionId {
    RegionId(IVec2Compat { x: (id >> 32) as u32 as i32, y: id as u32 as i32 })
}

#[derive(Debug, Clone, Copy)]
pub struct WorldSweepHit {
    pub region: RegionId,
    pub fraction: f32,
    pub point: DVec3,
    pub normal: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct WorldSphereMove {
    pub position: DVec3,
    pub remaining: Vec3,
    pub last_normal: Option<Vec3>,
    pub recovered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldMotionError {
    InvalidInput,
    CollisionNotReady,
}

/// Keeps collision geometry in a fixed floating-origin frame.
/// Empty regions are ready and have no mesh in the scene.
pub struct PartitionCollision {
    origin: DVec3,
    scene: StaticMeshScene,
    installed: BTreeSet<(i32, i32)>,
    meshes: BTreeSet<(i32, i32)>,
    pending: BTreeSet<(i32, i32)>,
    pending_order: Vec<(i32, i32)>,
    upserts: Vec<(u64, TriangleMesh)>,
    removals: Vec<u64>,
    cursor: Option<(i32, i32)>,
    readiness_revision: u64,
}

// Slides and recovery can leave the original segment.
struct ReadyQueries<'a> {
    collision: &'a PartitionCollision,
    terrain: &'a PartitionTerrain,
    blocked: std::cell::Cell<bool>,
}

impl SphereQueries for ReadyQueries<'_> {
    fn contact(&self, center: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<SphereContact> {
        let world = self.collision.origin + center.as_dvec3();
        if !self.collision.segment_ready(self.terrain, world, world, f64::from(radius)) {
            self.blocked.set(true);
            return None;
        }
        self.collision.scene.sphere_contact(center, radius, scratch).map(|hit| hit.contact)
    }

    fn sweep(&self, start: Vec3, end: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
        let origin = self.collision.origin;
        if !self.collision.segment_ready(
            self.terrain,
            origin + start.as_dvec3(),
            origin + end.as_dvec3(),
            f64::from(radius),
        ) {
            self.blocked.set(true);
            return None;
        }
        self.collision.scene.sweep_sphere(start, end, radius, scratch).map(|hit| hit.hit)
    }
}

fn key(id: RegionId) -> (i32, i32) {
    (id.0.x, id.0.y)
}

fn mesh_id((x, z): (i32, i32)) -> u64 {
    (u64::from(x as u32) << 32) | u64::from(z as u32)
}

fn cook(region: &TerrainRegion, origin: DVec3) -> Result<Option<TriangleMesh>, &'static str> {
    let (anchor, indices) = gv_terrain::collision::build_triangles_with_limit(
        region,
        gv_physics::triangle_mesh::MAX_TRIANGLE_MESH_TRIANGLES,
    )
    .ok_or("invalid or oversized terrain collision")?;
    if indices.is_empty() {
        return Ok(None);
    }
    let offset = anchor - origin;
    let width = region.resolution.x as usize;
    TriangleMesh::from_triangles(
        region.heights.iter().enumerate().map(|(index, &height)| {
            let x = (index % width) as f32;
            let z = (index / width) as f32;
            (DVec3::new(f64::from(x), f64::from(height), f64::from(z)) + offset).as_vec3()
        }),
        indices,
    )
    .map(Some)
}

impl PartitionCollision {
    pub fn new(origin: DVec3) -> Option<Self> {
        origin.is_finite().then(|| Self {
            origin,
            scene: StaticMeshScene::default(),
            installed: BTreeSet::new(),
            meshes: BTreeSet::new(),
            pending: BTreeSet::new(),
            pending_order: Vec::new(),
            upserts: Vec::new(),
            removals: Vec::new(),
            cursor: None,
            readiness_revision: 0,
        })
    }

    pub fn origin(&self) -> DVec3 {
        self.origin
    }

    /// Signature of collision geometry and readiness for cached queries.
    pub(crate) fn query_signature(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        self.origin.to_array().map(f64::to_bits).hash(&mut hash);
        self.scene.revision().hash(&mut hash);
        self.readiness_revision.hash(&mut hash);
        hash.finish()
    }

    pub fn scene(&self) -> &StaticMeshScene {
        &self.scene
    }

    /// Static mesh, broad-phase and reusable update storage plus region-key
    /// payloads. BTreeSet node overhead, allocator bookkeeping and pending job
    /// output are excluded.
    pub fn memory_bytes(&self) -> usize {
        let key_bytes = std::mem::size_of::<(i32, i32)>();
        self.scene
            .memory_bytes()
            .saturating_add(self.installed.len().saturating_mul(key_bytes))
            .saturating_add(self.meshes.len().saturating_mul(key_bytes))
            .saturating_add(self.pending.len().saturating_mul(key_bytes))
            .saturating_add(self.pending_order.capacity().saturating_mul(key_bytes))
            .saturating_add(self.upserts.capacity().saturating_mul(std::mem::size_of::<(u64, TriangleMesh)>()))
            .saturating_add(self.removals.capacity().saturating_mul(std::mem::size_of::<u64>()))
    }

    /// Check a swept sphere against ready collision. Returns None for invalid
    /// or unavailable regions, and false for initial overlap or an impact.
    pub fn sphere_path_clear(
        &self,
        terrain: &PartitionTerrain,
        from: DVec3,
        to: DVec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<bool> {
        if !radius.is_finite() || radius <= 0. || !self.segment_ready(terrain, from, to, f64::from(radius)) {
            return None;
        }
        let start = (from - self.origin).as_vec3();
        let end = (to - self.origin).as_vec3();
        if !start.is_finite() || !end.is_finite() {
            return None;
        }
        if self.scene.sphere_contact(start, radius, scratch).is_some() {
            return Some(false);
        }
        Some(start == end || self.scene.sweep_sphere(start, end, radius, scratch).is_none())
    }

    /// Test a world-space sight segment. Returns None when any crossed
    /// collision region is unavailable or the query cannot be represented.
    pub fn line_of_sight(
        &self,
        terrain: &PartitionTerrain,
        from: DVec3,
        to: DVec3,
        scratch: &mut MeshQueryScratch,
    ) -> Option<bool> {
        if !(from - self.origin).as_vec3().is_finite()
            || !(to - self.origin).as_vec3().is_finite()
            || !self.segment_ready(terrain, from, to, 0.)
        {
            return None;
        }
        let delta = to - from;
        let distance = delta.x.hypot(delta.y).hypot(delta.z);
        if !distance.is_finite() || distance > f64::from(f32::MAX) {
            return None;
        }
        if distance == 0. {
            return Some(true);
        }
        Some(self.raycast(from, delta, distance as f32, scratch).is_none())
    }

    /// Find the nearest ready collision surface in world coordinates.
    pub fn closest_point(
        &self,
        position: DVec3,
        max_distance: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<WorldClosestPoint> {
        let local = (position - self.origin).as_vec3();
        if !position.is_finite() || !local.is_finite() {
            return None;
        }
        let hit =
            self.scene.closest_point_filtered(local, max_distance, scratch, |id| self.ready(region_from_mesh(id)))?;
        let point = self.origin + hit.point.point.as_dvec3();
        point.is_finite().then_some(WorldClosestPoint {
            region: region_from_mesh(hit.mesh),
            point,
            distance: hit.point.distance,
            triangle: hit.point.triangle,
        })
    }

    /// Raycast against ready collision regions in world coordinates.
    /// Pending edits and unloaded regions are skipped.
    pub fn raycast(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<WorldRayHit> {
        if !origin.is_finite() || !direction.is_finite() || !max_distance.is_finite() || max_distance < 0. {
            return None;
        }
        let scale = direction.abs().max_element();
        if scale == 0. {
            return None;
        }
        let scaled = DVec3::new(direction.x / scale, direction.y / scale, direction.z / scale);
        let direction = (scaled / scaled.length()).as_vec3();
        let local = (origin - self.origin).as_vec3();
        if !local.is_finite() {
            return None;
        }
        let ray = gv_physics::Ray { origin: local, direction, max_distance };
        let hit = self.scene.raycast_filtered(ray, scratch, |id| self.ready(region_from_mesh(id)))?;
        let point = origin + direction.as_dvec3() * f64::from(hit.hit.distance);
        point.is_finite().then_some(WorldRayHit {
            region: region_from_mesh(hit.mesh),
            distance: hit.hit.distance,
            point,
            normal: hit.hit.normal,
        })
    }

    /// Sweep in world coordinates. Missing collision regions are skipped.
    /// Check readiness separately before allowing movement into streamed areas.
    pub fn sweep_sphere(
        &self,
        start: DVec3,
        end: DVec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<WorldSweepHit> {
        if !start.is_finite() || !end.is_finite() {
            return None;
        }
        let start = (start - self.origin).as_vec3();
        let end = (end - self.origin).as_vec3();
        let result = self.scene.sweep_sphere(start, end, radius, scratch)?;
        let x = (result.mesh >> 32) as u32 as i32;
        let z = result.mesh as u32 as i32;
        Some(WorldSweepHit {
            region: RegionId(IVec2Compat { x, y: z }),
            fraction: result.hit.fraction,
            point: self.origin + result.hit.point.as_dvec3(),
            normal: result.hit.normal,
        })
    }

    pub fn ready(&self, id: RegionId) -> bool {
        self.installed.contains(&key(id)) && !self.pending.contains(&key(id))
    }

    /// Rebuild resident collision in a new local frame. The old scene remains
    /// active if any region cannot be rebuilt. This operation is synchronous.
    pub fn rebase(&mut self, terrain: &PartitionTerrain, origin: DVec3) -> Result<(), &'static str> {
        if !origin.is_finite() {
            return Err("invalid collision origin");
        }
        if origin == self.origin {
            return Ok(());
        }
        let mut upserts = Vec::new();
        upserts.try_reserve_exact(self.installed.len()).map_err(|_| "collision rebase allocation failed")?;
        let mut meshes = BTreeSet::new();
        for &(x, z) in &self.installed {
            let region = terrain.region(RegionId(IVec2Compat { x, y: z })).ok_or("missing terrain region")?;
            if let Some(mesh) = cook(region, origin)? {
                meshes.insert((x, z));
                upserts.push((mesh_id((x, z)), mesh));
            }
        }
        let mut removals = Vec::new();
        let removal_count = self.meshes.difference(&meshes).count();
        removals.try_reserve_exact(removal_count).map_err(|_| "collision rebase allocation failed")?;
        removals.extend(self.meshes.difference(&meshes).copied().map(mesh_id));
        self.scene.update(upserts, &removals)?;
        self.origin = origin;
        self.meshes = meshes;
        Ok(())
    }

    /// Move a sphere in world coordinates. The swept area and recovery margin
    /// must have collision installed before movement can proceed.
    pub fn move_sphere(
        &self,
        terrain: &PartitionTerrain,
        motion: SphereMotion,
        start: DVec3,
        displacement: Vec3,
        scratch: &mut MeshQueryScratch,
    ) -> Result<WorldSphereMove, WorldMotionError> {
        if !start.is_finite() || !displacement.is_finite() || !motion.is_valid() {
            return Err(WorldMotionError::InvalidInput);
        }
        let end = start + displacement.as_dvec3();
        let margin = f64::from(motion.radius) + f64::from(motion.max_recovery) + f64::from(motion.skin);
        if !end.is_finite() {
            return Err(WorldMotionError::InvalidInput);
        }
        if !self.segment_ready(terrain, start, end, margin) {
            return Err(WorldMotionError::CollisionNotReady);
        }
        let local = (start - self.origin).as_vec3();
        let queries = ReadyQueries { collision: self, terrain, blocked: std::cell::Cell::new(false) };
        let result =
            motion.move_on_mesh(&queries, local, displacement, scratch).ok_or(WorldMotionError::InvalidInput)?;
        if queries.blocked.get() {
            return Err(WorldMotionError::CollisionNotReady);
        }
        Ok(WorldSphereMove {
            position: self.origin + result.position.as_dvec3(),
            remaining: result.remaining,
            last_normal: result.last_normal,
            recovered: result.recovered,
        })
    }

    /// Conservatively require collision in every region covered by the
    /// horizontal swept bounds. Oversized or invalid queries return false.
    pub fn segment_ready(&self, terrain: &PartitionTerrain, start: DVec3, end: DVec3, radius: f64) -> bool {
        if !start.is_finite() || !end.is_finite() || !radius.is_finite() || radius < 0. {
            return false;
        }
        let span = f64::from(terrain.side() - 1);
        let min = start.min(end) - DVec3::splat(radius);
        let max = start.max(end) + DVec3::splat(radius);
        let coords = [min.x / span, min.z / span, max.x / span, max.z / span];
        if coords.iter().any(|v| !v.is_finite() || v.floor() < f64::from(i32::MIN) || v.floor() > f64::from(i32::MAX)) {
            return false;
        }
        let [x0, z0, x1, z1] = coords.map(|v| v.floor() as i32);
        let width = i64::from(x1) - i64::from(x0) + 1;
        let height = i64::from(z1) - i64::from(z0) + 1;
        if width.checked_mul(height).is_none_or(|count| count > 4096) {
            return false;
        }
        (x0..=x1).all(|x| (z0..=z1).all(|z| self.ready(RegionId(IVec2Compat { x, y: z }))))
    }

    /// Release unloaded regions immediately and queue changed regions.
    /// A failed replacement retains the previous collision until a retry succeeds.
    pub fn update(
        &mut self,
        terrain: &PartitionTerrain,
        changes: &TerrainChanges,
        edited: &[RegionId],
        budget: usize,
    ) -> CollisionUpdates {
        self.update_with_time_budget(terrain, changes, edited, budget, None)
    }

    /// Limit when another mesh cook may start. A single cook and the final
    /// scene index rebuild can exceed the limit. Unfinished regions stay queued.
    pub fn update_with_time_budget(
        &mut self,
        terrain: &PartitionTerrain,
        changes: &TerrainChanges,
        edited: &[RegionId],
        budget: usize,
        time_budget: Option<Duration>,
    ) -> CollisionUpdates {
        let removals = &mut self.removals;
        removals.clear();
        let mut readiness_changed = false;
        for id in changes.released.iter().copied().map(key) {
            readiness_changed |= self.pending.remove(&id);
            readiness_changed |= self.installed.remove(&id);
            if self.meshes.remove(&id) {
                removals.push(mesh_id(id));
            }
        }
        for id in changes.activated.iter().chain(edited).copied().map(key) {
            readiness_changed |= self.pending.insert(id);
        }
        self.pending_order.clear();
        if let Some(cursor) = self.cursor {
            use std::ops::Bound::{Excluded, Included, Unbounded};
            self.pending_order.extend(
                self.pending
                    .range((Excluded(cursor), Unbounded))
                    .chain(self.pending.range((Unbounded, Included(cursor))))
                    .copied()
                    .take(budget),
            );
        } else {
            self.pending_order.extend(self.pending.iter().copied().take(budget));
        }
        let mut report = CollisionUpdates::default();
        let upserts = &mut self.upserts;
        let started = Instant::now();
        for id @ (x, z) in self.pending_order.iter().copied().take(budget) {
            if time_budget.is_some_and(|limit| started.elapsed() >= limit) {
                break;
            }
            self.cursor = Some(id);
            let region_id = RegionId(IVec2Compat { x, y: z });
            let Some(region) = terrain.region(region_id) else {
                readiness_changed |= self.pending.remove(&id);
                readiness_changed |= self.installed.remove(&id);
                if self.meshes.remove(&id) {
                    removals.push(mesh_id(id));
                }
                continue;
            };
            match cook(region, self.origin) {
                Ok(Some(mesh)) => {
                    upserts.push((mesh_id(id), mesh));
                    self.meshes.insert(id);
                }
                Ok(None) => {
                    if self.meshes.remove(&id) {
                        removals.push(mesh_id(id));
                    }
                }
                Err(_) => {
                    report.failed += 1;
                    continue;
                }
            }
            readiness_changed |= self.pending.remove(&id);
            readiness_changed |= self.installed.insert(id);
            report.installed += 1;
        }
        upserts.sort_unstable_by_key(|(id, _)| *id);
        removals.retain(|removed| upserts.binary_search_by_key(removed, |(id, _)| *id).is_err());
        self.scene.update_drain(upserts, removals).expect("unique collision updates");
        if readiness_changed {
            self.readiness_revision = self.readiness_revision.wrapping_add(1);
        }
        self.pending_order.clear();
        report.pending = self.pending.len();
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
    use glam::{DVec2, UVec2};
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    #[test]
    fn streamed_collision_respects_budget_holes_and_origin() {
        let id = RegionId(IVec2Compat { x: 100_000, y: -2 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        region.heights.fill(3.);
        let path = std::env::temp_dir().join(format!("gv-static-{}.pack", uuid_name()));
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
        let origin = DVec3::new(200_000., 1., -4.);
        let mut collision = PartitionCollision::new(origin).unwrap();
        assert_eq!(collision.update(&terrain, &changes, &[], 0).pending, 1);
        assert_eq!(
            collision
                .update_with_time_budget(&terrain, &TerrainChanges::default(), &[], 1, Some(Duration::ZERO))
                .pending,
            1
        );
        let pending_order_capacity = collision.pending_order.capacity();
        assert!(pending_order_capacity >= 1);
        assert!(collision.memory_bytes() >= pending_order_capacity * std::mem::size_of::<(i32, i32)>());
        assert_eq!(collision.pending_order.capacity(), pending_order_capacity);
        assert!(!collision.ready(id));
        assert_eq!(collision.update(&terrain, &TerrainChanges::default(), &[], 1).installed, 1);
        assert_eq!(collision.pending_order.capacity(), pending_order_capacity);
        assert!(collision.ready(id));
        let ray_hit = collision.raycast(DVec3::new(200_001., 5., -3.), -DVec3::Y, 4., &mut Default::default()).unwrap();
        assert_eq!(ray_hit.region, id);
        assert!((ray_hit.point.y - 3.).abs() < 1e-5);
        let closest = collision.closest_point(DVec3::new(200_001., 5., -3.), 4., &mut Default::default()).unwrap();
        assert_eq!(closest.region, id);
        assert!((closest.point.y - 3.).abs() < 1e-5);
        assert_eq!(collision.update(&terrain, &TerrainChanges::default(), &[id], 0).pending, 1);
        assert!(collision.raycast(DVec3::new(200_001., 5., -3.), -DVec3::Y, 4., &mut Default::default()).is_none());
        assert!(collision.closest_point(DVec3::new(200_001., 5., -3.), 4., &mut Default::default()).is_none());
        assert_eq!(collision.update(&terrain, &TerrainChanges::default(), &[], 1).installed, 1);
        assert_eq!(
            collision.line_of_sight(
                &terrain,
                DVec3::new(200_001., 5., -3.),
                DVec3::new(200_001., 4., -3.),
                &mut Default::default()
            ),
            Some(true)
        );
        assert_eq!(
            collision.line_of_sight(
                &terrain,
                DVec3::new(200_001., 5., -3.),
                DVec3::new(200_001., 1., -3.),
                &mut Default::default()
            ),
            Some(false)
        );
        assert_eq!(
            collision.line_of_sight(
                &terrain,
                DVec3::new(200_001., 5., -3.),
                DVec3::new(200_005., 5., -3.),
                &mut Default::default()
            ),
            None
        );
        #[cfg(feature = "navigation")]
        {
            let mut follower = crate::navigation_agent::PathFollower::default();
            assert!(follower.set_path(&[
                DVec3::new(200_000.25, 3., -3.),
                DVec3::new(200_001., 3., -3.),
                DVec3::new(200_001.75, 3., -3.),
            ]));
            assert!(follower
                .simplify_on_partition_collision(&terrain, &collision, 0.25, 8, &mut Default::default())
                .is_some());
            assert!(follower.set_path(&[
                DVec3::new(200_000.25, 3.5, -3.),
                DVec3::new(200_001., 3.5, -3.),
                DVec3::new(200_001.75, 3.5, -3.),
            ]));
            assert!(follower
                .simplify_on_partition_sphere(&terrain, &collision, 0.25, 0.05, 8, &mut Default::default())
                .is_some());
        }
        assert_eq!(
            collision.sphere_path_clear(
                &terrain,
                DVec3::new(200_001., 5., -3.),
                DVec3::new(200_001., 4., -3.),
                0.25,
                &mut Default::default()
            ),
            Some(true)
        );
        assert_eq!(
            collision.sphere_path_clear(
                &terrain,
                DVec3::new(200_001., 5., -3.),
                DVec3::new(200_001., 1., -3.),
                0.25,
                &mut Default::default()
            ),
            Some(false)
        );
        assert_eq!(
            collision.sphere_path_clear(
                &terrain,
                DVec3::new(200_001., 3.1, -3.),
                DVec3::new(200_001., 4., -3.),
                0.25,
                &mut Default::default()
            ),
            Some(false)
        );
        assert_eq!(
            collision.sphere_path_clear(
                &terrain,
                DVec3::new(200_001., 5., -3.),
                DVec3::new(200_005., 5., -3.),
                0.25,
                &mut Default::default()
            ),
            None
        );
        let mut follower = crate::navigation_agent::PathFollower::default();
        let start = DVec3::new(200_000.25, 3.5, -3.);
        assert!(follower.set_path(&[DVec3::new(200_001.75, 3.5, -3.)]));
        let (position, status, _) = follower
            .advance_on_partition_sphere(&terrain, &collision, start, 1., 0.5, 0.25, 0.05, 4, &mut Default::default())
            .unwrap();
        assert_eq!(status, crate::navigation_agent::FollowStatus::Moving);
        assert_eq!(position.x, 200_000.75);
        assert!(follower.set_path(&[DVec3::new(200_001., 1., -3.)]));
        let (_, status, _) = follower
            .advance_on_partition_sphere(&terrain, &collision, start, 10., 1., 0.25, 0.05, 4, &mut Default::default())
            .unwrap();
        assert_eq!(status, crate::navigation_agent::FollowStatus::Blocked);
        let queries = ReadyQueries { collision: &collision, terrain: &terrain, blocked: std::cell::Cell::new(false) };
        assert!(queries.sweep(Vec3::new(1., 3., 1.), Vec3::new(5., 3., 1.), 0.25, &mut Default::default()).is_none());
        assert!(queries.blocked.get());
        assert!(collision.segment_ready(&terrain, DVec3::new(200_001., 4., -3.), DVec3::new(200_001., 1., -3.), 0.1));
        assert!(!collision.segment_ready(&terrain, DVec3::new(200_001., 4., -3.), DVec3::new(200_005., 1., -3.), 0.1));
        assert!(!collision.segment_ready(&terrain, DVec3::ZERO, DVec3::splat(f64::MAX), 1.));
        let hit = collision
            .scene()
            .sweep_sphere(Vec3::new(1., 4., 1.), Vec3::new(1., 0., 1.), 0.5, &mut Default::default())
            .unwrap();
        assert!((hit.hit.fraction - 0.375).abs() < 1e-6);
        assert!(collision.rebase(&terrain, DVec3::splat(f64::NAN)).is_err());
        assert_eq!(collision.origin(), origin);
        collision.rebase(&terrain, origin + DVec3::X * 10.).unwrap();
        let rebased = collision
            .scene()
            .sweep_sphere(Vec3::new(-9., 4., 1.), Vec3::new(-9., 0., 1.), 0.5, &mut Default::default())
            .unwrap();
        assert!((rebased.hit.fraction - hit.hit.fraction).abs() < 1e-6);
        let world_hit = collision
            .sweep_sphere(DVec3::new(200_001., 5., -3.), DVec3::new(200_001., 1., -3.), 0.5, &mut Default::default())
            .unwrap();
        assert_eq!(world_hit.region, id);
        assert!((world_hit.fraction - 0.375).abs() < 1e-6);
        assert!((world_hit.point.y - 3.).abs() < 1e-5);
        let motion = SphereMotion { radius: 0.25, skin: 0.01, max_recovery: 0.1, iterations: 4 };
        let moved = collision
            .move_sphere(&terrain, motion, DVec3::new(200_001., 4., -3.), -Vec3::Y * 2., &mut Default::default())
            .unwrap();
        assert!(moved.recovered && moved.position.y >= 3.25);
        assert_eq!(
            collision
                .move_sphere(&terrain, motion, DVec3::new(200_001., 4., -3.), Vec3::X * 5., &mut Default::default())
                .unwrap_err(),
            WorldMotionError::CollisionNotReady
        );
        let mut holes = region;
        holes.holes.fill(true);
        assert!(cook(&holes, origin).unwrap().is_none());
        stream.update(&[], 2, 2).unwrap();
        let changes = terrain.sync(&stream, 0);
        collision.update(&terrain, &changes, &[], 0);
        assert!(!collision.ready(id));
        assert!(collision.scene().sphere_contact(Vec3::new(1., 2., 1.), 1., &mut Default::default()).is_none());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_scratch_only_copies_the_frame_budget() {
        let terrain = PartitionTerrain::new(3).unwrap();
        let mut collision = PartitionCollision::new(DVec3::ZERO).unwrap();
        collision.pending.extend((0..4096).map(|x| (x, 0)));

        let report = collision.update(&terrain, &TerrainChanges::default(), &[], 1);

        assert_eq!(report.pending, 4095);
        assert!(collision.pending_order.capacity() < 64);
        assert!(collision.memory_bytes() >= collision.pending_order.capacity() * std::mem::size_of::<(i32, i32)>());
    }

    fn uuid_name() -> u128 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    }
}
