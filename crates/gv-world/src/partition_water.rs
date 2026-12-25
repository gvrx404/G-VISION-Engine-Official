//! Resident water-flow tiles loaded from partition assets.
use crate::partition_stream::PartitionStream;
use glam::{DVec2, DVec3, UVec2};
use gv_terrain::{
    water::WaterMesh,
    water_flow::{FlowAxis, WaterFlow},
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::OnceLock;

const MAGIC: &[u8; 4] = b"GWF1";
const MAX_CELLS: usize = 1_000_000;

fn try_clone_asset_name(name: &str) -> Option<String> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).ok()?;
    copy.push_str(name);
    Some(copy)
}

pub struct WaterTile {
    pub corner: DVec2,
    pub flow: WaterFlow,
}

/// Encode a snapshot, including the current simulated depths.
pub fn encode(tile: &WaterTile) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    encode_into(tile, &mut bytes)?;
    Some(bytes)
}

/// Encode into reusable storage. Invalid input leaves the output unchanged.
pub fn encode_into(tile: &WaterTile, bytes: &mut Vec<u8>) -> Option<()> {
    if !tile.corner.is_finite() {
        return None;
    }
    let size = tile.flow.grid_size();
    let count = (size.x as usize).checked_mul(size.y as usize)?;
    if count > MAX_CELLS {
        return None;
    }
    let length = 36usize.checked_add(count.checked_mul(16)?)?;
    bytes.try_reserve(length.saturating_sub(bytes.len())).ok()?;
    bytes.clear();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&size.x.to_le_bytes());
    bytes.extend_from_slice(&size.y.to_le_bytes());
    for value in [tile.corner.x, tile.corner.y, tile.flow.cell_meters()] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for (&ground, &depth) in tile.flow.ground().iter().zip(tile.flow.depths()) {
        bytes.extend_from_slice(&ground.to_le_bytes());
        bytes.extend_from_slice(&depth.to_le_bytes());
    }
    Some(())
}

pub fn decode(bytes: &[u8]) -> Option<WaterTile> {
    if bytes.len() < 36 || &bytes[..4] != MAGIC {
        return None;
    }
    let u32_at = |offset: usize| Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?));
    let f64_at = |offset: usize| Some(f64::from_le_bytes(bytes.get(offset..offset + 8)?.try_into().ok()?));
    let size = UVec2::new(u32_at(4)?, u32_at(8)?);
    let count = (size.x as usize).checked_mul(size.y as usize)?;
    if size.min_element() < 2 || count > MAX_CELLS || bytes.len() != 36usize.checked_add(count.checked_mul(16)?)? {
        return None;
    }
    let corner = DVec2::new(f64_at(12)?, f64_at(20)?);
    if !corner.is_finite() {
        return None;
    }
    let cell = f64_at(28)?;
    let mut ground = Vec::new();
    ground.try_reserve_exact(count).ok()?;
    let mut depth = Vec::new();
    depth.try_reserve_exact(count).ok()?;
    for i in 0..count {
        ground.push(f64_at(36 + i * 16)?);
        depth.push(f64_at(44 + i * 16)?);
    }
    Some(WaterTile { corner, flow: WaterFlow::new(size, cell, ground, depth)? })
}

#[derive(Default)]
pub struct WaterChanges {
    pub activated: Vec<String>,
    pub released: Vec<String>,
    pub rejected: Vec<String>,
}

/// Snapshot storage keyed by partition asset name. A successful save must retain
/// the bytes until they are replaced or explicitly removed by the owner.
pub trait WaterSnapshotStore {
    type Error;
    fn load(&mut self, name: &str) -> Result<Option<Vec<u8>>, Self::Error>;
    fn save(&mut self, name: &str, bytes: &[u8]) -> Result<(), Self::Error>;
}

#[derive(Debug)]
pub enum WaterSyncError<E> {
    Store(E),
    InvalidSnapshot(String),
}

/// Owns simulations while their source assets are resident. Eviction discards
/// simulation changes unless the caller saves an encoded snapshot first.
#[derive(Default)]
pub struct PartitionWater {
    stream_id: Option<u64>,
    residency_revision: Option<u64>,
    active: BTreeMap<String, WaterTile>,
    rejected: HashSet<String>,
    pending_meshes: BTreeMap<String, u128>,
    mesh_revision: u128,
    tick_cursor: Option<String>,
    edges: Option<Vec<(String, String)>>,
    edge_cursor: usize,
    surface_index: OnceLock<Vec<SurfaceBounds>>,
}

struct SurfaceBounds {
    name: String,
    min: DVec2,
    max: DVec2,
    prefix_max_x: f64,
}

#[derive(Debug, Default)]
pub struct WaterTick {
    pub stepped: Vec<String>,
    pub failed: Vec<String>,
    /// Tiles whose depth data changed and may need a mesh update.
    pub changed: Vec<String>,
    pub changed_cells: usize,
    pub processed_cells: usize,
    pub deferred: Vec<String>,
    pub max_depth_change: f64,
    pub redistributed_volume: f64,
}

#[derive(Debug, Default)]
pub struct WaterExchangeTick {
    pub exchanged: Vec<(String, String)>,
    pub failed: Vec<(String, String)>,
    pub changed: Vec<String>,
    pub transferred_volume: f64,
}

/// Work limits for one fixed water simulation frame.
#[derive(Debug, Clone, Copy)]
pub struct WaterFrameBudget {
    pub max_tiles: usize,
    pub max_cells: usize,
    pub max_edges: usize,
}

/// Results from tile simulation followed by boundary exchange.
#[derive(Debug, Default)]
pub struct WaterFrame {
    pub tiles: WaterTick,
    pub edges: WaterExchangeTick,
}

impl PartitionWater {
    /// Save departing tiles and restore matching snapshots on activation.
    /// Store errors leave resident simulations unchanged. Earlier successful
    /// saves may remain in the store when a later operation fails.
    pub fn sync_with_store<S: WaterSnapshotStore>(
        &mut self,
        stream: &PartitionStream,
        budget: usize,
        store: &mut S,
    ) -> Result<WaterChanges, WaterSyncError<S::Error>> {
        let residency_changed =
            self.stream_id != Some(stream.id()) || self.residency_revision != Some(stream.residency_revision());
        let mut restored = BTreeMap::new();
        for (name, bytes) in stream
            .assets()
            .filter(|(name, bytes)| {
                bytes.starts_with(MAGIC) && !self.active.contains_key(*name) && !self.rejected.contains(*name)
            })
            .take(budget)
        {
            if let Some(snapshot) = store.load(name).map_err(WaterSyncError::Store)? {
                let original = decode(bytes).ok_or_else(|| WaterSyncError::InvalidSnapshot(name.to_owned()))?;
                let tile = decode(&snapshot).ok_or_else(|| WaterSyncError::InvalidSnapshot(name.to_owned()))?;
                if tile.corner != original.corner
                    || tile.flow.grid_size() != original.flow.grid_size()
                    || tile.flow.cell_meters() != original.flow.cell_meters()
                    || tile.flow.ground() != original.flow.ground()
                {
                    return Err(WaterSyncError::InvalidSnapshot(name.to_owned()));
                }
                restored.insert(name.to_owned(), tile);
            }
        }
        let mut snapshot = Vec::new();
        if residency_changed {
            for (name, tile) in &self.active {
                if stream.asset(name).is_none() {
                    encode_into(tile, &mut snapshot).ok_or_else(|| WaterSyncError::InvalidSnapshot(name.clone()))?;
                    store.save(name, &snapshot).map_err(WaterSyncError::Store)?;
                }
            }
        }
        let changes = self.sync(stream, budget);
        for name in &changes.activated {
            if let Some(tile) = restored.remove(name) {
                self.active.insert(name.clone(), tile);
            }
        }
        Ok(changes)
    }

    pub fn tile(&self, name: &str) -> Option<&WaterTile> {
        self.active.get(name)
    }

    pub fn tiles(&self) -> impl Iterator<Item = (&str, &WaterTile)> {
        self.active.iter().map(|(name, tile)| (name.as_str(), tile))
    }

    /// Release nonresident tiles immediately and decode at most `budget` assets.
    pub fn sync(&mut self, stream: &PartitionStream, budget: usize) -> WaterChanges {
        let asset_count = stream.resident_asset_count();
        let residency_revision = stream.residency_revision();
        let residency_changed =
            self.stream_id != Some(stream.id()) || self.residency_revision != Some(residency_revision);
        let mut changes = WaterChanges::default();
        let mut removed = Vec::new();
        if residency_changed && removed.try_reserve_exact(self.active.len()).is_err() {
            return changes;
        }
        if residency_changed {
            for name in self.active.keys().filter(|name| stream.asset(name.as_str()).is_none()) {
                let Some(copy) = try_clone_asset_name(name) else { return changes };
                removed.push(copy);
            }
        }
        let candidate_capacity = budget.min(asset_count);
        let mut staged = Vec::new();
        if staged.try_reserve_exact(candidate_capacity).is_err()
            || changes.released.try_reserve_exact(removed.len()).is_err()
            || changes.activated.try_reserve(candidate_capacity).is_err()
            || changes.rejected.try_reserve(candidate_capacity).is_err()
            || self.rejected.try_reserve(candidate_capacity).is_err()
        {
            return changes;
        }
        let mut attempts = 0;
        for (name, bytes) in stream.assets() {
            if attempts >= budget {
                break;
            }
            if !bytes.starts_with(MAGIC) || self.active.contains_key(name) || self.rejected.contains(name) {
                continue;
            }
            attempts += 1;
            let Some(key) = try_clone_asset_name(name) else { return changes };
            let Some(report_name) = try_clone_asset_name(name) else { return changes };
            staged.push((key, report_name, decode(bytes)));
        }
        for name in removed {
            self.active.remove(&name);
            changes.released.push(name);
        }
        for (key, report_name, tile) in staged {
            if let Some(tile) = tile {
                self.active.insert(key, tile);
                changes.activated.push(report_name);
            } else {
                self.rejected.insert(key);
                changes.rejected.push(report_name);
            }
        }
        if residency_changed {
            self.rejected.retain(|name| stream.asset(name).is_some());
            self.stream_id = Some(stream.id());
            self.residency_revision = Some(residency_revision);
        }
        for name in &changes.released {
            self.pending_meshes.remove(name);
        }
        for name in &changes.activated {
            self.mark_mesh_dirty(name);
        }
        if !changes.activated.is_empty() || !changes.released.is_empty() {
            self.edges = None;
            self.edge_cursor = 0;
            self.surface_index.take();
        }
        changes
    }

    /// Advance one resident tile. Invalid steps leave its depths unchanged.
    pub fn step(&mut self, name: &str, seconds: f64, rate: f64) -> Option<()> {
        self.step_with_stats(name, seconds, rate).map(|_| ())
    }

    /// Advance a tile and report its committed depth changes.
    pub fn step_with_stats(
        &mut self,
        name: &str,
        seconds: f64,
        rate: f64,
    ) -> Option<gv_terrain::water_flow::WaterStepStats> {
        let stats = self.active.get_mut(name)?.flow.step_with_stats(seconds, rate)?;
        if stats.changed_cells > 0 {
            self.mark_mesh_dirty(name);
        }
        Some(stats)
    }

    /// Run a fixed simulation frame with bounded tile, cell and edge work.
    /// Mesh updates from both stages remain pending until acknowledged.
    /// Deferred tiles receive no accumulated time.
    pub fn tick_frame(
        &mut self,
        seconds: f64,
        tile_rate: f64,
        exchange_rate: f64,
        budget: WaterFrameBudget,
    ) -> Option<WaterFrame> {
        // Validate both stages before changing any simulation state.
        let valid = |rate: f64| {
            seconds.is_finite()
                && rate.is_finite()
                && seconds >= 0.
                && rate >= 0.
                && (0. ..=0.25).contains(&(seconds * rate))
        };
        if !valid(tile_rate) || !valid(exchange_rate) {
            return None;
        }
        let tiles = self.tick_with_cell_budget(seconds, tile_rate, budget.max_tiles, budget.max_cells)?;
        let edges = self.tick_exchanges(seconds, exchange_rate, budget.max_edges)?;
        Some(WaterFrame { tiles, edges })
    }

    /// Advance at most `budget` resident tiles in round-robin name order.
    /// The caller supplies a fixed simulation timestep. Each selected tile
    /// advances once; skipped tiles receive no accumulated time.
    pub fn tick(&mut self, seconds: f64, rate: f64, budget: usize) -> Option<WaterTick> {
        self.tick_with_cell_budget(seconds, rate, budget, usize::MAX)
    }

    /// Bound both candidate tiles and simulated cells. Tiles that do not fit
    /// oversized tiles are skipped. A tile that fits a fresh budget gets
    /// priority on the next frame when the current budget is exhausted.
    pub fn tick_with_cell_budget(
        &mut self,
        seconds: f64,
        rate: f64,
        max_tiles: usize,
        max_cells: usize,
    ) -> Option<WaterTick> {
        let alpha = seconds * rate;
        if !seconds.is_finite() || !rate.is_finite() || seconds < 0. || rate < 0. || !(0. ..=0.25).contains(&alpha) {
            return None;
        }
        let count = max_tiles.min(self.active.len());
        let mut names = Vec::new();
        names.try_reserve_exact(count).ok()?;
        if let Some(cursor) = &self.tick_cursor {
            names.extend(
                self.active
                    .range::<str, _>((Excluded(cursor.as_str()), Unbounded))
                    .chain(self.active.range::<str, _>((Unbounded, Included(cursor.as_str()))))
                    .take(count)
                    .map(|(name, _)| name.as_str()),
            );
        } else {
            names.extend(self.active.keys().take(count).map(String::as_str));
        }
        let mut selected = Vec::new();
        selected.try_reserve_exact(count).ok()?;
        for name in names {
            selected.push((try_clone_asset_name(name)?, try_clone_asset_name(name)?, try_clone_asset_name(name)?));
        }
        let mut report = WaterTick::default();
        report.stepped.try_reserve_exact(count).ok()?;
        report.failed.try_reserve_exact(count).ok()?;
        report.changed.try_reserve_exact(count).ok()?;
        report.deferred.try_reserve_exact(count).ok()?;
        for (name, cursor, changed_name) in selected {
            let size = self.active[&name].flow.grid_size();
            let cells = (size.x as usize).checked_mul(size.y as usize)?;
            if cells > max_cells.saturating_sub(report.processed_cells) {
                if cells > max_cells {
                    self.tick_cursor = Some(cursor);
                    report.deferred.push(name);
                    continue;
                }
                report.deferred.push(name);
                break;
            }
            self.tick_cursor = Some(cursor);
            if let Some(stats) = self.step_with_stats(&name, seconds, rate) {
                if stats.changed_cells > 0 {
                    report.changed.push(changed_name);
                    report.changed_cells = report.changed_cells.saturating_add(stats.changed_cells);
                    report.max_depth_change = report.max_depth_change.max(stats.max_depth_change);
                    report.redistributed_volume += stats.redistributed_volume;
                }
                report.processed_cells = report.processed_cells.saturating_add(cells);
                report.stepped.push(name);
            } else {
                report.failed.push(name);
            }
        }
        Some(report)
    }

    fn mark_mesh_dirty(&mut self, name: &str) -> bool {
        self.mesh_revision = self.mesh_revision.checked_add(1).expect("water mesh revision exhausted");
        self.pending_meshes.insert(name.to_owned(), self.mesh_revision).is_none()
    }

    /// Resident tiles requiring a mesh upload. Changes accumulate across simulation steps.
    pub fn pending_mesh_updates(&self) -> impl Iterator<Item = &str> {
        self.pending_meshes.keys().map(String::as_str)
    }

    /// Capture this revision when starting an asynchronous mesh upload.
    pub fn pending_mesh_revision(&self, name: &str) -> Option<u128> {
        self.pending_meshes.get(name).copied()
    }

    /// Request a fresh upload for a resident tile, for example after recreating a renderer.
    pub fn request_mesh_update(&mut self, name: &str) -> bool {
        if !self.active.contains_key(name) {
            return false;
        }
        self.mark_mesh_dirty(name)
    }

    /// Acknowledge only the uploaded revision. Newer changes remain pending.
    pub fn acknowledge_mesh_revision(&mut self, name: &str, revision: u128) -> bool {
        if self.pending_mesh_revision(name) != Some(revision) {
            return false;
        }
        self.pending_meshes.remove(name).is_some()
    }

    /// Acknowledge a synchronous upload. Async uploads should use revision checks.
    pub fn acknowledge_mesh_update(&mut self, name: &str) -> bool {
        self.pending_meshes.remove(name).is_some()
    }

    pub fn mesh(&self, name: &str, origin: DVec3, min_depth: f64) -> Option<WaterMesh> {
        let tile = self.tile(name)?;
        tile.flow.mesh(tile.corner, origin, min_depth)
    }

    /// Update a resident tile's mesh in reusable storage.
    pub fn mesh_into(&self, name: &str, origin: DVec3, min_depth: f64, output: &mut WaterMesh) -> Option<()> {
        let tile = self.tile(name)?;
        tile.flow.mesh_into(tile.corner, origin, min_depth, output)
    }

    /// Sample a resident tile's rendered water surface in world XZ coordinates.
    pub fn surface_at(
        &self,
        name: &str,
        position: DVec2,
        min_depth: f64,
    ) -> Option<gv_terrain::water_flow::WaterSample> {
        let tile = self.tile(name)?;
        tile.flow.sample_surface(tile.corner, position, min_depth)
    }

    /// Find the highest rendered water surface at a world XZ position.
    /// Overlapping surfaces at the same height are resolved by tile name.
    /// A cached interval index narrows the candidate tiles by world X.
    pub fn surface_at_world(
        &self,
        position: DVec2,
        min_depth: f64,
    ) -> Option<(&str, gv_terrain::water_flow::WaterSample)> {
        if !position.is_finite() || !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        if self.surface_index.get().is_none() {
            let mut bounds = Vec::new();
            bounds.try_reserve_exact(self.active.len()).ok()?;
            for (name, tile) in &self.active {
                let size = tile.flow.grid_size().as_dvec2();
                bounds.push(SurfaceBounds {
                    name: try_clone_asset_name(name)?,
                    min: tile.corner,
                    max: tile.corner + size * tile.flow.cell_meters(),
                    prefix_max_x: f64::NEG_INFINITY,
                });
            }
            bounds.sort_by(|a, b| a.min.x.total_cmp(&b.min.x).then(a.name.cmp(&b.name)));
            let mut maximum = f64::NEG_INFINITY;
            for bound in &mut bounds {
                maximum = maximum.max(bound.max.x);
                bound.prefix_max_x = maximum;
            }
            let _ = self.surface_index.set(bounds);
        }
        let index = self.surface_index.get()?;
        let mut end = index.partition_point(|bound| bound.min.x <= position.x);
        let mut best: Option<(&str, gv_terrain::water_flow::WaterSample)> = None;
        while end > 0 {
            end -= 1;
            let bound = &index[end];
            if bound.prefix_max_x < position.x {
                break;
            }
            if position.x > bound.max.x || position.y < bound.min.y || position.y > bound.max.y {
                continue;
            }
            let name = self.active.get_key_value(&bound.name)?.0;
            let tile = &self.active[name];
            let Some(sample) = tile.flow.sample_surface(tile.corner, position, min_depth) else { continue };
            if best.as_ref().is_none_or(|(previous_name, previous)| {
                sample.height > previous.height || (sample.height == previous.height && name.as_str() < *previous_name)
            }) {
                best = Some((name.as_str(), sample));
            }
        }
        best
    }

    /// Sample resident water in input order using reusable output storage.
    /// Invalid positions yield None. An invalid depth threshold leaves output unchanged.
    pub fn surfaces_into<'a>(
        &'a self,
        positions: &[DVec2],
        min_depth: f64,
        output: &mut Vec<Option<(&'a str, gv_terrain::water_flow::WaterSample)>>,
    ) -> Option<usize> {
        if !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        output.try_reserve(positions.len()).ok()?;
        output.clear();
        let mut count = 0;
        for &position in positions {
            let sample = self.surface_at_world(position, min_depth);
            count += usize::from(sample.is_some());
            output.push(sample);
        }
        Some(count)
    }

    /// Water depth against the current resident terrain surface.
    /// Missing terrain, dry points and invalid inputs return None.
    pub fn depth_at_terrain(
        &self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        position: DVec2,
        min_depth: f64,
    ) -> Option<f64> {
        let ground = terrain.height_at(position.x, position.y)?;
        let (_, water) = self.surface_at_world(position, min_depth)?;
        let depth = water.height - ground;
        (depth.is_finite() && depth > min_depth).then_some(depth)
    }

    /// Query water depths against resident terrain in input order.
    /// Invalid thresholds leave output unchanged. Missing terrain yields None.
    pub fn depths_at_terrain_into(
        &self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        positions: &[DVec2],
        min_depth: f64,
        output: &mut Vec<Option<f64>>,
    ) -> Option<usize> {
        if !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        output.try_reserve(positions.len()).ok()?;
        output.clear();
        let mut wet = 0;
        for &position in positions {
            let depth = self.depth_at_terrain(terrain, position, min_depth);
            wet += usize::from(depth.is_some());
            output.push(depth);
        }
        Some(wet)
    }

    /// Build a terrain-aligned mask from the highest resident wet surface.
    pub fn terrain_mask(
        &self,
        region: &gv_terrain::TerrainRegion,
        full_depth: f64,
        min_depth: f64,
    ) -> Option<gv_terrain::water_mask::WaterMask> {
        if !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        gv_terrain::water_mask::build(region, full_depth, |position| {
            self.surface_at_world(position, min_depth).map(|(_, sample)| sample.height)
        })
    }

    /// Compute a region-local shoreline distance field from resident water.
    /// Distances saturate at the requested limit at region boundaries.
    pub fn shoreline_field(
        &self,
        region: &gv_terrain::TerrainRegion,
        max_distance: f64,
        min_depth: f64,
    ) -> Option<gv_terrain::shore_field::ShoreField> {
        let mask = self.terrain_mask(region, 1., min_depth)?;
        let mut wet = Vec::new();
        wet.try_reserve_exact(mask.depths.len()).ok()?;
        wet.extend(mask.depths.iter().map(|&depth| depth > 0.));
        gv_terrain::shore_field::ShoreField::build(region.resolution, &wet, 1., max_distance)
    }

    /// Evaluate buoyancy against resident water. Body coordinates are relative
    /// to `origin`; water heights remain in world coordinates. Fluid velocity
    /// is supplied by the caller in meters per second.
    #[allow(clippy::too_many_arguments)]
    pub fn buoyancy(
        &self,
        origin: DVec3,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        center_of_mass: glam::Vec3,
        rotation: glam::Quat,
        linear_velocity: glam::Vec3,
        angular_velocity: glam::Vec3,
        config: gv_physics::buoyancy::BuoyancyConfig,
        min_depth: f64,
        fluid_velocity: glam::Vec3,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !fluid_velocity.is_finite() {
            return None;
        }
        self.buoyancy_with_current(
            origin,
            pontoons,
            center_of_mass,
            rotation,
            linear_velocity,
            angular_velocity,
            config,
            min_depth,
            |_| fluid_velocity,
        )
    }

    /// Evaluate buoyancy with a world-space current sampled at each pontoon.
    #[allow(clippy::too_many_arguments)]
    pub fn buoyancy_with_current(
        &self,
        origin: DVec3,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        center_of_mass: glam::Vec3,
        rotation: glam::Quat,
        linear_velocity: glam::Vec3,
        angular_velocity: glam::Vec3,
        config: gv_physics::buoyancy::BuoyancyConfig,
        min_depth: f64,
        current: impl Fn(DVec2) -> glam::Vec3,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !origin.is_finite() || !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        gv_physics::buoyancy::evaluate(
            pontoons,
            center_of_mass,
            rotation,
            linear_velocity,
            angular_velocity,
            config,
            |x, z| self.fluid_sample(origin, min_depth, x, z, &current),
        )
    }

    fn fluid_sample(
        &self,
        origin: DVec3,
        min_depth: f64,
        x: f32,
        z: f32,
        current: &impl Fn(DVec2) -> glam::Vec3,
    ) -> Option<gv_physics::buoyancy::FluidSample> {
        let position = DVec2::new(origin.x + f64::from(x), origin.z + f64::from(z));
        let (_, sample) = self.surface_at_world(position, min_depth)?;
        Some(gv_physics::buoyancy::FluidSample {
            height: (sample.height - origin.y) as f32,
            velocity: current(position),
        })
    }

    /// Apply streamed-water buoyancy to a Jolt body before the physics step.
    /// Jolt coordinates are relative to `origin`. Call once per step per body.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_buoyancy(
        &self,
        physics: &mut gv_jolt::Physics,
        body: gv_jolt::RigidBody,
        origin: DVec3,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        min_depth: f64,
        fluid_velocity: glam::Vec3,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !fluid_velocity.is_finite() {
            return None;
        }
        self.apply_buoyancy_with_current(physics, body, origin, pontoons, config, min_depth, |_| fluid_velocity)
    }

    /// Apply buoyancy with a world-space current sampled separately at each
    /// pontoon. The current callback returns velocity in meters per second.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_buoyancy_with_current(
        &self,
        physics: &mut gv_jolt::Physics,
        body: gv_jolt::RigidBody,
        origin: DVec3,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        min_depth: f64,
        current: impl Fn(DVec2) -> glam::Vec3,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !origin.is_finite() || !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        physics.apply_buoyancy(body, pontoons, config, |x, z| self.fluid_sample(origin, min_depth, x, z, &current))
    }

    fn build_edges(&self) -> Option<Vec<(String, String)>> {
        let key = |p: DVec2| {
            let bits = |v: f64| if v == 0. { 0 } else { v.to_bits() };
            (bits(p.x), bits(p.y))
        };
        // Ambiguous corners cannot identify a unique neighbor.
        let mut corners = HashMap::new();
        corners.try_reserve(self.active.len()).ok()?;
        for (name, tile) in &self.active {
            corners.entry(key(tile.corner)).and_modify(|v| *v = None).or_insert(Some(name.as_str()));
        }
        let mut edges = Vec::new();
        edges.try_reserve_exact(self.active.len().checked_mul(2)?).ok()?;
        for (name, tile) in &self.active {
            if corners.get(&key(tile.corner)).is_some_and(Option::is_none) {
                continue;
            }
            let size = tile.flow.grid_size();
            let cell = tile.flow.cell_meters();
            let end = tile.corner + DVec2::new(f64::from(size.x), f64::from(size.y)) * cell;
            for (corner, x_axis) in
                [(DVec2::new(end.x, tile.corner.y), true), (DVec2::new(tile.corner.x, end.y), false)]
            {
                let Some(Some(neighbor)) = corners.get(&key(corner)) else { continue };
                let other = &self.active[*neighbor];
                let other_size = other.flow.grid_size();
                if *neighbor != name
                    && other.flow.cell_meters() == cell
                    && if x_axis { size.y == other_size.y } else { size.x == other_size.x }
                {
                    edges.push((name.clone(), (*neighbor).to_owned()));
                }
            }
        }
        edges.sort();
        Some(edges)
    }

    /// Exchange across up to `budget` aligned edges in deterministic round-robin
    /// order. Call after tile ticks. Neighbor discovery is cached until residency changes.
    pub fn tick_exchanges(&mut self, seconds: f64, rate: f64, budget: usize) -> Option<WaterExchangeTick> {
        let alpha = seconds * rate;
        if !seconds.is_finite() || !rate.is_finite() || seconds < 0. || rate < 0. || !(0. ..=0.25).contains(&alpha) {
            return None;
        }
        if budget == 0 {
            return Some(WaterExchangeTick::default());
        }
        if self.edges.is_none() {
            self.edges = Some(self.build_edges()?);
        }
        let edges = self.edges.as_ref()?;
        if edges.is_empty() {
            return Some(WaterExchangeTick::default());
        }
        let count = budget.min(edges.len());
        let mut selected = Vec::new();
        selected.try_reserve_exact(count).ok()?;
        let mut changed_names = Vec::new();
        changed_names.try_reserve_exact(count.checked_mul(2)?).ok()?;
        for i in 0..count {
            let (a, b) = &edges[(self.edge_cursor + i) % edges.len()];
            selected.push((try_clone_asset_name(a)?, try_clone_asset_name(b)?));
            changed_names.push(try_clone_asset_name(a)?);
            changed_names.push(try_clone_asset_name(b)?);
        }
        let mut report = WaterExchangeTick::default();
        report.exchanged.try_reserve_exact(count).ok()?;
        report.failed.try_reserve_exact(count).ok()?;
        report.changed.try_reserve_exact(count.checked_mul(2)?).ok()?;
        self.edge_cursor = (self.edge_cursor + count) % edges.len();
        for (index, (a, b)) in selected.into_iter().enumerate() {
            if let Some((stats, negative_is_a)) = self.exchange_with_stats(&a, &b, seconds, rate) {
                if stats.changed_a {
                    let name =
                        if negative_is_a { &mut changed_names[index * 2] } else { &mut changed_names[index * 2 + 1] };
                    report.changed.push(std::mem::take(name));
                }
                if stats.changed_b {
                    let name =
                        if negative_is_a { &mut changed_names[index * 2 + 1] } else { &mut changed_names[index * 2] };
                    report.changed.push(std::mem::take(name));
                }
                report.transferred_volume += stats.transferred_volume;
                report.exchanged.push((a, b));
            } else {
                report.failed.push((a, b));
            }
        }
        report.changed.sort_unstable();
        report.changed.dedup();
        Some(report)
    }

    /// Exchange across one shared, fully aligned edge. Call once per pair
    /// per tick in a consistent order. This is a sequential boundary step.
    pub fn exchange(&mut self, a: &str, b: &str, seconds: f64, rate: f64) -> Option<()> {
        self.exchange_with_stats(a, b, seconds, rate).map(|_| ())
    }

    fn exchange_with_stats(
        &mut self,
        a: &str,
        b: &str,
        seconds: f64,
        rate: f64,
    ) -> Option<(gv_terrain::water_flow::WaterExchangeStats, bool)> {
        if a == b {
            return None;
        }
        let first = self.tile(a)?;
        let second = self.tile(b)?;
        let extent = |tile: &WaterTile| {
            let size = tile.flow.grid_size();
            DVec2::new(f64::from(size.x), f64::from(size.y)) * tile.flow.cell_meters()
        };
        let end_a = first.corner + extent(first);
        let end_b = second.corner + extent(second);
        let (negative, positive, axis) =
            if first.corner.y == second.corner.y && end_a.y == end_b.y && end_a.x == second.corner.x {
                (a, b, FlowAxis::X)
            } else if first.corner.y == second.corner.y && end_a.y == end_b.y && end_b.x == first.corner.x {
                (b, a, FlowAxis::X)
            } else if first.corner.x == second.corner.x && end_a.x == end_b.x && end_a.y == second.corner.y {
                (a, b, FlowAxis::Z)
            } else if first.corner.x == second.corner.x && end_a.x == end_b.x && end_b.y == first.corner.y {
                (b, a, FlowAxis::Z)
            } else {
                return None;
            };
        let mut other = self.active.remove(positive)?;
        let result = self
            .active
            .get_mut(negative)
            .and_then(|tile| tile.flow.exchange_edge_with_stats(&mut other.flow, axis, seconds, rate));
        self.active.insert(positive.to_owned(), other);
        let stats = result?;
        if stats.changed_a {
            self.mark_mesh_dirty(negative);
        }
        if stats.changed_b {
            self.mark_mesh_dirty(positive);
        }
        Some((stats, negative == a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{Cell, CellManifest, WorldPartition};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    fn depth_queries_follow_resident_terrain_edits() {
        use crate::partition::{Cell, CellManifest, WorldPartition};
        use crate::partition_stream::PartitionStream;
        use crate::partition_terrain::PartitionTerrain;
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        use std::{
            collections::BTreeMap,
            time::{Duration, Instant, SystemTime, UNIX_EPOCH},
        };
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let path = std::env::temp_dir().join(format!(
            "gv-water-depth-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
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
        let mut terrain = PartitionTerrain::new(3).unwrap();
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::splat(-0.5),
                flow: WaterFlow::new(UVec2::splat(3), 1., vec![0.; 9], vec![2.; 9]).unwrap(),
            },
        );
        let point = DVec2::splat(0.5);
        assert!(water.depth_at_terrain(&terrain, point, 0.).is_none());
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() == 0 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(terrain.sync(&stream, 1).activated, [id]);
        assert_eq!(water.depth_at_terrain(&terrain, point, 0.), Some(2.));
        let mut depths = Vec::with_capacity(8);
        let positions = [point, DVec2::NAN, DVec2::splat(99.)];
        assert_eq!(water.depths_at_terrain_into(&terrain, &positions, 0., &mut depths), Some(1));
        assert_eq!(depths, [Some(2.), None, None]);
        let capacity = depths.capacity();
        assert_eq!(water.depths_at_terrain_into(&terrain, &[], f64::NAN, &mut depths), None);
        assert_eq!(depths.len(), 3);
        terrain.edit_region(id, |r| r.heights.fill(1.)).unwrap();
        assert_eq!(water.depth_at_terrain(&terrain, point, 0.), Some(1.));
        assert_eq!(water.depths_at_terrain_into(&terrain, &positions, 0., &mut depths), Some(1));
        assert_eq!(depths[0], Some(1.));
        assert_eq!(depths.capacity(), capacity);
        terrain.edit_region(id, |r| r.heights.fill(3.)).unwrap();
        assert!(water.depth_at_terrain(&terrain, point, 0.).is_none());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn terrain_mask_uses_resident_water_and_ground() {
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::splat(-0.5),
                flow: WaterFlow::new(UVec2::splat(3), 1., vec![0.; 9], vec![2.; 9]).unwrap(),
            },
        );
        let mut region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 0, y: 0 }),
            UVec2::splat(2),
        );
        region.heights[0] = 3.;
        let mask = water.terrain_mask(&region, 2., 0.).unwrap();
        assert_eq!(mask.depths[0], 0.);
        assert_eq!(mask.coverage[0], 0);
        assert_eq!(mask.depths[1], 2.);
        assert_eq!(mask.coverage[1], 255);
        let shore = water.shoreline_field(&region, 5., 0.).unwrap();
        assert_eq!(shore.distance[0], -1.);
        assert_eq!(shore.distance[1], 1.);
        assert!(shore.foam(2.).unwrap()[1] > 0);
        assert!(water.terrain_mask(&region, 2., f64::NAN).is_none());
    }

    #[test]
    fn batch_resident_surfaces_reuse_output() {
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::ZERO,
                flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![2.; 4]).unwrap(),
            },
        );
        let mut samples = Vec::with_capacity(8);
        assert_eq!(water.surfaces_into(&[DVec2::ONE, DVec2::NAN, DVec2::splat(9.)], 0., &mut samples), Some(1));
        assert_eq!(samples[0].unwrap().0, "lake");
        assert_eq!(samples[0].unwrap().1.height, 2.);
        assert!(samples[1..].iter().all(Option::is_none));
        let capacity = samples.capacity();
        assert_eq!(water.surfaces_into(&[], f64::NAN, &mut samples), None);
        assert_eq!(samples.len(), 3);
        assert_eq!(samples.capacity(), capacity);
    }

    #[test]
    fn world_surface_query_selects_highest_wet_tile_deterministically() {
        let mut water = PartitionWater::default();
        for (name, corner, ground, depth) in [
            ("lower", DVec2::ZERO, 0., 1.),
            ("upper_b", DVec2::ZERO, 3., 1.),
            ("upper_a", DVec2::ZERO, 3., 1.),
            ("dry", DVec2::ZERO, 10., 0.),
            ("east", DVec2::new(2., 0.), 0., 2.),
        ] {
            water.active.insert(
                name.into(),
                WaterTile {
                    corner,
                    flow: WaterFlow::new(UVec2::splat(2), 1., vec![ground; 4], vec![depth; 4]).unwrap(),
                },
            );
        }
        let (name, sample) = water.surface_at_world(DVec2::ONE, 0.).unwrap();
        assert_eq!(name, "upper_a");
        assert_eq!(sample.height, 4.);
        assert_eq!(water.surface_at_world(DVec2::new(3., 1.), 0.).unwrap().0, "east");
        assert!(water.surface_at_world(DVec2::NAN, 0.).is_none());
        assert!(water.surface_at_world(DVec2::ONE, 1.).is_none());
    }

    #[test]
    fn indexed_surface_queries_match_resident_scan() {
        let mut water = PartitionWater::default();
        for x in -5i32..=5 {
            for z in -3i32..=3 {
                let name = format!("{x}:{z}");
                let corner = DVec2::new(f64::from(x) * 2., f64::from(z) * 3.);
                let ground = f64::from(x + z);
                water.active.insert(
                    name,
                    WaterTile {
                        corner,
                        flow: WaterFlow::new(UVec2::splat(4), 1., vec![ground; 16], vec![1.; 16]).unwrap(),
                    },
                );
            }
        }
        for x in -24..=24 {
            for z in -24..=24 {
                let position = DVec2::new(f64::from(x) * 0.5, f64::from(z) * 0.5);
                let expected = water
                    .tiles()
                    .filter_map(|(name, tile)| Some((name, tile.flow.sample_surface(tile.corner, position, 0.)?)))
                    .max_by(|(a, x), (b, y)| x.height.total_cmp(&y.height).then_with(|| b.cmp(a)));
                let actual = water.surface_at_world(position, 0.);
                assert_eq!(actual.as_ref().map(|(name, _)| *name), expected.as_ref().map(|(name, _)| *name));
            }
        }
    }

    #[test]
    fn buoyancy_uses_world_water_and_local_body_coordinates() {
        use glam::{Quat, Vec3};
        use gv_physics::buoyancy::{BuoyancyConfig, Pontoon};
        let origin = DVec3::new(10_000_000., 1000., -10_000_000.);
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::new(origin.x, origin.z),
                flow: WaterFlow::new(UVec2::splat(2), 1., vec![999.; 4], vec![1.; 4]).unwrap(),
            },
        );
        let pontoons = [Pontoon { center: Vec3::ZERO, radius: 0.5 }];
        let wrench = water
            .buoyancy(
                origin,
                &pontoons,
                Vec3::new(1., 0., 1.),
                Quat::IDENTITY,
                Vec3::ZERO,
                Vec3::ZERO,
                BuoyancyConfig::default(),
                0.,
                Vec3::ZERO,
            )
            .unwrap();
        assert!(wrench.force.y > 0.);
        assert!(wrench.displaced_volume > 0.);
        let dry = water
            .buoyancy(
                origin,
                &pontoons,
                Vec3::new(10., 0., 10.),
                Quat::IDENTITY,
                Vec3::ZERO,
                Vec3::ZERO,
                BuoyancyConfig::default(),
                0.,
                Vec3::ZERO,
            )
            .unwrap();
        assert_eq!(dry.displaced_volume, 0.);
        assert!(water
            .buoyancy(
                origin,
                &pontoons,
                Vec3::ZERO,
                Quat::IDENTITY,
                Vec3::ZERO,
                Vec3::ZERO,
                BuoyancyConfig::default(),
                f64::NAN,
                Vec3::ZERO
            )
            .is_none());
    }

    #[cfg(feature = "physics")]
    #[test]
    fn streamed_water_lifts_only_bodies_over_wet_tiles() {
        use glam::Vec3;
        use gv_physics::buoyancy::{BuoyancyConfig, Pontoon};
        let origin = DVec3::new(10_000_000., 1000., -10_000_000.);
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::new(origin.x, origin.z),
                flow: WaterFlow::new(UVec2::splat(4), 1., vec![999.; 16], vec![1.; 16]).unwrap(),
            },
        );
        let mut physics = gv_jolt::Physics::new().unwrap();
        let wet = physics.add_box(Vec3::new(2., 0., 2.), Vec3::splat(0.5), true).unwrap();
        let dry = physics.add_box(Vec3::new(10., 0., 2.), Vec3::splat(0.5), true).unwrap();
        let pontoons = [Pontoon { center: Vec3::ZERO, radius: 1. }];
        for _ in 0..30 {
            let wrench = water
                .apply_buoyancy(&mut physics, wet, origin, &pontoons, BuoyancyConfig::default(), 0., Vec3::ZERO)
                .unwrap();
            assert!(wrench.force.y >= 0.);
            let dry_wrench = water
                .apply_buoyancy(&mut physics, dry, origin, &pontoons, BuoyancyConfig::default(), 0., Vec3::ZERO)
                .unwrap();
            assert_eq!(dry_wrench.displaced_volume, 0.);
            assert!(physics.step(60));
        }
        assert!(physics.position(wet).unwrap().y > 0.);
        assert!(physics.position(dry).unwrap().y < 0.);
        assert!(physics.remove(wet));
        assert!(water
            .apply_buoyancy(&mut physics, wet, origin, &pontoons, BuoyancyConfig::default(), 0., Vec3::ZERO)
            .is_none());
    }

    #[cfg(feature = "physics")]
    #[test]
    fn streamed_current_is_sampled_at_each_pontoon() {
        use glam::Vec3;
        use gv_physics::buoyancy::{BuoyancyConfig, Pontoon};
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::ZERO,
                flow: WaterFlow::new(UVec2::splat(4), 1., vec![0.; 16], vec![2.; 16]).unwrap(),
            },
        );
        let mut physics = gv_jolt::Physics::new().unwrap();
        let body = physics.add_box(Vec3::new(2., 1., 2.), Vec3::splat(0.5), true).unwrap();
        let pontoons = [
            Pontoon { center: Vec3::new(-0.5, 0., 0.), radius: 0.25 },
            Pontoon { center: Vec3::new(0.5, 0., 0.), radius: 0.25 },
        ];
        let samples = std::cell::Cell::new(0);
        let wrench = water
            .apply_buoyancy_with_current(
                &mut physics,
                body,
                DVec3::ZERO,
                &pontoons,
                BuoyancyConfig::default(),
                0.,
                |p| {
                    samples.set(samples.get() + 1);
                    Vec3::new(p.x as f32, 0., 0.)
                },
            )
            .unwrap();
        assert!(wrench.force.x > 0.);
        assert_eq!(samples.get(), 2);
        let evaluated = water
            .buoyancy_with_current(
                DVec3::ZERO,
                &pontoons,
                Vec3::new(2., 1., 2.),
                glam::Quat::IDENTITY,
                Vec3::ZERO,
                Vec3::ZERO,
                BuoyancyConfig::default(),
                0.,
                |p| Vec3::new(p.x as f32, 0., 0.),
            )
            .unwrap();
        assert!((evaluated.force - wrench.force).length() < 0.001);
        assert!((evaluated.torque - wrench.torque).length() < 0.001);
        assert!(water
            .apply_buoyancy_with_current(
                &mut physics,
                body,
                DVec3::ZERO,
                &pontoons,
                BuoyancyConfig::default(),
                0.,
                |_| Vec3::NAN
            )
            .is_none());
    }

    #[test]
    fn stale_mesh_upload_cannot_acknowledge_newer_water() {
        let mut water = PartitionWater::default();
        water.active.insert(
            "lake".into(),
            WaterTile {
                corner: DVec2::ZERO,
                flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![1.; 4]).unwrap(),
            },
        );
        assert!(water.request_mesh_update("lake"));
        let first = water.pending_mesh_revision("lake").unwrap();
        assert!(!water.request_mesh_update("lake"));
        let second = water.pending_mesh_revision("lake").unwrap();
        assert_ne!(first, second);
        assert!(!water.acknowledge_mesh_revision("lake", first));
        assert!(water.acknowledge_mesh_revision("lake", second));
        assert!(water.pending_mesh_revision("lake").is_none());
    }

    #[test]
    fn water_frame_validates_both_stages_before_simulation() {
        let mut water = PartitionWater::default();
        for (name, x, depth) in [("a", 0., 2.), ("b", 2., 1.)] {
            water.active.insert(
                name.into(),
                WaterTile {
                    corner: DVec2::new(x, 0.),
                    flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![depth; 4]).unwrap(),
                },
            );
        }
        let budget = WaterFrameBudget { max_tiles: 2, max_cells: 8, max_edges: 1 };
        assert!(water.tick_frame(0.1, 1., f64::NAN, budget).is_none());
        assert!(water.tick_cursor.is_none());
        assert!(water.pending_mesh_updates().next().is_none());
        let frame = water.tick_frame(0.1, 1., 1., budget).unwrap();
        assert_eq!(frame.tiles.processed_cells, 8);
        assert_eq!(frame.edges.exchanged.len(), 1);
        assert!(frame.edges.transferred_volume > 0.);
        assert_eq!(water.pending_mesh_updates().count(), 2);
    }

    #[test]
    fn exchange_ticks_rotate_over_cached_aligned_edges() {
        let mut water = PartitionWater::default();
        for (name, corner) in
            [("a", DVec2::ZERO), ("b", DVec2::new(2., 0.)), ("c", DVec2::new(4., 0.)), ("d", DVec2::new(0., 2.))]
        {
            water.active.insert(
                name.into(),
                WaterTile { corner, flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![1.; 4]).unwrap() },
            );
        }
        assert!(water.tick_exchanges(1., 1., 1).is_none());
        assert!(water.tick_exchanges(1., 0.25, 0).unwrap().exchanged.is_empty());
        let first = water.tick_exchanges(1., 0.25, 2).unwrap();
        assert_eq!(first.exchanged.len(), 2);
        assert!(first.changed.windows(2).all(|pair| pair[0] < pair[1]));

        let next = water.tick_exchanges(1., 0.25, 2).unwrap();
        assert_eq!(next.exchanged.len(), 2);
        assert_ne!(first.exchanged[0], next.exchanged[0]);
        assert!(first.failed.is_empty() && next.failed.is_empty());
        assert_eq!(water.edges.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn cell_budget_defers_large_tiles_and_rotates() {
        let mut water = PartitionWater::default();
        for (name, size) in [("a", 3), ("b", 2), ("c", 2)] {
            let cells = (size * size) as usize;
            water.active.insert(
                name.into(),
                WaterTile {
                    corner: DVec2::ZERO,
                    flow: WaterFlow::new(UVec2::splat(size), 1., vec![0.; cells], vec![1.; cells]).unwrap(),
                },
            );
        }
        let tick = water.tick_with_cell_budget(1., 0.25, 3, 4).unwrap();
        assert_eq!(tick.stepped, ["b"]);
        assert_eq!(tick.deferred, ["a", "c"]);
        assert_eq!(tick.processed_cells, 4);
        let next = water.tick_with_cell_budget(1., 0.25, 1, 4).unwrap();
        assert_eq!(next.stepped, ["c"]);
        let skipped = water.tick_with_cell_budget(1., 0.25, 1, 4).unwrap();
        assert!(skipped.stepped.is_empty());
        assert_eq!(skipped.deferred, ["a"]);
        assert_eq!(water.tick_with_cell_budget(1., 0.25, 1, 4).unwrap().stepped, ["b"]);
    }

    #[test]
    fn full_tile_budget_does_not_starve_later_tiles() {
        let mut water = PartitionWater::default();
        for (name, size) in [("a", 2), ("b", 3), ("c", 2)] {
            let cells = (size * size) as usize;
            water.active.insert(
                name.into(),
                WaterTile {
                    corner: DVec2::ZERO,
                    flow: WaterFlow::new(UVec2::splat(size), 1., vec![0.; cells], vec![1.; cells]).unwrap(),
                },
            );
        }
        let first = water.tick_with_cell_budget(1., 0.25, 3, 9).unwrap();
        assert_eq!(first.stepped, ["a"]);
        assert_eq!(first.deferred, ["b"]);
        let second = water.tick_with_cell_budget(1., 0.25, 3, 9).unwrap();
        assert_eq!(second.stepped, ["b"]);
        let third = water.tick_with_cell_budget(1., 0.25, 3, 9).unwrap();
        assert_eq!(third.stepped, ["c", "a"]);
    }

    #[test]
    fn tick_rotates_fairly_across_budget_and_residency_changes() {
        let mut water = PartitionWater::default();
        for name in ["c", "a", "b"] {
            water.active.insert(
                name.into(),
                WaterTile {
                    corner: DVec2::ZERO,
                    flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![1., 0., 0., 0.]).unwrap(),
                },
            );
        }
        assert!(water.tick(1., 1., 2).is_none());
        assert!(water.tick(1., 0.25, 0).unwrap().stepped.is_empty());
        let first = water.tick(1., 0.25, 2).unwrap();
        assert_eq!(first.stepped, vec!["a", "b"]);
        assert_eq!(first.changed, vec!["a", "b"]);
        assert_eq!(first.changed_cells, 6);
        assert_eq!(first.redistributed_volume, 1.);

        water.active.remove("b");
        assert_eq!(water.tick(1., 0.25, 2).unwrap().stepped, vec!["c", "a"]);
        assert_eq!(water.tick(1., 0.25, 10).unwrap().stepped, vec!["c", "a"]);
        let idle = water.tick(0., 1., 1).unwrap();
        assert!(idle.changed.is_empty());
        assert_eq!(idle.changed_cells, 0);
    }

    #[test]
    fn exchange_reports_changed_tiles_in_both_argument_orders() {
        let mut water = PartitionWater::default();
        for (name, x, depth) in [("west", 0., 2.), ("east", 2., 0.)] {
            water.active.insert(
                name.into(),
                WaterTile {
                    corner: DVec2::new(x, 0.),
                    flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![depth; 4]).unwrap(),
                },
            );
        }
        let (stats, first_is_negative) = water.exchange_with_stats("east", "west", 1., 0.25).unwrap();
        assert!(!first_is_negative);
        assert!(stats.changed_a && stats.changed_b);
        assert_eq!(stats.transferred_volume, 1.);
        assert_eq!(water.pending_mesh_updates().collect::<Vec<_>>(), ["east", "west"]);
        assert!(water.acknowledge_mesh_update("east"));
        assert!(!water.acknowledge_mesh_update("east"));
        let idle = water.tick_exchanges(0., 1., 1).unwrap();
        assert!(idle.changed.is_empty());
        assert_eq!(idle.transferred_volume, 0.);
        assert_eq!(water.pending_mesh_updates().collect::<Vec<_>>(), ["west"]);
        water.exchange("east", "west", 1., 0.25).unwrap();
        assert_eq!(water.pending_mesh_updates().collect::<Vec<_>>(), ["east", "west"]);
    }

    #[test]
    fn aligned_edges_exchange_conservatively_in_either_order() {
        let mut water = PartitionWater::default();
        for (name, corner, depth) in [
            ("west", DVec2::ZERO, 2.),
            ("east", DVec2::new(2., 0.), 0.),
            ("north", DVec2::new(0., 2.), 0.),
            ("far", DVec2::new(5., 0.), 0.),
        ] {
            water.active.insert(
                name.into(),
                WaterTile { corner, flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![depth; 4]).unwrap() },
            );
        }
        let before: f64 = water.tiles().map(|(_, t)| t.flow.volume()).sum();
        water.exchange("east", "west", 1., 0.25).unwrap();
        water.exchange("west", "north", 1., 0.25).unwrap();
        assert!(water.tile("east").unwrap().flow.depths()[0] > 0.);
        assert!(water.tile("north").unwrap().flow.depths()[0] > 0.);
        assert!(water.exchange("west", "far", 1., 0.25).is_none());
        assert!(water.exchange("west", "west", 1., 0.25).is_none());
        assert!(water.exchange("west", "east", 1., 1.).is_none());
        let after: f64 = water.tiles().map(|(_, t)| t.flow.volume()).sum();
        assert!((before - after).abs() < 1e-9);
    }

    #[test]
    fn stream_budget_activation_and_release() {
        let path = std::env::temp_dir().join(format!(
            "gv-water-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let tile = WaterTile {
            corner: DVec2::ZERO,
            flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![1.; 4]).unwrap(),
        };
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([
            ("water".to_owned(), encode(&tile).unwrap()),
            ("bad".to_owned(), b"GWF1".to_vec()),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["water".into(), "bad".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 1024, 512).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() < 2 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stream.assets().count(), 2);
        let mut water = PartitionWater::default();
        assert_eq!(water.sync(&stream, 0).activated.len(), 0);
        let changes = water.sync(&stream, 2);
        assert_eq!(changes.activated, vec!["water"]);
        assert_eq!(changes.rejected, vec!["bad"]);
        assert!(water.step("water", 1., 0.25).is_some());
        assert_eq!(water.mesh("water", DVec3::ZERO, 0.).unwrap().indices.len(), 6);
        let surface = water.surface_at("water", DVec2::ONE, 0.).unwrap();
        assert_eq!((surface.height, surface.depth), (1., 1.));
        assert_eq!(water.surface_at_world(DVec2::ONE, 0.).unwrap().0, "water");
        assert!(water.surface_index.get().is_some());
        assert!(water.surface_at("missing", DVec2::ONE, 0.).is_none());
        water.tick_exchanges(1., 0.25, 1).unwrap();
        assert!(water.edges.is_some());
        stream.update(&[], 0, 0).unwrap();
        assert_eq!(water.sync(&stream, 0).released, vec!["water"]);
        assert!(water.edges.is_none());
        assert!(water.surface_index.get().is_none());
        assert!(water.surface_at_world(DVec2::ONE, 0.).is_none());
        assert!(water.tile("water").is_none());
        assert!(water.surface_at("water", DVec2::ONE, 0.).is_none());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn snapshots_survive_eviction_and_store_failure() {
        #[derive(Default)]
        struct Store {
            data: BTreeMap<String, Vec<u8>>,
            fail: bool,
        }
        impl WaterSnapshotStore for Store {
            type Error = &'static str;
            fn load(&mut self, name: &str) -> Result<Option<Vec<u8>>, Self::Error> {
                Ok(self.data.get(name).cloned())
            }
            fn save(&mut self, name: &str, bytes: &[u8]) -> Result<(), Self::Error> {
                if self.fail {
                    return Err("unavailable");
                }
                self.data.insert(name.to_owned(), bytes.to_vec());
                Ok(())
            }
        }
        let path = std::env::temp_dir().join(format!(
            "gv-water-snapshot-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let tile = WaterTile {
            corner: DVec2::ZERO,
            flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![2., 0., 0., 0.]).unwrap(),
        };
        std::fs::write(
            &path,
            gv_assets::stream_pack::encode(&BTreeMap::from([("water".to_owned(), encode(&tile).unwrap())])).unwrap(),
        )
        .unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["water".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 1024, 512).unwrap();
        let mut water = PartitionWater::default();
        let mut store = Store::default();
        let activate = |stream: &mut PartitionStream| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while stream.assets().count() == 0 && Instant::now() < deadline {
                stream.update(&[cell], 2, 2).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(stream.assets().count(), 1);
        };
        activate(&mut stream);
        water.sync_with_store(&stream, 1, &mut store).unwrap();
        water.step("water", 1., 0.25).unwrap();
        let depths = water.tile("water").unwrap().flow.depths().to_vec();
        stream.update(&[], 0, 0).unwrap();
        store.fail = true;
        assert!(matches!(water.sync_with_store(&stream, 0, &mut store), Err(WaterSyncError::Store(_))));
        assert!(water.tile("water").is_some());
        store.fail = false;
        assert_eq!(water.sync_with_store(&stream, 0, &mut store).unwrap().released, vec!["water"]);
        activate(&mut stream);
        let saved = store.data.insert("water".into(), b"invalid".to_vec()).unwrap();
        assert!(matches!(water.sync_with_store(&stream, 1, &mut store), Err(WaterSyncError::InvalidSnapshot(_))));
        assert!(water.tile("water").is_none());
        store.data.insert("water".into(), saved);
        water.sync_with_store(&stream, 1, &mut store).unwrap();
        assert_eq!(water.tile("water").unwrap().flow.depths(), depths);
        // Exercise the real disk backend across eviction and a runtime restart.
        let directory = path.with_extension("snapshots");
        let mut disk = crate::water_snapshot_store::DiskWaterSnapshots::new(&directory, 512, 1024).unwrap();
        stream.update(&[], 0, 0).unwrap();
        water.sync_with_store(&stream, 0, &mut disk).unwrap();
        drop(water);
        drop(disk);
        let mut disk = crate::water_snapshot_store::DiskWaterSnapshots::new(&directory, 512, 1024).unwrap();
        let mut restarted = PartitionWater::default();
        activate(&mut stream);
        restarted.sync_with_store(&stream, 1, &mut disk).unwrap();
        assert_eq!(restarted.tile("water").unwrap().flow.depths(), depths);
        std::fs::remove_dir_all(directory).unwrap();
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn snapshot_roundtrip_and_rejects_malformed_data() {
        let mut tile = WaterTile {
            corner: DVec2::new(-1000., 2000.),
            flow: WaterFlow::new(UVec2::splat(2), 2., vec![0., 1., 2., 3.], vec![4., 0., 0., 0.]).unwrap(),
        };
        tile.flow.step(1., 0.25).unwrap();
        let bytes = encode(&tile).unwrap();
        let mut reusable = vec![9; 200];
        encode_into(&tile, &mut reusable).unwrap();
        assert_eq!(reusable, bytes);
        let corner = tile.corner;
        tile.corner = DVec2::NAN;
        assert!(encode_into(&tile, &mut reusable).is_none());
        tile.corner = corner;
        assert_eq!(reusable, bytes);
        let decoded = decode(&bytes).unwrap();
        assert_eq!(decoded.corner, tile.corner);
        assert_eq!(decoded.flow.depths(), tile.flow.depths());
        assert_eq!(decoded.flow.ground(), tile.flow.ground());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none());
        let mut malformed = bytes;
        malformed[28..36].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(decode(&malformed).is_none());
    }
}
