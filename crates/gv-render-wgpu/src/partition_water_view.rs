//! Bounded synchronization of resident water tiles with forward-rendered surfaces.
use crate::{ForwardRenderer, GpuError};
use glam::DVec3;
use gv_world::partition_water::PartitionWater;
use std::collections::BTreeMap;

#[derive(Debug, Default)]
pub struct WaterViewReport {
    pub registered: Vec<String>,
    pub updated: Vec<String>,
    pub released: Vec<String>,
    pub failed: Vec<(String, GpuError)>,
    pub pending: usize,
    pub deferred: Vec<String>,
    pub processed_cells: usize,
    /// Bytes uploaded for existing surfaces. Initial registrations are excluded.
    pub update_vertex_bytes: usize,
    pub update_index_bytes: usize,
    pub update_buffer_recreations: usize,
    /// Initial logical geometry bytes, excluding auxiliary GPU buffers.
    pub registration_vertex_bytes: usize,
    pub registration_index_bytes: usize,
}

/// Simulation and rendering results for one fixed water frame.
#[derive(Debug)]
pub struct WaterViewFrame {
    pub simulation: gv_world::partition_water::WaterFrame,
    pub rendering: WaterViewReport,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterViewBudget {
    pub simulation: gv_world::partition_water::WaterFrameBudget,
    pub upload_attempts: usize,
    pub mesh_cells: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum CellAdmission {
    Upload,
    SkipOversized,
    RetryNextFrame,
}

fn cell_admission(cells: usize, limit: usize, processed: usize) -> CellAdmission {
    if cells > limit {
        CellAdmission::SkipOversized
    } else if cells > limit.saturating_sub(processed) {
        CellAdmission::RetryNextFrame
    } else {
        CellAdmission::Upload
    }
}

/// Owns the renderer surfaces for one PartitionWater instance.
/// Use one view as the mesh-update consumer. Keep its surfaces alive until
/// clear is called or the corresponding tiles leave the water simulation.
/// Call clear before switching to a different renderer instance.
pub struct PartitionWaterView {
    origin: DVec3,
    min_depth: f64,
    tint: [f32; 4],
    refraction_pixels: f32,
    surfaces: BTreeMap<String, usize>,
    cursor: Option<String>,
    names_scratch: Vec<String>,
    pending_scratch: Vec<String>,
}

impl PartitionWaterView {
    pub fn new(origin: DVec3, min_depth: f64, tint: [f32; 4], refraction_pixels: f32) -> Self {
        Self {
            origin,
            min_depth,
            tint,
            refraction_pixels,
            surfaces: BTreeMap::new(),
            cursor: None,
            names_scratch: Vec::new(),
            pending_scratch: Vec::new(),
        }
    }

    pub fn surface(&self, name: &str) -> Option<usize> {
        self.surfaces.get(name).copied()
    }

    /// Switch local frames. Existing surfaces are released and queued for
    /// budgeted registration in the new frame, resetting motion history.
    pub fn set_origin(&mut self, origin: DVec3, renderer: &mut ForwardRenderer, water: &mut PartitionWater) -> bool {
        if !origin.is_finite() {
            return false;
        }
        if self.origin != origin {
            self.clear(renderer, water);
            self.origin = origin;
        }
        true
    }

    /// Advance the fixed simulation step and upload within separate render limits.
    /// Invalid simulation parameters leave both water and renderer unchanged.
    pub fn tick_and_sync(
        &mut self,
        renderer: &mut ForwardRenderer,
        water: &mut PartitionWater,
        seconds: f64,
        tile_rate: f64,
        exchange_rate: f64,
        budget: WaterViewBudget,
    ) -> Option<WaterViewFrame> {
        let simulation = water.tick_frame(seconds, tile_rate, exchange_rate, budget.simulation)?;
        let rendering = self.sync_with_cell_budget(renderer, water, budget.upload_attempts, budget.mesh_cells);
        Some(WaterViewFrame { simulation, rendering })
    }

    /// Release surfaces for evicted tiles and attempt at most budget uploads.
    /// Failed uploads remain pending. The cursor rotates past failures.
    pub fn sync(
        &mut self,
        renderer: &mut ForwardRenderer,
        water: &mut PartitionWater,
        budget: usize,
    ) -> WaterViewReport {
        self.sync_with_cell_budget(renderer, water, budget, usize::MAX)
    }

    /// Bound both upload attempts and the number of grid cells meshed per call.
    /// Tiles larger than the remaining budget stay pending for a later call.
    pub fn sync_with_cell_budget(
        &mut self,
        renderer: &mut ForwardRenderer,
        water: &mut PartitionWater,
        budget: usize,
        max_cells: usize,
    ) -> WaterViewReport {
        let mut report = WaterViewReport::default();
        self.names_scratch.clear();
        if self.names_scratch.try_reserve(self.surfaces.len()).is_err() {
            return report;
        }
        self.names_scratch.extend(self.surfaces.keys().filter(|name| water.tile(name).is_none()).cloned());
        if report.released.try_reserve_exact(self.names_scratch.len()).is_err() {
            return report;
        }
        for name in self.names_scratch.drain(..) {
            let id = self.surfaces.remove(&name).expect("resident surface");
            if renderer.water_surface(id).is_some() {
                let _ = renderer.remove_water(id);
            }
            report.released.push(name);
        }
        // Rebuild surfaces lost when the renderer was cleared.
        self.names_scratch.clear();
        if self.names_scratch.try_reserve(self.surfaces.len()).is_err() {
            return report;
        }
        self.names_scratch.extend(
            self.surfaces.iter().filter(|(_, id)| renderer.water_surface(**id).is_none()).map(|(name, _)| name.clone()),
        );
        for name in self.names_scratch.drain(..) {
            self.surfaces.remove(&name);
        }
        // A view may attach after another consumer acknowledged an upload.
        self.names_scratch.clear();
        if self.names_scratch.try_reserve(water.tiles().count()).is_err() {
            report.pending = water.pending_mesh_updates().count();
            return report;
        }
        self.names_scratch.extend(
            water
                .tiles()
                .filter(|(name, _)| !self.surfaces.contains_key(*name) && water.pending_mesh_revision(name).is_none())
                .map(|(name, _)| name.to_owned()),
        );
        for name in self.names_scratch.drain(..) {
            water.request_mesh_update(&name);
        }
        self.pending_scratch.clear();
        let pending_count = water.pending_mesh_updates().count();
        if self.pending_scratch.try_reserve(pending_count).is_err() {
            report.pending = pending_count;
            return report;
        }
        self.pending_scratch.extend(water.pending_mesh_updates().map(str::to_owned));
        let mut pending = std::mem::take(&mut self.pending_scratch);
        if let Some(cursor) = &self.cursor {
            let split = pending.partition_point(|name| name <= cursor);
            pending.rotate_left(split);
        }
        for name in pending.drain(..).take(budget) {
            let cells = water.tile(&name).and_then(|tile| {
                let size = tile.flow.grid_size();
                (size.x as usize).checked_mul(size.y as usize)
            });
            match cell_admission(cells.unwrap_or(0), max_cells, report.processed_cells) {
                CellAdmission::SkipOversized => {
                    self.cursor = Some(name.clone());
                    report.deferred.push(name);
                    continue;
                }
                CellAdmission::RetryNextFrame => {
                    report.deferred.push(name);
                    break;
                }
                CellAdmission::Upload => {}
            }
            self.cursor = Some(name.clone());
            report.processed_cells = report.processed_cells.saturating_add(cells.unwrap_or(0));
            if let Some(id) = self.surface(&name) {
                match renderer.update_partition_water_with_stats(water, &name, id, self.origin, self.min_depth) {
                    Ok(stats) => {
                        report.update_vertex_bytes += stats.vertex_bytes;
                        report.update_index_bytes += stats.index_bytes;
                        report.update_buffer_recreations += usize::from(stats.index_buffer_recreated);
                        report.updated.push(name);
                    }
                    Err(error) => report.failed.push((name, error)),
                }
            } else {
                match renderer.add_partition_water_with_stats(
                    water,
                    &name,
                    self.origin,
                    self.min_depth,
                    self.tint,
                    self.refraction_pixels,
                ) {
                    Ok((id, stats)) => {
                        report.registration_vertex_bytes += stats.vertex_bytes;
                        report.registration_index_bytes += stats.index_bytes;
                        self.surfaces.insert(name.clone(), id);
                        report.registered.push(name);
                    }
                    Err(error) => report.failed.push((name, error)),
                }
            }
        }
        self.pending_scratch = pending;
        report.pending = water.pending_mesh_updates().count();
        report
    }

    /// Release all owned GPU surfaces. A new view requires a fresh upload.
    pub fn clear(&mut self, renderer: &mut ForwardRenderer, water: &mut PartitionWater) {
        for (name, id) in std::mem::take(&mut self.surfaces) {
            if renderer.water_surface(id).is_some() {
                let _ = renderer.remove_water(id);
            }
            water.request_mesh_update(&name);
        }
        self.cursor = None;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use glam::{DVec2, UVec2};
    use gv_terrain::water_flow::WaterFlow;
    use gv_world::{
        partition::{Cell, CellManifest, WorldPartition},
        partition_stream::PartitionStream,
        partition_water::{encode, WaterTile},
    };
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    fn cell_admission_distinguishes_oversized_and_temporarily_deferred_tiles() {
        assert_eq!(cell_admission(4, 9, 0), CellAdmission::Upload);
        assert_eq!(cell_admission(9, 9, 4), CellAdmission::RetryNextFrame);
        assert_eq!(cell_admission(10, 9, 0), CellAdmission::SkipOversized);
        assert_eq!(cell_admission(0, 0, 0), CellAdmission::Upload);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn sync_budget_retry_and_release() {
        let path = std::env::temp_dir().join(format!(
            "gv-water-view-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let tile = WaterTile {
            corner: DVec2::ZERO,
            flow: WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![1., 0., 0., 0.]).unwrap(),
        };
        let pack =
            gv_assets::stream_pack::encode(&BTreeMap::from([("water".to_owned(), encode(&tile).unwrap())])).unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["water".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 1024, 512).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() == 0 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut water = PartitionWater::default();
        assert_eq!(water.sync(&stream, 1).activated, ["water"]);
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), wgpu::TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let mut bad = PartitionWaterView::new(DVec3::ZERO, 0., [f32::NAN; 4], 0.);
        assert_eq!(bad.sync(&mut renderer, &mut water, 1).failed.len(), 1);
        assert_eq!(water.pending_mesh_updates().count(), 1);
        let mut view = PartitionWaterView::new(DVec3::ZERO, 0., [1.; 4], 0.);
        assert_eq!(view.sync(&mut renderer, &mut water, 0).pending, 1);
        let revision = water.pending_mesh_revision("water").unwrap();
        assert_eq!(view.sync(&mut renderer, &mut water, 0).pending, 1);
        assert_eq!(water.pending_mesh_revision("water"), Some(revision));
        let deferred = view.sync_with_cell_budget(&mut renderer, &mut water, 1, 3);
        assert_eq!(deferred.deferred, ["water"]);
        assert_eq!(deferred.processed_cells, 0);
        assert_eq!(deferred.pending, 1);
        let registered = view.sync(&mut renderer, &mut water, 1);
        assert_eq!(registered.registered, ["water"]);
        assert!(registered.registration_vertex_bytes > 0);
        let id = view.surface("water").unwrap();
        let budget = WaterViewBudget {
            simulation: gv_world::partition_water::WaterFrameBudget { max_tiles: 1, max_cells: 4, max_edges: 0 },
            upload_attempts: 1,
            mesh_cells: 4,
        };
        assert!(view.tick_and_sync(&mut renderer, &mut water, 0.1, 1., f64::NAN, budget).is_none());
        water.step("water", 1., 0.25).unwrap();
        let updated = view.sync(&mut renderer, &mut water, 1);
        assert_eq!(updated.updated, ["water"]);
        assert!(updated.update_vertex_bytes > 0);
        assert!(!view.set_origin(DVec3::splat(f64::NAN), &mut renderer, &mut water));
        assert!(view.surface("water").is_some());
        assert!(view.set_origin(DVec3::X * 8., &mut renderer, &mut water));
        assert!(view.surface("water").is_none());
        assert_eq!(view.sync(&mut renderer, &mut water, 1).registered, ["water"]);
        renderer.clear_water();
        assert_eq!(view.sync(&mut renderer, &mut water, 1).registered, ["water"]);
        assert!(renderer.water_surface(id).is_none());
        view.clear(&mut renderer, &mut water);
        assert_eq!(view.sync(&mut renderer, &mut water, 1).registered, ["water"]);
        stream.update(&[], 2, 2).unwrap();
        assert_eq!(water.sync(&stream, 0).released, ["water"]);
        assert_eq!(view.sync(&mut renderer, &mut water, 0).released, ["water"]);
        assert!(view.surface("water").is_none());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
