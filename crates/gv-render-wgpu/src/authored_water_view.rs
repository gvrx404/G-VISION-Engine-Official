//! Upload authored water scene meshes to a forward renderer.
use crate::{ForwardRenderer, GpuError, UnderwaterConfig};
use glam::DVec3;
use gv_terrain::water_scene::{MeshDetail, WaterCamera, WaterScene};
use std::{cmp::Reverse, collections::BTreeMap};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterAppearance {
    pub tint: [f32; 4],
    pub refraction_pixels: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterRequest {
    pub id: u32,
    pub detail: MeshDetail,
    pub appearance: WaterAppearance,
}

#[derive(Debug, Default)]
pub struct WaterSyncReport {
    pub updated: Vec<u32>,
    pub failed: Vec<(u32, GpuError)>,
    pub deferred: usize,
}

struct Entry {
    gpu_id: usize,
    vertex_count: usize,
    appearance: WaterAppearance,
}

/// Owns water IDs in one renderer. Clear before changing renderers.
/// The origin must match the renderer's world-space coordinate origin.
pub struct AuthoredWaterView {
    origin: DVec3,
    surfaces: BTreeMap<u32, Entry>,
    cursor: Option<u32>,
    ordered_scratch: Vec<(usize, WaterRequest)>,
}

impl AuthoredWaterView {
    pub fn new(origin: DVec3) -> Self {
        Self { origin, surfaces: BTreeMap::new(), cursor: None, ordered_scratch: Vec::new() }
    }

    pub fn surface(&self, id: u32) -> Option<usize> {
        self.surfaces.get(&id).map(|entry| entry.gpu_id)
    }

    /// Update the underwater medium from a world-space camera position.
    /// The surface height is converted to the renderer's floating origin.
    /// The provided medium supplies density, scatter and maximum distance.
    pub fn sync_camera(
        &self,
        renderer: &mut ForwardRenderer,
        scene: &WaterScene,
        state: &mut WaterCamera,
        position: DVec3,
        seconds: f64,
        mut medium: UnderwaterConfig,
    ) -> Result<Option<f64>, GpuError> {
        let Some((hit, depth)) = state.update(scene, position, seconds) else {
            renderer.set_underwater(None)?;
            return Ok(None);
        };
        medium.surface_y = (hit.sample.height - self.origin.y) as f32;
        renderer.set_underwater(Some(medium))?;
        Ok(Some(depth))
    }

    /// Upload or update one surface. A changed vertex count replaces the GPU
    /// surface, so callers should reapply any additional renderer settings.
    pub fn sync(
        &mut self,
        renderer: &mut ForwardRenderer,
        scene: &WaterScene,
        id: u32,
        detail: MeshDetail,
        seconds: f64,
        appearance: WaterAppearance,
    ) -> Result<usize, GpuError> {
        let mesh = scene.mesh(id, self.origin, seconds, detail).ok_or(GpuError::Frame("invalid authored water"))?;
        if let Some(entry) = self.surfaces.get(&id) {
            if renderer.water_surface(entry.gpu_id).is_some()
                && entry.vertex_count == mesh.positions.len()
                && entry.appearance == appearance
            {
                renderer.update_water_mesh(entry.gpu_id, &mesh)?;
                return Ok(entry.gpu_id);
            }
        }
        // Keep the old surface available if creating the replacement fails.
        let gpu_id = renderer.add_water(&mesh, appearance.tint, appearance.refraction_pixels)?;
        if let Some(old) = self.surfaces.insert(id, Entry { gpu_id, vertex_count: mesh.positions.len(), appearance }) {
            if renderer.water_surface(old.gpu_id).is_some() {
                renderer.remove_water(old.gpu_id)?;
            }
        }
        Ok(gpu_id)
    }

    /// Update at most budget distinct surfaces per call. The cursor advances
    /// past failures so one invalid request cannot starve the others.
    pub fn sync_batch(
        &mut self,
        renderer: &mut ForwardRenderer,
        scene: &WaterScene,
        requests: &[WaterRequest],
        seconds: f64,
        budget: usize,
    ) -> WaterSyncReport {
        self.ordered_scratch.clear();
        if self.ordered_scratch.try_reserve(requests.len()).is_err() {
            return WaterSyncReport { deferred: requests.len(), ..Default::default() };
        }
        self.ordered_scratch.extend(requests.iter().copied().enumerate());
        let mut ordered = std::mem::take(&mut self.ordered_scratch);
        ordered.sort_unstable_by_key(|(index, request)| (request.id, Reverse(*index)));
        let mut previous = None;
        ordered.retain(|(_, request)| {
            if previous == Some(request.id) {
                false
            } else {
                previous = Some(request.id);
                true
            }
        });
        if let Some(cursor) = self.cursor {
            let split = ordered.partition_point(|(_, request)| request.id <= cursor);
            ordered.rotate_left(split);
        }
        let attempts = ordered.len().min(budget);
        let mut report = WaterSyncReport { deferred: ordered.len().saturating_sub(attempts), ..Default::default() };
        if report.updated.try_reserve_exact(attempts).is_err() || report.failed.try_reserve_exact(attempts).is_err() {
            report.deferred = ordered.len();
            self.ordered_scratch = ordered;
            return report;
        }
        for (_, request) in ordered.drain(..).take(attempts) {
            self.cursor = Some(request.id);
            match self.sync(renderer, scene, request.id, request.detail, seconds, request.appearance) {
                Ok(_) => report.updated.push(request.id),
                Err(error) => report.failed.push((request.id, error)),
            }
        }
        self.ordered_scratch = ordered;
        report
    }

    pub fn remove(&mut self, renderer: &mut ForwardRenderer, id: u32) -> Result<(), GpuError> {
        if let Some(entry) = self.surfaces.get(&id) {
            if renderer.water_surface(entry.gpu_id).is_some() {
                renderer.remove_water(entry.gpu_id)?;
            }
        }
        self.surfaces.remove(&id);
        Ok(())
    }

    pub fn clear(&mut self, renderer: &mut ForwardRenderer) -> Result<(), GpuError> {
        while let Some((&id, _)) = self.surfaces.first_key_value() {
            self.remove(renderer, id)?;
        }
        self.cursor = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use glam::DVec2;
    use gv_terrain::{lake::Lake, water::WaterSurface, water_scene::Surface};

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn uploads_updates_replaces_and_releases_lake() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), wgpu::TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let mut scene = WaterScene::default();
        scene.insert(
            1,
            Surface::Lake(
                Lake::new(vec![DVec2::ZERO, DVec2::X, DVec2::ONE, DVec2::Y], WaterSurface::new(0., vec![]).unwrap())
                    .unwrap(),
            ),
        );
        let mut view = AuthoredWaterView::new(DVec3::ZERO);
        let appearance = WaterAppearance { tint: [0.1, 0.4, 0.6, 0.5], refraction_pixels: 1. };
        let first = view.sync(&mut renderer, &scene, 1, MeshDetail::Lake(0), 0., appearance).unwrap();
        assert_eq!(first, view.sync(&mut renderer, &scene, 1, MeshDetail::Lake(0), 1., appearance).unwrap());
        let refined = view.sync(&mut renderer, &scene, 1, MeshDetail::Lake(1), 1., appearance).unwrap();
        assert_ne!(first, refined);
        assert!(renderer.water_surface(first).is_none());
        assert!(view.sync(&mut renderer, &scene, 99, MeshDetail::Lake(0), 0., appearance).is_err());
        let mut camera = WaterCamera::new(0.1).unwrap();
        assert!(view
            .sync_camera(&mut renderer, &scene, &mut camera, DVec3::new(0.5, -1., 0.5), 0., UnderwaterConfig::default())
            .unwrap()
            .is_some());
        assert!(view
            .sync_camera(&mut renderer, &scene, &mut camera, DVec3::new(2., 1., 2.), 0., UnderwaterConfig::default())
            .unwrap()
            .is_none());
        let requests = [
            WaterRequest { id: 99, detail: MeshDetail::Lake(0), appearance },
            WaterRequest { id: 1, detail: MeshDetail::Lake(0), appearance },
        ];
        let report = view.sync_batch(&mut renderer, &scene, &requests, 1., 1);
        assert_eq!(report.updated, [1]);
        assert_eq!(report.deferred, 1);
        let report = view.sync_batch(&mut renderer, &scene, &requests, 1., 1);
        assert_eq!(report.failed.len(), 1);
        assert_eq!(report.failed[0].0, 99);
        view.clear(&mut renderer).unwrap();
        assert!(renderer.water_surface(refined).is_none());
    }
}
