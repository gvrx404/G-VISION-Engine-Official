//! Unified authored water surfaces for world queries and rendering.
use crate::{
    lake::Lake,
    river::River,
    water::{WaterBody, WaterMesh, WaterSample},
};
use glam::{DVec2, DVec3};
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub enum Surface {
    Body(WaterBody),
    Lake(Lake),
    River(Box<River>),
}

#[derive(Debug, Clone, Copy)]
pub struct SurfaceHit {
    pub id: u32,
    pub sample: WaterSample,
    /// Horizontal world-space fluid velocity in meters per second.
    pub current: DVec2,
}

/// A water column bounded by the sampled surface and terrain bed.
#[derive(Debug, Clone, Copy)]
pub struct WaterColumn {
    pub hit: SurfaceHit,
    pub bed: f64,
}

impl WaterColumn {
    pub fn depth(self) -> f64 {
        self.hit.sample.height - self.bed
    }

    /// Includes the surface and bed.
    pub fn contains(self, height: f64) -> bool {
        height.is_finite() && height >= self.bed && height <= self.hit.sample.height
    }

    /// Length of the overlap with a vertical interval, in meters.
    pub fn overlap(self, bottom: f64, top: f64) -> Option<f64> {
        if !bottom.is_finite() || !top.is_finite() || bottom > top {
            return None;
        }
        Some((top.min(self.hit.sample.height) - bottom.max(self.bed)).max(0.))
    }
}

/// Camera immersion with separate entry and exit thresholds.
#[derive(Debug, Clone, Copy)]
pub struct WaterCamera {
    margin: f64,
    surface: Option<u32>,
}

impl WaterCamera {
    pub fn new(margin: f64) -> Option<Self> {
        (margin.is_finite() && margin >= 0.).then_some(Self { margin, surface: None })
    }

    pub fn surface(&self) -> Option<u32> {
        self.surface
    }

    /// Return the sampled surface and signed depth while immersed.
    /// Enter below the surface by the margin and exit above it by the margin.
    pub fn update(&mut self, scene: &WaterScene, camera: DVec3, seconds: f64) -> Option<(SurfaceHit, f64)> {
        if !camera.is_finite() || !seconds.is_finite() {
            self.surface = None;
            return None;
        }
        let Some(hit) = scene.sample(DVec2::new(camera.x, camera.z), seconds) else {
            self.surface = None;
            return None;
        };
        let depth = hit.sample.height - camera.y;
        let threshold = if self.surface == Some(hit.id) { -self.margin } else { self.margin };
        if depth.is_finite() && depth >= threshold {
            self.surface = Some(hit.id);
            Some((hit, depth))
        } else {
            self.surface = None;
            None
        }
    }
}

#[derive(Debug)]
struct BoundsEntry {
    id: u32,
    min: DVec2,
    max: DVec2,
    prefix_max_x: f64,
}

#[derive(Debug, Default)]
pub struct WaterScene {
    surfaces: BTreeMap<u32, Surface>,
    bounds: OnceLock<Vec<BoundsEntry>>,
}

impl WaterScene {
    pub fn insert(&mut self, id: u32, surface: Surface) -> Option<Surface> {
        self.bounds.take();
        self.surfaces.insert(id, surface)
    }

    pub fn remove(&mut self, id: u32) -> Option<Surface> {
        self.bounds.take();
        self.surfaces.remove(&id)
    }

    fn bounds_index(&self) -> &[BoundsEntry] {
        self.bounds.get_or_init(|| {
            let mut entries: Vec<_> = self
                .surfaces
                .iter()
                .map(|(&id, surface)| {
                    let [min, max] = match surface {
                        Surface::Body(body) => body.bounds(),
                        Surface::Lake(lake) => lake.bounds(),
                        Surface::River(river) => river.bounds(),
                    };
                    BoundsEntry { id, min, max, prefix_max_x: max.x }
                })
                .collect();
            entries.sort_by(|a, b| a.min.x.total_cmp(&b.min.x).then(a.id.cmp(&b.id)));
            let mut max_x = f64::NEG_INFINITY;
            for entry in &mut entries {
                max_x = max_x.max(entry.max.x);
                entry.prefix_max_x = max_x;
            }
            entries
        })
    }

    /// Select the highest surface. Equal heights select the smaller ID.
    pub fn sample(&self, point: DVec2, seconds: f64) -> Option<SurfaceHit> {
        if !point.is_finite() || !seconds.is_finite() {
            return None;
        }
        let mut best: Option<SurfaceHit> = None;
        let bounds = self.bounds_index();
        let end = bounds.partition_point(|entry| entry.min.x <= point.x);
        for entry in bounds[..end].iter().rev() {
            if entry.prefix_max_x < point.x {
                break;
            }
            if entry.max.x < point.x || entry.min.y > point.y || entry.max.y < point.y {
                continue;
            }
            let id = entry.id;
            let surface = &self.surfaces[&id];
            let hit = match surface {
                Surface::Body(body) if body.contains(point) => {
                    body.surface.sample(point, seconds).map(|s| (s, DVec2::ZERO))
                }
                Surface::Body(_) => None,
                Surface::Lake(lake) => lake.sample(point, seconds).map(|s| (s, DVec2::ZERO)),
                Surface::River(river) => river
                    .sample(point)
                    .map(|s| (WaterSample { height: s.height, normal: s.normal, vertical_velocity: 0. }, s.velocity)),
            };
            if let Some((sample, current)) = hit {
                if best
                    .is_none_or(|b| sample.height > b.sample.height || (sample.height == b.sample.height && id < b.id))
                {
                    best = Some(SurfaceHit { id, sample, current });
                }
            }
        }
        best
    }

    /// Sample the selected surface with the shared localized ripple events.
    pub fn sample_with_ripples(
        &self,
        point: DVec2,
        seconds: f64,
        ripples: &crate::ripples::Ripples,
    ) -> Option<SurfaceHit> {
        let mut hit = self.sample(point, seconds)?;
        hit.sample = hit.sample.with_ripple(ripples.sample(point, seconds)?)?;
        Some(hit)
    }

    /// Return a wet column when the terrain bed is known and below the surface.
    pub fn column(&self, point: DVec2, seconds: f64, bed: f64) -> Option<WaterColumn> {
        if !bed.is_finite() {
            return None;
        }
        let hit = self.sample(point, seconds)?;
        (hit.sample.height > bed && (hit.sample.height - bed).is_finite()).then_some(WaterColumn { hit, bed })
    }

    /// Sample terrain bed heights and water columns in matching order.
    /// Mismatched lengths or invalid time leave the output unchanged.
    pub fn columns_into(
        &self,
        points: &[DVec2],
        beds: &[f64],
        seconds: f64,
        output: &mut Vec<Option<WaterColumn>>,
    ) -> Option<usize> {
        if points.len() != beds.len() || !seconds.is_finite() {
            return None;
        }
        output.clear();
        output.reserve(points.len());
        let mut wet = 0;
        for (&point, &bed) in points.iter().zip(beds) {
            let column = self.column(point, seconds, bed);
            wet += usize::from(column.is_some());
            output.push(column);
        }
        Some(wet)
    }

    /// Sample many world-space points into reusable storage. Invalid points
    /// produce None. A nonfinite time leaves the output unchanged.
    pub fn sample_into(&self, points: &[DVec2], seconds: f64, output: &mut Vec<Option<SurfaceHit>>) -> Option<usize> {
        if !seconds.is_finite() {
            return None;
        }
        output.clear();
        output.reserve(points.len());
        let mut hits = 0;
        for &point in points {
            let hit = self.sample(point, seconds);
            hits += usize::from(hit.is_some());
            output.push(hit);
        }
        Some(hits)
    }

    /// Batch ripple-aware samples into reusable storage. Invalid points produce
    /// None. Invalid time leaves the output unchanged.
    pub fn sample_with_ripples_into(
        &self,
        points: &[DVec2],
        seconds: f64,
        ripples: &crate::ripples::Ripples,
        output: &mut Vec<Option<SurfaceHit>>,
    ) -> Option<usize> {
        if !seconds.is_finite() {
            return None;
        }
        output.clear();
        output.reserve(points.len());
        let mut hits = 0;
        for &point in points {
            let hit = self.sample_with_ripples(point, seconds, ripples);
            hits += usize::from(hit.is_some());
            output.push(hit);
        }
        Some(hits)
    }

    /// Sample a body grid into reusable vertex buffers without rebuilding indices.
    pub fn body_vertices_with_ripples_into(
        &self,
        id: u32,
        cells: [u32; 2],
        origin: DVec3,
        seconds: f64,
        ripples: &crate::ripples::Ripples,
        output: &mut crate::water::WaterVertices,
    ) -> Option<()> {
        let Surface::Body(body) = self.surfaces.get(&id)? else { return None };
        let [min, max] = body.bounds();
        body.surface.grid_vertices_with_ripples_into(min, max, cells, origin, seconds, Some(ripples), output)
    }

    /// Build a surface mesh with the same ripple events used by scene queries.
    /// Ripple displacement is evaluated at each mesh vertex in world coordinates.
    pub fn mesh_with_ripples(
        &self,
        id: u32,
        origin: DVec3,
        seconds: f64,
        detail: MeshDetail,
        ripples: &crate::ripples::Ripples,
    ) -> Option<WaterMesh> {
        let mut mesh = self.mesh(id, origin, seconds, detail)?;
        for (position, normal) in mesh.positions.iter_mut().zip(&mut mesh.normals) {
            let local = glam::Vec3::from_array(*position);
            let world = origin + local.as_dvec3();
            let ripple = ripples.sample(DVec2::new(world.x, world.z), seconds)?;
            let sample = WaterSample {
                height: world.y,
                normal: glam::Vec3::from_array(*normal).as_dvec3(),
                vertical_velocity: 0.,
            }
            .with_ripple(ripple)?;
            let displaced = (local.as_dvec3() + DVec3::Y * ripple.height).as_vec3();
            let updated_normal = sample.normal.as_vec3();
            if !displaced.is_finite() || !updated_normal.is_finite() {
                return None;
            }
            *position = displaced.to_array();
            *normal = updated_normal.to_array();
        }
        Some(mesh)
    }

    /// Build a mesh using the resolution appropriate to the authored surface.
    /// Body resolution is in cells, lake resolution in subdivision levels,
    /// and river resolution in meters between ribbon sections.
    pub fn mesh(&self, id: u32, origin: DVec3, seconds: f64, detail: MeshDetail) -> Option<WaterMesh> {
        match (self.surfaces.get(&id)?, detail) {
            (Surface::Body(body), MeshDetail::Body(cells)) => body.grid(cells, origin, seconds),
            (Surface::Lake(lake), MeshDetail::Lake(levels)) => lake.subdivided_mesh(origin, seconds, levels),
            (Surface::River(river), MeshDetail::River(spacing)) if seconds.is_finite() => river.mesh(spacing, origin),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum MeshDetail {
    Body([u32; 2]),
    Lake(u32),
    River(f64),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{spline::Bezier, water::WaterSurface};

    #[test]
    fn batch_columns_preserve_output_on_invalid_input() {
        let mut scene = WaterScene::default();
        scene.insert(
            1,
            Surface::Body(
                WaterBody::new(DVec2::ZERO, DVec2::splat(2.), WaterSurface::new(2., vec![]).unwrap()).unwrap(),
            ),
        );
        let points = [DVec2::ONE, DVec2::ONE, DVec2::ONE, DVec2::splat(5.)];
        let mut columns = Vec::with_capacity(8);
        assert_eq!(scene.columns_into(&points, &[0., 2., f64::NAN, 0.], 0., &mut columns), Some(1));
        assert_eq!(columns[0].unwrap().depth(), 2.);
        assert!(columns[1..].iter().all(Option::is_none));
        let capacity = columns.capacity();
        assert_eq!(scene.columns_into(&points, &[], 0., &mut columns), None);
        assert_eq!(scene.columns_into(&[], &[], f64::NAN, &mut columns), None);
        assert_eq!(columns.len(), 4);
        assert_eq!(columns.capacity(), capacity);
    }

    #[test]
    fn camera_immersion_hysteresis_and_missing_water() {
        let mut scene = WaterScene::default();
        scene.insert(
            1,
            Surface::Body(
                WaterBody::new(DVec2::ZERO, DVec2::splat(10.), WaterSurface::new(2., vec![]).unwrap()).unwrap(),
            ),
        );
        let mut camera = WaterCamera::new(0.2).unwrap();
        assert!(WaterCamera::new(f64::NAN).is_none());
        assert!(camera.update(&scene, DVec3::new(1., 1.9, 1.), 0.).is_none());
        assert!(camera.update(&scene, DVec3::new(1., 1.7, 1.), 0.).is_some());
        assert!(camera.update(&scene, DVec3::new(1., 2.1, 1.), 0.).is_some());
        assert!(camera.update(&scene, DVec3::new(1., 2.3, 1.), 0.).is_none());
        assert!(camera.update(&scene, DVec3::new(1., 1., 1.), 0.).is_some());
        assert!(camera.update(&scene, DVec3::new(20., 1., 1.), 0.).is_none());
        assert_eq!(camera.surface(), None);
    }

    #[test]
    fn water_columns_clip_vertical_intervals_to_the_bed() {
        let mut scene = WaterScene::default();
        scene.insert(
            1,
            Surface::Body(
                WaterBody::new(DVec2::ZERO, DVec2::splat(5.), WaterSurface::new(3., vec![]).unwrap()).unwrap(),
            ),
        );
        let column = scene.column(DVec2::ONE, 0., 1.).unwrap();
        assert_eq!(column.depth(), 2.);
        assert!(column.contains(1.) && column.contains(3.) && !column.contains(0.));
        assert_eq!(column.overlap(0., 2.), Some(1.));
        assert_eq!(column.overlap(4., 5.), Some(0.));
        assert_eq!(column.overlap(2., 1.), None);
        assert!(scene.column(DVec2::ONE, 0., 3.).is_none());
        assert!(scene.column(DVec2::ONE, 0., f64::NAN).is_none());
    }

    #[test]
    fn ripple_mesh_matches_scene_samples_at_vertices() {
        use crate::ripples::{Ripple, Ripples};
        let mut scene = WaterScene::default();
        let body = WaterBody::new(DVec2::ZERO, DVec2::splat(4.), WaterSurface::new(2., vec![]).unwrap()).unwrap();
        scene.insert(1, Surface::Body(body));
        let mut ripples = Ripples::default();
        assert!(ripples.push(Ripple {
            center: DVec2::ONE,
            start: 0.,
            amplitude: 0.2,
            wavelength: 2.,
            speed: 0.5,
            radius: 4.,
            lifetime: 5.,
        }));
        let origin = DVec3::new(1., 1., 1.);
        let mut samples = Vec::with_capacity(8);
        let points = [DVec2::ONE, DVec2::splat(10.), DVec2::splat(f64::NAN)];
        assert_eq!(scene.sample_with_ripples_into(&points, 1., &ripples, &mut samples), Some(1));
        let capacity = samples.capacity();
        assert!(samples[0].is_some() && samples[1].is_none() && samples[2].is_none());
        assert_eq!(scene.sample_with_ripples_into(&[], f64::NAN, &ripples, &mut samples), None);
        assert_eq!(samples.len(), 3);
        assert_eq!(samples.capacity(), capacity);
        let mesh = scene.mesh_with_ripples(1, origin, 1., MeshDetail::Body([2, 2]), &ripples).unwrap();
        let mut vertices = crate::water::WaterVertices::default();
        scene.body_vertices_with_ripples_into(1, [2, 2], origin, 1., &ripples, &mut vertices).unwrap();
        assert_eq!(vertices.positions, mesh.positions);
        for (a, b) in vertices.normals.iter().zip(&mesh.normals) {
            assert!((glam::Vec3::from_array(*a) - glam::Vec3::from_array(*b)).length() < 1e-5);
        }
        for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
            let world = origin + glam::Vec3::from_array(*p).as_dvec3();
            // The mesh includes its maximum boundary, which is outside the half-open body.
            if let Some(hit) = scene.sample_with_ripples(DVec2::new(world.x, world.z), 1., &ripples) {
                assert!((world.y - hit.sample.height).abs() < 1e-5);
                assert!((glam::Vec3::from_array(*n).as_dvec3() - hit.sample.normal).length() < 1e-5);
            }
        }
        assert!(scene.mesh_with_ripples(1, origin, f64::NAN, MeshDetail::Body([2, 2]), &ripples).is_none());
    }

    #[test]
    fn batch_sampling_reuses_storage_and_invalidates_bounds() {
        let mut scene = WaterScene::default();
        let surface = || WaterSurface::new(2., vec![]).unwrap();
        scene.insert(7, Surface::Body(WaterBody::new(DVec2::ZERO, DVec2::splat(2.), surface()).unwrap()));
        let points = [DVec2::ONE, DVec2::splat(5.), DVec2::splat(f64::NAN)];
        let mut results = Vec::with_capacity(8);
        assert_eq!(scene.sample_into(&points, 0., &mut results), Some(1));
        let capacity = results.capacity();
        assert!(results[0].is_some() && results[1].is_none() && results[2].is_none());
        assert_eq!(scene.sample_into(&[], f64::NAN, &mut results), None);
        assert_eq!(results.len(), 3);
        scene.insert(7, Surface::Body(WaterBody::new(DVec2::splat(4.), DVec2::splat(6.), surface()).unwrap()));
        assert_eq!(scene.sample_into(&points, 0., &mut results), Some(1));
        assert!(results[0].is_none() && results[1].is_some());
        assert_eq!(results.capacity(), capacity);
    }

    #[test]
    fn resolves_overlaps_and_dispatches_meshes() {
        let mut scene = WaterScene::default();
        let body = WaterBody::new(DVec2::ZERO, DVec2::splat(10.), WaterSurface::new(1., vec![]).unwrap()).unwrap();
        scene.insert(5, Surface::Body(body.clone()));
        scene.insert(2, Surface::Body(body));
        let river = River::new(
            Bezier {
                points: [DVec2::new(0., 5.), DVec2::new(3., 5.), DVec2::new(6., 5.), DVec2::new(9., 5.)],
                width: [2., 2.],
            },
            [2.; 4],
            3.,
        )
        .unwrap();
        scene.insert(8, Surface::River(Box::new(river)));
        assert_eq!(scene.sample(DVec2::new(4.5, 1.), 0.).unwrap().id, 2);
        let hit = scene.sample(DVec2::new(4.5, 5.), 0.).unwrap();
        assert_eq!(hit.id, 8);
        assert_eq!(hit.current, DVec2::new(3., 0.));
        assert!(scene.mesh(8, DVec3::ZERO, 0., MeshDetail::Lake(1)).is_none());
        assert!(scene.mesh(8, DVec3::ZERO, 0., MeshDetail::River(1.)).is_some());
        scene.remove(8);
        assert_eq!(scene.sample(DVec2::new(4.5, 5.), 0.).unwrap().id, 2);
        scene.remove(2);
        assert_eq!(scene.sample(DVec2::new(4.5, 5.), 0.).unwrap().id, 5);
        scene.remove(5);
        assert!(scene.sample(DVec2::new(4.5, 5.), 0.).is_none());
    }
}
