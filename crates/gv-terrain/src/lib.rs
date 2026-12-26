use glam::UVec2;
use std::collections::HashMap;

pub mod biome;
pub mod clipmap;
pub mod collision;
pub mod corridor;
pub mod deformation;
pub mod density_map;
pub mod erosion;
pub mod lake;
pub mod memory;
pub mod preview_light;
pub mod quadtree;
pub mod region_codec;
pub mod ripples;
pub mod river;
pub mod scatter;
pub mod scatter_profile;
pub mod seam;
pub mod shore_field;
pub mod spline;
pub mod streaming;
pub mod surface;
pub mod validation;
pub mod vegetation_exclusion;
pub mod virtual_texture;
pub mod water;
pub mod water_clock;
pub mod water_flow;
pub mod water_lod;
pub mod water_mask;
pub mod water_scene;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId(pub IVec2Compat);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IVec2Compat {
    pub x: i32,
    pub y: i32,
}

/// Map horizontal world coordinates to a region. Adjacent regions share border samples.
pub fn region_at(world_x: f64, world_z: f64, samples_per_side: u32) -> Option<RegionId> {
    let span = f64::from(samples_per_side.checked_sub(1)?);
    if span == 0.0 || !world_x.is_finite() || !world_z.is_finite() {
        return None;
    }
    let x = (world_x / span).floor();
    let y = (world_z / span).floor();
    let range = f64::from(i32::MIN)..=f64::from(i32::MAX);
    if !range.contains(&x) || !range.contains(&y) {
        return None;
    }
    Some(RegionId(IVec2Compat { x: x as i32, y: y as i32 }))
}

#[cfg(test)]
mod coordinate_tests {
    use super::*;

    #[test]
    fn maps_shared_borders_and_negative_coordinates() {
        assert_eq!(region_at(-0.01, 64.0, 65), Some(RegionId(IVec2Compat { x: -1, y: 1 })));
        assert_eq!(region_at(-64.0, 63.99, 65), Some(RegionId(IVec2Compat { x: -1, y: 0 })));
        assert_eq!(region_at(-64.01, 0.0, 65), Some(RegionId(IVec2Compat { x: -2, y: 0 })));
    }

    #[test]
    fn rejects_invalid_coordinates_and_dimensions() {
        assert!(region_at(0.0, 0.0, 1).is_none());
        assert!(region_at(f64::NAN, 0.0, 65).is_none());
        assert!(region_at(f64::from(i32::MAX) + 1.0, 0.0, 2).is_none());
    }
}

#[derive(Debug, Clone)]
pub struct TerrainRegion {
    pub id: RegionId,
    pub resolution: UVec2,
    pub heights: Vec<f32>,
    pub control: Vec<[u8; 4]>,
    pub holes: Vec<bool>,
}

impl TerrainRegion {
    pub fn new(id: RegionId, resolution: UVec2) -> Self {
        let count = (resolution.x as usize).checked_mul(resolution.y as usize).expect("region size overflow");
        Self { id, resolution, heights: vec![0.0; count], control: vec![[0; 4]; count], holes: vec![false; count] }
    }
}

impl TerrainRegion {
    /// Adjacent regions duplicate one border row. A hole masks the quad at its low corner.
    pub fn geometry(&self) -> (Vec<[f32; 3]>, Vec<[i32; 3]>) {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        self.geometry_into(&mut points, &mut faces);
        (points, faces)
    }

    /// Rebuild geometry in reusable buffers. Invalid terrain clears both outputs.
    pub fn geometry_into(&self, points: &mut Vec<[f32; 3]>, faces: &mut Vec<[i32; 3]>) -> bool {
        points.clear();
        faces.clear();
        let [w, h] = self.resolution.to_array();
        if w < 2 || h < 2 || u64::from(w) * u64::from(h) > i32::MAX as u64 {
            return false;
        }
        let count = u64::from(w) * u64::from(h);
        if self.heights.len() != count as usize
            || self.holes.len() != count as usize
            || self.heights.iter().any(|height| !height.is_finite())
        {
            return false;
        }
        let width = w as usize;
        let origin_x = self.id.0.x as f32 * (w - 1) as f32;
        let origin_z = self.id.0.y as f32 * (h - 1) as f32;
        points.reserve(self.heights.len());
        for (z, row) in self.heights.chunks_exact(width).enumerate() {
            let world_z = origin_z + z as f32;
            for (x, &height) in row.iter().enumerate() {
                points.push([origin_x + x as f32, height, world_z]);
            }
        }
        // Count only drawable cells so sparse terrain does not reserve a
        // full dense mesh. Each cell emits exactly two triangles.
        let cell_count = self
            .holes
            .chunks_exact(width)
            .take(h as usize - 1)
            .map(|row| row[..width - 1].iter().filter(|&&hole| !hole).count())
            .sum::<usize>();
        faces.reserve(cell_count * 2);
        for (z, row) in self.holes.chunks_exact(width).take(h as usize - 1).enumerate() {
            for (x, &hole) in row[..width - 1].iter().enumerate() {
                if !hole {
                    let a = (z * width + x) as i32;
                    let b = a + w as i32;
                    faces.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
                }
            }
        }
        true
    }

    pub fn brush(&mut self, center: UVec2, radius: u32, lift: f32, paint: Option<[u8; 4]>) -> usize {
        if !lift.is_finite() || center.cmpge(self.resolution).any() {
            return 0;
        }
        let Some(count) = (self.resolution.x as usize).checked_mul(self.resolution.y as usize) else { return 0 };
        if self.heights.len() != count || self.control.len() != count {
            return 0;
        }
        let mut count = 0;
        for y in center.y.saturating_sub(radius)..=center.y.saturating_add(radius).min(self.resolution.y - 1) {
            for x in center.x.saturating_sub(radius)..=center.x.saturating_add(radius).min(self.resolution.x - 1) {
                let dist = UVec2::new(x, y).as_vec2().distance(center.as_vec2());
                if dist > radius as f32 {
                    continue;
                }
                let i = y as usize * self.resolution.x as usize + x as usize;
                let height = self.heights[i] + lift * (1. - dist / (radius as f32 + 1.));
                if !height.is_finite() {
                    continue;
                }
                self.heights[i] = height;
                if let Some(c) = paint {
                    self.control[i] = c
                }
                count += 1;
            }
        }
        count
    }
}

#[test]
fn geometry_reuses_buffers_and_clears_invalid_output() {
    let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(4));
    let (mut points, mut faces) = region.geometry();
    let capacities = (points.capacity(), faces.capacity());
    assert!(region.geometry_into(&mut points, &mut faces));
    assert_eq!((points.clone(), faces.clone()), region.geometry());
    assert_eq!((points.capacity(), faces.capacity()), capacities);
    region.heights.pop();
    assert!(!region.geometry_into(&mut points, &mut faces));
    assert!(points.is_empty() && faces.is_empty());
}

#[test]
fn geometry_preserves_winding_and_holes_on_rectangular_regions() {
    for resolution in [UVec2::new(2, 2), UVec2::new(7, 4), UVec2::new(4, 9)] {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: -3, y: 5 }), resolution);
        for (i, height) in region.heights.iter_mut().enumerate() {
            *height = i as f32 * 0.25;
        }
        for (i, hole) in region.holes.iter_mut().enumerate() {
            *hole = i % 3 == 1;
        }
        let (points, faces) = region.geometry();
        let mut expected = Vec::new();
        for z in 0..resolution.y - 1 {
            for x in 0..resolution.x - 1 {
                let a = (z * resolution.x + x) as i32;
                if !region.holes[a as usize] {
                    let b = a + resolution.x as i32;
                    expected.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
                }
            }
        }
        assert_eq!(faces, expected);
        assert_eq!(points.len(), region.heights.len());
        for (i, point) in points.iter().enumerate() {
            assert_eq!(point[1], region.heights[i]);
        }
    }
}

#[test]
fn malformed_terrain_cannot_panic_geometry_or_brush() {
    let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3));
    region.heights.pop();
    assert_eq!(region.geometry(), (vec![], vec![]));
    assert_eq!(region.brush(UVec2::ZERO, 1, 1., None), 0);
    region.heights.push(0.);
    region.heights[0] = f32::MAX;
    region.brush(UVec2::ZERO, 0, f32::MAX, Some([1; 4]));
    assert_eq!(region.heights[0], f32::MAX);
    assert_eq!(region.control[0], [0; 4]);
    region.heights[1] = f32::NAN;
    assert_eq!(region.geometry(), (vec![], vec![]));
}

#[test]
fn clipped_brush_and_hole() {
    let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: -1, y: 0 }), UVec2::splat(3));
    assert_eq!(r.brush(UVec2::ZERO, 1, 2., Some([1, 2, 3, 4])), 3);
    r.holes[1] = true;
    let (v, f) = r.geometry();
    assert_eq!(v[0], [-2., 2., 0.]);
    assert_eq!(r.control[1], [1, 2, 3, 4]);
    assert_eq!(f.len(), 6);
}

#[derive(Debug, Default)]
pub struct TerrainStore {
    regions: HashMap<RegionId, TerrainRegion>,
}

impl TerrainStore {
    pub fn insert(&mut self, region: TerrainRegion) {
        self.regions.insert(region.id, region);
    }
    pub fn get(&self, id: RegionId) -> Option<&TerrainRegion> {
        self.regions.get(&id)
    }
    /// Request nearby regions first, with stable row and column tie breaking.
    pub fn prioritized_clipmap_requests(&self, center: RegionId, radius: i32) -> Vec<RegionId> {
        let mut requests = self.clipmap_requests(center, radius);
        requests.sort_unstable_by_key(|id| {
            let x = i64::from(id.0.x) - i64::from(center.0.x);
            let y = i64::from(id.0.y) - i64::from(center.0.y);
            (x * x + y * y, id.0.y, id.0.x)
        });
        requests
    }

    /// Prioritized regions that are not currently resident in this store.
    pub fn missing_clipmap_requests(&self, center: RegionId, radius: i32) -> Vec<RegionId> {
        self.prioritized_clipmap_requests(center, radius)
            .into_iter()
            .filter(|id| !self.regions.contains_key(id))
            .collect()
    }

    /// Enumerate the square around the center. Radii outside 0..=64 return
    /// no requests, matching the region streamer's limit. Coordinates beyond
    /// the representable region grid are skipped.
    pub fn clipmap_requests(&self, center: RegionId, radius: i32) -> Vec<RegionId> {
        if !(0..=64).contains(&radius) {
            return Vec::new();
        }
        (-radius..=radius)
            .flat_map(|y| {
                (-radius..=radius).filter_map(move |x| {
                    Some(RegionId(IVec2Compat { x: center.0.x.checked_add(x)?, y: center.0.y.checked_add(y)? }))
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod request_tests {
    use super::*;

    #[test]
    fn missing_requests_skip_resident_regions() {
        let mut store = TerrainStore::default();
        let center = RegionId(IVec2Compat { x: 0, y: 0 });
        store.insert(TerrainRegion::new(center, UVec2::splat(2)));
        let requests = store.missing_clipmap_requests(center, 1);
        assert_eq!(requests.len(), 8);
        assert!(!requests.contains(&center));
        assert!(store.missing_clipmap_requests(center, 0).is_empty());
    }

    #[test]
    fn prioritized_requests_start_at_center_and_are_stable_at_edges() {
        let store = TerrainStore::default();
        let center = RegionId(IVec2Compat { x: i32::MAX, y: i32::MIN });
        let requests = store.prioritized_clipmap_requests(center, 2);
        assert_eq!(requests[0], center);
        assert_eq!(requests.len(), 9);
        let distance = |id: &RegionId| {
            let x = i64::from(id.0.x) - i64::from(center.0.x);
            let y = i64::from(id.0.y) - i64::from(center.0.y);
            x * x + y * y
        };
        assert!(requests.windows(2).all(|w| distance(&w[0]) <= distance(&w[1])));
        assert_eq!(requests, store.prioritized_clipmap_requests(center, 2));
        assert!(store.prioritized_clipmap_requests(center, -1).is_empty());
    }

    #[test]
    fn clipmap_requests_validate_radius_and_grid_edges() {
        let store = TerrainStore::default();
        let center = RegionId(IVec2Compat { x: i32::MAX, y: i32::MIN });
        assert_eq!(store.clipmap_requests(center, 0), vec![center]);
        assert_eq!(store.clipmap_requests(center, 1).len(), 4);
        assert!(store.clipmap_requests(center, i32::MIN).is_empty());
        assert!(store.clipmap_requests(center, 65).is_empty());
        let origin = RegionId(IVec2Compat { x: 0, y: 0 });
        assert_eq!(store.clipmap_requests(origin, 2).len(), 25);
    }
}

pub mod heightfield;

/// World-space bounds of the rendered terrain surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainBounds {
    pub min: glam::DVec3,
    pub max: glam::DVec3,
}

impl TerrainBounds {
    /// Test inward-facing world-space planes, where dot(normal, point) + d >= 0
    /// is inside. Invalid bounds or planes return None.
    pub fn intersects_frustum(self, planes: &[glam::DVec4; 6]) -> Option<bool> {
        if !self.min.is_finite() || !self.max.is_finite() || self.min.cmpgt(self.max).any() {
            return None;
        }
        for plane in planes {
            let normal = plane.truncate();
            if !plane.is_finite() || normal.length_squared() == 0. {
                return None;
            }
        }
        Some(self.intersects_validated_frustum(planes))
    }

    /// Test bounds against finite planes with nonzero normals.
    /// The bounds must also be finite and ordered.
    pub fn intersects_validated_frustum(self, planes: &[glam::DVec4; 6]) -> bool {
        debug_assert!(self.min.is_finite() && self.max.is_finite() && self.min.cmple(self.max).all());
        debug_assert!(planes.iter().all(|plane| plane.is_finite() && plane.truncate().length_squared() > 0.));
        planes.iter().all(|plane| {
            let normal = plane.truncate();
            let positive = glam::DVec3::new(
                if normal.x >= 0. { self.max.x } else { self.min.x },
                if normal.y >= 0. { self.max.y } else { self.min.y },
                if normal.z >= 0. { self.max.z } else { self.min.z },
            );
            normal.dot(positive) + plane.w >= 0.
        })
    }

    /// Squared distance to the box, or None for a non-finite query.
    pub fn distance_squared(self, point: glam::DVec3) -> Option<f64> {
        if !point.is_finite() || !self.min.is_finite() || !self.max.is_finite() || self.min.cmpgt(self.max).any() {
            return None;
        }
        let nearest = point.clamp(self.min, self.max);
        let distance = point.distance_squared(nearest);
        distance.is_finite().then_some(distance)
    }
}

impl TerrainRegion {
    /// Bounds of all visible quads in this region.
    pub fn surface_bounds(&self) -> Option<TerrainBounds> {
        if self.resolution.min_element() < 2 {
            return None;
        }
        self.surface_bounds_in(UVec2::ZERO, self.resolution - UVec2::ONE)
    }

    /// Bounds for a half-open rectangle of quad coordinates. Empty, invalid
    /// and fully holed rectangles have no surface bounds.
    pub fn surface_bounds_in(&self, min: UVec2, max: UVec2) -> Option<TerrainBounds> {
        let [w, h] = self.resolution.to_array();
        let count = (w as usize).checked_mul(h as usize)?;
        if w < 2
            || h < 2
            || count > 2_000_000
            || self.heights.len() != count
            || self.holes.len() != count
            || min.cmpge(max).any()
            || max.x >= w
            || max.y >= h
        {
            return None;
        }
        let anchor_x = f64::from(self.id.0.x) * f64::from(w - 1);
        let anchor_z = f64::from(self.id.0.y) * f64::from(h - 1);
        let mut bounds: Option<TerrainBounds> = None;
        for z in min.y..max.y {
            for x in min.x..max.x {
                let i = z as usize * w as usize + x as usize;
                if self.holes[i] {
                    continue;
                }
                for (dx, dz) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                    let height = self.heights[i + dz * w as usize + dx];
                    if !height.is_finite() {
                        return None;
                    }
                    let point = glam::DVec3::new(
                        anchor_x + f64::from(x) + dx as f64,
                        f64::from(height),
                        anchor_z + f64::from(z) + dz as f64,
                    );
                    match &mut bounds {
                        Some(bounds) => {
                            bounds.min = bounds.min.min(point);
                            bounds.max = bounds.max.max(point);
                        }
                        None => bounds = Some(TerrainBounds { min: point, max: point }),
                    }
                }
            }
        }
        bounds
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;
    #[test]
    fn bounds_respect_holes_and_large_coordinates() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: i32::MAX, y: -2 }), UVec2::splat(3));
        region.heights[8] = 12.;
        region.holes[4] = true;
        let bounds = region.surface_bounds().unwrap();
        assert_eq!(bounds.max.y, 0.);
        assert_eq!(bounds.min.x, f64::from(i32::MAX) * 2.);
        assert_eq!(bounds.distance_squared(bounds.min).unwrap(), 0.);
        let mut planes = [glam::DVec4::new(0., 1., 0., 1.); 6];
        assert_eq!(bounds.intersects_frustum(&planes), Some(true));
        assert!(bounds.intersects_validated_frustum(&planes));
        planes[0] = glam::DVec4::new(0., 1., 0., -1.);
        assert_eq!(bounds.intersects_frustum(&planes), Some(false));
        assert!(!bounds.intersects_validated_frustum(&planes));
        planes[0] = glam::DVec4::ZERO;
        assert_eq!(bounds.intersects_frustum(&planes), None);
        assert!(region.surface_bounds_in(UVec2::ONE, UVec2::splat(2)).is_none());
        assert!(region.surface_bounds_in(UVec2::ZERO, UVec2::splat(3)).is_none());
        region.heights[0] = f32::NAN;
        assert!(region.surface_bounds().is_none());
    }
}
pub mod cell;
