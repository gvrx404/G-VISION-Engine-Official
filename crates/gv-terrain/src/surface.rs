//! Triangle surface queries in region-local sample coordinates.
use crate::TerrainRegion;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSample {
    pub height: f64,
    pub dx: f64,
    pub dz: f64,
}

/// Sample the same triangles used by terrain geometry and collision.
/// Coordinates use a half-open region domain, with one unit per sample.
/// The diagonal belongs to the positive Z triangle. Holes mask whole quads.
pub fn sample(region: &TerrainRegion, x: f64, z: f64) -> Option<SurfaceSample> {
    let [w, h] = region.resolution.to_array();
    if w < 2
        || h < 2
        || !x.is_finite()
        || !z.is_finite()
        || x < 0.
        || z < 0.
        || x >= f64::from(w - 1)
        || z >= f64::from(h - 1)
    {
        return None;
    }
    let ix = x.floor() as usize;
    let iz = z.floor() as usize;
    let stride = w as usize;
    let a = iz.checked_mul(stride)?.checked_add(ix)?;
    if *region.holes.get(a)? {
        return None;
    }
    let h00 = f64::from(*region.heights.get(a)?);
    let h11 = f64::from(*region.heights.get(a.checked_add(stride)?.checked_add(1)?)?);
    let (u, v) = (x - ix as f64, z - iz as f64);
    let (height, dx, dz) = if v >= u {
        let h01 = f64::from(*region.heights.get(a.checked_add(stride)?)?);
        (h00 * (1. - v) + h01 * (v - u) + h11 * u, h11 - h01, h01 - h00)
    } else {
        let h10 = f64::from(*region.heights.get(a.checked_add(1)?)?);
        (h00 * (1. - u) + h11 * v + h10 * (u - v), h10 - h00, h11 - h10)
    };
    (height.is_finite() && dx.is_finite() && dz.is_finite()).then_some(SurfaceSample { height, dx, dz })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn samples_both_mesh_triangles_and_holes() {
        let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::new(3, 2));
        r.heights = vec![0., 2., 0., 4., 8., 0.];
        assert_eq!(sample(&r, 0.25, 0.75), Some(SurfaceSample { height: 4., dx: 4., dz: 4. }));
        assert_eq!(sample(&r, 0.75, 0.25), Some(SurfaceSample { height: 3., dx: 2., dz: 6. }));
        assert_eq!(sample(&r, 0.5, 0.5).unwrap().dz, 4.);
        r.holes[0] = true;
        assert!(sample(&r, 0.1, 0.1).is_none());
        assert!(sample(&r, 1.1, 0.1).is_some());
    }

    #[test]
    fn rejects_edges_invalid_samples_and_malformed_buffers() {
        let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
        for (x, z) in [(1., 0.), (0., 1.), (-0.1, 0.), (f64::NAN, 0.), (0., f64::INFINITY)] {
            assert!(sample(&r, x, z).is_none());
        }
        r.heights[3] = f32::NAN;
        assert!(sample(&r, 0.5, 0.5).is_none());
        r.heights.clear();
        assert!(sample(&r, 0., 0.).is_none());
    }
}

/// Interpolate the four material channels on the same triangle as the surface.
/// Zero total weight defaults to the first layer.
pub fn material_weights(region: &TerrainRegion, x: f64, z: f64) -> Option<[f32; 4]> {
    sample(region, x, z)?;
    let stride = region.resolution.x as usize;
    let ix = x.floor() as usize;
    let iz = z.floor() as usize;
    let a = iz.checked_mul(stride)?.checked_add(ix)?;
    let (u, v) = (x - ix as f64, z - iz as f64);
    let diagonal = a.checked_add(stride)?.checked_add(1)?;
    let (indices, weights) = if v >= u {
        ([a, a.checked_add(stride)?, diagonal], [1. - v, v - u, u])
    } else {
        ([a, a.checked_add(1)?, diagonal], [1. - u, u - v, v])
    };
    let mut result = [0f64; 4];
    for (index, weight) in indices.into_iter().zip(weights) {
        let channels = region.control.get(index)?;
        for (out, &channel) in result.iter_mut().zip(channels) {
            *out += f64::from(channel) * weight;
        }
    }
    let total: f64 = result.iter().sum();
    if total == 0. {
        return Some([1., 0., 0., 0.]);
    }
    Some(result.map(|v| (v / total) as f32))
}

#[cfg(test)]
mod material_tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn interpolates_materials_on_both_triangles() {
        let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
        r.control = vec![[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]];
        assert_eq!(material_weights(&r, 0.25, 0.75), Some([0.25, 0., 0.5, 0.25]));
        assert_eq!(material_weights(&r, 0.75, 0.25), Some([0.25, 0.5, 0., 0.25]));
        r.holes[0] = true;
        assert!(material_weights(&r, 0.1, 0.1).is_none());
    }

    #[test]
    fn handles_empty_and_missing_control_data() {
        let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
        assert_eq!(material_weights(&r, 0.5, 0.5), Some([1., 0., 0., 0.]));
        r.control.pop();
        assert!(material_weights(&r, 0.5, 0.5).is_none());
    }
}
