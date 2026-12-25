//! Terrain-aligned water depth and coverage for rendering and editing.
use crate::TerrainRegion;
use glam::DVec2;

pub struct WaterMask {
    /// Depth in meters at each terrain sample.
    pub depths: Vec<f32>,
    /// Depth normalized against the requested scale, in the range 0..=255.
    pub coverage: Vec<u8>,
}

/// Sample a water height field at terrain vertices. Missing water is dry.
/// Hole flags describe quads and do not affect the vertex samples.
pub fn build(
    region: &TerrainRegion,
    full_depth: f64,
    water_height: impl Fn(DVec2) -> Option<f64>,
) -> Option<WaterMask> {
    let [w, h] = region.resolution.to_array();
    let count = (w as usize).checked_mul(h as usize)?;
    if w < 2 || h < 2 || region.heights.len() != count || !full_depth.is_finite() || full_depth <= 0. {
        return None;
    }
    let origin = DVec2::new(f64::from(region.id.0.x) * f64::from(w - 1), f64::from(region.id.0.y) * f64::from(h - 1));
    let mut depths = Vec::new();
    depths.try_reserve_exact(count).ok()?;
    let mut coverage = Vec::new();
    coverage.try_reserve_exact(count).ok()?;
    for (i, &ground) in region.heights.iter().enumerate() {
        if !ground.is_finite() {
            return None;
        }
        let xz = origin + DVec2::new((i % w as usize) as f64, (i / w as usize) as f64);
        let depth = match water_height(xz) {
            Some(height) if height.is_finite() => (height - f64::from(ground)).max(0.),
            Some(_) => return None,
            None => 0.,
        };
        let depth_f32 = depth as f32;
        if !depth_f32.is_finite() {
            return None;
        }
        depths.push(depth_f32);
        coverage.push(((depth / full_depth).clamp(0., 1.) * 255.).round() as u8);
    }
    Some(WaterMask { depths, coverage })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn samples_world_coordinates_and_clamps_coverage() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: -1, y: 2 }), UVec2::new(3, 2));
        region.heights[1] = 3.;
        let mask = build(&region, 2., |p| if p.x < 0. { Some(2.) } else { None }).unwrap();
        assert_eq!(mask.depths, [2., 0., 0., 2., 2., 0.]);
        assert_eq!(mask.coverage, [255, 0, 0, 255, 255, 0]);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
        assert!(build(&region, 0., |_| None).is_none());
        assert!(build(&region, 1., |_| Some(f64::NAN)).is_none());
        region.heights[0] = f32::NAN;
        assert!(build(&region, 1., |_| None).is_none());
    }
}
