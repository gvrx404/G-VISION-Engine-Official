//! Terrain region inspection for export and import validation.
use crate::TerrainRegion;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionReport {
    pub samples: usize,
    pub min_height: f32,
    pub max_height: f32,
    pub holes: usize,
    /// Control samples whose byte weights do not sum to 255.
    pub unnormalized_samples: usize,
}

/// Inspect a region without allocating. Invalid dimensions, buffers or heights
/// return None. Unnormalized weights are reported for the caller to assess.
pub fn inspect(region: &TerrainRegion) -> Option<RegionReport> {
    let [w, h] = region.resolution.to_array();
    let count = (w as usize).checked_mul(h as usize)?;
    if w < 2 || h < 2 || region.heights.len() != count || region.control.len() != count || region.holes.len() != count {
        return None;
    }
    let mut min_height = f32::INFINITY;
    let mut max_height = f32::NEG_INFINITY;
    for &height in &region.heights {
        if !height.is_finite() {
            return None;
        }
        min_height = min_height.min(height);
        max_height = max_height.max(height);
    }
    let holes = (0..h as usize - 1)
        .map(|z| region.holes[z * w as usize..z * w as usize + w as usize - 1].iter().filter(|&&v| v).count())
        .sum();
    let unnormalized_samples =
        region.control.iter().filter(|c| c.iter().map(|&v| u16::from(v)).sum::<u16>() != 255).count();
    Some(RegionReport { samples: count, min_height, max_height, holes, unnormalized_samples })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn reports_quads_and_invalid_weights() {
        let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3));
        r.heights[3] = -2.;
        r.heights[4] = 5.;
        r.holes[0] = true;
        r.holes[8] = true;
        r.control.fill([255, 0, 0, 0]);
        r.control[1] = [0; 4];
        assert_eq!(
            inspect(&r),
            Some(RegionReport { samples: 9, min_height: -2., max_height: 5., holes: 1, unnormalized_samples: 1 })
        );
        r.heights[2] = f32::NAN;
        assert!(inspect(&r).is_none());
        r.control.clear();
        assert!(inspect(&r).is_none());
    }
}
