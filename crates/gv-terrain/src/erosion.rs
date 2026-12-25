//! Deterministic thermal erosion for terrain height samples.
use crate::TerrainRegion;

#[derive(Debug, Clone, Copy)]
pub struct Erosion {
    pub iterations: u32,
    /// Minimum height difference before material moves.
    pub talus: f64,
    /// Fraction of excess height transferred per neighbor pair.
    pub rate: f64,
}

/// Return eroded heights. Borders remain fixed so adjacent regions retain
/// shared edges. The input is unchanged on failure.
pub fn thermal(region: &TerrainRegion, config: Erosion) -> Option<Vec<f32>> {
    let [w, h] = region.resolution.to_array();
    let count = (w as usize).checked_mul(h as usize)?;
    if w < 2
        || h < 2
        || count > 2_000_000
        || region.heights.len() != count
        || region.holes.len() != count
        || region.heights.iter().any(|v| !v.is_finite())
        || config.iterations > 128
        || !config.talus.is_finite()
        || config.talus < 0.
        || !config.rate.is_finite()
        || !(0. ..=0.25).contains(&config.rate)
    {
        return None;
    }
    let w = w as usize;
    let h = h as usize;
    let mut heights = Vec::new();
    heights.try_reserve_exact(count).ok()?;
    heights.extend(region.heights.iter().map(|&v| f64::from(v)));
    let mut delta = Vec::new();
    delta.try_reserve_exact(count).ok()?;
    delta.resize(count, 0.);
    for _ in 0..config.iterations {
        delta.fill(0.);
        for z in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let a = z * w + x;
                if region.holes[a] {
                    continue;
                }
                // Only connect interior samples, preserving all border heights.
                for b in [(x + 1 < w - 1).then_some(a + 1), (z + 1 < h - 1).then_some(a + w)].into_iter().flatten() {
                    if region.holes[b] {
                        continue;
                    }
                    let diff = heights[a] - heights[b];
                    let transfer = diff.signum() * (diff.abs() - config.talus).max(0.) * config.rate;
                    delta[a] -= transfer;
                    delta[b] += transfer;
                }
            }
        }
        for (height, change) in heights.iter_mut().zip(&delta) {
            *height += change;
            if !height.is_finite() || height.abs() > f64::from(f32::MAX) {
                return None;
            }
        }
    }
    let mut output = Vec::new();
    output.try_reserve_exact(count).ok()?;
    output.extend(heights.into_iter().map(|v| v as f32));
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn moves_material_without_changing_borders_or_total() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(5));
        region.heights[12] = 8.;
        let config = Erosion { iterations: 4, talus: 0.5, rate: 0.2 };
        let result = thermal(&region, config).unwrap();
        assert!(result[12] < 8.);
        assert!((result.iter().sum::<f32>() - 8.).abs() < 1e-5);
        for i in 0..25 {
            if i % 5 == 0 || i % 5 == 4 || i / 5 == 0 || i / 5 == 4 {
                assert_eq!(result[i], region.heights[i]);
            }
        }
    }

    #[test]
    fn rejects_invalid_parameters_and_keeps_holes_fixed() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(5));
        region.heights[12] = 10.;
        region.holes[12] = true;
        let config = Erosion { iterations: 1, talus: 0., rate: 0.25 };
        assert_eq!(thermal(&region, config).unwrap()[12], 10.);
        assert!(thermal(&region, Erosion { rate: f64::NAN, ..config }).is_none());
        assert!(thermal(&region, Erosion { iterations: 129, ..config }).is_none());
    }
}
