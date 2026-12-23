//! Compare shared terrain borders before streaming or exporting adjacent regions.
use crate::TerrainRegion;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeamReport {
    pub samples: usize,
    pub height_mismatches: usize,
    pub control_mismatches: usize,
}

impl SeamReport {
    pub fn is_stitched(self) -> bool {
        self.height_mismatches == 0 && self.control_mismatches == 0
    }
}

/// Compare adjacent regions in either order. Regions must have equal dimensions.
/// Hole flags describe quads and are deliberately excluded from border comparison.
pub fn compare(a: &TerrainRegion, b: &TerrainRegion, height_tolerance: f32) -> Option<SeamReport> {
    if !height_tolerance.is_finite() || height_tolerance < 0. || a.resolution != b.resolution {
        return None;
    }
    let [w, h] = a.resolution.to_array();
    let count = (w as usize).checked_mul(h as usize)?;
    if w < 2
        || h < 2
        || a.heights.len() != count
        || b.heights.len() != count
        || a.control.len() != count
        || b.control.len() != count
    {
        return None;
    }
    let dx = i64::from(b.id.0.x) - i64::from(a.id.0.x);
    let dz = i64::from(b.id.0.y) - i64::from(a.id.0.y);
    let (length, horizontal, reverse) = match (dx, dz) {
        (1, 0) => (h as usize, true, false),
        (-1, 0) => (h as usize, true, true),
        (0, 1) => (w as usize, false, false),
        (0, -1) => (w as usize, false, true),
        _ => return None,
    };
    let mut report = SeamReport { samples: length, height_mismatches: 0, control_mismatches: 0 };
    for i in 0..length {
        let (low, high) = if horizontal {
            (i * w as usize, i * w as usize + w as usize - 1)
        } else {
            (i, (h as usize - 1) * w as usize + i)
        };
        let (ai, bi) = if reverse { (low, high) } else { (high, low) };
        let (ah, bh) = (a.heights[ai], b.heights[bi]);
        if !ah.is_finite() || !bh.is_finite() || (f64::from(ah) - f64::from(bh)).abs() > f64::from(height_tolerance) {
            report.height_mismatches += 1;
        }
        if a.control[ai] != b.control[bi] {
            report.control_mismatches += 1;
        }
    }
    Some(report)
}

/// Copy the source border into an adjacent target. Validation happens before
/// any writes. Interior samples and hole flags remain unchanged.
pub fn stitch_from(source: &TerrainRegion, target: &mut TerrainRegion) -> Option<usize> {
    compare(source, target, 0.)?;
    let [w, h] = target.resolution.to_array();
    let (w, h) = (w as usize, h as usize);
    let dx = i64::from(target.id.0.x) - i64::from(source.id.0.x);
    let dz = i64::from(target.id.0.y) - i64::from(source.id.0.y);
    let length = if dx != 0 { h } else { w };
    let indices = |i: usize| match (dx, dz) {
        (1, 0) => (i * w + w - 1, i * w),
        (-1, 0) => (i * w, i * w + w - 1),
        (0, 1) => ((h - 1) * w + i, i),
        (0, -1) => (i, (h - 1) * w + i),
        _ => unreachable!("adjacency validated"),
    };
    if (0..length).any(|i| !source.heights[indices(i).0].is_finite()) {
        return None;
    }
    let mut changed = 0;
    for i in 0..length {
        let (from, to) = indices(i);
        if source.heights[from] != target.heights[to] || source.control[from] != target.control[to] {
            target.heights[to] = source.heights[from];
            target.control[to] = source.control[from];
            changed += 1;
        }
    }
    Some(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    fn region(x: i32, y: i32) -> TerrainRegion {
        TerrainRegion::new(RegionId(IVec2Compat { x, y }), UVec2::new(3, 4))
    }

    #[test]
    fn compares_both_axes_and_orders() {
        let a = region(0, 0);
        let mut east = region(1, 0);
        east.heights[3] = 0.1;
        east.control[6] = [255, 0, 0, 0];
        let expected = SeamReport { samples: 4, height_mismatches: 1, control_mismatches: 1 };
        assert_eq!(compare(&a, &east, 0.), Some(expected));
        assert_eq!(compare(&east, &a, 0.), Some(expected));
        assert_eq!(compare(&a, &east, 0.2).unwrap().height_mismatches, 0);
        let north = region(0, 1);
        assert_eq!(compare(&a, &north, 0.).unwrap().samples, 3);
        assert!(compare(&north, &a, 0.).unwrap().is_stitched());
    }

    #[test]
    fn stitching_copies_only_shared_border_and_rejects_invalid_source() {
        let mut a = region(0, 0);
        let mut b = region(1, 0);
        a.heights[2] = 7.;
        a.control[2] = [0, 255, 0, 0];
        b.holes[0] = true;
        assert_eq!(stitch_from(&a, &mut b), Some(1));
        assert_eq!(b.heights[0], 7.);
        assert!(b.holes[0]);
        assert!(compare(&a, &b, 0.).unwrap().is_stitched());
        a.heights[5] = f32::NAN;
        let before = b.heights.clone();
        assert!(stitch_from(&a, &mut b).is_none());
        assert_eq!(b.heights, before);
    }

    #[test]
    fn rejects_invalid_neighbors_and_tolerance() {
        let a = region(i32::MIN, 0);
        assert!(compare(&a, &region(i32::MAX, 0), 0.).is_none());
        assert!(compare(&a, &region(i32::MIN + 1, 0), f32::NAN).is_none());
        assert!(compare(&a, &region(i32::MIN + 1, 0), -1.).is_none());
    }
}
