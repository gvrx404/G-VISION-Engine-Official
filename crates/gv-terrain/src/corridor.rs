//! Terrain grading and channel cutting along sampled cubic paths.
use crate::{
    deformation::{EditTransaction, HeightEdits},
    spline::Bezier,
    TerrainRegion,
};
use glam::DVec2;

#[derive(Debug, Clone, Copy)]
pub enum CorridorMode {
    Grade,
    /// Lower terrain toward the channel elevation without raising it.
    Cut,
}

#[derive(Debug, Clone)]
struct Sample {
    point: DVec2,
    elevation: f64,
    half_width: f64,
}

/// A sampled corridor. Reuse it across regions to keep shared borders equal.
pub struct Corridor {
    samples: Vec<Sample>,
    shoulder: f64,
    mode: CorridorMode,
    min: DVec2,
    max: DVec2,
}

impl Corridor {
    /// Grade base regions against the current sparse edits and record one undo
    /// transaction. Regions must use the same sample grid and shared heights.
    pub fn apply_persistent(&self, edits: &mut HeightEdits, bases: &[TerrainRegion]) -> Option<EditTransaction> {
        let mut deltas = Vec::new();
        let mut count = 0usize;
        let resolution = bases.first().map(|region| region.resolution);
        for region in bases {
            if Some(region.resolution) != resolution {
                return None;
            }
            let [w, h] = region.resolution.to_array();
            let size = (w as usize).checked_mul(h as usize)?;
            count = count.checked_add(size)?;
            if w < 2 || h < 2 || region.heights.len() != size || count > 4_000_000 {
                return None;
            }
            deltas.try_reserve(size).ok()?;
            let x0 = i64::from(region.id.0.x).checked_mul(i64::from(w - 1))?;
            let z0 = i64::from(region.id.0.y).checked_mul(i64::from(h - 1))?;
            for z in 0..h {
                for x in 0..w {
                    let wx = x0.checked_add(i64::from(x))?;
                    let wz = z0.checked_add(i64::from(z))?;
                    let base = region.heights[z as usize * w as usize + x as usize];
                    let old_delta = edits.get(wx, wz);
                    let current = base + old_delta;
                    let height = self.height(DVec2::new(wx as f64, wz as f64), f64::from(current))?;
                    let delta =
                        if height == f64::from(current) { old_delta } else { (height - f64::from(base)) as f32 };
                    if !delta.is_finite() {
                        return None;
                    }
                    deltas.push(((wx, wz), delta));
                }
            }
        }
        edits.set_deltas(&deltas)
    }

    /// Elevations are cubic Bézier control values. Shoulder is the blend
    /// distance beyond each side of the corridor.
    pub fn new(path: Bezier, elevations: [f64; 4], segments: usize, shoulder: f64, mode: CorridorMode) -> Option<Self> {
        if !path.valid()
            || !(1..=1024).contains(&segments)
            || !shoulder.is_finite()
            || shoulder < 0.
            || elevations.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        let mut samples = Vec::new();
        samples.try_reserve_exact(segments.checked_add(1)?).ok()?;
        let mut min = DVec2::splat(f64::INFINITY);
        let mut max = DVec2::splat(f64::NEG_INFINITY);
        for i in 0..=segments {
            let t = i as f64 / segments as f64;
            let u = 1. - t;
            let point = path.point(t);
            let elevation = elevations[0] * u.powi(3)
                + 3. * elevations[1] * u * u * t
                + 3. * elevations[2] * u * t * t
                + elevations[3] * t.powi(3);
            let half_width = (path.width[0] * u + path.width[1] * t) * 0.5;
            let margin = DVec2::splat(half_width + shoulder);
            min = min.min(point - margin);
            max = max.max(point + margin);
            samples.push(Sample { point, elevation, half_width });
        }
        if !min.is_finite() || !max.is_finite() || samples.iter().any(|s| !s.elevation.is_finite()) {
            return None;
        }
        Some(Self { samples, shoulder, mode, min, max })
    }

    /// Blend a world-space height toward the closest sampled path segment.
    pub fn height(&self, point: DVec2, original: f64) -> Option<f64> {
        if !point.is_finite() || !original.is_finite() {
            return None;
        }
        if point.cmplt(self.min).any() || point.cmpgt(self.max).any() {
            return Some(original);
        }
        let mut best = f64::INFINITY;
        let mut target = original;
        let mut width = 0.;
        for pair in self.samples.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            let delta = b.point - a.point;
            let length = delta.length_squared();
            let projection = (point - a.point).dot(delta);
            if !length.is_finite() || !projection.is_finite() {
                return None;
            }
            let t = if length > 0. { (projection / length).clamp(0., 1.) } else { 0. };
            let distance = point.distance_squared(a.point + delta * t);
            if !distance.is_finite() {
                return None;
            }
            if distance < best {
                best = distance;
                target = a.elevation * (1. - t) + b.elevation * t;
                width = a.half_width * (1. - t) + b.half_width * t;
            }
        }
        let distance = best.sqrt();
        let weight = if distance <= width {
            1.
        } else if self.shoulder > 0. {
            let t = ((distance - width) / self.shoulder).clamp(0., 1.);
            1. - t * t * (3. - 2. * t)
        } else {
            0.
        };
        if matches!(self.mode, CorridorMode::Cut) {
            target = target.min(original);
        }
        let height = original * (1. - weight) + target * weight;
        height.is_finite().then_some(height)
    }

    /// Apply to unit-spaced region samples. Return the number of changed
    /// heights. Invalid region data leaves the region unchanged.
    pub fn stamp(&self, region: &mut TerrainRegion) -> Option<usize> {
        let [w, h] = region.resolution.to_array();
        let count = (w as usize).checked_mul(h as usize)?;
        if w < 2 || h < 2 || region.heights.len() != count {
            return None;
        }
        let origin =
            DVec2::new(f64::from(region.id.0.x) * f64::from(w - 1), f64::from(region.id.0.y) * f64::from(h - 1));
        let mut heights = Vec::new();
        heights.try_reserve_exact(count).ok()?;
        let mut changed = 0;
        for (i, &old) in region.heights.iter().enumerate() {
            let point = origin + DVec2::new((i % w as usize) as f64, (i / w as usize) as f64);
            let height = self.height(point, f64::from(old))? as f32;
            if !height.is_finite() {
                return None;
            }
            changed += usize::from(height != old);
            heights.push(height);
        }
        region.heights = heights;
        Some(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflow_in_segment_projection() {
        let path =
            Bezier { points: [DVec2::ZERO, DVec2::X * 1e200, DVec2::X * 2e200, DVec2::X * 3e200], width: [1., 1.] };
        let corridor = Corridor::new(path, [1.; 4], 2, 0., CorridorMode::Grade).unwrap();
        assert_eq!(corridor.height(DVec2::X * 1e200, 0.), None);
    }
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    fn path() -> Bezier {
        Bezier {
            points: [DVec2::new(0., 0.), DVec2::new(1., 0.), DVec2::new(3., 0.), DVec2::new(4., 0.)],
            width: [2., 2.],
        }
    }

    #[test]
    fn grading_preserves_shared_region_borders() {
        let corridor = Corridor::new(path(), [2.; 4], 16, 2., CorridorMode::Grade).unwrap();
        let mut a = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3));
        let mut b = TerrainRegion::new(RegionId(IVec2Compat { x: 1, y: 0 }), UVec2::splat(3));
        assert!(corridor.stamp(&mut a).unwrap() > 0);
        corridor.stamp(&mut b).unwrap();
        for row in 0..3 {
            assert_eq!(a.heights[row * 3 + 2], b.heights[row * 3]);
        }
        assert_eq!(corridor.height(DVec2::new(2., 0.), 0.), Some(2.));
        assert!((corridor.height(DVec2::new(2., 2.), 0.).unwrap() - 1.).abs() < 1e-6);
        assert_eq!(corridor.height(DVec2::new(2., 4.), 0.), Some(0.));
    }

    #[test]
    fn persistent_grade_preserves_prior_edits_and_undoes() {
        let corridor = Corridor::new(path(), [2.; 4], 16, 1., CorridorMode::Grade).unwrap();
        let bases = [
            TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3)),
            TerrainRegion::new(RegionId(IVec2Compat { x: 1, y: 0 }), UVec2::splat(3)),
        ];
        let mut edits = HeightEdits::default();
        edits.brush((2, 0), 1, 1.).unwrap();
        let before = edits.encode().unwrap();
        let transaction = corridor.apply_persistent(&mut edits, &bases).unwrap();
        let mut a = bases[0].clone();
        let mut b = bases[1].clone();
        edits.apply(&mut a).unwrap();
        edits.apply(&mut b).unwrap();
        assert_eq!(a.heights[2], b.heights[0]);
        assert_eq!(b.heights[0], 2.);
        assert!(!HeightEdits::affected(&transaction, UVec2::splat(3)).is_empty());
        edits.undo(transaction);
        assert_eq!(edits.encode().unwrap(), before);
    }

    #[test]
    fn cutting_never_raises_and_invalid_stamps_are_atomic() {
        let corridor = Corridor::new(path(), [2.; 4], 8, 1., CorridorMode::Cut).unwrap();
        assert_eq!(corridor.height(DVec2::new(2., 0.), 1.), Some(1.));
        assert_eq!(corridor.height(DVec2::new(2., 0.), 4.), Some(2.));
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3));
        region.heights[4] = f32::NAN;
        assert!(corridor.stamp(&mut region).is_none());
        assert_eq!(region.heights[0], 0.);
        assert!(Corridor::new(path(), [0.; 4], 0, 1., CorridorMode::Grade).is_none());
    }
}
