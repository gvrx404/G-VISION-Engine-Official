//! World-space density maps for deterministic vegetation placement.
use crate::heightfield::{HeightField, HeightRange};
use glam::{DVec2, UVec2};

#[derive(Debug, Clone, PartialEq)]
pub struct DensityMap {
    origin: DVec2,
    spacing: f64,
    size: UVec2,
    values: Vec<u8>,
}

impl DensityMap {
    /// Samples are row-major and located at origin + grid coordinates * spacing.
    pub fn new(origin: DVec2, spacing: f64, size: UVec2, values: Vec<u8>) -> Option<Self> {
        if size.min_element() < 2 {
            return None;
        }
        let count = (size.x as usize).checked_mul(size.y as usize)?;
        let end = origin + (size - UVec2::ONE).as_dvec2() * spacing;
        if !origin.is_finite()
            || !spacing.is_finite()
            || spacing <= 0.
            || count > 2_000_000
            || values.len() != count
            || !end.is_finite()
        {
            return None;
        }
        Some(Self { origin, spacing, size, values })
    }

    /// Import an 8-bit or 16-bit binary PGM as normalized density.
    pub fn from_pgm(origin: DVec2, spacing: f64, bytes: &[u8]) -> Option<Self> {
        let field = HeightField::from_pgm(bytes, HeightRange { min: 0., max: 1. }, 2_000_000)?;
        let mut values = Vec::new();
        values.try_reserve_exact(field.heights().len()).ok()?;
        values.extend(field.heights().iter().map(|&v| (v * 255.).round() as u8));
        Self::new(origin, spacing, field.size(), values)
    }

    /// Export normalized density as an 8-bit binary PGM.
    pub fn to_pgm(&self) -> Vec<u8> {
        let mut bytes = format!("P5\n{} {}\n255\n", self.size.x, self.size.y).into_bytes();
        bytes.extend_from_slice(&self.values);
        bytes
    }

    /// Bilinear density in [0,1]. Points outside the map return zero.
    pub fn sample(&self, world: DVec2) -> f64 {
        let p = (world - self.origin) / self.spacing;
        let max = (self.size - UVec2::ONE).as_dvec2();
        if !p.is_finite() || p.min_element() < 0. || p.x > max.x || p.y > max.y {
            return 0.;
        }
        let x = (p.x.floor() as usize).min(self.size.x as usize - 2);
        let z = (p.y.floor() as usize).min(self.size.y as usize - 2);
        let u = p.x - x as f64;
        let v = p.y - z as f64;
        let stride = self.size.x as usize;
        let at = |x: usize, z: usize| f64::from(self.values[z * stride + x]) / 255.;
        let top = at(x, z) * (1. - u) + at(x + 1, z) * u;
        let bottom = at(x, z + 1) * (1. - u) + at(x + 1, z + 1) * u;
        top * (1. - v) + bottom * v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_and_handles_edges() {
        let map = DensityMap::new(DVec2::new(-2., 3.), 2., UVec2::splat(2), vec![0, 255, 0, 255]).unwrap();
        assert_eq!(map.sample(DVec2::new(-1., 4.)), 0.5);
        assert_eq!(map.sample(DVec2::new(0., 5.)), 1.);
        assert_eq!(map.sample(DVec2::new(0.01, 5.)), 0.);
        assert_eq!(map.sample(DVec2::NAN), 0.);
    }

    #[test]
    fn imports_pgm_and_rejects_invalid_maps() {
        let map = DensityMap::from_pgm(DVec2::ZERO, 1., b"P5\n2 2\n255\n\x00\xff\x00\xff").unwrap();
        let bytes = map.to_pgm();
        let restored = DensityMap::from_pgm(DVec2::ZERO, 1., &bytes).unwrap();
        assert_eq!(restored.to_pgm(), bytes);
        assert_eq!(map.sample(DVec2::new(0.5, 0.5)), 0.5);
        assert!(DensityMap::new(DVec2::ZERO, 0., UVec2::splat(2), vec![0; 4]).is_none());
        assert!(DensityMap::new(DVec2::ZERO, 1., UVec2::ZERO, vec![]).is_none());
    }
}

/// A reversible density stroke. Applying it requires the expected current values.
#[derive(Debug, Default)]
pub struct DensityTransaction {
    changes: Vec<(usize, u8, u8)>,
}

impl DensityMap {
    /// Paint toward a normalized target with smooth radial falloff.
    pub fn paint(&mut self, center: DVec2, radius: f64, target: f64, strength: f64) -> Option<DensityTransaction> {
        if !center.is_finite()
            || !radius.is_finite()
            || radius <= 0.
            || !(0. ..=1.).contains(&target)
            || !(0. ..=1.).contains(&strength)
        {
            return None;
        }
        let mut changes = Vec::new();
        for z in 0..self.size.y as usize {
            for x in 0..self.size.x as usize {
                let point = self.origin + DVec2::new(x as f64, z as f64) * self.spacing;
                let t = point.distance(center) / radius;
                if t >= 1. || !t.is_finite() {
                    continue;
                }
                let falloff = (1. - t) * (1. - t) * (1. + 2. * t);
                let index = z * self.size.x as usize + x;
                let before = self.values[index];
                let after = (f64::from(before) + (target * 255. - f64::from(before)) * strength * falloff)
                    .round()
                    .clamp(0., 255.) as u8;
                if before != after {
                    changes.try_reserve(1).ok()?;
                    changes.push((index, before, after));
                }
            }
        }
        for &(index, _, after) in &changes {
            self.values[index] = after;
        }
        Some(DensityTransaction { changes })
    }

    /// Swap a stroke with its previous state. Conflicting edits leave the map unchanged.
    pub fn swap(&mut self, transaction: &DensityTransaction) -> Option<DensityTransaction> {
        if transaction.changes.iter().any(|&(index, _, after)| self.values.get(index) != Some(&after)) {
            return None;
        }
        let mut inverse = Vec::new();
        inverse.try_reserve_exact(transaction.changes.len()).ok()?;
        for &(index, before, after) in &transaction.changes {
            self.values[index] = before;
            inverse.push((index, after, before));
        }
        Some(DensityTransaction { changes: inverse })
    }
}

#[cfg(test)]
mod paint_tests {
    use super::*;

    #[test]
    fn paint_undo_redo_and_conflict() {
        let mut map = DensityMap::new(DVec2::ZERO, 1., UVec2::splat(3), vec![0; 9]).unwrap();
        let undo = map.paint(DVec2::ONE, 1., 1., 1.).unwrap();
        assert_eq!(map.sample(DVec2::ONE), 1.);
        assert_eq!(map.sample(DVec2::ZERO), 0.);
        let redo = map.swap(&undo).unwrap();
        assert_eq!(map.sample(DVec2::ONE), 0.);
        assert!(map.swap(&undo).is_none());
        map.swap(&redo).unwrap();
        assert_eq!(map.sample(DVec2::ONE), 1.);
        assert!(map.paint(DVec2::ONE, f64::NAN, 0., 1.).is_none());
    }
}
