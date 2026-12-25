//! CPU directional lighting for terrain previews.
use crate::surface;
use crate::TerrainRegion;
use glam::DVec3;

#[derive(Debug, Clone, Copy)]
pub struct PreviewLight {
    direction_to_light: DVec3,
    ambient: f64,
    intensity: f64,
}

impl PreviewLight {
    /// Light direction points from the terrain toward the light.
    /// Output is linear intensity, clamped to 0..=1.
    pub fn new(direction_to_light: DVec3, ambient: f64, intensity: f64) -> Option<Self> {
        if !direction_to_light.is_finite()
            || !ambient.is_finite()
            || !intensity.is_finite()
            || ambient < 0.
            || intensity < 0.
        {
            return None;
        }
        Some(Self { direction_to_light: direction_to_light.try_normalize()?, ambient, intensity })
    }

    pub fn shade(self, region: &TerrainRegion, x: f64, z: f64) -> Option<f32> {
        let sample = surface::sample(region, x, z)?;
        let normal = DVec3::new(-sample.dx, 1., -sample.dz).try_normalize()?;
        let diffuse = normal.dot(self.direction_to_light).max(0.);
        Some((self.ambient + self.intensity * diffuse).clamp(0., 1.) as f32)
    }

    /// Produce one linear intensity byte per terrain quad, sampled at its center.
    /// Masked quads are represented by zero.
    pub fn image(self, region: &TerrainRegion) -> Option<Vec<u8>> {
        let [w, h] = region.resolution.to_array();
        if w < 2 || h < 2 {
            return None;
        }
        let count = ((w - 1) as usize).checked_mul((h - 1) as usize)?;
        if count > 2_000_000 {
            return None;
        }
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(count).ok()?;
        for z in 0..h - 1 {
            for x in 0..w - 1 {
                let index = (z as usize).checked_mul(w as usize)?.checked_add(x as usize)?;
                if *region.holes.get(index)? {
                    pixels.push(0);
                } else {
                    pixels.push((self.shade(region, f64::from(x) + 0.5, f64::from(z) + 0.5)? * 255.).round() as u8);
                }
            }
        }
        Some(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn lights_slopes_and_masks_holes() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(3));
        let light = PreviewLight::new(DVec3::Y, 0.1, 0.5).unwrap();
        assert!((light.shade(&region, 0.5, 0.5).unwrap() - 0.6).abs() < 1e-6);
        region.holes[0] = true;
        assert_eq!(light.image(&region).unwrap(), [0, 153, 153, 153]);
        region.heights[1] = 4.;
        assert!(light.shade(&region, 1.25, 0.25).unwrap() <= 0.6);
    }

    #[test]
    fn rejects_invalid_light() {
        assert!(PreviewLight::new(DVec3::ZERO, 0., 1.).is_none());
        assert!(PreviewLight::new(DVec3::Y, f64::NAN, 1.).is_none());
        assert!(PreviewLight::new(DVec3::Y, 0., -1.).is_none());
    }
}
