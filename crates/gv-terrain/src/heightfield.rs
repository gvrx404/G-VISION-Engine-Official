//! Bounded grayscale PGM interchange for terrain height samples.
use crate::TerrainRegion;
use glam::UVec2;

#[derive(Debug, Clone, PartialEq)]
pub struct HeightField {
    size: UVec2,
    heights: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct HeightRange {
    pub min: f32,
    pub max: f32,
}

impl HeightRange {
    fn valid(self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min < self.max
    }
}

impl HeightField {
    pub fn new(size: UVec2, heights: Vec<f32>) -> Option<Self> {
        let count = (size.x as usize).checked_mul(size.y as usize)?;
        (size.min_element() >= 2 && count == heights.len() && heights.iter().all(|v| v.is_finite()))
            .then_some(Self { size, heights })
    }

    pub fn size(&self) -> UVec2 {
        self.size
    }
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    pub fn from_region(region: &TerrainRegion) -> Option<Self> {
        Self::new(region.resolution, region.heights.clone())
    }

    /// Replace heights while preserving material weights and holes.
    pub fn apply_to(&self, region: &mut TerrainRegion) -> Option<()> {
        if region.resolution != self.size || region.heights.len() != self.heights.len() {
            return None;
        }
        region.heights.clone_from(&self.heights);
        Some(())
    }

    /// Read binary PGM (P5) with 8-bit or big-endian 16-bit samples.
    pub fn from_pgm(bytes: &[u8], range: HeightRange, max_samples: usize) -> Option<Self> {
        if !range.valid() {
            return None;
        }
        let mut pos = 0usize;
        fn token<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
            loop {
                while bytes.get(*pos).is_some_and(u8::is_ascii_whitespace) {
                    *pos += 1;
                }
                if bytes.get(*pos) != Some(&b'#') {
                    break;
                }
                while bytes.get(*pos).is_some_and(|&b| b != b'\n') {
                    *pos += 1;
                }
            }
            let start = *pos;
            while bytes.get(*pos).is_some_and(|b| !b.is_ascii_whitespace() && *b != b'#') {
                *pos += 1;
            }
            (*pos > start).then_some(&bytes[start..*pos])
        }
        fn number(bytes: &[u8], pos: &mut usize) -> Option<u32> {
            std::str::from_utf8(token(bytes, pos)?).ok()?.parse().ok()
        }
        if token(bytes, &mut pos)? != b"P5" {
            return None;
        }
        let size = UVec2::new(number(bytes, &mut pos)?, number(bytes, &mut pos)?);
        let max = number(bytes, &mut pos)?;
        if size.min_element() < 2 || !(1..=65535).contains(&max) {
            return None;
        }
        let count = (size.x as usize).checked_mul(size.y as usize)?;
        if count > max_samples {
            return None;
        }
        let separator = *bytes.get(pos)?;
        if !separator.is_ascii_whitespace() {
            return None;
        }
        pos += 1;
        if separator == b'\r' && bytes.get(pos) == Some(&b'\n') {
            pos += 1;
        }
        let width = if max < 256 { 1 } else { 2 };
        if bytes.len().checked_sub(pos)? != count.checked_mul(width)? {
            return None;
        }
        let mut heights = Vec::new();
        heights.try_reserve_exact(count).ok()?;
        for sample in bytes[pos..].chunks_exact(width) {
            let value =
                if width == 1 { u32::from(sample[0]) } else { u32::from(u16::from_be_bytes([sample[0], sample[1]])) };
            if value > max {
                return None;
            }
            let t = f64::from(value) / f64::from(max);
            heights.push((f64::from(range.min) * (1. - t) + f64::from(range.max) * t) as f32);
        }
        Self::new(size, heights)
    }

    /// Export 16-bit PGM. Heights outside the supplied range are rejected.
    pub fn to_pgm(&self, range: HeightRange) -> Option<Vec<u8>> {
        if !range.valid() || self.heights.iter().any(|&v| v < range.min || v > range.max) {
            return None;
        }
        let mut bytes = format!("P5\n{} {}\n65535\n", self.size.x, self.size.y).into_bytes();
        let payload_bytes = self.heights.len().checked_mul(2)?;
        bytes.try_reserve(payload_bytes).ok()?;
        let span = f64::from(range.max) - f64::from(range.min);
        for &height in &self.heights {
            let value = (((f64::from(height) - f64::from(range.min)) / span) * 65535.).round() as u16;
            bytes.extend(value.to_be_bytes());
        }
        Some(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pgm_roundtrip_and_binary_whitespace() {
        let range = HeightRange { min: -10., max: 90. };
        let field = HeightField::new(UVec2::splat(2), vec![-10., 0., 42., 90.]).unwrap();
        let encoded = field.to_pgm(range).unwrap();
        let decoded = HeightField::from_pgm(&encoded, range, 4).unwrap();
        assert!(decoded.heights().iter().zip(field.heights()).all(|(a, b)| (a - b).abs() < 0.001));
        let raw = b"P5\n# comment\n2 2\n255\n\n# \xff";
        let decoded = HeightField::from_pgm(raw, range, 4).unwrap();
        assert!(decoded.heights()[0] > -10.);
        assert_eq!(decoded.heights()[3], 90.);
        assert!(HeightField::from_pgm(raw, range, 3).is_none());
        assert!(HeightField::from_pgm(&raw[..raw.len() - 1], range, 4).is_none());
        assert!(field.to_pgm(HeightRange { min: 0., max: 1. }).is_none());
    }

    #[test]
    fn applying_preserves_other_channels() {
        let mut region = TerrainRegion::new(crate::RegionId(crate::IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
        region.holes[0] = true;
        region.control[1] = [0, 255, 0, 0];
        let field = HeightField::new(UVec2::splat(2), vec![3.; 4]).unwrap();
        field.apply_to(&mut region).unwrap();
        assert!(region.holes[0]);
        assert_eq!(region.control[1], [0, 255, 0, 0]);
        assert_eq!(region.heights, [3.; 4]);
    }
}
