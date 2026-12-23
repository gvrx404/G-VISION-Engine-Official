//! Versioned persistence for vegetation scatter settings.
use crate::scatter::{ScatterConfig, ScatterRules};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatterProfile {
    pub config: ScatterConfig,
    pub rules: ScatterRules,
    pub variants: u32,
}

impl ScatterProfile {
    pub fn encode(self) -> Option<Vec<u8>> {
        if !self.config.is_valid() || !self.rules.is_valid() || self.variants == 0 {
            return None;
        }
        let mut bytes = b"GVS1".to_vec();
        bytes.extend(self.config.cell_size.to_le_bytes());
        bytes.extend(self.config.minimum_spacing.to_le_bytes());
        bytes.extend(self.config.minimum_scale.to_le_bytes());
        bytes.extend(self.config.maximum_scale.to_le_bytes());
        bytes.extend(u64::try_from(self.config.max_candidates).ok()?.to_le_bytes());
        bytes.extend(self.config.seed.to_le_bytes());
        bytes.extend(self.rules.minimum_normal_y.to_le_bytes());
        bytes.extend(self.rules.density.to_le_bytes());
        bytes.extend(self.variants.to_le_bytes());
        bytes.push(u8::from(self.rules.elevation.is_some()));
        if let Some([lo, hi]) = self.rules.elevation {
            bytes.extend(lo.to_le_bytes());
            bytes.extend(hi.to_le_bytes());
        }
        Some(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if !bytes.starts_with(b"GVS1") {
            return None;
        }
        let mut pos = 4usize;
        fn read<const N: usize>(bytes: &[u8], pos: &mut usize) -> Option<[u8; N]> {
            let end = pos.checked_add(N)?;
            let value = bytes.get(*pos..end)?.try_into().ok()?;
            *pos = end;
            Some(value)
        }
        let config = ScatterConfig {
            cell_size: f64::from_le_bytes(read(bytes, &mut pos)?),
            minimum_spacing: f64::from_le_bytes(read(bytes, &mut pos)?),
            minimum_scale: f32::from_le_bytes(read(bytes, &mut pos)?),
            maximum_scale: f32::from_le_bytes(read(bytes, &mut pos)?),
            max_candidates: usize::try_from(u64::from_le_bytes(read(bytes, &mut pos)?)).ok()?,
            seed: u64::from_le_bytes(read(bytes, &mut pos)?),
        };
        let minimum_normal_y = f64::from_le_bytes(read(bytes, &mut pos)?);
        let density = f64::from_le_bytes(read(bytes, &mut pos)?);
        let variants = u32::from_le_bytes(read(bytes, &mut pos)?);
        let elevation = match read::<1>(bytes, &mut pos)?[0] {
            0 => None,
            1 => Some([f64::from_le_bytes(read(bytes, &mut pos)?), f64::from_le_bytes(read(bytes, &mut pos)?)]),
            _ => return None,
        };
        let rules = ScatterRules { minimum_normal_y, density, elevation };
        (pos == bytes.len() && config.is_valid() && rules.is_valid() && variants != 0).then_some(Self {
            config,
            rules,
            variants,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_seed_and_rejects_malformed_profiles() {
        let profile = ScatterProfile {
            config: ScatterConfig {
                cell_size: 2.,
                minimum_spacing: 1.,
                minimum_scale: 0.8,
                maximum_scale: 1.2,
                max_candidates: 500,
                seed: u64::MAX,
            },
            rules: ScatterRules { elevation: Some([-4., 8.]), ..Default::default() },
            variants: 3,
        };
        let bytes = profile.encode().unwrap();
        let decoded = ScatterProfile::decode(&bytes).unwrap();
        assert_eq!(decoded.config.seed, u64::MAX);
        assert_eq!(decoded.rules.elevation, Some([-4., 8.]));
        assert_eq!(decoded.encode().unwrap(), bytes);
        for end in 0..bytes.len() {
            assert!(ScatterProfile::decode(&bytes[..end]).is_none());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(ScatterProfile::decode(&extra).is_none());
    }
}
