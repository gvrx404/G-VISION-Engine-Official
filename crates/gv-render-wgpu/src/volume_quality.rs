//! Sampling budgets for volumetric rendering.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum VolumeQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl VolumeQuality {
    pub(crate) fn fog_steps(self) -> u32 {
        match self {
            Self::Low => 12,
            Self::Medium => 24,
            Self::High => 48,
        }
    }

    pub(crate) fn cloud_steps(self) -> [f32; 3] {
        match self {
            Self::Low => [12., 32., 2.],
            Self::Medium => [24., 64., 3.],
            Self::High => [48., 128., 5.],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_increase_with_quality() {
        assert_eq!(VolumeQuality::default().fog_steps(), 24);
        assert_eq!(VolumeQuality::default().cloud_steps(), [24., 64., 3.]);
        assert!(VolumeQuality::Low.fog_steps() < VolumeQuality::High.fog_steps());
        assert!(VolumeQuality::Low
            .cloud_steps()
            .into_iter()
            .zip(VolumeQuality::High.cloud_steps())
            .all(|(a, b)| a < b));
    }
}
