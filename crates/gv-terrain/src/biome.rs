//! Material-weighted vegetation biome rules.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiomeRule {
    weights: [f32; 4],
    minimum: f32,
    exponent: f32,
}

impl BiomeRule {
    /// Weights select the affinity of each terrain material layer.
    pub fn new(weights: [f32; 4], minimum: f32, exponent: f32) -> Option<Self> {
        if !weights.iter().all(|w| (0. ..=1.).contains(w))
            || !(0. ..1.).contains(&minimum)
            || !exponent.is_finite()
            || exponent <= 0.
        {
            return None;
        }
        Some(Self { weights, minimum, exponent })
    }

    /// Convert normalized terrain material weights to a placement multiplier.
    pub fn density(self, material: [f32; 4]) -> f64 {
        if !material.iter().all(|w| (0. ..=1.).contains(w)) {
            return 0.;
        }
        let total: f64 = material.iter().map(|&w| f64::from(w)).sum();
        if total <= 0. {
            return 0.;
        }
        let affinity =
            material.iter().zip(self.weights).map(|(&m, w)| f64::from(m) * f64::from(w)).sum::<f64>() / total;
        let minimum = f64::from(self.minimum);
        ((affinity - minimum) / (1. - minimum)).clamp(0., 1.).powf(f64::from(self.exponent))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_materials_and_validates_rules() {
        let rule = BiomeRule::new([1., 0., 0., 0.], 0.5, 2.).unwrap();
        assert_eq!(rule.density([1., 0., 0., 0.]), 1.);
        assert_eq!(rule.density([0.5, 0.5, 0., 0.]), 0.);
        assert_eq!(rule.density([0.75, 0.25, 0., 0.]), 0.25);
        assert_eq!(rule.density([f32::NAN, 0., 0., 0.]), 0.);
        assert!(BiomeRule::new([1.; 4], 1., 1.).is_none());
        assert!(BiomeRule::new([1.; 4], 0., 0.).is_none());
    }
}
