//! Deterministic world-grid vegetation and rock placement.
use glam::DVec3;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatterConfig {
    pub cell_size: f64,
    pub minimum_spacing: f64,
    pub minimum_scale: f32,
    pub maximum_scale: f32,
    pub max_candidates: usize,
    pub seed: u64,
}
impl ScatterConfig {
    pub fn is_valid(self) -> bool {
        self.cell_size.is_finite()
            && self.cell_size > 0.
            && self.minimum_spacing.is_finite()
            && self.minimum_spacing > 0.
            && self.minimum_spacing <= self.cell_size * 2.
            && self.minimum_scale.is_finite()
            && self.maximum_scale.is_finite()
            && self.minimum_scale > 0.
            && self.maximum_scale >= self.minimum_scale
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Surface {
    pub height: f64,
    /// Up component of the surface normal.
    pub normal_y: f64,
    pub mask: f64,
}
/// Placement constraints for a vegetation species or rock layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatterRules {
    pub minimum_normal_y: f64,
    pub elevation: Option<[f64; 2]>,
    pub density: f64,
}

impl ScatterRules {
    pub fn is_valid(self) -> bool {
        (0. ..=1.).contains(&self.minimum_normal_y)
            && (0. ..=1.).contains(&self.density)
            && self.elevation.is_none_or(|[lo, hi]| lo.is_finite() && hi.is_finite() && lo <= hi)
    }
}

impl Default for ScatterRules {
    fn default() -> Self {
        Self { minimum_normal_y: 0.7, elevation: None, density: 1. }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Instance {
    pub position: DVec3,
    pub yaw: f32,
    pub scale: f32,
    pub variant: u32,
}
fn hash(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn unit(x: u64) -> f64 {
    (hash(x) >> 11) as f64 / ((1u64 << 53) as f64)
}
fn key(x: i64, z: i64, seed: u64) -> u64 {
    hash(x as u64 ^ hash(z as u64) ^ seed)
}

/// Generate points inside a half-open world rectangle. Neighbor candidates
/// participate in spacing checks across rectangle boundaries. Surface queries
/// must be deterministic in world coordinates.
pub fn scatter(
    config: ScatterConfig,
    min: [f64; 2],
    max: [f64; 2],
    variants: u32,
    surface: impl Fn(f64, f64) -> Surface,
) -> Option<Vec<Instance>> {
    scatter_with_rules(config, ScatterRules::default(), min, max, variants, surface)
}

/// Apply species rules to candidates and their neighbors consistently across chunks.
pub fn scatter_with_rules(
    config: ScatterConfig,
    rules: ScatterRules,
    min: [f64; 2],
    max: [f64; 2],
    variants: u32,
    surface: impl Fn(f64, f64) -> Surface,
) -> Option<Vec<Instance>> {
    if !config.is_valid()
        || !rules.is_valid()
        || variants == 0
        || !min.iter().chain(max.iter()).all(|v| v.is_finite())
        || min[0] >= max[0]
        || min[1] >= max[1]
    {
        return None;
    }
    let cell = |v: f64| {
        let n = (v / config.cell_size).floor();
        (n >= i64::MIN as f64 && n < i64::MAX as f64).then_some(n as i64)
    };
    let x0 = cell(min[0])?;
    let z0 = cell(min[1])?;
    let x1 = cell(max[0])?;
    let z1 = cell(max[1])?;
    let nx = x1.checked_sub(x0)?.checked_add(1)?;
    let nz = z1.checked_sub(z0)?.checked_add(1)?;
    if u64::try_from(nx.checked_mul(nz)?).ok()? > config.max_candidates as u64 {
        return None;
    }
    let candidate = |x: i64, z: i64| -> Option<(f64, f64, u64, Surface)> {
        let k = key(x, z, config.seed);
        let wx = (x as f64 + unit(k)) * config.cell_size;
        let wz = (z as f64 + unit(k ^ 0x12345678)) * config.cell_size;
        if !wx.is_finite() || !wz.is_finite() {
            return None;
        }
        let s = surface(wx, wz);
        if !s.height.is_finite()
            || !s.normal_y.is_finite()
            || !s.mask.is_finite()
            || s.normal_y < rules.minimum_normal_y
            || rules.elevation.is_some_and(|[lo, hi]| s.height < lo || s.height > hi)
            || s.mask <= 0.
            || unit(k ^ 0xabcdef) >= s.mask.min(1.) * rules.density
        {
            return None;
        }
        Some((wx, wz, k, s))
    };
    // Reuse surface samples for neighboring cells, including rejected candidates.
    // The halo is queried in world coordinates so adjacent chunks still agree.
    let mut samples = HashMap::new();
    let mut cached_candidate = |x, z| *samples.entry((x, z)).or_insert_with(|| candidate(x, z));
    let mut result = Vec::new();
    for z in z0..=z1 {
        for x in x0..=x1 {
            let Some((wx, wz, k, s)) = cached_candidate(x, z) else { continue };
            if wx < min[0] || wx >= max[0] || wz < min[1] || wz >= max[1] {
                continue;
            }
            let mut accepted = true;
            'neighbors: for dz in -2i64..=2 {
                for dx in -2i64..=2 {
                    if dx == 0 && dz == 0 {
                        continue;
                    }
                    let (Some(xx), Some(zz)) = (x.checked_add(dx), z.checked_add(dz)) else { continue };
                    if let Some((ox, oz, other, _)) = cached_candidate(xx, zz) {
                        if (other, k) < (k, other) && (wx - ox).hypot(wz - oz) < config.minimum_spacing {
                            accepted = false;
                            break 'neighbors;
                        }
                    }
                }
            }
            if accepted {
                let scale =
                    config.minimum_scale + (config.maximum_scale - config.minimum_scale) * unit(k ^ 0x31415926) as f32;
                result.push(Instance {
                    position: DVec3::new(wx, s.height, wz),
                    yaw: (unit(k ^ 0x27182818) * std::f64::consts::TAU) as f32,
                    scale,
                    variant: (hash(k ^ 0x98765432) % u64::from(variants)) as u32,
                });
            }
        }
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn species_rules_filter_elevation_slope_and_density() {
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 1.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 1000,
            seed: 7,
        };
        let rules = ScatterRules { minimum_normal_y: 0.9, elevation: Some([2., 5.]), density: 0.5 };
        let surface = |x: f64, _: f64| Surface { height: x, normal_y: if x < 3. { 0.8 } else { 1. }, mask: 1. };
        let points = scatter_with_rules(config, rules, [0., 0.], [10., 20.], 2, surface).unwrap();
        assert!(!points.is_empty());
        assert!(points.iter().all(|p| p.position.y >= 3. && p.position.y <= 5.));
        let mut split = scatter_with_rules(config, rules, [0., 0.], [4., 20.], 2, surface).unwrap();
        split.extend(scatter_with_rules(config, rules, [4., 0.], [10., 20.], 2, surface).unwrap());
        assert_eq!(points.len(), split.len());
        assert!(points.iter().all(|p| split.iter().any(|q| p.position == q.position)));
        assert!(scatter_with_rules(config, ScatterRules { density: 0., ..rules }, [0., 0.], [10., 20.], 2, surface)
            .unwrap()
            .is_empty());
        assert!(scatter_with_rules(
            config,
            ScatterRules { density: f64::NAN, ..rules },
            [0., 0.],
            [10., 20.],
            2,
            surface
        )
        .is_none());
        assert!(scatter_with_rules(
            config,
            ScatterRules { elevation: Some([5., 2.]), ..rules },
            [0., 0.],
            [10., 20.],
            2,
            surface
        )
        .is_none());
    }
    #[test]
    fn surface_queries_are_reused_for_neighbor_checks() {
        use std::{cell::RefCell, collections::HashSet};
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 2.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 1000,
            seed: 42,
        };
        let queried = RefCell::new(HashSet::new());
        let points = scatter(config, [0., 0.], [20., 20.], 1, |x, z| {
            assert!(queried.borrow_mut().insert((x.to_bits(), z.to_bits())));
            Surface { height: 0., normal_y: 1., mask: 1. }
        })
        .unwrap();
        assert!(!points.is_empty());
        assert!(queried.borrow().len() <= 225);
    }
    #[test]
    fn adjacent_chunks_match_and_respect_spacing() {
        let c = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 2.,
            minimum_scale: 0.8,
            maximum_scale: 1.2,
            max_candidates: 1000,
            seed: 42,
        };
        let surface = |_: f64, _: f64| Surface { height: 1., normal_y: 1., mask: 1. };
        let all = scatter(c, [0., 0.], [20., 20.], 3, surface).unwrap();
        let mut halves = scatter(c, [0., 0.], [10., 20.], 3, surface).unwrap();
        halves.extend(scatter(c, [10., 0.], [20., 20.], 3, surface).unwrap());
        assert_eq!(all.len(), halves.len());
        for p in &all {
            assert!(halves.iter().any(|q| p.position == q.position && p.variant == q.variant));
            for q in &all {
                if p.position != q.position {
                    assert!(p.position.distance(q.position) >= c.minimum_spacing);
                }
            }
        }
        assert!(scatter(c, [0., 0.], [20., 20.], 3, |_, _| Surface { height: 0., normal_y: 0.2, mask: 1. })
            .unwrap()
            .is_empty());
    }
}
