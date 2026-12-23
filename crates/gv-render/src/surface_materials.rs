//! Deterministic, tileable surface maps generated without asset files.

#[derive(Clone, Copy, Debug)]
pub struct GroundConfig {
    /// Power-of-two texture dimension, from 16 through 2048.
    pub size: u32,
    pub seed: u32,
    /// Strength of the finite-difference normal map.
    pub normal_strength: f32,
    /// sRGB endpoints for the color map.
    pub low_color: [u8; 3],
    pub high_color: [u8; 3],
}

impl Default for GroundConfig {
    fn default() -> Self {
        Self { size: 512, seed: 0, normal_strength: 2.5, low_color: [100, 97, 92], high_color: [245, 242, 237] }
    }
}

pub struct SurfaceMaps {
    pub size: u32,
    /// Row-major sRGB RGBA8.
    pub color: Vec<u8>,
    /// Row-major tangent-space linear RGBA8.
    pub normal: Vec<u8>,
}

fn noise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
    let hash = |x: i32, y: i32| {
        let mut h = (x.rem_euclid(period) as u32).wrapping_mul(374761393)
            ^ (y.rem_euclid(period) as u32).wrapping_mul(668265263)
            ^ seed;
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        ((h ^ (h >> 16)) & 65535) as f32 / 65535.
    };
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let smooth = |t: f32| t * t * (3. - 2. * t);
    let (u, v) = (smooth(x - x.floor()), smooth(y - y.floor()));
    let a = hash(ix, iy) * (1. - u) + hash(ix + 1, iy) * u;
    let b = hash(ix, iy + 1) * (1. - u) + hash(ix + 1, iy + 1) * u;
    a * (1. - v) + b * v
}

fn relief(u: f32, v: f32, seed: u32) -> f32 {
    [(4, 0.38), (13, 0.24), (39, 0.18), (101, 0.12), (211, 0.08)]
        .into_iter()
        .map(|(f, a)| noise(u * f as f32, v * f as f32, f, seed) * a)
        .sum()
}

/// Generate matching color and normal maps. Invalid configurations return None.
pub fn ground(config: GroundConfig) -> Option<SurfaceMaps> {
    if !config.size.is_power_of_two()
        || !(16..=2048).contains(&config.size)
        || !config.normal_strength.is_finite()
        || !(0. ..=16.).contains(&config.normal_strength)
    {
        return None;
    }
    let size = config.size as usize;
    let count = size * size;
    let mut heights = Vec::with_capacity(count);
    for y in 0..size {
        for x in 0..size {
            heights.push(relief(x as f32 / size as f32, y as f32 / size as f32, config.seed));
        }
    }
    let mut color = Vec::with_capacity(count * 4);
    let mut normal = Vec::with_capacity(count * 4);
    for y in 0..size {
        for x in 0..size {
            let h = heights[y * size + x];
            for channel in 0..3 {
                let lo = f32::from(config.low_color[channel]);
                let hi = f32::from(config.high_color[channel]);
                color.push((lo + (hi - lo) * h).round() as u8);
            }
            color.push(255);
            let dx = (heights[y * size + (x + 1) % size] - heights[y * size + (x + size - 1) % size])
                * config.normal_strength;
            let dy = (heights[((y + 1) % size) * size + x] - heights[((y + size - 1) % size) * size + x])
                * config.normal_strength;
            let n = glam::Vec3::new(-dx, -dy, 1.).normalize();
            normal.extend([
                ((n.x * 0.5 + 0.5) * 255.) as u8,
                ((n.y * 0.5 + 0.5) * 255.) as u8,
                ((n.z * 0.5 + 0.5) * 255.) as u8,
                255,
            ]);
        }
    }
    Some(SurfaceMaps { size: config.size, color, normal })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_are_deterministic_and_seeded() {
        let config = GroundConfig { size: 64, ..Default::default() };
        let a = ground(config).unwrap();
        let b = ground(config).unwrap();
        let c = ground(GroundConfig { seed: 42, ..config }).unwrap();
        assert_eq!(a.color.len(), 64 * 64 * 4);
        assert_eq!(a.color, b.color);
        assert_eq!(a.normal, b.normal);
        assert_ne!(a.color, c.color);
        assert!(a.normal.as_chunks::<4>().0.iter().all(|p| p[2] >= 127 && p[3] == 255));
    }

    #[test]
    fn noise_wraps_and_invalid_configs_fail() {
        assert!((relief(0.125, 0.25, 7) - relief(1.125, 1.25, 7)).abs() < 0.0001);
        assert!(ground(GroundConfig { size: 17, ..Default::default() }).is_none());
        assert!(ground(GroundConfig { normal_strength: f32::NAN, ..Default::default() }).is_none());
    }
}
