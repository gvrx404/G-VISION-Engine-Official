pub fn noise(x: f64, z: f64) -> f64 {
    let hash = |x: i64, z: i64| {
        let mut h = (x as u64).wrapping_mul(0x9e3779b185ebca87) ^ (z as u64).wrapping_mul(0xc2b2ae3d27d4eb4f);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((h ^ (h >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let ix = x.floor() as i64;
    let iz = z.floor() as i64;
    let smooth = |t: f64| t * t * (3. - 2. * t);
    let u = smooth(x - x.floor());
    let v = smooth(z - z.floor());
    let a = hash(ix, iz) * (1. - u) + hash(ix + 1, iz) * u;
    let b = hash(ix, iz + 1) * (1. - u) + hash(ix + 1, iz + 1) * u;
    a * (1. - v) + b * v
}

pub fn terrain_height(x: f64, z: f64) -> f64 {
    (noise(x * 0.016, z * 0.016) - 0.5) * 20.
        + (noise(x * 0.038 + 31., z * 0.038) - 0.5) * 5.
        + (noise(x * 0.085, z * 0.085 - 17.) - 0.5) * 1.5
}
