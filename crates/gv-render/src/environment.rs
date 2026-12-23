//! CPU reference baker for GGX environment lighting and split-sum BRDF tables.
use glam::{Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct EnvironmentConfig {
    pub face_size: u32,
    pub brdf_size: u32,
    pub samples: u32,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self { face_size: 32, brdf_size: 64, samples: 128 }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum EnvironmentError {
    InvalidConfig,
    InvalidRadiance,
}

/// Faces are ordered +X, -X, +Y, -Y, +Z, -Z. Each mip contains six row-major faces.
pub struct EnvironmentBake {
    config: EnvironmentConfig,
    mips: Vec<Vec<[f32; 4]>>,
    diffuse_sh: [Vec3; 9],
    brdf: Vec<[f32; 2]>,
}

fn radical_inverse(bits: u32) -> f32 {
    bits.reverse_bits() as f32 * 2.328_306_4e-10
}

fn basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let tangent = up.cross(n).normalize();
    (tangent, n.cross(tangent))
}

fn ggx_half(xi: Vec2, n: Vec3, roughness: f32) -> Vec3 {
    let alpha2 = roughness.powi(4);
    let phi = std::f32::consts::TAU * xi.x;
    let cos = ((1. - xi.y) / (1. + (alpha2 - 1.) * xi.y)).sqrt();
    let sin = (1. - cos * cos).max(0.).sqrt();
    let (t, b) = basis(n);
    (t * (phi.cos() * sin) + b * (phi.sin() * sin) + n * cos).normalize()
}

fn sh_basis(n: Vec3) -> [f32; 9] {
    let (x, y, z) = (n.x, n.y, n.z);
    [
        0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3. * z * z - 1.),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ]
}

/// Direction at a cube texel center, with WebGPU cube face orientation.
fn cube_direction(face: u32, x: u32, y: u32, size: u32) -> Vec3 {
    let u = 2. * (x as f32 + 0.5) / size as f32 - 1.;
    let v = 2. * (y as f32 + 0.5) / size as f32 - 1.;
    match face {
        0 => Vec3::new(1., -v, -u),
        1 => Vec3::new(-1., -v, u),
        2 => Vec3::new(u, 1., v),
        3 => Vec3::new(u, -1., -v),
        4 => Vec3::new(u, -v, 1.),
        _ => Vec3::new(-u, -v, -1.),
    }
    .normalize()
}

fn smith_g1(cos: f32, alpha2: f32) -> f32 {
    2. * cos / (cos + (alpha2 + (1. - alpha2) * cos * cos).sqrt()).max(0.000001)
}

/// Integrate the two Schlick Fresnel terms for a GGX BRDF.
fn integrate_brdf(no_v: f32, roughness: f32, samples: u32) -> [f32; 2] {
    let nv = no_v.clamp(0.0001, 1.);
    let roughness = roughness.clamp(0.001, 1.);
    let v = Vec3::new((1. - nv * nv).max(0.).sqrt(), 0., nv);
    let mut result = Vec2::ZERO;
    for i in 0..samples {
        let h = ggx_half(Vec2::new(i as f32 / samples as f32, radical_inverse(i)), Vec3::Z, roughness);
        let vh = v.dot(h).max(0.);
        let l = 2. * vh * h - v;
        let nl = l.z.max(0.);
        let nh = h.z.max(0.);
        if nl > 0. && nh > 0. && vh > 0. {
            let alpha2 = roughness.powi(4);
            let g = smith_g1(nv, alpha2) * smith_g1(nl, alpha2);
            let visibility = g * vh / (nh * nv).max(0.000001);
            let fc = (1. - vh).powi(5);
            result += Vec2::new(1. - fc, fc) * visibility;
        }
    }
    (result / samples.max(1) as f32).to_array()
}

/// Build a row-major table indexed by roughness and view-normal cosine.
pub fn brdf_table(size: u32, samples: u32) -> Result<Vec<[f32; 2]>, EnvironmentError> {
    if !(4..=128).contains(&size) || !(16..=4096).contains(&samples) {
        return Err(EnvironmentError::InvalidConfig);
    }
    let mut table = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            table.push(integrate_brdf((x as f32 + 0.5) / size as f32, (y as f32 + 0.5) / size as f32, samples));
        }
    }
    Ok(table)
}

impl EnvironmentBake {
    /// Bake linear HDR radiance from a unit-direction sampler.
    pub fn from_fn(config: EnvironmentConfig, sample: impl Fn(Vec3) -> Vec3) -> Result<Self, EnvironmentError> {
        if !config.face_size.is_power_of_two()
            || config.face_size > 128
            || !(4..=128).contains(&config.brdf_size)
            || !(16..=4096).contains(&config.samples)
        {
            return Err(EnvironmentError::InvalidConfig);
        }
        let radiance = |direction| {
            let c = sample(direction);
            if !c.is_finite() || c.min_element() < 0. || c.max_element() > 65000. {
                Err(EnvironmentError::InvalidRadiance)
            } else {
                Ok(c)
            }
        };
        let mut sh = [Vec3::ZERO; 9];
        let sphere_samples = 4096u32;
        for i in 0..sphere_samples {
            let z = 1. - 2. * (i as f32 + 0.5) / sphere_samples as f32;
            let phi = i as f32 * 2.399_963_1;
            let r = (1. - z * z).sqrt();
            let n = Vec3::new(r * phi.cos(), r * phi.sin(), z);
            let c = radiance(n)?;
            for (coefficient, y) in sh.iter_mut().zip(sh_basis(n)) {
                *coefficient += c * y * (4. * std::f32::consts::PI / sphere_samples as f32);
            }
        }
        // Cosine convolution divided by pi, for Lambert diffuse irradiance.
        for (i, coefficient) in sh.iter_mut().enumerate() {
            *coefficient *= if i == 0 {
                1.
            } else if i < 4 {
                2. / 3.
            } else {
                0.25
            };
        }
        let levels = config.face_size.ilog2() + 1;
        let mut mips = Vec::with_capacity(levels as usize);
        for level in 0..levels {
            let size = config.face_size >> level;
            let roughness = if levels == 1 { 0. } else { level as f32 / (levels - 1) as f32 };
            let mut pixels = Vec::with_capacity((6 * size * size) as usize);
            for face in 0..6 {
                for y in 0..size {
                    for x in 0..size {
                        let n = cube_direction(face, x, y, size);
                        let color = if level == 0 {
                            radiance(n)?
                        } else {
                            let mut sum = Vec3::ZERO;
                            let mut weight = 0.;
                            for i in 0..config.samples {
                                let h = ggx_half(
                                    Vec2::new(i as f32 / config.samples as f32, radical_inverse(i)),
                                    n,
                                    roughness,
                                );
                                let l = (2. * n.dot(h) * h - n).normalize();
                                let nl = n.dot(l).max(0.);
                                if nl > 0. {
                                    sum += radiance(l)? * nl;
                                    weight += nl;
                                }
                            }
                            sum / weight.max(0.000001)
                        };
                        pixels.push([color.x, color.y, color.z, 1.]);
                    }
                }
            }
            mips.push(pixels);
        }
        let brdf = brdf_table(config.brdf_size, config.samples)?;
        Ok(Self { config, mips, diffuse_sh: sh, brdf })
    }

    pub fn config(&self) -> EnvironmentConfig {
        self.config
    }
    pub fn mips(&self) -> &[Vec<[f32; 4]>] {
        &self.mips
    }
    pub fn diffuse_sh(&self) -> &[Vec3; 9] {
        &self.diffuse_sh
    }
    pub fn brdf(&self) -> &[[f32; 2]] {
        &self.brdf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_furnace_preserves_prefilter_and_diffuse() {
        let bake =
            EnvironmentBake::from_fn(EnvironmentConfig { face_size: 4, brdf_size: 8, samples: 64 }, |_| Vec3::ONE)
                .unwrap();
        for mip in bake.mips() {
            for pixel in mip {
                assert!((Vec3::from_array([pixel[0], pixel[1], pixel[2]]) - Vec3::ONE).length() < 0.0001);
            }
        }
        for n in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Z] {
            let diffuse = bake.diffuse_sh().iter().zip(sh_basis(n)).fold(Vec3::ZERO, |a, (c, y)| a + *c * y);
            assert!((diffuse - Vec3::ONE).length() < 0.002, "{diffuse:?}");
        }
        assert!(bake.brdf().iter().all(|v| v.iter().all(|x| x.is_finite() && *x >= 0.) && v[0] + v[1] < 1.1));
    }

    #[test]
    fn rejects_invalid_config_and_radiance() {
        let config = EnvironmentConfig { face_size: 4, brdf_size: 4, samples: 16 };
        assert!(matches!(
            EnvironmentBake::from_fn(EnvironmentConfig { face_size: 3, ..config }, |_| Vec3::ONE),
            Err(EnvironmentError::InvalidConfig)
        ));
        assert!(matches!(
            EnvironmentBake::from_fn(config, |_| Vec3::splat(f32::NAN)),
            Err(EnvironmentError::InvalidRadiance)
        ));
        assert!(matches!(EnvironmentBake::from_fn(config, |_| -Vec3::ONE), Err(EnvironmentError::InvalidRadiance)));
    }
}
