//! Shared island geometry for rendering and collision.
use glam::Vec3;
use gv_render_wgpu::MeshVertex;

pub struct Island {
    pub vertices: Vec<MeshVertex>,
    pub positions: Vec<Vec3>,
    pub indices: Vec<u32>,
}

fn noise(x: f32, z: f32) -> f32 {
    let hash = |x: i32, z: i32| {
        let mut h = (x as u32).wrapping_mul(374761393) ^ (z as u32).wrapping_mul(668265263);
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.
    };
    let (ix, iz) = (x.floor() as i32, z.floor() as i32);
    let smooth = |t: f32| t * t * (3. - 2. * t);
    let (u, v) = (smooth(x - x.floor()), smooth(z - z.floor()));
    let a = hash(ix, iz) * (1. - u) + hash(ix + 1, iz) * u;
    let b = hash(ix, iz + 1) * (1. - u) + hash(ix + 1, iz + 1) * u;
    a * (1. - v) + b * v
}

pub fn height(x: f32, z: f32) -> f32 {
    let radius = (x * x + z * z).sqrt();
    let t = ((radius - 14.) / 20.).clamp(0., 1.);
    let land = 1. - t * t * (3. - 2. * t);
    let hills =
        (noise(x * 0.09, z * 0.09) - noise(0., 0.)) * 2.5 + (noise(x * 0.24 + 17., z * 0.24) - noise(17., 0.)) * 0.5;
    -6. + land * (4.5 + hills)
}

/// Sample the same triangle diagonal used by the collision mesh.
pub fn surface(x: f64, z: f64) -> gv_terrain::scatter::Surface {
    use gv_terrain::scatter::Surface;
    if !x.is_finite() || !z.is_finite() || !(-40. ..40.).contains(&x) || !(-40. ..40.).contains(&z) {
        return Surface { height: 0., normal_y: 0., mask: 0. };
    }
    let (ix, iz) = (x.floor() as f32, z.floor() as f32);
    let (fx, fz) = (x - f64::from(ix), z - f64::from(iz));
    let (a, b, c, d) = (
        f64::from(height(ix, iz)),
        f64::from(height(ix, iz + 1.)),
        f64::from(height(ix + 1., iz + 1.)),
        f64::from(height(ix + 1., iz)),
    );
    let (height, dx, dz) = if fz >= fx {
        (a + (b - a) * fz + (c - b) * fx, c - b, b - a)
    } else {
        (a + (d - a) * fx + (c - d) * fz, d - a, c - d)
    };
    // Reserve the platform and the two authored obstacles.
    let reserved = x.hypot(z) < 4.5 || (x - 6.).abs() < 1.5 && z.abs() < 6. || (x + 5.).abs() < 2. && z.abs() < 3.;
    Surface { height, normal_y: 1. / (1. + dx * dx + dz * dz).sqrt(), mask: if reserved { 0. } else { 1. } }
}

impl Island {
    pub fn build() -> Self {
        const SIDE: u32 = 81;
        let mut vertices = Vec::with_capacity((SIDE * SIDE) as usize);
        let mut positions = Vec::with_capacity((SIDE * SIDE) as usize);
        let mut indices = Vec::with_capacity(((SIDE - 1) * (SIDE - 1) * 6) as usize);
        for z in 0..SIDE {
            for x in 0..SIDE {
                let (x, z) = (x as f32 - 40., z as f32 - 40.);
                let y = height(x, z);
                let position = Vec3::new(x, y, z);
                let normal =
                    Vec3::new(height(x - 0.5, z) - height(x + 0.5, z), 1., height(x, z - 0.5) - height(x, z + 0.5))
                        .normalize();
                let shore = ((y + 3.2) * 1.2).clamp(0., 1.);
                let slope = ((1. - normal.y) * 5.).clamp(0., 1.);
                let green = Vec3::new(0.48, 0.62, 0.34).lerp(Vec3::new(0.65, 0.65, 0.59), slope);
                let color = Vec3::new(0.88, 0.75, 0.52).lerp(green, shore);
                let uv = [x / 4., z / 4.];
                positions.push(position);
                vertices.push(MeshVertex {
                    position: position.to_array(),
                    normal: normal.to_array(),
                    material: [color.x, color.y, color.z, 0.],
                    uv,
                    uv_normal: uv,
                    alpha: [1., 0.],
                    pbr: [0., 0.85],
                    map_factors: [1., 0.],
                    ..bytemuck::Zeroable::zeroed()
                });
            }
        }
        for z in 0..SIDE - 1 {
            for x in 0..SIDE - 1 {
                let a = z * SIDE + x;
                let b = a + SIDE;
                indices.extend([a, b, b + 1, a, b + 1, a + 1]);
            }
        }
        Self { vertices, positions, indices }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn collision_and_render_share_geometry() {
        let island = Island::build();
        assert_eq!(island.positions.len(), island.vertices.len());
        assert!(island.indices.iter().all(|&i| (i as usize) < island.positions.len()));
        assert!((height(0., 0.) + 1.5).abs() < 0.001);
        assert_eq!(height(40., 0.), -6.);
        let tri = &island.indices[..3];
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| island.positions[i as usize]);
        assert!((b - a).cross(c - a).y > 0.);
    }

    #[test]
    fn physics_hits_the_rendered_island() {
        let island = Island::build();
        let mut physics = gv_jolt::Physics::new().unwrap();
        let body =
            physics.add_static_mesh(Vec3::ZERO, glam::Quat::IDENTITY, &island.positions, &island.indices).unwrap();
        let (hit, fraction) = physics.ray(Vec3::Y * 10., -Vec3::Y * 20.).unwrap();
        assert_eq!(hit, body);
        assert!((10. - fraction * 20. - height(0., 0.)).abs() < 0.01);
    }
}
