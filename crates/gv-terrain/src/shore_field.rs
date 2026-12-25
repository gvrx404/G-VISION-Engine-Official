//! Signed distance from wet and dry terrain samples.
use glam::UVec2;

/// Transform between water mesh coordinates and the shoreline sample grid.
#[derive(Debug, Clone, Copy)]
pub struct ShoreMapping {
    pub mesh_origin: glam::DVec3,
    pub field_origin: glam::DVec2,
    pub spacing: f64,
    pub foam_width: f32,
}

pub struct ShoreField {
    size: UVec2,
    /// Positive in wet samples, negative in dry samples, in meters.
    pub distance: Vec<f32>,
}

impl ShoreField {
    /// Exact Euclidean distance to the nearest opposite-class sample.
    /// Uniform grids saturate at max_distance.
    pub fn build(size: UVec2, wet: &[bool], spacing: f64, max_distance: f64) -> Option<Self> {
        let [w, h] = size.to_array();
        let count = (w as usize).checked_mul(h as usize)?;
        if w == 0
            || h == 0
            || count > 2_000_000
            || wet.len() != count
            || !spacing.is_finite()
            || spacing <= 0.
            || !max_distance.is_finite()
            || max_distance <= 0.
            || max_distance > f64::from(f32::MAX)
        {
            return None;
        }
        fn transform(input: &[f64], output: &mut [f64], sites: &mut Vec<usize>, boundaries: &mut Vec<f64>) {
            let n = input.len();
            sites.clear();
            boundaries.clear();
            for q in 0..n {
                if !input[q].is_finite() {
                    continue;
                }
                let mut boundary = f64::NEG_INFINITY;
                while let Some(&p) = sites.last() {
                    let (qf, pf) = (q as f64, p as f64);
                    boundary = ((input[q] + qf * qf) - (input[p] + pf * pf)) / (2. * (qf - pf));
                    if boundary > *boundaries.last().unwrap() {
                        break;
                    }
                    sites.pop();
                    boundaries.pop();
                }
                if sites.is_empty() {
                    boundary = f64::NEG_INFINITY;
                }
                sites.push(q);
                boundaries.push(boundary);
            }
            if sites.is_empty() {
                output.fill(f64::INFINITY);
                return;
            }
            let mut site = 0;
            for (q, out) in output.iter_mut().enumerate() {
                while site + 1 < sites.len() && boundaries[site + 1] < q as f64 {
                    site += 1;
                }
                let d = q as f64 - sites[site] as f64;
                *out = d * d + input[sites[site]];
            }
        }
        let line_len = w.max(h) as usize;
        let mut sites = Vec::new();
        sites.try_reserve_exact(line_len).ok()?;
        let mut boundaries = Vec::new();
        boundaries.try_reserve_exact(line_len).ok()?;
        let mut distances = |feature: bool| -> Option<Vec<f64>> {
            let mut grid = Vec::new();
            grid.try_reserve_exact(count).ok()?;
            grid.resize(count, f64::INFINITY);
            let mut input = Vec::new();
            input.try_reserve_exact(line_len).ok()?;
            input.resize(line_len, 0.);
            let mut output = Vec::new();
            output.try_reserve_exact(line_len).ok()?;
            output.resize(line_len, 0.);
            for z in 0..h as usize {
                for x in 0..w as usize {
                    input[x] = if wet[z * w as usize + x] == feature { 0. } else { f64::INFINITY };
                }
                transform(&input[..w as usize], &mut output[..w as usize], &mut sites, &mut boundaries);
                grid[z * w as usize..(z + 1) * w as usize].copy_from_slice(&output[..w as usize]);
            }
            for x in 0..w as usize {
                for z in 0..h as usize {
                    input[z] = grid[z * w as usize + x];
                }
                transform(&input[..h as usize], &mut output[..h as usize], &mut sites, &mut boundaries);
                for z in 0..h as usize {
                    grid[z * w as usize + x] = output[z];
                }
            }
            Some(grid)
        };
        let to_wet = distances(true)?;
        let to_dry = distances(false)?;
        let mut distance = Vec::new();
        distance.try_reserve_exact(count).ok()?;
        for (i, &is_wet) in wet.iter().enumerate() {
            let squared = if is_wet { to_dry[i] } else { to_wet[i] };
            let d = (squared.sqrt() * spacing).min(max_distance) as f32;
            distance.push(if is_wet { d } else { -d });
        }
        Some(Self { size, distance })
    }

    /// Extract a subregion after building a field with neighboring samples.
    /// A halo at least as wide as max_distance keeps tile boundaries consistent.
    pub fn crop(&self, min: UVec2, size: UVec2) -> Option<Self> {
        let end_x = min.x.checked_add(size.x)?;
        let end_z = min.y.checked_add(size.y)?;
        let count = (self.size.x as usize).checked_mul(self.size.y as usize)?;
        if size.min_element() == 0 || end_x > self.size.x || end_z > self.size.y || self.distance.len() != count {
            return None;
        }
        let crop_count = (size.x as usize).checked_mul(size.y as usize)?;
        let mut distance = Vec::new();
        distance.try_reserve_exact(crop_count).ok()?;
        for z in min.y..end_z {
            let start = z as usize * self.size.x as usize + min.x as usize;
            distance.extend_from_slice(&self.distance[start..start + size.x as usize]);
        }
        Some(Self { size, distance })
    }

    /// Sample wet-side foam at a grid coordinate. Outside the field is zero.
    pub fn foam_at(&self, x: f64, z: f64, width: f32) -> Option<f32> {
        if !width.is_finite() || width <= 0. {
            return None;
        }
        let [w, h] = self.size.to_array();
        let count = (w as usize).checked_mul(h as usize)?;
        if self.distance.len() != count {
            return None;
        }
        self.sample_foam(x, z, width, w as usize, h as usize)
    }

    fn sample_foam(&self, x: f64, z: f64, width: f32, w: usize, h: usize) -> Option<f32> {
        if !x.is_finite() || !z.is_finite() || x < 0. || z < 0. || x > (w - 1) as f64 || z > (h - 1) as f64 {
            return Some(0.);
        }
        let x0 = x.floor() as usize;
        let z0 = z.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let z1 = (z0 + 1).min(h - 1);
        let u = x - x0 as f64;
        let v = z - z0 as f64;
        let at = |x: usize, z: usize| f64::from(self.distance[z * w + x]);
        let d = (at(x0, z0) * (1. - u) + at(x1, z0) * u) * (1. - v) + (at(x0, z1) * (1. - u) + at(x1, z1) * u) * v;
        if d <= 0. {
            return Some(0.);
        }
        let t = (d / f64::from(width)).clamp(0., 1.);
        Some((1. - t * t * (3. - 2. * t)) as f32)
    }

    /// Sample a world-aligned field at origin-relative water vertices.
    pub fn mesh_foam(
        &self,
        mesh: &crate::water::WaterMesh,
        mesh_origin: glam::DVec3,
        field_origin: glam::DVec2,
        spacing: f64,
        width: f32,
    ) -> Option<Vec<f32>> {
        let mut foam = Vec::new();
        foam.try_reserve_exact(mesh.positions.len()).ok()?;
        self.mesh_foam_into(mesh, mesh_origin, field_origin, spacing, width, &mut foam)?;
        Some(foam)
    }

    /// Fill reusable storage with a world-aligned foam sample for each water vertex.
    /// Clears the destination first and retains its capacity for subsequent calls.
    pub fn mesh_foam_into(
        &self,
        mesh: &crate::water::WaterMesh,
        mesh_origin: glam::DVec3,
        field_origin: glam::DVec2,
        spacing: f64,
        width: f32,
        foam: &mut Vec<f32>,
    ) -> Option<()> {
        if !mesh_origin.is_finite() || !field_origin.is_finite() || !spacing.is_finite() || spacing <= 0. {
            return None;
        }
        if !width.is_finite() || width <= 0. {
            return None;
        }
        let [w, h] = self.size.to_array();
        let count = (w as usize).checked_mul(h as usize)?;
        if w == 0 || h == 0 || self.distance.len() != count {
            return None;
        }
        let (w, h) = (w as usize, h as usize);
        foam.clear();
        foam.try_reserve(mesh.positions.len()).ok()?;
        for p in &mesh.positions {
            let world = mesh_origin + glam::Vec3::from_array(*p).as_dvec3();
            if !world.is_finite() {
                return None;
            }
            let grid = (glam::DVec2::new(world.x, world.z) - field_origin) / spacing;
            foam.push(self.sample_foam(grid.x, grid.y, width, w, h)?);
        }
        Some(())
    }

    /// Wet-side foam strength, fading to zero at the requested width.
    pub fn foam(&self, width: f32) -> Option<Vec<u8>> {
        if !width.is_finite() || width <= 0. {
            return None;
        }
        let mut foam = Vec::new();
        foam.try_reserve_exact(self.distance.len()).ok()?;
        foam.extend(self.distance.iter().map(|&d| {
            if d <= 0. {
                return 0;
            }
            let t = (d / width).clamp(0., 1.);
            ((1. - t * t * (3. - 2. * t)) * 255.).round() as u8
        }));
        Some(foam)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_distances_and_foam() {
        let field = ShoreField::build(
            UVec2::splat(3),
            &[true, false, false, false, false, false, false, false, false],
            2.,
            10.,
        )
        .unwrap();
        assert_eq!(field.distance[0], 2.);
        assert_eq!(field.distance[1], -2.);
        assert!((field.distance[4] + 2f32.sqrt() * 2.).abs() < 1e-5);
        assert_eq!(field.foam(4.).unwrap()[0], 128);
        assert_eq!(field.foam(4.).unwrap()[1], 0);
    }

    #[test]
    fn crops_shared_halo_without_changing_distances() {
        let field = ShoreField::build(UVec2::new(5, 1), &[false, false, true, true, true], 1., 3.).unwrap();
        let left = field.crop(UVec2::ZERO, UVec2::new(3, 1)).unwrap();
        let right = field.crop(UVec2::new(2, 0), UVec2::new(3, 1)).unwrap();
        assert_eq!(left.distance[2], right.distance[0]);
        assert_eq!(right.distance, [1., 2., 3.]);
        assert!(field.crop(UVec2::new(4, 0), UVec2::splat(2)).is_none());
    }

    #[test]
    fn samples_foam_in_grid_coordinates() {
        let field = ShoreField::build(UVec2::splat(2), &[true, false, false, false], 1., 5.).unwrap();
        assert_eq!(field.foam_at(0., 0., 2.), Some(0.5));
        assert_eq!(field.foam_at(1., 1., 2.), Some(0.));
        assert_eq!(field.foam_at(-1., 0., 2.), Some(0.));
        assert!(field.foam_at(0., 0., f32::NAN).is_none());
        let mesh = crate::water::WaterMesh {
            positions: vec![[0., 0., 0.], [1., 0., 1.]],
            normals: vec![[0., 1., 0.]; 2],
            indices: vec![],
        };
        assert_eq!(
            field.mesh_foam(&mesh, glam::DVec3::new(10., 0., 20.), glam::DVec2::new(10., 20.), 1., 2.).unwrap(),
            [0.5, 0.]
        );
        let mut foam = Vec::with_capacity(8);
        assert!(field
            .mesh_foam_into(&mesh, glam::DVec3::new(10., 0., 20.), glam::DVec2::new(10., 20.), 1., 2., &mut foam)
            .is_some());
        assert_eq!(foam, [0.5, 0.]);
        let capacity = foam.capacity();
        assert!(field
            .mesh_foam_into(&mesh, glam::DVec3::new(10., 0., 20.), glam::DVec2::new(10., 20.), 1., 2., &mut foam)
            .is_some());
        assert_eq!(foam, [0.5, 0.]);
        assert_eq!(foam.capacity(), capacity);
    }

    #[test]
    fn saturates_uniform_and_rejects_invalid_inputs() {
        let field = ShoreField::build(UVec2::splat(2), &[false; 4], 1., 5.).unwrap();
        assert_eq!(field.distance, [-5.; 4]);
        assert!(field.foam(0.).is_none());
        assert!(ShoreField::build(UVec2::splat(2), &[true; 3], 1., 2.).is_none());
    }
}
