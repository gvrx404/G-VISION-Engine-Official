//! Analytic water surfaces shared by rendering and world queries.
use glam::{DVec2, DVec3};

#[derive(Debug, Clone, Copy)]
pub struct Wave {
    pub direction: DVec2,
    pub amplitude: f64,
    pub wavelength: f64,
    /// Angular speed in radians per second.
    pub speed: f64,
    pub phase: f64,
}

#[derive(Debug, Clone)]
pub struct WaterSurface {
    level: f64,
    waves: Vec<Wave>,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterSample {
    pub height: f64,
    pub normal: DVec3,
    /// Time derivative of surface height at fixed world XZ, in meters per second.
    pub vertical_velocity: f64,
}

impl WaterSample {
    /// Add a ripple's height and derivatives to this surface sample.
    pub(crate) fn with_ripple(self, ripple: crate::ripples::RippleSample) -> Option<Self> {
        if self.normal.y <= 0. {
            return None;
        }
        let gradient = DVec2::new(-self.normal.x / self.normal.y, -self.normal.z / self.normal.y) + ripple.gradient;
        let height = self.height + ripple.height;
        let vertical_velocity = self.vertical_velocity + ripple.velocity;
        let normal = DVec3::new(-gradient.x, 1., -gradient.y).try_normalize()?;
        (height.is_finite() && vertical_velocity.is_finite()).then_some(Self { height, normal, vertical_velocity })
    }
}

/// A finite water body with half-open world-space XZ bounds.
#[derive(Debug, Clone)]
pub struct WaterBody {
    min: DVec2,
    max: DVec2,
    pub surface: WaterSurface,
}

impl WaterBody {
    pub fn new(min: DVec2, max: DVec2, surface: WaterSurface) -> Option<Self> {
        (min.is_finite() && max.is_finite() && min.x < max.x && min.y < max.y).then_some(Self { min, max, surface })
    }

    pub fn contains(&self, xz: DVec2) -> bool {
        xz.is_finite() && xz.x >= self.min.x && xz.y >= self.min.y && xz.x < self.max.x && xz.y < self.max.y
    }

    /// Build a render mesh using this body's bounds and surface.
    pub fn grid(&self, cells: [u32; 2], origin: DVec3, seconds: f64) -> Option<WaterMesh> {
        self.surface.grid(self.min, self.max, cells, origin, seconds)
    }

    /// Select a mesh resolution while preserving the previous level for hysteresis.
    pub fn grid_lod(
        &self,
        lod: &crate::water_lod::WaterLod,
        camera: DVec2,
        previous: Option<usize>,
        origin: DVec3,
        seconds: f64,
    ) -> Option<(usize, WaterMesh)> {
        let level = lod.select(camera, self.min, self.max, previous)?;
        Some((level, self.grid(lod.cells(level)?, origin, seconds)?))
    }

    pub fn bounds(&self) -> [DVec2; 2] {
        [self.min, self.max]
    }
}

/// Water bodies keyed by stable IDs. Overlaps select the highest sampled surface.
#[derive(Debug, Default, Clone)]
pub struct WaterBodies {
    bodies: std::collections::BTreeMap<u32, WaterBody>,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterHit {
    pub id: u32,
    pub sample: WaterSample,
}

impl WaterBodies {
    pub fn insert(&mut self, id: u32, body: WaterBody) -> Option<WaterBody> {
        self.bodies.insert(id, body)
    }

    pub fn remove(&mut self, id: u32) -> Option<WaterBody> {
        self.bodies.remove(&id)
    }

    /// Return the highest surface at XZ. Equal heights select the smaller ID.
    pub fn sample(&self, xz: DVec2, seconds: f64) -> Option<WaterHit> {
        if !xz.is_finite() || !seconds.is_finite() {
            return None;
        }
        let mut best: Option<WaterHit> = None;
        for (&id, body) in &self.bodies {
            if !body.contains(xz) {
                continue;
            }
            if let Some(sample) = body.surface.sample(xz, seconds) {
                if best.is_none_or(|hit| sample.height > hit.sample.height) {
                    best = Some(WaterHit { id, sample });
                }
            }
        }
        best
    }
}

#[derive(Default)]
pub struct WaterVertices {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
}

#[derive(Default)]
pub struct WaterMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl WaterMesh {
    /// Sample terrain beneath each origin-relative vertex. Missing terrain is dry.
    /// The origin must match the one passed to `WaterSurface::grid`.
    pub fn shoreline_depths(&self, origin: DVec3, ground: impl Fn(f64, f64) -> Option<f64>) -> Option<Vec<f32>> {
        if !origin.is_finite() {
            return None;
        }
        let mut depths = Vec::new();
        depths.try_reserve_exact(self.positions.len()).ok()?;
        for p in &self.positions {
            let world = origin + glam::Vec3::from_array(*p).as_dvec3();
            if !world.is_finite() {
                return None;
            }
            let depth = match ground(world.x, world.z) {
                Some(height) if height.is_finite() => (world.y - height).max(0.),
                Some(_) => return None,
                None => 0.,
            } as f32;
            if !depth.is_finite() {
                return None;
            }
            depths.push(depth);
        }
        Some(depths)
    }
}

impl WaterSurface {
    /// Retained wave-definition payload owned by this surface.
    pub fn retained_cpu_bytes(&self) -> usize {
        self.waves.capacity().saturating_mul(std::mem::size_of::<Wave>())
    }

    pub fn new(level: f64, mut waves: Vec<Wave>) -> Option<Self> {
        if !level.is_finite() || waves.len() > 8 {
            return None;
        }
        for wave in &mut waves {
            if !wave.direction.is_finite()
                || !wave.amplitude.is_finite()
                || wave.amplitude < 0.
                || !wave.wavelength.is_finite()
                || wave.wavelength < 0.01
                || !wave.speed.is_finite()
                || !wave.phase.is_finite()
            {
                return None;
            }
            wave.direction = wave.direction.try_normalize()?;
        }
        Some(Self { level, waves })
    }

    /// Whether height or normals can change with time.
    pub fn is_animated(&self) -> bool {
        self.waves.iter().any(|wave| wave.amplitude != 0. && wave.speed != 0.)
    }

    /// Sample the same directional wave sum and its analytic normal at world XZ.
    pub fn sample(&self, xz: DVec2, seconds: f64) -> Option<WaterSample> {
        if !xz.is_finite() || !seconds.is_finite() {
            return None;
        }
        let mut height = self.level;
        let mut gradient = DVec2::ZERO;
        let mut vertical_velocity = 0.;
        for wave in &self.waves {
            // A disabled wave contributes nothing, even at coordinates or
            // times where its phase would overflow.
            if wave.amplitude == 0. {
                continue;
            }
            let k = std::f64::consts::TAU / wave.wavelength;
            let phase = k * wave.direction.dot(xz) + wave.speed * seconds + wave.phase;
            if !phase.is_finite() {
                return None;
            }
            let (sin, cos) = phase.sin_cos();
            height += wave.amplitude * sin;
            vertical_velocity += wave.amplitude * wave.speed * cos;
            gradient += wave.direction * (wave.amplitude * k * cos);
        }
        let normal = DVec3::new(-gradient.x, 1., -gradient.y).try_normalize()?;
        (height.is_finite() && vertical_velocity.is_finite()).then_some(WaterSample {
            height,
            normal,
            vertical_velocity,
        })
    }

    /// Sample the base surface together with localized ripple events.
    pub fn sample_with_ripples(
        &self,
        xz: DVec2,
        seconds: f64,
        ripples: &crate::ripples::Ripples,
    ) -> Option<WaterSample> {
        self.sample(xz, seconds)?.with_ripple(ripples.sample(xz, seconds)?)
    }

    /// Sample grid vertices without rebuilding index topology.
    pub fn grid_vertices(
        &self,
        min: DVec2,
        max: DVec2,
        cells: [u32; 2],
        origin: DVec3,
        seconds: f64,
    ) -> Option<WaterVertices> {
        let mut vertices = WaterVertices::default();
        self.grid_vertices_into(min, max, cells, origin, seconds, &mut vertices)?;
        Some(vertices)
    }

    /// Reuse vertex storage across animation updates. On failure the output may be partial.
    pub fn grid_vertices_into(
        &self,
        min: DVec2,
        max: DVec2,
        cells: [u32; 2],
        origin: DVec3,
        seconds: f64,
        output: &mut WaterVertices,
    ) -> Option<()> {
        self.grid_vertices_with_ripples_into(min, max, cells, origin, seconds, None, output)
    }

    /// Reuse output storage while sampling optional ripple events.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grid_vertices_with_ripples_into(
        &self,
        min: DVec2,
        max: DVec2,
        cells: [u32; 2],
        origin: DVec3,
        seconds: f64,
        ripples: Option<&crate::ripples::Ripples>,
        output: &mut WaterVertices,
    ) -> Option<()> {
        let [nx, nz] = cells;
        if !min.is_finite()
            || !max.is_finite()
            || !origin.is_finite()
            || !seconds.is_finite()
            || min.x >= max.x
            || min.y >= max.y
            || nx == 0
            || nz == 0
            || u64::from(nx).checked_add(1)?.checked_mul(u64::from(nz).checked_add(1)?)? > 1_000_000
        {
            return None;
        }
        let count = ((nx + 1) * (nz + 1)) as usize;
        output.positions.try_reserve(count.saturating_sub(output.positions.len())).ok()?;
        output.normals.try_reserve(count.saturating_sub(output.normals.len())).ok()?;
        output.positions.clear();
        output.normals.clear();
        for z in 0..=nz {
            for x in 0..=nx {
                let p = min + (max - min) * DVec2::new(f64::from(x) / f64::from(nx), f64::from(z) / f64::from(nz));
                let sample = match ripples {
                    Some(ripples) => self.sample_with_ripples(p, seconds, ripples)?,
                    None => self.sample(p, seconds)?,
                };
                let local = (DVec3::new(p.x, sample.height, p.y) - origin).as_vec3();
                if !local.is_finite() {
                    return None;
                }
                output.positions.push(local.to_array());
                output.normals.push(sample.normal.as_vec3().to_array());
            }
        }
        Some(())
    }

    /// Build a grid using the same ripple samples as gameplay queries.
    pub fn grid_with_ripples(
        &self,
        min: DVec2,
        max: DVec2,
        cells: [u32; 2],
        origin: DVec3,
        seconds: f64,
        ripples: &crate::ripples::Ripples,
    ) -> Option<WaterMesh> {
        let mut vertices = WaterVertices::default();
        self.grid_vertices_with_ripples_into(min, max, cells, origin, seconds, Some(ripples), &mut vertices)?;
        Self::mesh_from_vertices(vertices, cells)
    }

    /// Build an origin-relative grid over a world-space rectangle.
    pub fn grid(&self, min: DVec2, max: DVec2, cells: [u32; 2], origin: DVec3, seconds: f64) -> Option<WaterMesh> {
        let WaterVertices { positions, normals } = self.grid_vertices(min, max, cells, origin, seconds)?;
        Self::mesh_from_vertices(WaterVertices { positions, normals }, cells)
    }

    fn mesh_from_vertices(vertices: WaterVertices, cells: [u32; 2]) -> Option<WaterMesh> {
        let WaterVertices { positions, normals } = vertices;
        let [nx, nz] = cells;
        let index_count = usize::try_from(nx).ok()?.checked_mul(usize::try_from(nz).ok()?)?.checked_mul(6)?;
        let mut indices = Vec::new();
        indices.try_reserve_exact(index_count).ok()?;
        for z in 0..nz {
            for x in 0..nx {
                let a = z * (nx + 1) + x;
                let b = a + nx + 1;
                indices.extend([a, b, b + 1, a, b + 1, a + 1]);
            }
        }
        Some(WaterMesh { positions, normals, indices })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_body_uses_selected_lod_topology() {
        let body = WaterBody::new(DVec2::ZERO, DVec2::ONE, WaterSurface::new(0., vec![]).unwrap()).unwrap();
        let lod = crate::water_lod::WaterLod::new(vec![[4, 4], [1, 1]], vec![10.], 0.1).unwrap();
        let (level, mesh) = body.grid_lod(&lod, DVec2::ZERO, None, DVec3::ZERO, 0.).unwrap();
        assert_eq!((level, mesh.positions.len()), (0, 25));
        let (level, mesh) = body.grid_lod(&lod, DVec2::splat(100.), Some(level), DVec3::ZERO, 0.).unwrap();
        assert_eq!((level, mesh.positions.len()), (1, 4));
    }

    #[test]
    fn ripple_mesh_matches_surface_queries() {
        let surface = WaterSurface::new(2., vec![]).unwrap();
        let mut ripples = crate::ripples::Ripples::default();
        assert!(ripples.push(crate::ripples::Ripple {
            center: DVec2::ZERO,
            start: 0.,
            amplitude: 0.2,
            wavelength: 2.,
            speed: 1.,
            radius: 5.,
            lifetime: 4.,
        }));
        let mesh = surface.grid_with_ripples(DVec2::ZERO, DVec2::splat(2.), [2, 2], DVec3::ZERO, 1., &ripples).unwrap();
        let sample = surface.sample_with_ripples(DVec2::ONE, 1., &ripples).unwrap();
        assert!((f64::from(mesh.positions[4][1]) - sample.height).abs() < 1e-6);
        assert!((glam::Vec3::from_array(mesh.normals[4]).as_dvec3() - sample.normal).length() < 1e-6);
    }

    #[test]
    fn disabled_waves_do_not_overflow_surface_sampling() {
        let wave = Wave { direction: DVec2::X, amplitude: 0., wavelength: 0.01, speed: f64::MAX, phase: 0. };
        let surface = WaterSurface::new(3., vec![wave]).unwrap();
        assert!(!surface.is_animated());
        let sample = surface.sample(DVec2::ZERO, 2.).unwrap();
        assert_eq!(sample.height, 3.);
        assert_eq!(sample.normal, DVec3::Y);
        assert_eq!(sample.vertical_velocity, 0.);
    }

    #[test]
    fn grid_sampling_reuses_storage_and_detects_static_water() {
        let wave = Wave { direction: DVec2::X, amplitude: 0.5, wavelength: 8., speed: 2., phase: 0. };
        let animated = WaterSurface::new(0., vec![wave]).unwrap();
        assert!(animated.is_animated());
        assert!(!WaterSurface::new(0., vec![Wave { speed: 0., ..wave }]).unwrap().is_animated());
        assert!(!WaterSurface::new(0., vec![]).unwrap().is_animated());
        let mut vertices = WaterVertices::default();
        animated.grid_vertices_into(DVec2::ZERO, DVec2::ONE, [4, 4], DVec3::ZERO, 0., &mut vertices).unwrap();
        let positions = vertices.positions.as_ptr();
        let normals = vertices.normals.as_ptr();
        animated.grid_vertices_into(DVec2::ZERO, DVec2::ONE, [4, 4], DVec3::ZERO, 1., &mut vertices).unwrap();
        assert_eq!(positions, vertices.positions.as_ptr());
        assert_eq!(normals, vertices.normals.as_ptr());
    }

    #[test]
    fn body_grid_resampling_preserves_topology_and_origin() {
        let surface = WaterSurface::new(
            12.,
            vec![Wave { direction: DVec2::X, amplitude: 0.5, wavelength: 8., speed: 2., phase: 0. }],
        )
        .unwrap();
        let body = WaterBody::new(DVec2::new(100., 200.), DVec2::new(104., 204.), surface).unwrap();
        let origin = DVec3::new(100., 10., 200.);
        let mesh = body.grid([4, 4], origin, 0.).unwrap();
        let [min, max] = body.bounds();
        let WaterVertices { positions, normals } = body.surface.grid_vertices(min, max, [4, 4], origin, 0.).unwrap();
        assert_eq!(positions, mesh.positions);
        assert_eq!(normals, mesh.normals);
        let WaterVertices { positions: later, .. } = body.surface.grid_vertices(min, max, [4, 4], origin, 0.5).unwrap();
        assert_ne!(positions, later);
        assert!(body.grid([0, 4], origin, 0.).is_none());
    }

    #[test]
    fn bounded_bodies_select_highest_and_resolve_ties() {
        let body = |height| {
            WaterBody::new(DVec2::ZERO, DVec2::splat(10.), WaterSurface::new(height, vec![]).unwrap()).unwrap()
        };
        assert!(WaterBody::new(DVec2::ZERO, DVec2::ZERO, WaterSurface::new(0., vec![]).unwrap()).is_none());
        let mut bodies = WaterBodies::default();
        bodies.insert(7, body(2.));
        bodies.insert(3, body(2.));
        bodies.insert(9, body(4.));
        assert_eq!(bodies.sample(DVec2::ZERO, 0.).unwrap().id, 9);
        bodies.remove(9);
        assert_eq!(bodies.sample(DVec2::splat(5.), 0.).unwrap().id, 3);
        assert!(bodies.sample(DVec2::new(10., 5.), 0.).is_none());
        assert!(bodies.sample(DVec2::ZERO, f64::NAN).is_none());
    }

    #[test]
    fn shoreline_depths_use_world_origin() {
        let water = WaterSurface::new(12., vec![]).unwrap();
        let origin = DVec3::new(100., 10., 200.);
        let mesh = water.grid(DVec2::new(100., 200.), DVec2::new(102., 202.), [1, 1], origin, 0.).unwrap();
        let depths = mesh.shoreline_depths(origin, |x, _| if x == 100. { Some(9.) } else { None }).unwrap();
        assert_eq!(depths, vec![3., 0., 3., 0.]);
        assert!(mesh.shoreline_depths(origin, |_, _| Some(f64::NAN)).is_none());
        assert!(mesh.shoreline_depths(DVec3::splat(f64::NAN), |_, _| None).is_none());
    }

    #[test]
    fn analytic_normals_match_height_derivatives() {
        let wave = Wave { direction: DVec2::new(2., 1.), amplitude: 0.8, wavelength: 12., speed: 1.2, phase: 0.3 };
        let water = WaterSurface::new(4., vec![wave]).unwrap();
        let p = DVec2::new(123., -45.);
        let sample = water.sample(p, 2.).unwrap();
        let e = 1e-4;
        let dy_dt = (water.sample(p, 2. + e).unwrap().height - water.sample(p, 2. - e).unwrap().height) / (2. * e);
        assert!((sample.vertical_velocity - dy_dt).abs() < 1e-6);
        let dx = (water.sample(p + DVec2::X * e, 2.).unwrap().height
            - water.sample(p - DVec2::X * e, 2.).unwrap().height)
            / (2. * e);
        let dz = (water.sample(p + DVec2::Y * e, 2.).unwrap().height
            - water.sample(p - DVec2::Y * e, 2.).unwrap().height)
            / (2. * e);
        assert!((sample.normal - DVec3::new(-dx, 1., -dz).normalize()).length() < 1e-6);
        let mesh = water.grid(p, p + DVec2::splat(4.), [2, 3], DVec3::ZERO, 2.).unwrap();
        assert_eq!(mesh.positions.len(), 12);
        assert_eq!(mesh.indices.len(), 36);
        assert!(water.grid(p, p, [1, 1], DVec3::ZERO, 0.).is_none());
        assert!(WaterSurface::new(0., vec![Wave { direction: DVec2::ZERO, ..wave }]).is_none());
        assert!(water.sample(p, f64::NAN).is_none());
    }
}
