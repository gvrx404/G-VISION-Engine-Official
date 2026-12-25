//! River surfaces and flow directions along a cubic path.
use crate::{spline::Bezier, water::WaterMesh};
use glam::{DVec2, DVec3};

const SEGMENTS: usize = 128;

#[derive(Debug, Clone)]
pub struct River {
    path: Bezier,
    heights: [f64; 4],
    speed: f64,
    bounds: [DVec2; 2],
    points: [DVec2; SEGMENTS + 1],
}

#[derive(Debug, Clone, Copy)]
pub struct RiverSample {
    pub height: f64,
    pub velocity: DVec2,
    pub normal: DVec3,
    pub bank_distance: f64,
}

impl River {
    pub fn new(path: Bezier, heights: [f64; 4], speed: f64) -> Option<Self> {
        if !path.valid() || heights.iter().any(|h| !h.is_finite()) || !speed.is_finite() || speed < 0. {
            return None;
        }
        let points = std::array::from_fn(|i| path.point(i as f64 / SEGMENTS as f64));
        if points.iter().any(|p| !p.is_finite()) || points.windows(2).all(|p| p[0] == p[1]) {
            return None;
        }
        // A cubic lies within the convex hull of its control points.
        let radius = path.width[0].max(path.width[1]) * 0.5;
        let min = path.points.iter().copied().reduce(DVec2::min)? - DVec2::splat(radius);
        let max = path.points.iter().copied().reduce(DVec2::max)? + DVec2::splat(radius);
        if !min.is_finite() || !max.is_finite() {
            return None;
        }
        Some(Self { path, heights, speed, bounds: [min, max], points })
    }

    /// Conservative world-space bounds including both banks and end caps.
    pub fn bounds(&self) -> [DVec2; 2] {
        self.bounds
    }

    fn nearest(&self, point: DVec2) -> Option<(f64, f64, DVec2)> {
        if !point.is_finite() {
            return None;
        }
        let mut best = None;
        let mut distance = f64::INFINITY;
        for (i, pair) in self.points.windows(2).enumerate() {
            let edge = pair[1] - pair[0];
            let length2 = edge.length_squared();
            if !length2.is_finite() || length2 <= 0. {
                continue;
            }
            let u = ((point - pair[0]).dot(edge) / length2).clamp(0., 1.);
            let d = point.distance(pair[0] + edge * u);
            if d < distance {
                distance = d;
                best = Some(((i as f64 + u) / SEGMENTS as f64, d, edge / length2.sqrt()));
            }
        }
        best
    }

    fn elevation(&self, t: f64) -> f64 {
        let u = 1. - t;
        self.heights[0] * u.powi(3)
            + 3. * self.heights[1] * u * u * t
            + 3. * self.heights[2] * u * t * t
            + self.heights[3] * t.powi(3)
    }

    /// Sample within the banks and end caps. Flow tapers toward the banks.
    pub fn sample(&self, point: DVec2) -> Option<RiverSample> {
        if !point.is_finite()
            || point.x < self.bounds[0].x
            || point.y < self.bounds[0].y
            || point.x > self.bounds[1].x
            || point.y > self.bounds[1].y
        {
            return None;
        }
        let (t, distance, tangent) = self.nearest(point)?;
        let half_width = (self.path.width[0] * (1. - t) + self.path.width[1] * t) * 0.5;
        if distance > half_width {
            return None;
        }
        let bank_distance = (half_width - distance).max(0.);
        let u = 1. - t;
        let dy = 3.
            * ((self.heights[1] - self.heights[0]) * u * u
                + 2. * (self.heights[2] - self.heights[1]) * u * t
                + (self.heights[3] - self.heights[2]) * t * t);
        let slope = dy / self.path.tangent(t).length().max(1e-9);
        let normal = DVec3::new(-tangent.x * slope, 1., -tangent.y * slope).try_normalize()?;
        let height = self.elevation(t);
        let velocity = tangent * self.speed * (bank_distance / half_width).clamp(0., 1.);
        (height.is_finite() && velocity.is_finite()).then_some(RiverSample { height, velocity, normal, bank_distance })
    }

    /// Sample horizontal velocity at grid points. Points outside the banks have zero flow.
    /// The cell limit bounds the cost of the spline searches.
    pub fn flow_map(&self, origin: DVec2, spacing: f64, size: [u32; 2]) -> Option<Vec<[f32; 2]>> {
        let count = u64::from(size[0]).checked_mul(u64::from(size[1]))?;
        if !origin.is_finite() || !spacing.is_finite() || spacing <= 0. || count == 0 || count > 16384 {
            return None;
        }
        let mut flow = Vec::new();
        flow.try_reserve_exact(count as usize).ok()?;
        for z in 0..size[1] {
            for x in 0..size[0] {
                let point = origin + DVec2::new(f64::from(x), f64::from(z)) * spacing;
                if !point.is_finite() {
                    return None;
                }
                let velocity = self.sample(point).map_or(DVec2::ZERO, |sample| sample.velocity).as_vec2();
                if !velocity.is_finite() {
                    return None;
                }
                flow.push(velocity.to_array());
            }
        }
        Some(flow)
    }

    /// Generate an origin-relative water ribbon along the river.
    pub fn mesh(&self, spacing: f64, origin: DVec3) -> Option<WaterMesh> {
        let ribbon = crate::spline::ribbon(self.path, spacing, origin, |x, z| {
            self.nearest(DVec2::new(x, z)).map_or(f64::NAN, |(t, _, _)| self.elevation(t))
        })?;
        let mut normals = Vec::new();
        normals.try_reserve_exact(ribbon.positions.len()).ok()?;
        for p in &ribbon.positions {
            let world = origin + glam::Vec3::from_array(*p).as_dvec3();
            let (t, _, tangent) = self.nearest(DVec2::new(world.x, world.z))?;
            let u = 1. - t;
            let dy = 3.
                * ((self.heights[1] - self.heights[0]) * u * u
                    + 2. * (self.heights[2] - self.heights[1]) * u * t
                    + (self.heights[3] - self.heights[2]) * t * t);
            let slope = dy / self.path.tangent(t).length().max(1e-9);
            normals.push(DVec3::new(-tangent.x * slope, 1., -tangent.y * slope).try_normalize()?.as_vec3().to_array());
        }
        Some(WaterMesh { positions: ribbon.positions, normals, indices: ribbon.indices })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_banks_flow_and_mesh() {
        let path = Bezier {
            points: [DVec2::ZERO, DVec2::new(3., 0.), DVec2::new(6., 0.), DVec2::new(9., 0.)],
            width: [4., 4.],
        };
        let river = River::new(path, [3., 2., 1., 0.], 2.).unwrap();
        let sample = river.sample(DVec2::new(4.5, 0.)).unwrap();
        assert!((sample.height - 1.5).abs() < 1e-9);
        assert_eq!(sample.velocity, DVec2::new(2., 0.));
        assert!(sample.normal.x > 0.);
        assert!(river.sample(DVec2::new(4.5, 3.)).is_none());
        assert_eq!(river.bounds(), [DVec2::new(-2., -2.), DVec2::new(11., 2.)]);
        assert!(river.sample(DVec2::splat(f64::NAN)).is_none());
        let flow = river.flow_map(DVec2::new(4.5, 0.), 3., [1, 2]).unwrap();
        assert_eq!(flow, vec![[2., 0.], [0., 0.]]);
        assert!(river.flow_map(DVec2::ZERO, 0., [1, 1]).is_none());
        assert!(river.flow_map(DVec2::ZERO, 1., [200, 200]).is_none());
        let mesh = river.mesh(3., DVec3::ZERO).unwrap();
        assert_eq!(mesh.positions.len(), 8);
        assert_eq!(mesh.indices.len(), 18);
    }
}
