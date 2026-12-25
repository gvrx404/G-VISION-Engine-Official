//! Cubic terrain paths for roads and river corridors.
use glam::{DVec2, DVec3};

#[derive(Debug, Clone, Copy)]
pub struct Bezier {
    pub points: [DVec2; 4],
    pub width: [f64; 2],
}
impl Bezier {
    pub fn point(self, t: f64) -> DVec2 {
        let t = t.clamp(0., 1.);
        let u = 1. - t;
        self.points[0] * u.powi(3)
            + self.points[1] * (3. * u * u * t)
            + self.points[2] * (3. * u * t * t)
            + self.points[3] * t.powi(3)
    }
    pub fn tangent(self, t: f64) -> DVec2 {
        let t = t.clamp(0., 1.);
        let u = 1. - t;
        (self.points[1] - self.points[0]) * (3. * u * u)
            + (self.points[2] - self.points[1]) * (6. * u * t)
            + (self.points[3] - self.points[2]) * (3. * t * t)
    }
    pub(crate) fn valid(self) -> bool {
        self.points.iter().all(|p| p.is_finite()) && self.width.iter().all(|w| w.is_finite() && *w > 0.)
    }
}

pub struct PathMesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub distance: Vec<f32>,
}

/// Build a terrain-conforming ribbon with approximately equal arc-length
/// spacing. Width denotes the full corridor width in meters.
pub fn ribbon(
    segment: Bezier,
    spacing: f64,
    origin: DVec3,
    mut height: impl FnMut(f64, f64) -> f64,
) -> Option<PathMesh> {
    if !segment.valid() || !spacing.is_finite() || spacing <= 0. || !origin.is_finite() {
        return None;
    }
    const TABLE: usize = 256;
    let mut lengths = [0.; TABLE + 1];
    let mut last = segment.point(0.);
    for i in 1..=TABLE {
        let p = segment.point(i as f64 / TABLE as f64);
        lengths[i] = lengths[i - 1] + p.distance(last);
        last = p;
    }
    let total = lengths[TABLE];
    if !total.is_finite() || total <= 1e-9 {
        return None;
    }
    let steps = (total / spacing).ceil().max(1.);
    if steps > 65535. {
        return None;
    }
    let steps = steps as usize;
    let vertex_count = steps.checked_add(1)?.checked_mul(2)?;
    let index_count = steps.checked_mul(6)?;
    let mut positions = Vec::new();
    positions.try_reserve_exact(vertex_count).ok()?;
    let mut distance = Vec::new();
    distance.try_reserve_exact(vertex_count).ok()?;
    let mut indices = Vec::new();
    indices.try_reserve_exact(index_count).ok()?;
    for i in 0..=steps {
        let d = total * i as f64 / steps as f64;
        let hi = lengths.partition_point(|&v| v < d).clamp(1, TABLE);
        let lo = hi - 1;
        let span = lengths[hi] - lengths[lo];
        let f = if span > 0. { (d - lengths[lo]) / span } else { 0. };
        let t = (lo as f64 + f) / TABLE as f64;
        let p = segment.point(t);
        let tangent = segment
            .tangent(t)
            .try_normalize()
            .or_else(|| (segment.point((t + 0.0001).min(1.)) - segment.point((t - 0.0001).max(0.))).try_normalize())?;
        let normal = DVec2::new(-tangent.y, tangent.x);
        let half = (segment.width[0] * (1. - t) + segment.width[1] * t) * 0.5;
        for side in [1., -1.] {
            let q = p + normal * half * side;
            let v = (DVec3::new(q.x, height(q.x, q.y), q.y) - origin).as_vec3();
            if !v.is_finite() || !(d as f32).is_finite() {
                return None;
            }
            positions.push(v.to_array());
            distance.push(d as f32);
        }
        if i > 0 {
            let a = (i as u32 - 1) * 2;
            indices.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }
    Some(PathMesh { positions, indices, distance })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn straight_ribbon_follows_height_and_width() {
        let s = Bezier {
            points: [DVec2::new(0., 0.), DVec2::new(3., 0.), DVec2::new(6., 0.), DVec2::new(9., 0.)],
            width: [2., 4.],
        };
        let mesh = ribbon(s, 3., DVec3::ZERO, |x, _| x * 0.1).unwrap();
        assert_eq!(mesh.positions.len(), 8);
        assert_eq!(mesh.indices.len(), 18);
        assert!((mesh.positions[0][2] - 1.).abs() < 1e-5);
        assert!((mesh.positions[6][2] - 2.).abs() < 1e-5);
        assert!((mesh.distance[7] - 9.).abs() < 1e-5);
        assert!(ribbon(s, 0., DVec3::ZERO, |_, _| 0.).is_none());
    }
}
