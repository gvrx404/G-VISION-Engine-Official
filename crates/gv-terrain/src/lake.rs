//! Editable polygon boundaries for finite lakes.
use crate::water::{WaterMesh, WaterSample, WaterSurface};
use glam::{DVec2, DVec3};

#[derive(Debug, Clone)]
pub struct Lake {
    boundary: Vec<DVec2>,
    surface: WaterSurface,
}

fn cross(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b - a).perp_dot(c - a)
}

fn on_segment(a: DVec2, b: DVec2, p: DVec2) -> bool {
    cross(a, b, p) == 0. && p.x >= a.x.min(b.x) && p.x <= a.x.max(b.x) && p.y >= a.y.min(b.y) && p.y <= a.y.max(b.y)
}

fn intersects(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    let (ab_c, ab_d, cd_a, cd_b) = (cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b));
    (ab_c.signum() != ab_d.signum()
        && cd_a.signum() != cd_b.signum()
        && ab_c != 0.
        && ab_d != 0.
        && cd_a != 0.
        && cd_b != 0.)
        || on_segment(a, b, c)
        || on_segment(a, b, d)
        || on_segment(c, d, a)
        || on_segment(c, d, b)
}

fn valid_boundary(p: &[DVec2]) -> bool {
    let n = p.len();
    if !(3..=256).contains(&n) || p.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut area = 0.;
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        if a == b {
            return false;
        }
        let c = p[(i + 2) % n];
        if cross(a, b, c) == 0. && (a - b).dot(c - b) > 0. {
            return false;
        }
        area += cross(p[0], a, b);
        for j in i + 1..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if intersects(a, b, p[j], p[(j + 1) % n]) {
                return false;
            }
        }
    }
    area.is_finite() && area != 0.
}

impl Lake {
    pub fn new(boundary: Vec<DVec2>, surface: WaterSurface) -> Option<Self> {
        valid_boundary(&boundary).then_some(Self { boundary, surface })
    }

    pub fn bounds(&self) -> [DVec2; 2] {
        let min = self.boundary.iter().copied().reduce(DVec2::min).expect("valid lake boundary");
        let max = self.boundary.iter().copied().reduce(DVec2::max).expect("valid lake boundary");
        [min, max]
    }

    pub fn boundary(&self) -> &[DVec2] {
        &self.boundary
    }

    /// Reject invalid edits without changing the existing lake.
    pub fn set_boundary(&mut self, boundary: Vec<DVec2>) -> bool {
        if !valid_boundary(&boundary) {
            return false;
        }
        self.boundary = boundary;
        true
    }

    /// Includes points on the boundary.
    pub fn contains(&self, point: DVec2) -> bool {
        if !point.is_finite() {
            return false;
        }
        let mut inside = false;
        for i in 0..self.boundary.len() {
            let (a, b) = (self.boundary[i], self.boundary[(i + 1) % self.boundary.len()]);
            if on_segment(a, b, point) {
                return true;
            }
            if (a.y > point.y) != (b.y > point.y) && point.x < a.x + (point.y - a.y) * (b.x - a.x) / (b.y - a.y) {
                inside = !inside;
            }
        }
        inside
    }

    /// Triangulate the boundary for rendering. Interior wave detail requires subdivision.
    pub fn mesh(&self, origin: DVec3, seconds: f64) -> Option<WaterMesh> {
        if !origin.is_finite() || !seconds.is_finite() {
            return None;
        }
        let n = self.boundary.len();
        let area: f64 = (0..n).map(|i| cross(self.boundary[0], self.boundary[i], self.boundary[(i + 1) % n])).sum();
        let mut ring = Vec::new();
        ring.try_reserve_exact(n).ok()?;
        ring.extend(0..n);
        if area < 0. {
            ring.reverse();
        }
        // Collinear boundary vertices do not contribute area to the triangulation.
        loop {
            if ring.len() <= 3 {
                break;
            }
            let redundant = (0..ring.len()).find(|&i| {
                let a = self.boundary[ring[(i + ring.len() - 1) % ring.len()]];
                let b = self.boundary[ring[i]];
                let c = self.boundary[ring[(i + 1) % ring.len()]];
                on_segment(a, c, b)
            });
            match redundant {
                Some(i) => {
                    ring.remove(i);
                }
                None => break,
            }
        }
        let mut indices = Vec::new();
        indices.try_reserve_exact((n - 2).checked_mul(3)?).ok()?;
        while ring.len() > 3 {
            let mut ear = None;
            for i in 0..ring.len() {
                let (a, b, c) = (ring[(i + ring.len() - 1) % ring.len()], ring[i], ring[(i + 1) % ring.len()]);
                let (pa, pb, pc) = (self.boundary[a], self.boundary[b], self.boundary[c]);
                if cross(pa, pb, pc) <= 0. {
                    continue;
                }
                let occupied = ring.iter().copied().filter(|&j| j != a && j != b && j != c).any(|j| {
                    let p = self.boundary[j];
                    cross(pa, pb, p) >= 0. && cross(pb, pc, p) >= 0. && cross(pc, pa, p) >= 0.
                });
                if !occupied {
                    ear = Some((i, a, b, c));
                    break;
                }
            }
            let (i, a, b, c) = ear?;
            // Reverse XZ winding to face upward in world space.
            indices.extend([a as u32, c as u32, b as u32]);
            ring.remove(i);
        }
        if cross(self.boundary[ring[0]], self.boundary[ring[1]], self.boundary[ring[2]]) <= 0. {
            return None;
        }
        indices.extend([ring[0] as u32, ring[2] as u32, ring[1] as u32]);
        let mut positions = Vec::new();
        positions.try_reserve_exact(n).ok()?;
        let mut normals = Vec::new();
        normals.try_reserve_exact(n).ok()?;
        for &p in &self.boundary {
            let sample = self.surface.sample(p, seconds)?;
            let position = (DVec3::new(p.x, sample.height, p.y) - origin).as_vec3();
            if !position.is_finite() {
                return None;
            }
            positions.push(position.to_array());
            normals.push(sample.normal.as_vec3().to_array());
        }
        Some(WaterMesh { positions, normals, indices })
    }

    /// Refine the triangulated surface for animated waves. Shared edges reuse vertices.
    pub fn subdivided_mesh(&self, origin: DVec3, seconds: f64, levels: u32) -> Option<WaterMesh> {
        if levels > 5 {
            return None;
        }
        let mut mesh = self.mesh(origin, seconds)?;
        if mesh.indices.len().checked_mul(4usize.pow(levels))? > 786432 {
            return None;
        }
        for _ in 0..levels {
            let mut edges = std::collections::HashMap::new();
            let next_index_count = mesh.indices.len().checked_mul(4)?;
            if next_index_count > 786_432 {
                return None;
            }
            let mut indices = Vec::new();
            indices.try_reserve_exact(next_index_count).ok()?;
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = *tri;
                let mut midpoint = |a: u32, b: u32| -> Option<u32> {
                    let key = (a.min(b), a.max(b));
                    if let Some(&index) = edges.get(&key) {
                        return Some(index);
                    }
                    let pa = glam::Vec3::from_array(mesh.positions[a as usize]).as_dvec3() + origin;
                    let pb = glam::Vec3::from_array(mesh.positions[b as usize]).as_dvec3() + origin;
                    let xz = DVec2::new((pa.x + pb.x) * 0.5, (pa.z + pb.z) * 0.5);
                    let sample = self.surface.sample(xz, seconds)?;
                    let pos = (DVec3::new(xz.x, sample.height, xz.y) - origin).as_vec3();
                    if !pos.is_finite() {
                        return None;
                    }
                    let index = u32::try_from(mesh.positions.len()).ok()?;
                    mesh.positions.try_reserve(1).ok()?;
                    mesh.normals.try_reserve(1).ok()?;
                    edges.try_reserve(1).ok()?;
                    mesh.positions.push(pos.to_array());
                    mesh.normals.push(sample.normal.as_vec3().to_array());
                    edges.insert(key, index);
                    Some(index)
                };
                let (ab, bc, ca) = (midpoint(a, b)?, midpoint(b, c)?, midpoint(c, a)?);
                indices.extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
            }
            mesh.indices = indices;
        }
        Some(mesh)
    }

    pub fn sample(&self, point: DVec2, seconds: f64) -> Option<WaterSample> {
        if !self.contains(point) {
            return None;
        }
        self.surface.sample(point, seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collinear_vertices_and_clockwise_boundaries() {
        let points = vec![DVec2::ZERO, DVec2::new(0., 2.), DVec2::new(2., 2.), DVec2::new(2., 0.), DVec2::new(1., 0.)];
        let surface = WaterSurface::new(0., vec![]).unwrap();
        let lake = Lake::new(points, surface.clone()).unwrap();
        assert_eq!(lake.mesh(DVec3::ZERO, 0.).unwrap().indices.len(), 6);
        let backtrack =
            vec![DVec2::ZERO, DVec2::new(3., 0.), DVec2::new(1., 0.), DVec2::new(3., 2.), DVec2::new(0., 2.)];
        assert!(Lake::new(backtrack, surface).is_none());
    }

    #[test]
    fn concave_lake_and_atomic_edits() {
        let points = vec![DVec2::ZERO, DVec2::new(4., 0.), DVec2::new(4., 4.), DVec2::new(2., 2.), DVec2::new(0., 4.)];
        let mut lake = Lake::new(points.clone(), WaterSurface::new(3., vec![]).unwrap()).unwrap();
        assert_eq!(lake.sample(DVec2::new(1., 1.), 0.).unwrap().height, 3.);
        assert!(!lake.contains(DVec2::new(2., 3.)));
        assert!(lake.contains(DVec2::new(2., 0.)));
        assert!(!lake.set_boundary(vec![DVec2::ZERO, DVec2::new(4., 4.), DVec2::new(0., 4.), DVec2::new(4., 0.)]));
        assert_eq!(lake.boundary(), points);
        let mesh = lake.mesh(DVec3::ZERO, 0.).unwrap();
        assert_eq!(mesh.indices.len(), 9);
        for tri in mesh.indices.as_chunks::<3>().0 {
            let a = glam::Vec3::from_array(mesh.positions[tri[0] as usize]);
            let b = glam::Vec3::from_array(mesh.positions[tri[1] as usize]);
            let c = glam::Vec3::from_array(mesh.positions[tri[2] as usize]);
            assert!((b - a).cross(c - a).y > 0.);
        }
        assert!(lake.mesh(DVec3::ZERO, f64::NAN).is_none());
        let refined = lake.subdivided_mesh(DVec3::ZERO, 0., 1).unwrap();
        assert_eq!(refined.indices.len(), mesh.indices.len() * 4);
        assert_eq!(refined.positions.len(), 12);
        assert_eq!(refined.positions.len(), refined.normals.len());
        assert!(lake.subdivided_mesh(DVec3::ZERO, 0., 6).is_none());
    }
}
