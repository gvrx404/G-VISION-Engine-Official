//! Conservative frustum tests for zero-to-one clip depth.
use glam::{Mat4, Vec3, Vec4};

/// Inward-facing clip planes in WebGPU's zero-to-one depth convention.
/// Coordinates match the input space of the matrix.
pub fn clip_planes(matrix: Mat4) -> Option<[Vec4; 6]> {
    if !matrix.is_finite() {
        return None;
    }
    let (x, y, z, w) = (matrix.row(0), matrix.row(1), matrix.row(2), matrix.row(3));
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    if planes.iter().any(|p| !p.is_finite() || p.truncate().length_squared() == 0.) {
        return None;
    }
    Some(planes)
}

#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Extract normalized world-space planes from a view-projection matrix.
    pub fn from_matrix(matrix: Mat4) -> Option<Self> {
        let mut planes = clip_planes(matrix)?;
        for plane in &mut planes {
            let length = plane.truncate().length();
            if !length.is_finite() || length <= 1e-8 {
                return None;
            }
            *plane /= length;
            if !plane.is_finite() {
                return None;
            }
        }
        Some(Self { planes })
    }

    pub fn planes(&self) -> &[Vec4; 6] {
        &self.planes
    }

    /// Convert normalized planes for large-world CPU systems.
    pub fn planes_f64(&self) -> [[f64; 4]; 6] {
        self.planes.map(|p| p.to_array().map(f64::from))
    }

    /// Translate planes from an origin-relative render frame into world space.
    pub fn world_planes(&self, origin: glam::DVec3) -> Option<[glam::DVec4; 6]> {
        if !origin.is_finite() {
            return None;
        }
        let mut planes = self.planes.map(|p| p.as_dvec4());
        for plane in &mut planes {
            plane.w -= plane.truncate().dot(origin);
            if !plane.is_finite() {
                return None;
            }
        }
        Some(planes)
    }

    /// Classify a bounding box against the active planes. None means outside.
    /// The returned mask contains only planes that intersect the box and can
    /// be passed to child bounds contained by this box.
    pub fn classify_aabb(&self, min: Vec3, max: Vec3, active: u8) -> Option<u8> {
        let active = active & 0x3f;
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Some(active);
        }
        let mut remaining = active;
        for (i, plane) in self.planes.iter().enumerate() {
            let bit = 1 << i;
            if active & bit == 0 {
                continue;
            }
            let n = plane.truncate();
            let positive = Vec3::select(n.cmpge(Vec3::ZERO), max, min);
            let negative = Vec3::select(n.cmpge(Vec3::ZERO), min, max);
            if n.dot(positive) + plane.w < -0.00001 {
                return None;
            }
            if n.dot(negative) + plane.w >= 0.00001 {
                remaining &= !bit;
            }
        }
        Some(remaining)
    }

    /// Classify a world-space AABB in an origin-relative render frame.
    /// Subtract the origin in double precision before testing the planes.
    /// Invalid inputs are retained conservatively.
    pub fn classify_world_aabb(
        &self,
        min: glam::DVec3,
        max: glam::DVec3,
        origin: glam::DVec3,
        active: u8,
    ) -> Option<u8> {
        let active = active & 0x3f;
        if !min.is_finite() || !max.is_finite() || !origin.is_finite() || !min.cmple(max).all() {
            return Some(active);
        }
        let min = min - origin;
        let max = max - origin;
        if !min.is_finite() || !max.is_finite() {
            return Some(active);
        }
        let mut remaining = active;
        for (i, plane) in self.planes.iter().enumerate() {
            let bit = 1 << i;
            if active & bit == 0 {
                continue;
            }
            let n = plane.truncate().as_dvec3();
            let positive = glam::DVec3::select(n.cmpge(glam::DVec3::ZERO), max, min);
            let negative = glam::DVec3::select(n.cmpge(glam::DVec3::ZERO), min, max);
            if n.dot(positive) + f64::from(plane.w) < -0.00001 {
                return None;
            }
            if n.dot(negative) + f64::from(plane.w) >= 0.00001 {
                remaining &= !bit;
            }
        }
        Some(remaining)
    }

    /// Classify world bounds in input order using reusable output storage.
    /// Returns false and leaves output empty if it cannot reserve the result.
    pub fn try_classify_world_batch_into(
        &self,
        bounds: &[(glam::DVec3, glam::DVec3)],
        origin: glam::DVec3,
        output: &mut Vec<Option<u8>>,
    ) -> bool {
        output.clear();
        if output.try_reserve(bounds.len()).is_err() {
            return false;
        }
        output.extend(bounds.iter().map(|&(min, max)| self.classify_world_aabb(min, max, origin, 0x3f)));
        true
    }

    /// Classify world bounds in input order using reusable output storage.
    /// Use `try_classify_world_batch_into` to handle allocation failure.
    pub fn classify_world_batch_into(
        &self,
        bounds: &[(glam::DVec3, glam::DVec3)],
        origin: glam::DVec3,
        output: &mut Vec<Option<u8>>,
    ) {
        assert!(self.try_classify_world_batch_into(bounds, origin, output), "frustum batch output allocation failed");
    }

    /// Invalid bounds are retained conservatively.
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return true;
        }
        self.planes.iter().all(|plane| {
            let n = plane.truncate();
            let positive = Vec3::select(n.cmpge(Vec3::ZERO), max, min);
            n.dot(positive) + plane.w >= -0.00001
        })
    }

    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        if !center.is_finite() || !radius.is_finite() || radius < 0. {
            return true;
        }
        self.planes.iter().all(|p| p.truncate().dot(center) + p.w >= -radius - 0.00001)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_bounds_keep_small_offsets_at_large_origins() {
        let frustum = Frustum::from_matrix(Mat4::IDENTITY).unwrap();
        let origin = glam::DVec3::splat(1.0e12);
        let inside = (origin + glam::DVec3::new(-0.5, -0.5, 0.25), origin + glam::DVec3::new(0.5, 0.5, 0.75));
        let outside = (origin + glam::DVec3::new(2., 0., 0.2), origin + glam::DVec3::new(3., 0.5, 0.8));
        let mut output = Vec::with_capacity(8);
        assert!(frustum.try_classify_world_batch_into(
            &[inside, outside, (glam::DVec3::NAN, origin)],
            origin,
            &mut output
        ));
        assert_eq!(output, [Some(0), None, Some(0x3f)]);
        assert_eq!(output.capacity(), 8);
        frustum.classify_world_batch_into(&[], origin, &mut output);
        assert!(output.is_empty());
        assert_eq!(output.capacity(), 8);
    }

    #[test]
    fn child_bounds_can_reuse_parent_plane_masks() {
        let f = Frustum::from_matrix(Mat4::IDENTITY).unwrap();
        let inside = f.classify_aabb(Vec3::new(-0.5, -0.5, 0.2), Vec3::new(0.5, 0.5, 0.8), 0x3f).unwrap();
        assert_eq!(inside, 0);
        let partial = f.classify_aabb(Vec3::new(0.5, -0.5, 0.2), Vec3::new(1.5, 0.5, 0.8), 0x3f).unwrap();
        assert_ne!(partial, 0);
        assert!(f.classify_aabb(Vec3::new(1.2, 0., 0.3), Vec3::new(1.4, 0.2, 0.6), partial).is_none());
        assert_eq!(f.classify_aabb(Vec3::NAN, Vec3::ZERO, 0x3f), Some(0x3f));
    }

    #[test]
    fn translated_planes_match_origin_relative_coordinates() {
        let frustum = Frustum::from_matrix(Mat4::IDENTITY).unwrap();
        let origin = glam::DVec3::new(1_000_000., -20., 5.);
        let planes = frustum.world_planes(origin).unwrap();
        let point = origin + glam::DVec3::new(0., 0., 0.5);
        assert!(planes.iter().all(|p| p.truncate().dot(point) + p.w >= 0.));
        assert!(frustum.world_planes(glam::DVec3::NAN).is_none());
    }

    #[test]
    fn plane_culling_retains_every_corner_visible_box() {
        let view = Mat4::look_at_rh(Vec3::new(4., 3., 8.), Vec3::ZERO, Vec3::Y);
        let matrix = Mat4::perspective_rh(1.1, 1.6, 0.1, 200.) * view;
        let frustum = Frustum::from_matrix(matrix).unwrap();
        let mut seed = 123456789u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.
        };
        for _ in 0..5000 {
            let center = Vec3::new(random(), random(), random()) * 100. - Vec3::splat(50.);
            let radius = Vec3::new(random(), random(), random()) * 4.;
            let (min, max) = (center - radius, center + radius);
            let mut outside = [true; 6];
            for x in [min.x, max.x] {
                for y in [min.y, max.y] {
                    for z in [min.z, max.z] {
                        let p = matrix * Vec4::new(x, y, z, 1.);
                        let planes = [p.x < -p.w, p.x > p.w, p.y < -p.w, p.y > p.w, p.z < 0., p.z > p.w];
                        for (all, out) in outside.iter_mut().zip(planes) {
                            *all &= out;
                        }
                    }
                }
            }
            if !outside.into_iter().any(|v| v) {
                assert!(frustum.intersects_aabb(min, max), "visible box {min:?} {max:?}");
            }
        }
    }

    #[test]
    fn perspective_and_orthographic_bounds() {
        for matrix in [Mat4::perspective_rh(1., 1., 0.1, 100.), Mat4::orthographic_rh(-5., 5., -5., 5., 0.1, 100.)] {
            let f = Frustum::from_matrix(matrix).unwrap();
            assert!(f.intersects_sphere(Vec3::new(0., 0., -2.), 0.1));
            assert!(!f.intersects_sphere(Vec3::new(0., 0., 2.), 0.1));
            assert!(!f.intersects_aabb(Vec3::new(200., 0., -2.), Vec3::new(201., 1., -1.)));
            assert!(f.intersects_aabb(Vec3::NAN, Vec3::ZERO));
        }
        assert!(Frustum::from_matrix(Mat4::ZERO).is_none());
    }
}
