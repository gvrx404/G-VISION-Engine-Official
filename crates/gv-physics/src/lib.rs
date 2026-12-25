use glam::Vec3;

pub mod buoyancy;
pub mod sphere_motion;
pub mod static_scene;

#[derive(Debug, Copy, Clone)]
pub struct Bounds {
    pub center: Vec3,
    pub half: Vec3,
}

impl Bounds {
    pub fn hit(self, ray: Ray) -> Option<f32> {
        self.hit_distance(ray).map(|distance| distance as f32)
    }

    fn hit_distance(self, ray: Ray) -> Option<f64> {
        self.hit_distance_with_direction(ray, ray_direction(ray.direction)?)
    }

    fn hit_distance_with_direction(self, ray: Ray, direction: glam::DVec3) -> Option<f64> {
        if !ray.origin.is_finite()
            || !ray.max_distance.is_finite()
            || ray.max_distance < 0.0
            || !self.center.is_finite()
            || !self.half.is_finite()
            || self.half.min_element() < 0.0
        {
            return None;
        }
        let offset = self.center.as_dvec3() - ray.origin.as_dvec3();
        let half = self.half.as_dvec3();
        let (mut start, mut end) = (0f64, f64::from(ray.max_distance));
        for axis in 0..3 {
            let d = direction[axis];
            if d == 0.0 {
                if offset[axis].abs() > half[axis] {
                    return None;
                }
                continue;
            }
            let a = (offset[axis] - half[axis]) / d;
            let b = (offset[axis] + half[axis]) / d;
            start = start.max(a.min(b));
            end = end.min(a.max(b));
            if start > end {
                return None;
            }
        }
        Some(start)
    }
}
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicsBackend {
    DeterministicReference,
    Jolt,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RigidBodyState {
    pub id: u32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub inverse_mass: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsSnapshot {
    pub tick: u64,
    pub bodies: Vec<RigidBodyState>,
}

impl PhysicsSnapshot {
    /// Retained rigid-body snapshot storage, excluding allocator bookkeeping.
    pub fn memory_bytes(&self) -> usize {
        self.bodies.capacity().saturating_mul(std::mem::size_of::<RigidBodyState>())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub max_distance: f32,
}

fn ray_direction(direction: Vec3) -> Option<glam::DVec3> {
    if !direction.is_finite() {
        return None;
    }
    direction.as_dvec3().try_normalize()
}

pub trait PhysicsBackendApi {
    fn step(&mut self, dt: f32);
    fn snapshot(&self) -> PhysicsSnapshot;
    fn restore(&mut self, snapshot: &PhysicsSnapshot);
    fn raycast(&self, ray: Ray) -> Option<(u32, f32)>;
}

#[derive(Debug, Default)]
pub struct PhysicsWorld {
    pub tick: u64,
    pub bodies: Vec<RigidBodyState>,
}

impl PhysicsWorld {
    /// Retained rigid-body storage, excluding allocator bookkeeping.
    pub fn memory_bytes(&self) -> usize {
        self.bodies.capacity().saturating_mul(std::mem::size_of::<RigidBodyState>())
    }

    /// Restore only snapshots with finite state, nonnegative inverse masses and unique IDs.
    /// Invalid snapshots leave the world unchanged.
    pub fn try_restore(&mut self, snapshot: &PhysicsSnapshot) -> bool {
        let mut ids = std::collections::HashSet::new();
        if ids.try_reserve(snapshot.bodies.len()).is_err() {
            return false;
        }
        if snapshot.bodies.iter().any(|body| {
            !body.position.is_finite()
                || !body.velocity.is_finite()
                || !body.inverse_mass.is_finite()
                || body.inverse_mass < 0.
                || !ids.insert(body.id)
        }) {
            return false;
        }
        if self.bodies.try_reserve(snapshot.bodies.len().saturating_sub(self.bodies.len())).is_err() {
            return false;
        }
        self.tick = snapshot.tick;
        self.bodies.clone_from(&snapshot.bodies);
        true
    }

    /// Sweep a sphere against the reference world's unit-radius body colliders.
    /// Returns the first body and segment fraction in [0, 1]. Initial overlap
    /// returns zero, including for a stationary query. Invalid inputs return None.
    pub fn sweep_sphere(&self, start: Vec3, end: Vec3, radius: f32) -> Option<(u32, f32)> {
        if !start.is_finite() || !end.is_finite() || !radius.is_finite() || radius < 0. {
            return None;
        }
        let start = start.as_dvec3();
        let delta = end.as_dvec3() - start;
        let a = delta.length_squared();
        let combined = 1. + f64::from(radius);
        self.bodies
            .iter()
            .filter_map(|body| {
                if !body.position.is_finite() {
                    return None;
                }
                let offset = start - body.position.as_dvec3();
                let c = offset.length_squared() - combined * combined;
                if c <= 0. {
                    return Some((body.id, 0.));
                }
                if a == 0. {
                    return None;
                }
                let b = offset.dot(delta);
                if b >= 0. {
                    return None;
                }
                let discriminant = b * b - a * c;
                if discriminant < 0. {
                    return None;
                }
                // The alternate quadratic root avoids cancellation near entry.
                let fraction = c / (-b + discriminant.sqrt());
                (fraction <= 1.).then_some((body.id, fraction as f32))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
    }

    /// Capture into reusable storage for repeated rewind snapshots.
    pub fn snapshot_into(&self, snapshot: &mut PhysicsSnapshot) {
        snapshot.tick = self.tick;
        snapshot.bodies.clone_from(&self.bodies);
    }

    pub fn add_body(&mut self, position: Vec3, inverse_mass: f32) -> u32 {
        let mut id = u32::try_from(self.bodies.len()).ok().and_then(|n| n.checked_add(1)).expect("body IDs exhausted");
        while self.bodies.iter().any(|body| body.id == id) {
            id = id.checked_add(1).expect("body IDs exhausted");
        }
        self.bodies.push(RigidBodyState { id, position, velocity: Vec3::ZERO, inverse_mass });
        id
    }
}

impl PhysicsBackendApi for PhysicsWorld {
    fn step(&mut self, dt: f32) {
        if !dt.is_finite()
            || dt < 0.
            || self.bodies.iter().any(|body| {
                !body.position.is_finite()
                    || !body.velocity.is_finite()
                    || !(body.position + body.velocity * dt).is_finite()
            })
        {
            return;
        }
        for body in &mut self.bodies {
            body.position += body.velocity * dt;
        }
        self.tick = self.tick.saturating_add(1);
    }
    fn snapshot(&self) -> PhysicsSnapshot {
        PhysicsSnapshot { tick: self.tick, bodies: self.bodies.clone() }
    }
    fn restore(&mut self, snapshot: &PhysicsSnapshot) {
        self.try_restore(snapshot);
    }
    fn raycast(&self, ray: Ray) -> Option<(u32, f32)> {
        let direction = ray_direction(ray.direction)?;
        if !ray.origin.is_finite() || !ray.max_distance.is_finite() || ray.max_distance < 0. {
            return None;
        }
        self.bodies
            .iter()
            .filter_map(|body| {
                let offset = ray.origin.as_dvec3() - body.position.as_dvec3();
                let c = offset.length_squared() - 1.;
                if !c.is_finite() {
                    return None;
                }
                if c <= 0. {
                    return Some((body.id, 0.));
                }
                let b = offset.dot(direction);
                if b >= 0. {
                    return None;
                }
                let discriminant = b * b - c;
                if !discriminant.is_finite() || discriminant < 0. {
                    return None;
                }
                let distance = c / (-b + discriminant.sqrt());
                (distance >= 0. && distance <= f64::from(ray.max_distance)).then_some((body.id, distance as f32))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_snapshots_preserve_world_and_sparse_ids_do_not_collide() {
        let mut world = PhysicsWorld::default();
        world.add_body(Vec3::ZERO, 1.);
        let mut snapshot = world.snapshot();
        snapshot.tick = 42;
        snapshot.bodies.push(snapshot.bodies[0]);
        assert!(!world.try_restore(&snapshot));
        assert_eq!(world.tick, 0);
        assert_eq!(world.bodies.len(), 1);
        snapshot.bodies[0].id = 2;
        snapshot.bodies[1].id = 9;
        snapshot.bodies[1].velocity.x = f32::NAN;
        assert!(!world.try_restore(&snapshot));
        snapshot.bodies[1].velocity = Vec3::ZERO;
        assert!(world.try_restore(&snapshot));
        assert_eq!(world.add_body(Vec3::X, 1.), 3);
        assert_eq!(world.tick, 42);
    }

    #[test]
    fn overflowing_step_preserves_all_bodies_and_tick() {
        let mut world = PhysicsWorld::default();
        world.add_body(Vec3::ZERO, 1.);
        world.add_body(Vec3::X * f32::MAX, 1.);
        world.bodies[0].velocity = Vec3::X;
        world.bodies[1].velocity = Vec3::X * f32::MAX;
        world.step(1.);
        assert_eq!(world.tick, 0);
        assert_eq!(world.bodies[0].position, Vec3::ZERO);
        assert_eq!(world.bodies[1].position, Vec3::X * f32::MAX);
    }

    #[test]
    fn ray_queries_normalize_extreme_directions() {
        let bounds = Bounds { center: Vec3::X * 4., half: Vec3::ONE };
        let mut world = PhysicsWorld::default();
        let body = world.add_body(bounds.center, 1.);
        for scale in [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
            let ray = Ray { origin: Vec3::ZERO, direction: Vec3::X * scale, max_distance: 4. };
            assert_eq!(bounds.hit(ray), Some(3.));
            assert_eq!(world.raycast(ray), Some((body, 3.)));
        }
        let invalid = Ray { origin: Vec3::ZERO, direction: Vec3::NAN, max_distance: 4. };
        assert!(bounds.hit(invalid).is_none());
        assert!(world.raycast(invalid).is_none());
    }
    #[test]
    fn sphere_sweep_detects_radius_overlap_and_nearest_body() {
        let mut world = PhysicsWorld::default();
        world.add_body(Vec3::X * 8., 1.);
        let near = world.add_body(Vec3::X * 4., 1.);
        assert_eq!(world.sweep_sphere(Vec3::ZERO, Vec3::X * 10., 1.), Some((near, 0.2)));
        assert_eq!(world.sweep_sphere(Vec3::X * 4., Vec3::X * 4., 0.), Some((near, 0.)));
        assert!(world.sweep_sphere(Vec3::ZERO, Vec3::ZERO, 1.).is_none());
        assert!(world.sweep_sphere(Vec3::Y * 3., Vec3::new(10., 3., 0.), 1.).is_none());
        assert_eq!(world.sweep_sphere(Vec3::Y * 2., Vec3::new(10., 2., 0.), 1.), Some((near, 0.4)));
        assert!(world.sweep_sphere(Vec3::ZERO, Vec3::X, -1.).is_none());
        assert!(world.sweep_sphere(Vec3::NAN, Vec3::X, 1.).is_none());
    }
    #[test]
    fn sphere_raycast_returns_entry_and_handles_inside() {
        let mut world = PhysicsWorld::default();
        let id = world.add_body(Vec3::ZERO, 1.);
        let ray = Ray { origin: Vec3::Z * 4., direction: -Vec3::Z, max_distance: 3. };
        assert_eq!(world.raycast(ray), Some((id, 3.)));
        assert_eq!(world.raycast(Ray { origin: Vec3::ZERO, ..ray }), Some((id, 0.)));
        assert_eq!(world.raycast(Ray { max_distance: 2.9, ..ray }), None);
        assert_eq!(world.raycast(Ray { max_distance: f32::NAN, ..ray }), None);
    }

    #[test]
    fn invalid_step_preserves_world() {
        let mut world = PhysicsWorld::default();
        world.add_body(Vec3::X, 1.);
        world.bodies[0].velocity = Vec3::X;
        world.step(f32::NAN);
        world.step(-1.);
        assert_eq!(world.tick, 0);
        assert_eq!(world.bodies[0].position, Vec3::X);
        world.tick = u64::MAX;
        world.step(0.);
        assert_eq!(world.tick, u64::MAX);
    }
    #[test]
    fn slab_entry_parallel_and_inside() {
        let b = Bounds { center: Vec3::ZERO, half: Vec3::ONE };
        let ray = Ray { origin: Vec3::Z * 4., direction: -Vec3::Z * 2., max_distance: 3. };
        assert_eq!(b.hit(ray), Some(3.));
        assert_eq!(b.hit(Ray { origin: Vec3::ZERO, ..ray }), Some(0.));
        assert_eq!(b.hit(Ray { origin: Vec3::X * 2., ..ray }), None);
        assert_eq!(b.hit(Ray { max_distance: 2.9, ..ray }), None);
        assert_eq!(b.hit(Ray { direction: Vec3::NAN, ..ray }), None);
    }
    #[test]
    fn snapshot_restores_state() {
        let mut world = PhysicsWorld::default();
        let id = world.add_body(Vec3::ZERO, 1.0);
        world.bodies[0].velocity = Vec3::X;
        let snapshot = world.snapshot();
        world.step(1.0);
        assert_ne!(world.bodies[0].position, Vec3::ZERO);
        world.restore(&snapshot);
        assert_eq!(world.bodies[0].id, id);
        assert_eq!(world.bodies[0].position, Vec3::ZERO);
    }

    #[test]
    fn snapshot_into_reuses_capacity() {
        let mut world = PhysicsWorld::default();
        world.add_body(Vec3::X, 1.);
        let mut snapshot = world.snapshot();
        let pointer = snapshot.bodies.as_ptr();
        world.bodies[0].position = Vec3::Y;
        world.step(0.);
        world.snapshot_into(&mut snapshot);
        assert_eq!(snapshot.bodies.as_ptr(), pointer);
        assert_eq!(snapshot.bodies[0].position, Vec3::Y);
        assert_eq!(snapshot.tick, world.tick);
    }
}

pub mod triangle_mesh;

pub mod box_world;
