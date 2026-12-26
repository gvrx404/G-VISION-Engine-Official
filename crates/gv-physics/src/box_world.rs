//! Fixed-step translational AABB simulation for primitive scene bodies.
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoxBody {
    pub position: Vec3,
    pub velocity: Vec3,
    pub half: Vec3,
    /// Zero makes the body static.
    pub inverse_mass: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BoxRayHit {
    pub body: usize,
    pub distance: f32,
    /// Outward face normal, or zero when the ray starts inside the box.
    pub normal: Vec3,
}

/// Versioned state for saving or replaying a box simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoxSnapshot {
    pub version: u32,
    pub bodies: Vec<BoxBody>,
    pub gravity: Vec3,
    pub floor: Option<f32>,
    pub friction: f32,
    pub restitution: f32,
}

#[derive(Debug)]
pub struct BoxWorld {
    bodies: Vec<BoxBody>,
    scratch_bodies: Vec<BoxBody>,
    intervals: Vec<(f32, f32, usize)>,
    pub gravity: Vec3,
    pub floor: Option<f32>,
    /// Coulomb friction coefficient shared by all bodies and the floor.
    pub friction: f32,
    /// Normal restitution in [0, 1]. Slow contacts remain inelastic.
    pub restitution: f32,
}

/// Maximum number of pair contacts reported by one fixed step.
pub const MAX_REPORTED_CONTACTS: usize = 16_384;

fn contact_impulse(relative: Vec3, normal: Vec3, inverse_mass: f32, friction: f32, restitution: f32) -> Vec3 {
    let speed = relative.dot(normal);
    if speed >= 0. {
        return Vec3::ZERO;
    }
    let bounce = if speed < -1. { restitution } else { 0. };
    let normal_impulse = -(1. + bounce) * speed / inverse_mass;
    let tangent = relative - normal * speed;
    let length = tangent.length();
    let friction_impulse = if length > 0. {
        -tangent / length * (length / inverse_mass).min(friction * normal_impulse)
    } else {
        Vec3::ZERO
    };
    normal * normal_impulse + friction_impulse
}

/// Sweep a moving AABB against a stationary AABB using the Minkowski sum.
/// Initial overlaps are handled by the discrete contact solver.
fn sweep_static(position: Vec3, half: Vec3, displacement: Vec3, target: BoxBody) -> Option<(f32, Vec3)> {
    let offset = position - target.position;
    let extent = half + target.half;
    let mut enter = f32::NEG_INFINITY;
    let mut exit = f32::INFINITY;
    let mut normal = Vec3::ZERO;
    for axis in 0..3 {
        let d = displacement[axis];
        if d == 0. {
            if offset[axis].abs() >= extent[axis] {
                return None;
            }
            continue;
        }
        let a = (-extent[axis] - offset[axis]) / d;
        let b = (extent[axis] - offset[axis]) / d;
        let near = a.min(b);
        if near > enter {
            enter = near;
            normal = Vec3::ZERO;
            normal[axis] = if d > 0. { -1. } else { 1. };
        }
        exit = exit.min(a.max(b));
        if enter > exit {
            return None;
        }
    }
    ((0. ..=1.).contains(&enter) && exit >= enter && normal != Vec3::ZERO).then_some((enter, normal))
}

impl BoxWorld {
    /// Retained body and broad-phase scratch capacities, excluding allocator metadata.
    pub fn memory_bytes(&self) -> usize {
        self.bodies
            .capacity()
            .saturating_add(self.scratch_bodies.capacity())
            .saturating_mul(std::mem::size_of::<BoxBody>())
            .saturating_add(self.intervals.capacity().saturating_mul(std::mem::size_of::<(f32, f32, usize)>()))
    }

    pub fn new(mut bodies: Vec<BoxBody>, floor: Option<f32>) -> Option<Self> {
        if floor.is_some_and(|y| !y.is_finite())
            || bodies.iter().any(|b| {
                !b.position.is_finite()
                    || !b.velocity.is_finite()
                    || !b.half.is_finite()
                    || b.half.min_element() <= 0.
                    || !b.inverse_mass.is_finite()
                    || b.inverse_mass < 0.
            })
        {
            return None;
        }
        for body in &mut bodies {
            if body.inverse_mass == 0. {
                body.velocity = Vec3::ZERO;
            }
        }
        Some(Self {
            bodies,
            scratch_bodies: Vec::new(),
            intervals: Vec::new(),
            gravity: Vec3::new(0., -9.81, 0.),
            floor,
            friction: 0.5,
            restitution: 0.,
        })
    }

    pub fn snapshot(&self) -> BoxSnapshot {
        BoxSnapshot {
            version: 1,
            bodies: self.bodies.clone(),
            gravity: self.gravity,
            floor: self.floor,
            friction: self.friction,
            restitution: self.restitution,
        }
    }

    /// Restore a validated snapshot atomically. Unsupported versions and
    /// invalid values leave the current simulation unchanged.
    pub fn restore(&mut self, snapshot: &BoxSnapshot) -> bool {
        if snapshot.version != 1
            || !snapshot.gravity.is_finite()
            || !snapshot.friction.is_finite()
            || snapshot.friction < 0.
            || !snapshot.restitution.is_finite()
            || !(0. ..=1.).contains(&snapshot.restitution)
        {
            return false;
        }
        let Some(mut world) = Self::new(snapshot.bodies.clone(), snapshot.floor) else {
            return false;
        };
        world.gravity = snapshot.gravity;
        world.friction = snapshot.friction;
        world.restitution = snapshot.restitution;
        *self = world;
        true
    }

    /// Apply a world-space impulse to a dynamic body. Invalid indices,
    /// static bodies and nonfinite results leave the world unchanged.
    pub fn apply_impulse(&mut self, index: usize, impulse: Vec3) -> bool {
        let Some(body) = self.bodies.get_mut(index) else { return false };
        if body.inverse_mass == 0. || !impulse.is_finite() {
            return false;
        }
        let velocity = body.velocity + impulse * body.inverse_mass;
        if !velocity.is_finite() {
            return false;
        }
        body.velocity = velocity;
        true
    }

    /// Apply a batch of impulses atomically. Repeated body indices accumulate
    /// in input order. Invalid indices, static bodies or overflow reject the batch.
    pub fn apply_impulses(&mut self, impulses: &[(usize, Vec3)]) -> bool {
        let mut next = std::mem::take(&mut self.scratch_bodies);
        next.clear();
        if next.try_reserve(self.bodies.len()).is_err() {
            self.scratch_bodies = next;
            return false;
        }
        next.extend_from_slice(&self.bodies);
        for &(index, impulse) in impulses {
            let Some(body) = next.get_mut(index) else {
                self.scratch_bodies = next;
                return false;
            };
            if body.inverse_mass == 0. || !impulse.is_finite() {
                self.scratch_bodies = next;
                return false;
            }
            let velocity = body.velocity + impulse * body.inverse_mass;
            if !velocity.is_finite() {
                self.scratch_bodies = next;
                return false;
            }
            body.velocity = velocity;
        }
        std::mem::swap(&mut self.bodies, &mut next);
        self.scratch_bodies = next;
        true
    }

    /// Set a dynamic body's velocity in world units per second.
    pub fn set_velocity(&mut self, index: usize, velocity: Vec3) -> bool {
        let Some(body) = self.bodies.get_mut(index) else { return false };
        if body.inverse_mass == 0. || !velocity.is_finite() {
            return false;
        }
        body.velocity = velocity;
        true
    }

    /// Move a body immediately, including static geometry. The next step
    /// resolves any overlaps at the new position.
    pub fn set_body_position(&mut self, index: usize, position: Vec3) -> bool {
        let Some(body) = self.bodies.get_mut(index) else { return false };
        if !position.is_finite() {
            return false;
        }
        body.position = position;
        true
    }

    pub fn bodies(&self) -> &[BoxBody] {
        &self.bodies
    }

    /// Report overlapping body pairs from the last successful simulation step.
    /// Results are unique, ordered by body index, and exclude static-static pairs.
    /// Returns false rather than growing without bound for a pathological dense scene.
    pub fn contact_pairs(&self, output: &mut Vec<(usize, usize)>) -> bool {
        output.clear();
        if self.bodies.len() < 2 {
            return true;
        }
        if output.try_reserve(self.bodies.len().min(MAX_REPORTED_CONTACTS)).is_err() {
            return false;
        }
        for (position, &(_, max_x, first)) in self.intervals.iter().enumerate() {
            for &(min_x, _, second) in &self.intervals[position + 1..] {
                if min_x > max_x {
                    break;
                }
                let (a, b) = (first.min(second), first.max(second));
                let Some(left) = self.bodies.get(a) else { return false };
                let Some(right) = self.bodies.get(b) else { return false };
                if left.inverse_mass == 0. && right.inverse_mass == 0. {
                    continue;
                }
                if (left.position - right.position).abs().cmple(left.half + right.half).all() {
                    if output.len() == MAX_REPORTED_CONTACTS {
                        output.clear();
                        return false;
                    }
                    if output.try_reserve(1).is_err() {
                        output.clear();
                        return false;
                    }
                    output.push((a, b));
                }
            }
        }
        output.sort_unstable();
        true
    }

    /// Visit bodies whose bounds intersect a query AABB, in body-index order.
    /// Return false from the visitor to stop early. Invalid bounds visit nothing.
    pub fn query_bounds(&self, bounds: crate::Bounds, mut visit: impl FnMut(usize, &BoxBody) -> bool) -> usize {
        if !bounds.center.is_finite() || !bounds.half.is_finite() || bounds.half.min_element() < 0. {
            return 0;
        }
        let center = bounds.center.as_dvec3();
        let half = bounds.half.as_dvec3();
        let mut count = 0;
        for (index, body) in self.bodies.iter().enumerate() {
            let separation = (body.position.as_dvec3() - center).abs();
            if separation.cmple(half + body.half.as_dvec3()).all() {
                count += 1;
                if !visit(index, body) {
                    break;
                }
            }
        }
        count
    }

    /// Raycast against body bounds, excluding the optional floor plane.
    /// Equal-distance hits prefer the lower body index.
    pub fn raycast(&self, ray: crate::Ray) -> Option<BoxRayHit> {
        let direction = crate::ray_direction(ray.direction)?;
        if !ray.origin.is_finite() || !ray.max_distance.is_finite() || ray.max_distance < 0. {
            return None;
        }
        let origin = ray.origin.as_dvec3();
        let mut best: Option<BoxRayHit> = None;
        for (index, body) in self.bodies.iter().enumerate() {
            let offset = body.position.as_dvec3() - origin;
            let half = body.half.as_dvec3();
            let (mut near, mut far) = (0f64, f64::from(ray.max_distance));
            let mut normal = Vec3::ZERO;
            let mut hit = true;
            for axis in 0..3 {
                let d = direction[axis];
                if d == 0. {
                    if offset[axis].abs() > half[axis] {
                        hit = false;
                        break;
                    }
                    continue;
                }
                let a = (offset[axis] - half[axis]) / d;
                let b = (offset[axis] + half[axis]) / d;
                if a.min(b) > near {
                    near = a.min(b);
                    normal = Vec3::ZERO;
                    normal[axis] = if d > 0. { -1. } else { 1. };
                }
                far = far.min(a.max(b));
                if near > far {
                    hit = false;
                    break;
                }
            }
            if hit {
                let distance = near as f32;
                if best.is_none_or(|old| distance < old.distance) {
                    best = Some(BoxRayHit { body: index, distance, normal });
                }
            }
        }
        best
    }

    /// Advance one bounded fixed tick. Invalid numerical results preserve the previous state.
    pub fn step(&mut self, dt: f32) -> bool {
        self.step_with_forces(dt, None)
    }

    /// Advance with optional world-space forces in body order, applied for
    /// this tick only. Static bodies ignore forces. Invalid inputs or solver
    /// failure leave the simulation unchanged.
    pub fn step_with_forces(&mut self, dt: f32, forces: Option<&[Vec3]>) -> bool {
        if forces
            .is_some_and(|forces| forces.len() != self.bodies.len() || forces.iter().any(|force| !force.is_finite()))
        {
            return false;
        }
        if !dt.is_finite()
            || dt <= 0.
            || dt > 0.05
            || !self.gravity.is_finite()
            || !self.friction.is_finite()
            || self.friction < 0.
            || !self.restitution.is_finite()
            || !(0. ..=1.).contains(&self.restitution)
            || self.floor.is_some_and(|y| !y.is_finite())
        {
            return false;
        }
        let mut next = std::mem::take(&mut self.scratch_bodies);
        let mut intervals = std::mem::take(&mut self.intervals);
        next.clear();
        intervals.clear();
        if next.try_reserve(self.bodies.len()).is_err() || intervals.try_reserve(self.bodies.len()).is_err() {
            self.scratch_bodies = next;
            self.intervals = intervals;
            return false;
        }
        next.extend_from_slice(&self.bodies);
        for (index, body) in next.iter_mut().enumerate() {
            if body.inverse_mass > 0. {
                let force = forces.map_or(Vec3::ZERO, |forces| forces[index]);
                body.velocity += (self.gravity + force * body.inverse_mass) * dt;
            }
        }
        if next.iter().any(|b| !b.velocity.is_finite()) {
            self.scratch_bodies = next;
            self.intervals = intervals;
            return false;
        }
        // Advance to the earliest impact across the whole world. Recompute
        // sweeps after each impulse because the affected velocities change.
        let mut remaining = dt;
        let event_limit = next.len().saturating_mul(4).clamp(32, 4096);
        let mut events = 0;
        while remaining > 0. {
            let velocity = |b: &BoxBody| if b.inverse_mass > 0. { b.velocity } else { Vec3::ZERO };
            intervals.clear();
            intervals.extend(next.iter().enumerate().map(|(i, b)| {
                let end = b.position.x + velocity(b).x * remaining;
                (b.position.x.min(end) - b.half.x, b.position.x.max(end) + b.half.x, i)
            }));
            if intervals.iter().any(|(a, b, _)| !a.is_finite() || !b.is_finite()) {
                self.scratch_bodies = next;
                self.intervals = intervals;
                return false;
            }
            intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
            let mut hit: Option<(f32, usize, usize, Vec3)> = None;
            for (index, &(_, max_x, first)) in intervals.iter().enumerate() {
                for &(min_x, _, second) in &intervals[index + 1..] {
                    if min_x > max_x {
                        break;
                    }
                    let (i, j) = (first.min(second), first.max(second));
                    let (a, b) = (next[i], next[j]);
                    if a.inverse_mass == 0. && b.inverse_mass == 0. {
                        continue;
                    }
                    let displacement = (velocity(&a) - velocity(&b)) * remaining;
                    if let Some((fraction, outward)) = sweep_static(a.position, a.half, displacement, b) {
                        if hit.is_none_or(|(t, x, y, _)| fraction < t || (fraction == t && (i, j) < (x, y))) {
                            hit = Some((fraction, i, j, -outward));
                        }
                    }
                }
            }
            let fraction = hit.map_or(1., |h| h.0);
            for body in &mut next {
                if body.inverse_mass > 0. {
                    body.position += body.velocity * (remaining * fraction);
                }
            }
            let Some((_, i, j, normal)) = hit else {
                break;
            };
            let (left, right) = next.split_at_mut(j);
            let (a, b) = (&mut left[i], &mut right[0]);
            let relative = velocity(b) - velocity(a);
            let impulse =
                contact_impulse(relative, normal, a.inverse_mass + b.inverse_mass, self.friction, self.restitution);
            a.velocity -= impulse * a.inverse_mass;
            b.velocity += impulse * b.inverse_mass;
            remaining *= 1. - fraction;
            events += 1;
            // Leave the original world untouched if the impact budget is exhausted.
            if events >= event_limit && remaining > 0. {
                self.scratch_bodies = next;
                self.intervals = intervals;
                return false;
            }
        }
        // Stable pair order and repeated projection help settle stacks.
        for _ in 0..4 {
            if let Some(floor) = self.floor {
                for body in &mut next {
                    if body.inverse_mass > 0. && body.position.y - body.half.y < floor {
                        body.position.y = floor + body.half.y;
                        let impulse =
                            contact_impulse(body.velocity, Vec3::Y, body.inverse_mass, self.friction, self.restitution);
                        body.velocity += impulse * body.inverse_mass;
                    }
                }
            }
            // Snapshot intervals before resolving contacts so corrections cannot
            // invalidate the sweep ordering. Rebuild on the next solver pass.
            intervals.clear();
            intervals
                .extend(next.iter().enumerate().map(|(i, b)| (b.position.x - b.half.x, b.position.x + b.half.x, i)));
            intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
            for (index, &(_, max_x, first)) in intervals.iter().enumerate() {
                for &(min_x, _, second) in &intervals[index + 1..] {
                    if min_x > max_x {
                        break;
                    }
                    let (i, j) = (first.min(second), first.max(second));
                    let (left, right) = next.split_at_mut(j);
                    let a = &mut left[i];
                    let b = &mut right[0];
                    let mass = a.inverse_mass + b.inverse_mass;
                    if mass == 0. {
                        continue;
                    }
                    let delta = b.position - a.position;
                    let overlap = a.half + b.half - delta.abs();
                    if overlap.min_element() <= 0. {
                        continue;
                    }
                    let axis = if overlap.x <= overlap.y && overlap.x <= overlap.z {
                        0
                    } else if overlap.y <= overlap.z {
                        1
                    } else {
                        2
                    };
                    let sign = if delta[axis] < 0. { -1. } else { 1. };
                    let correction = overlap[axis] * sign / mass;
                    a.position[axis] -= correction * a.inverse_mass;
                    b.position[axis] += correction * b.inverse_mass;
                    let mut normal = Vec3::ZERO;
                    normal[axis] = sign;
                    let impulse =
                        contact_impulse(b.velocity - a.velocity, normal, mass, self.friction, self.restitution);
                    a.velocity -= impulse * a.inverse_mass;
                    b.velocity += impulse * b.inverse_mass;
                }
            }
        }
        if next.iter().any(|b| !b.position.is_finite() || !b.velocity.is_finite()) {
            self.scratch_bodies = next;
            self.intervals = intervals;
            return false;
        }
        std::mem::swap(&mut self.bodies, &mut next);
        self.scratch_bodies = next;
        self.intervals = intervals;
        true
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn impulse_batch_is_atomic_and_accumulates_duplicates() {
        let body = BoxBody { position: Vec3::ZERO, velocity: Vec3::ZERO, half: Vec3::ONE, inverse_mass: 0.5 };
        let mut world = BoxWorld::new(vec![body, BoxBody { inverse_mass: 0., ..body }], None).unwrap();
        assert!(!world.apply_impulses(&[(0, Vec3::X), (1, Vec3::Y)]));
        assert_eq!(world.bodies()[0].velocity, Vec3::ZERO);
        assert!(!world.apply_impulses(&[(0, Vec3::X), (9, Vec3::Y)]));
        assert!(world.apply_impulses(&[(0, Vec3::X), (0, Vec3::X)]));
        assert_eq!(world.bodies()[0].velocity, Vec3::X);
    }
    use super::*;

    fn body(y: f32, inverse_mass: f32) -> BoxBody {
        BoxBody { position: Vec3::Y * y, velocity: Vec3::ZERO, half: Vec3::splat(0.5), inverse_mass }
    }

    #[test]
    fn external_forces_are_per_tick_and_rejected_atomically() {
        let mut world = BoxWorld::new(vec![body(0., 0.), body(10., 0.5)], None).unwrap();
        world.gravity = Vec3::ZERO;
        assert!(!world.step_with_forces(0.02, Some(&[Vec3::ZERO])));
        assert!(!world.step_with_forces(0.02, Some(&[Vec3::ZERO, Vec3::NAN])));
        assert_eq!(world.bodies()[1].velocity, Vec3::ZERO);
        assert!(world.step_with_forces(0.02, Some(&[Vec3::X, Vec3::X * 10.])));
        assert_eq!(world.bodies()[0].velocity, Vec3::ZERO);
        assert!((world.bodies()[1].velocity.x - 0.1).abs() < 1e-6);
        assert!(world.step(0.02));
        assert!((world.bodies()[1].velocity.x - 0.1).abs() < 1e-6);
    }

    #[test]
    fn body_controls_validate_before_mutating() {
        let mut world = BoxWorld::new(vec![body(0., 0.), body(3., 0.5)], None).unwrap();
        assert!(!world.apply_impulse(0, Vec3::X));
        assert!(!world.set_velocity(0, Vec3::X));
        assert!(!world.apply_impulse(1, Vec3::NAN));
        assert!(!world.set_body_position(1, Vec3::splat(f32::INFINITY)));
        assert!(!world.set_velocity(9, Vec3::ZERO));
        assert!(world.apply_impulse(1, Vec3::X * 4.));
        assert_eq!(world.bodies()[1].velocity, Vec3::X * 2.);
        assert!(world.set_velocity(1, Vec3::Z));
        assert!(world.set_body_position(0, Vec3::X));
        assert_eq!(world.bodies()[0].position, Vec3::X);
        assert_eq!(world.bodies()[1].velocity, Vec3::Z);
    }

    #[test]
    fn rejected_tick_retains_reusable_scratch_capacity() {
        let mut world = BoxWorld::new(
            vec![BoxBody {
                position: Vec3::new(f32::MAX, 0., 0.),
                velocity: Vec3::X * f32::MAX,
                half: Vec3::ONE,
                inverse_mass: 1.,
            }],
            None,
        )
        .unwrap();
        let body_before = world.bodies()[0];

        assert!(!world.step(0.05));
        assert_eq!(world.bodies()[0].position, body_before.position);
        assert_eq!(world.bodies()[0].velocity, body_before.velocity);
        let retained = world.memory_bytes();
        assert!(retained >= 2 * std::mem::size_of::<BoxBody>() + std::mem::size_of::<(f32, f32, usize)>());

        assert!(!world.step(0.05));
        assert_eq!(world.memory_bytes(), retained);
        assert_eq!(world.bodies()[0].position, body_before.position);
        assert_eq!(world.bodies()[0].velocity, body_before.velocity);
    }

    #[test]
    fn fixed_steps_reuse_scratch_without_changing_snapshot_behavior() {
        let mut world = BoxWorld::new(vec![body(2., 1.), body(0., 0.)], Some(-2.)).unwrap();
        assert!(world.step(0.01));
        assert!(world.step(0.01));
        let body_capacity = world.scratch_bodies.capacity();
        let interval_capacity = world.intervals.capacity();
        let expected_memory = world
            .bodies
            .capacity()
            .saturating_add(body_capacity)
            .saturating_mul(std::mem::size_of::<BoxBody>())
            .saturating_add(interval_capacity.saturating_mul(std::mem::size_of::<(f32, f32, usize)>()));
        assert_eq!(world.memory_bytes(), expected_memory);
        let checkpoint = world.snapshot();
        assert!(world.step(0.01));
        assert!(world.step(0.01));
        let expected = world.bodies().to_vec();
        assert_eq!(world.scratch_bodies.capacity(), body_capacity);
        assert_eq!(world.intervals.capacity(), interval_capacity);
        assert!(world.restore(&checkpoint));
        assert!(world.step(0.01));
        assert!(world.step(0.01));
        for (actual, expected) in world.bodies().iter().zip(expected) {
            assert_eq!(actual.position, expected.position);
            assert_eq!(actual.velocity, expected.velocity);
        }
    }

    #[test]
    fn bounds_query_includes_touching_and_stops_early() {
        let world = BoxWorld::new(vec![body(0., 0.), body(1., 1.), body(4., 1.)], None).unwrap();
        let bounds = crate::Bounds { center: Vec3::ZERO, half: Vec3::splat(0.5) };
        let mut hits = Vec::new();
        assert_eq!(
            world.query_bounds(bounds, |index, _| {
                hits.push(index);
                true
            }),
            2
        );
        assert_eq!(hits, [0, 1]);
        assert_eq!(world.query_bounds(bounds, |_, _| false), 1);
        assert_eq!(world.query_bounds(crate::Bounds { half: Vec3::NAN, ..bounds }, |_, _| true), 0);
    }

    #[test]
    fn fixed_step_reports_unique_ordered_dynamic_contacts() {
        let static_body = BoxBody { inverse_mass: 0., ..body(0., 1.) };
        let mut world = BoxWorld::new(vec![static_body, body(0.9, 1.), body(0.9, 1.)], None).unwrap();
        world.gravity = Vec3::ZERO;
        assert!(world.step(1. / 128.));
        let mut pairs = Vec::new();
        assert!(world.contact_pairs(&mut pairs));
        assert_eq!(pairs, [(0, 1), (0, 2), (1, 2)]);
        assert!(world.contact_pairs(&mut pairs));
        assert_eq!(pairs, [(0, 1), (0, 2), (1, 2)]);
    }

    #[test]
    fn raycast_hits_nearest_body_and_handles_parallel_and_inside_rays() {
        let world = BoxWorld::new(vec![body(0., 0.), body(4., 1.)], None).unwrap();
        let ray = crate::Ray { origin: Vec3::Y * 8., direction: -Vec3::Y * 5., max_distance: 10. };
        let hit = world.raycast(ray).unwrap();
        assert_eq!(hit.body, 1);
        assert_eq!(hit.normal, Vec3::Y);
        assert_eq!(hit.distance, 3.5);
        let inside = world.raycast(crate::Ray { origin: Vec3::Y * 4., ..ray }).unwrap();
        assert_eq!(inside.distance, 0.);
        assert_eq!(inside.normal, Vec3::ZERO);
        assert!(world.raycast(crate::Ray { origin: Vec3::X * 20., ..ray }).is_none());
        assert!(world.raycast(crate::Ray { direction: Vec3::ZERO, ..ray }).is_none());
    }

    #[test]
    fn gravity_floor_and_stack() {
        let mut world = BoxWorld::new(vec![body(2., 1.), body(4., 1.)], Some(0.)).unwrap();
        for _ in 0..512 {
            assert!(world.step(1. / 128.));
        }
        assert!((world.bodies()[0].position.y - 0.5).abs() < 0.01);
        assert!((world.bodies()[1].position.y - 1.5).abs() < 0.01);
    }

    #[test]
    fn friction_slows_sliding_and_restitution_bounces() {
        let mut sliding = body(0.5, 1.);
        sliding.velocity = Vec3::X * 4.;
        let mut world = BoxWorld::new(vec![sliding], Some(0.)).unwrap();
        for _ in 0..256 {
            assert!(world.step(1. / 128.));
        }
        assert!(world.bodies()[0].velocity.x.abs() < 0.01);

        let mut falling = body(0.6, 1.);
        falling.velocity = -Vec3::Y * 5.;
        let mut world = BoxWorld::new(vec![falling], Some(0.)).unwrap();
        world.restitution = 1.;
        for _ in 0..4 {
            assert!(world.step(1. / 128.));
        }
        assert!(world.bodies()[0].velocity.y > 4.);
    }

    #[test]
    fn serialized_snapshot_replays_and_rejects_invalid_state() {
        let mut world = BoxWorld::new(vec![body(3., 1.), body(1., 1.)], Some(0.)).unwrap();
        for _ in 0..12 {
            assert!(world.step(1. / 128.));
        }
        let data = serde_json::to_vec(&world.snapshot()).unwrap();
        let snapshot: BoxSnapshot = serde_json::from_slice(&data).unwrap();
        for _ in 0..80 {
            assert!(world.step(1. / 128.));
        }
        let expected = serde_json::to_vec(&world.snapshot()).unwrap();
        assert!(world.restore(&snapshot));
        for _ in 0..80 {
            assert!(world.step(1. / 128.));
        }
        assert_eq!(serde_json::to_vec(&world.snapshot()).unwrap(), expected);
        let mut invalid = snapshot;
        invalid.version = 2;
        assert!(!world.restore(&invalid));
        invalid.version = 1;
        invalid.bodies[0].half.x = -1.;
        assert!(!world.restore(&invalid));
        assert_eq!(serde_json::to_vec(&world.snapshot()).unwrap(), expected);
    }

    #[test]
    fn fast_dynamic_bodies_collide_before_crossing() {
        let mut a = body(0., 1.);
        let mut b = body(0., 1.);
        a.position.x = -4.;
        b.position.x = 4.;
        a.velocity.x = 1000.;
        b.velocity.x = -1000.;
        let mut world = BoxWorld::new(vec![a, b], None).unwrap();
        world.gravity = Vec3::ZERO;
        world.restitution = 1.;
        assert!(world.step(1. / 128.));
        assert!(world.bodies()[0].position.x < world.bodies()[1].position.x);
        assert!(world.bodies()[0].velocity.x < -999.);
        assert!(world.bodies()[1].velocity.x > 999.);
    }

    #[test]
    fn fast_body_hits_thin_static_wall() {
        let mut projectile = body(0., 1.);
        projectile.position.x = -4.;
        projectile.velocity.x = 1200.;
        let mut wall = body(0., 0.);
        wall.half = Vec3::new(0.01, 10., 10.);
        let mut world = BoxWorld::new(vec![projectile, wall], None).unwrap();
        world.gravity = Vec3::ZERO;
        assert!(world.step(1. / 128.));
        assert!((world.bodies()[0].position.x + 0.51).abs() < 0.001);
        assert_eq!(world.bodies()[0].velocity.x, 0.);
        assert_eq!(world.bodies()[1].position, Vec3::ZERO);
    }

    #[test]
    fn sweep_allows_motion_away_from_touching_wall() {
        let wall = body(0., 0.);
        assert!(sweep_static(Vec3::X, Vec3::splat(0.5), Vec3::X, wall).is_none());
        assert_eq!(sweep_static(Vec3::X, Vec3::splat(0.5), -Vec3::X, wall), Some((0., Vec3::X)));
    }

    #[test]
    fn invalid_material_preserves_state() {
        let mut world = BoxWorld::new(vec![body(2., 1.)], Some(0.)).unwrap();
        world.friction = f32::NAN;
        assert!(!world.step(0.01));
        assert_eq!(world.bodies()[0].position.y, 2.);
        world.friction = 0.;
        world.restitution = 2.;
        assert!(!world.step(0.01));
    }

    #[test]
    fn invalid_step_preserves_state_and_static_bodies() {
        let mut world = BoxWorld::new(vec![body(3., 0.)], None).unwrap();
        assert!(!world.step(f32::NAN));
        assert!(world.step(0.01));
        assert_eq!(world.bodies()[0].position.y, 3.);
        assert!(BoxWorld::new(vec![body(0., -1.)], None).is_none());
    }
}
