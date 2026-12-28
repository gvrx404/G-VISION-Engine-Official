#![cfg(feature = "native")]
use glam::{Quat, Vec3};
use gv_jolt_sys::*;
use std::{ffi::c_void, ptr::NonNull};

pub mod character_motion;

#[cfg(feature = "terrain")]
pub mod terrain;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RigidBody(i32);
pub struct Physics(NonNull<c_void>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepError {
    InvalidInput,
    InvalidHandle,
    NativeFailure,
}

#[derive(Debug, Clone, Copy)]
pub struct SweepContact {
    pub body: RigidBody,
    pub fraction: f32,
    /// World-space normal pointing out of the obstacle toward the capsule.
    pub normal: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct CapsuleOverlap {
    pub body: RigidBody,
    pub depth: f32,
    pub normal: Vec3,
}

/// An immutable Jolt mesh shape. Cooking can run independently of a physics world.
pub struct CookedMesh(NonNull<c_void>);

// SAFETY: the native handle owns an immutable, reference-counted Jolt shape.
// No world or mutable shape data is shared, and destruction only releases that reference.
unsafe impl Send for CookedMesh {}

impl CookedMesh {
    pub fn cook(vertices: &[Vec3], indices: &[u32]) -> Option<Self> {
        if vertices.len() < 3
            || vertices.len() > 2_000_000
            || vertices.iter().any(|&v| !valid(v))
            || indices.len() < 3
            || indices.len() > 6_000_000
            || !indices.len().is_multiple_of(3)
            || indices.iter().any(|&i| i as usize >= vertices.len())
        {
            return None;
        }
        let packed: Vec<[f32; 3]> = vertices.iter().map(|v| v.to_array()).collect();
        // SAFETY: the validated arrays remain live during cooking and native code copies them.
        NonNull::new(unsafe {
            gv_cook_mesh(packed.as_ptr().cast(), packed.len() as u32, indices.as_ptr(), indices.len() as u32)
        })
        .map(Self)
    }
}

impl Drop for CookedMesh {
    fn drop(&mut self) {
        // SAFETY: this owner releases the native shape reference exactly once.
        unsafe { gv_drop_mesh(self.0.as_ptr()) }
    }
}

fn valid(v: Vec3) -> bool {
    v.is_finite() && v.abs().max_element() <= 100_000.
}

impl Physics {
    /// Create a world with a power-of-two body capacity between 16 and 65,536.
    pub fn with_capacity(capacity: u32) -> Option<Self> {
        if !(16..=65_536).contains(&capacity) || !capacity.is_power_of_two() {
            return None;
        }
        // SAFETY: the shim validates the capacity and returns an exclusively owned world.
        NonNull::new(unsafe { gv_world_capacity(capacity) }).map(Self)
    }

    /// Current body count and configured maximum, including terrain bodies.
    pub fn body_usage(&self) -> (u32, u32) {
        // SAFETY: the owned native world remains live for both calls.
        unsafe { (gv_body_count(self.0.as_ptr()), gv_body_capacity(self.0.as_ptr())) }
    }
    /// Attach a previously cooked shape on the thread that owns this world.
    pub fn add_cooked_mesh(&mut self, center: Vec3, rotation: Quat, mesh: &CookedMesh) -> Option<RigidBody> {
        if !valid(center) || !rotation.is_finite() || (rotation.length_squared() - 1.).abs() > 0.001 {
            return None;
        }
        // SAFETY: world and shape are live and pose arrays remain valid for the call.
        let id = unsafe {
            gv_add_cooked_mesh(
                self.0.as_ptr(),
                center.to_array().as_ptr(),
                rotation.to_array().as_ptr(),
                mesh.0.as_ptr(),
            )
        };
        (id >= 0).then_some(RigidBody(id))
    }
    /// Release a body. Stale handles cannot address a subsequently created body.
    pub fn remove(&mut self, body: RigidBody) -> bool {
        // SAFETY: the shim validates the world-local handle before removal.
        unsafe { gv_remove(self.0.as_ptr(), body.0) != 0 }
    }
    pub fn new() -> Option<Self> {
        // SAFETY: native runtime initializes once, returns exclusive ownership or null.
        NonNull::new(unsafe { gv_world() }).map(Self)
    }
    pub fn add_box(&mut self, center: Vec3, half: Vec3, dynamic: bool) -> Option<RigidBody> {
        self.add_rotated_box(center, half, Quat::IDENTITY, dynamic)
    }

    /// Create a kinematic platform controlled with move_kinematic.
    pub fn add_kinematic_box(&mut self, center: Vec3, half: Vec3, rotation: Quat) -> Option<RigidBody> {
        if !valid(center)
            || !valid(half)
            || half.min_element() < 0.02
            || !rotation.is_finite()
            || (rotation.length_squared() - 1.).abs() > 0.001
        {
            return None;
        }
        // SAFETY: the native call copies the validated pose and dimensions.
        let id = unsafe {
            gv_kinematic_box(
                self.0.as_ptr(),
                center.to_array().as_ptr(),
                half.to_array().as_ptr(),
                rotation.to_array().as_ptr(),
            )
        };
        (id >= 0).then_some(RigidBody(id))
    }

    /// Set kinematic velocity toward a target over dt. Step the world by dt
    /// to advance the body to that target.
    pub fn move_kinematic(&mut self, body: RigidBody, center: Vec3, rotation: Quat, dt: f32) -> bool {
        if !valid(center)
            || !rotation.is_finite()
            || (rotation.length_squared() - 1.).abs() > 0.001
            || !dt.is_finite()
            || !(0.0001..=1.).contains(&dt)
        {
            return false;
        }
        // SAFETY: the shim validates the handle and motion type and copies the pose.
        unsafe {
            gv_move_kinematic(self.0.as_ptr(), body.0, center.to_array().as_ptr(), rotation.to_array().as_ptr(), dt)
                != 0
        }
    }
    pub fn add_rotated_box(&mut self, center: Vec3, half: Vec3, rotation: Quat, dynamic: bool) -> Option<RigidBody> {
        if !valid(center)
            || !valid(half)
            || half.min_element() < 0.02
            || !rotation.is_finite()
            || (rotation.length_squared() - 1.).abs() > 0.001
        {
            return None;
        }
        // SAFETY: both arrays remain valid through the call. The C++ side copies them.
        let id = unsafe {
            gv_box_rot(
                self.0.as_ptr(),
                center.to_array().as_ptr(),
                half.to_array().as_ptr(),
                rotation.to_array().as_ptr(),
                dynamic.into(),
            )
        };
        (id >= 0).then_some(RigidBody(id))
    }
    pub fn rotation(&self, id: RigidBody) -> Option<Quat> {
        let mut rotation = [0.; 4];
        // SAFETY: the shim validates the body index and writes four floats.
        let ok = unsafe { gv_rotation(self.0.as_ptr(), id.0, rotation.as_mut_ptr()) };
        (ok != 0).then(|| Quat::from_array(rotation))
    }
    /// Create a static triangle mesh. Vertices are local to the supplied pose.
    pub fn add_static_mesh(
        &mut self,
        center: Vec3,
        rotation: Quat,
        vertices: &[Vec3],
        indices: &[u32],
    ) -> Option<RigidBody> {
        if !valid(center)
            || !rotation.is_finite()
            || (rotation.length_squared() - 1.).abs() > 0.001
            || vertices.len() < 3
            || vertices.len() > 2_000_000
            || vertices.iter().any(|&v| !valid(v))
            || indices.len() < 3
            || indices.len() > 6_000_000
            || !indices.len().is_multiple_of(3)
            || indices.iter().any(|&i| i as usize >= vertices.len())
        {
            return None;
        }
        let packed: Vec<[f32; 3]> = vertices.iter().map(|v| v.to_array()).collect();
        // SAFETY: validated slices remain live and the shim copies their contents.
        let id = unsafe {
            gv_static_mesh(
                self.0.as_ptr(),
                center.to_array().as_ptr(),
                rotation.to_array().as_ptr(),
                packed.as_ptr().cast(),
                packed.len() as u32,
                indices.as_ptr(),
                indices.len() as u32,
            )
        };
        (id >= 0).then_some(RigidBody(id))
    }
    pub fn position(&self, id: RigidBody) -> Option<Vec3> {
        let mut pos = [0.; 3];
        // SAFETY: shim bounds checks the world-local index and writes exactly three floats on success.
        let ok = unsafe { gv_position(self.0.as_ptr(), id.0, pos.as_mut_ptr()) };
        (ok != 0).then(|| pos.into())
    }
    /// Read world-space velocities for a dynamic body.
    pub fn velocities(&self, id: RigidBody) -> Option<(Vec3, Vec3)> {
        let mut linear = [0.; 3];
        let mut angular = [0.; 3];
        // SAFETY: the output arrays each hold three floats and the shim validates the handle.
        let ok = unsafe { gv_velocities(self.0.as_ptr(), id.0, linear.as_mut_ptr(), angular.as_mut_ptr()) };
        (ok != 0).then(|| (Vec3::from_array(linear), Vec3::from_array(angular)))
    }

    /// Accumulate a world-space force and torque for the next simulation step.
    pub fn add_force_torque(&mut self, id: RigidBody, force: Vec3, torque: Vec3) -> bool {
        if !force.is_finite() || !torque.is_finite() {
            return false;
        }
        // SAFETY: the shim validates the dynamic handle and copies both live triples.
        unsafe { gv_force_torque(self.0.as_ptr(), id.0, force.to_array().as_ptr(), torque.to_array().as_ptr()) != 0 }
    }

    /// Set the linear velocity of a dynamic body and activate it.
    pub fn set_linear_velocity(&mut self, id: RigidBody, velocity: Vec3) -> bool {
        if !velocity.is_finite() {
            return false;
        }
        // SAFETY: the shim validates the world-local dynamic handle and copies the live vector.
        unsafe { gv_set_velocity(self.0.as_ptr(), id.0, velocity.to_array().as_ptr()) != 0 }
    }

    /// Evaluate and apply water forces to a dynamic body once before each step.
    pub fn apply_buoyancy(
        &mut self,
        id: RigidBody,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        water: impl Fn(f32, f32) -> Option<gv_physics::buoyancy::FluidSample>,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        let position = self.position(id)?;
        let rotation = self.rotation(id)?;
        let (linear, angular) = self.velocities(id)?;
        let wrench = gv_physics::buoyancy::evaluate(pontoons, position, rotation, linear, angular, config, water)?;
        self.add_force_torque(id, wrench.force, wrench.torque).then_some(wrench)
    }

    pub fn step(&mut self, hz: u32) -> bool {
        if !(30..=240).contains(&hz) {
            return false;
        }
        // SAFETY: exclusive access to a live system with a bounded positive timestep.
        unsafe { gv_step(self.0.as_ptr(), 1. / hz as f32) != 0 }
    }
    pub fn save(&mut self) -> bool {
        // SAFETY: the checkpoint stays inside its owning world.
        unsafe { gv_save(self.0.as_ptr()) != 0 }
    }
    pub fn restore(&mut self) -> bool {
        // SAFETY: structural changes invalidate the native checkpoint.
        unsafe { gv_restore(self.0.as_ptr()) != 0 }
    }
    pub fn ray(&self, origin: Vec3, delta: Vec3) -> Option<(RigidBody, f32)> {
        if !valid(origin) || !valid(delta) || delta.length_squared() < 1e-10 {
            return None;
        }
        let mut t = 0.;
        // SAFETY: native code reads two triples and writes one scalar during the call.
        let id = unsafe { gv_ray(self.0.as_ptr(), origin.to_array().as_ptr(), delta.to_array().as_ptr(), &mut t) };
        (id >= 0).then_some((RigidBody(id), t))
    }

    /// Sweep an upright capsule. Half-height measures the cylinder only.
    /// A zero half-height sweeps a sphere. Delta is the full displacement.
    /// Returns the hit body and fraction along delta, or None for invalid input or no hit.
    pub fn sweep_capsule(&self, origin: Vec3, delta: Vec3, radius: f32, half_height: f32) -> Option<(RigidBody, f32)> {
        self.try_sweep_capsule(origin, delta, radius, half_height).ok().flatten()
    }

    /// Checked form of sweep_capsule for movement queries that must fail closed.
    pub fn try_sweep_capsule(
        &self,
        origin: Vec3,
        delta: Vec3,
        radius: f32,
        half_height: f32,
    ) -> Result<Option<(RigidBody, f32)>, SweepError> {
        self.try_sweep_capsule_ignoring(origin, delta, radius, half_height, None)
    }

    /// Sweep while excluding one body in this physics world. A stale handle is an error.
    pub fn try_sweep_capsule_ignoring(
        &self,
        origin: Vec3,
        delta: Vec3,
        radius: f32,
        half_height: f32,
        ignored: Option<RigidBody>,
    ) -> Result<Option<(RigidBody, f32)>, SweepError> {
        self.sweep_capsule_contact(origin, delta, radius, half_height, ignored)
            .map(|hit| hit.map(|c| (c.body, c.fraction)))
    }

    /// Return the closest capsule contact, including its outward normal.
    pub fn sweep_capsule_contact(
        &self,
        origin: Vec3,
        delta: Vec3,
        radius: f32,
        half_height: f32,
        ignored: Option<RigidBody>,
    ) -> Result<Option<SweepContact>, SweepError> {
        self.sweep_capsule_contact_excluding(origin, delta, radius, half_height, [ignored, None])
    }

    /// Sweep while excluding up to two world-local bodies.
    pub fn sweep_capsule_contact_excluding(
        &self,
        origin: Vec3,
        delta: Vec3,
        radius: f32,
        half_height: f32,
        ignored: [Option<RigidBody>; 2],
    ) -> Result<Option<SweepContact>, SweepError> {
        if !valid(origin)
            || !valid(delta)
            || delta.length_squared() < 1e-10
            || !radius.is_finite()
            || !(0.001..=1000.).contains(&radius)
            || !half_height.is_finite()
            || !(0.0..=1000.).contains(&half_height)
        {
            return Err(SweepError::InvalidInput);
        }
        let mut fraction = 0.;
        let mut normal = [0.; 3];
        // SAFETY: the world is live, input triples remain valid and the output holds one float.
        let id = unsafe {
            gv_sweep_capsule(
                self.0.as_ptr(),
                origin.to_array().as_ptr(),
                delta.to_array().as_ptr(),
                radius,
                half_height,
                ignored[0].map_or(-1, |body| body.0),
                ignored[1].map_or(-1, |body| body.0),
                &mut fraction,
                normal.as_mut_ptr(),
            )
        };
        match id {
            -1 => Ok(None),
            -3 => Err(SweepError::InvalidHandle),
            n if n >= 0 && (0.0..=1.0).contains(&fraction) => {
                let normal = Vec3::from_array(normal);
                if !normal.is_finite() || normal.length_squared() < 0.5 {
                    return Err(SweepError::NativeFailure);
                }
                Ok(Some(SweepContact { body: RigidBody(n), fraction, normal }))
            }
            _ => Err(SweepError::NativeFailure),
        }
    }

    /// Find the deepest overlap of an upright capsule at a fixed position.
    pub fn capsule_overlap(
        &self,
        position: Vec3,
        radius: f32,
        half_height: f32,
        ignored: Option<RigidBody>,
    ) -> Result<Option<CapsuleOverlap>, SweepError> {
        if !valid(position) || !(0.001..=1000.).contains(&radius) || !(0.0..=1000.).contains(&half_height) {
            return Err(SweepError::InvalidInput);
        }
        let mut depth = 0.;
        let mut normal = [0.; 3];
        // SAFETY: the world and all input and output arrays remain valid for the call.
        let id = unsafe {
            gv_overlap_capsule(
                self.0.as_ptr(),
                position.to_array().as_ptr(),
                radius,
                half_height,
                ignored.map_or(-1, |b| b.0),
                &mut depth,
                normal.as_mut_ptr(),
            )
        };
        match id {
            -1 => Ok(None),
            -3 => Err(SweepError::InvalidHandle),
            n if n >= 0 => {
                let normal = Vec3::from_array(normal);
                if !depth.is_finite() || depth <= 0. || !normal.is_finite() || normal.length_squared() < 0.5 {
                    return Err(SweepError::NativeFailure);
                }
                Ok(Some(CapsuleOverlap { body: RigidBody(n), depth, normal }))
            }
            _ => Err(SweepError::NativeFailure),
        }
    }
}
impl Drop for Physics {
    fn drop(&mut self) {
        // SAFETY: unique handle returned by gv_world, destroyed exactly once.
        unsafe { gv_drop(self.0.as_ptr()) }
    }
}

#[test]
fn capsule_sweep_excludes_only_the_requested_live_body() {
    let mut physics = Physics::new().unwrap();
    let character = physics.add_box(Vec3::ZERO, Vec3::splat(0.5), true).unwrap();
    let obstacle = physics.add_box(Vec3::X * 4., Vec3::splat(0.5), false).unwrap();
    let delta = Vec3::X * 8.;
    assert_eq!(physics.try_sweep_capsule(Vec3::ZERO, delta, 0.3, 0.6).unwrap().unwrap().0, character);
    assert_eq!(
        physics.try_sweep_capsule_ignoring(Vec3::ZERO, delta, 0.3, 0.6, Some(character)).unwrap().unwrap().0,
        obstacle
    );
    assert!(physics.remove(character));
    assert_eq!(
        physics.try_sweep_capsule_ignoring(Vec3::ZERO, delta, 0.3, 0.6, Some(character)),
        Err(SweepError::InvalidHandle)
    );
}

#[test]
fn capsule_sweep_hits_volume_missed_by_ray() {
    let mut physics = Physics::new().unwrap();
    let body = physics.add_box(Vec3::new(4., 0., 0.), Vec3::splat(0.5), false).unwrap();
    let origin = Vec3::new(0., 1.25, 0.);
    let delta = Vec3::X * 8.;
    assert!(physics.ray(origin, delta).is_none());
    let (hit, fraction) = physics.sweep_capsule(origin, delta, 0.3, 0.6).unwrap();
    assert_eq!(hit, body);
    assert!(fraction > 0.3 && fraction < 0.5);
    assert!(physics.sweep_capsule(origin, delta, 0., 0.6).is_none());
    assert!(physics.sweep_capsule(origin, Vec3::ZERO, 0.3, 0.6).is_none());
    let (hit, fraction) = physics.sweep_capsule(Vec3::new(4., 0., 0.), delta, 0.3, 0.).unwrap();
    assert_eq!(hit, body);
    assert_eq!(fraction, 0.);
}

#[test]
fn rotated_box_preserves_orientation() {
    let mut physics = Physics::new().unwrap();
    let rotation = Quat::from_rotation_y(0.7);
    let body = physics.add_rotated_box(Vec3::Y * 5., Vec3::new(1., 2., 3.), rotation, false).unwrap();
    let actual = physics.rotation(body).unwrap();
    assert!(actual.dot(rotation).abs() > 0.9999);
    assert!(physics.add_rotated_box(Vec3::ZERO, Vec3::ONE, Quat::from_xyzw(0., 0., 0., 0.), false).is_none());
}

#[test]
fn capacity_reports_usage_and_releases_slots() {
    assert!(Physics::with_capacity(0).is_none());
    assert!(Physics::with_capacity(17).is_none());
    let mut physics = Physics::with_capacity(16).unwrap();
    let bodies: Vec<_> =
        (0..16).map(|i| physics.add_box(Vec3::new(i as f32 * 3., 0., 0.), Vec3::splat(0.5), false).unwrap()).collect();
    assert_eq!(physics.body_usage(), (16, 16));
    assert!(physics.add_box(Vec3::ZERO, Vec3::ONE, false).is_none());
    assert!(physics.remove(bodies[0]));
    assert_eq!(physics.body_usage(), (15, 16));
    assert!(physics.add_box(Vec3::ZERO, Vec3::ONE, false).is_some());
    assert_eq!(physics.body_usage(), (16, 16));
    assert!(!physics.remove(bodies[0]));
}

#[test]
fn reused_body_slots_keep_handles_and_rays_distinct() {
    let mut physics = Physics::new().unwrap();
    let bodies: Vec<_> =
        (0..128).map(|i| physics.add_box(Vec3::new(i as f32 * 3., 0., 0.), Vec3::splat(0.5), false).unwrap()).collect();
    for &body in bodies.iter().step_by(2) {
        assert!(physics.remove(body));
    }
    let replacements: Vec<_> =
        (0..64).map(|i| physics.add_box(Vec3::new(i as f32 * 3., 5., 0.), Vec3::splat(0.5), false).unwrap()).collect();
    for (i, &body) in replacements.iter().enumerate() {
        let origin = Vec3::new(i as f32 * 3., 7., 0.);
        assert_eq!(physics.ray(origin, -Vec3::Y * 3.).unwrap().0, body);
        assert!(!physics.remove(bodies[i * 2]));
    }
    assert!(physics.position(bodies[1]).is_some());
}

#[test]
fn streamed_static_bodies_maintain_broadphase_during_long_churn() {
    let mut physics = Physics::with_capacity(64).unwrap();
    let mut bodies = std::collections::VecDeque::new();
    for frame in 0..10_000 {
        if bodies.len() == 16 {
            assert!(physics.remove(bodies.pop_front().unwrap()));
        }
        let center = Vec3::new((frame % 100) as f32 * 3., 0., 0.);
        let body = physics.add_box(center, Vec3::splat(0.5), false).unwrap();
        bodies.push_back(body);
        assert!(physics.step(60));
        assert_eq!(physics.ray(center + Vec3::Y * 2., -Vec3::Y * 4.).unwrap().0, body);
    }
    for body in bodies {
        assert!(physics.remove(body));
    }
    assert_eq!(physics.body_usage().0, 0);
}

#[test]
fn cooked_mesh_can_cross_threads_and_outlive_its_handle() {
    let mesh = std::thread::spawn(|| {
        let vertices = [Vec3::new(-2., 0., -2.), Vec3::new(0., 0., 2.), Vec3::new(2., 0., -2.)];
        assert!(CookedMesh::cook(&vertices, &[0, 1, 9]).is_none());
        CookedMesh::cook(&vertices, &[0, 1, 2]).unwrap()
    })
    .join()
    .unwrap();
    let mut physics = Physics::new().unwrap();
    let body = physics.add_cooked_mesh(Vec3::ZERO, Quat::IDENTITY, &mesh).unwrap();
    drop(mesh);
    assert_eq!(physics.ray(Vec3::Y * 2., -Vec3::Y * 4.).unwrap().0, body);
    assert!(physics.remove(body));
}

#[test]
fn static_mesh_supports_raycast_and_box_contact() {
    let mut physics = Physics::new().unwrap();
    let vertices = [Vec3::new(-10., 0., -10.), Vec3::new(0., 0., 10.), Vec3::new(10., 0., -10.)];
    assert!(physics.add_static_mesh(Vec3::ZERO, Quat::IDENTITY, &vertices, &[0, 1, 8]).is_none());
    let floor = physics.add_static_mesh(Vec3::ZERO, Quat::IDENTITY, &vertices, &[0, 1, 2]).unwrap();
    assert_eq!(physics.ray(Vec3::Y * 2., -Vec3::Y * 4.).unwrap().0, floor);
    let body = physics.add_box(Vec3::Y * 3., Vec3::splat(0.5), true).unwrap();
    for _ in 0..256 {
        assert!(physics.step(128));
    }
    assert!((physics.position(body).unwrap().y - 0.5).abs() < 0.04);
}

#[test]
fn fall_restore_and_land() {
    let mut p = Physics::new().unwrap();
    assert!(!p.restore());
    p.add_box(-Vec3::Y, Vec3::new(10., 1., 10.), false).unwrap();
    let b = p.add_box(Vec3::Y * 4., Vec3::splat(0.5), true).unwrap();
    assert_eq!(p.ray(Vec3::Y * 6., -Vec3::Y * 9.).unwrap().0, b);
    assert!(p.save());
    assert!(p.step(128));
    let next = p.position(b).unwrap();
    assert!(next.y < 4.);
    assert!(p.restore());
    assert_eq!(p.position(b).unwrap().y, 4.);
    assert!(p.step(128));
    assert_eq!(p.position(b).unwrap(), next);
    for _ in 0..255 {
        assert!(p.step(128))
    }

    assert!((p.position(b).unwrap().y - 0.5).abs() < 0.03);
}

#[test]
fn sets_linear_velocity_on_dynamic_body() {
    let mut physics = Physics::new().unwrap();
    let body = physics.add_box(Vec3::new(0.0, 2.0, 0.0), Vec3::splat(0.5), true).unwrap();
    assert!(physics.set_linear_velocity(body, Vec3::Y * 5.0));
    assert!(physics.step(128));
    assert!(
        physics.position(body).unwrap().y > 2.02,
        "position={:?} velocity={:?}",
        physics.position(body),
        physics.velocities(body)
    );
}

#[test]
fn buoyancy_lifts_dynamic_bodies_and_rejects_static_handles() {
    use gv_physics::buoyancy::{BuoyancyConfig, FluidSample, Pontoon};
    let mut physics = Physics::new().unwrap();
    let wet = physics.add_box(Vec3::new(-5., 0., 0.), Vec3::splat(0.5), true).unwrap();
    let dry = physics.add_box(Vec3::new(5., 0., 0.), Vec3::splat(0.5), true).unwrap();
    let fixed = physics.add_box(Vec3::new(20., 0., 0.), Vec3::splat(0.5), false).unwrap();
    let pontoons = [Pontoon { center: Vec3::ZERO, radius: 1. }];
    let water = |_, _| Some(FluidSample { height: 5., velocity: Vec3::ZERO });
    assert!(physics.apply_buoyancy(fixed, &pontoons, BuoyancyConfig::default(), water).is_none());
    for _ in 0..30 {
        let wrench = physics.apply_buoyancy(wet, &pontoons, BuoyancyConfig::default(), water).unwrap();
        assert!(wrench.force.y > 0.);
        assert!(physics.step(60));
    }
    assert!(physics.position(wet).unwrap().y > 0.);
    assert!(physics.position(dry).unwrap().y < 0.);
    assert!(physics.remove(wet));
    assert!(physics.apply_buoyancy(wet, &pontoons, BuoyancyConfig::default(), water).is_none());
}
