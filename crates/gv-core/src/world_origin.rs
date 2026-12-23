//! Double precision world coordinates with a local single precision origin.
use glam::{DVec3, Vec3};

/// Versioned in-memory checkpoint for large-world coordinate rebasing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldOriginState {
    pub origin: DVec3,
    pub grid: f64,
    pub threshold: f64,
    pub generation: u64,
}

impl WorldOriginState {
    pub fn to_bytes(self) -> Option<[u8; 56]> {
        if !self.origin.is_finite()
            || !self.grid.is_finite()
            || !self.threshold.is_finite()
            || self.grid <= 0.
            || self.threshold < self.grid
        {
            return None;
        }
        let mut bytes = [0; 56];
        bytes[..4].copy_from_slice(b"GVOR");
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.origin.x.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.origin.y.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.origin.z.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.grid.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.threshold.to_le_bytes());
        bytes[48..56].copy_from_slice(&self.generation.to_le_bytes());
        Some(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 56 || &bytes[..4] != b"GVOR" || u32::from_le_bytes(bytes[4..8].try_into().ok()?) != 1 {
            return None;
        }
        let number = |start| Some(f64::from_le_bytes(bytes[start..start + 8].try_into().ok()?));
        let state = Self {
            origin: DVec3::new(number(8)?, number(16)?, number(24)?),
            grid: number(32)?,
            threshold: number(40)?,
            generation: u64::from_le_bytes(bytes[48..56].try_into().ok()?),
        };
        (state.origin.is_finite()
            && state.grid.is_finite()
            && state.threshold.is_finite()
            && state.grid > 0.
            && state.threshold >= state.grid)
            .then_some(state)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WorldOrigin {
    origin: DVec3,
    grid: f64,
    threshold: f64,
    generation: u64,
}

/// A proposed origin change. Scene systems can prepare their local data
/// before committing the new origin.
#[derive(Debug, Clone, Copy)]
pub struct OriginRebase {
    from: DVec3,
    to: DVec3,
    shift: Vec3,
    grid: f64,
    threshold: f64,
    generation: u64,
}

impl OriginRebase {
    pub fn destination(self) -> DVec3 {
        self.to
    }

    pub fn local_shift(self) -> Vec3 {
        self.shift
    }
}

impl WorldOrigin {
    pub fn new(grid: f64, threshold: f64) -> Option<Self> {
        if !grid.is_finite() || !threshold.is_finite() || grid <= 0.0 || threshold < grid {
            return None;
        }
        Some(Self { origin: DVec3::ZERO, grid, threshold, generation: 0 })
    }

    pub fn state(&self) -> WorldOriginState {
        WorldOriginState {
            origin: self.origin,
            grid: self.grid,
            threshold: self.threshold,
            generation: self.generation,
        }
    }

    /// Restore a checkpoint created with the same rebase configuration.
    /// Incompatible state leaves the origin unchanged.
    pub fn restore(&mut self, state: WorldOriginState) -> bool {
        if !state.origin.is_finite() || state.grid != self.grid || state.threshold != self.threshold {
            return false;
        }
        self.origin = state.origin;
        self.generation = state.generation;
        true
    }

    pub fn position(&self) -> DVec3 {
        self.origin
    }

    /// Convert to local coordinates, rejecting non-finite or unrepresentable values.
    pub fn to_local(&self, world: DVec3) -> Option<Vec3> {
        let local = (world - self.origin).as_vec3();
        local.is_finite().then_some(local)
    }

    pub fn to_world(&self, local: Vec3) -> Option<DVec3> {
        let world = self.origin + local.as_dvec3();
        world.is_finite().then_some(world)
    }

    /// Convert world positions into reusable local storage. Invalid input
    /// leaves the previous output unchanged.
    pub fn to_local_into(&self, positions: &[DVec3], output: &mut Vec<Vec3>) -> Option<()> {
        if positions.iter().any(|&position| self.to_local(position).is_none()) {
            return None;
        }
        output.clear();
        output.reserve(positions.len());
        output.extend(positions.iter().map(|&position| (position - self.origin).as_vec3()));
        Some(())
    }

    /// Convert local positions into reusable world storage atomically.
    pub fn to_world_into(&self, positions: &[Vec3], output: &mut Vec<DVec3>) -> Option<()> {
        if positions.iter().any(|&position| self.to_world(position).is_none()) {
            return None;
        }
        output.clear();
        output.reserve(positions.len());
        output.extend(positions.iter().map(|&position| self.origin + position.as_dvec3()));
        Some(())
    }

    /// Convert a local position directly between origin frames. Subtracting
    /// origins first preserves small local offsets at large world coordinates.
    pub fn to_other_local(&self, local: Vec3, other: &Self) -> Option<Vec3> {
        if !local.is_finite() {
            return None;
        }
        let converted = ((self.origin - other.origin) + local.as_dvec3()).as_vec3();
        converted.is_finite().then_some(converted)
    }

    /// Convert a batch between local frames into reusable storage.
    /// Invalid input leaves the output unchanged.
    pub fn to_other_local_into(&self, positions: &[Vec3], other: &Self, output: &mut Vec<Vec3>) -> Option<()> {
        let offset = self.origin - other.origin;
        let convert = |position: Vec3| (offset + position.as_dvec3()).as_vec3();
        if positions.iter().any(|&position| !position.is_finite() || !convert(position).is_finite()) {
            return None;
        }
        output.clear();
        output.reserve(positions.len());
        output.extend(positions.iter().copied().map(convert));
        Some(())
    }

    /// Plan a rebase without changing the current origin.
    pub fn plan_rebase(&self, camera_world: DVec3) -> Option<OriginRebase> {
        if self.generation == u64::MAX || !camera_world.is_finite() || {
            let delta = camera_world - self.origin;
            delta.x.hypot(delta.y).hypot(delta.z) < self.threshold
        } {
            return None;
        }
        let next = (camera_world / self.grid).round() * self.grid;
        let shift = (self.origin - next).as_vec3();
        if !next.is_finite() || !shift.is_finite() || shift == Vec3::ZERO || next == self.origin {
            return None;
        }
        Some(OriginRebase {
            from: self.origin,
            to: next,
            shift,
            grid: self.grid,
            threshold: self.threshold,
            generation: self.generation,
        })
    }

    /// Commit a plan if the origin has not changed since it was created.
    pub fn commit_rebase(&mut self, plan: OriginRebase) -> Option<Vec3> {
        if self.origin != plan.from
            || self.grid != plan.grid
            || self.threshold != plan.threshold
            || self.generation != plan.generation
        {
            return None;
        }
        let next_generation = self.generation.checked_add(1)?;
        self.origin = plan.to;
        self.generation = next_generation;
        Some(plan.shift)
    }

    /// Shift root ECS transforms and commit the origin together. Child
    /// transforms remain parent-relative. Physics and other local caches
    /// must be shifted separately at the same frame boundary.
    pub fn rebase_transforms(&mut self, world: &mut gv_ecs::World, plan: OriginRebase) -> bool {
        if !self.can_rebase_transforms(world, plan) {
            return false;
        }
        let mut roots = Vec::new();
        for (entity, _) in world.components::<gv_ecs::Transform>() {
            if world.get::<gv_ecs::hierarchy::Parent>(entity).is_some() {
                continue;
            }
            roots.push(entity);
        }
        if self.commit_rebase(plan).is_none() {
            return false;
        }
        for entity in roots {
            if let Some(transform) = world.get_mut::<gv_ecs::Transform>(entity) {
                transform.translation += plan.shift;
            }
        }
        true
    }

    /// Check a plan and all root translations without changing the world.
    pub fn can_rebase_transforms(&self, world: &gv_ecs::World, plan: OriginRebase) -> bool {
        let mut candidate = *self;
        candidate.commit_rebase(plan).is_some()
            && world.components::<gv_ecs::Transform>().all(|(entity, transform)| {
                world.get::<gv_ecs::hierarchy::Parent>(entity).is_some()
                    || (transform.translation + plan.shift).is_finite()
            })
    }

    /// Move the origin immediately and return the local-space shift.
    pub fn rebase(&mut self, camera_world: DVec3) -> Option<Vec3> {
        let plan = self.plan_rebase(camera_world)?;
        self.commit_rebase(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_checkpoint_roundtrip_restores_generation_and_rejects_foreign_settings() {
        let mut origin = WorldOrigin::new(1024., 2048.).unwrap();
        origin.rebase(DVec3::new(5000., 0., -3000.)).unwrap();
        let state = origin.state();
        let bytes = state.to_bytes().unwrap();
        let decoded = WorldOriginState::from_bytes(&bytes).unwrap();
        let mut restored = WorldOrigin::new(1024., 2048.).unwrap();
        assert!(restored.restore(decoded));
        assert_eq!(restored.state(), state);
        let prior = restored.state();
        assert!(!restored.restore(WorldOriginState { grid: 512., ..decoded }));
        assert_eq!(restored.state(), prior);
        let mut corrupt = bytes;
        corrupt[4] = 2;
        assert!(WorldOriginState::from_bytes(&corrupt).is_none());
    }

    #[test]
    fn world_batches_validate_before_writing() {
        let mut origin = WorldOrigin::new(10., 20.).unwrap();
        origin.rebase(DVec3::X * 100.).unwrap();
        let mut local = Vec::with_capacity(8);
        let mut world = Vec::with_capacity(8);
        let positions = [DVec3::X * 101., DVec3::new(99., 2., 3.)];
        origin.to_local_into(&positions, &mut local).unwrap();
        origin.to_world_into(&local, &mut world).unwrap();
        assert_eq!(world, positions);
        assert!(origin.to_local_into(&[DVec3::NAN], &mut local).is_none());
        assert!(origin.to_world_into(&[Vec3::NAN], &mut world).is_none());
        assert_eq!(world, positions);
        assert_eq!(local.len(), 2);
        assert_eq!(local.capacity(), 8);
        assert_eq!(world.capacity(), 8);
    }

    #[test]
    fn batch_local_conversion_is_atomic_and_reuses_storage() {
        let origin = WorldOrigin::new(10., 20.).unwrap();
        let mut other = origin;
        other.rebase(DVec3::X * 30.).unwrap();
        let mut output = Vec::with_capacity(8);
        origin.to_other_local_into(&[Vec3::ZERO, Vec3::X], &other, &mut output).unwrap();
        assert_eq!(output, [Vec3::X * -30., Vec3::X * -29.]);
        assert_eq!(output.capacity(), 8);
        assert!(origin.to_other_local_into(&[Vec3::ZERO, Vec3::NAN], &other, &mut output).is_none());
        assert_eq!(output, [Vec3::X * -30., Vec3::X * -29.]);
    }

    #[test]
    fn local_frame_conversion_preserves_offsets_without_world_round_trip() {
        let mut origin = WorldOrigin::new(1024., 2048.).unwrap();
        origin.rebase(DVec3::X * 1.0e16).unwrap();
        let local = Vec3::new(0.25, 2., 0.);
        assert_eq!(origin.to_other_local(local, &origin), Some(local));
        let mut other = origin;
        other.rebase(origin.position() + DVec3::X * 4096.).unwrap();
        let converted = origin.to_other_local(local, &other).unwrap();
        assert_eq!(converted.x, local.x - 4096.);
        assert_eq!(other.to_other_local(converted, &origin), Some(local));
        assert!(origin.to_other_local(Vec3::NAN, &other).is_none());
    }

    #[test]
    fn unrepresentable_shift_is_rejected() {
        let origin = WorldOrigin::new(1e-50, 2e-50).unwrap();
        assert!(origin.plan_rebase(DVec3::new(3e-50, 0., 0.)).is_none());
    }

    #[test]
    fn rebase_preserves_world_position() {
        let mut origin = WorldOrigin::new(1024.0, 2048.0).unwrap();
        let object = DVec3::new(1_000_010.0, 5.0, -1_000_020.0);
        let before = origin.to_local(object).unwrap();
        let shift = origin.rebase(object).unwrap();
        let after = origin.to_local(object).unwrap();
        assert_eq!(before + shift, after);
        assert_eq!(origin.to_world(after), Some(object));
        assert!(origin.rebase(object).is_none());
    }

    #[test]
    fn rejects_invalid_inputs_without_moving_origin() {
        assert!(WorldOrigin::new(0.0, 10.0).is_none());
        assert!(WorldOrigin::new(10.0, 1.0).is_none());
        let mut origin = WorldOrigin::new(10.0, 20.0).unwrap();
        assert!(origin.rebase(DVec3::splat(f64::NAN)).is_none());
        assert!(origin.to_local(DVec3::splat(f64::INFINITY)).is_none());
        assert_eq!(origin.position(), DVec3::ZERO);
    }

    #[test]
    fn planned_rebases_are_atomic_and_reject_stale_plans() {
        let mut origin = WorldOrigin::new(10., 20.).unwrap();
        let first = origin.plan_rebase(DVec3::new(25., 0., 0.)).unwrap();
        let second = origin.plan_rebase(DVec3::new(50., 0., 0.)).unwrap();
        assert_eq!(origin.position(), DVec3::ZERO);
        assert_eq!(first.destination(), DVec3::new(30., 0., 0.));
        assert_eq!(origin.commit_rebase(first), Some(Vec3::new(-30., 0., 0.)));
        assert!(origin.commit_rebase(second).is_none());
        assert_eq!(origin.position(), first.destination());
        let mut incompatible = WorldOrigin::new(5., 20.).unwrap();
        assert!(incompatible.commit_rebase(first).is_none());
    }

    #[test]
    fn plans_remain_stale_after_returning_to_the_same_origin() {
        let mut origin = WorldOrigin::new(10., 20.).unwrap();
        let stale = origin.plan_rebase(DVec3::X * 30.).unwrap();
        origin.rebase(DVec3::X * 40.).unwrap();
        origin.rebase(DVec3::ZERO).unwrap();
        assert_eq!(origin.position(), DVec3::ZERO);
        assert!(origin.commit_rebase(stale).is_none());
        assert!(origin.rebase(DVec3::X * 30.).is_some());
    }

    #[test]
    fn rebasing_shifts_roots_once_and_preserves_children() {
        let mut origin = WorldOrigin::new(10., 20.).unwrap();
        let mut world = gv_ecs::World::new();
        let root = world.spawn();
        let child = world.spawn();
        world.insert(root, gv_ecs::Transform { translation: Vec3::X * 25., ..Default::default() });
        world.insert(child, gv_ecs::Transform { translation: Vec3::X * 2., ..Default::default() });
        assert!(gv_ecs::hierarchy::set_parent(&mut world, child, Some(root)));
        let before = gv_ecs::hierarchy::world_matrix(&world, child).unwrap().w_axis.truncate().as_dvec3();
        let plan = origin.plan_rebase(DVec3::X * 25.).unwrap();
        assert!(origin.rebase_transforms(&mut world, plan));
        let after = gv_ecs::hierarchy::world_matrix(&world, child).unwrap().w_axis.truncate();
        assert_eq!(origin.to_world(after), Some(before));
        assert_eq!(world.get::<gv_ecs::Transform>(child).unwrap().translation, Vec3::X * 2.);
        assert!(!origin.rebase_transforms(&mut world, plan));
    }

    #[test]
    fn invalid_transform_leaves_rebase_uncommitted() {
        let mut origin = WorldOrigin::new(10., 20.).unwrap();
        let mut world = gv_ecs::World::new();
        let valid = world.spawn();
        let invalid = world.spawn();
        world.insert(valid, gv_ecs::Transform { translation: Vec3::X * 25., ..Default::default() });
        world.insert(invalid, gv_ecs::Transform { translation: Vec3::splat(f32::NAN), ..Default::default() });
        let plan = origin.plan_rebase(DVec3::X * 25.).unwrap();
        assert!(!origin.rebase_transforms(&mut world, plan));
        assert_eq!(origin.position(), DVec3::ZERO);
        assert_eq!(world.get::<gv_ecs::Transform>(valid).unwrap().translation, Vec3::X * 25.);
    }
}
