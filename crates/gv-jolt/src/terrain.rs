//! Collision residency for streamed terrain regions.
use crate::{CookedMesh, Physics, RigidBody};
use glam::{DVec3, Quat, Vec3};
use gv_terrain::{
    collision,
    streaming::{LoadTicket, RegionStreamer},
    RegionId, TerrainRegion,
};
use std::collections::HashMap;

pub struct TerrainColliders {
    world_origin: DVec3,
    bodies: HashMap<RegionId, Option<RigidBody>>,
}

/// World-space terrain collision prepared independently of the physics world.
/// The caller must discard it if the source region changes before installation.
pub struct PreparedCollider {
    id: RegionId,
    anchor: DVec3,
    mesh: Option<CookedMesh>,
}

impl PreparedCollider {
    pub fn needs_body(&self) -> bool {
        self.mesh.is_some()
    }

    pub fn prepare(region: &gv_terrain::TerrainRegion) -> Option<Self> {
        let mesh = collision::build(region)?;
        let shape = if mesh.indices.is_empty() {
            None
        } else {
            let vertices: Vec<_> = mesh.vertices.into_iter().map(Vec3::from_array).collect();
            Some(CookedMesh::cook(&vertices, &mesh.indices)?)
        };
        Some(Self { id: region.id, anchor: mesh.anchor, mesh: shape })
    }
}

/// A cooked collider bound to the exact streaming request that produced it.
pub struct PreparedCollisionResult {
    ticket: LoadTicket,
    collider: PreparedCollider,
}

impl PreparedCollisionResult {
    /// Run on a worker after loading the region for this ticket.
    pub fn prepare(ticket: LoadTicket, region: &TerrainRegion) -> Option<Self> {
        if region.id != ticket.region {
            return None;
        }
        Some(Self { ticket, collider: PreparedCollider::prepare(region)? })
    }
}

/// Couples asynchronous region requests to physics residency. Call `finish`
/// on the physics thread after a loader returns its region.
pub struct CollisionStream {
    regions: RegionStreamer,
    colliders: TerrainColliders,
}

impl CollisionStream {
    pub fn new(load_radius: u32, keep_radius: u32, world_origin: DVec3) -> Option<Self> {
        Some(Self {
            regions: RegionStreamer::new(load_radius, keep_radius)?,
            colliders: TerrainColliders::new(world_origin)?,
        })
    }

    pub fn request(
        &mut self,
        physics: &mut Physics,
        center: RegionId,
        budget: usize,
        max_pending: usize,
    ) -> (Vec<LoadTicket>, Vec<LoadTicket>) {
        let cancelled = self.update_residency(physics, center);
        (self.regions.reserve(center, budget, max_pending), cancelled)
    }

    /// Request the current center first, then predicted regions within the keep radius.
    /// Cancellation and unloading continue to follow the actual center.
    pub fn request_prefetch(
        &mut self,
        physics: &mut Physics,
        center: RegionId,
        ahead: RegionId,
        budget: usize,
        max_pending: usize,
    ) -> (Vec<LoadTicket>, Vec<LoadTicket>) {
        let cancelled = self.update_residency(physics, center);
        let mut tickets = Vec::new();
        if budget > 0 {
            tickets.extend(self.regions.reserve_center(center, max_pending));
        }
        tickets.extend(self.regions.reserve_prefetch(center, ahead, budget.saturating_sub(tickets.len()), max_pending));
        (tickets, cancelled)
    }

    fn update_residency(&mut self, physics: &mut Physics, center: RegionId) -> Vec<LoadTicket> {
        let cancelled = self.regions.cancel_outside(center);
        for id in self.regions.plan(center, 0).unload {
            self.colliders.unload(physics, id);
            self.regions.mark_unloaded(id);
        }
        cancelled
    }

    /// Reject cancelled or superseded work before creating a physics body.
    /// A missing or invalid region becomes eligible for another request.
    pub fn finish(&mut self, physics: &mut Physics, ticket: LoadTicket, region: Option<&TerrainRegion>) -> bool {
        if !self.regions.complete(ticket, false) {
            return false;
        }
        let Some(region) = region.filter(|r| r.id == ticket.region) else { return false };
        if !self.colliders.install(physics, region) {
            return false;
        }
        self.regions.mark_loaded(ticket.region);
        true
    }

    /// Install collision cooked by a worker for this request on the physics thread.
    /// Results from earlier attempts for the same region are also rejected.
    pub fn finish_prepared(
        &mut self,
        physics: &mut Physics,
        ticket: LoadTicket,
        prepared: Option<&PreparedCollisionResult>,
    ) -> bool {
        // A result for another request must not consume this pending ticket.
        if prepared.is_some_and(|p| p.ticket != ticket) {
            return false;
        }
        if !self.regions.complete(ticket, false) {
            return false;
        }
        let Some(prepared) = prepared.filter(|p| p.ticket == ticket) else { return false };
        if !self.colliders.install_prepared(physics, &prepared.collider) {
            return false;
        }
        self.regions.mark_loaded(ticket.region);
        true
    }

    pub fn clear(mut self, physics: &mut Physics) {
        self.colliders.clear(physics);
    }
}

impl TerrainColliders {
    /// Physics coordinates are relative to this fixed world origin.
    pub fn new(world_origin: DVec3) -> Option<Self> {
        world_origin.is_finite().then_some(Self { world_origin, bodies: HashMap::new() })
    }

    pub fn world_origin(&self) -> DVec3 {
        self.world_origin
    }

    /// Install a prepared shape on the physics thread, retaining the old body on failure.
    pub fn install_prepared(&mut self, physics: &mut Physics, prepared: &PreparedCollider) -> bool {
        let body = if let Some(mesh) = &prepared.mesh {
            let center = (prepared.anchor - self.world_origin).as_vec3();
            let Some(body) = physics.add_cooked_mesh(center, Quat::IDENTITY, mesh) else { return false };
            Some(body)
        } else {
            None
        };
        if let Some(Some(old)) = self.bodies.insert(prepared.id, body) {
            physics.remove(old);
        }
        true
    }

    /// Replace an existing collider only after the new mesh has been accepted.
    pub fn install(&mut self, physics: &mut Physics, region: &TerrainRegion) -> bool {
        let Some(mesh) = collision::build(region) else { return false };
        if mesh.indices.is_empty() {
            if let Some(Some(old)) = self.bodies.insert(region.id, None) {
                physics.remove(old);
            }
            return true;
        }
        let center = (mesh.anchor - self.world_origin).as_vec3();
        let vertices: Vec<_> = mesh.vertices.into_iter().map(Vec3::from_array).collect();
        let Some(body) = physics.add_static_mesh(center, Quat::IDENTITY, &vertices, &mesh.indices) else {
            return false;
        };
        if let Some(Some(old)) = self.bodies.insert(region.id, Some(body)) {
            physics.remove(old);
        }
        true
    }

    pub fn unload(&mut self, physics: &mut Physics, id: RegionId) -> bool {
        self.bodies.remove(&id).is_some_and(|body| body.is_none_or(|b| physics.remove(b)))
    }

    pub fn contains(&self, id: RegionId) -> bool {
        self.bodies.contains_key(&id)
    }

    /// Release every collider before discarding this manager.
    pub fn clear(&mut self, physics: &mut Physics) {
        for (_, body) in self.bodies.drain() {
            if let Some(body) = body {
                physics.remove(body);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::UVec2;
    use gv_terrain::IVec2Compat;

    #[test]
    fn full_world_keeps_previous_collider_on_replacement_failure() {
        let mut physics = Physics::with_capacity(16).unwrap();
        let mut colliders = TerrainColliders::new(DVec3::ZERO).unwrap();
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        assert!(colliders.install(&mut physics, &region));
        for i in 0..15 {
            physics.add_box(Vec3::new(10. + i as f32 * 3., 0., 0.), Vec3::splat(0.5), false).unwrap();
        }
        region.heights.fill(1.);
        assert!(!colliders.install(&mut physics, &region));
        let (_, fraction) = physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).unwrap();
        assert!((fraction - 0.5).abs() < 1e-4);
        colliders.clear(&mut physics);
    }

    #[test]
    fn prepared_terrain_installs_and_replaces_on_physics_thread() {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let prepared = std::thread::spawn(move || PreparedCollider::prepare(&region).unwrap()).join().unwrap();
        let mut physics = Physics::new().unwrap();
        let mut colliders = TerrainColliders::new(DVec3::ZERO).unwrap();
        assert!(colliders.install_prepared(&mut physics, &prepared));
        drop(prepared);
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_some());
        let mut empty = TerrainRegion::new(id, UVec2::splat(3));
        empty.holes.fill(true);
        assert!(colliders.install_prepared(&mut physics, &PreparedCollider::prepare(&empty).unwrap()));
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_none());
        colliders.clear(&mut physics);
    }

    #[test]
    fn streamed_regions_replace_and_release_collision() {
        let mut physics = Physics::new().unwrap();
        let id = RegionId(IVec2Compat { x: 100_000, y: -100_000 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        let mut colliders = TerrainColliders::new(DVec3::new(200_000., 0., -200_000.)).unwrap();
        assert!(colliders.install(&mut physics, &region));
        let old = physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).unwrap().0;
        region.heights.fill(1.);
        assert!(colliders.install(&mut physics, &region));
        assert!(physics.position(old).is_none());
        let (_, fraction) = physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).unwrap();
        assert!((fraction - 0.25).abs() < 1e-4);
        region.heights[0] = f32::NAN;
        assert!(!colliders.install(&mut physics, &region));
        assert!(colliders.unload(&mut physics, id));
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_none());
        assert!(!colliders.unload(&mut physics, id));
    }

    #[test]
    fn cancelled_stream_results_never_install() {
        let mut physics = Physics::new().unwrap();
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let far = RegionId(IVec2Compat { x: 5, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let mut stream = CollisionStream::new(0, 1, DVec3::ZERO).unwrap();
        let ticket = stream.request(&mut physics, id, 1, 1).0[0];
        assert_eq!(stream.request(&mut physics, far, 1, 1).1, vec![ticket]);
        assert!(!stream.finish(&mut physics, ticket, Some(&region)));
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_none());
        let retry = stream.request(&mut physics, id, 1, 1).0[0];
        assert!(stream.finish(&mut physics, retry, Some(&region)));
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_some());
        stream.request(&mut physics, far, 0, 1);
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_none());
    }

    #[test]
    fn prepared_stream_rejects_cancelled_and_mismatched_results() {
        let mut physics = Physics::new().unwrap();
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let far = RegionId(IVec2Compat { x: 5, y: 0 });
        let mut stream = CollisionStream::new(0, 1, DVec3::ZERO).unwrap();
        let old = stream.request(&mut physics, id, 1, 1).0[0];
        let prepared = std::thread::spawn(move || {
            PreparedCollisionResult::prepare(old, &TerrainRegion::new(id, UVec2::splat(3))).unwrap()
        })
        .join()
        .unwrap();
        let far_ticket = stream.request(&mut physics, far, 1, 1).0[0];
        assert!(!stream.finish_prepared(&mut physics, old, Some(&prepared)));
        assert!(!stream.finish_prepared(&mut physics, far_ticket, Some(&prepared)));
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_none());
        let retry = stream.request(&mut physics, id, 1, 1).0[0];
        assert!(!stream.finish_prepared(&mut physics, retry, Some(&prepared)));
        let fresh = PreparedCollisionResult::prepare(retry, &TerrainRegion::new(id, UVec2::splat(3))).unwrap();
        assert!(stream.finish_prepared(&mut physics, retry, Some(&fresh)));
        assert!(!stream.finish_prepared(&mut physics, retry, Some(&prepared)));
        assert!(physics.ray(Vec3::new(0.5, 2., 0.5), -Vec3::Y * 4.).is_some());
        stream.clear(&mut physics);
    }

    #[test]
    fn collision_prefetch_keeps_residency_centered_on_actual_position() {
        let mut physics = Physics::new().unwrap();
        let center = RegionId(IVec2Compat { x: 0, y: 0 });
        let ahead = RegionId(IVec2Compat { x: 1, y: 0 });
        let far = RegionId(IVec2Compat { x: 9, y: 0 });
        let mut stream = CollisionStream::new(0, 1, DVec3::ZERO).unwrap();
        let (initial, _) = stream.request_prefetch(&mut physics, center, ahead, 1, 1);
        assert_eq!(initial[0].region, center);
        let current = TerrainRegion::new(center, UVec2::splat(3));
        assert!(stream.finish(&mut physics, initial[0], Some(&current)));
        let (tickets, cancelled) = stream.request_prefetch(&mut physics, center, ahead, 1, 1);
        assert!(cancelled.is_empty());
        let ticket = tickets[0];
        assert_eq!(ticket.region, ahead);
        let region = TerrainRegion::new(ahead, UVec2::splat(3));
        let prepared = PreparedCollisionResult::prepare(ticket, &region).unwrap();
        assert!(stream.finish_prepared(&mut physics, ticket, Some(&prepared)));
        assert!(stream.request(&mut physics, center, 0, 1).1.is_empty());
        stream.request(&mut physics, far, 0, 1);
        assert!(!stream.colliders.contains(ahead));
        stream.clear(&mut physics);
    }
}

impl Physics {
    /// Apply buoyancy from an animated water surface before the next step.
    /// `world_origin` is the world-space origin of the Jolt coordinate system.
    /// Surface height change at fixed XZ supplies an approximate vertical water velocity.
    pub fn apply_water_buoyancy(
        &mut self,
        body: RigidBody,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        water: &gv_terrain::water::WaterSurface,
        world_origin: DVec3,
        seconds: f64,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !world_origin.is_finite() || !seconds.is_finite() {
            return None;
        }
        self.apply_buoyancy(body, pontoons, config, |x, z| {
            let xz = glam::DVec2::new(world_origin.x + f64::from(x), world_origin.z + f64::from(z));
            let sample = water.sample(xz, seconds)?;
            let height = (sample.height - world_origin.y) as f32;
            let speed = sample.vertical_velocity as f32;
            (height.is_finite() && speed.is_finite())
                .then_some(gv_physics::buoyancy::FluidSample { height, velocity: Vec3::Y * speed })
        })
    }
    /// Apply buoyancy using authored bodies, lakes and river currents.
    pub fn apply_water_scene_buoyancy(
        &mut self,
        body: RigidBody,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        waters: &gv_terrain::water_scene::WaterScene,
        world_origin: DVec3,
        seconds: f64,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !world_origin.is_finite() || !seconds.is_finite() {
            return None;
        }
        self.apply_buoyancy(body, pontoons, config, |x, z| {
            let xz = glam::DVec2::new(world_origin.x + f64::from(x), world_origin.z + f64::from(z));
            let hit = waters.sample(xz, seconds)?;
            let height = (hit.sample.height - world_origin.y) as f32;
            let velocity = Vec3::new(hit.current.x as f32, hit.sample.vertical_velocity as f32, hit.current.y as f32);
            (height.is_finite() && velocity.is_finite())
                .then_some(gv_physics::buoyancy::FluidSample { height, velocity })
        })
    }

    /// Apply buoyancy using the same localized ripples sampled by the renderer.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ripple_water_scene_buoyancy(
        &mut self,
        body: RigidBody,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        waters: &gv_terrain::water_scene::WaterScene,
        ripples: &gv_terrain::ripples::Ripples,
        world_origin: DVec3,
        seconds: f64,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !world_origin.is_finite() || !seconds.is_finite() {
            return None;
        }
        self.apply_buoyancy(body, pontoons, config, |x, z| {
            let point = glam::DVec2::new(world_origin.x + f64::from(x), world_origin.z + f64::from(z));
            let hit = waters.sample_with_ripples(point, seconds, ripples)?;
            let height = (hit.sample.height - world_origin.y) as f32;
            let velocity = Vec3::new(hit.current.x as f32, hit.sample.vertical_velocity as f32, hit.current.y as f32);
            (height.is_finite() && velocity.is_finite())
                .then_some(gv_physics::buoyancy::FluidSample { height, velocity })
        })
    }

    /// Apply buoyancy only where a bounded water body covers a pontoon.
    pub fn apply_water_bodies_buoyancy(
        &mut self,
        body: RigidBody,
        pontoons: &[gv_physics::buoyancy::Pontoon],
        config: gv_physics::buoyancy::BuoyancyConfig,
        waters: &gv_terrain::water::WaterBodies,
        world_origin: DVec3,
        seconds: f64,
    ) -> Option<gv_physics::buoyancy::Wrench> {
        if !world_origin.is_finite() || !seconds.is_finite() {
            return None;
        }
        self.apply_buoyancy(body, pontoons, config, |x, z| {
            let xz = glam::DVec2::new(world_origin.x + f64::from(x), world_origin.z + f64::from(z));
            let sample = waters.sample(xz, seconds)?.sample;
            let height = (sample.height - world_origin.y) as f32;
            let speed = sample.vertical_velocity as f32;
            (height.is_finite() && speed.is_finite())
                .then_some(gv_physics::buoyancy::FluidSample { height, velocity: Vec3::Y * speed })
        })
    }
}

#[cfg(test)]
mod water_tests {
    use super::*;
    use gv_physics::buoyancy::{BuoyancyConfig, Pontoon};
    use gv_terrain::water::{WaterSurface, Wave};

    #[test]
    fn ripple_scene_buoyancy_uses_displaced_surface() {
        use gv_terrain::{
            ripples::{Ripple, Ripples},
            water::WaterBody,
            water_scene::{Surface, WaterScene},
        };
        let mut physics = Physics::new().unwrap();
        let body = physics.add_box(Vec3::ZERO, Vec3::splat(0.5), true).unwrap();
        let mut waters = WaterScene::default();
        waters.insert(
            1,
            Surface::Body(
                WaterBody::new(glam::DVec2::splat(-5.), glam::DVec2::splat(5.), WaterSurface::new(0., vec![]).unwrap())
                    .unwrap(),
            ),
        );
        let mut ripples = Ripples::default();
        assert!(ripples.push(Ripple {
            center: glam::DVec2::new(-1., 0.),
            start: 0.,
            amplitude: 0.3,
            wavelength: 4.,
            speed: 1.,
            radius: 5.,
            lifetime: 4.,
        }));
        let pontoons = [Pontoon { center: Vec3::ZERO, radius: 1. }];
        let base = physics
            .apply_water_scene_buoyancy(body, &pontoons, BuoyancyConfig::default(), &waters, DVec3::ZERO, 0.5)
            .unwrap();
        let displaced = physics
            .apply_ripple_water_scene_buoyancy(
                body,
                &pontoons,
                BuoyancyConfig::default(),
                &waters,
                &ripples,
                DVec3::ZERO,
                0.5,
            )
            .unwrap();
        assert!((base.displaced_volume - displaced.displaced_volume).abs() > 1e-4);
        assert!(physics
            .apply_ripple_water_scene_buoyancy(
                body,
                &pontoons,
                BuoyancyConfig::default(),
                &waters,
                &ripples,
                DVec3::ZERO,
                f64::NAN
            )
            .is_none());
    }

    #[test]
    fn bounded_water_does_not_lift_bodies_outside_bounds() {
        use gv_terrain::water::{WaterBodies, WaterBody};
        let mut physics = Physics::new().unwrap();
        let body = physics.add_box(Vec3::ZERO, Vec3::splat(0.5), true).unwrap();
        let mut waters = WaterBodies::default();
        waters.insert(
            1,
            WaterBody::new(glam::DVec2::splat(90.), glam::DVec2::splat(110.), WaterSurface::new(15., vec![]).unwrap())
                .unwrap(),
        );
        let pontoons = [Pontoon { center: Vec3::ZERO, radius: 1. }];
        let origin = DVec3::new(100., 10., 100.);
        assert!(
            physics
                .apply_water_bodies_buoyancy(body, &pontoons, BuoyancyConfig::default(), &waters, origin, 0.)
                .unwrap()
                .force
                .y
                > 0.
        );
        assert_eq!(
            physics
                .apply_water_bodies_buoyancy(
                    body,
                    &pontoons,
                    BuoyancyConfig::default(),
                    &waters,
                    origin + DVec3::X * 20.,
                    0.
                )
                .unwrap()
                .force,
            Vec3::ZERO
        );
    }

    #[test]
    fn river_current_applies_horizontal_drag() {
        use gv_terrain::{
            river::River,
            spline::Bezier,
            water_scene::{Surface, WaterScene},
        };
        let mut physics = Physics::new().unwrap();
        let body = physics.add_box(Vec3::ZERO, Vec3::splat(0.5), true).unwrap();
        let river = River::new(
            Bezier {
                points: [
                    glam::DVec2::new(0., 0.),
                    glam::DVec2::new(3., 0.),
                    glam::DVec2::new(6., 0.),
                    glam::DVec2::new(9., 0.),
                ],
                width: [4., 4.],
            },
            [10.; 4],
            2.,
        )
        .unwrap();
        let mut waters = WaterScene::default();
        waters.insert(1, Surface::River(Box::new(river)));
        let wrench = physics
            .apply_water_scene_buoyancy(
                body,
                &[Pontoon { center: Vec3::ZERO, radius: 1. }],
                BuoyancyConfig::default(),
                &waters,
                DVec3::new(4.5, 10., 0.),
                0.,
            )
            .unwrap();
        assert!(wrench.force.x > 0. && wrench.force.y > 0.);
    }

    #[test]
    fn animated_water_uses_world_origin_for_jolt_forces() {
        let mut physics = Physics::new().unwrap();
        let body = physics.add_box(Vec3::ZERO, Vec3::splat(0.5), true).unwrap();
        let water = WaterSurface::new(
            10.,
            vec![Wave { direction: glam::DVec2::X, amplitude: 0.5, wavelength: 20., speed: 2., phase: 0. }],
        )
        .unwrap();
        let origin = DVec3::new(100., 10., 50.);
        let wrench = physics
            .apply_water_buoyancy(
                body,
                &[Pontoon { center: Vec3::ZERO, radius: 1. }],
                BuoyancyConfig::default(),
                &water,
                origin,
                0.,
            )
            .unwrap();
        assert!(wrench.displaced_volume > 0.);
        assert!(wrench.force.y.is_finite());
        assert!(physics.apply_water_buoyancy(body, &[], BuoyancyConfig::default(), &water, origin, f64::NAN).is_none());
        assert!(physics.step(60));
    }
}
