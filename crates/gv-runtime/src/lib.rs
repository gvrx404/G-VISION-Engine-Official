//! Fixed-step project simulation shared by runtime hosts.
use glam::{DVec2, Quat, Vec2, Vec3};
use gv_core::{
    scene::{apply_scene_world_poses, validate_hierarchy, SceneObject, SceneTransform},
    visual_script::playback::{Playback, TickResult},
    FixedClock, FrameTime,
};
use gv_gameplay::cargo_balance::{CargoBalance, CargoBalanceInput, CargoLoad};
use gv_gameplay::character_controller::{CharacterController, CharacterControllerInput};
use gv_gameplay::delivery_loop::DeliveryLoop;
use gv_gameplay::surface_interaction::{SurfaceBlend, SurfaceInteraction};
use gv_gameplay::water_interaction::{WaterEffect, WaterInteraction};
use gv_physics::box_world::BoxWorld;
use std::time::Duration;
use uuid::Uuid;

#[cfg(feature = "jolt")]
pub mod jolt;
pub mod water_config;
pub use gv_gameplay::camera::CameraFollow;
pub use gv_gameplay::delivery_loop::{DeliveryPhase, DeliveryResult, DeliverySave, DeliverySettings};
pub use gv_gameplay::surface_interaction::{FootstepEvent, FootstepSoundId};

pub type ProjectWaterBody = gv_terrain::water::WaterBody;

/// Script playback and a selected physics world advanced from the same bounded fixed clock.
pub struct PlaySession {
    scripts: Playback,
    physics: BoxWorld,
    clock: FixedClock,
    object_ids: Vec<Uuid>,
    contacts: Vec<(usize, usize)>,
    controller: CharacterController,
    controlled_body: Option<usize>,
    controller_input: CharacterControllerInput,
    cargo: Option<CargoBalance>,
    delivery: Option<DeliveryLoop>,
    cargo_input: CargoBalanceInput,
    surface_interaction: SurfaceInteraction,
    surface_blend: SurfaceBlend,
    footstep_events: Vec<FootstepEvent>,
    terrain_surfaces: Vec<(gv_terrain::TerrainRegion, SceneTransform)>,
    water_bodies: Vec<(gv_terrain::water::WaterBody, Vec2)>,
    water_interaction: WaterInteraction,
    rain_intensity: f32,
    water_velocity: Vec2,
    #[cfg(feature = "jolt")]
    jolt: Option<jolt::JoltSession>,
    ticks: u64,
}

impl PlaySession {
    pub fn new(
        objects: &[SceneObject],
        physics: BoxWorld,
        fixed_delta: Duration,
        max_steps: u32,
    ) -> Result<Self, String> {
        if !validate_hierarchy(objects) {
            return Err("Cannot start simulation with an invalid scene hierarchy".into());
        }
        let mut invalid_impulse_targets = Vec::new();
        invalid_impulse_targets
            .try_reserve(objects.len())
            .map_err(|error| format!("Could not allocate Play setup diagnostics: {error}"))?;
        for object in objects
            .iter()
            .filter(|object| object.script.uses_impulse() && (!object.dynamic_body || object.mesh.is_some()))
        {
            invalid_impulse_targets.push(object.name.as_str());
        }
        if !invalid_impulse_targets.is_empty() {
            let details = invalid_impulse_targets
                .into_iter()
                .map(|name| format!("{name} · Apply impulse needs a dynamic primitive in the default physics backend."))
                .collect::<Vec<_>>()
                .join("\n");
            return Err(details);
        }
        if physics.bodies().len() != objects.len() {
            return Err("Physics body count does not match the scene".into());
        }
        let scripts = Playback::prepare(objects)?;
        let clock = FixedClock::try_new(fixed_delta, max_steps).map_err(|error| error.to_string())?;
        let object_ids = objects.iter().map(|object| object.id).collect();
        let controller = CharacterController::defaults()?;
        let controlled_body = objects.iter().position(|object| object.dynamic_body && object.mesh.is_none());
        let surface_interaction = SurfaceInteraction::with_defaults()?;
        let surface_blend = surface_interaction.sample([1.0, 0.0, 0.0, 0.0]).ok_or("Invalid default surface")?;
        Ok(Self {
            scripts,
            physics,
            clock,
            object_ids,
            contacts: Vec::new(),
            controller,
            controlled_body,
            controller_input: CharacterControllerInput {
                wish_direction: Vec3::ZERO,
                run: false,
                crouch: false,
                jump: false,
            },
            cargo: None,
            delivery: None,
            cargo_input: CargoBalanceInput::default(),
            surface_interaction,
            surface_blend,
            footstep_events: Vec::new(),
            terrain_surfaces: Vec::new(),
            water_bodies: Vec::new(),
            water_interaction: WaterInteraction::with_defaults()?,
            rain_intensity: 0.0,
            water_velocity: Vec2::ZERO,
            #[cfg(feature = "jolt")]
            jolt: None,
            ticks: 0,
        })
    }

    #[cfg(feature = "jolt")]
    pub fn with_jolt_backend(
        mut self,
        physics: gv_jolt::Physics,
        bodies: Vec<Option<gv_jolt::RigidBody>>,
        character_index: Option<usize>,
        character_motion: gv_jolt::character_motion::CapsuleMotion,
    ) -> Result<Self, String> {
        self.jolt = Some(jolt::JoltSession::new(
            physics,
            bodies,
            character_index,
            character_motion,
            self.controller,
            &self.object_ids,
        )?);
        self.controlled_body = character_index;
        Ok(self)
    }

    pub fn physics(&self) -> &BoxWorld {
        &self.physics
    }

    pub fn queue_space(&mut self) {
        self.scripts.queue_space();
    }

    /// Set camera-relative character input for upcoming fixed ticks.
    pub fn set_character_input(&mut self, wish_direction: Vec3, run: bool, crouch: bool, jump: bool) {
        self.controller_input = CharacterControllerInput { wish_direction, run, crouch, jump };
    }

    pub fn set_cargo_load(&mut self, load: CargoLoad) -> Result<(), String> {
        self.cargo = Some(CargoBalance::with_defaults(load)?);
        self.cargo_input = CargoBalanceInput::default();
        Ok(())
    }

    /// Start a deterministic delivery route with validated cargo and scoring settings.
    pub fn start_delivery(&mut self, settings: DeliverySettings) -> Result<(), String> {
        let delivery = DeliveryLoop::new(settings)?;
        self.cargo = None;
        self.delivery = Some(delivery);
        Ok(())
    }

    /// Trigger pickup or delivery at the supplied fixed-world player position.
    pub fn interact_delivery(&mut self, player_position: Vec3) -> Result<bool, String> {
        let delivery = self.delivery.as_mut().ok_or("No delivery route is active")?;
        let was_waiting = delivery.phase() == gv_gameplay::delivery_loop::DeliveryPhase::WaitingForPickup;
        if !delivery.interact(player_position) {
            return Ok(false);
        }
        if was_waiting {
            self.cargo = Some(CargoBalance::with_defaults(delivery.cargo_load())?);
        }
        Ok(true)
    }

    pub fn delivery_phase(&self) -> Option<gv_gameplay::delivery_loop::DeliveryPhase> {
        self.delivery.as_ref().map(DeliveryLoop::phase)
    }

    pub fn delivery_result(&self) -> Option<DeliveryResult> {
        self.delivery.as_ref().and_then(DeliveryLoop::result)
    }

    pub fn save_delivery(&self) -> Result<Option<String>, String> {
        self.delivery.as_ref().map(DeliveryLoop::save_json).transpose()
    }

    pub fn load_delivery(&mut self, settings: DeliverySettings, source: &str) -> Result<(), String> {
        let delivery = DeliveryLoop::load_json(settings, source)?;
        self.cargo = if delivery.phase() == gv_gameplay::delivery_loop::DeliveryPhase::Carrying {
            let mut cargo = CargoBalance::with_defaults(delivery.cargo_load())?;
            cargo.restore_integrity_percent(delivery.cargo_integrity_percent());
            Some(cargo)
        } else {
            None
        };
        self.delivery = Some(delivery);
        Ok(())
    }

    pub fn set_cargo_bracing(&mut self, brace_left: bool, brace_right: bool) {
        self.cargo_input.brace_left = brace_left;
        self.cargo_input.brace_right = brace_right;
    }

    pub fn cargo_balance(&self) -> Option<&CargoBalance> {
        self.cargo.as_ref()
    }

    pub fn report_fall_impact(&mut self, impact_speed_mps: f32) -> Option<f32> {
        self.cargo.as_mut()?.apply_fall_impact(impact_speed_mps)
    }

    /// Set normalized terrain material weights for the next fixed ticks.
    pub fn set_surface_weights(&mut self, weights: [f32; 4]) -> bool {
        let Some(blend) = self.surface_interaction.sample(weights) else { return false };
        self.surface_blend = blend;
        true
    }

    /// Sample one terrain region at its local coordinates and set its four material layers.
    pub fn set_terrain_surface(&mut self, region: &gv_terrain::TerrainRegion, x: f64, z: f64) -> bool {
        gv_terrain::surface::material_weights(region, x, z).is_some_and(|weights| self.set_surface_weights(weights))
    }

    /// Register an authored terrain cell for automatic surface sampling in Play.
    pub fn register_terrain_surface(&mut self, region: gv_terrain::TerrainRegion, transform: SceneTransform) -> bool {
        if !transform.position.is_finite()
            || !transform.scale.is_finite()
            || transform.scale.min_element() <= 0.0
            || !transform.rotation.is_finite()
        {
            return false;
        }
        self.terrain_surfaces.push((region, transform));
        true
    }

    /// Register a finite water body and its horizontal current velocity in meters per second.
    pub fn register_water_body(&mut self, body: gv_terrain::water::WaterBody, current: Vec2) -> bool {
        const MAX_WATER_BODIES: usize = 256;
        if !current.is_finite()
            || current.abs().max_element() > 50.0
            || self.water_bodies.len() >= MAX_WATER_BODIES
            || self.water_bodies.try_reserve(1).is_err()
        {
            return false;
        }
        self.water_bodies.push((body, current));
        true
    }

    /// Set deterministic rain intensity for upcoming fixed ticks, from zero to one.
    pub fn set_rain_intensity(&mut self, intensity: f32) -> bool {
        if !intensity.is_finite() || !(0.0..=1.0).contains(&intensity) {
            return false;
        }
        self.rain_intensity = intensity;
        true
    }

    /// Atomically replace project water regions and rain intensity from validated settings.
    pub fn configure_water(&mut self, settings: water_config::WaterProjectSettings) -> Result<(), String> {
        if settings.bodies.len() > 256 {
            return Err("Water configuration exceeds 256 bodies".into());
        }
        if !settings.rain_intensity.is_finite() || !(0.0..=1.0).contains(&settings.rain_intensity) {
            return Err("Rain intensity must be finite and between zero and one".into());
        }
        let mut bodies = Vec::new();
        bodies.try_reserve_exact(settings.bodies.len()).map_err(|error| error.to_string())?;
        for region in settings.bodies {
            let surface = gv_terrain::water::WaterSurface::new(region.level, Vec::new())
                .ok_or("Water region has an invalid surface level")?;
            let body = gv_terrain::water::WaterBody::new(region.min, region.max, surface)
                .ok_or("Water region has invalid bounds")?;
            if !region.current.is_finite() || region.current.abs().max_element() > 50.0 {
                return Err("Water current exceeds 50 m/s per axis".into());
            }
            bodies.push((body, region.current));
        }
        self.water_bodies = bodies;
        self.rain_intensity = settings.rain_intensity;
        self.water_velocity = Vec2::ZERO;
        Ok(())
    }

    /// Move pending deterministic footstep events into a reusable host buffer.
    pub fn take_footstep_events(&mut self, output: &mut Vec<FootstepEvent>) {
        output.clear();
        output.extend(self.footstep_events.iter().copied());
        self.footstep_events.clear();
    }

    pub fn set_breakpoint(&mut self, object: usize, node: usize, enabled: bool) {
        self.scripts.set_breakpoint(object, node, enabled);
    }

    pub fn has_breakpoint(&self, object: usize, node: usize) -> bool {
        self.scripts.has_breakpoint(object, node)
    }

    pub fn paused_at(&self) -> Option<(usize, usize)> {
        self.scripts.paused_at()
    }

    pub fn continue_from_breakpoint(&mut self) {
        self.scripts.continue_from_breakpoint();
    }

    pub fn step_one_node(&mut self) {
        self.scripts.step_one_node();
    }

    pub fn take_node_step_request(&mut self) -> bool {
        self.scripts.take_node_step_request()
    }

    pub fn node_hits(&self, object: usize, node: usize) -> Option<u64> {
        self.scripts.node_hits(object, node)
    }

    pub fn variables(&self, object: usize) -> Option<&[gv_core::visual_script::graph::Value]> {
        self.scripts.variables(object)
    }

    pub fn branch_result(&self, object: usize, node: usize) -> Option<bool> {
        self.scripts.branch_result(object, node)
    }

    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    pub fn controlled_body_index(&self) -> Option<usize> {
        self.controlled_body
    }

    /// Advance scripts and physics together; excess suspended-frame time is bounded by the clock.
    pub fn advance(&mut self, objects: &mut [SceneObject], frame_delta: Duration) -> Result<FrameTime, String> {
        let mut timing = self.clock.advance(frame_delta);
        for _ in 0..timing.fixed_steps {
            match self.tick_fixed(objects, timing.fixed_delta) {
                TickResult::Complete => {}
                TickResult::PausedAt { .. } => {
                    return Err("Runtime playback unexpectedly paused at a debug breakpoint".into())
                }
                TickResult::Failed => return Err("Runtime script evaluation failed".into()),
            }
        }
        timing.simulation_tick = self.ticks;
        Ok(timing)
    }

    /// Advance one fixed simulation tick, preserving an in-progress script tick at a breakpoint.
    pub fn tick_fixed(&mut self, objects: &mut [SceneObject], fixed_delta: Duration) -> TickResult {
        if self.physics.bodies().len() != objects.len()
            || self.object_ids.iter().zip(objects.iter()).any(|(expected, object)| *expected != object.id)
        {
            return TickResult::Failed;
        }
        self.update_surface_from_scene(objects);
        let Some(water_effect) = self.water_effect_from_scene(objects, fixed_delta) else { return TickResult::Failed };
        #[cfg(feature = "jolt")]
        let result = {
            let (scripts, box_physics, jolt) = (&mut self.scripts, &mut self.physics, &mut self.jolt);
            scripts.tick_debug(objects, fixed_delta, |index, impulse| {
                let box_applied = box_physics.apply_impulse(index, impulse);
                let jolt_applied = jolt.as_mut().is_none_or(|native| native.apply_impulse(index, impulse, fixed_delta));
                box_applied && jolt_applied
            })
        };
        #[cfg(not(feature = "jolt"))]
        let result =
            self.scripts.tick_debug(objects, fixed_delta, |index, impulse| self.physics.apply_impulse(index, impulse));
        if result != TickResult::Complete {
            return result;
        }
        if water_effect.immersion > 0.0 {
            self.water_velocity += water_effect.current_acceleration * fixed_delta.as_secs_f32();
        } else {
            self.water_velocity = Vec2::ZERO;
        }
        let cargo_step = if let Some(cargo) = &mut self.cargo {
            let input = CargoBalanceInput { running: self.controller_input.run, ..self.cargo_input };
            let Some(step) = cargo.step(input, fixed_delta.as_secs_f32()) else { return TickResult::Failed };
            Some(step)
        } else {
            None
        };
        if let Some(delivery) = &mut self.delivery {
            delivery.tick();
            if let Some(cargo) = &self.cargo {
                let integrity = cargo.cargo_integrity().round().clamp(0.0, 100.0) as u8;
                let loss = delivery.cargo_integrity_percent().saturating_sub(integrity);
                delivery.damage_cargo(loss);
            }
        }
        let speed_scale =
            (cargo_step.map_or(1.0, |step| step.speed_scale) * self.surface_blend.grip * water_effect.grip_scale)
                .clamp(0.0, 1.0);
        let mut controller_input = self.controller_input;
        if cargo_step.is_some_and(|step| !step.can_run) {
            controller_input.run = false;
        }
        #[cfg(feature = "jolt")]
        if self.jolt.is_some() {
            let start = self.controlled_body.and_then(|index| {
                gv_core::scene::scene_world_transforms(objects).and_then(|transforms| transforms.get(index).copied())
            });
            let (grounded, fall_impact) = {
                let Some(jolt) = &mut self.jolt else { return TickResult::Failed };
                if !jolt.step(objects, controller_input, speed_scale, self.water_velocity, fixed_delta) {
                    return TickResult::Failed;
                }
                (jolt.character_grounded(), jolt.take_fall_impact())
            };
            if !self.scripts.queue_contacts(&[]) {
                return TickResult::Failed;
            }
            let end = self.controlled_body.and_then(|index| {
                gv_core::scene::scene_world_transforms(objects).and_then(|transforms| transforms.get(index).copied())
            });
            if let (Some(start), Some(end)) = (start, end) {
                self.queue_footstep(start.position, end.position, grounded);
            }
            if let Some(impact_speed) = fall_impact {
                if let Some(cargo) = &mut self.cargo {
                    if cargo.apply_fall_impact(impact_speed).is_none() {
                        return TickResult::Failed;
                    }
                }
            }
            if !self.update_cargo_attachment_pose(objects) {
                return TickResult::Failed;
            }
            self.ticks = self.ticks.saturating_add(1);
            return TickResult::Complete;
        }
        if let Some(index) = self.controlled_body {
            let Some(body) = self.physics.bodies().get(index).copied() else { return TickResult::Failed };
            let grounded = self.physics.floor.is_some_and(|floor| body.position.y - body.half.y <= floor + 0.03);
            let motor = gv_gameplay::CharacterMotor {
                position: body.position,
                velocity: body.velocity,
                speed: 0.0,
                jump_speed: 0.0,
                grounded,
            };
            let Some(proposed) = self.controller.proposed_step_with_speed_scale(
                &motor,
                controller_input,
                fixed_delta.as_secs_f32(),
                speed_scale,
            ) else {
                return TickResult::Failed;
            };
            let velocity = Vec3::new(
                proposed.velocity.x + self.water_velocity.x,
                body.velocity.y,
                proposed.velocity.z + self.water_velocity.y,
            );
            if !self.physics.set_velocity(index, velocity) {
                return TickResult::Failed;
            }
            let should_jump = self.controller.movement(self.controller_input).is_some_and(|movement| movement.jump);
            if should_jump
                && grounded
                && !self
                    .physics
                    .set_velocity(index, Vec3::new(velocity.x, self.controller.settings().jump_speed, velocity.z))
            {
                return TickResult::Failed;
            }
        }
        let movement_start =
            self.controlled_body.and_then(|index| self.physics.bodies().get(index).map(|body| body.position));
        let fall_candidate = self
            .controlled_body
            .and_then(|index| self.physics.bodies().get(index).map(|body| (index, (-body.velocity.y).max(0.0))));
        if !self.physics.step(fixed_delta.as_secs_f32())
            || !self.physics.contact_pairs(&mut self.contacts)
            || !self.scripts.queue_contacts(&self.contacts)
        {
            return TickResult::Failed;
        }
        if let (Some((index, impact_speed)), Some(floor)) = (fall_candidate, self.physics.floor) {
            let Some(body) = self.physics.bodies().get(index) else { return TickResult::Failed };
            if body.position.y - body.half.y <= floor + 0.001 && body.velocity.y >= -0.001 && impact_speed > 0.0 {
                if let Some(cargo) = &mut self.cargo {
                    if cargo.apply_fall_impact(impact_speed).is_none() {
                        return TickResult::Failed;
                    }
                }
            }
        }
        if let (Some(index), Some(start)) = (self.controlled_body, movement_start) {
            let Some(body) = self.physics.bodies().get(index) else { return TickResult::Failed };
            let grounded = self.physics.floor.is_some_and(|floor| body.position.y - body.half.y <= floor + 0.03);
            self.queue_footstep(start, body.position, grounded);
        }
        let positions = self.physics.bodies().iter().map(|body| body.position).collect::<Vec<_>>();
        let Some(transforms) = gv_core::scene::scene_world_transforms(objects) else { return TickResult::Failed };
        let rotations = transforms.into_iter().map(|transform| transform.rotation).collect::<Vec<Quat>>();
        if !apply_scene_world_poses(objects, &positions, &rotations) {
            return TickResult::Failed;
        }
        if !self.update_cargo_attachment_pose(objects) {
            return TickResult::Failed;
        }
        self.ticks = self.ticks.saturating_add(1);
        TickResult::Complete
    }

    fn update_cargo_attachment_pose(&self, objects: &mut [SceneObject]) -> bool {
        let Some(delivery) = &self.delivery else { return true };
        let Some(name) = delivery.cargo_object_name() else { return true };
        if delivery.phase() == gv_gameplay::delivery_loop::DeliveryPhase::WaitingForPickup {
            return true;
        }
        let mut matches = objects.iter().enumerate().filter(|(_, object)| object.name == name);
        let Some((cargo_index, cargo_object)) = matches.next() else { return false };
        if matches.next().is_some() || cargo_object.mesh.is_some() || cargo_object.dynamic_body {
            return false;
        }
        let Some(transforms) = gv_core::scene::scene_world_transforms(objects) else { return false };
        let Some(cargo_transform) = transforms.get(cargo_index) else { return false };
        let (position, rotation) = match delivery.phase() {
            gv_gameplay::delivery_loop::DeliveryPhase::WaitingForPickup => return true,
            gv_gameplay::delivery_loop::DeliveryPhase::Carrying => {
                let Some(character_index) = self.controlled_body else { return false };
                let Some(character) = transforms.get(character_index) else { return false };
                (character.position + character.rotation * delivery.cargo_load().mount_position, character.rotation)
            }
            gv_gameplay::delivery_loop::DeliveryPhase::Delivered => {
                (delivery.delivery_position(), cargo_transform.rotation)
            }
        };
        let mut positions = transforms.iter().map(|transform| transform.position).collect::<Vec<_>>();
        let mut rotations = transforms.iter().map(|transform| transform.rotation).collect::<Vec<_>>();
        positions[cargo_index] = position;
        rotations[cargo_index] = rotation;
        apply_scene_world_poses(objects, &positions, &rotations)
    }

    fn queue_footstep(&mut self, start: Vec3, end: Vec3, grounded: bool) {
        const MAX_PENDING: usize = 32;
        if self.footstep_events.len() >= MAX_PENDING {
            return;
        }
        let travel = Vec3::new(end.x - start.x, 0.0, end.z - start.z).length();
        if let Some(event) = self.surface_interaction.advance(self.surface_blend, travel, grounded) {
            self.footstep_events.push(event);
        }
    }

    fn update_surface_from_scene(&mut self, objects: &[SceneObject]) {
        if self.terrain_surfaces.is_empty() {
            return;
        }
        let Some(index) = self.controlled_body else { return };
        let Some(transforms) = gv_core::scene::scene_world_transforms(objects) else { return };
        let Some(character) = transforms.get(index) else { return };
        if let Some(default_surface) = self.surface_interaction.sample([1.0, 0.0, 0.0, 0.0]) {
            self.surface_blend = default_surface;
        }
        for (region, transform) in &self.terrain_surfaces {
            let local = transform.rotation.conjugate() * (character.position - transform.position);
            let local = local / transform.scale;
            if let Some(weights) = gv_terrain::surface::material_weights(region, f64::from(local.x), f64::from(local.z))
            {
                if let Some(blend) = self.surface_interaction.sample(weights) {
                    self.surface_blend = blend;
                    return;
                }
            }
        }
    }

    fn water_effect_from_scene(&self, objects: &[SceneObject], fixed_delta: Duration) -> Option<WaterEffect> {
        let transforms = gv_core::scene::scene_world_transforms(objects)?;
        let character = self.controlled_body.and_then(|index| transforms.get(index).copied());
        let body_velocity = self.water_velocity;
        let mut depth = 0.0_f32;
        let mut current = Vec2::ZERO;
        if let Some(character) = character {
            let position = DVec2::new(f64::from(character.position.x), f64::from(character.position.z));
            let seconds = self.ticks as f64 * fixed_delta.as_secs_f64();
            let mut highest = f64::NEG_INFINITY;
            for (body, flow) in &self.water_bodies {
                if !body.contains(position) {
                    continue;
                }
                let Some(sample) = body.surface.sample(position, seconds) else { continue };
                if sample.height > highest {
                    highest = sample.height;
                    depth = (sample.height - f64::from(character.position.y)).max(0.0) as f32;
                    current = *flow;
                }
            }
        }
        self.water_interaction.effect(depth, current, body_velocity, self.rain_intensity)
    }
}

/// Construct the built-in box physics backend for scene transforms.
/// `mesh_half_extents` supplies local half extents for mesh objects; absent values use scene scale.
pub fn box_world_for_scene(objects: &[SceneObject], mesh_half_extents: &[Option<Vec3>]) -> Option<BoxWorld> {
    if mesh_half_extents.len() != objects.len() {
        return None;
    }
    let transforms = gv_core::scene::scene_world_transforms(objects)?;
    let mut bodies = Vec::new();
    bodies.try_reserve_exact(objects.len()).ok()?;
    for ((object, transform), mesh_half) in objects.iter().zip(transforms).zip(mesh_half_extents) {
        let local_half = mesh_half.unwrap_or(object.size * 0.5);
        if !local_half.is_finite() || local_half.min_element() <= 0. {
            return None;
        }
        let half = if mesh_half.is_some() {
            let rotated_x = (transform.rotation * Vec3::X).abs() * local_half.x * transform.scale.x;
            let rotated_y = (transform.rotation * Vec3::Y).abs() * local_half.y * transform.scale.y;
            let rotated_z = (transform.rotation * Vec3::Z).abs() * local_half.z * transform.scale.z;
            rotated_x + rotated_y + rotated_z
        } else {
            transform.scale * 0.5
        };
        bodies.push(gv_physics::box_world::BoxBody {
            position: transform.position,
            velocity: Vec3::ZERO,
            half,
            inverse_mass: f32::from(object.dynamic_body && object.mesh.is_none()),
        });
    }
    let floor = (!objects.iter().any(SceneObject::is_terrain)).then_some(0.);
    BoxWorld::new(bodies, floor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use gv_core::scene::{PlayCamera, SceneProgram};
    use gv_core::visual_script::{Action, Event, Link, Script};
    use uuid::Uuid;

    fn object(name: &str, position: Vec3) -> SceneObject {
        SceneObject {
            id: Uuid::new_v4(),
            parent: None,
            name: name.into(),
            position,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.5, 0.5, 0.5, 0.],
            pbr_override: None,
            dynamic_body: false,
            script: SceneProgram::default(),
            camera: Some(PlayCamera { yaw: 0., pitch: 0., distance: 5., fov: 60. }),
        }
    }

    #[test]
    fn fixed_session_runs_start_impulse_and_synchronizes_body_pose() {
        let mut body = object("body", Vec3::ZERO);
        body.dynamic_body = true;
        body.script = SceneProgram::Links(
            Script::compile(&[Link {
                event: Event::Start,
                condition: Default::default(),
                action: Action::Impulse([0., 5., 0.]),
            }])
            .unwrap(),
        );
        let physics = box_world_for_scene(std::slice::from_ref(&body), &[None]).unwrap();
        let mut objects = vec![body];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        let frame = session.advance(&mut objects, Duration::from_millis(10)).unwrap();
        assert_eq!(frame.fixed_steps, 1);
        assert_eq!(frame.simulation_tick, 1);
        assert!(session.physics().bodies()[0].velocity.y > 4.8);
        assert!(objects[0].position.y > 0.04);
    }

    #[test]
    fn character_controller_moves_first_dynamic_primitive_on_fixed_ticks() {
        let mut player = object("player", Vec3::new(0.0, 0.5, 0.0));
        player.dynamic_body = true;
        let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        session.set_character_input(Vec3::X, true, false, false);
        assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        assert!((objects[0].position.x - 0.06).abs() < 1e-6);
        assert_eq!(objects[0].position, session.physics().bodies()[0].position);
    }

    #[test]
    fn delivery_interaction_picks_up_cargo_and_persists_progress() {
        use gv_gameplay::delivery_loop::{DeliveryPhase, DeliverySettings};
        let mut player = object("player", Vec3::new(0.0, 0.5, 0.0));
        player.dynamic_body = true;
        let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        session
            .start_delivery(DeliverySettings {
                pickup_position: [0.0, 0.5, 0.0],
                delivery_position: [10.0, 0.5, 0.0],
                pickup_radius_m: 1.0,
                delivery_radius_m: 1.0,
                cargo_mass_kg: 20.0,
                cargo_mount_position: [0.0, 0.0, 0.0],
                cargo_object_name: None,
                time_limit_ticks: 20,
                time_score_per_tick: 1,
                integrity_score_per_percent: 1,
            })
            .unwrap();
        assert!(session.interact_delivery(Vec3::new(0.0, 0.5, 0.0)).unwrap());
        assert_eq!(session.delivery_phase(), Some(DeliveryPhase::Carrying));
        assert!(session.report_fall_impact(5.0).is_some());
        session.advance(&mut objects, Duration::from_millis(10)).unwrap();
        let saved = session.save_delivery().unwrap().unwrap();
        let mut restored =
            PlaySession::new(&objects, box_world_for_scene(&objects, &[None]).unwrap(), Duration::from_millis(10), 4)
                .unwrap();
        restored
            .load_delivery(
                DeliverySettings::from_json(include_str!("../../gv-gameplay/data/delivery_loop.json")).unwrap(),
                &saved,
            )
            .unwrap();
        assert_eq!(restored.delivery_phase(), Some(DeliveryPhase::Carrying));
        assert_eq!(
            restored.cargo_balance().map(|cargo| cargo.cargo_integrity().round() as u8),
            session.cargo_balance().map(|cargo| cargo.cargo_integrity().round() as u8)
        );
        assert_eq!(restored.save_delivery().unwrap(), Some(saved));
    }

    #[test]
    fn delivery_cargo_prop_follows_mount_and_moves_to_delivery_point() {
        let mut player = object("player", Vec3::new(0.0, 0.5, 0.0));
        player.dynamic_body = true;
        let cargo = object("cargo prop", Vec3::new(0.0, 0.5, 1.0));
        let mut objects = vec![player, cargo];
        let physics = box_world_for_scene(&objects, &[None, None]).unwrap();
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        session
            .start_delivery(DeliverySettings {
                pickup_position: [0.0, 0.5, 0.0],
                delivery_position: [10.0, 0.5, 0.0],
                pickup_radius_m: 1.0,
                delivery_radius_m: 1.0,
                cargo_mass_kg: 20.0,
                cargo_mount_position: [0.0, 0.8, -0.5],
                cargo_object_name: Some("cargo prop".to_owned()),
                time_limit_ticks: 100,
                time_score_per_tick: 1,
                integrity_score_per_percent: 1,
            })
            .unwrap();
        let pickup_pose = objects[1].position;
        assert!(session.interact_delivery(objects[0].position).unwrap());
        assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        assert_ne!(objects[1].position, pickup_pose);
        assert!((objects[1].position - (objects[0].position + Vec3::new(0.0, 0.8, -0.5))).length() < 1e-5);

        session.set_character_input(Vec3::X, false, false, false);
        for _ in 0..8 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        assert!((objects[1].position - (objects[0].position + Vec3::new(0.0, 0.8, -0.5))).length() < 1e-5);

        assert!(session.interact_delivery(Vec3::new(10.0, 0.5, 0.0)).unwrap());
        assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        assert_eq!(objects[1].position, Vec3::new(10.0, 0.5, 0.0));
    }

    #[test]
    fn cargo_mass_scales_fixed_step_movement_and_falls_damage_cargo() {
        let mut light_player = object("light carrier", Vec3::new(0.0, 0.5, 0.0));
        light_player.dynamic_body = true;
        let mut heavy_player = light_player.clone();
        heavy_player.name = "heavy carrier".into();
        let light_world = box_world_for_scene(&[light_player.clone()], &[None]).unwrap();
        let heavy_world = box_world_for_scene(&[heavy_player.clone()], &[None]).unwrap();
        let mut light = PlaySession::new(&[light_player.clone()], light_world, Duration::from_millis(10), 4).unwrap();
        let mut heavy = PlaySession::new(&[heavy_player.clone()], heavy_world, Duration::from_millis(10), 4).unwrap();
        heavy.set_cargo_load(CargoLoad { mass_kg: 50.0, mount_position: Vec3::new(0.2, 0.0, 0.0) }).unwrap();
        light.set_character_input(Vec3::X, true, false, false);
        heavy.set_character_input(Vec3::X, true, false, false);
        let mut light_objects = vec![light_player];
        let mut heavy_objects = vec![heavy_player];
        for _ in 0..10 {
            assert_eq!(light.tick_fixed(&mut light_objects, Duration::from_millis(10)), TickResult::Complete);
            assert_eq!(heavy.tick_fixed(&mut heavy_objects, Duration::from_millis(10)), TickResult::Complete);
        }
        assert!(heavy_objects[0].position.x < light_objects[0].position.x);
        assert!(heavy.report_fall_impact(5.0).unwrap() > 0.0);
        assert!(heavy.cargo_balance().unwrap().cargo_integrity() < 100.0);
    }

    #[test]
    fn cargo_bracing_recovers_balance_and_clears_stumble_state() {
        let mut player = object("carrier", Vec3::new(0.0, 0.5, 0.0));
        player.dynamic_body = true;
        let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        session.set_cargo_load(CargoLoad { mass_kg: 50.0, mount_position: Vec3::new(0.4, 0.0, 0.0) }).unwrap();
        for _ in 0..100 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        let cargo = session.cargo_balance().unwrap();
        let unbraced_balance = cargo.balance();
        assert!(cargo.stumbling());

        session.set_cargo_bracing(true, false);
        for _ in 0..180 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        let cargo = session.cargo_balance().unwrap();
        assert!(cargo.balance() < unbraced_balance);
        assert!(!cargo.stumbling());

        session.set_cargo_bracing(false, false);
        session.set_cargo_load(CargoLoad { mass_kg: 50.0, mount_position: Vec3::new(-0.4, 0.0, 0.0) }).unwrap();
        for _ in 0..100 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        let unbraced_balance = session.cargo_balance().unwrap().balance();
        assert!(unbraced_balance < 0.0);
        session.set_cargo_bracing(false, true);
        for _ in 0..180 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        let cargo = session.cargo_balance().unwrap();
        assert!(cargo.balance() > unbraced_balance);
        assert!(!cargo.stumbling());
    }

    #[test]
    fn falling_character_damages_attached_cargo_on_landing() {
        let mut player = object("falling carrier", Vec3::new(0.0, 4.0, 0.0));
        player.dynamic_body = true;
        let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        session.set_cargo_load(CargoLoad { mass_kg: 30.0, mount_position: Vec3::ZERO }).unwrap();
        for _ in 0..140 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        assert!((objects[0].position.y - 0.5).abs() < 0.01);
        assert!(session.cargo_balance().unwrap().cargo_integrity() < 100.0);
    }

    #[test]
    fn terrain_weights_change_grip_and_emit_surface_footstep_ids() {
        use gv_gameplay::surface_interaction::FootstepSoundId;
        let mut player = object("walker", Vec3::new(0.0, 0.5, 0.0));
        player.dynamic_body = true;
        let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        assert!(session.set_surface_weights([0.0, 0.0, 1.0, 0.0]));
        assert!(!session.set_surface_weights([0.0; 4]));
        session.set_character_input(Vec3::X, true, false, false);
        for _ in 0..30 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        assert!(objects[0].position.x < 30.0 * 0.06 * 0.5);
        let mut events = Vec::new();
        session.take_footstep_events(&mut events);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].sound, FootstepSoundId::WetStep);
    }

    #[test]
    fn registered_water_current_pushes_and_rain_reduces_controller_grip() {
        use glam::DVec2;
        use gv_terrain::water::{WaterBody, WaterSurface};

        let player = {
            let mut player = object("river walker", Vec3::new(0.0, 0.5, 0.0));
            player.dynamic_body = true;
            player
        };
        let make_session = || {
            let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
            let mut session =
                PlaySession::new(std::slice::from_ref(&player), physics, Duration::from_millis(10), 4).unwrap();
            let water =
                WaterBody::new(DVec2::splat(-10.0), DVec2::splat(10.0), WaterSurface::new(1.0, Vec::new()).unwrap())
                    .unwrap();
            assert!(!session.register_water_body(water.clone(), Vec2::splat(51.0)));
            assert!(session.register_water_body(water, Vec2::X * 2.0));
            session
        };

        let mut current_session = make_session();
        let mut current_objects = vec![player.clone()];
        assert_eq!(current_session.tick_fixed(&mut current_objects, Duration::from_millis(10)), TickResult::Complete);
        assert!(current_objects[0].position.x > 0.0);

        let mut dry_session = make_session();
        let mut rainy_session = make_session();
        assert!(rainy_session.set_rain_intensity(1.0));
        let mut dry_objects = vec![player.clone()];
        let mut rainy_objects = vec![player];
        dry_session.set_character_input(Vec3::X, true, false, false);
        rainy_session.set_character_input(Vec3::X, true, false, false);
        for _ in 0..20 {
            assert_eq!(dry_session.tick_fixed(&mut dry_objects, Duration::from_millis(10)), TickResult::Complete);
            assert_eq!(rainy_session.tick_fixed(&mut rainy_objects, Duration::from_millis(10)), TickResult::Complete);
        }
        assert!(rainy_objects[0].position.x < dry_objects[0].position.x);
        assert!(!rainy_session.set_rain_intensity(f32::NAN));
    }

    #[test]
    fn terrain_surface_sampling_uses_existing_blended_region_weights() {
        use glam::UVec2;
        let mut region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 0, y: 0 }),
            UVec2::splat(2),
        );
        region.control.fill([0, 0, 0, 255]);
        let mut session =
            PlaySession::new(&[], box_world_for_scene(&[], &[]).unwrap(), Duration::from_millis(10), 4).unwrap();
        assert!(session.set_terrain_surface(&region, 0.5, 0.5));
        assert!(!session.set_terrain_surface(&region, 1.0, 1.0));
    }

    #[test]
    fn registered_terrain_cell_drives_play_surface_events_automatically() {
        use glam::UVec2;
        use gv_gameplay::surface_interaction::FootstepSoundId;
        let mut region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 0, y: 0 }),
            UVec2::splat(2),
        );
        region.control.fill([0, 0, 255, 0]);
        let mut player = object("walker", Vec3::new(0.0, 0.5, 0.0));
        player.dynamic_body = true;
        let physics = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        let transform =
            gv_core::scene::SceneTransform { position: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE };
        assert!(session.register_terrain_surface(region, transform));
        session.set_character_input(Vec3::X, true, false, false);
        for _ in 0..30 {
            assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        }
        let mut events = Vec::new();
        session.take_footstep_events(&mut events);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].sound, FootstepSoundId::WetStep);
    }

    #[cfg(feature = "jolt")]
    #[test]
    fn jolt_play_session_moves_and_syncs_capsule_character() {
        let mut player = object("player", Vec3::new(0.0, 0.55, 0.0));
        player.dynamic_body = true;
        let objects = vec![player];
        let box_world = box_world_for_scene(&objects, &[None]).unwrap();
        let native = jolt::world_for_scene(&objects, &[], &[]).unwrap();
        let mut session = PlaySession::new(&objects, box_world, Duration::from_nanos(1_000_000_000 / 128), 4)
            .unwrap()
            .with_jolt_backend(native.physics, native.bodies, native.character_index, native.character_motion)
            .unwrap();
        let mut objects = objects;
        session.set_character_input(Vec3::X, true, false, false);
        assert_eq!(session.tick_fixed(&mut objects, Duration::from_nanos(1_000_000_000 / 128)), TickResult::Complete);
        assert!(objects[0].position.x > 0.02, "{:?}", objects[0].position);
        assert!(objects[0].position.y > 0.4, "{:?}", objects[0].position);
    }

    #[cfg(feature = "jolt")]
    #[test]
    fn jolt_play_session_traverses_walkable_static_mesh_slope() {
        let mut player = object("slope walker", Vec3::new(-3.0, 0.577 + 0.95, 0.0));
        player.size = Vec3::new(0.6, 1.8, 0.6);
        player.dynamic_body = true;
        let objects = vec![player];
        let vertices = [
            Vec3::new(-4.0, 0.0, -3.0),
            Vec3::new(4.0, 4.619, -3.0),
            Vec3::new(4.0, 4.619, 3.0),
            Vec3::new(-4.0, 0.0, 3.0),
        ];
        let indices = [0, 2, 1, 0, 3, 2];
        let box_world = box_world_for_scene(&objects, &[None]).unwrap();
        let native = jolt::world_for_scene(&objects, &vertices, &indices).unwrap();
        let step = Duration::from_nanos(1_000_000_000 / 128);
        let mut session = PlaySession::new(&objects, box_world, step, 4)
            .unwrap()
            .with_jolt_backend(native.physics, native.bodies, native.character_index, native.character_motion)
            .unwrap();
        let mut objects = objects;
        session.set_character_input(Vec3::X, true, false, false);
        for _ in 0..60 {
            assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
        }
        assert!(objects[0].position.x > -1.5, "capsule did not advance up slope: {:?}", objects[0].position);
        assert!(objects[0].position.y > 2.0, "capsule did not gain slope height: {:?}", objects[0].position);
    }

    #[cfg(feature = "jolt")]
    #[test]
    fn jolt_delivery_cargo_prop_follows_the_character_mount() {
        let mut player = object("player", Vec3::new(0.0, 0.55, 0.0));
        player.dynamic_body = true;
        let cargo = object("cargo prop", Vec3::new(0.0, 0.5, 1.0));
        let mut objects = vec![player, cargo];
        let box_world = box_world_for_scene(&objects, &[None, None]).unwrap();
        let native = jolt::world_for_scene(&objects, &[], &[]).unwrap();
        let step = Duration::from_nanos(1_000_000_000 / 128);
        let mut session = PlaySession::new(&objects, box_world, step, 4)
            .unwrap()
            .with_jolt_backend(native.physics, native.bodies, native.character_index, native.character_motion)
            .unwrap();
        session
            .start_delivery(DeliverySettings {
                pickup_position: [0.0, 0.55, 0.0],
                delivery_position: [10.0, 0.55, 0.0],
                pickup_radius_m: 1.0,
                delivery_radius_m: 1.0,
                cargo_mass_kg: 20.0,
                cargo_mount_position: [0.0, 0.8, -0.5],
                cargo_object_name: Some("cargo prop".to_owned()),
                time_limit_ticks: 100,
                time_score_per_tick: 1,
                integrity_score_per_percent: 1,
            })
            .unwrap();
        assert!(session.interact_delivery(objects[0].position).unwrap());
        assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
        assert!((objects[1].position - (objects[0].position + Vec3::new(0.0, 0.8, -0.5))).length() < 1e-4);
    }

    #[cfg(feature = "jolt")]
    #[test]
    fn jolt_character_receives_registered_water_current() {
        use glam::DVec2;
        use gv_terrain::water::{WaterBody, WaterSurface};

        let mut player = object("river walker", Vec3::new(0.0, 0.55, 0.0));
        player.dynamic_body = true;
        let objects = vec![player];
        let box_world = box_world_for_scene(&objects, &[None]).unwrap();
        let native = jolt::world_for_scene(&objects, &[], &[]).unwrap();
        let mut session = PlaySession::new(&objects, box_world, Duration::from_nanos(1_000_000_000 / 128), 4)
            .unwrap()
            .with_jolt_backend(native.physics, native.bodies, native.character_index, native.character_motion)
            .unwrap();
        let water =
            WaterBody::new(DVec2::splat(-10.0), DVec2::splat(10.0), WaterSurface::new(10.0, Vec::new()).unwrap())
                .unwrap();
        assert!(session.register_water_body(water, Vec2::X * 10.0));
        let mut objects = objects;
        for _ in 0..50 {
            assert_eq!(
                session.tick_fixed(&mut objects, Duration::from_nanos(1_000_000_000 / 128)),
                TickResult::Complete
            );
        }
        assert!(session.water_velocity.x > 0.1, "water velocity should build, got {}", session.water_velocity.x);
        assert!(objects[0].position.x > 0.005, "water current should carry the capsule, got {}", objects[0].position.x);
    }

    #[cfg(feature = "jolt")]
    #[test]
    fn jolt_landing_reports_a_fall_impact_to_attached_cargo() {
        let mut player = object("falling carrier", Vec3::new(0.0, 4.0, 0.0));
        player.dynamic_body = true;
        let world = box_world_for_scene(std::slice::from_ref(&player), &[None]).unwrap();
        let native = jolt::world_for_scene(std::slice::from_ref(&player), &[], &[]).unwrap();
        let mut objects = vec![player];
        let mut session = PlaySession::new(&objects, world, Duration::from_nanos(1_000_000_000 / 128), 4)
            .unwrap()
            .with_jolt_backend(native.physics, native.bodies, native.character_index, native.character_motion)
            .unwrap();
        session.set_cargo_load(CargoLoad { mass_kg: 30.0, mount_position: Vec3::ZERO }).unwrap();
        for _ in 0..300 {
            assert_eq!(
                session.tick_fixed(&mut objects, Duration::from_nanos(1_000_000_000 / 128)),
                TickResult::Complete
            );
        }
        assert!(objects[0].position.y < 0.8, "{:?}", objects[0].position);
        assert!(session.cargo_balance().unwrap().cargo_integrity() < 100.0);
    }

    #[test]
    fn fixed_clock_caps_catch_up_and_rejects_body_mismatch() {
        let body = object("static", Vec3::ZERO);
        let physics = box_world_for_scene(std::slice::from_ref(&body), &[None]).unwrap();
        let mut objects = vec![body.clone()];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 2).unwrap();
        let frame = session.advance(&mut objects, Duration::from_millis(55)).unwrap();
        assert_eq!(frame.fixed_steps, 2);
        assert_eq!(frame.dropped_time, Duration::from_millis(30));
        assert!(
            PlaySession::new(&[body], BoxWorld::new(Vec::new(), None).unwrap(), Duration::from_millis(10), 2).is_err()
        );
    }

    #[test]
    fn space_input_is_consumed_by_the_next_fixed_tick() {
        let mut body = object("space", Vec3::ZERO);
        body.script = SceneProgram::Links(
            Script::compile(&[Link {
                event: Event::SpacePressed,
                condition: Default::default(),
                action: Action::Emission(0.7),
            }])
            .unwrap(),
        );
        let physics = box_world_for_scene(std::slice::from_ref(&body), &[None]).unwrap();
        let mut objects = vec![body];
        let mut session = PlaySession::new(&objects, physics, Duration::from_millis(10), 4).unwrap();
        session.advance(&mut objects, Duration::from_millis(10)).unwrap();
        session.queue_space();
        session.advance(&mut objects, Duration::from_millis(10)).unwrap();
        assert_eq!(objects[0].material[3], 0.7);
    }

    #[test]
    fn replaced_scene_identity_fails_before_physics_advances() {
        let body = object("original", Vec3::ZERO);
        let physics = box_world_for_scene(std::slice::from_ref(&body), &[None]).unwrap();
        let mut session = PlaySession::new(std::slice::from_ref(&body), physics, Duration::from_millis(10), 4).unwrap();
        let mut replacement = object("replacement", Vec3::ZERO);
        replacement.dynamic_body = true;
        assert_eq!(
            session.tick_fixed(std::slice::from_mut(&mut replacement), Duration::from_millis(10)),
            TickResult::Failed
        );
        assert_eq!(session.physics().bodies()[0].position, Vec3::ZERO);
    }

    #[test]
    fn invalid_impulse_targets_are_rejected_before_play_starts() {
        let mut body = object("static wall", Vec3::ZERO);
        body.script = SceneProgram::Links(
            Script::compile(&[Link {
                event: Event::Start,
                condition: Default::default(),
                action: Action::Impulse([0., 1., 0.]),
            }])
            .unwrap(),
        );
        let mut mesh = object("dynamic mesh", Vec3::X);
        mesh.dynamic_body = true;
        mesh.mesh = Some("body.obj".into());
        mesh.script = body.script.clone();
        let objects = [body, mesh];
        let world = box_world_for_scene(&objects, &[None, Some(Vec3::ONE)]).unwrap();
        let error = match PlaySession::new(&objects, world, Duration::from_millis(10), 2) {
            Ok(_) => panic!("invalid impulse target unexpectedly started"),
            Err(error) => error,
        };
        assert!(error.contains("static wall"));
        assert!(error.contains("dynamic mesh"));
        assert!(error.contains("dynamic primitive"));
    }

    #[test]
    fn identical_fixed_step_sessions_replay_to_identical_scene_and_physics_state() {
        let mut body = object("replay body", Vec3::new(0., 2., 0.));
        body.dynamic_body = true;
        body.script = SceneProgram::Links(
            Script::compile(&[
                Link { event: Event::Start, condition: Default::default(), action: Action::Impulse([1.25, 4., -0.5]) },
                Link {
                    event: Event::SpacePressed,
                    condition: Default::default(),
                    action: Action::Impulse([-0.5, 1., 0.75]),
                },
            ])
            .unwrap(),
        );
        let mut left_objects = vec![body.clone()];
        let mut right_objects = vec![body];
        let make_session = |objects: &[SceneObject]| {
            let world = box_world_for_scene(objects, &[None]).unwrap();
            PlaySession::new(objects, world, Duration::from_millis(10), 4).unwrap()
        };
        let mut left = make_session(&left_objects);
        let mut right = make_session(&right_objects);

        for step in 0..128 {
            if step == 37 {
                left.queue_space();
                right.queue_space();
            }
            assert_eq!(left.tick_fixed(&mut left_objects, Duration::from_millis(10)), TickResult::Complete);
            assert_eq!(right.tick_fixed(&mut right_objects, Duration::from_millis(10)), TickResult::Complete);
        }
        assert_eq!(left_objects, right_objects);
        assert_eq!(left.physics().snapshot().bodies.len(), right.physics().snapshot().bodies.len());
        for (left_body, right_body) in left.physics().bodies().iter().zip(right.physics().bodies()) {
            assert_eq!(left_body.position, right_body.position);
            assert_eq!(left_body.velocity, right_body.velocity);
        }
    }

    #[test]
    fn breakpoint_node_step_preserves_script_tick_before_physics_and_completes_on_resume() {
        use gv_core::visual_script::graph::{Comparison, Input, Node, Op, Value};

        let mut body = object("debugged", Vec3::ZERO);
        body.script = SceneProgram::Graph(
            gv_core::visual_script::graph::Graph::compile(
                &[Value::Bool(false)],
                &[
                    Node {
                        event: Event::Start,
                        op: Op::Set { slot: 0, value: Input::Literal(Value::Bool(true)), next: Some(1) },
                    },
                    Node {
                        event: Event::Start,
                        op: Op::Branch {
                            left: Input::Variable(0),
                            compare: Comparison::Equal,
                            right: Input::Literal(Value::Bool(true)),
                            yes: Some(2),
                            no: Some(3),
                        },
                    },
                    Node {
                        event: Event::Start,
                        op: Op::Act { condition: Default::default(), action: Action::Emission(0.75), next: None },
                    },
                    Node {
                        event: Event::Start,
                        op: Op::Act { condition: Default::default(), action: Action::Emission(0.25), next: None },
                    },
                ],
            )
            .unwrap(),
        );
        let world = box_world_for_scene(std::slice::from_ref(&body), &[None]).unwrap();
        let mut objects = vec![body];
        let mut session = PlaySession::new(&objects, world, Duration::from_millis(10), 4).unwrap();
        session.set_breakpoint(0, 1, true);
        assert!(session.has_breakpoint(0, 1));

        assert_eq!(
            session.tick_fixed(&mut objects, Duration::from_millis(10)),
            TickResult::PausedAt { object: 0, node: 1 }
        );
        assert_eq!(session.paused_at(), Some((0, 1)));
        assert_eq!(session.physics().bodies()[0].position, Vec3::ZERO);
        session.step_one_node();
        assert!(session.take_node_step_request());
        assert!(!session.take_node_step_request());
        assert_eq!(
            session.tick_fixed(&mut objects, Duration::from_millis(10)),
            TickResult::PausedAt { object: 0, node: 2 }
        );
        assert_eq!(session.node_hits(0, 1), Some(1));

        session.continue_from_breakpoint();
        assert_eq!(session.paused_at(), None);
        assert_eq!(session.tick_fixed(&mut objects, Duration::from_millis(10)), TickResult::Complete);
        assert_eq!(objects[0].material[3], 0.75);
        assert_eq!(session.node_hits(0, 2), Some(1));
    }
}
