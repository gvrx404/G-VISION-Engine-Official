use glam::{Quat, Vec2, Vec3};
use gv_core::scene::{apply_scene_world_poses, scene_world_transforms, SceneObject};
use gv_gameplay::character_controller::{CharacterController, CharacterControllerInput};
use gv_jolt::{character_motion::CapsuleMotion, Physics, RigidBody};
use std::time::Duration;

/// Native Jolt state owned by a shared PlaySession.
pub struct JoltSession {
    physics: Physics,
    bodies: Vec<Option<RigidBody>>,
    character_index: Option<usize>,
    character_body: Option<RigidBody>,
    character_motor: Option<gv_gameplay::CharacterMotor>,
    motion: CapsuleMotion,
    controller: CharacterController,
    fall_impact: Option<f32>,
    current_displacement: Vec2,
}

pub struct SceneJoltWorld {
    pub physics: Physics,
    pub bodies: Vec<Option<RigidBody>>,
    pub character_index: Option<usize>,
    pub character_motion: CapsuleMotion,
}

impl JoltSession {
    pub fn new(
        physics: Physics,
        bodies: Vec<Option<RigidBody>>,
        character_index: Option<usize>,
        motion: CapsuleMotion,
        controller: CharacterController,
        object_ids: &[uuid::Uuid],
    ) -> Result<Self, String> {
        if bodies.len() != object_ids.len() {
            return Err("Jolt body mapping does not match the scene".into());
        }
        let (character_body, character_motor) = if let Some(index) = character_index {
            let body = bodies.get(index).copied().flatten().ok_or("Jolt character body is missing")?;
            let position = physics.position(body).ok_or("Jolt character body is invalid")?;
            (
                Some(body),
                Some(gv_gameplay::CharacterMotor {
                    position,
                    velocity: Vec3::ZERO,
                    speed: 0.0,
                    jump_speed: 0.0,
                    grounded: false,
                }),
            )
        } else {
            (None, None)
        };
        let mut motion = motion;
        motion.min_ground_normal_y = controller.settings().minimum_ground_normal_y();
        Ok(Self {
            physics,
            bodies,
            character_index,
            character_body,
            character_motor,
            motion,
            controller,
            fall_impact: None,
            current_displacement: Vec2::ZERO,
        })
    }

    pub fn apply_impulse(&mut self, index: usize, impulse: Vec3, _dt: Duration) -> bool {
        let Some(body) = self.bodies.get(index).copied().flatten() else { return false };
        let Some((velocity, _)) = self.physics.velocities(body) else { return false };
        self.physics.set_linear_velocity(body, velocity + impulse)
    }

    pub fn step(
        &mut self,
        objects: &mut [SceneObject],
        input: CharacterControllerInput,
        speed_scale: f32,
        current_velocity: Vec2,
        dt: Duration,
    ) -> bool {
        self.fall_impact = None;
        if objects.len() != self.bodies.len() {
            return false;
        }
        let seconds = dt.as_secs_f32();
        let Some(hz) = (seconds.is_finite() && seconds > 0.0).then(|| (1.0 / seconds).round() as u32) else {
            return false;
        };
        if !(30..=240).contains(&hz) || (1.0 / hz as f32 - seconds).abs() > 0.00001 {
            return false;
        }
        if let (Some(index), Some(body), Some(motor)) =
            (self.character_index, self.character_body, self.character_motor.as_mut())
        {
            let Some(proposed) = self.controller.proposed_step_with_speed_scale(motor, input, seconds, speed_scale)
            else {
                return false;
            };
            if !current_velocity.is_finite() {
                return false;
            }
            if current_velocity == Vec2::ZERO {
                self.current_displacement = Vec2::ZERO;
            } else {
                self.current_displacement += current_velocity * seconds;
            }
            let current_delta = self.current_displacement;
            let delta = proposed.position - motor.position + Vec3::new(current_delta.x, 0.0, current_delta.y);
            let stepped = if delta.y <= 0.0 {
                self.motion
                    .move_with_step(
                        &self.physics,
                        motor.position,
                        Vec3::new(delta.x, 0.0, delta.z),
                        self.controller.settings().step_height,
                        Some(body),
                    )
                    .ok()
            } else {
                self.motion
                    .move_and_slide(&self.physics, motor.position, Vec3::new(delta.x, 0.0, delta.z), Some(body))
                    .ok()
            };
            let Some(stepped) = stepped else { return false };
            if Vec2::new(stepped.position.x - motor.position.x, stepped.position.z - motor.position.z).length_squared()
                > 0.0
            {
                self.current_displacement = Vec2::ZERO;
            }
            let vertical = if delta.y <= 0.0 {
                let probe_distance = (-delta.y).max(self.motion.skin * 3.0);
                if let Some(contact) =
                    self.motion.ground_probe(&self.physics, stepped.position, probe_distance, Some(body)).ok().flatten()
                {
                    let travel =
                        (contact.fraction - self.motion.skin / probe_distance).clamp(0.0, 1.0) * probe_distance;
                    gv_jolt::character_motion::MotionResult {
                        position: stepped.position - Vec3::Y * travel,
                        grounded: true,
                        last_contact: Some(contact),
                    }
                } else {
                    let Some(result) =
                        self.motion.move_and_slide(&self.physics, stepped.position, Vec3::Y * delta.y, Some(body)).ok()
                    else {
                        return false;
                    };
                    result
                }
            } else {
                let Some(result) =
                    self.motion.move_and_slide(&self.physics, stepped.position, Vec3::Y * delta.y, Some(body)).ok()
                else {
                    return false;
                };
                result
            };
            let grounded = delta.y <= 0.0
                && self
                    .motion
                    .ground_probe(&self.physics, vertical.position, self.motion.skin * 3.0, Some(body))
                    .ok()
                    .flatten()
                    .is_some();
            let fall_impact =
                (grounded && !motor.grounded && proposed.velocity.y < 0.0).then_some(-proposed.velocity.y);
            let rotation =
                scene_world_transforms(objects).and_then(|transforms| transforms.get(index).map(|t| t.rotation));
            let Some(rotation) = rotation else { return false };
            if !self.physics.move_kinematic(body, vertical.position, rotation, seconds) {
                return false;
            }
            motor.position = vertical.position;
            motor.velocity = proposed.velocity + Vec3::new(current_velocity.x, 0.0, current_velocity.y);
            motor.grounded = grounded;
            self.fall_impact = fall_impact;
        }
        if !self.physics.step(hz) {
            return false;
        }
        let Some(current) = scene_world_transforms(objects) else { return false };
        let mut positions = Vec::with_capacity(objects.len());
        let mut rotations = Vec::with_capacity(objects.len());
        for (index, transform) in current.iter().enumerate() {
            let pose = self.bodies[index]
                .and_then(|body| self.physics.position(body).zip(self.physics.rotation(body)))
                .unwrap_or((transform.position, transform.rotation));
            positions.push(pose.0);
            rotations.push(pose.1);
        }
        apply_scene_world_poses(objects, &positions, &rotations)
    }

    pub fn physics(&self) -> &Physics {
        &self.physics
    }

    pub fn take_fall_impact(&mut self) -> Option<f32> {
        self.fall_impact.take()
    }

    pub fn character_grounded(&self) -> bool {
        self.character_motor.as_ref().is_some_and(|motor| motor.grounded)
    }
}

/// Build a Jolt world from scene boxes and an optional already transformed mesh batch.
pub fn world_for_scene(
    objects: &[SceneObject],
    mesh_vertices: &[Vec3],
    mesh_indices: &[u32],
) -> Result<SceneJoltWorld, String> {
    let transforms = scene_world_transforms(objects).ok_or("Scene hierarchy is invalid")?;
    let mut physics = Physics::new().ok_or("Could not create Jolt world")?;
    if !objects.iter().any(SceneObject::is_terrain) {
        physics
            .add_box(Vec3::new(0.0, -1.0, 0.0), Vec3::new(100.0, 1.0, 100.0), false)
            .ok_or("Could not create default ground")?;
    }
    if !mesh_vertices.is_empty() {
        physics
            .add_static_mesh(Vec3::ZERO, Quat::IDENTITY, mesh_vertices, mesh_indices)
            .ok_or("Could not create project mesh collision body")?;
    }
    let character_index =
        objects.iter().position(|object| object.dynamic_body && object.mesh.is_none() && !object.script.uses_impulse());
    let mut bodies = Vec::with_capacity(objects.len());
    let mut motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
    for (index, (object, transform)) in objects.iter().zip(transforms).enumerate() {
        if object.mesh.is_some() {
            bodies.push(None);
            continue;
        }
        let half = transform.scale * 0.5;
        let body = if character_index == Some(index) {
            motion.radius = half.x.min(half.z).max(0.05);
            motion.half_height = (half.y - motion.radius).max(0.05);
            physics.add_kinematic_box(transform.position, half, transform.rotation)
        } else {
            physics.add_rotated_box(transform.position, half, transform.rotation, object.dynamic_body)
        }
        .ok_or_else(|| format!("Could not create Jolt body for {}", object.name))?;
        bodies.push(Some(body));
    }
    Ok(SceneJoltWorld { physics, bodies, character_index, character_motion: motion })
}
