use glam::Vec3;
pub mod action_state;
pub mod animation_lod;
pub mod camera;
pub mod camera_director;
pub mod camera_rail;
pub mod cargo_balance;
#[cfg(feature = "jolt")]
pub mod character_physics;
pub mod delivery_loop;
#[cfg(feature = "streamed-collision")]
pub mod grounded_locomotion;
pub mod locomotion;
pub mod mesh_character;
pub mod motion_matching;
pub mod range;
pub mod root_motion;
#[cfg(feature = "streamed-collision")]
pub mod streamed_character;
pub mod surface_interaction;
pub mod water_interaction;

/// Input for one fixed simulation step. Missing entities receive neutral input.
pub struct CharacterFrame {
    pub dt: f32,
    pub inputs: std::collections::HashMap<gv_ecs::Entity, MovementInput>,
}

/// Fixed-step action input for characters. Edge events are consumed after
/// a successful simulation step while held actions remain available.
pub struct CharacterActions {
    pub dt: f32,
    pub frames: std::collections::HashMap<gv_ecs::Entity, action_state::ActionFrame>,
}

pub fn register_action_character_system(schedule: &mut gv_ecs::schedule::Schedule) -> bool {
    schedule.add("character movement", |world, _| {
        let mut actions = world.remove_resource::<CharacterActions>().ok_or("missing character actions")?;
        let valid = step_characters(world, actions.dt, |entity| {
            actions
                .frames
                .get(&entity)
                .map_or(MovementInput { wish_direction: Vec3::ZERO, jump: false }, |f| f.movement())
        });
        if valid {
            for frame in actions.frames.values_mut() {
                frame.pressed.clear();
                frame.released.clear();
            }
        }
        world.insert_resource(actions);
        if valid {
            Ok(())
        } else {
            Err("invalid character time step".into())
        }
    })
}

/// Register movement in an ECS schedule. The frame resource is retained for inspection.
pub fn register_character_system(schedule: &mut gv_ecs::schedule::Schedule) -> bool {
    schedule.add("character movement", |world, _| {
        let frame = world.remove_resource::<CharacterFrame>().ok_or("missing character frame")?;
        let valid = step_characters(world, frame.dt, |entity| {
            frame.inputs.get(&entity).copied().unwrap_or(MovementInput { wish_direction: Vec3::ZERO, jump: false })
        });
        world.insert_resource(frame);
        if valid {
            Ok(())
        } else {
            Err("invalid character time step".into())
        }
    })
}
use serde::{Deserialize, Serialize};

pub mod character_controller;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Action {
    MoveForward,
    MoveBack,
    MoveLeft,
    MoveRight,
    Jump,
    Fire,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct InputMap {
    bindings: Vec<(String, Action)>,
}

impl InputMap {
    pub fn bind(&mut self, physical: impl Into<String>, action: Action) {
        self.bindings.push((physical.into(), action));
    }
    pub fn action_for(&self, physical: &str) -> Option<Action> {
        self.bindings.iter().find(|(key, _)| key == physical).map(|(_, action)| *action)
    }

    /// Replace a physical binding, removing any duplicate entries for that key.
    /// Returns the previously effective action, if any.
    pub fn rebind(&mut self, physical: impl Into<String>, action: Action) -> Option<Action> {
        let physical = physical.into();
        let previous = self.unbind(&physical);
        self.bindings.push((physical, action));
        previous
    }

    /// Remove all bindings for a physical key and return the effective action.
    pub fn unbind(&mut self, physical: &str) -> Option<Action> {
        let previous = self.action_for(physical);
        self.bindings.retain(|(key, _)| key != physical);
        previous
    }
}

#[cfg(test)]
mod input_map_tests {
    use super::*;

    #[test]
    fn rebinding_replaces_all_duplicates() {
        let mut map = InputMap::default();
        map.bind("Space", Action::Jump);
        map.bind("Space", Action::Fire);
        map.bind("W", Action::MoveForward);
        assert_eq!(map.rebind("Space", Action::Fire), Some(Action::Jump));
        assert_eq!(map.action_for("Space"), Some(Action::Fire));
        assert_eq!(map.unbind("Space"), Some(Action::Fire));
        assert_eq!(map.action_for("Space"), None);
        assert_eq!(map.action_for("W"), Some(Action::MoveForward));
        assert_eq!(map.unbind("missing"), None);
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MovementInput {
    pub wish_direction: Vec3,
    pub jump: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CharacterMotor {
    pub position: Vec3,
    pub velocity: Vec3,
    pub speed: f32,
    pub jump_speed: f32,
    pub grounded: bool,
}

/// Rebase root transforms and their character motor positions together.
/// Physics and other local caches still need the same shift at the frame boundary.
pub fn rebase_character_origins(
    origin: &mut gv_core::world_origin::WorldOrigin,
    world: &mut gv_ecs::World,
    plan: gv_core::world_origin::OriginRebase,
) -> bool {
    if !can_rebase_character_origins(origin, world, plan) {
        return false;
    }
    let shift = plan.local_shift();
    #[cfg(feature = "streamed-collision")]
    if world
        .components::<grounded_locomotion::CharacterGrounding>()
        .any(|(_, grounding)| !grounding.legs.can_shift_origin(shift))
    {
        return false;
    }
    if !origin.rebase_transforms(world, plan) {
        return false;
    }
    for (_, motor) in world.components_mut::<CharacterMotor>() {
        motor.position += shift;
    }
    #[cfg(feature = "streamed-collision")]
    for (_, grounding) in world.components_mut::<grounded_locomotion::CharacterGrounding>() {
        // All contacts were validated before committing the origin.
        let _ = grounding.shift_origin(shift);
    }

    true
}

fn can_rebase_character_origins(
    origin: &gv_core::world_origin::WorldOrigin,
    world: &gv_ecs::World,
    plan: gv_core::world_origin::OriginRebase,
) -> bool {
    let shift = plan.local_shift();
    for (entity, motor) in world.components::<CharacterMotor>() {
        if world.get::<gv_ecs::Transform>(entity).is_none()
            || world.get::<gv_ecs::hierarchy::Parent>(entity).is_some()
            || !(motor.position + shift).is_finite()
        {
            return false;
        }
    }
    origin.can_rebase_transforms(world, plan)
}

impl CharacterMotor {
    /// Integrate input and gravity without assuming a ground plane.
    pub fn proposed_step(&self, input: MovementInput, dt: f32) -> Option<Self> {
        if !dt.is_finite()
            || dt < 0.
            || !input.wish_direction.is_finite()
            || !self.position.is_finite()
            || !self.velocity.is_finite()
            || !self.speed.is_finite()
            || self.speed < 0.
            || !self.jump_speed.is_finite()
            || self.jump_speed < 0.
        {
            return None;
        }
        let mut next = *self;
        let direction = input.wish_direction.as_dvec3().clamp_length_max(1.).as_vec3();
        next.velocity.x = direction.x * self.speed;
        next.velocity.z = direction.z * self.speed;
        if self.grounded && input.jump {
            next.velocity.y = self.jump_speed;
            next.grounded = false;
        }
        next.velocity.y -= 9.81 * dt;
        next.position += next.velocity * dt;
        (next.position.is_finite() && next.velocity.is_finite()).then_some(next)
    }

    pub fn step(&mut self, input: MovementInput, dt: f32) {
        if let Some(mut next) = self.proposed_step(input, dt) {
            if next.position.y <= 0.0 {
                next.position.y = 0.0;
                next.velocity.y = 0.0;
                next.grounded = true;
            }
            *self = next;
        }
    }
}

/// Integrate motors and resolve each proposed movement against a caller's world.
/// The resolver returns the accepted center and grounded state. Failed or invalid
/// resolutions leave that entity unchanged. Transform rotation and scale are retained.
pub fn step_characters_with_resolver(
    world: &mut gv_ecs::World,
    dt: f32,
    mut input: impl FnMut(gv_ecs::Entity) -> MovementInput,
    mut resolve: impl FnMut(gv_ecs::Entity, Vec3, Vec3) -> Option<(Vec3, bool)>,
) -> bool {
    if !dt.is_finite() || dt < 0. {
        return false;
    }
    world.for_each_pair_mut::<CharacterMotor, gv_ecs::Transform>(|entity, motor, transform| {
        let Some(mut next) = motor.proposed_step(input(entity), dt) else { return };
        let Some((position, grounded)) = resolve(entity, motor.position, next.position) else { return };
        if !position.is_finite() {
            return;
        }
        let descending = next.velocity.y <= 0.;
        if dt > 0. {
            let actual = (position - motor.position) / dt;
            if !actual.is_finite() {
                return;
            }
            for axis in 0..3 {
                if (position[axis] - next.position[axis]).abs() > 0.0001 {
                    next.velocity[axis] = actual[axis];
                }
            }
        }
        if grounded && descending {
            next.velocity.y = 0.;
        }
        next.position = position;
        next.grounded = grounded;
        *motor = next;
        transform.translation = position;
    })
}

/// Step matching motors and transforms, preserving rotation and scale.
/// Invalid time steps leave the world unchanged.
pub fn step_characters(
    world: &mut gv_ecs::World,
    dt: f32,
    mut input: impl FnMut(gv_ecs::Entity) -> MovementInput,
) -> bool {
    if !dt.is_finite() || dt < 0.0 {
        return false;
    }
    world.for_each_pair_mut::<CharacterMotor, gv_ecs::Transform>(|entity, motor, transform| {
        motor.step(input(entity), dt);
        transform.translation = motor.position;
    })
}

#[cfg(test)]
mod motor_system_tests {
    use super::*;

    #[test]
    fn origin_rebase_keeps_motor_and_transform_in_sync() {
        let mut origin = gv_core::world_origin::WorldOrigin::new(10., 20.).unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        let position = Vec3::new(25., 2., 0.);
        world.insert(entity, CharacterMotor { position, velocity: Vec3::X, speed: 4., jump_speed: 5., grounded: true });
        world.insert(entity, gv_ecs::Transform { translation: position, ..Default::default() });
        let plan = origin.plan_rebase(position.as_dvec3()).unwrap();
        assert!(rebase_character_origins(&mut origin, &mut world, plan));
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        let transform = world.get::<gv_ecs::Transform>(entity).unwrap();
        assert_eq!(motor.position, transform.translation);
        assert_eq!(origin.to_world(motor.position), Some(position.as_dvec3()));
        assert_eq!(motor.velocity, Vec3::X);
        assert!(!rebase_character_origins(&mut origin, &mut world, plan));
    }

    #[test]
    fn motor_normalizes_large_inputs_and_rejects_invalid_steps_atomically() {
        let mut motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 4., jump_speed: 5., grounded: true };
        let input = MovementInput { wish_direction: Vec3::new(f32::MAX, 0., f32::MAX), jump: false };
        motor.step(input, 0.5);
        assert!((motor.position.x - 2_f32.sqrt()).abs() < 1e-5);
        assert_eq!(motor.position.x, motor.position.z);
        let previous = motor;
        motor.step(input, f32::MAX);
        assert_eq!(motor.position, previous.position);
        assert_eq!(motor.velocity, previous.velocity);
        motor.speed = -1.;
        motor.step(input, 1.);
        assert_eq!(motor.position, previous.position);
    }

    #[test]
    fn resolver_controls_ground_and_rejects_invalid_results() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        let motor = CharacterMotor {
            position: Vec3::new(0., -10., 0.),
            velocity: Vec3::ZERO,
            speed: 4.,
            jump_speed: 5.,
            grounded: false,
        };
        world.insert(entity, motor);
        world.insert(entity, gv_ecs::Transform::default());
        let input = |_| MovementInput { wish_direction: Vec3::X, jump: false };
        assert!(step_characters_with_resolver(&mut world, 0.5, input, |_, _, _| Some((Vec3::NAN, false))));
        assert_eq!(world.get::<CharacterMotor>(entity).unwrap().position, motor.position);
        assert!(step_characters_with_resolver(&mut world, 0.5, input, |_, _, proposed| Some((proposed, false))));
        let result = world.get::<CharacterMotor>(entity).unwrap();
        assert!(result.position.y < -10. && !result.grounded);
        assert_eq!(result.position.x, 2.);
        assert!(!step_characters_with_resolver(&mut world, f32::NAN, input, |_, _, _| None));
    }

    #[test]
    fn recorded_actions_replay_to_same_character_state() {
        use action_state::{ActionFrame, ActionRecording};
        let mut recording = ActionRecording::default();
        for tick in 0..20 {
            recording
                .record(
                    tick,
                    ActionFrame {
                        held: vec![Action::MoveForward],
                        pressed: if tick == 0 { vec![Action::Jump] } else { vec![] },
                        released: vec![],
                    },
                )
                .unwrap();
        }
        let restored = ActionRecording::from_json(&recording.to_json().unwrap()).unwrap();
        let simulate = |recording: &ActionRecording| {
            let mut world = gv_ecs::World::new();
            let entity = world.spawn();
            world.insert(
                entity,
                CharacterMotor {
                    position: Vec3::ZERO,
                    velocity: Vec3::ZERO,
                    speed: 4.,
                    jump_speed: 5.,
                    grounded: true,
                },
            );
            world.insert(entity, gv_ecs::Transform::default());
            world.insert_resource(CharacterActions { dt: 1. / 128., frames: Default::default() });
            let mut schedule = gv_ecs::schedule::Schedule::default();
            register_action_character_system(&mut schedule);
            for tick in 0..recording.len() {
                world
                    .resource_mut::<CharacterActions>()
                    .unwrap()
                    .frames
                    .insert(entity, recording.frame(tick as u64).unwrap().clone());
                schedule.run(&mut world).unwrap();
            }
            let motor = world.get::<CharacterMotor>(entity).unwrap();
            (motor.position, motor.velocity, motor.grounded)
        };
        assert_eq!(simulate(&recording), simulate(&restored));
    }

    #[test]
    fn engine_and_character_restore_replay_the_same_ticks() {
        use action_state::{ActionRecording, ActionReplay};
        use std::time::Duration;
        let mut recording = ActionRecording::default();
        for tick in 0..8 {
            recording
                .record(
                    tick,
                    action_state::ActionFrame {
                        held: vec![if tick < 4 { Action::MoveForward } else { Action::MoveRight }],
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        let mut replay = ActionReplay::new(&recording);
        let mut app = gv_core::EngineApp::new(Duration::from_millis(10));
        app.start().unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 4., jump_speed: 5., grounded: false },
        );
        world.insert(entity, gv_ecs::Transform::default());
        let advance = |app: &mut gv_core::EngineApp, world: &mut gv_ecs::World, replay: &mut ActionReplay<'_>| {
            let mut ticks = Vec::new();
            app.tick_with_fixed(Duration::from_millis(10), |time| {
                replay
                    .step(|tick, frame| {
                        assert_eq!(tick + 1, time.simulation_tick);
                        assert!(step_characters(world, time.fixed_delta.as_secs_f32(), |_| frame.movement()));
                        ticks.push(time.simulation_tick);
                        Ok::<_, ()>(())
                    })
                    .unwrap()
                    .expect("recorded tick");
                Ok(())
            })
            .unwrap();
            ticks
        };
        for _ in 0..3 {
            advance(&mut app, &mut world, &mut replay);
        }
        let mut history = gv_core::rollback::RollbackHistory::new(4).unwrap();
        let snapshot = (
            app.timing_state(),
            *world.get::<CharacterMotor>(entity).unwrap(),
            *world.get::<gv_ecs::Transform>(entity).unwrap(),
            replay.next_tick(),
        );
        history.record(snapshot.0.simulation_tick, snapshot).unwrap();
        let mut motors = gv_core::rollback::RollbackHistory::new(2).unwrap();
        motors.record(snapshot.0.simulation_tick, snapshot.1).unwrap();
        let first: Vec<_> = (0..5).flat_map(|_| advance(&mut app, &mut world, &mut replay)).collect();
        let final_motor = *world.get::<CharacterMotor>(entity).unwrap();
        let replayed_motor = motors
            .replay_to(8, 5, |motor, tick| {
                let frame = recording.frame(tick - 1).ok_or("missing input")?;
                motor.step(frame.movement(), 0.01);
                Ok::<_, &str>(())
            })
            .unwrap();
        assert_eq!(replayed_motor.position, final_motor.position);
        assert_eq!(replayed_motor.velocity, final_motor.velocity);
        history
            .record(
                app.timing_state().simulation_tick,
                (app.timing_state(), final_motor, *world.get::<gv_ecs::Transform>(entity).unwrap(), replay.next_tick()),
            )
            .unwrap();
        let (timing, motor, transform, next_tick) = *history.get(3).unwrap();
        app.restore_timing(timing).unwrap();
        *world.get_mut::<CharacterMotor>(entity).unwrap() = motor;
        *world.get_mut::<gv_ecs::Transform>(entity).unwrap() = transform;
        replay.seek(next_tick).unwrap();
        history.discard_after(timing.simulation_tick);
        assert_eq!(history.bounds(), Some((3, 3)));
        let second: Vec<_> = (0..5).flat_map(|_| advance(&mut app, &mut world, &mut replay)).collect();
        let replayed = world.get::<CharacterMotor>(entity).unwrap();
        assert_eq!(first, second);
        assert_eq!(final_motor.position, replayed.position);
        assert_eq!(final_motor.velocity, replayed.velocity);
        assert_eq!(final_motor.grounded, replayed.grounded);
    }

    #[test]
    fn scheduled_actions_consume_edges_once() {
        use action_state::ActionFrame;
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 4., jump_speed: 5., grounded: true },
        );
        world.insert(entity, gv_ecs::Transform::default());
        world.insert_resource(CharacterActions {
            dt: 0.01,
            frames: [(
                entity,
                ActionFrame { held: vec![Action::MoveRight], pressed: vec![Action::Jump], released: vec![] },
            )]
            .into_iter()
            .collect(),
        });
        let mut schedule = gv_ecs::schedule::Schedule::default();
        assert!(register_action_character_system(&mut schedule));
        schedule.run(&mut world).unwrap();
        let actions = world.resource::<CharacterActions>().unwrap();
        assert!(actions.frames[&entity].pressed.is_empty());
        assert_eq!(actions.frames[&entity].held, vec![Action::MoveRight]);
        schedule.run(&mut world).unwrap();
        assert!(world.get::<CharacterMotor>(entity).unwrap().position.x > 0.);
    }

    #[test]
    fn scheduled_character_movement_uses_frame_resource() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 4., jump_speed: 5., grounded: true },
        );
        world.insert(entity, gv_ecs::Transform::default());
        world.insert_resource(CharacterFrame {
            dt: 0.5,
            inputs: [(entity, MovementInput { wish_direction: Vec3::X, jump: false })].into_iter().collect(),
        });
        let mut schedule = gv_ecs::schedule::Schedule::default();
        assert!(register_character_system(&mut schedule));
        schedule.run(&mut world).unwrap();
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation.x, 2.);
        assert!(world.resource::<CharacterFrame>().is_some());
    }

    #[test]
    fn invalid_input_does_not_corrupt_motor() {
        let mut motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 4., jump_speed: 5., grounded: true };
        motor.step(MovementInput { wish_direction: Vec3::splat(f32::NAN), jump: true }, 0.1);
        assert_eq!(motor.position, Vec3::ZERO);
        assert!(motor.grounded);
        motor.step(MovementInput { wish_direction: Vec3::X, jump: true }, f32::INFINITY);
        assert_eq!(motor.velocity, Vec3::ZERO);
    }

    #[test]
    fn steps_only_entities_with_both_components() {
        let mut world = gv_ecs::World::new();
        let e = world.spawn();
        let motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 4., jump_speed: 5., grounded: true };
        world.insert(e, motor);
        world.insert(e, gv_ecs::Transform::default());
        let other = world.spawn();
        world.insert(other, motor);
        let input = |_| MovementInput { wish_direction: Vec3::X, jump: false };
        assert!(!step_characters(&mut world, f32::NAN, input));
        assert!(step_characters(&mut world, 0.5, input));
        assert_eq!(world.get::<gv_ecs::Transform>(e).unwrap().translation.x, 2.);
        assert_eq!(world.get::<CharacterMotor>(other).unwrap().position, Vec3::ZERO);
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Health {
    pub current: i32,
    pub maximum: i32,
}

impl Health {
    pub fn apply_damage(&mut self, amount: i32) {
        self.current = self.current.saturating_sub(amount.max(0)).max(0);
    }
    pub fn alive(&self) -> bool {
        self.current > 0
    }
}

#[cfg(test)]
mod health_tests {
    use super::*;

    #[test]
    fn damage_handles_extreme_values() {
        let mut health = Health { current: i32::MIN, maximum: 100 };
        health.apply_damage(i32::MAX);
        assert_eq!(health.current, 0);
        health.current = 100;
        health.apply_damage(i32::MIN);
        assert_eq!(health.current, 100);
        health.apply_damage(i32::MAX);
        assert!(!health.alive());
    }
}
