//! Collision-aware ECS character movement using Jolt's local physics frame.
use crate::{
    character_controller::{step_characters_with_controller, CharacterController, CharacterControllerInput},
    step_characters_with_resolver, MovementInput,
};
use glam::Vec3;
use gv_jolt::{
    character_motion::{CapsuleMotion, PlatformAnchor},
    Physics, RigidBody,
};
use std::collections::HashMap;

/// Support poses captured before the physics world advances.
#[derive(Default)]
pub struct CharacterSupports {
    anchors: HashMap<gv_ecs::Entity, PlatformAnchor>,
}

impl CharacterSupports {
    /// Replace the captured supports for this step. Call before stepping physics.
    pub fn capture(
        &mut self,
        world: &gv_ecs::World,
        physics: &Physics,
        motion: &CapsuleMotion,
        mut body: impl FnMut(gv_ecs::Entity) -> Option<RigidBody>,
    ) {
        self.anchors.clear();
        for (entity, motor) in world.components::<crate::CharacterMotor>() {
            if !motor.grounded {
                continue;
            }
            if let Ok(Some(anchor)) = motion.platform_anchor(physics, motor.position, motion.skin * 3., body(entity)) {
                self.anchors.insert(entity, anchor);
            }
        }
    }
}

/// Apply captured platform motion, bounded overlap recovery, step climbing and
/// sliding before updating ECS motors. Call after the matching physics step.
#[allow(clippy::too_many_arguments)]
pub fn step_characters_jolt_with_supports(
    world: &mut gv_ecs::World,
    physics: &Physics,
    motion: &CapsuleMotion,
    supports: &mut CharacterSupports,
    dt: f32,
    max_step: f32,
    max_recovery: f32,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
    mut body: impl FnMut(gv_ecs::Entity) -> Option<RigidBody>,
) -> bool {
    if !dt.is_finite() || dt < 0. || !(0.001..=2.).contains(&max_step) || !(0.001..=10.).contains(&max_recovery) {
        return false;
    }
    let valid = step_characters_with_resolver(world, dt, input, |entity, from, proposed| {
        let ignored = body(entity);
        let delta = proposed - from;
        let carried = match supports.anchors.remove(&entity) {
            Some(anchor) => motion.carry_with_platform(physics, anchor, from, ignored).ok()?.position,
            None => from,
        };
        let recovery = motion.recover_penetration(physics, carried, max_recovery, ignored).ok()?;
        if !recovery.resolved {
            return None;
        }
        let horizontal = glam::Vec3::new(delta.x, 0., delta.z);
        let stepped = if delta.y <= 0. {
            motion.move_with_step(physics, recovery.position, horizontal, max_step, ignored).ok()?
        } else {
            motion.move_and_slide(physics, recovery.position, horizontal, ignored).ok()?
        };
        let vertical = motion.move_and_slide(physics, stepped.position, glam::Vec3::Y * delta.y, ignored).ok()?;
        let grounded =
            delta.y <= 0. && motion.ground_probe(physics, vertical.position, motion.skin * 3., ignored).ok()?.is_some();
        Some((vertical.position, grounded))
    });
    supports.anchors.clear();
    valid
}

/// Step controller-driven ECS characters through walkable capsule sweeps.
/// Controller data supplies the slope threshold and maximum step height.
#[allow(clippy::too_many_arguments)]
pub fn step_characters_jolt_with_controller(
    world: &mut gv_ecs::World,
    physics: &Physics,
    motion: &CapsuleMotion,
    controller: CharacterController,
    dt: f32,
    max_recovery: f32,
    input: impl FnMut(gv_ecs::Entity) -> CharacterControllerInput,
    mut body: impl FnMut(gv_ecs::Entity) -> Option<RigidBody>,
) -> bool {
    if !max_recovery.is_finite() || !(0.001..=10.0).contains(&max_recovery) {
        return false;
    }
    let settings = controller.settings();
    let mut motion = *motion;
    motion.min_ground_normal_y = settings.minimum_ground_normal_y();
    step_characters_with_controller(world, controller, dt, input, |entity, from, proposed| {
        let ignored = body(entity);
        let recovery = motion.recover_penetration(physics, from, max_recovery, ignored).ok()?;
        if !recovery.resolved {
            return None;
        }
        let delta = proposed - from;
        let horizontal = Vec3::new(delta.x, 0.0, delta.z);
        let stepped = if delta.y <= 0.0 {
            motion.move_with_step(physics, recovery.position, horizontal, settings.step_height, ignored).ok()?
        } else {
            motion.move_and_slide(physics, recovery.position, horizontal, ignored).ok()?
        };
        let vertical = motion.move_and_slide(physics, stepped.position, Vec3::Y * delta.y, ignored).ok()?;
        let grounded = delta.y <= 0.0
            && motion.ground_probe(physics, vertical.position, motion.skin * 3.0, ignored).ok()?.is_some();
        Some((vertical.position, grounded))
    })
}

/// Step ECS motors using capsule sweeps and a ground probe. Motor positions
/// represent capsule centers in the same local frame as the physics world.
/// A failed query leaves the affected entity unchanged.
pub fn step_characters_jolt(
    world: &mut gv_ecs::World,
    physics: &Physics,
    motion: &CapsuleMotion,
    dt: f32,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
    mut body: impl FnMut(gv_ecs::Entity) -> Option<RigidBody>,
) -> bool {
    step_characters_with_resolver(world, dt, input, |entity, from, proposed| {
        let ignored = body(entity);
        let result = motion.move_and_slide(physics, from, proposed - from, ignored).ok()?;
        let grounded = if proposed.y <= from.y {
            motion.ground_probe(physics, result.position, motion.skin * 3., ignored).ok()?.is_some()
        } else {
            false
        };
        Some((result.position, grounded))
    })
}

/// Apply an animation delta using capsule sweeps in the physics frame.
/// Failed queries or unresolved penetration leave the entity unchanged.
#[allow(clippy::too_many_arguments)]
pub fn apply_root_motion_jolt(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    physics: &Physics,
    motion: &CapsuleMotion,
    delta: gv_animation::RootMotion,
    max_recovery: f32,
    ignored: Option<RigidBody>,
) -> Result<(), crate::root_motion::ApplyError> {
    crate::root_motion::apply_with_resolver(world, entity, delta, |_, from, proposed| {
        resolve_root_motion(physics, motion, max_recovery, ignored, from, proposed)
    })
}

fn resolve_root_motion(
    physics: &Physics,
    motion: &CapsuleMotion,
    max_recovery: f32,
    ignored: Option<RigidBody>,
    from: glam::Vec3,
    proposed: glam::Vec3,
) -> Option<(glam::Vec3, bool)> {
    let recovery = motion.recover_penetration(physics, from, max_recovery, ignored).ok()?;
    if !recovery.resolved {
        return None;
    }
    let result = motion.move_and_slide(physics, recovery.position, proposed - from, ignored).ok()?;
    let grounded = proposed.y <= from.y
        && motion.ground_probe(physics, result.position, motion.skin * 3., ignored).ok()?.is_some();
    Some((result.position, grounded))
}

/// Advance animation and resolve its motion against Jolt. A failed physics
/// query restores the playback checkpoint.
#[allow(clippy::too_many_arguments)]
pub fn advance_character_jolt<'a>(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    physics: &Physics,
    motion: &CapsuleMotion,
    max_recovery: f32,
    ignored: Option<RigidBody>,
    clock: &mut gv_animation::player::PlaybackClock,
    delta: f64,
    clip: &gv_animation::AnimationClip,
    skeleton: &gv_animation::Skeleton,
    root: usize,
    events: &'a gv_animation::events::EventTrack,
    event_limit: usize,
    pose: &mut Vec<gv_animation::Transform>,
    markers: &mut Vec<gv_animation::events::EventOccurrence<'a>>,
) -> Result<gv_animation::RootMotion, crate::root_motion::ApplyError> {
    crate::root_motion::advance_character(
        world,
        entity,
        clock,
        delta,
        clip,
        skeleton,
        root,
        events,
        event_limit,
        pose,
        markers,
        |_, from, proposed| resolve_root_motion(physics, motion, max_recovery, ignored, from, proposed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CharacterMotor;
    use glam::Vec3;

    #[test]
    fn animated_jolt_step_preserves_clock_on_failed_query() {
        use gv_animation::{
            events::EventTrack, player::PlaybackClock, AnimationClip, Joint, Keyframe, Playback, Skeleton, Transform,
        };
        let physics = Physics::new().unwrap();
        let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![
                Keyframe { time: 0., local: Transform::IDENTITY },
                Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
            ]],
        )
        .unwrap();
        let events = EventTrack::new(1., vec![]).unwrap();
        let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop).unwrap();
        let checkpoint = clock.state();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let mut pose = Vec::new();
        let mut markers = Vec::new();
        assert!(advance_character_jolt(
            &mut world,
            entity,
            &physics,
            &motion,
            f32::NAN,
            None,
            &mut clock,
            0.5,
            &clip,
            &skeleton,
            0,
            &events,
            4,
            &mut pose,
            &mut markers
        )
        .is_err());
        assert_eq!(clock.state(), checkpoint);
        assert!(pose.is_empty() && markers.is_empty());
        advance_character_jolt(
            &mut world,
            entity,
            &physics,
            &motion,
            1.,
            None,
            &mut clock,
            0.5,
            &clip,
            &skeleton,
            0,
            &events,
            4,
            &mut pose,
            &mut markers,
        )
        .unwrap();
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, Vec3::X * 0.5);
    }

    #[test]
    fn animated_character_stops_at_wall() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(glam::Vec3::new(2., 0., 0.), glam::Vec3::new(0.2, 3., 3.), false).unwrap();
        let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let delta = gv_animation::RootMotion { translation: glam::Vec3::X * 4., rotation: glam::Quat::IDENTITY };
        apply_root_motion_jolt(&mut world, entity, &physics, &motion, delta, 1., None).unwrap();
        let x = world.get::<gv_ecs::Transform>(entity).unwrap().translation.x;
        assert!(x > 1.4 && x < 1.51, "{x}");
    }

    #[test]
    fn ecs_character_rides_platform_after_physics_step() {
        let mut physics = Physics::new().unwrap();
        let platform =
            physics.add_kinematic_box(Vec3::new(0., -0.5, 0.), Vec3::new(2., 0.5, 2.), glam::Quat::IDENTITY).unwrap();
        let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor {
                position: Vec3::new(0., 0.92, 0.),
                velocity: Vec3::ZERO,
                speed: 0.,
                jump_speed: 5.,
                grounded: true,
            },
        );
        world.insert(entity, gv_ecs::Transform::default());
        let mut supports = CharacterSupports::default();
        supports.capture(&world, &physics, &motion, |_| None);
        assert!(physics.move_kinematic(platform, Vec3::new(1., -0.5, 0.), glam::Quat::IDENTITY, 1. / 60.));
        assert!(physics.step(60));
        assert!(step_characters_jolt_with_supports(
            &mut world,
            &physics,
            &motion,
            &mut supports,
            1. / 60.,
            0.4,
            1.,
            |_| MovementInput { wish_direction: Vec3::ZERO, jump: false },
            |_| None
        ));
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        assert!((motor.position.x - 1.).abs() < 0.01, "{motor:?}");
        assert!(motor.grounded && motor.velocity.y == 0.);
    }

    #[test]
    fn ecs_character_steps_onto_obstacle() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(10., 0.5, 10.), false).unwrap();
        physics.add_box(Vec3::new(2., -0.35, 0.), Vec3::new(0.6, 0.15, 2.), false).unwrap();
        let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor {
                position: Vec3::new(0., 0.42, 0.),
                velocity: Vec3::ZERO,
                speed: 4.,
                jump_speed: 5.,
                grounded: true,
            },
        );
        world.insert(entity, gv_ecs::Transform::default());
        assert!(step_characters_jolt_with_supports(
            &mut world,
            &physics,
            &motion,
            &mut CharacterSupports::default(),
            0.5,
            0.4,
            1.,
            |_| MovementInput { wish_direction: Vec3::X, jump: false },
            |_| None
        ));
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        assert!(motor.position.x > 1.95 && motor.position.y > 0.7 && motor.grounded, "{motor:?}");
    }

    #[test]
    fn controller_adapter_uses_data_step_height_and_slope_limit() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(0.0, -1.0, 0.0), Vec3::new(10.0, 0.5, 10.0), false).unwrap();
        physics.add_box(Vec3::new(2.0, -0.35, 0.0), Vec3::new(0.6, 0.15, 2.0), false).unwrap();
        let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.95 };
        let controller = CharacterController::defaults().unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor {
                position: Vec3::new(0.0, 0.42, 0.0),
                velocity: Vec3::ZERO,
                speed: 0.0,
                jump_speed: 0.0,
                grounded: true,
            },
        );
        world.insert(entity, gv_ecs::Transform::default());
        assert!(step_characters_jolt_with_controller(
            &mut world,
            &physics,
            &motion,
            controller,
            0.5,
            1.0,
            |_| CharacterControllerInput { wish_direction: Vec3::X, run: false, crouch: false, jump: false },
            |_| None,
        ));
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        assert!(motor.position.x > 1.4 && motor.position.y > 0.7 && motor.grounded, "{motor:?}");
    }

    #[test]
    fn ecs_motor_respects_wall_and_ground() {
        let mut physics = Physics::new().unwrap();
        physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(10., 0.5, 10.), false).unwrap();
        physics.add_box(Vec3::new(2., 0., 0.), Vec3::new(0.5, 5., 5.), false).unwrap();
        let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor {
                position: Vec3::new(0., 0.42, 0.),
                velocity: Vec3::ZERO,
                speed: 4.,
                jump_speed: 5.,
                grounded: true,
            },
        );
        world.insert(entity, gv_ecs::Transform::default());
        assert!(step_characters_jolt(
            &mut world,
            &physics,
            &motion,
            0.5,
            |_| MovementInput { wish_direction: Vec3::X, jump: false },
            |_| None
        ));
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        assert!(motor.position.x < 1.2 && motor.position.x > 1.0);
        assert!(motor.grounded);
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, motor.position);
    }
}
