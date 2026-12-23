//! Apply animation root motion to ECS transforms.
use gv_animation::{AnimationError, RootMotion, Transform};

/// Advance animation and resolve its root motion as one character update.
/// Rejected movement restores the clock and clears the output buffers.
#[allow(clippy::too_many_arguments)]
pub fn advance_character<'a>(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    clock: &mut gv_animation::player::PlaybackClock,
    delta: f64,
    clip: &gv_animation::AnimationClip,
    skeleton: &gv_animation::Skeleton,
    root: usize,
    events: &'a gv_animation::events::EventTrack,
    event_limit: usize,
    pose: &mut Vec<Transform>,
    markers: &mut Vec<gv_animation::events::EventOccurrence<'a>>,
    resolve: impl FnOnce(gv_ecs::Entity, glam::Vec3, glam::Vec3) -> Option<(glam::Vec3, bool)>,
) -> Result<RootMotion, ApplyError> {
    let checkpoint = clock.state();
    let result = (|| {
        let motion = clock.advance_character_frame_with_buffers(
            delta,
            clip,
            skeleton,
            root,
            events,
            event_limit,
            pose,
            markers,
        )?;
        apply_with_resolver(world, entity, motion, resolve)?;
        Ok(motion)
    })();
    if result.is_err() {
        // This checkpoint came from the same clock.
        let _ = clock.restore(checkpoint);
        pose.clear();
        markers.clear();
    }
    result
}

/// Apply a local rigid delta to an entity's transform. The caller owns
/// collision resolution and must keep any character motor in sync.
pub fn apply_to_entity(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    motion: RootMotion,
) -> Result<(), ApplyError> {
    let transform = world.get_mut::<gv_ecs::Transform>(entity).ok_or(ApplyError::MissingTransform)?;
    let next = motion
        .apply_to(Transform {
            translation: transform.translation,
            rotation: transform.rotation,
            scale: transform.scale,
        })
        .map_err(ApplyError::Animation)?;
    transform.translation = next.translation;
    transform.rotation = next.rotation;
    transform.scale = next.scale;
    Ok(())
}

/// Resolve an animated displacement against world geometry before committing.
/// If a motor is present, its position and grounded state are synchronized.
/// Velocity remains owned by the motor. A rejected move leaves state unchanged.
pub fn apply_with_resolver(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    motion: RootMotion,
    resolve: impl FnOnce(gv_ecs::Entity, glam::Vec3, glam::Vec3) -> Option<(glam::Vec3, bool)>,
) -> Result<(), ApplyError> {
    let current = *world.get::<gv_ecs::Transform>(entity).ok_or(ApplyError::MissingTransform)?;
    let mut next = motion
        .apply_to(Transform { translation: current.translation, rotation: current.rotation, scale: current.scale })
        .map_err(ApplyError::Animation)?;
    let (position, grounded) = resolve(entity, current.translation, next.translation)
        .filter(|(p, _)| p.is_finite())
        .ok_or(ApplyError::Rejected)?;
    next.translation = position;
    if let Some(motor) = world.get_mut::<crate::CharacterMotor>(entity) {
        motor.position = position;
        motor.grounded = grounded;
    }
    let transform = world.get_mut::<gv_ecs::Transform>(entity).ok_or(ApplyError::MissingTransform)?;
    transform.translation = next.translation;
    transform.rotation = next.rotation;
    transform.scale = next.scale;
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum ApplyError {
    #[error("entity has no transform")]
    MissingTransform,
    #[error("movement was rejected by the resolver")]
    Rejected,
    #[error(transparent)]
    Animation(#[from] AnimationError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    #[test]
    fn character_step_rolls_back_when_collision_rejects_motion() {
        use gv_animation::{
            events::{AnimationEvent, EventTrack},
            player::PlaybackClock,
            AnimationClip, Joint, Keyframe, Playback, Skeleton,
        };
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
        let events = EventTrack::new(1., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop).unwrap();
        let checkpoint = clock.state();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let mut pose = Vec::new();
        let mut markers = Vec::new();
        assert!(advance_character(
            &mut world,
            entity,
            &mut clock,
            0.75,
            &clip,
            &skeleton,
            0,
            &events,
            4,
            &mut pose,
            &mut markers,
            |_, _, _| None
        )
        .is_err());
        assert_eq!(clock.state(), checkpoint);
        assert!(pose.is_empty() && markers.is_empty());
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, Vec3::ZERO);
        advance_character(
            &mut world,
            entity,
            &mut clock,
            0.75,
            &clip,
            &skeleton,
            0,
            &events,
            4,
            &mut pose,
            &mut markers,
            |_, _, target| Some((target, true)),
        )
        .unwrap();
        assert_eq!(markers.len(), 1);
        assert_eq!(pose[0].translation, Vec3::ZERO);
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, Vec3::X * 0.75);
    }

    #[test]
    fn collision_resolution_updates_motor_atomically() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        world.insert(
            entity,
            crate::CharacterMotor {
                position: Vec3::ZERO,
                velocity: Vec3::ZERO,
                speed: 3.,
                jump_speed: 4.,
                grounded: false,
            },
        );
        let motion = RootMotion { translation: Vec3::X * 4., rotation: Quat::IDENTITY };
        assert!(apply_with_resolver(&mut world, entity, motion, |_, _, _| Some((Vec3::NAN, false))).is_err());
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, Vec3::ZERO);
        apply_with_resolver(&mut world, entity, motion, |_, from, to| {
            assert_eq!(from, Vec3::ZERO);
            assert_eq!(to, Vec3::X * 4.);
            Some((Vec3::X, true))
        })
        .unwrap();
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, Vec3::X);
        let motor = world.get::<crate::CharacterMotor>(entity).unwrap();
        assert_eq!(motor.position, Vec3::X);
        assert!(motor.grounded);
    }

    #[test]
    fn applies_in_local_frame_and_preserves_invalid_entities() {
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        let initial = gv_ecs::Transform {
            translation: Vec3::new(1., 2., 3.),
            rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            scale: Vec3::splat(2.),
        };
        world.insert(entity, initial);
        let step = RootMotion { translation: Vec3::X, rotation: Quat::IDENTITY };
        apply_to_entity(&mut world, entity, step).unwrap();
        let updated = *world.get::<gv_ecs::Transform>(entity).unwrap();
        assert!(updated.translation.abs_diff_eq(Vec3::new(1., 2., 2.), 1e-5));
        assert_eq!(updated.scale, initial.scale);
        let invalid = RootMotion { translation: Vec3::NAN, rotation: Quat::IDENTITY };
        assert!(apply_to_entity(&mut world, entity, invalid).is_err());
        assert_eq!(*world.get::<gv_ecs::Transform>(entity).unwrap(), updated);
        let missing = world.spawn();
        assert!(matches!(apply_to_entity(&mut world, missing, step), Err(ApplyError::MissingTransform)));
    }
}
