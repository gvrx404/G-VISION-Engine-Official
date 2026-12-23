//! Run with cargo run -p gv-sandbox --features jolt --example jolt_gameplay.
use glam::{Quat, Vec3};
use gv_core::{EngineApp, EngineError};
use gv_ecs::{Transform, World};
use gv_gameplay::{
    character_physics::{step_characters_jolt_with_supports, CharacterSupports},
    CharacterMotor, MovementInput,
};
use gv_jolt::{character_motion::CapsuleMotion, Physics};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut physics = Physics::new().ok_or("cannot create Jolt world")?;
    physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(20., 0.5, 20.), false).ok_or("floor")?;
    let platform =
        physics.add_kinematic_box(Vec3::new(0., -0.5, 0.), Vec3::new(2., 0.5, 2.), Quat::IDENTITY).ok_or("platform")?;
    physics.add_box(Vec3::new(5., 0., 0.), Vec3::new(0.5, 3., 4.), false).ok_or("wall")?;
    let motion = CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 };
    let mut world = World::new();
    let player = world.spawn();
    world.insert(
        player,
        CharacterMotor {
            position: Vec3::new(0., 0.92, 0.),
            velocity: Vec3::ZERO,
            speed: 2.,
            jump_speed: 5.,
            grounded: true,
        },
    );
    world.insert(player, Transform::default());
    let mut supports = CharacterSupports::default();
    let mut app = EngineApp::new(Duration::from_secs_f64(1. / 60.));
    app.start()?;
    for _ in 0..120 {
        app.tick_with_fixed(Duration::from_secs_f64(1. / 60.), |time| {
            supports.capture(&world, &physics, &motion, |_| None);
            let x = time.simulation_tick as f32 / 120.;
            if !physics.move_kinematic(platform, Vec3::new(x, -0.5, 0.), Quat::IDENTITY, 1. / 60.) || !physics.step(60)
            {
                return Err(EngineError::Subsystem("Jolt step failed".into()));
            }
            if !step_characters_jolt_with_supports(
                &mut world,
                &physics,
                &motion,
                &mut supports,
                time.fixed_delta.as_secs_f32(),
                0.4,
                1.,
                |_| MovementInput { wish_direction: Vec3::X, jump: false },
                |_| None,
            ) {
                return Err(EngineError::Subsystem("character update failed".into()));
            }
            Ok(())
        })?;
    }
    println!("Player: {:?}", world.get::<CharacterMotor>(player).ok_or("player missing")?);
    app.shutdown();
    Ok(())
}
