use glam::Vec3;
use gv_core::EngineApp;
use gv_ecs::{hierarchy, Transform, World};
use gv_gameplay::{step_characters, CharacterMotor, Health, MovementInput};
use gv_net::{InputCommand, RewindHistory, Tick};
use gv_physics::{PhysicsBackendApi, PhysicsWorld};
use std::{
    io::{BufWriter, Write},
    time::Duration,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut recording = match args.next().as_deref() {
        None => None,
        Some("--camera-recording") => {
            let path = args.next().ok_or("missing camera recording path")?;
            if args.next().is_some() {
                return Err("unexpected argument".into());
            }
            let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
            let mut writer = BufWriter::new(file);
            writeln!(writer, "seconds,x,z")?;
            Some(writer)
        }
        Some(_) => return Err("use --camera-recording PATH".into()),
    };
    let mut app = EngineApp::new(Duration::from_secs_f32(1.0 / 60.0));
    app.start().expect("app startup");

    let mut world = World::new();
    let player = world.spawn();
    world.insert(player, Transform::default());
    world.insert(player, Health { current: 100, maximum: 100 });
    let camera = world.spawn();
    world.insert(camera, Transform { translation: Vec3::Y * 1.6, ..Transform::default() });
    assert!(hierarchy::set_parent(&mut world, camera, Some(player)));
    let mut scene_matrices = std::collections::HashMap::new();

    let motor =
        CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 5.0, jump_speed: 5.0, grounded: true };
    world.insert(player, motor);
    let mut physics = PhysicsWorld::default();
    physics.add_body(Vec3::new(0.0, 1.0, 3.0), 1.0);
    let mut history = RewindHistory::new(32);

    for tick in 0..120_u64 {
        let frame = app.tick(Duration::from_secs_f32(1.0 / 60.0)).expect("tick");
        let input = InputCommand { tick: Tick(tick), buttons: 0, move_x: 100, move_y: 0 };
        for _ in 0..frame.fixed_steps {
            step_characters(&mut world, frame.fixed_delta.as_secs_f32(), |entity| MovementInput {
                wish_direction: if entity == player { Vec3::X } else { Vec3::ZERO },
                jump: entity == player && tick == 30,
            });
            physics.step(frame.fixed_delta.as_secs_f32());
        }
        let position = world.get::<Transform>(player).expect("player transform").translation;
        assert!(hierarchy::world_matrices_into(&world, &mut scene_matrices));
        let camera_position = scene_matrices[&camera].transform_point3(Vec3::ZERO);
        if let Some(writer) = recording.as_mut() {
            writeln!(writer, "{:.9},{},{}", tick as f64 / 60., camera_position.x, camera_position.z)?;
        }
        history.push(Tick(tick), position);
        if tick % 60 == 0 {
            println!(
                "tick={tick} player={position:?} camera={camera_position:?} input={:?} physics_tick={}",
                input.tick, physics.tick
            );
        }
    }

    let snapshot = physics.snapshot();
    physics.step(1.0);
    physics.restore(&snapshot);
    app.shutdown();
    println!("sandbox complete: entity_alive={} latest_rewind={:?}", world.is_alive(player), history.get(Tick(119)));
    if let Some(writer) = recording.as_mut() {
        writer.flush()?;
    }
    Ok(())
}
