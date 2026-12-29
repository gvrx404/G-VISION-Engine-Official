use glam::{Quat, Vec3};
use gv_core::scene::{SceneObject, SceneProgram};
use gv_core::visual_script::{Action, Condition, Event, Link, Script};
use gv_runtime::{box_world_for_scene, DeliveryPhase, DeliverySettings, PlaySession};
use std::time::{Duration, Instant};

fn main() {
    const OBJECTS: usize = 128;
    const TICKS: usize = 4096;
    let script = SceneProgram::Links(
        Script::compile(&[Link {
            event: Event::FixedUpdate,
            condition: Condition::Always,
            action: Action::Emission(0.1),
        }])
        .expect("valid benchmark script"),
    );
    let mut objects = (0..OBJECTS)
        .map(|index| SceneObject {
            id: uuid::Uuid::from_u128(index as u128 + 1),
            parent: None,
            name: format!("body-{index}"),
            position: Vec3::new(index as f32 * 2., 3., 0.),
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.5, 0.5, 0.5, 0.],
            pbr_override: None,
            dynamic_body: index % 4 == 0,
            script: script.clone(),
            camera: None,
        })
        .collect::<Vec<_>>();
    let physics = box_world_for_scene(&objects, &vec![None; OBJECTS]).expect("valid benchmark scene");
    let mut session =
        PlaySession::new(&objects, physics, Duration::from_nanos(7_812_500), 8).expect("valid benchmark session");

    let start = Instant::now();
    let mut worst_tick = Duration::ZERO;
    for _ in 0..TICKS {
        let tick_start = Instant::now();
        assert_eq!(
            session.tick_fixed(&mut objects, Duration::from_nanos(7_812_500)),
            gv_core::visual_script::playback::TickResult::Complete
        );
        std::hint::black_box(&objects);
        worst_tick = worst_tick.max(tick_start.elapsed());
    }
    let elapsed = start.elapsed();
    println!(
        "PlaySession box-runtime baseline: objects={OBJECTS}, ticks={TICKS}, elapsed={elapsed:?}, ns/tick={:.0}, worst_tick={:.2?}, ticks/s={:.0}",
        elapsed.as_nanos() as f64 / TICKS as f64,
        worst_tick,
        TICKS as f64 / elapsed.as_secs_f64(),
    );

    let mut route_objects = (0..OBJECTS)
        .map(|index| SceneObject {
            id: uuid::Uuid::from_u128(10_000 + index as u128),
            parent: None,
            name: format!("route-body-{index}"),
            position: if index == 0 { Vec3::new(0.0, 0.5, 0.0) } else { Vec3::new(index as f32 * 2.0, 0.5, 100.0) },
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.5, 0.5, 0.5, 0.],
            pbr_override: None,
            dynamic_body: index == 0,
            script: SceneProgram::default(),
            camera: None,
        })
        .collect::<Vec<_>>();
    let route_physics = box_world_for_scene(&route_objects, &vec![None; OBJECTS]).expect("valid route scene");
    let mut route = PlaySession::new(&route_objects, route_physics, Duration::from_nanos(7_812_500), 8)
        .expect("valid route session");
    route
        .start_delivery(DeliverySettings {
            pickup_position: [0.0, 0.5, 0.0],
            delivery_position: [40.0, 0.5, 0.0],
            pickup_radius_m: 1.0,
            delivery_radius_m: 1.0,
            cargo_mass_kg: 24.0,
            cargo_mount_position: [0.0, 0.35, -0.15],
            cargo_object_name: None,
            time_limit_ticks: 4096,
            time_score_per_tick: 1,
            integrity_score_per_percent: 25,
        })
        .expect("valid route settings");
    let water = gv_runtime::water_config::WaterProjectSettings::parse("GWW1 0.35\nbody 15 -2 25 2 1.2 0.7 0.0\n")
        .expect("valid route water settings");
    route.configure_water(water).expect("water settings configure");
    assert!(route.interact_delivery(route_objects[0].position).expect("pickup interaction"));
    let mut footstep_events = Vec::new();
    let route_start = Instant::now();
    let mut route_worst_tick = Duration::ZERO;
    for _ in 0..TICKS {
        let tick_start = Instant::now();
        route.set_character_input(Vec3::X, true, false, false);
        assert_eq!(
            route.tick_fixed(&mut route_objects, Duration::from_nanos(7_812_500)),
            gv_core::visual_script::playback::TickResult::Complete
        );
        route.take_footstep_events(&mut footstep_events);
        if route_objects[0].position.x >= 40.0 && route.delivery_phase() == Some(DeliveryPhase::Carrying) {
            assert!(route.interact_delivery(route_objects[0].position).expect("delivery interaction"));
        }
        std::hint::black_box((&route_objects, &footstep_events));
        route_worst_tick = route_worst_tick.max(tick_start.elapsed());
    }
    let route_elapsed = route_start.elapsed();
    let result = route.delivery_result().expect("route completed during recorded ticks");
    println!(
        "PlaySession traversal workload: objects={OBJECTS}, ticks={TICKS}, elapsed={route_elapsed:?}, ns/tick={:.0}, worst_tick={route_worst_tick:.2?}, ticks/s={:.0}, delivery_ticks={}, score={}, integrity={}%",
        route_elapsed.as_nanos() as f64 / TICKS as f64,
        TICKS as f64 / route_elapsed.as_secs_f64(),
        result.elapsed_ticks,
        result.score,
        result.cargo_integrity_percent,
    );
}
