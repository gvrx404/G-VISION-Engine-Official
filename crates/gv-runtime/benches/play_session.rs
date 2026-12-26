use glam::{Quat, Vec3};
use gv_core::scene::{SceneObject, SceneProgram};
use gv_core::visual_script::{Action, Condition, Event, Link, Script};
use gv_runtime::{box_world_for_scene, PlaySession};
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
    for _ in 0..TICKS {
        assert_eq!(
            session.tick_fixed(&mut objects, Duration::from_nanos(7_812_500)),
            gv_core::visual_script::playback::TickResult::Complete
        );
        std::hint::black_box(&objects);
    }
    let elapsed = start.elapsed();
    println!(
        "PlaySession box-runtime baseline: objects={OBJECTS}, ticks={TICKS}, elapsed={elapsed:?}, ns/tick={:.0}, ticks/s={:.0}",
        elapsed.as_nanos() as f64 / TICKS as f64,
        TICKS as f64 / elapsed.as_secs_f64(),
    );
}
