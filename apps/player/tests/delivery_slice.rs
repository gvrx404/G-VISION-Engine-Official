use glam::Vec3;
use gv_core::visual_script::playback::TickResult;
use gv_runtime::{box_world_for_scene, DeliveryPhase, DeliverySettings, PlaySession};
use std::{path::Path, time::Duration};

#[test]
fn checked_in_delivery_slice_completes_through_shared_runtime() {
    let project_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let project = gv_project::open_document(&project_path).expect("sample project should open");
    let route = DeliverySettings::read_file(&project_path.join("assets/delivery.json")).expect("route should load");
    let water = gv_runtime::water_config::WaterProjectSettings::read_file(&project_path.join("assets/water.gvwater"))
        .expect("water should load");
    let mut objects = project.scene.objects;
    let physics = box_world_for_scene(&objects, &vec![None; objects.len()]).expect("sample physics should build");
    let step = Duration::from_nanos(7_812_500);
    let mut session = PlaySession::new(&objects, physics, step, 8).expect("sample session should start");
    session.start_delivery(route).expect("sample route should start");
    session.configure_water(water).expect("sample water should configure");
    assert!(session.interact_delivery(objects[0].position).expect("pickup should be accepted"));
    assert_eq!(session.delivery_phase(), Some(DeliveryPhase::Carrying));

    let mut delivered = false;
    for _ in 0..route.time_limit_ticks {
        session.set_character_input(Vec3::X, true, false, false);
        assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
        if objects[0].position.distance(Vec3::from_array(route.delivery_position)) <= route.delivery_radius_m {
            delivered = session.interact_delivery(objects[0].position).expect("delivery interaction should succeed");
            if delivered {
                break;
            }
        }
    }

    assert!(
        delivered,
        "player did not reach the project delivery point after {} ticks; ended at {:?}",
        session.ticks(),
        objects[0].position
    );
    let result = session.delivery_result().expect("completed route should report a score");
    assert_eq!(session.delivery_phase(), Some(DeliveryPhase::Delivered));
    assert!(result.score > 0);
    assert!(result.cargo_integrity_percent > 0);
}
