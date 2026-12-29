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
    // The default box backend cannot climb the sample's imported ridge mesh.
    let mut objects = project.scene.objects.into_iter().filter(|object| object.mesh.is_none()).collect::<Vec<_>>();
    let physics = box_world_for_scene(&objects, &vec![None; objects.len()]).expect("sample physics should build");
    let step = Duration::from_nanos(7_812_500);
    let mut session = PlaySession::new(&objects, physics, step, 8).expect("sample session should start");
    session.start_delivery(route.clone()).expect("sample route should start");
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

#[test]
fn checked_in_delivery_slice_saves_carrying_state_and_delivers_after_restore() {
    let project_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let project = gv_project::open_document(&project_path).expect("sample project should open");
    let route = DeliverySettings::read_file(&project_path.join("assets/delivery.json")).expect("route should load");
    let water = gv_runtime::water_config::WaterProjectSettings::read_file(&project_path.join("assets/water.gvwater"))
        .expect("river should load");
    let mut objects = project.scene.objects.into_iter().filter(|object| object.mesh.is_none()).collect::<Vec<_>>();
    let step = Duration::from_nanos(7_812_500);
    let physics = box_world_for_scene(&objects, &vec![None; objects.len()]).expect("sample physics should build");
    let mut session = PlaySession::new(&objects, physics, step, 8).expect("sample session should start");
    session.start_delivery(route.clone()).expect("sample route should start");
    session.configure_water(water.clone()).expect("river should configure");
    assert!(session.interact_delivery(objects[0].position).expect("pickup should be accepted"));
    assert!(session.report_fall_impact(5.0).is_some(), "impact should damage carried cargo");
    assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
    let saved = session.save_delivery().expect("active route should save").expect("route save should exist");
    let saved_integrity = session.cargo_balance().expect("carried cargo should exist").cargo_integrity();
    assert!(saved_integrity < 100.0, "save should retain the impact damage");

    let mut restored_objects = objects.clone();
    let physics = box_world_for_scene(&restored_objects, &vec![None; restored_objects.len()])
        .expect("restored sample physics should build");
    let mut restored = PlaySession::new(&restored_objects, physics, step, 8).expect("restored session should start");
    restored.configure_water(water).expect("river should configure after restore");
    restored.load_delivery(route.clone(), &saved).expect("carrying save should load");
    assert_eq!(restored.delivery_phase(), Some(DeliveryPhase::Carrying));
    assert_eq!(restored.cargo_balance().expect("restored cargo should exist").cargo_integrity(), saved_integrity);

    let mut delivered = false;
    for _ in 0..route.time_limit_ticks {
        restored.set_character_input(Vec3::X, true, false, false);
        assert_eq!(restored.tick_fixed(&mut restored_objects, step), TickResult::Complete);
        if restored_objects[0].position.distance(Vec3::from_array(route.delivery_position)) <= route.delivery_radius_m {
            delivered = restored
                .interact_delivery(restored_objects[0].position)
                .expect("restored delivery interaction should succeed");
            if delivered {
                break;
            }
        }
    }

    assert!(delivered, "restored carrier did not reach delivery: {:?}", restored_objects[0].position);
    let result = restored.delivery_result().expect("restored delivery should report score");
    assert!(result.score > 0);
    assert!(result.cargo_integrity_percent < 100, "cargo damage should survive save and delivery");
}

#[test]
fn river_depth_current_and_rain_change_the_delivery_route_motion() {
    let project_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let project = gv_project::open_document(&project_path).expect("sample project should open");
    let river = gv_runtime::water_config::WaterProjectSettings::read_file(&project_path.join("assets/water.gvwater"))
        .expect("river and rain settings should load");
    assert_eq!(river.bodies[0].level, 1.25, "river should reach the character's lower body");

    let simulate = |water: gv_runtime::water_config::WaterProjectSettings| {
        let mut objects = vec![project.scene.objects[0].clone()];
        objects[0].position = Vec3::new(450.0, 0.95, 500.0);
        let physics = box_world_for_scene(&objects, &[None]).expect("isolated route physics should build");
        let step = Duration::from_nanos(7_812_500);
        let mut session = PlaySession::new(&objects, physics, step, 8).expect("water test session should start");
        session.configure_water(water).expect("water settings should configure");
        for _ in 0..3_000 {
            session.set_character_input(Vec3::X, true, false, false);
            assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
        }
        objects[0].position
    };

    let dry = simulate(gv_runtime::water_config::WaterProjectSettings { rain_intensity: 0.0, bodies: Vec::new() });
    let wet = simulate(river);
    assert!(dry.x > 520.0, "dry test route should pass the full river band: {dry:?}");
    assert!(wet.x > 520.0, "wet test route should pass the full river band: {wet:?}");
    assert!(dry.x - wet.x > 1.0, "rain should lower travel speed: dry={dry:?}, wet={wet:?}");
    assert!(wet.z - dry.z > 0.2, "river current should push eastbound travel north: dry={dry:?}, wet={wet:?}");
}

#[test]
fn checked_in_delivery_slice_samples_soil_and_mud_across_route() {
    let project_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let project = gv_project::open_document(&project_path).expect("sample project should open");
    let render = gv_viewport::prepare_project_scene(&project_path, &project.scene).expect("terrain cell should load");
    assert_eq!(render.terrain_surfaces.len(), 1, "route should contain its authored terrain surface");
    assert_eq!(render.skinned_primitives.len(), 1, "route should load one skinned player visual");
    let (_, _, character) = &render.skinned_primitives[0];
    assert_eq!(character.clips.len(), 1, "player visual should have its walk cycle");
    let joints = character.geometry.skin.skeleton.skeleton.joints();
    for side in ["left", "right"] {
        let upper = joints
            .iter()
            .position(|joint| joint.name.to_ascii_lowercase().contains(&format!("{side}upperleg")))
            .expect("upper leg joint should import");
        let lower = joints
            .iter()
            .position(|joint| joint.name.to_ascii_lowercase().contains(&format!("{side}lowerleg")))
            .expect("lower leg joint should import");
        let foot = joints
            .iter()
            .position(|joint| joint.name.to_ascii_lowercase().contains(&format!("{side}foot")))
            .expect("foot joint should import");
        assert_eq!(joints[lower].parent, Some(upper), "leg joints should form an upper/lower chain");
        assert_eq!(joints[foot].parent, Some(lower), "foot should terminate the IK chain");
    }
    let transforms =
        gv_core::scene::scene_world_transforms(&project.scene.objects).expect("scene transforms should load");
    let (object_index, region) = &render.terrain_surfaces[0];
    let transform = *transforms.get(*object_index).expect("terrain object transform should exist");
    assert_eq!(region.control[8 * 32 + 8], [255, 0, 0, 0], "west route should use soil");
    assert_eq!(region.control[8 * 32 + 24], [0, 0, 255, 0], "east route should use mud");

    let objects = project.scene.objects;
    let physics = box_world_for_scene(&objects, &render.mesh_local_half_extents).expect("sample physics should build");
    let step = Duration::from_nanos(7_812_500);
    let mut session = PlaySession::new(&objects, physics, step, 8).expect("sample session should start");
    assert!(session.register_terrain_surface(region.clone(), transform), "terrain surface should register");
    assert!(session.set_terrain_surface(region, 8.5, 8.5), "soil surface should resolve");
    assert!(session.set_terrain_surface(region, 24.5, 8.5), "mud surface should resolve");
}

#[cfg(feature = "native")]
#[test]
fn checked_in_delivery_slice_climbs_its_mesh_ridge_in_native_play() {
    let project_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let project = gv_project::open_document(&project_path).expect("sample project should open");
    let render = gv_viewport::prepare_project_scene(&project_path, &project.scene).expect("project meshes should load");
    let mut objects = project.scene.objects;
    let physics = box_world_for_scene(&objects, &render.mesh_local_half_extents).expect("sample physics should build");
    let vertices = render.mesh_vertices.iter().map(|vertex| Vec3::from_array(vertex.position)).collect::<Vec<_>>();
    let native = gv_runtime::jolt::world_for_scene(&objects, &vertices, &render.mesh_indices)
        .expect("native sample physics should build");
    let transforms = gv_core::scene::scene_world_transforms(&objects).expect("scene transforms should load");
    assert!(
        native
            .character_motion
            .ground_probe(&native.physics, Vec3::new(185.0, 2.57, 500.0), 0.2, None)
            .expect("ridge ground query should succeed")
            .is_some(),
        "prepared ridge mesh should provide a walkable contact"
    );
    let step = Duration::from_nanos(7_812_500);
    let mut session = PlaySession::new(&objects, physics, step, 8)
        .expect("sample session should start")
        .with_jolt_backend(native.physics, native.bodies, native.character_index, native.character_motion)
        .expect("native controller should attach");
    for (index, region) in &render.terrain_surfaces {
        let transform = *transforms.get(*index).expect("terrain transform should exist");
        assert!(session.register_terrain_surface(region.clone(), transform), "terrain surface should register");
    }
    session.set_character_input(Vec3::X, true, false, false);

    let mut footstep_events = Vec::new();
    let mut pending_steps = Vec::new();
    for _ in 0..4_500 {
        assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
        session.take_footstep_events(&mut pending_steps);
        footstep_events.extend(pending_steps.iter().copied());
        if objects[0].position.x > 205.0 {
            break;
        }
    }

    assert!(objects[0].position.x > 205.0, "player did not cross the ridge: {:?}", objects[0].position);
    assert!(objects[0].position.y > 4.0, "player did not climb the ridge: {:?}", objects[0].position);

    for _ in 0..12_000 {
        assert_eq!(session.tick_fixed(&mut objects, step), TickResult::Complete);
        session.take_footstep_events(&mut pending_steps);
        footstep_events.extend(pending_steps.iter().copied());
        if objects[0].position.x > 354.0 {
            break;
        }
    }
    assert!(objects[0].position.x > 354.0, "player did not cross the terrain patch: {:?}", objects[0].position);
    assert!(
        footstep_events.iter().any(|event| event.sound == gv_runtime::FootstepSoundId::SoftStep),
        "native Play did not emit soil footsteps: {footstep_events:?}"
    );
    assert!(
        footstep_events.iter().any(|event| event.sound == gv_runtime::FootstepSoundId::WetStep),
        "native Play did not emit mud footsteps: {footstep_events:?}"
    );
}
