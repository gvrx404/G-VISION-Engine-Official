use super::{studio_mesh, Object};
use eframe::egui;
use glam::Vec3;

#[derive(Debug, PartialEq)]
pub struct CharacterControls {
    pub wish_direction: Vec3,
    pub run: bool,
    pub crouch: bool,
    pub jump: bool,
    pub brace_left: bool,
    pub brace_right: bool,
}

pub fn sample_character_controls(ctx: &egui::Context) -> CharacterControls {
    let keyboard_allowed = !ctx.egui_wants_keyboard_input();
    let (forward, backward, left, right, run, crouch, jump, brace_left, brace_right) = ctx.input(|input| {
        (
            input.key_down(egui::Key::W),
            input.key_down(egui::Key::S),
            input.key_down(egui::Key::A),
            input.key_down(egui::Key::D),
            input.modifiers.shift,
            input.key_down(egui::Key::C),
            input.key_pressed(egui::Key::Space),
            input.key_down(egui::Key::Q),
            input.key_down(egui::Key::E),
        )
    });
    let pressed = |value| if value { 1.0 } else { 0.0 };
    let wish_direction = if keyboard_allowed {
        Vec3::new(pressed(right) - pressed(left), 0.0, pressed(backward) - pressed(forward)).clamp_length_max(1.0)
    } else {
        Vec3::ZERO
    };
    CharacterControls {
        wish_direction,
        run: run && keyboard_allowed,
        crouch: crouch && keyboard_allowed,
        jump: jump && keyboard_allowed,
        brace_left: brace_left && keyboard_allowed,
        brace_right: brace_right && keyboard_allowed,
    }
}

pub fn box_world(objects: &[Object], meshes: &studio_mesh::MeshLibrary) -> Option<gv_physics::box_world::BoxWorld> {
    let local_half_extents = objects
        .iter()
        .map(|object| object.mesh.as_deref().and_then(|name| meshes.local_half_extents(name)))
        .collect::<Vec<_>>();
    gv_runtime::box_world_for_scene(objects, &local_half_extents)
}

pub fn start_session_in_project(
    objects: &[Object],
    meshes: &studio_mesh::MeshLibrary,
    project_root: Option<&std::path::Path>,
) -> Result<gv_runtime::PlaySession, String> {
    #[cfg(feature = "native")]
    if let Some(object) = objects.iter().find(|object| object.script.uses_contact()) {
        return Err(format!(
            "{} · Contact events need the default box physics backend; native contact callbacks are not integrated yet.",
            object.name
        ));
    }
    let world = box_world(objects, meshes).ok_or_else(|| "Invalid primitive physics geometry".to_owned())?;
    let mut session = gv_runtime::PlaySession::new(objects, world, std::time::Duration::from_nanos(7_812_500), 8)?;
    if let Some(transforms) = gv_core::scene::scene_world_transforms(objects) {
        for (object, transform) in objects.iter().zip(transforms) {
            let Some(name) = object.mesh.as_deref() else { continue };
            if let Some(region) = meshes.terrain_region(name) {
                session.register_terrain_surface(region, transform);
            }
        }
    }
    if let Some(root) = project_root {
        let water_relative = std::path::Path::new("assets/water.gvwater");
        if root.join(water_relative).is_file() {
            let path = gv_project::resolve_asset(root, water_relative)?;
            session.configure_water(gv_runtime::water_config::WaterProjectSettings::read_file(&path)?)?;
        }
        let delivery_relative = std::path::Path::new("assets/delivery.json");
        if root.join(delivery_relative).is_file() {
            let path = gv_project::resolve_asset(root, delivery_relative)?;
            let settings = gv_runtime::DeliverySettings::read_file(&path)?;
            let save_relative = std::path::Path::new("saves/delivery.gvsave");
            if root.join(save_relative).exists() {
                let bytes = gv_project::read_asset(root, save_relative, 4096)?;
                let source = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
                session.load_delivery(settings, source)?;
            } else {
                session.start_delivery(settings)?;
            }
        }
    }
    #[cfg(feature = "native")]
    let session = {
        let transforms =
            gv_core::scene::scene_world_transforms(objects).ok_or_else(|| "Scene hierarchy is invalid".to_owned())?;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for (object, transform) in objects.iter().zip(transforms) {
            let Some(name) = &object.mesh else { continue };
            let mesh = meshes.get(name).ok_or_else(|| format!("Could not load mesh {name}"))?;
            let base = u32::try_from(vertices.len()).map_err(|_| "Project mesh has too many vertices")?;
            vertices
                .try_reserve(mesh.vertices.len())
                .map_err(|_| "Could not allocate project mesh collision vertices")?;
            indices.try_reserve(mesh.indices.len()).map_err(|_| "Could not allocate project mesh collision indices")?;
            vertices.extend(
                mesh.vertices
                    .iter()
                    .map(|vertex| transform.position + transform.rotation * (vertex.position * transform.scale)),
            );
            for index in &mesh.indices {
                indices.push(base.checked_add(*index).ok_or("Project mesh index overflow")?);
            }
        }
        let jolt = gv_runtime::jolt::world_for_scene(objects, &vertices, &indices)?;
        session.with_jolt_backend(jolt.physics, jolt.bodies, jolt.character_index, jolt.character_motion)?
    };
    Ok(session)
}

pub fn save_delivery_progress(
    session: &gv_runtime::PlaySession,
    project_root: Option<&std::path::Path>,
) -> Result<(), String> {
    let source = session.save_delivery()?.ok_or("No delivery route is active")?;
    let root = project_root.ok_or("Open a project to save delivery progress")?;
    gv_project::write_asset(root, std::path::Path::new("saves/delivery.gvsave"), source.as_bytes(), 4096)
}

pub fn advance_session(
    session: &mut gv_runtime::PlaySession,
    objects: &mut [Object],
    fixed_steps: u32,
    fixed_delta: std::time::Duration,
) -> Result<(), Option<(usize, usize)>> {
    for _ in 0..fixed_steps {
        match session.tick_fixed(objects, fixed_delta) {
            super::studio_script::TickResult::PausedAt { object, node } => return Err(Some((object, node))),
            super::studio_script::TickResult::Failed => return Err(None),
            super::studio_script::TickResult::Complete => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use gv_core::scene::SceneProgram;

    #[test]
    fn play_input_sampling_does_not_reenter_the_egui_context_lock() {
        let ctx = eframe::egui::Context::default();
        let frame_ctx = ctx.clone();
        let mut sampled = None;
        let output = ctx.run_ui(Default::default(), |_| sampled = Some(sample_character_controls(&frame_ctx)));
        output.drop_without_applying_deltas();
        assert_eq!(
            sampled,
            Some(CharacterControls {
                wish_direction: Vec3::ZERO,
                run: false,
                crouch: false,
                jump: false,
                brace_left: false,
                brace_right: false,
            })
        );
    }

    fn character() -> Object {
        Object {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Character".into(),
            position: Vec3::new(0.0, 0.55, 0.0),
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [1.0; 4],
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::default(),
            camera: None,
        }
    }

    #[test]
    fn shared_studio_session_moves_and_syncs_the_character() {
        let mut objects = vec![character()];
        let mut session = start_session_in_project(&objects, &studio_mesh::MeshLibrary::default(), None).unwrap();
        session.set_character_input(Vec3::X, true, false, false);
        assert_eq!(
            session.tick_fixed(&mut objects, std::time::Duration::from_nanos(1_000_000_000 / 128)),
            super::super::studio_script::TickResult::Complete
        );
        assert!(objects[0].position.x > 0.02, "{:?}", objects[0].position);
        assert!(objects[0].position.y > 0.4, "{:?}", objects[0].position);
    }

    #[cfg(feature = "native")]
    #[test]
    fn native_studio_play_climbs_the_delivery_project_ridge() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
        let project = gv_project::open_document(&root).expect("delivery project should open");
        let mut objects = project.scene.objects;
        let transforms = super::super::world_transforms(&objects).expect("scene transforms should be valid");
        let mut meshes = studio_mesh::MeshLibrary::default();
        meshes.set_project_root(Some(root.clone()));
        meshes.update(&objects, &transforms);
        let mut session = start_session_in_project(&objects, &meshes, Some(&root)).expect("native play should start");
        let step = std::time::Duration::from_nanos(7_812_500);
        session.set_character_input(glam::Vec3::X, true, false, false);
        for _ in 0..4_500 {
            assert_eq!(session.tick_fixed(&mut objects, step), super::super::studio_script::TickResult::Complete);
            if objects[0].position.x > 205.0 {
                break;
            }
        }
        assert!(objects[0].position.x > 205.0, "Studio Play did not cross the ridge: {:?}", objects[0].position);
        assert!(objects[0].position.y > 4.0, "Studio Play did not climb the ridge: {:?}", objects[0].position);
    }

    #[test]
    fn project_water_file_drives_river_current_in_studio_play() {
        let root = std::env::temp_dir().join(format!("gv-studio-water-{}", uuid::Uuid::new_v4()));
        let assets = root.join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(assets.join("water.gvwater"), "GWW1 0.0\nbody -10 -10 10 10 1.0 2.0 0.0\n").unwrap();
        let mut objects = vec![character()];
        let mut session =
            start_session_in_project(&objects, &studio_mesh::MeshLibrary::default(), Some(&root)).unwrap();
        for _ in 0..50 {
            assert_eq!(
                session.tick_fixed(&mut objects, std::time::Duration::from_millis(10)),
                super::super::studio_script::TickResult::Complete
            );
        }
        assert!(objects[0].position.x > 0.0);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_delivery_file_starts_shared_pickup_flow_in_studio_play() {
        let root = std::env::temp_dir().join(format!("gv-studio-delivery-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("assets")).unwrap();
        std::fs::write(
            root.join("assets/delivery.json"),
            r#"{"pickup_position":[0.0,0.55,0.0],"delivery_position":[10.0,0.55,0.0],"pickup_radius_m":1.0,"delivery_radius_m":1.0,"cargo_mass_kg":20.0,"cargo_mount_position":[0.0,0.0,0.0],"time_limit_ticks":20,"time_score_per_tick":1,"integrity_score_per_percent":1}"#,
        )
        .unwrap();
        let objects = vec![character()];
        let mut session =
            start_session_in_project(&objects, &studio_mesh::MeshLibrary::default(), Some(&root)).unwrap();
        assert_eq!(session.delivery_phase(), Some(gv_runtime::DeliveryPhase::WaitingForPickup));
        assert!(session.interact_delivery(objects[0].position).unwrap());
        assert_eq!(session.delivery_phase(), Some(gv_runtime::DeliveryPhase::Carrying));
        assert!(session.cargo_balance().is_some());
        std::fs::remove_dir_all(root).unwrap();
    }
}
