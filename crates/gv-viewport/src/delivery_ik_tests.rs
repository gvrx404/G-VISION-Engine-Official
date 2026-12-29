use super::*;

#[test]
fn delivery_character_feet_resolve_against_the_authored_terrain_cell() {
    let project_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let project = gv_project::open_document(&project_path).expect("delivery sample should open");
    let prepared = prepare_project_scene(&project_path, &project.scene).expect("sample assets should load");
    let (_, _, character) = prepared.skinned_primitives.first().expect("rigged player should import");
    let skeleton = &character.geometry.skin.skeleton.skeleton;
    let legs = named_leg_chains(skeleton);
    assert_eq!(legs.len(), 2, "left and right grounded leg chains should configure");
    let (settings, enter_seconds, exit_seconds) = grounded_contact_settings().expect("foot settings should load");
    let mut grounding =
        gv_animation::grounded_ik::GroundedLegs::new(skeleton, legs, settings, enter_seconds, exit_seconds)
            .expect("sample rig should configure grounded IK");
    let transforms = scene_world_transforms(&project.scene.objects).expect("scene transforms should load");
    let (surface_index, region) = &prepared.terrain_surfaces[0];
    let terrain_transform = *transforms.get(*surface_index).expect("terrain transform should exist");
    let model_to_world = Mat4::from_translation(Vec3::new(336.0, 0.95, 500.0));
    let pose = skeleton.rest_pose();
    let mut surfaces = Vec::new();
    let mut solved = Vec::new();
    let mut errors = Vec::new();
    let mut scratch = gv_animation::grounded_ik::GroundedScratch::default();

    for _ in 0..12 {
        grounding
            .sample_surfaces_into(skeleton, &pose, model_to_world, &mut surfaces, &mut scratch, |_, position| {
                sample_project_ground(position, &[(region.clone(), terrain_transform)])
            })
            .expect("both feet should sample the route surface");
        assert!(surfaces.iter().all(Option::is_some), "both feet should be over the terrain cell");
        grounding
            .solve_into(
                gv_animation::grounded_ik::GroundedFrame {
                    skeleton,
                    pose: &pose,
                    model_to_world,
                    surfaces: &surfaces,
                    seconds: 0.0078125,
                    weight: 1.0,
                },
                &mut solved,
                &mut scratch,
            )
            .expect("grounded IK should solve the delivery character pose");
    }

    scratch
        .foot_errors_into(skeleton, &solved, model_to_world, &mut errors)
        .expect("solved feet should remain measurable");
    assert_eq!(errors.len(), 2, "both foot contacts should reach grounded IK");
    assert!(errors.iter().all(|(_, error)| *error < 0.02), "foot targets should stay planted: {errors:?}");
}
