use std::process::Command;

#[test]
fn fresh_studio_process_accepts_delivery_project_with_skinned_character() {
    let project = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Game-engine/Delivery-Slice");
    let output = Command::new(env!("CARGO_BIN_EXE_gv-studio"))
        .arg("--check-project")
        .arg(&project)
        .output()
        .expect("launch Studio project preflight");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(output.status.success(), "Studio rejected delivery project: {stderr}");
    assert!(stdout.contains("14 scene object(s)"), "{stdout}");
    assert!(stdout.contains("mesh asset(s)"), "{stdout}");
}

#[test]
fn fresh_studio_process_opens_a_relocated_project_and_discovers_its_meshes() {
    let workspace = std::env::temp_dir().join(format!("gv-project-process-{}", uuid::Uuid::new_v4()));
    let original = workspace.join("Original");
    let relocated = workspace.join("Relocated Project");
    let meshes = original.join("assets/meshes");
    let scenes = original.join("assets/scenes");
    std::fs::create_dir_all(&meshes).unwrap();
    std::fs::create_dir_all(&scenes).unwrap();
    std::fs::write(original.join("gvision.gvproject"), "GVPJ1\n").unwrap();
    std::fs::write(
        original.join("studio-scene.gvscene"),
        "GVSC8\n00000000-0000-0000-0000-000000000001\t-\t0 0 0 1 1 1 0 0 0 1\tSample\tsample.obj\t0.7 0.7 0.7 0\n",
    )
    .unwrap();
    std::fs::write(meshes.join("sample.obj"), "v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();
    std::fs::rename(&original, &relocated).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_gv-studio"))
        .arg("--check-project")
        .arg(&relocated)
        .output()
        .expect("launch the fresh Studio process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(output.status.success(), "Studio failed to reopen relocated project: {stderr}");
    assert!(stdout.contains(&relocated.display().to_string()), "{stdout}");
    assert!(stdout.contains("1 scene object(s)"), "{stdout}");
    assert!(stdout.contains("1 mesh asset(s)"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(relocated.join("gvision.gvproject")).unwrap(),
        "GVPJ2\nstartup_scene=studio-scene.gvscene\n"
    );
    assert_eq!(std::fs::read(relocated.join("gvision.gvproject.pre-migration.bak")).unwrap(), b"GVPJ1\n");
    std::fs::remove_dir_all(&workspace).unwrap();
}

#[test]
fn fresh_studio_process_rejects_a_corrupted_referenced_mesh() {
    let project = std::env::temp_dir().join(format!("gv-project-corrupt-mesh-process-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(project.join("assets/meshes")).unwrap();
    std::fs::create_dir_all(project.join("assets/scenes")).unwrap();
    std::fs::write(project.join("gvision.gvproject"), "GVPJ1\n").unwrap();
    std::fs::write(
        project.join("studio-scene.gvscene"),
        "GVSC8\n00000000-0000-0000-0000-000000000001\t-\t0 0 0 1 1 1 0 0 0 1\tSample\tsample.obj\t0.7 0.7 0.7 0\n",
    )
    .unwrap();
    std::fs::write(project.join("assets/meshes/sample.obj"), "not a mesh").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_gv-studio"))
        .arg("--check-project")
        .arg(&project)
        .output()
        .expect("launch the fresh Studio process");
    let stderr = String::from_utf8_lossy(&output.stderr);
    std::fs::remove_dir_all(project).unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr.contains("Project asset preflight failed"), "{stderr}");
    assert!(stderr.contains("sample.obj"), "{stderr}");
}

#[test]
fn fresh_studio_process_rejects_a_corrupted_project_scene() {
    let project = std::env::temp_dir().join(format!("gv-project-corrupt-process-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(project.join("assets/meshes")).unwrap();
    std::fs::create_dir_all(project.join("assets/scenes")).unwrap();
    std::fs::write(project.join("gvision.gvproject"), "GVPJ1\n").unwrap();
    std::fs::write(project.join("studio-scene.gvscene"), "not a scene document").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_gv-studio"))
        .arg("--check-project")
        .arg(&project)
        .output()
        .expect("launch the fresh Studio process");
    let stderr = String::from_utf8_lossy(&output.stderr);
    std::fs::remove_dir_all(project).unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr.contains("Could not open startup project"), "{stderr}");
}

#[test]
fn opened_project_mesh_uses_shared_asset_loader_and_viewport_batch() {
    use glam::{Quat, Vec3};
    use gv_core::scene::{
        encode_document, scene_world_transforms, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings,
        SunSettings,
    };

    let project = std::env::temp_dir().join(format!("gv-project-render-batch-{}", uuid::Uuid::new_v4()));
    let object = SceneObject {
        id: uuid::Uuid::new_v4(),
        parent: None,
        name: "Runtime mesh".into(),
        position: Vec3::new(2., 3., 4.),
        size: Vec3::splat(2.),
        rotation: Quat::IDENTITY,
        mesh: Some("triangle.obj".into()),
        material: [0.6, 0.7, 0.8, 0.1],
        pbr_override: Some([0.4, 0.6]),
        dynamic_body: false,
        script: SceneProgram::default(),
        camera: None,
    };
    let mut duplicate = object.clone();
    duplicate.id = uuid::Uuid::new_v4();
    duplicate.name = "Runtime mesh duplicate".into();
    duplicate.position.x = 5.;
    let primitive = SceneObject {
        id: uuid::Uuid::new_v4(),
        parent: None,
        name: "Runtime primitive".into(),
        position: Vec3::new(-2., 0., 1.),
        size: Vec3::new(2., 4., 6.),
        rotation: Quat::IDENTITY,
        mesh: None,
        material: [0.1, 0.2, 0.3, 0.],
        pbr_override: None,
        dynamic_body: false,
        script: SceneProgram::default(),
        camera: None,
    };
    let terrain_cell = SceneObject {
        id: uuid::Uuid::new_v4(),
        parent: None,
        name: "Runtime terrain cell".into(),
        position: Vec3::new(0., -1., 0.),
        size: Vec3::ONE,
        rotation: Quat::IDENTITY,
        mesh: Some("terrain.gvc".into()),
        material: [1.; 4],
        pbr_override: None,
        dynamic_body: false,
        script: SceneProgram::default(),
        camera: None,
    };
    let scene = encode_document(&SceneDocument {
        objects: vec![object, duplicate, primitive, terrain_cell],
        sun: SunSettings::default(),
        point: PointSettings::default(),
        spot: SpotSettings::default(),
    });
    gv_project::create(&project, &scene).unwrap();
    std::fs::write(project.join("assets/meshes/triangle.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    std::fs::write(project.join("assets/meshes/terrain.gvc"), gv_editor::Cell::default().encode()).unwrap();

    let opened = gv_project::open_document(&project).unwrap();
    let render_data = gv_viewport::prepare_project_scene(&opened.root, &opened.scene).unwrap();
    assert_eq!(render_data.mesh_local_half_extents.len(), opened.scene.objects.len());
    let triangle_half = render_data.mesh_local_half_extents[0].unwrap();
    assert!((triangle_half.x - 0.5).abs() < 0.00001 && (triangle_half.y - 0.5).abs() < 0.00001);
    assert!(render_data.mesh_local_half_extents[2].is_none());
    let physics = gv_runtime::box_world_for_scene(&opened.scene.objects, &render_data.mesh_local_half_extents).unwrap();
    assert!((physics.bodies()[0].half.x - 1.).abs() < 0.00001);
    assert!((physics.bodies()[0].half.y - 1.).abs() < 0.00001);
    assert!(scene_world_transforms(&opened.scene.objects).is_some());
    assert_eq!(render_data.boxes.len(), 1);
    assert_eq!(render_data.boxes[0].center, [-2., 0., 1.]);
    assert_eq!(render_data.boxes[0].half_size, [1., 2., 3.]);
    assert!(render_data.mesh_vertices.len() > 6);
    assert_eq!(render_data.mesh_vertices[1].position, [4., 3., 4.]);
    assert_eq!(render_data.mesh_vertices[4].position, [7., 3., 4.]);
    assert_eq!(render_data.mesh_vertices[0].material, [0.6, 0.7, 0.8, 0.1]);
    assert_eq!(render_data.mesh_vertices[0].pbr, [0.4, 0.6]);
    assert_eq!(&render_data.mesh_indices[..6], [0, 1, 2, 3, 4, 5]);
    assert!(render_data.mesh_indices.len() > 6);
    assert_eq!(render_data.mesh_sections.len(), 1);
    assert_eq!(render_data.mesh_sections[0].indices, 0..render_data.mesh_indices.len() as u32);
    let mut invalid_scene = opened.scene.clone();
    invalid_scene.objects[0].mesh = Some("missing.obj".into());
    assert!(gv_viewport::prepare_project_scene(&opened.root, &invalid_scene).err().unwrap().contains("missing.obj"));
    std::fs::remove_dir_all(project).unwrap();
}
