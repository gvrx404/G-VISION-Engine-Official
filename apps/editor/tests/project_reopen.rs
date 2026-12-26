use std::process::Command;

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
