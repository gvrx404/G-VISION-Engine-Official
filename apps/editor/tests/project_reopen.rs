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
    std::fs::write(original.join("studio-scene.gvscene"), "GVSC1\n0 1 0 1 1 1\n").unwrap();
    std::fs::write(meshes.join("sample.obj"), "v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();
    std::fs::rename(&original, &relocated).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_gv-studio"))
        .arg("--check-project")
        .arg(&relocated)
        .output()
        .expect("launch the fresh Studio process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    std::fs::remove_dir_all(&workspace).unwrap();

    assert!(output.status.success(), "Studio failed to reopen relocated project: {stderr}");
    assert!(stdout.contains(&relocated.display().to_string()), "{stdout}");
    assert!(stdout.contains("1 scene object(s)"), "{stdout}");
    assert!(stdout.contains("1 mesh asset(s)"), "{stdout}");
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
