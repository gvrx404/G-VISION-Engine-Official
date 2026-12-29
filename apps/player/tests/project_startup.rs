use glam::{Quat, Vec3};
use gv_core::scene::{
    encode_document, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
};
use std::process::Command;
use uuid::Uuid;

fn project_with_mesh(mesh: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("gv-player-startup-{}", Uuid::new_v4()));
    let scene = SceneDocument {
        objects: vec![SceneObject {
            id: Uuid::new_v4(),
            parent: None,
            name: "Player startup object".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: Some(mesh.into()),
            material: [0.6, 0.7, 0.8, 0.],
            pbr_override: None,
            dynamic_body: false,
            script: SceneProgram::default(),
            camera: None,
        }],
        sun: SunSettings::default(),
        point: PointSettings::default(),
        spot: SpotSettings::default(),
    };
    gv_project::create(&root, &encode_document(&scene)).unwrap();
    root
}

#[test]
fn clean_player_process_prepares_valid_project_and_rejects_missing_mesh() {
    let root = project_with_mesh("triangle.obj");
    std::fs::write(root.join("assets/meshes/triangle.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--check-project", root.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(String::from_utf8_lossy(&output.stdout).contains("3 mesh vertex/3 index records"));

    let broken = project_with_mesh("missing.obj");
    let output = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--check-project", broken.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("missing.obj"));
    std::fs::remove_dir_all(root).unwrap();
    std::fs::remove_dir_all(broken).unwrap();
}

#[test]
fn package_cli_publishes_a_player_that_can_validate_the_copied_project() {
    let root = project_with_mesh("triangle.obj");
    let output = root.with_extension("package");
    std::fs::write(root.join("assets/meshes/triangle.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    std::fs::write(root.join("gvision.gvproject"), "GVPJ1\n").unwrap();

    let packaged = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), output.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(packaged.status.success(), "{}", String::from_utf8_lossy(&packaged.stderr));

    let player = output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" });
    let verified = Command::new(&player).args(["--verify-package", output.to_str().unwrap()]).output().unwrap();
    assert!(verified.status.success(), "{}", String::from_utf8_lossy(&verified.stderr));
    let checked = Command::new(player)
        .env_clear()
        .args(["--check-project", output.join("project").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(checked.status.success(), "{}", String::from_utf8_lossy(&checked.stderr));
    let player = output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" });
    let smoked =
        Command::new(player).current_dir(&output).env_clear().args(["--smoke-project", "project"]).output().unwrap();
    assert!(smoked.status.success(), "{}", String::from_utf8_lossy(&smoked.stderr));
    assert!(String::from_utf8_lossy(&smoked.stdout).contains("one fixed tick"));
    assert_eq!(std::fs::read(root.join("gvision.gvproject")).unwrap(), b"GVPJ1\n");
    assert!(!root.join("gvision.gvproject.pre-migration.bak").exists());
    std::fs::remove_dir_all(root).unwrap();
    std::fs::remove_dir_all(output).unwrap();
}

#[test]
fn package_cli_rejects_missing_project_assets_without_publishing() {
    let root = project_with_mesh("missing.obj");
    let output = root.with_extension("broken-package");
    let result = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), output.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("missing.obj"));
    assert!(!output.exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn smoke_cli_rejects_invalid_play_setup_without_opening_a_window() {
    let root = project_with_mesh("triangle.obj");
    let scene_path = gv_project::scene_path(&root);
    let source = std::fs::read_to_string(&scene_path).unwrap();
    let mut scene = gv_core::scene::decode_document(&source).unwrap();
    scene.objects[0].mesh = None;
    scene.objects[0].script = SceneProgram::Links(
        gv_core::visual_script::Script::compile(&[gv_core::visual_script::Link {
            event: gv_core::visual_script::Event::Start,
            condition: Default::default(),
            action: gv_core::visual_script::Action::Impulse([0., 1., 0.]),
        }])
        .unwrap(),
    );
    std::fs::write(scene_path, encode_document(&scene)).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--smoke-project", root.to_str().unwrap()])
        .output()
        .unwrap();

    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("Apply impulse needs a dynamic primitive"));
    std::fs::remove_dir_all(root).unwrap();
}
