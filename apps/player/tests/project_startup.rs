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

fn project_with_primitive(name: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("gv-player-{name}-{}", Uuid::new_v4()));
    let scene = SceneDocument {
        objects: vec![SceneObject {
            id: Uuid::new_v4(),
            parent: None,
            name: "Packaged primitive".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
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

fn write_external_gltf_triangle(root: &std::path::Path) {
    let mut buffer = Vec::new();
    for value in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
        buffer.extend_from_slice(&value.to_le_bytes());
    }
    for value in [0f32, 0., 1., 0., 0., 1.] {
        buffer.extend_from_slice(&value.to_le_bytes());
    }
    for value in [0u16, 1, 2] {
        buffer.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(root.join("assets/meshes/mesh.bin"), buffer).unwrap();
    std::fs::write(root.join("assets/meshes/albedo.png"), include_bytes!("../../../assets/g-vision-logo.png")).unwrap();
    std::fs::write(
        root.join("assets/meshes/model.gltf"),
        br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":66}],"bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":6}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],"images":[{"uri":"albedo.png"}],"textures":[{"source":0}],"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}"#,
    )
    .unwrap();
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
    let root = project_with_mesh("triangle.OBJ");
    let output = root.with_extension("package");
    std::fs::write(root.join("assets/meshes/triangle.OBJ"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    std::fs::write(root.join("gvision.gvproject"), "GVPJ1\n").unwrap();

    let packaged = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), output.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(packaged.status.success(), "{}", String::from_utf8_lossy(&packaged.stderr));
    let inventory: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("PACKAGE.json")).unwrap()).unwrap();
    assert!(inventory["dependencies"][0].as_str().unwrap().ends_with(".gvm"));
    assert!(!output.join("project/assets/meshes/triangle.OBJ").exists());

    let player = output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" });
    let verified =
        Command::new(&player).env_clear().args(["--verify-package", output.to_str().unwrap()]).output().unwrap();
    assert!(verified.status.success(), "{}", String::from_utf8_lossy(&verified.stderr));
    let checked = Command::new(player)
        .env_clear()
        .args(["--check-project", output.join("project").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(checked.status.success(), "{}", String::from_utf8_lossy(&checked.stderr));
    assert_eq!(std::fs::read(root.join("gvision.gvproject")).unwrap(), b"GVPJ1\n");
    assert!(!root.join("gvision.gvproject.pre-migration.bak").exists());
    std::fs::remove_dir_all(root).unwrap();
    std::fs::remove_dir_all(output).unwrap();
}

#[test]
fn package_cli_includes_and_validates_external_gltf_buffers() {
    let root = project_with_mesh("model.gltf");
    let output = root.with_extension("gltf-package");
    let repeated = root.with_extension("gltf-package-repeat");
    write_external_gltf_triangle(&root);
    let source_scene_path = root.join("studio-scene.gvscene");
    let source_scene = std::fs::read(&source_scene_path).unwrap();

    let packaged = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), output.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(packaged.status.success(), "{}", String::from_utf8_lossy(&packaged.stderr));
    let inventory: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("PACKAGE.json")).unwrap()).unwrap();
    assert_eq!(inventory["dependencies"].as_array().unwrap().len(), 1);
    let cooked_dependency = inventory["dependencies"][0].as_str().unwrap();
    assert!(cooked_dependency.ends_with(".gvm"));
    for source_only in ["model.gltf", "mesh.bin", "albedo.png"] {
        assert!(!output.join("project/assets/meshes").join(source_only).exists());
    }
    let repeated_package = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), repeated.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(repeated_package.status.success(), "{}", String::from_utf8_lossy(&repeated_package.stderr));
    assert_eq!(
        std::fs::read(output.join("PACKAGE.json")).unwrap(),
        std::fs::read(repeated.join("PACKAGE.json")).unwrap()
    );
    assert_eq!(
        std::fs::read(output.join(cooked_dependency)).unwrap(),
        std::fs::read(repeated.join(cooked_dependency)).unwrap()
    );
    let cooked = gv_assets::mesh_asset::decode(&std::fs::read(output.join(cooked_dependency)).unwrap()).unwrap();
    assert!(cooked.sections.iter().any(|section| section.base_color.is_some()));
    let verified = Command::new(output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" }))
        .env_clear()
        .args(["--verify-package", output.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(verified.status.success(), "{}", String::from_utf8_lossy(&verified.stderr));
    let opened = Command::new(output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" }))
        .env_clear()
        .args(["--check-project", output.join("project").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(opened.status.success(), "{}", String::from_utf8_lossy(&opened.stderr));
    assert_eq!(std::fs::read(source_scene_path).unwrap(), source_scene);
    std::fs::remove_dir_all(root).unwrap();
    std::fs::remove_dir_all(output).unwrap();
    std::fs::remove_dir_all(repeated).unwrap();
}

#[test]
fn package_cli_preserves_and_opens_terrain_cells() {
    let root = project_with_mesh("region.gvc");
    let output = root.with_extension("terrain-package");
    let mut cell = vec![0u8; 4 + 10 * 32 * 32];
    cell[..4].copy_from_slice(b"GVC1");
    std::fs::write(root.join("assets/meshes/region.gvc"), &cell).unwrap();

    let packaged = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), output.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(packaged.status.success(), "{}", String::from_utf8_lossy(&packaged.stderr));
    let inventory: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("PACKAGE.json")).unwrap()).unwrap();
    assert_eq!(inventory["dependencies"], serde_json::json!(["project/assets/meshes/region.gvc"]));
    assert_eq!(std::fs::read(output.join("project/assets/meshes/region.gvc")).unwrap(), cell);
    let opened = Command::new(output.join(if cfg!(windows) { "gv-player.exe" } else { "gv-player" }))
        .env_clear()
        .args(["--check-project", output.join("project").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(opened.status.success(), "{}", String::from_utf8_lossy(&opened.stderr));
    std::fs::remove_dir_all(root).unwrap();
    std::fs::remove_dir_all(output).unwrap();
}

#[test]
fn package_cli_rejects_extra_arguments_without_creating_output() {
    let root = project_with_primitive("package-args");
    let output = root.with_extension("package");

    let result = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--package", root.to_str().unwrap(), output.to_str().unwrap(), "unexpected"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("Usage: gv-player --package"));
    assert!(!output.exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn project_cli_modes_reject_missing_or_extra_roots_before_startup() {
    let root = project_with_primitive("project-args");
    let executable = env!("CARGO_BIN_EXE_gv-player");
    for args in [
        vec!["--project"],
        vec!["--project", root.to_str().unwrap(), "unexpected"],
        vec!["--check-project"],
        vec!["--check-project", root.to_str().unwrap(), "unexpected"],
    ] {
        let context = format!("{args:?}");
        let result = Command::new(executable).args(args).output().unwrap();
        assert_eq!(result.status.code(), Some(2), "unexpected status for args {context}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("exactly one project folder"),
            "unexpected stderr for args {context}"
        );
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn verify_package_cli_rejects_extra_arguments_before_reading_package() {
    let result = Command::new(env!("CARGO_BIN_EXE_gv-player"))
        .args(["--verify-package", "missing-package", "unexpected"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("Usage: gv-player --verify-package"));
}
