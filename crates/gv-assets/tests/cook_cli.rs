use std::{fs, process::Command};

#[test]
fn skin_inspection_and_fingerprint_cli() {
    use gv_assets::gltf_settings::{ClipSelection, SkinImportSettings};
    let dir = std::env::temp_dir().join(format!("gv-skin-cli-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();
    let model = dir.join("model.gltf");
    let settings = dir.join("settings.json");
    fs::write(&model, br#"{"asset":{"version":"2.0"},"nodes":[{}],"skins":[{"joints":[0]}]}"#).unwrap();
    SkinImportSettings::new(0, 0, 0, ClipSelection::All).unwrap().save(&settings).unwrap();
    let cli = env!("CARGO_BIN_EXE_gv-cook");
    let listed = Command::new(cli).arg("--skin-list").arg(&model).arg("0").output().unwrap();
    assert!(listed.status.success());
    assert_eq!(serde_json::from_slice::<serde_json::Value>(&listed.stdout).unwrap(), serde_json::json!([]));
    let key = Command::new(cli).arg("--skin-fingerprint").arg(&model).arg(&settings).output().unwrap();
    assert!(key.status.success());
    assert_eq!(String::from_utf8(key.stdout).unwrap().trim().len(), 64);
    assert!(!Command::new(cli).arg("--skin-list").arg(&model).arg("invalid").status().unwrap().success());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cook_cli_verifies_nested_assets_and_rejects_corruption() {
    let dir = std::env::temp_dir().join(format!("gv-cook-cli-{}", uuid::Uuid::new_v4()));
    let input = dir.join("input");
    fs::create_dir_all(input.join("models")).unwrap();
    fs::write(input.join("models/rock.bin"), [1, 2, 3]).unwrap();
    let pack = dir.join("assets.pack");
    let cli = env!("CARGO_BIN_EXE_gv-cook");
    assert!(Command::new(cli).arg(&input).arg(&pack).status().unwrap().success());
    assert!(Command::new(cli).arg("--verify").arg(&pack).status().unwrap().success());
    let inspected = Command::new(cli).arg("--inspect").arg(&pack).output().unwrap();
    assert!(inspected.status.success());
    let index: serde_json::Value = serde_json::from_slice(&inspected.stdout).unwrap();
    assert_eq!(index["models/rock.bin"]["raw_bytes"], 3);
    assert!(!Command::new(cli).arg(&input).arg(&pack).status().unwrap().success());
    let mut bytes = fs::read(&pack).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&pack, bytes).unwrap();
    let rejected = Command::new(cli).arg("--verify").arg(&pack).output().unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("models/rock.bin"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn clip_cli_cooks_and_preserves_existing_output() {
    use base64::Engine;
    let dir = std::env::temp_dir().join(format!("gv-clip-cli-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();
    let model = dir.join("model.gltf");
    let output = dir.join("clip.gac");
    let data: Vec<u8> = [0f32, 1., 0., 0., 0., 1., 0., 0.].into_iter().flat_map(f32::to_le_bytes).collect();
    let payload = base64::engine::general_purpose::STANDARD.encode(data);
    let source = format!(
        r#"{{
        "asset":{{"version":"2.0"}},"nodes":[{{"name":"root"}}],"skins":[{{"joints":[0]}}],
        "buffers":[{{"byteLength":32,"uri":"data:application/octet-stream;base64,{payload}"}}],
        "bufferViews":[{{"buffer":0,"byteLength":8}},{{"buffer":0,"byteOffset":8,"byteLength":24}}],
        "accessors":[
          {{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
          {{"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}}
        ],
        "animations":[{{"samplers":[{{"input":0,"output":1}}],
          "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}]
    }}"#
    );
    fs::write(&model, source).unwrap();
    let cli = env!("CARGO_BIN_EXE_gv-cook");
    let run = |animation: &str| {
        Command::new(cli).arg("--clip").arg(&model).arg("0").arg(animation).arg(&output).status().unwrap()
    };
    assert!(!run("invalid").success());
    assert!(!run("1").success());
    assert!(!output.exists());
    assert!(run("0").success());
    let bytes = fs::read(&output).unwrap();
    let clip = gv_animation::AnimationClip::from_cooked_bytes(&bytes).unwrap();
    assert_eq!(clip.duration(), 1.);
    assert!(!run("0").success());
    assert_eq!(fs::read(&output).unwrap(), bytes);
    let bound = dir.join("clip.gab");
    assert!(Command::new(cli)
        .arg("--bound-clip")
        .arg(&model)
        .arg("0")
        .arg("0")
        .arg(&bound)
        .status()
        .unwrap()
        .success());
    let skeleton = gv_assets::gltf_skeleton::import_skin(&fs::read(&model).unwrap(), 0).unwrap().skeleton;
    let bound_bytes = fs::read(&bound).unwrap();
    assert!(gv_animation::bound_clip::decode(&bound_bytes, &skeleton).is_ok());
    let batch = dir.join("batch");
    let run_batch = |indices: &str| {
        Command::new(cli).arg("--bound-clips").arg(&model).arg("0").arg(indices).arg(&batch).status().unwrap()
    };
    assert!(!run_batch("0,0").success());
    assert!(!run_batch("1").success());
    assert!(!batch.exists());
    assert!(run_batch("0").success());
    let batch_bytes = fs::read(batch.join("animation-0.gab")).unwrap();
    assert_eq!(batch_bytes, bound_bytes);
    assert!(!run_batch("0").success());
    assert_eq!(fs::read(batch.join("animation-0.gab")).unwrap(), batch_bytes);
    let different = gv_animation::Skeleton::new(vec![gv_animation::Joint {
        name: "different".into(),
        parent: None,
        rest: gv_animation::Transform::IDENTITY,
    }])
    .unwrap();
    assert!(gv_animation::bound_clip::decode(&bound_bytes, &different).is_err());
    assert!(!Command::new(cli)
        .arg("--bound-clip")
        .arg(&model)
        .arg("0")
        .arg("0")
        .arg(&bound)
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read(&bound).unwrap(), bound_bytes);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn help_and_invalid_options_have_distinct_exit_codes() {
    let cli = env!("CARGO_BIN_EXE_gv-cook");
    let help = Command::new(cli).arg("--help").output().unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for option in ["--verify", "--inspect", "--lod-check", "--bound-clip", "--events"] {
        assert!(text.contains(option));
    }
    for args in [vec!["--unknown", "output"], vec!["--verify"], vec!["--events", "input"]] {
        let result = Command::new(cli).args(args).output().unwrap();
        assert_eq!(result.status.code(), Some(2));
        assert!(!result.stderr.is_empty());
    }
}

#[test]
fn dependency_check_rejects_disconnected_cycles() {
    use gv_assets::{dependencies::DependencyGraph, AssetId};
    let id = |n| serde_json::from_value::<AssetId>(serde_json::json!(uuid::Uuid::from_u128(n))).unwrap();
    let dir = std::env::temp_dir().join(format!("gv-deps-cli-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();
    let manifest = dir.join("manifest.json");
    let mut graph = DependencyGraph::default();
    graph.insert(id(1), vec![]);
    graph.insert(id(2), vec![id(3)]);
    graph.insert(id(3), vec![]);
    fs::write(&manifest, graph.manifest_json().unwrap()).unwrap();
    let cli = env!("CARGO_BIN_EXE_gv-cook");
    let valid = Command::new(cli).arg("--dependency-check").arg(&manifest).output().unwrap();
    assert!(valid.status.success());
    let order: Vec<AssetId> = serde_json::from_slice(&valid.stdout).unwrap();
    assert_eq!(order.len(), 3);
    graph.insert(id(3), vec![id(2)]);
    fs::write(&manifest, graph.manifest_json().unwrap()).unwrap();
    let invalid = Command::new(cli).arg("--dependency-check").arg(&manifest).output().unwrap();
    assert_eq!(invalid.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("Cycle"));
    fs::remove_dir_all(dir).unwrap();
}
