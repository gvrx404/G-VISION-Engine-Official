use std::path::Path;

const USAGE: &str = "Usage: gv-cook <source-directory> <new-pack-file>
       gv-cook --verify|--inspect|--summary <pack-file>
       gv-cook --verify-budget <pack-file> <max-entry-bytes> <max-total-raw-bytes>
       gv-cook --events <source-json> <new-track-file>
       gv-cook --clip|--bound-clip <model> <skin-index> <animation-index> <new-clip-file>
       gv-cook --bound-clips <model> <skin-index> <animation-indices-comma-separated> <new-directory>
       gv-cook --dependency-check <manifest-json>
       gv-cook --skin-list <model> <skin-index>
       gv-cook --skin-fingerprint <model> <settings>
       gv-cook --mesh-fingerprint <model>
       gv-cook --mesh-cook <model> <new-cooked-mesh>
       gv-cook --mesh-verify <cooked-mesh>
       gv-cook --mesh-reimport <model> <asset-id> <ledger-json> <cooked-mesh>
       gv-cook --lod-check <model> <mesh> <primitive> <skin> <animation> <joint-budget> <samples> <max-error> [required-joints-comma-separated]";

fn lod_check(args: &[std::ffi::OsString]) -> Result<bool, String> {
    if !(9..=10).contains(&args.len()) {
        return Err("Usage: gv-cook --lod-check <model> <mesh> <primitive> <skin> <animation> <joint-budget> <samples> <max-error> [required-joints-comma-separated]".into());
    }
    let number = |i: usize| {
        args[i].to_str().and_then(|s| s.parse::<usize>().ok()).ok_or_else(|| format!("Invalid integer at argument {i}"))
    };
    let (mesh, primitive, skin, animation, budget, samples) =
        (number(2)?, number(3)?, number(4)?, number(5)?, number(6)?, number(7)?);
    let tolerance = args[8]
        .to_str()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or("Maximum error must be finite and nonnegative")?;
    if !(2..=256).contains(&samples) {
        return Err("Sample count must be between 2 and 256".into());
    }
    let required = if let Some(value) = args.get(9) {
        value
            .to_str()
            .ok_or("Invalid required joint list")?
            .split(',')
            .map(|part| part.parse::<usize>().map_err(|_| "Invalid required joint index"))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let asset = gv_assets::gltf_animation::import_animated_primitive_file(Path::new(&args[1]), mesh, primitive, skin)?;
    let clip =
        &asset.clips.iter().find(|clip| clip.source_index == animation).ok_or("Animation not found for skin")?.clip;
    let selected = asset.geometry.skin.suggest_lod_joints(budget, &required).map_err(|e| e.to_string())?;
    let layout = gv_animation::skeleton_lod::SkeletonLod::new(&asset.geometry.skin.skeleton.skeleton, &selected)
        .map_err(|e| e.to_string())?;
    let times: Vec<_> = (0..samples).map(|i| clip.duration() * i as f32 / (samples - 1) as f32).collect();
    let error = asset.geometry.measure_clip_lod_error(&layout, clip, &times).map_err(|e| e.to_string())?;
    let passed = error.max_distance <= tolerance;
    println!(
        "{}",
        serde_json::json!({
            "passed": passed, "joint_budget": budget, "retained_joints": layout.source_indices().len(),
            "source_joints": asset.geometry.skin.skeleton.skeleton.joints().len(), "retained_indices": selected,
            "samples": error.samples, "vertices": error.vertices, "max_error": error.max_distance,
            "rms_error": error.rms_distance, "worst_time": error.worst_time, "tolerance": tolerance
        })
    );
    Ok(passed)
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return;
    }
    let known = [
        "--lod-check",
        "--dependency-check",
        "--clip",
        "--bound-clip",
        "--bound-clips",
        "--skin-fingerprint",
        "--mesh-fingerprint",
        "--mesh-cook",
        "--mesh-verify",
        "--mesh-reimport",
        "--skin-list",
        "--events",
        "--inspect",
        "--summary",
        "--verify-budget",
        "--verify",
    ];
    if let Some(first) = args.first().and_then(|arg| arg.to_str()) {
        if first.starts_with("--") && !known.contains(&first) {
            eprintln!("Unknown option {first}\n{USAGE}");
            std::process::exit(2);
        }
        if matches!(first, "--events" | "--inspect" | "--summary" | "--verify")
            && args.len() != if first == "--events" { 3 } else { 2 }
        {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
    if args.first().is_some_and(|arg| arg == "--dependency-check") {
        if args.len() != 2 {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
        let result = (|| -> Result<_, String> {
            use std::io::Read;
            let mut json = String::new();
            std::fs::File::open(&args[1])
                .map_err(|e| e.to_string())?
                .take(16 * 1024 * 1024 + 1)
                .read_to_string(&mut json)
                .map_err(|e| e.to_string())?;
            let graph = gv_assets::dependencies::DependencyGraph::from_manifest_json(&json)?;
            graph.validate_all().map_err(|e| format!("{e:?}"))
        })();
        match result {
            Ok(order) => println!("{}", serde_json::to_string(&order).unwrap()),
            Err(error) => {
                eprintln!("Dependency validation failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--lod-check") {
        match lod_check(&args) {
            Ok(true) => return,
            Ok(false) => std::process::exit(1),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
    }
    if args.first().is_some_and(|arg| arg == "--bound-clips") {
        let result = (|| -> Result<(), String> {
            if args.len() != 5 {
                return Err("Usage: gv-cook --bound-clips <model> <skin-index> <indices> <new-directory>".into());
            }
            let skin = args[2].to_str().and_then(|s| s.parse::<usize>().ok()).ok_or("Invalid skin index")?;
            let indices = args[3]
                .to_str()
                .ok_or("Invalid animation indices")?
                .split(',')
                .map(|s| s.parse::<usize>().map_err(|_| "Invalid animation index"))
                .collect::<Result<Vec<_>, _>>()?;
            let source = gv_assets::gltf_file::read_gltf_file(Path::new(&args[1]))?;
            let clips = gv_assets::gltf_animation::cook_bound_clips(&source, skin, &indices)?;
            let directory = Path::new(&args[4]);
            std::fs::create_dir(directory).map_err(|e| e.to_string())?;
            let mut created = Vec::new();
            let write = (|| -> Result<(), String> {
                use std::io::Write;
                for clip in clips {
                    let path = directory.join(format!("animation-{}.gab", clip.source_index));
                    let mut file = std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&path)
                        .map_err(|e| e.to_string())?;
                    created.push(path);
                    file.write_all(&clip.bytes).and_then(|()| file.sync_all()).map_err(|e| e.to_string())?;
                }
                Ok(())
            })();
            if write.is_err() {
                for path in created {
                    let _ = std::fs::remove_file(path);
                }
                let _ = std::fs::remove_dir(directory);
            }
            write
        })();
        if let Err(error) = result {
            eprintln!("Batch animation cooking failed: {error}");
            std::process::exit(1);
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--clip" || arg == "--bound-clip") {
        if args.len() != 5 {
            eprintln!("Usage: gv-cook --clip|--bound-clip <model.gltf|model.glb> <skin-index> <animation-index> <new-clip-file>");
            std::process::exit(2);
        }
        let index = |arg: &std::ffi::OsStr| arg.to_str().and_then(|s| s.parse::<usize>().ok());
        let (Some(skin), Some(animation)) = (index(&args[2]), index(&args[3])) else {
            eprintln!("Skin and animation indices must be nonnegative integers");
            std::process::exit(2);
        };
        let cooked = if args[0] == "--bound-clip" {
            gv_assets::gltf_animation::cook_bound_clip_file(Path::new(&args[1]), skin, animation)
        } else {
            gv_assets::gltf_animation::cook_clip_file(Path::new(&args[1]), skin, animation)
        };
        let result = cooked.and_then(|bytes| {
            use std::io::Write;
            let path = Path::new(&args[4]);
            let mut file =
                std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| e.to_string())?;
            if let Err(error) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
                drop(file);
                let _ = std::fs::remove_file(path);
                return Err(error.to_string());
            }
            Ok(())
        });
        if let Err(error) = result {
            eprintln!("Animation clip cooking failed: {error}");
            std::process::exit(1);
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--skin-fingerprint") {
        if args.len() != 3 {
            eprintln!("Usage: gv-cook --skin-fingerprint <model.gltf|model.glb> <settings.json>");
            std::process::exit(2);
        }
        let result = gv_assets::gltf_settings::SkinImportSettings::load(Path::new(&args[2]))
            .and_then(|settings| settings.fingerprint_file(Path::new(&args[1])));
        match result {
            Ok(key) => println!("{}", key.hex()),
            Err(error) => {
                eprintln!("Fingerprint failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--mesh-fingerprint") {
        if args.len() != 2 {
            eprintln!("Usage: gv-cook --mesh-fingerprint <model.gltf|model.glb>");
            std::process::exit(2);
        }
        match gv_assets::gltf_reimport::prepare_static_file(Path::new(&args[1])) {
            Ok(prepared) => println!("{}", prepared.fingerprint().hex()),
            Err(error) => {
                eprintln!("Fingerprint failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--mesh-cook") {
        let result = (|| -> Result<_, String> {
            if args.len() != 3 {
                return Err("Usage: gv-cook --mesh-cook <model.gltf|model.glb> <new-cooked-mesh>".into());
            }
            let prepared = gv_assets::gltf_reimport::prepare_static_file(Path::new(&args[1]))?;
            let mesh = prepared.import()?;
            let encoded = gv_assets::mesh_asset::encode(&mesh)?;
            let decoded = gv_assets::mesh_asset::decode(&encoded)?;
            if decoded.vertices.len() != mesh.vertices.len() || decoded.indices != mesh.indices {
                return Err("Cooked mesh round-trip validation failed".into());
            }
            let output = Path::new(&args[2]);
            if output.exists() {
                return Err("Cooked mesh output already exists".into());
            }
            let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
            let temp = parent.join(format!(".gv-mesh-{}.tmp", uuid::Uuid::new_v4()));
            let result = (|| -> std::io::Result<()> {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
                file.write_all(&encoded)?;
                file.sync_all()?;
                std::fs::hard_link(&temp, output)
            })();
            let _ = std::fs::remove_file(temp);
            result.map_err(|error| error.to_string())?;
            let max_emissive = mesh.vertices.iter().map(|vertex| vertex.emissive.max_element()).fold(0.0, f32::max);
            Ok(serde_json::json!({"vertices": mesh.vertices.len(), "indices": mesh.indices.len(),
                "sections": mesh.sections.len(), "bytes": encoded.len(), "max_emissive": max_emissive,
                "fingerprint": prepared.fingerprint().hex()}))
        })();
        match result {
            Ok(summary) => println!("{}", serde_json::to_string_pretty(&summary).unwrap()),
            Err(error) => {
                eprintln!("Mesh cooking failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--mesh-verify") {
        let result = (|| -> Result<_, String> {
            if args.len() != 2 {
                return Err("Usage: gv-cook --mesh-verify <cooked-mesh>".into());
            }
            use std::io::Read;
            let mut bytes = Vec::new();
            std::fs::File::open(Path::new(&args[1]))
                .map_err(|error| error.to_string())?
                .take(256 * 1024 * 1024 + 1)
                .read_to_end(&mut bytes)
                .map_err(|error| error.to_string())?;
            let mesh = gv_assets::mesh_asset::decode(&bytes)?;
            let max_emissive = mesh.vertices.iter().map(|vertex| vertex.emissive.max_element()).fold(0.0, f32::max);
            Ok(serde_json::json!({"valid": true, "vertices": mesh.vertices.len(), "indices": mesh.indices.len(),
                "sections": mesh.sections.len(), "bytes": bytes.len(), "max_emissive": max_emissive}))
        })();
        match result {
            Ok(summary) => println!("{}", serde_json::to_string_pretty(&summary).unwrap()),
            Err(error) => {
                eprintln!("Cooked mesh verification failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--mesh-reimport") {
        let result = (|| -> Result<_, String> {
            if args.len() != 5 {
                return Err(
                    "Usage: gv-cook --mesh-reimport <model.gltf|model.glb> <asset-id> <ledger.json> <mesh.gvm>".into(),
                );
            }
            let id = args[2]
                .to_str()
                .ok_or("Invalid asset ID")?
                .parse::<gv_assets::AssetId>()
                .map_err(|error| format!("Invalid asset ID: {error}"))?;
            let outcome = gv_assets::gltf_reimport::reimport_static_file(
                Path::new(&args[1]),
                id,
                Path::new(&args[3]),
                Path::new(&args[4]),
            )?;
            Ok(serde_json::json!({"outcome": match outcome {
                gv_assets::gltf_settings::ImportOutcome::Reused => "reused",
                gv_assets::gltf_settings::ImportOutcome::Published => "published",
            }}))
        })();
        match result {
            Ok(summary) => println!("{}", serde_json::to_string_pretty(&summary).unwrap()),
            Err(error) => {
                eprintln!("Mesh reimport failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--skin-list") {
        if args.len() != 3 {
            eprintln!("Usage: gv-cook --skin-list <model.gltf|model.glb> <skin-index>");
            std::process::exit(2);
        }
        let Some(skin) = args[2].to_str().and_then(|value| value.parse::<usize>().ok()) else {
            eprintln!("Skin index must be a nonnegative integer");
            std::process::exit(2);
        };
        match gv_assets::gltf_animation::list_skin_animations_file(Path::new(&args[1]), skin) {
            Ok(clips) => println!("{}", serde_json::to_string_pretty(&clips).unwrap()),
            Err(error) => {
                eprintln!("Skin inspection failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.len() == 3 && args[0] == "--events" {
        if let Err(error) = gv_assets::animation_events::cook_file(Path::new(&args[1]), Path::new(&args[2])) {
            eprintln!("Animation event cooking failed: {error}");
            std::process::exit(1);
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--verify-budget") {
        let result = (|| -> Result<_, String> {
            if args.len() != 4 {
                return Err(USAGE.into());
            }
            let entry = args[2].to_str().and_then(|s| s.parse::<usize>().ok()).ok_or("Invalid entry budget")?;
            let total = args[3].to_str().and_then(|s| s.parse::<u64>().ok()).ok_or("Invalid total budget")?;
            gv_assets::cook::verify_pack_budget(Path::new(&args[1]), entry, total).map_err(|e| e.to_string())
        })();
        match result {
            Ok(stats) => println!("{}", serde_json::to_string_pretty(&stats).unwrap()),
            Err(error) => {
                eprintln!("Pack budget verification failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.len() == 2 && args[0] == "--summary" {
        let result = (|| -> std::io::Result<_> {
            let pack = gv_assets::stream_pack::StreamPack::open_buffered(std::fs::File::open(Path::new(&args[1]))?)?;
            pack.stats()
        })();
        match result {
            Ok(stats) => println!("{}", serde_json::to_string_pretty(&stats).unwrap()),
            Err(error) => {
                eprintln!("Pack summary failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.len() == 2 && args[0] == "--inspect" {
        match gv_assets::cook::inspect_pack(Path::new(&args[1])) {
            Ok(entries) => println!("{}", serde_json::to_string_pretty(&entries).unwrap()),
            Err(error) => {
                eprintln!("Pack inspection failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.len() == 2 && args[0] == "--verify" {
        match gv_assets::cook::verify_checksummed_pack(Path::new(&args[1]), 256 * 1024 * 1024) {
            Ok(count) => println!("Verified {count} entries"),
            Err(error) => {
                eprintln!("Pack verification failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.len() != 2 {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }
    if let Err(error) = gv_assets::cook::cook_directory(Path::new(&args[0]), Path::new(&args[1]), 256 * 1024 * 1024) {
        eprintln!("Asset cooking failed: {error}");
        std::process::exit(1);
    }
}
