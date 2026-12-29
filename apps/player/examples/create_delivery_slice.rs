use glam::{Quat, Vec3};
use gv_core::scene::{
    encode_document, PlayCamera, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
};
use gv_runtime::DeliverySettings;
use std::path::PathBuf;
use uuid::Uuid;

fn main() {
    if let Err(error) = run() {
        eprintln!("Could not create delivery slice: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let root = std::env::args_os().nth(1).map_or_else(|| PathBuf::from("Game-engine/Delivery-Slice"), PathBuf::from);
    let project = gv_project::create(&root, &encode_document(&scene()))?;
    let delivery = DeliverySettings {
        pickup_position: [25.0, 0.95, 500.0],
        delivery_position: [925.0, 0.95, 500.0],
        pickup_radius_m: 5.0,
        delivery_radius_m: 6.0,
        cargo_mass_kg: 24.0,
        cargo_mount_position: [0.0, 0.35, -0.15],
        cargo_object_name: Some("Cargo case".into()),
        time_limit_ticks: 76_800,
        time_score_per_tick: 1,
        integrity_score_per_percent: 25,
    };
    gv_project::write_asset(
        &project,
        std::path::Path::new("assets/delivery.json"),
        delivery.to_json_pretty()?.as_bytes(),
        4096,
    )?;
    gv_project::write_asset(
        &project,
        std::path::Path::new("assets/water.gvwater"),
        b"GWW1 0.25\nbody 480 0 520 1000 1.25 0.0 0.35\n",
        64 * 1024,
    )?;
    gv_project::write_asset(
        &project,
        std::path::Path::new("assets/meshes/delivery-ridge.obj"),
        DELIVERY_RIDGE_OBJ.as_bytes(),
        64 * 1024,
    )?;
    gv_project::write_asset(
        &project,
        std::path::Path::new("assets/meshes/delivery-surfaces.gvc"),
        &delivery_surfaces_gvc(),
        16 * 1024,
    )?;
    gv_project::write_asset(
        &project,
        std::path::Path::new("assets/meshes/delivery-character.gltf"),
        include_bytes!("../../../Game-engine/Delivery-Slice/assets/meshes/delivery-character.gltf"),
        128 * 1024,
    )?;
    println!("Created 1 km delivery project at {}", project.display());
    Ok(())
}

fn scene() -> SceneDocument {
    let mut objects = vec![box_object(
        "Player",
        Vec3::new(25.0, 0.95, 500.0),
        Vec3::new(0.8, 1.8, 0.8),
        [0.18, 0.32, 0.42, 0.0],
        true,
    )];
    objects[0].camera = Some(PlayCamera { yaw: -std::f32::consts::FRAC_PI_2, pitch: -0.18, distance: 12.0, fov: 62.0 });
    let mut ridge = box_object(
        "Delivery ridge · walkable mesh slope",
        Vec3::new(200.0, 0.0, 500.0),
        Vec3::ONE,
        [0.42, 0.35, 0.24, 0.0],
        false,
    );
    ridge.mesh = Some("delivery-ridge.obj".into());
    objects.push(ridge);
    objects.push(box_object(
        "Open ground · 1 km²",
        Vec3::new(500.0, -0.5, 500.0),
        Vec3::new(1000.0, 1.0, 1000.0),
        [0.26, 0.34, 0.22, 0.0],
        false,
    ));
    objects.push(box_object(
        "East slope",
        Vec3::new(220.0, 4.0, 440.0),
        Vec3::new(55.0, 8.0, 48.0),
        [0.42, 0.35, 0.24, 0.0],
        false,
    ));
    objects[3].rotation = Quat::from_rotation_z(0.15);
    objects.push(box_object(
        "West slope",
        Vec3::new(750.0, 4.0, 560.0),
        Vec3::new(55.0, 8.0, 48.0),
        [0.38, 0.31, 0.23, 0.0],
        false,
    ));
    objects[4].rotation = Quat::from_rotation_z(-0.14);
    let mut surfaces = box_object(
        "Soil to mud crossing · terrain materials",
        Vec3::new(320.0, 0.0, 484.0),
        Vec3::ONE,
        [0.24, 0.32, 0.22, 0.0],
        false,
    );
    surfaces.mesh = Some("delivery-surfaces.gvc".into());
    objects.push(surfaces);

    for (name, position, size, color) in [
        ("North rock · 1", Vec3::new(350.0, 1.2, 475.0), Vec3::new(5.0, 2.4, 5.0), [0.34, 0.33, 0.31, 0.0]),
        ("North rock · 2", Vec3::new(610.0, 1.5, 480.0), Vec3::new(7.0, 3.0, 6.0), [0.31, 0.32, 0.30, 0.0]),
        ("South rock · 1", Vec3::new(430.0, 1.0, 525.0), Vec3::new(4.0, 2.0, 5.0), [0.37, 0.34, 0.30, 0.0]),
        ("South rock · 2", Vec3::new(825.0, 1.2, 475.0), Vec3::new(6.0, 2.4, 4.0), [0.32, 0.31, 0.29, 0.0]),
    ] {
        objects.push(box_object(name, position, size, color, false));
    }
    objects.push(box_object(
        "Cargo case",
        Vec3::new(25.0, 0.75, 503.0),
        Vec3::new(1.4, 1.2, 1.0),
        [0.72, 0.28, 0.12, 0.0],
        false,
    ));
    objects.push(box_object(
        "Pickup beacon",
        Vec3::new(25.0, 2.0, 506.0),
        Vec3::new(2.0, 4.0, 2.0),
        [0.10, 0.75, 0.32, 0.0],
        false,
    ));
    objects.push(box_object(
        "Delivery beacon",
        Vec3::new(925.0, 2.0, 505.0),
        Vec3::new(2.0, 4.0, 2.0),
        [0.95, 0.62, 0.12, 0.0],
        false,
    ));
    let mut character = box_object(
        "Delivery character · rigged visual",
        Vec3::new(25.0, 0.95, 500.0),
        Vec3::ONE,
        [1.0, 1.0, 1.0, 0.0],
        false,
    );
    character.mesh = Some("delivery-character.gltf".into());
    objects.push(character);
    SceneDocument {
        objects,
        sun: SunSettings::default(),
        point: PointSettings::default(),
        spot: SpotSettings::default(),
    }
}

fn delivery_surfaces_gvc() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 + 10 * 32 * 32);
    bytes.extend_from_slice(b"GVC1");
    for _z in 0..32 {
        for x in 0..32 {
            bytes.extend_from_slice(&0.0_f32.to_le_bytes());
            bytes.extend_from_slice(if x < 16 { &[255, 0, 0, 0] } else { &[0, 0, 255, 0] });
            bytes.extend_from_slice(&[0, 0]);
        }
    }
    bytes
}

fn box_object(name: &str, position: Vec3, size: Vec3, material: [f32; 4], dynamic_body: bool) -> SceneObject {
    SceneObject {
        id: Uuid::new_v4(),
        parent: None,
        name: name.to_owned(),
        position,
        size,
        rotation: Quat::IDENTITY,
        mesh: None,
        material,
        pbr_override: None,
        dynamic_body,
        script: SceneProgram::default(),
        camera: None,
    }
}

const DELIVERY_RIDGE_OBJ: &str = "# low ridge across the delivery route; ends extend below ground\n\
v -40 -2 -6\n\
v -40 -2 6\n\
v -20 0 -6\n\
v -20 0 6\n\
v -5 5 -6\n\
v -5 5 6\n\
v 5 5 -6\n\
v 5 5 6\n\
v 20 0 -6\n\
v 20 0 6\n\
v 40 -2 -6\n\
v 40 -2 6\n\
f 1 4 3\n\
f 1 2 4\n\
f 3 6 5\n\
f 3 4 6\n\
f 5 8 7\n\
f 5 6 8\n\
f 7 10 9\n\
f 7 8 10\n\
f 9 12 11\n\
f 9 10 12\n";
