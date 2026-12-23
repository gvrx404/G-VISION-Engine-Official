//! Headless combined scene synchronization and rendering benchmark.
use glam::{DVec2, DVec3, Mat4, Vec3};
use gv_ecs::World;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    partition_scene::{PartitionScene, PartitionTerrainLod, PreparedSceneGeometry, SceneTerrainDetail},
    path_mesh::PathBatch,
    terrain_mesh::TerrainMaterial,
    voxel_surface::{VoxelBatch, VoxelMaterial},
    ForwardRenderer, GpuContext,
};
use gv_terrain::{
    region_codec,
    spline::{ribbon, Bezier},
    IVec2Compat, RegionId, TerrainRegion,
};
use gv_voxel::surface::{LodChunk, SurfaceMesh};
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_entities::{self, EntityRecord, PartitionEntities},
    partition_stream::PartitionStream,
    partition_terrain::PartitionTerrain,
};
use std::{
    collections::{BTreeMap, HashSet},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::{PollType, TextureFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = std::env::temp_dir().join(format!(
        "gv-combined-{}-{}.gvs",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let result = run(&file);
    let _ = std::fs::remove_file(file);
    result
}

fn run(file: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut pack = BTreeMap::new();
    let mut cells = Vec::new();
    for x in 0..2 {
        let region = TerrainRegion::new(RegionId(IVec2Compat { x, y: 0 }), glam::UVec2::splat(65));
        let name = format!("terrain{x}");
        pack.insert(name.clone(), region_codec::encode(&region).ok_or("encode")?);
        cells.push((Cell { x, z: 0 }, CellManifest { assets: vec![name], ..Default::default() }));
    }
    let records: Vec<_> = (0..256)
        .map(|i| EntityRecord {
            id: i + 1,
            position: DVec3::new((i % 16) as f64 * 4., 0.5, (i / 16) as f64 * 4.),
            rotation: glam::Quat::IDENTITY,
            scale: Vec3::ONE,
            mesh: Some("marker.obj".into()),
        })
        .collect();
    pack.insert("entities".into(), partition_entities::encode(&records).ok_or("entities")?);
    pack.insert("marker.obj".into(), b"v 0 0 0\nv 0.5 0 0\nv 0 1 0\nf 1 2 3\n".to_vec());
    cells[0].1.assets.extend(["entities".into(), "marker.obj".into()]);
    std::fs::write(file, gv_assets::stream_pack::encode(&pack)?)?;
    let roots: Vec<_> = cells.iter().map(|(cell, _)| *cell).collect();
    let partition = WorldPartition::new(DVec2::ZERO, 64., cells).ok_or("partition")?;
    let mut stream = PartitionStream::new(partition, file.to_owned(), 2, 8, 1_000_000, 100_000).ok_or("stream")?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while stream.stats().resident < 4 {
        if Instant::now() >= deadline {
            return Err("stream timeout".into());
        }
        stream.update(&roots, 8, 8).ok_or("update")?;
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut terrain = PartitionTerrain::new(65).ok_or("terrain")?;
    terrain.sync(&stream, 8);
    let ribbon = ribbon(
        Bezier { points: [DVec2::ZERO, DVec2::X * 20., DVec2::X * 40., DVec2::X * 60.], width: [3., 3.] },
        1.,
        DVec3::ZERO,
        |_, _| 0.1,
    )
    .ok_or("ribbon")?;
    let paths = PathBatch::build(&[ribbon], TerrainMaterial { color: [0.3; 3], metallic: 0., roughness: 0.9 }, 4.)
        .ok_or("paths")?;
    let n = 129u32;
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for z in 0..n {
        for x in 0..n {
            positions.push([x as f32 * 0.5, 2. + (x as f32 * 0.05).sin(), z as f32 * 0.5]);
            if x + 1 < n && z + 1 < n {
                let a = z * n + x;
                indices.extend_from_slice(&[a, a + n, a + 1, a + 1, a + n, a + n + 1]);
            }
        }
    }
    let voxels = VoxelBatch::build(
        &[(LodChunk { origin: glam::I64Vec3::ZERO, level: 0 }, SurfaceMesh { positions, indices })],
        DVec3::ZERO,
        VoxelMaterial { color: [0.5; 3], metallic: 0., roughness: 0.8, uv_meters: 4. },
    )
    .ok_or("voxels")?;
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("combined benchmark"),
        size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 256, 256)?;
    let mut scene = PartitionScene::default();
    let mut world = World::new();
    let mut entities = PartitionEntities::default();
    if entities.sync(&stream, &mut world, DVec3::ZERO, 1).ok_or("entity sync")?.spawned != 256 {
        return Err("entity activation failed".into());
    }
    let excluded = HashSet::new();
    let detail = SceneTerrainDetail {
        camera: DVec3::new(16., 8., 16.),
        lod: PartitionTerrainLod { first_distance: 30., max_stride: 4, skirt_depth: 1. },
        hysteresis: 0.1,
        radius: Some(200.),
    };
    let static_prepared = [
        PreparedSceneGeometry::new(&paths.vertices, &paths.indices, paths.paths.clone()).ok_or("prepare paths")?,
        PreparedSceneGeometry::new(
            &voxels.vertices,
            &voxels.indices,
            voxels.chunks.iter().map(|(_, r)| r.clone()).collect(),
        )
        .ok_or("prepare voxels")?,
    ];
    let mut edited_vertices = voxels.vertices.clone();
    for edit in [false, true] {
        let mut sync_times = Vec::new();
        let mut wall_times = Vec::new();
        let mut prepare_times = Vec::new();
        let mut rebuilds = 0;
        for frame_index in 0..23 {
            let prep = Instant::now();
            let edited_prepared;
            let prepared = if edit {
                edited_vertices[0].position[1] = 2. + (frame_index % 2) as f32 * 0.1;
                edited_prepared = [
                    static_prepared[0].clone(),
                    PreparedSceneGeometry::new(
                        &edited_vertices,
                        &voxels.indices,
                        voxels.chunks.iter().map(|(_, r)| r.clone()).collect(),
                    )
                    .ok_or("prepare voxels")?,
                ];
                &edited_prepared[..]
            } else {
                &static_prepared[..]
            };
            let prep_ms = prep.elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            let update = scene.sync_with_prepared_geometry(
                &mut renderer,
                &stream,
                &world,
                &excluded,
                &terrain,
                DVec3::ZERO,
                detail,
                prepared,
            )?;
            let sync_ms = start.elapsed().as_secs_f64() * 1000.;
            rebuilds += usize::from(update.rebuilt);
            let eye = detail.camera.as_vec3();
            let mut frame = renderer.frame(&view);
            frame.begin_frame(Camera {
                view: Mat4::look_at_rh(eye, eye + Vec3::new(0., -0.3, 1.), Vec3::Y),
                projection: Mat4::perspective_rh(0.9, 1., 0.1, 200.),
                position: eye,
            })?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
            renderer
                .gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
            if frame_index >= 3 {
                sync_times.push(sync_ms);
                wall_times.push(start.elapsed().as_secs_f64() * 1000.);
                prepare_times.push(prep_ms);
            }
        }
        sync_times.sort_by(f64::total_cmp);
        wall_times.sort_by(f64::total_cmp);
        prepare_times.sort_by(f64::total_cmp);
        println!("{{\"edited\":{edit},\"samples\":20,\"rebuilds_including_warmup\":{rebuilds},\"prepare_p50_ms\":{:.4},\"sync_p50_ms\":{:.4},\"wall_p50_ms\":{:.4},\"wall_p95_ms\":{:.4}}}", prepare_times[9], sync_times[9], wall_times[9], wall_times[18]);
    }
    scene.clear(&mut renderer)?;
    Ok(())
}
