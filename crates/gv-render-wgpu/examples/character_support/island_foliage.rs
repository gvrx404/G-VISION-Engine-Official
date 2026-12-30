use super::island_impostor::bake_tree_impostor;
use super::{apply_external_alpha, instanced_model_sections, texture};
use glam::{Quat, Vec3};
use gv_render_wgpu::{
    instanced_mesh::{FoliageWind, InstanceVertex, InstancedMesh, MeshInstance},
    GpuContext,
};
use std::{error::Error, path::Path};
use wgpu::{TextureFormat, TextureFormat::Depth32Float};

pub(super) fn grass_lods(
    gpu: &GpuContext,
    asset_root: &Path,
    instances: &[MeshInstance],
    camera: Vec3,
) -> Result<
    (Vec<InstancedMesh>, Vec<InstancedMesh>, Vec<InstancedMesh>, usize, usize, usize, usize, usize, usize),
    Box<dyn Error>,
> {
    let path = asset_root.join("grass/grass_medium_01/grass_medium_01_lod0.gltf");
    let source = gv_assets::gltf_file::read_gltf_file(&path)
        .map_err(|error| format!("{}: {error}; fetch grass_medium_01 and optimize it", path.display()))?;
    let mut near_mesh =
        gv_assets::gltf_mesh::import_gltf(&source).map_err(|error| format!("{}: {error}", path.display()))?;
    let alpha_path = asset_root.join("grass/grass_medium_01/textures/grass_medium_01_alpha_1k.png");
    let alpha = texture(&alpha_path, false)?;
    apply_external_alpha(&mut near_mesh, &alpha)?;
    let near_triangles = near_mesh.indices.len() / 3;

    let mut ordered = instances.to_vec();
    ordered.sort_by(|left, right| {
        Vec3::from_array(left.position)
            .distance_squared(camera)
            .total_cmp(&Vec3::from_array(right.position).distance_squared(camera))
    });
    let far_instances = ordered.split_off(8000.min(ordered.len()));
    let mid_instances = ordered.split_off(3000.min(ordered.len()));
    let wind = FoliageWind { direction_xz: [0.6, 0.8], strength: 0.18, time_seconds: 1.2 };
    let near = instanced_model_sections(gpu, &near_mesh, &ordered, wind)?;

    let far_path = asset_root.join("grass/grass_medium_01/grass_medium_01_lod_far.gltf");
    let far_source = gv_assets::gltf_file::read_gltf_file(&far_path).map_err(|error| {
        format!("{}: {error}; run the far grass cook command in docs/ISLAND_BENCHMARK.md", far_path.display())
    })?;
    let mut far_mesh =
        gv_assets::gltf_mesh::import_gltf(&far_source).map_err(|error| format!("{}: {error}", far_path.display()))?;
    apply_external_alpha(&mut far_mesh, &alpha)?;
    let mid_triangles = far_mesh.indices.len() / 3;
    let mid = instanced_model_sections(gpu, &far_mesh, &mid_instances, wind)?;
    for mesh in &mid {
        mesh.set_distance_fade(&gpu.queue, Some(([camera.x, camera.z], 160.0, 320.0)))?;
    }
    const VIEWS: usize = 8;
    let mut far_forest = Vec::with_capacity(VIEWS);
    for view in 0..VIEWS {
        let azimuth = view as f32 * std::f32::consts::TAU / VIEWS as f32;
        let (texture, bounds) = bake_tree_impostor(&far_mesh, 256, 384, azimuth, [1.0; 3])?;
        let mut billboard_instances = Vec::new();
        for instance in &far_instances {
            let source_yaw = Quat::from_array(instance.rotation).to_euler(glam::EulerRot::YXZ).0;
            let direction = camera - Vec3::from_array(instance.position);
            let billboard_yaw = direction.x.atan2(direction.z);
            let relative = (billboard_yaw - source_yaw).rem_euclid(std::f32::consts::TAU);
            let selected = ((relative / std::f32::consts::TAU * VIEWS as f32).round() as usize) % VIEWS;
            if selected == view {
                billboard_instances
                    .push(MeshInstance { rotation: Quat::from_rotation_y(billboard_yaw).to_array(), ..*instance });
            }
        }
        let vertices = [
            InstanceVertex { position: [bounds[0], bounds[1], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [0., 1.] },
            InstanceVertex { position: [bounds[2], bounds[1], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [1., 1.] },
            InstanceVertex { position: [bounds[2], bounds[3], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [1., 0.] },
            InstanceVertex { position: [bounds[0], bounds[3], 0.], normal: [0., 0., 1.], color: [1.; 4], uv: [0., 0.] },
        ];
        let mut billboard = InstancedMesh::new(
            gpu,
            &vertices,
            &[0, 1, 2, 0, 2, 3],
            billboard_instances.len().max(1) as u32,
            TextureFormat::Rgba16Float,
            Depth32Float,
        )?;
        billboard.upload(&gpu.queue, &billboard_instances)?;
        billboard.set_texture(gpu, 256, 384, &texture, 0.08)?;
        far_forest.push(billboard);
    }
    Ok((
        near,
        mid,
        far_forest,
        ordered.len(),
        mid_instances.len(),
        far_instances.len(),
        near_triangles,
        mid_triangles,
        2,
    ))
}
