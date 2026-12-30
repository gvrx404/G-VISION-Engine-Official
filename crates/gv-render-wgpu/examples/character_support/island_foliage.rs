use super::{apply_external_alpha, instanced_model_sections, texture};
use glam::Vec3;
use gv_render_wgpu::{
    instanced_mesh::{FoliageWind, InstancedMesh, MeshInstance},
    GpuContext,
};
use std::{error::Error, path::Path};

pub(super) fn grass_lods(
    gpu: &GpuContext,
    asset_root: &Path,
    instances: &[MeshInstance],
    camera: Vec3,
) -> Result<(Vec<InstancedMesh>, Vec<InstancedMesh>, usize, usize, usize, usize), Box<dyn Error>> {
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
    let far_instances = ordered.split_off(3000.min(ordered.len()));
    let wind = FoliageWind { direction_xz: [0.6, 0.8], strength: 0.18, time_seconds: 1.2 };
    let near = instanced_model_sections(gpu, &near_mesh, &ordered, wind)?;

    let far_path = asset_root.join("grass/grass_medium_01/grass_medium_01_lod_far.gltf");
    let far_source = gv_assets::gltf_file::read_gltf_file(&far_path).map_err(|error| {
        format!("{}: {error}; run the far grass cook command in docs/ISLAND_BENCHMARK.md", far_path.display())
    })?;
    let mut far_mesh =
        gv_assets::gltf_mesh::import_gltf(&far_source).map_err(|error| format!("{}: {error}", far_path.display()))?;
    apply_external_alpha(&mut far_mesh, &alpha)?;
    let far_triangles = far_mesh.indices.len() / 3;
    let far = instanced_model_sections(gpu, &far_mesh, &far_instances, wind)?;
    Ok((near, far, ordered.len(), far_instances.len(), near_triangles, far_triangles))
}
