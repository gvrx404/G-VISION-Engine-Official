use crate::{
    instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance},
    GpuContext, GpuError,
};
use gv_assets::mesh::Mesh;
use gv_ecs::{Entity, Transform, World};
use gv_world::{partition_entities::MeshAsset, partition_stream::PartitionStream};
use std::collections::{BTreeMap, HashMap, HashSet};
use wgpu::TextureFormat;

struct Batch {
    mesh: InstancedMesh,
    vertices: Vec<InstanceVertex>,
    indices: Vec<u32>,
    instances: Vec<MeshInstance>,
    capacity: u32,
}

#[derive(Default)]
pub struct FoliageUpdate {
    pub batches: usize,
    pub instances: usize,
    /// Batches whose instance transforms were uploaded during this sync.
    pub uploaded_batches: usize,
    /// Instance transforms written to GPU buffers during this sync.
    pub uploaded_instances: usize,
    /// Entities successfully assigned to the foliage pass.
    pub instanced: HashSet<Entity>,
    pub fallback: Vec<Entity>,
    pub pending: Vec<Entity>,
}

/// Opt-in GPU instancing for simple vertex-colored streamed foliage.
pub struct PartitionFoliage {
    stream_id: Option<u64>,
    hierarchy: gv_ecs::hierarchy::HierarchyCache,
    batches: HashMap<String, Batch>,
    color_format: TextureFormat,
    depth_format: TextureFormat,
}

fn convert(mesh: &Mesh) -> Option<(Vec<InstanceVertex>, Vec<u32>)> {
    if !mesh.sections.is_empty() || mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return None;
    }
    if mesh.vertices.iter().any(|v| {
        v.pbr != [0., 1.]
            || v.emissive != glam::Vec3::ZERO
            || v.alpha != [1., 0.]
            || v.double_sided
            || !v.position.is_finite()
            || !v.normal.is_finite()
            || !v.color.is_finite()
            || !v.uv.is_finite()
    }) {
        return None;
    }
    let vertices = mesh
        .vertices
        .iter()
        .map(|v| InstanceVertex {
            position: v.position.to_array(),
            normal: v.normal.to_array(),
            color: [v.color.x, v.color.y, v.color.z, 1.],
            uv: v.uv.to_array(),
        })
        .collect();
    Some((vertices, mesh.indices.clone()))
}

fn instance(t: &Transform) -> Option<MeshInstance> {
    if !t.translation.is_finite()
        || !t.rotation.is_finite()
        || (t.rotation.length_squared() - 1.).abs() > 0.001
        || !t.scale.is_finite()
        || t.scale.min_element() <= 0.
        || (t.scale.max_element() - t.scale.min_element()) > t.scale.max_element() * 1e-5
    {
        return None;
    }
    Some(MeshInstance { position: t.translation.to_array(), scale: t.scale.x, rotation: t.rotation.to_array() })
}

impl PartitionFoliage {
    pub fn new(color_format: TextureFormat, depth_format: TextureFormat) -> Self {
        Self { stream_id: None, hierarchy: Default::default(), batches: HashMap::new(), color_format, depth_format }
    }

    /// Unsupported resident entities are returned for rendering through the full material path.
    pub fn sync(
        &mut self,
        gpu: &GpuContext,
        stream: &PartitionStream,
        world: &World,
    ) -> Result<FoliageUpdate, GpuError> {
        if self.stream_id != Some(stream.id()) {
            self.batches.clear();
            self.stream_id = Some(stream.id());
        }
        let matrices = self.hierarchy.update(world).ok_or(GpuError::Frame("invalid ECS hierarchy"))?;
        let mut result = FoliageUpdate::default();
        let mut groups: BTreeMap<String, Vec<MeshInstance>> = BTreeMap::new();
        let mut entities: Vec<_> = world.pairs::<Transform, MeshAsset>().collect();
        entities.sort_unstable_by_key(|(e, _, _)| e.0);
        let mut unsupported = HashSet::new();
        for (entity, _, asset) in entities {
            let Some(bytes) = stream.asset(&asset.0) else {
                result.pending.push(entity);
                continue;
            };
            let Some(placement) =
                matrices.get(&entity).copied().and_then(gv_ecs::hierarchy::positive_trs).as_ref().and_then(instance)
            else {
                result.fallback.push(entity);
                continue;
            };
            if !self.batches.contains_key(&asset.0) && !unsupported.contains(&asset.0) {
                let mesh = if asset.0.ends_with(".obj") {
                    std::str::from_utf8(bytes).ok().and_then(|s| gv_assets::mesh::import_obj(s).ok())
                } else if asset.0.ends_with(".glb") || asset.0.ends_with(".gltf") {
                    gv_assets::gltf_mesh::import_gltf(bytes).ok()
                } else {
                    None
                };
                if let Some((vertices, indices)) = mesh.as_ref().and_then(convert) {
                    let mesh = InstancedMesh::new(gpu, &vertices, &indices, 1, self.color_format, self.depth_format)?;
                    self.batches
                        .insert(asset.0.clone(), Batch { mesh, vertices, indices, instances: Vec::new(), capacity: 1 });
                } else {
                    unsupported.insert(asset.0.clone());
                }
            }
            if unsupported.contains(&asset.0) {
                result.fallback.push(entity);
            } else {
                groups.entry(asset.0.clone()).or_default().push(placement);
                result.instanced.insert(entity);
            }
        }
        self.batches.retain(|name, _| groups.contains_key(name));
        for (name, placements) in groups {
            let count = u32::try_from(placements.len()).map_err(|_| GpuError::Frame("too many foliage instances"))?;
            let batch = self.batches.get_mut(&name).unwrap();
            if count > batch.capacity {
                let capacity =
                    count.checked_next_power_of_two().ok_or(GpuError::Frame("too many foliage instances"))?;
                batch.mesh = InstancedMesh::new(
                    gpu,
                    &batch.vertices,
                    &batch.indices,
                    capacity,
                    self.color_format,
                    self.depth_format,
                )?;
                batch.capacity = capacity;
            }
            result.instances += placements.len();
            let unchanged = bytemuck::cast_slice::<MeshInstance, u8>(&batch.instances)
                == bytemuck::cast_slice::<MeshInstance, u8>(&placements);
            if !unchanged {
                batch.mesh.upload(&gpu.queue, &placements)?;
                batch.instances.clear();
                batch.instances.extend_from_slice(&placements);
                result.uploaded_batches += 1;
                result.uploaded_instances += placements.len();
            }
        }
        result.batches = self.batches.len();
        Ok(result)
    }

    /// Iterate in stable asset order for camera setup and drawing.
    pub fn batches(&self) -> impl Iterator<Item = &InstancedMesh> {
        let mut entries: Vec<_> = self.batches.iter().collect();
        entries.sort_unstable_by_key(|(name, _)| *name);
        entries.into_iter().map(|(_, batch)| &batch.mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parented_uniform_scale_survives_matrix_decomposition() {
        let mut world = World::new();
        let parent = world.spawn();
        let child = world.spawn();
        world.insert(
            parent,
            Transform {
                translation: glam::Vec3::X * 5.,
                rotation: glam::Quat::from_rotation_y(0.73),
                scale: glam::Vec3::splat(2.),
            },
        );
        world.insert(
            child,
            Transform { translation: glam::Vec3::Z, rotation: glam::Quat::from_rotation_x(0.4), ..Default::default() },
        );
        assert!(gv_ecs::hierarchy::set_parent(&mut world, child, Some(parent)));
        let matrix = gv_ecs::hierarchy::world_matrix(&world, child).unwrap();
        let transform = gv_ecs::hierarchy::positive_trs(matrix).unwrap();
        let placement = instance(&transform).unwrap();
        assert!((glam::Vec3::from_array(placement.position) - matrix.w_axis.truncate()).length() < 1e-4);
        assert!((placement.scale - 2.).abs() < 1e-4);
        let nonuniform = Transform { scale: glam::Vec3::new(1., 1., 1.01), ..Default::default() };
        assert!(instance(&nonuniform).is_none());
    }

    #[test]
    fn transforms_require_uniform_positive_scale_and_unit_rotation() {
        let mut t = Transform::default();
        assert!(instance(&t).is_some());
        t.scale = glam::Vec3::new(1., 2., 1.);
        assert!(instance(&t).is_none());
        t.scale = glam::Vec3::splat(-1.);
        assert!(instance(&t).is_none());
        t.scale = glam::Vec3::ONE;
        t.rotation = glam::Quat::from_xyzw(0., 0., 0., 2.);
        assert!(instance(&t).is_none());
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use gv_world::{
        partition::{Cell, CellManifest, WorldPartition},
        partition_entities::{encode, EntityRecord, PartitionEntities},
    };
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn repeated_streamed_meshes_share_one_gpu_batch() {
        let path = std::env::temp_dir().join(format!(
            "gv-foliage-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let records: Vec<_> = (1..=3)
            .map(|id| EntityRecord {
                id,
                position: glam::DVec3::new(id as f64, 0., 0.),
                rotation: glam::Quat::IDENTITY,
                scale: if id == 3 { glam::Vec3::new(1., 2., 1.) } else { glam::Vec3::ONE },
                mesh: Some("tree.obj".into()),
            })
            .collect();
        let pack = gv_assets::stream_pack::encode(&std::collections::BTreeMap::from([
            ("entities".into(), encode(&records).unwrap()),
            ("tree.obj".into(), b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_vec()),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            glam::DVec2::ZERO,
            64.,
            vec![(cell, CellManifest { assets: vec!["entities".into(), "tree.obj".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 4096, 2048).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.asset("tree.obj").is_none() || stream.asset("entities").is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut world = World::new();
        let mut entities = PartitionEntities::default();
        assert_eq!(entities.sync(&stream, &mut world, glam::DVec3::ZERO, 1).unwrap().spawned, 3);
        let gpu = GpuContext::headless().unwrap();
        let mut renderer = crate::ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let mut foliage = PartitionFoliage::new(TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float);
        let update = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((update.batches, update.instances, update.fallback.len()), (1, 2, 1));
        assert_eq!((update.uploaded_batches, update.uploaded_instances), (1, 2));
        let unchanged = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((unchanged.uploaded_batches, unchanged.uploaded_instances), (0, 0));
        let moved = entities.entity(1).unwrap();
        let mut transform = *world.get::<Transform>(moved).unwrap();
        transform.translation.x += 2.;
        world.insert(moved, transform);
        let moved_update = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((moved_update.uploaded_batches, moved_update.uploaded_instances), (1, 2));
        let mut scene = crate::partition_scene::PartitionScene::default();
        let filtered = scene.sync_excluding(&mut renderer, &stream, &world, &update.instanced).unwrap();
        assert!(filtered.rebuilt);
        assert_eq!(filtered.instances, 1);
        assert!(!scene.sync_excluding(&mut renderer, &stream, &world, &update.instanced).unwrap().rebuilt);
        let unfiltered = scene.sync(&mut renderer, &stream, &world).unwrap();
        assert!(unfiltered.rebuilt);
        assert_eq!(unfiltered.instances, 3);
        scene.clear(&mut renderer).unwrap();
        stream.update(&[], 0, 0).unwrap();
        let update = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((update.batches, update.pending.len()), (0, 3));
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
