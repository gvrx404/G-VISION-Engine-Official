use crate::{
    instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance},
    GpuContext, GpuError,
};
use gv_assets::mesh::Mesh;
use gv_ecs::{Entity, Transform, World};
use gv_world::{partition_entities::MeshAsset, partition_stream::PartitionStream};
use std::collections::{BTreeMap, HashSet};
use wgpu::TextureFormat;

struct Batch {
    mesh: InstancedMesh,
    vertices: Vec<InstanceVertex>,
    indices: Vec<u32>,
    instances: Vec<MeshInstance>,
    next_instances: Vec<MeshInstance>,
    changed_ranges: Vec<std::ops::Range<usize>>,
    capacity: u32,
}

const MAX_PARTIAL_INSTANCE_RANGES: usize = 32;

fn reserve_foliage_slot<T>(values: &mut Vec<T>, growth: usize, message: &'static str) -> Result<(), GpuError> {
    if values.len() == values.capacity() {
        values.try_reserve(growth.max(1)).map_err(|_| GpuError::Frame(message))?;
    }
    Ok(())
}

#[derive(Default)]
pub struct FoliageUpdate {
    pub batches: usize,
    pub instances: usize,
    /// Allocated instance slots retained across resident foliage batches.
    pub capacity_instances: usize,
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
    batches: BTreeMap<String, Batch>,
    unsupported: HashSet<String>,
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
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(mesh.vertices.len()).ok()?;
    vertices.extend(mesh.vertices.iter().map(|v| InstanceVertex {
        position: v.position.to_array(),
        normal: v.normal.to_array(),
        color: [v.color.x, v.color.y, v.color.z, 1.],
        uv: v.uv.to_array(),
    }));
    let mut indices = Vec::new();
    indices.try_reserve_exact(mesh.indices.len()).ok()?;
    indices.extend_from_slice(&mesh.indices);
    Some((vertices, indices))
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

fn resized_capacity(current: u32, required: usize) -> Option<u32> {
    if required == 0 {
        return None;
    }
    let required = u32::try_from(required).ok()?;
    let target = required.checked_next_power_of_two()?;
    if required > current || (current > 4 && u64::from(required) * 4 <= u64::from(current)) {
        Some(target.max(1))
    } else {
        None
    }
}

fn changed_instance_ranges_into(
    previous: &[MeshInstance],
    next: &[MeshInstance],
    ranges: &mut Vec<std::ops::Range<usize>>,
) -> Result<(), GpuError> {
    ranges.clear();
    if previous.len() != next.len() {
        reserve_foliage_slot(ranges, 8, "unable to allocate foliage change ranges")?;
        ranges.push(0..next.len());
        return Ok(());
    }
    let mut start = None;
    for (index, (old, new)) in previous.iter().zip(next).enumerate() {
        if bytemuck::bytes_of(old) != bytemuck::bytes_of(new) {
            start.get_or_insert(index);
        } else if let Some(first) = start.take() {
            reserve_foliage_slot(ranges, 8, "unable to allocate foliage change ranges")?;
            ranges.push(first..index);
        }
    }
    if let Some(first) = start {
        reserve_foliage_slot(ranges, 8, "unable to allocate foliage change ranges")?;
        ranges.push(first..next.len());
    }
    Ok(())
}

#[cfg(test)]
fn changed_instance_ranges(previous: &[MeshInstance], next: &[MeshInstance]) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    changed_instance_ranges_into(previous, next, &mut ranges).unwrap();
    ranges
}

fn prefer_full_instance_upload(range_count: usize, changed: usize, total: usize) -> bool {
    range_count > MAX_PARTIAL_INSTANCE_RANGES || changed.saturating_mul(2) >= total
}

impl PartitionFoliage {
    pub fn new(color_format: TextureFormat, depth_format: TextureFormat) -> Self {
        Self {
            stream_id: None,
            hierarchy: Default::default(),
            batches: BTreeMap::new(),
            unsupported: HashSet::new(),
            color_format,
            depth_format,
        }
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
            self.unsupported.clear();
            self.stream_id = Some(stream.id());
        }
        let matrices = self.hierarchy.update(world).ok_or(GpuError::Frame("invalid ECS hierarchy"))?;
        let mut result = FoliageUpdate::default();
        for batch in self.batches.values_mut() {
            batch.next_instances.clear();
        }
        let mut entities = Vec::new();
        for pair in world.pairs::<Transform, MeshAsset>() {
            reserve_foliage_slot(&mut entities, 128, "unable to allocate foliage entity list")?;
            entities.push(pair);
        }
        entities.sort_unstable_by_key(|(e, _, _)| e.0);
        for (entity, _, asset) in entities {
            let Some(bytes) = stream.asset(&asset.0) else {
                reserve_foliage_slot(&mut result.pending, 64, "unable to allocate foliage pending list")?;
                result.pending.push(entity);
                continue;
            };
            let Some(placement) =
                matrices.get(&entity).copied().and_then(gv_ecs::hierarchy::positive_trs).as_ref().and_then(instance)
            else {
                reserve_foliage_slot(&mut result.fallback, 64, "unable to allocate foliage fallback list")?;
                result.fallback.push(entity);
                continue;
            };
            if !self.batches.contains_key(&asset.0) && !self.unsupported.contains(&asset.0) {
                let mesh = if asset.0.ends_with(".obj") {
                    std::str::from_utf8(bytes).ok().and_then(|s| gv_assets::mesh::import_obj(s).ok())
                } else if asset.0.ends_with(".glb") || asset.0.ends_with(".gltf") {
                    gv_assets::gltf_mesh::import_gltf(bytes).ok()
                } else {
                    None
                };
                if let Some((vertices, indices)) = mesh.as_ref().and_then(convert) {
                    let mesh = InstancedMesh::new(gpu, &vertices, &indices, 1, self.color_format, self.depth_format)?;
                    self.batches.insert(
                        asset.0.clone(),
                        Batch {
                            mesh,
                            vertices,
                            indices,
                            instances: Vec::new(),
                            next_instances: Vec::new(),
                            changed_ranges: Vec::new(),
                            capacity: 1,
                        },
                    );
                } else {
                    self.unsupported
                        .try_reserve(1)
                        .map_err(|_| GpuError::Frame("unable to allocate unsupported mesh set"))?;
                    self.unsupported.insert(asset.0.clone());
                }
            }
            if self.unsupported.contains(&asset.0) {
                reserve_foliage_slot(&mut result.fallback, 64, "unable to allocate foliage fallback list")?;
                result.fallback.push(entity);
            } else {
                let batch = self.batches.get_mut(&asset.0).ok_or(GpuError::Frame("foliage batch disappeared"))?;
                reserve_foliage_slot(&mut batch.next_instances, 64, "unable to allocate foliage placements")?;
                batch.next_instances.push(placement);
                if result.instanced.len() == result.instanced.capacity() {
                    result
                        .instanced
                        .try_reserve(64)
                        .map_err(|_| GpuError::Frame("unable to allocate foliage result set"))?;
                }
                result.instanced.insert(entity);
            }
        }
        self.batches.retain(|_, batch| !batch.next_instances.is_empty());
        for batch in self.batches.values_mut() {
            let placements = &batch.next_instances;
            let count = u32::try_from(placements.len()).map_err(|_| GpuError::Frame("too many foliage instances"))?;
            let mut resized = false;
            if let Some(capacity) = resized_capacity(batch.capacity, count as usize) {
                batch.mesh = InstancedMesh::new(
                    gpu,
                    &batch.vertices,
                    &batch.indices,
                    capacity,
                    self.color_format,
                    self.depth_format,
                )?;
                batch.capacity = capacity;
                resized = true;
            }
            result.instances += placements.len();
            if resized || batch.instances.len() != placements.len() {
                batch
                    .instances
                    .try_reserve(placements.len().saturating_sub(batch.instances.len()))
                    .map_err(|_| GpuError::Frame("unable to allocate foliage instance snapshot"))?;
                batch.mesh.upload(&gpu.queue, placements)?;
                batch.instances.clear();
                batch.instances.extend_from_slice(placements);
                result.uploaded_batches += 1;
                result.uploaded_instances += placements.len();
            } else {
                changed_instance_ranges_into(&batch.instances, placements, &mut batch.changed_ranges)?;
                if !batch.changed_ranges.is_empty() {
                    let changed = batch.changed_ranges.iter().map(std::ops::Range::len).sum::<usize>();
                    if prefer_full_instance_upload(batch.changed_ranges.len(), changed, placements.len()) {
                        batch.mesh.upload(&gpu.queue, placements)?;
                        result.uploaded_instances += placements.len();
                    } else {
                        batch.mesh.upload_ranges(&gpu.queue, placements, &batch.changed_ranges)?;
                        result.uploaded_instances += changed;
                    }
                    batch.instances.copy_from_slice(placements);
                    result.uploaded_batches += 1;
                }
            }
            result.capacity_instances += batch.capacity as usize;
        }
        result.batches = self.batches.len();
        Ok(result)
    }

    /// Iterate in stable asset order for camera setup and drawing.
    pub fn batches(&self) -> impl Iterator<Item = &InstancedMesh> {
        self.batches.values().map(|batch| &batch.mesh)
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

    #[test]
    fn instance_capacity_grows_fast_and_shrinks_with_hysteresis() {
        assert_eq!(resized_capacity(1, 1), None);
        assert_eq!(resized_capacity(8, 9), Some(16));
        assert_eq!(resized_capacity(32, 9), None);
        assert_eq!(resized_capacity(32, 8), Some(8));
        assert_eq!(resized_capacity(4, 1), None);
        assert_eq!(resized_capacity(8, 0), None);
        assert_eq!(resized_capacity(u32::MAX, usize::MAX), None);
    }

    #[test]
    fn changed_foliage_transforms_coalesce_into_minimal_upload_ranges() {
        let instances = |x| MeshInstance { position: [x, 0., 0.], scale: 1., rotation: [0., 0., 0., 1.] };
        let previous = [instances(0.), instances(1.), instances(2.), instances(3.), instances(4.)];
        let next = [instances(0.), instances(10.), instances(11.), instances(3.), instances(40.)];
        assert_eq!(changed_instance_ranges(&previous, &next), [1..3, 4..5]);
        assert!(changed_instance_ranges(&previous, &previous).is_empty());
        let resized = changed_instance_ranges(&previous[..2], &next[..3]);
        assert_eq!(resized.len(), 1);
        assert_eq!(resized[0], 0..3);
    }

    #[test]
    fn dense_or_fragmented_instance_changes_use_one_full_upload() {
        assert!(!prefer_full_instance_upload(2, 2, 16));
        assert!(prefer_full_instance_upload(1, 8, 16));
        assert!(prefer_full_instance_upload(MAX_PARTIAL_INSTANCE_RANGES + 1, 40, 1000));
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
        let records: Vec<_> = (1..=17)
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
        assert_eq!(entities.sync(&stream, &mut world, glam::DVec3::ZERO, 1).unwrap().spawned, 17);
        let gpu = GpuContext::headless().unwrap();
        let mut renderer = crate::ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let mut foliage = PartitionFoliage::new(TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float);
        let update = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((update.batches, update.instances, update.fallback.len()), (1, 16, 1));
        assert_eq!(update.capacity_instances, 16);
        assert_eq!((update.uploaded_batches, update.uploaded_instances), (1, 16));
        let unchanged = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!(unchanged.capacity_instances, 16);
        assert_eq!((unchanged.uploaded_batches, unchanged.uploaded_instances), (0, 0));
        let moved = entities.entity(1).unwrap();
        let mut transform = *world.get::<Transform>(moved).unwrap();
        transform.translation.x += 2.;
        world.insert(moved, transform);
        let moved_update = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((moved_update.uploaded_batches, moved_update.uploaded_instances), (1, 1));
        for id in 2..=17 {
            if id != 3 {
                assert!(world.despawn(entities.entity(id).unwrap()));
            }
        }
        let reduced = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((reduced.instances, reduced.capacity_instances), (1, 1));
        assert_eq!((reduced.uploaded_batches, reduced.uploaded_instances), (1, 1));
        let mut scene = crate::partition_scene::PartitionScene::default();
        let filtered = scene.sync_excluding(&mut renderer, &stream, &world, &update.instanced).unwrap();
        assert!(filtered.rebuilt);
        assert_eq!(filtered.instances, 1);
        assert!(!scene.sync_excluding(&mut renderer, &stream, &world, &update.instanced).unwrap().rebuilt);
        let unfiltered = scene.sync(&mut renderer, &stream, &world).unwrap();
        assert!(unfiltered.rebuilt);
        assert_eq!(unfiltered.instances, 2);
        scene.clear(&mut renderer).unwrap();
        stream.update(&[], 0, 0).unwrap();
        let update = foliage.sync(&renderer.gpu, &stream, &world).unwrap();
        assert_eq!((update.batches, update.pending.len()), (0, 2));
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
