//! Versioned entity batches and ECS activation for streamed partition assets.
use crate::{partition::valid_name, partition_stream::PartitionStream};
use glam::{DVec3, Quat, Vec3};
use gv_ecs::{Entity, Transform, World};
use std::collections::{BTreeMap, HashMap, HashSet};

const MAGIC: &[u8; 4] = b"GVE1";
const MAX_RECORDS: usize = 4096;

#[derive(Debug, Clone)]
pub struct EntityRecord {
    /// Stable world identity, independent of the ECS entity handle.
    pub id: u64,
    pub position: DVec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub mesh: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldEntityId(pub u64);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshAsset(pub String);

impl EntityRecord {
    fn valid(&self) -> bool {
        self.id != 0
            && self.position.is_finite()
            && self.rotation.is_finite()
            && (self.rotation.length_squared() - 1.).abs() <= 0.001
            && self.scale.is_finite()
            && self.scale.min_element() > 0.
            && self.mesh.as_ref().is_none_or(|name| valid_name(name))
    }

    fn transform(&self, origin: DVec3) -> Option<Transform> {
        let translation = (self.position - origin).as_vec3();
        translation.is_finite().then_some(Transform { translation, rotation: self.rotation, scale: self.scale })
    }
}

/// Encode a batch with unique world IDs. Positions use world-space f64 meters.
pub fn encode(records: &[EntityRecord]) -> Option<Vec<u8>> {
    if records.len() > MAX_RECORDS {
        return None;
    }
    let mut ids = HashSet::new();
    if records.iter().any(|r| !r.valid() || !ids.insert(r.id)) {
        return None;
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for r in records {
        out.extend_from_slice(&r.id.to_le_bytes());
        for v in r.position.to_array() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in r.rotation.to_array().into_iter().chain(r.scale.to_array()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let name = r.mesh.as_deref().unwrap_or("");
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
    }
    Some(out)
}

pub fn decode(bytes: &[u8]) -> Option<Vec<EntityRecord>> {
    let mut bytes = bytes.strip_prefix(MAGIC)?;
    fn take<const N: usize>(bytes: &mut &[u8]) -> Option<[u8; N]> {
        let (head, tail) = bytes.split_at_checked(N)?;
        *bytes = tail;
        head.try_into().ok()
    }
    let count = u32::from_le_bytes(take(&mut bytes)?) as usize;
    if count > MAX_RECORDS || count > bytes.len() / 61 {
        return None;
    }
    let mut records = Vec::with_capacity(count);
    let mut ids = HashSet::new();
    for _ in 0..count {
        let id = u64::from_le_bytes(take(&mut bytes)?);
        let mut pos = [0.; 3];
        for v in &mut pos {
            *v = f64::from_le_bytes(take(&mut bytes)?);
        }
        let mut rot = [0.; 4];
        for v in &mut rot {
            *v = f32::from_le_bytes(take(&mut bytes)?);
        }
        let mut scale = [0.; 3];
        for v in &mut scale {
            *v = f32::from_le_bytes(take(&mut bytes)?);
        }
        let len = usize::from(take::<1>(&mut bytes)?[0]);
        let (name, tail) = bytes.split_at_checked(len)?;
        bytes = tail;
        let mesh = if len == 0 { None } else { Some(std::str::from_utf8(name).ok()?.to_owned()) };
        let record = EntityRecord {
            id,
            position: DVec3::from_array(pos),
            rotation: Quat::from_array(rot),
            scale: Vec3::from_array(scale),
            mesh,
        };
        if !record.valid() || !ids.insert(id) {
            return None;
        }
        records.push(record);
    }
    bytes.is_empty().then_some(records)
}

#[derive(Default, Debug)]
pub struct EntityChanges {
    pub spawned: usize,
    pub despawned: usize,
    pub rejected: Vec<String>,
}

struct ActiveBatch {
    entities: Vec<(u64, Entity)>,
}

/// Owns entities created from resident GVE1 batches. Other payloads are ignored.
#[derive(Default)]
pub struct PartitionEntities {
    world_id: Option<u64>,
    stream_id: Option<u64>,
    active: BTreeMap<String, ActiveBatch>,
    ids: HashMap<u64, Entity>,
    rejected: HashSet<String>,
    origin: Option<DVec3>,
}

impl PartitionEntities {
    /// Despawn owned entities in their original world and detach this streamer.
    /// A different world is rejected to avoid deleting unrelated entity handles.
    pub fn release(&mut self, world: &mut World) -> Option<usize> {
        if self.world_id.is_some_and(|id| id != world.id()) {
            return None;
        }
        let count =
            self.active.values().flat_map(|batch| &batch.entities).filter(|(_, entity)| world.despawn(*entity)).count();
        *self = Self::default();
        Some(count)
    }

    pub fn entity(&self, id: u64) -> Option<Entity> {
        self.ids.get(&id).copied()
    }

    /// Remove handles despawned externally. The corresponding records remain
    /// absent until their batch is streamed out and activated again.
    pub fn forget_despawned(&mut self, world: &World) -> usize {
        if self.world_id.is_some_and(|id| id != world.id()) {
            return 0;
        }
        let mut removed = 0;
        for batch in self.active.values_mut() {
            batch.entities.retain(|(id, entity)| {
                if world.is_alive(*entity) {
                    true
                } else {
                    self.ids.remove(id);
                    removed += 1;
                    false
                }
            });
        }
        removed
    }

    /// Synchronize with one ECS world. Each batch activates atomically.
    /// Budget counts batches, each containing at most 4096 entities.
    pub fn sync(
        &mut self,
        stream: &PartitionStream,
        world: &mut World,
        origin: DVec3,
        batch_budget: usize,
    ) -> Option<EntityChanges> {
        if !origin.is_finite() {
            return None;
        }
        if self.world_id.is_some_and(|id| id != world.id()) {
            return None;
        }
        let mut changes = EntityChanges::default();
        if self.stream_id.is_some_and(|id| id != stream.id()) {
            changes.despawned = self.release(world)?;
        }
        self.world_id = Some(world.id());
        self.stream_id = Some(stream.id());
        let resident: HashSet<_> = stream.assets().map(|(name, _)| name.to_owned()).collect();
        let rebasing = self.origin != Some(origin);
        let shift = self.origin.map(|old| old - origin).unwrap_or(DVec3::ZERO);
        let shifted = |translation: Vec3| (translation.as_dvec3() + shift).as_vec3();
        // Validate only when rebasing, and only for batches that will remain.
        // Ordinary streaming updates should not walk every active entity.
        if rebasing
            && (!shift.is_finite()
                || self
                    .active
                    .iter()
                    .filter(|(name, _)| resident.contains(*name))
                    .flat_map(|(_, batch)| &batch.entities)
                    .any(|(_, entity)| {
                        world.get::<Transform>(*entity).is_none_or(|t| !shifted(t.translation).is_finite())
                    }))
        {
            return None;
        }
        let removed: Vec<_> = self.active.keys().filter(|name| !resident.contains(*name)).cloned().collect();
        for name in removed {
            if let Some(batch) = self.active.remove(&name) {
                for (id, entity) in batch.entities {
                    self.ids.remove(&id);
                    changes.despawned += usize::from(world.despawn(entity));
                }
            }
        }
        self.rejected.retain(|name| resident.contains(name));
        if rebasing {
            for batch in self.active.values() {
                for (_, entity) in &batch.entities {
                    if let Some(transform) = world.get_mut::<Transform>(*entity) {
                        transform.translation = shifted(transform.translation);
                    }
                }
            }
            self.origin = Some(origin);
        }
        let mut world_ids: Option<HashSet<u64>> = None;
        let mut attempted = 0;
        for (name, bytes) in stream.assets() {
            if attempted >= batch_budget {
                break;
            }
            if !bytes.starts_with(MAGIC) || self.active.contains_key(name) || self.rejected.contains(name) {
                continue;
            }
            attempted += 1;
            let world_ids =
                world_ids.get_or_insert_with(|| world.components::<WorldEntityId>().map(|(_, id)| id.0).collect());
            let records = decode(bytes);
            let valid = records.as_ref().is_some_and(|records| {
                records.iter().all(|r| !world_ids.contains(&r.id) && r.transform(origin).is_some())
            });
            if !valid {
                self.rejected.insert(name.to_owned());
                changes.rejected.push(name.to_owned());
                continue;
            }
            let mut entities = Vec::new();
            for record in records? {
                let entity = world.spawn();
                world.insert(entity, WorldEntityId(record.id));
                world.insert(entity, record.transform(origin)?);
                if let Some(mesh) = &record.mesh {
                    world.insert(entity, MeshAsset(mesh.clone()));
                }
                self.ids.insert(record.id, entity);
                world_ids.insert(record.id);
                entities.push((record.id, entity));
                changes.spawned += 1;
            }
            self.active.insert(name.to_owned(), ActiveBatch { entities });
        }
        Some(changes)
    }

    /// Allow rejected resident batches to be tried again after a conflict is resolved.
    pub fn retry_rejected(&mut self) {
        self.rejected.clear();
    }

    /// Release owned entities before discarding this coordinator or its world.
    pub fn clear(&mut self, world: &mut World) {
        let _ = self.release(world);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{Cell, CellManifest, WorldPartition};
    use glam::DVec2;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    fn record(id: u64) -> EntityRecord {
        EntityRecord {
            id,
            position: DVec3::new(100., 10., 200.),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            mesh: Some("rock.mesh".into()),
        }
    }

    #[test]
    fn release_rejects_a_different_world_with_matching_entity_ids() {
        let (mut a, mut b) = (World::new(), World::new());
        let (ea, eb) = (a.spawn(), b.spawn());
        let mut entities = PartitionEntities { world_id: Some(a.id()), ..Default::default() };
        entities.ids.insert(1, ea);
        entities.active.insert("batch".into(), ActiveBatch { entities: vec![(1, ea)] });
        assert_eq!(entities.release(&mut b), None);
        assert!(b.is_alive(eb));
        assert!(a.is_alive(ea));
        assert_eq!(entities.release(&mut a), Some(1));
        assert!(!a.is_alive(ea));
        assert!(b.is_alive(eb));
    }

    #[test]
    fn codec_rejects_corruption_and_duplicate_ids() {
        let bytes = encode(&[record(1)]).unwrap();
        let decoded = decode(&bytes).unwrap();
        assert_eq!(decoded[0].position, record(1).position);
        assert_eq!(decoded[0].mesh, Some("rock.mesh".into()));
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n]).is_none());
        }
        assert!(encode(&[record(1), record(1)]).is_none());
        let mut invalid = record(2);
        invalid.scale.x = f32::NAN;
        assert!(encode(&[invalid]).is_none());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode(&trailing).is_none());
    }

    #[test]
    fn forgets_only_despawned_handles() {
        let mut world = World::new();
        let first = world.spawn();
        let second = world.spawn();
        let mut entities = PartitionEntities::default();
        entities.ids.insert(1, first);
        entities.ids.insert(2, second);
        entities.active.insert("batch".into(), ActiveBatch { entities: vec![(1, first), (2, second)] });
        assert!(world.despawn(first));
        assert_eq!(entities.forget_despawned(&world), 1);
        assert_eq!(entities.entity(1), None);
        assert_eq!(entities.entity(2), Some(second));
        assert_eq!(entities.forget_despawned(&world), 0);
        entities.clear(&mut world);
        assert!(!world.is_alive(second));
    }

    #[test]
    fn activates_rebases_and_releases_streamed_entities() {
        let path = std::env::temp_dir().join(format!(
            "gv-entities-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([
            ("a".into(), encode(&[record(1)]).unwrap()),
            ("b".into(), encode(&[record(1)]).unwrap()),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let a = Cell { x: 0, z: 0 };
        let b = Cell { x: 1, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            64.,
            vec![
                (a, CellManifest { assets: vec!["a".into()], ..Default::default() }),
                (b, CellManifest { assets: vec!["b".into()], ..Default::default() }),
            ],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 4096, 2048).unwrap();
        let mut entities = PartitionEntities::default();
        let mut world = World::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut rejected = false;
        while !rejected && Instant::now() < deadline {
            stream.update(&[a, b], 2, 2).unwrap();
            let changes = entities.sync(&stream, &mut world, DVec3::ZERO, 2).unwrap();
            rejected = !changes.rejected.is_empty();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(rejected);
        let entity = entities.entity(1).unwrap();
        assert_eq!(world.get::<MeshAsset>(entity).unwrap().0, "rock.mesh");
        world.get_mut::<Transform>(entity).unwrap().translation.x += 3.;
        entities.sync(&stream, &mut world, DVec3::new(100., 0., 200.), 0).unwrap();
        assert_eq!(world.get::<Transform>(entity).unwrap().translation, Vec3::new(3., 10., 0.));
        world.get_mut::<Transform>(entity).unwrap().translation.x = 16_777_216.;
        entities.sync(&stream, &mut world, DVec3::new(16_777_317., 0., 200.), 0).unwrap();
        assert_eq!(world.get::<Transform>(entity).unwrap().translation.x, -1.);
        entities.sync(&stream, &mut world, DVec3::new(100., 0., 200.), 0).unwrap();
        world.remove::<Transform>(entity);
        // A rebase needs the transform, but unloading the batch does not.
        assert!(entities.sync(&stream, &mut world, DVec3::ZERO, 0).is_none());
        assert!(entities.sync(&stream, &mut world, DVec3::new(100., 0., 200.), 0).is_some());
        stream.update(&[], 0, 2).unwrap();
        assert_eq!(entities.sync(&stream, &mut world, DVec3::ZERO, 2).unwrap().despawned, 1);
        assert!(!world.is_alive(entity));
        entities.clear(&mut world);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
