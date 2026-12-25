//! Versioned entity batches and ECS activation for streamed partition assets.
use crate::{partition::valid_name, partition_stream::PartitionStream};
use glam::{DVec3, Quat, Vec3};
use gv_ecs::{Entity, Transform, World};
use std::collections::{BTreeMap, HashMap, HashSet};

const MAGIC: &[u8; 4] = b"GVE1";
const MAX_RECORDS: usize = 4096;

fn try_clone_name(name: &str) -> Option<String> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).ok()?;
    copy.push_str(name);
    Some(copy)
}

#[derive(Debug, Clone, PartialEq)]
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

/// Edited entity data associated with the streamed asset batch it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct EntityOverride {
    pub asset: String,
    pub record: EntityRecord,
}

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

    fn try_clone_record(&self) -> Option<Self> {
        let mesh = if let Some(name) = &self.mesh {
            let mut copy = String::new();
            copy.try_reserve_exact(name.len()).ok()?;
            copy.push_str(name);
            Some(copy)
        } else {
            None
        };
        Some(Self { id: self.id, position: self.position, rotation: self.rotation, scale: self.scale, mesh })
    }
}

/// Encode a batch with unique world IDs. Positions use world-space f64 meters.
pub fn encode(records: &[EntityRecord]) -> Option<Vec<u8>> {
    if records.len() > MAX_RECORDS {
        return None;
    }
    let mut ids = HashSet::new();
    ids.try_reserve(records.len()).ok()?;
    if records.iter().any(|r| !r.valid() || !ids.insert(r.id)) {
        return None;
    }
    let size = records.iter().try_fold(8usize, |size, record| {
        size.checked_add(61)?.checked_add(record.mesh.as_ref().map_or(0, String::len))
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(size).ok()?;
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
    let mut records = Vec::new();
    records.try_reserve_exact(count).ok()?;
    let mut ids = HashSet::new();
    ids.try_reserve(count).ok()?;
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
        let mesh = if len == 0 {
            None
        } else {
            let name = std::str::from_utf8(name).ok()?;
            let mut owned = String::new();
            owned.try_reserve_exact(name.len()).ok()?;
            owned.push_str(name);
            Some(owned)
        };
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
    records: Vec<EntityRecord>,
}

enum OverrideUpdate {
    Set(u64, EntityOverride),
    Remove(u64),
}

/// Owns entities created from resident GVE1 batches. Other payloads are ignored.
#[derive(Default)]
pub struct PartitionEntities {
    world_id: Option<u64>,
    stream_id: Option<u64>,
    residency_revision: Option<u64>,
    active: BTreeMap<String, ActiveBatch>,
    ids: HashMap<u64, Entity>,
    world_id_scratch: HashSet<u64>,
    overrides: BTreeMap<u64, EntityOverride>,
    rejected: HashSet<String>,
    origin: Option<DVec3>,
}

impl PartitionEntities {
    /// Return captured edits in stable world-ID order for save coordination.
    pub fn overrides(&self) -> impl Iterator<Item = &EntityOverride> {
        self.overrides.values()
    }

    /// Encode a cell batch after applying captured edits for its source asset.
    /// Returns `None` when an override ID is absent from the supplied batch or
    /// the merged records are invalid.
    pub fn encode_batch_with_overrides(&self, asset: &str, records: &[EntityRecord]) -> Option<Vec<u8>> {
        if records.len() > MAX_RECORDS {
            return None;
        }
        let mut merged = Vec::new();
        merged.try_reserve_exact(records.len()).ok()?;
        for record in records {
            merged.push(record.try_clone_record()?);
        }
        let mut positions = HashMap::new();
        positions.try_reserve(merged.len()).ok()?;
        positions.extend(merged.iter().enumerate().map(|(index, record)| (record.id, index)));
        for edit in self.overrides.values().filter(|edit| edit.asset == asset) {
            let index = positions.get(&edit.record.id).copied()?;
            merged[index] = edit.record.try_clone_record()?;
        }
        encode(&merged)
    }

    /// Clear edits after all affected payloads are persisted and updated stream data is current.
    pub fn clear_overrides(&mut self) {
        for batch in self.active.values_mut() {
            for record in &mut batch.records {
                if let Some(updated) = self.overrides.get(&record.id) {
                    *record = updated.record.clone();
                }
            }
        }
        self.overrides.clear();
    }

    fn capture_batch(
        overrides: &mut BTreeMap<u64, EntityOverride>,
        asset: &str,
        batch: &ActiveBatch,
        world: &World,
        origin: DVec3,
    ) -> Option<usize> {
        let mut updates = Vec::new();
        updates.try_reserve_exact(batch.entities.len()).ok()?;
        let mut captured = 0;
        for (record, (id, entity)) in batch.records.iter().zip(&batch.entities) {
            let Some(transform) = world.get::<Transform>(*entity) else { continue };
            let current = EntityRecord {
                id: *id,
                position: transform.translation.as_dvec3() + origin,
                rotation: transform.rotation,
                scale: transform.scale,
                mesh: match world.get::<MeshAsset>(*entity) {
                    Some(mesh) => Some(try_clone_name(&mesh.0)?),
                    None => None,
                },
            };
            if current.valid() {
                if current != *record {
                    updates.push(OverrideUpdate::Set(
                        *id,
                        EntityOverride { asset: try_clone_name(asset)?, record: current },
                    ));
                    captured += 1;
                } else if overrides.get(id).is_some_and(|edit| edit.asset == asset && edit.record != *record) {
                    updates.push(OverrideUpdate::Remove(*id));
                    captured += 1;
                }
            }
        }
        for update in updates {
            match update {
                OverrideUpdate::Set(id, edit) => {
                    overrides.insert(id, edit);
                }
                OverrideUpdate::Remove(id) => {
                    overrides.remove(&id);
                }
            }
        }
        Some(captured)
    }

    /// Capture edits to resident records without unloading them.
    /// Call before saving a cell; the returned override records remain available for reload.
    pub fn capture_changes(&mut self, world: &World) -> Option<usize> {
        if self.world_id.is_some_and(|id| id != world.id()) {
            return None;
        }
        let origin = self.origin?;
        let mut captured = 0usize;
        for (asset, batch) in &self.active {
            captured = captured.checked_add(Self::capture_batch(&mut self.overrides, asset, batch, world, origin)?)?;
        }
        Some(captured)
    }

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
            if batch.records.len() != batch.entities.len() {
                continue;
            }
            let entities = &batch.entities;
            let mut index = 0;
            batch.records.retain(|_| {
                let alive = world.is_alive(entities[index].1);
                index += 1;
                alive
            });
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
        let asset_count = stream.resident_asset_count();
        let residency_revision = stream.residency_revision();
        let residency_changed =
            self.stream_id != Some(stream.id()) || self.residency_revision != Some(residency_revision);
        let mut removed = Vec::new();
        if residency_changed {
            removed.try_reserve_exact(self.active.len()).ok()?;
        }
        if residency_changed && self.stream_id == Some(stream.id()) {
            for name in self.active.keys().filter(|name| stream.asset(name.as_str()).is_none()) {
                removed.push(try_clone_name(name)?);
            }
        }
        let mut changes = EntityChanges::default();
        let rejection_capacity = batch_budget.min(asset_count);
        changes.rejected.try_reserve(rejection_capacity).ok()?;
        self.rejected.try_reserve(rejection_capacity).ok()?;
        if self.stream_id.is_some_and(|id| id != stream.id()) {
            let origin = self.origin.unwrap_or(origin);
            for (asset, batch) in &self.active {
                Self::capture_batch(&mut self.overrides, asset, batch, world, origin)?;
            }
            let overrides = std::mem::take(&mut self.overrides);
            changes.despawned = self.release(world)?;
            self.overrides = overrides;
        }
        self.world_id = Some(world.id());
        self.stream_id = Some(stream.id());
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
                    .filter(|(name, _)| !residency_changed || stream.asset(name.as_str()).is_some())
                    .flat_map(|(_, batch)| &batch.entities)
                    .any(|(_, entity)| {
                        world.get::<Transform>(*entity).is_none_or(|t| !shifted(t.translation).is_finite())
                    }))
        {
            return None;
        }
        for name in removed {
            if let Some(batch) = self.active.get(&name) {
                Self::capture_batch(&mut self.overrides, &name, batch, world, self.origin.unwrap_or(origin))?;
            }
            if let Some(batch) = self.active.remove(&name) {
                for (id, entity) in batch.entities {
                    self.ids.remove(&id);
                    changes.despawned += usize::from(world.despawn(entity));
                }
            }
        }
        if residency_changed {
            self.rejected.retain(|name| stream.asset(name).is_some());
        }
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
        self.world_id_scratch.clear();
        let mut world_ids_ready = false;
        let mut attempted = 0;
        for (name, bytes) in stream.assets() {
            if attempted >= batch_budget {
                break;
            }
            if !bytes.starts_with(MAGIC) || self.active.contains_key(name) || self.rejected.contains(name) {
                continue;
            }
            attempted += 1;
            if !world_ids_ready {
                let count = world.components::<WorldEntityId>().count();
                if self.world_id_scratch.try_reserve(count).is_err() {
                    return Some(changes);
                }
                self.world_id_scratch.extend(world.components::<WorldEntityId>().map(|(_, id)| id.0));
                world_ids_ready = true;
            }
            let Some(decoded) = decode(bytes) else {
                let Some(rejected_name) = try_clone_name(name) else { return Some(changes) };
                let Some(change_name) = try_clone_name(name) else { return Some(changes) };
                self.rejected.insert(rejected_name);
                changes.rejected.push(change_name);
                continue;
            };
            let mut records = Vec::new();
            if records.try_reserve_exact(decoded.len()).is_err() {
                return Some(changes);
            }
            for record in decoded {
                let record = if let Some(override_record) = self.overrides.get(&record.id) {
                    let Some(copy) = override_record.record.try_clone_record() else { return Some(changes) };
                    copy
                } else {
                    record
                };
                records.push(record);
            }
            if !records
                .iter()
                .all(|record| !self.world_id_scratch.contains(&record.id) && record.transform(origin).is_some())
            {
                let Some(rejected_name) = try_clone_name(name) else { return Some(changes) };
                let Some(change_name) = try_clone_name(name) else { return Some(changes) };
                self.rejected.insert(rejected_name);
                changes.rejected.push(change_name);
                continue;
            }
            if self.ids.try_reserve(records.len()).is_err() || self.world_id_scratch.try_reserve(records.len()).is_err()
            {
                return Some(changes);
            }
            let mut entities = Vec::new();
            if entities.try_reserve_exact(records.len()).is_err() {
                return Some(changes);
            }
            let Some(batch_name) = try_clone_name(name) else { return Some(changes) };
            let mut mesh_assets = Vec::new();
            if mesh_assets.try_reserve_exact(records.len()).is_err() {
                return Some(changes);
            }
            for record in &records {
                let mesh = match &record.mesh {
                    Some(name) => {
                        let Some(copy) = try_clone_name(name) else { return Some(changes) };
                        Some(copy)
                    }
                    None => None,
                };
                mesh_assets.push(mesh);
            }
            for (record, mesh) in records.iter().zip(mesh_assets) {
                let entity = world.spawn();
                world.insert(entity, WorldEntityId(record.id));
                world.insert(entity, record.transform(origin)?);
                if let Some(mesh) = mesh {
                    world.insert(entity, MeshAsset(mesh));
                }
                self.ids.insert(record.id, entity);
                self.world_id_scratch.insert(record.id);
                entities.push((record.id, entity));
                changes.spawned += 1;
            }
            self.active.insert(batch_name, ActiveBatch { entities, records });
        }
        self.residency_revision = Some(residency_revision);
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
        entities.active.insert("batch".into(), ActiveBatch { entities: vec![(1, ea)], records: Vec::new() });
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
        let mut entities =
            PartitionEntities { world_id: Some(world.id()), origin: Some(DVec3::ZERO), ..Default::default() };
        world.insert(first, record(1).transform(DVec3::ZERO).unwrap());
        world.insert(second, record(2).transform(DVec3::ZERO).unwrap());
        world.insert(first, MeshAsset("rock.mesh".into()));
        world.insert(second, MeshAsset("rock.mesh".into()));
        entities.ids.insert(1, first);
        entities.ids.insert(2, second);
        entities.active.insert(
            "batch".into(),
            ActiveBatch { entities: vec![(1, first), (2, second)], records: vec![record(1), record(2)] },
        );
        assert!(world.despawn(first));
        assert_eq!(entities.forget_despawned(&world), 1);
        assert_eq!(entities.entity(1), None);
        assert_eq!(entities.entity(2), Some(second));
        assert_eq!(entities.active["batch"].records.iter().map(|record| record.id).collect::<Vec<_>>(), [2]);
        world.get_mut::<Transform>(second).unwrap().translation.x += 1.;
        assert_eq!(entities.capture_changes(&world), Some(1));
        assert_eq!(entities.overrides().next().unwrap().record.id, 2);
        assert_eq!(entities.overrides().next().unwrap().asset, "batch");
        world.get_mut::<Transform>(second).unwrap().translation.x = 100.;
        assert_eq!(entities.capture_changes(&world), Some(1));
        assert_eq!(entities.overrides().count(), 0);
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

    #[test]
    fn edited_entity_overrides_survive_cell_unload_and_reload() {
        let path = std::env::temp_dir().join(format!(
            "gv-entity-override-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let cell = Cell { x: 0, z: 0 };
        let pack =
            gv_assets::stream_pack::encode(&BTreeMap::from([("entities".into(), encode(&[record(7)]).unwrap())]))
                .unwrap();
        std::fs::write(&path, pack).unwrap();
        let partition = WorldPartition::new(
            DVec2::ZERO,
            64.,
            vec![(cell, CellManifest { assets: vec!["entities".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 4096, 2048).unwrap();
        let mut entities = PartitionEntities::default();
        let mut world = World::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while entities.entity(7).is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 1, 1).unwrap();
            entities.sync(&stream, &mut world, DVec3::ZERO, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let entity = entities.entity(7).unwrap();
        world.get_mut::<Transform>(entity).unwrap().translation.x += 9.;
        assert_eq!(entities.capture_changes(&world), Some(1));
        assert_eq!(entities.overrides().next().unwrap().record.position.x, 109.);
        assert_eq!(entities.overrides().next().unwrap().asset, "entities");
        entities.sync(&stream, &mut world, DVec3::new(100., 0., 200.), 0).unwrap();
        assert_eq!(entities.capture_changes(&world), Some(1));
        assert_eq!(entities.overrides().next().unwrap().record.position, DVec3::new(109., 10., 200.));

        stream.update(&[], 0, 1).unwrap();
        let unloaded = entities.sync(&stream, &mut world, DVec3::new(100., 0., 200.), 1).unwrap();
        assert_eq!(unloaded.despawned, 1);
        assert_eq!(entities.overrides().count(), 1);
        assert!(entities.entity(7).is_none());

        while entities.entity(7).is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 1, 1).unwrap();
            entities.sync(&stream, &mut world, DVec3::new(100., 0., 200.), 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let reloaded = entities.entity(7).unwrap();
        assert_eq!(world.get::<Transform>(reloaded).unwrap().translation.x, 9.);
        assert_eq!(world.get::<WorldEntityId>(reloaded).unwrap().0, 7);
        world.get_mut::<Transform>(reloaded).unwrap().translation.x += 3.;
        let replacement_partition = WorldPartition::new(
            DVec2::ZERO,
            64.,
            vec![(cell, CellManifest { assets: vec!["entities".into()], ..Default::default() })],
        )
        .unwrap();
        let mut replacement = PartitionStream::new(replacement_partition, path.clone(), 1, 1, 4096, 2048).unwrap();
        assert_eq!(entities.sync(&replacement, &mut world, DVec3::new(100., 0., 200.), 1).unwrap().despawned, 1);
        assert_eq!(entities.overrides().next().unwrap().record.position.x, 112.);
        while entities.entity(7).is_none() {
            assert!(Instant::now() < deadline);
            replacement.update(&[cell], 1, 1).unwrap();
            entities.sync(&replacement, &mut world, DVec3::new(100., 0., 200.), 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let replaced = entities.entity(7).unwrap();
        assert_eq!(world.get::<Transform>(replaced).unwrap().translation.x, 12.);
        let saved = encode(&entities.overrides().map(|edit| edit.record.clone()).collect::<Vec<_>>()).unwrap();
        assert_eq!(decode(&saved).unwrap()[0].position, DVec3::new(112., 10., 200.));
        entities.clear_overrides();
        assert_eq!(entities.capture_changes(&world), Some(0));
        drop(replacement);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
