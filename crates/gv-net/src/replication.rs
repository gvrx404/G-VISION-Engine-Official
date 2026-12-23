//! Component snapshots and atomic delta application.
use crate::{EntityDelta, Tick};
use std::collections::{BTreeMap, BTreeSet};

pub type ComponentKey = (u64, u16);

#[derive(Debug, Clone, Copy)]
pub struct ReplicationLimits {
    pub components: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReplicationDelta {
    pub tick: Tick,
    pub base: Option<Tick>,
    pub upserts: Vec<EntityDelta>,
    pub removed: Vec<ComponentKey>,
}

impl ReplicationDelta {
    /// Compute the wire size after validating the component and payload limits.
    pub fn encoded_len(&self, limits: ReplicationLimits) -> Result<usize, ReplicationError> {
        self.validate(limits)?;
        let header: usize = if self.base.is_some() { 29 } else { 21 };
        let size = self
            .upserts
            .iter()
            .try_fold(header, |n, entry| {
                u32::try_from(entry.bytes.len()).ok()?;
                n.checked_add(14)?.checked_add(entry.bytes.len())
            })
            .ok_or(ReplicationError::Limit)?;
        size.checked_add(self.removed.len().checked_mul(10).ok_or(ReplicationError::Limit)?)
            .ok_or(ReplicationError::Limit)
    }

    /// Encode a bounded little-endian packet. Components retain their input order.
    pub fn encode(&self, limits: ReplicationLimits) -> Result<Vec<u8>, ReplicationError> {
        let mut bytes = Vec::new();
        self.encode_into(limits, &mut bytes)?;
        Ok(bytes)
    }

    /// Encode into reusable storage. Invalid packets leave the buffer unchanged.
    pub fn encode_into(&self, limits: ReplicationLimits, bytes: &mut Vec<u8>) -> Result<(), ReplicationError> {
        let size = self.encoded_len(limits)?;
        let upserts = u32::try_from(self.upserts.len()).map_err(|_| ReplicationError::Limit)?;
        let removed = u32::try_from(self.removed.len()).map_err(|_| ReplicationError::Limit)?;
        bytes.clear();
        bytes.reserve(size);
        bytes.extend_from_slice(b"GRD1");
        bytes.extend_from_slice(&self.tick.0.to_le_bytes());
        bytes.push(u8::from(self.base.is_some()));
        if let Some(base) = self.base {
            bytes.extend_from_slice(&base.0.to_le_bytes());
        }
        bytes.extend_from_slice(&upserts.to_le_bytes());
        bytes.extend_from_slice(&removed.to_le_bytes());
        for entry in &self.upserts {
            let len = u32::try_from(entry.bytes.len()).map_err(|_| ReplicationError::Limit)?;
            bytes.extend_from_slice(&entry.entity.to_le_bytes());
            bytes.extend_from_slice(&entry.component_type.to_le_bytes());
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(&entry.bytes);
        }
        for (entity, component_type) in &self.removed {
            bytes.extend_from_slice(&entity.to_le_bytes());
            bytes.extend_from_slice(&component_type.to_le_bytes());
        }
        Ok(())
    }

    /// Decode one complete packet, checking limits before allocating payloads.
    pub fn decode(bytes: &[u8], limits: ReplicationLimits) -> Result<Self, ReplicationError> {
        fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8], ReplicationError> {
            let (head, tail) = input.split_at_checked(n).ok_or(ReplicationError::Format)?;
            *input = tail;
            Ok(head)
        }
        fn number<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], ReplicationError> {
            take(input, N)?.try_into().map_err(|_| ReplicationError::Format)
        }
        let mut input = bytes;
        if take(&mut input, 4)? != b"GRD1" {
            return Err(ReplicationError::Format);
        }
        let tick = Tick(u64::from_le_bytes(number(&mut input)?));
        let base = match number::<1>(&mut input)?[0] {
            0 => None,
            1 => Some(Tick(u64::from_le_bytes(number(&mut input)?))),
            _ => return Err(ReplicationError::Format),
        };
        let upsert_count = u32::from_le_bytes(number(&mut input)?) as usize;
        let removed_count = u32::from_le_bytes(number(&mut input)?) as usize;
        if upsert_count > limits.components || removed_count > limits.components {
            return Err(ReplicationError::Limit);
        }
        let minimum = upsert_count
            .checked_mul(14)
            .and_then(|n| removed_count.checked_mul(10).and_then(|m| n.checked_add(m)))
            .ok_or(ReplicationError::Limit)?;
        if minimum > input.len() {
            return Err(ReplicationError::Format);
        }
        let mut upserts = Vec::with_capacity(upsert_count);
        let mut payload_bytes = 0usize;
        for _ in 0..upsert_count {
            let entity = u64::from_le_bytes(number(&mut input)?);
            let component_type = u16::from_le_bytes(number(&mut input)?);
            let len = u32::from_le_bytes(number(&mut input)?) as usize;
            payload_bytes = payload_bytes.checked_add(len).ok_or(ReplicationError::Limit)?;
            if payload_bytes > limits.bytes {
                return Err(ReplicationError::Limit);
            }
            upserts.push(EntityDelta { entity, component_type, bytes: take(&mut input, len)?.to_vec() });
        }
        let mut removed = Vec::with_capacity(removed_count);
        for _ in 0..removed_count {
            removed.push((u64::from_le_bytes(number(&mut input)?), u16::from_le_bytes(number(&mut input)?)));
        }
        if !input.is_empty() {
            return Err(ReplicationError::Format);
        }
        let delta = Self { tick, base, upserts, removed };
        delta.validate(limits)?;
        Ok(delta)
    }

    fn validate(&self, limits: ReplicationLimits) -> Result<(), ReplicationError> {
        if self.base.is_some_and(|base| base >= self.tick) {
            return Err(ReplicationError::Stale);
        }
        let bytes = self.upserts.iter().try_fold(0usize, |n, e| n.checked_add(e.bytes.len()));
        if self.upserts.len() > limits.components
            || self.removed.len() > limits.components
            || bytes.is_none_or(|n| n > limits.bytes)
        {
            return Err(ReplicationError::Limit);
        }
        let mut keys = BTreeSet::new();
        for &key in &self.removed {
            if self.base.is_none() || !keys.insert(key) {
                return Err(ReplicationError::Duplicate);
            }
        }
        for entry in &self.upserts {
            if !keys.insert((entry.entity, entry.component_type)) {
                return Err(ReplicationError::Duplicate);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone)]
pub struct ReplicaState {
    tick: Option<Tick>,
    components: BTreeMap<ComponentKey, Vec<u8>>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ReplicationError {
    #[error("invalid snapshot encoding")]
    Format,
    #[error("snapshot baseline does not match")]
    Baseline,
    #[error("snapshot tick is not newer")]
    Stale,
    #[error("duplicate or conflicting component")]
    Duplicate,
    #[error("snapshot exceeds configured limits")]
    Limit,
}

impl ReplicaState {
    /// Start a new authoritative frame for component capture.
    pub fn at_tick(tick: Tick) -> Self {
        Self { tick: Some(tick), components: BTreeMap::new() }
    }

    /// Capture one ECS component type. The ID mapping can omit non-replicated
    /// entities. Errors leave the frame unchanged.
    pub fn capture_component<T: Send + Sync + 'static>(
        &mut self,
        world: &gv_ecs::World,
        component_type: u16,
        limits: ReplicationLimits,
        mut remote_id: impl FnMut(gv_ecs::Entity) -> Option<u64>,
        mut encode: impl FnMut(&T) -> Result<Vec<u8>, ReplicationError>,
    ) -> Result<(), ReplicationError> {
        if self.tick.is_none() {
            return Err(ReplicationError::Baseline);
        }
        let mut additions = BTreeMap::new();
        let mut bytes =
            self.components.values().try_fold(0usize, |n, v| n.checked_add(v.len())).ok_or(ReplicationError::Limit)?;
        for (entity, component) in world.components::<T>() {
            let Some(remote) = remote_id(entity) else { continue };
            let key = (remote, component_type);
            if self.components.contains_key(&key) || additions.contains_key(&key) {
                return Err(ReplicationError::Duplicate);
            }
            let payload = encode(component)?;
            bytes = bytes.checked_add(payload.len()).ok_or(ReplicationError::Limit)?;
            if bytes > limits.bytes || self.components.len().saturating_add(additions.len()) >= limits.components {
                return Err(ReplicationError::Limit);
            }
            additions.insert(key, payload);
        }
        self.components.extend(additions);
        Ok(())
    }

    pub fn tick(&self) -> Option<Tick> {
        self.tick
    }

    pub fn component(&self, key: ComponentKey) -> Option<&[u8]> {
        self.components.get(&key).map(Vec::as_slice)
    }

    pub fn components(&self) -> impl Iterator<Item = (ComponentKey, &[u8])> {
        self.components.iter().map(|(&key, bytes)| (key, bytes.as_slice()))
    }

    /// Build a per-client interest frame. The predicate is called once per
    /// entity, in ID order, and all of its components are kept together.
    pub fn select_entities(&self, mut interested: impl FnMut(u64) -> bool) -> Self {
        let mut components = BTreeMap::new();
        let mut current = None;
        let mut keep = false;
        for (&key, value) in &self.components {
            if current != Some(key.0) {
                current = Some(key.0);
                keep = interested(key.0);
            }
            if keep {
                components.insert(key, value.clone());
            }
        }
        Self { tick: self.tick, components }
    }

    /// Build a delta against an acknowledged baseline, or a full frame without one.
    pub fn delta_from(&self, baseline: Option<&Self>) -> Result<ReplicationDelta, ReplicationError> {
        let tick = self.tick.ok_or(ReplicationError::Baseline)?;
        if baseline.is_some_and(|base| base.tick.is_none_or(|t| t >= tick)) {
            return Err(ReplicationError::Baseline);
        }
        let mut upserts = Vec::new();
        for (&(entity, component_type), bytes) in &self.components {
            if baseline.and_then(|base| base.components.get(&(entity, component_type))) != Some(bytes) {
                upserts.push(EntityDelta { entity, component_type, bytes: bytes.clone() });
            }
        }
        let removed = baseline
            .into_iter()
            .flat_map(|base| base.components.keys())
            .filter(|key| !self.components.contains_key(key))
            .copied()
            .collect();
        Ok(ReplicationDelta { tick, base: baseline.and_then(|base| base.tick), upserts, removed })
    }

    /// Apply a full frame or a matching delta. Errors preserve the current state.
    pub fn apply(&mut self, delta: &ReplicationDelta, limits: ReplicationLimits) -> Result<(), ReplicationError> {
        if delta.base.is_some() && delta.base != self.tick {
            return Err(ReplicationError::Baseline);
        }
        if self.tick.is_some_and(|tick| delta.tick <= tick) || delta.base.is_some_and(|tick| delta.tick <= tick) {
            return Err(ReplicationError::Stale);
        }
        delta.validate(limits)?;
        let mut next = if delta.base.is_some() { self.components.clone() } else { BTreeMap::new() };
        for key in &delta.removed {
            next.remove(key);
        }
        for entry in &delta.upserts {
            next.insert((entry.entity, entry.component_type), entry.bytes.clone());
        }
        let bytes = next.values().try_fold(0usize, |total, bytes| total.checked_add(bytes.len()));
        if next.len() > limits.components || bytes.is_none_or(|bytes| bytes > limits.bytes) {
            return Err(ReplicationError::Limit);
        }
        self.components = next;
        self.tick = Some(delta.tick);
        Ok(())
    }
}

/// Bounded authoritative frame history for per-client acknowledged baselines.
pub struct ReplicationHistory {
    capacity: usize,
    byte_budget: usize,
    bytes: usize,
    frames: std::collections::VecDeque<ReplicaState>,
}

impl ReplicationHistory {
    pub fn new(capacity: usize) -> Result<Self, ReplicationError> {
        Self::with_byte_budget(capacity, usize::MAX)
    }

    /// Bound retained component payload bytes as well as the frame count.
    /// Map storage and allocator overhead are excluded.
    pub fn with_byte_budget(capacity: usize, byte_budget: usize) -> Result<Self, ReplicationError> {
        if !(1..=4096).contains(&capacity) {
            return Err(ReplicationError::Limit);
        }
        Ok(Self { capacity, byte_budget, bytes: 0, frames: std::collections::VecDeque::with_capacity(capacity) })
    }

    pub fn retained_bytes(&self) -> usize {
        self.bytes
    }

    fn frame_bytes(frame: &ReplicaState) -> Result<usize, ReplicationError> {
        frame.components.values().try_fold(0usize, |n, value| n.checked_add(value.len())).ok_or(ReplicationError::Limit)
    }

    pub fn record(&mut self, frame: ReplicaState) -> Result<(), ReplicationError> {
        let tick = frame.tick.ok_or(ReplicationError::Baseline)?;
        if self.frames.back().and_then(ReplicaState::tick).is_some_and(|last| tick <= last) {
            return Err(ReplicationError::Stale);
        }
        let bytes = Self::frame_bytes(&frame)?;
        if bytes > self.byte_budget {
            return Err(ReplicationError::Limit);
        }
        while self.frames.len() == self.capacity || self.bytes > self.byte_budget - bytes {
            let old = self.frames.pop_front().expect("history accounts for retained frames");
            self.bytes -= Self::frame_bytes(&old).expect("previously validated frame size");
        }
        self.bytes += bytes;
        self.frames.push_back(frame);
        Ok(())
    }

    /// Return no packet when the client already has the latest frame.
    /// An evicted or unknown baseline triggers a full snapshot.
    pub fn delta_for(&self, acknowledged: Option<Tick>) -> Result<Option<ReplicationDelta>, ReplicationError> {
        let Some(latest) = self.frames.back() else { return Ok(None) };
        let tick = latest.tick.ok_or(ReplicationError::Baseline)?;
        if acknowledged == Some(tick) {
            return Ok(None);
        }
        if acknowledged.is_some_and(|ack| ack > tick) {
            return Err(ReplicationError::Baseline);
        }
        let baseline = acknowledged.and_then(|ack| self.frames.iter().find(|frame| frame.tick == Some(ack)));
        latest.delta_from(baseline).map(Some)
    }

    /// Prefer a full snapshot when it is smaller or the delta exceeds wire limits.
    pub fn smallest_delta_for(
        &self,
        acknowledged: Option<Tick>,
        limits: ReplicationLimits,
    ) -> Result<Option<ReplicationDelta>, ReplicationError> {
        let Some(delta) = self.delta_for(acknowledged)? else { return Ok(None) };
        let latest = self.frames.back().ok_or(ReplicationError::Baseline)?;
        let full = latest.delta_from(None)?;
        match (delta.encoded_len(limits), full.encoded_len(limits)) {
            (Ok(delta_size), Ok(full_size)) if full_size < delta_size => Ok(Some(full)),
            (Ok(_), _) => Ok(Some(delta)),
            (Err(_), Ok(_)) => Ok(Some(full)),
            (Err(error), Err(_)) => Err(error),
        }
    }
}

/// Changes applied by one component synchronization.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaSyncReport {
    pub updated: usize,
    pub removed: usize,
}

/// Failure while decoding a paired component update.
#[derive(Debug, PartialEq, Eq)]
pub enum PairSyncError<E> {
    DuplicateType,
    Decode(E),
}

/// Owns local ECS entities corresponding to remote entity IDs.
/// The owner may attach local components to these entities. Pruning despawns
/// the entire entity once it is absent from the replicated state.
#[derive(Default)]
pub struct ReplicaWorld {
    entities: BTreeMap<u64, gv_ecs::Entity>,
}

impl ReplicaWorld {
    pub fn entity(&self, remote: u64) -> Option<gv_ecs::Entity> {
        self.entities.get(&remote).copied()
    }

    /// Decode a component type completely before changing the ECS world.
    /// Missing components are removed from previously mapped entities.
    pub fn sync_component<T: Send + Sync + 'static, E>(
        &mut self,
        state: &ReplicaState,
        component_type: u16,
        world: &mut gv_ecs::World,
        decode: impl FnMut(&[u8]) -> Result<T, E>,
    ) -> Result<(), E> {
        self.sync_component_inner(state, component_type, world, decode, |world, entity, value| {
            world.insert(entity, value)
        })
        .map(|_| ())
    }

    /// Synchronize without marking equal components as changed in the ECS.
    pub fn sync_component_if_changed<T: Send + Sync + PartialEq + 'static, E>(
        &mut self,
        state: &ReplicaState,
        component_type: u16,
        world: &mut gv_ecs::World,
        decode: impl FnMut(&[u8]) -> Result<T, E>,
    ) -> Result<ReplicaSyncReport, E> {
        self.sync_component_inner(state, component_type, world, decode, |world, entity, value| {
            world.insert_if_changed(entity, value) == Some(true)
        })
    }

    /// Decode both component types before mutating the world. A decode error
    /// leaves both types and the entity mapping unchanged. Equal values do not
    /// trigger ECS change detection.
    pub fn sync_pair_if_changed<A, B, E>(
        &mut self,
        state: &ReplicaState,
        types: (u16, u16),
        world: &mut gv_ecs::World,
        decode_a: impl FnMut(&[u8]) -> Result<A, E>,
        decode_b: impl FnMut(&[u8]) -> Result<B, E>,
    ) -> Result<(ReplicaSyncReport, ReplicaSyncReport), PairSyncError<E>>
    where
        A: Send + Sync + PartialEq + 'static,
        B: Send + Sync + PartialEq + 'static,
    {
        if types.0 == types.1 || std::any::TypeId::of::<A>() == std::any::TypeId::of::<B>() {
            return Err(PairSyncError::DuplicateType);
        }
        let a = Self::decode_component(state, types.0, decode_a).map_err(PairSyncError::Decode)?;
        let b = Self::decode_component(state, types.1, decode_b).map_err(PairSyncError::Decode)?;
        let first = self
            .apply_decoded::<A>(a, world, |world, entity, value| world.insert_if_changed(entity, value) == Some(true));
        let second = self
            .apply_decoded::<B>(b, world, |world, entity, value| world.insert_if_changed(entity, value) == Some(true));
        Ok((first, second))
    }

    fn decode_component<T, E>(
        state: &ReplicaState,
        component_type: u16,
        mut decode: impl FnMut(&[u8]) -> Result<T, E>,
    ) -> Result<BTreeMap<u64, T>, E> {
        state
            .components()
            .filter(|((_, kind), _)| *kind == component_type)
            .map(|((remote, _), bytes)| Ok((remote, decode(bytes)?)))
            .collect()
    }

    fn sync_component_inner<T: Send + Sync + 'static, E>(
        &mut self,
        state: &ReplicaState,
        component_type: u16,
        world: &mut gv_ecs::World,
        mut decode: impl FnMut(&[u8]) -> Result<T, E>,
        mut insert: impl FnMut(&mut gv_ecs::World, gv_ecs::Entity, T) -> bool,
    ) -> Result<ReplicaSyncReport, E> {
        let decoded = Self::decode_component(state, component_type, &mut decode)?;
        Ok(self.apply_decoded(decoded, world, &mut insert))
    }

    fn apply_decoded<T: Send + Sync + 'static>(
        &mut self,
        decoded: BTreeMap<u64, T>,
        world: &mut gv_ecs::World,
        mut insert: impl FnMut(&mut gv_ecs::World, gv_ecs::Entity, T) -> bool,
    ) -> ReplicaSyncReport {
        let mut report = ReplicaSyncReport::default();
        for (&remote, &local) in &self.entities {
            if !decoded.contains_key(&remote) && world.remove::<T>(local).is_some() {
                report.removed += 1;
            }
        }
        for (remote, component) in decoded {
            let local = self.entities.entry(remote).or_insert_with(|| world.spawn());
            if !world.is_alive(*local) {
                *local = world.spawn();
            }
            report.updated += usize::from(insert(world, *local, component));
        }
        report
    }

    /// Despawn mapped entities no longer present in any replicated component.
    pub fn prune(&mut self, state: &ReplicaState, world: &mut gv_ecs::World) {
        let live: BTreeSet<_> = state.components().map(|((remote, _), _)| remote).collect();
        self.entities.retain(|remote, local| {
            if live.contains(remote) {
                true
            } else {
                world.despawn(*local);
                false
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: ReplicationLimits = ReplicationLimits { components: 4, bytes: 16 };

    #[test]
    fn pair_sync_decodes_every_type_before_mutation() {
        let mut state = ReplicaState::default();
        state.apply(&frame(1, &[(10, 1, 5), (10, 2, 9)]), LIMITS).unwrap();
        let mut replicas = ReplicaWorld::default();
        let mut world = gv_ecs::World::default();
        let result =
            replicas.sync_pair_if_changed(&state, (1, 2), &mut world, |bytes| Ok(bytes[0]), |_| Err::<u16, _>("bad"));
        assert!(result.is_err());
        assert!(replicas.entity(10).is_none());
        assert_eq!(
            replicas.sync_pair_if_changed(
                &state,
                (1, 1),
                &mut world,
                |bytes| Ok::<_, &str>(bytes[0]),
                |bytes| Ok(u16::from(bytes[0])),
            ),
            Err(PairSyncError::DuplicateType)
        );
        let (a, b) = replicas
            .sync_pair_if_changed(
                &state,
                (1, 2),
                &mut world,
                |bytes| Ok::<_, &str>(bytes[0]),
                |bytes| Ok(u16::from(bytes[0])),
            )
            .unwrap();
        assert_eq!((a.updated, b.updated), (1, 1));
        let (a, b) = replicas
            .sync_pair_if_changed(
                &state,
                (1, 2),
                &mut world,
                |bytes| Ok::<_, &str>(bytes[0]),
                |bytes| Ok(u16::from(bytes[0])),
            )
            .unwrap();
        assert_eq!((a.updated, b.updated), (0, 0));
    }

    fn frame(tick: u64, entries: &[(u64, u16, u8)]) -> ReplicationDelta {
        ReplicationDelta {
            tick: Tick(tick),
            base: None,
            upserts: entries
                .iter()
                .map(|&(entity, component_type, byte)| EntityDelta { entity, component_type, bytes: vec![byte] })
                .collect(),
            removed: Vec::new(),
        }
    }

    #[test]
    fn conditional_replica_sync_preserves_unchanged_revisions() {
        let mut state = ReplicaState::at_tick(Tick(1));
        state.components.insert((7, 3), vec![42]);
        let mut replicas = ReplicaWorld::default();
        let mut world = gv_ecs::World::new();
        let decode = |bytes: &[u8]| Ok::<u8, ()>(bytes[0]);
        assert_eq!(
            replicas.sync_component_if_changed(&state, 3, &mut world, decode).unwrap(),
            ReplicaSyncReport { updated: 1, removed: 0 }
        );
        let revision = world.revision();
        assert_eq!(
            replicas.sync_component_if_changed(&state, 3, &mut world, decode).unwrap(),
            ReplicaSyncReport::default()
        );
        assert_eq!(world.revision(), revision);
        state.components.clear();
        assert_eq!(
            replicas.sync_component_if_changed(&state, 3, &mut world, decode).unwrap(),
            ReplicaSyncReport { updated: 0, removed: 1 }
        );
    }

    #[test]
    fn packet_encoding_reuses_storage_and_preserves_it_on_error() {
        let delta = ReplicationDelta {
            tick: Tick(2),
            base: Some(Tick(1)),
            upserts: vec![EntityDelta { entity: 7, component_type: 3, bytes: vec![4, 5] }],
            removed: vec![],
        };
        let mut bytes = Vec::with_capacity(128);
        delta.encode_into(LIMITS, &mut bytes).unwrap();
        assert_eq!(bytes, delta.encode(LIMITS).unwrap());
        assert_eq!(bytes.capacity(), 128);
        let previous = bytes.clone();
        assert_eq!(
            delta.encode_into(ReplicationLimits { components: 0, bytes: 0 }, &mut bytes),
            Err(ReplicationError::Limit)
        );
        assert_eq!(bytes, previous);
    }

    #[test]
    fn interest_frames_keep_entity_components_together() {
        let frame = ReplicaState {
            tick: Some(Tick(9)),
            components: BTreeMap::from([((1, 1), vec![1]), ((1, 2), vec![2]), ((2, 1), vec![3]), ((3, 1), vec![4])]),
        };
        let mut visited = Vec::new();
        let selected = frame.select_entities(|id| {
            visited.push(id);
            id != 2
        });
        assert_eq!(visited, [1, 2, 3]);
        assert_eq!(selected.tick(), Some(Tick(9)));
        assert_eq!(selected.components().count(), 3);
        assert_eq!(selected.component((1, 2)), Some([2].as_slice()));
        assert!(selected.component((2, 1)).is_none());
    }

    #[test]
    fn history_uses_acknowledged_frames_and_falls_back_after_eviction() {
        let mut history = ReplicationHistory::new(2).unwrap();
        for tick in 1..=3 {
            let mut state = ReplicaState::default();
            state.apply(&frame(tick, &[(1, 0, tick as u8)]), LIMITS).unwrap();
            history.record(state).unwrap();
        }
        assert!(history.delta_for(Some(Tick(3))).unwrap().is_none());
        assert_eq!(history.delta_for(Some(Tick(2))).unwrap().unwrap().base, Some(Tick(2)));
        assert_eq!(history.delta_for(Some(Tick(1))).unwrap().unwrap().base, None);
        assert!(history.delta_for(Some(Tick(4))).is_err());
        assert_eq!(history.record(ReplicaState::at_tick(Tick(2))), Err(ReplicationError::Stale));
    }

    #[test]
    fn history_byte_budget_evicts_oldest_and_rejects_oversized_frames() {
        let mut history = ReplicationHistory::with_byte_budget(8, 3).unwrap();
        for tick in 1..=3 {
            let mut state = ReplicaState::default();
            state.apply(&frame(tick, &[(1, 0, 1), (2, 0, 2)]), LIMITS).unwrap();
            history.record(state).unwrap();
        }
        assert_eq!(history.retained_bytes(), 2);
        assert_eq!(history.delta_for(Some(Tick(2))).unwrap().unwrap().base, None);
        let mut oversized = ReplicaState::default();
        oversized.apply(&frame(4, &[(1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 0, 4)]), LIMITS).unwrap();
        assert_eq!(history.record(oversized), Err(ReplicationError::Limit));
        assert!(history.delta_for(Some(Tick(3))).unwrap().is_none());
    }

    #[test]
    fn history_selects_smaller_full_snapshot_after_removals() {
        let mut history = ReplicationHistory::new(2).unwrap();
        let mut old = ReplicaState::default();
        old.apply(&frame(1, &[(1, 0, 1), (2, 0, 2), (3, 0, 3)]), LIMITS).unwrap();
        history.record(old).unwrap();
        history.record(ReplicaState::at_tick(Tick(2))).unwrap();
        let delta = history.smallest_delta_for(Some(Tick(1)), LIMITS).unwrap().unwrap();
        assert_eq!(delta.base, None);
        assert_eq!(delta.encoded_len(LIMITS).unwrap(), delta.encode(LIMITS).unwrap().len());
        assert!(history.smallest_delta_for(Some(Tick(2)), LIMITS).unwrap().is_none());
    }

    #[test]
    fn ecs_capture_delta_and_apply_round_trip() {
        let mut source = gv_ecs::World::new();
        let entity = source.spawn();
        source.insert(entity, 7u8);
        let mut frame = ReplicaState::at_tick(Tick(1));
        frame.capture_component::<u8>(&source, 3, LIMITS, |e| Some(e.0), |v| Ok(vec![*v])).unwrap();
        assert!(frame.capture_component::<u8>(&source, 3, LIMITS, |e| Some(e.0), |v| Ok(vec![*v])).is_err());
        let mut replica = ReplicaState::default();
        replica.apply(&frame.delta_from(None).unwrap(), LIMITS).unwrap();
        let mut target = gv_ecs::World::new();
        let mut bindings = ReplicaWorld::default();
        bindings.sync_component(&replica, 3, &mut target, |v| Ok::<_, ()>(v[0])).unwrap();
        assert_eq!(target.get::<u8>(bindings.entity(entity.0).unwrap()), Some(&7));
        let mut rejected = ReplicaState::at_tick(Tick(2));
        assert!(rejected
            .capture_component::<u8>(
                &source,
                3,
                ReplicationLimits { components: 0, bytes: 0 },
                |e| Some(e.0),
                |v| Ok(vec![*v])
            )
            .is_err());
        assert_eq!(rejected.components().count(), 0);
    }

    #[test]
    fn ecs_sync_decodes_before_mutating_and_prunes_entities() {
        let mut state = ReplicaState::default();
        state.apply(&frame(1, &[(1, 0, 7), (2, 0, 8), (2, 1, 9)]), LIMITS).unwrap();
        let mut world = gv_ecs::World::new();
        let mut bindings = ReplicaWorld::default();
        bindings.sync_component(&state, 0, &mut world, |bytes| Ok::<_, ()>(bytes[0])).unwrap();
        let first = bindings.entity(1).unwrap();
        let second = bindings.entity(2).unwrap();
        assert_eq!(world.get::<u8>(first), Some(&7));
        let mut next = frame(2, &[(1, 0, 3), (2, 1, 9)]);
        state.apply(&next, LIMITS).unwrap();
        assert!(bindings.sync_component(&state, 0, &mut world, |_| Err::<u8, _>("invalid")).is_err());
        assert_eq!(world.get::<u8>(first), Some(&7));
        assert_eq!(world.get::<u8>(second), Some(&8));
        bindings.sync_component(&state, 0, &mut world, |bytes| Ok::<_, ()>(bytes[0])).unwrap();
        assert_eq!(world.get::<u8>(first), Some(&3));
        assert_eq!(world.get::<u8>(second), None);
        bindings.prune(&state, &mut world);
        assert!(world.is_alive(second));
        next.tick = Tick(3);
        next.upserts.clear();
        state.apply(&next, LIMITS).unwrap();
        bindings.prune(&state, &mut world);
        assert!(!world.is_alive(first));
        assert!(!world.is_alive(second));
    }

    #[test]
    fn wire_format_rejects_truncation_and_invalid_lengths() {
        let delta = ReplicationDelta {
            tick: Tick(9),
            base: Some(Tick(8)),
            upserts: vec![EntityDelta { entity: 7, component_type: 3, bytes: vec![1, 2, 3] }],
            removed: vec![(5, 2)],
        };
        let bytes = delta.encode(LIMITS).unwrap();
        let decoded = ReplicationDelta::decode(&bytes, LIMITS).unwrap();
        assert_eq!(decoded.encode(LIMITS).unwrap(), bytes);
        for end in 0..bytes.len() {
            assert!(ReplicationDelta::decode(&bytes[..end], LIMITS).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(ReplicationDelta::decode(&trailing, LIMITS).is_err());
        assert_eq!(
            ReplicationDelta::decode(&bytes, ReplicationLimits { components: 4, bytes: 2 }).unwrap_err(),
            ReplicationError::Limit
        );
        let mut bad = bytes;
        bad[12] = 2;
        assert_eq!(ReplicationDelta::decode(&bad, LIMITS).unwrap_err(), ReplicationError::Format);
    }

    #[test]
    fn conflicting_and_oversized_deltas_preserve_baseline() {
        let mut state = ReplicaState::default();
        state.apply(&frame(4, &[(1, 1, 7)]), LIMITS).unwrap();
        let mut delta = ReplicationDelta {
            tick: Tick(5),
            base: Some(Tick(4)),
            upserts: vec![EntityDelta { entity: 1, component_type: 1, bytes: vec![8] }],
            removed: vec![(1, 1)],
        };
        assert_eq!(state.apply(&delta, LIMITS), Err(ReplicationError::Duplicate));
        delta.removed.clear();
        delta.upserts[0].bytes = vec![0; 17];
        assert_eq!(state.apply(&delta, LIMITS), Err(ReplicationError::Limit));
        delta.upserts.clear();
        delta.base = Some(Tick(3));
        assert_eq!(state.apply(&delta, LIMITS), Err(ReplicationError::Baseline));
        assert_eq!(state.tick(), Some(Tick(4)));
        assert_eq!(state.component((1, 1)), Some(&[7][..]));
    }

    #[test]
    fn delta_round_trip_and_atomic_rejection() {
        let mut base = ReplicaState::default();
        base.apply(&frame(1, &[(1, 0, 1), (2, 0, 2)]), LIMITS).unwrap();
        let mut target = ReplicaState::default();
        target.apply(&frame(2, &[(1, 0, 3), (3, 1, 4)]), LIMITS).unwrap();
        let delta = target.delta_from(Some(&base)).unwrap();
        assert_eq!(delta.removed, [(2, 0)]);
        let mut replica = base.clone();
        replica.apply(&delta, LIMITS).unwrap();
        assert_eq!(replica.component((1, 0)), Some(&[3][..]));
        assert_eq!(replica.component((2, 0)), None);
        assert_eq!(replica.component((3, 1)), Some(&[4][..]));
        assert_eq!(replica.apply(&delta, LIMITS), Err(ReplicationError::Baseline));
        let mut bad = frame(3, &[(1, 0, 9), (1, 0, 8)]);
        assert_eq!(replica.apply(&bad, LIMITS), Err(ReplicationError::Duplicate));
        bad.upserts.pop();
        assert_eq!(replica.apply(&bad, ReplicationLimits { components: 4, bytes: 0 }), Err(ReplicationError::Limit));
        assert_eq!(replica.tick(), Some(Tick(2)));
        assert_eq!(replica.component((1, 0)), Some(&[3][..]));
    }
}
