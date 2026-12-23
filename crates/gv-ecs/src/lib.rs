use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    any::{Any, TypeId},
    collections::{HashMap, HashSet, VecDeque},
};

pub mod commands;
pub mod hierarchy;
pub mod schedule;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Entity(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Transform {
    /// Local transforms require finite values and a unit rotation.
    /// Zero scale is valid for composition, though it cannot be inverted.
    pub fn is_valid(self) -> bool {
        self.translation.is_finite()
            && self.scale.is_finite()
            && self.rotation.is_finite()
            && (self.rotation.length_squared() - 1.).abs() <= 1e-4
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self { translation: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE }
    }
}

static NEXT_WORLD_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct World {
    id: u64,
    next_entity: u64,
    revision: u64,
    component_revisions: HashMap<TypeId, u64>,
    alive: HashSet<Entity>,
    stores: HashMap<TypeId, Box<dyn ErasedStore>>,
    resources: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    removals: HashMap<TypeId, RemovalLog>,
}

const REMOVAL_HISTORY: usize = 4096;
#[derive(Default)]
struct RemovalLog {
    events: VecDeque<(u64, Entity)>,
    discarded_through: u64,
}

trait ErasedStore: Any + Send + Sync {
    fn remove(&mut self, entity: Entity) -> bool;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

struct ComponentStore<T> {
    entities: Vec<Entity>,
    values: Vec<T>,
    revisions: Vec<u64>,
    indices: HashMap<Entity, usize>,
}

impl<T> ComponentStore<T> {
    fn new() -> Self {
        Self { entities: Vec::new(), values: Vec::new(), revisions: Vec::new(), indices: HashMap::new() }
    }

    fn insert(&mut self, entity: Entity, value: T, revision: u64) {
        if let Some(&index) = self.indices.get(&entity) {
            self.values[index] = value;
            self.revisions[index] = revision;
        } else {
            self.indices.insert(entity, self.values.len());
            self.entities.push(entity);
            self.values.push(value);
            self.revisions.push(revision);
        }
    }

    fn take(&mut self, entity: Entity) -> Option<T> {
        if let Some(index) = self.indices.remove(&entity) {
            self.entities.swap_remove(index);
            let value = self.values.swap_remove(index);
            self.revisions.swap_remove(index);
            if let Some(&moved) = self.entities.get(index) {
                self.indices.insert(moved, index);
            }
            Some(value)
        } else {
            None
        }
    }
}

impl<T: Send + Sync + 'static> ErasedStore for ComponentStore<T> {
    fn remove(&mut self, entity: Entity) -> bool {
        self.take(entity).is_some()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        use std::sync::atomic::Ordering;
        let mut id = NEXT_WORLD_ID.load(Ordering::Relaxed);
        loop {
            let next = id.checked_add(1).expect("world identity exhausted");
            match NEXT_WORLD_ID.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(current) => id = current,
            }
        }
        Self {
            id,
            next_entity: 1,
            revision: 0,
            component_revisions: HashMap::new(),
            alive: HashSet::new(),
            stores: HashMap::new(),
            resources: HashMap::new(),
            removals: HashMap::new(),
        }
    }
    /// Store one shared resource per type, returning the previous value if present.
    pub fn insert_resource<T: Send + Sync + 'static>(&mut self, value: T) -> Option<T> {
        self.resources
            .insert(TypeId::of::<T>(), Box::new(value))
            .map(|old| *old.downcast::<T>().expect("resource type mismatch"))
    }

    pub fn resource<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.resources.get(&TypeId::of::<T>())?.downcast_ref()
    }

    pub fn resource_mut<T: Send + Sync + 'static>(&mut self) -> Option<&mut T> {
        self.resources.get_mut(&TypeId::of::<T>())?.downcast_mut()
    }

    pub fn remove_resource<T: Send + Sync + 'static>(&mut self) -> Option<T> {
        self.resources.remove(&TypeId::of::<T>()).map(|value| *value.downcast::<T>().expect("resource type mismatch"))
    }
    /// Process-local identity for caches that own entities in this world.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Capture this cursor before a system runs to query subsequent component changes.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Last revision that changed or removed a component of this type.
    /// Resource changes do not affect component revisions.
    pub fn component_revision<T: Send + Sync + 'static>(&self) -> u64 {
        self.component_revisions.get(&TypeId::of::<T>()).copied().unwrap_or(0)
    }

    fn next_revision(&mut self) -> u64 {
        self.revision = self.revision.checked_add(1).expect("world revision exhausted");
        self.revision
    }
    fn record_removal(&mut self, ty: TypeId, entity: Entity, revision: u64) {
        let log = self.removals.entry(ty).or_default();
        log.events.push_back((revision, entity));
        if log.events.len() > REMOVAL_HISTORY {
            if let Some((revision, _)) = log.events.pop_front() {
                log.discarded_through = revision;
            }
        }
    }

    /// Removed components after `since`, in removal order. None means history
    /// was overwritten and the caller must rebuild its view of the world.
    pub fn removed_since<T: Send + Sync + 'static>(&self, since: u64) -> Option<Vec<Entity>> {
        let mut output = Vec::new();
        self.removed_since_into::<T>(since, &mut output)?;
        Some(output)
    }

    /// Check whether any removals occurred without allocating a result list.
    /// None means the requested revision has expired.
    pub fn has_removed_since<T: Send + Sync + 'static>(&self, since: u64) -> Option<bool> {
        let Some(log) = self.removals.get(&TypeId::of::<T>()) else { return Some(false) };
        if since < log.discarded_through {
            return None;
        }
        Some(log.events.back().is_some_and(|&(revision, _)| revision > since))
    }

    /// Read removals into reusable storage. An expired revision leaves the
    /// output unchanged and requires a full rescan.
    pub fn removed_since_into<T: Send + Sync + 'static>(&self, since: u64, output: &mut Vec<Entity>) -> Option<()> {
        let log = self.removals.get(&TypeId::of::<T>());
        if log.is_some_and(|log| since < log.discarded_through) {
            return None;
        }
        output.clear();
        if let Some(log) = log {
            output.extend(log.events.iter().filter_map(|&(revision, entity)| (revision > since).then_some(entity)));
        }
        Some(())
    }

    /// Reserve space for additional live entities before bulk spawning.
    pub fn reserve_entities(&mut self, additional: usize) -> Result<(), std::collections::TryReserveError> {
        self.alive.try_reserve(additional)
    }

    /// Reserve additional component slots. Existing components remain intact.
    pub fn reserve_components<T: Send + Sync + 'static>(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        let store = self.stores.entry(TypeId::of::<T>()).or_insert_with(|| Box::new(ComponentStore::<T>::new()));
        let store = store.as_any_mut().downcast_mut::<ComponentStore<T>>().expect("component store type mismatch");
        store.entities.try_reserve(additional)?;
        store.values.try_reserve(additional)?;
        store.revisions.try_reserve(additional)?;
        store.indices.try_reserve(additional)
    }
    pub fn spawn(&mut self) -> Entity {
        let entity = Entity(self.next_entity);
        self.next_entity = self.next_entity.checked_add(1).expect("entity id exhausted");
        self.alive.insert(entity);
        entity
    }
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.alive.contains(&entity)
    }
    pub fn despawn(&mut self, entity: Entity) -> bool {
        let existed = self.alive.remove(&entity);
        if existed {
            let revision = self.next_revision();
            let removed: Vec<_> =
                self.stores.iter_mut().filter_map(|(&ty, store)| store.remove(entity).then_some(ty)).collect();
            for ty in removed {
                self.component_revisions.insert(ty, revision);
                self.record_removal(ty, entity, revision);
            }
        }
        existed
    }
    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: Entity, component: T) -> bool {
        if !self.is_alive(entity) {
            return false;
        }
        let revision = self.next_revision();
        self.component_revisions.insert(TypeId::of::<T>(), revision);
        let store = self.stores.entry(TypeId::of::<T>()).or_insert_with(|| Box::new(ComponentStore::<T>::new()));
        store
            .as_any_mut()
            .downcast_mut::<ComponentStore<T>>()
            .expect("component store type mismatch")
            .insert(entity, component, revision);
        true
    }
    /// Insert or replace only when the value differs. Returns None for a dead
    /// entity and Some(false) for an unchanged component.
    pub fn insert_if_changed<T: Send + Sync + PartialEq + 'static>(
        &mut self,
        entity: Entity,
        component: T,
    ) -> Option<bool> {
        if !self.is_alive(entity) {
            return None;
        }
        if self.get::<T>(entity) == Some(&component) {
            return Some(false);
        }
        self.insert(entity, component);
        Some(true)
    }

    pub fn get<T: Send + Sync + 'static>(&self, entity: Entity) -> Option<&T> {
        let store = self.stores.get(&TypeId::of::<T>())?.as_any().downcast_ref::<ComponentStore<T>>()?;
        store.values.get(*store.indices.get(&entity)?)
    }
    pub fn get_mut<T: Send + Sync + 'static>(&mut self, entity: Entity) -> Option<&mut T> {
        let store = self.stores.get_mut(&TypeId::of::<T>())?.as_any_mut().downcast_mut::<ComponentStore<T>>()?;
        let index = *store.indices.get(&entity)?;
        self.revision = self.revision.checked_add(1).expect("world revision exhausted");
        let revision = self.revision;
        self.component_revisions.insert(TypeId::of::<T>(), revision);
        store.revisions[index] = revision;
        store.values.get_mut(index)
    }

    /// Remove one component while keeping the entity alive.
    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: Entity) -> Option<T> {
        let value =
            self.stores.get_mut(&TypeId::of::<T>())?.as_any_mut().downcast_mut::<ComponentStore<T>>()?.take(entity)?;
        let revision = self.next_revision();
        self.component_revisions.insert(TypeId::of::<T>(), revision);
        self.record_removal(TypeId::of::<T>(), entity, revision);
        Some(value)
    }

    /// Iterate contiguous component storage. Removal may change iteration order.
    pub fn components<T: Send + Sync + 'static>(&self) -> impl Iterator<Item = (Entity, &T)> {
        self.stores
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<ComponentStore<T>>())
            .into_iter()
            .flat_map(|s| s.entities.iter().copied().zip(s.values.iter()))
    }

    /// Mutably visit contiguous values without per-entity hash lookups.
    pub fn components_mut<T: Send + Sync + 'static>(&mut self) -> impl Iterator<Item = (Entity, &mut T)> {
        let store =
            self.stores.get_mut(&TypeId::of::<T>()).and_then(|s| s.as_any_mut().downcast_mut::<ComponentStore<T>>());
        if store.as_ref().is_some_and(|s| !s.values.is_empty()) {
            self.revision = self.revision.checked_add(1).expect("world revision exhausted");
            self.component_revisions.insert(TypeId::of::<T>(), self.revision);
        }
        let revision = self.revision;
        store.into_iter().flat_map(move |s| {
            s.revisions.fill(revision);
            s.entities.iter().copied().zip(s.values.iter_mut())
        })
    }

    /// Replace selected components, marking only actual changes. All changes
    /// from this call share one revision. Returning None leaves a value alone.
    pub fn update_components_if_changed<T: Send + Sync + PartialEq + 'static>(
        &mut self,
        mut update: impl FnMut(Entity, &T) -> Option<T>,
    ) -> usize {
        let Some(store) =
            self.stores.get_mut(&TypeId::of::<T>()).and_then(|s| s.as_any_mut().downcast_mut::<ComponentStore<T>>())
        else {
            return 0;
        };
        let mut revision = None;
        let mut changed = 0;
        for ((&entity, value), stamp) in store.entities.iter().zip(&mut store.values).zip(&mut store.revisions) {
            let Some(next) = update(entity, value) else { continue };
            if *value == next {
                continue;
            }
            let current = *revision.get_or_insert_with(|| {
                self.revision = self.revision.checked_add(1).expect("world revision exhausted");
                self.component_revisions.insert(TypeId::of::<T>(), self.revision);
                self.revision
            });
            *value = next;
            *stamp = current;
            changed += 1;
        }
        changed
    }

    /// Components inserted or mutably accessed after `since`. Mutable access marks
    /// a component even when its value is unchanged. Removed components are absent.
    pub fn components_changed_since<T: Send + Sync + 'static>(&self, since: u64) -> impl Iterator<Item = (Entity, &T)> {
        self.stores
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<ComponentStore<T>>())
            .into_iter()
            .flat_map(move |s| {
                s.entities
                    .iter()
                    .copied()
                    .zip(&s.values)
                    .zip(&s.revisions)
                    .filter_map(move |((entity, value), &revision)| (revision > since).then_some((entity, value)))
            })
    }

    /// Join two component types, scanning the smaller store first.
    pub fn pairs<A: Send + Sync + 'static, B: Send + Sync + 'static>(&self) -> impl Iterator<Item = (Entity, &A, &B)> {
        let a = self.stores.get(&TypeId::of::<A>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<A>>());
        let b = self.stores.get(&TypeId::of::<B>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<B>>());
        let scan_a = a.map_or(0, |s| s.values.len()) <= b.map_or(0, |s| s.values.len());
        let count = match (a, b) {
            (Some(a), Some(b)) => {
                if scan_a {
                    a.values.len()
                } else {
                    b.values.len()
                }
            }
            _ => 0,
        };
        (0..count).filter_map(move |i| {
            let (a, b) = (a?, b?);
            let entity = if scan_a { a.entities[i] } else { b.entities[i] };
            let av = if scan_a { &a.values[i] } else { a.values.get(*a.indices.get(&entity)?)? };
            let bv = if scan_a { b.values.get(*b.indices.get(&entity)?)? } else { &b.values[i] };
            Some((entity, av, bv))
        })
    }

    /// Join components when either was inserted or mutably accessed after the cursor.
    /// Removed components are absent from the result.
    pub fn pairs_changed_since<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &self,
        since: u64,
    ) -> impl Iterator<Item = (Entity, &A, &B)> {
        let a = self.stores.get(&TypeId::of::<A>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<A>>());
        let b = self.stores.get(&TypeId::of::<B>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<B>>());
        self.pairs::<A, B>().filter(move |(entity, _, _)| {
            let (Some(a), Some(b)) = (a, b) else { return false };
            a.indices.get(entity).is_some_and(|&i| a.revisions[i] > since)
                || b.indices.get(entity).is_some_and(|&i| b.revisions[i] > since)
        })
    }

    /// Join three components when at least one changed after the cursor.
    /// Removed components are absent from the result.
    pub fn triples_changed_since<A: Send + Sync + 'static, B: Send + Sync + 'static, C: Send + Sync + 'static>(
        &self,
        since: u64,
    ) -> impl Iterator<Item = (Entity, &A, &B, &C)> {
        fn changed<T: Send + Sync + 'static>(world: &World, entity: Entity, since: u64) -> bool {
            let Some(store) =
                world.stores.get(&TypeId::of::<T>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<T>>())
            else {
                return false;
            };
            store.indices.get(&entity).is_some_and(|&i| store.revisions[i] > since)
        }
        self.triples::<A, B, C>().filter(move |(entity, _, _, _)| {
            changed::<A>(self, *entity, since)
                || changed::<B>(self, *entity, since)
                || changed::<C>(self, *entity, since)
        })
    }

    /// Join three component types, scanning the smallest store first.
    /// Repeated types are supported for read only queries.
    pub fn triples<A: Send + Sync + 'static, B: Send + Sync + 'static, C: Send + Sync + 'static>(
        &self,
    ) -> impl Iterator<Item = (Entity, &A, &B, &C)> {
        let a = self.stores.get(&TypeId::of::<A>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<A>>());
        let b = self.stores.get(&TypeId::of::<B>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<B>>());
        let c = self.stores.get(&TypeId::of::<C>()).and_then(|s| s.as_any().downcast_ref::<ComponentStore<C>>());
        let candidates: &[Entity] = match (a, b, c) {
            (Some(a), Some(b), Some(c)) => [a.entities.as_slice(), b.entities.as_slice(), c.entities.as_slice()]
                .into_iter()
                .min_by_key(|entities| entities.len())
                .unwrap(),
            _ => &[],
        };
        candidates.iter().copied().filter_map(move |entity| {
            let (a, b, c) = (a?, b?, c?);
            Some((
                entity,
                &a.values[*a.indices.get(&entity)?],
                &b.values[*b.indices.get(&entity)?],
                &c.values[*c.indices.get(&entity)?],
            ))
        })
    }
}

impl World {
    /// Join a read-only component with a mutable component. Only the mutable
    /// Update a joined component only when its value changes.
    /// Unchanged values retain their revisions. Returns false for aliased types.
    pub fn update_read_join<A: Send + Sync + 'static, B: Send + Sync + PartialEq + 'static>(
        &mut self,
        mut update: impl FnMut(Entity, &A, &B) -> Option<B>,
    ) -> bool {
        let keys = [TypeId::of::<A>(), TypeId::of::<B>()];
        if keys[0] == keys[1] {
            return false;
        }
        let [Some(a), Some(b)] = self.stores.get_disjoint_mut([&keys[0], &keys[1]]) else { return true };
        let a = a.as_any().downcast_ref::<ComponentStore<A>>().expect("component store type mismatch");
        let b = b.as_any_mut().downcast_mut::<ComponentStore<B>>().expect("component store type mismatch");
        let mut revision = None;
        for (index, (&entity, value)) in b.entities.iter().zip(&mut b.values).enumerate() {
            let Some(&source) = a.indices.get(&entity) else { continue };
            let Some(next) = update(entity, &a.values[source], value) else { continue };
            if *value == next {
                continue;
            }
            let revision = *revision.get_or_insert_with(|| {
                self.revision = self.revision.checked_add(1).expect("world revision exhausted");
                self.revision
            });
            *value = next;
            b.revisions[index] = revision;
        }
        true
    }

    /// component is marked changed. Identical types are rejected.
    pub fn for_each_read_write<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &mut self,
        mut visit: impl FnMut(Entity, &A, &mut B),
    ) -> bool {
        let keys = [TypeId::of::<A>(), TypeId::of::<B>()];
        if keys[0] == keys[1] {
            return false;
        }
        let [Some(a), Some(b)] = self.stores.get_disjoint_mut([&keys[0], &keys[1]]) else { return true };
        let a = a.as_any().downcast_ref::<ComponentStore<A>>().expect("component store type mismatch");
        let b = b.as_any_mut().downcast_mut::<ComponentStore<B>>().expect("component store type mismatch");
        let mut revision = None;
        let mut mark = || {
            *revision.get_or_insert_with(|| {
                self.revision = self.revision.checked_add(1).expect("world revision exhausted");
                self.revision
            })
        };
        if a.values.len() <= b.values.len() {
            for (&entity, value) in a.entities.iter().zip(&a.values) {
                if let Some(&index) = b.indices.get(&entity) {
                    b.revisions[index] = mark();
                    visit(entity, value, &mut b.values[index]);
                }
            }
        } else {
            for (index, (&entity, value)) in b.entities.iter().zip(&mut b.values).enumerate() {
                if let Some(&a_index) = a.indices.get(&entity) {
                    b.revisions[index] = mark();
                    visit(entity, &a.values[a_index], value);
                }
            }
        }
        true
    }

    /// Join two read-only components with one mutable component. Only the
    /// mutable component is marked changed. Repeated types are rejected.
    pub fn for_each_read_read_write<A: Send + Sync + 'static, B: Send + Sync + 'static, C: Send + Sync + 'static>(
        &mut self,
        mut visit: impl FnMut(Entity, &A, &B, &mut C),
    ) -> bool {
        let keys = [TypeId::of::<A>(), TypeId::of::<B>(), TypeId::of::<C>()];
        if keys[0] == keys[1] || keys[0] == keys[2] || keys[1] == keys[2] {
            return false;
        }
        let [Some(a), Some(b), Some(c)] = self.stores.get_disjoint_mut([&keys[0], &keys[1], &keys[2]]) else {
            return true;
        };
        let a = a.as_any().downcast_ref::<ComponentStore<A>>().expect("component store type mismatch");
        let b = b.as_any().downcast_ref::<ComponentStore<B>>().expect("component store type mismatch");
        let c = c.as_any_mut().downcast_mut::<ComponentStore<C>>().expect("component store type mismatch");
        let mut revision = None;
        let mut mark = || {
            *revision.get_or_insert_with(|| {
                self.revision = self.revision.checked_add(1).expect("world revision exhausted");
                self.revision
            })
        };
        if a.values.len() <= b.values.len() && a.values.len() <= c.values.len() {
            for (&entity, value) in a.entities.iter().zip(&a.values) {
                if let (Some(&bi), Some(&ci)) = (b.indices.get(&entity), c.indices.get(&entity)) {
                    c.revisions[ci] = mark();
                    visit(entity, value, &b.values[bi], &mut c.values[ci]);
                }
            }
        } else if b.values.len() <= c.values.len() {
            for (&entity, value) in b.entities.iter().zip(&b.values) {
                if let (Some(&ai), Some(&ci)) = (a.indices.get(&entity), c.indices.get(&entity)) {
                    c.revisions[ci] = mark();
                    visit(entity, &a.values[ai], value, &mut c.values[ci]);
                }
            }
        } else {
            for (ci, (&entity, value)) in c.entities.iter().zip(&mut c.values).enumerate() {
                if let (Some(&ai), Some(&bi)) = (a.indices.get(&entity), b.indices.get(&entity)) {
                    c.revisions[ci] = mark();
                    visit(entity, &a.values[ai], &b.values[bi], value);
                }
            }
        }
        true
    }

    /// Visit matching components mutably. Identical component types are rejected.
    pub fn for_each_pair_mut<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &mut self,
        mut visit: impl FnMut(Entity, &mut A, &mut B),
    ) -> bool {
        let keys = [TypeId::of::<A>(), TypeId::of::<B>()];
        if keys[0] == keys[1] {
            return false;
        }
        let [Some(a), Some(b)] = self.stores.get_disjoint_mut([&keys[0], &keys[1]]) else { return true };
        let mut revision = None;
        let mut mark = || {
            *revision.get_or_insert_with(|| {
                self.revision = self.revision.checked_add(1).expect("world revision exhausted");
                self.revision
            })
        };
        let a = a.as_any_mut().downcast_mut::<ComponentStore<A>>().expect("component store type mismatch");
        let b = b.as_any_mut().downcast_mut::<ComponentStore<B>>().expect("component store type mismatch");
        if a.values.len() <= b.values.len() {
            for (a_index, (&entity, value)) in a.entities.iter().zip(&mut a.values).enumerate() {
                if let Some(&index) = b.indices.get(&entity) {
                    a.revisions[a_index] = mark();
                    b.revisions[index] = mark();
                    visit(entity, value, &mut b.values[index]);
                }
            }
        } else {
            for (b_index, (&entity, value)) in b.entities.iter().zip(&mut b.values).enumerate() {
                if let Some(&index) = a.indices.get(&entity) {
                    b.revisions[b_index] = mark();
                    a.revisions[index] = mark();
                    visit(entity, &mut a.values[index], value);
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn removal_queries_reuse_storage_and_preserve_it_on_expiry() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, 1u32);
        let before = world.revision();
        world.remove::<u32>(entity);
        let mut output = Vec::with_capacity(8);
        world.removed_since_into::<u32>(before, &mut output).unwrap();
        assert_eq!(output, [entity]);
        assert_eq!(output.capacity(), 8);
        world.removals.get_mut(&TypeId::of::<u32>()).unwrap().discarded_through = before + 1;
        assert!(world.removed_since_into::<u32>(before, &mut output).is_none());
        assert_eq!(output, [entity]);
        world.removed_since_into::<u64>(before, &mut output).unwrap();
        assert!(output.is_empty());
    }

    #[test]
    fn conditional_join_marks_only_changed_components() {
        let mut world = World::new();
        let (a, b) = (world.spawn(), world.spawn());
        world.insert(a, 1u32);
        world.insert(b, 2u32);
        world.insert(a, 1u64);
        world.insert(b, 2u64);
        let revision = world.revision();
        assert!(!world.update_read_join::<u32, u32>(|_, _, _| None));
        assert!(world.update_read_join::<u32, u64>(|_, source, target| { Some(*target + u64::from(*source == 2)) }));
        let changed: Vec<_> = world.components_changed_since::<u64>(revision).map(|(e, _)| e).collect();
        assert_eq!(changed, [b]);
        let revision = world.revision();
        world.update_read_join::<u32, u64>(|_, _, _| None);
        assert_eq!(world.revision(), revision);
    }

    use super::*;

    #[test]
    fn bulk_updates_mark_only_changed_components_in_one_revision() {
        let mut world = World::new();
        let entities: Vec<_> = (0..3).map(|_| world.spawn()).collect();
        for (i, &entity) in entities.iter().enumerate() {
            world.insert(entity, i as u32);
        }
        let before = world.revision();
        assert_eq!(world.update_components_if_changed::<u32>(|_, value| Some(*value)), 0);
        assert_eq!(world.revision(), before);
        assert_eq!(world.update_components_if_changed::<u32>(|_, value| (*value > 0).then_some(value + 10)), 2);
        assert_eq!(world.revision(), before + 1);
        let changed: HashSet<_> = world.components_changed_since::<u32>(before).map(|(entity, _)| entity).collect();
        assert_eq!(changed, HashSet::from([entities[1], entities[2]]));
    }

    #[test]
    fn conditional_insert_only_marks_real_changes() {
        let mut world = World::new();
        let entity = world.spawn();
        assert_eq!(world.insert_if_changed(entity, 1u32), Some(true));
        let revision = world.revision();
        assert_eq!(world.insert_if_changed(entity, 1u32), Some(false));
        assert_eq!(world.revision(), revision);
        assert_eq!(world.components_changed_since::<u32>(revision).count(), 0);
        assert_eq!(world.insert_if_changed(entity, 2u32), Some(true));
        assert_eq!(world.components_changed_since::<u32>(revision).count(), 1);
        world.despawn(entity);
        assert_eq!(world.insert_if_changed(entity, 3u32), None);
    }

    #[test]
    fn changed_pairs_include_either_component_and_exclude_removals() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, 1u32);
        world.insert(a, 2u64);
        world.insert(b, 3u32);
        world.insert(b, 4u64);
        let cursor = world.revision();
        *world.get_mut::<u32>(a).unwrap() = 5;
        *world.get_mut::<u64>(b).unwrap() = 6;
        assert_eq!(world.pairs_changed_since::<u32, u64>(cursor).count(), 2);
        world.remove::<u64>(b);
        let changed: Vec<_> = world.pairs_changed_since::<u32, u64>(cursor).map(|(e, _, _)| e).collect();
        assert_eq!(changed, [a]);
        assert_eq!(world.pairs_changed_since::<u32, u32>(cursor).count(), 1);
    }

    #[test]
    fn disjoint_mutable_joins_leave_revision_unchanged() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, 1u32);
        world.insert(b, 2u64);
        let revision = world.revision();
        assert!(world.for_each_read_write::<u32, u64>(|_, _, _| panic!("disjoint")));
        assert!(world.for_each_pair_mut::<u32, u64>(|_, _, _| panic!("disjoint")));
        assert_eq!(world.revision(), revision);
    }

    #[test]
    fn read_write_join_marks_only_writable_matches() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, 2u32);
        world.insert(a, 3u64);
        world.insert(b, 4u64);
        let cursor = world.revision();
        assert!(!world.for_each_read_write::<u32, u32>(|_, _, _| unreachable!()));
        assert!(world.for_each_read_write::<u32, u64>(|_, read, write| *write += u64::from(*read)));
        assert_eq!(world.components_changed_since::<u32>(cursor).count(), 0);
        assert_eq!(world.components_changed_since::<u64>(cursor).collect::<Vec<_>>(), [(a, &5)]);
        assert_eq!(world.get::<u64>(b), Some(&4));
    }

    #[test]
    fn missing_mutable_lookups_do_not_advance_revision() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, 1u32);
        let revision = world.revision();
        assert!(world.get_mut::<u32>(Entity(999)).is_none());
        assert!(world.get_mut::<u64>(entity).is_none());
        assert!(world.for_each_pair_mut::<u32, u64>(|_, _, _| panic!("missing component")));
        assert_eq!(world.components_mut::<u64>().count(), 0);
        assert_eq!(world.revision(), revision);
        *world.get_mut::<u32>(entity).unwrap() = 2;
        assert!(world.revision() > revision);
        world.remove::<u32>(entity).unwrap();
        let after_removal = world.revision();
        assert_eq!(world.components_mut::<u32>().count(), 0);
        assert_eq!(world.revision(), after_removal);
    }
    #[test]
    fn triple_queries_handle_sparse_and_repeated_types() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, 1u32);
        world.insert(b, 2u32);
        world.insert(b, 3u64);
        world.insert(b, 4i32);
        assert_eq!(world.triples::<u32, u64, i32>().collect::<Vec<_>>(), [(b, &2, &3, &4)]);
        assert_eq!(world.triples::<u32, u32, u64>().count(), 1);
        assert_eq!(world.triples::<u32, u64, f32>().count(), 0);
    }
    #[test]
    fn resources_are_typed_and_independent_of_components() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, 7u32);
        assert_eq!(world.insert_resource(10u32), None);
        *world.resource_mut::<u32>().unwrap() += 1;
        assert_eq!(world.insert_resource(12u32), Some(11));
        assert_eq!(world.get::<u32>(entity), Some(&7));
        assert_eq!(world.remove_resource::<u32>(), Some(12));
        assert!(world.resource::<u32>().is_none());
    }
    #[test]
    fn change_cursors_follow_dense_removal_and_mutable_joins() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, 1u32);
        world.insert(b, 2u32);
        world.insert(b, 3u64);
        let cursor = world.revision();
        assert_eq!(world.components_changed_since::<u32>(cursor).count(), 0);
        world.remove::<u32>(a);
        assert!(world.for_each_pair_mut::<u32, u64>(|_, x, y| {
            *x += 1;
            *y += 1;
        }));
        assert_eq!(world.components_changed_since::<u32>(cursor).collect::<Vec<_>>(), [(b, &3)]);
        assert_eq!(world.components_changed_since::<u64>(cursor).collect::<Vec<_>>(), [(b, &4)]);
        let cursor = world.revision();
        let _ = world.get_mut::<u32>(b).unwrap();
        assert_eq!(world.components_changed_since::<u32>(cursor).count(), 1);
    }

    #[test]
    fn removal_cursors_include_despawns_and_detect_truncation() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, 1u32);
        let cursor = world.revision();
        assert!(world.despawn(entity));
        assert_eq!(world.removed_since::<u32>(cursor).unwrap(), [entity]);
        let entity = world.spawn();
        let cursor = world.revision();
        for _ in 0..=REMOVAL_HISTORY {
            world.insert(entity, 1u32);
            world.remove::<u32>(entity).unwrap();
        }
        assert!(world.removed_since::<u32>(cursor).is_none());
        assert_eq!(world.removed_since::<u32>(world.revision()).unwrap().len(), 0);
    }
    #[test]
    fn reservations_preserve_existing_components() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, 7u32);
        world.reserve_entities(100).unwrap();
        world.reserve_components::<u32>(100).unwrap();
        assert!(world.reserve_components::<u32>(usize::MAX).is_err());
        assert_eq!(world.get::<u32>(entity), Some(&7));
    }

    #[test]
    fn removing_component_keeps_entity_and_repairs_dense_index() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, 1u32);
        world.insert(b, 2u32);
        assert_eq!(world.remove::<u32>(a), Some(1));
        assert!(world.is_alive(a));
        assert_eq!(world.remove::<u32>(a), None);
        assert_eq!(world.get::<u32>(b), Some(&2));
        assert!(world.insert(a, 3u32));
    }
    #[test]
    fn typed_components_round_trip() {
        let mut world = World::new();
        let e = world.spawn();
        assert!(world.insert(e, 42_u32));
        assert_eq!(world.get::<u32>(e), Some(&42));
        assert!(world.despawn(e));
        assert!(!world.is_alive(e));
        assert_eq!(world.get::<u32>(e), None);
    }

    #[test]
    fn dense_iteration_survives_swap_remove_and_replacement() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        let c = world.spawn();
        for (e, v) in [(a, 1u32), (b, 2), (c, 3)] {
            assert!(world.insert(e, v));
        }
        assert!(world.despawn(b));
        assert_eq!(world.get::<u32>(c), Some(&3));
        assert!(world.insert(c, 4u32));
        *world.get_mut::<u32>(a).unwrap() = 5;
        assert_eq!(world.components::<u32>().collect::<Vec<_>>(), vec![(a, &5), (c, &4)]);
        assert_eq!(world.components::<u64>().count(), 0);
        assert!(!world.insert(b, 8u32));
    }

    #[test]
    fn read_read_write_join_rejects_aliases_and_marks_only_writes() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        let c = world.spawn();
        for entity in [a, b, c] {
            world.insert(entity, 1u32);
        }
        world.insert(b, 2u64);
        world.insert(b, 3i32);
        world.insert(c, 4i32);
        let before = world.revision();
        assert!(!world.for_each_read_read_write::<u32, u32, i32>(|_, _, _, _| unreachable!()));
        assert!(world.for_each_read_read_write::<u32, u64, i32>(|entity, x, y, z| {
            assert_eq!(entity, b);
            *z += *x as i32 + *y as i32;
        }));
        assert_eq!(world.get::<i32>(b), Some(&6));
        assert_eq!(world.get::<i32>(c), Some(&4));
        assert_eq!(world.components_changed_since::<u32>(before).count(), 0);
        assert_eq!(world.components_changed_since::<u64>(before).count(), 0);
        assert_eq!(world.components_changed_since::<i32>(before).count(), 1);
    }

    #[test]
    fn dense_mutation_and_join_handle_missing_components() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        let c = world.spawn();
        for e in [a, b, c] {
            world.insert(e, 1u32);
        }
        world.insert(b, 2u64);
        for (_, value) in world.components_mut::<u32>() {
            *value += 3;
        }
        assert_eq!(world.pairs::<u32, u64>().collect::<Vec<_>>(), vec![(b, &4, &2)]);
        assert_eq!(world.pairs::<u64, u32>().collect::<Vec<_>>(), vec![(b, &2, &4)]);
        assert_eq!(world.pairs::<u32, i32>().count(), 0);
        assert_eq!(world.pairs::<u32, u32>().count(), 3);
    }
}

#[cfg(test)]
mod changed_triples_tests {
    use super::*;

    #[test]
    fn changed_triples_include_any_changed_component_once() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        for e in [a, b] {
            world.insert(e, 1u32);
            world.insert(e, 2u64);
            world.insert(e, 3i32);
        }
        let cursor = world.revision();
        world.insert(a, 4u64);
        world.insert(a, 5i32);
        let changed: Vec<_> = world.triples_changed_since::<u32, u64, i32>(cursor).map(|v| v.0).collect();
        assert_eq!(changed, [a]);
        world.remove::<u32>(a);
        assert_eq!(world.triples_changed_since::<u32, u64, i32>(cursor).count(), 0);
    }
}
