//! Parent relationships and world-space transforms for ECS scenes.
use crate::{Entity, Transform, World};
use glam::Mat4;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parent(pub Entity);

/// Reparent an entity after checking the entire ancestor chain.
/// Local transforms are preserved. Passing None detaches the entity.
pub fn set_parent(world: &mut World, child: Entity, parent: Option<Entity>) -> bool {
    if !world.is_alive(child) || parent.is_some_and(|p| !world.is_alive(p)) {
        return false;
    }
    let mut cursor = parent;
    let mut seen = HashSet::new();
    while let Some(entity) = cursor {
        if entity == child || !world.is_alive(entity) || !seen.insert(entity) {
            return false;
        }
        cursor = world.get::<Parent>(entity).map(|p| p.0);
    }
    if world.get::<Parent>(child).map(|p| p.0) == parent {
        return true;
    }
    if let Some(parent) = parent {
        world.insert(child, Parent(parent))
    } else {
        world.remove::<Parent>(child);
        true
    }
}

/// Compose local transforms through the parent chain. Missing transforms,
/// despawned ancestors and cycles return None.
pub fn world_matrix(world: &World, entity: Entity) -> Option<Mat4> {
    let mut cursor = Some(entity);
    let mut seen = HashSet::new();
    let mut result = Mat4::IDENTITY;
    while let Some(entity) = cursor {
        if !world.is_alive(entity) || !seen.insert(entity) {
            return None;
        }
        let t = world.get::<Transform>(entity)?;
        if !t.is_valid() {
            return None;
        }
        result = Mat4::from_scale_rotation_translation(t.scale, t.rotation, t.translation) * result;
        if !result.is_finite() {
            return None;
        }
        cursor = world.get::<Parent>(entity).map(|p| p.0);
    }
    Some(result)
}

// Decompose affine matrices only when the reconstruction matches each basis
// vector relative to its own scale. This also handles small reflected transforms.
fn decompose_trs(matrix: Mat4) -> Option<Transform> {
    let determinant = matrix.determinant();
    if !matrix.is_finite()
        || !determinant.is_finite()
        || determinant == 0.
        || matrix.x_axis.w != 0.
        || matrix.y_axis.w != 0.
        || matrix.z_axis.w != 0.
        || matrix.w_axis.w != 1.
    {
        return None;
    }
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    let transform = Transform { scale, rotation, translation };
    if !transform.is_valid() || scale.abs().min_element() == 0. {
        return None;
    }
    let rebuilt = Mat4::from_scale_rotation_translation(scale, rotation, translation);
    let matches = [matrix.x_axis, matrix.y_axis, matrix.z_axis]
        .into_iter()
        .zip([rebuilt.x_axis, rebuilt.y_axis, rebuilt.z_axis])
        .all(|(original, reconstructed)| {
            let magnitude = original.truncate().abs().max_element();
            (original - reconstructed).abs().max_element() <= 1e-4 * magnitude
        });
    matches.then_some(transform)
}

/// Convert a world matrix to a positive-scale transform when it has no shear.
pub fn positive_trs(matrix: Mat4) -> Option<Transform> {
    let transform = decompose_trs(matrix)?;
    (matrix.determinant() > 0. && transform.scale.min_element() > 0.).then_some(transform)
}

/// Reparent while preserving the child's world transform. Reject singular
/// parents and transforms that cannot be represented without shear.
pub fn set_parent_preserve_world(world: &mut World, child: Entity, parent: Option<Entity>) -> bool {
    let Some(original) = world_matrix(world, child) else { return false };
    if world.get::<Parent>(child).map(|p| p.0) == parent {
        return true;
    }
    let parent_matrix = match parent {
        Some(p) => match world_matrix(world, p) {
            Some(m) => m,
            None => return false,
        },
        None => Mat4::IDENTITY,
    };
    let determinant = parent_matrix.determinant();
    if !determinant.is_finite() || determinant == 0. {
        return false;
    }
    let inverse = parent_matrix.inverse();
    if !inverse.is_finite() {
        return false;
    }
    let Some(local) = decompose_trs(inverse * original) else { return false };
    if !set_parent(world, child, parent) {
        return false;
    }
    world.insert(child, local)
}

/// Reusable storage for hierarchy traversal across frames.
#[derive(Default)]
pub struct HierarchyScratch {
    chain: Vec<(Entity, Mat4)>,
    visiting: HashSet<Entity>,
}

/// Cache of world transforms. Only transform and parent changes invalidate
/// the cached matrices, along with switching worlds.
#[derive(Default)]
pub struct HierarchyCache {
    world_id: Option<u64>,
    revision: Option<(u64, u64)>,
    matrices: HashMap<Entity, Mat4>,
    scratch: HierarchyScratch,
    children: HashMap<Entity, Vec<Entity>>,
    parents: HashMap<Entity, Entity>,
    world_revision: u64,
    recomputed: usize,
    pending: Vec<Entity>,
    reparented: HashSet<Entity>,
    dirty: HashSet<Entity>,
    removed: Vec<Entity>,
}

impl HierarchyCache {
    pub fn clear(&mut self) {
        self.world_id = None;
        self.revision = None;
        self.matrices.clear();
        self.children.clear();
        self.parents.clear();
        self.recomputed = 0;
        self.pending.clear();
        self.reparented.clear();
        self.dirty.clear();
        self.removed.clear();
    }

    /// Number of matrices recomputed during the last update.
    pub fn recomputed(&self) -> usize {
        self.recomputed
    }

    /// Update changed transforms and reparented subtrees. Changes to the set
    /// of transforms rebuild the cache. Invalid hierarchies clear the cache.
    pub fn update(&mut self, world: &World) -> Option<&HashMap<Entity, Mat4>> {
        let revision = (world.component_revision::<Transform>(), world.component_revision::<Parent>());
        self.recomputed = 0;
        if self.world_id == Some(world.id) && self.revision == Some(revision) {
            return Some(&self.matrices);
        }
        let structural = self.world_id != Some(world.id)
            || self.revision.is_none()
            || world.has_removed_since::<Parent>(self.world_revision).is_none()
            || world.has_removed_since::<Transform>(self.world_revision) != Some(false)
            || world
                .components_changed_since::<Transform>(self.world_revision)
                .any(|(id, _)| !self.matrices.contains_key(&id));
        self.revision = None;
        if structural {
            if !world_matrices_with_scratch(world, &mut self.matrices, &mut self.scratch) {
                self.children.clear();
                return None;
            }
            self.children.clear();
            self.parents.clear();
            for (child, parent) in world.components::<Parent>() {
                self.children.entry(parent.0).or_default().push(child);
                self.parents.insert(child, parent.0);
            }
            self.recomputed = self.matrices.len();
        } else {
            self.pending.clear();
            self.pending.extend(world.components_changed_since::<Transform>(self.world_revision).map(|(id, _)| id));
            self.reparented.clear();
            self.reparented.extend(world.components_changed_since::<Parent>(self.world_revision).map(|(id, _)| id));
            world.removed_since_into::<Parent>(self.world_revision, &mut self.removed)?;
            self.reparented.extend(self.removed.iter().copied());
            for child in self.reparented.drain() {
                if let Some(old) = self.parents.remove(&child) {
                    if let Some(children) = self.children.get_mut(&old) {
                        children.retain(|&id| id != child);
                        if children.is_empty() {
                            self.children.remove(&old);
                        }
                    }
                }
                if let Some(parent) = world.get::<Parent>(child) {
                    self.parents.insert(child, parent.0);
                    self.children.entry(parent.0).or_default().push(child);
                }
                if self.matrices.contains_key(&child) {
                    self.pending.push(child);
                }
            }
            self.dirty.clear();
            while let Some(id) = self.pending.pop() {
                if self.dirty.insert(id) {
                    if let Some(children) = self.children.get(&id) {
                        self.pending.extend(children.iter().copied());
                    }
                }
            }
            for id in &self.dirty {
                self.matrices.remove(id);
            }
            self.recomputed = self.dirty.len();
            // Existing matrices serve as resolved parents for the remaining chains.
            if fill_for_entities(world, &mut self.matrices, &mut self.scratch, self.dirty.drain()).is_none() {
                self.matrices.clear();
                self.children.clear();
                return None;
            }
        }
        self.world_id = Some(world.id);
        self.revision = Some(revision);
        self.world_revision = world.revision();
        Some(&self.matrices)
    }
}

/// Resolve all transforms once per hierarchy traversal. A malformed hierarchy
/// rejects the batch. The returned matrices are independent of storage order.
pub fn world_matrices(world: &World) -> Option<HashMap<Entity, Mat4>> {
    let mut matrices = HashMap::new();
    world_matrices_into(world, &mut matrices).then_some(matrices)
}

/// Reuse the output allocation across frames. On failure the output is cleared.
pub fn world_matrices_into(world: &World, matrices: &mut HashMap<Entity, Mat4>) -> bool {
    matrices.clear();
    world_matrices_with_scratch(world, matrices, &mut HierarchyScratch::default())
}

/// Resolve transforms using reusable traversal storage.
pub fn world_matrices_with_scratch(
    world: &World,
    matrices: &mut HashMap<Entity, Mat4>,
    scratch: &mut HierarchyScratch,
) -> bool {
    matrices.clear();
    let result = fill_world_matrices(world, matrices, scratch);
    if result.is_none() {
        matrices.clear();
    }
    result.is_some()
}

fn fill_world_matrices(
    world: &World,
    matrices: &mut HashMap<Entity, Mat4>,
    scratch: &mut HierarchyScratch,
) -> Option<()> {
    fill_for_entities(world, matrices, scratch, world.components::<Transform>().map(|(entity, _)| entity))
}

fn fill_for_entities(
    world: &World,
    matrices: &mut HashMap<Entity, Mat4>,
    scratch: &mut HierarchyScratch,
    entities: impl IntoIterator<Item = Entity>,
) -> Option<()> {
    let HierarchyScratch { chain, visiting } = scratch;
    for entity in entities {
        if matrices.contains_key(&entity) {
            continue;
        }
        chain.clear();
        visiting.clear();
        let mut cursor = Some(entity);
        let mut parent_matrix = Mat4::IDENTITY;
        while let Some(current) = cursor {
            if let Some(&matrix) = matrices.get(&current) {
                parent_matrix = matrix;
                break;
            }
            if !world.is_alive(current) || !visiting.insert(current) {
                return None;
            }
            let t = world.get::<Transform>(current)?;
            if !t.is_valid() {
                return None;
            }
            chain.push((current, Mat4::from_scale_rotation_translation(t.scale, t.rotation, t.translation)));
            cursor = world.get::<Parent>(current).map(|p| p.0);
        }
        for &(current, local) in chain.iter().rev() {
            parent_matrix *= local;
            if !parent_matrix.is_finite() {
                return None;
            }
            matrices.insert(current, parent_matrix);
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn reassigning_same_parent_preserves_revisions_and_local_transform() {
        let mut world = World::new();
        let parent = world.spawn();
        let child = world.spawn();
        world.insert(parent, Transform::default());
        let local = Transform { translation: glam::Vec3::new(0.3, 2., 4.), ..Default::default() };
        world.insert(child, local);
        assert!(set_parent(&mut world, child, Some(parent)));
        let revision = world.revision();
        assert!(set_parent(&mut world, child, Some(parent)));
        assert!(set_parent_preserve_world(&mut world, child, Some(parent)));
        assert_eq!(world.revision(), revision);
        assert_eq!(world.get::<Transform>(child), Some(&local));
    }

    #[test]
    fn composes_and_rejects_cycles_and_dead_parents() {
        let mut world = World::new();
        let parent = world.spawn();
        let child = world.spawn();
        world.insert(parent, Transform { translation: Vec3::X * 2., ..Transform::default() });
        world.insert(child, Transform { translation: Vec3::Y, ..Transform::default() });
        assert!(set_parent(&mut world, child, Some(parent)));
        let matrices = world_matrices(&world).unwrap();
        assert_eq!(matrices[&child], world_matrix(&world, child).unwrap());
        let mut reused = matrices.clone();
        assert!(world_matrices_into(&world, &mut reused));
        assert_eq!(reused, matrices);
        let mut scratch = HierarchyScratch::default();
        assert!(world_matrices_with_scratch(&world, &mut reused, &mut scratch));
        assert_eq!(reused, matrices);
        assert!(world_matrices_with_scratch(&world, &mut reused, &mut scratch));
        assert!(!set_parent(&mut world, parent, Some(child)));
        assert_eq!(world_matrix(&world, child).unwrap().transform_point3(Vec3::ZERO), Vec3::new(2., 1., 0.));
        world.despawn(parent);
        assert!(world_matrix(&world, child).is_none());
        assert!(world_matrices(&world).is_none());
        assert!(!world_matrices_with_scratch(&world, &mut reused, &mut scratch));
        assert!(reused.is_empty());
        assert!(set_parent(&mut world, child, None));
        assert_eq!(world_matrix(&world, child).unwrap().transform_point3(Vec3::ZERO), Vec3::Y);
    }

    #[test]
    fn hierarchy_cache_rebuilds_after_parent_changes_and_failures() {
        let mut world = World::new();
        let parent = world.spawn();
        let child = world.spawn();
        world.insert(parent, Transform::default());
        world.insert(child, Transform::default());
        assert!(set_parent(&mut world, child, Some(parent)));
        let mut cache = HierarchyCache::default();
        assert_eq!(cache.update(&world).unwrap()[&child], Mat4::IDENTITY);
        world.get_mut::<Transform>(parent).unwrap().translation = Vec3::X;
        assert_eq!(cache.update(&world).unwrap()[&child].transform_point3(Vec3::ZERO), Vec3::X);
        world.despawn(parent);
        assert!(cache.update(&world).is_none());
        assert!(set_parent(&mut world, child, None));
        assert!(cache.update(&world).is_some());
        cache.clear();
        assert!(cache.update(&world).is_some());
        let mut other = World::new();
        let other_entity = other.spawn();
        other.insert(other_entity, Transform { translation: Vec3::Y, ..Default::default() });
        assert_eq!(cache.update(&other).unwrap()[&other_entity].transform_point3(Vec3::ZERO), Vec3::Y);
    }

    #[test]
    fn reparent_preserves_small_transforms_and_rejects_relative_shear() {
        let mut world = World::new();
        let parent = world.spawn();
        let child = world.spawn();
        world.insert(parent, Transform { scale: Vec3::splat(1e-4), ..Default::default() });
        world.insert(child, Transform { translation: Vec3::X, scale: Vec3::splat(1e-4), ..Default::default() });
        let before = world_matrix(&world, child).unwrap();
        assert!(set_parent_preserve_world(&mut world, child, Some(parent)));
        assert!(world_matrix(&world, child).unwrap().abs_diff_eq(before, 1e-5));
        let mut shear = Mat4::from_scale(Vec3::splat(1e-4));
        shear.y_axis.x = 1e-5;
        assert!(decompose_trs(shear).is_none());
    }

    #[test]
    fn positive_trs_rejects_shear_and_reflections() {
        let matrix = Mat4::from_scale_rotation_translation(Vec3::splat(2.), glam::Quat::IDENTITY, Vec3::X);
        assert_eq!(positive_trs(matrix).unwrap().translation, Vec3::X);
        let mut shear = Mat4::IDENTITY;
        shear.y_axis.x = 0.5;
        assert!(positive_trs(shear).is_none());
        assert!(positive_trs(Mat4::from_scale(Vec3::new(-1., 1., 1.))).is_none());
        assert!(positive_trs(Mat4::from_scale(Vec3::ZERO)).is_none());
        let small = Mat4::from_scale(Vec3::splat(1e-5));
        assert!(positive_trs(small).is_some());
        let mut small_shear = small;
        small_shear.y_axis.x = 1e-6;
        assert!(positive_trs(small_shear).is_none());
        let mut perspective = Mat4::IDENTITY;
        perspective.x_axis.w = 0.1;
        assert!(positive_trs(perspective).is_none());
    }

    #[test]
    fn hierarchy_cache_ignores_unrelated_components() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, Transform::default());
        let mut cache = HierarchyCache::default();
        cache.update(&world).unwrap();
        // A sentinel detects an unnecessary rebuild.
        let sentinel = Entity(u64::MAX);
        cache.matrices.insert(sentinel, Mat4::IDENTITY);
        world.insert(entity, 42u32);
        world.get_mut::<u32>(entity).unwrap();
        world.remove::<u32>(entity);
        assert!(cache.update(&world).unwrap().contains_key(&sentinel));
        world.get_mut::<Transform>(entity).unwrap().translation = Vec3::X;
        assert!(cache.update(&world).is_some());
        cache.matrices.remove(&sentinel);
        assert_eq!(cache.matrices[&entity].w_axis.truncate(), Vec3::X);
        world.despawn(entity);
        assert!(cache.update(&world).unwrap().is_empty());
    }

    #[test]
    fn incremental_hierarchy_matches_full_rebuild_after_mixed_edits() {
        let mut world = World::new();
        let entities: Vec<_> = (0..40)
            .map(|_| {
                let entity = world.spawn();
                world.insert(entity, Transform::default());
                entity
            })
            .collect();
        for i in 1..entities.len() {
            assert!(set_parent(&mut world, entities[i], Some(entities[(i - 1) / 2])));
        }
        let mut cache = HierarchyCache::default();
        cache.update(&world).unwrap();
        let mut seed = 17u64;
        for iteration in 0..200 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let index = (seed >> 32) as usize % entities.len();
            if iteration % 7 == 0 && index > 0 {
                let parent = entities[seed as usize % index];
                assert!(set_parent(&mut world, entities[index], Some(parent)));
            } else {
                world.get_mut::<Transform>(entities[index]).unwrap().translation =
                    Vec3::new(iteration as f32 * 0.01, index as f32, 0.);
            }
            let expected = world_matrices(&world).unwrap();
            assert_eq!(cache.update(&world).unwrap(), &expected);
        }
    }

    #[test]
    fn hierarchy_cache_updates_only_changed_subtrees() {
        let mut world = World::new();
        let root = world.spawn();
        let child = world.spawn();
        let other = world.spawn();
        for entity in [root, child, other] {
            world.insert(entity, Transform::default());
        }
        assert!(set_parent(&mut world, child, Some(root)));
        let mut cache = HierarchyCache::default();
        cache.update(&world).unwrap();
        world.get_mut::<Transform>(root).unwrap().translation = Vec3::X;
        let matrices = cache.update(&world).unwrap();
        assert_eq!(matrices[&child].w_axis.truncate(), Vec3::X);
        assert_eq!(matrices[&other], Mat4::IDENTITY);
        assert_eq!(cache.recomputed(), 2);
        world.remove::<Transform>(root);
        assert!(cache.update(&world).is_none());
        world.insert(root, Transform::default());
        assert!(cache.update(&world).is_some());
    }

    #[test]
    fn reparent_updates_only_descendants_and_recovers_from_cycles() {
        let mut world = World::new();
        let entities: Vec<_> = (0..5)
            .map(|_| {
                let id = world.spawn();
                world.insert(id, Transform::default());
                id
            })
            .collect();
        let [a, b, child, leaf, unrelated] = entities[..] else { unreachable!() };
        world.get_mut::<Transform>(b).unwrap().translation = Vec3::X;
        assert!(set_parent(&mut world, child, Some(a)));
        assert!(set_parent(&mut world, leaf, Some(child)));
        let mut cache = HierarchyCache::default();
        cache.update(&world).unwrap();
        assert!(set_parent(&mut world, child, Some(b)));
        let matrices = cache.update(&world).unwrap();
        assert_eq!(matrices[&leaf].w_axis.truncate(), Vec3::X);
        assert_eq!(matrices[&unrelated], Mat4::IDENTITY);
        assert_eq!(cache.recomputed(), 2);
        // Direct component writes can bypass set_parent validation.
        world.insert(b, Parent(leaf));
        assert!(cache.update(&world).is_none());
        world.remove::<Parent>(b);
        assert_eq!(cache.update(&world).unwrap(), &world_matrices(&world).unwrap());
        assert!(set_parent(&mut world, child, None));
        assert_eq!(cache.update(&world).unwrap()[&leaf], Mat4::IDENTITY);
        assert_eq!(cache.recomputed(), 2);
    }

    #[test]
    fn hierarchy_cache_distinguishes_worlds_with_equal_revisions() {
        let (mut a, mut b) = (World::new(), World::new());
        let (ea, eb) = (a.spawn(), b.spawn());
        a.insert(ea, Transform::default());
        b.insert(eb, Transform { translation: Vec3::X, ..Default::default() });
        assert_eq!(a.revision(), b.revision());
        let mut cache = HierarchyCache::default();
        assert_eq!(cache.update(&a).unwrap()[&ea], Mat4::IDENTITY);
        assert_eq!(cache.update(&b).unwrap()[&eb].transform_point3(Vec3::ZERO), Vec3::X);
    }

    #[test]
    fn invalid_rotations_reject_hierarchy_without_partial_output() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, Transform { rotation: glam::Quat::from_xyzw(0., 0., 0., 0.), ..Default::default() });
        assert!(world_matrix(&world, entity).is_none());
        let mut matrices = HashMap::new();
        assert!(!world_matrices_into(&world, &mut matrices));
        assert!(matrices.is_empty());
        world.insert(entity, Transform { scale: Vec3::ZERO, ..Default::default() });
        assert!(world_matrix(&world, entity).is_some());
    }

    #[test]
    fn reparent_preserves_world_position_and_rejects_singular_parent() {
        let mut world = World::new();
        let parent = world.spawn();
        let child = world.spawn();
        let singular = world.spawn();
        world.insert(parent, Transform { translation: Vec3::X * 4., ..Transform::default() });
        world.insert(child, Transform { translation: Vec3::Y, ..Transform::default() });
        world.insert(singular, Transform { scale: Vec3::ZERO, ..Transform::default() });
        let original = world_matrix(&world, child).unwrap();
        assert!(set_parent_preserve_world(&mut world, child, Some(parent)));
        assert_eq!(world_matrix(&world, child).unwrap(), original);
        assert!(!set_parent_preserve_world(&mut world, child, Some(singular)));
        assert!(set_parent_preserve_world(&mut world, child, None));
        assert_eq!(world_matrix(&world, child).unwrap(), original);
    }
}
