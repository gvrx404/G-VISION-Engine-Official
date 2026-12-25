//! Spatial index for streamed static collision meshes.
use crate::{
    triangle_mesh::{MeshClosestPoint, MeshHit, MeshQueryScratch, MeshSweepHit, SphereContact, TriangleMesh},
    Bounds, Ray,
};
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct SceneClosestPoint {
    pub mesh: u64,
    pub point: MeshClosestPoint,
}

#[derive(Debug, Clone, Copy)]
pub struct SceneRayHit {
    pub mesh: u64,
    pub hit: MeshHit,
}

#[derive(Debug, Clone, Copy)]
pub struct SceneSweepHit {
    pub mesh: u64,
    pub hit: MeshSweepHit,
}

#[derive(Debug, Clone, Copy)]
pub struct SceneContact {
    pub mesh: u64,
    pub contact: SphereContact,
}

#[derive(Debug, Clone, Copy)]
enum Node {
    Leaf { bounds: Bounds, id: u64 },
    Branch { bounds: Bounds, left: usize, right: usize },
}

impl Node {
    fn build_index(items: &mut [(u64, Bounds)]) -> Result<(Vec<Self>, Option<usize>), &'static str> {
        if items.is_empty() {
            return Ok((Vec::new(), None));
        }
        let capacity = items
            .len()
            .checked_mul(2)
            .and_then(|count| count.checked_sub(1))
            .ok_or("static scene index exceeds limits")?;
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(capacity).map_err(|_| "static scene index allocation failed")?;
        let root = Self::build(items, &mut nodes);
        debug_assert_eq!(nodes.len(), capacity);
        Ok((nodes, Some(root)))
    }

    fn bounds(nodes: &[Self], index: usize) -> Bounds {
        match nodes[index] {
            Self::Leaf { bounds, .. } | Self::Branch { bounds, .. } => bounds,
        }
    }

    fn build(items: &mut [(u64, Bounds)], nodes: &mut Vec<Self>) -> usize {
        if items.len() == 1 {
            let index = nodes.len();
            nodes.push(Self::Leaf { id: items[0].0, bounds: items[0].1 });
            return index;
        }
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for (_, bounds) in items.iter() {
            min = min.min(bounds.center.as_dvec3() - bounds.half.as_dvec3());
            max = max.max(bounds.center.as_dvec3() + bounds.half.as_dvec3());
        }
        let center = ((min + max) * 0.5).as_vec3();
        let half = (max - center.as_dvec3()).max(center.as_dvec3() - min).as_vec3().map(|v| {
            if v > 0. && v < f32::MAX {
                f32::from_bits(v.to_bits() + 1)
            } else {
                v
            }
        });
        let bounds = Bounds { center, half };
        let extent = max - min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| a.1.center[axis].total_cmp(&b.1.center[axis]).then(a.0.cmp(&b.0)));
        let (left_items, right_items) = items.split_at_mut(mid);
        let left = Self::build(left_items, nodes);
        let right = Self::build(right_items, nodes);
        let index = nodes.len();
        nodes.push(Self::Branch { bounds, left, right });
        index
    }

    fn overlaps_segment(&self, start: DVec3, end: DVec3, radius: f64) -> bool {
        let bounds = *self;
        let bounds = match bounds {
            Self::Leaf { bounds, .. } | Self::Branch { bounds, .. } => bounds,
        };
        let offset = bounds.center.as_dvec3() - start;
        let half = bounds.half.as_dvec3() + DVec3::splat(radius);
        let delta = end - start;
        let (mut near, mut far) = (0f64, 1f64);
        for axis in 0..3 {
            if delta[axis] == 0. {
                if offset[axis].abs() > half[axis] {
                    return false;
                }
            } else {
                let a = (offset[axis] - half[axis]) / delta[axis];
                let b = (offset[axis] + half[axis]) / delta[axis];
                near = near.max(a.min(b));
                far = far.min(a.max(b));
                if near > far {
                    return false;
                }
            }
        }
        true
    }

    fn overlapping(nodes: &[Self], index: usize, bounds: Bounds, output: &mut Vec<u64>) -> bool {
        let node = Self::bounds(nodes, index);
        let distance = (node.center.as_dvec3() - bounds.center.as_dvec3()).abs();
        let extent = node.half.as_dvec3() + bounds.half.as_dvec3();
        if distance.cmpgt(extent).any() {
            return true;
        }
        match nodes[index] {
            Self::Leaf { id, .. } => {
                if output.try_reserve(1).is_err() {
                    return false;
                }
                output.push(id);
            }
            Self::Branch { left, right, .. } => {
                return Self::overlapping(nodes, left, bounds, output)
                    && Self::overlapping(nodes, right, bounds, output);
            }
        }
        true
    }

    fn distance_squared(nodes: &[Self], index: usize, point: DVec3) -> f64 {
        let bounds = Self::bounds(nodes, index);
        let outside = ((point - bounds.center.as_dvec3()).abs() - bounds.half.as_dvec3()).max(DVec3::ZERO);
        outside.length_squared()
    }

    // Visit the nearer child first and tighten the bound after each hit.
    fn visit_nearest(
        nodes: &[Self],
        index: usize,
        point: DVec3,
        limit: &mut f32,
        visit: &mut impl FnMut(u64, &mut f32),
    ) {
        if Self::distance_squared(nodes, index, point) > f64::from(*limit).powi(2) {
            return;
        }
        match nodes[index] {
            Self::Leaf { id, .. } => visit(id, limit),
            Self::Branch { left, right, .. } => {
                let (near, far) =
                    if Self::distance_squared(nodes, left, point) <= Self::distance_squared(nodes, right, point) {
                        (left, right)
                    } else {
                        (right, left)
                    };
                Self::visit_nearest(nodes, near, point, limit, visit);
                Self::visit_nearest(nodes, far, point, limit, visit);
            }
        }
    }

    fn visit_ray_nearest(
        nodes: &[Self],
        index: usize,
        start: DVec3,
        direction: DVec3,
        limit: &mut f32,
        visit: &mut impl FnMut(u64, &mut f32),
    ) {
        let end = start + direction * f64::from(*limit);
        if !nodes[index].overlaps_segment(start, end, 0.) {
            return;
        }
        match nodes[index] {
            Self::Leaf { id, .. } => visit(id, limit),
            Self::Branch { left, right, .. } => {
                let (near, far) =
                    if Self::distance_squared(nodes, left, start) <= Self::distance_squared(nodes, right, start) {
                        (left, right)
                    } else {
                        (right, left)
                    };
                Self::visit_ray_nearest(nodes, near, start, direction, limit, visit);
                Self::visit_ray_nearest(nodes, far, start, direction, limit, visit);
            }
        }
    }

    fn visit_sweep_nearest(
        nodes: &[Self],
        index: usize,
        start: DVec3,
        end: DVec3,
        radius: f64,
        fraction: &mut f32,
        visit: &mut impl FnMut(u64, &mut f32),
    ) {
        let limited_end = start + (end - start) * f64::from(*fraction);
        if !nodes[index].overlaps_segment(start, limited_end, radius) {
            return;
        }
        match nodes[index] {
            Self::Leaf { id, .. } => visit(id, fraction),
            Self::Branch { left, right, .. } => {
                let (near, far) =
                    if Self::distance_squared(nodes, left, start) <= Self::distance_squared(nodes, right, start) {
                        (left, right)
                    } else {
                        (right, left)
                    };
                Self::visit_sweep_nearest(nodes, near, start, end, radius, fraction, visit);
                Self::visit_sweep_nearest(nodes, far, start, end, radius, fraction, visit);
            }
        }
    }

    fn visit(nodes: &[Self], index: usize, start: DVec3, end: DVec3, radius: f64, visit: &mut impl FnMut(u64)) {
        if !nodes[index].overlaps_segment(start, end, radius) {
            return;
        }
        match nodes[index] {
            Self::Leaf { id, .. } => visit(id),
            Self::Branch { left, right, .. } => {
                Self::visit(nodes, left, start, end, radius, visit);
                Self::visit(nodes, right, start, end, radius, visit);
            }
        }
    }
}

/// Work performed by a successful streaming update.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SceneUpdateStats {
    pub inserted: usize,
    pub replaced: usize,
    pub removed: usize,
    pub index_rebuilt: bool,
}

/// Owns static meshes in a common coordinate frame. Batch construction builds
/// a balanced spatial index. Replacing the scene publishes a new index.
#[derive(Debug, Default)]
pub struct StaticMeshScene {
    meshes: BTreeMap<u64, TriangleMesh>,
    nodes: Vec<Node>,
    update_ids: Vec<u64>,
    root: Option<usize>,
    revision: u64,
}

impl StaticMeshScene {
    pub fn new(meshes: impl IntoIterator<Item = (u64, TriangleMesh)>) -> Result<Self, &'static str> {
        let mut map = BTreeMap::new();
        for (id, mesh) in meshes {
            if map.insert(id, mesh).is_some() {
                return Err("duplicate static mesh ID");
            }
        }
        let mut items = Vec::new();
        items.try_reserve_exact(map.len()).map_err(|_| "static scene bounds allocation failed")?;
        items.extend(map.iter().map(|(&id, mesh)| (id, mesh.bounds())));
        let (nodes, root) = Node::build_index(&mut items)?;
        Ok(Self { meshes: map, nodes, update_ids: Vec::new(), root, revision: 0 })
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Retained triangle mesh capacities, excluding BTreeMap bookkeeping.
    pub fn mesh_memory_bytes(&self) -> usize {
        self.meshes.values().fold(0usize, |bytes, mesh| bytes.saturating_add(mesh.memory_bytes()))
    }

    /// Retained capacity of the flat broad-phase node buffer.
    pub fn spatial_index_memory_bytes(&self) -> usize {
        self.nodes.capacity().saturating_mul(std::mem::size_of::<Node>())
    }

    /// Retained mesh, broad-phase and batch-validation buffer capacities.
    pub fn memory_bytes(&self) -> usize {
        self.mesh_memory_bytes()
            .saturating_add(self.spatial_index_memory_bytes())
            .saturating_add(self.update_ids.capacity().saturating_mul(std::mem::size_of::<u64>()))
    }

    /// Apply a streaming batch and rebuild the index once. Upserts replace
    /// existing meshes. Invalid batches leave the scene unchanged.
    pub fn update(&mut self, upserts: Vec<(u64, TriangleMesh)>, removals: &[u64]) -> Result<(), &'static str> {
        self.update_with_stats(upserts, removals).map(|_| ())
    }

    /// Apply a batch and report whether the broad-phase index was rebuilt.
    pub fn update_with_stats(
        &mut self,
        mut upserts: Vec<(u64, TriangleMesh)>,
        removals: &[u64],
    ) -> Result<SceneUpdateStats, &'static str> {
        self.update_drain_with_stats(&mut upserts, removals)
    }

    /// Apply a batch from reusable caller-owned storage, draining meshes after
    /// validation and index construction so the vector retains its capacity.
    pub fn update_drain(
        &mut self,
        upserts: &mut Vec<(u64, TriangleMesh)>,
        removals: &[u64],
    ) -> Result<(), &'static str> {
        self.update_drain_with_stats(upserts, removals).map(|_| ())
    }

    /// Apply a reusable batch and report whether the broad-phase index rebuilt.
    pub fn update_drain_with_stats(
        &mut self,
        upserts: &mut Vec<(u64, TriangleMesh)>,
        removals: &[u64],
    ) -> Result<SceneUpdateStats, &'static str> {
        for &id in removals {
            if !self.meshes.contains_key(&id) {
                return Err("invalid static mesh removal");
            }
        }
        let id_count = removals.len().checked_add(upserts.len()).ok_or("static mesh update size overflow")?;
        let ids = &mut self.update_ids;
        ids.clear();
        ids.try_reserve_exact(id_count).map_err(|_| "static mesh update allocation failed")?;
        ids.extend_from_slice(removals);
        ids.extend(upserts.iter().map(|(id, _)| *id));
        ids.sort_unstable();
        for pair in ids.windows(2) {
            if pair[0] == pair[1] {
                let removal_count = removals.iter().filter(|&&id| id == pair[0]).take(2).count();
                return Err(if removal_count > 1 {
                    "invalid static mesh removal"
                } else {
                    "duplicate static mesh update"
                });
            }
        }
        if ids.is_empty() {
            return Ok(SceneUpdateStats::default());
        }
        let inserted = upserts.iter().filter(|(id, _)| !self.meshes.contains_key(id)).count();
        let replaced = upserts.len() - inserted;
        let revision = self.revision.checked_add(1).ok_or("static scene revision exhausted")?;
        // Mesh replacements with identical bounds do not change the scene index.
        let rebuild = !removals.is_empty()
            || upserts.iter().any(|(id, mesh)| {
                self.meshes.get(id).is_none_or(|old| {
                    let a = old.bounds();
                    let b = mesh.bounds();
                    a.center != b.center || a.half != b.half
                })
            });
        let index = if rebuild {
            let count = self
                .meshes
                .len()
                .checked_sub(removals.len())
                .and_then(|count| count.checked_add(inserted))
                .ok_or("static scene mesh count overflow")?;
            let mut items = Vec::new();
            items.try_reserve_exact(count).map_err(|_| "static scene bounds allocation failed")?;
            items.extend(
                self.meshes
                    .iter()
                    .filter_map(|(&id, mesh)| ids.binary_search(&id).is_err().then_some((id, mesh.bounds()))),
            );
            items.extend(upserts.iter().map(|(id, mesh)| (*id, mesh.bounds())));
            Some(Node::build_index(&mut items)?)
        } else {
            None
        };
        for id in removals {
            self.meshes.remove(id);
        }
        for (id, mesh) in upserts.drain(..) {
            self.meshes.insert(id, mesh);
        }
        if let Some((nodes, root)) = index {
            self.nodes = nodes;
            self.root = root;
        }
        self.revision = revision;
        Ok(SceneUpdateStats { inserted, replaced, removed: removals.len(), index_rebuilt: rebuild })
    }

    /// Return mesh IDs whose bounding boxes overlap the query, in ID order.
    /// Results are broad-phase candidates and may include empty surface space.
    /// Invalid bounds clear the output and return false.
    pub fn overlapping_meshes(&self, bounds: Bounds, output: &mut Vec<u64>) -> bool {
        output.clear();
        if !bounds.center.is_finite() || !bounds.half.is_finite() || bounds.half.min_element() < 0. {
            return false;
        }
        if let Some(root) = self.root {
            if !Node::overlapping(&self.nodes, root, bounds, output) {
                output.clear();
                return false;
            }
            output.sort_unstable();
        }
        true
    }

    /// Find the closest surface within the supplied distance.
    pub fn closest_point(
        &self,
        position: Vec3,
        max_distance: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<SceneClosestPoint> {
        self.closest_point_filtered(position, max_distance, scratch, |_| true)
    }

    /// Limit closest-point queries to meshes accepted by the caller.
    pub fn closest_point_filtered(
        &self,
        position: Vec3,
        max_distance: f32,
        scratch: &mut MeshQueryScratch,
        mut include: impl FnMut(u64) -> bool,
    ) -> Option<SceneClosestPoint> {
        if !position.is_finite() || !max_distance.is_finite() || max_distance < 0. {
            return None;
        }
        let mut best: Option<SceneClosestPoint> = None;
        let mut limit = max_distance;
        Node::visit_nearest(&self.nodes, self.root?, position.as_dvec3(), &mut limit, &mut |id, limit| {
            if !include(id) {
                return;
            }
            if let Some(point) = self.meshes[&id].closest_point_with_scratch(position, *limit, scratch) {
                if best.is_none_or(|b| {
                    point.distance < b.point.distance || (point.distance == b.point.distance && id < b.mesh)
                }) {
                    // Preserve equal-distance candidates despite f32 rounding.
                    *limit = f32::from_bits(point.distance.to_bits() + 1).min(max_distance);
                    best = Some(SceneClosestPoint { mesh: id, point });
                }
            }
        });
        best
    }

    /// Find the nearest triangle across resident meshes. Equal distances
    /// prefer the lower mesh ID, independent of traversal order.
    pub fn raycast(&self, ray: Ray, scratch: &mut MeshQueryScratch) -> Option<SceneRayHit> {
        self.raycast_filtered(ray, scratch, |_| true)
    }

    /// Raycast a batch in input order, reusing both traversal and output storage.
    /// Invalid rays and misses produce None at their corresponding indices.
    pub fn raycast_batch(&self, rays: &[Ray], scratch: &mut MeshQueryScratch, output: &mut Vec<Option<SceneRayHit>>) {
        self.raycast_batch_filtered(rays, scratch, output, |_, _| true);
    }

    /// Filter meshes independently for each ray in the batch.
    pub fn raycast_batch_filtered(
        &self,
        rays: &[Ray],
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneRayHit>>,
        mut include: impl FnMut(usize, u64) -> bool,
    ) {
        output.clear();
        output.reserve(rays.len());
        for (index, &ray) in rays.iter().enumerate() {
            output.push(self.raycast_filtered(ray, scratch, |id| include(index, id)));
        }
    }

    /// Raycast only meshes accepted by the caller.
    pub fn raycast_filtered(
        &self,
        ray: Ray,
        scratch: &mut MeshQueryScratch,
        mut include: impl FnMut(u64) -> bool,
    ) -> Option<SceneRayHit> {
        let direction = crate::ray_direction(ray.direction)?;
        if !ray.origin.is_finite() || !ray.max_distance.is_finite() || ray.max_distance < 0. {
            return None;
        }
        let start = ray.origin.as_dvec3();
        let mut best: Option<SceneRayHit> = None;
        let mut limit = ray.max_distance;
        Node::visit_ray_nearest(&self.nodes, self.root?, start, direction, &mut limit, &mut |id, limit| {
            if !include(id) {
                return;
            }
            let limited = Ray { max_distance: *limit, ..ray };
            if let Some(hit) = self.meshes[&id].raycast_with_scratch(limited, scratch) {
                if best.is_none_or(|b| hit.distance < b.hit.distance || (hit.distance == b.hit.distance && id < b.mesh))
                {
                    // Keep ties after rounding the hit distance to f32.
                    *limit = f32::from_bits(hit.distance.to_bits() + 1).min(ray.max_distance);
                    best = Some(SceneRayHit { mesh: id, hit });
                }
            }
        });
        best
    }

    /// Find closest points for independent queries in input order.
    pub fn closest_point_batch(
        &self,
        queries: &[(Vec3, f32)],
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneClosestPoint>>,
    ) {
        self.closest_point_batch_filtered(queries, scratch, output, |_, _| true);
    }

    /// Apply a per-query mesh filter. Invalid queries and misses yield None.
    pub fn closest_point_batch_filtered(
        &self,
        queries: &[(Vec3, f32)],
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneClosestPoint>>,
        mut include: impl FnMut(usize, u64) -> bool,
    ) {
        output.clear();
        output.reserve(queries.len());
        for (index, &(point, distance)) in queries.iter().enumerate() {
            output.push(self.closest_point_filtered(point, distance, scratch, |id| include(index, id)));
        }
    }

    /// Sweep spheres with individual radii and per-query mesh filters.
    pub fn sweep_sphere_batch_filtered(
        &self,
        queries: &[(Vec3, Vec3, f32)],
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneSweepHit>>,
        mut include: impl FnMut(usize, u64) -> bool,
    ) {
        output.clear();
        output.reserve(queries.len());
        for (index, &(start, end, radius)) in queries.iter().enumerate() {
            output.push(self.sweep_sphere_filtered(start, end, radius, scratch, |id| include(index, id)));
        }
    }

    /// Query individual sphere contacts with per-query mesh filters.
    pub fn sphere_contact_batch_filtered(
        &self,
        queries: &[(Vec3, f32)],
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneContact>>,
        mut include: impl FnMut(usize, u64) -> bool,
    ) {
        output.clear();
        output.reserve(queries.len());
        for (index, &(center, radius)) in queries.iter().enumerate() {
            output.push(self.sphere_contact_filtered(center, radius, scratch, |id| include(index, id)));
        }
    }

    /// Sweep equally sized spheres in input order using reusable storage.
    /// Invalid sweeps and misses produce None.
    pub fn sweep_sphere_batch(
        &self,
        sweeps: &[(Vec3, Vec3)],
        radius: f32,
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneSweepHit>>,
    ) {
        output.clear();
        output.reserve(sweeps.len());
        for &(start, end) in sweeps {
            output.push(self.sweep_sphere(start, end, radius, scratch));
        }
    }

    /// Query equally sized spheres in input order using reusable storage.
    pub fn sphere_contact_batch(
        &self,
        centers: &[Vec3],
        radius: f32,
        scratch: &mut MeshQueryScratch,
        output: &mut Vec<Option<SceneContact>>,
    ) {
        output.clear();
        output.reserve(centers.len());
        for &center in centers {
            output.push(self.sphere_contact(center, radius, scratch));
        }
    }

    pub fn sweep_sphere(
        &self,
        start: Vec3,
        end: Vec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<SceneSweepHit> {
        self.sweep_sphere_filtered(start, end, radius, scratch, |_| true)
    }

    /// Sweep only meshes accepted by the caller.
    pub fn sweep_sphere_filtered(
        &self,
        start: Vec3,
        end: Vec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
        mut include: impl FnMut(u64) -> bool,
    ) -> Option<SceneSweepHit> {
        if !start.is_finite() || !end.is_finite() || !radius.is_finite() || radius < 0. {
            return None;
        }
        let mut best = None::<SceneSweepHit>;
        let mut fraction = 1.;
        Node::visit_sweep_nearest(
            &self.nodes,
            self.root?,
            start.as_dvec3(),
            end.as_dvec3(),
            f64::from(radius),
            &mut fraction,
            &mut |id, fraction| {
                if !include(id) {
                    return;
                }
                if let Some(hit) = self.meshes[&id].sweep_sphere_with_scratch(start, end, radius, scratch) {
                    if best.is_none_or(|b| {
                        hit.fraction < b.hit.fraction || (hit.fraction == b.hit.fraction && id < b.mesh)
                    }) {
                        *fraction = f32::from_bits(hit.fraction.to_bits() + 1).min(1.);
                        best = Some(SceneSweepHit { mesh: id, hit });
                    }
                }
            },
        );
        best
    }

    pub fn sphere_contact(&self, center: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<SceneContact> {
        self.sphere_contact_filtered(center, radius, scratch, |_| true)
    }

    /// Find the deepest contact among accepted meshes.
    pub fn sphere_contact_filtered(
        &self,
        center: Vec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
        mut include: impl FnMut(u64) -> bool,
    ) -> Option<SceneContact> {
        if !center.is_finite() || !radius.is_finite() || radius < 0. {
            return None;
        }
        let mut best = None::<SceneContact>;
        Node::visit(&self.nodes, self.root?, center.as_dvec3(), center.as_dvec3(), f64::from(radius), &mut |id| {
            if !include(id) {
                return;
            }
            if let Some(contact) = self.meshes[&id].sphere_contact_with_scratch(center, radius, scratch) {
                if best.is_none_or(|b| {
                    contact.penetration > b.contact.penetration
                        || (contact.penetration == b.contact.penetration && id < b.mesh)
                }) {
                    best = Some(SceneContact { mesh: id, contact });
                }
            }
        });
        best
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn broad_phase_overlap_returns_sorted_candidates_and_rejects_invalid_bounds() {
        let mesh = || {
            TriangleMesh::new(&[Vec3::new(-1., 0., -1.), Vec3::new(1., 0., -1.), Vec3::new(0., 0., 1.)], &[0, 1, 2])
                .unwrap()
        };
        let scene = StaticMeshScene::new([(9, mesh()), (2, mesh())]).unwrap();
        let mut ids = vec![100];
        assert!(scene.overlapping_meshes(Bounds { center: Vec3::ZERO, half: Vec3::ONE }, &mut ids));
        assert_eq!(ids, [2, 9]);
        assert!(scene.overlapping_meshes(Bounds { center: Vec3::X * 10., half: Vec3::ONE }, &mut ids));
        assert!(ids.is_empty());
        assert!(!scene.overlapping_meshes(Bounds { center: Vec3::ZERO, half: -Vec3::ONE }, &mut ids));
        assert!(ids.is_empty());
    }
    use super::*;

    fn floor(x: f32) -> TriangleMesh {
        TriangleMesh::new(&[Vec3::new(x - 2., 0., -2.), Vec3::new(x + 2., 0., -2.), Vec3::new(x, 0., 2.)], &[0, 1, 2])
            .unwrap()
    }

    #[test]
    fn scene_queries_select_mesh_and_handle_empty_scenes() {
        let scene = StaticMeshScene::new([(9, floor(10.)), (3, floor(0.)), (2, floor(0.))]).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let hit = scene.sweep_sphere(Vec3::Y * 2., -Vec3::Y * 2., 0.5, &mut scratch).unwrap();
        assert_eq!(hit.mesh, 2);
        assert!((hit.hit.fraction - 0.375).abs() < 1e-6);
        let contact = scene.sphere_contact(Vec3::new(10., 0.25, 0.), 0.5, &mut scratch).unwrap();
        assert_eq!(contact.mesh, 9);
        assert_eq!(contact.contact.penetration, 0.25);
        assert!(StaticMeshScene::default().sweep_sphere(Vec3::ZERO, Vec3::Y, 1., &mut scratch).is_none());
        assert!(StaticMeshScene::new([(1, floor(0.)), (1, floor(2.))]).is_err());
    }

    #[test]
    fn batch_rays_preserve_order_filter_and_reuse_storage() {
        let scene = StaticMeshScene::new([(2, floor(0.)), (3, floor(0.))]).unwrap();
        let ray = Ray { origin: Vec3::Y * 2., direction: -Vec3::Y, max_distance: 4. };
        let rays = [ray, Ray { direction: Vec3::ZERO, ..ray }, ray, ray];
        let mut scratch = MeshQueryScratch::default();
        let mut output = Vec::with_capacity(8);
        let capacity = output.capacity();
        scene.raycast_batch_filtered(&rays, &mut scratch, &mut output, |index, id| {
            index == 0 || (index == 2 && id == 3)
        });
        assert_eq!(output.iter().map(|hit| hit.map(|h| h.mesh)).collect::<Vec<_>>(), [Some(2), None, Some(3), None]);
        assert_eq!(output.capacity(), capacity);
        scene.raycast_batch(&[], &mut scratch, &mut output);
        assert!(output.is_empty());
    }

    #[test]
    fn sphere_batches_match_individual_queries() {
        let scene = StaticMeshScene::new([(2, floor(0.))]).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let sweeps = [(Vec3::Y * 2., -Vec3::Y * 2.), (Vec3::Y * 4., Vec3::Y * 3.), (Vec3::NAN, Vec3::ZERO)];
        let mut hits = Vec::new();
        scene.sweep_sphere_batch(&sweeps, 0.5, &mut scratch, &mut hits);
        for (hit, &(start, end)) in hits.iter().zip(&sweeps) {
            assert_eq!(hit.map(|h| h.mesh), scene.sweep_sphere(start, end, 0.5, &mut scratch).map(|h| h.mesh));
        }
        let centers = [Vec3::Y * 0.25, Vec3::Y * 2., Vec3::NAN];
        let mut contacts = Vec::new();
        scene.sphere_contact_batch(&centers, 0.5, &mut scratch, &mut contacts);
        assert_eq!(contacts.iter().map(|hit| hit.map(|h| h.mesh)).collect::<Vec<_>>(), [Some(2), None, None]);
        scene.sphere_contact_batch(&[], 0.5, &mut scratch, &mut contacts);
        assert!(contacts.is_empty());
    }

    #[test]
    fn filtered_batches_preserve_order_and_individual_radii() {
        let scene = StaticMeshScene::new([(2, floor(0.)), (3, floor(0.))]).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let include = |index: usize, id: u64| index == 0 || (index == 1 && id == 3);
        let queries = [(Vec3::Y, 2.), (Vec3::Y, 2.), (Vec3::Y, 2.), (Vec3::NAN, 2.)];
        let mut points = Vec::new();
        scene.closest_point_batch_filtered(&queries, &mut scratch, &mut points, include);
        assert_eq!(points.iter().map(|h| h.map(|h| h.mesh)).collect::<Vec<_>>(), [Some(2), Some(3), None, None]);
        let mut contacts = Vec::new();
        scene.sphere_contact_batch_filtered(
            &[(Vec3::Y * 0.5, 0.6), (Vec3::Y * 0.5, 0.6), (Vec3::ZERO, -1.)],
            &mut scratch,
            &mut contacts,
            include,
        );
        assert_eq!(contacts.iter().map(|h| h.map(|h| h.mesh)).collect::<Vec<_>>(), [Some(2), Some(3), None]);
        let mut sweeps = Vec::new();
        scene.sweep_sphere_batch_filtered(
            &[(Vec3::Y, -Vec3::Y, 0.2), (Vec3::Y, -Vec3::Y, 0.5), (Vec3::Y, Vec3::Y, 0.1)],
            &mut scratch,
            &mut sweeps,
            include,
        );
        assert_eq!(sweeps.iter().map(|h| h.map(|h| h.mesh)).collect::<Vec<_>>(), [Some(2), Some(3), None]);
        assert!((sweeps[0].unwrap().hit.fraction - 0.4).abs() < 1e-5);
        assert!((sweeps[1].unwrap().hit.fraction - 0.25).abs() < 1e-5);
        scene.closest_point_batch(&[], &mut scratch, &mut points);
        assert!(points.is_empty());
    }

    #[test]
    fn closest_point_respects_radius_and_mesh_ties() {
        let scene = StaticMeshScene::new([(9, floor(10.)), (3, floor(0.)), (2, floor(0.))]).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let hit = scene.closest_point(Vec3::Y * 2., 3., &mut scratch).unwrap();
        assert_eq!(hit.mesh, 2);
        assert_eq!(hit.point.point, Vec3::ZERO);
        assert_eq!(hit.point.distance, 2.);
        assert!(scene.closest_point(Vec3::Y * 2., 1., &mut scratch).is_none());
        assert!(scene.closest_point(Vec3::NAN, 3., &mut scratch).is_none());
    }

    #[test]
    fn nearest_query_prunes_far_meshes_after_a_hit() {
        let scene = StaticMeshScene::new((0..32).map(|id| (id, floor(id as f32 * 10.)))).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let mut visited = Vec::new();
        let hit = scene
            .closest_point_filtered(Vec3::Y, 400., &mut scratch, |id| {
                visited.push(id);
                true
            })
            .unwrap();
        assert_eq!(hit.mesh, 0);
        assert_eq!(visited, [0]);
        let hit = scene.closest_point_filtered(Vec3::Y, 400., &mut scratch, |id| id != 0).unwrap();
        assert_eq!(hit.mesh, 1);
    }

    #[test]
    fn raycast_selects_nearest_mesh_and_stable_ties() {
        let scene = StaticMeshScene::new([(9, floor(10.)), (3, floor(0.)), (2, floor(0.))]).unwrap();
        let ray = Ray { origin: Vec3::Y * 2., direction: -Vec3::Y * 10., max_distance: 3. };
        let mut scratch = MeshQueryScratch::default();
        let hit = scene.raycast(ray, &mut scratch).unwrap();
        assert_eq!(hit.mesh, 2);
        assert!((hit.hit.distance - 2.).abs() < 1e-6);
        assert_eq!(scene.raycast_filtered(ray, &mut scratch, |id| id == 3).unwrap().mesh, 3);
        assert!(scene.raycast_filtered(ray, &mut scratch, |_| false).is_none());
        assert_eq!(scene.closest_point_filtered(Vec3::Y, 2., &mut scratch, |id| id == 3).unwrap().mesh, 3);
        assert!(scene.raycast(Ray { max_distance: 1., ..ray }, &mut scratch).is_none());
        assert!(scene.raycast(Ray { direction: Vec3::ZERO, ..ray }, &mut scratch).is_none());
    }

    #[test]
    fn ray_query_prunes_meshes_behind_the_nearest_hit() {
        let meshes = (0..16).map(|id| {
            let y = -(id as f32) * 10.;
            let mesh =
                TriangleMesh::new(&[Vec3::new(-2., y, -2.), Vec3::new(2., y, -2.), Vec3::new(0., y, 2.)], &[0, 1, 2])
                    .unwrap();
            (id, mesh)
        });
        let scene = StaticMeshScene::new(meshes).unwrap();
        let ray = Ray { origin: Vec3::Y, direction: -Vec3::Y, max_distance: 200. };
        let mut visited = Vec::new();
        let mut scratch = MeshQueryScratch::default();
        let hit = scene
            .raycast_filtered(ray, &mut scratch, |id| {
                visited.push(id);
                true
            })
            .unwrap();
        assert_eq!(hit.mesh, 0);
        assert_eq!(visited, [0]);
        assert_eq!(scene.raycast_filtered(ray, &mut scratch, |id| id != 0).unwrap().mesh, 1);
    }

    #[test]
    fn sphere_sweep_prefers_first_surface_and_stable_ties() {
        let floor_at = |y| {
            TriangleMesh::new(&[Vec3::new(-2., y, -2.), Vec3::new(2., y, -2.), Vec3::new(0., y, 2.)], &[0, 1, 2])
                .unwrap()
        };
        let scene = StaticMeshScene::new([(8, floor_at(0.)), (2, floor_at(0.)), (1, floor_at(-5.))]).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let hit = scene.sweep_sphere(Vec3::Y * 2., -Vec3::Y * 10., 0.5, &mut scratch).unwrap();
        assert_eq!(hit.mesh, 2);
        assert!((hit.hit.fraction - 0.125).abs() < 1e-6);
        let initial = scene.sweep_sphere(Vec3::Y * 0.25, -Vec3::Y, 0.5, &mut scratch).unwrap();
        assert_eq!(initial.mesh, 2);
        assert_eq!(initial.hit.fraction, 0.);
    }

    #[test]
    fn filtered_sweeps_and_contacts_ignore_excluded_meshes() {
        let scene = StaticMeshScene::new([(2, floor(0.)), (3, floor(0.))]).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let hit = scene.sweep_sphere_filtered(Vec3::Y, -Vec3::Y, 0.5, &mut scratch, |id| id == 3).unwrap();
        assert_eq!(hit.mesh, 3);
        let contact = scene.sphere_contact_filtered(Vec3::Y * 0.25, 0.5, &mut scratch, |id| id == 3).unwrap();
        assert_eq!(contact.mesh, 3);
        assert!(scene.sweep_sphere_filtered(Vec3::Y, -Vec3::Y, 0.5, &mut scratch, |_| false).is_none());
        assert!(scene.sphere_contact_filtered(Vec3::ZERO, 0.5, &mut scratch, |_| false).is_none());
    }

    #[test]
    fn revision_exhaustion_preserves_scene() {
        let mut scene = StaticMeshScene::new([(1, floor(0.))]).unwrap();
        scene.revision = u64::MAX;
        assert!(scene.update(vec![(2, floor(10.))], &[1]).is_err());
        assert_eq!(scene.revision(), u64::MAX);
        assert!(scene.meshes.contains_key(&1));
        assert!(!scene.meshes.contains_key(&2));
        assert!(scene.update(Vec::new(), &[]).is_ok());
    }

    #[test]
    fn same_bounds_replacement_reuses_scene_index() {
        let mut scene = StaticMeshScene::new([(1, floor(0.)), (2, floor(10.))]).unwrap();
        let left_child = |scene: &StaticMeshScene| match scene.nodes[scene.root.unwrap()] {
            Node::Branch { left, .. } => left,
            _ => panic!("expected branch"),
        };
        let original = left_child(&scene);
        let stats = scene.update_with_stats(vec![(1, floor(0.))], &[]).unwrap();
        assert_eq!(stats, SceneUpdateStats { replaced: 1, ..Default::default() });
        assert_eq!(left_child(&scene), original);
        assert_eq!(scene.revision(), 1);
        let stats = scene.update_with_stats(vec![(1, floor(5.))], &[]).unwrap();
        assert!(stats.index_rebuilt);
        let mut scratch = MeshQueryScratch::default();
        assert!(scene.sphere_contact(Vec3::new(5., 0.25, 0.), 0.5, &mut scratch).is_some());
        assert!(scene.sphere_contact(Vec3::new(0., 0.25, 0.), 0.5, &mut scratch).is_none());
    }

    #[test]
    fn streaming_updates_are_atomic_and_rebuild_bounds() {
        let mut scene = StaticMeshScene::new([(1, floor(0.))]).unwrap();
        assert!(scene.update(vec![(2, floor(10.))], &[99]).is_err());
        assert_eq!(scene.revision(), 0);
        scene.update(vec![(1, floor(5.)), (2, floor(10.))], &[]).unwrap();
        assert_eq!(scene.revision(), 1);
        let mut scratch = MeshQueryScratch::default();
        assert!(scene.sphere_contact(Vec3::ZERO, 0.5, &mut scratch).is_none());
        assert_eq!(scene.sphere_contact(Vec3::new(5., 0.25, 0.), 0.5, &mut scratch).unwrap().mesh, 1);
        scene.update(Vec::new(), &[1, 2]).unwrap();
        assert!(scene.sweep_sphere(Vec3::Y, -Vec3::Y, 0.5, &mut scratch).is_none());
    }

    #[test]
    fn motion_crosses_mesh_boundaries() {
        use crate::sphere_motion::SphereMotion;
        let scene = StaticMeshScene::new([(1, floor(0.)), (2, floor(10.))]).unwrap();
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let result = motion
            .move_on_mesh(&scene, Vec3::new(10., 2., 0.), Vec3::new(0.5, -3., 0.), &mut MeshQueryScratch::default())
            .unwrap();
        assert!(result.recovered);
        assert!(result.position.y >= 0.5);
        assert!((result.position.x - 10.5).abs() < 1e-4);
    }
}
