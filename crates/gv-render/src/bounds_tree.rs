//! Static bounding-volume hierarchy for repeated visibility queries.
use crate::frustum::Frustum;
use glam::Vec3;
use std::ops::Range;

#[derive(Debug)]
struct Node {
    min: Vec3,
    max: Vec3,
    range: Range<usize>,
    children: Option<[usize; 2]>,
}

#[derive(Debug, Default)]
pub struct BoundsTree {
    nodes: Vec<Node>,
    indices: Vec<usize>,
    bounds: Vec<(Vec3, Vec3)>,
    parents: Vec<Option<usize>>,
    leaves: Vec<usize>,
}

/// Reusable traversal storage for spatial overlap queries.
#[derive(Default)]
pub struct BoundsQueryScratch {
    stack: Vec<usize>,
    dirty: std::collections::HashSet<usize>,
}

fn world_bounds_into(
    bounds: &[(glam::DVec3, glam::DVec3)],
    origin: glam::DVec3,
    scratch: &mut Vec<(Vec3, Vec3)>,
) -> bool {
    scratch.clear();
    if !origin.is_finite() {
        return false;
    }
    if scratch.try_reserve(bounds.len()).is_err() {
        return false;
    }
    for &(min, max) in bounds {
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            scratch.clear();
            return false;
        }
        let lo = min - origin;
        let hi = max - origin;
        let mut local_min = lo.as_vec3();
        let mut local_max = hi.as_vec3();
        for axis in 0..3 {
            if f64::from(local_min[axis]) > lo[axis] {
                local_min[axis] = local_min[axis].next_down();
            }
            if f64::from(local_max[axis]) < hi[axis] {
                local_max[axis] = local_max[axis].next_up();
            }
        }
        if !local_min.is_finite() || !local_max.is_finite() {
            scratch.clear();
            return false;
        }
        scratch.push((local_min, local_max));
    }
    true
}

fn overlaps(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
    a.0.cmple(b.1).all() && b.0.cmple(a.1).all()
}

fn reserve_query_output<T>(output: &mut Vec<T>, additional: usize) -> bool {
    additional <= output.capacity().saturating_sub(output.len()) || output.try_reserve(additional).is_ok()
}

fn normalized_ray_direction(direction: Vec3) -> Option<Vec3> {
    if !direction.is_finite() {
        return None;
    }
    direction
        .try_normalize()
        .filter(|d| d.is_finite())
        .or_else(|| direction.as_dvec3().try_normalize().map(|d| d.as_vec3()))
}

fn sphere_overlaps(center: Vec3, radius: f32, bounds: (Vec3, Vec3)) -> bool {
    let mut distance_squared = 0f64;
    for axis in 0..3 {
        let point = f64::from(center[axis]);
        let nearest = point.clamp(f64::from(bounds.0[axis]), f64::from(bounds.1[axis]));
        distance_squared += (point - nearest).powi(2);
    }
    distance_squared <= f64::from(radius).powi(2)
}

impl BoundsTree {
    fn reserve_traversal_stack(&self, scratch: &mut BoundsQueryScratch) -> bool {
        let depth = self.nodes.len().max(1).ilog2() as usize + 2;
        scratch.stack.try_reserve(depth).is_ok()
    }

    /// Build a median-split hierarchy. Invalid bounds reject the whole build.
    pub fn new(bounds: &[(Vec3, Vec3)]) -> Option<Self> {
        let mut owned = Vec::new();
        owned.try_reserve_exact(bounds.len()).ok()?;
        owned.extend_from_slice(bounds);
        Self::from_owned(owned)
    }

    /// Build a median-split hierarchy from owned bounds without copying the
    /// payload into a second vector.
    pub fn from_owned(bounds: Vec<(Vec3, Vec3)>) -> Option<Self> {
        if bounds.iter().any(|(a, b)| !a.is_finite() || !b.is_finite() || !a.cmple(*b).all()) {
            return None;
        }
        let bound_count = bounds.len();
        let mut indices = Vec::new();
        indices.try_reserve_exact(bound_count).ok()?;
        indices.extend(0..bound_count);
        let leaf_count = bound_count.div_ceil(8);
        let node_count = if leaf_count == 0 { 0 } else { leaf_count.checked_mul(2)?.checked_sub(1)? };
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(node_count).ok()?;
        let mut leaves = Vec::new();
        leaves.try_reserve_exact(bound_count).ok()?;
        leaves.resize(bound_count, 0);
        let mut tree = Self { nodes, indices, bounds, parents: Vec::new(), leaves };
        if bound_count != 0 {
            tree.build(0..bound_count);
            tree.parents.try_reserve_exact(tree.nodes.len()).ok()?;
            tree.parents.resize(tree.nodes.len(), None);
            for (index, node) in tree.nodes.iter().enumerate() {
                if let Some(children) = node.children {
                    for child in children {
                        tree.parents[child] = Some(index);
                    }
                } else {
                    for &item in &tree.indices[node.range.clone()] {
                        tree.leaves[item] = index;
                    }
                }
            }
        }
        Some(tree)
    }

    fn build(&mut self, range: Range<usize>) -> usize {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for &i in &self.indices[range.clone()] {
            min = min.min(self.bounds[i].0);
            max = max.max(self.bounds[i].1);
        }
        let node = self.nodes.len();
        self.nodes.push(Node { min, max, range: range.clone(), children: None });
        if range.len() > 8 {
            let extent = max * 0.5 - min * 0.5;
            let axis = if extent.x >= extent.y && extent.x >= extent.z {
                0
            } else if extent.y >= extent.z {
                1
            } else {
                2
            };
            let bounds = &self.bounds;
            // Partition at the median without sorting every subtree.
            let mid = range.start + range.len() / 2;
            self.indices[range.clone()].select_nth_unstable_by(range.len() / 2, |&a, &b| {
                let center = |i: usize| bounds[i].0[axis] * 0.5 + bounds[i].1[axis] * 0.5;
                center(a).total_cmp(&center(b)).then(a.cmp(&b))
            });
            let left = self.build(range.start..mid);
            let right = self.build(mid..range.end);
            self.nodes[node].children = Some([left, right]);
        }
        node
    }

    /// Build a tree in an origin-relative frame from world-space bounds.
    /// Scratch holds the converted bounds for reuse.
    pub fn from_world(
        bounds: &[(glam::DVec3, glam::DVec3)],
        origin: glam::DVec3,
        scratch: &mut Vec<(Vec3, Vec3)>,
    ) -> Option<Self> {
        if !world_bounds_into(bounds, origin, scratch) {
            return None;
        }
        Self::new(scratch)
    }

    /// Refit from world coordinates in a local render frame. Conversion
    /// expands bounds outward so rounding cannot remove visible geometry.
    /// Invalid input leaves the tree unchanged. Scratch is reusable.
    pub fn refit_world(
        &mut self,
        bounds: &[(glam::DVec3, glam::DVec3)],
        origin: glam::DVec3,
        scratch: &mut Vec<(Vec3, Vec3)>,
    ) -> bool {
        if bounds.len() != self.bounds.len() {
            scratch.clear();
            return false;
        }
        world_bounds_into(bounds, origin, scratch) && self.refit(scratch)
    }

    /// Update bounds without changing the partition topology. Invalid input
    /// leaves the tree unchanged. Rebuild after large spatial rearrangements.
    pub fn refit(&mut self, bounds: &[(Vec3, Vec3)]) -> bool {
        if bounds.len() != self.bounds.len()
            || bounds.iter().any(|(a, b)| !a.is_finite() || !b.is_finite() || !a.cmple(*b).all())
        {
            return false;
        }
        self.bounds.copy_from_slice(bounds);
        for node in (0..self.nodes.len()).rev() {
            let (min, max) = if let Some([a, b]) = self.nodes[node].children {
                (self.nodes[a].min.min(self.nodes[b].min), self.nodes[a].max.max(self.nodes[b].max))
            } else {
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for &i in &self.indices[self.nodes[node].range.clone()] {
                    min = min.min(self.bounds[i].0);
                    max = max.max(self.bounds[i].1);
                }
                (min, max)
            };
            self.nodes[node].min = min;
            self.nodes[node].max = max;
        }
        true
    }

    /// Update selected bounds and refit only their ancestor nodes. Duplicate
    /// indices use the last value. Invalid updates or scratch allocation
    /// failures leave the tree unchanged.
    pub fn refit_changed(&mut self, updates: &[(usize, Vec3, Vec3)], scratch: &mut BoundsQueryScratch) -> bool {
        scratch.stack.clear();
        scratch.dirty.clear();
        if updates.iter().any(|&(i, min, max)| {
            i >= self.bounds.len() || !min.is_finite() || !max.is_finite() || !min.cmple(max).all()
        }) {
            return false;
        }
        let depth = self.nodes.len().max(1).ilog2() as usize + 2;
        let dirty_capacity = updates.len().saturating_mul(depth).min(self.nodes.len());
        if scratch.stack.try_reserve(dirty_capacity).is_err() || scratch.dirty.try_reserve(dirty_capacity).is_err() {
            return false;
        }
        for &(i, min, max) in updates {
            if self.bounds[i] == (min, max) {
                continue;
            }
            self.bounds[i] = (min, max);
            let mut node = Some(self.leaves[i]);
            while let Some(index) = node {
                if !scratch.dirty.insert(index) {
                    break;
                }
                scratch.stack.push(index);
                node = self.parents[index];
            }
        }
        // Children always have greater indices than their parents.
        scratch.stack.sort_unstable_by(|a, b| b.cmp(a));
        for &node in &scratch.stack {
            let (min, max) = if let Some([a, b]) = self.nodes[node].children {
                (self.nodes[a].min.min(self.nodes[b].min), self.nodes[a].max.max(self.nodes[b].max))
            } else {
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for &i in &self.indices[self.nodes[node].range.clone()] {
                    min = min.min(self.bounds[i].0);
                    max = max.max(self.bounds[i].1);
                }
                (min, max)
            };
            self.nodes[node].min = min;
            self.nodes[node].max = max;
        }
        scratch.stack.clear();
        scratch.dirty.clear();
        true
    }

    /// Collect intersecting original indices in ascending order. Touching
    /// bounds count as intersections. Invalid queries or allocation failures
    /// clear the output and return false.
    pub fn overlap_into(
        &self,
        min: Vec3,
        max: Vec3,
        output: &mut Vec<usize>,
        scratch: &mut BoundsQueryScratch,
    ) -> bool {
        output.clear();
        scratch.stack.clear();
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return false;
        }
        if !self.reserve_traversal_stack(scratch) {
            return false;
        }
        if !self.nodes.is_empty() {
            scratch.stack.push(0);
        }
        while let Some(index) = scratch.stack.pop() {
            let node = &self.nodes[index];
            if !overlaps((node.min, node.max), (min, max)) {
                continue;
            }
            if let Some(children) = node.children {
                scratch.stack.extend(children);
            } else {
                if !reserve_query_output(output, node.range.len()) {
                    output.clear();
                    return false;
                }
                for &i in &self.indices[node.range.clone()] {
                    if overlaps(self.bounds[i], (min, max)) {
                        output.push(i);
                    }
                }
            }
        }
        output.sort_unstable();
        true
    }

    /// Collect bounds intersecting a sphere in original index order.
    /// A zero radius tests a point. Invalid queries or allocation failures
    /// clear the output and return false.
    pub fn sphere_overlap_into(
        &self,
        center: Vec3,
        radius: f32,
        output: &mut Vec<usize>,
        scratch: &mut BoundsQueryScratch,
    ) -> bool {
        output.clear();
        scratch.stack.clear();
        if !center.is_finite() || !radius.is_finite() || radius < 0. {
            return false;
        }
        if !self.reserve_traversal_stack(scratch) {
            return false;
        }
        if !self.nodes.is_empty() {
            scratch.stack.push(0);
        }
        while let Some(index) = scratch.stack.pop() {
            let node = &self.nodes[index];
            if !sphere_overlaps(center, radius, (node.min, node.max)) {
                continue;
            }
            if let Some(children) = node.children {
                scratch.stack.extend(children);
            } else {
                if !reserve_query_output(output, node.range.len()) {
                    output.clear();
                    return false;
                }
                for &i in &self.indices[node.range.clone()] {
                    if sphere_overlaps(center, radius, self.bounds[i]) {
                        output.push(i);
                    }
                }
            }
        }
        output.sort_unstable();
        true
    }

    /// Collect ray intersections ordered by distance, then original index.
    /// Distances are in world units. Invalid queries or allocation failures
    /// clear the output and return false.
    pub fn ray_hits_into(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
        output: &mut Vec<(usize, f32)>,
        scratch: &mut BoundsQueryScratch,
    ) -> bool {
        output.clear();
        scratch.stack.clear();
        if !origin.is_finite() || !direction.is_finite() || !max_distance.is_finite() || max_distance < 0. {
            return false;
        }
        let Some(direction) = normalized_ray_direction(direction) else { return false };
        if !self.reserve_traversal_stack(scratch) {
            return false;
        }
        let limit = f64::from(max_distance);
        if !self.nodes.is_empty() {
            scratch.stack.push(0);
        }
        while let Some(index) = scratch.stack.pop() {
            let node = &self.nodes[index];
            if ray_box(origin, direction, node.min, node.max, limit).is_none() {
                continue;
            }
            if let Some(children) = node.children {
                scratch.stack.extend(children);
            } else {
                if !reserve_query_output(output, node.range.len()) {
                    output.clear();
                    return false;
                }
                for &i in &self.indices[node.range.clone()] {
                    let (min, max) = self.bounds[i];
                    if let Some(distance) = ray_box(origin, direction, min, max, limit) {
                        output.push((i, distance as f32));
                    }
                }
            }
        }
        output.sort_unstable_by(|(a, x), (b, y)| x.total_cmp(y).then(a.cmp(b)));
        true
    }

    /// Return the nearest intersected bound and distance in world units.
    /// Direction is normalized internally. Equal distances select the lower index.
    pub fn ray_hit(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<(usize, f32)> {
        if !origin.is_finite() || !direction.is_finite() || !max_distance.is_finite() || max_distance < 0. {
            return None;
        }
        let direction = normalized_ray_direction(direction)?;
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<(usize, f64)> = None;
        self.ray_hit_node(0, origin, direction, f64::from(max_distance), &mut best);
        best.map(|(index, distance)| (index, distance as f32))
    }

    fn ray_hit_node(
        &self,
        index: usize,
        origin: Vec3,
        direction: Vec3,
        max_distance: f64,
        best: &mut Option<(usize, f64)>,
    ) {
        let node = &self.nodes[index];
        let limit = best.map_or(max_distance, |(_, distance)| distance);
        if ray_box(origin, direction, node.min, node.max, limit).is_none() {
            return;
        }
        if let Some([a, b]) = node.children {
            let hit_a = ray_box(origin, direction, self.nodes[a].min, self.nodes[a].max, limit);
            let hit_b = ray_box(origin, direction, self.nodes[b].min, self.nodes[b].max, limit);
            // Visit the nearer child first so the farther subtree can use a tighter limit.
            let (first, second) = match (hit_a, hit_b) {
                (Some(a_distance), Some(b_distance)) if a_distance <= b_distance => (Some(a), Some(b)),
                (Some(_), Some(_)) => (Some(b), Some(a)),
                (Some(_), None) => (Some(a), None),
                (None, Some(_)) => (Some(b), None),
                (None, None) => (None, None),
            };
            if let Some(first) = first {
                self.ray_hit_node(first, origin, direction, max_distance, best);
            }
            if let Some(second) = second {
                self.ray_hit_node(second, origin, direction, max_distance, best);
            }
        } else {
            for &bound_index in &self.indices[node.range.clone()] {
                let (min, max) = self.bounds[bound_index];
                let limit = best.map_or(max_distance, |(_, distance)| distance);
                if let Some(distance) = ray_box(origin, direction, min, max, limit) {
                    if best.is_none_or(|(old, previous)| {
                        distance < previous || (distance == previous && bound_index < old)
                    }) {
                        *best = Some((bound_index, distance));
                    }
                }
            }
        }
    }

    /// Fill a visibility flag per original bound. The tree is immutable during queries.
    /// Returns false and leaves the output empty if storage cannot be reserved.
    pub fn try_visibility_into(&self, frustum: &Frustum, output: &mut Vec<bool>) -> bool {
        output.clear();
        if output.try_reserve(self.bounds.len()).is_err() {
            return false;
        }
        output.resize(self.bounds.len(), false);
        if !self.nodes.is_empty() {
            self.visit(0, 0x3f, frustum, output);
        }
        true
    }

    /// Fill a visibility flag per original bound. The tree is immutable during queries.
    pub fn visibility_into(&self, frustum: &Frustum, output: &mut Vec<bool>) {
        output.clear();
        output.resize(self.bounds.len(), false);
        if !self.nodes.is_empty() {
            self.visit(0, 0x3f, frustum, output);
        }
    }

    fn visit(&self, node: usize, mask: u8, frustum: &Frustum, output: &mut [bool]) {
        let n = &self.nodes[node];
        let Some(mask) = frustum.classify_aabb(n.min, n.max, mask) else {
            return;
        };
        if mask == 0 {
            for &i in &self.indices[n.range.clone()] {
                output[i] = true;
            }
        } else if let Some(children) = n.children {
            for child in children {
                self.visit(child, mask, frustum, output);
            }
        } else {
            for &i in &self.indices[n.range.clone()] {
                let (min, max) = self.bounds[i];
                output[i] = frustum.classify_aabb(min, max, mask).is_some();
            }
        }
    }
}

fn ray_box(origin: Vec3, direction: Vec3, min: Vec3, max: Vec3, limit: f64) -> Option<f64> {
    let mut near = 0f64;
    let mut far = limit;
    for axis in 0..3 {
        let o = f64::from(origin[axis]);
        let d = f64::from(direction[axis]);
        let lo = f64::from(min[axis]);
        let hi = f64::from(max[axis]);
        if d == 0. {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let a = (lo - o) / d;
            let b = (hi - o) / d;
            near = near.max(a.min(b));
            far = far.min(a.max(b));
            if near > far {
                return None;
            }
        }
    }
    Some(near)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    #[test]
    fn partial_refit_matches_full_refit_and_rejects_invalid_updates() {
        let mut bounds: Vec<_> = (0..40).map(|i| (Vec3::X * i as f32, Vec3::X * i as f32 + Vec3::ONE)).collect();
        let mut partial = BoundsTree::new(&bounds).unwrap();
        let mut full = BoundsTree::new(&bounds).unwrap();
        let mut scratch = BoundsQueryScratch::default();
        let updates = [(2, Vec3::splat(-2.), Vec3::ZERO), (35, Vec3::ZERO, Vec3::ONE), (2, Vec3::ZERO, Vec3::ONE)];
        assert!(partial.refit_changed(&updates, &mut scratch));
        for (i, min, max) in updates {
            bounds[i] = (min, max);
        }
        assert!(full.refit(&bounds));
        for (a, b) in partial.nodes.iter().zip(&full.nodes) {
            assert_eq!((a.min, a.max), (b.min, b.max));
        }
        let frustum = Frustum::from_matrix(Mat4::IDENTITY).unwrap();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        partial.visibility_into(&frustum, &mut a);
        full.visibility_into(&frustum, &mut b);
        assert_eq!(a, b);
        assert!(!partial.refit_changed(&[(2, Vec3::ONE, Vec3::ONE), (99, Vec3::ZERO, Vec3::ONE)], &mut scratch));
        assert_eq!(partial.bounds[2], bounds[2]);
    }

    #[test]
    fn world_tree_build_matches_refit_and_visibility() {
        let origin = glam::DVec3::splat(1e10);
        let bounds = [
            (origin + glam::DVec3::new(-0.5, -0.5, 0.2), origin + glam::DVec3::new(0.5, 0.5, 0.8)),
            (origin + glam::DVec3::new(2., 0., 0.2), origin + glam::DVec3::new(3., 1., 0.8)),
        ];
        let mut scratch = Vec::new();
        let mut tree = BoundsTree::from_world(&bounds, origin, &mut scratch).unwrap();
        let mut visible = Vec::new();
        let frustum = Frustum::from_matrix(Mat4::IDENTITY).unwrap();
        tree.visibility_into(&frustum, &mut visible);
        assert_eq!(visible, [true, false]);
        assert!(tree.refit_world(&bounds, origin, &mut scratch));
        tree.visibility_into(&frustum, &mut visible);
        assert_eq!(visible, [true, false]);
        assert!(BoundsTree::from_world(&bounds, glam::DVec3::NAN, &mut scratch).is_none());
    }

    #[test]
    fn world_refit_is_conservative_and_atomic() {
        let mut tree = BoundsTree::new(&[(Vec3::ZERO, Vec3::ONE)]).unwrap();
        let origin = glam::DVec3::splat(1e12);
        let min = origin + glam::DVec3::splat(0.1);
        let max = origin + glam::DVec3::splat(0.9);
        let mut scratch = Vec::with_capacity(4);
        assert!(tree.refit_world(&[(min, max)], origin, &mut scratch));
        let (lo, hi) = tree.bounds[0];
        assert!((lo.as_dvec3().cmple(min - origin)).all());
        assert!((hi.as_dvec3().cmpge(max - origin)).all());
        assert!(!tree.refit_world(&[(glam::DVec3::NAN, max)], origin, &mut scratch));
        assert_eq!(tree.bounds[0], (lo, hi));
        assert!(scratch.is_empty());
        assert_eq!(scratch.capacity(), 4);
    }

    #[test]
    fn ray_hits_are_sorted_and_include_ties() {
        let mut bounds: Vec<_> = (0..20)
            .map(|i| {
                let min = Vec3::new(i as f32 + 1., 0., 0.);
                (min, min + Vec3::ONE)
            })
            .collect();
        bounds[19] = bounds[0];
        let tree = BoundsTree::new(&bounds).unwrap();
        let (mut hits, mut scratch) = (Vec::new(), BoundsQueryScratch::default());
        assert!(tree.ray_hits_into(Vec3::ZERO, Vec3::X * 2., 3., &mut hits, &mut scratch));
        assert_eq!(hits, [(0, 1.), (19, 1.), (1, 2.), (2, 3.)]);
        assert_eq!(tree.ray_hit(Vec3::ZERO, Vec3::X, 3.), hits.first().copied());
        assert!(!tree.ray_hits_into(Vec3::ZERO, Vec3::ZERO, 3., &mut hits, &mut scratch));
        assert!(hits.is_empty());
    }

    #[test]
    fn sphere_overlap_matches_scan_and_handles_extremes() {
        let bounds: Vec<_> = (0..100)
            .map(|i| {
                let min = Vec3::new(i as f32 - 50., (i % 5) as f32, 0.);
                (min, min + Vec3::ONE)
            })
            .collect();
        let tree = BoundsTree::new(&bounds).unwrap();
        let (mut output, mut scratch) = (Vec::new(), BoundsQueryScratch::default());
        for x in -55..55 {
            let center = Vec3::new(x as f32, 2., 0.);
            assert!(tree.sphere_overlap_into(center, 2., &mut output, &mut scratch));
            let expected: Vec<_> =
                bounds.iter().enumerate().filter(|(_, b)| sphere_overlaps(center, 2., **b)).map(|(i, _)| i).collect();
            assert_eq!(output, expected);
        }
        let extreme = BoundsTree::new(&[(Vec3::splat(f32::MAX), Vec3::splat(f32::MAX))]).unwrap();
        assert!(extreme.sphere_overlap_into(Vec3::splat(-f32::MAX), f32::MAX, &mut output, &mut scratch));
        assert!(output.is_empty());
        assert!(!tree.sphere_overlap_into(Vec3::ZERO, -1., &mut output, &mut scratch));
        assert!(output.is_empty());
        assert!(tree.sphere_overlap_into(Vec3::ZERO, 0., &mut output, &mut scratch));
    }

    #[test]
    fn overlap_matches_linear_scan_and_refits() {
        let mut bounds: Vec<_> = (0..100)
            .map(|i| {
                let min = Vec3::new(i as f32, (i % 7) as f32, 0.);
                (min, min + Vec3::ONE)
            })
            .collect();
        let mut tree = BoundsTree::new(&bounds).unwrap();
        let (mut output, mut scratch) = (Vec::new(), BoundsQueryScratch::default());
        for round in 0..2 {
            for i in 0..100 {
                let min = Vec3::new(i as f32, 1., 0.);
                let max = min + Vec3::splat(2.);
                assert!(tree.overlap_into(min, max, &mut output, &mut scratch));
                let expected: Vec<_> =
                    bounds.iter().enumerate().filter(|(_, b)| overlaps(**b, (min, max))).map(|(i, _)| i).collect();
                assert_eq!(output, expected);
            }
            if round == 0 {
                bounds[0] = (Vec3::splat(10.), Vec3::splat(11.));
                assert!(tree.refit(&bounds));
            }
        }
        assert!(!tree.overlap_into(Vec3::NAN, Vec3::ONE, &mut output, &mut scratch));
        assert!(output.is_empty());
        assert!(!tree.overlap_into(Vec3::ONE, Vec3::ZERO, &mut output, &mut scratch));
    }

    #[test]
    fn ray_picking_orders_hits_and_tracks_refits() {
        let mut bounds: Vec<_> = (0..20)
            .map(|i| {
                let p = Vec3::X * (i as f32 * 2. + 2.);
                (p, p + Vec3::ONE)
            })
            .collect();
        let mut tree = BoundsTree::new(&bounds).unwrap();
        let origin = Vec3::new(0., 0.5, 0.5);
        assert_eq!(tree.ray_hit(origin, Vec3::X * 2., 10.), Some((0, 2.)));
        assert!(tree.ray_hit(origin, Vec3::Y, 10.).is_none());
        assert!(tree.ray_hit(origin, Vec3::ZERO, 10.).is_none());
        bounds[19] = (Vec3::ZERO, Vec3::ONE);
        assert!(tree.refit(&bounds));
        assert_eq!(tree.ray_hit(origin, Vec3::X, 10.), Some((19, 0.)));
    }

    #[test]
    fn ray_hierarchy_matches_linear_search_after_refit() {
        let mut state = 0x92d6_8ca2_u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 16777216.
        };
        let mut bounds: Vec<_> = (0..257)
            .map(|_| {
                let min = Vec3::new(random(), random(), random()) * 40. - Vec3::splat(20.);
                (min, min + Vec3::new(random(), random(), random()) * 4.)
            })
            .collect();
        let mut tree = BoundsTree::new(&bounds).unwrap();
        for iteration in 0..2 {
            for _ in 0..300 {
                let origin = Vec3::new(random(), random(), random()) * 50. - Vec3::splat(25.);
                let direction = Vec3::new(random(), random(), random()) - Vec3::splat(0.5);
                let normalized = direction.try_normalize().unwrap();
                let expected = bounds
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &(min, max))| ray_box(origin, normalized, min, max, 60.).map(|d| (i, d)))
                    .min_by(|(a, x), (b, y)| x.total_cmp(y).then(a.cmp(b)))
                    .map(|(i, d)| (i, d as f32));
                assert_eq!(tree.ray_hit(origin, direction, 60.), expected);
            }
            if iteration == 0 {
                for (min, max) in &mut bounds {
                    let delta = Vec3::new(random(), random(), random()) * 20.;
                    *min += delta;
                    *max += delta;
                }
                assert!(tree.refit(&bounds));
            }
        }
    }

    #[test]
    fn ray_direction_magnitude_does_not_change_hits() {
        let tree = BoundsTree::new(&[(Vec3::new(2., -1., -1.), Vec3::new(3., 1., 1.))]).unwrap();
        let expected = tree.ray_hit(Vec3::ZERO, Vec3::X, 10.);
        assert_eq!(expected, Some((0, 2.)));
        let mut hits = Vec::new();
        let mut scratch = BoundsQueryScratch::default();
        for scale in [f32::MAX, f32::from_bits(1)] {
            assert_eq!(tree.ray_hit(Vec3::ZERO, Vec3::X * scale, 10.), expected);
            assert!(tree.ray_hits_into(Vec3::ZERO, Vec3::X * scale, 10., &mut hits, &mut scratch));
            assert_eq!(hits, [(0, 2.)]);
        }
    }

    #[test]
    fn ray_ties_limits_and_invalid_inputs() {
        let bounds = vec![(Vec3::ZERO, Vec3::ONE); 20];
        let tree = BoundsTree::new(&bounds).unwrap();
        let origin = Vec3::new(-2., 0.5, 0.5);
        assert_eq!(tree.ray_hit(origin, Vec3::X, 2.), Some((0, 2.)));
        assert_eq!(tree.ray_hit(origin, Vec3::X, 1.99), None);
        assert_eq!(tree.ray_hit(origin, Vec3::X, f32::NAN), None);
        assert_eq!(tree.ray_hit(Vec3::NAN, Vec3::X, 2.), None);
        assert_eq!(tree.ray_hit(origin, Vec3::NAN, 2.), None);
    }

    #[test]
    fn refit_updates_visibility_and_rejects_invalid_bounds() {
        let mut bounds = vec![(Vec3::new(10., 0., 0.5), Vec3::new(11., 1., 0.8)); 24];
        let mut tree = BoundsTree::new(&bounds).unwrap();
        let frustum = Frustum::from_matrix(Mat4::IDENTITY).unwrap();
        let mut visible = Vec::new();
        tree.visibility_into(&frustum, &mut visible);
        assert!(visible.iter().all(|v| !v));
        bounds[4] = (Vec3::ZERO, Vec3::ONE);
        assert!(tree.refit(&bounds));
        assert!(!tree.refit(&[(Vec3::NAN, Vec3::ZERO)]));
        tree.visibility_into(&frustum, &mut visible);
        assert!(visible[4]);
        assert_eq!(visible.iter().filter(|&&v| v).count(), 1);
    }

    #[test]
    fn hierarchy_matches_individual_tests() {
        let bounds: Vec<_> = (0..1000)
            .map(|i| {
                let p = Vec3::new((i % 31) as f32 * 0.2 - 3., (i % 17) as f32 * 0.2 - 2., -(i as f32) * 0.1);
                (p, p + Vec3::splat(0.15))
            })
            .collect();
        let tree = BoundsTree::new(&bounds).unwrap();
        let frustum = Frustum::from_matrix(Mat4::perspective_rh(1., 1., 0.1, 50.)).unwrap();
        let mut flags = Vec::new();
        tree.visibility_into(&frustum, &mut flags);
        for (&(min, max), visible) in bounds.iter().zip(flags) {
            assert_eq!(frustum.intersects_aabb(min, max), visible);
        }
        assert!(BoundsTree::new(&[(Vec3::NAN, Vec3::ZERO)]).is_none());
    }
}
