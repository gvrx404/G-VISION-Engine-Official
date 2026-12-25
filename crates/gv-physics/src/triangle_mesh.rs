//! Engine-owned static triangle collision queries.
use crate::{ray_direction, Bounds, Ray};
use glam::Vec3;

/// Upper bound for one static collision mesh. Large worlds should be split
/// into streamed collision chunks so mesh cooking has a predictable footprint.
pub const MAX_TRIANGLE_MESH_VERTICES: usize = 2_000_000;
/// Supports the maximum 1025-by-1025 terrain region with two triangles per cell.
pub const MAX_TRIANGLE_MESH_TRIANGLES: usize = 2_097_152;
/// Maximum index payload accepted for one static collision mesh.
pub const MAX_TRIANGLE_MESH_INDICES: usize = MAX_TRIANGLE_MESH_TRIANGLES * 3;
const TRIANGLES_PER_LEAF: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshHit {
    pub triangle: usize,
    pub distance: f32,
    pub normal: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshClosestPoint {
    pub triangle: usize,
    pub point: Vec3,
    pub distance: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereContact {
    pub triangle: usize,
    pub point: Vec3,
    /// Points from the mesh toward the sphere center.
    pub normal: Vec3,
    pub penetration: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshSweepHit {
    pub triangle: usize,
    /// Fraction along the segment in [0, 1].
    pub fraction: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

fn sweep_triangle(
    start: glam::DVec3,
    direction: glam::DVec3,
    max_distance: f64,
    radius: f64,
    triangle: [glam::DVec3; 3],
) -> Option<(f64, glam::DVec3, glam::DVec3)> {
    let [a, b, c] = triangle;
    let face = (b - a).cross(c - a).try_normalize();
    let normal_at = |center: glam::DVec3, point: glam::DVec3| {
        (center - point)
            .try_normalize()
            .or_else(|| face.map(|n| if n.dot(direction) > 0. { -n } else { n }))
            .unwrap_or(-direction)
    };
    let initial = closest_on_triangle(start, triangle);
    if start.distance_squared(initial) <= radius * radius {
        return Some((0., initial, normal_at(start, initial)));
    }
    let mut best = None;
    let mut limit = max_distance;
    let mut consider = |distance: f64, point: glam::DVec3| {
        if distance >= 0. && distance <= limit {
            let center = start + direction * distance;
            best = Some((distance, point, normal_at(center, point)));
            limit = distance;
        }
    };
    if let Some(normal) = face {
        let speed = direction.dot(normal);
        if speed != 0. {
            for side in [-radius, radius] {
                let distance = (side - (start - a).dot(normal)) / speed;
                if distance >= 0. && distance <= max_distance {
                    let point = start + direction * distance - normal * side;
                    let ab = b - a;
                    let ac = c - a;
                    let area = ab.cross(ac);
                    let denom = area.length_squared();
                    let u = (point - a).cross(ac).dot(area) / denom;
                    let v = ab.cross(point - a).dot(area) / denom;
                    if u >= 0. && v >= 0. && u + v <= 1. {
                        consider(distance, point);
                    }
                }
            }
        }
    }
    // Test the finite cylinders around edges and spheres around vertices.
    let entry = |offset: glam::DVec3, velocity: glam::DVec3| {
        let aa = velocity.length_squared();
        let bb = offset.dot(velocity);
        let cc = offset.length_squared() - radius * radius;
        let discriminant = bb * bb - aa * cc;
        if aa == 0. || bb >= 0. || discriminant < 0. {
            return None;
        }
        let denominator = -bb + discriminant.sqrt();
        if denominator > 0. {
            Some(cc / denominator)
        } else {
            None
        }
    };
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let edge = v - u;
        let length = edge.length_squared();
        if length > 0. {
            let offset = start - u;
            let perpendicular = offset - edge * (offset.dot(edge) / length);
            let velocity = direction - edge * (direction.dot(edge) / length);
            if let Some(distance) = entry(perpendicular, velocity) {
                let along = (start + direction * distance - u).dot(edge) / length;
                if (0. ..=1.).contains(&along) {
                    consider(distance, u + edge * along);
                }
            }
        }
        if let Some(distance) = entry(start - u, direction) {
            consider(distance, u);
        }
    }
    best
}

fn closest_on_segment(p: glam::DVec3, a: glam::DVec3, b: glam::DVec3) -> glam::DVec3 {
    let edge = b - a;
    let length = edge.length_squared();
    if length == 0. {
        a
    } else {
        a + edge * ((p - a).dot(edge) / length).clamp(0., 1.)
    }
}

fn closest_on_triangle(p: glam::DVec3, [a, b, c]: [glam::DVec3; 3]) -> glam::DVec3 {
    let ab = b - a;
    let ac = c - a;
    let normal = ab.cross(ac);
    let area = normal.length_squared();
    if area > 0. {
        let projected = p - normal * ((p - a).dot(normal) / area);
        let u = (projected - a).cross(ac).dot(normal) / area;
        let v = ab.cross(projected - a).dot(normal) / area;
        if u >= 0. && v >= 0. && u + v <= 1. {
            return projected;
        }
    }
    [closest_on_segment(p, a, b), closest_on_segment(p, b, c), closest_on_segment(p, c, a)]
        .into_iter()
        .min_by(|a, b| p.distance_squared(*a).total_cmp(&p.distance_squared(*b)))
        .unwrap()
}

fn bounds_distance_squared(bounds: Bounds, point: glam::DVec3) -> f64 {
    let offset = (point - bounds.center.as_dvec3()).abs() - bounds.half.as_dvec3();
    offset.max(glam::DVec3::ZERO).length_squared()
}

#[derive(Debug, Clone, Copy)]
enum Node {
    Leaf { bounds: Bounds, start: usize, end: usize },
    Branch { bounds: Bounds, left: usize, right: usize },
}

impl Node {
    fn bounds(self) -> Bounds {
        match self {
            Self::Leaf { bounds, .. } | Self::Branch { bounds, .. } => bounds,
        }
    }
}

/// Work performed by the latest mesh query.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MeshQueryStats {
    pub bounds_tested: usize,
    pub triangles_tested: usize,
    pub nodes_pruned: usize,
}

/// Reusable traversal storage for repeated collision queries.
#[derive(Debug, Default)]
pub struct MeshQueryScratch {
    stack: Vec<(usize, f64)>,
    stats: MeshQueryStats,
}

impl MeshQueryScratch {
    fn reserve_stack(&mut self, entries: usize) -> bool {
        entries <= self.stack.capacity().saturating_sub(self.stack.len()) || self.stack.try_reserve(entries).is_ok()
    }

    /// Retained BVH traversal stack capacity, excluding allocator metadata.
    pub fn memory_bytes(&self) -> usize {
        self.stack.capacity().saturating_mul(std::mem::size_of::<(usize, f64)>())
    }

    pub fn stats(&self) -> MeshQueryStats {
        self.stats
    }
}

#[derive(Debug)]
pub struct TriangleMesh {
    vertices: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    order: Vec<usize>,
    nodes: Vec<Node>,
}

impl TriangleMesh {
    /// Estimate retained mesh payload bytes for a validated geometry size.
    pub fn estimated_memory_bytes(vertex_count: usize, triangle_count: usize) -> Option<usize> {
        if vertex_count == 0
            || vertex_count > MAX_TRIANGLE_MESH_VERTICES
            || triangle_count == 0
            || triangle_count > MAX_TRIANGLE_MESH_TRIANGLES
        {
            return None;
        }
        let leaf_count = triangle_count.div_ceil(TRIANGLES_PER_LEAF);
        let node_count = leaf_count.checked_mul(2)?.checked_sub(1)?;
        vertex_count
            .checked_mul(std::mem::size_of::<Vec3>())?
            .checked_add(triangle_count.checked_mul(std::mem::size_of::<[u32; 3]>())?)?
            .checked_add(triangle_count.checked_mul(std::mem::size_of::<usize>())?)?
            .checked_add(node_count.checked_mul(std::mem::size_of::<Node>())?)
    }

    /// Retained vector capacities, excluding allocator bookkeeping.
    pub fn memory_bytes(&self) -> usize {
        self.vertices
            .capacity()
            .saturating_mul(std::mem::size_of::<Vec3>())
            .saturating_add(self.indices.capacity().saturating_mul(std::mem::size_of::<[u32; 3]>()))
            .saturating_add(self.order.capacity().saturating_mul(std::mem::size_of::<usize>()))
            .saturating_add(self.nodes.capacity().saturating_mul(std::mem::size_of::<Node>()))
    }

    /// Builds a static, double-sided collision mesh. Invalid input is rejected.
    pub fn new(vertices: &[Vec3], indices: &[u32]) -> Result<Self, &'static str> {
        Self::from_iter(vertices.iter().copied(), indices)
    }

    /// Builds a static collision mesh directly from a position iterator to
    /// avoid a temporary position vector at asset integration boundaries.
    pub fn from_iter(vertices: impl IntoIterator<Item = Vec3>, indices: &[u32]) -> Result<Self, &'static str> {
        if indices.is_empty() || !indices.len().is_multiple_of(3) {
            return Err("invalid triangle mesh");
        }
        if indices.len() > MAX_TRIANGLE_MESH_INDICES {
            return Err("triangle mesh exceeds geometry limits");
        }
        let vertices = vertices.into_iter();
        let (lower, _) = vertices.size_hint();
        if lower > MAX_TRIANGLE_MESH_VERTICES {
            return Err("triangle mesh exceeds geometry limits");
        }
        let triangle_count = indices.len() / 3;
        let mut triangle_indices = Vec::new();
        triangle_indices.try_reserve_exact(triangle_count).map_err(|_| "triangle mesh allocation failed")?;
        triangle_indices.extend(indices.as_chunks::<3>().0.iter().copied());
        Self::from_triangles(vertices, triangle_indices)
    }

    /// Builds a mesh from owned triangle indices without copying an
    /// intermediate flat index buffer.
    pub fn from_triangles(
        vertices: impl IntoIterator<Item = Vec3>,
        indices: Vec<[u32; 3]>,
    ) -> Result<Self, &'static str> {
        if indices.is_empty() {
            return Err("invalid triangle mesh");
        }
        if indices.len() > MAX_TRIANGLE_MESH_TRIANGLES {
            return Err("triangle mesh exceeds geometry limits");
        }
        let input = vertices.into_iter();
        let (lower, _) = input.size_hint();
        if lower > MAX_TRIANGLE_MESH_VERTICES {
            return Err("triangle mesh exceeds geometry limits");
        }
        let mut vertices = Vec::new();
        vertices
            .try_reserve_exact(lower.min(MAX_TRIANGLE_MESH_VERTICES))
            .map_err(|_| "triangle mesh allocation failed")?;
        for vertex in input {
            if vertices.len() == MAX_TRIANGLE_MESH_VERTICES {
                return Err("triangle mesh exceeds geometry limits");
            }
            if vertices.len() == vertices.capacity() {
                vertices.try_reserve(1).map_err(|_| "triangle mesh allocation failed")?;
            }
            vertices.push(vertex);
        }
        if vertices.is_empty() || vertices.iter().any(|v| !v.is_finite()) {
            return Err("invalid triangle mesh");
        }
        if indices.iter().flatten().any(|&i| i as usize >= vertices.len()) {
            return Err("triangle index out of range");
        }
        let mut order = Vec::new();
        order.try_reserve_exact(indices.len()).map_err(|_| "triangle mesh allocation failed")?;
        order.extend(0..indices.len());
        let leaf_count = indices.len().div_ceil(TRIANGLES_PER_LEAF);
        let node_count = leaf_count
            .checked_mul(2)
            .and_then(|count| count.checked_sub(1))
            .ok_or("triangle mesh exceeds geometry limits")?;
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(node_count).map_err(|_| "triangle mesh allocation failed")?;
        let mut mesh = Self { vertices, indices, order, nodes };
        mesh.build(0, mesh.order.len());
        Ok(mesh)
    }

    fn triangle(&self, id: usize) -> [Vec3; 3] {
        self.indices[id].map(|i| self.vertices[i as usize])
    }

    fn build(&mut self, start: usize, end: usize) -> usize {
        let mut min = glam::DVec3::splat(f64::INFINITY);
        let mut max = glam::DVec3::splat(f64::NEG_INFINITY);
        for &id in &self.order[start..end] {
            for v in self.triangle(id) {
                min = min.min(v.as_dvec3());
                max = max.max(v.as_dvec3());
            }
        }
        let center = ((min + max) * 0.5).as_vec3();
        // Expand to account for rounding of the stored f32 center and half extent.
        let half64 = (max - center.as_dvec3()).max(center.as_dvec3() - min);
        let half = half64.as_vec3().map(|v| if v > 0. && v < f32::MAX { f32::from_bits(v.to_bits() + 1) } else { v });
        let bounds = Bounds { center, half };
        let index = self.nodes.len();
        self.nodes.push(Node::Leaf { bounds, start, end });
        if end - start > TRIANGLES_PER_LEAF {
            let extent = max - min;
            let axis = if extent.x >= extent.y && extent.x >= extent.z {
                0
            } else if extent.y >= extent.z {
                1
            } else {
                2
            };
            let vertices = &self.vertices;
            let indices = &self.indices;
            let centroid = |id: usize| indices[id].iter().map(|&i| f64::from(vertices[i as usize][axis])).sum::<f64>();
            let mid = start + (end - start) / 2;
            // Partition at the median without sorting each subtree in full.
            self.order[start..end]
                .select_nth_unstable_by(mid - start, |&a, &b| centroid(a).total_cmp(&centroid(b)).then(a.cmp(&b)));
            let left = self.build(start, mid);
            let right = self.build(mid, end);
            self.nodes[index] = Node::Branch { bounds, left, right };
        }
        index
    }

    /// Conservative local-space bounds of the complete mesh.
    pub fn bounds(&self) -> Bounds {
        self.nodes[0].bounds()
    }

    /// Find the closest point on the mesh within a world-space distance.
    pub fn closest_point(&self, point: Vec3, max_distance: f32) -> Option<MeshClosestPoint> {
        self.closest_point_with_scratch(point, max_distance, &mut MeshQueryScratch::default())
    }

    /// Reuse traversal storage. Degenerate triangles are treated as segments.
    pub fn closest_point_with_scratch(
        &self,
        point: Vec3,
        max_distance: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<MeshClosestPoint> {
        scratch.stack.clear();
        scratch.stats = MeshQueryStats::default();
        if !point.is_finite() || !max_distance.is_finite() || max_distance < 0. {
            return None;
        }
        let point = point.as_dvec3();
        let mut limit = f64::from(max_distance).powi(2);
        let mut best = None::<MeshClosestPoint>;
        scratch.stats.bounds_tested = 1;
        if !scratch.reserve_stack(1) {
            return None;
        }
        scratch.stack.push((0, bounds_distance_squared(self.nodes[0].bounds(), point)));
        while let Some((index, distance)) = scratch.stack.pop() {
            if distance > limit {
                scratch.stats.nodes_pruned += 1;
                continue;
            }
            match self.nodes[index] {
                Node::Branch { left, right, .. } => {
                    scratch.stats.bounds_tested += 2;
                    let a = bounds_distance_squared(self.nodes[left].bounds(), point);
                    let b = bounds_distance_squared(self.nodes[right].bounds(), point);
                    if !scratch.reserve_stack(2) {
                        return None;
                    }
                    if a <= b {
                        scratch.stack.push((right, b));
                        scratch.stack.push((left, a));
                    } else {
                        scratch.stack.push((left, a));
                        scratch.stack.push((right, b));
                    }
                }
                Node::Leaf { start, end, .. } => {
                    for &id in &self.order[start..end] {
                        scratch.stats.triangles_tested += 1;
                        let closest = closest_on_triangle(point, self.triangle(id).map(|v| v.as_dvec3()));
                        let distance = point.distance_squared(closest);
                        if distance > limit || (distance == limit && best.is_some_and(|hit| hit.triangle <= id)) {
                            continue;
                        }
                        limit = distance;
                        best = Some(MeshClosestPoint {
                            triangle: id,
                            point: closest.as_vec3(),
                            distance: distance.sqrt() as f32,
                        });
                    }
                }
            }
        }
        best
    }

    /// Sweep a sphere along a segment against the double-sided mesh.
    pub fn sweep_sphere(&self, start: Vec3, end: Vec3, radius: f32) -> Option<MeshSweepHit> {
        self.sweep_sphere_with_scratch(start, end, radius, &mut MeshQueryScratch::default())
    }

    /// Reuse BVH traversal storage. Initial overlap reports fraction zero.
    pub fn sweep_sphere_with_scratch(
        &self,
        start: Vec3,
        end: Vec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<MeshSweepHit> {
        scratch.stack.clear();
        scratch.stats = MeshQueryStats::default();
        if !start.is_finite() || !end.is_finite() || !radius.is_finite() || radius < 0. {
            return None;
        }
        let start64 = start.as_dvec3();
        let delta = end.as_dvec3() - start64;
        let length = delta.length();
        if length == 0. {
            let contact = self.sphere_contact_with_scratch(start, radius, scratch)?;
            return Some(MeshSweepHit {
                triangle: contact.triangle,
                fraction: 0.,
                point: contact.point,
                normal: contact.normal,
            });
        }
        let direction = delta / length;
        let expanded_entry = |node: Node| {
            let bounds = node.bounds();
            let offset = bounds.center.as_dvec3() - start64;
            let half = bounds.half.as_dvec3() + glam::DVec3::splat(f64::from(radius));
            let (mut near, mut far) = (0f64, length);
            for axis in 0..3 {
                let d = direction[axis];
                if d == 0. {
                    if offset[axis].abs() > half[axis] {
                        return None;
                    }
                } else {
                    let a = (offset[axis] - half[axis]) / d;
                    let b = (offset[axis] + half[axis]) / d;
                    near = near.max(a.min(b));
                    far = far.min(a.max(b));
                    if near > far {
                        return None;
                    }
                }
            }
            Some(near)
        };
        let mut limit = length;
        let mut best = None::<MeshSweepHit>;
        scratch.stats.bounds_tested = 1;
        if !scratch.reserve_stack(1) {
            return None;
        }
        scratch.stack.push((0, expanded_entry(self.nodes[0])?));
        while let Some((index, entry)) = scratch.stack.pop() {
            if entry > limit {
                scratch.stats.nodes_pruned += 1;
                continue;
            }
            match self.nodes[index] {
                Node::Branch { left, right, .. } => {
                    scratch.stats.bounds_tested += 2;
                    let a = expanded_entry(self.nodes[left]);
                    let b = expanded_entry(self.nodes[right]);
                    match (a, b) {
                        (Some(a), Some(b)) if a <= b => {
                            if !scratch.reserve_stack(2) {
                                return None;
                            }
                            scratch.stack.push((right, b));
                            scratch.stack.push((left, a));
                        }
                        (Some(a), Some(b)) => {
                            if !scratch.reserve_stack(2) {
                                return None;
                            }
                            scratch.stack.push((left, a));
                            scratch.stack.push((right, b));
                        }
                        (Some(a), None) => {
                            scratch.stats.nodes_pruned += 1;
                            if !scratch.reserve_stack(1) {
                                return None;
                            }
                            scratch.stack.push((left, a));
                        }
                        (None, Some(b)) => {
                            scratch.stats.nodes_pruned += 1;
                            if !scratch.reserve_stack(1) {
                                return None;
                            }
                            scratch.stack.push((right, b));
                        }
                        (None, None) => scratch.stats.nodes_pruned += 2,
                    }
                }
                Node::Leaf { start, end, .. } => {
                    for &id in &self.order[start..end] {
                        scratch.stats.triangles_tested += 1;
                        if let Some((distance, point, normal)) = sweep_triangle(
                            start64,
                            direction,
                            limit,
                            f64::from(radius),
                            self.triangle(id).map(|v| v.as_dvec3()),
                        ) {
                            if distance == limit && best.is_some_and(|hit| hit.triangle <= id) {
                                continue;
                            }
                            limit = distance;
                            best = Some(MeshSweepHit {
                                triangle: id,
                                fraction: (distance / length) as f32,
                                point: point.as_vec3(),
                                normal: normal.as_vec3(),
                            });
                        }
                    }
                }
            }
        }
        best
    }

    /// Find the deepest sphere contact against this double-sided mesh.
    pub fn sphere_contact(&self, center: Vec3, radius: f32) -> Option<SphereContact> {
        self.sphere_contact_with_scratch(center, radius, &mut MeshQueryScratch::default())
    }

    /// Reuse query storage. A center exactly on a triangle uses its winding
    /// normal, or +Y for a degenerate triangle.
    pub fn sphere_contact_with_scratch(
        &self,
        center: Vec3,
        radius: f32,
        scratch: &mut MeshQueryScratch,
    ) -> Option<SphereContact> {
        let closest = self.closest_point_with_scratch(center, radius, scratch)?;
        let delta = center.as_dvec3() - closest.point.as_dvec3();
        let [a, b, c] = self.triangle(closest.triangle).map(|v| v.as_dvec3());
        let normal =
            delta.try_normalize().or_else(|| (b - a).cross(c - a).try_normalize()).unwrap_or(glam::DVec3::Y).as_vec3();
        Some(SphereContact {
            triangle: closest.triangle,
            point: closest.point,
            normal,
            penetration: (radius - closest.distance).max(0.),
        })
    }

    /// Returns the nearest hit in world units. Direction need not be normalized.
    pub fn raycast(&self, ray: Ray) -> Option<MeshHit> {
        self.raycast_with_scratch(ray, &mut MeshQueryScratch::default())
    }

    /// Reuse traversal storage across queries. Invalid rays leave the scratch
    /// empty, and every call starts with a fresh traversal.
    pub fn raycast_with_scratch(&self, ray: Ray, scratch: &mut MeshQueryScratch) -> Option<MeshHit> {
        scratch.stack.clear();
        scratch.stats = MeshQueryStats::default();
        let direction = ray_direction(ray.direction)?;
        if !ray.origin.is_finite() || !ray.max_distance.is_finite() || ray.max_distance < 0. {
            return None;
        }
        let origin = ray.origin.as_dvec3();
        let mut best = None::<MeshHit>;
        let mut limit = f64::from(ray.max_distance);
        scratch.stats.bounds_tested += 1;
        let entry = self.nodes[0].bounds().hit_distance_with_direction(ray, direction)?;
        if !scratch.reserve_stack(1) {
            return None;
        }
        scratch.stack.push((0, entry));
        while let Some((index, entry)) = scratch.stack.pop() {
            if entry > limit {
                scratch.stats.nodes_pruned += 1;
                continue;
            }
            let node = self.nodes[index];
            match node {
                Node::Branch { left, right, .. } => {
                    scratch.stats.bounds_tested += 2;
                    let a = self.nodes[left]
                        .bounds()
                        .hit_distance_with_direction(ray, direction)
                        .filter(|&distance| distance <= limit);
                    let b = self.nodes[right]
                        .bounds()
                        .hit_distance_with_direction(ray, direction)
                        .filter(|&distance| distance <= limit);
                    scratch.stats.nodes_pruned += usize::from(a.is_none()) + usize::from(b.is_none());
                    match (a, b) {
                        (Some(a), Some(b)) if a <= b => {
                            if !scratch.reserve_stack(2) {
                                return None;
                            }
                            scratch.stack.push((right, b));
                            scratch.stack.push((left, a));
                        }
                        (Some(a), Some(b)) => {
                            if !scratch.reserve_stack(2) {
                                return None;
                            }
                            scratch.stack.push((left, a));
                            scratch.stack.push((right, b));
                        }
                        (Some(a), None) => {
                            if !scratch.reserve_stack(1) {
                                return None;
                            }
                            scratch.stack.push((left, a));
                        }
                        (None, Some(b)) => {
                            if !scratch.reserve_stack(1) {
                                return None;
                            }
                            scratch.stack.push((right, b));
                        }
                        (None, None) => {}
                    }
                }
                Node::Leaf { start, end, .. } => {
                    for &id in &self.order[start..end] {
                        scratch.stats.triangles_tested += 1;
                        let [a, b, c] = self.triangle(id).map(|v| v.as_dvec3());
                        let e1 = b - a;
                        let e2 = c - a;
                        let p = direction.cross(e2);
                        let det = e1.dot(p);
                        if det == 0. {
                            continue;
                        }
                        let t = origin - a;
                        let u = t.dot(p) / det;
                        if !(0. ..=1.).contains(&u) {
                            continue;
                        }
                        let q = t.cross(e1);
                        let v = direction.dot(q) / det;
                        if v < 0. || u + v > 1. {
                            continue;
                        }
                        let distance = e2.dot(q) / det;
                        if distance < 0. || distance > limit {
                            continue;
                        }
                        let normal = e1.cross(e2).try_normalize()?.as_vec3();
                        if distance == limit && best.is_some_and(|hit| hit.triangle <= id) {
                            continue;
                        }
                        limit = distance;
                        best = Some(MeshHit { triangle: id, distance: distance as f32, normal });
                    }
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swept_spheres_hit_faces_edges_vertices_and_initial_overlap() {
        let mesh = TriangleMesh::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap();
        let face = mesh.sweep_sphere(Vec3::new(0.25, 2., 0.25), Vec3::new(0.25, -2., 0.25), 0.5).unwrap();
        assert!((face.fraction - 0.375).abs() < 1e-6);
        assert_eq!(face.normal, Vec3::Y);
        let edge = mesh.sweep_sphere(Vec3::new(0.5, 1., -0.3), Vec3::new(0.5, -1., -0.3), 0.5).unwrap();
        assert!((edge.fraction - 0.3).abs() < 1e-5);
        let vertex = mesh.sweep_sphere(Vec3::new(-0.3, 1., -0.3), Vec3::new(-0.3, -1., -0.3), 0.5).unwrap();
        assert!((vertex.fraction - (1. - 0.07f32.sqrt()) / 2.).abs() < 1e-5);
        assert_eq!(mesh.sweep_sphere(Vec3::new(0.2, 0.1, 0.2), Vec3::new(0.2, 0.1, 0.2), 0.2).unwrap().fraction, 0.);
        assert!(mesh.sweep_sphere(Vec3::new(2., 1., 2.), Vec3::new(2., -1., 2.), 0.2).is_none());
    }

    #[test]
    fn sphere_contacts_handle_both_sides_and_exact_surface() {
        let mesh = TriangleMesh::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap();
        let above = mesh.sphere_contact(Vec3::new(0.25, 0.5, 0.25), 1.).unwrap();
        assert_eq!(above.normal, Vec3::Y);
        assert_eq!(above.penetration, 0.5);
        let below = mesh.sphere_contact(Vec3::new(0.25, -0.5, 0.25), 1.).unwrap();
        assert_eq!(below.normal, -Vec3::Y);
        let on = mesh.sphere_contact(Vec3::new(0.25, 0., 0.25), 0.).unwrap();
        assert!(on.normal.is_finite());
        assert_eq!(on.penetration, 0.);
        assert!(mesh.sphere_contact(Vec3::Y * 2., 1.).is_none());
        assert!(mesh.sphere_contact(Vec3::ZERO, -1.).is_none());
    }

    #[test]
    fn closest_points_cover_faces_edges_and_degenerate_triangles() {
        let mesh = TriangleMesh::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap();
        let face = mesh.closest_point(Vec3::new(0.25, 2., 0.25), 2.).unwrap();
        assert_eq!(face.point, Vec3::new(0.25, 0., 0.25));
        assert_eq!(face.distance, 2.);
        assert!(mesh.closest_point(Vec3::new(0.25, 2., 0.25), 1.99).is_none());
        let edge = mesh.closest_point(Vec3::new(1., 1., 1.), 2.).unwrap();
        assert_eq!(edge.point, Vec3::new(0.5, 0., 0.5));
        let segment = TriangleMesh::new(&[Vec3::ZERO, Vec3::X], &[0, 1, 1]).unwrap();
        assert_eq!(segment.closest_point(Vec3::new(0.5, 1., 0.), 1.).unwrap().point, Vec3::new(0.5, 0., 0.));
    }

    #[test]
    fn closest_query_reuses_scratch_and_prunes_distant_nodes() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for i in 0..128 {
            let base = vertices.len() as u32;
            let p = Vec3::new(i as f32 * 10., 0., 0.);
            vertices.extend([p, p + Vec3::X, p + Vec3::Z]);
            indices.extend([base, base + 1, base + 2]);
        }
        let mesh = TriangleMesh::new(&vertices, &indices).unwrap();
        let mut scratch = MeshQueryScratch::default();
        let hit = mesh.closest_point_with_scratch(Vec3::new(0.2, 0.5, 0.2), 1., &mut scratch).unwrap();
        assert_eq!(hit.triangle, 0);
        assert!(scratch.stats().triangles_tested < 128);
        assert!(mesh.closest_point_with_scratch(Vec3::NAN, 1., &mut scratch).is_none());
        assert_eq!(scratch.stats(), MeshQueryStats::default());
    }

    #[test]
    fn nearest_hit_and_invalid_inputs() {
        let vertices = [Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::Y, Vec3::X + Vec3::Y, Vec3::Z + Vec3::Y];
        let mesh = TriangleMesh::new(&vertices, &[0, 1, 2, 3, 4, 5]).unwrap();
        let ray = Ray { origin: Vec3::new(0.2, 3., 0.2), direction: -Vec3::Y * 5., max_distance: 5. };
        let hit = mesh.raycast(ray).unwrap();
        assert_eq!(hit.triangle, 1);
        assert_eq!(hit.distance, 2.);
        assert!(mesh.raycast(Ray { max_distance: 1., ..ray }).is_none());
        assert!(mesh.raycast(Ray { direction: Vec3::NAN, ..ray }).is_none());
        assert!(TriangleMesh::new(&vertices, &[0, 1, 9]).is_err());
        assert!(TriangleMesh::new(&vertices, &[0, 1]).is_err());
    }

    #[test]
    fn reusable_query_scratch_handles_invalid_and_missed_rays() {
        let mesh = TriangleMesh::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap();
        let ray = Ray { origin: Vec3::new(0.2, 2., 0.2), direction: -Vec3::Y, max_distance: 3. };
        let mut scratch = MeshQueryScratch::default();
        assert_eq!(mesh.raycast_with_scratch(ray, &mut scratch), mesh.raycast(ray));
        let capacity = scratch.stack.capacity();
        assert_eq!(scratch.memory_bytes(), capacity * std::mem::size_of::<(usize, f64)>());
        assert!(mesh.raycast_with_scratch(Ray { direction: Vec3::ZERO, ..ray }, &mut scratch).is_none());
        assert!(scratch.stack.is_empty());
        assert!(mesh.raycast_with_scratch(Ray { origin: Vec3::splat(10.), ..ray }, &mut scratch).is_none());
        assert_eq!(scratch.stack.capacity(), capacity);
        assert_eq!(scratch.memory_bytes(), capacity * std::mem::size_of::<(usize, f64)>());
        assert_eq!(mesh.raycast_with_scratch(ray, &mut scratch), mesh.raycast(ray));
    }

    #[test]
    fn partitioned_bvh_matches_individual_triangles() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut singles = Vec::new();
        for i in 0..64 {
            let offset = Vec3::new((i % 8) as f32, (i * 17 % 11) as f32 * 0.2, (i / 8) as f32);
            let tri = [offset, offset + Vec3::X, offset + Vec3::Z];
            let base = vertices.len() as u32;
            vertices.extend(tri);
            indices.extend([base, base + 1, base + 2]);
            singles.push(TriangleMesh::new(&tri, &[0, 1, 2]).unwrap());
        }
        let mesh = TriangleMesh::new(&vertices, &indices).unwrap();
        let mut scratch = MeshQueryScratch::default();
        for x in 0..16 {
            for z in 0..16 {
                let ray = Ray {
                    origin: Vec3::new(x as f32 * 0.5 + 0.1, 5., z as f32 * 0.5 + 0.1),
                    direction: -Vec3::Y,
                    max_distance: 10.,
                };
                let expected = singles
                    .iter()
                    .enumerate()
                    .filter_map(|(id, tri)| tri.raycast(ray).map(|hit| (id, hit.distance)))
                    .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                let actual = mesh.raycast_with_scratch(ray, &mut scratch).map(|hit| (hit.triangle, hit.distance));
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn nearest_hit_is_independent_of_branch_order() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for y in 0..32 {
            let base = vertices.len() as u32;
            let offset = Vec3::Y * y as f32;
            vertices.extend([offset, offset + Vec3::X, offset + Vec3::Z]);
            indices.extend([base, base + 1, base + 2]);
        }
        let mesh = TriangleMesh::new(&vertices, &indices).unwrap();
        let ray = Ray { origin: Vec3::new(0.2, 40., 0.2), direction: -Vec3::Y, max_distance: 50. };
        let hit = mesh.raycast(ray).unwrap();
        assert_eq!((hit.triangle, hit.distance), (31, 9.));
        let hit = mesh.raycast(Ray { origin: Vec3::new(0.2, -2., 0.2), direction: Vec3::Y, ..ray }).unwrap();
        assert_eq!((hit.triangle, hit.distance), (0, 2.));
        let mut scratch = MeshQueryScratch::default();
        assert!(mesh.raycast_with_scratch(ray, &mut scratch).is_some());
        let stats = scratch.stats();
        assert!(stats.bounds_tested > 1);
        assert!(stats.triangles_tested < 32);
        assert!(stats.nodes_pruned > 0);
        mesh.raycast_with_scratch(Ray { direction: Vec3::ZERO, ..ray }, &mut scratch);
        assert_eq!(scratch.stats(), MeshQueryStats::default());
    }

    #[test]
    fn branches_and_degenerate_triangles() {
        let vertices = [Vec3::ZERO, Vec3::X, Vec3::Z];
        let mut indices = vec![0, 0, 0];
        for _ in 0..24 {
            indices.extend_from_slice(&[0, 1, 2]);
        }
        let mesh = TriangleMesh::new(&vertices, &indices).unwrap();
        let hit = mesh.raycast(Ray { origin: Vec3::new(0.1, 2., 0.1), direction: -Vec3::Y, max_distance: 3. }).unwrap();
        assert_eq!(hit.triangle, 1);
    }
}
