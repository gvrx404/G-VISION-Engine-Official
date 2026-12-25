//! Bounded, closed-boundary water redistribution on a terrain grid.
use crate::water::WaterMesh;
use glam::{DVec2, DVec3, UVec2};

/// A simple height-field water model. Depths are meters and cells have equal
/// area. Flow follows surface-height differences between four neighbors.
pub struct WaterFlow {
    size: UVec2,
    cell_meters: f64,
    ground: Vec<f64>,
    depth: Vec<f64>,
    outgoing: Vec<f64>,
    delta: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub enum FlowAxis {
    X,
    Z,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterSample {
    pub height: f64,
    pub depth: f64,
}

/// Changes committed across a shared edge.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct WaterExchangeStats {
    pub changed_a: bool,
    pub changed_b: bool,
    pub transferred_volume: f64,
}

/// Changes committed by one simulation step. Redistribution is the sum of
/// absolute net depth changes times cell area, divided by two.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct WaterStepStats {
    pub changed_cells: usize,
    pub max_depth_change: f64,
    pub redistributed_volume: f64,
}

impl WaterFlow {
    pub fn new(size: UVec2, cell_meters: f64, ground: Vec<f64>, depth: Vec<f64>) -> Option<Self> {
        let count = (size.x as usize).checked_mul(size.y as usize)?;
        if size.min_element() < 2
            || count > 1_000_000
            || !cell_meters.is_finite()
            || cell_meters <= 0.
            || ground.len() != count
            || depth.len() != count
            || ground.iter().any(|v| !v.is_finite())
            || depth.iter().any(|v| !v.is_finite() || *v < 0.)
            || ground.iter().zip(&depth).any(|(g, d)| !(g + d).is_finite())
        {
            return None;
        }
        let mut outgoing = Vec::new();
        outgoing.try_reserve_exact(count).ok()?;
        outgoing.resize(count, 0.);
        let mut delta = Vec::new();
        delta.try_reserve_exact(count).ok()?;
        delta.resize(count, 0.);
        Some(Self { size, cell_meters, ground, depth, outgoing, delta })
    }

    pub fn depths(&self) -> &[f64] {
        &self.depth
    }

    pub fn grid_size(&self) -> UVec2 {
        self.size
    }

    pub fn cell_meters(&self) -> f64 {
        self.cell_meters
    }

    pub fn ground(&self) -> &[f64] {
        &self.ground
    }

    /// Sample the same wet triangles emitted by `mesh`. Grid positions are
    /// cell centers; points outside the center rectangle or on dry triangles
    /// have no rendered surface.
    pub fn sample_surface(&self, corner: DVec2, position: DVec2, min_depth: f64) -> Option<WaterSample> {
        if !corner.is_finite() || !position.is_finite() || !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        let p = (position - corner) / self.cell_meters - DVec2::splat(0.5);
        let limit = DVec2::new(f64::from(self.size.x - 1), f64::from(self.size.y - 1));
        if !p.is_finite() || p.min_element() < 0. || p.x > limit.x || p.y > limit.y {
            return None;
        }
        let x = (p.x.floor() as usize).min(self.size.x as usize - 2);
        let z = (p.y.floor() as usize).min(self.size.y as usize - 2);
        // On a grid edge or corner, an adjacent cell may contain the only
        // rendered triangle touching the sample.
        for zz in [Some(z), if p.y == z as f64 { z.checked_sub(1) } else { None }].into_iter().flatten() {
            for xx in [Some(x), if p.x == x as f64 { x.checked_sub(1) } else { None }].into_iter().flatten() {
                let u = p.x - xx as f64;
                let v = p.y - zz as f64;
                let a = zz * self.size.x as usize + xx;
                let b = a + self.size.x as usize;
                let triangles = [
                    (v >= u).then_some(([a, b, b + 1], [1. - v, v - u, u])),
                    (u >= v).then_some(([a, b + 1, a + 1], [1. - u, v, u - v])),
                ];
                for (indices, weights) in triangles.into_iter().flatten() {
                    if indices.iter().any(|&i| self.depth[i] <= min_depth) {
                        continue;
                    }
                    let mut sample = WaterSample { height: 0., depth: 0. };
                    for (i, weight) in indices.into_iter().zip(weights) {
                        sample.height += (self.ground[i] + self.depth[i]) * weight;
                        sample.depth += self.depth[i] * weight;
                    }
                    return (sample.height.is_finite() && sample.depth.is_finite()).then_some(sample);
                }
            }
        }
        None
    }

    /// Exchange water across the positive edge of this grid and the negative
    /// edge of `other`. The caller must verify world-space adjacency.
    pub fn exchange_edge(&mut self, other: &mut Self, axis: FlowAxis, seconds: f64, rate: f64) -> Option<()> {
        self.exchange_edge_with_stats(other, axis, seconds, rate).map(|_| ())
    }

    /// Exchange water and report which sides changed.
    pub fn exchange_edge_with_stats(
        &mut self,
        other: &mut Self,
        axis: FlowAxis,
        seconds: f64,
        rate: f64,
    ) -> Option<WaterExchangeStats> {
        let alpha = seconds * rate;
        if !seconds.is_finite()
            || !rate.is_finite()
            || seconds < 0.
            || rate < 0.
            || !(0. ..=0.25).contains(&alpha)
            || self.cell_meters != other.cell_meters
        {
            return None;
        }
        let (count, matching) = match axis {
            FlowAxis::X => (self.size.y, other.size.y),
            FlowAxis::Z => (self.size.x, other.size.x),
        };
        if count != matching {
            return None;
        }
        for n in 0..count as usize {
            let (a, b) = match axis {
                FlowAxis::X => (n * self.size.x as usize + self.size.x as usize - 1, n * other.size.x as usize),
                FlowAxis::Z => ((self.size.y as usize - 1) * self.size.x as usize + n, n),
            };
            let flow = ((self.ground[a] + self.depth[a]) - (other.ground[b] + other.depth[b])) * alpha;
            if !flow.is_finite() {
                return None;
            }
            let flow = flow.clamp(-other.depth[b], self.depth[a]);
            let da = self.depth[a] - flow;
            let db = other.depth[b] + flow;
            if !da.is_finite()
                || !db.is_finite()
                || !(self.ground[a] + da).is_finite()
                || !(other.ground[b] + db).is_finite()
            {
                return None;
            }
        }
        let mut stats = WaterExchangeStats::default();
        let mut transferred = 0.;
        for n in 0..count as usize {
            let (a, b) = match axis {
                FlowAxis::X => (n * self.size.x as usize + self.size.x as usize - 1, n * other.size.x as usize),
                FlowAxis::Z => ((self.size.y as usize - 1) * self.size.x as usize + n, n),
            };
            let flow = ((self.ground[a] + self.depth[a]) - (other.ground[b] + other.depth[b])) * alpha;
            let flow = flow.clamp(-other.depth[b], self.depth[a]);
            let da = self.depth[a] - flow;
            let db = other.depth[b] + flow;
            stats.changed_a |= self.depth[a] != da;
            stats.changed_b |= other.depth[b] != db;
            transferred += (self.depth[a] - da).abs();
            self.depth[a] = da;
            other.depth[b] = db;
        }
        stats.transferred_volume = (transferred * self.cell_meters) * self.cell_meters;
        Some(stats)
    }

    /// Build a render mesh from cell centers. `corner` is the world XZ
    /// position of the grid's outer minimum corner. Triangles touching dry
    /// cells are omitted, so shorelines are conservative at grid resolution.
    pub fn mesh(&self, corner: DVec2, origin: DVec3, min_depth: f64) -> Option<WaterMesh> {
        let mut mesh = WaterMesh::default();
        self.mesh_into(corner, origin, min_depth, &mut mesh)?;
        Some(mesh)
    }

    /// Reuse mesh storage for streamed water updates. Invalid inputs leave
    /// storage unchanged. A numeric overflow during generation clears the mesh.
    pub fn mesh_into(&self, corner: DVec2, origin: DVec3, min_depth: f64, mesh: &mut WaterMesh) -> Option<()> {
        if !corner.is_finite() || !origin.is_finite() || !min_depth.is_finite() || min_depth < 0. {
            return None;
        }
        let width = self.size.x as usize;
        let height = self.size.y as usize;
        let wet = |i: usize| self.depth[i] > min_depth;
        let mut index_count = 0usize;
        for z in 0..height - 1 {
            for x in 0..width - 1 {
                let a = z * width + x;
                let b = a + width;
                if [a, b, b + 1].into_iter().all(wet) {
                    index_count = index_count.checked_add(3)?;
                }
                if [a, b + 1, a + 1].into_iter().all(wet) {
                    index_count = index_count.checked_add(3)?;
                }
            }
        }
        mesh.positions.try_reserve(self.depth.len().saturating_sub(mesh.positions.len())).ok()?;
        mesh.normals.try_reserve(self.depth.len().saturating_sub(mesh.normals.len())).ok()?;
        mesh.indices.try_reserve(index_count.saturating_sub(mesh.indices.len())).ok()?;
        mesh.positions.clear();
        mesh.normals.clear();
        mesh.indices.clear();
        let surface = |i: usize| self.ground[i] + self.depth[i];
        let result = (|| {
            for z in 0..height {
                for x in 0..width {
                    let i = z * width + x;
                    let position = (DVec3::new(
                        corner.x + (x as f64 + 0.5) * self.cell_meters,
                        surface(i),
                        corner.y + (z as f64 + 0.5) * self.cell_meters,
                    ) - origin)
                        .as_vec3();
                    if !position.is_finite() {
                        return None;
                    }
                    let derivative = |before: Option<usize>, after: Option<usize>| {
                        let before = before.filter(|&j| wet(j));
                        let after = after.filter(|&j| wet(j));
                        match (before, after) {
                            (Some(a), Some(b)) => (surface(b) - surface(a)) / (2. * self.cell_meters),
                            (Some(a), None) => (surface(i) - surface(a)) / self.cell_meters,
                            (None, Some(b)) => (surface(b) - surface(i)) / self.cell_meters,
                            _ => 0.,
                        }
                    };
                    let dx = derivative((x > 0).then(|| i - 1), (x + 1 < width).then_some(i + 1));
                    let dz = derivative((z > 0).then(|| i - width), (z + 1 < height).then_some(i + width));
                    let normal = DVec3::new(-dx, 1., -dz).try_normalize()?.as_vec3();
                    mesh.positions.push(position.to_array());
                    mesh.normals.push(normal.to_array());
                    if x + 1 < width && z + 1 < height {
                        let a = i;
                        let b = i + width;
                        for triangle in [[a, b, b + 1], [a, b + 1, a + 1]] {
                            if triangle.iter().all(|&j| wet(j)) {
                                mesh.indices.extend(triangle.map(|j| j as u32));
                            }
                        }
                    }
                }
            }
            Some(())
        })();
        if result.is_none() {
            mesh.positions.clear();
            mesh.normals.clear();
            mesh.indices.clear();
        }
        result
    }

    /// Volume in cubic meters.
    pub fn volume(&self) -> f64 {
        self.depth.iter().sum::<f64>() * self.cell_meters * self.cell_meters
    }

    /// Advance one redistribution step. The dimensionless coefficient
    /// `rate * seconds` must be in [0, 0.25]. Boundaries are closed.
    pub fn step(&mut self, seconds: f64, rate: f64) -> Option<()> {
        self.step_with_stats(seconds, rate).map(|_| ())
    }

    /// Advance and report changed cells without allocating a change list.
    pub fn step_with_stats(&mut self, seconds: f64, rate: f64) -> Option<WaterStepStats> {
        let alpha = seconds * rate;
        if !seconds.is_finite() || !rate.is_finite() || seconds < 0. || rate < 0. || !(0. ..=0.25).contains(&alpha) {
            return None;
        }
        if alpha == 0. {
            return Some(WaterStepStats::default());
        }
        self.outgoing.fill(0.);
        self.delta.fill(0.);
        let width = self.size.x as usize;
        let height = self.size.y as usize;
        let head = |i: usize| self.ground[i] + self.depth[i];
        // Each edge is visited once. Accumulate requested outflow first.
        for z in 0..height {
            for x in 0..width {
                let i = z * width + x;
                for j in [
                    if x + 1 < width { Some(i + 1) } else { None },
                    if z + 1 < height { Some(i + width) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    let flow = (head(i) - head(j)) * alpha;
                    if !flow.is_finite() {
                        return None;
                    }
                    if flow > 0. {
                        self.outgoing[i] += flow;
                    } else {
                        self.outgoing[j] -= flow;
                    }
                }
            }
        }
        if self.outgoing.iter().any(|v| !v.is_finite()) {
            return None;
        }
        for z in 0..height {
            for x in 0..width {
                let i = z * width + x;
                for j in [
                    if x + 1 < width { Some(i + 1) } else { None },
                    if z + 1 < height { Some(i + width) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    let flow = (head(i) - head(j)) * alpha;
                    let source = if flow > 0. { i } else { j };
                    let scale = if self.outgoing[source] > self.depth[source] {
                        self.depth[source] / self.outgoing[source]
                    } else {
                        1.
                    };
                    let flow = flow * scale;
                    self.delta[i] -= flow;
                    self.delta[j] += flow;
                }
            }
        }
        if self
            .depth
            .iter()
            .zip(&self.delta)
            .zip(&self.ground)
            .any(|((&d, &change), &g)| !(d + change).is_finite() || !(g + (d + change).max(0.)).is_finite())
        {
            return None;
        }
        let mut stats = WaterStepStats::default();
        let mut absolute_change = 0.;
        for (depth, delta) in self.depth.iter_mut().zip(&self.delta) {
            let next = (*depth + delta).max(0.);
            let change = (next - *depth).abs();
            if change > 0. {
                stats.changed_cells += 1;
                stats.max_depth_change = stats.max_depth_change.max(change);
                absolute_change += change;
            }
            *depth = next;
        }
        stats.redistributed_volume = (absolute_change * 0.5 * self.cell_meters) * self.cell_meters;
        Some(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_storage_is_reused_across_flow_steps() {
        let mut flow =
            WaterFlow::new(UVec2::splat(3), 1., vec![0.; 9], vec![1., 1., 1., 1., 1., 0., 1., 1., 1.]).unwrap();
        let mut mesh = WaterMesh::default();
        flow.mesh_into(DVec2::ZERO, DVec3::ZERO, 0., &mut mesh).unwrap();
        let capacities = (mesh.positions.capacity(), mesh.normals.capacity(), mesh.indices.capacity());
        let original = mesh.positions.clone();
        assert!(flow.mesh_into(DVec2::NAN, DVec3::ZERO, 0., &mut mesh).is_none());
        assert_eq!(mesh.positions, original);
        flow.step(1., 0.25).unwrap();
        flow.mesh_into(DVec2::ZERO, DVec3::ZERO, 0., &mut mesh).unwrap();
        let reference = flow.mesh(DVec2::ZERO, DVec3::ZERO, 0.).unwrap();
        assert_eq!(mesh.positions, reference.positions);
        assert_eq!(mesh.normals, reference.normals);
        assert_eq!(mesh.indices, reference.indices);
        assert_ne!(mesh.positions, original);
        assert_eq!(mesh.positions.capacity(), capacities.0);
        assert_eq!(mesh.normals.capacity(), capacities.1);
        assert!(mesh.indices.capacity() >= capacities.2);
    }

    #[test]
    fn step_reports_net_redistribution() {
        let mut flow = WaterFlow::new(UVec2::splat(2), 2., vec![0.; 4], vec![1., 0., 0., 0.]).unwrap();
        assert_eq!(flow.step_with_stats(0., 1.).unwrap(), WaterStepStats::default());
        let stats = flow.step_with_stats(0.25, 1.).unwrap();
        assert_eq!(stats.changed_cells, 3);
        assert_eq!(stats.max_depth_change, 0.5);
        assert_eq!(stats.redistributed_volume, 2.);
        assert_eq!(flow.volume(), 4.);
        let before = flow.depths().to_vec();
        assert!(flow.step_with_stats(1., 1.).is_none());
        assert_eq!(flow.depths(), before);
    }

    #[test]
    fn samples_rendered_water_triangles() {
        let flow = WaterFlow::new(UVec2::splat(2), 1., vec![0., 2., 4., 8.], vec![1., 2., 3., 4.]).unwrap();
        let corner = DVec2::new(1_000_000., -2_000_000.);
        let sample = flow.sample_surface(corner, corner + DVec2::new(0.75, 1.25), 0.).unwrap();
        assert_eq!(sample.height, 6.75);
        assert_eq!(sample.depth, 2.75);
        let sample = flow.sample_surface(corner, corner + DVec2::new(1.25, 0.75), 0.).unwrap();
        assert_eq!(sample.height, 5.25);
        assert_eq!(sample.depth, 2.25);
        assert!(flow.sample_surface(corner, corner, 0.).is_none());
        assert!(flow.sample_surface(corner, corner + DVec2::splat(0.75), 1.).is_none());
        assert!(flow.sample_surface(corner, DVec2::NAN, 0.).is_none());
        let shore = WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![1., 1., 0., 1.]).unwrap();
        assert!(shore.sample_surface(DVec2::ZERO, DVec2::ONE, 0.).is_some());
    }

    #[test]
    fn samples_wet_neighbor_on_grid_edges() {
        let flow = WaterFlow::new(UVec2::new(3, 2), 1., vec![0.; 6], vec![1., 1., 0., 1., 1., 0.]).unwrap();
        let sample = flow.sample_surface(DVec2::ZERO, DVec2::new(1.5, 1.), 0.).unwrap();
        assert_eq!(sample.height, 1.);
        assert!(flow.sample_surface(DVec2::ZERO, DVec2::new(1.6, 1.), 0.).is_none());
    }

    #[test]
    fn mesh_tracks_water_and_omits_dry_triangles() {
        let mut flow = WaterFlow::new(UVec2::splat(2), 2., vec![5.; 4], vec![1., 1., 1., 0.]).unwrap();
        let corner = DVec2::new(1_000_000., -2_000_000.);
        let origin = DVec3::new(corner.x, 4., corner.y);
        let mesh = flow.mesh(corner, origin, 0.).unwrap();
        assert_eq!(mesh.positions[0], [1., 2., 1.]);
        assert_eq!(mesh.normals[0], [0., 1., 0.]);
        assert!(mesh.indices.is_empty());
        flow.step(1., 0.25).unwrap();
        let updated = flow.mesh(corner, origin, 0.).unwrap();
        assert_eq!(updated.indices.len(), 6);
        assert_ne!(updated.positions, mesh.positions);
        assert!(flow.mesh(corner, origin, f64::NAN).is_none());
    }

    #[test]
    fn water_moves_downhill_and_conserves_volume() {
        let mut flow =
            WaterFlow::new(UVec2::splat(3), 2., vec![0.; 9], vec![0., 0., 0., 0., 4., 0., 0., 0., 0.]).unwrap();
        let volume = flow.volume();
        for _ in 0..20 {
            flow.step(1., 0.25).unwrap();
            assert!(flow.depths().iter().all(|&d| d >= 0.));
            assert!((flow.volume() - volume).abs() < 1e-9);
        }
        assert!(flow.depths()[4] < 4.);
        assert!(flow.depths()[1] > 0.);
    }

    #[test]
    fn dry_high_ground_does_not_create_water() {
        let mut flow = WaterFlow::new(UVec2::new(2, 2), 1., vec![100., 0., 0., 0.], vec![0.; 4]).unwrap();
        flow.step(1., 0.25).unwrap();
        assert_eq!(flow.depths(), &[0.; 4]);
        assert!(flow.step(1., 1.).is_none());
        assert_eq!(flow.depths(), &[0.; 4]);
        assert!(WaterFlow::new(UVec2::splat(2), 1., vec![0.; 4], vec![-1.; 4]).is_none());
    }
}
