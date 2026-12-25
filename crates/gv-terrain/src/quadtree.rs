//! Screen-space terrain LOD selection with balanced neighboring leaves.
use glam::DVec3;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tile {
    pub level: u8,
    pub x: u32,
    pub z: u32,
}

impl Tile {
    fn children(self) -> [Self; 4] {
        let level = self.level + 1;
        let x = self.x * 2;
        let z = self.z * 2;
        [
            Self { level, x, z },
            Self { level, x: x + 1, z },
            Self { level, x, z: z + 1 },
            Self { level, x: x + 1, z: z + 1 },
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodConfig {
    pub origin_xz: [f64; 2],
    pub size: f64,
    pub min_height: f64,
    pub max_height: f64,
    pub max_level: u8,
    /// Maximum geometric error of the root as a fraction of its width.
    pub error_ratio: f64,
    pub viewport_height: u32,
    pub vertical_fov: f64,
    pub pixel_error: f64,
    pub max_leaves: usize,
}

/// Selection cache counters for runtime profiling.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LodSelectionStats {
    pub hits: u64,
    pub rebuilds: u64,
}

/// Reuse balanced LOD selection across camera movement.
#[derive(Default)]
pub struct LodSelector {
    cached: Option<(LodConfig, DVec3, f64, Vec<Tile>)>,
    stats: LodSelectionStats,
}

impl LodSelector {
    pub fn select(&mut self, config: LodConfig, camera: DVec3) -> Option<&[Tile]> {
        self.select_stable(config, camera, 0.)
    }

    /// Reuse selection within a camera radius. The initial selection accounts
    /// conservatively for every camera position inside that radius.
    pub fn select_stable(&mut self, config: LodConfig, camera: DVec3, radius: f64) -> Option<&[Tile]> {
        if !camera.is_finite() || !radius.is_finite() || radius < 0. {
            return None;
        }
        let hit = self
            .cached
            .as_ref()
            .is_some_and(|(c, anchor, r, _)| *c == config && *r == radius && (camera - *anchor).length() <= radius);
        if hit {
            self.stats.hits = self.stats.hits.saturating_add(1);
        } else {
            let tiles = select_with_margin(config, camera, radius)?;
            self.cached = Some((config, camera, radius, tiles));
            self.stats.rebuilds = self.stats.rebuilds.saturating_add(1);
        }
        self.cached.as_ref().map(|(_, _, _, tiles)| tiles.as_slice())
    }

    pub fn stats(&self) -> LodSelectionStats {
        self.stats
    }

    pub fn clear(&mut self) {
        self.cached = None;
    }
}

impl LodConfig {
    fn valid(self) -> bool {
        self.origin_xz.iter().all(|v| v.is_finite())
            && self.size.is_finite()
            && self.size > 0.
            && self.min_height.is_finite()
            && self.max_height.is_finite()
            && self.min_height <= self.max_height
            && self.max_level <= 12
            && self.error_ratio.is_finite()
            && self.error_ratio >= 0.
            && self.viewport_height > 0
            && self.vertical_fov.is_finite()
            && self.vertical_fov > 0.
            && self.vertical_fov < std::f64::consts::PI
            && self.pixel_error.is_finite()
            && self.pixel_error > 0.
            && self.max_leaves > 0
    }

    fn error(self, tile: Tile, camera: DVec3, margin: f64) -> f64 {
        let size = self.size / f64::from(1u32 << tile.level);
        let x = self.origin_xz[0] + f64::from(tile.x) * size;
        let z = self.origin_xz[1] + f64::from(tile.z) * size;
        let dx = (x - camera.x).max(0.).max(camera.x - x - size);
        let dz = (z - camera.z).max(0.).max(camera.z - z - size);
        let dy = (self.min_height - camera.y).max(0.).max(camera.y - self.max_height);
        let distance = (dx.hypot(dy).hypot(dz) - margin).max(0.01);
        let focal = f64::from(self.viewport_height) / (2. * (self.vertical_fov * 0.5).tan());
        size * self.error_ratio * focal / distance
    }
}

/// Return a complete set of leaves with at most one level of difference across
/// shared edges. Return None if inputs are invalid or the budget is exceeded.
pub fn select(config: LodConfig, camera: DVec3) -> Option<Vec<Tile>> {
    select_with_margin(config, camera, 0.)
}

fn select_with_margin(config: LodConfig, camera: DVec3, margin: f64) -> Option<Vec<Tile>> {
    if !config.valid() || !camera.is_finite() || !margin.is_finite() || margin < 0. {
        return None;
    }
    let mut stack = Vec::new();
    stack.try_reserve_exact(1).ok()?;
    stack.push(Tile { level: 0, x: 0, z: 0 });
    let mut leaves = Vec::new();
    while let Some(tile) = stack.pop() {
        if tile.level < config.max_level && config.error(tile, camera, margin) > config.pixel_error {
            if stack.len().checked_add(4)?.checked_add(leaves.len())? > config.max_leaves {
                return None;
            }
            stack.try_reserve(4).ok()?;
            stack.extend(tile.children());
        } else {
            if leaves.len().checked_add(stack.len())?.checked_add(1)? > config.max_leaves {
                return None;
            }
            leaves.try_reserve(1).ok()?;
            leaves.push(tile);
        }
        if leaves.len().checked_add(stack.len())? > config.max_leaves {
            return None;
        }
    }
    loop {
        let mut index = HashSet::new();
        index.try_reserve(leaves.len()).ok()?;
        index.extend(leaves.iter().copied());
        let mut split = HashSet::new();
        let limit = 1i32 << config.max_level;
        for &tile in &leaves {
            let shift = config.max_level - tile.level;
            let x = (tile.x << shift) as i32;
            let z = (tile.z << shift) as i32;
            let width = 1i32 << shift;
            let mid = (width - 1) / 2;
            for (nx, nz) in [(x - 1, z + mid), (x + width, z + mid), (x + mid, z - 1), (x + mid, z + width)] {
                if nx < 0 || nz < 0 || nx >= limit || nz >= limit {
                    continue;
                }
                // Find the leaf containing the neighboring finest-grid cell.
                for level in (0..=config.max_level).rev() {
                    let shift = config.max_level - level;
                    let neighbor = Tile { level, x: (nx as u32) >> shift, z: (nz as u32) >> shift };
                    if index.contains(&neighbor) {
                        if tile.level > neighbor.level + 1 {
                            if !split.contains(&neighbor) {
                                split.try_reserve(1).ok()?;
                            }
                            split.insert(neighbor);
                        }
                        break;
                    }
                }
            }
        }
        if split.is_empty() {
            break;
        }
        let new_leaf_count = leaves.len().checked_add(split.len().checked_mul(3)?)?;
        if new_leaf_count > config.max_leaves {
            return None;
        }
        leaves.try_reserve(new_leaf_count.saturating_sub(leaves.len())).ok()?;
        leaves.retain(|tile| !split.contains(tile));
        for tile in split {
            leaves.extend(tile.children());
        }
    }
    leaves.sort_unstable_by_key(|t| (t.level, t.z, t.x));
    Some(leaves)
}

#[cfg(test)]
fn adjacent(a: Tile, b: Tile, max_level: u8) -> bool {
    let bounds = |t: Tile| {
        let shift = max_level - t.level;
        (t.x << shift, (t.x + 1) << shift, t.z << shift, (t.z + 1) << shift)
    };
    let (ax, ar, az, ab) = bounds(a);
    let (bx, br, bz, bb) = bounds(b);
    ((ar == bx || br == ax) && az < bb && bz < ab) || ((ab == bz || bb == az) && ax < br && bx < ar)
}

#[derive(Debug)]
pub struct TileMesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// Bits 0..3 identify west, east, north and south edges next to a coarser tile.
pub fn coarse_edges(tiles: &[Tile], max_level: u8) -> Option<HashMap<Tile, u8>> {
    let mut index = HashSet::new();
    let mut masks = HashMap::new();
    coarse_edges_into(tiles, max_level, &mut index, &mut masks)?;
    Some(masks)
}

/// Fill caller-owned scratch with the selected set and coarse-neighbor masks.
/// Existing contents are cleared first. Invalid or unallocatable input returns
/// None and leaves the mask output empty.
pub fn coarse_edges_into(
    tiles: &[Tile],
    max_level: u8,
    index: &mut HashSet<Tile>,
    masks: &mut HashMap<Tile, u8>,
) -> Option<()> {
    index.clear();
    masks.clear();
    if max_level > 12 {
        return None;
    }
    index.try_reserve(tiles.len()).ok()?;
    index.extend(tiles.iter().copied());
    if index.len() != tiles.len() {
        return None;
    }
    let limit = 1i32 << max_level;
    masks.try_reserve(tiles.len()).ok()?;
    for &tile in tiles {
        if tile.level > max_level || tile.x >= 1u32 << tile.level || tile.z >= 1u32 << tile.level {
            return None;
        }
        let shift = max_level - tile.level;
        let x = (tile.x << shift) as i32;
        let z = (tile.z << shift) as i32;
        let width = 1i32 << shift;
        let mid = (width - 1) / 2;
        let mut mask = 0;
        for (edge, (nx, nz)) in
            [(x - 1, z + mid), (x + width, z + mid), (x + mid, z - 1), (x + mid, z + width)].into_iter().enumerate()
        {
            if nx < 0 || nz < 0 || nx >= limit || nz >= limit {
                continue;
            }
            for level in (0..=max_level).rev() {
                let shift = max_level - level;
                let neighbor = Tile { level, x: (nx as u32) >> shift, z: (nz as u32) >> shift };
                if index.contains(&neighbor) {
                    if tile.level > level + 1 {
                        masks.clear();
                        return None;
                    }
                    if tile.level == level + 1 {
                        mask |= 1 << edge;
                    }
                    break;
                }
            }
        }
        masks.insert(tile, mask);
    }
    Some(())
}

/// Constrain fine edge samples to the neighbor's linear coarse segments.
pub fn tile_mesh_stitched(
    config: LodConfig,
    tile: Tile,
    resolution: u32,
    skirt_depth: f64,
    local_origin: DVec3,
    mask: u8,
    height: impl FnMut(f64, f64) -> f64,
) -> Option<TileMesh> {
    if mask & !15 != 0 || (mask != 0 && resolution.is_multiple_of(2)) {
        return None;
    }
    let mut mesh = tile_mesh(config, tile, resolution, skirt_depth, local_origin, height)?;
    let n = resolution as usize;
    let edge_index = |edge: usize, i: usize| match edge {
        0 => i * n,
        1 => i * n + n - 1,
        2 => i,
        _ => (n - 1) * n + i,
    };
    for edge in 0..4 {
        if mask & (1 << edge) == 0 {
            continue;
        }
        for i in (1..n - 1).step_by(2) {
            let a = mesh.positions[edge_index(edge, i - 1)][1];
            let b = mesh.positions[edge_index(edge, i + 1)][1];
            mesh.positions[edge_index(edge, i)][1] = (a + b) * 0.5;
        }
    }
    // Walk the skirt perimeter in the order emitted by tile_mesh without
    // allocating temporary edge-index vectors for every tile.
    let mut skirt = n * n;
    for edge in 0..4 {
        for i in 0..n {
            let index = match edge {
                0 => i,
                1 => i * n + n - 1,
                2 => (n - 1) * n + n - 1 - i,
                _ => (n - 1 - i) * n,
            };
            mesh.positions[skirt][1] = mesh.positions[index][1] - skirt_depth as f32;
            skirt += 1;
        }
    }
    Some(mesh)
}

/// Sample a tile in world coordinates and emit vertices relative to a local
/// origin. Downward skirts cover gaps between neighboring LOD resolutions.
pub fn tile_mesh(
    config: LodConfig,
    tile: Tile,
    resolution: u32,
    skirt_depth: f64,
    local_origin: DVec3,
    mut height: impl FnMut(f64, f64) -> f64,
) -> Option<TileMesh> {
    if !config.valid()
        || tile.level > config.max_level
        || !(2..=257).contains(&resolution)
        || !skirt_depth.is_finite()
        || skirt_depth < 0.
        || !local_origin.is_finite()
        || tile.x >= (1u32 << tile.level)
        || tile.z >= (1u32 << tile.level)
    {
        return None;
    }
    let size = config.size / f64::from(1u32 << tile.level);
    let x0 = config.origin_xz[0] + f64::from(tile.x) * size;
    let z0 = config.origin_xz[1] + f64::from(tile.z) * size;
    let position_count = resolution.checked_mul(resolution)?.checked_add(resolution.checked_mul(4)?)? as usize;
    let cell_count = (resolution - 1).checked_mul(resolution - 1)? as usize;
    let skirt_segments = (resolution - 1).checked_mul(4)? as usize;
    let index_count = cell_count.checked_mul(6)?.checked_add(skirt_segments.checked_mul(6)?)?;
    if position_count > u32::MAX as usize || index_count > u32::MAX as usize {
        return None;
    }
    let mut positions = Vec::new();
    positions.try_reserve_exact(position_count).ok()?;
    let mut indices = Vec::new();
    indices.try_reserve_exact(index_count).ok()?;
    for z in 0..resolution {
        for x in 0..resolution {
            let wx = x0 + size * f64::from(x) / f64::from(resolution - 1);
            let wz = z0 + size * f64::from(z) / f64::from(resolution - 1);
            let p = (DVec3::new(wx, height(wx, wz), wz) - local_origin).as_vec3();
            if !p.is_finite() {
                return None;
            }
            positions.push(p.to_array());
            if x + 1 < resolution && z + 1 < resolution {
                let a = z * resolution + x;
                indices.extend_from_slice(&[a, a + resolution, a + resolution + 1, a, a + resolution + 1, a + 1]);
            }
        }
    }
    let n = resolution;
    for edge in 0..4 {
        let start = positions.len() as u32;
        for offset in 0..n {
            let index = match edge {
                0 => offset,
                1 => offset * n + n - 1,
                2 => (n - 1) * n + (n - 1 - offset),
                _ => (n - 1 - offset) * n,
            };
            let mut p = positions[index as usize];
            p[1] -= skirt_depth as f32;
            if !p[1].is_finite() {
                return None;
            }
            positions.push(p);
        }
        for offset in 0..n - 1 {
            let a = match edge {
                0 => offset,
                1 => offset * n + n - 1,
                2 => (n - 1) * n + (n - 1 - offset),
                _ => (n - 1 - offset) * n,
            };
            let next = match edge {
                0 => offset + 1,
                1 => (offset + 1) * n + n - 1,
                2 => (n - 1) * n + (n - 2 - offset),
                _ => (n - 2 - offset) * n,
            };
            let b = start + offset;
            indices.extend_from_slice(&[a, b + 1, b, a, next, b + 1]);
        }
    }
    Some(TileMesh { positions, indices })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_selection_reuses_anchor_and_rejects_invalid_radius() {
        let config = config();
        let mut selector = LodSelector::default();
        let camera = DVec3::new(10., 20., 10.);
        selector.select_stable(config, camera, 2.).unwrap();
        selector.select_stable(config, camera + DVec3::X, 2.).unwrap();
        assert_eq!(selector.cached.as_ref().unwrap().1, camera);
        selector.select_stable(config, camera + DVec3::X * 3., 2.).unwrap();
        assert_eq!(selector.cached.as_ref().unwrap().1, camera + DVec3::X * 3.);
        assert_eq!(selector.stats(), LodSelectionStats { hits: 1, rebuilds: 2 });
        let tiles = selector.select_stable(config, camera, 2.).unwrap().to_vec();
        for delta in [DVec3::X, -DVec3::Y, DVec3::Z * 2.] {
            for &tile in &tiles {
                assert!(tile.level == config.max_level || config.error(tile, camera + delta, 0.) <= config.pixel_error);
            }
        }

        assert!(selector.select_stable(config, camera, f64::NAN).is_none());
    }

    #[test]
    fn selector_reuses_unchanged_inputs_and_refreshes_changed_inputs() {
        let config = config();
        let camera = DVec3::new(10., 20., 10.);
        let mut selector = LodSelector::default();
        let first = selector.select(config, camera).unwrap().as_ptr();
        assert_eq!(first, selector.select(config, camera).unwrap().as_ptr());
        let resized = LodConfig { viewport_height: 720, ..config };
        assert_eq!(selector.select(resized, camera).unwrap(), select(resized, camera).unwrap());
        let moved = camera + DVec3::X;
        assert_eq!(selector.select(resized, moved).unwrap(), select(resized, moved).unwrap());
        assert!(selector.select(config, DVec3::splat(f64::NAN)).is_none());
        selector.clear();
        assert!(selector.cached.is_none());
    }
    fn config() -> LodConfig {
        LodConfig {
            origin_xz: [0., 0.],
            size: 1024.,
            min_height: -20.,
            max_height: 20.,
            max_level: 6,
            error_ratio: 0.02,
            viewport_height: 1080,
            vertical_fov: 1.,
            pixel_error: 4.,
            max_leaves: 4096,
        }
    }

    #[test]
    fn fine_edges_follow_coarse_segments() {
        let coarse = Tile { level: 1, x: 0, z: 0 };
        let fine = Tile { level: 2, x: 2, z: 0 };
        let masks = coarse_edges(&[coarse, fine], 2).unwrap();
        let mut edge_index = HashSet::new();
        let mut reusable_masks = HashMap::new();
        coarse_edges_into(&[coarse, fine], 2, &mut edge_index, &mut reusable_masks).unwrap();
        let index_capacity = edge_index.capacity();
        let mask_capacity = reusable_masks.capacity();
        coarse_edges_into(&[coarse, fine], 2, &mut edge_index, &mut reusable_masks).unwrap();
        assert_eq!(edge_index.capacity(), index_capacity);
        assert_eq!(reusable_masks.capacity(), mask_capacity);
        assert_eq!(reusable_masks, masks);
        assert!(coarse_edges_into(&[coarse, coarse], 2, &mut edge_index, &mut reusable_masks).is_none());
        assert!(reusable_masks.is_empty());
        assert_eq!(masks[&fine] & 1, 1);
        let c = LodConfig { size: 64., max_level: 2, ..config() };
        let height = |_: f64, z: f64| z * z * 0.01;
        let a = tile_mesh(c, coarse, 5, 2., DVec3::ZERO, height).unwrap();
        let b = tile_mesh_stitched(c, fine, 5, 2., DVec3::ZERO, masks[&fine], height).unwrap();
        for i in 0..=4 {
            let expected = if i % 2 == 0 {
                a.positions[(i / 2) * 5 + 4][1]
            } else {
                (a.positions[(i / 2) * 5 + 4][1] + a.positions[(i / 2 + 1) * 5 + 4][1]) * 0.5
            };
            assert!((b.positions[i * 5][1] - expected).abs() < 1e-5);
        }
        assert!(tile_mesh_stitched(c, fine, 4, 2., DVec3::ZERO, 1, height).is_none());
    }
    #[test]
    fn covers_root_and_balances_edges() {
        let c = config();
        let leaves = select(c, DVec3::new(20., 10., 20.)).unwrap();
        assert!(leaves.len() > 1);
        let area: f64 = leaves.iter().map(|t| 1. / f64::from(1u32 << (2 * t.level))).sum();
        assert!((area - 1.).abs() < 1e-9);
        for (i, &a) in leaves.iter().enumerate() {
            for &b in &leaves[i + 1..] {
                assert!(!adjacent(a, b, c.max_level) || a.level.abs_diff(b.level) <= 1);
            }
        }
        assert_eq!(leaves, select(c, DVec3::new(20., 10., 20.)).unwrap());
    }
    #[test]
    fn respects_budget_and_invalid_inputs() {
        assert!(select(LodConfig { max_leaves: 1, ..config() }, DVec3::ZERO).is_none());
        assert!(select(config(), DVec3::splat(f64::NAN)).is_none());
        assert!(select(LodConfig { max_level: 13, ..config() }, DVec3::ZERO).is_none());
    }

    #[test]
    fn adjacent_tiles_share_world_border_and_skirts() {
        let c = LodConfig { origin_xz: [1_000_000., -1_000_000.], ..config() };
        let origin = DVec3::new(1_000_000., 0., -1_000_000.);
        let sample = |x: f64, z: f64| (x * 0.01).sin() + (z * 0.01).cos();
        let left = tile_mesh(c, Tile { level: 1, x: 0, z: 0 }, 5, 2., origin, sample).unwrap();
        let right = tile_mesh(c, Tile { level: 1, x: 1, z: 0 }, 5, 2., origin, sample).unwrap();
        for z in 0..5 {
            assert_eq!(left.positions[z * 5 + 4], right.positions[z * 5]);
        }
        assert_eq!(left.positions.len(), 45);
        assert_eq!(left.indices.len(), 4 * 4 * 6 + 4 * 4 * 6);
        assert!(tile_mesh(c, Tile { level: 1, x: 2, z: 0 }, 5, 2., origin, sample).is_none());
    }
}
