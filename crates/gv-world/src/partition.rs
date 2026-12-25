//! Versioned world cell manifests and deterministic dependency queries.
use glam::DVec2;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

const MAGIC: &[u8; 4] = b"GWP1";
const MAX_CELLS: usize = 100_000;
const MAX_ITEMS: usize = 4096;
const MAX_TOTAL_ITEMS: usize = 1_000_000;
const MAX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell {
    pub x: i32,
    pub z: i32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CellManifest {
    pub dependencies: Vec<Cell>,
    /// Flat pack entry names.
    pub assets: Vec<String>,
}

#[derive(Debug)]
pub struct WorldPartition {
    origin: DVec2,
    cell_size: f64,
    cells: BTreeMap<Cell, CellManifest>,
    memory_bytes: usize,
}

impl Clone for WorldPartition {
    fn clone(&self) -> Self {
        let cells = self.cells.clone();
        Self {
            origin: self.origin,
            cell_size: self.cell_size,
            memory_bytes: Self::estimate_memory_bytes(&cells),
            cells,
        }
    }
}

pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
}

impl WorldPartition {
    fn estimate_memory_bytes(cells: &BTreeMap<Cell, CellManifest>) -> usize {
        cells.iter().fold(0usize, |bytes, (_, manifest)| {
            let records = std::mem::size_of::<(Cell, CellManifest)>();
            let dependencies = manifest.dependencies.capacity().saturating_mul(std::mem::size_of::<Cell>());
            let asset_slots = manifest.assets.capacity().saturating_mul(std::mem::size_of::<String>());
            let asset_names = manifest.assets.iter().fold(0usize, |total, name| total.saturating_add(name.capacity()));
            bytes
                .saturating_add(records)
                .saturating_add(dependencies)
                .saturating_add(asset_slots)
                .saturating_add(asset_names)
        })
    }

    /// Retained manifest record, dependency and asset-name capacities.
    /// BTreeMap node and allocator bookkeeping are excluded. This value is
    /// computed once because partition manifests are immutable.
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Build a validated partition. Dependency cycles are allowed.
    pub fn new(origin: DVec2, cell_size: f64, entries: Vec<(Cell, CellManifest)>) -> Option<Self> {
        if !origin.is_finite() || !cell_size.is_finite() || cell_size <= 0. || entries.len() > MAX_CELLS {
            return None;
        }
        let total_items = entries.iter().try_fold(0usize, |total, (_, manifest)| {
            total.checked_add(manifest.dependencies.len())?.checked_add(manifest.assets.len())
        })?;
        if total_items > MAX_TOTAL_ITEMS {
            return None;
        }
        let mut cells = BTreeMap::new();
        for (cell, mut manifest) in entries {
            if manifest.dependencies.len() > MAX_ITEMS
                || manifest.assets.len() > MAX_ITEMS
                || manifest.assets.iter().any(|s| !valid_name(s))
            {
                return None;
            }
            manifest.dependencies.sort_unstable();
            manifest.assets.sort_unstable();
            if manifest.dependencies.contains(&cell)
                || manifest.dependencies.windows(2).any(|w| w[0] == w[1])
                || manifest.assets.windows(2).any(|w| w[0] == w[1])
                || cells.insert(cell, manifest).is_some()
            {
                return None;
            }
        }
        if cells.values().any(|m| m.dependencies.iter().any(|c| !cells.contains_key(c))) {
            return None;
        }
        let memory_bytes = Self::estimate_memory_bytes(&cells);
        Some(Self { origin, cell_size, cells, memory_bytes })
    }

    /// Half-open cells use floor division, including at negative coordinates.
    pub fn cell_at(&self, xz: DVec2) -> Option<Cell> {
        let p = ((xz - self.origin) / self.cell_size).floor();
        if !p.is_finite() || p.min_element() < f64::from(i32::MIN) || p.max_element() > f64::from(i32::MAX) {
            return None;
        }
        Some(Cell { x: p.x as i32, z: p.y as i32 })
    }

    /// Enumerate cells crossed by a segment, including both neighbors at corner crossings.
    /// Reject segments spanning more than 4096 grid steps.
    pub(crate) fn segment_cells(&self, start: DVec2, end: DVec2) -> Option<Vec<Cell>> {
        let mut cell = self.cell_at(start)?;
        let goal = self.cell_at(end)?;
        let steps = (i64::from(goal.x) - i64::from(cell.x)).abs() + (i64::from(goal.z) - i64::from(cell.z)).abs();
        if steps > 4096 {
            return None;
        }
        let start = (start - self.origin) / self.cell_size;
        let delta = (end - self.origin) / self.cell_size - start;
        if !delta.is_finite() {
            return None;
        }
        let step = |d: f64| {
            if d > 0. {
                1
            } else if d < 0. {
                -1
            } else {
                0
            }
        };
        let (sx, sz) = (step(delta.x), step(delta.y));
        let crossing = |p: f64, c: i32, d: f64, s: i32| {
            if s == 0 {
                f64::INFINITY
            } else {
                let boundary = f64::from(c) + if s > 0 { 1. } else { 0. };
                (boundary - p) / d
            }
        };
        let mut tx = crossing(start.x, cell.x, delta.x, sx);
        let mut tz = crossing(start.y, cell.z, delta.y, sz);
        let dx = if sx == 0 { f64::INFINITY } else { delta.x.abs().recip() };
        let dz = if sz == 0 { f64::INFINITY } else { delta.y.abs().recip() };
        let mut cells = vec![cell];
        while cell != goal {
            // Once an axis reaches the destination, do not cross its next boundary.
            let x_next = if cell.x == goal.x { f64::INFINITY } else { tx };
            let z_next = if cell.z == goal.z { f64::INFINITY } else { tz };
            if (x_next - z_next).abs() <= 1e-12 {
                let x = cell.x.checked_add(sx)?;
                let z = cell.z.checked_add(sz)?;
                cells.push(Cell { x, z: cell.z });
                cells.push(Cell { x: cell.x, z });
                cell = Cell { x, z };
                tx += dx;
                tz += dz;
            } else if x_next < z_next {
                cell.x = cell.x.checked_add(sx)?;
                tx += dx;
            } else {
                cell.z = cell.z.checked_add(sz)?;
                tz += dz;
            }
            cells.push(cell);
        }
        Some(cells)
    }

    pub fn manifest(&self, cell: Cell) -> Option<&CellManifest> {
        self.cells.get(&cell)
    }

    /// Select existing cells around the camera using Chebyshev cell distance.
    /// Previously selected cells remain active through the larger keep radius.
    /// Results are nearest first, with coordinate order breaking ties.
    pub fn camera_roots(&self, xz: DVec2, load_radius: u32, keep_radius: u32, previous: &[Cell]) -> Option<Vec<Cell>> {
        if keep_radius < load_radius {
            return None;
        }
        let center = self.cell_at(xz)?;
        let previous_set = if previous.len() > 16 {
            let mut selected = HashSet::new();
            selected.try_reserve(previous.len()).ok()?;
            selected.extend(previous.iter().copied());
            Some(selected)
        } else {
            None
        };
        let was_selected = |cell: &Cell| {
            previous_set.as_ref().map_or_else(|| previous.contains(cell), |selected| selected.contains(cell))
        };
        let bound = |x: i64| x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let low_x = bound(i64::from(center.x) - i64::from(keep_radius));
        let high_x = bound(i64::from(center.x) + i64::from(keep_radius));
        let low_z = bound(i64::from(center.z) - i64::from(keep_radius));
        let high_z = bound(i64::from(center.z) + i64::from(keep_radius));
        let x_span = i64::from(high_x) - i64::from(low_x) + 1;
        let load_width = u64::from(load_radius).saturating_mul(2).saturating_add(1);
        let load_area = load_width.saturating_mul(load_width).min(self.cells.len() as u64) as usize;
        let capacity = load_area.saturating_add(previous.len()).min(self.cells.len());
        let mut cells = Vec::new();
        cells.try_reserve_exact(capacity).ok()?;
        let mut consider = |cell: Cell| {
            let dx = (i64::from(cell.x) - i64::from(center.x)).abs();
            let dz = (i64::from(cell.z) - i64::from(center.z)).abs();
            let distance = dx.max(dz);
            if distance <= i64::from(load_radius) || (distance <= i64::from(keep_radius) && was_selected(&cell)) {
                cells.push(cell);
            }
        };
        if x_span <= 64 {
            for x in i64::from(low_x)..=i64::from(high_x) {
                let low = Cell { x: x as i32, z: low_z };
                let high = Cell { x: x as i32, z: high_z };
                for (&cell, _) in self.cells.range(low..=high) {
                    consider(cell);
                }
            }
        } else {
            let low = Cell { x: low_x, z: i32::MIN };
            let high = Cell { x: high_x, z: i32::MAX };
            for (&cell, _) in self.cells.range(low..=high) {
                if cell.z >= low_z && cell.z <= high_z {
                    consider(cell);
                }
            }
        }
        drop(consider);
        cells.sort_unstable_by_key(|cell| {
            let dx = i128::from(cell.x) - i128::from(center.x);
            let dz = i128::from(cell.z) - i128::from(center.z);
            (dx * dx + dz * dz, *cell)
        });
        Some(cells)
    }

    /// Select current cells first, then cells around a predicted camera position.
    /// Prediction changes request priority without moving the current camera.
    pub fn camera_roots_with_prefetch(
        &self,
        xz: DVec2,
        predicted: Option<DVec2>,
        load_radius: u32,
        keep_radius: u32,
        previous: &[Cell],
    ) -> Option<Vec<Cell>> {
        let mut roots = self.camera_roots(xz, load_radius, keep_radius, previous)?;
        if let Some(predicted) = predicted {
            let ahead = self.camera_roots(predicted, load_radius, load_radius, &[])?;
            let mut selected: BTreeSet<_> = roots.iter().copied().collect();
            roots.extend(ahead.into_iter().filter(|cell| selected.insert(*cell)));
        }
        Some(roots)
    }

    /// Prioritize current cells, then the predicted corridor, then retained
    /// cells outside the corridor. Long predictions use the segment query limit.
    pub fn camera_roots_with_corridor(
        &self,
        xz: DVec2,
        predicted: DVec2,
        load_radius: u32,
        keep_radius: u32,
        previous: &[Cell],
    ) -> Option<Vec<Cell>> {
        let retained_and_current = self.camera_roots(xz, load_radius, keep_radius, previous)?;
        let first = self.cell_at(xz)?;
        let last = self.cell_at(predicted)?;
        let steps = (i64::from(first.x) - i64::from(last.x)).abs() + (i64::from(first.z) - i64::from(last.z)).abs();
        if steps > 4096 {
            return None;
        }
        let start = (xz - self.origin) / self.cell_size;
        let end = (predicted - self.origin) / self.cell_size;
        let delta = end - start;
        if !delta.is_finite() {
            return None;
        }
        let radius = f64::from(load_radius);
        let margin = i64::from(load_radius) + 1;
        let bound = |x: i64| x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let low = Cell { x: bound(i64::from(first.x.min(last.x)) - margin), z: i32::MIN };
        let high = Cell { x: bound(i64::from(first.x.max(last.x)) + margin), z: i32::MAX };
        let (mut roots, retained): (Vec<_>, Vec<_>) = retained_and_current.into_iter().partition(|cell| {
            (i64::from(cell.x) - i64::from(first.x)).abs() <= i64::from(load_radius)
                && (i64::from(cell.z) - i64::from(first.z)).abs() <= i64::from(load_radius)
        });
        let mut selected: BTreeSet<_> = roots.iter().copied().collect();
        let mut ahead = Vec::new();
        for (&cell, _) in self.cells.range(low..=high) {
            if selected.contains(&cell) {
                continue;
            }
            let low = DVec2::new(f64::from(cell.x), f64::from(cell.z)) - DVec2::splat(radius);
            let high = low + DVec2::splat(1. + 2. * radius);
            let mut enter: f64 = 0.;
            let mut exit: f64 = 1.;
            for axis in 0..2 {
                if delta[axis] == 0. {
                    if start[axis] < low[axis] || start[axis] > high[axis] {
                        exit = -1.;
                        break;
                    }
                } else {
                    let a = (low[axis] - start[axis]) / delta[axis];
                    let b = (high[axis] - start[axis]) / delta[axis];
                    enter = enter.max(a.min(b));
                    exit = exit.min(a.max(b));
                }
            }
            if enter <= exit && selected.insert(cell) {
                ahead.push((enter, cell));
            }
        }
        ahead.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        roots.extend(ahead.into_iter().map(|(_, cell)| cell));
        roots.extend(retained.into_iter().filter(|cell| selected.insert(*cell)));
        Some(roots)
    }

    /// Traverse roots in caller priority order, followed by their dependencies.
    pub fn prioritized_cells(&self, roots: &[Cell]) -> Option<Vec<Cell>> {
        let mut pending = VecDeque::new();
        let mut visited = BTreeSet::new();
        for &root in roots {
            self.cells.get(&root)?;
            if visited.insert(root) {
                pending.push_back(root);
            }
        }
        let mut result = Vec::new();
        while let Some(cell) = pending.pop_front() {
            result.push(cell);
            for &dependency in &self.cells.get(&cell)?.dependencies {
                if visited.insert(dependency) {
                    pending.push_back(dependency);
                }
            }
        }
        Some(result)
    }

    /// Return the transitive set of required cells in stable coordinate order.
    pub fn required_cells(&self, roots: &[Cell]) -> Option<Vec<Cell>> {
        let mut pending = VecDeque::new();
        let mut visited = BTreeSet::new();
        for &root in roots {
            self.cells.get(&root)?;
            if visited.insert(root) {
                pending.push_back(root);
            }
        }
        while let Some(cell) = pending.pop_front() {
            for &dependency in &self.cells.get(&cell)?.dependencies {
                if visited.insert(dependency) {
                    pending.push_back(dependency);
                }
            }
        }
        Some(visited.into_iter().collect())
    }

    /// Whether a segment crosses or depends on a changed cell. Unknown cells
    /// and segments exceeding the traversal limit return None.
    pub fn segment_depends_on_any(&self, start: DVec2, end: DVec2, changed: &BTreeSet<Cell>) -> Option<bool> {
        let cells = self.required_cells(&self.segment_cells(start, end)?)?;
        Some(cells.iter().any(|cell| changed.contains(cell)))
    }

    /// Encode a canonical little-endian GWP1 manifest.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for value in [self.origin.x, self.origin.y, self.cell_size] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());
        for (cell, manifest) in &self.cells {
            write_cell(&mut out, *cell);
            out.extend_from_slice(&(manifest.dependencies.len() as u32).to_le_bytes());
            out.extend_from_slice(&(manifest.assets.len() as u32).to_le_bytes());
            for dep in &manifest.dependencies {
                write_cell(&mut out, *dep);
            }
            for name in &manifest.assets {
                out.push(name.len() as u8);
                out.extend_from_slice(name.as_bytes());
            }
            if out.len() > MAX_BYTES {
                return None;
            }
        }
        Some(out)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > MAX_BYTES {
            return None;
        }
        let mut reader = Reader(bytes);
        if reader.take(4)? != MAGIC {
            return None;
        }
        let origin = DVec2::new(reader.f64()?, reader.f64()?);
        let size = reader.f64()?;
        let count = reader.u32()? as usize;
        if count > MAX_CELLS || count > reader.0.len() / 16 {
            return None;
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(count).ok()?;
        let mut total_items = 0usize;
        for _ in 0..count {
            let cell = reader.cell()?;
            let deps = reader.u32()? as usize;
            let assets = reader.u32()? as usize;
            if deps > MAX_ITEMS || assets > MAX_ITEMS {
                return None;
            }
            total_items = total_items.checked_add(deps)?.checked_add(assets)?;
            if total_items > MAX_TOTAL_ITEMS {
                return None;
            }
            let mut dependencies = Vec::new();
            dependencies.try_reserve_exact(deps).ok()?;
            for _ in 0..deps {
                dependencies.push(reader.cell()?);
            }
            let mut names = Vec::new();
            names.try_reserve_exact(assets).ok()?;
            for _ in 0..assets {
                let len = usize::from(*reader.take(1)?.first()?);
                let name = std::str::from_utf8(reader.take(len)?).ok()?;
                if !valid_name(name) {
                    return None;
                }
                let mut owned = String::new();
                owned.try_reserve_exact(name.len()).ok()?;
                owned.push_str(name);
                names.push(owned);
            }
            entries.push((cell, CellManifest { dependencies, assets: names }));
        }
        if !reader.0.is_empty() {
            return None;
        }
        Self::new(origin, size, entries)
    }
}

fn write_cell(out: &mut Vec<u8>, cell: Cell) {
    out.extend_from_slice(&cell.x.to_le_bytes());
    out.extend_from_slice(&cell.z.to_le_bytes());
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn cell(&mut self) -> Option<Cell> {
        Some(Cell {
            x: i32::from_le_bytes(self.take(4)?.try_into().ok()?),
            z: i32::from_le_bytes(self.take(4)?.try_into().ok()?),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn segment_cells_cover_corners_and_reverse() {
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![]).unwrap();
        let forward = partition.segment_cells(DVec2::new(1., 1.), DVec2::new(19., 19.)).unwrap();
        let reverse = partition.segment_cells(DVec2::new(19., 19.), DVec2::new(1., 1.)).unwrap();
        let expected =
            BTreeSet::from([Cell { x: 0, z: 0 }, Cell { x: 1, z: 0 }, Cell { x: 0, z: 1 }, Cell { x: 1, z: 1 }]);
        assert_eq!(forward.into_iter().collect::<BTreeSet<_>>(), expected);
        assert_eq!(reverse.into_iter().collect::<BTreeSet<_>>(), expected);
        assert!(partition.segment_cells(DVec2::ZERO, DVec2::new(50_000., 0.)).is_none());
    }
    #[test]
    fn roundtrip_cycles_and_negative_coordinates() {
        let a = Cell { x: -1, z: 0 };
        let b = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            64.,
            vec![
                (b, CellManifest { dependencies: vec![a], assets: vec!["mesh_b".into()] }),
                (a, CellManifest { dependencies: vec![b], assets: vec!["mesh_a".into()] }),
            ],
        )
        .unwrap();
        assert_eq!(partition.cell_at(DVec2::new(-0.01, 0.)), Some(a));
        assert_eq!(partition.cell_at(DVec2::new(64., 0.)), Some(Cell { x: 1, z: 0 }));
        assert_eq!(partition.required_cells(&[a]).unwrap(), vec![a, b]);
        let bytes = partition.encode().unwrap();
        let decoded = WorldPartition::decode(&bytes).unwrap();
        assert_eq!(decoded.encode().unwrap(), bytes);
        for n in 0..bytes.len() {
            assert!(WorldPartition::decode(&bytes[..n]).is_none());
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(WorldPartition::decode(&trailing).is_none());
    }
    #[test]
    fn camera_roots_hysteresis_and_priority() {
        let cell = |x| Cell { x, z: 0 };
        let partition =
            WorldPartition::new(DVec2::ZERO, 10., (-3..=3).map(|x| (cell(x), CellManifest::default())).collect())
                .unwrap();
        let first = partition.camera_roots(DVec2::new(-0.1, 0.), 1, 2, &[]).unwrap();
        assert_eq!(first, vec![cell(-1), cell(-2), cell(0)]);
        let second = partition.camera_roots(DVec2::new(10., 0.), 1, 2, &first).unwrap();
        assert_eq!(second, vec![cell(1), cell(0), cell(2), cell(-1)]);
        assert!(partition.camera_roots(DVec2::ZERO, 2, 1, &[]).is_none());
        assert!(partition.camera_roots(DVec2::splat(f64::NAN), 1, 2, &[]).is_none());
        assert_eq!(partition.prioritized_cells(&[cell(2), cell(0), cell(2)]).unwrap(), vec![cell(2), cell(0)]);
    }

    #[test]
    fn corridor_prefetch_includes_intermediate_cells_in_travel_order() {
        let cell = |x, z| Cell { x, z };
        let entries = (-2..=6).flat_map(|x| (-2..=2).map(move |z| (cell(x, z), CellManifest::default()))).collect();
        let partition = WorldPartition::new(DVec2::ZERO, 10., entries).unwrap();
        let roots = partition.camera_roots_with_corridor(DVec2::new(1., 1.), DVec2::new(51., 1.), 0, 1, &[]).unwrap();
        assert_eq!(roots, (0..=5).map(|x| cell(x, 0)).collect::<Vec<_>>());
        assert!(partition.camera_roots_with_corridor(DVec2::ZERO, DVec2::NAN, 0, 1, &[]).is_none());
        assert!(partition.camera_roots_with_corridor(DVec2::ZERO, DVec2::new(50_000., 0.), 0, 1, &[]).is_none());
        let retained = [cell(-1, 0), cell(1, 0)];
        let roots =
            partition.camera_roots_with_corridor(DVec2::new(1., 1.), DVec2::new(31., 1.), 0, 2, &retained).unwrap();
        assert_eq!(roots, vec![cell(0, 0), cell(1, 0), cell(2, 0), cell(3, 0), cell(-1, 0)]);
    }

    #[test]
    fn rejects_invalid_manifests() {
        let a = Cell { x: 0, z: 0 };
        let b = Cell { x: 1, z: 0 };
        let make = |m| WorldPartition::new(DVec2::ZERO, 1., vec![(a, m)]);
        assert!(make(CellManifest { dependencies: vec![b], assets: vec![] }).is_none());
        assert!(make(CellManifest { dependencies: vec![a], assets: vec![] }).is_none());
        assert!(make(CellManifest { dependencies: vec![], assets: vec!["../bad".into()] }).is_none());
        assert!(make(CellManifest { dependencies: vec![], assets: vec!["a".into(), "a".into()] }).is_none());
        assert!(WorldPartition::new(DVec2::ZERO, f64::NAN, vec![]).is_none());
    }
}
