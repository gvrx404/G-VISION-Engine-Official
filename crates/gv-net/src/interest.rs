//! Spatial interest queries for large worlds, using world-space XZ coordinates.
use glam::DVec2;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

#[derive(Clone, Copy, Debug)]
struct Candidate {
    distance: f64,
    id: u64,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance.total_cmp(&other.distance).then_with(|| self.id.cmp(&other.id))
    }
}

/// Reusable storage for per-client interest queries.
#[derive(Default)]
pub struct InterestScratch {
    nearest: BinaryHeap<Candidate>,
}

/// Per-client changes to the replicated entity set.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct VisibilityChanges {
    pub entered: Vec<u64>,
    pub left: Vec<u64>,
}

/// Per-client visibility history used with spatial hysteresis.
#[derive(Default)]
pub struct ClientVisibility {
    visible: std::collections::BTreeSet<u64>,
    scratch: InterestScratch,
    nearest: Vec<u64>,
}

impl ClientVisibility {
    pub fn visible(&self) -> &std::collections::BTreeSet<u64> {
        &self.visible
    }

    /// Update visibility atomically. Invalid query parameters preserve the
    /// previous set. Changes are sorted by ID for deterministic replication.
    pub fn update(
        &mut self,
        grid: &InterestGrid,
        center: DVec2,
        enter_radius: f64,
        exit_radius: f64,
        limit: usize,
    ) -> Option<VisibilityChanges> {
        grid.query_hysteresis_into(
            center,
            enter_radius,
            exit_radius,
            &self.visible,
            limit,
            &mut self.nearest,
            &mut self.scratch,
        )?;
        let next: std::collections::BTreeSet<_> = self.nearest.iter().copied().collect();
        let changes = VisibilityChanges {
            entered: next.difference(&self.visible).copied().collect(),
            left: self.visible.difference(&next).copied().collect(),
        };
        self.visible = next;
        Some(changes)
    }

    /// Clear history on disconnect or session reset.
    pub fn reset(&mut self) {
        self.visible.clear();
        self.nearest.clear();
        self.scratch.nearest.clear();
    }
}

/// Changes produced by replacing the authoritative entity positions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct InterestChanges {
    pub inserted: usize,
    pub moved: usize,
    pub removed: usize,
    pub unchanged: usize,
}

/// Incremental spatial index for selecting replicated entities per client.
pub struct InterestGrid {
    cell_size: f64,
    locations: BTreeMap<u64, (i32, i32)>,
    cells: BTreeMap<(i32, i32), BTreeMap<u64, DVec2>>,
}

impl InterestGrid {
    pub fn new(cell_size: f64) -> Option<Self> {
        (cell_size.is_finite() && cell_size > 0.).then(|| Self {
            cell_size,
            locations: BTreeMap::new(),
            cells: BTreeMap::new(),
        })
    }

    fn cell(&self, position: DVec2) -> Option<(i32, i32)> {
        let cell = (position / self.cell_size).floor();
        if !cell.is_finite() || cell.min_element() < f64::from(i32::MIN) || cell.max_element() > f64::from(i32::MAX) {
            return None;
        }
        Some((cell.x as i32, cell.y as i32))
    }

    /// Synchronize a complete authoritative position set. Duplicate IDs or
    /// invalid positions reject the entire update, preserving the old index.
    pub fn sync_positions(&mut self, positions: impl IntoIterator<Item = (u64, DVec2)>) -> Option<InterestChanges> {
        let mut staged = BTreeMap::new();
        for (id, position) in positions {
            self.cell(position)?;
            if staged.insert(id, position).is_some() {
                return None;
            }
        }
        let removed: Vec<_> = self.locations.keys().copied().filter(|id| !staged.contains_key(id)).collect();
        let mut changes = InterestChanges { removed: removed.len(), ..Default::default() };
        for id in removed {
            self.remove(id);
        }
        for (id, position) in staged {
            let old = self.locations.get(&id).and_then(|cell| self.cells.get(cell)).and_then(|cell| cell.get(&id));
            match old {
                None => changes.inserted += 1,
                Some(&previous) if previous == position => {
                    changes.unchanged += 1;
                    continue;
                }
                Some(_) => changes.moved += 1,
            }
            self.update(id, position);
        }
        Some(changes)
    }

    /// Insert or move an entity. Invalid positions leave the index unchanged.
    pub fn update(&mut self, id: u64, position: DVec2) -> bool {
        let Some(cell) = self.cell(position) else { return false };
        if self.locations.get(&id).is_some_and(|old| *old != cell) {
            self.remove(id);
        }
        self.locations.insert(id, cell);
        self.cells.entry(cell).or_default().insert(id, position);
        true
    }

    pub fn remove(&mut self, id: u64) -> bool {
        let Some(cell) = self.locations.remove(&id) else { return false };
        if let Some(entries) = self.cells.get_mut(&cell) {
            entries.remove(&id);
            if entries.is_empty() {
                self.cells.remove(&cell);
            }
        }
        true
    }

    /// Return nearest entities within radius, with ID as the tie breaker.
    /// The heap retains at most limit entries, even for very large queries.
    pub fn query(&self, center: DVec2, radius: f64, limit: usize) -> Option<Vec<u64>> {
        self.query_filtered(center, radius, limit, |_, _| true)
    }

    /// Write the nearest IDs into reusable storage, ordered by distance and ID.
    /// Invalid input clears the output.
    pub fn query_into(
        &self,
        center: DVec2,
        radius: f64,
        limit: usize,
        output: &mut Vec<u64>,
        scratch: &mut InterestScratch,
    ) -> Option<()> {
        self.query_filtered_into(center, radius, limit, |_, _| true, output, scratch)
    }

    /// Reuse query storage while retaining previously visible entities in the outer band.
    #[allow(clippy::too_many_arguments)]
    pub fn query_hysteresis_into(
        &self,
        center: DVec2,
        enter_radius: f64,
        exit_radius: f64,
        previous: &std::collections::BTreeSet<u64>,
        limit: usize,
        output: &mut Vec<u64>,
        scratch: &mut InterestScratch,
    ) -> Option<()> {
        output.clear();
        scratch.nearest.clear();
        if !enter_radius.is_finite() || enter_radius < 0. || exit_radius < enter_radius {
            return None;
        }
        self.query_filtered_into(
            center,
            exit_radius,
            limit,
            |id, distance| distance <= enter_radius || previous.contains(&id),
            output,
            scratch,
        )
    }

    /// Keep previously visible entities within the larger exit radius.
    /// The nearest entities still win when the result exceeds the budget.
    pub fn query_hysteresis(
        &self,
        center: DVec2,
        enter_radius: f64,
        exit_radius: f64,
        previous: &std::collections::BTreeSet<u64>,
        limit: usize,
    ) -> Option<Vec<u64>> {
        if !enter_radius.is_finite() || enter_radius < 0. || exit_radius < enter_radius {
            return None;
        }
        self.query_filtered(center, exit_radius, limit, |id, distance| {
            distance <= enter_radius || previous.contains(&id)
        })
    }

    fn query_filtered(
        &self,
        center: DVec2,
        radius: f64,
        limit: usize,
        include: impl FnMut(u64, f64) -> bool,
    ) -> Option<Vec<u64>> {
        let mut output = Vec::new();
        self.query_filtered_into(center, radius, limit, include, &mut output, &mut InterestScratch::default())?;
        Some(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn query_filtered_into(
        &self,
        center: DVec2,
        radius: f64,
        limit: usize,
        mut include: impl FnMut(u64, f64) -> bool,
        output: &mut Vec<u64>,
        scratch: &mut InterestScratch,
    ) -> Option<()> {
        output.clear();
        scratch.nearest.clear();
        if !center.is_finite() || !radius.is_finite() || radius < 0. {
            return None;
        }
        if limit == 0 {
            return Some(());
        }
        let nearest = &mut scratch.nearest;
        // Restrict the tree scan to the query's X range and filter Z cells.
        // Float-to-integer casts saturate at the representable grid boundary.
        let min = ((center - DVec2::splat(radius)) / self.cell_size).floor();
        let max = ((center + DVec2::splat(radius)) / self.cell_size).floor();
        let min_x = min.x as i32;
        let max_x = max.x as i32;
        let min_z = min.y as i32;
        let max_z = max.y as i32;
        for (&(_, z), entries) in self.cells.range((min_x, i32::MIN)..=(max_x, i32::MAX)) {
            if z < min_z || z > max_z {
                continue;
            }
            for (&id, &position) in entries {
                let distance = (position.x - center.x).hypot(position.y - center.y);
                if distance > radius || !include(id, distance) {
                    continue;
                }
                let candidate = Candidate { distance, id };
                if nearest.len() < limit {
                    nearest.push(candidate);
                } else if nearest.peek().is_some_and(|worst| candidate < *worst) {
                    nearest.pop();
                    nearest.push(candidate);
                }
            }
        }
        output.resize(nearest.len(), 0);
        for id in output.iter_mut().rev() {
            *id = nearest.pop().expect("heap length").id;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn authoritative_sync_is_atomic_and_removes_departed_entities() {
        let mut grid = InterestGrid::new(10.).unwrap();
        assert_eq!(grid.sync_positions([(1, DVec2::ZERO), (2, DVec2::X)]).unwrap().inserted, 2);
        assert!(grid.sync_positions([(1, DVec2::X), (1, DVec2::ZERO)]).is_none());
        assert!(grid.sync_positions([(3, DVec2::splat(f64::NAN))]).is_none());
        assert_eq!(grid.query(DVec2::ZERO, 5., 10).unwrap(), [1, 2]);
        let changes = grid.sync_positions([(1, DVec2::splat(20.)), (3, DVec2::ZERO)]).unwrap();
        assert_eq!(changes, InterestChanges { inserted: 1, moved: 1, removed: 1, unchanged: 0 });
        assert_eq!(grid.query(DVec2::ZERO, 5., 10).unwrap(), [3]);
        assert_eq!(grid.sync_positions([(3, DVec2::ZERO), (1, DVec2::splat(20.))]).unwrap().unchanged, 2);
    }

    #[test]
    fn reusable_queries_match_allocating_queries_and_clear_on_error() {
        let mut grid = InterestGrid::new(2.).unwrap();
        for id in 0..30 {
            grid.update(id, DVec2::new(id as f64 - 15., (id % 3) as f64));
        }
        let mut scratch = InterestScratch::default();
        let mut output = Vec::new();
        let previous = std::collections::BTreeSet::from([2, 14, 20]);
        for limit in [0, 1, 8, 100] {
            grid.query_into(DVec2::ZERO, 10., limit, &mut output, &mut scratch).unwrap();
            assert_eq!(output, grid.query(DVec2::ZERO, 10., limit).unwrap());
            grid.query_hysteresis_into(DVec2::ZERO, 5., 12., &previous, limit, &mut output, &mut scratch).unwrap();
            assert_eq!(output, grid.query_hysteresis(DVec2::ZERO, 5., 12., &previous, limit).unwrap());
        }
        assert!(grid.query_into(DVec2::NAN, 1., 2, &mut output, &mut scratch).is_none());
        assert!(output.is_empty());
    }

    #[test]
    fn hysteresis_keeps_previous_entities_in_the_outer_band() {
        let mut grid = InterestGrid::new(5.).unwrap();
        grid.update(1, DVec2::new(6., 0.));
        grid.update(2, DVec2::new(7., 0.));
        grid.update(3, DVec2::new(4., 0.));
        let previous = std::collections::BTreeSet::from([1, 4]);
        assert_eq!(grid.query_hysteresis(DVec2::ZERO, 5., 8., &previous, 8).unwrap(), [3, 1]);
        assert!(grid.query_hysteresis(DVec2::ZERO, 8., 5., &previous, 8).is_none());
    }

    #[test]
    fn updates_removes_and_limits_nearest_entities() {
        let mut grid = InterestGrid::new(10.).unwrap();
        assert!(grid.update(3, DVec2::new(1., 0.)));
        assert!(grid.update(2, DVec2::new(-1., 0.)));
        assert!(grid.update(1, DVec2::new(20., 0.)));
        assert_eq!(grid.query(DVec2::ZERO, 2., 1).unwrap(), [2]);
        assert!(grid.update(1, DVec2::ZERO));
        assert!(!grid.update(1, DVec2::NAN));
        assert_eq!(grid.query(DVec2::ZERO, 1., 3).unwrap(), [1, 2, 3]);
        assert!(grid.remove(2));
        assert!(!grid.remove(2));
        assert!(grid.query(DVec2::ZERO, f64::NAN, 1).is_none());
    }
}

#[cfg(test)]
mod visibility_tests {
    use super::*;

    #[test]
    fn visibility_reports_entry_exit_and_preserves_state_on_invalid_query() {
        let mut grid = InterestGrid::new(5.).unwrap();
        grid.update(1, DVec2::new(2., 0.));
        grid.update(2, DVec2::new(7., 0.));
        let mut client = ClientVisibility::default();
        assert_eq!(
            client.update(&grid, DVec2::ZERO, 3., 8., 10).unwrap(),
            VisibilityChanges { entered: vec![1], left: vec![] }
        );
        grid.update(1, DVec2::new(6., 0.));
        assert!(client.update(&grid, DVec2::ZERO, f64::NAN, 8., 10).is_none());
        assert_eq!(client.update(&grid, DVec2::ZERO, 3., 8., 10).unwrap(), VisibilityChanges::default());
        grid.remove(1);
        grid.update(2, DVec2::new(1., 0.));
        assert_eq!(
            client.update(&grid, DVec2::ZERO, 3., 8., 10).unwrap(),
            VisibilityChanges { entered: vec![2], left: vec![1] }
        );
        client.reset();
        assert!(client.visible().is_empty());
    }
}
