//! Incremental update planning for square terrain clipmap windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    min: [i64; 2],
    side: u32,
}

/// A half-open rectangle in world sample coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpdateRect {
    pub min: [i64; 2],
    pub max: [i64; 2],
}

impl Window {
    pub fn new(min: [i64; 2], side: u32) -> Option<Self> {
        if side == 0 {
            return None;
        }
        min[0].checked_add(i64::from(side))?;
        min[1].checked_add(i64::from(side))?;
        Some(Self { min, side })
    }

    pub fn bounds(self) -> UpdateRect {
        let side = i64::from(self.side);
        UpdateRect { min: self.min, max: [self.min[0] + side, self.min[1] + side] }
    }

    /// Rectangles covering the new window outside the previous one.
    /// Rectangles do not overlap. A size change requests a full refresh.
    pub fn updates_since(self, previous: Option<Self>) -> Vec<UpdateRect> {
        let new = self.bounds();
        let Some(old) = previous.filter(|old| old.side == self.side).map(Self::bounds) else {
            return vec![new];
        };
        let lo = [new.min[0].max(old.min[0]), new.min[1].max(old.min[1])];
        let hi = [new.max[0].min(old.max[0]), new.max[1].min(old.max[1])];
        if lo[0] >= hi[0] || lo[1] >= hi[1] {
            return vec![new];
        }
        let mut result = Vec::with_capacity(4);
        let mut add = |min: [i64; 2], max: [i64; 2]| {
            if min[0] < max[0] && min[1] < max[1] {
                result.push(UpdateRect { min, max });
            }
        };
        add(new.min, [lo[0], new.max[1]]);
        add([hi[0], new.min[1]], new.max);
        add([lo[0], new.min[1]], [hi[0], lo[1]]);
        add([lo[0], hi[1]], [hi[0], new.max[1]]);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn points(rect: UpdateRect) -> HashSet<(i64, i64)> {
        (rect.min[0]..rect.max[0]).flat_map(|x| (rect.min[1]..rect.max[1]).map(move |z| (x, z))).collect()
    }

    #[test]
    fn updates_cover_exactly_new_samples_without_overlap() {
        let old = Window::new([-2, -2], 5).unwrap();
        for x in -9..=9 {
            for z in -9..=9 {
                let new = Window::new([x, z], 5).unwrap();
                let expected: HashSet<_> = points(new.bounds()).difference(&points(old.bounds())).copied().collect();
                let mut actual = HashSet::new();
                for rect in new.updates_since(Some(old)) {
                    for point in points(rect) {
                        assert!(actual.insert(point));
                    }
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn handles_resize_initialization_and_overflow() {
        let window = Window::new([i64::MIN, i64::MAX - 4], 4).unwrap();
        assert!(window.updates_since(Some(window)).is_empty());
        assert_eq!(window.updates_since(None), vec![window.bounds()]);
        assert_eq!(window.updates_since(Window::new([0, 0], 2)), vec![window.bounds()]);
        assert!(Window::new([i64::MAX, 0], 1).is_none());
        assert!(Window::new([0, 0], 0).is_none());
    }
}

#[derive(Debug, Clone)]
pub struct LevelUpdate {
    /// World sample distance between adjacent level samples.
    pub spacing: i64,
    /// Window and update rectangles use coordinates in this level's grid.
    pub window: Window,
    pub updates: Vec<UpdateRect>,
}

/// Plan aligned clipmap levels around an integer world-sample camera position.
/// Pass the previously committed windows in level order. The caller should
/// commit the new windows only after the corresponding uploads succeed.
pub fn plan_levels(camera: [i64; 2], side: u32, levels: u32, previous: &[Window]) -> Option<Vec<LevelUpdate>> {
    if side == 0 || !(1..=16).contains(&levels) {
        return None;
    }
    let mut result = Vec::new();
    result.try_reserve_exact(levels as usize).ok()?;
    for level in 0..levels {
        let spacing = 1i64 << level;
        let half = i64::from(side / 2);
        let min = [camera[0].div_euclid(spacing).checked_sub(half)?, camera[1].div_euclid(spacing).checked_sub(half)?];
        let window = Window::new(min, side)?;
        let updates = window.updates_since(previous.get(level as usize).copied());
        result.push(LevelUpdate { spacing, window, updates });
    }
    Some(result)
}

#[cfg(test)]
mod level_tests {
    use super::*;

    #[test]
    fn levels_snap_negative_coordinates_and_only_update_when_needed() {
        let first = plan_levels([-1, -1], 5, 3, &[]).unwrap();
        assert_eq!(first.iter().map(|l| l.spacing).collect::<Vec<_>>(), [1, 2, 4]);
        assert!(first.iter().all(|l| l.updates.len() == 1));
        let previous: Vec<_> = first.iter().map(|l| l.window).collect();
        let moved = plan_levels([0, -1], 5, 3, &previous).unwrap();
        assert!(moved.iter().all(|l| !l.updates.is_empty()));
        let previous: Vec<_> = moved.iter().map(|l| l.window).collect();
        let moved_again = plan_levels([1, -1], 5, 3, &previous).unwrap();
        assert!(!moved_again[0].updates.is_empty());
        assert!(moved_again[1].updates.is_empty());
        assert!(moved_again[2].updates.is_empty());
    }

    #[test]
    fn rejects_invalid_level_counts_and_coordinate_overflow() {
        assert!(plan_levels([0, 0], 0, 1, &[]).is_none());
        assert!(plan_levels([0, 0], 4, 17, &[]).is_none());
        assert!(plan_levels([i64::MIN, 0], 4, 1, &[]).is_none());
    }
}
