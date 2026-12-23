//! Distance-based water mesh resolution with hysteresis.
use glam::DVec2;

#[derive(Debug, Clone)]
pub struct WaterLod {
    /// Near to far grid cells along each axis.
    cells: Vec<[u32; 2]>,
    /// Distance at which the next level becomes active.
    distances: Vec<f64>,
    hysteresis: f64,
}

impl WaterLod {
    pub fn new(cells: Vec<[u32; 2]>, distances: Vec<f64>, hysteresis: f64) -> Option<Self> {
        if cells.is_empty()
            || cells.len() > 16
            || distances.len() + 1 != cells.len()
            || !hysteresis.is_finite()
            || !(0. ..0.5).contains(&hysteresis)
            || distances.iter().any(|d| !d.is_finite() || *d <= 0.)
            || distances.windows(2).any(|d| d[0] >= d[1])
            || cells.iter().any(|&[x, z]| {
                x == 0 || z == 0 || (u64::from(x) + 1).checked_mul(u64::from(z) + 1).is_none_or(|n| n > 1_000_000)
            })
        {
            return None;
        }
        Some(Self { cells, distances, hysteresis })
    }

    /// Select using horizontal distance to the nearest point of the water body.
    pub fn select(&self, camera: DVec2, min: DVec2, max: DVec2, previous: Option<usize>) -> Option<usize> {
        if !camera.is_finite()
            || !min.is_finite()
            || !max.is_finite()
            || min.x >= max.x
            || min.y >= max.y
            || previous.is_some_and(|i| i >= self.cells.len())
        {
            return None;
        }
        let distance = camera.distance(camera.clamp(min, max));
        if !distance.is_finite() {
            return None;
        }
        let mut level = previous.unwrap_or_else(|| self.distances.partition_point(|&d| distance >= d));
        while level < self.distances.len() && distance >= self.distances[level] * (1. + self.hysteresis) {
            level += 1;
        }
        while level > 0 && distance < self.distances[level - 1] * (1. - self.hysteresis) {
            level -= 1;
        }
        Some(level)
    }

    pub fn cells(&self, level: usize) -> Option<[u32; 2]> {
        self.cells.get(level).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prevents_threshold_chatter_and_handles_jumps() {
        let lod = WaterLod::new(vec![[64, 64], [32, 32], [8, 8]], vec![10., 30.], 0.1).unwrap();
        let select = |x, prev| lod.select(DVec2::new(x, 0.), DVec2::ZERO, DVec2::ONE, prev).unwrap();
        assert_eq!(select(10.5, Some(0)), 0);
        assert_eq!(select(12.1, Some(0)), 1);
        assert_eq!(select(10., Some(1)), 1);
        assert_eq!(select(9.9, Some(1)), 0);
        assert_eq!(select(100., Some(0)), 2);
        assert_eq!(lod.cells(2), Some([8, 8]));
        assert!(lod.select(DVec2::NAN, DVec2::ZERO, DVec2::ONE, None).is_none());
    }

    #[test]
    fn validates_levels() {
        assert!(WaterLod::new(vec![[u32::MAX, u32::MAX]], vec![], 0.).is_none());
        assert!(WaterLod::new(vec![[0, 1]], vec![], 0.).is_none());
        assert!(WaterLod::new(vec![[1, 1]; 3], vec![5., 4.], 0.).is_none());
        assert!(WaterLod::new(vec![[1, 1]], vec![], f64::NAN).is_none());
    }
}
