//! Owned terrain allocation estimates.
use crate::TerrainRegion;
use std::mem::size_of;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionMemory {
    pub heights: usize,
    pub controls: usize,
    pub holes: usize,
}

impl RegionMemory {
    /// Heap capacity in bytes, excluding allocator overhead and the region struct.
    pub fn total(self) -> Option<usize> {
        self.heights.checked_add(self.controls)?.checked_add(self.holes)
    }
}

/// Account for allocated vector capacity, including unused capacity.
pub fn region_memory(region: &TerrainRegion) -> Option<RegionMemory> {
    Some(RegionMemory {
        heights: region.heights.capacity().checked_mul(size_of::<f32>())?,
        controls: region.control.capacity().checked_mul(size_of::<[u8; 4]>())?,
        holes: region.holes.capacity().checked_mul(size_of::<bool>())?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn counts_capacity_after_growth_and_clear() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(2));
        region.heights.reserve(100);
        region.control.clear();
        let memory = region_memory(&region).unwrap();
        assert!(memory.heights >= 104 * 4);
        assert!(memory.controls >= 4 * 4);
        assert_eq!(memory.holes, region.holes.capacity());
        assert_eq!(memory.total(), Some(memory.heights + memory.controls + memory.holes));
        assert!(RegionMemory { heights: usize::MAX, controls: 1, holes: 0 }.total().is_none());
    }
}
