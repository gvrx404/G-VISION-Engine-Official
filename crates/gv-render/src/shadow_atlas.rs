//! Stable, transactional allocation of local-light shadow tiles.
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointFace {
    PositiveX,
    NegativeX,
    PositiveY,
    NegativeY,
    PositiveZ,
    NegativeZ,
}

impl PointFace {
    pub const ALL: [Self; 6] =
        [Self::PositiveX, Self::NegativeX, Self::PositiveY, Self::NegativeY, Self::PositiveZ, Self::NegativeZ];

    /// Select the face containing a direction from the light.
    pub fn from_direction(direction: Vec3) -> Option<Self> {
        if !direction.is_finite() || direction.length_squared() == 0. {
            return None;
        }
        let a = direction.abs();
        Some(if a.x >= a.y && a.x >= a.z {
            if direction.x >= 0. {
                Self::PositiveX
            } else {
                Self::NegativeX
            }
        } else if a.y >= a.z {
            if direction.y >= 0. {
                Self::PositiveY
            } else {
                Self::NegativeY
            }
        } else if direction.z >= 0. {
            Self::PositiveZ
        } else {
            Self::NegativeZ
        })
    }

    fn basis(self) -> (Vec3, Vec3) {
        match self {
            Self::PositiveX => (Vec3::X, -Vec3::Y),
            Self::NegativeX => (-Vec3::X, -Vec3::Y),
            Self::PositiveY => (Vec3::Y, Vec3::Z),
            Self::NegativeY => (-Vec3::Y, -Vec3::Z),
            Self::PositiveZ => (Vec3::Z, -Vec3::Y),
            Self::NegativeZ => (-Vec3::Z, -Vec3::Y),
        }
    }
}

pub fn point_shadow_matrices(position: Vec3, near: f32, far: f32) -> Result<[Mat4; 6], AtlasError> {
    if !position.is_finite() || !near.is_finite() || !far.is_finite() || near <= 0. || far <= near {
        return Err(AtlasError::InvalidRequest);
    }
    let projection = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1., near, far);
    let matrices = PointFace::ALL.map(|face| {
        let (direction, up) = face.basis();
        projection * Mat4::look_to_rh(position, direction, up)
    });
    if matrices.iter().any(|m| !m.is_finite()) {
        return Err(AtlasError::InvalidRequest);
    }
    Ok(matrices)
}

pub fn spot_shadow_matrix(
    position: Vec3,
    direction: Vec3,
    outer_angle: f32,
    near: f32,
    far: f32,
) -> Result<Mat4, AtlasError> {
    if !position.is_finite()
        || !direction.is_finite()
        || direction.length_squared() < 0.000001
        || !direction.length_squared().is_finite()
        || !outer_angle.is_finite()
        || !(0. ..std::f32::consts::FRAC_PI_2).contains(&outer_angle)
        || outer_angle == 0.
        || !near.is_finite()
        || !far.is_finite()
        || near <= 0.
        || far <= near
    {
        return Err(AtlasError::InvalidRequest);
    }
    let direction = direction.normalize();
    let up = if direction.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
    let matrix = Mat4::perspective_rh(outer_angle * 2., 1., near, far) * Mat4::look_to_rh(position, direction, up);
    if !matrix.is_finite() {
        return Err(AtlasError::InvalidRequest);
    }
    Ok(matrix)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalShadowKind {
    Spot,
    Point,
}

impl LocalShadowKind {
    fn faces(self) -> usize {
        match self {
            Self::Spot => 1,
            Self::Point => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowRequest {
    pub light_id: u64,
    pub kind: LocalShadowKind,
    /// Total tile size, including the guard band. Must be a power of two.
    pub tile_size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowTile {
    pub x: u32,
    pub y: u32,
    pub size: u32,
    pub guard: u32,
}

impl ShadowTile {
    /// Pixel rectangle available for rendering, excluding the guard band.
    pub fn interior(self) -> [u32; 4] {
        [self.x + self.guard, self.y + self.guard, self.size - 2 * self.guard, self.size - 2 * self.guard]
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum AtlasError {
    InvalidConfig,
    InvalidRequest,
    DuplicateLight,
    Full,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct AtlasChanges {
    pub allocated: Vec<u64>,
    pub released: Vec<u64>,
}

#[derive(Clone)]
pub struct ShadowAtlas {
    size: u32,
    min_tile: u32,
    guard: u32,
    occupied: Vec<bool>,
    allocations: BTreeMap<u64, (ShadowRequest, Vec<ShadowTile>)>,
}

impl ShadowAtlas {
    pub fn new(size: u32, min_tile: u32, guard: u32) -> Result<Self, AtlasError> {
        if !size.is_power_of_two()
            || !min_tile.is_power_of_two()
            || min_tile > size
            || size > 16384
            || guard.checked_mul(2).is_none_or(|g| g >= min_tile)
        {
            return Err(AtlasError::InvalidConfig);
        }
        let cells = (size / min_tile) as usize;
        let count = cells.checked_mul(cells).filter(|&n| n <= 1_048_576).ok_or(AtlasError::InvalidConfig)?;
        Ok(Self { size, min_tile, guard, occupied: vec![false; count], allocations: BTreeMap::new() })
    }

    pub fn size(&self) -> u32 {
        self.size
    }
    pub fn tiles(&self, light_id: u64) -> Option<&[ShadowTile]> {
        self.allocations.get(&light_id).map(|(_, tiles)| tiles.as_slice())
    }

    /// Reconcile a complete request set. Failure leaves the previous atlas unchanged.
    pub fn reconcile(&mut self, requests: &[ShadowRequest]) -> Result<AtlasChanges, AtlasError> {
        let mut ids = BTreeSet::new();
        for request in requests {
            if !ids.insert(request.light_id) {
                return Err(AtlasError::DuplicateLight);
            }
            if !request.tile_size.is_power_of_two()
                || request.tile_size < self.min_tile
                || request.tile_size > self.size
            {
                return Err(AtlasError::InvalidRequest);
            }
        }
        let requested: BTreeMap<_, _> = requests.iter().map(|&r| (r.light_id, r)).collect();
        let mut next = self.clone();
        let mut changes = AtlasChanges::default();
        let removed: Vec<_> = next
            .allocations
            .iter()
            .filter(|(id, (request, _))| requested.get(id).is_none_or(|r| r != request))
            .map(|(&id, _)| id)
            .collect();
        for id in removed {
            let (_, tiles) = next.allocations.remove(&id).unwrap();
            for tile in tiles {
                next.mark(tile, false);
            }
            changes.released.push(id);
        }
        let mut pending: Vec<_> = requested.values().copied().collect();
        pending.sort_by_key(|r| (std::cmp::Reverse(r.tile_size), r.light_id));
        for request in pending {
            let id = request.light_id;
            if next.allocations.contains_key(&id) {
                continue;
            }
            let mut tiles = Vec::with_capacity(request.kind.faces());
            for _ in 0..request.kind.faces() {
                let tile = next.find_tile(request.tile_size).ok_or(AtlasError::Full)?;
                next.mark(tile, true);
                tiles.push(tile);
            }
            next.allocations.insert(id, (request, tiles));
            changes.allocated.push(id);
        }
        *self = next;
        Ok(changes)
    }

    /// Reconcile while preserving placements when possible. If fragmentation
    /// prevents allocation, repack all lights. Moved lights appear in both
    /// released and allocated, so their shadow contents must be redrawn.
    pub fn reconcile_compact(&mut self, requests: &[ShadowRequest]) -> Result<AtlasChanges, AtlasError> {
        match self.reconcile(requests) {
            Ok(changes) => return Ok(changes),
            Err(AtlasError::Full) => {}
            Err(error) => return Err(error),
        }
        let mut next = Self::new(self.size, self.min_tile, self.guard)?;
        next.reconcile(requests)?;
        let released = self
            .allocations
            .iter()
            .filter(|(id, allocation)| next.allocations.get(id) != Some(allocation))
            .map(|(&id, _)| id)
            .collect();
        let allocated = next
            .allocations
            .iter()
            .filter(|(id, allocation)| self.allocations.get(id) != Some(allocation))
            .map(|(&id, _)| id)
            .collect();
        *self = next;
        Ok(AtlasChanges { allocated, released })
    }

    fn cells(&self) -> usize {
        (self.size / self.min_tile) as usize
    }

    fn find_tile(&self, size: u32) -> Option<ShadowTile> {
        let cells = self.cells();
        let span = (size / self.min_tile) as usize;
        for y in (0..cells).step_by(span) {
            for x in (0..cells).step_by(span) {
                if (y..y + span).all(|row| (x..x + span).all(|col| !self.occupied[row * cells + col])) {
                    return Some(ShadowTile {
                        x: x as u32 * self.min_tile,
                        y: y as u32 * self.min_tile,
                        size,
                        guard: self.guard,
                    });
                }
            }
        }
        None
    }

    fn mark(&mut self, tile: ShadowTile, occupied: bool) {
        let cells = self.cells();
        let x = (tile.x / self.min_tile) as usize;
        let y = (tile.y / self.min_tile) as usize;
        let span = (tile.size / self.min_tile) as usize;
        for row in y..y + span {
            self.occupied[row * cells + x..row * cells + x + span].fill(occupied);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_faces_project_their_axes_into_the_tile() {
        let position = Vec3::new(3., -2., 5.);
        let matrices = point_shadow_matrices(position, 0.1, 20.).unwrap();
        for (face, matrix) in PointFace::ALL.into_iter().zip(matrices) {
            let (axis, _) = face.basis();
            assert_eq!(PointFace::from_direction(axis), Some(face));
            let clip = matrix * (position + axis * 2.).extend(1.);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() < 0.00001 && ndc.y.abs() < 0.00001);
            assert!((0. ..=1.).contains(&ndc.z));
        }
        assert_eq!(PointFace::from_direction(Vec3::ZERO), None);
        assert_eq!(PointFace::from_direction(Vec3::splat(f32::NAN)), None);
        assert!(point_shadow_matrices(position, 1., 0.5).is_err());
    }

    #[test]
    fn spot_projection_rejects_invalid_inputs_and_maps_depth() {
        let matrix = spot_shadow_matrix(Vec3::ZERO, Vec3::Y, 0.5, 0.1, 10.).unwrap();
        let near = matrix * (Vec3::Y * 0.1).extend(1.);
        let far = matrix * (Vec3::Y * 10.).extend(1.);
        assert!((near.z / near.w).abs() < 0.00001);
        assert!((far.z / far.w - 1.).abs() < 0.00001);
        assert!(spot_shadow_matrix(Vec3::ZERO, Vec3::ZERO, 0.5, 0.1, 10.).is_err());
        assert!(spot_shadow_matrix(Vec3::ZERO, Vec3::Y, 1.6, 0.1, 10.).is_err());
    }

    fn request(id: u64, kind: LocalShadowKind, tile_size: u32) -> ShadowRequest {
        ShadowRequest { light_id: id, kind, tile_size }
    }

    #[test]
    fn stable_reuse_and_guarded_nonoverlapping_tiles() {
        let mut atlas = ShadowAtlas::new(1024, 64, 2).unwrap();
        let a = request(7, LocalShadowKind::Point, 128);
        let b = request(3, LocalShadowKind::Spot, 256);
        atlas.reconcile(&[a, b]).unwrap();
        let old = atlas.tiles(7).unwrap().to_vec();
        assert_eq!(old.len(), 6);
        assert_eq!(old[0].interior(), [old[0].x + 2, old[0].y + 2, 124, 124]);
        let changes = atlas.reconcile(&[b, a, request(9, LocalShadowKind::Spot, 64)]).unwrap();
        assert_eq!(changes.allocated, vec![9]);
        assert_eq!(atlas.tiles(7).unwrap(), old);
        let tiles: Vec<_> = [3, 7, 9].into_iter().flat_map(|id| atlas.tiles(id).unwrap().iter().copied()).collect();
        for (i, a) in tiles.iter().enumerate() {
            assert!(a.x + a.size <= atlas.size() && a.y + a.size <= atlas.size());
            for b in &tiles[i + 1..] {
                assert!(a.x + a.size <= b.x || b.x + b.size <= a.x || a.y + a.size <= b.y || b.y + b.size <= a.y);
            }
        }
    }

    #[test]
    fn failure_is_transactional_and_released_tiles_are_reused() {
        let mut atlas = ShadowAtlas::new(256, 64, 1).unwrap();
        let original = request(1, LocalShadowKind::Spot, 256);
        atlas.reconcile(&[original]).unwrap();
        let before = atlas.tiles(1).unwrap().to_vec();
        assert_eq!(atlas.reconcile(&[original, request(2, LocalShadowKind::Point, 128)]), Err(AtlasError::Full));
        assert_eq!(atlas.tiles(1).unwrap(), before);
        assert!(atlas.tiles(2).is_none());
        let changes = atlas.reconcile(&[request(3, LocalShadowKind::Spot, 256)]).unwrap();
        assert_eq!(changes.released, vec![1]);
        assert_eq!(atlas.tiles(3).unwrap(), before);
    }

    #[test]
    fn compact_reconcile_recovers_fragmentation_and_reports_moves() {
        let mut atlas = ShadowAtlas::new(4, 1, 0).unwrap();
        let all: Vec<_> = (0..16).map(|id| request(id, LocalShadowKind::Spot, 1)).collect();
        atlas.reconcile(&all).unwrap();
        let mut retained: Vec<_> = all.into_iter().filter(|r| ((r.light_id / 4) + (r.light_id % 4)) % 2 == 0).collect();
        atlas.reconcile(&retained).unwrap();
        retained.push(request(20, LocalShadowKind::Spot, 2));
        assert_eq!(atlas.reconcile(&retained), Err(AtlasError::Full));
        let changes = atlas.reconcile_compact(&retained).unwrap();
        assert!(changes.allocated.contains(&20));
        assert!(!changes.released.is_empty());
        assert!(changes.released.iter().all(|id| changes.allocated.contains(id)));
        assert_eq!(atlas.tiles(20).unwrap().len(), 1);
        assert_eq!(atlas.reconcile_compact(&retained).unwrap(), AtlasChanges::default());
    }

    #[test]
    fn rejects_duplicates_and_invalid_sizes() {
        assert!(ShadowAtlas::new(100, 64, 1).is_err());
        assert!(ShadowAtlas::new(256, 64, 32).is_err());
        let mut atlas = ShadowAtlas::new(256, 64, 1).unwrap();
        let a = request(1, LocalShadowKind::Spot, 64);
        assert_eq!(atlas.reconcile(&[a, a]), Err(AtlasError::DuplicateLight));
        assert_eq!(atlas.reconcile(&[request(2, LocalShadowKind::Spot, 96)]), Err(AtlasError::InvalidRequest));
        assert!(atlas.tiles(1).is_none());
    }
}
