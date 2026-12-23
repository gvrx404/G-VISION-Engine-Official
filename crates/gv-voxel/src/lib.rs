use glam::IVec3;
use std::collections::HashMap;
pub mod surface;

pub const CHUNK_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelMode {
    Block,
    SignedDistance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkId(pub IVec3);

#[derive(Debug, Clone)]
pub struct VoxelChunk {
    pub id: ChunkId,
    pub mode: VoxelMode,
    values: Vec<i16>,
}

impl VoxelChunk {
    pub fn new(id: ChunkId, mode: VoxelMode) -> Self {
        Self { id, mode, values: vec![0; CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE] }
    }
    fn index(local: IVec3) -> Option<usize> {
        if (0..CHUNK_SIZE as i32).contains(&local.x)
            && (0..CHUNK_SIZE as i32).contains(&local.y)
            && (0..CHUNK_SIZE as i32).contains(&local.z)
        {
            Some((local.z as usize * CHUNK_SIZE * CHUNK_SIZE) + (local.y as usize * CHUNK_SIZE) + local.x as usize)
        } else {
            None
        }
    }
    pub fn get(&self, local: IVec3) -> Option<i16> {
        Self::index(local).map(|i| self.values[i])
    }
    pub fn set(&mut self, local: IVec3, value: i16) -> bool {
        if let Some(i) = Self::index(local) {
            self.values[i] = value;
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Default)]
pub struct VoxelWorld {
    chunks: HashMap<ChunkId, VoxelChunk>,
}

impl VoxelWorld {
    pub fn insert(&mut self, chunk: VoxelChunk) {
        self.chunks.insert(chunk.id, chunk);
    }
    pub fn get_mut(&mut self, id: ChunkId) -> Option<&mut VoxelChunk> {
        self.chunks.get_mut(&id)
    }
    pub fn edit_sphere(&mut self, center: IVec3, radius: i32, value: i16) -> usize {
        if radius < 0 {
            return 0;
        }
        let r = i64::from(radius);
        let size = CHUNK_SIZE as i64;
        let center = center.as_i64vec3();
        let edit = |chunk: &mut VoxelChunk| {
            let mut changed = 0;
            let c = center - chunk.id.0.as_i64vec3() * size;
            let min = (c - r).max(glam::I64Vec3::ZERO);
            let max = (c + r).min(glam::I64Vec3::splat(size - 1));
            if min.cmpgt(max).any() {
                return 0;
            }
            for z in min.z..=max.z {
                for y in min.y..=max.y {
                    for x in min.x..=max.x {
                        let local = glam::I64Vec3::new(x, y, z);
                        let delta = (local - c).to_array().into_iter().map(|d| i128::from(d).pow(2)).sum::<i128>();
                        let index = VoxelChunk::index(local.as_ivec3()).unwrap();
                        if delta <= i128::from(r).pow(2) && chunk.values[index] != value {
                            chunk.values[index] = value;
                            changed += 1;
                        }
                    }
                }
            }
            changed
        };
        let min = (center - r).div_euclid(glam::I64Vec3::splat(size));
        let max = (center + r).div_euclid(glam::I64Vec3::splat(size));
        let span = max - min + glam::I64Vec3::ONE;
        let count = i128::from(span.x) * i128::from(span.y) * i128::from(span.z);
        // Probe nearby chunks for small edits. Large edits scan only resident
        // chunks, so an enormous radius cannot enumerate an enormous empty grid.
        if count < self.chunks.len() as i128 {
            let mut changed = 0;
            for z in min.z..=max.z {
                for y in min.y..=max.y {
                    for x in min.x..=max.x {
                        let id = ChunkId(IVec3::new(x as i32, y as i32, z as i32));
                        if let Some(chunk) = self.chunks.get_mut(&id) {
                            changed += edit(chunk);
                        }
                    }
                }
            }
            changed
        } else {
            self.chunks.values_mut().map(edit).sum()
        }
    }

    /// Emit outward-facing quads in world coordinates. Missing neighbors count as air.
    pub fn faces(&self, id: ChunkId, mut emit: impl FnMut([[f32; 3]; 4], i16)) {
        let Some(chunk) = self.chunks.get(&id) else { return };
        if chunk.mode != VoxelMode::Block {
            return;
        }
        let size = CHUNK_SIZE as i32;
        for (i, &material) in chunk.values.iter().enumerate() {
            if material == 0 {
                continue;
            }
            let i = i as i32;
            let local = IVec3::new(i % size, i / size % size, i / (size * size));
            for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
                for sign in [-1, 1] {
                    let n = axis * sign;
                    let neighbor = local + n;
                    let step = neighbor.div_euclid(IVec3::splat(size));
                    // A chunk outside the coordinate range has no neighbor.
                    let other =
                        id.0.x
                            .checked_add(step.x)
                            .zip(id.0.y.checked_add(step.y))
                            .zip(id.0.z.checked_add(step.z))
                            .map(|((x, y), z)| ChunkId(IVec3::new(x, y, z)));
                    if other
                        .and_then(|id| self.chunks.get(&id))
                        .filter(|b| b.mode == VoxelMode::Block)
                        .and_then(|b| b.get(neighbor - step * size))
                        .is_some_and(|v| v != 0)
                    {
                        continue;
                    }
                    let u = if axis == IVec3::X {
                        IVec3::Y
                    } else if axis == IVec3::Y {
                        IVec3::Z
                    } else {
                        IVec3::X
                    };
                    let v = n.cross(u);
                    let base =
                        id.0.as_vec3() * size as f32 + local.as_vec3() + (IVec3::ONE + n - u - v).as_vec3() * 0.5;
                    emit(
                        [base, base + u.as_vec3(), base + (u + v).as_vec3(), base + v.as_vec3()].map(|p| p.to_array()),
                        material,
                    );
                }
            }
        }
    }
}

#[test]
fn edits_cross_negative_boundaries_and_cull_shared_faces() {
    let mut world = VoxelWorld::default();
    for x in [-1, 0, 3] {
        world.insert(VoxelChunk::new(ChunkId(IVec3::X * x), VoxelMode::Block))
    }
    assert_eq!(world.edit_sphere(-IVec3::X, 0, 1), 1);
    assert_eq!(world.edit_sphere(IVec3::ZERO, 0, 2), 1);
    assert_eq!(world.edit_sphere(IVec3::ZERO, 0, 2), 0);
    let mut faces = 0;
    for x in [-1, 0, 3] {
        world.faces(ChunkId(IVec3::X * x), |_, _| faces += 1)
    }
    assert_eq!(faces, 10);
    assert_eq!(world.edit_sphere(IVec3::ZERO, 1, 0), 2);
}

#[test]
fn chunk_coordinate_limits_do_not_wrap_neighbor_lookup() {
    let mut world = VoxelWorld::default();
    let high = ChunkId(IVec3::new(i32::MAX, 0, 0));
    let low = ChunkId(IVec3::new(i32::MIN, 0, 0));
    let mut a = VoxelChunk::new(high, VoxelMode::Block);
    let mut b = VoxelChunk::new(low, VoxelMode::Block);
    a.set(IVec3::new(CHUNK_SIZE as i32 - 1, 0, 0), 1);
    b.set(IVec3::ZERO, 1);
    world.insert(a);
    world.insert(b);
    let mut faces = 0;
    world.faces(high, |_, _| faces += 1);
    world.faces(low, |_, _| faces += 1);
    assert_eq!(faces, 12);
}

#[test]
fn sparse_sphere_edits_handle_negative_and_large_bounds() {
    let mut world = VoxelWorld::default();
    for x in -10..=10 {
        world.insert(VoxelChunk::new(ChunkId(IVec3::new(x, 0, 0)), VoxelMode::Block));
    }
    assert_eq!(world.edit_sphere(IVec3::new(-1, 0, 0), 1, 3), 5);
    assert_eq!(world.edit_sphere(IVec3::new(-1, 0, 0), 1, 3), 0);
    assert_eq!(world.edit_sphere(IVec3::splat(i32::MAX), i32::MAX, 7), 0);
    assert_eq!(world.edit_sphere(IVec3::new(-1, 0, 0), 1, 0), 5);
}
