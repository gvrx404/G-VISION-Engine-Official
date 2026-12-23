use super::LodChunk;
use glam::DVec3;

/// Select distance-based octree leaves and balance face neighbors to 2:1.
/// The root and all descendants use the same even cell count. A level is
/// the log2 of the sampling stride, so children have one lower level.
pub fn select_lod(
    root: LodChunk,
    cells: u32,
    camera: DVec3,
    refine_distance: f64,
    max_chunks: usize,
) -> Option<Vec<LodChunk>> {
    if root.level > 12
        || cells == 0
        || cells > 32
        || !cells.is_multiple_of(2)
        || !camera.is_finite()
        || !refine_distance.is_finite()
        || refine_distance <= 0.
        || !(1..=1024).contains(&max_chunks)
    {
        return None;
    }
    let extent = i64::from(cells) << root.level;
    for axis in 0..3 {
        if root.origin[axis].rem_euclid(extent) != 0 {
            return None;
        }
        root.origin[axis].checked_add(extent)?;
    }
    let size = |chunk: LodChunk| i64::from(cells) << chunk.level;
    let children = |chunk: LodChunk| {
        let half = size(chunk) / 2;
        let mut result = Vec::with_capacity(8);
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    result.push(LodChunk {
                        origin: chunk.origin + glam::I64Vec3::new(x * half, y * half, z * half),
                        level: chunk.level - 1,
                    });
                }
            }
        }
        result
    };
    let mut stack = vec![root];
    let mut leaves = Vec::new();
    while let Some(chunk) = stack.pop() {
        let width = size(chunk) as f64;
        let low = chunk.origin.as_dvec3();
        let high = low + DVec3::splat(width);
        let distance = (low - camera).max(DVec3::ZERO).max(camera - high).length();
        if chunk.level > 0 && distance < width * refine_distance {
            stack.extend(children(chunk));
        } else {
            leaves.push(chunk);
        }
        if leaves.len() + stack.len() > max_chunks {
            return None;
        }
    }
    loop {
        let mut split = vec![false; leaves.len()];
        for a in 0..leaves.len() {
            for b in a + 1..leaves.len() {
                if leaves[a].level.abs_diff(leaves[b].level) <= 1 {
                    continue;
                }
                let al = leaves[a].origin;
                let bl = leaves[b].origin;
                let ah = al + glam::I64Vec3::splat(size(leaves[a]));
                let bh = bl + glam::I64Vec3::splat(size(leaves[b]));
                let overlaps = |axis: usize| al[axis] < bh[axis] && bl[axis] < ah[axis];
                let face = (0..3).any(|axis| {
                    (ah[axis] == bl[axis] || bh[axis] == al[axis])
                        && (0..3).filter(|&other| other != axis).all(overlaps)
                });
                if face {
                    let coarse = if leaves[a].level > leaves[b].level { a } else { b };
                    split[coarse] = true;
                }
            }
        }
        let count = split.iter().filter(|&&v| v).count();
        if count == 0 {
            break;
        }
        if leaves.len() + count * 7 > max_chunks {
            return None;
        }
        let mut balanced = Vec::with_capacity(leaves.len() + count * 7);
        for (chunk, split) in leaves.into_iter().zip(split) {
            if split {
                balanced.extend(children(chunk));
            } else {
                balanced.push(chunk);
            }
        }
        leaves = balanced;
    }
    leaves.sort_unstable_by_key(|chunk| (chunk.level, chunk.origin.to_array()));
    Some(leaves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::stitch_plan;
    use glam::I64Vec3;

    #[test]
    fn selection_covers_root_and_is_balanced() {
        let root = LodChunk { origin: I64Vec3::ZERO, level: 3 };
        let leaves = select_lod(root, 4, DVec3::new(1., 1., 1.), 0.4, 1024).unwrap();
        assert!(leaves.len() > 1);
        let volume: i64 = leaves.iter().map(|chunk| (4i64 << chunk.level).pow(3)).sum();
        assert_eq!(volume, 32i64.pow(3));
        assert!(stitch_plan(&leaves, 4).is_some());
        assert_eq!(select_lod(root, 4, DVec3::splat(1000.), 0.4, 1024).unwrap(), vec![root]);
        assert!(select_lod(root, 4, DVec3::ZERO, 1., 1).is_none());
        assert!(select_lod(root, 3, DVec3::ZERO, 1., 1024).is_none());
        assert!(select_lod(root, 4, DVec3::NAN, 1., 1024).is_none());
        assert!(select_lod(LodChunk { origin: I64Vec3::new(-32, 0, 0), ..root }, 4, DVec3::ZERO, 0.4, 1024).is_some());
    }
}
