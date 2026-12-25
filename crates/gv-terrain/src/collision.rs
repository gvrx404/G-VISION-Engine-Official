//! Local-space collision geometry for independently streamed terrain regions.
use crate::TerrainRegion;
use glam::DVec3;

pub struct CollisionMesh {
    /// World-space anchor in double precision. Vertices are relative to it.
    pub anchor: DVec3,
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// Build the same diagonals and hole masks as the render geometry. Keeping
/// horizontal coordinates local preserves precision far from the origin.
pub fn build(region: &TerrainRegion) -> Option<CollisionMesh> {
    let (anchor, indices) = build_indices(region)?;
    let [w, h] = region.resolution.to_array();
    let count = usize::try_from(u64::from(w) * u64::from(h)).ok()?;
    if indices.is_empty() {
        return Some(CollisionMesh { anchor, vertices: Vec::new(), indices });
    }
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(count).ok()?;
    for z in 0..h {
        for x in 0..w {
            let i = z * w + x;
            vertices.push([x as f32, region.heights[i as usize], z as f32]);
        }
    }
    Some(CollisionMesh { anchor, vertices, indices })
}

/// Build just terrain collision indices, avoiding a temporary vertex buffer
/// for consumers that can stream positions from the resident height field.
pub fn build_indices(region: &TerrainRegion) -> Option<(DVec3, Vec<u32>)> {
    let (w, h, anchor, solid_quads) = collision_layout(region)?;
    let index_count = solid_quads.checked_mul(6)?;
    let mut indices = Vec::new();
    indices.try_reserve_exact(index_count).ok()?;
    for z in 0..h {
        for x in 0..w {
            let i = z * w + x;
            if x + 1 < w && z + 1 < h && !region.holes[i as usize] {
                let b = i + w;
                indices.extend([i, b, b + 1, i, b + 1, i + 1]);
            }
        }
    }
    Some((anchor, indices))
}

/// Build owned triangle triples so physics can take index storage directly.
pub fn build_triangles(region: &TerrainRegion) -> Option<(DVec3, Vec<[u32; 3]>)> {
    build_triangles_with_limit(region, usize::MAX)
}

/// Build owned triangle triples only when they fit the consumer's geometry
/// limit, checking the count before reserving index storage.
pub fn build_triangles_with_limit(region: &TerrainRegion, max_triangles: usize) -> Option<(DVec3, Vec<[u32; 3]>)> {
    let (w, h, anchor, solid_quads) = collision_layout(region)?;
    if solid_quads == 0 {
        return Some((anchor, Vec::new()));
    }
    let triangle_count = solid_quads.checked_mul(2)?;
    if triangle_count > max_triangles {
        return None;
    }
    let mut triangles = Vec::new();
    triangles.try_reserve_exact(triangle_count).ok()?;
    for z in 0..h {
        for x in 0..w {
            let i = z * w + x;
            if x + 1 < w && z + 1 < h && !region.holes[i as usize] {
                let b = i + w;
                triangles.extend([[i, b, b + 1], [i, b + 1, i + 1]]);
            }
        }
    }
    Some((anchor, triangles))
}

/// Count solid collision triangles without allocating the triangle payload.
pub fn triangle_count(region: &TerrainRegion) -> Option<usize> {
    collision_layout(region)?.3.checked_mul(2)
}

/// Bound collision triangles from dimensions without scanning terrain payloads.
pub fn maximum_triangle_count(region: &TerrainRegion) -> Option<usize> {
    let [width, height] = region.resolution.to_array();
    let count = usize::try_from(u64::from(width) * u64::from(height)).ok()?;
    if width < 2 || height < 2 || count > 2_000_000 || region.heights.len() != count || region.holes.len() != count {
        return None;
    }
    usize::try_from(u64::from(width - 1) * u64::from(height - 1)).ok()?.checked_mul(2)
}

fn collision_layout(region: &TerrainRegion) -> Option<(u32, u32, DVec3, usize)> {
    let [w, h] = region.resolution.to_array();
    let count = usize::try_from(u64::from(w) * u64::from(h)).ok()?;
    if w < 2
        || h < 2
        || count > 2_000_000
        || region.heights.len() != count
        || region.holes.len() != count
        || region.heights.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let anchor =
        DVec3::new(f64::from(region.id.0.x) * f64::from(w - 1), 0., f64::from(region.id.0.y) * f64::from(h - 1));
    let width = w as usize;
    let solid_quads = region
        .holes
        .chunks_exact(width)
        .take(h as usize - 1)
        .map(|row| row[..width - 1].iter().filter(|hole| !**hole).count())
        .sum();
    Some((w, h, anchor, solid_quads))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IVec2Compat, RegionId};
    use glam::UVec2;

    #[test]
    fn local_mesh_preserves_holes_and_large_coordinates() {
        let mut r = TerrainRegion::new(RegionId(IVec2Compat { x: i32::MAX, y: -2 }), UVec2::new(3, 4));
        r.holes[1] = true;
        r.heights[4] = 7.;
        let mesh = build(&r).unwrap();
        assert_eq!(mesh.anchor.x, f64::from(i32::MAX) * 2.);
        assert_eq!(mesh.vertices[4], [1., 7., 1.]);
        assert_eq!(mesh.indices.len(), 5 * 6);
        assert_eq!(&mesh.indices[..6], &[0, 3, 4, 0, 4, 1]);
        r.heights[0] = f32::NAN;
        assert!(build(&r).is_none());
        r.heights.clear();
        assert!(build(&r).is_none());
    }
}
