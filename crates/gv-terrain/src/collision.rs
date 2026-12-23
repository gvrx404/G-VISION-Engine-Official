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
    let mut vertices = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(((w - 1) as usize * (h - 1) as usize) * 6);
    for z in 0..h {
        for x in 0..w {
            let i = z * w + x;
            vertices.push([x as f32, region.heights[i as usize], z as f32]);
            if x + 1 < w && z + 1 < h && !region.holes[i as usize] {
                let b = i + w;
                indices.extend([i, b, b + 1, i, b + 1, i + 1]);
            }
        }
    }
    Some(CollisionMesh { anchor, vertices, indices })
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
