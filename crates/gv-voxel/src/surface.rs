//! Signed-distance isosurface extraction using consistent tetrahedra.
use glam::{DVec3, I64Vec3, Vec3};
use std::collections::HashMap;

#[path = "surface_lod.rs"]
mod lod;
#[path = "surface_queue.rs"]
mod queue;
pub use lod::select_lod;
pub use queue::{AsyncMeshBatch, AsyncSurfaceQueue, MeshBatch, SurfaceField, SurfaceQueue};

pub struct SurfaceMesh {
    /// Positions relative to the supplied world origin.
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl SurfaceMesh {
    /// Share vertices with identical finite positions. Triangle order and
    /// winding are preserved. Signed zero is treated as zero.
    pub fn into_welded(self) -> Option<Self> {
        if !self.indices.len().is_multiple_of(3) {
            return None;
        }
        let mut vertices = Vec::new();
        let mut indices = Vec::with_capacity(self.indices.len());
        let mut lookup = HashMap::new();
        for index in self.indices {
            let point = *self.positions.get(index as usize)?;
            if point.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let key = point.map(|v| if v == 0. { 0 } else { v.to_bits() });
            let next = u32::try_from(vertices.len()).ok()?;
            let index = *lookup.entry(key).or_insert_with(|| {
                vertices.push(point);
                next
            });
            indices.push(index);
        }
        Some(Self { positions: vertices, indices })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Boundary {
    /// Axis 0, 1 or 2.
    pub axis: usize,
    pub high: bool,
}

/// An aligned chunk in a mixed-resolution surface set. Level zero has stride
/// one and each successive level doubles the stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LodChunk {
    pub origin: I64Vec3,
    pub level: u8,
}

/// Find the fine faces that need stitching to a coarser neighbor. Chunks use
/// the same even cell count. Reject overlapping chunks and face neighbors
/// whose levels differ by more than one. Uncovered faces need no stitching.
pub fn stitch_plan(chunks: &[LodChunk], cells: u32) -> Option<Vec<Vec<Boundary>>> {
    if chunks.len() > 1024 || cells == 0 || cells > 32 || !cells.is_multiple_of(2) {
        return None;
    }
    let mut bounds = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if chunk.level > 12 {
            return None;
        }
        let extent = i64::from(cells) << chunk.level;
        let mut high = chunk.origin;
        for axis in 0..3 {
            if chunk.origin[axis].rem_euclid(extent) != 0 {
                return None;
            }
            high[axis] = chunk.origin[axis].checked_add(extent)?;
        }
        bounds.push((chunk.origin, high));
    }
    let mut plan = vec![Vec::new(); chunks.len()];
    for a in 0..chunks.len() {
        for b in a + 1..chunks.len() {
            let (al, ah) = bounds[a];
            let (bl, bh) = bounds[b];
            let overlap = |axis: usize| al[axis] < bh[axis] && bl[axis] < ah[axis];
            if (0..3).all(overlap) {
                return None;
            }
            for axis in 0..3 {
                if !(0..3).filter(|&other| other != axis).all(overlap) {
                    continue;
                }
                let a_high = ah[axis] == bl[axis];
                if !a_high && bh[axis] != al[axis] {
                    continue;
                }
                let difference = chunks[a].level.abs_diff(chunks[b].level);
                if difference > 1 {
                    return None;
                }
                if difference == 1 {
                    let (fine, high) = if chunks[a].level < chunks[b].level { (a, a_high) } else { (b, !a_high) };
                    let boundary = Boundary { axis, high };
                    if !plan[fine].contains(&boundary) {
                        plan[fine].push(boundary);
                    }
                }
            }
        }
    }
    Some(plan)
}

/// Stitch a fine chunk to neighbors sampled at twice its stride. Boundary
/// samples follow the coarse face's triangle interpolation. This is a
/// constrained boundary technique and requires aligned, even-sized chunks.
pub fn mesh_stitched(
    origin: I64Vec3,
    cells: u32,
    stride: u32,
    boundaries: &[Boundary],
    field: impl Fn(i64, i64, i64) -> f32,
) -> Option<SurfaceMesh> {
    stitched(origin, cells, stride, boundaries, field, false)
}

/// Extract a stitched surface with shared vertices.
pub fn mesh_stitched_indexed(
    origin: I64Vec3,
    cells: u32,
    stride: u32,
    boundaries: &[Boundary],
    field: impl Fn(i64, i64, i64) -> f32,
) -> Option<SurfaceMesh> {
    stitched(origin, cells, stride, boundaries, field, true)
}

fn stitched(
    origin: I64Vec3,
    cells: u32,
    stride: u32,
    boundaries: &[Boundary],
    field: impl Fn(i64, i64, i64) -> f32,
    indexed: bool,
) -> Option<SurfaceMesh> {
    if cells == 0
        || cells > 32
        || !cells.is_multiple_of(2)
        || stride == 0
        || stride > 4096
        || boundaries.iter().any(|b| b.axis > 2)
    {
        return None;
    }
    let coarse = i64::from(stride) * 2;
    if origin.to_array().iter().any(|v| v.rem_euclid(coarse) != 0) {
        return None;
    }
    let extent = i64::from(cells) * i64::from(stride);
    for axis in 0..3 {
        origin[axis].checked_add(extent)?;
    }
    extract(
        origin,
        cells,
        stride,
        |x, y, z| {
            let p = [x, y, z];
            let Some(boundary) =
                boundaries.iter().find(|b| p[b.axis] == origin[b.axis] + if b.high { extent } else { 0 })
            else {
                return field(x, y, z);
            };
            let (a, b) = match boundary.axis {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let mut low = p;
            low[a] = p[a].div_euclid(coarse) * coarse;
            low[b] = p[b].div_euclid(coarse) * coarse;
            let fa = (p[a] - low[a]) as f32 / coarse as f32;
            let fb = (p[b] - low[b]) as f32 / coarse as f32;
            let sample = |q: [i64; 3]| field(q[0], q[1], q[2]);
            let Some(aa) = low[a].checked_add(coarse) else {
                return f32::NAN;
            };
            let Some(bb) = low[b].checked_add(coarse) else {
                return f32::NAN;
            };
            let v00 = sample(low);
            let mut q = low;
            q[a] = aa;
            let v10 = sample(q);
            q = low;
            q[b] = bb;
            let v01 = sample(q);
            q[a] = aa;
            let v11 = sample(q);
            if fa >= fb {
                v00 + (v10 - v00) * fa + (v11 - v10) * fb
            } else {
                v00 + (v11 - v01) * fa + (v01 - v00) * fb
            }
        },
        indexed,
    )
}

const CORNERS: [[i64; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
// All cubes share the 0 to 7 diagonal, including across chunk boundaries.
const TETS: [[usize; 4]; 6] = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];

/// Sample a shared world-space field at the requested stride. Negative values
/// are solid. This extracts one resolution; mixed-resolution seams require
/// transition cells supplied by the caller.
pub fn mesh(origin: I64Vec3, cells: u32, stride: u32, field: impl Fn(i64, i64, i64) -> f32) -> Option<SurfaceMesh> {
    extract(origin, cells, stride, field, false)
}

/// Extract directly into shared vertices, avoiding the intermediate triangle
/// soup. Only bit-identical positions are shared, with signed zero normalized.
pub fn mesh_indexed(
    origin: I64Vec3,
    cells: u32,
    stride: u32,
    field: impl Fn(i64, i64, i64) -> f32,
) -> Option<SurfaceMesh> {
    extract(origin, cells, stride, field, true)
}

fn extract(
    origin: I64Vec3,
    cells: u32,
    stride: u32,
    field: impl Fn(i64, i64, i64) -> f32,
    indexed: bool,
) -> Option<SurfaceMesh> {
    if cells == 0 || cells > 32 || stride == 0 || stride > 4096 {
        return None;
    }
    let n = cells as usize + 1;
    let mut values = Vec::with_capacity(n * n * n);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = [x, y, z];
                let mut world = [0i64; 3];
                for axis in 0..3 {
                    world[axis] = origin[axis].checked_add((p[axis] as i64) * i64::from(stride))?;
                }
                let v = field(world[0], world[1], world[2]);
                if !v.is_finite() {
                    return None;
                }
                values.push(v);
            }
        }
    }
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut vertices = indexed.then(HashMap::new);
    for z in 0..cells as usize {
        for y in 0..cells as usize {
            for x in 0..cells as usize {
                let mut v = [0f32; 8];
                let mut p = [DVec3::ZERO; 8];
                for (i, c) in CORNERS.iter().enumerate() {
                    let (xx, yy, zz) = (x + c[0] as usize, y + c[1] as usize, z + c[2] as usize);
                    v[i] = values[(zz * n + yy) * n + xx];
                    p[i] = DVec3::new(xx as f64, yy as f64, zz as f64) * f64::from(stride);
                }
                if v.iter().all(|&a| a < 0.) || v.iter().all(|&a| a >= 0.) {
                    continue;
                }
                for tet in TETS {
                    let inside: Vec<_> = tet.iter().copied().filter(|&i| v[i] < 0.).collect();
                    let outside: Vec<_> = tet.iter().copied().filter(|&i| v[i] >= 0.).collect();
                    if inside.is_empty() || outside.is_empty() {
                        continue;
                    }
                    let edge = |a: usize, b: usize| {
                        let t = f64::from(v[a]) / (f64::from(v[a]) - f64::from(v[b]));
                        p[a].lerp(p[b], t)
                    };
                    let outward = outside.iter().map(|&i| p[i]).sum::<DVec3>() / outside.len() as f64
                        - inside.iter().map(|&i| p[i]).sum::<DVec3>() / inside.len() as f64;
                    let tris = match inside.len() {
                        1 => {
                            let a = inside[0];
                            vec![[edge(a, outside[0]), edge(a, outside[1]), edge(a, outside[2])]]
                        }
                        3 => {
                            let a = outside[0];
                            vec![[edge(a, inside[0]), edge(a, inside[1]), edge(a, inside[2])]]
                        }
                        _ => {
                            let (a, b) = (inside[0], inside[1]);
                            let (c, d) = (outside[0], outside[1]);
                            let (ac, ad, bc, bd) = (edge(a, c), edge(a, d), edge(b, c), edge(b, d));
                            vec![[ac, ad, bc], [bc, ad, bd]]
                        }
                    };
                    for mut tri in tris {
                        let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
                        if normal.length_squared() < 1e-20 {
                            continue;
                        }
                        if normal.dot(outward) < 0. {
                            tri.swap(1, 2);
                        }
                        for point in tri {
                            let point: Vec3 = point.as_vec3();
                            let point = point.to_array();
                            let next = u32::try_from(positions.len()).ok()?;
                            let index = if let Some(vertices) = vertices.as_mut() {
                                let key = point.map(|v| if v == 0. { 0 } else { v.to_bits() });
                                *vertices.entry(key).or_insert_with(|| {
                                    positions.push(point);
                                    next
                                })
                            } else {
                                positions.push(point);
                                next
                            };
                            indices.push(index);
                        }
                    }
                }
            }
        }
    }
    Some(SurfaceMesh { positions, indices })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lod_plan_stitches_only_fine_faces_and_rejects_unbalanced_chunks() {
        let fine = LodChunk { origin: I64Vec3::new(4, 0, 0), level: 0 };
        let coarse = LodChunk { origin: I64Vec3::new(8, 0, 0), level: 1 };
        let plan = stitch_plan(&[fine, coarse], 4).unwrap();
        assert_eq!(plan[0], vec![Boundary { axis: 0, high: true }]);
        assert!(plan[1].is_empty());
        let reversed = stitch_plan(&[coarse, fine], 4).unwrap();
        assert_eq!(reversed[1], plan[0]);
        let top = LodChunk { origin: I64Vec3::new(0, 8, 0), level: 1 };
        let corner = LodChunk { origin: I64Vec3::new(4, 4, 0), level: 0 };
        let side = LodChunk { origin: I64Vec3::new(8, 0, 0), level: 1 };
        let corner_plan = stitch_plan(&[corner, top, side], 4).unwrap();
        assert!(corner_plan[0].contains(&Boundary { axis: 0, high: true }));
        assert!(corner_plan[0].contains(&Boundary { axis: 1, high: true }));
        let mesh = mesh_stitched_indexed(corner.origin, 4, 1, &corner_plan[0], |_, y, _| y as f32 - 5.5);
        assert!(mesh.is_some());
        let negative = LodChunk { origin: I64Vec3::new(-4, 0, 0), level: 0 };
        let neighbor = LodChunk { origin: I64Vec3::new(0, 0, 0), level: 1 };
        assert_eq!(stitch_plan(&[negative, neighbor], 4).unwrap()[0], plan[0]);
        assert!(stitch_plan(&[fine, fine], 4).is_none());
        assert!(stitch_plan(&[fine, LodChunk { origin: I64Vec3::ZERO, level: 2 }], 4).is_none());
        let unbalanced = LodChunk { origin: I64Vec3::new(32, 0, 0), level: 0 };
        let large = LodChunk { origin: I64Vec3::ZERO, level: 3 };
        assert!(stitch_plan(&[unbalanced, large], 4).is_none());
    }
    #[test]
    fn indexed_extraction_matches_triangle_soup() {
        let field = |x: i64, y: i64, z: i64| y as f32 - 1.4 + (x + z) as f32 * 0.03;
        let soup = mesh(I64Vec3::ZERO, 4, 1, field).unwrap();
        let indexed = mesh_indexed(I64Vec3::ZERO, 4, 1, field).unwrap();
        assert!(indexed.positions.len() < soup.positions.len());
        assert_eq!(indexed.indices.len(), soup.indices.len());
        for (&a, &b) in soup.indices.iter().zip(&indexed.indices) {
            assert_eq!(soup.positions[a as usize], indexed.positions[b as usize]);
        }
        assert!(mesh_indexed(I64Vec3::ZERO, 4, 1, |_, _, _| f32::NAN).is_none());
    }
    #[test]
    fn welding_preserves_triangles_and_rejects_invalid_indices() {
        let mesh = SurfaceMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-0., 0., 0.]],
            indices: vec![0, 1, 2, 3, 2, 1],
        };
        let welded = mesh.into_welded().unwrap();
        assert_eq!(welded.positions.len(), 3);
        assert_eq!(welded.indices, vec![0, 1, 2, 0, 2, 1]);
        assert!(SurfaceMesh { positions: vec![], indices: vec![0, 0, 0] }.into_welded().is_none());
        assert!(SurfaceMesh { positions: vec![[f32::NAN, 0., 0.]], indices: vec![0, 0, 0] }.into_welded().is_none());
    }
    #[test]
    fn stitched_face_tracks_coarse_contour() {
        let field = |x: i64, y: i64, z: i64| y as f32 - (0.45 + z as f32 * z as f32 * 0.12 + x as f32 * 0.03);
        let fine = mesh_stitched(I64Vec3::ZERO, 4, 1, &[Boundary { axis: 0, high: true }], field).unwrap();
        let indexed = mesh_stitched_indexed(I64Vec3::ZERO, 4, 1, &[Boundary { axis: 0, high: true }], field).unwrap();
        assert_eq!(fine.indices.len(), indexed.indices.len());
        for (&a, &b) in fine.indices.iter().zip(&indexed.indices) {
            assert_eq!(fine.positions[a as usize], indexed.positions[b as usize]);
        }
        assert!(indexed.positions.len() < fine.positions.len());
        let coarse = mesh(I64Vec3::new(4, 0, 0), 2, 2, field).unwrap();
        let segments: Vec<_> = coarse
            .positions
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|tri| {
                let on_face: Vec<_> = tri
                    .iter()
                    .filter(|p| p[0].abs() < 1e-5)
                    .map(|p| Vec3::from_array(*p) + Vec3::new(4., 0., 0.))
                    .collect();
                (on_face.len() == 2).then(|| (on_face[0], on_face[1]))
            })
            .collect();
        let points: Vec<_> =
            fine.positions.iter().filter(|p| (p[0] - 4.).abs() < 1e-5).map(|p| Vec3::from_array(*p)).collect();
        assert!(!segments.is_empty() && !points.is_empty());
        for p in points {
            assert!(
                segments.iter().any(|&(a, b)| {
                    let d = b - a;
                    let t = ((p - a).dot(d) / d.length_squared()).clamp(0., 1.);
                    p.distance(a + d * t) < 1e-4
                }),
                "unmatched boundary point {p:?}"
            );
        }
        assert!(mesh_stitched(I64Vec3::ZERO, 3, 1, &[], field).is_none());
    }
    #[test]
    fn plane_has_outward_winding_and_shared_border() {
        let field = |_: i64, y: i64, _: i64| y as f32 - 0.5;
        let a = mesh(I64Vec3::ZERO, 2, 1, field).unwrap();
        let b = mesh(I64Vec3::new(2, 0, 0), 2, 1, field).unwrap();
        assert!(!a.indices.is_empty());
        for t in a.positions.as_chunks::<3>().0 {
            let [a, b, c] = [Vec3::from_array(t[0]), Vec3::from_array(t[1]), Vec3::from_array(t[2])];
            assert!((b - a).cross(c - a).y > 0.);
        }
        let mut left: Vec<_> =
            a.positions.iter().filter(|p| (p[0] - 2.).abs() < 1e-6).map(|p| p[2].to_bits()).collect();
        let mut right: Vec<_> = b.positions.iter().filter(|p| p[0].abs() < 1e-6).map(|p| p[2].to_bits()).collect();
        left.sort_unstable();
        left.dedup();
        right.sort_unstable();
        right.dedup();
        assert_eq!(left, right);
        assert!(mesh(I64Vec3::ZERO, 2, 1, |_, _, _| f32::NAN).is_none());
    }
}
