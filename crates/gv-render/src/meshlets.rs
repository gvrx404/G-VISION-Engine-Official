//! Deterministic triangle clusters for offline mesh preparation.
use glam::Vec3;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Meshlet {
    /// Indices into the original vertex buffer.
    pub vertices: Vec<u32>,
    /// Local indices into `vertices`, preserving triangle winding.
    pub triangles: Vec<[u8; 3]>,
    pub bounds: (Vec3, Vec3),
}

#[derive(Debug, PartialEq, Eq)]
pub enum MeshletError {
    InvalidLimits,
    IncompleteTriangle,
    InvalidIndex(u32),
    NonFiniteVertex(u32),
}

/// Greedily cluster consecutive triangles with bounded vertex and triangle counts.
pub fn build_meshlets(
    positions: &[Vec3],
    indices: &[u32],
    max_vertices: usize,
    max_triangles: usize,
) -> Result<Vec<Meshlet>, MeshletError> {
    if !(3..=256).contains(&max_vertices) || max_triangles == 0 {
        return Err(MeshletError::InvalidLimits);
    }
    if !indices.len().is_multiple_of(3) {
        return Err(MeshletError::IncompleteTriangle);
    }
    for &index in indices {
        let position = positions.get(index as usize).ok_or(MeshletError::InvalidIndex(index))?;
        if !position.is_finite() {
            return Err(MeshletError::NonFiniteVertex(index));
        }
    }
    let mut result = Vec::new();
    let mut lookup = HashMap::<u32, u8>::new();
    let mut current = Meshlet {
        vertices: Vec::new(),
        triangles: Vec::new(),
        bounds: (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
    };
    for triangle in indices.as_chunks::<3>().0 {
        let mut missing = 0;
        for (i, &index) in triangle.iter().enumerate() {
            if !lookup.contains_key(&index) && !triangle[..i].contains(&index) {
                missing += 1;
            }
        }
        if !current.triangles.is_empty()
            && (current.triangles.len() == max_triangles || lookup.len() + missing > max_vertices)
        {
            result.push(current);
            current = Meshlet {
                vertices: Vec::new(),
                triangles: Vec::new(),
                bounds: (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            };
            lookup.clear();
        }
        let mut local = [0; 3];
        for (corner, &index) in triangle.iter().enumerate() {
            local[corner] = *lookup.entry(index).or_insert_with(|| {
                let local_index = current.vertices.len() as u8;
                current.vertices.push(index);
                let p = positions[index as usize];
                current.bounds.0 = current.bounds.0.min(p);
                current.bounds.1 = current.bounds.1.max(p);
                local_index
            });
        }
        current.triangles.push(local);
    }
    if !current.triangles.is_empty() {
        result.push(current);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_triangles_and_bounds_across_clusters() {
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let indices = [0, 1, 2, 2, 1, 3];
        let clusters = build_meshlets(&positions, &indices, 3, 1).unwrap();
        assert_eq!(clusters.len(), 2);
        let decoded: Vec<_> =
            clusters.iter().flat_map(|m| m.triangles.iter().flat_map(|t| t.map(|i| m.vertices[i as usize]))).collect();
        assert_eq!(decoded, indices);
        for cluster in clusters {
            for index in cluster.vertices {
                let p = positions[index as usize];
                assert!(p.cmpge(cluster.bounds.0).all() && p.cmple(cluster.bounds.1).all());
            }
        }
    }

    #[test]
    fn rejects_invalid_input_and_handles_degenerate_triangles() {
        assert_eq!(build_meshlets(&[], &[0], 3, 1).unwrap_err(), MeshletError::IncompleteTriangle);
        assert_eq!(build_meshlets(&[], &[0, 0, 0], 3, 1).unwrap_err(), MeshletError::InvalidIndex(0));
        assert_eq!(
            build_meshlets(&[Vec3::splat(f32::NAN)], &[0, 0, 0], 3, 1).unwrap_err(),
            MeshletError::NonFiniteVertex(0)
        );
        let meshlets = build_meshlets(&[Vec3::ZERO], &[0, 0, 0], 3, 1).unwrap();
        assert_eq!(meshlets[0].triangles, [[0, 0, 0]]);
        assert!(build_meshlets(&[], &[], 256, 126).unwrap().is_empty());
    }
}
