//! Measure the engine-owned triangle BVH build and repeated ray traversal.
use glam::Vec3;
use gv_physics::{
    triangle_mesh::{MeshQueryScratch, TriangleMesh},
    Ray,
};
use std::time::Instant;

const SIDE: usize = 128;
const QUERIES: usize = 1024;

fn percentile(samples: &[f64], percentile: usize) -> f64 {
    samples[(samples.len() - 1) * percentile / 100]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vertex_count = (SIDE + 1) * (SIDE + 1);
    let triangle_count = SIDE * SIDE * 2;
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(vertex_count)?;
    for z in 0..=SIDE {
        for x in 0..=SIDE {
            let x = x as f32;
            let z = z as f32;
            vertices.push(Vec3::new(x, (x * 0.09).sin() * (z * 0.07).cos(), z));
        }
    }
    let mut indices = Vec::new();
    indices.try_reserve_exact(triangle_count * 3)?;
    for z in 0..SIDE {
        for x in 0..SIDE {
            let a = (z * (SIDE + 1) + x) as u32;
            let b = a + 1;
            let c = a + (SIDE + 1) as u32;
            let d = c + 1;
            indices.extend([a, c, b, b, c, d]);
        }
    }
    let start = Instant::now();
    let mesh = TriangleMesh::new(&vertices, &indices)?;
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut scratch = MeshQueryScratch::default();
    let mut samples = Vec::new();
    samples.try_reserve_exact(QUERIES)?;
    let mut hits = 0;
    for query in 0..QUERIES + 3 {
        let x = ((query * 37) % SIDE) as f32 + 0.5;
        let z = ((query * 73) % SIDE) as f32 + 0.5;
        let ray = Ray { origin: Vec3::new(x, 8., z), direction: -Vec3::Y, max_distance: 16. };
        let start = Instant::now();
        let hit = mesh.raycast_with_scratch(ray, &mut scratch);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        if query >= 3 {
            hits += usize::from(hit.is_some());
            samples.push(elapsed);
        }
    }
    samples.sort_unstable_by(f64::total_cmp);
    println!(
        "{{\"side\":{SIDE},\"triangles\":{triangle_count},\"queries\":{QUERIES},\"hits\":{hits},\
         \"build_ms\":{build_ms:.3},\"mesh_bytes\":{},\"scratch_bytes\":{},\
         \"query_p50_ms\":{:.6},\"query_p95_ms\":{:.6},\"query_p99_ms\":{:.6},\"query_max_ms\":{:.6}}}",
        mesh.memory_bytes(),
        scratch.memory_bytes(),
        percentile(&samples, 50),
        percentile(&samples, 95),
        percentile(&samples, 99),
        samples[samples.len() - 1],
    );
    Ok(())
}
