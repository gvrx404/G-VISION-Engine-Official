//! Compare full scene geometry fingerprints with prepared fingerprint lookups.
use gv_render_wgpu::{partition_scene::PreparedSceneGeometry, MeshVertex};
use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    hint::black_box,
    time::Instant,
};

fn main() {
    for count in [999usize, 99_999, 999_999] {
        let vertices = vec![<MeshVertex as bytemuck::Zeroable>::zeroed(); count];
        let indices: Vec<u32> = (0..count as u32).collect();
        let ranges: Vec<_> = std::iter::once(0..count as u32).collect();
        let prepared = PreparedSceneGeometry::new(&vertices, &indices, ranges.clone()).unwrap();
        let hash = || {
            let mut hasher = DefaultHasher::new();
            bytemuck::cast_slice::<_, u8>(black_box(&vertices)).hash(&mut hasher);
            black_box(&indices).hash(&mut hasher);
            black_box(&ranges).hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(hash(), prepared.fingerprint());
        let start = Instant::now();
        for _ in 0..10 {
            black_box(hash());
        }
        let scan_ms = start.elapsed().as_secs_f64() * 1000. / 10.;
        let start = Instant::now();
        for _ in 0..1_000_000 {
            black_box(black_box(&prepared).fingerprint());
        }
        let cached_ns = start.elapsed().as_secs_f64() * 1e9 / 1_000_000.;
        println!(
            "{{\"vertices\":{count},\"vertex_bytes\":{},\"scan_ms\":{scan_ms:.6},\"cached_ns\":{cached_ns:.3}}}",
            count * std::mem::size_of::<MeshVertex>()
        );
    }
}
