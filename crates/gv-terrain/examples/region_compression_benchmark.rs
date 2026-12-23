//! Measure lossless terrain region compression on flat and noisy samples.
use glam::UVec2;
use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
use std::{hint::black_box, time::Instant};

fn main() {
    for side in [65, 129, 257] {
        for noisy in [false, true] {
            let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(side));
            if noisy {
                let mut state = 123456789u32;
                for (height, control) in region.heights.iter_mut().zip(&mut region.control) {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *height = (state >> 8) as f32 / 65536.;
                    *control = state.to_le_bytes();
                }
            }
            let raw = region_codec::encode(&region).unwrap();
            let packed = region_codec::encode_compressed(&region).unwrap();
            let decoded = region_codec::decode(&packed, region.heights.len()).unwrap();
            assert_eq!(decoded.heights, region.heights);
            assert_eq!(decoded.control, region.control);
            let mut encode_times = Vec::new();
            let mut decode_times = Vec::new();
            for _ in 0..5 {
                let start = Instant::now();
                black_box(region_codec::encode_compressed(black_box(&region)).unwrap());
                encode_times.push(start.elapsed().as_secs_f64() * 1000.);
                let start = Instant::now();
                black_box(region_codec::decode(black_box(&packed), region.heights.len()).unwrap());
                decode_times.push(start.elapsed().as_secs_f64() * 1000.);
            }
            encode_times.sort_by(f64::total_cmp);
            decode_times.sort_by(f64::total_cmp);
            println!(
                "side={side} noisy={noisy} raw={} packed={} encode_ms={:.3} decode_ms={:.3}",
                raw.len(),
                packed.len(),
                encode_times[2],
                decode_times[2]
            );
        }
    }
}
