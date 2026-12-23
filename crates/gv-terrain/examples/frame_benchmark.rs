//! Fixed CPU terrain traversal. Reports owned payload capacity, excluding allocator overhead.
use glam::UVec2;
use gv_terrain::streaming::RegionStreamer;
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use std::collections::HashMap;
use std::hint::black_box;
use std::mem::size_of;
use std::time::Instant;

struct Payload {
    terrain: TerrainRegion,
    vertices: Vec<[f32; 3]>,
    faces: Vec<[i32; 3]>,
}

impl Payload {
    fn bytes(&self) -> usize {
        self.terrain.heights.capacity() * size_of::<f32>()
            + self.terrain.control.capacity() * size_of::<[u8; 4]>()
            + self.terrain.holes.capacity() * size_of::<bool>()
            + self.vertices.capacity() * size_of::<[f32; 3]>()
            + self.faces.capacity() * size_of::<[i32; 3]>()
    }
}

fn traverse() -> (Vec<f64>, usize) {
    let mut streamer = RegionStreamer::new(1, 2).unwrap();
    let mut resident: HashMap<RegionId, Payload> = HashMap::new();
    let mut frames = Vec::with_capacity(120);
    let mut peak_bytes = 0;
    for step in 0..120 {
        let start = Instant::now();
        let center = RegionId(IVec2Compat { x: step / 4, y: (step / 20) % 3 });
        let plan = streamer.plan(center, 2);
        for region in plan.unload {
            resident.remove(&region);
            streamer.mark_unloaded(region);
        }
        for ticket in streamer.reserve(center, 2, 2) {
            let mut terrain = TerrainRegion::new(ticket.region, UVec2::splat(33));
            for (i, height) in terrain.heights.iter_mut().enumerate() {
                *height =
                    ((i as i32 + ticket.region.0.x * 7 + ticket.region.0.y * 11).rem_euclid(31) - 15) as f32 * 0.1;
            }
            let (vertices, faces) = terrain.geometry();
            resident.insert(ticket.region, Payload { terrain, vertices, faces });
            assert!(streamer.complete(ticket, true));
        }
        peak_bytes = peak_bytes.max(resident.values().map(Payload::bytes).sum());
        black_box(&resident);
        frames.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    (frames, peak_bytes)
}

fn main() {
    black_box(traverse());
    let (frames, peak_bytes) = traverse();
    let times = frames.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
    println!(
        "{{\"workload\":\"terrain-cpu-traversal-120-v1\",\"peak_payload_bytes\":{peak_bytes},\"frame_ms\":[{times}]}}"
    );
}
