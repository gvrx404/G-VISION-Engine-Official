//! Measure dense ECS updates and sparse joins in a release build.
use gv_ecs::World;
use std::{hint::black_box, time::Instant};

fn main() {
    let count = 100_000usize;
    let mut world = World::new();
    world.reserve_entities(count).unwrap();
    world.reserve_components::<f32>(count).unwrap();
    world.reserve_components::<u32>(count / 4).unwrap();
    for i in 0..count {
        let entity = world.spawn();
        world.insert(entity, 0f32);
        if i % 4 == 0 {
            world.insert(entity, 1f32.to_bits());
        }
    }
    let mut samples = Vec::new();
    let mut matched = 0;
    for _ in 0..30 {
        let start = Instant::now();
        for (_, value) in world.components_mut::<f32>() {
            *value = black_box(*value + 1.);
        }
        let mut sum = 0.;
        matched = 0;
        for (_, a, b) in world.pairs::<f32, u32>() {
            sum += *a + f32::from_bits(*b);
            matched += 1;
        }
        black_box(sum);
        samples.push(start.elapsed().as_secs_f64() * 1000.);
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{{\"entities\":{count},\"matched\":{matched},\"samples\":30,\"p50_ms\":{:.4},\"p95_ms\":{:.4}}}",
        samples[14], samples[28]
    );
}
