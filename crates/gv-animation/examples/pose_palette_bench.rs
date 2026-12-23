//! CPU pose sampling and skin palette benchmark. Run with --release.
use glam::Vec3;
use gv_animation::{AnimationClip, Joint, Keyframe, Playback, Skeleton, SkinBinding, Transform};
use std::hint::black_box;
use std::time::Instant;

fn measure(mut operation: impl FnMut(usize), iterations: usize) -> f64 {
    for i in 0..32 {
        operation(i);
    }
    let start = Instant::now();
    for i in 0..iterations {
        operation(i);
    }
    start.elapsed().as_secs_f64() * 1e6 / iterations as f64
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    println!("{{");
    println!("  \"benchmark\": \"cpu_animation_pose_and_palette\",");
    println!("  \"profile\": \"{}\",", if cfg!(debug_assertions) { "debug" } else { "release" });
    println!("  \"unit\": \"microseconds_per_frame\",");
    println!("  \"cases\": [");
    for (case, (count, iterations)) in [(64usize, 2000), (256, 500), (1024, 125)].into_iter().enumerate() {
        let joints = (0..count)
            .map(|i| Joint {
                name: format!("joint_{i}"),
                parent: i.checked_sub(1),
                rest: Transform { translation: Vec3::Y * 0.01, ..Transform::IDENTITY },
            })
            .collect();
        let skeleton = Skeleton::new(joints).unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let tracks = skeleton
            .joints()
            .iter()
            .map(|joint| {
                vec![
                    Keyframe { time: 0., local: joint.rest },
                    Keyframe {
                        time: 1.,
                        local: Transform { translation: joint.rest.translation + Vec3::X * 0.01, ..joint.rest },
                    },
                ]
            })
            .collect();
        let clip = AnimationClip::new(1., tracks).unwrap();
        let time = |i: usize| (i % 100) as f32 / 100.;
        let mut pose = Vec::new();
        let mut palette = Vec::new();
        let mut allocating = Vec::new();
        let mut reusable = Vec::new();
        for round in 0..7 {
            let allocate = || {
                measure(
                    |i| {
                        let pose = clip.sample(&skeleton, time(i), Playback::Clamp).unwrap();
                        black_box(binding.palette(&skeleton, &pose).unwrap());
                    },
                    iterations,
                )
            };
            let mut reuse = || {
                measure(
                    |i| {
                        clip.sample_into(&skeleton, time(i), Playback::Clamp, &mut pose).unwrap();
                        binding.palette_into(&skeleton, &pose, &mut palette).unwrap();
                        black_box(&palette);
                    },
                    iterations,
                )
            };
            if round % 2 == 0 {
                allocating.push(allocate());
                reusable.push(reuse());
            } else {
                reusable.push(reuse());
                allocating.push(allocate());
            }
        }
        let allocating = median(allocating);
        let reusable = median(reusable);
        println!("    {{\"joints\": {count}, \"iterations\": {iterations}, \"rounds\": 7, \"allocating\": {allocating:.3}, \"reusable\": {reusable:.3}}}{}", if case == 2 { "" } else { "," });
    }
    println!("  ]\n}}");
}
