//! Measure synthetic locomotion feature baking across skeleton sizes.
use glam::Vec3;
use gv_animation::{
    motion_matching::{bake_clip, MotionBakeSettings},
    AnimationClip, Joint, Keyframe, Playback, Skeleton, Transform,
};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for count in [64usize, 256, 1024] {
        let joints = (0..count)
            .map(|i| Joint {
                name: format!("joint_{i}"),
                parent: if i == 0 { None } else { Some((i - 1) / 2) },
                rest: Transform { translation: Vec3::Y * 0.1, ..Transform::IDENTITY },
            })
            .collect();
        let skeleton = Skeleton::new(joints)?;
        let tracks = skeleton
            .joints()
            .iter()
            .map(|joint| {
                vec![
                    Keyframe { time: 0., local: joint.rest },
                    Keyframe {
                        time: 1.,
                        local: Transform { translation: joint.rest.translation + Vec3::X * 0.1, ..joint.rest },
                    },
                ]
            })
            .collect();
        let clip = AnimationClip::new(1., tracks)?;
        let settings = MotionBakeSettings {
            root: 0,
            feet: [count - 2, count - 1],
            sample_hz: 120.,
            horizons: [0.1, 0.2, 0.3],
            playback: Playback::Clamp,
        };
        black_box(bake_clip(0, &clip, &skeleton, settings)?);
        let mut samples = Vec::new();
        for _ in 0..7 {
            let start = Instant::now();
            let frames = bake_clip(0, black_box(&clip), &skeleton, settings)?;
            samples.push(start.elapsed().as_secs_f64() * 1000.);
            if frames.len() != 120 {
                return Err("unexpected frame count".into());
            }
            black_box(frames);
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{{\"joints\":{count},\"frames\":120,\"samples\":7,\"median_ms\":{:.3},\"max_ms\":{:.3}}}",
            samples[3], samples[6]
        );
    }
    Ok(())
}
