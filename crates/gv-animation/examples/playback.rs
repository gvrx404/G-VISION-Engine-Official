//! Run with `cargo run -p gv-animation --example playback`.
use glam::Vec3;
use gv_animation::{
    events::{AnimationEvent, EventTrack},
    player::PlaybackClock,
    AnimationClip, Joint, Keyframe, Playback, Skeleton, Transform,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let skeleton = Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }])?;
    let end = Transform { translation: Vec3::X * 2., ..Transform::IDENTITY };
    let clip = AnimationClip::new(
        1.,
        vec![vec![Keyframe { time: 0., local: Transform::IDENTITY }, Keyframe { time: 1., local: end }]],
    )?;
    let events = EventTrack::new(1., vec![AnimationEvent { time: 0.5, name: "footstep".into() }])?;
    let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop)?;
    let mut position = Vec3::ZERO;
    for _ in 0..8 {
        let (motion, markers) = clock.advance_with_motion_and_events(0.25, &clip, &skeleton, 0, &events, 8)?;
        position += motion.translation;
        let pose = clock.sample_in_place(&clip, &skeleton, 0)?;
        println!("phase={:.2} position={:.2} root={:.2}", clock.sample_time(), position.x, pose[0].translation.x);
        for marker in markers {
            println!("event={} time={:.2}", marker.event.name, marker.time);
        }
    }
    Ok(())
}
