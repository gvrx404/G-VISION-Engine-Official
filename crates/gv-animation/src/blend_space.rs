//! Animation blend spaces for locomotion.
use crate::{blend_poses_into, AnimationClip, AnimationError, Playback, Skeleton, Transform};
use glam::{Quat, Vec2, Vec4};

// Floating-point remainder may round a tiny negative phase up to 1.
fn normalized_phase(phase: f32, playback: Playback) -> f32 {
    match playback {
        Playback::Clamp => phase.clamp(0., 1.),
        Playback::Loop => {
            let wrapped = phase.rem_euclid(1.);
            if wrapped >= 1. {
                0.
            } else {
                wrapped
            }
        }
    }
}

pub struct BlendSample {
    pub position: f32,
    pub clip: AnimationClip,
}

pub struct BlendSpace1D {
    samples: Vec<BlendSample>,
}

/// Reusable pose storage for blend-space sampling.
#[derive(Default)]
pub struct BlendSpaceScratch {
    poses: [Vec<Transform>; 3],
}

impl BlendSpace1D {
    /// Samples must be ordered by strictly increasing parameter position.
    pub fn new(samples: Vec<BlendSample>, skeleton: &Skeleton) -> Result<Self, AnimationError> {
        if samples.is_empty()
            || samples.iter().any(|s| !s.position.is_finite())
            || samples.windows(2).any(|s| s[0].position >= s[1].position)
        {
            return Err(AnimationError::Clip);
        }
        for sample in &samples {
            sample.clip.sample(skeleton, 0., Playback::Clamp)?;
        }
        Ok(Self { samples })
    }

    /// Sample at a shared normalized phase. Each clip uses its own duration.
    /// Parameters outside the sample range select the nearest endpoint.
    pub fn sample(
        &self,
        skeleton: &Skeleton,
        position: f32,
        phase: f32,
        playback: Playback,
    ) -> Result<Vec<Transform>, AnimationError> {
        let mut output = Vec::new();
        self.sample_into(skeleton, position, phase, playback, &mut output, &mut BlendSpaceScratch::default())?;
        Ok(output)
    }

    /// Sample into reusable storage. Errors clear the output.
    pub fn sample_into(
        &self,
        skeleton: &Skeleton,
        position: f32,
        phase: f32,
        playback: Playback,
        output: &mut Vec<Transform>,
        scratch: &mut BlendSpaceScratch,
    ) -> Result<(), AnimationError> {
        output.clear();
        if !position.is_finite() || !phase.is_finite() {
            return Err(AnimationError::Clip);
        }
        let phase = normalized_phase(phase, playback);
        let sample = |s: &BlendSample, dest: &mut Vec<Transform>| {
            s.clip.sample_into(skeleton, phase * s.clip.duration(), Playback::Clamp, dest)
        };
        let next = self.samples.partition_point(|s| s.position <= position);
        if next == 0 {
            return sample(&self.samples[0], output);
        }
        if next == self.samples.len() {
            return sample(&self.samples[next - 1], output);
        }
        let a = &self.samples[next - 1];
        let b = &self.samples[next];
        let weight =
            ((f64::from(position) - f64::from(a.position)) / (f64::from(b.position) - f64::from(a.position))) as f32;
        if weight == 0. {
            return sample(a, output);
        }
        if weight == 1. {
            return sample(b, output);
        }
        sample(a, &mut scratch.poses[0])?;
        sample(b, &mut scratch.poses[1])?;
        blend_poses_into(&scratch.poses[0], &scratch.poses[1], weight, None, output)
    }
}

pub struct BlendSample2D {
    pub position: Vec2,
    pub clip: AnimationClip,
}

/// A triangulated blend space for directional movement.
pub struct BlendSpace2D {
    samples: Vec<BlendSample2D>,
    triangles: Vec<[usize; 3]>,
}

impl BlendSpace2D {
    /// Supply nondegenerate triangles in the desired evaluation order.
    pub fn new(
        samples: Vec<BlendSample2D>,
        triangles: Vec<[usize; 3]>,
        skeleton: &Skeleton,
    ) -> Result<Self, AnimationError> {
        if samples.len() < 3 || triangles.is_empty() || samples.iter().any(|s| !s.position.is_finite()) {
            return Err(AnimationError::Clip);
        }
        for sample in &samples {
            sample.clip.sample(skeleton, 0., Playback::Clamp)?;
        }
        for &[a, b, c] in &triangles {
            if a >= samples.len() || b >= samples.len() || c >= samples.len() {
                return Err(AnimationError::Clip);
            }
            let [a, b, c] = [a, b, c].map(|i| samples[i].position.as_dvec2());
            let area = (b - a).perp_dot(c - a);
            if !area.is_finite() || area.abs() < 1e-8 {
                return Err(AnimationError::Clip);
            }
        }
        Ok(Self { samples, triangles })
    }

    /// Evaluate barycentric weights inside a triangle. Outside the mesh,
    /// project to the closest triangle edge. Overlaps select the first triangle.
    pub fn sample(
        &self,
        skeleton: &Skeleton,
        position: Vec2,
        phase: f32,
        playback: Playback,
    ) -> Result<Vec<Transform>, AnimationError> {
        let mut output = Vec::new();
        self.sample_into(skeleton, position, phase, playback, &mut output, &mut BlendSpaceScratch::default())?;
        Ok(output)
    }

    /// Sample into reusable storage. Errors clear the output.
    pub fn sample_into(
        &self,
        skeleton: &Skeleton,
        position: Vec2,
        phase: f32,
        playback: Playback,
        output: &mut Vec<Transform>,
        scratch: &mut BlendSpaceScratch,
    ) -> Result<(), AnimationError> {
        output.clear();
        let result = self.sample_into_inner(skeleton, position, phase, playback, output, scratch);
        if result.is_err() {
            output.clear();
        }
        result
    }

    fn sample_into_inner(
        &self,
        skeleton: &Skeleton,
        position: Vec2,
        phase: f32,
        playback: Playback,
        result: &mut Vec<Transform>,
        scratch: &mut BlendSpaceScratch,
    ) -> Result<(), AnimationError> {
        if !position.is_finite() || !phase.is_finite() {
            return Err(AnimationError::Clip);
        }
        // Compute geometry in f64 so finite f32 coordinates cannot overflow
        // intermediate edge lengths or cross products.
        let position = position.as_dvec2();
        let mut best: Option<(f64, [usize; 3], [f64; 3])> = None;
        for &triangle in &self.triangles {
            let [a, b, c] = triangle.map(|i| self.samples[i].position.as_dvec2());
            let area = (b - a).perp_dot(c - a);
            let v = (position - a).perp_dot(c - a) / area;
            let w = (b - a).perp_dot(position - a) / area;
            let u = 1. - v - w;
            if u >= 0. && v >= 0. && w >= 0. {
                best = Some((0., triangle, [u, v, w]));
                break;
            }
            for (i, j, x, y) in [(0, 1, a, b), (1, 2, b, c), (2, 0, c, a)] {
                let edge = y - x;
                let t = ((position - x).dot(edge) / edge.length_squared()).clamp(0., 1.);
                let distance = position.distance_squared(x + edge * t);
                if distance.is_finite() && best.as_ref().is_none_or(|b| distance < b.0) {
                    let mut weights = [0.; 3];
                    weights[i] = 1. - t;
                    weights[j] = t;
                    best = Some((distance, triangle, weights));
                }
            }
        }
        let (_, triangle, weights) = best.ok_or(AnimationError::Clip)?;
        let weights = weights.map(|w| w as f32);
        let phase = normalized_phase(phase, playback);
        if let Some(slot) = weights.iter().position(|&weight| weight == 1.) {
            let clip = &self.samples[triangle[slot]].clip;
            return clip.sample_into(skeleton, phase * clip.duration(), Playback::Clamp, result);
        }
        for (slot, index) in triangle.into_iter().enumerate() {
            if weights[slot] == 0. {
                continue;
            }
            let clip = &self.samples[index].clip;
            clip.sample_into(skeleton, phase * clip.duration(), Playback::Clamp, &mut scratch.poses[slot])?;
        }
        let poses = &scratch.poses;
        result.try_reserve(skeleton.joints().len().saturating_sub(result.len())).map_err(|_| AnimationError::Clip)?;
        for joint in 0..skeleton.joints().len() {
            let reference = (0..3).find(|&i| weights[i] > 0.).ok_or(AnimationError::Weight)?;
            let reference = poses[reference][joint].rotation;
            let mut translation = glam::Vec3::ZERO;
            let mut scale = glam::Vec3::ZERO;
            let mut rotation = Vec4::ZERO;
            for i in 0..3 {
                if weights[i] == 0. {
                    continue;
                }
                let local = poses[i][joint];
                let q = if reference.dot(local.rotation) < 0. { -local.rotation } else { local.rotation };
                translation += local.translation * weights[i];
                scale += local.scale * weights[i];
                rotation += Vec4::from_array(q.to_array()) * weights[i];
            }
            let rotation = Quat::from_array(rotation.try_normalize().ok_or(AnimationError::Transform)?.to_array());
            let local = Transform { translation, rotation, scale };
            if !local.valid() {
                return Err(AnimationError::Transform);
            }
            result.push(local);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Joint, Keyframe};
    use glam::Vec3;

    #[test]
    fn loop_phase_never_samples_exclusive_endpoint() {
        assert_eq!(normalized_phase(-f32::MIN_POSITIVE, Playback::Loop), 0.);
        assert_eq!(normalized_phase(1., Playback::Loop), 0.);
        assert_eq!(normalized_phase(-0.25, Playback::Loop), 0.75);
        assert_eq!(normalized_phase(1., Playback::Clamp), 1.);
    }

    #[test]
    fn zero_weight_clips_are_not_sampled() {
        use crate::{CubicComponents, CubicKey};
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let valid = || AnimationClip::new(1., vec![vec![]]).unwrap();
        let invalid_at_midpoint = || {
            valid()
                .with_cubic_components(vec![CubicComponents {
                    rotation: Some(vec![
                        CubicKey { time: 0., incoming: Vec4::ZERO, value: Vec4::W, outgoing: Vec4::ZERO },
                        CubicKey { time: 1., incoming: Vec4::ZERO, value: -Vec4::W, outgoing: Vec4::ZERO },
                    ]),
                    ..CubicComponents::default()
                }])
                .unwrap()
        };
        let line = BlendSpace1D::new(
            vec![
                BlendSample { position: 0., clip: valid() },
                BlendSample { position: 1., clip: invalid_at_midpoint() },
            ],
            &skeleton,
        )
        .unwrap();
        assert!(line.sample(&skeleton, 0., 0.5, Playback::Clamp).is_ok());
        assert!(line.sample(&skeleton, 0.5, 0.5, Playback::Clamp).is_err());
        let plane = BlendSpace2D::new(
            vec![
                BlendSample2D { position: Vec2::ZERO, clip: valid() },
                BlendSample2D { position: Vec2::X, clip: valid() },
                BlendSample2D { position: Vec2::Y, clip: invalid_at_midpoint() },
            ],
            vec![[0, 1, 2]],
            &skeleton,
        )
        .unwrap();
        assert!(plane.sample(&skeleton, Vec2::new(0.5, 0.), 0.5, Playback::Clamp).is_ok());
        assert!(plane.sample(&skeleton, Vec2::splat(0.25), 0.5, Playback::Clamp).is_err());
    }

    #[test]
    fn large_finite_coordinates_do_not_overflow_triangle_geometry() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [(Vec2::ZERO, Vec3::ZERO), (Vec2::X * 1e30, Vec3::X), (Vec2::Y * 1e30, Vec3::Y)].map(
            |(position, translation)| BlendSample2D {
                position,
                clip: AnimationClip::new(
                    1.,
                    vec![vec![Keyframe { time: 0., local: Transform { translation, ..Transform::IDENTITY } }]],
                )
                .unwrap(),
            },
        );
        let space = BlendSpace2D::new(samples.into(), vec![[0, 1, 2]], &skeleton).unwrap();
        let pose = space.sample(&skeleton, Vec2::splat(2.5e29), 0., Playback::Clamp).unwrap();
        assert!((pose[0].translation - Vec3::new(0.25, 0.25, 0.)).length() < 1e-5);
    }

    #[test]
    fn blend_spaces_reuse_output_and_clear_on_error() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = |translation| {
            AnimationClip::new(
                1.,
                vec![vec![Keyframe { time: 0., local: Transform { translation, ..Transform::IDENTITY } }]],
            )
            .unwrap()
        };
        let line = BlendSpace1D::new(
            vec![
                BlendSample { position: 0., clip: clip(Vec3::ZERO) },
                BlendSample { position: 1., clip: clip(Vec3::X) },
            ],
            &skeleton,
        )
        .unwrap();
        let plane = BlendSpace2D::new(
            vec![
                BlendSample2D { position: Vec2::ZERO, clip: clip(Vec3::ZERO) },
                BlendSample2D { position: Vec2::X, clip: clip(Vec3::X) },
                BlendSample2D { position: Vec2::Y, clip: clip(Vec3::Y) },
            ],
            vec![[0, 1, 2]],
            &skeleton,
        )
        .unwrap();
        let mut output = Vec::with_capacity(8);
        let pointer = output.as_ptr();
        let mut scratch = BlendSpaceScratch::default();
        line.sample_into(&skeleton, 0.5, 0., Playback::Clamp, &mut output, &mut scratch).unwrap();
        assert_eq!(output[0].translation, Vec3::X * 0.5);
        assert_eq!(output.as_ptr(), pointer);
        plane.sample_into(&skeleton, Vec2::splat(0.25), 0., Playback::Clamp, &mut output, &mut scratch).unwrap();
        assert_eq!(output[0].translation, (Vec3::X + Vec3::Y) * 0.25);
        assert_eq!(output.as_ptr(), pointer);
        assert!(plane.sample_into(&skeleton, Vec2::NAN, 0., Playback::Clamp, &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
        assert!(line.sample_into(&skeleton, f32::NAN, 0., Playback::Clamp, &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
    }

    #[test]
    fn directional_space_blends_and_projects_to_edges() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let samples = [(Vec2::ZERO, Vec3::ZERO), (Vec2::X, Vec3::X * 4.), (Vec2::Y, Vec3::Y * 4.)]
            .map(|(position, translation)| BlendSample2D {
                position,
                clip: AnimationClip::new(
                    1.,
                    vec![vec![Keyframe { time: 0., local: Transform { translation, ..Transform::IDENTITY } }]],
                )
                .unwrap(),
            })
            .into();
        let space = BlendSpace2D::new(samples, vec![[0, 1, 2]], &skeleton).unwrap();
        let inside = space.sample(&skeleton, Vec2::splat(0.25), 0., Playback::Loop).unwrap();
        assert!(inside[0].translation.abs_diff_eq(Vec3::new(1., 1., 0.), 1e-5));
        let outside = space.sample(&skeleton, Vec2::splat(1.), 0., Playback::Loop).unwrap();
        assert!(outside[0].translation.abs_diff_eq(Vec3::new(2., 2., 0.), 1e-5));
    }

    #[test]
    fn blends_clips_at_shared_phase() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let make = |duration, distance| {
            AnimationClip::new(
                duration,
                vec![vec![
                    Keyframe { time: 0., local: Transform::IDENTITY },
                    Keyframe {
                        time: duration,
                        local: Transform { translation: Vec3::X * distance, ..Transform::IDENTITY },
                    },
                ]],
            )
            .unwrap()
        };
        let space = BlendSpace1D::new(
            vec![BlendSample { position: 1., clip: make(2., 2.) }, BlendSample { position: 3., clip: make(4., 8.) }],
            &skeleton,
        )
        .unwrap();
        let pose = space.sample(&skeleton, 2., 0.5, Playback::Loop).unwrap();
        assert_eq!(pose[0].translation, Vec3::X * 2.5);
        let reverse = space.sample(&skeleton, 0., -0.5, Playback::Loop).unwrap();
        assert_eq!(reverse[0].translation, Vec3::X);
        assert!(space.sample(&skeleton, f32::NAN, 0., Playback::Clamp).is_err());
    }
}
