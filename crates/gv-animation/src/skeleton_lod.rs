//! Reduced skeletons that retain selected joints and their ancestors.
use crate::{AnimationClip, AnimationError, Joint, Playback, Skeleton, SkinBinding, Transform};
use glam::Mat4;

/// Maps a reduced skeleton back to the original joint order.
/// Keeping ancestors preserves local transforms and model-space results.
#[derive(Clone)]
pub struct SkeletonLod {
    skeleton: Skeleton,
    source_indices: Vec<usize>,
    source_to_lod: Vec<Option<usize>>,
    skin_to_lod: Vec<Option<usize>>,
    source_joints: Vec<Joint>,
}

impl SkeletonLod {
    /// Select joints by source index. Ancestors are included automatically.
    pub fn new(source: &Skeleton, selected: &[usize]) -> Result<Self, AnimationError> {
        let joints = source.joints();
        if selected.is_empty() || selected.iter().any(|&i| i >= joints.len()) {
            return Err(AnimationError::JointCount);
        }
        let mut keep = vec![false; joints.len()];
        for &index in selected {
            let mut cursor = Some(index);
            while let Some(i) = cursor {
                if keep[i] {
                    break;
                }
                keep[i] = true;
                cursor = joints[i].parent;
            }
        }
        let mut source_indices = Vec::new();
        let mut source_to_lod = vec![None; joints.len()];
        let mut reduced: Vec<Joint> = Vec::new();
        for (i, joint) in joints.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            source_to_lod[i] = Some(reduced.len());
            source_indices.push(i);
            reduced.push(Joint {
                name: joint.name.clone(),
                parent: joint.parent.and_then(|p| source_to_lod[p]),
                rest: joint.rest,
            });
        }
        let mut skin_to_lod = source_to_lod.clone();
        for (i, joint) in joints.iter().enumerate() {
            if skin_to_lod[i].is_none() {
                skin_to_lod[i] = joint.parent.and_then(|p| skin_to_lod[p]);
            }
        }
        let source_joints = joints.to_vec();
        Ok(Self { skeleton: Skeleton::new(reduced)?, source_indices, source_to_lod, skin_to_lod, source_joints })
    }

    pub fn skeleton(&self) -> &Skeleton {
        &self.skeleton
    }

    pub fn source_indices(&self) -> &[usize] {
        &self.source_indices
    }

    /// Return the reduced index if this source joint was retained.
    pub fn lod_index(&self, source_index: usize) -> Option<usize> {
        self.source_to_lod.get(source_index).copied().flatten()
    }

    /// Return the retained joint or its nearest retained ancestor for skinning.
    pub fn skin_index(&self, source_index: usize) -> Option<usize> {
        self.skin_to_lod.get(source_index).copied().flatten()
    }

    /// Copy retained tracks and interpolation modes into a clip that can be
    /// sampled directly against the reduced skeleton.
    pub fn reduce_clip(&self, clip: &AnimationClip) -> Result<AnimationClip, AnimationError> {
        if clip.joint_count() != self.source_to_lod.len() {
            return Err(AnimationError::JointCount);
        }
        Ok(AnimationClip {
            duration: clip.duration,
            tracks: self.source_indices.iter().map(|&i| clip.tracks[i].clone()).collect(),
            steps: self.source_indices.iter().map(|&i| clip.steps[i]).collect(),
            cubic: self.source_indices.iter().map(|&i| clip.cubic[i].clone()).collect(),
        })
    }

    /// Build a binding in reduced joint order using the original inverse bind
    /// matrices. The source skeleton and binding must match this LOD.
    pub fn reduce_binding(&self, source: &Skeleton, binding: &SkinBinding) -> Result<SkinBinding, AnimationError> {
        if source.joints().len() != self.source_joints.len()
            || source
                .joints()
                .iter()
                .zip(&self.source_joints)
                .any(|(j, original)| j.name != original.name || j.parent != original.parent || j.rest != original.rest)
        {
            return Err(AnimationError::JointCount);
        }
        binding.validate_skeleton(source)?;
        let inverse_bind = self.source_indices.iter().map(|&i| binding.inverse_bind()[i]).collect();
        SkinBinding::from_inverse_bind(&self.skeleton, inverse_bind)
    }

    /// Remap skin influences to the nearest retained ancestor. Duplicate
    /// influences are combined and weights normalized. A removed root with
    /// positive weight cannot be remapped.
    pub fn remap_skin(&self, joints: [u16; 4], weights: [f32; 4]) -> Result<([u16; 4], [f32; 4]), AnimationError> {
        let sum: f32 = weights.iter().sum();
        if !sum.is_finite() || sum <= 0. || weights.iter().any(|&w| !w.is_finite() || w < 0.) {
            return Err(AnimationError::Influence);
        }
        let mut out_joints = [0; 4];
        let mut out_weights = [0.; 4];
        let mut count = 0;
        for (joint, weight) in joints.into_iter().zip(weights) {
            if weight == 0. {
                continue;
            }
            let mapped = self
                .skin_to_lod
                .get(usize::from(joint))
                .copied()
                .flatten()
                .and_then(|i| u16::try_from(i).ok())
                .ok_or(AnimationError::Influence)?;
            let slot = out_joints[..count].iter().position(|&j| j == mapped).unwrap_or(count);
            if slot == count {
                out_joints[slot] = mapped;
                count += 1;
            }
            out_weights[slot] += weight / sum;
        }
        Ok((out_joints, out_weights))
    }

    /// Gather local transforms into reusable storage. Errors clear the output.
    pub fn gather_pose(&self, source_pose: &[Transform], output: &mut Vec<Transform>) -> Result<(), AnimationError> {
        output.clear();
        if source_pose.len() != self.source_to_lod.len() {
            return Err(AnimationError::JointCount);
        }
        if self.source_indices.iter().any(|&i| !source_pose[i].valid()) {
            return Err(AnimationError::Transform);
        }
        output.extend(self.source_indices.iter().map(|&i| source_pose[i]));
        Ok(())
    }
}

/// Distance thresholds for a sequence of increasingly reduced skeletons.
/// Each boundary has separate enter and exit distances to prevent flicker.
pub struct LodDistances {
    boundaries: Vec<(f32, f32)>,
}

impl LodDistances {
    /// Boundaries are (distance to enter the coarser level, distance to return).
    /// Both distances must increase strictly across boundaries.
    pub fn new(boundaries: Vec<(f32, f32)>) -> Result<Self, AnimationError> {
        if boundaries.iter().any(|&(enter, exit)| !enter.is_finite() || !exit.is_finite() || exit < 0. || enter < exit)
            || boundaries.windows(2).any(|p| p[0].0 >= p[1].0 || p[0].1 >= p[1].1)
        {
            return Err(AnimationError::Clip);
        }
        Ok(Self { boundaries })
    }

    pub fn level_count(&self) -> usize {
        self.boundaries.len() + 1
    }

    /// Select a level from the previous level and camera distance in world units.
    /// Large camera movements can cross multiple boundaries in one update.
    pub fn select(&self, previous: usize, distance: f32) -> Result<usize, AnimationError> {
        if previous >= self.level_count() || !distance.is_finite() || distance < 0. {
            return Err(AnimationError::Clip);
        }
        let mut level = previous;
        while level < self.boundaries.len() && distance >= self.boundaries[level].0 {
            level += 1;
        }
        while level > 0 && distance < self.boundaries[level - 1].1 {
            level -= 1;
        }
        Ok(level)
    }
}

/// A cooked animation level with matching skeleton, clip and skin binding.
pub struct AnimationLod {
    pub layout: SkeletonLod,
    pub clip: AnimationClip,
    pub binding: SkinBinding,
}

/// Runtime levels ordered from finest to coarsest.
pub struct AnimationLodSet {
    distances: LodDistances,
    levels: Vec<AnimationLod>,
}

impl AnimationLodSet {
    /// Build all levels once. Each successive level must retain no more joints
    /// than the preceding level.
    pub fn new(
        skeleton: &Skeleton,
        clip: &AnimationClip,
        binding: &SkinBinding,
        selections: &[Vec<usize>],
        distances: LodDistances,
    ) -> Result<Self, AnimationError> {
        if selections.len() != distances.level_count() {
            return Err(AnimationError::JointCount);
        }
        let mut levels: Vec<AnimationLod> = Vec::with_capacity(selections.len());
        for selection in selections {
            let layout = SkeletonLod::new(skeleton, selection)?;
            if levels.last().is_some_and(|previous| layout.source_indices.len() > previous.layout.source_indices.len())
            {
                return Err(AnimationError::JointCount);
            }
            let clip = layout.reduce_clip(clip)?;
            let binding = layout.reduce_binding(skeleton, binding)?;
            levels.push(AnimationLod { layout, clip, binding });
        }
        Ok(Self { distances, levels })
    }

    pub fn level(&self, index: usize) -> Option<&AnimationLod> {
        self.levels.get(index)
    }

    pub fn select(&self, previous: usize, distance: f32) -> Result<usize, AnimationError> {
        self.distances.select(previous, distance)
    }

    /// Sample the chosen level directly into reusable pose and skinning buffers.
    /// Both outputs are cleared if evaluation fails.
    pub fn palette_into(
        &self,
        level: usize,
        time: f32,
        playback: Playback,
        pose: &mut Vec<Transform>,
        palette: &mut Vec<Mat4>,
    ) -> Result<(), AnimationError> {
        pose.clear();
        palette.clear();
        let result = (|| {
            let level = self.levels.get(level).ok_or(AnimationError::JointCount)?;
            level.clip.sample_into(level.layout.skeleton(), time, playback, pose)?;
            level.binding.palette_into(level.layout.skeleton(), pose, palette)
        })();
        if result.is_err() {
            pose.clear();
            palette.clear();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn binding_rejects_different_rest_pose_with_same_joint_names() {
        let make = |rest| Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest }]).unwrap();
        let source = make(Transform::IDENTITY);
        let changed = make(Transform { translation: Vec3::X, ..Transform::IDENTITY });
        let layout = SkeletonLod::new(&source, &[0]).unwrap();
        let binding = SkinBinding::from_rest(&changed).unwrap();
        assert!(layout.reduce_binding(&changed, &binding).is_err());
    }

    #[test]
    fn lod_set_evaluates_selected_level_and_clears_on_failure() {
        let source = Skeleton::new(
            (0..3)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: if i == 0 { None } else { Some(0) },
                    rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
                })
                .collect(),
        )
        .unwrap();
        let clip = AnimationClip::new(1., vec![vec![], vec![], vec![]]).unwrap();
        let binding = SkinBinding::from_rest(&source).unwrap();
        let set = AnimationLodSet::new(
            &source,
            &clip,
            &binding,
            &[vec![0, 1, 2], vec![1]],
            LodDistances::new(vec![(20., 15.)]).unwrap(),
        )
        .unwrap();
        let level = set.select(0, 30.).unwrap();
        let (mut pose, mut palette) = (Vec::new(), Vec::new());
        set.palette_into(level, 0.5, Playback::Loop, &mut pose, &mut palette).unwrap();
        assert_eq!(pose.len(), 2);
        assert_eq!(palette.len(), 2);
        assert!(set.palette_into(9, 0., Playback::Clamp, &mut pose, &mut palette).is_err());
        assert!(pose.is_empty() && palette.is_empty());
    }

    #[test]
    fn reduced_clip_preserves_selected_tracks_and_playback() {
        use crate::{Keyframe, Playback};
        let source = Skeleton::new(
            (0..3)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: if i == 0 { None } else { Some(0) },
                    rest: Transform::IDENTITY,
                })
                .collect(),
        )
        .unwrap();
        let tracks = (0..3)
            .map(|i| {
                vec![
                    Keyframe { time: 0., local: Transform::IDENTITY },
                    Keyframe { time: 1., local: Transform { translation: Vec3::X * i as f32, ..Transform::IDENTITY } },
                ]
            })
            .collect();
        let clip = AnimationClip::with_step_components(1., tracks, vec![[false; 3], [true; 3], [false; 3]]).unwrap();
        let lod = SkeletonLod::new(&source, &[2]).unwrap();
        let reduced = lod.reduce_clip(&clip).unwrap();
        for time in [-0.3, 0., 0.4, 1., 1.8] {
            let full = clip.sample(&source, time, Playback::Loop).unwrap();
            let sampled = reduced.sample(lod.skeleton(), time, Playback::Loop).unwrap();
            for (&i, transform) in lod.source_indices().iter().zip(sampled) {
                assert_eq!(full[i].translation, transform.translation);
                assert_eq!(full[i].rotation, transform.rotation);
            }
        }
    }

    #[test]
    fn distance_selection_holds_levels_in_hysteresis_band() {
        let distances = LodDistances::new(vec![(20., 15.), (60., 45.)]).unwrap();
        assert_eq!(distances.level_count(), 3);
        assert_eq!(distances.select(0, 19.).unwrap(), 0);
        assert_eq!(distances.select(0, 20.).unwrap(), 1);
        assert_eq!(distances.select(1, 17.).unwrap(), 1);
        assert_eq!(distances.select(1, 14.).unwrap(), 0);
        assert_eq!(distances.select(0, 100.).unwrap(), 2);
        assert_eq!(distances.select(2, 0.).unwrap(), 0);
        assert!(distances.select(3, 0.).is_err());
        assert!(distances.select(0, f32::NAN).is_err());
        assert!(LodDistances::new(vec![(10., 11.)]).is_err());
        assert!(LodDistances::new(vec![(10., 8.), (9., 7.)]).is_err());
    }

    #[test]
    fn reduced_binding_matches_selected_full_palette() {
        let source = Skeleton::new(
            (0..3)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: if i == 0 { None } else { Some(0) },
                    rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
                })
                .collect(),
        )
        .unwrap();
        let binding = SkinBinding::from_rest(&source).unwrap();
        let lod = SkeletonLod::new(&source, &[2]).unwrap();
        let reduced = lod.reduce_binding(&source, &binding).unwrap();
        let mut pose = source.rest_pose();
        pose[0].translation += Vec3::Y;
        let full = binding.palette(&source, &pose).unwrap();
        let mut gathered = Vec::new();
        lod.gather_pose(&pose, &mut gathered).unwrap();
        let actual = reduced.palette(lod.skeleton(), &gathered).unwrap();
        assert_eq!(actual, lod.source_indices().iter().map(|&i| full[i]).collect::<Vec<_>>());
    }

    #[test]
    fn remaps_removed_joints_and_combines_weights() {
        let source = Skeleton::new(
            (0..4)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: match i {
                        0 | 3 => None,
                        _ => Some(0),
                    },
                    rest: Transform::IDENTITY,
                })
                .collect(),
        )
        .unwrap();
        let lod = SkeletonLod::new(&source, &[1]).unwrap();
        let (joints, weights) = lod.remap_skin([1, 2, 0, 1], [2., 1., 1., 0.]).unwrap();
        assert_eq!(joints, [1, 0, 0, 0]);
        assert_eq!(weights, [0.5, 0.5, 0., 0.]);
        assert!(lod.remap_skin([3, 0, 0, 0], [1., 0., 0., 0.]).is_err());
        assert!(lod.remap_skin([0; 4], [f32::NAN, 0., 0., 0.]).is_err());
    }

    #[test]
    fn retains_ancestors_and_preserves_model_matrices() {
        let source = Skeleton::new(
            (0..5)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: match i {
                        0 => None,
                        1 | 2 => Some(0),
                        3 => Some(1),
                        _ => Some(2),
                    },
                    rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
                })
                .collect(),
        )
        .unwrap();
        let lod = SkeletonLod::new(&source, &[3, 3]).unwrap();
        assert_eq!(lod.source_indices(), &[0, 1, 3]);
        assert_eq!(lod.lod_index(3), Some(2));
        assert_eq!(lod.lod_index(2), None);
        let pose = source.rest_pose();
        let full = source.model_matrices(&pose).unwrap();
        let mut reduced = Vec::new();
        lod.gather_pose(&pose, &mut reduced).unwrap();
        let matrices = lod.skeleton().model_matrices(&reduced).unwrap();
        for (&index, matrix) in lod.source_indices().iter().zip(matrices) {
            assert_eq!(full[index], matrix);
        }
        assert!(lod.gather_pose(&[], &mut reduced).is_err());
        assert!(reduced.is_empty());
        assert!(SkeletonLod::new(&source, &[5]).is_err());
        assert!(SkeletonLod::new(&source, &[]).is_err());
    }
}
