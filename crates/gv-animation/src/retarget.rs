//! Name-based skeleton compatibility and local-space pose transfer.
use crate::{AnimationError, Skeleton, Transform};
use std::collections::HashMap;

/// Target joints without a source and joints whose parent relationships differ.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompatibilityReport {
    pub missing: Vec<String>,
    pub hierarchy_mismatches: Vec<String>,
}

impl CompatibilityReport {
    pub fn is_compatible(&self) -> bool {
        self.missing.is_empty() && self.hierarchy_mismatches.is_empty()
    }
}

pub fn compatibility(source: &Skeleton, target: &Skeleton) -> CompatibilityReport {
    let names: HashMap<_, _> = source.joints().iter().enumerate().map(|(i, j)| (j.name.as_str(), i)).collect();
    let mut report = CompatibilityReport { missing: Vec::new(), hierarchy_mismatches: Vec::new() };
    for joint in target.joints() {
        let Some(&index) = names.get(joint.name.as_str()) else {
            report.missing.push(joint.name.clone());
            continue;
        };
        let source_parent = source.joints()[index].parent.map(|p| source.joints()[p].name.as_str());
        let target_parent = joint.parent.map(|p| target.joints()[p].name.as_str());
        if source_parent != target_parent {
            report.hierarchy_mismatches.push(joint.name.clone());
        }
    }
    report
}

/// An immutable mapping built against a specific pair of skeletons.
pub struct RetargetMap {
    source_rest: Vec<Transform>,
    target_rest: Vec<Transform>,
    indices: Vec<usize>,
}

impl RetargetMap {
    /// Require matching names and parent names for every target joint.
    pub fn new(source: &Skeleton, target: &Skeleton) -> Result<Self, CompatibilityReport> {
        let report = compatibility(source, target);
        if !report.is_compatible() {
            return Err(report);
        }
        let names: HashMap<_, _> = source.joints().iter().enumerate().map(|(i, j)| (j.name.as_str(), i)).collect();
        let indices = target.joints().iter().map(|j| names[j.name.as_str()]).collect();
        Ok(Self { source_rest: source.rest_pose(), target_rest: target.rest_pose(), indices })
    }

    /// Estimate translation multipliers from corresponding local bone lengths.
    /// Root joints and zero-length source bones use the supplied root scale.
    pub fn translation_scales(&self, root_scale: f32) -> Result<Vec<f32>, AnimationError> {
        if !root_scale.is_finite() || root_scale <= 0. {
            return Err(AnimationError::Transform);
        }
        self.indices
            .iter()
            .zip(&self.target_rest)
            .map(|(&index, target)| {
                let length = self.source_rest[index].translation.length();
                let scale = if length > 1e-6 { target.translation.length() / length } else { root_scale };
                if !scale.is_finite() || scale <= 0. {
                    return Err(AnimationError::Transform);
                }
                Ok(scale)
            })
            .collect()
    }

    /// Transfer local rest-relative translation, rotation and scale into reusable storage.
    /// This assumes matching local axes. Errors clear the output.
    pub fn pose_into(&self, pose: &[Transform], output: &mut Vec<Transform>) -> Result<(), AnimationError> {
        self.pose_with_translation_scales_into(pose, None, output)
    }

    /// Transfer with optional per-target-joint scaling of rest-relative
    /// translations. Rotations and scale channels keep their usual mapping.
    pub fn pose_with_translation_scales_into(
        &self,
        pose: &[Transform],
        translation_scales: Option<&[f32]>,
        output: &mut Vec<Transform>,
    ) -> Result<(), AnimationError> {
        output.clear();
        if translation_scales.is_some_and(|scales| {
            scales.len() != self.indices.len() || scales.iter().any(|s| !s.is_finite() || *s <= 0.)
        }) {
            return Err(AnimationError::Transform);
        }
        if pose.len() != self.source_rest.len() {
            return Err(AnimationError::JointCount);
        }
        let result = (|| {
            for (joint, (&index, &target)) in self.indices.iter().zip(&self.target_rest).enumerate() {
                let source = self.source_rest[index];
                let animated = pose[index];
                if !animated.valid() {
                    return Err(AnimationError::Transform);
                }
                let mut delta = source.rotation.inverse() * animated.rotation;
                if delta.w < 0. {
                    delta = -delta;
                }
                let mapped = Transform {
                    translation: target.translation
                        + (animated.translation - source.translation) * translation_scales.map_or(1., |s| s[joint]),
                    rotation: (target.rotation * delta).normalize(),
                    scale: target.scale * (animated.scale / source.scale),
                };
                if !mapped.valid() {
                    return Err(AnimationError::Transform);
                }
                output.push(mapped);
            }
            Ok(())
        })();
        if result.is_err() {
            output.clear();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Joint;
    use glam::{Quat, Vec3};

    fn joint(name: &str, parent: Option<usize>, x: f32) -> Joint {
        Joint {
            name: name.into(),
            parent,
            rest: Transform { translation: Vec3::new(x, 0., 0.), ..Transform::IDENTITY },
        }
    }

    #[test]
    fn scales_rest_relative_translations_in_target_order() {
        let source = Skeleton::new(vec![joint("root", None, 0.), joint("arm", Some(0), 1.)]).unwrap();
        let target = Skeleton::new(vec![joint("root", None, 0.), joint("arm", Some(0), 2.)]).unwrap();
        let mapping = RetargetMap::new(&source, &target).unwrap();
        let scales = mapping.translation_scales(3.).unwrap();
        assert_eq!(scales, [3., 2.]);
        let mut pose = source.rest_pose();
        pose[0].translation += glam::Vec3::Y;
        pose[1].translation += glam::Vec3::Y;
        let mut output = Vec::new();
        mapping.pose_with_translation_scales_into(&pose, Some(&scales), &mut output).unwrap();
        assert_eq!(output[0].translation, glam::Vec3::Y * 3.);
        assert_eq!(output[1].translation, glam::Vec3::X * 2. + glam::Vec3::Y * 2.);
        assert!(mapping.pose_with_translation_scales_into(&pose, Some(&[1., f32::NAN]), &mut output).is_err());
        assert!(output.is_empty());
        assert!(mapping.translation_scales(0.).is_err());
    }

    #[test]
    fn reports_missing_and_different_parents() {
        let source = Skeleton::new(vec![joint("root", None, 0.), joint("arm", Some(0), 1.)]).unwrap();
        let target =
            Skeleton::new(vec![joint("root", None, 0.), joint("arm", None, 2.), joint("hand", Some(1), 1.)]).unwrap();
        let report = compatibility(&source, &target);
        assert_eq!(report.missing, ["hand"]);
        assert_eq!(report.hierarchy_mismatches, ["arm"]);
        assert!(RetargetMap::new(&source, &target).is_err());
    }

    #[test]
    fn transfers_rest_relative_motion_in_target_order() {
        let source =
            Skeleton::new(vec![joint("root", None, 0.), joint("left", Some(0), 1.), joint("right", Some(0), -1.)])
                .unwrap();
        let target =
            Skeleton::new(vec![joint("root", None, 0.), joint("right", Some(0), -3.), joint("left", Some(0), 4.)])
                .unwrap();
        let mapping = RetargetMap::new(&source, &target).unwrap();
        let mut pose = source.rest_pose();
        pose[1].translation.x += 2.;
        pose[1].rotation = Quat::from_rotation_y(0.5);
        pose[1].scale = Vec3::splat(2.);
        let mut result = Vec::new();
        mapping.pose_into(&pose, &mut result).unwrap();
        assert_eq!(result[1].translation.x, -3.);
        assert_eq!(result[2].translation.x, 6.);
        assert_eq!(result[2].scale, Vec3::splat(2.));
        assert!(result[2].rotation.abs_diff_eq(pose[1].rotation, 0.00001));
        pose[1].translation.x = f32::NAN;
        assert!(mapping.pose_into(&pose, &mut result).is_err());
        assert!(result.is_empty());
        assert!(mapping.pose_into(&[], &mut result).is_err());
    }
}
