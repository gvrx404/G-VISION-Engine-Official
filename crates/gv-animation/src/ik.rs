//! Model-space two-bone inverse kinematics for directly connected joints.
use crate::{AnimationError, Skeleton, Transform};
use glam::{Mat4, Quat, Vec3};

/// Reusable model-space matrices for constraint evaluation.
#[derive(Default)]
pub struct ConstraintScratch {
    matrices: Vec<Mat4>,
}

/// A model-space constraint evaluated in the order supplied by the caller.
#[derive(Debug, Clone, Copy)]
pub enum Constraint {
    LookAt { joint: usize, local_axis: Vec3, target: Vec3, weight: f32 },
    AlignAxis { joint: usize, local_axis: Vec3, direction: Vec3, weight: f32 },
    TwoBone { root: usize, middle: usize, tip: usize, target: Vec3, pole: Vec3, weight: f32 },
}

// Parents precede children in a validated skeleton. Preserve the unchanged
// prefix when a constraint modifies a joint's local rotation.
fn update_matrices_from(
    skeleton: &Skeleton,
    pose: &[Transform],
    matrices: &mut [Mat4],
    first: usize,
) -> Result<(), AnimationError> {
    for i in first..pose.len() {
        // Joint order is topological but sibling subtrees may be interleaved.
        // Only recompute descendants of the modified joint.
        let mut ancestor = Some(i);
        while ancestor.is_some_and(|index| index > first) {
            ancestor = skeleton.joints()[ancestor.unwrap()].parent;
        }
        if ancestor != Some(first) {
            continue;
        }
        let local = pose[i];
        if !local.valid() {
            return Err(AnimationError::Transform);
        }
        let matrix = match skeleton.joints()[i].parent {
            Some(parent) => matrices[parent] * local.matrix(),
            None => local.matrix(),
        };
        if !matrix.is_finite() {
            return Err(AnimationError::Transform);
        }
        matrices[i] = matrix;
    }
    Ok(())
}

/// Apply constraints in order. Each constraint sees the previous result.
/// On failure the caller's original pose remains unchanged.
pub fn apply_constraints(
    skeleton: &Skeleton,
    pose: &[Transform],
    constraints: &[Constraint],
) -> Result<Vec<Transform>, AnimationError> {
    let mut result = Vec::new();
    apply_constraints_into(skeleton, pose, constraints, &mut result, &mut ConstraintScratch::default())?;
    Ok(result)
}

/// Apply constraints using reusable output and matrix storage. Errors clear output.
pub fn apply_constraints_into(
    skeleton: &Skeleton,
    pose: &[Transform],
    constraints: &[Constraint],
    result: &mut Vec<Transform>,
    scratch: &mut ConstraintScratch,
) -> Result<(), AnimationError> {
    result.clear();
    let evaluated = (|| {
        skeleton.model_matrices_into(pose, &mut scratch.matrices)?;
        result.extend_from_slice(pose);
        for &constraint in constraints {
            match constraint {
                Constraint::LookAt { joint, local_axis, target, weight } => {
                    look_at_mut(skeleton, result, joint, local_axis, target, weight, &mut scratch.matrices)?
                }
                Constraint::AlignAxis { joint, local_axis, direction, weight } => {
                    align_axis_mut(skeleton, result, joint, local_axis, direction, weight, &mut scratch.matrices)?
                }
                Constraint::TwoBone { root, middle, tip, target, pole, weight } => {
                    two_bone_mut(skeleton, result, root, middle, tip, target, pole, weight, &mut scratch.matrices)?
                }
            }
        }
        Ok(())
    })();
    if evaluated.is_err() {
        result.clear();
    }
    evaluated
}

/// Aim a joint's local axis at a model-space point using the shortest rotation.
/// Ancestors and the joint must have uniform scale. The input pose is unchanged.
pub fn look_at(
    skeleton: &Skeleton,
    pose: &[Transform],
    joint: usize,
    local_axis: Vec3,
    target: Vec3,
    weight: f32,
) -> Result<Vec<Transform>, AnimationError> {
    let mut result = pose.to_vec();
    let mut matrices = skeleton.model_matrices(&result)?;
    look_at_mut(skeleton, &mut result, joint, local_axis, target, weight, &mut matrices)?;
    Ok(result)
}

fn look_at_mut(
    skeleton: &Skeleton,
    pose: &mut [Transform],
    joint: usize,
    local_axis: Vec3,
    target: Vec3,
    weight: f32,
    matrices: &mut [Mat4],
) -> Result<(), AnimationError> {
    if joint >= skeleton.joints().len() {
        return Err(AnimationError::Hierarchy);
    }
    if !target.is_finite() {
        return Err(AnimationError::Transform);
    }
    let position = matrices[joint].transform_point3(Vec3::ZERO);
    align_axis_mut(skeleton, pose, joint, local_axis, target - position, weight, matrices)
}

/// Align a joint's local axis to a model-space direction.
#[allow(clippy::too_many_arguments)]
pub fn align_axis(
    skeleton: &Skeleton,
    pose: &[Transform],
    joint: usize,
    local_axis: Vec3,
    direction: Vec3,
    weight: f32,
) -> Result<Vec<Transform>, AnimationError> {
    let mut output = pose.to_vec();
    let mut matrices = skeleton.model_matrices(&output)?;
    align_axis_mut(skeleton, &mut output, joint, local_axis, direction, weight, &mut matrices)?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn align_axis_mut(
    skeleton: &Skeleton,
    pose: &mut [Transform],
    joint: usize,
    local_axis: Vec3,
    direction: Vec3,
    weight: f32,
    matrices: &mut [Mat4],
) -> Result<(), AnimationError> {
    let joints = skeleton.joints();
    if joint >= joints.len() {
        return Err(AnimationError::Hierarchy);
    }
    if !weight.is_finite() || !(0. ..=1.).contains(&weight) {
        return Err(AnimationError::Weight);
    }
    let axis = local_axis.try_normalize().ok_or(AnimationError::Transform)?;
    if !direction.is_finite() {
        return Err(AnimationError::Transform);
    }
    let mut ancestor = Some(joint);
    while let Some(i) = ancestor {
        let scale = pose[i].scale;
        if scale.max_element() - scale.min_element() > 1e-5 * scale.max_element() {
            return Err(AnimationError::Transform);
        }
        ancestor = joints[i].parent;
    }
    if weight == 0. {
        return Ok(());
    }
    let direction = direction.try_normalize().ok_or(AnimationError::Transform)?;
    let current = matrices[joint].transform_vector3(axis).try_normalize().ok_or(AnimationError::Transform)?;
    let parent = joints[joint].parent.map_or(Quat::IDENTITY, |i| matrices[i].to_scale_rotation_translation().1);
    let delta = Quat::from_rotation_arc(current, direction);
    let mut rotation = (parent.inverse() * delta * parent * pose[joint].rotation).normalize();
    if pose[joint].rotation.dot(rotation) < 0. {
        rotation = -rotation;
    }
    pose[joint].rotation = pose[joint].rotation.slerp(rotation, weight).normalize();
    update_matrices_from(skeleton, pose, matrices, joint)?;
    Ok(())
}

/// Solve a root–middle–tip chain toward a model-space target. The pole is a
/// model-space point guiding the bend. Returns a new local pose. Uniform scale
/// is required along the chain and its ancestors. Unreachable targets are
/// clamped to the chain's reach. Weight blends the solved rotations locally.
#[allow(clippy::too_many_arguments)]
pub fn two_bone(
    skeleton: &Skeleton,
    pose: &[Transform],
    root: usize,
    middle: usize,
    tip: usize,
    target: Vec3,
    pole: Vec3,
    weight: f32,
) -> Result<Vec<Transform>, AnimationError> {
    let mut solved = pose.to_vec();
    let mut matrices = skeleton.model_matrices(&solved)?;
    two_bone_mut(skeleton, &mut solved, root, middle, tip, target, pole, weight, &mut matrices)?;
    Ok(solved)
}

#[allow(clippy::too_many_arguments)]
fn two_bone_mut(
    skeleton: &Skeleton,
    pose: &mut [Transform],
    root: usize,
    middle: usize,
    tip: usize,
    target: Vec3,
    pole: Vec3,
    weight: f32,
    matrices: &mut [Mat4],
) -> Result<(), AnimationError> {
    let joints = skeleton.joints();
    if joints.get(middle).and_then(|j| j.parent) != Some(root)
        || joints.get(tip).and_then(|j| j.parent) != Some(middle)
        || root >= joints.len()
    {
        return Err(AnimationError::Hierarchy);
    }
    if !weight.is_finite() || !(0. ..=1.).contains(&weight) {
        return Err(AnimationError::Weight);
    }
    if !target.is_finite() || !pole.is_finite() {
        return Err(AnimationError::Transform);
    }
    let mut ancestor = Some(tip);
    while let Some(i) = ancestor {
        let s = pose[i].scale;
        if (s.max_element() - s.min_element()) > 1e-5 * s.max_element() {
            return Err(AnimationError::Transform);
        }
        ancestor = joints[i].parent;
    }
    let position = |i: usize| matrices[i].transform_point3(Vec3::ZERO);
    let a = position(root);
    let b = position(middle);
    let c = position(tip);
    let upper = a.distance(b);
    let lower = b.distance(c);
    if !upper.is_finite() || !lower.is_finite() || upper.min(lower) < 1e-6 {
        return Err(AnimationError::Transform);
    }
    if weight == 0. {
        return Ok(());
    }
    let target_distance = target.distance(a);
    if !target_distance.is_finite() {
        return Err(AnimationError::Transform);
    }
    let direction = (target - a).try_normalize().or_else(|| (c - a).try_normalize()).unwrap_or(Vec3::X);
    let bend = |v: Vec3| (v - direction * v.dot(direction)).try_normalize();
    let side = bend(pole - a).or_else(|| bend(b - a)).unwrap_or_else(|| direction.any_orthonormal_vector());
    let distance = target_distance.clamp((upper - lower).abs().max(1e-6), upper + lower);
    let along = ((upper * upper - lower * lower + distance * distance) / (2. * distance)).clamp(-upper, upper);
    let elbow = a + direction * along + side * (upper * upper - along * along).max(0.).sqrt();
    let endpoint = a + direction * distance;
    if !elbow.is_finite() || !endpoint.is_finite() {
        return Err(AnimationError::Transform);
    }
    let original_root = pose[root].rotation;
    let original_middle = pose[middle].rotation;
    let rotate = |local: Quat, parent: Quat, from: Vec3, to: Vec3| -> Result<Quat, AnimationError> {
        let from = from.try_normalize().ok_or(AnimationError::Transform)?;
        let to = to.try_normalize().ok_or(AnimationError::Transform)?;
        let delta = Quat::from_rotation_arc(from, to);
        let result = (parent.inverse() * delta * parent * local).normalize();
        result.is_finite().then_some(result).ok_or(AnimationError::Transform)
    };
    let parent_rotation = joints[root].parent.map_or(Quat::IDENTITY, |i| matrices[i].to_scale_rotation_translation().1);
    pose[root].rotation = rotate(original_root, parent_rotation, b - a, elbow - a)?;
    update_matrices_from(skeleton, pose, matrices, root)?;
    let mid = matrices[middle].transform_point3(Vec3::ZERO);
    let end = matrices[tip].transform_point3(Vec3::ZERO);
    let mid_parent = matrices[root].to_scale_rotation_translation().1;
    pose[middle].rotation = rotate(original_middle, mid_parent, end - mid, endpoint - mid)?;
    for i in [root, middle] {
        let original = if i == root { original_root } else { original_middle };
        let mut q = pose[i].rotation;
        if original.dot(q) < 0. {
            q = -q;
        }
        pose[i].rotation = original.slerp(q, weight).normalize();
    }
    update_matrices_from(skeleton, pose, matrices, root)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Joint;

    fn chain() -> Skeleton {
        Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint {
                name: "middle".into(),
                parent: Some(0),
                rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
            },
            Joint {
                name: "tip".into(),
                parent: Some(1),
                rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
            },
        ])
        .unwrap()
    }

    #[test]
    fn updating_matrix_suffix_matches_full_evaluation() {
        let skeleton = chain();
        let mut pose = skeleton.rest_pose();
        pose[0].rotation = Quat::from_rotation_y(0.4);
        let mut matrices = skeleton.model_matrices(&pose).unwrap();
        pose[1].rotation = Quat::from_rotation_z(0.8);
        update_matrices_from(&skeleton, &pose, &mut matrices, 1).unwrap();
        let expected = skeleton.model_matrices(&pose).unwrap();
        for (actual, expected) in matrices.iter().zip(expected) {
            assert_eq!(*actual, expected);
        }
    }

    #[test]
    fn subtree_update_preserves_interleaved_siblings() {
        let joint = |name: &str, parent| Joint {
            name: name.into(),
            parent,
            rest: Transform { translation: Vec3::X, ..Transform::IDENTITY },
        };
        let skeleton = Skeleton::new(vec![
            joint("root", None),
            joint("left", Some(0)),
            joint("right", Some(0)),
            joint("left child", Some(1)),
            joint("right child", Some(2)),
        ])
        .unwrap();
        let mut pose = skeleton.rest_pose();
        let mut matrices = skeleton.model_matrices(&pose).unwrap();
        let right = [matrices[2], matrices[4]];
        pose[1].rotation = Quat::from_rotation_z(0.8);
        update_matrices_from(&skeleton, &pose, &mut matrices, 1).unwrap();
        assert_eq!([matrices[2], matrices[4]], right);
        let full = skeleton.model_matrices(&pose).unwrap();
        for (a, b) in matrices.iter().zip(full) {
            assert!(a.abs_diff_eq(b, 1e-6));
        }
    }

    #[test]
    fn reaches_target_and_respects_pole() {
        let skeleton = chain();
        let pose = skeleton.rest_pose();
        let target = Vec3::new(1., 1., 0.);
        for pole in [Vec3::Z, -Vec3::Z] {
            let solved = two_bone(&skeleton, &pose, 0, 1, 2, target, pole, 1.).unwrap();
            let matrices = skeleton.model_matrices(&solved).unwrap();
            assert!(matrices[2].transform_point3(Vec3::ZERO).distance(target) < 1e-4);
            assert!(matrices[1].transform_point3(Vec3::ZERO).dot(pole) > 0.);
        }
    }

    #[test]
    fn clamps_reach_and_validates_inputs() {
        let skeleton = chain();
        let pose = skeleton.rest_pose();
        let solved = two_bone(&skeleton, &pose, 0, 1, 2, Vec3::X * 10., Vec3::Y, 1.).unwrap();
        let tip = skeleton.model_matrices(&solved).unwrap()[2].transform_point3(Vec3::ZERO);
        assert!(tip.distance(Vec3::X * 2.) < 1e-4);
        let unchanged = two_bone(&skeleton, &pose, 0, 1, 2, Vec3::Y, Vec3::Z, 0.).unwrap();
        assert_eq!(unchanged[0].rotation, pose[0].rotation);
        assert!(two_bone(&skeleton, &pose, 0, 2, 1, Vec3::Y, Vec3::Z, 1.).is_err());
        assert!(two_bone(&skeleton, &pose, 0, 1, 2, Vec3::Y, Vec3::Z, f32::NAN).is_err());
    }

    #[test]
    fn look_at_handles_parent_rotation_and_invalid_target() {
        let skeleton = chain();
        let mut pose = skeleton.rest_pose();
        pose[0].rotation = Quat::from_rotation_y(0.8);
        let before = skeleton.model_matrices(&pose).unwrap();
        let position = before[1].transform_point3(Vec3::ZERO);
        let disabled = look_at(&skeleton, &pose, 1, Vec3::X, position, 0.).unwrap();
        assert_eq!(disabled[1].rotation, pose[1].rotation);
        assert!(look_at(&skeleton, &pose, 1, Vec3::ZERO, position, 0.).is_err());
        let solved = look_at(&skeleton, &pose, 1, Vec3::X, position + Vec3::Y, 1.).unwrap();
        let matrix = skeleton.model_matrices(&solved).unwrap()[1];
        assert!(matrix.transform_vector3(Vec3::X).normalize().distance(Vec3::Y) < 1e-4);
        assert!(look_at(&skeleton, &pose, 1, Vec3::X, position, 1.).is_err());
        assert!(look_at(&skeleton, &pose, 1, Vec3::ZERO, Vec3::Y, 1.).is_err());
    }

    #[test]
    fn axis_alignment_uses_model_direction_after_parent_rotation() {
        let skeleton = chain();
        let mut pose = skeleton.rest_pose();
        pose[0].rotation = Quat::from_rotation_y(0.8);
        let aligned = align_axis(&skeleton, &pose, 1, Vec3::X, Vec3::Z, 1.).unwrap();
        let axis = skeleton.model_matrices(&aligned).unwrap()[1].transform_vector3(Vec3::X).normalize();
        assert!(axis.distance(Vec3::Z) < 1e-5);
        let constraint = Constraint::AlignAxis { joint: 1, local_axis: Vec3::X, direction: Vec3::Z, weight: 1. };
        let stacked = apply_constraints(&skeleton, &pose, &[constraint]).unwrap();
        assert!(stacked[1].rotation.abs_diff_eq(aligned[1].rotation, 1e-5));
        assert!(align_axis(&skeleton, &pose, 1, Vec3::X, Vec3::ZERO, 1.).is_err());
        assert!(align_axis(&skeleton, &pose, 1, Vec3::X, Vec3::ZERO, 0.).is_ok());
    }

    #[test]
    fn constraint_stack_is_ordered_and_preserves_input_on_failure() {
        let skeleton = chain();
        let pose = skeleton.rest_pose();
        let aim = Constraint::LookAt { joint: 0, local_axis: Vec3::X, target: Vec3::Y, weight: 1. };
        let solved = apply_constraints(&skeleton, &pose, &[aim]).unwrap();
        let end = skeleton.model_matrices(&solved).unwrap()[2].transform_point3(Vec3::ZERO);
        assert!(end.distance(Vec3::Y * 2.) < 1e-4);
        let invalid = Constraint::LookAt { joint: 99, local_axis: Vec3::X, target: Vec3::Y, weight: 1. };
        assert!(apply_constraints(&skeleton, &pose, &[aim, invalid]).is_err());
        assert_eq!(pose[0].rotation, Quat::IDENTITY);
    }

    #[test]
    fn constraint_buffers_reuse_storage_and_clear_on_error() {
        let skeleton = chain();
        let pose = skeleton.rest_pose();
        let aim = Constraint::LookAt { joint: 0, local_axis: Vec3::X, target: Vec3::Y, weight: 1. };
        let mut output = Vec::with_capacity(8);
        let pointer = output.as_ptr();
        let mut scratch = ConstraintScratch::default();
        apply_constraints_into(&skeleton, &pose, &[aim], &mut output, &mut scratch).unwrap();
        let matrices = scratch.matrices.as_ptr();
        apply_constraints_into(&skeleton, &pose, &[aim], &mut output, &mut scratch).unwrap();
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(scratch.matrices.as_ptr(), matrices);
        let invalid = Constraint::LookAt { joint: 99, local_axis: Vec3::X, target: Vec3::Y, weight: 1. };
        assert!(apply_constraints_into(&skeleton, &pose, &[aim, invalid], &mut output, &mut scratch).is_err());
        assert!(output.is_empty());
    }
}
