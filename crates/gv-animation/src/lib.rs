//! Skeletal animation primitives for runtime pose evaluation.
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
pub mod blend_space;
pub mod bound_clip;
mod clip_codec;
pub mod events;
pub mod foot_plant;
pub mod grounded_ik;
pub mod ik;
pub mod motion_matching;
pub mod player;
pub mod retarget;
pub mod skeleton_lod;
pub mod sockets;
pub mod state_machine;
pub mod tick_budget;

#[derive(Debug, thiserror::Error)]
pub enum AnimationError {
    #[error("invalid transform")]
    Transform,
    #[error("invalid joint hierarchy")]
    Hierarchy,
    #[error("invalid clip or keyframes")]
    Clip,
    #[error("pose or clip does not match skeleton")]
    JointCount,
    #[error("invalid inverse bind matrix")]
    Bind,
    #[error("invalid blend weight or joint mask")]
    Weight,
    #[error("invalid skin vertex or influence")]
    Influence,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Transform {
    pub const IDENTITY: Self = Self { translation: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE };

    fn valid(self) -> bool {
        self.translation.is_finite()
            && self.rotation.is_finite()
            && self.rotation.is_normalized()
            && self.scale.is_finite()
            && self.scale.min_element() > 0.
    }

    fn interpolate(self, other: Self, t: f32) -> Self {
        let rotation = if self.rotation.dot(other.rotation) < 0. { -other.rotation } else { other.rotation };
        Self {
            translation: self.translation.lerp(other.translation, t),
            rotation: self.rotation.slerp(rotation, t).normalize(),
            scale: self.scale.lerp(other.scale, t),
        }
    }

    pub fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// Blend two local poses in joint order. An optional per-joint mask scales
/// the global weight, allowing upper- or lower-body layers.
pub fn blend_poses(
    a: &[Transform],
    b: &[Transform],
    weight: f32,
    mask: Option<&[f32]>,
) -> Result<Vec<Transform>, AnimationError> {
    let mut output = Vec::new();
    blend_poses_into(a, b, weight, mask, &mut output)?;
    Ok(output)
}

/// Blend into reusable storage. Errors clear the output.
pub fn blend_poses_into(
    a: &[Transform],
    b: &[Transform],
    weight: f32,
    mask: Option<&[f32]>,
    output: &mut Vec<Transform>,
) -> Result<(), AnimationError> {
    output.clear();
    if a.is_empty() || a.len() != b.len() || mask.is_some_and(|m| m.len() != a.len()) {
        return Err(AnimationError::JointCount);
    }
    let valid_weight = |w: f32| w.is_finite() && (0. ..=1.).contains(&w);
    if !valid_weight(weight) || mask.is_some_and(|m| m.iter().any(|&w| !valid_weight(w))) {
        return Err(AnimationError::Weight);
    }
    output.try_reserve(a.len().saturating_sub(output.len())).map_err(|_| AnimationError::Clip)?;
    let result: Result<(), AnimationError> = a
        .iter()
        .zip(b)
        .enumerate()
        .map(|(i, (&a, &b))| {
            if !a.valid() || !b.valid() {
                return Err(AnimationError::Transform);
            }
            let t = weight * mask.map_or(1., |m| m[i]);
            let result = if t == 0. {
                a
            } else if t == 1. {
                b
            } else {
                a.interpolate(b, t)
            };
            if result.valid() {
                Ok(result)
            } else {
                Err(AnimationError::Transform)
            }
        })
        .try_for_each(|local| {
            output.push(local?);
            Ok(())
        });
    if result.is_err() {
        output.clear();
    }
    result
}

/// Apply the local difference from `reference` to `layer` onto `base`.
/// Rotation deltas are post-multiplied in local space. Scale uses a ratio.
pub fn additive_pose(
    base: &[Transform],
    reference: &[Transform],
    layer: &[Transform],
    weight: f32,
    mask: Option<&[f32]>,
) -> Result<Vec<Transform>, AnimationError> {
    let mut output = Vec::new();
    additive_pose_into(base, reference, layer, weight, mask, &mut output)?;
    Ok(output)
}

/// Apply an additive pose into reusable storage. Errors clear the output.
pub fn additive_pose_into(
    base: &[Transform],
    reference: &[Transform],
    layer: &[Transform],
    weight: f32,
    mask: Option<&[f32]>,
    output: &mut Vec<Transform>,
) -> Result<(), AnimationError> {
    output.clear();
    if base.is_empty()
        || base.len() != reference.len()
        || base.len() != layer.len()
        || mask.is_some_and(|m| m.len() != base.len())
    {
        return Err(AnimationError::JointCount);
    }
    let valid_weight = |w: f32| w.is_finite() && (0. ..=1.).contains(&w);
    if !valid_weight(weight) || mask.is_some_and(|m| m.iter().any(|&w| !valid_weight(w))) {
        return Err(AnimationError::Weight);
    }
    output.try_reserve(base.len().saturating_sub(output.len())).map_err(|_| AnimationError::Clip)?;
    let result: Result<(), AnimationError> = base
        .iter()
        .zip(reference)
        .zip(layer)
        .enumerate()
        .map(|(i, ((&base, &reference), &layer))| {
            if !base.valid() || !reference.valid() || !layer.valid() {
                return Err(AnimationError::Transform);
            }
            let t = weight * mask.map_or(1., |m| m[i]);
            if t == 0. {
                return Ok(base);
            }
            let mut delta = reference.rotation.inverse() * layer.rotation;
            if delta.w < 0. {
                delta = -delta;
            }
            let result = Transform {
                translation: base.translation + (layer.translation - reference.translation) * t,
                rotation: (base.rotation * Quat::IDENTITY.slerp(delta, t)).normalize(),
                scale: base.scale * Vec3::ONE.lerp(layer.scale / reference.scale, t),
            };
            if result.valid() {
                Ok(result)
            } else {
                Err(AnimationError::Transform)
            }
        })
        .try_for_each(|transform| {
            output.push(transform?);
            Ok(())
        });
    if result.is_err() {
        output.clear();
    }
    result
}

#[derive(Debug, Clone)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub rest: Transform,
}

/// Parents must precede their children in the joint array.
#[derive(Clone)]
pub struct Skeleton {
    joints: Vec<Joint>,
}

impl Skeleton {
    pub fn new(joints: Vec<Joint>) -> Result<Self, AnimationError> {
        if joints.is_empty() {
            return Err(AnimationError::Hierarchy);
        }
        let mut names = std::collections::HashSet::new();
        for (index, joint) in joints.iter().enumerate() {
            if joint.name.is_empty() || !names.insert(&joint.name) || joint.parent.is_some_and(|p| p >= index) {
                return Err(AnimationError::Hierarchy);
            }
            if !joint.rest.valid() {
                return Err(AnimationError::Transform);
            }
        }
        Ok(Self { joints })
    }

    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    pub fn rest_pose(&self) -> Vec<Transform> {
        self.joints.iter().map(|j| j.rest).collect()
    }

    /// Convert local transforms to model-space matrices.
    pub fn model_matrices(&self, pose: &[Transform]) -> Result<Vec<Mat4>, AnimationError> {
        let mut matrices = Vec::new();
        self.model_matrices_into(pose, &mut matrices)?;
        Ok(matrices)
    }

    /// Write model-space matrices into a reusable buffer. Errors clear the buffer.
    pub fn model_matrices_into(&self, pose: &[Transform], matrices: &mut Vec<Mat4>) -> Result<(), AnimationError> {
        if pose.len() != self.joints.len() {
            matrices.clear();
            return Err(AnimationError::JointCount);
        }
        if matrices.try_reserve(pose.len().saturating_sub(matrices.len())).is_err() {
            matrices.clear();
            return Err(AnimationError::Clip);
        }
        matrices.clear();
        let result = (|| {
            for (joint, &local) in self.joints.iter().zip(pose) {
                if !local.valid() {
                    return Err(AnimationError::Transform);
                }
                let matrix = match joint.parent {
                    Some(parent) => matrices[parent] * local.matrix(),
                    None => local.matrix(),
                };
                if !matrix.is_finite() {
                    return Err(AnimationError::Transform);
                }
                matrices.push(matrix);
            }
            Ok(())
        })();
        if result.is_err() {
            matrices.clear();
        }
        result
    }
}

/// Inverse model-space bind matrices in skeleton joint order.
#[derive(Clone)]
pub struct SkinBinding {
    inverse_bind: Vec<Mat4>,
    joints: Vec<(String, Option<usize>)>,
}

/// CPU reference for linear blend skinning. Normal matrices are prepared once
/// per pose, including for joints with nonuniform scale.
pub struct SkinPalette {
    matrices: Vec<Mat4>,
    normals: Vec<Mat3>,
}

impl SkinPalette {
    pub fn new(matrices: Vec<Mat4>) -> Result<Self, AnimationError> {
        let mut normals = Vec::new();
        Self::normals_into(&matrices, &mut normals)?;
        Ok(Self { matrices, normals })
    }

    /// Replace the palette using its existing allocations. Errors clear both
    /// buffers, so an invalid pose cannot leave a stale palette active.
    pub fn update(&mut self, matrices: &[Mat4]) -> Result<(), AnimationError> {
        if self.matrices.try_reserve(matrices.len().saturating_sub(self.matrices.len())).is_err() {
            self.matrices.clear();
            self.normals.clear();
            return Err(AnimationError::Clip);
        }
        if let Err(error) = Self::normals_into(matrices, &mut self.normals) {
            self.matrices.clear();
            self.normals.clear();
            return Err(error);
        }
        self.matrices.clear();
        self.matrices.extend_from_slice(matrices);
        Ok(())
    }

    fn normals_into(matrices: &[Mat4], normals: &mut Vec<Mat3>) -> Result<(), AnimationError> {
        if matrices.is_empty() {
            normals.clear();
            return Err(AnimationError::JointCount);
        }
        if normals.try_reserve(matrices.len().saturating_sub(normals.len())).is_err() {
            normals.clear();
            return Err(AnimationError::Clip);
        }
        normals.clear();
        for &matrix in matrices {
            let linear = Mat3::from_mat4(matrix);
            let determinant = linear.determinant();
            if !matrix.is_finite()
                || !determinant.is_finite()
                || determinant == 0.
                || matrix.x_axis.w.abs() > 1e-5
                || matrix.y_axis.w.abs() > 1e-5
                || matrix.z_axis.w.abs() > 1e-5
                || (matrix.w_axis.w - 1.).abs() > 1e-5
            {
                normals.clear();
                return Err(AnimationError::Bind);
            }
            let normal = linear.inverse().transpose();
            if !normal.is_finite() {
                normals.clear();
                return Err(AnimationError::Bind);
            }
            normals.push(normal);
        }
        Ok(())
    }

    /// Skin a position and normal using four joint indices and nonnegative
    /// weights. Weights are normalized by their sum.
    pub fn vertex(
        &self,
        position: Vec3,
        normal: Vec3,
        joints: [u16; 4],
        weights: [f32; 4],
    ) -> Result<(Vec3, Vec3), AnimationError> {
        let sum: f32 = weights.iter().sum();
        if !position.is_finite()
            || !normal.is_finite()
            || normal.length_squared() == 0.
            || !sum.is_finite()
            || sum <= 0.
            || weights.iter().any(|w| !w.is_finite() || *w < 0.)
            || joints.iter().any(|&j| usize::from(j) >= self.matrices.len())
        {
            return Err(AnimationError::Influence);
        }
        let mut p = Vec3::ZERO;
        let mut n = Vec3::ZERO;
        for (joint, weight) in joints.into_iter().zip(weights) {
            if weight == 0. {
                continue;
            }
            let j = usize::from(joint);
            let w = weight / sum;
            p += self.matrices[j].transform_point3(position) * w;
            n += (self.normals[j] * normal) * w;
        }
        let n = n.try_normalize().ok_or(AnimationError::Influence)?;
        if !p.is_finite() {
            return Err(AnimationError::Influence);
        }
        Ok((p, n))
    }
}

impl SkinBinding {
    /// Use the skeleton rest pose as the bind pose.
    pub fn from_rest(skeleton: &Skeleton) -> Result<Self, AnimationError> {
        let matrices = skeleton.model_matrices(&skeleton.rest_pose())?;
        let mut inverse_bind = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            let determinant = matrix.determinant();
            if !determinant.is_finite() || determinant == 0. {
                return Err(AnimationError::Bind);
            }
            let inverse = matrix.inverse();
            if !inverse.is_finite() {
                return Err(AnimationError::Bind);
            }
            inverse_bind.push(inverse);
        }
        Self::from_inverse_bind(skeleton, inverse_bind)
    }

    /// Accept imported inverse bind matrices in skeleton joint order.
    /// Matrices must be finite, invertible and affine.
    pub fn from_inverse_bind(skeleton: &Skeleton, inverse_bind: Vec<Mat4>) -> Result<Self, AnimationError> {
        if inverse_bind.len() != skeleton.joints.len() {
            return Err(AnimationError::JointCount);
        }
        for &matrix in &inverse_bind {
            let determinant = matrix.determinant();
            let affine = matrix.x_axis.w.abs() <= 1e-5
                && matrix.y_axis.w.abs() <= 1e-5
                && matrix.z_axis.w.abs() <= 1e-5
                && (matrix.w_axis.w - 1.).abs() <= 1e-5;
            if !matrix.is_finite()
                || !affine
                || !determinant.is_finite()
                || determinant == 0.
                || !matrix.inverse().is_finite()
            {
                return Err(AnimationError::Bind);
            }
        }
        let joints = skeleton.joints.iter().map(|j| (j.name.clone(), j.parent)).collect();
        Ok(Self { inverse_bind, joints })
    }

    pub fn inverse_bind(&self) -> &[Mat4] {
        &self.inverse_bind
    }

    /// Build model-space skinning matrices for vertices in bind-pose model space.
    pub fn palette(&self, skeleton: &Skeleton, pose: &[Transform]) -> Result<Vec<Mat4>, AnimationError> {
        let mut matrices = Vec::new();
        self.palette_into(skeleton, pose, &mut matrices)?;
        Ok(matrices)
    }

    /// Rebuild the CPU skinning palette using reusable matrix and normal storage.
    pub fn skin_palette_into(
        &self,
        skeleton: &Skeleton,
        pose: &[Transform],
        scratch: &mut Vec<Mat4>,
        palette: &mut SkinPalette,
    ) -> Result<(), AnimationError> {
        let result = self.palette_into(skeleton, pose, scratch).and_then(|()| palette.update(scratch));
        if result.is_err() {
            scratch.clear();
            palette.matrices.clear();
            palette.normals.clear();
        }
        result
    }

    /// Build a palette in a reusable buffer. Errors clear the buffer.
    pub fn palette_into(
        &self,
        skeleton: &Skeleton,
        pose: &[Transform],
        matrices: &mut Vec<Mat4>,
    ) -> Result<(), AnimationError> {
        matrices.clear();
        self.validate_skeleton(skeleton)?;
        skeleton.model_matrices_into(pose, matrices)?;
        self.apply_inverse_bind(matrices)
    }

    fn validate_skeleton(&self, skeleton: &Skeleton) -> Result<(), AnimationError> {
        if skeleton.joints.len() != self.joints.len()
            || skeleton
                .joints
                .iter()
                .zip(&self.joints)
                .any(|(joint, (name, parent))| joint.name != *name || joint.parent != *parent)
        {
            return Err(AnimationError::JointCount);
        }
        Ok(())
    }

    fn apply_inverse_bind(&self, matrices: &mut Vec<Mat4>) -> Result<(), AnimationError> {
        for (model, inverse) in matrices.iter_mut().zip(&self.inverse_bind) {
            *model *= *inverse;
            if !model.is_finite() {
                matrices.clear();
                return Err(AnimationError::Bind);
            }
        }
        Ok(())
    }

    /// Build a palette from already evaluated model-space joints in skeleton order.
    /// The output is cleared on errors.
    pub fn palette_from_models_into(
        &self,
        skeleton: &Skeleton,
        models: &[Mat4],
        output: &mut Vec<Mat4>,
    ) -> Result<(), AnimationError> {
        output.clear();
        self.validate_skeleton(skeleton)?;
        if models.len() != self.inverse_bind.len() {
            return Err(AnimationError::JointCount);
        }
        if models.iter().any(|matrix| !matrix.is_finite()) {
            return Err(AnimationError::Bind);
        }
        output.try_reserve(models.len().saturating_sub(output.len())).map_err(|_| AnimationError::Clip)?;
        output.clear();
        output.extend_from_slice(models);
        self.apply_inverse_bind(output)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Keyframe {
    pub time: f32,
    pub local: Transform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Playback {
    Clamp,
    Loop,
}

/// Rigid motion in the starting root's local coordinate frame.
#[derive(Debug, Clone, Copy)]
pub struct RootMotion {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl RootMotion {
    const IDENTITY: Self = Self { translation: Vec3::ZERO, rotation: Quat::IDENTITY };

    /// Identity rigid motion.
    pub const NONE: Self = Self::IDENTITY;

    fn valid(self) -> bool {
        self.translation.is_finite() && self.rotation.is_finite() && self.rotation.is_normalized()
    }

    /// Compose consecutive local-space motions in playback order.
    pub fn then(self, next: Self) -> Result<Self, AnimationError> {
        if !self.valid() || !next.valid() {
            return Err(AnimationError::Transform);
        }
        let result = self.compose(next);
        if result.valid() {
            Ok(result)
        } else {
            Err(AnimationError::Transform)
        }
    }

    /// Reverse this rigid motion.
    pub fn inverted(self) -> Result<Self, AnimationError> {
        if !self.valid() {
            return Err(AnimationError::Transform);
        }
        let result = self.inverse();
        if result.valid() {
            Ok(result)
        } else {
            Err(AnimationError::Transform)
        }
    }

    /// Apply local rigid motion to an entity transform, preserving its scale.
    /// Translation is rotated by the entity orientation and uses world units.
    pub fn apply_to(self, entity: Transform) -> Result<Transform, AnimationError> {
        if !self.valid() || !entity.valid() {
            return Err(AnimationError::Transform);
        }
        let result = Transform {
            translation: entity.translation + entity.rotation * self.translation,
            rotation: (entity.rotation * self.rotation).normalize(),
            scale: entity.scale,
        };
        if result.valid() {
            Ok(result)
        } else {
            Err(AnimationError::Transform)
        }
    }

    fn from_transform(t: Transform) -> Self {
        Self { translation: t.translation, rotation: t.rotation }
    }

    fn compose(self, rhs: Self) -> Self {
        Self {
            translation: self.translation + self.rotation * rhs.translation,
            rotation: (self.rotation * rhs.rotation).normalize(),
        }
    }

    fn inverse(self) -> Self {
        let rotation = self.rotation.inverse();
        Self { translation: rotation * -self.translation, rotation }
    }

    fn power(self, exponent: i64) -> Self {
        let mut base = if exponent < 0 { self.inverse() } else { self };
        let mut n = exponent.unsigned_abs();
        let mut result = Self::IDENTITY;
        while n != 0 {
            if n & 1 != 0 {
                result = result.compose(base);
            }
            n >>= 1;
            if n != 0 {
                base = base.compose(base);
            }
        }
        result
    }
}

/// One optional keyframe track per joint. Empty tracks use the rest pose.
#[derive(Clone)]
pub struct AnimationClip {
    duration: f32,
    tracks: Vec<Vec<Keyframe>>,
    steps: Vec<[bool; 3]>,
    cubic: Vec<CubicComponents>,
}

/// glTF cubic Hermite key. Tangents are derivatives per second.
#[derive(Debug, Clone, Copy)]
pub struct CubicKey {
    pub time: f32,
    pub incoming: Vec4,
    pub value: Vec4,
    pub outgoing: Vec4,
}

#[derive(Default, Clone)]
pub struct CubicComponents {
    pub translation: Option<Vec<CubicKey>>,
    pub rotation: Option<Vec<CubicKey>>,
    pub scale: Option<Vec<CubicKey>>,
}

fn cubic_sample(keys: &[CubicKey], time: f32) -> Vec4 {
    let next = keys.partition_point(|key| key.time <= time);
    if next == 0 {
        return keys[0].value;
    }
    if next == keys.len() {
        return keys[next - 1].value;
    }
    let a = keys[next - 1];
    let b = keys[next];
    let dt = b.time - a.time;
    let t = (time - a.time) / dt;
    let t2 = t * t;
    let t3 = t2 * t;
    a.value * (2. * t3 - 3. * t2 + 1.)
        + a.outgoing * (dt * (t3 - 2. * t2 + t))
        + b.value * (-2. * t3 + 3. * t2)
        + b.incoming * (dt * (t3 - t2))
}

impl AnimationClip {
    /// Number of joint tracks expected by this clip.
    pub fn joint_count(&self) -> usize {
        self.tracks.len()
    }

    pub fn duration(&self) -> f32 {
        self.duration
    }

    pub fn new(duration: f32, tracks: Vec<Vec<Keyframe>>) -> Result<Self, AnimationError> {
        let steps = vec![[false; 3]; tracks.len()];
        Self::with_step_components(duration, tracks, steps)
    }

    /// Select step interpolation for translation, rotation and scale per joint.
    pub fn with_step_components(
        duration: f32,
        tracks: Vec<Vec<Keyframe>>,
        steps: Vec<[bool; 3]>,
    ) -> Result<Self, AnimationError> {
        if !duration.is_finite() || duration <= 0. || tracks.is_empty() || steps.len() != tracks.len() {
            return Err(AnimationError::Clip);
        }
        for track in &tracks {
            let mut previous = None;
            for key in track {
                if !key.time.is_finite()
                    || key.time < 0.
                    || key.time > duration
                    || previous.is_some_and(|p| key.time <= p)
                {
                    return Err(AnimationError::Clip);
                }
                if !key.local.valid() {
                    return Err(AnimationError::Transform);
                }
                previous = Some(key.time);
            }
        }
        let cubic = (0..tracks.len()).map(|_| CubicComponents::default()).collect();
        Ok(Self { duration, tracks, steps, cubic })
    }

    /// Attach exact cubic curves for selected components of each joint.
    pub fn with_cubic_components(mut self, cubic: Vec<CubicComponents>) -> Result<Self, AnimationError> {
        if cubic.len() != self.tracks.len() {
            return Err(AnimationError::JointCount);
        }
        for components in &cubic {
            for (kind, curve) in
                [&components.translation, &components.rotation, &components.scale].into_iter().enumerate()
            {
                let Some(keys) = curve else { continue };
                if keys.is_empty() {
                    return Err(AnimationError::Clip);
                }
                let mut previous = None;
                for key in keys {
                    if !key.time.is_finite()
                        || key.time < 0.
                        || key.time > self.duration
                        || previous.is_some_and(|t| key.time <= t)
                        || !key.incoming.is_finite()
                        || !key.value.is_finite()
                        || !key.outgoing.is_finite()
                        || (kind == 1 && (key.value.length_squared() - 1.).abs() > 0.001)
                        || (kind == 2 && key.value.truncate().min_element() <= 0.)
                    {
                        return Err(AnimationError::Clip);
                    }
                    previous = Some(key.time);
                }
            }
        }
        self.cubic = cubic;
        Ok(self)
    }

    pub fn sample(&self, skeleton: &Skeleton, time: f32, playback: Playback) -> Result<Vec<Transform>, AnimationError> {
        let mut pose = Vec::new();
        self.sample_into(skeleton, time, playback, &mut pose)?;
        Ok(pose)
    }

    /// Sample into a reusable pose buffer. On error the buffer is cleared.
    pub fn sample_into(
        &self,
        skeleton: &Skeleton,
        time: f32,
        playback: Playback,
        pose: &mut Vec<Transform>,
    ) -> Result<(), AnimationError> {
        let result = self.sample_into_inner(skeleton, time, playback, pose);
        if result.is_err() {
            pose.clear();
        }
        result
    }

    fn sample_into_inner(
        &self,
        skeleton: &Skeleton,
        time: f32,
        playback: Playback,
        pose: &mut Vec<Transform>,
    ) -> Result<(), AnimationError> {
        self.validate_skeleton(skeleton)?;
        if !time.is_finite() {
            return Err(AnimationError::Clip);
        }
        let time = match playback {
            Playback::Clamp => time.clamp(0., self.duration),
            Playback::Loop => time.rem_euclid(self.duration),
        };
        pose.try_reserve(self.tracks.len().saturating_sub(pose.len())).map_err(|_| AnimationError::Clip)?;
        pose.clear();
        for joint in 0..self.tracks.len() {
            pose.push(self.sample_joint_at(skeleton, joint, time)?);
        }
        Ok(())
    }

    pub(crate) fn validate_skeleton(&self, skeleton: &Skeleton) -> Result<(), AnimationError> {
        if self.tracks.len() == skeleton.joints.len() {
            Ok(())
        } else {
            Err(AnimationError::JointCount)
        }
    }

    /// Sample one joint in local space using the same interpolation as a pose.
    pub(crate) fn sample_joint(
        &self,
        skeleton: &Skeleton,
        joint: usize,
        time: f32,
    ) -> Result<Transform, AnimationError> {
        if self.tracks.len() != skeleton.joints.len() || joint >= self.tracks.len() {
            return Err(AnimationError::JointCount);
        }
        if !time.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.sample_joint_at(skeleton, joint, time.clamp(0., self.duration))
    }

    fn sample_joint_at(&self, skeleton: &Skeleton, joint: usize, time: f32) -> Result<Transform, AnimationError> {
        let track = &self.tracks[joint];
        let steps = self.steps[joint];
        let next = track.partition_point(|key| key.time <= time);
        let mut local = if track.is_empty() {
            skeleton.joints[joint].rest
        } else if next == 0 {
            track[0].local
        } else if next == track.len() {
            track[next - 1].local
        } else {
            let a = track[next - 1];
            let b = track[next];
            let mut local = a.local.interpolate(b.local, (time - a.time) / (b.time - a.time));
            if steps[0] {
                local.translation = a.local.translation;
            }
            if steps[1] {
                local.rotation = a.local.rotation;
            }
            if steps[2] {
                local.scale = a.local.scale;
            }
            local
        };
        {
            let curves = &self.cubic[joint];
            if let Some(keys) = &curves.translation {
                local.translation = cubic_sample(keys, time).truncate();
            }
            if let Some(keys) = &curves.scale {
                local.scale = cubic_sample(keys, time).truncate();
            }
            if let Some(keys) = &curves.rotation {
                let value = cubic_sample(keys, time).try_normalize().ok_or(AnimationError::Transform)?;
                local.rotation = Quat::from_array(value.to_array());
            }
            if !local.valid() {
                return Err(AnimationError::Transform);
            }
        }
        Ok(local)
    }

    /// Extract root translation and rotation between two times. Looping
    /// accumulates complete cycles, including for reverse playback. Scale is ignored.
    pub fn root_motion(
        &self,
        skeleton: &Skeleton,
        root: usize,
        from: f32,
        to: f32,
        playback: Playback,
    ) -> Result<RootMotion, AnimationError> {
        self.root_motion_precise(skeleton, root, f64::from(from), f64::from(to), playback)
    }

    /// Extract motion using unwrapped f64 times. Only the bounded clip phase
    /// is converted to f32 for keyframe sampling.
    pub fn root_motion_precise(
        &self,
        skeleton: &Skeleton,
        root: usize,
        from: f64,
        to: f64,
        playback: Playback,
    ) -> Result<RootMotion, AnimationError> {
        if skeleton.joints.get(root).is_none_or(|joint| joint.parent.is_some()) {
            return Err(AnimationError::Hierarchy);
        }
        if !from.is_finite() || !to.is_finite() {
            return Err(AnimationError::Clip);
        }
        let sample = |time| self.sample_joint(skeleton, root, time).map(RootMotion::from_transform);
        let start = sample(0.)?;
        let end = sample(self.duration)?;
        let cycle = start.inverse().compose(end);
        let phase_and_cycle = |time: f64| -> Result<(i64, RootMotion), AnimationError> {
            match playback {
                Playback::Clamp => Ok((0, sample(time.clamp(0., f64::from(self.duration)) as f32)?)),
                Playback::Loop => {
                    let cycles = (time / f64::from(self.duration)).floor();
                    if cycles.abs() > 1_000_000. {
                        return Err(AnimationError::Clip);
                    }
                    let phase = time.rem_euclid(f64::from(self.duration)) as f32;
                    Ok((cycles as i64, sample(phase)?))
                }
            }
        };
        let (from_cycle, from_pose) = phase_and_cycle(from)?;
        let (to_cycle, to_pose) = phase_and_cycle(to)?;
        // Cancel common cycles before composing to retain small frame deltas
        // even after a long-running loop has accumulated large displacement.
        let delta = from_pose
            .inverse()
            .compose(start)
            .compose(cycle.power(to_cycle - from_cycle))
            .compose(start.inverse())
            .compose(to_pose);
        if !delta.translation.is_finite() || !delta.rotation.is_finite() {
            return Err(AnimationError::Transform);
        }
        Ok(delta)
    }
}

#[cfg(test)]
mod model_palette_tests {
    use super::*;

    #[test]
    fn cached_models_produce_same_palette_and_clear_on_failure() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let pose = [Transform { translation: Vec3::X, ..Transform::IDENTITY }];
        let models = skeleton.model_matrices(&pose).unwrap();
        let expected = binding.palette(&skeleton, &pose).unwrap();
        let mut palette = Vec::new();
        binding.palette_from_models_into(&skeleton, &models, &mut palette).unwrap();
        assert_eq!(palette, expected);
        assert!(binding.palette_from_models_into(&skeleton, &[Mat4::NAN], &mut palette).is_err());
        assert!(palette.is_empty());
        assert!(binding.palette_from_models_into(&skeleton, &[], &mut palette).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn additive_pose_reuses_storage_and_clears_on_error() {
        let base = [Transform::IDENTITY; 2];
        let mut layer = base;
        layer[0].translation = Vec3::X * 2.;
        let mut output = Vec::with_capacity(2);
        additive_pose_into(&base, &base, &layer, 0.5, None, &mut output).unwrap();
        let storage = output.as_ptr();
        assert_eq!(output[0].translation, Vec3::X);
        additive_pose_into(&base, &base, &layer, 1., None, &mut output).unwrap();
        assert_eq!(storage, output.as_ptr());
        layer[1].scale = Vec3::ZERO;
        assert!(additive_pose_into(&base, &base, &layer, 1., None, &mut output).is_err());
        assert!(output.is_empty());
    }

    fn joint(name: &str, parent: Option<usize>) -> Joint {
        Joint { name: name.into(), parent, rest: Transform::IDENTITY }
    }

    #[test]
    fn single_joint_sampling_matches_pose_sampling() {
        let skeleton = Skeleton::new(vec![joint("root", None), joint("child", Some(0))]).unwrap();
        let moved = Transform { translation: Vec3::new(2., 1., 0.), ..Transform::IDENTITY };
        let clip = AnimationClip::with_step_components(
            1.,
            vec![vec![Keyframe { time: 0., local: Transform::IDENTITY }, Keyframe { time: 1., local: moved }], vec![]],
            vec![[true, false, false], [false; 3]],
        )
        .unwrap();
        for time in [0., 0.4, 1.] {
            let pose = clip.sample(&skeleton, time, Playback::Clamp).unwrap();
            for (joint, expected) in pose.iter().enumerate() {
                let actual = clip.sample_joint(&skeleton, joint, time).unwrap();
                assert_eq!(actual.translation, expected.translation);
                assert_eq!(actual.rotation, expected.rotation);
                assert_eq!(actual.scale, expected.scale);
            }
        }
    }

    #[test]
    fn cubic_rotation_normalizes_hermite_result() {
        let skeleton = Skeleton::new(vec![joint("root", None)]).unwrap();
        let curve = vec![
            CubicKey { time: 0., incoming: Vec4::ZERO, value: Vec4::W, outgoing: Vec4::X },
            CubicKey { time: 1., incoming: Vec4::ZERO, value: Vec4::new(0., 0.6, 0., 0.8), outgoing: Vec4::ZERO },
        ];
        let clip = AnimationClip::new(1., vec![vec![]])
            .unwrap()
            .with_cubic_components(vec![CubicComponents { rotation: Some(curve), ..Default::default() }])
            .unwrap();
        let pose = clip.sample(&skeleton, 0.5, Playback::Clamp).unwrap();
        assert!(pose[0].rotation.is_normalized());
        assert!(pose[0].rotation.x > 0.);
        assert!(pose[0].rotation.y > 0.);
    }

    #[test]
    fn cpu_skinning_blends_positions_and_inverse_transpose_normals() {
        let palette = SkinPalette::new(vec![
            Mat4::IDENTITY,
            Mat4::from_scale_rotation_translation(Vec3::new(2., 1., 1.), Quat::IDENTITY, Vec3::X * 2.),
        ])
        .unwrap();
        let (position, normal) =
            palette.vertex(Vec3::X, (Vec3::X + Vec3::Y).normalize(), [0, 1, 0, 0], [1., 1., 0., 0.]).unwrap();
        assert!(position.abs_diff_eq(Vec3::X * 2.5, 1e-5));
        assert!(normal.abs_diff_eq(Vec3::new(0.75, 1., 0.).normalize(), 1e-5));
        assert!(palette.vertex(Vec3::ZERO, Vec3::Y, [2, 0, 0, 0], [1., 0., 0., 0.]).is_err());
        assert!(palette.vertex(Vec3::ZERO, Vec3::Y, [0; 4], [0.; 4]).is_err());
        assert!(SkinPalette::new(vec![Mat4::ZERO]).is_err());
    }

    #[test]
    fn imported_inverse_bind_is_validated_and_used() {
        let skeleton = Skeleton::new(vec![joint("root", None)]).unwrap();
        let inverse = Mat4::from_translation(Vec3::NEG_X * 3.);
        let binding = SkinBinding::from_inverse_bind(&skeleton, vec![inverse]).unwrap();
        let palette = binding.palette(&skeleton, &skeleton.rest_pose()).unwrap();
        assert_eq!(palette[0].transform_point3(Vec3::ZERO), Vec3::NEG_X * 3.);
        assert!(SkinBinding::from_inverse_bind(&skeleton, vec![]).is_err());
        assert!(SkinBinding::from_inverse_bind(&skeleton, vec![Mat4::ZERO]).is_err());
        assert!(SkinBinding::from_inverse_bind(&skeleton, vec![Mat4::perspective_rh(1., 1., 0.1, 10.)]).is_err());
    }

    #[test]
    fn root_motion_accumulates_cycles_and_reverses() {
        let skeleton = Skeleton::new(vec![joint("root", None), joint("child", Some(0))]).unwrap();
        let clip = AnimationClip::new(
            2.,
            vec![
                vec![
                    Keyframe { time: 0., local: Transform { translation: Vec3::X * 5., ..Transform::IDENTITY } },
                    Keyframe { time: 2., local: Transform { translation: Vec3::X * 9., ..Transform::IDENTITY } },
                ],
                vec![],
            ],
        )
        .unwrap();
        let forward = clip.root_motion(&skeleton, 0, 1.5, 4.5, Playback::Loop).unwrap();
        assert!(forward.translation.abs_diff_eq(Vec3::X * 6., 1e-5));
        let reverse = clip.root_motion(&skeleton, 0, 4.5, 1.5, Playback::Loop).unwrap();
        assert!(reverse.translation.abs_diff_eq(-Vec3::X * 6., 1e-5));
        let negative = clip.root_motion(&skeleton, 0, -1., 0., Playback::Loop).unwrap();
        assert!(negative.translation.abs_diff_eq(Vec3::X * 2., 1e-5));
        assert!(clip.root_motion(&skeleton, 1, 0., 1., Playback::Clamp).is_err());
        assert!(clip.root_motion(&skeleton, 0, f32::NAN, 1., Playback::Loop).is_err());
    }

    #[test]
    fn root_motion_composes_turning_cycles() {
        let skeleton = Skeleton::new(vec![joint("root", None)]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![
                Keyframe { time: 0., local: Transform::IDENTITY },
                Keyframe {
                    time: 1.,
                    local: Transform {
                        translation: Vec3::X,
                        rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                        ..Transform::IDENTITY
                    },
                },
            ]],
        )
        .unwrap();
        let motion = clip.root_motion(&skeleton, 0, 0., 2., Playback::Loop).unwrap();
        assert!(motion.translation.abs_diff_eq(Vec3::X + Vec3::NEG_Z, 1e-5));
        assert!(motion.rotation.abs_diff_eq(Quat::from_rotation_y(std::f32::consts::PI), 1e-5));
    }

    #[test]
    fn additive_layers_apply_reference_relative_deltas() {
        let reference =
            Transform { translation: Vec3::Y, rotation: Quat::from_rotation_x(0.4), scale: Vec3::splat(2.) };
        let layer = Transform {
            translation: Vec3::Y + Vec3::X * 2.,
            rotation: reference.rotation * Quat::from_rotation_y(0.6),
            scale: Vec3::splat(4.),
        };
        let base = Transform { rotation: Quat::from_rotation_z(0.3), ..Transform::IDENTITY };
        let out = additive_pose(&[base, base], &[reference; 2], &[layer; 2], 0.5, Some(&[1., 0.])).unwrap();
        assert!(out[0].translation.abs_diff_eq(Vec3::X, 1e-5));
        assert!(out[0].scale.abs_diff_eq(Vec3::splat(1.5), 1e-5));
        assert!(out[0].rotation.abs_diff_eq(base.rotation * Quat::from_rotation_y(0.3), 1e-5));
        assert_eq!(out[1].translation, base.translation);
        assert!(additive_pose(&[base], &[reference], &[layer], -0.1, None).is_err());
        assert!(additive_pose(&[base], &[reference], &[], 1., None).is_err());
    }

    #[test]
    fn blend_masks_preserve_unaffected_joints_and_validate_inputs() {
        let a = vec![Transform::IDENTITY; 2];
        let b = vec![Transform { translation: Vec3::X * 4., rotation: -Quat::IDENTITY, scale: Vec3::splat(3.) }; 2];
        let blended = blend_poses(&a, &b, 0.5, Some(&[1., 0.])).unwrap();
        assert_eq!(blended[0].translation, Vec3::X * 2.);
        assert_eq!(blended[0].scale, Vec3::splat(2.));
        assert!(blended[0].rotation.abs_diff_eq(Quat::IDENTITY, 1e-6));
        assert_eq!(blended[1].translation, Vec3::ZERO);
        assert!(blend_poses(&a, &b, f32::NAN, None).is_err());
        assert!(blend_poses(&a, &b, 0.5, Some(&[1., -1.])).is_err());
        assert!(blend_poses(&a, &b[..1], 0.5, None).is_err());
    }

    #[test]
    fn skin_palette_cancels_bind_pose_and_tracks_motion() {
        let root = joint("root", None);
        let mut child = joint("child", Some(0));
        child.rest.translation = Vec3::Y * 2.;
        let skeleton = Skeleton::new(vec![root, child]).unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let mut pose = skeleton.rest_pose();
        for matrix in binding.palette(&skeleton, &pose).unwrap() {
            assert!(matrix.abs_diff_eq(Mat4::IDENTITY, 1e-5));
        }
        pose[0].translation = Vec3::X;
        pose[1].translation += Vec3::Y;
        let palette = binding.palette(&skeleton, &pose).unwrap();
        assert!(palette[0].transform_point3(Vec3::ZERO).abs_diff_eq(Vec3::X, 1e-5));
        assert!(palette[1].transform_point3(Vec3::Y * 2.).abs_diff_eq(Vec3::X + Vec3::Y * 3., 1e-5));
        let other = Skeleton::new(vec![joint("other", None), joint("child", Some(0))]).unwrap();
        assert!(binding.palette(&other, &pose).is_err());
        assert!(binding.palette(&skeleton, &pose[..1]).is_err());
    }

    #[test]
    fn validates_hierarchy_and_composes_local_poses() {
        assert!(Skeleton::new(vec![joint("root", Some(0))]).is_err());
        assert!(Skeleton::new(vec![joint("root", None), joint("root", Some(0))]).is_err());
        let skeleton = Skeleton::new(vec![joint("root", None), joint("child", Some(0))]).unwrap();
        let mut pose = skeleton.rest_pose();
        pose[0].translation = Vec3::X;
        pose[1].translation = Vec3::Y;
        let matrices = skeleton.model_matrices(&pose).unwrap();
        assert_eq!(matrices[1].transform_point3(Vec3::ZERO), Vec3::X + Vec3::Y);
        assert!(skeleton.model_matrices(&pose[..1]).is_err());
    }

    #[test]
    fn samples_clamped_looped_and_shortest_rotation() {
        let skeleton = Skeleton::new(vec![joint("root", None), joint("child", Some(0))]).unwrap();
        let end = Transform { translation: Vec3::X * 4., rotation: -Quat::IDENTITY, ..Transform::IDENTITY };
        let clip = AnimationClip::new(
            2.,
            vec![vec![Keyframe { time: 0., local: Transform::IDENTITY }, Keyframe { time: 2., local: end }], vec![]],
        )
        .unwrap();
        let pose = clip.sample(&skeleton, 1., Playback::Clamp).unwrap();
        assert_eq!(pose[0].translation, Vec3::X * 2.);
        assert!(pose[0].rotation.abs_diff_eq(Quat::IDENTITY, 1e-6));
        assert_eq!(pose[1].translation, Vec3::ZERO);
        assert_eq!(clip.sample(&skeleton, -1., Playback::Loop).unwrap()[0].translation, Vec3::X * 2.);
        assert_eq!(clip.sample(&skeleton, 5., Playback::Clamp).unwrap()[0].translation, Vec3::X * 4.);
        assert!(clip.sample(&skeleton, f32::NAN, Playback::Loop).is_err());
    }

    #[test]
    fn rejects_invalid_keys_and_transforms() {
        let key = Keyframe { time: 0., local: Transform::IDENTITY };
        assert!(AnimationClip::new(1., vec![vec![key, key]]).is_err());
        assert!(AnimationClip::new(1., vec![vec![Keyframe { time: 2., ..key }]]).is_err());
        let bad = Transform { scale: Vec3::ZERO, ..Transform::IDENTITY };
        assert!(AnimationClip::new(1., vec![vec![Keyframe { local: bad, ..key }]]).is_err());
    }

    #[test]
    fn palette_reuses_storage_and_clears_on_error() {
        let skeleton = Skeleton::new(vec![joint("root", None), joint("child", Some(0))]).unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let mut pose = skeleton.rest_pose();
        pose[0].translation = Vec3::X;
        let expected = binding.palette(&skeleton, &pose).unwrap();
        let mut output = Vec::with_capacity(8);
        let pointer = output.as_ptr();
        binding.palette_into(&skeleton, &pose, &mut output).unwrap();
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(output, expected);
        pose[1].scale = Vec3::ZERO;
        assert!(binding.palette_into(&skeleton, &pose, &mut output).is_err());
        assert!(output.is_empty());
        assert!(output.capacity() >= 8);
        assert!(binding.palette_into(&skeleton, &[], &mut output).is_err());
        assert!(output.is_empty());
    }

    #[test]
    fn cpu_skin_palette_reuses_storage_and_rejects_invalid_poses() {
        let skeleton = Skeleton::new(vec![joint("root", None), joint("child", Some(0))]).unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let mut pose = skeleton.rest_pose();
        let mut scratch = Vec::new();
        let mut palette = SkinPalette::new(vec![Mat4::IDENTITY; 2]).unwrap();
        let matrices = palette.matrices.as_ptr();
        let normals = palette.normals.as_ptr();
        pose[0].translation = Vec3::X;
        binding.skin_palette_into(&skeleton, &pose, &mut scratch, &mut palette).unwrap();
        assert_eq!(palette.matrices.as_ptr(), matrices);
        assert_eq!(palette.normals.as_ptr(), normals);
        let (position, _) = palette.vertex(Vec3::ZERO, Vec3::Y, [0; 4], [1., 0., 0., 0.]).unwrap();
        assert_eq!(position, Vec3::X);
        pose[1].scale = Vec3::ZERO;
        assert!(binding.skin_palette_into(&skeleton, &pose, &mut scratch, &mut palette).is_err());
        assert!(palette.matrices.is_empty() && palette.normals.is_empty() && scratch.is_empty());
        assert!(palette.vertex(Vec3::ZERO, Vec3::Y, [0; 4], [1., 0., 0., 0.]).is_err());
    }

    #[test]
    fn sampling_reuses_pose_storage_and_clears_on_error() {
        let skeleton = Skeleton::new(vec![joint("root", None)]).unwrap();
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let mut output = Vec::with_capacity(8);
        let pointer = output.as_ptr();
        clip.sample_into(&skeleton, 0., Playback::Loop, &mut output).unwrap();
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(output.len(), 1);
        assert!(clip.sample_into(&skeleton, f32::NAN, Playback::Loop, &mut output).is_err());
        assert!(output.is_empty());
        assert!(output.capacity() >= 8);
    }
}

#[cfg(test)]
mod root_motion_application_tests {
    use super::*;

    #[test]
    fn local_motion_composes_and_inverts() {
        let turn = RootMotion { translation: Vec3::X, rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2) };
        let step = RootMotion { translation: Vec3::X, rotation: Quat::IDENTITY };
        let combined = turn.then(step).unwrap();
        let entity = Transform {
            translation: Vec3::new(3., 4., 5.),
            rotation: Quat::from_rotation_z(0.7),
            scale: Vec3::splat(2.),
        };
        let sequential = step.apply_to(turn.apply_to(entity).unwrap()).unwrap();
        let direct = combined.apply_to(entity).unwrap();
        assert!(sequential.translation.abs_diff_eq(direct.translation, 1e-5));
        assert!(sequential.rotation.abs_diff_eq(direct.rotation, 1e-5));
        assert_eq!(direct.scale, entity.scale);
        let restored = combined.inverted().unwrap().apply_to(direct).unwrap();
        assert!(restored.translation.abs_diff_eq(entity.translation, 1e-5));
        assert!(restored.rotation.abs_diff_eq(entity.rotation, 1e-5));
    }

    #[test]
    fn invalid_motion_is_rejected() {
        let invalid = RootMotion { translation: Vec3::NAN, rotation: Quat::IDENTITY };
        assert!(invalid.apply_to(Transform::IDENTITY).is_err());
        assert!(RootMotion::NONE.then(invalid).is_err());
        assert!(invalid.inverted().is_err());
    }
}
