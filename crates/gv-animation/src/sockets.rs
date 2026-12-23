//! Joint attachment sockets for weapons, props and other scene objects.
use crate::{AnimationError, Skeleton, Transform};
use glam::Mat4;
use std::collections::HashSet;

pub struct SocketDefinition {
    pub name: String,
    pub joint: String,
    pub local: Transform,
}

struct Socket {
    name: String,
    joint: usize,
    local: Mat4,
}

/// Resolved against a skeleton's joint order at construction.
pub struct SocketSet {
    sockets: Vec<Socket>,
    joint_count: usize,
}

impl SocketSet {
    pub fn new(skeleton: &Skeleton, definitions: Vec<SocketDefinition>) -> Result<Self, AnimationError> {
        let mut names = HashSet::new();
        let mut sockets = Vec::with_capacity(definitions.len());
        for definition in definitions {
            if definition.name.is_empty() || !names.insert(definition.name.clone()) {
                return Err(AnimationError::Hierarchy);
            }
            if !definition.local.valid() {
                return Err(AnimationError::Transform);
            }
            let joint =
                skeleton.joints().iter().position(|j| j.name == definition.joint).ok_or(AnimationError::Hierarchy)?;
            sockets.push(Socket { name: definition.name, joint, local: definition.local.matrix() });
        }
        Ok(Self { sockets, joint_count: skeleton.joints().len() })
    }

    /// Resolve a socket using model-space joint matrices in the original skeleton order.
    pub fn model_matrix(&self, name: &str, joints: &[Mat4]) -> Result<Option<Mat4>, AnimationError> {
        if joints.len() != self.joint_count {
            return Err(AnimationError::JointCount);
        }
        let Some(socket) = self.sockets.iter().find(|s| s.name == name) else { return Ok(None) };
        let matrix = joints[socket.joint] * socket.local;
        if !matrix.is_finite() {
            return Err(AnimationError::Transform);
        }
        Ok(Some(matrix))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Joint, Transform};
    use glam::Vec3;

    #[test]
    fn resolves_joint_relative_offsets() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "hand".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let definition = SocketDefinition {
            name: "grip".into(),
            joint: "hand".into(),
            local: Transform { translation: Vec3::X, ..Transform::IDENTITY },
        };
        let sockets = SocketSet::new(&skeleton, vec![definition]).unwrap();
        let joints = [Mat4::from_translation(Vec3::Y)];
        let matrix = sockets.model_matrix("grip", &joints).unwrap().unwrap();
        assert_eq!(matrix.transform_point3(Vec3::ZERO), Vec3::X + Vec3::Y);
        assert!(sockets.model_matrix("unknown", &joints).unwrap().is_none());
        assert!(sockets.model_matrix("grip", &[]).is_err());
        assert!(sockets.model_matrix("grip", &[Mat4::NAN]).is_err());
    }

    #[test]
    fn rejects_duplicate_and_unknown_sockets() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let make =
            |joint: &str| SocketDefinition { name: "socket".into(), joint: joint.into(), local: Transform::IDENTITY };
        assert!(SocketSet::new(&skeleton, vec![make("missing")]).is_err());
        assert!(SocketSet::new(&skeleton, vec![make("root"), make("root")]).is_err());
    }
}
