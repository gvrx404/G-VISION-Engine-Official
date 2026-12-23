//! Cooked clips bound to an exact skeleton layout and rest pose.
use crate::{AnimationClip, AnimationError, Skeleton};

const MAX_JOINTS: usize = 4096;
const MAX_NAME_BYTES: usize = 1024;

fn skeleton_layout(skeleton: &Skeleton) -> Result<Vec<u8>, AnimationError> {
    if skeleton.joints().len() > MAX_JOINTS {
        return Err(AnimationError::JointCount);
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(skeleton.joints().len() as u32).to_le_bytes());
    for joint in skeleton.joints() {
        if joint.name.len() > MAX_NAME_BYTES {
            return Err(AnimationError::Hierarchy);
        }
        bytes.extend_from_slice(&(joint.name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(joint.name.as_bytes());
        let parent = joint.parent.map_or(u32::MAX, |index| index as u32);
        bytes.extend_from_slice(&parent.to_le_bytes());
        for value in joint
            .rest
            .translation
            .to_array()
            .into_iter()
            .chain(joint.rest.rotation.to_array())
            .chain(joint.rest.scale.to_array())
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// Encode a clip with the skeleton layout used during import.
pub fn encode(clip: &AnimationClip, skeleton: &Skeleton) -> Result<Vec<u8>, AnimationError> {
    if clip.joint_count() != skeleton.joints().len() {
        return Err(AnimationError::JointCount);
    }
    let layout = skeleton_layout(skeleton)?;
    let clip = clip.to_cooked_bytes()?;
    let mut output = Vec::with_capacity(8 + layout.len() + clip.len());
    output.extend_from_slice(b"GAB1");
    output.extend_from_slice(&(layout.len() as u32).to_le_bytes());
    output.extend_from_slice(&layout);
    output.extend_from_slice(&clip);
    Ok(output)
}

/// Decode only when the supplied skeleton has the same joints and rest pose.
pub fn decode(bytes: &[u8], skeleton: &Skeleton) -> Result<AnimationClip, AnimationError> {
    let (header, body) = bytes.split_at_checked(8).ok_or(AnimationError::Clip)?;
    if &header[..4] != b"GAB1" {
        return Err(AnimationError::Clip);
    }
    let length = u32::from_le_bytes(header[4..8].try_into().map_err(|_| AnimationError::Clip)?) as usize;
    let (layout, clip) = body.split_at_checked(length).ok_or(AnimationError::Clip)?;
    if layout != skeleton_layout(skeleton)? {
        return Err(AnimationError::Hierarchy);
    }
    let clip = AnimationClip::from_cooked_bytes(clip)?;
    if clip.joint_count() != skeleton.joints().len() {
        return Err(AnimationError::JointCount);
    }
    Ok(clip)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Joint, Transform};
    use glam::Vec3;

    #[test]
    fn rejects_same_count_with_different_joint_or_rest_pose() {
        let make = |name: &str, translation| {
            Skeleton::new(vec![Joint {
                name: name.into(),
                parent: None,
                rest: Transform { translation, ..Transform::IDENTITY },
            }])
            .unwrap()
        };
        let skeleton = make("root", Vec3::ZERO);
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let bytes = encode(&clip, &skeleton).unwrap();
        assert!(decode(&bytes, &skeleton).is_ok());
        assert!(decode(&bytes, &make("other", Vec3::ZERO)).is_err());
        assert!(decode(&bytes, &make("root", Vec3::X)).is_err());
        for end in 0..bytes.len() {
            assert!(decode(&bytes[..end], &skeleton).is_err());
        }
        let mut invalid = bytes;
        invalid[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&invalid, &skeleton).is_err());
    }
}
