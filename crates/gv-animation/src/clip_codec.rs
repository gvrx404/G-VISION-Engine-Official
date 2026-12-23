//! Versioned little-endian cooked animation clips.
use crate::{AnimationClip, AnimationError, CubicComponents, CubicKey, Keyframe, Transform};
use glam::{Quat, Vec3, Vec4};

const MAX_JOINTS: usize = 4096;
const MAX_KEYS: usize = 1_000_000;
const MAX_BYTES: usize = 64 * 1024 * 1024;

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], AnimationError> {
        let (head, tail) = self.0.split_at_checked(N).ok_or(AnimationError::Clip)?;
        self.0 = tail;
        head.try_into().map_err(|_| AnimationError::Clip)
    }

    fn count(&mut self) -> Result<usize, AnimationError> {
        Ok(u32::from_le_bytes(self.take()?) as usize)
    }

    fn number(&mut self) -> Result<f32, AnimationError> {
        Ok(f32::from_le_bytes(self.take()?))
    }

    fn vec4(&mut self) -> Result<Vec4, AnimationError> {
        Ok(Vec4::new(self.number()?, self.number()?, self.number()?, self.number()?))
    }
}

fn write_numbers(output: &mut Vec<u8>, numbers: impl IntoIterator<Item = f32>) {
    for number in numbers {
        output.extend_from_slice(&number.to_le_bytes());
    }
}

impl AnimationClip {
    /// Encode a bounded, versioned clip including component interpolation modes.
    pub fn to_cooked_bytes(&self) -> Result<Vec<u8>, AnimationError> {
        if self.tracks.len() > MAX_JOINTS {
            return Err(AnimationError::Clip);
        }
        let mut total = 0usize;
        let mut size = 12usize;
        for (track, cubic) in self.tracks.iter().zip(&self.cubic) {
            total = total.checked_add(track.len()).ok_or(AnimationError::Clip)?;
            size = size
                .checked_add(8)
                .and_then(|n| n.checked_add(track.len().checked_mul(44)?))
                .ok_or(AnimationError::Clip)?;
            for curve in [&cubic.translation, &cubic.rotation, &cubic.scale].into_iter().flatten() {
                total = total.checked_add(curve.len()).ok_or(AnimationError::Clip)?;
                size = size
                    .checked_add(4)
                    .and_then(|n| n.checked_add(curve.len().checked_mul(52)?))
                    .ok_or(AnimationError::Clip)?;
            }
        }
        if total > MAX_KEYS || size > MAX_BYTES {
            return Err(AnimationError::Clip);
        }
        let mut bytes = Vec::with_capacity(size);
        bytes.extend_from_slice(b"GAC1");
        write_numbers(&mut bytes, [self.duration]);
        bytes.extend_from_slice(&(self.tracks.len() as u32).to_le_bytes());
        for ((track, steps), cubic) in self.tracks.iter().zip(&self.steps).zip(&self.cubic) {
            bytes.push(u8::from(steps[0]) | u8::from(steps[1]) << 1 | u8::from(steps[2]) << 2);
            bytes.extend_from_slice(&(track.len() as u32).to_le_bytes());
            for key in track {
                write_numbers(&mut bytes, [key.time]);
                write_numbers(&mut bytes, key.local.translation.to_array());
                write_numbers(&mut bytes, key.local.rotation.to_array());
                write_numbers(&mut bytes, key.local.scale.to_array());
            }
            for curve in [&cubic.translation, &cubic.rotation, &cubic.scale] {
                bytes.push(u8::from(curve.is_some()));
                if let Some(keys) = curve {
                    bytes.extend_from_slice(&(keys.len() as u32).to_le_bytes());
                    for key in keys {
                        write_numbers(&mut bytes, [key.time]);
                        write_numbers(&mut bytes, key.incoming.to_array());
                        write_numbers(&mut bytes, key.value.to_array());
                        write_numbers(&mut bytes, key.outgoing.to_array());
                    }
                }
            }
        }
        debug_assert_eq!(bytes.len(), size);
        Ok(bytes)
    }

    /// Decode one complete clip. Counts and payload size are checked before allocation.
    pub fn from_cooked_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        if bytes.len() > MAX_BYTES {
            return Err(AnimationError::Clip);
        }
        let mut reader = Reader(bytes);
        if reader.take::<4>()? != *b"GAC1" {
            return Err(AnimationError::Clip);
        }
        let duration = reader.number()?;
        let joints = reader.count()?;
        if joints == 0 || joints > MAX_JOINTS || joints > reader.0.len() / 8 {
            return Err(AnimationError::Clip);
        }
        let mut tracks = Vec::with_capacity(joints);
        let mut steps = Vec::with_capacity(joints);
        let mut cubic = Vec::with_capacity(joints);
        let mut remaining = MAX_KEYS;
        let mut count_keys = |reader: &mut Reader<'_>, stride: usize| -> Result<usize, AnimationError> {
            let count = reader.count()?;
            if count > remaining || count > reader.0.len() / stride {
                return Err(AnimationError::Clip);
            }
            remaining -= count;
            Ok(count)
        };
        for _ in 0..joints {
            let flags = reader.take::<1>()?[0];
            if flags > 7 {
                return Err(AnimationError::Clip);
            }
            steps.push([flags & 1 != 0, flags & 2 != 0, flags & 4 != 0]);
            let count = count_keys(&mut reader, 44)?;
            let mut track = Vec::with_capacity(count);
            for _ in 0..count {
                let time = reader.number()?;
                let translation = Vec3::new(reader.number()?, reader.number()?, reader.number()?);
                let rotation = Quat::from_array(reader.vec4()?.to_array());
                let scale = Vec3::new(reader.number()?, reader.number()?, reader.number()?);
                track.push(Keyframe { time, local: Transform { translation, rotation, scale } });
            }
            tracks.push(track);
            let mut components = CubicComponents::default();
            for curve in [&mut components.translation, &mut components.rotation, &mut components.scale] {
                match reader.take::<1>()?[0] {
                    0 => {}
                    1 => {
                        let count = count_keys(&mut reader, 52)?;
                        let mut keys = Vec::with_capacity(count);
                        for _ in 0..count {
                            keys.push(CubicKey {
                                time: reader.number()?,
                                incoming: reader.vec4()?,
                                value: reader.vec4()?,
                                outgoing: reader.vec4()?,
                            });
                        }
                        *curve = Some(keys);
                    }
                    _ => return Err(AnimationError::Clip),
                }
            }
            cubic.push(components);
        }
        if !reader.0.is_empty() {
            return Err(AnimationError::Clip);
        }
        Self::with_step_components(duration, tracks, steps)?.with_cubic_components(cubic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Joint, Playback, Skeleton};

    #[test]
    fn cooked_clip_round_trips_step_and_cubic_components() {
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let keys = vec![
            Keyframe { time: 0., local: Transform::IDENTITY },
            Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
        ];
        let curve = vec![
            CubicKey { time: 0., incoming: Vec4::ZERO, value: Vec4::ZERO, outgoing: Vec4::X },
            CubicKey { time: 1., incoming: Vec4::X, value: Vec4::X, outgoing: Vec4::ZERO },
        ];
        let clip = AnimationClip::with_step_components(1., vec![keys], vec![[false, true, false]])
            .unwrap()
            .with_cubic_components(vec![CubicComponents { translation: Some(curve), ..Default::default() }])
            .unwrap();
        let bytes = clip.to_cooked_bytes().unwrap();
        let decoded = AnimationClip::from_cooked_bytes(&bytes).unwrap();
        assert_eq!(decoded.to_cooked_bytes().unwrap(), bytes);
        let a = clip.sample(&skeleton, 0.35, Playback::Clamp).unwrap();
        let b = decoded.sample(&skeleton, 0.35, Playback::Clamp).unwrap();
        assert_eq!(a[0].translation, b[0].translation);
        assert_eq!(a[0].rotation, b[0].rotation);
        for end in 0..bytes.len() {
            assert!(AnimationClip::from_cooked_bytes(&bytes[..end]).is_err());
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(AnimationClip::from_cooked_bytes(&trailing).is_err());
    }

    #[test]
    fn rejects_untrusted_counts_and_flags() {
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let bytes = clip.to_cooked_bytes().unwrap();
        let mut bad = bytes.clone();
        bad[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(AnimationClip::from_cooked_bytes(&bad).is_err());
        bad = bytes.clone();
        bad[12] = 8;
        assert!(AnimationClip::from_cooked_bytes(&bad).is_err());
        bad = bytes;
        bad[13..17].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(AnimationClip::from_cooked_bytes(&bad).is_err());
    }
}
