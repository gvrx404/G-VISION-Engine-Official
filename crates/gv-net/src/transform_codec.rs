//! Quantized ECS transforms for component replication.
use crate::replication::ReplicationError;
use glam::{Quat, Vec3};
use gv_ecs::Transform;

/// Both peers must use the same origin and position step for a given component.
#[derive(Debug, Clone, Copy)]
pub struct TransformCodec {
    origin: Vec3,
    position_step: f32,
}

impl TransformCodec {
    pub const BYTES: usize = 32;

    pub fn new(origin: Vec3, position_step: f32) -> Result<Self, ReplicationError> {
        if !origin.is_finite() || !position_step.is_finite() || position_step <= 0. {
            return Err(ReplicationError::Format);
        }
        Ok(Self { origin, position_step })
    }

    /// Quantize position to signed grid coordinates and rotation to signed
    /// 16-bit quaternion components. Scale retains full precision.
    pub fn encode(&self, transform: &Transform) -> Result<Vec<u8>, ReplicationError> {
        if !transform.translation.is_finite()
            || !transform.rotation.is_finite()
            || !transform.scale.is_finite()
            || !transform.rotation.length_squared().is_finite()
            || transform.rotation.length_squared() < 1e-12
        {
            return Err(ReplicationError::Format);
        }
        let rotation = transform.rotation.normalize();
        if !rotation.is_finite() {
            return Err(ReplicationError::Format);
        }
        let mut q = rotation.to_array();
        let largest = (0..4).max_by(|&a, &b| q[a].abs().total_cmp(&q[b].abs())).unwrap();
        if q[largest] < 0. {
            for value in &mut q {
                *value = -*value;
            }
        }
        let mut bytes = Vec::with_capacity(Self::BYTES);
        for (position, origin) in transform.translation.to_array().into_iter().zip(self.origin.to_array()) {
            let grid = ((f64::from(position) - f64::from(origin)) / f64::from(self.position_step)).round();
            if grid < f64::from(i32::MIN) || grid > f64::from(i32::MAX) {
                return Err(ReplicationError::Format);
            }
            bytes.extend_from_slice(&(grid as i32).to_le_bytes());
        }
        for value in q {
            bytes.extend_from_slice(&((value * 32767.).round() as i16).to_le_bytes());
        }
        for value in transform.scale.to_array() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Ok(bytes)
    }

    pub fn decode(&self, bytes: &[u8]) -> Result<Transform, ReplicationError> {
        if bytes.len() != Self::BYTES {
            return Err(ReplicationError::Format);
        }
        let mut position = [0.; 3];
        for (i, part) in bytes[..12].as_chunks::<4>().0.iter().enumerate() {
            let grid = i32::from_le_bytes(*part);
            position[i] = (f64::from(self.origin[i]) + f64::from(grid) * f64::from(self.position_step)) as f32;
        }
        let mut q = [0.; 4];
        for (i, part) in bytes[12..20].as_chunks::<2>().0.iter().enumerate() {
            let value = i16::from_le_bytes(*part);
            if value == i16::MIN {
                return Err(ReplicationError::Format);
            }
            q[i] = f32::from(value) / 32767.;
        }
        let mut scale = [0.; 3];
        for (i, part) in bytes[20..].as_chunks::<4>().0.iter().enumerate() {
            scale[i] = f32::from_le_bytes(*part);
        }
        let translation = Vec3::from_array(position);
        let scale = Vec3::from_array(scale);
        let rotation = Quat::from_array(q);
        if rotation.length_squared() < 1e-12 {
            return Err(ReplicationError::Format);
        }
        let rotation = rotation.normalize();
        if !translation.is_finite() || !scale.is_finite() || !rotation.is_finite() {
            return Err(ReplicationError::Format);
        }
        Ok(Transform { translation, rotation, scale })
    }
}

/// Bounded, out-of-order tolerant transform history for remote interpolation.
pub struct TransformHistory {
    capacity: usize,
    teleport_distance: f32,
    frames: std::collections::VecDeque<(crate::Tick, Transform)>,
}

impl TransformHistory {
    pub fn new(capacity: usize, teleport_distance: f32) -> Result<Self, ReplicationError> {
        if !(2..=4096).contains(&capacity) || !teleport_distance.is_finite() || teleport_distance <= 0. {
            return Err(ReplicationError::Format);
        }
        Ok(Self { capacity, teleport_distance, frames: std::collections::VecDeque::with_capacity(capacity) })
    }

    /// Shift buffered local positions with the world origin. Invalid shifts
    /// leave every sample unchanged.
    pub fn shift_origin(&mut self, local_shift: Vec3) -> Result<(), ReplicationError> {
        if !local_shift.is_finite()
            || self.frames.iter().any(|(_, frame)| !(frame.translation + local_shift).is_finite())
        {
            return Err(ReplicationError::Format);
        }
        for (_, frame) in &mut self.frames {
            frame.translation += local_shift;
        }
        Ok(())
    }

    /// Insert or replace a tick. Oldest frames are discarded at capacity.
    pub fn insert(&mut self, tick: crate::Tick, mut transform: Transform) -> Result<(), ReplicationError> {
        let length = transform.rotation.length_squared();
        if !transform.translation.is_finite() || !transform.scale.is_finite() || !length.is_finite() || length < 1e-12 {
            return Err(ReplicationError::Format);
        }
        transform.rotation = transform.rotation.normalize();
        let index = self.frames.partition_point(|(t, _)| *t < tick);
        if self.frames.get(index).is_some_and(|(t, _)| *t == tick) {
            self.frames[index].1 = transform;
        } else {
            let mut index = index;
            if self.frames.len() == self.capacity {
                if index == 0 {
                    return Ok(());
                }
                self.frames.pop_front();
                index -= 1;
            }
            self.frames.insert(index, (tick, transform));
        }
        Ok(())
    }

    /// Interpolate normally, then extrapolate translation for at most
    /// `max_ticks` beyond the latest sample. Teleports and single samples hold.
    /// Rotation and scale remain at the latest authoritative values.
    pub fn sample_extrapolated(
        &self,
        tick: crate::Tick,
        fraction: f32,
        max_ticks: u32,
    ) -> Result<Option<Transform>, ReplicationError> {
        let sampled = self.sample(tick, fraction)?;
        let Some(&(last_tick, last)) = self.frames.back() else { return Ok(None) };
        if tick < last_tick || max_ticks == 0 || self.frames.len() < 2 {
            return Ok(sampled);
        }
        let (previous_tick, previous) = self.frames[self.frames.len() - 2];
        let displacement = last.translation.as_dvec3() - previous.translation.as_dvec3();
        if displacement.length() > f64::from(self.teleport_distance) {
            return Ok(Some(last));
        }
        let elapsed = ((tick.0 - last_tick.0) as f64 + f64::from(fraction)).min(f64::from(max_ticks));
        let span = (last_tick.0 - previous_tick.0) as f64;
        let translation = (last.translation.as_dvec3() + displacement * (elapsed / span)).as_vec3();
        if !translation.is_finite() {
            return Err(ReplicationError::Format);
        }
        Ok(Some(Transform { translation, ..last }))
    }

    /// Sample a tick plus a fractional tick in [0, 1). Outside the stored
    /// range, hold the nearest endpoint. Teleports hold until the newer tick.
    pub fn sample(&self, tick: crate::Tick, fraction: f32) -> Result<Option<Transform>, ReplicationError> {
        if !fraction.is_finite() || !(0. ..1.).contains(&fraction) {
            return Err(ReplicationError::Format);
        }
        let Some(&(first_tick, first)) = self.frames.front() else { return Ok(None) };
        if tick < first_tick {
            return Ok(Some(first));
        }
        let index = self.frames.partition_point(|(t, _)| *t <= tick);
        if index == self.frames.len() {
            return Ok(self.frames.back().map(|(_, value)| *value));
        }
        let (a_tick, a) = self.frames[index - 1];
        let (b_tick, b) = self.frames[index];
        if a.translation.as_dvec3().distance(b.translation.as_dvec3()) > f64::from(self.teleport_distance) {
            return Ok(Some(a));
        }
        let elapsed = (tick.0 - a_tick.0) as f64 + f64::from(fraction);
        let span = (b_tick.0 - a_tick.0) as f64;
        let t = (elapsed / span).clamp(0., 1.) as f32;
        Ok(Some(Transform {
            translation: a.translation.as_dvec3().lerp(b.translation.as_dvec3(), f64::from(t)).as_vec3(),
            rotation: a.rotation.slerp(b.rotation, t),
            scale: a.scale.as_dvec3().lerp(b.scale.as_dvec3(), f64::from(t)).as_vec3(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrapolation_is_bounded_and_holds_after_teleports() {
        let mut history = TransformHistory::new(3, 10.).unwrap();
        let at = |x| Transform { translation: Vec3::X * x, ..Default::default() };
        history.insert(crate::Tick(10), at(0.)).unwrap();
        history.insert(crate::Tick(12), at(4.)).unwrap();
        assert_eq!(history.sample_extrapolated(crate::Tick(11), 0., 2).unwrap().unwrap().translation.x, 2.);
        assert_eq!(history.sample_extrapolated(crate::Tick(13), 0.5, 2).unwrap().unwrap().translation.x, 7.);
        assert_eq!(history.sample_extrapolated(crate::Tick(99), 0., 2).unwrap().unwrap().translation.x, 8.);
        history.insert(crate::Tick(14), at(100.)).unwrap();
        assert_eq!(history.sample_extrapolated(crate::Tick(15), 0., 2).unwrap().unwrap().translation.x, 100.);
        assert!(history.sample_extrapolated(crate::Tick(15), f32::NAN, 2).is_err());
    }

    #[test]
    fn history_origin_shift_preserves_interpolation_and_is_atomic() {
        let mut history = TransformHistory::new(3, 20.).unwrap();
        for tick in [10, 12] {
            history
                .insert(crate::Tick(tick), Transform { translation: Vec3::X * tick as f32, ..Default::default() })
                .unwrap();
        }
        history.shift_origin(Vec3::new(-8., 0., 2.)).unwrap();
        let sample = history.sample(crate::Tick(11), 0.).unwrap().unwrap();
        assert_eq!(sample.translation, Vec3::new(3., 0., 2.));
        assert!(history.shift_origin(Vec3::splat(f32::NAN)).is_err());
        assert_eq!(history.sample(crate::Tick(11), 0.).unwrap().unwrap().translation, sample.translation);
    }

    #[test]
    fn interpolation_keeps_extreme_finite_scales_and_teleport_distances() {
        let mut history = TransformHistory::new(2, f32::MAX).unwrap();
        history.insert(crate::Tick(1), Transform { scale: Vec3::splat(-f32::MAX), ..Default::default() }).unwrap();
        history.insert(crate::Tick(3), Transform { scale: Vec3::splat(f32::MAX), ..Default::default() }).unwrap();
        assert_eq!(history.sample(crate::Tick(2), 0.).unwrap().unwrap().scale, Vec3::ZERO);
        history
            .insert(crate::Tick(1), Transform { translation: Vec3::splat(-f32::MAX), ..Default::default() })
            .unwrap();
        history.insert(crate::Tick(3), Transform { translation: Vec3::splat(f32::MAX), ..Default::default() }).unwrap();
        assert_eq!(history.sample(crate::Tick(2), 0.).unwrap().unwrap().translation, Vec3::splat(-f32::MAX));
    }

    #[test]
    fn history_interpolates_out_of_order_and_holds_teleports() {
        let mut history = TransformHistory::new(3, 20.).unwrap();
        let at = |x| Transform { translation: Vec3::new(x, 0., 0.), ..Default::default() };
        history.insert(crate::Tick(12), at(12.)).unwrap();
        history.insert(crate::Tick(10), at(10.)).unwrap();
        assert_eq!(history.sample(crate::Tick(11), 0.5).unwrap().unwrap().translation.x, 11.5);
        history.insert(crate::Tick(14), at(100.)).unwrap();
        assert_eq!(history.sample(crate::Tick(13), 0.5).unwrap().unwrap().translation.x, 12.);
        assert_eq!(history.sample(crate::Tick(14), 0.).unwrap().unwrap().translation.x, 100.);
        history.insert(crate::Tick(16), at(102.)).unwrap();
        assert_eq!(history.sample(crate::Tick(10), 0.).unwrap().unwrap().translation.x, 12.);
        assert!(history.sample(crate::Tick(12), f32::NAN).is_err());
    }

    #[test]
    fn round_trip_quantizes_position_and_canonicalizes_rotation() {
        let codec = TransformCodec::new(Vec3::new(100., 0., -100.), 0.01).unwrap();
        let transform = Transform {
            translation: Vec3::new(101.234, 2.345, -99.876),
            rotation: Quat::from_rotation_y(1.2),
            scale: Vec3::new(1., 2., 3.),
        };
        let bytes = codec.encode(&transform).unwrap();
        assert_eq!(bytes.len(), TransformCodec::BYTES);
        let decoded = codec.decode(&bytes).unwrap();
        assert!((decoded.translation - transform.translation).abs().max_element() <= 0.0051);
        assert!(decoded.rotation.dot(transform.rotation).abs() > 0.9999);
        assert_eq!(decoded.scale, transform.scale);
        let flipped = Transform { rotation: -transform.rotation, ..transform };
        assert_eq!(codec.encode(&flipped).unwrap(), bytes);
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(TransformCodec::new(Vec3::ZERO, 0.).is_err());
        let codec = TransformCodec::new(Vec3::ZERO, 0.01).unwrap();
        assert!(codec.encode(&Transform { translation: Vec3::NAN, ..Default::default() }).is_err());
        let mut bytes = codec.encode(&Transform::default()).unwrap();
        bytes[12..20].fill(0);
        assert!(codec.decode(&bytes).is_err());
        assert!(codec.decode(&bytes[..31]).is_err());
    }
}
