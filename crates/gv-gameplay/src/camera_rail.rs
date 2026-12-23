//! Distance-based camera motion along a cubic Bezier rail.
use crate::camera::CameraPose;
use glam::{Mat4, Vec3};

const SAMPLES: usize = 64;

pub struct CameraRail {
    points: [Vec3; 4],
    lengths: [f32; SAMPLES + 1],
}

impl CameraRail {
    fn point_at(points: [Vec3; 4], t: f32) -> Vec3 {
        let u = 1. - t;
        points[0] * u.powi(3) + points[1] * (3. * u * u * t) + points[2] * (3. * u * t * t) + points[3] * t.powi(3)
    }

    pub fn new(points: [Vec3; 4]) -> Option<Self> {
        if points.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let mut lengths = [0.; SAMPLES + 1];
        let mut previous = points[0];
        let mut total = 0.;
        for (i, length) in lengths.iter_mut().enumerate().skip(1) {
            let point = Self::point_at(points, i as f32 / SAMPLES as f32);
            total += point.distance(previous);
            *length = total;
            previous = point;
        }
        if !lengths[SAMPLES].is_finite() || lengths[SAMPLES] <= 0.0001 {
            return None;
        }
        Some(Self { points, lengths })
    }

    pub fn length(&self) -> f32 {
        self.lengths[SAMPLES]
    }

    /// Clamp distance to the rail. Without a focus, look along the rail tangent.
    pub fn pose(&self, distance: f32, focus: Option<Vec3>) -> Option<CameraPose> {
        if !distance.is_finite() || focus.is_some_and(|p| !p.is_finite()) {
            return None;
        }
        let distance = distance.clamp(0., self.length());
        let hi = self.lengths.partition_point(|&l| l < distance).clamp(1, SAMPLES);
        let lo = hi - 1;
        let span = self.lengths[hi] - self.lengths[lo];
        let fraction = if span > 0. { (distance - self.lengths[lo]) / span } else { 0. };
        let t = (lo as f32 + fraction) / SAMPLES as f32;
        let position = Self::point_at(self.points, t);
        let u = 1. - t;
        let tangent = (self.points[1] - self.points[0]) * (3. * u * u)
            + (self.points[2] - self.points[1]) * (6. * u * t)
            + (self.points[3] - self.points[2]) * (3. * t * t);
        let target = match focus {
            Some(p) => p,
            None => {
                let direction = tangent.try_normalize().or_else(|| {
                    (Self::point_at(self.points, (t + 0.001).min(1.))
                        - Self::point_at(self.points, (t - 0.001).max(0.)))
                    .try_normalize()
                })?;
                position + direction
            }
        };
        let direction = (target - position).try_normalize()?;
        let up = if direction.dot(Vec3::Y).abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let view = Mat4::look_at_rh(position, target, up);
        (position.is_finite() && view.is_finite()).then_some(CameraPose { position, target, view })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RailMode {
    Once,
    Loop,
    PingPong,
}

/// Time-based playback over the rail's approximate arc length.
#[derive(Debug, Clone, Copy)]
pub struct RailPlayback {
    phase: f64,
    speed: f64,
    mode: RailMode,
    pub paused: bool,
}

impl RailPlayback {
    pub fn new(speed: f32, mode: RailMode) -> Option<Self> {
        (speed.is_finite() && speed >= 0.).then_some(Self { phase: 0., speed: f64::from(speed), mode, paused: false })
    }

    /// Seek in meters along the rail.
    pub fn seek(&mut self, rail: &CameraRail, distance: f32) -> bool {
        if !distance.is_finite() || distance < 0. || distance > rail.length() {
            return false;
        }
        self.phase = f64::from(distance);
        true
    }

    pub fn step(&mut self, rail: &CameraRail, dt: f32, focus: Option<Vec3>) -> Option<CameraPose> {
        if !dt.is_finite() || dt < 0. {
            return None;
        }
        let length = f64::from(rail.length());
        let phase = self.phase + if self.paused { 0. } else { f64::from(dt) * self.speed };
        let (phase, distance) = match self.mode {
            RailMode::Once => (phase.min(length), phase.min(length)),
            RailMode::Loop => {
                let p = phase.rem_euclid(length);
                (p, p)
            }
            RailMode::PingPong => {
                let p = phase.rem_euclid(length * 2.);
                (p, if p <= length { p } else { length * 2. - p })
            }
        };
        let pose = rail.pose(distance as f32, focus)?;
        self.phase = phase;
        Some(pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_handles_multiple_loops_pause_and_invalid_focus() {
        let rail = CameraRail::new([Vec3::ZERO, Vec3::X, Vec3::X * 2., Vec3::X * 3.]).unwrap();
        let mut playback = RailPlayback::new(1., RailMode::PingPong).unwrap();
        let pose = playback.step(&rail, 7., Some(Vec3::Y)).unwrap();
        assert!((pose.position.x - 1.).abs() < 0.01);
        playback.paused = true;
        assert_eq!(playback.step(&rail, 10., Some(Vec3::Y)).unwrap().position, pose.position);
        assert!(!playback.seek(&rail, -1.));
        assert!(playback.seek(&rail, 2.));
        assert!(playback.step(&rail, 1., Some(Vec3::NAN)).is_none());
        assert!((playback.step(&rail, 0., Some(Vec3::Y)).unwrap().position.x - 2.).abs() < 0.01);
    }

    #[test]
    fn distance_sampling_and_focus() {
        let rail = CameraRail::new([Vec3::ZERO, Vec3::X, Vec3::X * 2., Vec3::X * 9.]).unwrap();
        assert!((rail.length() - 9.).abs() < 1e-4);
        let pose = rail.pose(4.5, Some(Vec3::Y)).unwrap();
        assert!((pose.position.x - 4.5).abs() < 0.01);
        assert_eq!(pose.target, Vec3::Y);
        assert!(rail.pose(100., None).unwrap().view.is_finite());
        assert!(rail.pose(f32::NAN, None).is_none());
        assert!(CameraRail::new([Vec3::ZERO; 4]).is_none());
    }
}
