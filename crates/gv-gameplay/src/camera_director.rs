//! Priority-based camera selection and transitions.
use crate::camera::CameraPose;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct CameraRequest {
    pub pose: CameraPose,
    pub priority: i32,
    pub blend_seconds: f32,
}

/// In-memory checkpoint for registered cameras and an active transition.
#[derive(Debug, Clone)]
pub struct CameraDirectorState {
    pub cameras: Vec<(u32, CameraRequest)>,
    pub selected: Option<u32>,
    pub output: Option<CameraPose>,
    pub transition: Option<(CameraPose, f32, f32)>,
}

#[derive(Debug, Default)]
pub struct CameraDirector {
    cameras: BTreeMap<u32, CameraRequest>,
    selected: Option<u32>,
    output: Option<CameraPose>,
    transition: Option<(CameraPose, f32, f32)>,
}

impl CameraDirector {
    pub fn state(&self) -> CameraDirectorState {
        CameraDirectorState {
            cameras: self.cameras.iter().map(|(&id, &camera)| (id, camera)).collect(),
            selected: self.selected,
            output: self.output,
            transition: self.transition,
        }
    }

    /// Restore a validated in-memory checkpoint atomically.
    pub fn restore(&mut self, state: &CameraDirectorState) -> bool {
        let mut cameras = BTreeMap::new();
        for &(id, request) in &state.cameras {
            if !request.blend_seconds.is_finite()
                || request.blend_seconds < 0.
                || request.pose.blend(request.pose, 0.).is_none()
                || cameras.insert(id, request).is_some()
            {
                return false;
            }
        }
        let valid_pose = |pose: CameraPose| pose.blend(pose, 0.).is_some();
        if state.selected.is_some_and(|id| !cameras.contains_key(&id))
            || state.output.is_some_and(|pose| !valid_pose(pose))
            || state.selected.is_some() != state.output.is_some()
            || state.transition.is_some_and(|(from, elapsed, duration)| {
                !valid_pose(from)
                    || !elapsed.is_finite()
                    || !duration.is_finite()
                    || duration <= 0.
                    || elapsed < 0.
                    || elapsed >= duration
            })
            || (state.selected.is_none() && state.transition.is_some())
        {
            return false;
        }
        self.cameras = cameras;
        self.selected = state.selected;
        self.output = state.output;
        self.transition = state.transition;
        true
    }

    /// Insert or update a camera. Invalid poses and durations leave the director unchanged.
    pub fn set(&mut self, id: u32, request: CameraRequest) -> bool {
        if !request.blend_seconds.is_finite()
            || request.blend_seconds < 0.
            || request.pose.blend(request.pose, 0.).is_none()
        {
            return false;
        }
        self.cameras.insert(id, request);
        true
    }

    pub fn remove(&mut self, id: u32) {
        self.cameras.remove(&id);
    }

    pub fn selected(&self) -> Option<u32> {
        self.selected
    }

    /// Select the highest priority camera, breaking ties by smaller ID.
    /// Transitions start at the last output and follow the moving destination.
    pub fn step(&mut self, dt: f32) -> Option<CameraPose> {
        if !dt.is_finite() || dt < 0. {
            return None;
        }
        let selected = self
            .cameras
            .iter()
            .max_by(|(a_id, a), (b_id, b)| a.priority.cmp(&b.priority).then_with(|| b_id.cmp(a_id)))
            .map(|(&id, _)| id);
        let Some(id) = selected else {
            self.selected = None;
            self.output = None;
            self.transition = None;
            return None;
        };
        let request = self.cameras[&id];
        if self.selected != Some(id) {
            self.transition =
                self.output.filter(|_| request.blend_seconds > 0.).map(|from| (from, 0., request.blend_seconds));
        }
        let pose = if let Some((from, elapsed, duration)) = self.transition {
            let elapsed = (elapsed + dt).min(duration);
            let t = elapsed / duration;
            let weight = t * t * (3. - 2. * t);
            let pose = from.blend(request.pose, weight)?;
            self.transition = (elapsed < duration).then_some((from, elapsed, duration));
            pose
        } else {
            request.pose
        };
        self.selected = Some(id);
        self.output = Some(pose);
        Some(pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec3};

    fn pose(position: Vec3) -> CameraPose {
        CameraPose { position, target: Vec3::ZERO, view: Mat4::look_at_rh(position, Vec3::ZERO, Vec3::Y) }
    }

    #[test]
    fn restores_mid_transition_and_rejects_invalid_checkpoint_atomically() {
        let mut source = CameraDirector::default();
        let first = CameraRequest { pose: pose(Vec3::Z * 4.), priority: 1, blend_seconds: 1. };
        let second = CameraRequest { pose: pose(Vec3::X * 4.), priority: 2, blend_seconds: 1. };
        source.set(1, first);
        source.step(0.);
        source.set(2, second);
        source.step(0.3);
        let state = source.state();
        let expected = source.step(0.2).unwrap();

        let mut restored = CameraDirector::default();
        assert!(restored.restore(&state));
        assert_eq!(restored.selected(), Some(2));
        let actual = restored.step(0.2).unwrap();
        assert!(actual.position.distance(expected.position) < 1e-6);

        let before = restored.selected();
        let mut invalid = state.clone();
        invalid.selected = Some(999);
        assert!(!restored.restore(&invalid));
        assert_eq!(restored.selected(), before);
        assert!(restored.step(0.1).unwrap().position.is_finite());
    }

    #[test]
    fn priority_ties_and_interrupted_transitions() {
        let mut director = CameraDirector::default();
        let a = CameraRequest { pose: pose(Vec3::Z * 4.), priority: 1, blend_seconds: 1. };
        let b = CameraRequest { pose: pose(Vec3::X * 4.), priority: 2, blend_seconds: 1. };
        assert!(director.set(4, a));
        assert!(director.set(2, a));
        director.step(0.).unwrap();
        assert_eq!(director.selected(), Some(2));
        assert!(director.set(9, b));
        let mid = director.step(0.5).unwrap();
        assert!(mid.position.x > 0. && mid.position.z > 0.);
        assert!(director.set(1, CameraRequest { priority: 3, ..a }));
        let interrupted = director.step(0.).unwrap();
        assert!(interrupted.position.distance(mid.position) < 1e-5);
        director.remove(1);
        assert!(director.step(f32::NAN).is_none());
        assert_eq!(director.selected(), Some(1));
        director.step(2.).unwrap();
        assert_eq!(director.selected(), Some(9));
    }
}
