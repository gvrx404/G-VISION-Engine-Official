//! Orbit camera control with caller-supplied collision sweeps.
use glam::{Mat4, Quat, Vec2, Vec3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitConfig {
    pub min_distance: f32,
    pub max_distance: f32,
    pub pitch_limit: f32,
    pub collision_radius: f32,
    /// Exponential recovery time in seconds. Zero recovers immediately.
    pub recovery_seconds: f32,
}

impl Default for OrbitConfig {
    fn default() -> Self {
        Self { min_distance: 0.5, max_distance: 20., pitch_limit: 1.45, collision_radius: 0.2, recovery_seconds: 0.25 }
    }
}

impl OrbitConfig {
    fn valid(self) -> bool {
        self.min_distance.is_finite()
            && self.min_distance > 0.
            && self.max_distance.is_finite()
            && self.max_distance >= self.min_distance
            && self.pitch_limit.is_finite()
            && self.pitch_limit > 0.
            && self.pitch_limit < std::f32::consts::FRAC_PI_2
            && self.collision_radius.is_finite()
            && self.collision_radius >= 0.
            && self.recovery_seconds.is_finite()
            && self.recovery_seconds >= 0.
    }
}

/// Projection parameters use right-handed coordinates and a zero-to-one depth range.
#[derive(Debug, Clone, Copy)]
pub enum CameraLens {
    Perspective { vertical_fov: f32, near: f32, far: f32 },
    Orthographic { height: f32, near: f32, far: f32 },
}

impl CameraLens {
    pub fn projection(self, aspect: f32) -> Option<Mat4> {
        if !aspect.is_finite() || aspect <= 0. {
            return None;
        }
        let matrix = match self {
            Self::Perspective { vertical_fov, near, far } => {
                if !vertical_fov.is_finite()
                    || vertical_fov <= 0.
                    || vertical_fov >= std::f32::consts::PI
                    || !near.is_finite()
                    || !far.is_finite()
                    || near <= 0.
                    || far <= near
                {
                    return None;
                }
                Mat4::perspective_rh(vertical_fov, aspect, near, far)
            }
            Self::Orthographic { height, near, far } => {
                if !height.is_finite()
                    || height <= 0.
                    || !near.is_finite()
                    || !far.is_finite()
                    || near < 0.
                    || far <= near
                {
                    return None;
                }
                let half_y = height * 0.5;
                let half_x = half_y * aspect;
                Mat4::orthographic_rh(-half_x, half_x, -half_y, half_y, near, far)
            }
        };
        matrix.is_finite().then_some(matrix)
    }
}

/// A pixel-aligned viewport inside a render target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Viewport {
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 || x.checked_add(width).is_none() || y.checked_add(height).is_none() {
            return None;
        }
        Some(Self { x, y, width, height })
    }

    pub fn aspect(self) -> Option<f32> {
        (self.width > 0 && self.height > 0).then_some(self.width as f32 / self.height as f32)
    }

    /// Convert a top-left-origin target pixel to viewport UV.
    pub fn uv(self, pixel: Vec2) -> Option<Vec2> {
        if !pixel.is_finite() || self.width == 0 || self.height == 0 {
            return None;
        }
        let local = pixel - Vec2::new(self.x as f32, self.y as f32);
        let size = Vec2::new(self.width as f32, self.height as f32);
        (local.cmpge(Vec2::ZERO).all() && local.cmplt(size).all()).then_some(local / size)
    }

    /// Split the target into two nonempty viewports, preserving odd pixels.
    pub fn split(self, vertical: bool) -> Option<[Self; 2]> {
        if vertical {
            let first = self.width / 2;
            Some([
                Self::new(self.x, self.y, first, self.height)?,
                Self::new(self.x.checked_add(first)?, self.y, self.width - first, self.height)?,
            ])
        } else {
            let first = self.height / 2;
            Some([
                Self::new(self.x, self.y, self.width, first)?,
                Self::new(self.x, self.y.checked_add(first)?, self.width, self.height - first)?,
            ])
        }
    }
}

/// World-space picking ray beginning on the camera's near plane.
#[derive(Debug, Clone, Copy)]
pub struct CameraRay {
    pub origin: Vec3,
    pub direction: Vec3,
}

/// Convert top-left-origin viewport UV coordinates to a world-space ray.
/// UVs outside the viewport are supported for dragging.
pub fn viewport_ray(camera: gv_render::Camera, uv: Vec2) -> Option<CameraRay> {
    if !uv.is_finite() {
        return None;
    }
    let inverse = (camera.projection * camera.view).inverse();
    if !inverse.is_finite() {
        return None;
    }
    let ndc = Vec2::new(uv.x * 2. - 1., 1. - uv.y * 2.);
    let unproject = |depth| -> Option<Vec3> {
        let h = inverse * glam::Vec4::new(ndc.x, ndc.y, depth, 1.);
        if !h.is_finite() || h.w.abs() < 1e-8 {
            return None;
        }
        let p = h.truncate() / h.w;
        p.is_finite().then_some(p)
    };
    let origin = unproject(0.)?;
    let direction = (unproject(1.)? - origin).try_normalize()?;
    Some(CameraRay { origin, direction })
}

/// Project a visible world point to viewport UV and zero-to-one depth.
pub fn project_viewport(camera: gv_render::Camera, point: Vec3) -> Option<(Vec2, f32)> {
    if !point.is_finite() {
        return None;
    }
    let clip = camera.projection * camera.view * point.extend(1.);
    if !clip.is_finite() || clip.w <= 0. {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if !ndc.is_finite() || !(0. ..=1.).contains(&ndc.z) {
        return None;
    }
    Some((Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), ndc.z))
}

/// Animate perspective field of view in radians with smooth endpoints.
#[derive(Debug, Clone, Copy)]
pub struct FovAnimation {
    current: f32,
    transition: Option<(f32, f32, f32, f32)>,
}

impl FovAnimation {
    fn valid(fov: f32) -> bool {
        fov.is_finite() && fov > 0. && fov < std::f32::consts::PI
    }

    pub fn new(fov: f32) -> Option<Self> {
        Self::valid(fov).then_some(Self { current: fov, transition: None })
    }

    pub fn current(&self) -> f32 {
        self.current
    }

    /// Begin from the current field of view, including during an interrupted animation.
    pub fn set(&mut self, target: f32, seconds: f32) -> bool {
        if !Self::valid(target) || !seconds.is_finite() || seconds < 0. {
            return false;
        }
        if seconds == 0. {
            self.current = target;
            self.transition = None;
        } else {
            self.transition = Some((self.current, target, 0., seconds));
        }
        true
    }

    pub fn step(&mut self, dt: f32) -> Option<f32> {
        if !dt.is_finite() || dt < 0. {
            return None;
        }
        if let Some((from, to, elapsed, duration)) = self.transition {
            let elapsed = (elapsed + dt).min(duration);
            let t = elapsed / duration;
            let weight = t * t * (3. - 2. * t);
            self.current = from * (1. - weight) + to * weight;
            self.transition = (elapsed < duration).then_some((from, to, elapsed, duration));
        }
        Some(self.current)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CameraPose {
    pub position: Vec3,
    pub target: Vec3,
    pub view: Mat4,
}

impl CameraPose {
    /// Convert the gameplay pose and lens into the renderer camera format.
    pub fn render_camera(self, lens: CameraLens, aspect: f32) -> Option<gv_render::Camera> {
        if !self.position.is_finite() || !self.target.is_finite() || !self.view.is_finite() {
            return None;
        }
        Some(gv_render::Camera { position: self.position, view: self.view, projection: lens.projection(aspect)? })
    }

    /// Apply local camera shake while keeping the view matrix and target aligned.
    pub fn with_shake(self, offset: ShakeOffset) -> Option<Self> {
        if !offset.translation.is_finite()
            || !offset.rotation.is_finite()
            || !self.view.is_finite()
            || !self.position.is_finite()
            || !self.target.is_finite()
        {
            return None;
        }
        let orientation = Quat::from_mat4(&self.view.inverse());
        if !orientation.is_finite() || !orientation.is_normalized() {
            return None;
        }
        let delta = Quat::from_euler(glam::EulerRot::XYZ, offset.rotation.x, offset.rotation.y, offset.rotation.z);
        let rotation = (orientation * delta).normalize();
        let position = self.position + orientation * offset.translation;
        let target = position + rotation * Vec3::NEG_Z * self.position.distance(self.target);
        let view = Mat4::from_rotation_translation(rotation, position).inverse();
        (position.is_finite() && target.is_finite() && view.is_finite()).then_some(Self { position, target, view })
    }

    /// Blend position and orientation along the shortest rotation arc.
    pub fn blend(self, other: Self, weight: f32) -> Option<Self> {
        if !weight.is_finite() || !(0. ..=1.).contains(&weight) {
            return None;
        }
        let rotation = |pose: Self| -> Option<Quat> {
            if !pose.position.is_finite() || !pose.target.is_finite() || !pose.view.is_finite() {
                return None;
            }
            let world = pose.view.inverse();
            if !world.is_finite() {
                return None;
            }
            let q = Quat::from_mat4(&world);
            (q.is_finite() && q.is_normalized()).then_some(q)
        };
        let a = rotation(self)?;
        let mut b = rotation(other)?;
        if weight == 0. {
            return Some(self);
        }
        if weight == 1. {
            return Some(other);
        }
        if a.dot(b) < 0. {
            b = -b;
        }
        let orientation = a.slerp(b, weight).normalize();
        let position = self.position.lerp(other.position, weight);
        let distance =
            self.position.distance(self.target) * (1. - weight) + other.position.distance(other.target) * weight;
        let target = position + orientation * Vec3::NEG_Z * distance;
        let view = Mat4::from_rotation_translation(orientation, position).inverse();
        (position.is_finite() && target.is_finite() && view.is_finite()).then_some(Self { position, target, view })
    }
}

/// In-memory checkpoint for orbit controls and collision recovery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCameraState {
    pub config: OrbitConfig,
    pub angles: Vec2,
    pub desired_distance: f32,
    pub actual_distance: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    config: OrbitConfig,
    angles: Vec2,
    desired_distance: f32,
    actual_distance: f32,
}

impl OrbitCamera {
    pub fn state(&self) -> OrbitCameraState {
        OrbitCameraState {
            config: self.config,
            angles: self.angles,
            desired_distance: self.desired_distance,
            actual_distance: self.actual_distance,
        }
    }

    /// Restore only a valid checkpoint created for the same camera settings.
    /// Invalid state leaves the camera unchanged.
    pub fn restore(&mut self, state: OrbitCameraState) -> bool {
        if state.config != self.config
            || !state.config.valid()
            || !state.angles.is_finite()
            || state.angles.x < 0.
            || state.angles.x >= std::f32::consts::TAU
            || state.angles.y.abs() > state.config.pitch_limit
            || !state.desired_distance.is_finite()
            || !(state.config.min_distance..=state.config.max_distance).contains(&state.desired_distance)
            || !state.actual_distance.is_finite()
            || state.actual_distance < 0.
            || state.actual_distance > state.desired_distance
        {
            return false;
        }
        self.angles = state.angles;
        self.desired_distance = state.desired_distance;
        self.actual_distance = state.actual_distance;
        true
    }

    pub fn new(config: OrbitConfig, angles: Vec2, distance: f32) -> Option<Self> {
        if !config.valid() || !angles.is_finite() || !distance.is_finite() {
            return None;
        }
        let distance = distance.clamp(config.min_distance, config.max_distance);
        Some(Self {
            config,
            angles: Vec2::new(
                angles.x.rem_euclid(std::f32::consts::TAU),
                angles.y.clamp(-config.pitch_limit, config.pitch_limit),
            ),
            desired_distance: distance,
            actual_distance: distance,
        })
    }

    /// Angles are yaw and pitch deltas in radians. Positive zoom moves inward.
    /// The sweep returns the unobstructed fraction of the target-to-camera path.
    pub fn step(
        &mut self,
        target: Vec3,
        look: Vec2,
        zoom: f32,
        dt: f32,
        sweep: impl FnOnce(Vec3, Vec3, f32) -> Option<f32>,
    ) -> Option<CameraPose> {
        if !target.is_finite() || !look.is_finite() || !zoom.is_finite() || !dt.is_finite() || dt < 0. {
            return None;
        }
        let angles = self.angles + look;
        let distance = self.desired_distance - zoom;
        if !angles.is_finite() || !distance.is_finite() {
            return None;
        }
        let yaw = angles.x.rem_euclid(std::f32::consts::TAU);
        let pitch = angles.y.clamp(-self.config.pitch_limit, self.config.pitch_limit);
        let distance = distance.clamp(self.config.min_distance, self.config.max_distance);
        let direction = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
        let end = target + direction * distance;
        if !end.is_finite() {
            return None;
        }
        let fraction = sweep(target, end, self.config.collision_radius)?;
        if !fraction.is_finite() || !(0. ..=1.).contains(&fraction) {
            return None;
        }
        let limit = distance * fraction;
        let response =
            if self.config.recovery_seconds == 0. { 1. } else { 1. - (-dt / self.config.recovery_seconds).exp() };
        let actual = if limit < self.actual_distance {
            limit
        } else {
            self.actual_distance + (limit - self.actual_distance) * response
        };
        // A sweep can report zero clearance. Keep a small nonzero look direction.
        let position = target + direction * actual.max(0.0001);
        let view = Mat4::look_at_rh(position, target, Vec3::Y);
        if !position.is_finite() || !view.is_finite() {
            return None;
        }
        self.angles = Vec2::new(yaw, pitch);
        self.desired_distance = distance;
        self.actual_distance = actual;
        Some(CameraPose { position, target, view })
    }
}

/// Frame-rate independent smoothing for a moving camera focus.
#[derive(Debug, Clone, Copy)]
pub struct CameraFollow {
    position: Option<Vec3>,
    response_seconds: f32,
    snap_distance: f32,
}

impl CameraFollow {
    pub fn new(response_seconds: f32, snap_distance: f32) -> Option<Self> {
        (response_seconds.is_finite() && response_seconds >= 0. && snap_distance.is_finite() && snap_distance > 0.)
            .then_some(Self { position: None, response_seconds, snap_distance })
    }

    pub fn reset(&mut self) {
        self.position = None;
    }

    /// Snap on teleports or the first update. Invalid input preserves the previous position.
    pub fn step(&mut self, target: Vec3, dt: f32) -> Option<Vec3> {
        if !target.is_finite() || !dt.is_finite() || dt < 0. {
            return None;
        }
        let next = match self.position {
            Some(previous) if self.response_seconds > 0. && previous.distance(target) <= self.snap_distance => {
                let weight = 1. - (-dt / self.response_seconds).exp();
                previous.lerp(target, weight)
            }
            _ => target,
        };
        if !next.is_finite() {
            return None;
        }
        self.position = Some(next);
        Some(next)
    }
}

/// A finite camera shake event. Positions and radii use world-space meters.
#[derive(Debug, Clone, Copy)]
pub struct ShakeEvent {
    pub origin: Option<Vec3>,
    pub radius: f32,
    pub duration: f32,
    pub frequency: f32,
    pub translation: f32,
    pub rotation: f32,
    pub seed: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ShakeOffset {
    pub translation: Vec3,
    /// Local Euler angles in radians.
    pub rotation: Vec3,
}

#[derive(Debug, Default)]
pub struct CameraShake {
    events: Vec<(ShakeEvent, f32)>,
}

impl CameraShake {
    /// Reject invalid events and bound the number of concurrent effects.
    pub fn add(&mut self, event: ShakeEvent) -> bool {
        if self.events.len() >= 32
            || event.origin.is_some_and(|p| !p.is_finite())
            || !event.radius.is_finite()
            || event.radius <= 0.
            || !event.duration.is_finite()
            || event.duration <= 0.
            || !event.frequency.is_finite()
            || event.frequency <= 0.
            || event.frequency > 120.
            || !event.translation.is_finite()
            || event.translation < 0.
            || !event.rotation.is_finite()
            || event.rotation < 0.
        {
            return false;
        }
        self.events.push((event, 0.));
        true
    }

    /// Advance time and sample deterministic local offsets at the camera.
    pub fn step(&mut self, position: Vec3, dt: f32) -> Option<ShakeOffset> {
        if !position.is_finite() || !dt.is_finite() || dt < 0. {
            return None;
        }
        let mut offset = ShakeOffset::default();
        for (event, age) in &mut self.events {
            *age += dt;
            if *age >= event.duration {
                continue;
            }
            let attenuation = event.origin.map_or(1., |p| (1. - position.distance(p) / event.radius).clamp(0., 1.));
            let envelope = (1. - *age / event.duration).powi(2) * attenuation;
            let phase = f64::from(*age) * f64::from(event.frequency) * std::f64::consts::TAU
                + f64::from(event.seed) * 0.754877666;
            let wave =
                Vec3::new(phase.sin() as f32, (phase * 2.13 + 1.).sin() as f32, (phase * 1.71 + 2.).sin() as f32);
            offset.translation += wave * (event.translation * envelope);
            offset.rotation += wave * (event.rotation * envelope);
        }
        self.events.retain(|(event, age)| *age < event.duration);
        (offset.translation.is_finite() && offset.rotation.is_finite()).then_some(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_viewports_cover_odd_sizes_and_map_pixels() {
        let viewport = Viewport::new(10, 20, 101, 51).unwrap();
        let [left, right] = viewport.split(true).unwrap();
        assert_eq!((left.width, right.width, right.x), (50, 51, 60));
        assert_eq!(right.uv(Vec2::new(60., 20.)), Some(Vec2::ZERO));
        assert!(left.uv(Vec2::new(60., 20.)).is_none());
        let [top, bottom] = viewport.split(false).unwrap();
        assert_eq!((top.height, bottom.height, bottom.y), (25, 26, 45));
        assert!(Viewport::new(0, 0, 1, 1).unwrap().split(true).is_none());
        assert!(Viewport::new(u32::MAX, 0, 1, 1).is_none());
    }

    #[test]
    fn viewport_picking_round_trips_for_both_lenses() {
        for lens in [
            CameraLens::Perspective { vertical_fov: 1., near: 0.1, far: 100. },
            CameraLens::Orthographic { height: 10., near: 0.1, far: 100. },
        ] {
            let camera = gv_render::Camera {
                view: Mat4::IDENTITY,
                projection: lens.projection(1.).unwrap(),
                position: Vec3::ZERO,
            };
            let uv = Vec2::new(0.25, 0.75);
            let ray = viewport_ray(camera, uv).unwrap();
            let point = ray.origin + ray.direction * 5.;
            let (projected, depth) = project_viewport(camera, point).unwrap();
            assert!(projected.distance(uv) < 1e-5 && depth > 0. && depth < 1.);
            assert!(project_viewport(camera, Vec3::Z).is_none());
        }
    }

    #[test]
    fn fov_animation_interrupts_without_jumps() {
        let mut fov = FovAnimation::new(1.).unwrap();
        assert!(fov.set(2., 1.));
        assert!((fov.step(0.5).unwrap() - 1.5).abs() < 1e-5);
        assert!(fov.set(0.8, 0.5));
        assert_eq!(fov.step(0.), Some(1.5));
        assert!((fov.step(1.).unwrap() - 0.8).abs() < 1e-5);
        assert!(!fov.set(f32::NAN, 1.));
        assert!(fov.step(f32::NAN).is_none());
    }

    #[test]
    fn orbit_pose_converts_to_render_camera() {
        let mut orbit = OrbitCamera::new(OrbitConfig::default(), Vec2::ZERO, 4.).unwrap();
        let pose = orbit.step(Vec3::ZERO, Vec2::ZERO, 0., 0., |_, _, _| Some(1.)).unwrap();
        let lens = CameraLens::Perspective { vertical_fov: 1., near: 0.1, far: 100. };
        let camera = pose.render_camera(lens, 16. / 9.).unwrap();
        assert_eq!(camera.position, pose.position);
        assert!(camera.projection.is_finite());
        assert!(pose.render_camera(lens, 0.).is_none());
    }

    #[test]
    fn follow_is_frame_rate_independent_and_snaps_teleports() {
        let mut single = CameraFollow::new(0.5, 10.).unwrap();
        let mut split = single;
        single.step(Vec3::ZERO, 0.).unwrap();
        split.step(Vec3::ZERO, 0.).unwrap();
        let end = single.step(Vec3::X, 1.).unwrap();
        for _ in 0..10 {
            split.step(Vec3::X, 0.1).unwrap();
        }
        assert!(end.distance(split.position.unwrap()) < 1e-5);
        assert!(split.step(Vec3::ZERO, f32::NAN).is_none());
        assert_eq!(split.step(Vec3::X * 100., 0.).unwrap(), Vec3::X * 100.);
        split.reset();
        assert_eq!(split.step(Vec3::Y, 0.).unwrap(), Vec3::Y);
    }

    #[test]
    fn shake_attenuates_expires_and_rejects_invalid_steps() {
        let event = ShakeEvent {
            origin: Some(Vec3::ZERO),
            radius: 10.,
            duration: 1.,
            frequency: 5.,
            translation: 0.2,
            rotation: 0.1,
            seed: 7,
        };
        let mut shake = CameraShake::default();
        assert!(shake.add(event));
        assert!(shake.step(Vec3::ZERO, f32::NAN).is_none());
        let near = shake.step(Vec3::ZERO, 0.).unwrap();
        let far = shake.step(Vec3::X * 10., 0.).unwrap();
        assert!(near.translation.length() > 0.);
        let pose =
            CameraPose { position: Vec3::Z, target: Vec3::ZERO, view: Mat4::look_at_rh(Vec3::Z, Vec3::ZERO, Vec3::Y) };
        let shaken = pose.with_shake(near).unwrap();
        assert!(shaken.position.distance(pose.position) > 0.);
        assert!(shaken.view.transform_point3(shaken.target).z < 0.);
        assert_eq!(far.translation, Vec3::ZERO);
        assert_eq!(shake.step(Vec3::ZERO, 1.).unwrap().rotation, Vec3::ZERO);
        assert!(!shake.add(ShakeEvent { duration: f32::NAN, ..event }));
    }

    #[test]
    fn pose_blend_preserves_orientation_between_views() {
        let pose = |position: Vec3| CameraPose {
            position,
            target: Vec3::ZERO,
            view: Mat4::look_at_rh(position, Vec3::ZERO, Vec3::Y),
        };
        let a = pose(Vec3::Z * 2.);
        let b = pose(Vec3::X * 2.);
        let mid = a.blend(b, 0.5).unwrap();
        assert!(mid.view.is_finite());
        let local = mid.view.transform_point3(mid.target);
        assert!(local.x.abs() < 1e-5 && local.y.abs() < 1e-5 && (local.z + 2.).abs() < 1e-5);
        assert!(a.blend(b, f32::NAN).is_none());
    }

    #[test]
    fn lens_maps_near_and_far_to_depth_range() {
        for lens in [
            CameraLens::Perspective { vertical_fov: 1., near: 0.1, far: 100. },
            CameraLens::Orthographic { height: 10., near: 0.1, far: 100. },
        ] {
            let projection = lens.projection(16. / 9.).unwrap();
            let near = projection.project_point3(Vec3::new(0., 0., -0.1));
            let far = projection.project_point3(Vec3::new(0., 0., -100.));
            assert!(near.z.abs() < 1e-5 && (far.z - 1.).abs() < 1e-5);
            assert!(lens.projection(0.).is_none());
        }
        assert!(CameraLens::Perspective { vertical_fov: 0., near: 0.1, far: 10. }.projection(1.).is_none());
    }

    #[test]
    fn orbit_checkpoint_restores_collision_distance_and_rejects_foreign_state() {
        let config = OrbitConfig::default();
        let mut camera = OrbitCamera::new(config, Vec2::new(0.4, 0.2), 8.).unwrap();
        camera.step(Vec3::ZERO, Vec2::ZERO, 0., 0.1, |_, _, _| Some(0.5)).unwrap();
        let saved = camera.state();
        camera.step(Vec3::ZERO, Vec2::X, 2., 0.1, |_, _, _| Some(1.)).unwrap();
        assert!(camera.restore(saved));
        assert_eq!(camera.state(), saved);
        let current = camera.state();
        assert!(!camera.restore(OrbitCameraState { actual_distance: f32::NAN, ..saved }));
        assert!(!camera.restore(OrbitCameraState { config: OrbitConfig { max_distance: 30., ..config }, ..saved }));
        assert_eq!(camera.state(), current);
    }

    #[test]
    fn collision_retracts_immediately_and_recovers_smoothly() {
        let mut camera = OrbitCamera::new(OrbitConfig::default(), Vec2::ZERO, 10.).unwrap();
        let near = camera.step(Vec3::ZERO, Vec2::ZERO, 0., 0.01, |_, _, _| Some(0.2)).unwrap();
        assert!((near.position.z - 2.).abs() < 1e-5);
        let far = camera.step(Vec3::ZERO, Vec2::ZERO, 0., 0.1, |_, _, _| Some(1.)).unwrap();
        assert!(far.position.z > 2. && far.position.z < 10.);
        assert!(camera.step(Vec3::ZERO, Vec2::ZERO, 0., f32::NAN, |_, _, _| Some(1.)).is_none());
        let unchanged = camera.step(Vec3::ZERO, Vec2::ZERO, 0., 0., |_, _, _| Some(1.)).unwrap();
        assert_eq!(unchanged.position, far.position);
    }

    #[test]
    fn clamps_pitch_zoom_and_rejects_invalid_sweeps() {
        let mut camera = OrbitCamera::new(OrbitConfig::default(), Vec2::ZERO, 5.).unwrap();
        assert!(camera.step(Vec3::ZERO, Vec2::ONE, 0., 0.1, |_, _, _| Some(f32::NAN)).is_none());
        let pose = camera.step(Vec3::ZERO, Vec2::new(0., 100.), 100., 1., |_, _, _| Some(1.)).unwrap();
        assert!(pose.view.is_finite());
        assert!((pose.position.length() - 0.5).abs() < 1e-5);
    }
}

#[cfg(feature = "jolt")]
pub struct CameraCollision<'a> {
    pub physics: &'a gv_jolt::Physics,
    pub ignored: Option<gv_jolt::RigidBody>,
    pub skin: f32,
}

#[cfg(feature = "jolt")]
impl OrbitCamera {
    /// Resolve camera obstruction with a native sphere sweep. Skin keeps the
    /// camera slightly clear of the hit surface. A failed query leaves state unchanged.
    pub fn step_jolt(
        &mut self,
        target: Vec3,
        look: Vec2,
        zoom: f32,
        dt: f32,
        collision: CameraCollision<'_>,
    ) -> Option<CameraPose> {
        let CameraCollision { physics, ignored, skin } = collision;
        if !skin.is_finite() || skin < 0. {
            return None;
        }
        self.step(target, look, zoom, dt, |start, end, radius| {
            let delta = end - start;
            let hit = physics.try_sweep_capsule_ignoring(start, delta, radius, 0., ignored).ok()?;
            Some(hit.map_or(1., |(_, fraction)| (fraction - skin / delta.length()).clamp(0., 1.)))
        })
    }
}

#[cfg(all(test, feature = "jolt"))]
mod native_tests {
    use super::*;

    #[test]
    fn orbit_camera_sweeps_native_obstacles() {
        let mut physics = gv_jolt::Physics::new().unwrap();
        let wall = physics.add_box(Vec3::Z * 3., Vec3::new(2., 2., 0.5), false).unwrap();
        let mut camera = OrbitCamera::new(OrbitConfig::default(), Vec2::ZERO, 8.).unwrap();
        let blocked = camera
            .step_jolt(
                Vec3::ZERO,
                Vec2::ZERO,
                0.,
                0.1,
                CameraCollision { physics: &physics, ignored: None, skin: 0.05 },
            )
            .unwrap();
        assert!(blocked.position.z > 0. && blocked.position.z < 2.5);
        let clear = camera
            .step_jolt(
                Vec3::ZERO,
                Vec2::ZERO,
                0.,
                1.,
                CameraCollision { physics: &physics, ignored: Some(wall), skin: 0.05 },
            )
            .unwrap();
        assert!(clear.position.z > blocked.position.z);
        assert!(camera
            .step_jolt(
                Vec3::ZERO,
                Vec2::ZERO,
                0.,
                0.1,
                CameraCollision { physics: &physics, ignored: None, skin: f32::NAN }
            )
            .is_none());
    }
}
