use glam::{DVec3, Vec3};

pub struct NavAgent {
    pub goal: Vec3,
    pub radius: f32,
    pub speed: f32,
}

impl NavAgent {
    pub fn steer(&self, position: Vec3, dt: f32) -> Vec3 {
        if !position.is_finite()
            || !self.goal.is_finite()
            || !dt.is_finite()
            || dt < 0.
            || !self.speed.is_finite()
            || self.speed < 0.
        {
            return position;
        }
        // Use wider arithmetic for differences and squared lengths of finite f32 positions.
        let start = position.as_dvec3();
        let delta = self.goal.as_dvec3() - start;
        let length = delta.length();
        let distance = f64::from(self.speed) * f64::from(dt);
        if length <= distance {
            self.goal
        } else if distance == 0. {
            position
        } else {
            (start + delta * (distance / length)).as_vec3()
        }
    }
}

/// A path whose coordinates have been validated once at construction.
#[derive(Debug, Clone)]
pub struct WaypointPath(Vec<Vec3>, Vec<f64>, Vec<f64>);

impl WaypointPath {
    fn segment_length(&self, segment: usize) -> f64 {
        let delta = self.0[segment + 1].as_dvec3() - self.0[segment].as_dvec3();
        delta.x.hypot(delta.y).hypot(delta.z)
    }

    pub fn new(points: Vec<Vec3>) -> Option<Self> {
        if !points.iter().all(|point| point.is_finite()) {
            return None;
        }
        let mut suffix = Vec::new();
        suffix.try_reserve_exact(points.len()).ok()?;
        suffix.resize(points.len(), 0.);
        let mut prefix = Vec::new();
        prefix.try_reserve_exact(points.len()).ok()?;
        prefix.resize(points.len(), 0.);
        let mut lengths = Vec::new();
        lengths.try_reserve_exact(points.len().saturating_sub(1)).ok()?;
        for i in 0..points.len().saturating_sub(1) {
            let delta = points[i + 1].as_dvec3() - points[i].as_dvec3();
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            lengths.push(length);
            prefix[i + 1] = prefix[i] + length;
            if !prefix[i + 1].is_finite() {
                return None;
            }
        }
        for i in (0..lengths.len()).rev() {
            suffix[i] = suffix[i + 1] + lengths[i];
            if !suffix[i].is_finite() {
                return None;
            }
        }
        Some(Self(points, suffix, prefix))
    }

    /// Remove intermediate waypoints only when the shortcut is visible.
    /// Existing adjacent segments are assumed valid. Unchecked suffixes are retained.
    pub fn simplify(
        &self,
        max_checks: usize,
        visible: impl FnMut(Vec3, Vec3) -> bool,
    ) -> Option<(Self, SimplificationStats)> {
        let (points, stats) = simplify_points(&self.0, max_checks, visible)?;
        Some((Self::new(points)?, stats))
    }

    /// Project a position onto a bounded range of local route segments.
    pub fn project(&self, position: Vec3, first_segment: usize, max_segments: usize) -> Option<LocalRouteProgress> {
        if !position.is_finite() || max_segments == 0 {
            return None;
        }
        let count = self.0.len().saturating_sub(1);
        if first_segment >= count {
            return None;
        }
        let end = first_segment.saturating_add(max_segments).min(count);
        let mut best: Option<LocalRouteProgress> = None;
        for segment in first_segment..end {
            let start = self.0[segment].as_dvec3();
            let delta = self.0[segment + 1].as_dvec3() - start;
            let length_squared = delta.length_squared();
            let fraction = if length_squared > 0. {
                ((position.as_dvec3() - start).dot(delta) / length_squared).clamp(0., 1.)
            } else {
                0.
            };
            let point = start + delta * fraction;
            let lateral_distance = (position.as_dvec3() - point).length();
            if best.is_none_or(|previous| lateral_distance < previous.lateral_distance) {
                let distance = self.distance_at(segment, fraction)?;
                best = Some(LocalRouteProgress {
                    sample: LocalRouteSample { position: point.as_vec3(), segment, fraction },
                    lateral_distance,
                    distance,
                    remaining: self.1[segment] * (1. - fraction) + self.1[segment + 1] * fraction,
                });
            }
        }
        best
    }

    /// Sample by distance from the start, clamping distances past the end.
    pub fn sample_distance(&self, distance: f64) -> Option<LocalRouteSample> {
        let first = *self.0.first()?;
        if !distance.is_finite() || distance < 0. {
            return None;
        }
        if self.0.len() == 1 || distance == 0. {
            return Some(LocalRouteSample { position: first, segment: 0, fraction: 0. });
        }
        let total = *self.2.last()?;
        if distance >= total {
            let segment = self.0.len() - 2;
            return Some(LocalRouteSample { position: self.0[segment + 1], segment, fraction: 1. });
        }
        let next = self.2.partition_point(|&prefix| prefix <= distance);
        let segment = next.saturating_sub(1).min(self.0.len() - 2);
        let length = self.segment_length(segment);
        let fraction = if length > 0. { ((distance - self.2[segment]) / length).clamp(0., 1.) } else { 0. };
        let position = self.0[segment].as_dvec3().lerp(self.0[segment + 1].as_dvec3(), fraction).as_vec3();
        Some(LocalRouteSample { position, segment, fraction })
    }

    /// Convert a segment fraction into distance from the route start.
    pub fn distance_at(&self, segment: usize, fraction: f64) -> Option<f64> {
        if !(0. ..=1.).contains(&fraction) || segment >= self.0.len().saturating_sub(1) {
            return None;
        }
        Some(self.2[segment] + self.segment_length(segment) * fraction)
    }

    /// Encode a bounded local-space route.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        self.encode_into(&mut bytes)?;
        Some(bytes)
    }

    /// Encode into reusable storage. Oversized routes leave it unchanged.
    pub fn encode_into(&self, bytes: &mut Vec<u8>) -> Option<()> {
        const MAX_POINTS: usize = 1_000_000;
        if self.0.len() > MAX_POINTS {
            return None;
        }
        let size = self.0.len().checked_mul(12)?.checked_add(8)?;
        bytes.try_reserve(size.saturating_sub(bytes.len())).ok()?;
        bytes.clear();
        bytes.extend_from_slice(b"GLP1");
        bytes.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for point in &self.0 {
            for component in point.to_array() {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        Some(())
    }

    /// Decode a complete local route and rebuild cached distances.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        const MAX_POINTS: usize = 1_000_000;
        if bytes.len() < 8 || &bytes[..4] != b"GLP1" {
            return None;
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        if count > MAX_POINTS || count.checked_mul(12)?.checked_add(8)? != bytes.len() {
            return None;
        }
        let mut points = Vec::new();
        points.try_reserve_exact(count).ok()?;
        for entry in bytes[8..].as_chunks::<12>().0 {
            let x = f32::from_le_bytes(entry[0..4].try_into().ok()?);
            let y = f32::from_le_bytes(entry[4..8].try_into().ok()?);
            let z = f32::from_le_bytes(entry[8..12].try_into().ok()?);
            points.push(Vec3::new(x, y, z));
        }
        Self::new(points)
    }

    pub fn points(&self) -> &[Vec3] {
        &self.0
    }
}

/// Follow a waypoint path using a distance budget for the current tick.
/// Work performed while checking path shortcuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimplificationStats {
    pub visibility_checks: usize,
    pub removed: usize,
    pub budget_exhausted: bool,
}

fn simplify_points<T: Copy>(
    points: &[T],
    max_checks: usize,
    mut visible: impl FnMut(T, T) -> bool,
) -> Option<(Vec<T>, SimplificationStats)> {
    let mut output = Vec::new();
    output.try_reserve_exact(points.len()).ok()?;
    let mut checks = 0;
    let mut exhausted = false;
    if let Some(&first) = points.first() {
        output.push(first);
        let mut current = 0;
        while current + 1 < points.len() {
            let mut next = current + 1;
            for candidate in (current + 2..points.len()).rev() {
                if checks == max_checks {
                    exhausted = true;
                    break;
                }
                checks += 1;
                if visible(points[current], points[candidate]) {
                    next = candidate;
                    break;
                }
            }
            if exhausted {
                output.extend_from_slice(&points[current + 1..]);
                break;
            }
            output.push(points[next]);
            current = next;
        }
    }
    let stats = SimplificationStats {
        visibility_checks: checks,
        removed: points.len() - output.len(),
        budget_exhausted: exhausted,
    };
    Some((output, stats))
}

/// The cursor points to the next waypoint and advances past reached points.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PathCursor {
    pub next: usize,
}

/// World-space waypoints for large worlds. Coordinates remain in double precision.
#[derive(Debug, Clone)]
pub struct WorldWaypointPath(Vec<DVec3>, Vec<f64>, Vec<f64>);

impl WorldWaypointPath {
    fn segment_length(&self, segment: usize) -> f64 {
        let delta = self.0[segment + 1] - self.0[segment];
        delta.x.hypot(delta.y).hypot(delta.z)
    }

    pub fn new(points: Vec<DVec3>) -> Option<Self> {
        if !points.iter().all(|p| p.is_finite() && p.abs().max_element() <= 1.0e100) {
            return None;
        }
        // Cache distances from each waypoint to the goal for steering queries.
        let mut suffix = Vec::new();
        suffix.try_reserve_exact(points.len()).ok()?;
        suffix.resize(points.len(), 0.);
        let mut prefix = Vec::new();
        prefix.try_reserve_exact(points.len()).ok()?;
        prefix.resize(points.len(), 0.);
        let mut lengths = Vec::new();
        lengths.try_reserve_exact(points.len().saturating_sub(1)).ok()?;
        for i in 0..points.len().saturating_sub(1) {
            let delta = points[i + 1] - points[i];
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            lengths.push(length);
            prefix[i + 1] = prefix[i] + length;
            if !prefix[i + 1].is_finite() {
                return None;
            }
        }
        for i in (0..lengths.len()).rev() {
            suffix[i] = suffix[i + 1] + lengths[i];
            if !suffix[i].is_finite() {
                return None;
            }
        }
        Some(Self(points, suffix, prefix))
    }

    /// Find the closest point on a bounded range of route segments.
    /// The caller must validate reachability before moving to the returned point.
    pub fn project(&self, position: DVec3, first_segment: usize, max_segments: usize) -> Option<RouteProjection> {
        if !position.is_finite() || position.abs().max_element() > 1.0e100 {
            return None;
        }
        let count = self.0.len().saturating_sub(1);
        if first_segment >= count || max_segments == 0 {
            return None;
        }
        let end = first_segment.saturating_add(max_segments).min(count);
        let mut best: Option<RouteProjection> = None;
        for i in first_segment..end {
            let start = self.0[i];
            let delta = self.0[i + 1] - start;
            let length_squared = delta.length_squared();
            let t =
                if length_squared > 0. { ((position - start).dot(delta) / length_squared).clamp(0., 1.) } else { 0. };
            let point = start + delta * t;
            let distance = (position - point).length();
            if best.is_none_or(|previous| distance < previous.distance) {
                best = Some(RouteProjection { point, segment: i, fraction: t, distance });
            }
        }
        best
    }

    /// Project onto a bounded segment range and report progress along the route.
    pub fn project_progress(
        &self,
        position: DVec3,
        first_segment: usize,
        max_segments: usize,
    ) -> Option<WorldRouteProgress> {
        let projection = self.project(position, first_segment, max_segments)?;
        let distance = self.distance_at(projection.segment, projection.fraction)?;
        let remaining = self.1[projection.segment] * (1. - projection.fraction)
            + self.1[projection.segment + 1] * projection.fraction;
        Some(WorldRouteProgress { projection, distance, remaining })
    }

    /// Sample by distance from the route start. Distances beyond the end
    /// clamp to the last waypoint. Empty paths have no sample.
    pub fn sample_distance(&self, distance: f64) -> Option<WorldRouteSample> {
        if !distance.is_finite() || distance < 0. {
            return None;
        }
        let first = *self.0.first()?;
        if self.0.len() == 1 || distance == 0. {
            return Some(WorldRouteSample { position: first, segment: 0, fraction: 0. });
        }
        let total = *self.2.last()?;
        if distance >= total {
            let segment = self.0.len() - 2;
            return Some(WorldRouteSample { position: self.0[segment + 1], segment, fraction: 1. });
        }
        let next = self.2.partition_point(|&prefix| prefix <= distance);
        let segment = next.saturating_sub(1).min(self.0.len() - 2);
        let length = self.segment_length(segment);
        let fraction = if length > 0. { ((distance - self.2[segment]) / length).clamp(0., 1.) } else { 0. };
        let position = self.0[segment].lerp(self.0[segment + 1], fraction);
        Some(WorldRouteSample { position, segment, fraction })
    }

    /// Convert a segment fraction into distance from the route start.
    pub fn distance_at(&self, segment: usize, fraction: f64) -> Option<f64> {
        if !(0. ..=1.).contains(&fraction) || segment >= self.0.len().saturating_sub(1) {
            return None;
        }
        Some(self.2[segment] + self.segment_length(segment) * fraction)
    }

    /// Encode a bounded world-space route in versioned little-endian form.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        self.encode_into(&mut bytes)?;
        Some(bytes)
    }

    /// Encode into reusable storage. Oversized routes leave it unchanged.
    pub fn encode_into(&self, bytes: &mut Vec<u8>) -> Option<()> {
        const MAX_POINTS: usize = 1_000_000;
        if self.0.len() > MAX_POINTS {
            return None;
        }
        let size = self.0.len().checked_mul(24)?.checked_add(8)?;
        bytes.try_reserve(size.saturating_sub(bytes.len())).ok()?;
        bytes.clear();
        bytes.extend_from_slice(b"GWP1");
        bytes.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for point in &self.0 {
            for component in point.to_array() {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        Some(())
    }

    /// Decode a complete route and rebuild its cached distances.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        const MAX_POINTS: usize = 1_000_000;
        if bytes.len() < 8 || &bytes[..4] != b"GWP1" {
            return None;
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        if count > MAX_POINTS || count.checked_mul(24)?.checked_add(8)? != bytes.len() {
            return None;
        }
        let mut points = Vec::new();
        points.try_reserve_exact(count).ok()?;
        for entry in bytes[8..].as_chunks::<24>().0 {
            let x = f64::from_le_bytes(entry[0..8].try_into().ok()?);
            let y = f64::from_le_bytes(entry[8..16].try_into().ok()?);
            let z = f64::from_le_bytes(entry[16..24].try_into().ok()?);
            points.push(DVec3::new(x, y, z));
        }
        Self::new(points)
    }

    /// Simplify in world coordinates using a bounded number of visibility checks.
    pub fn simplify(
        &self,
        max_checks: usize,
        visible: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<(Self, SimplificationStats)> {
        let (points, stats) = simplify_points(&self.0, max_checks, visible)?;
        Some((Self::new(points)?, stats))
    }

    pub fn points(&self) -> &[DVec3] {
        &self.0
    }
}

/// Closest route point and its distance along the route.
#[derive(Debug, Clone, Copy)]
pub struct WorldRouteProgress {
    pub projection: RouteProjection,
    pub distance: f64,
    pub remaining: f64,
}

/// Local route projection with lateral and along-route distances.
#[derive(Debug, Clone, Copy)]
pub struct LocalRouteProgress {
    pub sample: LocalRouteSample,
    pub lateral_distance: f64,
    pub distance: f64,
    pub remaining: f64,
}

/// A position on a local route sampled by distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalRouteSample {
    pub position: Vec3,
    pub segment: usize,
    pub fraction: f64,
}

/// A position on a world route sampled by distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldRouteSample {
    pub position: DVec3,
    pub segment: usize,
    pub fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteProjection {
    pub point: DVec3,
    pub segment: usize,
    pub fraction: f64,
    pub distance: f64,
}

/// Result of a bounded path advance. Unused distance is discarded when the
/// waypoint budget is exhausted, so callers can choose their own catch-up policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathAdvance<T> {
    pub position: T,
    pub waypoints_checked: usize,
    pub complete: bool,
    pub budget_exhausted: bool,
}

/// Result of a movement checked against caller-provided world geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheckedPathAdvance<T> {
    pub advance: PathAdvance<T>,
    pub blocked: bool,
    pub unused_distance: f64,
}

/// Checked advancement in double-precision world coordinates.
pub type CheckedWorldAdvance = CheckedPathAdvance<DVec3>;

/// Limits for world-space steering.
#[derive(Debug, Clone, Copy)]
pub struct SteeringSettings {
    pub max_speed: f64,
    pub acceleration: f64,
    pub lookahead: f64,
    pub max_checks: usize,
}

/// Steering velocity and the lookahead sample used to compute it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldSteering {
    pub velocity: DVec3,
    pub lookahead: PathLookahead<DVec3>,
}

/// Steering in local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalSteering {
    pub velocity: Vec3,
    pub lookahead: PathLookahead<Vec3>,
}

fn steering_velocity(
    position: DVec3,
    velocity: DVec3,
    target: DVec3,
    remaining: f64,
    dt: f64,
    settings: SteeringSettings,
) -> Option<DVec3> {
    let SteeringSettings { max_speed, acceleration, lookahead, .. } = settings;
    if !velocity.is_finite()
        || !max_speed.is_finite()
        || max_speed < 0.
        || !acceleration.is_finite()
        || acceleration < 0.
        || !dt.is_finite()
        || dt < 0.
        || !lookahead.is_finite()
        || lookahead <= 0.
    {
        return None;
    }
    let direction = target - position;
    let length = direction.x.hypot(direction.y).hypot(direction.z);
    let speed = (acceleration.sqrt() * remaining.sqrt() * 2.0_f64.sqrt()).min(max_speed);
    let desired = if length > 0. { direction / length * speed } else { DVec3::ZERO };
    let delta = desired - velocity;
    let change = delta.x.hypot(delta.y).hypot(delta.z);
    let limit = acceleration * dt;
    if !change.is_finite() || !limit.is_finite() {
        return None;
    }
    let result = if change <= limit { desired } else { velocity + delta / change * limit };
    result.is_finite().then_some(result)
}

/// A sampled point ahead of the cursor without changing its state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathLookahead<T> {
    pub position: T,
    pub waypoints_checked: usize,
    pub budget_exhausted: bool,
}

/// A lookahead constrained by visibility from the agent's current position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleLookahead<T> {
    pub sample: PathLookahead<T>,
    pub blocked: bool,
}

impl PathCursor {
    /// Reacquire a displaced agent on a bounded world-route window.
    /// On success return the approved position for the caller to apply.
    pub fn reacquire_world(
        &mut self,
        position: DVec3,
        path: &WorldWaypointPath,
        first_segment: usize,
        max_segments: usize,
        can_move: impl FnOnce(DVec3, DVec3) -> bool,
    ) -> Option<DVec3> {
        let projection = path.project(position, first_segment, max_segments)?;
        if !can_move(position, projection.point) {
            return None;
        }
        self.next = projection.segment + 1;
        Some(projection.point)
    }

    /// Reacquire a local route only after validating the projected move.
    pub fn reacquire(
        &mut self,
        position: Vec3,
        path: &WaypointPath,
        first_segment: usize,
        max_segments: usize,
        can_move: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> Option<Vec3> {
        let projection = path.project(position, first_segment, max_segments)?;
        if !can_move(position, projection.sample.position) {
            return None;
        }
        self.next = projection.sample.segment + 1;
        Some(projection.sample.position)
    }

    /// Advance along a large-world route without converting positions to f32.
    pub fn advance_world(&mut self, position: DVec3, path: &WorldWaypointPath, speed: f64, dt: f64) -> DVec3 {
        self.advance_world_limited(position, path, speed, dt, usize::MAX).map_or(position, |result| result.position)
    }

    /// Bound waypoint checks, including coincident waypoints. Invalid inputs
    /// return None and leave the cursor unchanged.
    pub fn advance_world_limited(
        &mut self,
        position: DVec3,
        path: &WorldWaypointPath,
        speed: f64,
        dt: f64,
        max_checks: usize,
    ) -> Option<PathAdvance<DVec3>> {
        self.advance_world_checked(position, path, speed, dt, max_checks, |_, _| true).map(|result| result.advance)
    }

    /// Check each proposed movement segment before advancing the cursor.
    /// Rejection preserves the last accepted position and unused distance.
    pub fn advance_world_checked(
        &mut self,
        position: DVec3,
        path: &WorldWaypointPath,
        speed: f64,
        dt: f64,
        max_checks: usize,
        can_move: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<CheckedWorldAdvance> {
        let budget = speed * dt;
        if !position.is_finite()
            || position.abs().max_element() > 1.0e100
            || !speed.is_finite()
            || speed < 0.
            || !dt.is_finite()
            || dt < 0.
            || !budget.is_finite()
            || self.next > path.0.len()
        {
            return None;
        }
        Some(self.advance_points(position, &path.0, budget, max_checks, |point| *point, can_move))
    }

    /// Sample ahead on a world path, limiting the number of waypoint checks.
    pub fn lookahead_world(
        &self,
        position: DVec3,
        path: &WorldWaypointPath,
        distance: f64,
        max_checks: usize,
    ) -> Option<PathLookahead<DVec3>> {
        if !position.is_finite()
            || position.abs().max_element() > 1.0e100
            || !distance.is_finite()
            || distance < 0.
            || self.next > path.0.len()
        {
            return None;
        }
        Some(self.lookahead_points(position, &path.0, distance, max_checks, |p| *p))
    }

    /// Sample ahead on a local path without changing the cursor.
    pub fn lookahead(
        &self,
        position: Vec3,
        path: &WaypointPath,
        distance: f64,
        max_checks: usize,
    ) -> Option<PathLookahead<Vec3>> {
        if !position.is_finite() || !distance.is_finite() || distance < 0. || self.next > path.0.len() {
            return None;
        }
        let result = self.lookahead_points(position.as_dvec3(), &path.0, distance, max_checks, |p| p.as_dvec3());
        Some(PathLookahead {
            position: result.position.as_vec3(),
            waypoints_checked: result.waypoints_checked,
            budget_exhausted: result.budget_exhausted,
        })
    }

    /// Follow the route up to the first waypoint that cannot be seen directly.
    /// The visibility callback must validate the whole segment for the agent.
    pub fn lookahead_visible(
        &self,
        position: Vec3,
        path: &WaypointPath,
        distance: f64,
        max_checks: usize,
        mut visible: impl FnMut(Vec3, Vec3) -> bool,
    ) -> Option<VisibleLookahead<Vec3>> {
        if !position.is_finite() || !distance.is_finite() || distance < 0. || self.next > path.0.len() {
            return None;
        }
        let result = self.visible_points(
            position.as_dvec3(),
            &path.0,
            distance,
            max_checks,
            |p| p.as_dvec3(),
            |a, b| visible(a.as_vec3(), b.as_vec3()),
        );
        Some(VisibleLookahead {
            sample: PathLookahead {
                position: result.sample.position.as_vec3(),
                waypoints_checked: result.sample.waypoints_checked,
                budget_exhausted: result.sample.budget_exhausted,
            },
            blocked: result.blocked,
        })
    }

    /// Double-precision version of visibility-constrained lookahead.
    pub fn lookahead_world_visible(
        &self,
        position: DVec3,
        path: &WorldWaypointPath,
        distance: f64,
        max_checks: usize,
        visible: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<VisibleLookahead<DVec3>> {
        if !position.is_finite()
            || position.abs().max_element() > 1.0e100
            || !distance.is_finite()
            || distance < 0.
            || self.next > path.0.len()
        {
            return None;
        }
        Some(self.visible_points(position, &path.0, distance, max_checks, |p| *p, visible))
    }

    #[allow(clippy::too_many_arguments)]
    fn visible_points<T>(
        &self,
        origin: DVec3,
        points: &[T],
        mut distance: f64,
        max_checks: usize,
        convert: impl Fn(&T) -> DVec3,
        mut visible: impl FnMut(DVec3, DVec3) -> bool,
    ) -> VisibleLookahead<DVec3> {
        let mut position = origin;
        let mut checked = 0;
        let mut blocked = false;
        for target in points[self.next..].iter().take(max_checks).map(convert) {
            if distance == 0. {
                break;
            }
            checked += 1;
            let delta = target - position;
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            let candidate = if length > distance { position + delta / length * distance } else { target };
            if !visible(origin, candidate) {
                blocked = true;
                break;
            }
            position = candidate;
            if length >= distance {
                distance = 0.;
                break;
            }
            distance -= length;
        }
        VisibleLookahead {
            sample: PathLookahead {
                position,
                waypoints_checked: checked,
                budget_exhausted: !blocked && distance > 0. && checked < points.len() - self.next,
            },
            blocked,
        }
    }

    fn lookahead_points<T>(
        &self,
        mut position: DVec3,
        points: &[T],
        mut distance: f64,
        max_checks: usize,
        convert: impl Fn(&T) -> DVec3,
    ) -> PathLookahead<DVec3> {
        let mut checked = 0;
        for target in points[self.next..].iter().take(max_checks).map(convert) {
            if distance == 0. {
                break;
            }
            checked += 1;
            let delta = target - position;
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            if length > distance {
                position += (delta / length) * distance;
                distance = 0.;
                break;
            }
            position = target;
            distance -= length;
        }
        PathLookahead {
            position,
            waypoints_checked: checked,
            budget_exhausted: distance > 0. && checked < points.len() - self.next,
        }
    }

    /// Compute acceleration-limited steering and brake near the path end.
    /// The caller resolves collisions and advances the cursor after movement.
    pub fn steer_world(
        &self,
        position: DVec3,
        velocity: DVec3,
        path: &WorldWaypointPath,
        dt: f64,
        settings: SteeringSettings,
    ) -> Option<WorldSteering> {
        let sample = self.lookahead_world(position, path, settings.lookahead, settings.max_checks)?;
        let remaining = self.remaining_world_distance(position, path)?;
        let velocity = steering_velocity(position, velocity, sample.position, remaining, dt, settings)?;
        Some(WorldSteering { velocity, lookahead: sample })
    }

    /// Compute local-space steering with the same limits as world steering.
    pub fn steer(
        &self,
        position: Vec3,
        velocity: Vec3,
        path: &WaypointPath,
        dt: f64,
        settings: SteeringSettings,
    ) -> Option<LocalSteering> {
        let sample = self.lookahead(position, path, settings.lookahead, settings.max_checks)?;
        let remaining = self.remaining_distance(position, path)?;
        let next = steering_velocity(
            position.as_dvec3(),
            velocity.as_dvec3(),
            sample.position.as_dvec3(),
            remaining,
            dt,
            settings,
        )?
        .as_vec3();
        next.is_finite().then_some(LocalSteering { velocity: next, lookahead: sample })
    }

    /// Distance along the remaining local path, calculated in double precision.
    pub fn remaining_distance(&self, position: Vec3, path: &WaypointPath) -> Option<f64> {
        if !position.is_finite() || self.next > path.0.len() {
            return None;
        }
        let Some(&next) = path.0.get(self.next) else { return Some(0.) };
        let delta = next.as_dvec3() - position.as_dvec3();
        Some(delta.x.hypot(delta.y).hypot(delta.z) + path.1[self.next])
    }

    /// Distance along the remaining world path from the supplied position.
    pub fn remaining_world_distance(&self, position: DVec3, path: &WorldWaypointPath) -> Option<f64> {
        if !position.is_finite() || position.abs().max_element() > 1.0e100 || self.next > path.0.len() {
            return None;
        }
        let Some(&next) = path.0.get(self.next) else { return Some(0.) };
        let delta = next - position;
        let distance = delta.x.hypot(delta.y).hypot(delta.z) + path.1[self.next];
        distance.is_finite().then_some(distance)
    }

    pub fn is_world_complete(&self, path: &WorldWaypointPath) -> bool {
        self.next >= path.0.len()
    }

    /// Invalid input leaves both the position and cursor unchanged.
    pub fn advance(&mut self, position: Vec3, path: &WaypointPath, speed: f32, dt: f32) -> Vec3 {
        self.advance_limited(position, path, speed, dt, usize::MAX).map_or(position, |result| result.position)
    }

    /// Bound the number of waypoint checks in this update.
    pub fn advance_limited(
        &mut self,
        position: Vec3,
        path: &WaypointPath,
        speed: f32,
        dt: f32,
        max_checks: usize,
    ) -> Option<PathAdvance<Vec3>> {
        self.advance_checked(position, path, speed, dt, max_checks, |_, _| true).map(|result| result.advance)
    }

    /// Advance a local path while checking each proposed segment.
    pub fn advance_checked(
        &mut self,
        position: Vec3,
        path: &WaypointPath,
        speed: f32,
        dt: f32,
        max_checks: usize,
        mut can_move: impl FnMut(Vec3, Vec3) -> bool,
    ) -> Option<CheckedPathAdvance<Vec3>> {
        if !position.is_finite()
            || !speed.is_finite()
            || speed < 0.
            || !dt.is_finite()
            || dt < 0.
            || self.next > path.0.len()
        {
            return None;
        }
        let result = self.advance_points(
            position.as_dvec3(),
            &path.0,
            f64::from(speed) * f64::from(dt),
            max_checks,
            |p| p.as_dvec3(),
            |from, to| can_move(from.as_vec3(), to.as_vec3()),
        );
        Some(CheckedPathAdvance {
            advance: PathAdvance {
                position: result.advance.position.as_vec3(),
                waypoints_checked: result.advance.waypoints_checked,
                complete: result.advance.complete,
                budget_exhausted: result.advance.budget_exhausted,
            },
            blocked: result.blocked,
            unused_distance: result.unused_distance,
        })
    }

    fn advance_points<T>(
        &mut self,
        mut current: DVec3,
        points: &[T],
        mut budget: f64,
        max_checks: usize,
        convert: impl Fn(&T) -> DVec3,
        mut can_move: impl FnMut(DVec3, DVec3) -> bool,
    ) -> CheckedWorldAdvance {
        let mut checked = 0;
        while self.next < points.len() && checked < max_checks {
            let target = convert(&points[self.next]);
            checked += 1;
            let delta = target - current;
            let distance = delta.x.hypot(delta.y).hypot(delta.z);
            let proposed = if distance <= budget {
                target
            } else if budget > 0. {
                current + (delta / distance) * budget
            } else {
                current
            };
            if proposed != current && !can_move(current, proposed) {
                return CheckedWorldAdvance {
                    advance: PathAdvance {
                        position: current,
                        waypoints_checked: checked,
                        complete: false,
                        budget_exhausted: false,
                    },
                    blocked: true,
                    unused_distance: budget,
                };
            }
            if distance <= budget {
                current = target;
                budget -= distance;
                self.next += 1;
            } else {
                return CheckedWorldAdvance {
                    advance: PathAdvance {
                        position: proposed,
                        waypoints_checked: checked,
                        complete: false,
                        budget_exhausted: false,
                    },
                    blocked: false,
                    unused_distance: 0.,
                };
            }
        }
        let complete = self.next == points.len();
        CheckedWorldAdvance {
            advance: PathAdvance {
                position: current,
                waypoints_checked: checked,
                complete,
                budget_exhausted: !complete,
            },
            blocked: false,
            unused_distance: budget,
        }
    }

    pub fn is_complete(&self, path: &WaypointPath) -> bool {
        self.next >= path.0.len()
    }
}

#[test]
fn world_route_projection_is_bounded_and_handles_duplicate_points() {
    let path =
        WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::ZERO, DVec3::X * 10., DVec3::new(10., 0., 10.)]).unwrap();
    let query = DVec3::new(7., 2., 1.);
    let projected = path.project(query, 0, 3).unwrap();
    assert_eq!(projected.segment, 1);
    assert_eq!(projected.point, DVec3::new(7., 0., 0.));
    assert!((projected.distance - 5.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(path.project(query, 0, 1).unwrap().point, DVec3::ZERO);
    assert!(path.project(query, 3, 1).is_none());
    assert!(path.project(query, 0, 0).is_none());
    assert!(path.project(DVec3::NAN, 0, 1).is_none());
}

#[test]
fn world_route_round_trip_preserves_precision_and_rejects_corruption() {
    let points = vec![DVec3::new(1.0e12, 2., 3.), DVec3::new(1.0e12 + 0.25, 2., 3.)];
    let path = WorldWaypointPath::new(points.clone()).unwrap();
    let bytes = path.to_bytes().unwrap();
    let decoded = WorldWaypointPath::from_bytes(&bytes).unwrap();
    assert_eq!(decoded.points(), points);
    assert_eq!(PathCursor::default().remaining_world_distance(points[0], &decoded), Some(0.25));
    assert!(WorldWaypointPath::from_bytes(&bytes[..bytes.len() - 1]).is_none());
    let mut invalid = bytes.clone();
    invalid.push(0);
    assert!(WorldWaypointPath::from_bytes(&invalid).is_none());
    invalid = bytes;
    invalid[8..16].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(WorldWaypointPath::from_bytes(&invalid).is_none());
}

#[test]
fn path_simplification_respects_visibility_and_budget() {
    let points = vec![Vec3::ZERO, Vec3::X, Vec3::X * 2., Vec3::X * 3.];
    let path = WaypointPath::new(points.clone()).unwrap();
    let (direct, stats) = path.simplify(1, |_, _| true).unwrap();
    assert_eq!(direct.points(), &[points[0], points[3]]);
    assert_eq!(stats, SimplificationStats { visibility_checks: 1, removed: 2, budget_exhausted: false });
    let (unchanged, stats) = path.simplify(1, |_, _| false).unwrap();
    assert_eq!(unchanged.points(), points);
    assert!(stats.budget_exhausted);
    let world = WorldWaypointPath::new(points.iter().map(|p| p.as_dvec3()).collect()).unwrap();
    let (direct, _) = world.simplify(1, |_, _| true).unwrap();
    assert_eq!(direct.points().len(), 2);
}

#[test]
fn bounded_cursor_limits_coincident_waypoints_and_validates_inputs() {
    let path = WaypointPath::new(vec![Vec3::ZERO, Vec3::ZERO, Vec3::X, Vec3::X * 2.]).unwrap();
    let mut cursor = PathCursor::default();
    let first = cursor.advance_limited(Vec3::ZERO, &path, 2., 1., 2).unwrap();
    assert_eq!(first.position, Vec3::ZERO);
    assert!(first.budget_exhausted);
    assert_eq!(cursor.next, 2);
    assert!(cursor.advance_limited(first.position, &path, f32::NAN, 1., 2).is_none());
    assert_eq!(cursor.next, 2);
    let last = cursor.advance_limited(first.position, &path, 2., 1., 2).unwrap();
    assert!(last.complete);
    assert_eq!(last.position, Vec3::X * 2.);
    let world = WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::X]).unwrap();
    let mut cursor = PathCursor::default();
    assert!(cursor.advance_world_limited(DVec3::ZERO, &world, 1., 1., 0).unwrap().budget_exhausted);
    assert_eq!(cursor.next, 0);
}

#[test]
fn cached_lengths_match_segment_sums_across_cursor_positions() {
    let origin = DVec3::splat(1.0e9);
    let points: Vec<_> = (0..128).map(|i| origin + DVec3::new((i % 11) as f64, 0., (i % 7) as f64)).collect();
    let path = WorldWaypointPath::new(points.clone()).unwrap();
    for next in 0..=points.len() {
        let position = origin + DVec3::new(0.25, 0., 0.75);
        let expected: f64 = std::iter::once(position)
            .chain(points[next..].iter().copied())
            .collect::<Vec<_>>()
            .windows(2)
            .map(|pair| pair[0].distance(pair[1]))
            .sum();
        let actual = PathCursor { next }.remaining_world_distance(position, &path).unwrap();
        assert!((actual - expected).abs() < 1e-9 * expected.max(1.));
    }
}

#[test]
fn checked_advancement_only_queries_the_proposed_partial_segment() {
    let path = WorldWaypointPath::new(vec![DVec3::X * 10.]).unwrap();
    let mut cursor = PathCursor::default();
    let result = cursor
        .advance_world_checked(DVec3::ZERO, &path, 2., 1., 1, |from, to| {
            assert_eq!(from, DVec3::ZERO);
            assert_eq!(to, DVec3::X * 2.);
            to.x < 3.
        })
        .unwrap();
    assert!(!result.blocked && !result.advance.complete);
    assert_eq!(result.advance.position, DVec3::X * 2.);
    assert_eq!(cursor.next, 0);
}

#[test]
fn local_and_world_steering_agree() {
    let local = WaypointPath::new(vec![Vec3::X * 10.]).unwrap();
    let world = WorldWaypointPath::new(vec![DVec3::X * 10.]).unwrap();
    let settings = SteeringSettings { max_speed: 5., acceleration: 2., lookahead: 1., max_checks: 3 };
    let cursor = PathCursor::default();
    let a = cursor.steer(Vec3::ZERO, Vec3::ZERO, &local, 0.5, settings).unwrap();
    let b = cursor.steer_world(DVec3::ZERO, DVec3::ZERO, &world, 0.5, settings).unwrap();
    assert_eq!(a.velocity.as_dvec3(), b.velocity);
    assert_eq!(a.lookahead.position.as_dvec3(), b.lookahead.position);
    assert!(cursor.steer(Vec3::ZERO, Vec3::NAN, &local, 0.5, settings).is_none());
}

#[test]
fn cached_local_lengths_follow_cursor() {
    let path = WaypointPath::new(vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Z]).unwrap();
    assert_eq!(PathCursor { next: 1 }.remaining_distance(Vec3::ZERO, &path), Some(2.));
    assert_eq!(PathCursor { next: 2 }.remaining_distance(Vec3::X, &path), Some(1.));
    assert_eq!(PathCursor { next: 3 }.remaining_distance(Vec3::ZERO, &path), Some(0.));
    assert!(PathCursor { next: 4 }.remaining_distance(Vec3::ZERO, &path).is_none());
}

#[test]
fn cached_world_lengths_follow_cursor_and_duplicates() {
    let path = WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::X, DVec3::X, DVec3::X + DVec3::Z]).unwrap();
    let cursor = PathCursor { next: 1 };
    assert_eq!(cursor.remaining_world_distance(DVec3::ZERO, &path), Some(2.));
    let cursor = PathCursor { next: 3 };
    assert_eq!(cursor.remaining_world_distance(DVec3::X, &path), Some(1.));
    assert_eq!(PathCursor { next: 4 }.remaining_world_distance(DVec3::ZERO, &path), Some(0.));
    assert!(PathCursor { next: 5 }.remaining_world_distance(DVec3::ZERO, &path).is_none());
}

#[test]
fn world_steering_limits_acceleration_and_brakes() {
    let path = WorldWaypointPath::new(vec![DVec3::X * 10.]).unwrap();
    let cursor = PathCursor::default();
    let steer = cursor
        .steer_world(
            DVec3::ZERO,
            DVec3::ZERO,
            &path,
            0.5,
            SteeringSettings { max_speed: 5., acceleration: 2., lookahead: 1., max_checks: 2 },
        )
        .unwrap();
    assert_eq!(steer.velocity, DVec3::X);
    let brake = cursor
        .steer_world(
            DVec3::X * 10.,
            DVec3::X,
            &path,
            0.25,
            SteeringSettings { max_speed: 5., acceleration: 2., lookahead: 1., max_checks: 2 },
        )
        .unwrap();
    assert_eq!(brake.velocity, DVec3::X * 0.5);
    assert!(cursor
        .steer_world(
            DVec3::ZERO,
            DVec3::ZERO,
            &path,
            1.,
            SteeringSettings { max_speed: 5., acceleration: -1., lookahead: 1., max_checks: 2 }
        )
        .is_none());
    assert_eq!(cursor.next, 0);
}

#[test]
fn lookahead_samples_corners_without_advancing() {
    let path = WaypointPath::new(vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Z]).unwrap();
    let cursor = PathCursor::default();
    let limited = cursor.lookahead(Vec3::ZERO, &path, 1.5, 2).unwrap();
    assert_eq!(limited.position, Vec3::X);
    assert!(limited.budget_exhausted);
    let full = cursor.lookahead(Vec3::ZERO, &path, 1.5, 3).unwrap();
    assert_eq!(full.position, Vec3::X + Vec3::Z * 0.5);
    assert!(!full.budget_exhausted);
    assert_eq!(cursor.next, 0);
    assert!(cursor.lookahead(Vec3::ZERO, &path, f64::NAN, 3).is_none());
    let world = WorldWaypointPath::new(vec![DVec3::X, DVec3::X + DVec3::Z]).unwrap();
    assert_eq!(cursor.lookahead_world(DVec3::ZERO, &world, 1.5, 2).unwrap().position, DVec3::X + DVec3::Z * 0.5);
}

#[test]
fn local_checked_path_preserves_cursor_on_block() {
    let path = WaypointPath::new(vec![Vec3::X, Vec3::X * 2.]).unwrap();
    let mut cursor = PathCursor::default();
    let result = cursor.advance_checked(Vec3::ZERO, &path, 3., 1., 4, |_, to| to.x < 2.).unwrap();
    assert!(result.blocked);
    assert_eq!(result.advance.position, Vec3::X);
    assert_eq!(result.unused_distance, 2.);
    assert_eq!(cursor.next, 1);
    assert!(cursor.advance_checked(Vec3::X, &path, f32::NAN, 1., 4, |_, _| true).is_none());
    assert_eq!(cursor.next, 1);
    assert_eq!(cursor.remaining_distance(Vec3::X, &path), Some(1.));
    assert!(cursor.remaining_distance(Vec3::NAN, &path).is_none());
}

#[test]
fn world_cursor_preserves_tiny_distances_and_reports_remaining_length() {
    let tiny = 1.0e-200;
    let path = WorldWaypointPath::new(vec![DVec3::X * tiny, DVec3::X * (3. * tiny)]).unwrap();
    let mut cursor = PathCursor::default();
    assert_eq!(cursor.remaining_world_distance(DVec3::ZERO, &path), Some(3. * tiny));
    let step = cursor.advance_world_limited(DVec3::ZERO, &path, 0., 1., 2).unwrap();
    assert_eq!(step.position, DVec3::ZERO);
    assert_eq!(cursor.next, 0);
    let step = cursor.advance_world_limited(DVec3::ZERO, &path, tiny, 1., 2).unwrap();
    assert_eq!(step.position, DVec3::X * tiny);
    assert_eq!(cursor.next, 1);
    assert!(cursor.remaining_world_distance(DVec3::NAN, &path).is_none());
}

#[test]
fn checked_world_cursor_retries_blocked_segments() {
    let path = WorldWaypointPath::new(vec![DVec3::X, DVec3::X * 2., DVec3::X * 3.]).unwrap();
    let mut cursor = PathCursor::default();
    let first = cursor.advance_world_checked(DVec3::ZERO, &path, 4., 1., 8, |_, to| to.x < 2.).unwrap();
    assert!(first.blocked);
    assert_eq!(first.advance.position, DVec3::X);
    assert_eq!(first.unused_distance, 3.);
    assert_eq!(cursor.next, 1);
    let last = cursor.advance_world_checked(first.advance.position, &path, 3., 1., 8, |_, _| true).unwrap();
    assert!(last.advance.complete);
    assert!(!last.blocked);
    assert_eq!(last.unused_distance, 1.);
}

#[test]
fn world_cursor_preserves_large_world_offsets() {
    let origin = DVec3::splat(1.0e9);
    let path = WorldWaypointPath::new(vec![origin, origin + DVec3::X, origin + DVec3::X * 3.]).unwrap();
    let mut cursor = PathCursor::default();
    let position = cursor.advance_world(origin, &path, 1.5, 1.);
    assert_eq!(position, origin + DVec3::X * 1.5);
    assert_eq!(cursor.next, 2);
    assert_eq!(cursor.advance_world(position, &path, f64::MAX, 2.), position);
    assert_eq!(cursor.advance_world(position, &path, 5., 1.), origin + DVec3::X * 3.);
    assert!(cursor.is_world_complete(&path));
    assert!(WorldWaypointPath::new(vec![DVec3::NAN]).is_none());
}

#[test]
fn path_cursor_consumes_budget_across_waypoints() {
    let path = WaypointPath::new(vec![Vec3::ZERO, Vec3::X, Vec3::X, Vec3::X * 3.]).unwrap();
    let mut cursor = PathCursor::default();
    let position = cursor.advance(Vec3::ZERO, &path, 2., 1.);
    assert_eq!(position, Vec3::X * 2.);
    assert_eq!(cursor.next, 3);
    assert_eq!(cursor.advance(position, &path, 5., 1.), path.0[3]);
    assert!(cursor.is_complete(&path));
}

#[test]
fn path_cursor_rejects_invalid_input_without_advancing() {
    let mut cursor = PathCursor::default();
    assert!(WaypointPath::new(vec![Vec3::X, Vec3::NAN]).is_none());
    let path = WaypointPath::new(vec![Vec3::X]).unwrap();
    assert_eq!(cursor.next, 0);
    assert_eq!(cursor.advance(Vec3::ZERO, &path, -1., 1.), Vec3::ZERO);
    assert_eq!(cursor.next, 0);
}

#[cfg(feature = "native")]
mod native;
#[cfg(feature = "native")]
pub use native::{NavMesh, PathError};

#[test]
fn steering_stops_at_goal() {
    let a = NavAgent { goal: Vec3::X, radius: 0.4, speed: 4. };
    assert_eq!(a.steer(Vec3::ZERO, 1.), Vec3::X);
}

#[test]
fn invalid_steering_does_not_move_agent() {
    let agent = NavAgent { goal: Vec3::NAN, radius: 0.4, speed: 4. };
    assert_eq!(agent.steer(Vec3::X, 1.), Vec3::X);
    let agent = NavAgent { goal: Vec3::ZERO, radius: 0.4, speed: 4. };
    assert_eq!(agent.steer(Vec3::X, f32::INFINITY), Vec3::X);
    assert_eq!(agent.steer(Vec3::X, -1.), Vec3::X);
}

#[test]
fn steering_handles_extreme_finite_coordinates() {
    let agent = NavAgent { goal: Vec3::X * f32::MAX, radius: 0.4, speed: f32::MAX };
    let next = agent.steer(-Vec3::X * f32::MAX, 1.);
    assert_eq!(next, Vec3::ZERO);
    assert_eq!(agent.steer(-Vec3::X * f32::MAX, 2.), agent.goal);
    let tiny = NavAgent { goal: Vec3::X * f32::MIN_POSITIVE, radius: 0.4, speed: 0. };
    assert_eq!(tiny.steer(Vec3::ZERO, 1.), Vec3::ZERO);
}

#[cfg(test)]
mod route_sampling_tests {
    use super::*;

    #[test]
    fn route_encoders_reuse_storage_and_replace_previous_contents() {
        let local = WaypointPath::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
        let world = WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::X]).unwrap();
        let mut bytes = Vec::with_capacity(128);
        let capacity = bytes.capacity();
        local.encode_into(&mut bytes).unwrap();
        assert_eq!(bytes, local.to_bytes().unwrap());
        world.encode_into(&mut bytes).unwrap();
        assert_eq!(bytes, world.to_bytes().unwrap());
        assert_eq!(bytes.capacity(), capacity);
        assert!(WaypointPath::from_bytes(&bytes).is_none());
        assert!(WorldWaypointPath::from_bytes(&bytes).is_some());
    }

    #[test]
    fn local_route_asset_roundtrip_rejects_invalid_data() {
        let path = WaypointPath::new(vec![Vec3::ZERO, Vec3::new(1., 2., 3.)]).unwrap();
        let bytes = path.to_bytes().unwrap();
        let decoded = WaypointPath::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.points(), path.points());
        assert_eq!(decoded.sample_distance(1.), path.sample_distance(1.));
        assert!(WaypointPath::from_bytes(&bytes[..bytes.len() - 1]).is_none());
        let mut invalid = bytes.clone();
        invalid[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(WaypointPath::from_bytes(&invalid).is_none());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(WaypointPath::from_bytes(&trailing).is_none());
    }

    #[test]
    fn reacquisition_requires_visibility_and_preserves_cursor_on_rejection() {
        let local = WaypointPath::new(vec![Vec3::ZERO, Vec3::X * 4., Vec3::X * 4. + Vec3::Z * 4.]).unwrap();
        let world = WorldWaypointPath::new(local.points().iter().map(|p| p.as_dvec3()).collect()).unwrap();
        let mut cursor = PathCursor::default();
        let position = Vec3::new(5., 0., 2.);
        assert_eq!(cursor.reacquire(position, &local, 0, 2, |_, _| false), None);
        assert_eq!(cursor.next, 0);
        assert_eq!(cursor.reacquire_world(position.as_dvec3(), &world, 0, 2, |_, _| false), None);
        assert_eq!(cursor.next, 0);
        assert_eq!(
            cursor.reacquire(position, &local, 0, 2, |_, to| to == Vec3::new(4., 0., 2.)),
            Some(Vec3::new(4., 0., 2.))
        );
        assert_eq!(cursor.next, 2);
        assert_eq!(cursor.reacquire_world(position.as_dvec3(), &world, 0, 1, |_, _| true), Some(DVec3::X * 4.));
        assert_eq!(cursor.next, 1);
        assert_eq!(cursor.reacquire(position, &local, 0, 0, |_, _| true), None);
        assert_eq!(cursor.next, 1);
    }

    #[test]
    fn local_projection_reports_progress_and_respects_window() {
        let path = WaypointPath::new(vec![Vec3::ZERO, Vec3::X * 4., Vec3::X * 4. + Vec3::Z * 4.]).unwrap();
        let position = Vec3::new(5., 0., 2.);
        let progress = path.project(position, 0, 2).unwrap();
        assert_eq!(progress.sample.segment, 1);
        assert_eq!(progress.distance, 6.);
        assert_eq!(progress.remaining, 2.);
        assert_eq!(progress.lateral_distance, 1.);
        assert_eq!(path.project(position, 0, 1).unwrap().distance, 4.);
        assert!(path.project(Vec3::NAN, 0, 2).is_none());
    }

    #[test]
    fn projected_progress_respects_segment_window() {
        let path = WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::X * 4., DVec3::X * 4. + DVec3::Z * 4.]).unwrap();
        let position = DVec3::new(5., 0., 2.);
        let progress = path.project_progress(position, 0, 2).unwrap();
        assert_eq!(progress.projection.segment, 1);
        assert_eq!(progress.distance, 6.);
        assert_eq!(progress.remaining, 2.);
        let limited = path.project_progress(position, 0, 1).unwrap();
        assert_eq!(limited.distance, 4.);
        assert!(path.project_progress(position, 0, 0).is_none());
    }

    #[test]
    fn local_distance_sampling_matches_world_route() {
        let points = vec![Vec3::ZERO, Vec3::ZERO, Vec3::X * 2., Vec3::X * 2. + Vec3::Z * 4.];
        let local = WaypointPath::new(points.clone()).unwrap();
        let world = WorldWaypointPath::new(points.iter().map(|p| p.as_dvec3()).collect()).unwrap();
        for distance in [0., 0.5, 2., 3., 6., 100.] {
            let a = local.sample_distance(distance).unwrap();
            let b = world.sample_distance(distance).unwrap();
            assert_eq!(a.position.as_dvec3(), b.position);
            assert_eq!(a.segment, b.segment);
            assert_eq!(local.distance_at(a.segment, a.fraction), world.distance_at(b.segment, b.fraction));
        }
        assert!(local.sample_distance(-1.).is_none());
    }

    #[test]
    fn world_distance_sampling_handles_duplicates_and_endpoints() {
        let path = WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::ZERO, DVec3::X * 2., DVec3::X * 2. + DVec3::Z * 4.])
            .unwrap();
        let sample = path.sample_distance(3.).unwrap();
        assert_eq!(sample.position, DVec3::new(2., 0., 1.));
        assert_eq!(sample.segment, 2);
        assert_eq!(path.distance_at(sample.segment, sample.fraction), Some(3.));
        assert_eq!(path.sample_distance(99.).unwrap().position, DVec3::new(2., 0., 4.));
        assert!(path.sample_distance(f64::NAN).is_none());
        assert!(path.distance_at(9, 0.).is_none());
        assert!(WorldWaypointPath::new(vec![]).unwrap().sample_distance(0.).is_none());
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn sampling_near_start_preserves_short_segments_before_long_routes() {
        let local = WaypointPath::new(vec![Vec3::ZERO, Vec3::X, Vec3::X * 1e20]).unwrap();
        assert_eq!(local.sample_distance(0.5).unwrap().position, Vec3::X * 0.5);
        assert_eq!(local.distance_at(0, 0.5), Some(0.5));
        let world = WorldWaypointPath::new(vec![DVec3::ZERO, DVec3::X, DVec3::X * 1e50]).unwrap();
        assert_eq!(world.sample_distance(0.5).unwrap().position, DVec3::X * 0.5);
        assert_eq!(world.distance_at(0, 0.5), Some(0.5));
    }
}

#[cfg(test)]
mod visibility_lookahead_tests {
    use super::*;

    #[test]
    fn stops_at_first_occluded_waypoint_without_changing_cursor() {
        let path = WaypointPath::new(vec![Vec3::X, Vec3::X + Vec3::Y, Vec3::Y * 2.]).unwrap();
        let cursor = PathCursor { next: 0 };
        let mut checks = 0;
        let result = cursor
            .lookahead_visible(Vec3::ZERO, &path, 5., 8, |origin, target| {
                assert_eq!(origin, Vec3::ZERO);
                checks += 1;
                target.y == 0.
            })
            .unwrap();
        assert!(result.blocked);
        assert_eq!(result.sample.position, Vec3::X);
        assert_eq!(checks, 2);
        assert!(!result.sample.budget_exhausted);
        assert_eq!(cursor.next, 0);
        let limited = cursor.lookahead_visible(Vec3::ZERO, &path, 5., 1, |_, _| true).unwrap();
        assert!(!limited.blocked && limited.sample.budget_exhausted);
        let partial = cursor.lookahead_visible(Vec3::ZERO, &path, 0.5, 1, |_, _| true).unwrap();
        assert_eq!(partial.sample.position, Vec3::X * 0.5);
    }

    #[test]
    fn world_visibility_keeps_double_precision() {
        let origin = DVec3::new(1e12, 0., 0.);
        let path = WorldWaypointPath::new(vec![origin + DVec3::X, origin + DVec3::X * 2.]).unwrap();
        let cursor = PathCursor { next: 0 };
        let result = cursor.lookahead_world_visible(origin, &path, 1.5, 4, |_, _| true).unwrap();
        assert_eq!(result.sample.position, origin + DVec3::X * 1.5);
        assert!(!result.blocked);
    }
}
