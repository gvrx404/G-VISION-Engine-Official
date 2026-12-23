//! World-space waypoint following for navigation routes.
use glam::{DVec2, DVec3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FollowStatus {
    Idle,
    Moving,
    Blocked,
    Arrived,
}

/// Why a bounded movement update stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowStop {
    Idle,
    Arrived,
    Blocked,
    DistanceUsed,
    WaypointBudget,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollowStep {
    pub position: DVec3,
    pub stop: FollowStop,
    pub unused_distance: f64,
    pub waypoints_checked: usize,
}

/// Lookahead sampling result. A budget-limited sample is the last checked
/// waypoint, allowing steering to continue with a conservative target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookaheadSample {
    pub position: DVec3,
    pub waypoints_checked: usize,
    pub budget_exhausted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityStop {
    DistanceOrEnd,
    Blocked,
    NotReady,
    WaypointBudget,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleRouteSample {
    pub position: DVec3,
    pub waypoints_checked: usize,
    pub stop: VisibilityStop,
}

/// Acceleration-limited steering and the visibility sample used for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleSteering {
    pub velocity: DVec3,
    pub sample: VisibleRouteSample,
}

/// Nearest point on the remaining route and its distance from the agent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteProjection {
    pub point: DVec3,
    pub distance: f64,
    pub waypoint_index: usize,
    /// Distance along the route from the projected point to the goal.
    pub distance_to_goal: f64,
}

/// Result of checking the remaining sphere route against streamed collision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteCheck {
    Empty,
    Clear,
    Blocked { waypoint: usize },
    NotReady { waypoint: usize },
    BudgetExhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteCheckReport {
    pub result: RouteCheck,
    pub segments_checked: usize,
}

/// Incremental route validation. The route is borrowed until the check ends.
/// Terrain and collision changes automatically restart validation.
pub struct SphereRouteCheck<'a> {
    points: &'a [DVec3],
    next: usize,
    from: DVec3,
    radius: f32,
    clearance: f64,
    completed: bool,
    initial_next: usize,
    initial_from: DVec3,
    signature: Option<(u64, u64)>,
}

impl SphereRouteCheck<'_> {
    /// Index of the next segment's destination, if one remains.
    pub fn next_waypoint(&self) -> Option<usize> {
        (self.next < self.points.len()).then_some(self.next)
    }

    /// Check up to max_segments more segments. A blocked or unavailable
    /// segment is retained for retry on the next call.
    pub fn check_next(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        max_segments: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> RouteCheckReport {
        let signature = (terrain.fingerprint(), collision.query_signature());
        if self.signature.is_some_and(|previous| previous != signature) {
            self.next = self.initial_next;
            self.from = self.initial_from;
            self.completed = false;
        }
        self.signature = Some(signature);
        let mut report = RouteCheckReport { result: RouteCheck::Empty, segments_checked: 0 };
        if self.completed {
            report.result = RouteCheck::Clear;
            return report;
        }
        let foot_offset = DVec3::Y * f64::from(self.radius);
        while self.next < self.points.len() {
            if report.segments_checked == max_segments {
                report.result = RouteCheck::BudgetExhausted;
                return report;
            }
            let to = self.points[self.next];
            report.segments_checked += 1;
            report.result = match collision.sphere_path_clear(terrain, self.from, to, self.radius, scratch) {
                None => RouteCheck::NotReady { waypoint: self.next },
                Some(false) => RouteCheck::Blocked { waypoint: self.next },
                Some(true) if !terrain_clear(terrain, self.from - foot_offset, to - foot_offset, self.clearance) => {
                    RouteCheck::Blocked { waypoint: self.next }
                }
                Some(true) => RouteCheck::Clear,
            };
            if report.result != RouteCheck::Clear {
                return report;
            }
            self.from = to;
            self.next += 1;
        }
        if report.segments_checked > 0 {
            self.completed = true;
            report.result = RouteCheck::Clear;
        }
        report
    }
}

/// Replay state for a route progress monitor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteProgressState {
    pub reference: Option<f64>,
    pub stalled_seconds: f64,
}

/// Detect lack of progress along a route using its remaining distance.
/// Reset after replacing the route or teleporting the agent.
#[derive(Debug, Clone)]
pub struct RouteProgressMonitor {
    minimum_progress: f64,
    timeout: f64,
    reference: Option<f64>,
    stalled_seconds: f64,
    stalled: bool,
}

impl RouteProgressMonitor {
    pub fn new(minimum_progress: f64, timeout: f64) -> Option<Self> {
        if !minimum_progress.is_finite() || minimum_progress <= 0. || !timeout.is_finite() || timeout <= 0. {
            return None;
        }
        Some(Self { minimum_progress, timeout, reference: None, stalled_seconds: 0., stalled: false })
    }

    pub fn state(&self) -> RouteProgressState {
        RouteProgressState { reference: self.reference, stalled_seconds: self.stalled_seconds }
    }

    /// Restore a checkpoint compatible with this monitor's timeout.
    /// Invalid checkpoints leave the monitor unchanged.
    pub fn restore(&mut self, state: RouteProgressState) -> bool {
        if state.reference.is_some_and(|distance| !distance.is_finite() || distance < 0.)
            || !state.stalled_seconds.is_finite()
            || !(0. ..=self.timeout).contains(&state.stalled_seconds)
            || (state.reference.is_none() && state.stalled_seconds != 0.)
        {
            return false;
        }
        self.reference = state.reference;
        self.stalled_seconds = state.stalled_seconds;
        self.stalled = state.stalled_seconds >= self.timeout;
        true
    }

    pub fn reset(&mut self) {
        self.reference = None;
        self.stalled_seconds = 0.;
        self.stalled = false;
    }

    /// Observe a moving agent's remaining route distance. Paused or arrived
    /// agents reset the timer. Invalid observations leave state unchanged.
    pub fn observe(&mut self, remaining: f64, seconds: f64, moving: bool) -> Option<bool> {
        if !remaining.is_finite() || remaining < 0. || !seconds.is_finite() || seconds < 0. {
            return None;
        }
        if !moving || remaining == 0. {
            self.reset();
            return Some(false);
        }
        let Some(reference) = self.reference else {
            self.reference = Some(remaining);
            return Some(false);
        };
        if reference - remaining >= self.minimum_progress {
            self.reference = Some(remaining);
            self.stalled_seconds = 0.;
            self.stalled = false;
        } else {
            self.stalled_seconds = (self.stalled_seconds + seconds).min(self.timeout);
            self.stalled = self.stalled_seconds >= self.timeout;
        }
        Some(self.stalled)
    }
}

/// Replay state for route progress and replan cooldown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteReplanState {
    pub progress: RouteProgressState,
    pub cooldown: f64,
}

impl RouteReplanState {
    /// Encode a portable replay checkpoint. Policy limits are validated on restore.
    pub fn to_bytes(self) -> Option<[u8; 29]> {
        if self.progress.reference.is_some_and(|v| !v.is_finite() || v < 0.)
            || !self.progress.stalled_seconds.is_finite()
            || self.progress.stalled_seconds < 0.
            || (self.progress.reference.is_none() && self.progress.stalled_seconds != 0.)
            || !self.cooldown.is_finite()
            || self.cooldown < 0.
        {
            return None;
        }
        let mut bytes = [0; 29];
        bytes[..4].copy_from_slice(b"GRP1");
        bytes[4] = u8::from(self.progress.reference.is_some());
        bytes[5..13].copy_from_slice(&self.progress.reference.unwrap_or(0.).to_le_bytes());
        bytes[13..21].copy_from_slice(&self.progress.stalled_seconds.to_le_bytes());
        bytes[21..29].copy_from_slice(&self.cooldown.to_le_bytes());
        Some(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 29 || &bytes[..4] != b"GRP1" || bytes[4] > 1 {
            return None;
        }
        let number = |start: usize| Some(f64::from_le_bytes(bytes.get(start..start + 8)?.try_into().ok()?));
        let reference = number(5)?;
        if bytes[4] == 0 && reference != 0. {
            return None;
        }
        let state = Self {
            progress: RouteProgressState {
                reference: (bytes[4] == 1).then_some(reference),
                stalled_seconds: number(13)?,
            },
            cooldown: number(21)?,
        };
        state.to_bytes()?;
        Some(state)
    }
}

/// Rate-limit route searches after a stalled movement attempt.
pub struct RouteReplanPolicy {
    progress: RouteProgressMonitor,
    retry_seconds: f64,
    cooldown: f64,
}

impl RouteReplanPolicy {
    pub fn new(minimum_progress: f64, timeout: f64, retry_seconds: f64) -> Option<Self> {
        if !retry_seconds.is_finite() || retry_seconds <= 0. {
            return None;
        }
        Some(Self { progress: RouteProgressMonitor::new(minimum_progress, timeout)?, retry_seconds, cooldown: 0. })
    }

    pub fn state(&self) -> RouteReplanState {
        RouteReplanState { progress: self.progress.state(), cooldown: self.cooldown }
    }

    /// Restore progress and cooldown together. Invalid state changes nothing.
    pub fn restore(&mut self, state: RouteReplanState) -> bool {
        if !state.cooldown.is_finite() || !(0. ..=self.retry_seconds).contains(&state.cooldown) {
            return false;
        }
        if !self.progress.restore(state.progress) {
            return false;
        }
        self.cooldown = state.cooldown;
        true
    }

    pub fn reset(&mut self) {
        self.progress.reset();
        self.cooldown = 0.;
    }

    /// Return whether a replan may be attempted. Invalid inputs preserve state.
    pub fn observe(&mut self, remaining: f64, seconds: f64, moving: bool) -> Option<bool> {
        let stalled = self.progress.observe(remaining, seconds, moving)?;
        self.cooldown = (self.cooldown - seconds).max(0.);
        Some(stalled && self.cooldown == 0.)
    }

    /// Call after an attempted search, including failed searches.
    pub fn record_attempt(&mut self) {
        self.cooldown = self.retry_seconds;
    }
}

/// Follows a route at a bounded speed. Clear the route when its tiles change.
#[derive(Debug, Default)]
pub struct PathFollower {
    points: Vec<DVec3>,
    suffix_distance: Vec<f64>,
    next: usize,
}

trait NavigationTerrain {
    fn segment_resident(&self, from: DVec3, to: DVec3) -> bool;
    fn height_at(&self, x: f64, z: f64) -> Option<f64>;
    fn ray_hits(&self, origin: DVec3, direction: DVec3, distance: f64) -> bool;
}

impl NavigationTerrain for crate::WorldStream {
    fn segment_resident(&self, from: DVec3, to: DVec3) -> bool {
        self.terrain_segment_resident(from, to)
    }
    fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        self.height(x, z)
    }
    fn ray_hits(&self, origin: DVec3, direction: DVec3, distance: f64) -> bool {
        self.raycast_terrain(origin, direction, distance).is_some()
    }
}

impl NavigationTerrain for crate::partition_terrain::PartitionTerrain {
    fn segment_resident(&self, from: DVec3, to: DVec3) -> bool {
        self.segment_resident(from, to)
    }
    fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        self.height_at(x, z)
    }
    fn ray_hits(&self, origin: DVec3, direction: DVec3, distance: f64) -> bool {
        self.raycast(origin, direction, distance).is_some()
    }
}

fn terrain_clear(world: &impl NavigationTerrain, from: DVec3, to: DVec3, clearance: f64) -> bool {
    if !world.segment_resident(from, to) {
        return false;
    }
    for p in [from, to] {
        let Some(height) = world.height_at(p.x, p.z) else { return false };
        if p.y + clearance < height {
            return false;
        }
    }
    let delta = to - from;
    let distance = delta.length();
    distance == 0. || !world.ray_hits(from + DVec3::Y * clearance, delta, distance)
}

#[cfg(feature = "physics")]
fn capsule_clear(
    physics: &gv_jolt::Physics,
    origin: DVec3,
    from: DVec3,
    to: DVec3,
    radius: f32,
    half_height: f32,
    ignored: Option<gv_jolt::RigidBody>,
) -> bool {
    let local = (from - origin).as_vec3();
    let delta = (to - from).as_vec3();
    if !local.is_finite()
        || !delta.is_finite()
        || local.abs().max_element() > 100_000.
        || delta.abs().max_element() > 100_000.
    {
        return false;
    }
    if delta.length_squared() < 1e-10 {
        // The sweep API rejects tiny deltas. An enlarged capsule at the start
        // conservatively contains the entire swept volume.
        let expanded = radius + delta.length();
        return matches!(physics.capsule_overlap(local, expanded, half_height, ignored), Ok(None));
    }
    matches!(physics.try_sweep_capsule_ignoring(local, delta, radius, half_height, ignored), Ok(None))
}

impl PathFollower {
    /// Replace the route atomically. An empty route stops the agent.
    pub fn set_path(&mut self, points: &[DVec3]) -> bool {
        if points.len() > 4096 || points.iter().any(|p| !p.is_finite()) {
            return false;
        }
        let mut suffix = vec![0.; points.len()];
        for i in (0..points.len().saturating_sub(1)).rev() {
            let delta = points[i + 1] - points[i];
            suffix[i] = suffix[i + 1] + delta.x.hypot(delta.y).hypot(delta.z);
            if !suffix[i].is_finite() {
                return false;
            }
        }
        self.points.clear();
        self.points.extend_from_slice(points);
        self.suffix_distance = suffix;
        self.next = 0;
        true
    }

    /// Replace the route using currently active navigation tiles and links.
    /// Failed searches leave the existing route unchanged.
    #[cfg(feature = "navigation")]
    pub fn replan_with_streamed_links(
        &mut self,
        navigation: &mut crate::partition_navigation::PartitionNavigation,
        start_tile: &str,
        position: DVec3,
        goal_tile: &str,
        goal: DVec3,
    ) -> bool {
        if !position.is_finite() || !goal.is_finite() {
            return false;
        }
        let Some(points) = navigation.route_with_streamed_links(start_tile, position, goal_tile, goal) else {
            return false;
        };
        self.set_path(&points)
    }

    /// Replan within a native-query budget. A failed search or oversized route
    /// preserves the current path. The boolean reports whether it was replaced.
    #[cfg(feature = "navigation")]
    pub fn replan_with_streamed_links_and_budget(
        &mut self,
        navigation: &mut crate::partition_navigation::PartitionNavigation,
        start_tile: &str,
        position: DVec3,
        goal_tile: &str,
        goal: DVec3,
        max_native_queries: usize,
    ) -> (bool, crate::partition_navigation::RouteSearchStats) {
        let (points, stats) =
            navigation.route_with_streamed_links_and_budget(start_tile, position, goal_tile, goal, max_native_queries);
        let replaced = points.is_some_and(|points| self.set_path(&points));
        (replaced, stats)
    }

    /// Replan a stalled route within the native query budget. Failed searches
    /// retain the current route and start the retry cooldown.
    #[cfg(feature = "navigation")]
    #[allow(clippy::too_many_arguments)]
    pub fn replan_if_stalled(
        &mut self,
        policy: &mut RouteReplanPolicy,
        navigation: &mut crate::partition_navigation::PartitionNavigation,
        start_tile: &str,
        position: DVec3,
        goal_tile: &str,
        goal: DVec3,
        seconds: f64,
        max_native_queries: usize,
    ) -> Option<(bool, crate::partition_navigation::RouteSearchStats)> {
        if !goal.is_finite() {
            return None;
        }
        let remaining = self.remaining_distance(position)?;
        let moving = !self.remaining_waypoints().is_empty();
        if !policy.observe(remaining, seconds, moving)? {
            return None;
        }
        let result = self.replan_with_streamed_links_and_budget(
            navigation,
            start_tile,
            position,
            goal_tile,
            goal,
            max_native_queries,
        );
        policy.record_attempt();
        if result.0 {
            policy.reset();
        }
        Some(result)
    }

    /// Simplify the remaining route using caller-supplied collision visibility.
    /// The route is unchanged if its coordinates cannot be represented by the
    /// navigation path. The visibility budget counts shortcut tests only.
    #[cfg(feature = "navigation")]
    pub fn simplify_with_visibility(
        &mut self,
        max_checks: usize,
        visible: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<gv_nav::SimplificationStats> {
        let path = gv_nav::WorldWaypointPath::new(self.remaining_waypoints().to_vec())?;
        let (simplified, stats) = path.simplify(max_checks, visible)?;
        self.set_path(simplified.points()).then_some(stats)
    }

    /// Simplify against resident terrain. Unloaded segments cannot be shortcuts.
    #[cfg(feature = "navigation")]
    pub fn simplify_on_terrain(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        clearance: f64,
        max_checks: usize,
    ) -> Option<gv_nav::SimplificationStats> {
        if !clearance.is_finite() || clearance < 0. {
            return None;
        }
        self.simplify_with_visibility(max_checks, |from, to| terrain_clear(terrain, from, to, clearance))
    }

    /// Simplify a terrain route only when both terrain and ready streamed
    /// collision geometry permit each shortcut.
    #[cfg(feature = "navigation")]
    pub fn simplify_on_partition_collision(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        clearance: f64,
        max_checks: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<gv_nav::SimplificationStats> {
        if !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        let offset = DVec3::Y * clearance;
        self.simplify_with_visibility(max_checks, |from, to| {
            terrain_clear(terrain, from, to, clearance)
                && collision.line_of_sight(terrain, from + offset, to + offset, scratch) == Some(true)
        })
    }

    /// Simplify sphere-center routes using the streamed collision scene.
    /// The radius must cover the agent's horizontal clearance.
    #[cfg(feature = "navigation")]
    pub fn simplify_on_partition_sphere(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        radius: f32,
        clearance: f64,
        max_checks: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<gv_nav::SimplificationStats> {
        if !radius.is_finite() || radius <= 0. || !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        let foot_offset = DVec3::Y * f64::from(radius);
        self.simplify_with_visibility(max_checks, |from, to| {
            terrain_clear(terrain, from - foot_offset, to - foot_offset, clearance)
                && collision.sphere_path_clear(terrain, from, to, radius, scratch) == Some(true)
        })
    }

    /// Simplify capsule-center routes against resident terrain and physics.
    /// Query failures and stale ignored handles reject the shortcut.
    #[cfg(all(feature = "navigation", feature = "physics"))]
    #[allow(clippy::too_many_arguments)]
    pub fn simplify_on_partition_with_capsule(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        physics: &gv_jolt::Physics,
        physics_origin: DVec3,
        radius: f32,
        half_height: f32,
        clearance: f64,
        ignored: Option<gv_jolt::RigidBody>,
        max_checks: usize,
    ) -> Option<gv_nav::SimplificationStats> {
        if !physics_origin.is_finite()
            || !(0.001..=1000.).contains(&radius)
            || !(0.0..=1000.).contains(&half_height)
            || !clearance.is_finite()
            || clearance <= 0.
        {
            return None;
        }
        let foot_offset = DVec3::Y * (f64::from(radius) + f64::from(half_height));
        self.simplify_with_visibility(max_checks, |from, to| {
            terrain_clear(terrain, from - foot_offset, to - foot_offset, clearance)
                && capsule_clear(physics, physics_origin, from, to, radius, half_height, ignored)
        })
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.suffix_distance.clear();
        self.next = 0;
    }

    /// Waypoints that have yet to be reached.
    pub fn remaining_waypoints(&self) -> &[DVec3] {
        &self.points[self.next..]
    }

    /// Length of the remaining route from the current position.
    pub fn remaining_distance(&self, position: DVec3) -> Option<f64> {
        if !position.is_finite() {
            return None;
        }
        let Some(&target) = self.points.get(self.next) else { return Some(0.) };
        let delta = target - position;
        let distance = delta.x.hypot(delta.y).hypot(delta.z) + self.suffix_distance[self.next];
        distance.is_finite().then_some(distance)
    }

    /// Sample ahead along the remaining route for steering. Returns the final
    /// waypoint when the requested distance exceeds the route length.
    pub fn lookahead(&self, position: DVec3, distance: f64) -> Option<DVec3> {
        self.lookahead_with_budget(position, distance, usize::MAX).map(|sample| sample.position)
    }

    /// Limit the number of segments examined for steering. A zero budget
    /// returns the current position when a route exists.
    pub fn lookahead_with_budget(
        &self,
        position: DVec3,
        distance: f64,
        max_waypoints: usize,
    ) -> Option<LookaheadSample> {
        if !position.is_finite() || !distance.is_finite() || distance < 0. {
            return None;
        }
        let points = self.remaining_waypoints();
        if points.is_empty() {
            return None;
        }
        let mut from = position;
        let mut remaining = distance;
        let mut checked = 0;
        for &target in points.iter().take(max_waypoints) {
            checked += 1;
            let delta = target - from;
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            if !length.is_finite() {
                return None;
            }
            if length > remaining {
                let sample = from + (delta / length) * remaining;
                return sample.is_finite().then_some(LookaheadSample {
                    position: sample,
                    waypoints_checked: checked,
                    budget_exhausted: false,
                });
            }
            remaining -= length;
            from = target;
        }
        Some(LookaheadSample { position: from, waypoints_checked: checked, budget_exhausted: checked < points.len() })
    }

    /// Sample only targets directly reachable from the current position.
    /// A callback returning None indicates unavailable collision data.
    pub fn lookahead_visible(
        &self,
        position: DVec3,
        distance: f64,
        max_waypoints: usize,
        mut visible: impl FnMut(DVec3, DVec3) -> Option<bool>,
    ) -> Option<VisibleRouteSample> {
        if !position.is_finite() || !distance.is_finite() || distance < 0. {
            return None;
        }
        let points = self.remaining_waypoints();
        if points.is_empty() {
            return None;
        }
        let mut from = position;
        let mut remaining = distance;
        let mut checked = 0;
        let mut stop = VisibilityStop::DistanceOrEnd;
        for &target in points.iter().take(max_waypoints) {
            if remaining == 0. {
                break;
            }
            checked += 1;
            let delta = target - from;
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            if !length.is_finite() {
                return None;
            }
            let candidate = if length > remaining { from + delta / length * remaining } else { target };
            if !candidate.is_finite() {
                return None;
            }
            match visible(position, candidate) {
                Some(true) => {}
                Some(false) => {
                    stop = VisibilityStop::Blocked;
                    break;
                }
                None => {
                    stop = VisibilityStop::NotReady;
                    break;
                }
            }
            from = candidate;
            if length >= remaining {
                remaining = 0.;
                break;
            }
            remaining -= length;
        }
        if stop == VisibilityStop::DistanceOrEnd && remaining > 0. && checked < points.len() {
            stop = VisibilityStop::WaypointBudget;
        }
        Some(VisibleRouteSample { position: from, waypoints_checked: checked, stop })
    }

    /// Check direct sphere movement against resident terrain and collision.
    #[cfg(feature = "navigation")]
    #[allow(clippy::too_many_arguments)]
    pub fn lookahead_on_partition_sphere(
        &self,
        position: DVec3,
        distance: f64,
        max_waypoints: usize,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        radius: f32,
        clearance: f64,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<VisibleRouteSample> {
        if !radius.is_finite() || radius <= 0. || !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        let offset = DVec3::Y * f64::from(radius);
        self.lookahead_visible(position, distance, max_waypoints, |from, to| {
            if !terrain.segment_resident(from - offset, to - offset) {
                return None;
            }
            if !terrain_clear(terrain, from - offset, to - offset, clearance) {
                return Some(false);
            }
            collision.sphere_path_clear(terrain, from, to, radius, scratch)
        })
    }

    /// Unit direction toward the lookahead sample. Returns None when the
    /// sample coincides with the position or the input is invalid.
    pub fn steering_direction(&self, position: DVec3, distance: f64) -> Option<DVec3> {
        let delta = self.lookahead(position, distance)? - position;
        let length = delta.x.hypot(delta.y).hypot(delta.z);
        if !length.is_finite() || length == 0. {
            return None;
        }
        Some(delta / length)
    }

    /// Project a position onto the remaining route. Supply the last reached
    /// waypoint or original route start as the first segment's origin.
    /// Equal distances prefer
    /// the earliest waypoint. An empty route has no projection.
    pub fn closest_route_point(&self, position: DVec3, route_start: DVec3) -> Option<RouteProjection> {
        if !position.is_finite() || !route_start.is_finite() {
            return None;
        }
        let mut from = route_start;
        let mut best: Option<RouteProjection> = None;
        for (offset, &to) in self.remaining_waypoints().iter().enumerate() {
            let delta = to - from;
            let length = delta.x.hypot(delta.y).hypot(delta.z);
            if !length.is_finite() {
                return None;
            }
            let point = if length == 0. {
                from
            } else {
                let direction = delta / length;
                let along = (position - from).dot(direction);
                if !along.is_finite() {
                    return None;
                }
                from + direction * along.clamp(0., length)
            };
            let offset_to_point = position - point;
            let distance = offset_to_point.x.hypot(offset_to_point.y).hypot(offset_to_point.z);
            if !point.is_finite() || !distance.is_finite() {
                return None;
            }
            if best.is_none_or(|old| distance < old.distance) {
                best =
                    Some(RouteProjection { point, distance, waypoint_index: self.next + offset, distance_to_goal: 0. });
            }
            from = to;
        }
        let mut best = best?;
        let delta = self.points[best.waypoint_index] - best.point;
        best.distance_to_goal = delta.x.hypot(delta.y).hypot(delta.z) + self.suffix_distance[best.waypoint_index];
        if !best.distance_to_goal.is_finite() {
            return None;
        }
        Some(best)
    }

    /// Compute a world-space steering velocity with bounded acceleration.
    /// The desired speed decreases near the route end using stopping distance.
    /// The caller applies collision resolution to the resulting movement.
    pub fn steering_velocity(
        &self,
        position: DVec3,
        velocity: DVec3,
        max_speed: f64,
        acceleration: f64,
        seconds: f64,
        lookahead: f64,
    ) -> Option<DVec3> {
        if !velocity.is_finite()
            || !max_speed.is_finite()
            || max_speed < 0.
            || !acceleration.is_finite()
            || acceleration < 0.
            || !seconds.is_finite()
            || seconds < 0.
            || !lookahead.is_finite()
            || lookahead <= 0.
        {
            return None;
        }
        let distance = self.remaining_distance(position)?;
        let braking_speed = (2. * acceleration.sqrt() * distance.sqrt() * 0.5_f64.sqrt()).min(max_speed);
        let desired = self.steering_direction(position, lookahead).unwrap_or(DVec3::ZERO) * braking_speed;
        let delta = desired - velocity;
        let length = delta.x.hypot(delta.y).hypot(delta.z);
        let limit = acceleration * seconds;
        if !length.is_finite() || !limit.is_finite() {
            return None;
        }
        let next = if length <= limit { desired } else { velocity + delta / length * limit };
        next.is_finite().then_some(next)
    }

    /// Steer toward a directly reachable target. Missing collision data
    /// stops lookahead at the last verified point. Acceleration limits still
    /// apply when braking.
    #[allow(clippy::too_many_arguments)]
    pub fn steering_visible(
        &self,
        position: DVec3,
        velocity: DVec3,
        max_speed: f64,
        acceleration: f64,
        seconds: f64,
        lookahead: f64,
        max_waypoints: usize,
        visible: impl FnMut(DVec3, DVec3) -> Option<bool>,
    ) -> Option<VisibleSteering> {
        if !velocity.is_finite()
            || !max_speed.is_finite()
            || max_speed < 0.
            || !acceleration.is_finite()
            || acceleration < 0.
            || !seconds.is_finite()
            || seconds < 0.
            || !lookahead.is_finite()
            || lookahead <= 0.
        {
            return None;
        }
        let sample = self.lookahead_visible(position, lookahead, max_waypoints, visible)?;
        let distance = self.remaining_distance(position)?;
        let speed = (2. * acceleration.sqrt() * distance.sqrt() * 0.5_f64.sqrt()).min(max_speed);
        let direction = sample.position - position;
        let length = direction.x.hypot(direction.y).hypot(direction.z);
        if !length.is_finite() {
            return None;
        }
        let desired = if length > 0. { direction / length * speed } else { DVec3::ZERO };
        let delta = desired - velocity;
        let change = delta.x.hypot(delta.y).hypot(delta.z);
        let limit = acceleration * seconds;
        if !change.is_finite() || !limit.is_finite() {
            return None;
        }
        let velocity = if change <= limit { desired } else { velocity + delta / change * limit };
        velocity.is_finite().then_some(VisibleSteering { velocity, sample })
    }

    /// Clear the route if any remaining segment is affected by a world change.
    /// The predicate receives the current position and successive waypoints.
    /// Invalid positions leave the route unchanged.
    pub fn invalidate_if(&mut self, position: DVec3, mut affected: impl FnMut(DVec3, DVec3) -> bool) -> Option<bool> {
        if !position.is_finite() {
            return None;
        }
        let mut from = position;
        for &to in self.remaining_waypoints() {
            if affected(from, to) {
                self.clear();
                return Some(true);
            }
            from = to;
        }
        Some(false)
    }

    /// Invalidate routes crossing or depending on changed partition cells.
    /// Unknown segments invalidate conservatively when changes are present.
    pub fn invalidate_changed_cells(
        &mut self,
        partition: &crate::partition::WorldPartition,
        position: DVec3,
        changed: &std::collections::BTreeSet<crate::partition::Cell>,
    ) -> Option<bool> {
        self.invalidate_if(position, |from, to| {
            !changed.is_empty()
                && partition.segment_depends_on_any(DVec2::new(from.x, from.z), DVec2::new(to.x, to.z), changed)
                    != Some(false)
        })
    }

    /// Advance across as many waypoints as the frame's travel distance permits.
    /// Invalid inputs leave the route unchanged.
    pub fn advance(&mut self, position: DVec3, speed: f64, seconds: f64) -> Option<(DVec3, FollowStatus)> {
        self.advance_checked(position, speed, seconds, |_, _| true)
    }

    /// Follow a route only through cells whose streamed dependencies are resident.
    /// Unknown cells and segments outside the partition query limit block movement.
    pub fn advance_in_partition(
        &mut self,
        stream: &crate::partition_stream::PartitionStream,
        position: DVec3,
        speed: f64,
        seconds: f64,
    ) -> Option<(DVec3, FollowStatus)> {
        self.advance_in_partition_with_budget(stream, position, speed, seconds, usize::MAX)
            .map(|(position, status, _)| (position, status))
    }

    /// Limit partition readiness checks per update. The final value is the
    /// unused travel distance, including when a waypoint budget is exhausted.
    pub fn advance_in_partition_with_budget(
        &mut self,
        stream: &crate::partition_stream::PartitionStream,
        position: DVec3,
        speed: f64,
        seconds: f64,
        max_waypoints: usize,
    ) -> Option<(DVec3, FollowStatus, f64)> {
        self.advance_checked_with_budget(position, speed, seconds, max_waypoints, |from, to| {
            stream.segment_ready(DVec2::new(from.x, from.z), DVec2::new(to.x, to.z)) == Some(true)
        })
    }

    /// Require streamed assets and mapped colliders to be ready, then sweep the
    /// capsule through the physics world. Unknown mappings block movement.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn advance_in_partition_with_capsule(
        &mut self,
        stream: &crate::partition_stream::PartitionStream,
        colliders: &crate::async_physics::AsyncWorldPhysics,
        physics: &gv_jolt::Physics,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        half_height: f32,
        ignored: Option<gv_jolt::RigidBody>,
        regions: impl FnMut(crate::partition::Cell) -> Option<Vec<gv_terrain::RegionId>>,
    ) -> Option<(DVec3, FollowStatus)> {
        self.advance_in_partition_with_capsule_and_budget(
            stream,
            colliders,
            physics,
            position,
            speed,
            seconds,
            radius,
            half_height,
            ignored,
            usize::MAX,
            regions,
        )
        .map(|(position, status, _)| (position, status))
    }

    /// Limit readiness and capsule sweep checks to the waypoint budget.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn advance_in_partition_with_capsule_and_budget(
        &mut self,
        stream: &crate::partition_stream::PartitionStream,
        colliders: &crate::async_physics::AsyncWorldPhysics,
        physics: &gv_jolt::Physics,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        half_height: f32,
        ignored: Option<gv_jolt::RigidBody>,
        max_waypoints: usize,
        mut regions: impl FnMut(crate::partition::Cell) -> Option<Vec<gv_terrain::RegionId>>,
    ) -> Option<(DVec3, FollowStatus, f64)> {
        if !(0.001..=1000.).contains(&radius) || !(0.0..=1000.).contains(&half_height) {
            return None;
        }
        self.advance_checked_with_budget(position, speed, seconds, max_waypoints, |from, to| {
            stream.segment_physics_ready(DVec2::new(from.x, from.z), DVec2::new(to.x, to.z), colliders, &mut regions)
                == Some(true)
                && capsule_clear(physics, colliders.world_origin(), from, to, radius, half_height, ignored)
        })
    }

    /// Sweep an upright capsule in the physics world for each movement segment.
    /// Positions are capsule centers. The physics origin maps world coordinates
    /// to Jolt's local coordinates. The query includes all physics bodies.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_capsule(
        &mut self,
        physics: &gv_jolt::Physics,
        physics_origin: DVec3,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        half_height: f32,
    ) -> Option<(DVec3, FollowStatus)> {
        self.advance_with_capsule_ignoring(physics, physics_origin, position, speed, seconds, radius, half_height, None)
    }

    /// Sweep while excluding the character's body in this physics world.
    /// Stale handles and query errors block movement.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_capsule_ignoring(
        &mut self,
        physics: &gv_jolt::Physics,
        physics_origin: DVec3,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        half_height: f32,
        ignored: Option<gv_jolt::RigidBody>,
    ) -> Option<(DVec3, FollowStatus)> {
        if !physics_origin.is_finite() || !(0.001..=1000.).contains(&radius) || !(0.0..=1000.).contains(&half_height) {
            return None;
        }
        self.advance_checked(position, speed, seconds, |from, to| {
            capsule_clear(physics, physics_origin, from, to, radius, half_height, ignored)
        })
    }

    /// Check resident terrain under the capsule's centerline and sweep physics
    /// bodies for every segment. Positions are capsule centers. Clearance lifts
    /// the terrain point ray above the capsule's lowest point.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn advance_on_terrain_with_capsule(
        &mut self,
        world: &crate::WorldStream,
        physics: &gv_jolt::Physics,
        physics_origin: DVec3,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        half_height: f32,
        clearance: f64,
        ignored: Option<gv_jolt::RigidBody>,
    ) -> Option<(DVec3, FollowStatus)> {
        if !physics_origin.is_finite()
            || !(0.001..=1000.).contains(&radius)
            || !(0.0..=1000.).contains(&half_height)
            || !clearance.is_finite()
            || clearance <= 0.
        {
            return None;
        }
        let foot_offset = DVec3::Y * (f64::from(radius) + f64::from(half_height));
        self.advance_checked(position, speed, seconds, |from, to| {
            terrain_clear(world, from - foot_offset, to - foot_offset, clearance)
                && capsule_clear(physics, physics_origin, from, to, radius, half_height, ignored)
        })
    }

    /// Check the movement ray against resident terrain with vertical clearance.
    /// This is a point query. Use advance_checked for a physics shape sweep.
    pub fn advance_on_terrain(
        &mut self,
        world: &crate::WorldStream,
        position: DVec3,
        speed: f64,
        seconds: f64,
        clearance: f64,
    ) -> Option<(DVec3, FollowStatus)> {
        if !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        self.advance_checked(position, speed, seconds, |from, to| terrain_clear(world, from, to, clearance))
    }

    /// Follow through activated partition terrain with vertical clearance.
    /// Missing terrain and holes block the proposed movement.
    pub fn advance_on_partition_terrain(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        position: DVec3,
        speed: f64,
        seconds: f64,
        clearance: f64,
    ) -> Option<(DVec3, FollowStatus)> {
        if !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        self.advance_checked(position, speed, seconds, |from, to| terrain_clear(terrain, from, to, clearance))
    }

    /// Check the remaining route without advancing it. The budget limits
    /// segment queries, including the segment from the current position.
    #[allow(clippy::too_many_arguments)]
    pub fn check_partition_sphere_route(
        &self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        position: DVec3,
        radius: f32,
        clearance: f64,
        max_segments: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<RouteCheckReport> {
        let mut check = self.begin_sphere_route_check(position, radius, clearance)?;
        Some(check.check_next(terrain, collision, max_segments, scratch))
    }

    /// Begin a route check that can be spread across frames.
    pub fn begin_sphere_route_check(
        &self,
        position: DVec3,
        radius: f32,
        clearance: f64,
    ) -> Option<SphereRouteCheck<'_>> {
        if !position.is_finite() || !radius.is_finite() || radius <= 0. || !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        Some(SphereRouteCheck {
            points: &self.points,
            next: self.next,
            from: position,
            radius,
            clearance,
            completed: false,
            initial_next: self.next,
            initial_from: position,
            signature: None,
        })
    }

    /// Advance a sphere-center route through ready terrain and collision.
    /// The waypoint budget bounds the number of swept queries per update.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_on_partition_sphere(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        clearance: f64,
        max_waypoints: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<(DVec3, FollowStatus, f64)> {
        let step = self.advance_detailed_on_partition_sphere(
            terrain,
            collision,
            position,
            speed,
            seconds,
            radius,
            clearance,
            max_waypoints,
            scratch,
        )?;
        let status = match step.stop {
            FollowStop::Idle => FollowStatus::Idle,
            FollowStop::Arrived => FollowStatus::Arrived,
            FollowStop::Blocked => FollowStatus::Blocked,
            FollowStop::DistanceUsed | FollowStop::WaypointBudget => FollowStatus::Moving,
        };
        Some((step.position, status, step.unused_distance))
    }

    /// Report the precise stop reason and number of waypoint visits for a sphere.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_detailed_on_partition_sphere(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        collision: &crate::partition_collision::PartitionCollision,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        clearance: f64,
        max_waypoints: usize,
        scratch: &mut gv_physics::triangle_mesh::MeshQueryScratch,
    ) -> Option<FollowStep> {
        if !radius.is_finite() || radius <= 0. || !clearance.is_finite() || clearance <= 0. {
            return None;
        }
        let foot_offset = DVec3::Y * f64::from(radius);
        self.advance_detailed(position, speed, seconds, max_waypoints, |from, to| {
            terrain_clear(terrain, from - foot_offset, to - foot_offset, clearance)
                && collision.sphere_path_clear(terrain, from, to, radius, scratch) == Some(true)
        })
    }

    /// Follow activated partition terrain while sweeping an upright capsule
    /// against physics bodies. Positions are capsule centers in world space.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn advance_on_partition_terrain_with_capsule(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        physics: &gv_jolt::Physics,
        physics_origin: DVec3,
        position: DVec3,
        speed: f64,
        seconds: f64,
        radius: f32,
        half_height: f32,
        clearance: f64,
        ignored: Option<gv_jolt::RigidBody>,
    ) -> Option<(DVec3, FollowStatus)> {
        if !physics_origin.is_finite()
            || !(0.001..=1000.).contains(&radius)
            || !(0.0..=1000.).contains(&half_height)
            || !clearance.is_finite()
            || clearance <= 0.
        {
            return None;
        }
        let foot_offset = DVec3::Y * (f64::from(radius) + f64::from(half_height));
        self.advance_checked(position, speed, seconds, |from, to| {
            terrain_clear(terrain, from - foot_offset, to - foot_offset, clearance)
                && capsule_clear(physics, physics_origin, from, to, radius, half_height, ignored)
        })
    }

    /// Check each proposed movement segment before accepting it. A rejected
    /// segment leaves the agent at its last accepted position and can be retried.
    pub fn advance_checked(
        &mut self,
        position: DVec3,
        speed: f64,
        seconds: f64,
        can_move: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<(DVec3, FollowStatus)> {
        self.advance_checked_with_budget(position, speed, seconds, usize::MAX, can_move)
            .map(|(position, status, _)| (position, status))
    }

    /// Limit waypoint visits per update, including coincident waypoints.
    /// Returns the unused travel distance so callers can choose whether to carry it forward.
    pub fn advance_checked_with_budget(
        &mut self,
        position: DVec3,
        speed: f64,
        seconds: f64,
        max_waypoints: usize,
        can_move: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<(DVec3, FollowStatus, f64)> {
        let step = self.advance_detailed(position, speed, seconds, max_waypoints, can_move)?;
        let status = match step.stop {
            FollowStop::Idle => FollowStatus::Idle,
            FollowStop::Arrived => FollowStatus::Arrived,
            FollowStop::Blocked => FollowStatus::Blocked,
            FollowStop::DistanceUsed | FollowStop::WaypointBudget => FollowStatus::Moving,
        };
        Some((step.position, status, step.unused_distance))
    }

    /// Report whether movement stopped due to distance, a blocked segment, or
    /// the waypoint limit. Invalid inputs leave the route unchanged.
    pub fn advance_detailed(
        &mut self,
        position: DVec3,
        speed: f64,
        seconds: f64,
        max_waypoints: usize,
        mut can_move: impl FnMut(DVec3, DVec3) -> bool,
    ) -> Option<FollowStep> {
        let mut remaining = speed * seconds;
        if !position.is_finite()
            || !speed.is_finite()
            || !seconds.is_finite()
            || speed < 0.
            || seconds < 0.
            || !remaining.is_finite()
        {
            return None;
        }
        if self.points.is_empty() {
            return Some(FollowStep {
                position,
                stop: FollowStop::Idle,
                unused_distance: remaining,
                waypoints_checked: 0,
            });
        }
        let mut position = position;
        let mut next = self.next;
        let mut checked = 0;
        let mut stop = FollowStop::WaypointBudget;
        for _ in 0..max_waypoints {
            let Some(&target) = self.points.get(next) else { break };
            checked += 1;
            let delta = target - position;
            // Avoid squaring very small or large world-space distances.
            let distance = delta.x.hypot(delta.y).hypot(delta.z);
            if !distance.is_finite() {
                return None;
            }
            let proposed = if distance <= remaining { target } else { position + delta / distance * remaining };
            if !proposed.is_finite() {
                return None;
            }
            if proposed != position && !can_move(position, proposed) {
                self.next = next;
                return Some(FollowStep {
                    position,
                    stop: FollowStop::Blocked,
                    unused_distance: remaining,
                    waypoints_checked: checked,
                });
            }
            if distance <= remaining {
                position = target;
                remaining = (remaining - distance).max(0.);
                next += 1;
            } else {
                position = proposed;
                remaining = 0.;
                stop = FollowStop::DistanceUsed;
                break;
            }
        }
        if !position.is_finite() {
            return None;
        }
        self.next = next;
        if next == self.points.len() {
            stop = FollowStop::Arrived;
        }
        Some(FollowStep { position, stop, unused_distance: remaining, waypoints_checked: checked })
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "navigation")]
    #[test]
    fn failed_stall_replan_preserves_route_and_respects_cooldown() {
        let mut follower = PathFollower::default();
        let points = [DVec3::X, DVec3::X * 2.];
        assert!(follower.set_path(&points));
        let mut policy = RouteReplanPolicy::new(0.1, 1., 2.).unwrap();
        let mut navigation = crate::partition_navigation::PartitionNavigation::default();
        assert!(follower
            .replan_if_stalled(&mut policy, &mut navigation, "missing", DVec3::ZERO, "goal", points[1], 0., 1)
            .is_none());
        let result = follower
            .replan_if_stalled(&mut policy, &mut navigation, "missing", DVec3::ZERO, "goal", points[1], 1., 1)
            .unwrap();
        assert!(!result.0);
        assert_eq!(follower.remaining_waypoints(), points);
        assert!(follower
            .replan_if_stalled(&mut policy, &mut navigation, "missing", DVec3::ZERO, "goal", points[1], 1., 1)
            .is_none());
        assert!(follower
            .replan_if_stalled(&mut policy, &mut navigation, "missing", DVec3::ZERO, "goal", points[1], 1., 1)
            .is_some());
    }

    #[test]
    fn incremental_check_restarts_when_collision_frame_changes() {
        let mut follower = PathFollower::default();
        assert!(follower.set_path(&[DVec3::X, DVec3::X * 2.]));
        let mut check = follower.begin_sphere_route_check(DVec3::ZERO, 0.5, 0.1).unwrap();
        let terrain = crate::partition_terrain::PartitionTerrain::new(3).unwrap();
        let collision = crate::partition_collision::PartitionCollision::new(DVec3::ZERO).unwrap();
        let mut scratch = gv_physics::triangle_mesh::MeshQueryScratch::default();
        assert_eq!(check.check_next(&terrain, &collision, 0, &mut scratch).result, RouteCheck::BudgetExhausted);
        check.next = 1;
        check.completed = true;
        let rebased = crate::partition_collision::PartitionCollision::new(DVec3::X).unwrap();
        assert_eq!(check.check_next(&terrain, &rebased, 0, &mut scratch).result, RouteCheck::BudgetExhausted);
        assert_eq!(check.next_waypoint(), Some(0));
    }

    #[test]
    fn replan_policy_throttles_failed_attempts() {
        let mut policy = RouteReplanPolicy::new(0.5, 1., 2.).unwrap();
        assert_eq!(policy.observe(10., 0.1, true), Some(false));
        assert_eq!(policy.observe(10., 1., true), Some(true));
        policy.record_attempt();
        assert_eq!(policy.observe(10., 1., true), Some(false));
        assert_eq!(policy.observe(10., f64::NAN, true), None);
        assert_eq!(policy.observe(10., 1., true), Some(true));
        policy.reset();
        assert_eq!(policy.observe(10., 1., true), Some(false));
    }

    #[test]
    fn route_progress_monitor_recovers_and_rejects_invalid_samples() {
        let mut monitor = RouteProgressMonitor::new(0.5, 1.).unwrap();
        assert_eq!(monitor.observe(10., 0.5, true), Some(false));
        assert_eq!(monitor.observe(9.8, 0.5, true), Some(false));
        assert_eq!(monitor.observe(f64::NAN, 1., true), None);
        assert_eq!(monitor.observe(9.7, 0.5, true), Some(true));
        assert_eq!(monitor.observe(9.4, 0.1, true), Some(false));
        assert_eq!(monitor.observe(9.4, 2., false), Some(false));
        assert_eq!(monitor.observe(100., 2., true), Some(false));
        assert!(RouteProgressMonitor::new(0., 1.).is_none());
    }

    use super::*;

    #[test]
    fn cached_route_lengths_follow_cursor_and_reject_overflow_atomically() {
        let mut follower = PathFollower::default();
        assert!(follower.set_path(&[DVec3::X, DVec3::X * 3., DVec3::X * 6.]));
        assert_eq!(follower.remaining_distance(DVec3::ZERO), Some(6.));
        follower.advance(DVec3::ZERO, 2., 1.).unwrap();
        assert_eq!(follower.remaining_distance(DVec3::X * 2.), Some(4.));
        let before = follower.remaining_waypoints().to_vec();
        assert!(!follower.set_path(&[DVec3::splat(f64::MAX), DVec3::splat(-f64::MAX)]));
        assert_eq!(follower.remaining_waypoints(), before);
        assert_eq!(follower.remaining_distance(DVec3::X * 2.), Some(4.));
        follower.clear();
        assert_eq!(follower.remaining_distance(DVec3::ZERO), Some(0.));
    }

    #[cfg(feature = "navigation")]
    #[test]
    fn follower_simplification_preserves_route_on_invalid_coordinates() {
        let mut follower = PathFollower::default();
        let points = [DVec3::ZERO, DVec3::X, DVec3::X * 2.];
        assert!(follower.set_path(&points));
        let stats = follower.simplify_with_visibility(1, |_, _| true).unwrap();
        assert_eq!(stats.removed, 1);
        assert_eq!(follower.remaining_waypoints(), &[points[0], points[2]]);
        let invalid = [DVec3::ZERO, DVec3::splat(1e101)];
        assert!(follower.set_path(&invalid));
        assert!(follower.simplify_with_visibility(1, |_, _| true).is_none());
        assert_eq!(follower.remaining_waypoints(), &invalid);
    }

    #[test]
    fn route_projection_handles_corners_duplicates_and_invalid_positions() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::ZERO, DVec3::X * 2., DVec3::X * 2. + DVec3::Z * 2.]);
        let hit = follower.closest_route_point(DVec3::new(3., 0., 1.), DVec3::ZERO).unwrap();
        assert_eq!(hit.point, DVec3::new(2., 0., 1.));
        assert_eq!(hit.distance, 1.);
        assert_eq!(hit.distance_to_goal, 1.);
        assert_eq!(hit.waypoint_index, 2);
        assert!(follower.closest_route_point(DVec3::NAN, DVec3::ZERO).is_none());
        assert_eq!(follower.remaining_waypoints().len(), 3);
    }

    #[test]
    fn steering_limits_acceleration_and_brakes_at_goal() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X * 10.]);
        let v = follower.steering_velocity(DVec3::ZERO, DVec3::ZERO, 5., 2., 0.5, 1.).unwrap();
        assert_eq!(v, DVec3::X);
        let braking = follower.steering_velocity(DVec3::X * 10., v, 5., 2., 0.25, 1.).unwrap();
        assert_eq!(braking, DVec3::X * 0.5);
        assert!(follower.steering_velocity(DVec3::ZERO, v, 5., -1., 1., 1.).is_none());
        assert_eq!(follower.remaining_waypoints().len(), 1);
    }

    #[test]
    fn lookahead_samples_corners_without_advancing() {
        let origin = DVec3::splat(1e9);
        let mut follower = PathFollower::default();
        assert!(follower.set_path(&[origin, origin + DVec3::X, origin + DVec3::X + DVec3::Z]));
        assert_eq!(follower.lookahead(origin, 1.5), Some(origin + DVec3::X + DVec3::Z * 0.5));
        assert_eq!(follower.remaining_distance(origin), Some(2.));
        assert_eq!(follower.remaining_distance(DVec3::NAN), None);
        let direction = follower.steering_direction(origin, 1.5).unwrap();
        assert!((direction.length() - 1.).abs() < 1e-12);
        assert!(direction.x > direction.z && direction.z > 0.);
        assert_eq!(follower.steering_direction(origin, 0.), None);
        assert_eq!(follower.lookahead(origin, 10.), Some(origin + DVec3::X + DVec3::Z));
        assert_eq!(follower.lookahead(origin, -1.), None);
        assert_eq!(follower.remaining_waypoints().len(), 3);
        follower.clear();
        assert_eq!(follower.lookahead(origin, 1.), None);
        assert_eq!(follower.remaining_distance(origin), Some(0.));
    }

    #[test]
    fn visible_steering_brakes_when_collision_is_unavailable() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X * 10.]);
        let steering = follower.steering_visible(DVec3::ZERO, DVec3::X * 3., 5., 2., 0.5, 2., 4, |_, _| None).unwrap();
        assert_eq!(steering.sample.stop, VisibilityStop::NotReady);
        assert_eq!(steering.velocity, DVec3::X * 2.);
        assert_eq!(follower.remaining_waypoints().len(), 1);
    }

    #[test]
    fn visible_lookahead_distinguishes_blocked_unavailable_and_budget() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X, DVec3::X + DVec3::Z, DVec3::Z]);
        let blocked = follower.lookahead_visible(DVec3::ZERO, 4., 4, |_, target| Some(target.z == 0.)).unwrap();
        assert_eq!(blocked.position, DVec3::X);
        assert_eq!(blocked.stop, VisibilityStop::Blocked);
        let unavailable = follower.lookahead_visible(DVec3::ZERO, 4., 4, |_, _| None).unwrap();
        assert_eq!(unavailable.stop, VisibilityStop::NotReady);
        assert_eq!(unavailable.position, DVec3::ZERO);
        let limited = follower.lookahead_visible(DVec3::ZERO, 4., 1, |_, _| Some(true)).unwrap();
        assert_eq!(limited.stop, VisibilityStop::WaypointBudget);
        assert_eq!(follower.remaining_waypoints().len(), 3);
    }

    #[test]
    fn bounded_lookahead_reports_partial_sampling() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::ZERO, DVec3::X, DVec3::X + DVec3::Z]);
        let sample = follower.lookahead_with_budget(DVec3::ZERO, 1.5, 2).unwrap();
        assert_eq!(sample.position, DVec3::X);
        assert_eq!(sample.waypoints_checked, 2);
        assert!(sample.budget_exhausted);
        let full = follower.lookahead_with_budget(DVec3::ZERO, 1.5, 3).unwrap();
        assert_eq!(full.position, DVec3::X + DVec3::Z * 0.5);
        assert!(!full.budget_exhausted);
        assert_eq!(follower.lookahead_with_budget(DVec3::ZERO, 1., 0).unwrap().position, DVec3::ZERO);
        assert_eq!(follower.remaining_waypoints().len(), 3);
    }

    #[test]
    fn detailed_step_distinguishes_distance_and_waypoint_limits() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::ZERO, DVec3::X, DVec3::X * 3.]);
        let first = follower.advance_detailed(DVec3::ZERO, 2., 1., 1, |_, _| true).unwrap();
        assert_eq!((first.stop, first.waypoints_checked, first.unused_distance), (FollowStop::WaypointBudget, 1, 2.));
        let second = follower.advance_detailed(first.position, 2., 1., 3, |_, _| true).unwrap();
        assert_eq!(
            (second.stop, second.waypoints_checked, second.position),
            (FollowStop::DistanceUsed, 2, DVec3::X * 2.)
        );
        let blocked = follower.advance_detailed(second.position, 2., 1., 3, |_, _| false).unwrap();
        assert_eq!(blocked.stop, FollowStop::Blocked);
        let last = follower.advance_detailed(second.position, 2., 1., 3, |_, _| true).unwrap();
        assert_eq!(last.stop, FollowStop::Arrived);
    }

    #[test]
    fn waypoint_budget_preserves_route_and_unused_distance() {
        let mut follower = PathFollower::default();
        assert!(follower.set_path(&[DVec3::ZERO, DVec3::X, DVec3::X * 2., DVec3::X * 3.]));
        let mut checks = 0;
        assert_eq!(
            follower.advance_checked_with_budget(DVec3::ZERO, 5., 1., 0, |_, _| {
                checks += 1;
                true
            }),
            Some((DVec3::ZERO, FollowStatus::Moving, 5.))
        );
        assert_eq!(checks, 0);
        assert_eq!(
            follower.advance_checked_with_budget(DVec3::ZERO, 5., 1., 2, |_, _| true),
            Some((DVec3::X, FollowStatus::Moving, 4.))
        );
        assert_eq!(follower.remaining_waypoints().len(), 2);
        assert_eq!(
            follower.advance_checked_with_budget(DVec3::X, 4., 1., 2, |_, _| false),
            Some((DVec3::X, FollowStatus::Blocked, 4.))
        );
        assert_eq!(
            follower.advance_checked_with_budget(DVec3::X, 4., 1., 2, |_, _| true),
            Some((DVec3::X * 3., FollowStatus::Arrived, 2.))
        );
    }

    #[cfg(feature = "physics")]
    #[test]
    fn tiny_capsule_moves_check_overlap() {
        let mut physics = gv_jolt::Physics::new().unwrap();
        let body = physics.add_box(glam::Vec3::ZERO, glam::Vec3::splat(0.5), false).unwrap();
        let mut follower = PathFollower::default();
        let target = DVec3::X * 1e-6;
        follower.set_path(&[target]);
        assert_eq!(
            follower.advance_with_capsule(&physics, DVec3::ZERO, DVec3::ZERO, 1., 1., 0.3, 0.6),
            Some((DVec3::ZERO, FollowStatus::Blocked))
        );
        assert!(physics.remove(body));
        assert_eq!(
            follower.advance_with_capsule(&physics, DVec3::ZERO, DVec3::ZERO, 1., 1., 0.3, 0.6),
            Some((target, FollowStatus::Arrived))
        );
    }

    #[cfg(feature = "physics")]
    #[test]
    fn partition_capsule_requires_mapping_and_clear_physics() {
        use crate::partition::{Cell, CellManifest, WorldPartition};
        use crate::partition_stream::PartitionStream;
        let origin = DVec3::new(10_000_000., 20., -10_000_000.);
        let partition = WorldPartition::new(
            DVec2::new(origin.x, origin.z),
            10.,
            vec![(Cell { x: 0, z: 0 }, CellManifest::default())],
        )
        .unwrap();
        let stream = PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let colliders = crate::async_physics::AsyncWorldPhysics::new(origin, 1, 1).unwrap();
        let mut physics = gv_jolt::Physics::new().unwrap();
        let body = physics.add_box(glam::Vec3::new(4., 0., 1.), glam::Vec3::splat(0.5), false).unwrap();
        let start = origin + DVec3::new(1., 0., 1.);
        let end = origin + DVec3::new(8., 0., 1.);
        let mut follower = PathFollower::default();
        follower.set_path(&[end]);
        assert_eq!(
            follower.advance_in_partition_with_capsule(
                &stream,
                &colliders,
                &physics,
                start,
                10.,
                1.,
                0.3,
                0.6,
                None,
                |_| None
            ),
            Some((start, FollowStatus::Blocked))
        );
        assert_eq!(
            follower.advance_in_partition_with_capsule(
                &stream,
                &colliders,
                &physics,
                start,
                10.,
                1.,
                0.3,
                0.6,
                None,
                |_| Some(vec![])
            ),
            Some((start, FollowStatus::Blocked))
        );
        assert!(physics.remove(body));
        let midpoint = start.lerp(end, 0.5);
        follower.set_path(&[midpoint, end]);
        assert_eq!(
            follower.advance_in_partition_with_capsule_and_budget(
                &stream,
                &colliders,
                &physics,
                start,
                10.,
                1.,
                0.3,
                0.6,
                None,
                1,
                |_| Some(vec![])
            ),
            Some((midpoint, FollowStatus::Moving, 10. - start.distance(midpoint)))
        );
        follower.set_path(&[end]);
        assert_eq!(
            follower.advance_in_partition_with_capsule(
                &stream,
                &colliders,
                &physics,
                start,
                10.,
                1.,
                0.3,
                0.6,
                None,
                |_| Some(vec![])
            ),
            Some((end, FollowStatus::Arrived))
        );
    }

    #[test]
    fn partition_follow_waits_for_streamed_dependencies() {
        use crate::partition::{Cell, CellManifest, WorldPartition};
        use crate::partition_stream::PartitionStream;
        use std::{
            collections::BTreeMap,
            time::{Duration, Instant, SystemTime, UNIX_EPOCH},
        };
        let path = std::env::temp_dir().join(format!(
            "gv-follow-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([("tile".into(), vec![1; 4])])).unwrap();
        std::fs::write(&path, pack).unwrap();
        let a = Cell { x: 0, z: 0 };
        let b = Cell { x: 1, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(a, CellManifest::default()), (b, CellManifest { assets: vec!["tile".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 4, 4).unwrap();
        let start = DVec3::new(1., 0., 1.);
        let end = DVec3::new(11., 0., 1.);
        let mut follower = PathFollower::default();
        follower.set_path(&[end]);
        assert_eq!(follower.advance_in_partition(&stream, start, 20., 1.), Some((start, FollowStatus::Blocked)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.asset("tile").is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[a, b], 1, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(follower.advance_in_partition(&stream, start, 20., 1.), Some((end, FollowStatus::Arrived)));
        follower.set_path(&[DVec3::new(5., 0., 1.), end]);
        assert_eq!(
            follower.advance_in_partition_with_budget(&stream, start, 20., 1., 1),
            Some((DVec3::new(5., 0., 1.), FollowStatus::Moving, 16.))
        );
        assert_eq!(
            follower.advance_in_partition_with_budget(&stream, DVec3::new(5., 0., 1.), 16., 1., 1),
            Some((end, FollowStatus::Arrived, 10.))
        );
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(feature = "physics")]
    #[test]
    fn capsule_follow_blocks_and_retries_after_removal() {
        let mut physics = gv_jolt::Physics::new().unwrap();
        let body = physics.add_box(glam::Vec3::new(4., 0., 0.), glam::Vec3::splat(0.5), false).unwrap();
        let origin = DVec3::new(10_000_000., 0., 10_000_000.);
        let start = origin + DVec3::Y * 1.25;
        let end = start + DVec3::X * 8.;
        let mut follower = PathFollower::default();
        follower.set_path(&[end]);
        assert_eq!(
            follower.advance_with_capsule(&physics, origin, start, 10., 1., 0.3, 0.6),
            Some((start, FollowStatus::Blocked))
        );
        assert!(physics.remove(body));
        assert_eq!(
            follower.advance_with_capsule(&physics, origin, start, 10., 1., 0.3, 0.6),
            Some((end, FollowStatus::Arrived))
        );
    }

    #[cfg(feature = "physics")]
    #[test]
    fn capsule_follow_ignores_self_and_blocks_stale_handles() {
        let mut physics = gv_jolt::Physics::new().unwrap();
        let character = physics.add_box(glam::Vec3::ZERO, glam::Vec3::splat(0.5), true).unwrap();
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X * 8.]);
        assert_eq!(
            follower.advance_with_capsule_ignoring(
                &physics,
                DVec3::ZERO,
                DVec3::ZERO,
                10.,
                1.,
                0.3,
                0.6,
                Some(character)
            ),
            Some((DVec3::X * 8., FollowStatus::Arrived))
        );
        assert!(physics.remove(character));
        follower.set_path(&[DVec3::X * 8.]);
        assert_eq!(
            follower.advance_with_capsule_ignoring(
                &physics,
                DVec3::ZERO,
                DVec3::ZERO,
                10.,
                1.,
                0.3,
                0.6,
                Some(character)
            ),
            Some((DVec3::ZERO, FollowStatus::Blocked))
        );
    }

    #[test]
    fn advances_across_waypoints_without_overshoot() {
        let mut follower = PathFollower::default();
        assert!(follower.set_path(&[DVec3::ZERO, DVec3::X, DVec3::X, DVec3::new(1., 0., 2.)]));
        let (position, status) = follower.advance(DVec3::ZERO, 2., 1.).unwrap();
        assert_eq!(position, DVec3::new(1., 0., 1.));
        assert_eq!(status, FollowStatus::Moving);
        let (position, status) = follower.advance(position, 20., 1.).unwrap();
        assert_eq!(position, DVec3::new(1., 0., 2.));
        assert_eq!(status, FollowStatus::Arrived);
        follower.clear();
        assert_eq!(follower.advance(position, 1., 1.).unwrap().1, FollowStatus::Idle);
    }

    #[test]
    fn invalid_updates_preserve_route() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X]);
        assert!(!follower.set_path(&[DVec3::splat(f64::NAN)]));
        assert!(follower.advance(DVec3::ZERO, -1., 1.).is_none());
        assert_eq!(follower.advance(DVec3::ZERO, 1., 1.).unwrap(), (DVec3::X, FollowStatus::Arrived));
    }

    #[test]
    fn blocked_segment_preserves_remaining_waypoints() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X, DVec3::X * 3.]);
        let (position, status) = follower.advance_checked(DVec3::ZERO, 5., 1., |_, to| to.x <= 1.).unwrap();
        assert_eq!(position, DVec3::X);
        assert_eq!(status, FollowStatus::Blocked);
        assert_eq!(follower.advance(position, 5., 1.).unwrap(), (DVec3::X * 3., FollowStatus::Arrived));
    }

    #[test]
    fn zero_speed_never_snaps_to_a_nearby_waypoint() {
        let mut follower = PathFollower::default();
        let target = DVec3::X * 1e-10;
        follower.set_path(&[target]);
        assert_eq!(follower.advance(DVec3::ZERO, 0., 1.), Some((DVec3::ZERO, FollowStatus::Moving)));
        assert_eq!(
            follower.advance_checked(DVec3::ZERO, 1., 1., |_, _| false),
            Some((DVec3::ZERO, FollowStatus::Blocked))
        );
        assert_eq!(follower.advance(DVec3::ZERO, 1., 1.), Some((target, FollowStatus::Arrived)));
    }

    #[test]
    fn extreme_distances_do_not_underflow_or_overflow() {
        let mut follower = PathFollower::default();
        let tiny = DVec3::X * 1e-200;
        follower.set_path(&[tiny]);
        assert_eq!(follower.advance(DVec3::ZERO, 0., 1.), Some((DVec3::ZERO, FollowStatus::Moving)));
        assert_eq!(follower.advance(DVec3::ZERO, 1e-200, 1.), Some((tiny, FollowStatus::Arrived)));
        follower.set_path(&[DVec3::X * 1e200]);
        assert_eq!(follower.advance(DVec3::ZERO, 5e199, 1.), Some((DVec3::X * 5e199, FollowStatus::Moving)));
    }

    #[test]
    fn invalidation_checks_only_remaining_segments() {
        let mut follower = PathFollower::default();
        follower.set_path(&[DVec3::X, DVec3::X * 2., DVec3::X * 3.]);
        assert_eq!(follower.advance(DVec3::ZERO, 1., 1.), Some((DVec3::X, FollowStatus::Moving)));
        assert_eq!(follower.remaining_waypoints(), &[DVec3::X * 2., DVec3::X * 3.]);
        assert_eq!(follower.invalidate_if(DVec3::NAN, |_, _| true), None);
        assert_eq!(follower.invalidate_if(DVec3::X, |_, to| to.x < 2.), Some(false));
        assert_eq!(follower.invalidate_if(DVec3::X, |from, to| from.x == 2. && to.x == 3.), Some(true));
        assert!(follower.remaining_waypoints().is_empty());
        assert_eq!(follower.advance(DVec3::X, 1., 1.), Some((DVec3::X, FollowStatus::Idle)));
    }

    #[test]
    fn changed_dependencies_invalidate_remaining_routes() {
        use crate::partition::{Cell, CellManifest, WorldPartition};
        use std::collections::BTreeSet;
        let a = Cell { x: 0, z: 0 };
        let dependency = Cell { x: 5, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![
                (a, CellManifest { dependencies: vec![dependency], ..Default::default() }),
                (dependency, CellManifest::default()),
            ],
        )
        .unwrap();
        let mut follower = PathFollower::default();
        let start = DVec3::new(1., 0., 1.);
        follower.set_path(&[DVec3::new(8., 0., 1.)]);
        assert_eq!(follower.invalidate_changed_cells(&partition, start, &BTreeSet::new()), Some(false));
        assert_eq!(follower.invalidate_changed_cells(&partition, start, &BTreeSet::from([dependency])), Some(true));
        follower.set_path(&[DVec3::new(12., 0., 1.)]);
        assert_eq!(follower.invalidate_changed_cells(&partition, start, &BTreeSet::from([dependency])), Some(true));
    }
}

#[cfg(test)]
mod replan_checkpoint_tests {
    use super::*;
    #[test]
    fn replay_restores_stall_and_cooldown_atomically() {
        let mut policy = RouteReplanPolicy::new(1., 2., 3.).unwrap();
        policy.observe(10., 0., true).unwrap();
        assert_eq!(policy.observe(10., 2., true), Some(true));
        policy.record_attempt();
        let checkpoint = policy.state();
        let bytes = checkpoint.to_bytes().unwrap();
        assert_eq!(RouteReplanState::from_bytes(&bytes), Some(checkpoint));
        assert!(RouteReplanState::from_bytes(&bytes[..28]).is_none());
        let mut corrupt = bytes;
        corrupt[21..29].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(RouteReplanState::from_bytes(&corrupt).is_none());
        assert_eq!(policy.observe(10., 1., true), Some(false));
        assert!(policy.restore(checkpoint));
        assert!(!policy.restore(RouteReplanState { cooldown: f64::NAN, ..checkpoint }));
        assert!(!policy.restore(RouteReplanState {
            progress: RouteProgressState { reference: None, stalled_seconds: 1. },
            ..checkpoint
        }));
        assert_eq!(policy.state(), checkpoint);
        assert_eq!(policy.observe(10., 3., true), Some(true));
    }
}
