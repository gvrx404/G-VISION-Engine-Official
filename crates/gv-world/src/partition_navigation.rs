//! Stream navigation source tiles and bake bounded native navigation meshes.
use crate::{partition::valid_name, partition_stream::PartitionStream};
use glam::DVec3;
use gv_nav::NavMesh;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque},
};

const MAGIC: &[u8; 4] = b"GVN1";
pub(super) const LINK_MAGIC: &[u8; 4] = b"GVL1";
const MAX_ROUTE_LINKS: usize = 4096;

fn try_clone_name(name: &str) -> Option<String> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).ok()?;
    copy.push_str(name);
    Some(copy)
}

fn route_endpoint_index(
    endpoints: &mut HashMap<(String, [u64; 3]), usize>,
    nodes: &mut Vec<(String, DVec3)>,
    tile: &str,
    point: DVec3,
) -> Option<usize> {
    let key = (try_clone_name(tile)?, point.to_array().map(f64::to_bits));
    if let Some(&index) = endpoints.get(&key) {
        return Some(index);
    }
    let node = (try_clone_name(tile)?, point);
    let index = nodes.len();
    nodes.push(node);
    endpoints.insert(key, index);
    Some(index)
}

#[derive(Clone, Copy)]
struct RouteEntry {
    cost: f64,
    node: usize,
}
impl PartialEq for RouteEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for RouteEntry {}
impl PartialOrd for RouteEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RouteEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| other.node.cmp(&self.node))
    }
}

#[path = "partition_navigation_async.rs"]
mod asynchronous;
pub use asynchronous::{terrain_navigation_name, AsyncNavigation, NavigationBakeUpdates, TerrainSourceStats};

#[derive(Debug, Clone)]
pub struct NavigationTile {
    /// World-space origin in meters. Vertices are local to this origin.
    pub origin: DVec3,
    pub radius: f32,
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[i32; 3]>,
}

impl NavigationTile {
    /// Build a local-space navigation source from a resident terrain region.
    /// Holes are omitted and triangle winding matches terrain rendering.
    pub fn from_terrain(region: &gv_terrain::TerrainRegion, radius: f32) -> Option<Self> {
        let [w, h] = region.resolution.to_array();
        let count = (w as usize).checked_mul(h as usize)?;
        if w < 2
            || h < 2
            || count > 65535
            || region.heights.len() != count
            || region.holes.len() != count
            || !radius.is_finite()
            || !(0. ..=5.).contains(&radius)
        {
            return None;
        }
        let origin =
            DVec3::new(f64::from(region.id.0.x) * f64::from(w - 1), 0., f64::from(region.id.0.y) * f64::from(h - 1));
        let mut vertices = Vec::new();
        vertices.try_reserve_exact(count).ok()?;
        let mut triangles = Vec::new();
        let triangle_capacity = (w as usize - 1).checked_mul(h as usize - 1)?.checked_mul(2)?;
        triangles.try_reserve_exact(triangle_capacity).ok()?;
        for z in 0..h {
            for x in 0..w {
                let i = (z * w + x) as usize;
                vertices.push([x as f32, region.heights[i], z as f32]);
                if x + 1 < w && z + 1 < h && !region.holes[i] {
                    let a = i as i32;
                    let b = a + w as i32;
                    triangles.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
                }
            }
        }
        let tile = Self { origin, radius, vertices, triangles };
        tile.valid().then_some(tile)
    }

    /// Build a terrain source with vegetation proxies removed. Each affected
    /// quad is conservatively excluded using its circumscribed circle.
    pub fn from_terrain_with_vegetation(
        region: &gv_terrain::TerrainRegion,
        radius: f32,
        vegetation: &crate::vegetation::VegetationCache,
        proxy_radii: &[f32],
    ) -> Option<Self> {
        vegetation.obstacle_intersects(glam::DVec2::ZERO, 0., proxy_radii)?;
        Self::from_terrain_with_obstacles(region, radius, |point, padding| {
            vegetation.obstacle_intersects(point, padding, proxy_radii).unwrap_or(true)
        })
    }

    fn from_terrain_with_obstacles(
        region: &gv_terrain::TerrainRegion,
        radius: f32,
        blocked: impl Fn(glam::DVec2, f64) -> bool,
    ) -> Option<Self> {
        let mut tile = Self::from_terrain(region, radius)?;
        let w = region.resolution.x as usize;
        let mut keep = Vec::new();
        keep.try_reserve_exact(tile.triangles.len()).ok()?;
        for triangle in tile.triangles.as_chunks::<2>().0 {
            let first = triangle[0][0] as usize;
            let center =
                glam::DVec2::new(tile.origin.x + (first % w) as f64 + 0.5, tile.origin.z + (first / w) as f64 + 0.5);
            if !blocked(center, std::f64::consts::FRAC_1_SQRT_2) {
                keep.extend_from_slice(triangle);
            }
        }
        tile.triangles = keep;
        tile.valid().then_some(tile)
    }

    fn valid(&self) -> bool {
        self.origin.is_finite()
            && (0. ..=5.).contains(&self.radius)
            && (3..=65535).contains(&self.vertices.len())
            && (1..=131072).contains(&self.triangles.len())
            && self.vertices.iter().flatten().all(|v| v.abs() <= 100_000.)
            && self.triangles.iter().flatten().all(|&i| i >= 0 && (i as usize) < self.vertices.len())
    }

    pub fn encode(&self) -> Option<Vec<u8>> {
        if !self.valid() {
            return None;
        }
        let size = self.vertices.len().checked_add(self.triangles.len())?.checked_mul(12)?.checked_add(40)?;
        let mut out = Vec::new();
        out.try_reserve_exact(size).ok()?;
        out.extend_from_slice(MAGIC);
        for v in self.origin.to_array() {
            out.extend(v.to_le_bytes());
        }
        out.extend(self.radius.to_le_bytes());
        out.extend((self.vertices.len() as u32).to_le_bytes());
        out.extend((self.triangles.len() as u32).to_le_bytes());
        for v in self.vertices.iter().flatten() {
            out.extend(v.to_le_bytes());
        }
        for i in self.triangles.iter().flatten() {
            out.extend(i.to_le_bytes());
        }
        Some(out)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        fn take<const N: usize>(bytes: &mut &[u8]) -> Option<[u8; N]> {
            let (head, tail) = bytes.split_at_checked(N)?;
            *bytes = tail;
            head.try_into().ok()
        }
        let mut bytes = bytes.strip_prefix(MAGIC)?;
        let mut origin = [0.; 3];
        for v in &mut origin {
            *v = f64::from_le_bytes(take(&mut bytes)?);
        }
        let radius = f32::from_le_bytes(take(&mut bytes)?);
        let nv = u32::from_le_bytes(take(&mut bytes)?) as usize;
        let nt = u32::from_le_bytes(take(&mut bytes)?) as usize;
        if !(3..=65535).contains(&nv) || !(1..=131072).contains(&nt) || bytes.len() != (nv + nt) * 12 {
            return None;
        }
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        vertices.try_reserve_exact(nv).ok()?;
        triangles.try_reserve_exact(nt).ok()?;
        vertices.resize(nv, [0.; 3]);
        triangles.resize(nt, [0; 3]);
        for v in vertices.iter_mut().flatten() {
            *v = f32::from_le_bytes(take(&mut bytes)?);
        }
        for i in triangles.iter_mut().flatten() {
            *i = i32::from_le_bytes(take(&mut bytes)?);
        }
        let tile = Self { origin: DVec3::from_array(origin), radius, vertices, triangles };
        tile.valid().then_some(tile)
    }
}

impl crate::WorldStream {
    /// Build navigation input from the current resident terrain, including edits.
    pub fn navigation_tile(&self, id: gv_terrain::RegionId, radius: f32) -> Option<NavigationTile> {
        NavigationTile::from_terrain(self.region(id)?, radius)
    }
}

struct ActiveTile {
    origin: DVec3,
    mesh: NavMesh,
}

#[derive(Debug, Default)]
pub struct NavigationChanges {
    pub activated: Vec<String>,
    pub released: Vec<String>,
    pub rejected: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldPathError {
    TileUnavailable,
    Navigation(gv_nav::PathError),
}

/// Work performed by a route search. A budget-exhausted search can be retried
/// with a larger budget; it does not establish that no route exists.
#[derive(Debug, Default, Clone, Copy)]
pub struct RouteSearchStats {
    pub cache_hit: bool,
    pub expanded_nodes: usize,
    pub native_queries: usize,
    pub lower_bound_pruned: usize,
    pub goal_bound_pruned: usize,
    pub budget_exhausted: bool,
    pub no_route_queries: usize,
    pub capacity_failures: usize,
    pub query_failures: usize,
}

impl RouteSearchStats {
    fn record_path_error(&mut self, error: WorldPathError) {
        match error {
            WorldPathError::Navigation(gv_nav::PathError::NoRoute) => self.no_route_queries += 1,
            WorldPathError::Navigation(gv_nav::PathError::CapacityExceeded) => self.capacity_failures += 1,
            _ => self.query_failures += 1,
        }
    }
}

/// Explicit bidirectional connection between two tile surfaces.
#[derive(Debug, Clone)]
pub struct NavigationLink {
    pub a: String,
    pub a_point: DVec3,
    pub b: String,
    pub b_point: DVec3,
}

/// A bounded collection of authored navigation connections.
pub struct NavigationLinks;

impl NavigationLinks {
    pub fn encode(links: &[NavigationLink]) -> Option<Vec<u8>> {
        if links.len() > 64 {
            return None;
        }
        let size = links.iter().try_fold(5usize, |size, link| {
            size.checked_add(50)?.checked_add(link.a.len())?.checked_add(link.b.len())
        })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).ok()?;
        bytes.extend_from_slice(LINK_MAGIC);
        bytes.push(links.len() as u8);
        for link in links {
            if !valid_name(&link.a)
                || !valid_name(&link.b)
                || link.a == link.b
                || !link.a_point.is_finite()
                || !link.b_point.is_finite()
            {
                return None;
            }
            for (name, point) in [(&link.a, link.a_point), (&link.b, link.b_point)] {
                bytes.push(name.len() as u8);
                bytes.extend(name.as_bytes());
                for v in point.to_array() {
                    bytes.extend(v.to_le_bytes());
                }
            }
        }
        Some(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Option<Vec<NavigationLink>> {
        fn endpoint(bytes: &mut &[u8]) -> Option<(String, DVec3)> {
            let (&len, tail) = bytes.split_first()?;
            let (name, tail) = tail.split_at_checked(usize::from(len))?;
            let name = std::str::from_utf8(name).ok()?.to_owned();
            if !valid_name(&name) {
                return None;
            }
            let mut point = [0.; 3];
            let mut tail = tail;
            for v in &mut point {
                let (head, rest) = tail.split_at_checked(8)?;
                *v = f64::from_le_bytes(head.try_into().ok()?);
                tail = rest;
            }
            let point = DVec3::from_array(point);
            if !point.is_finite() {
                return None;
            }
            *bytes = tail;
            Some((name, point))
        }
        let bytes = bytes.strip_prefix(LINK_MAGIC)?;
        let (&count, mut bytes) = bytes.split_first()?;
        if count > 64 {
            return None;
        }
        let mut links = Vec::new();
        links.try_reserve_exact(count as usize).ok()?;
        for _ in 0..count {
            let (a, a_point) = endpoint(&mut bytes)?;
            let (b, b_point) = endpoint(&mut bytes)?;
            if a == b {
                return None;
            }
            links.push(NavigationLink { a, a_point, b, b_point });
        }
        bytes.is_empty().then_some(links)
    }
}

/// Owns native navigation meshes while their source assets remain resident.
/// Baking is synchronous and limited by the caller's per-update tile budget.
#[derive(Default)]
pub struct PartitionNavigation {
    stream_id: Option<u64>,
    residency_revision: Option<u64>,
    active: BTreeMap<String, ActiveTile>,
    links: BTreeMap<String, Vec<NavigationLink>>,
    rejected: HashSet<String>,
    route_cache: VecDeque<RouteCacheEntry>,
    route_cache_capacity: Option<usize>,
    link_adjacency: Option<HashMap<String, Vec<String>>>,
}

struct RouteCacheEntry {
    start_tile: String,
    end_tile: String,
    start: [u64; 3],
    end: [u64; 3],
    points: Vec<DVec3>,
}

impl PartitionNavigation {
    /// Bound exact-query caching for streamed routes. Zero disables caching.
    pub fn set_route_cache_capacity(&mut self, entries: usize) {
        self.route_cache_capacity = Some(entries.min(64));
        while self.route_cache.len() > entries.min(64) {
            self.route_cache.pop_back();
        }
    }

    pub fn clear_route_cache(&mut self) {
        self.route_cache.clear();
    }

    fn invalidate_topology(&mut self) {
        self.clear_route_cache();
        self.link_adjacency = None;
    }

    fn sync_links(&mut self, stream: &PartitionStream, link_asset_count: usize) -> Option<NavigationChanges> {
        let mut changes = NavigationChanges::default();
        let candidate_capacity = link_asset_count.checked_add(self.links.len())?;
        let mut removals = Vec::new();
        let mut additions = Vec::new();
        if removals.try_reserve_exact(self.links.len()).is_err()
            || additions.try_reserve_exact(candidate_capacity).is_err()
            || changes.released.try_reserve_exact(self.links.len()).is_err()
            || changes.activated.try_reserve(candidate_capacity).is_err()
            || changes.rejected.try_reserve(candidate_capacity).is_err()
            || self.links.try_reserve(link_asset_count).is_err()
            || self.rejected.try_reserve(link_asset_count).is_err()
        {
            return None;
        }
        for name in self.links.keys().filter(|name| stream.asset(name.as_str()).is_none()) {
            removals.push(try_clone_name(name)?);
        }
        for (name, bytes) in stream.assets() {
            if !bytes.starts_with(LINK_MAGIC) || self.links.contains_key(name) || self.rejected.contains(name) {
                continue;
            }
            additions.push((try_clone_name(name)?, try_clone_name(name)?, NavigationLinks::decode(bytes)));
        }
        for name in removals {
            self.links.remove(&name);
            changes.released.push(name);
        }
        for (key, report_name, decoded) in additions {
            if let Some(links) = decoded {
                self.links.insert(key, links);
                changes.activated.push(report_name);
            } else {
                self.rejected.insert(key);
                changes.rejected.push(report_name);
            }
        }
        if !changes.activated.is_empty() || !changes.released.is_empty() {
            self.invalidate_topology();
        }
        Some(changes)
    }

    fn bind_stream(&mut self, id: u64) -> Option<NavigationChanges> {
        if self.stream_id == Some(id) {
            return Some(NavigationChanges::default());
        }
        let release_count = self.active.len().checked_add(self.links.len())?;
        let mut released = Vec::new();
        released.try_reserve_exact(release_count).ok()?;
        for name in self.active.keys().chain(self.links.keys()) {
            released.push(try_clone_name(name)?);
        }
        self.stream_id = Some(id);
        self.residency_revision = None;
        self.active.clear();
        self.links.clear();
        self.rejected.clear();
        self.invalidate_topology();
        Some(NavigationChanges { released, ..Default::default() })
    }

    pub fn sync(&mut self, stream: &PartitionStream, budget: usize) -> NavigationChanges {
        let asset_count = stream.resident_asset_count();
        let residency_revision = stream.residency_revision();
        let residency_changed =
            self.stream_id != Some(stream.id()) || self.residency_revision != Some(residency_revision);
        let link_asset_count = if residency_changed {
            stream.assets().filter(|(_, bytes)| bytes.starts_with(LINK_MAGIC)).count()
        } else {
            0
        };
        let tile_capacity = budget.min(asset_count);
        let Some(change_capacity) = link_asset_count.checked_add(tile_capacity) else {
            return NavigationChanges::default();
        };
        let Some(release_capacity) = self.active.len().checked_add(self.links.len()) else {
            return NavigationChanges::default();
        };
        let mut changes = NavigationChanges::default();
        if changes.activated.try_reserve_exact(change_capacity).is_err()
            || changes.rejected.try_reserve_exact(change_capacity).is_err()
            || changes.released.try_reserve_exact(release_capacity).is_err()
            || self.active.try_reserve(tile_capacity).is_err()
            || self.rejected.try_reserve(change_capacity).is_err()
        {
            return changes;
        }
        let Some(bound) = self.bind_stream(stream.id()) else { return changes };
        changes.released.extend(bound.released);
        if residency_changed {
            self.rejected.retain(|name| stream.asset(name).is_some());
            let Some(links) = self.sync_links(stream, link_asset_count) else { return changes };
            changes.activated.extend(links.activated);
            changes.released.extend(links.released);
            changes.rejected.extend(links.rejected);
            self.active.retain(|name, _| {
                if stream.asset(name).is_some() {
                    true
                } else {
                    changes.released.push(name.clone());
                    false
                }
            });
            self.residency_revision = Some(residency_revision);
        }
        let mut attempts = 0;
        for (name, bytes) in stream.assets() {
            if attempts >= budget {
                break;
            }
            if !bytes.starts_with(MAGIC) || self.active.contains_key(name) || self.rejected.contains(name) {
                continue;
            }
            attempts += 1;
            let tile = NavigationTile::decode(bytes).and_then(|tile| {
                let mesh = NavMesh::bake(&tile.vertices, &tile.triangles, tile.radius)?;
                Some(ActiveTile { origin: tile.origin, mesh })
            });
            if let Some(tile) = tile {
                self.active.insert(name.into(), tile);
                changes.activated.push(name.into());
            } else {
                self.rejected.insert(name.into());
                changes.rejected.push(name.into());
            }
        }
        if !changes.activated.is_empty() || !changes.released.is_empty() {
            self.invalidate_topology();
        }
        changes
    }

    /// Route using resident authored links in the start tile's active component.
    /// The selected component may contain at most 4096 links.
    pub fn route_with_streamed_links(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
    ) -> Option<Vec<DVec3>> {
        self.route_with_streamed_links_and_budget(start_tile, start, end_tile, end, usize::MAX).0
    }

    /// Build a double-precision path for a `gv_nav::PathCursor` from resident links.
    pub fn waypoints_with_streamed_links(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
    ) -> Option<gv_nav::WorldWaypointPath> {
        gv_nav::WorldWaypointPath::new(self.route_with_streamed_links(start_tile, start, end_tile, end)?)
    }

    /// Build a validated waypoint path with a native-query budget.
    /// Search statistics distinguish budget exhaustion from an unavailable route.
    pub fn waypoints_with_streamed_links_and_budget(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
        max_native_queries: usize,
    ) -> (Option<gv_nav::WorldWaypointPath>, RouteSearchStats) {
        let (route, stats) =
            self.route_with_streamed_links_and_budget(start_tile, start, end_tile, end, max_native_queries);
        (route.and_then(gv_nav::WorldWaypointPath::new), stats)
    }

    /// Search resident links with a native-query budget. Cached routes need no queries.
    pub fn route_with_streamed_links_and_budget(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
        max_native_queries: usize,
    ) -> (Option<Vec<DVec3>>, RouteSearchStats) {
        let mut stats = RouteSearchStats::default();
        let route = self.streamed_route_search(start_tile, start, end_tile, end, max_native_queries, &mut stats);
        (route, stats)
    }

    fn streamed_route_search(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
        max_native_queries: usize,
        stats: &mut RouteSearchStats,
    ) -> Option<Vec<DVec3>> {
        if !start.is_finite()
            || !end.is_finite()
            || !self.active.contains_key(start_tile)
            || !self.active.contains_key(end_tile)
        {
            return None;
        }
        let start_bits = start.to_array().map(f64::to_bits);
        let end_bits = end.to_array().map(f64::to_bits);
        if let Some(index) = self.route_cache.iter().position(|entry| {
            entry.start_tile == start_tile
                && entry.end_tile == end_tile
                && entry.start == start_bits
                && entry.end == end_bits
        }) {
            let entry = &self.route_cache[index];
            let mut points = Vec::new();
            points.try_reserve_exact(entry.points.len()).ok()?;
            points.extend_from_slice(&entry.points);
            let entry = self.route_cache.remove(index)?;
            self.route_cache.push_front(entry);
            stats.cache_hit = true;
            return Some(points);
        }
        if self.link_adjacency.is_none() {
            let mut adjacency: HashMap<String, Vec<String>> = HashMap::new();
            adjacency.try_reserve(self.active.len()).ok()?;
            for link in self.links.values().flatten() {
                if self.active.contains_key(&link.a) && self.active.contains_key(&link.b) {
                    for (tile, neighbor) in [(&link.a, &link.b), (&link.b, &link.a)] {
                        let tile_name = try_clone_name(tile)?;
                        let neighbor_name = try_clone_name(neighbor)?;
                        let neighbors = adjacency.entry(tile_name).or_default();
                        neighbors.try_reserve(1).ok()?;
                        neighbors.push(neighbor_name);
                    }
                }
            }
            for neighbors in adjacency.values_mut() {
                neighbors.sort_unstable();
                neighbors.dedup();
            }
            self.link_adjacency = Some(adjacency);
        }
        let adjacency = self.link_adjacency.as_ref()?;
        let mut component = HashSet::new();
        component.try_reserve(self.active.len().checked_add(1)?).ok()?;
        component.insert(start_tile);
        let mut queue = VecDeque::new();
        queue.try_reserve(self.active.len().checked_add(1)?).ok()?;
        queue.push_back(start_tile);
        while let Some(tile) = queue.pop_front() {
            for neighbor in adjacency.get(tile).into_iter().flatten().map(String::as_str) {
                if component.insert(neighbor) {
                    queue.push_back(neighbor);
                }
            }
        }
        if !component.contains(end_tile) {
            return None;
        }
        let usable = |link: &&NavigationLink| {
            component.contains(link.a.as_str())
                && component.contains(link.b.as_str())
                && self.active.contains_key(&link.a)
                && self.active.contains_key(&link.b)
        };
        let link_count = self.links.values().flatten().filter(usable).count();
        if link_count > MAX_ROUTE_LINKS {
            return None;
        }
        let mut links = Vec::new();
        links.try_reserve_exact(link_count).ok()?;
        for link in self.links.values().flatten().filter(usable) {
            links.push(NavigationLink {
                a: try_clone_name(&link.a)?,
                a_point: link.a_point,
                b: try_clone_name(&link.b)?,
                b_point: link.b_point,
            });
        }
        let points = self.route_search(start_tile, start, end_tile, end, &links, max_native_queries, stats)?;
        let capacity = self.route_cache_capacity.unwrap_or(16);
        if capacity > 0 && points.len() <= 4096 && self.route_cache.try_reserve(1).is_ok() {
            let copy_string = |value: &str| {
                let mut copy = String::new();
                copy.try_reserve_exact(value.len()).ok()?;
                copy.push_str(value);
                Some(copy)
            };
            let cache_entry = (|| {
                let mut cached_points = Vec::new();
                cached_points.try_reserve_exact(points.len()).ok()?;
                cached_points.extend_from_slice(&points);
                Some(RouteCacheEntry {
                    start_tile: copy_string(start_tile)?,
                    end_tile: copy_string(end_tile)?,
                    start: start_bits,
                    end: end_bits,
                    points: cached_points,
                })
            })();
            if let Some(entry) = cache_entry {
                self.route_cache.push_front(entry);
                self.route_cache.truncate(capacity);
            }
        }
        Some(points)
    }

    /// Query within one tile using world-space endpoints and output points.
    pub fn path<'a>(&mut self, name: &str, start: DVec3, end: DVec3, out: &'a mut [DVec3]) -> Option<&'a [DVec3]> {
        self.try_path(name, start, end, out).ok()
    }

    /// Query an active tile, preserving native failure reasons for callers.
    pub fn try_path<'a>(
        &mut self,
        name: &str,
        start: DVec3,
        end: DVec3,
        out: &'a mut [DVec3],
    ) -> Result<&'a [DVec3], WorldPathError> {
        use gv_nav::PathError;
        if !start.is_finite() || !end.is_finite() {
            return Err(WorldPathError::Navigation(PathError::InvalidInput));
        }
        if out.is_empty() {
            return Err(WorldPathError::Navigation(PathError::CapacityExceeded));
        }
        let tile = self.active.get_mut(name).ok_or(WorldPathError::TileUnavailable)?;
        let start = (start - tile.origin).as_vec3();
        let end = (end - tile.origin).as_vec3();
        // Reject coordinates that overflow when converted to the native mesh's f32 space.
        if !start.is_finite() || !end.is_finite() {
            return Err(WorldPathError::Navigation(PathError::InvalidInput));
        }
        let mut local = [[0.; 3]; 256];
        let path = tile
            .mesh
            .try_path(start.to_array(), end.to_array(), &mut local[..out.len().min(256)])
            .map_err(WorldPathError::Navigation)?;
        for (dst, point) in out.iter_mut().zip(path) {
            *dst = tile.origin + DVec3::from_array(point.map(f64::from));
        }
        Ok(&out[..path.len()])
    }

    /// Find a route over active tiles and explicit bidirectional links.
    /// Each in-tile edge is checked by Recast. At most 4096 links are accepted.
    pub fn route(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
        links: &[NavigationLink],
    ) -> Option<Vec<DVec3>> {
        self.route_with_budget(start_tile, start, end_tile, end, links, usize::MAX).0
    }

    /// Limit native path queries for this search. Searches are restarted on retry.
    pub fn route_with_budget(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
        links: &[NavigationLink],
        max_native_queries: usize,
    ) -> (Option<Vec<DVec3>>, RouteSearchStats) {
        let mut stats = RouteSearchStats::default();
        let route = self.route_search(start_tile, start, end_tile, end, links, max_native_queries, &mut stats);
        (route, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn route_search(
        &mut self,
        start_tile: &str,
        start: DVec3,
        end_tile: &str,
        end: DVec3,
        links: &[NavigationLink],
        max_native_queries: usize,
        stats: &mut RouteSearchStats,
    ) -> Option<Vec<DVec3>> {
        if links.len() > MAX_ROUTE_LINKS
            || !start.is_finite()
            || !end.is_finite()
            || !self.active.contains_key(start_tile)
            || !self.active.contains_key(end_tile)
        {
            return None;
        }
        let node_capacity = links.len().checked_mul(2)?.checked_add(2)?;
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(node_capacity).ok()?;
        nodes.push((try_clone_name(start_tile)?, start));
        nodes.push((try_clone_name(end_tile)?, end));
        let mut endpoints = HashMap::new();
        endpoints.try_reserve(node_capacity).ok()?;
        let mut pairs = HashSet::new();
        pairs.try_reserve(links.len()).ok()?;
        for link in links {
            if link.a == link.b
                || !link.a_point.is_finite()
                || !link.b_point.is_finite()
                || !self.active.contains_key(&link.a)
                || !self.active.contains_key(&link.b)
            {
                continue;
            }
            let a = route_endpoint_index(&mut endpoints, &mut nodes, &link.a, link.a_point)?;
            let b = route_endpoint_index(&mut endpoints, &mut nodes, &link.b, link.b_point)?;
            pairs.insert((a.min(b), a.max(b)));
        }
        let n = nodes.len();
        let mut by_tile: HashMap<&str, (Vec<usize>, usize)> = HashMap::new();
        by_tile.try_reserve(n).ok()?;
        for (tile, _) in &nodes {
            let entry = by_tile.entry(tile).or_insert_with(|| (Vec::new(), 0));
            entry.1 = entry.1.checked_add(1)?;
        }
        for (indices, count) in by_tile.values_mut() {
            indices.try_reserve_exact(*count).ok()?;
        }
        for (i, (tile, _)) in nodes.iter().enumerate() {
            by_tile.get_mut(tile.as_str())?.0.push(i);
        }
        let mut partner = Vec::new();
        partner.try_reserve_exact(n).ok()?;
        partner.resize_with(n, Vec::new);
        let mut partner_counts = Vec::new();
        partner_counts.try_reserve_exact(n).ok()?;
        partner_counts.resize(n, 0usize);
        for &(a, b) in &pairs {
            partner_counts[a] = partner_counts[a].checked_add(1)?;
            partner_counts[b] = partner_counts[b].checked_add(1)?;
        }
        for (neighbors, &count) in partner.iter_mut().zip(&partner_counts) {
            neighbors.try_reserve_exact(count).ok()?;
        }
        let mut endpoint_valid = Vec::new();
        endpoint_valid.try_reserve_exact(n).ok()?;
        endpoint_valid.resize(n, None);
        for (a, b) in pairs {
            partner[a].push(b);
            partner[b].push(a);
        }
        for neighbors in &mut partner {
            neighbors.sort_unstable();
        }
        let mut distance = Vec::new();
        distance.try_reserve_exact(n).ok()?;
        distance.resize(n, f64::INFINITY);
        let mut visited = Vec::new();
        visited.try_reserve_exact(n).ok()?;
        visited.resize(n, false);
        let mut previous: Vec<Option<(usize, Vec<DVec3>)>> = Vec::new();
        previous.try_reserve_exact(n).ok()?;
        previous.resize_with(n, || None);
        distance[0] = 0.;
        // Straight-line distance is a lower bound when endpoint snapping is
        // included in each in-tile edge's cost.
        let mut queue = BinaryHeap::new();
        queue.try_reserve(n).ok()?;
        queue.push(RouteEntry { cost: start.distance(end), node: 0 });
        let mut scratch = [DVec3::ZERO; 256];
        loop {
            let current = queue.pop()?.node;
            if visited[current] {
                continue;
            }
            if current == 1 {
                break;
            }
            visited[current] = true;
            stats.expanded_nodes += 1;
            let neighbors =
                by_tile[nodes[current].0.as_str()].0.iter().copied().chain(partner[current].iter().copied());
            for next in neighbors {
                if visited[next] || next == current {
                    continue;
                }
                // Any projected path plus its endpoint offsets is at least the
                // straight-line distance. Avoid a native query if it cannot
                // improve the best known distance to this node.
                let lower = distance[current] + nodes[current].1.distance(nodes[next].1);
                if distance[next].is_finite() && lower > distance[next] + 1e-9 * (1. + lower) {
                    stats.lower_bound_pruned += 1;
                    continue;
                }
                // A route to the goal is already known. The remaining
                // straight-line distance bounds the cost of any continuation.
                let goal_lower = lower + nodes[next].1.distance(end);
                if distance[1].is_finite() && goal_lower > distance[1] + 1e-9 * (1. + goal_lower) {
                    stats.goal_bound_pruned += 1;
                    continue;
                }
                let linked = partner[current].binary_search(&next).is_ok();
                let direct_segment = [nodes[current].1, nodes[next].1];
                let segment: &[DVec3] = if linked {
                    let mut valid = true;
                    for index in [current, next] {
                        let checked = if let Some(checked) = endpoint_valid[index] {
                            checked
                        } else {
                            if stats.native_queries >= max_native_queries {
                                stats.budget_exhausted = true;
                                return None;
                            }
                            stats.native_queries += 1;
                            let checked =
                                match self.try_path(&nodes[index].0, nodes[index].1, nodes[index].1, &mut scratch) {
                                    Ok(_) => true,
                                    Err(error) => {
                                        stats.record_path_error(error);
                                        false
                                    }
                                };
                            endpoint_valid[index] = Some(checked);
                            checked
                        };
                        if !checked {
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        continue;
                    }
                    &direct_segment
                } else if nodes[current].0 == nodes[next].0 {
                    if stats.native_queries >= max_native_queries {
                        stats.budget_exhausted = true;
                        return None;
                    }
                    stats.native_queries += 1;
                    match self.try_path(&nodes[current].0, nodes[current].1, nodes[next].1, &mut scratch) {
                        Ok(path) => path,
                        Err(error) => {
                            stats.record_path_error(error);
                            continue;
                        }
                    }
                } else {
                    continue;
                };
                let Some((&first, &last)) = segment.first().zip(segment.last()) else { continue };
                let cost: f64 = segment.windows(2).map(|p| p[0].distance(p[1])).sum::<f64>()
                    + nodes[current].1.distance(first)
                    + nodes[next].1.distance(last);
                if distance[current] + cost < distance[next] {
                    let mut saved = previous[next].take().map_or_else(Vec::new, |(_, segment)| segment);
                    saved.clear();
                    saved.try_reserve(segment.len()).ok()?;
                    saved.extend_from_slice(segment);
                    distance[next] = distance[current] + cost;
                    previous[next] = Some((current, saved));
                    queue.push(RouteEntry { cost: distance[next] + nodes[next].1.distance(end), node: next });
                }
            }
        }
        let mut segments = Vec::new();
        segments.try_reserve_exact(n).ok()?;
        let mut at = 1;
        while at != 0 {
            let (prev, segment) = previous[at].take()?;
            segments.push(segment);
            at = prev;
        }
        let mut route = Vec::new();
        let point_count = segments.iter().try_fold(0usize, |count, segment| count.checked_add(segment.len()))?;
        route.try_reserve_exact(point_count).ok()?;
        for segment in segments.into_iter().rev() {
            for point in segment {
                if route.last() != Some(&point) {
                    route.push(point);
                }
            }
        }
        Some(route)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{Cell, CellManifest, WorldPartition};
    use glam::DVec2;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    fn switching_streams_clears_navigation_query_state() {
        let mut navigation = PartitionNavigation::default();
        navigation.bind_stream(1).unwrap();
        navigation.rejected.insert("tile".into());
        navigation.route_cache.push_front(RouteCacheEntry {
            start_tile: "a".into(),
            end_tile: "b".into(),
            start: [0; 3],
            end: [0; 3],
            points: vec![DVec3::ZERO],
        });
        navigation.link_adjacency = Some(HashMap::new());
        navigation.bind_stream(1).unwrap();
        assert!(navigation.rejected.contains("tile"));
        assert_eq!(navigation.route_cache.len(), 1);
        navigation.bind_stream(2).unwrap();
        assert!(navigation.rejected.is_empty());
        assert!(navigation.route_cache.is_empty());
        assert!(navigation.link_adjacency.is_none());
    }

    #[test]
    fn vegetation_obstacles_remove_complete_navigation_quads() {
        let region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 0, y: 0 }),
            glam::UVec2::splat(3),
        );
        let tile = NavigationTile::from_terrain_with_obstacles(&region, 0., |p, padding| {
            assert!((padding - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
            p.x < 1. && p.y < 1.
        })
        .unwrap();
        assert_eq!(tile.triangles.len(), 6);
        assert!(NavigationTile::from_terrain_with_obstacles(&region, 0., |_, _| true).is_none());
    }

    #[test]
    fn route_stats_distinguish_native_failure_reasons() {
        let mut stats = RouteSearchStats::default();
        stats.record_path_error(WorldPathError::Navigation(gv_nav::PathError::NoRoute));
        stats.record_path_error(WorldPathError::Navigation(gv_nav::PathError::CapacityExceeded));
        stats.record_path_error(WorldPathError::TileUnavailable);
        assert_eq!(stats.no_route_queries, 1);
        assert_eq!(stats.capacity_failures, 1);
        assert_eq!(stats.query_failures, 1);
        assert!(!stats.budget_exhausted);
    }

    fn tile() -> NavigationTile {
        NavigationTile {
            origin: DVec3::new(1_000_000., 0., -1_000_000.),
            radius: 0.4,
            vertices: vec![[0., 0., 0.], [0., 0., 10.], [10., 0., 10.], [10., 0., 0.]],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    #[test]
    fn tile_codec_rejects_invalid_data() {
        let mut tile = tile();
        let bytes = tile.encode().unwrap();
        let decoded = NavigationTile::decode(&bytes).unwrap();
        assert_eq!(decoded.origin, tile.origin);
        assert_eq!(decoded.triangles, tile.triangles);
        assert!(NavigationTile::decode(&bytes[..bytes.len() - 1]).is_none());
        tile.triangles[0][0] = -1;
        assert!(tile.encode().is_none());
        tile.triangles[0][0] = 0;
        tile.vertices[0][0] = f32::NAN;
        assert!(tile.encode().is_none());
    }

    #[test]
    fn terrain_source_preserves_local_coordinates_holes_and_winding() {
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 1_000_000, y: -2 }), glam::UVec2::splat(3));
        region.heights[1] = 4.;
        region.holes[0] = true;
        let tile = NavigationTile::from_terrain(&region, 0.4).unwrap();
        assert_eq!(tile.origin, DVec3::new(2_000_000., 0., -4.));
        assert_eq!(tile.vertices[1], [1., 4., 0.]);
        assert_eq!(tile.triangles.len(), 6);
        assert_eq!(tile.triangles[0], [1, 4, 5]);
        assert!(NavigationTile::from_terrain(&region, f32::NAN).is_none());
        region.holes.fill(true);
        assert!(NavigationTile::from_terrain(&region, 0.4).is_none());
    }

    #[test]
    fn terrain_source_bakes_native_navigation() {
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        let region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), glam::UVec2::splat(17));
        let tile = NavigationTile::from_terrain(&region, 0.4).unwrap();
        let mut mesh = NavMesh::bake(&tile.vertices, &tile.triangles, tile.radius).unwrap();
        let mut scratch = [[0.; 3]; 32];
        let path = mesh.path([2., 0., 2.], [14., 0., 14.], &mut scratch).unwrap();
        assert!(path.len() >= 2);
    }

    #[test]
    fn dense_links_prune_native_queries() {
        let source = tile();
        let mut nav = PartitionNavigation::default();
        for (name, offset) in [("a", 0.), ("b", 10.)] {
            nav.active.insert(
                name.into(),
                ActiveTile {
                    origin: source.origin + DVec3::X * offset,
                    mesh: NavMesh::bake(&source.vertices, &source.triangles, source.radius).unwrap(),
                },
            );
        }
        let point = |x, z| source.origin + DVec3::new(x, 0., z);
        let links: Vec<_> = [2., 4., 6., 8.]
            .into_iter()
            .map(|z| NavigationLink { a: "a".into(), a_point: point(9., z), b: "b".into(), b_point: point(11., z) })
            .collect();
        let (route, stats) = nav.route_with_budget("a", point(3., 5.), "b", point(17., 5.), &links, 1000);
        assert!(route.is_some());
        assert!(stats.lower_bound_pruned > 0);
        assert!(stats.goal_bound_pruned > 0);
        assert!(!stats.budget_exhausted);
    }

    #[test]
    fn shared_link_endpoint_supports_multiple_connections() {
        let source = tile();
        let mut nav = PartitionNavigation::default();
        for (name, offset) in [("a", 0.), ("b", 10.), ("c", 20.)] {
            nav.active.insert(
                name.into(),
                ActiveTile {
                    origin: source.origin + DVec3::X * offset,
                    mesh: NavMesh::bake(&source.vertices, &source.triangles, source.radius).unwrap(),
                },
            );
        }
        let point = |x| source.origin + DVec3::new(x, 0., 5.);
        let links = [
            NavigationLink { a: "a".into(), a_point: point(9.), b: "b".into(), b_point: point(11.) },
            NavigationLink { a: "b".into(), a_point: point(11.), b: "c".into(), b_point: point(21.) },
            NavigationLink { a: "b".into(), a_point: point(11.), b: "a".into(), b_point: point(9.) },
        ];
        let (route, stats) = nav.route_with_budget("a", point(3.), "c", point(27.), &links, 0);
        assert!(route.is_none());
        assert!(stats.budget_exhausted);
        assert_eq!(stats.native_queries, 0);
        let (route, stats) = nav.route_with_budget("a", point(3.), "c", point(27.), &links, 100);
        assert!(route.is_some());
        assert!(!stats.budget_exhausted);
        assert!(stats.native_queries > 0 && stats.native_queries <= 100);
        let (route, stats) = nav.route_with_budget("a", point(3.), "c", point(27.), &[], 100);
        assert!(route.is_none());
        assert!(!stats.budget_exhausted);
        let invalid = NavigationLink { a: "a".into(), a_point: point(9.), b: "c".into(), b_point: point(5000.) };
        let (route, stats) = nav.route_with_budget("a", point(3.), "c", point(27.), &[invalid], 100);
        assert!(route.is_none());
        assert!(!stats.budget_exhausted);
        for (a, start, b, end) in [("a", 3., "c", 27.), ("c", 27., "a", 3.)] {
            let route = nav.route(a, point(start), b, point(end), &links).unwrap();
            assert!((route[0] - point(start)).length() < 1., "start {:?} expected {:?}", route[0], point(start));
            assert!((*route.last().unwrap() - point(end)).length() < 1.);
        }
    }

    #[test]
    fn streamed_tile_bakes_queries_and_releases() {
        let path = std::env::temp_dir().join(format!(
            "gv-nav-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let tile = tile();
        let mut second = tile.clone();
        second.origin += DVec3::X * 10.;
        let link = NavigationLink {
            a: "nav".into(),
            a_point: tile.origin + DVec3::new(9., 0., 5.),
            b: "nav2".into(),
            b_point: second.origin + DVec3::new(1., 0., 5.),
        };
        let link_bytes = NavigationLinks::encode(std::slice::from_ref(&link)).unwrap();
        assert!(NavigationLinks::decode(&link_bytes[..link_bytes.len() - 1]).is_none());
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([
            ("nav".into(), tile.encode().unwrap()),
            ("nav2".into(), second.encode().unwrap()),
            ("links".into(), link_bytes),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(
                cell,
                CellManifest { assets: vec!["nav".into(), "nav2".into(), "links".into()], ..Default::default() },
            )],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 4096, 4096).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.asset("nav").is_none() || stream.asset("nav2").is_none() || stream.asset("links").is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 1, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut nav = PartitionNavigation::default();
        assert_eq!(nav.sync(&stream, 0).activated, vec!["links"]);
        assert_eq!(nav.sync(&stream, 1).activated, vec!["nav"]);
        let mut points = [DVec3::ZERO; 16];
        assert_eq!(
            nav.try_path("missing", tile.origin, tile.origin, &mut points),
            Err(WorldPathError::TileUnavailable)
        );
        assert_eq!(
            nav.try_path("nav", DVec3::NAN, tile.origin, &mut points),
            Err(WorldPathError::Navigation(gv_nav::PathError::InvalidInput))
        );
        assert_eq!(
            nav.try_path("nav", tile.origin, tile.origin, &mut []),
            Err(WorldPathError::Navigation(gv_nav::PathError::CapacityExceeded))
        );
        assert!(nav.path("nav", DVec3::NAN, tile.origin, &mut points).is_none());
        assert!(nav.path("nav", DVec3::splat(1e300), tile.origin, &mut points).is_none());
        assert!(nav.path("nav", tile.origin, tile.origin, &mut []).is_none());
        let route = nav
            .path("nav", tile.origin + DVec3::new(1., 0., 1.), tile.origin + DVec3::new(9., 0., 9.), &mut points)
            .unwrap();
        assert_eq!(route.len(), 2);
        assert!((route[1].x - tile.origin.x - 9.).abs() < 0.01);
        assert_eq!(nav.sync(&stream, 1).activated, vec!["nav2"]);
        let start = tile.origin + DVec3::new(1., 0., 5.);
        let end = second.origin + DVec3::new(9., 0., 5.);
        assert!(nav.route("nav", start, "nav2", end, &[]).is_none());
        let route = nav.route("nav", start, "nav2", end, std::slice::from_ref(&link)).unwrap();
        assert!((route.last().unwrap().x - end.x).abs() < 0.01);
        assert!(nav.route("nav2", end, "nav", start, std::slice::from_ref(&link)).is_some());
        let (limited, stats) = nav.route_with_streamed_links_and_budget("nav", start, "nav2", end, 0);
        assert!(limited.is_none());
        assert!(stats.budget_exhausted);
        assert_eq!(stats.native_queries, 0);
        let mut budgeted_follower = crate::navigation_agent::PathFollower::default();
        assert!(budgeted_follower.set_path(&[start]));
        let (replaced, stats) =
            budgeted_follower.replan_with_streamed_links_and_budget(&mut nav, "nav", start, "nav2", end, 0);
        assert!(!replaced && stats.budget_exhausted);
        assert_eq!(budgeted_follower.remaining_waypoints(), &[start]);
        assert!(nav.route_with_streamed_links("nav", start, "nav2", end).is_some());
        nav.clear_route_cache();
        let (limited_path, limited_stats) = nav.waypoints_with_streamed_links_and_budget("nav", start, "nav2", end, 0);
        assert!(limited_path.is_none() && limited_stats.budget_exhausted);
        let waypoints = nav.waypoints_with_streamed_links("nav", start, "nav2", end).unwrap();
        let mut cursor = gv_nav::PathCursor::default();
        let position = cursor.advance_world(start, &waypoints, 100., 1.);
        assert!(cursor.is_world_complete(&waypoints));
        assert_eq!(position, *waypoints.points().last().unwrap());
        assert!((position.x - end.x).abs() < 0.01 && (position.z - end.z).abs() < 0.01);
        assert!(nav.waypoints_with_streamed_links("nav", start, "missing", end).is_none());
        assert!(nav.link_adjacency.is_some());
        let (cached, stats) = nav.route_with_streamed_links_and_budget("nav", start, "nav2", end, 0);
        assert!(cached.is_some());
        assert!(stats.cache_hit);
        let (cached_path, cached_stats) = nav.waypoints_with_streamed_links_and_budget("nav", start, "nav2", end, 0);
        assert!(cached_path.is_some() && cached_stats.cache_hit);
        assert!(!stats.budget_exhausted);
        assert_eq!(stats.native_queries, 0);
        let (replaced, stats) =
            budgeted_follower.replan_with_streamed_links_and_budget(&mut nav, "nav", start, "nav2", end, 0);
        assert!(replaced && stats.cache_hit);
        assert_ne!(budgeted_follower.remaining_waypoints(), &[start]);
        let mut follower = crate::navigation_agent::PathFollower::default();
        assert!(follower.replan_with_streamed_links(&mut nav, "nav", start, "nav2", end));
        let previous = follower.remaining_waypoints().to_vec();
        assert!(!follower.replan_with_streamed_links(&mut nav, "nav", start, "missing", end));
        assert_eq!(follower.remaining_waypoints(), previous);
        assert_eq!(nav.route_cache.len(), 1);
        nav.clear_route_cache();
        assert!(nav.route_cache.is_empty());
        assert!(nav.link_adjacency.is_some());
        nav.set_route_cache_capacity(0);
        assert!(nav.route_cache.is_empty());
        nav.set_route_cache_capacity(16);
        assert!(nav.route_with_streamed_links("nav", start, "nav2", end).is_some());
        assert_eq!(nav.route_cache.len(), 1);
        nav.set_route_cache_capacity(0);
        nav.links.insert("many-links-a".into(), vec![link.clone(); 40]);
        nav.links.insert("many-links-b".into(), vec![link.clone(); 25]);
        assert!(nav.route_with_streamed_links("nav", start, "nav2", end).is_some());
        nav.links.remove("many-links-a");
        nav.links.remove("many-links-b");
        for name in ["other1", "other2"] {
            nav.active.insert(
                name.into(),
                ActiveTile {
                    origin: tile.origin,
                    mesh: NavMesh::bake(&tile.vertices, &tile.triangles, tile.radius).unwrap(),
                },
            );
        }
        let unrelated = NavigationLink { a: "other1".into(), a_point: start, b: "other2".into(), b_point: end };
        nav.links.insert("other-links-a".into(), vec![unrelated.clone(); 40]);
        nav.links.insert("other-links-b".into(), vec![unrelated; 40]);
        assert!(nav.route_with_streamed_links("nav", start, "nav2", end).is_some());
        nav.links.remove("other-links-a");
        nav.links.remove("other-links-b");
        nav.active.remove("other1");
        nav.active.remove("other2");
        let mut background = AsyncNavigation::new(2, 2).unwrap();
        assert_eq!(background.sync(&stream, 2, 0).submitted, 2);
        let mut activated = 0;
        while activated < 2 {
            assert!(Instant::now() < deadline);
            let updates = background.sync(&stream, 0, 2);
            assert!(updates.rejected.is_empty());
            activated += updates.activated.len();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(background
            .navigation()
            .path("nav", start, tile.origin + DVec3::new(9., 0., 5.), &mut points)
            .is_some());
        nav.set_route_cache_capacity(16);
        assert!(nav.route_with_streamed_links("nav", start, "nav2", end).is_some());
        assert!(background.navigation().route_with_streamed_links("nav", start, "nav2", end).is_some());
        stream.update(&[], 0, 0).unwrap();
        assert_eq!(nav.sync(&stream, 0).released, vec!["links", "nav", "nav2"]);
        assert_eq!(background.sync(&stream, 0, 2).released, vec!["nav", "nav2", "links"]);
        assert!(nav.route_cache.is_empty());
        assert!(nav.link_adjacency.is_none());
        assert!(background.navigation().route_cache.is_empty());
        assert!(nav.path("nav", tile.origin, tile.origin, &mut points).is_none());
        while stream.asset("nav").is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 1, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(background.sync(&stream, 1, 0).submitted, 1);
        stream.update(&[], 0, 0).unwrap();
        let mut stale = 0;
        loop {
            assert!(Instant::now() < deadline);
            let updates = background.sync(&stream, 0, 2);
            assert!(updates.activated.is_empty());
            stale += updates.stale;
            if updates.outstanding == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
