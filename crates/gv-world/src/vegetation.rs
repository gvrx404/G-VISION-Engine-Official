//! Cached vegetation placement for resident world regions.
use crate::{WorldChanges, WorldStream};
use glam::{DVec3, Quat};
use gv_terrain::{
    scatter::{Instance, ScatterConfig, ScatterRules},
    IVec2Compat, RegionId,
};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap},
};

type Key = (i32, i32);

#[derive(Debug, Clone, Copy)]
struct RankedRegion(f64, Key);

impl PartialEq for RankedRegion {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for RankedRegion {}

impl PartialOrd for RankedRegion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedRegion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then_with(|| self.1.cmp(&other.1))
    }
}

fn nearest_regions(keys: impl Iterator<Item = Key>, camera: DVec3, span: f64, budget: usize) -> Vec<Key> {
    if budget == 0 {
        return Vec::new();
    }
    let mut ranked = BinaryHeap::new();
    for key in keys {
        let x = (f64::from(key.0) + 0.5) * span - camera.x;
        let z = (f64::from(key.1) + 0.5) * span - camera.z;
        let candidate = RankedRegion(x.hypot(z), key);
        if ranked.len() < budget {
            ranked.push(candidate);
        } else if ranked.peek().is_some_and(|worst| candidate < *worst) {
            ranked.pop();
            ranked.push(candidate);
        }
    }
    ranked.into_sorted_vec().into_iter().map(|entry| entry.1).collect()
}

#[derive(Default, Debug)]
pub struct VegetationUpdates {
    pub rebuilt: usize,
    pub failed: usize,
    pub pending: usize,
}

/// Origin-relative transform for a vegetation instance.
#[derive(Debug, Clone, Copy)]
pub struct DrawInstance {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: f32,
}

/// CPU batches keyed by (asset variant, distance LOD).
pub type DrawBatches = BTreeMap<(u32, usize), Vec<DrawInstance>>;

#[derive(Debug, Clone, Copy)]
pub struct DrawHistory {
    pub current: DrawInstance,
    pub previous: DrawInstance,
    pub valid: bool,
}

pub type HistoryBatches = BTreeMap<(u32, usize), Vec<DrawHistory>>;

/// Closed world-space XZ rectangle where vegetation placement is disabled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exclusion {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Exclusion {
    fn valid(self) -> bool {
        self.min.iter().chain(&self.max).all(|x| x.is_finite())
            && self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
    }

    fn contains(self, x: f64, z: f64) -> bool {
        x >= self.min[0] && x <= self.max[0] && z >= self.min[1] && z <= self.max[1]
    }

    fn intersects_region(self, key: Key, span: f64, halo: f64) -> bool {
        let x = f64::from(key.0) * span;
        let z = f64::from(key.1) * span;
        self.max[0] >= x - halo
            && self.min[0] <= x + span + halo
            && self.max[1] >= z - halo
            && self.min[1] <= z + span + halo
    }
}

const MAX_EXCLUSION_TEXT: usize = 1_048_576;

/// Encode a validated, versioned list of world-space exclusion rectangles.
pub fn encode_exclusions(zones: &[Exclusion]) -> Option<String> {
    if !zones.iter().all(|zone| zone.valid()) {
        return None;
    }
    let mut text = String::from("GVEX1\n");
    for zone in zones {
        use std::fmt::Write;
        writeln!(&mut text, "{},{},{},{}", zone.min[0], zone.min[1], zone.max[0], zone.max[1]).ok()?;
        if text.len() > MAX_EXCLUSION_TEXT {
            return None;
        }
    }
    Some(text)
}

/// Reject malformed or oversized files before replacing any live zones.
pub fn decode_exclusions(text: &str) -> Option<Vec<Exclusion>> {
    if text.len() > MAX_EXCLUSION_TEXT {
        return None;
    }
    let mut lines = text.lines();
    if lines.next()? != "GVEX1" {
        return None;
    }
    let mut zones = Vec::new();
    for line in lines {
        let mut values = line.split(',').map(str::parse::<f64>);
        let zone = Exclusion {
            min: [values.next()?.ok()?, values.next()?.ok()?],
            max: [values.next()?.ok()?, values.next()?.ok()?],
        };
        if values.next().is_some() || !zone.valid() {
            return None;
        }
        zones.push(zone);
    }
    Some(zones)
}
type HistoryKey = (u64, u64, u32);

/// Tracks visible vegetation by world position and variant, including its LOD.
#[derive(Default)]
pub struct VegetationHistory {
    previous: HashMap<HistoryKey, (Instance, usize)>,
}

impl VegetationHistory {
    /// Clear on camera cuts or when the scatter seed or asset definitions change.
    pub fn reset(&mut self) {
        self.previous.clear();
    }

    pub fn update(
        &mut self,
        cache: &VegetationCache,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
    ) -> Option<HistoryBatches> {
        self.update_visible(cache, camera, origin, thresholds, max_distance, None, 0.)
    }

    /// Retain the previous LOD until distance crosses its threshold by `margin`
    /// meters. This reduces switching near LOD boundaries.
    pub fn update_hysteretic(
        &mut self,
        cache: &VegetationCache,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
        margin: f64,
    ) -> Option<HistoryBatches> {
        self.update_visible(cache, camera, origin, thresholds, max_distance, None, margin)
    }

    /// Update history using the same origin relative frustum bounds as draw_batches_in_frustum.
    #[allow(clippy::too_many_arguments)]
    pub fn update_in_frustum(
        &mut self,
        cache: &VegetationCache,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
        planes: &[[f64; 4]; 6],
        asset_radius: f64,
    ) -> Option<HistoryBatches> {
        if !asset_radius.is_finite() || asset_radius < 0. || planes.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        self.update_visible(cache, camera, origin, thresholds, max_distance, Some((planes, asset_radius)), 0.)
    }

    /// Frustum-cull while retaining LODs inside the hysteresis margin.
    #[allow(clippy::too_many_arguments)]
    pub fn update_in_frustum_hysteretic(
        &mut self,
        cache: &VegetationCache,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
        planes: &[[f64; 4]; 6],
        asset_radius: f64,
        margin: f64,
    ) -> Option<HistoryBatches> {
        if !asset_radius.is_finite() || asset_radius < 0. || planes.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        self.update_visible(cache, camera, origin, thresholds, max_distance, Some((planes, asset_radius)), margin)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_visible(
        &mut self,
        cache: &VegetationCache,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
        frustum: Option<(&[[f64; 4]; 6], f64)>,
        margin: f64,
    ) -> Option<HistoryBatches> {
        if !margin.is_finite() || margin < 0. {
            return None;
        }
        let mut next = HashMap::new();
        let mut batches = HistoryBatches::new();
        cache.visit_visible(
            camera,
            origin,
            thresholds,
            max_distance,
            frustum,
            |(variant, initial_lod), instance| {
                let key = (instance.position.x.to_bits(), instance.position.z.to_bits(), variant);
                let old = self.previous.get(&key);
                let mut lod = initial_lod;
                if margin > 0. {
                    if let Some((_, previous_lod)) = old {
                        lod = (*previous_lod).min(thresholds.len());
                        let distance = instance.position.distance(camera);
                        while lod < thresholds.len() && distance >= thresholds[lod] + margin {
                            lod += 1;
                        }
                        while lod > 0 && distance < thresholds[lod - 1] - margin {
                            lod -= 1;
                        }
                    }
                }
                let current = draw_instance(instance, origin)?;
                let previous = old.filter(|(_, old_lod)| *old_lod == lod).and_then(|(p, _)| draw_instance(*p, origin));
                batches.entry((variant, lod)).or_default().push(DrawHistory {
                    current,
                    previous: previous.unwrap_or(current),
                    valid: previous.is_some(),
                });
                next.insert(key, (instance, lod));
                Some(())
            },
        )?;
        self.previous = next;
        Some(batches)
    }
}

fn draw_instance(instance: Instance, origin: DVec3) -> Option<DrawInstance> {
    let position = (instance.position - origin).as_vec3();
    if !position.is_finite() {
        return None;
    }
    Some(DrawInstance {
        position: position.to_array(),
        rotation: Quat::from_rotation_y(instance.yaw).to_array(),
        scale: instance.scale,
    })
}

pub struct VegetationCache {
    config: ScatterConfig,
    rules: ScatterRules,
    variants: u32,
    exclusions: Vec<Exclusion>,
    partition_density: Option<gv_terrain::density_map::DensityMap>,
    partition_biome: Option<gv_terrain::biome::BiomeRule>,
    regions: HashMap<Key, Vec<Instance>>,
    bounds: HashMap<Key, RegionBounds>,
    dirty: BTreeSet<Key>,
    partition_fingerprints: Option<HashMap<Key, u64>>,
}

#[derive(Clone, Copy)]
struct RegionBounds {
    min: DVec3,
    max: DVec3,
    max_scale: f64,
}

impl RegionBounds {
    fn from_instances(instances: &[Instance]) -> Option<Self> {
        let first = instances.first()?;
        let mut bounds = Self { min: first.position, max: first.position, max_scale: f64::from(first.scale) };
        for instance in instances {
            if !instance.position.is_finite() || !instance.scale.is_finite() || instance.scale < 0. {
                return None;
            }
            bounds.min = bounds.min.min(instance.position);
            bounds.max = bounds.max.max(instance.position);
            bounds.max_scale = bounds.max_scale.max(f64::from(instance.scale));
        }
        Some(bounds)
    }

    fn outside(self, camera: DVec3, origin: DVec3, distance: f64, frustum: Option<(&[[f64; 4]; 6], f64)>) -> bool {
        let nearest = camera.clamp(self.min, self.max);
        if nearest.distance(camera) > distance {
            return true;
        }
        if let Some((planes, asset_radius)) = frustum {
            let center = self.min * 0.5 + self.max * 0.5;
            let radius = center.distance(self.max) + asset_radius * self.max_scale;
            let p = center - origin;
            return planes
                .iter()
                .any(|&[x, y, z, d]| x * p.x + y * p.y + z * p.z + d < -radius * DVec3::new(x, y, z).length());
        }
        false
    }
}

impl VegetationCache {
    pub fn new(config: ScatterConfig, rules: ScatterRules, variants: u32) -> Self {
        Self {
            config,
            rules,
            variants,
            exclusions: Vec::new(),
            partition_density: None,
            partition_biome: None,
            regions: HashMap::new(),
            bounds: HashMap::new(),
            dirty: BTreeSet::new(),
            partition_fingerprints: None,
        }
    }

    /// Replace persisted settings and schedule resident regions for rebuilding.
    pub fn set_partition_profile(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        profile: gv_terrain::scatter_profile::ScatterProfile,
    ) -> bool {
        if profile.encode().is_none() {
            return false;
        }
        if self.config != profile.config || self.rules != profile.rules || self.variants != profile.variants {
            self.config = profile.config;
            self.rules = profile.rules;
            self.variants = profile.variants;
            self.invalidate_partition(terrain);
        }
        true
    }

    /// Replace the density map used for partition terrain placement.
    pub fn set_partition_density(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        density: Option<gv_terrain::density_map::DensityMap>,
    ) {
        if self.partition_density != density {
            self.partition_density = density;
            self.invalidate_partition(terrain);
        }
    }

    /// Set material affinity for partition placement and rebuild affected regions.
    pub fn set_partition_biome(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        biome: Option<gv_terrain::biome::BiomeRule>,
    ) {
        if self.partition_biome != biome {
            self.partition_biome = biome;
            self.invalidate_partition(terrain);
        }
    }

    /// Mark all resident partition regions for rebuilding after a density mask
    /// change or when attaching a cache to an already loaded terrain.
    pub fn invalidate_partition(&mut self, terrain: &crate::partition_terrain::PartitionTerrain) {
        self.dirty.extend(terrain.regions().map(|region| (region.id.0.x, region.id.0.y)));
    }

    /// Replace exclusions for streamed partition terrain. Rebuilds resident regions
    /// on subsequent updates; invalid input leaves the cache unchanged.
    pub fn set_partition_exclusions(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        exclusions: Vec<Exclusion>,
    ) -> bool {
        if !exclusions.iter().all(|e| e.valid()) {
            return false;
        }
        if self.exclusions != exclusions {
            self.exclusions = exclusions;
            self.invalidate_partition(terrain);
        }
        true
    }

    /// Reconcile resident terrain content each frame, including edits that do
    /// not produce activation events. Neighbor spacing is invalidated as usual.
    /// Changes to the caller's mask require explicit invalidate_partition.
    pub fn update_partition_snapshot(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        budget: usize,
        camera: Option<DVec3>,
        mask: impl Fn(f64, f64) -> f64,
    ) -> VegetationUpdates {
        let current: HashMap<Key, u64> =
            terrain.regions_with_fingerprints().map(|(region, hash)| ((region.id.0.x, region.id.0.y), hash)).collect();
        let id = |(x, y)| RegionId(IVec2Compat { x, y });
        let activated = current
            .iter()
            .filter(|(key, hash)| self.partition_fingerprints.as_ref().and_then(|p| p.get(key)) != Some(hash))
            .map(|(&key, _)| id(key))
            .collect();
        let released = match &self.partition_fingerprints {
            Some(previous) => previous.keys().filter(|key| !current.contains_key(key)).copied().map(id).collect(),
            None => {
                let keys: std::collections::BTreeSet<_> =
                    self.regions.keys().chain(self.dirty.iter()).copied().collect();
                keys.into_iter().map(id).collect()
            }
        };
        let changes = crate::partition_terrain::TerrainChanges { activated, released, ..Default::default() };
        let stats = self.update_partition(terrain, &changes, budget, camera, mask);
        self.partition_fingerprints = Some(current);
        stats
    }

    /// Update cached placement after partition terrain activation or release.
    /// Neighboring regions are rebuilt because spacing checks cross boundaries.
    pub fn update_partition(
        &mut self,
        terrain: &crate::partition_terrain::PartitionTerrain,
        changes: &crate::partition_terrain::TerrainChanges,
        budget: usize,
        camera: Option<DVec3>,
        mask: impl Fn(f64, f64) -> f64,
    ) -> VegetationUpdates {
        self.partition_fingerprints = None;
        for id in &changes.released {
            let key = (id.0.x, id.0.y);
            self.regions.remove(&key);
            self.bounds.remove(&key);
            self.dirty.remove(&key);
        }
        let span = f64::from(terrain.side() - 1);
        let radius = ((3. * self.config.cell_size / span).ceil().max(0.) as i64).saturating_add(1);
        if radius <= 16 {
            for changed in changes.activated.iter().chain(&changes.released) {
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let (Ok(x), Ok(y)) =
                            (i32::try_from(i64::from(changed.0.x) + dx), i32::try_from(i64::from(changed.0.y) + dy))
                        else {
                            continue;
                        };
                        if terrain.region(RegionId(IVec2Compat { x, y })).is_some() {
                            self.dirty.insert((x, y));
                        }
                    }
                }
            }
        } else if !changes.activated.is_empty() || !changes.released.is_empty() {
            for region in terrain.regions() {
                let id = region.id;
                if changes.activated.iter().chain(&changes.released).any(|changed| {
                    (i64::from(id.0.x) - i64::from(changed.0.x)).abs() <= radius
                        && (i64::from(id.0.y) - i64::from(changed.0.y)).abs() <= radius
                }) {
                    self.dirty.insert((id.0.x, id.0.y));
                }
            }
        }
        let keys = if let Some(camera) = camera.filter(|p| p.is_finite()) {
            nearest_regions(self.dirty.iter().copied(), camera, span, budget)
        } else {
            self.dirty.iter().copied().take(budget).collect()
        };
        let mut stats = VegetationUpdates::default();
        for key in keys {
            self.dirty.remove(&key);
            let id = RegionId(IVec2Compat { x: key.0, y: key.1 });
            self.bounds.remove(&key);
            if terrain.region(id).is_none() {
                self.regions.remove(&key);
                continue;
            }
            let zones: Vec<_> = self
                .exclusions
                .iter()
                .copied()
                .filter(|zone| zone.intersects_region(key, span, 3. * self.config.cell_size))
                .collect();
            match terrain.scatter_region(id, self.config, self.rules, self.variants, |x, z| {
                if zones.iter().any(|zone| zone.contains(x, z)) {
                    0.
                } else {
                    let density = self.partition_density.as_ref().map_or(1., |map| map.sample(glam::DVec2::new(x, z)));
                    let biome = self
                        .partition_biome
                        .map_or(1., |rule| terrain.material_at(x, z).map_or(0., |weights| rule.density(weights)));
                    mask(x, z) * density * biome
                }
            }) {
                Some(instances) => {
                    if let Some(bounds) = RegionBounds::from_instances(&instances) {
                        self.bounds.insert(key, bounds);
                    }
                    self.regions.insert(key, instances);
                    stats.rebuilt += 1;
                }
                None => {
                    self.regions.remove(&key);
                    stats.failed += 1;
                }
            }
        }
        stats.pending = self.dirty.len();
        stats
    }

    /// Replace placement exclusions and invalidate resident regions. Invalid
    /// rectangles leave the previous configuration untouched.
    pub fn set_exclusions(&mut self, world: &WorldStream, exclusions: Vec<Exclusion>) -> bool {
        if !exclusions.iter().all(|e| e.valid()) {
            return false;
        }
        if self.exclusions != exclusions {
            // Skip the unchanged prefix and suffix when locating affected regions.
            let prefix = self.exclusions.iter().zip(&exclusions).take_while(|(a, b)| a == b).count();
            let suffix = self.exclusions[prefix..]
                .iter()
                .rev()
                .zip(exclusions[prefix..].iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            let changed = self.exclusions[prefix..self.exclusions.len() - suffix]
                .iter()
                .chain(&exclusions[prefix..exclusions.len() - suffix]);
            let changed: Vec<_> = changed.copied().collect();
            let span = f64::from(world.side - 1);
            // Scatter spacing checks sample neighboring cells across region borders.
            let halo = 3. * self.config.cell_size;
            for id in world.resident.keys() {
                let key = (id.0.x, id.0.y);
                if changed.iter().any(|zone| zone.intersects_region(key, span, halo)) {
                    self.dirty.insert(key);
                }
            }
            self.exclusions = exclusions;
        }
        true
    }

    /// Test a world XZ point against circular vegetation collision proxies.
    /// Radii are local-space meters indexed by asset variant and scaled per instance.
    /// Missing variants have no proxy. Invalid input returns None.
    pub fn obstacle_at(&self, point: glam::DVec2, radii: &[f32]) -> Option<bool> {
        self.obstacle_intersects(point, 0., radii)
    }

    /// Test a circular footprint against cached vegetation proxies.
    pub fn obstacle_intersects(&self, point: glam::DVec2, padding: f64, radii: &[f32]) -> Option<bool> {
        if !point.is_finite() || !padding.is_finite() || padding < 0. || radii.iter().any(|r| !r.is_finite() || *r < 0.)
        {
            return None;
        }
        let max_radius = radii.iter().copied().fold(0f32, f32::max);
        for (key, instances) in &self.regions {
            if let Some(bounds) = self.bounds.get(key) {
                let padding = f64::from(max_radius) * bounds.max_scale + padding;
                if point.x < bounds.min.x - padding
                    || point.x > bounds.max.x + padding
                    || point.y < bounds.min.z - padding
                    || point.y > bounds.max.z + padding
                {
                    continue;
                }
            }
            for instance in instances {
                let Some(&radius) = radii.get(instance.variant as usize) else { continue };
                let radius = f64::from(radius) * f64::from(instance.scale);
                if radius > 0.
                    && instance.position.is_finite()
                    && point.distance(glam::DVec2::new(instance.position.x, instance.position.z)) <= radius + padding
                {
                    return Some(true);
                }
            }
        }
        Some(false)
    }

    pub fn instances(&self, id: RegionId) -> Option<&[Instance]> {
        self.regions.get(&(id.0.x, id.0.y)).map(Vec::as_slice)
    }

    /// Cached instances may be from the previous terrain revision until rebuilt.
    pub fn is_dirty(&self, id: RegionId) -> bool {
        self.dirty.contains(&(id.0.x, id.0.y))
    }

    /// Group clean instances by variant and distance LOD. Thresholds are
    /// increasing world-space distances, with the final LOD used up to `max_distance`.
    pub fn draw_batches(
        &self,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
    ) -> Option<DrawBatches> {
        let mut batches = DrawBatches::new();
        self.visit_visible(camera, origin, thresholds, max_distance, None, |key, instance| {
            if let Some(draw) = draw_instance(instance, origin) {
                batches.entry(key).or_default().push(draw);
            }
            Some(())
        })?;
        Some(batches)
    }

    /// Cull against inward facing planes in origin relative coordinates.
    /// The radius must enclose each unscaled asset around its instance origin.
    pub fn draw_batches_in_frustum(
        &self,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
        planes: &[[f64; 4]; 6],
        asset_radius: f64,
    ) -> Option<DrawBatches> {
        if !asset_radius.is_finite() || asset_radius < 0. || planes.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        let mut batches = DrawBatches::new();
        self.visit_visible(camera, origin, thresholds, max_distance, Some((planes, asset_radius)), |key, instance| {
            batches.entry(key).or_default().push(draw_instance(instance, origin)?);
            Some(())
        })?;
        Some(batches)
    }

    /// Visit visible instances directly to avoid a second per-instance buffer.
    fn visit_visible(
        &self,
        camera: DVec3,
        origin: DVec3,
        thresholds: &[f64],
        max_distance: f64,
        frustum: Option<(&[[f64; 4]; 6], f64)>,
        mut visit: impl FnMut((u32, usize), Instance) -> Option<()>,
    ) -> Option<()> {
        if !camera.is_finite()
            || !origin.is_finite()
            || !max_distance.is_finite()
            || max_distance <= 0.
            || thresholds.iter().any(|&v| !v.is_finite() || v <= 0. || v >= max_distance)
            || thresholds.windows(2).any(|w| w[0] >= w[1])
        {
            return None;
        }
        let mut keys: Vec<_> = self.regions.keys().copied().filter(|k| !self.dirty.contains(k)).collect();
        keys.sort_unstable();
        for key in keys {
            if self.bounds.get(&key).is_some_and(|bounds| bounds.outside(camera, origin, max_distance, frustum)) {
                continue;
            }
            for instance in &self.regions[&key] {
                let distance = instance.position.distance(camera);
                if distance > max_distance {
                    continue;
                }
                if !(instance.position - origin).as_vec3().is_finite() {
                    continue;
                }
                if let Some((planes, radius)) = frustum {
                    let p = instance.position - origin;
                    let radius = radius * f64::from(instance.scale);
                    if planes
                        .iter()
                        .any(|&[x, y, z, d]| x * p.x + y * p.y + z * p.z + d < -radius * DVec3::new(x, y, z).length())
                    {
                        continue;
                    }
                }
                let lod = thresholds.partition_point(|&threshold| distance >= threshold);
                visit((instance.variant, lod), *instance)?;
            }
        }
        Some(())
    }

    /// Invalidate all resident regions after changing the density mask.
    pub fn invalidate_all(&mut self, world: &WorldStream) {
        self.dirty.extend(world.resident.keys().map(|id| (id.0.x, id.0.y)));
    }

    /// Pass every terrain change and edit. The budget limits rebuilt regions.
    pub fn update(
        &mut self,
        world: &WorldStream,
        changes: &WorldChanges,
        edited: &[RegionId],
        budget: usize,
        mask: impl Fn(f64, f64) -> f64,
    ) -> VegetationUpdates {
        self.update_prioritized(world, changes, edited, budget, None, mask)
    }

    /// Rebuild nearby dirty regions first when a finite camera position is supplied.
    /// Equal distances use region coordinates for deterministic ordering.
    pub fn update_near(
        &mut self,
        world: &WorldStream,
        changes: &WorldChanges,
        edited: &[RegionId],
        budget: usize,
        camera: DVec3,
        mask: impl Fn(f64, f64) -> f64,
    ) -> VegetationUpdates {
        self.update_prioritized(world, changes, edited, budget, camera.is_finite().then_some(camera), mask)
    }

    fn update_prioritized(
        &mut self,
        world: &WorldStream,
        changes: &WorldChanges,
        edited: &[RegionId],
        budget: usize,
        camera: Option<DVec3>,
        mask: impl Fn(f64, f64) -> f64,
    ) -> VegetationUpdates {
        self.partition_fingerprints = None;
        for id in &changes.unloaded {
            let key = (id.0.x, id.0.y);
            self.regions.remove(&key);
            self.bounds.remove(&key);
            self.dirty.remove(&key);
        }
        // Candidate spacing checks reach two neighboring scatter cells plus
        // jitter. Include regions within that halo when terrain changes.
        let span = f64::from(world.side - 1);
        let radius = ((3. * self.config.cell_size / span).ceil().max(0.) as i64).saturating_add(1);
        for changed in changes.loaded.iter().chain(&changes.unloaded).chain(edited) {
            if radius <= 16 {
                for dz in -radius..=radius {
                    for dx in -radius..=radius {
                        let (Ok(x), Ok(y)) =
                            (i32::try_from(i64::from(changed.0.x) + dx), i32::try_from(i64::from(changed.0.y) + dz))
                        else {
                            continue;
                        };
                        if world.region(RegionId(IVec2Compat { x, y })).is_some() {
                            self.dirty.insert((x, y));
                        }
                    }
                }
            } else {
                for id in world.resident.keys() {
                    let dx = (i64::from(id.0.x) - i64::from(changed.0.x)).abs();
                    let dz = (i64::from(id.0.y) - i64::from(changed.0.y)).abs();
                    if dx <= radius && dz <= radius {
                        self.dirty.insert((id.0.x, id.0.y));
                    }
                }
            }
        }
        let mut stats = VegetationUpdates::default();
        let mut nearest = camera.filter(|_| budget > 0).map(|camera| {
            let span = f64::from(world.side - 1);
            nearest_regions(self.dirty.iter().copied(), camera, span, budget).into_iter()
        });
        for _ in 0..budget {
            let key = match nearest.as_mut() {
                Some(keys) => keys.next(),
                None => self.dirty.first().copied(),
            };
            let Some(key) = key else {
                break;
            };
            self.dirty.remove(&key);
            let id = RegionId(IVec2Compat { x: key.0, y: key.1 });
            if world.region(id).is_none() {
                self.regions.remove(&key);
                self.bounds.remove(&key);
                continue;
            }
            let span = f64::from(world.side - 1);
            let halo = 3. * self.config.cell_size;
            let local_zones: Vec<_> =
                self.exclusions.iter().copied().filter(|zone| zone.intersects_region(key, span, halo)).collect();
            let placement_mask = |x, z| {
                if local_zones.iter().any(|e| e.contains(x, z)) {
                    0.
                } else {
                    mask(x, z)
                }
            };
            match world.scatter_region(id, self.config, self.rules, self.variants, placement_mask) {
                Some(instances) => {
                    self.bounds.remove(&key);
                    if let Some(bounds) = RegionBounds::from_instances(&instances) {
                        self.bounds.insert(key, bounds);
                    }
                    self.regions.insert(key, instances);
                    stats.rebuilt += 1;
                }
                None => {
                    self.regions.remove(&key);
                    self.bounds.remove(&key);
                    stats.failed += 1;
                }
            }
        }
        stats.pending = self.dirty.len();
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obstacle_queries_use_variant_radius_and_instance_scale() {
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 1.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 100,
            seed: 0,
        };
        let mut cache = VegetationCache::new(config, ScatterRules::default(), 2);
        let instance = Instance { position: DVec3::new(10., 5., 20.), yaw: 0., scale: 2., variant: 1 };
        let instances = vec![instance];
        cache.bounds.insert((0, 0), RegionBounds::from_instances(&instances).unwrap());
        cache.regions.insert((0, 0), instances);
        assert_eq!(cache.obstacle_at(glam::DVec2::new(11.5, 20.), &[0., 1.]), Some(true));
        assert_eq!(cache.obstacle_at(glam::DVec2::new(12.1, 20.), &[0., 1.]), Some(false));
        assert_eq!(cache.obstacle_at(glam::DVec2::new(10., 20.), &[1.]), Some(false));
        assert_eq!(cache.obstacle_intersects(glam::DVec2::new(12.5, 20.), 0.5, &[0., 1.]), Some(true));
        assert_eq!(cache.obstacle_intersects(glam::DVec2::ZERO, -1., &[1.]), None);
        assert_eq!(cache.obstacle_at(glam::DVec2::NAN, &[1.]), None);
        assert_eq!(cache.obstacle_at(glam::DVec2::ZERO, &[f32::NAN]), None);
    }

    #[test]
    fn partition_profile_and_density_updates_validate_before_replacing() {
        let terrain = crate::partition_terrain::PartitionTerrain::new(5).unwrap();
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 1.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 100,
            seed: 7,
        };
        let mut cache = VegetationCache::new(config, ScatterRules::default(), 2);
        let profile = gv_terrain::scatter_profile::ScatterProfile {
            config: ScatterConfig { seed: 42, ..config },
            rules: ScatterRules::default(),
            variants: 2,
        };
        assert!(cache.set_partition_profile(&terrain, profile));
        assert_eq!(cache.config.seed, 42);
        assert!(!cache
            .set_partition_profile(&terrain, gv_terrain::scatter_profile::ScatterProfile { variants: 0, ..profile }));
        assert_eq!(cache.config.seed, 42);
        let density =
            gv_terrain::density_map::DensityMap::new(glam::DVec2::ZERO, 1., glam::UVec2::splat(2), vec![0; 4]).unwrap();
        cache.set_partition_density(&terrain, Some(density.clone()));
        assert_eq!(cache.partition_density.as_ref(), Some(&density));
        let biome = gv_terrain::biome::BiomeRule::new([1., 0., 0., 0.], 0., 1.).unwrap();
        cache.set_partition_biome(&terrain, Some(biome));
        assert_eq!(cache.partition_biome, Some(biome));
        cache.set_partition_density(&terrain, None);
        assert!(cache.partition_density.is_none());
    }

    #[test]
    fn nearest_regions_respects_budget_and_deterministic_ties() {
        let keys = [(1, 0), (-1, 0), (0, 0), (0, -1)];
        let camera = DVec3::new(0.5, 0., 0.5);
        assert!(nearest_regions(keys.into_iter(), camera, 1., 0).is_empty());
        assert_eq!(nearest_regions(keys.into_iter(), camera, 1., 3), [(0, 0), (-1, 0), (0, -1)]);
        assert_eq!(nearest_regions(keys.into_iter().rev(), camera, 1., 3), [(0, 0), (-1, 0), (0, -1)]);
        assert_eq!(nearest_regions(keys.into_iter(), camera, 1., 99).len(), 4);
    }

    #[test]
    fn bounded_region_selection_matches_full_sort() {
        let keys: Vec<Key> = (-12..=12).flat_map(|x| (-9..=9).map(move |z| (x, z))).collect();
        let camera = DVec3::new(-2.25, 0., 4.5);
        let span = 3.;
        let mut expected = keys.clone();
        let distance =
            |key: Key| ((f64::from(key.0) + 0.5) * span - camera.x).hypot((f64::from(key.1) + 0.5) * span - camera.z);
        expected.sort_by(|a, b| distance(*a).total_cmp(&distance(*b)).then(a.cmp(b)));
        for budget in [0, 1, 7, 64, keys.len(), keys.len() + 1] {
            assert_eq!(
                nearest_regions(keys.iter().rev().copied(), camera, span, budget),
                expected[..budget.min(keys.len())]
            );
        }
    }

    #[test]
    fn exclusion_region_intersection_includes_scatter_halo() {
        let zone = Exclusion { min: [-2., -1.], max: [-1., 1.] };
        assert!(zone.intersects_region((-1, 0), 16., 0.));
        assert!(!zone.intersects_region((0, 0), 16., 0.));
        assert!(zone.intersects_region((0, 0), 16., 3.));
        assert!(!zone.intersects_region((1, 0), 16., 3.));
        let edge = Exclusion { min: [16., 16.], max: [16., 16.] };
        assert!(edge.intersects_region((0, 0), 16., 0.));
        assert!(edge.intersects_region((1, 1), 16., 0.));
    }

    #[test]
    fn exclusion_files_round_trip_and_reject_invalid_data() {
        let zones = [Exclusion { min: [-3.25, 1.], max: [4., 10.] }];
        let text = encode_exclusions(&zones).unwrap();
        assert_eq!(decode_exclusions(&text).unwrap(), zones);
        assert!(decode_exclusions("GVEX1\nNaN,0,1,2\n").is_none());
        assert!(decode_exclusions("GVEX1\n2,0,1,2\n").is_none());
        assert!(decode_exclusions("GVEX1\n0,0,1,2,3\n").is_none());
        assert!(decode_exclusions("GVEX2\n").is_none());
        assert!(decode_exclusions(&"x".repeat(MAX_EXCLUSION_TEXT + 1)).is_none());
        assert!(encode_exclusions(&[Exclusion { min: [1., 0.], max: [0., 1.] }]).is_none());
    }

    #[test]
    fn lod_hysteresis_avoids_boundary_flicker() {
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 1.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 100,
            seed: 0,
        };
        let mut cache = VegetationCache::new(config, ScatterRules::default(), 1);
        cache.regions.insert((0, 0), vec![Instance { position: DVec3::ZERO, yaw: 0., scale: 1., variant: 0 }]);
        let mut history = VegetationHistory::default();
        for (distance, lod, valid) in [(9., 0, false), (11., 0, true), (12., 1, false), (9., 1, true), (7., 0, false)] {
            let batches =
                history.update_hysteretic(&cache, DVec3::X * distance, DVec3::ZERO, &[10.], 100., 2.).unwrap();
            assert_eq!(batches[&(0, lod)][0].valid, valid);
        }
        assert!(history.update_hysteretic(&cache, DVec3::ZERO, DVec3::ZERO, &[10.], 100., f64::NAN).is_none());
    }

    #[test]
    fn region_bounds_cull_conservatively_with_scaled_assets() {
        let instances = [
            Instance { position: DVec3::new(10., 0., 0.), yaw: 0., scale: 2., variant: 0 },
            Instance { position: DVec3::new(12., 1., 0.), yaw: 0., scale: 1., variant: 0 },
        ];
        let bounds = RegionBounds::from_instances(&instances).unwrap();
        assert!(bounds.outside(DVec3::ZERO, DVec3::ZERO, 9., None));
        assert!(!bounds.outside(DVec3::ZERO, DVec3::ZERO, 10., None));
        let planes = [[1., 0., 0., -16.]; 6];
        assert!(!bounds.outside(DVec3::ZERO, DVec3::ZERO, 100., Some((&planes, 2.))));
        assert!(bounds.outside(DVec3::ZERO, DVec3::ZERO, 100., Some((&planes, 0.5))));
    }

    #[test]
    fn history_tracks_world_positions_and_rejects_lod_changes() {
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 1.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 100,
            seed: 0,
        };
        let mut cache = VegetationCache::new(config, ScatterRules::default(), 1);
        cache
            .regions
            .insert((0, 0), vec![Instance { position: DVec3::new(1000., 2., 0.), yaw: 0., scale: 1., variant: 0 }]);
        let mut history = VegetationHistory::default();
        let camera = DVec3::new(1000., 2., 0.);
        let first = history.update(&cache, camera, DVec3::ZERO, &[10.], 100.).unwrap();
        assert!(!first[&(0, 0)][0].valid);
        cache.regions.get_mut(&(0, 0)).unwrap()[0].position.y = 3.;
        let rebased = history.update(&cache, camera, DVec3::new(1000., 0., 0.), &[10.], 100.).unwrap();
        let item = rebased[&(0, 0)][0];
        assert!(item.valid);
        assert_eq!(item.previous.position, [0., 2., 0.]);
        assert_eq!(item.current.position, [0., 3., 0.]);
        let distant = history.update(&cache, DVec3::new(1020., 2., 0.), DVec3::ZERO, &[10.], 100.).unwrap();
        assert!(!distant[&(0, 1)][0].valid);
        history.reset();
        assert!(!history.update(&cache, camera, DVec3::ZERO, &[10.], 100.).unwrap()[&(0, 0)][0].valid);
    }

    #[test]
    fn batches_group_variants_lods_and_relative_transforms() {
        let config = ScatterConfig {
            cell_size: 2.,
            minimum_spacing: 1.,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 100,
            seed: 0,
        };
        let mut cache = VegetationCache::new(config, ScatterRules::default(), 2);
        let make = |x, variant| Instance { position: DVec3::new(x, 0., 0.), yaw: 0., scale: 2., variant };
        cache.regions.insert((0, 0), vec![make(1000., 0), make(1010., 1), make(1020., 0), make(1100., 0)]);
        cache.regions.insert((1, 0), vec![make(1001., 0)]);
        cache.dirty.insert((1, 0));
        let batches =
            cache.draw_batches(DVec3::new(1000., 0., 0.), DVec3::new(1000., 0., 0.), &[10., 20.], 30.).unwrap();
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[&(0, 0)][0].position, [0., 0., 0.]);
        assert_eq!(batches[&(1, 1)][0].position, [10., 0., 0.]);
        assert_eq!(batches[&(0, 2)][0].position, [20., 0., 0.]);
        assert!(cache.draw_batches(DVec3::ZERO, DVec3::ZERO, &[20., 10.], 30.).is_none());
    }
}
