//! Activate GVT1 terrain payloads from a partition stream.
use crate::partition_stream::PartitionStream;
use glam::{DVec3, UVec2};
use gv_terrain::{region_codec, RegionId, TerrainRegion};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{Hash, Hasher},
};

fn try_clone_asset_name(name: &str) -> Option<String> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).ok()?;
    copy.push_str(name);
    Some(copy)
}

fn try_clone_region(region: &TerrainRegion) -> Result<TerrainRegion, &'static str> {
    let mut heights = Vec::new();
    heights.try_reserve_exact(region.heights.len()).map_err(|_| "terrain edit allocation failed")?;
    heights.extend_from_slice(&region.heights);
    let mut control = Vec::new();
    control.try_reserve_exact(region.control.len()).map_err(|_| "terrain edit allocation failed")?;
    control.extend_from_slice(&region.control);
    let mut holes = Vec::new();
    holes.try_reserve_exact(region.holes.len()).map_err(|_| "terrain edit allocation failed")?;
    holes.extend_from_slice(&region.holes);
    Ok(TerrainRegion { id: region.id, resolution: region.resolution, heights, control, holes })
}

fn terrain_fingerprint(region: &TerrainRegion) -> Option<u64> {
    let [width, height] = region.resolution.to_array();
    let count = usize::try_from(u64::from(width) * u64::from(height)).ok()?;
    if width < 2
        || height < 2
        || region.heights.len() != count
        || region.control.len() != count
        || region.holes.len() != count
        || region.heights.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    region.id.hash(&mut hash);
    region.resolution.to_array().hash(&mut hash);
    for height in &region.heights {
        height.to_bits().hash(&mut hash);
    }
    region.control.hash(&mut hash);
    region.holes.hash(&mut hash);
    Some(hash.finish())
}

#[derive(Debug, Default)]
pub struct TerrainChanges {
    pub activated: Vec<RegionId>,
    pub released: Vec<RegionId>,
    pub rejected: Vec<String>,
}

#[cfg(feature = "physics")]
pub(crate) fn snapshot_changes(
    current: &HashMap<(i32, i32), u64>,
    previous: Option<&HashMap<(i32, i32), u64>>,
    known: &HashSet<(i32, i32)>,
) -> Option<(Vec<RegionId>, Vec<RegionId>)> {
    let mut loaded = Vec::new();
    loaded.try_reserve_exact(current.len()).ok()?;
    for (&key, hash) in current {
        if previous.and_then(|p| p.get(&key)) != Some(hash) {
            loaded.push(RegionId(gv_terrain::IVec2Compat { x: key.0, y: key.1 }));
        }
    }
    let unloaded_capacity = previous.map_or(known.len(), HashMap::len);
    let mut unloaded = Vec::new();
    unloaded.try_reserve_exact(unloaded_capacity).ok()?;
    match previous {
        Some(previous) => unloaded.extend(
            previous
                .keys()
                .filter(|key| !current.contains_key(key))
                .map(|&(x, y)| RegionId(gv_terrain::IVec2Compat { x, y })),
        ),
        None => unloaded.extend(known.iter().map(|&(x, y)| RegionId(gv_terrain::IVec2Compat { x, y }))),
    }
    let by_region = |left: &RegionId, right: &RegionId| (left.0.x, left.0.y).cmp(&(right.0.x, right.0.y));
    loaded.sort_unstable_by(by_region);
    unloaded.sort_unstable_by(by_region);
    Some((loaded, unloaded))
}

/// A world-space sample and its four material weights.
pub type TerrainControlSample = (i64, i64, [u8; 4]);

/// Radial falloff used by terrain sculpt brushes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum BrushFalloff {
    #[default]
    Linear,
    Smooth,
    Constant,
}

impl BrushFalloff {
    fn weight(self, distance: f32, radius: u32) -> f32 {
        let t = (distance / (radius as f32 + 1.)).clamp(0., 1.);
        match self {
            Self::Linear => 1. - t,
            Self::Smooth => (1. - t) * (1. - t) * (1. + 2. * t),
            Self::Constant => 1.,
        }
    }
}

/// Blend one layer into four normalized byte weights.
fn blend_layer(weights: [u8; 4], layer: usize, strength: f32) -> [u8; 4] {
    let total: u16 = weights.iter().map(|&v| u16::from(v)).sum();
    let mut values = [0.; 4];
    for i in 0..4 {
        let old = if total == 0 { f32::from(i == 0) } else { f32::from(weights[i]) / f32::from(total) };
        values[i] = (old * (1. - strength) + f32::from(i == layer) * strength) * 255.;
    }
    let mut result = values.map(|v| v.floor() as u8);
    let mut remainder = 255u16 - result.iter().map(|&v| u16::from(v)).sum::<u16>();
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| (values[b] - f32::from(result[b])).total_cmp(&(values[a] - f32::from(result[a]))));
    for i in order {
        if remainder == 0 {
            break;
        }
        result[i] = result[i].saturating_add(1);
        remainder -= 1;
    }
    result
}

/// An undo or redo operation. Stores only changed height samples.
#[derive(Debug, Default)]
pub struct HeightTransaction {
    side: u32,
    regions: Vec<(RegionId, Vec<HeightDelta>)>,
}

#[derive(Debug)]
struct HeightDelta {
    index: usize,
    replacement: f32,
    expected: f32,
}

impl HeightTransaction {
    /// Combine already-applied transactions in chronological order. Overlapping
    /// samples must form a continuous chain. Net-zero edits are omitted.
    pub fn merge<'a>(transactions: impl IntoIterator<Item = &'a Self>) -> Result<Self, &'static str> {
        let mut ordered = Vec::new();
        for transaction in transactions {
            ordered.try_reserve(1).map_err(|_| "terrain transaction allocation failed")?;
            ordered.push(transaction);
        }
        let mut side = 0;
        let mut sample_count = 0usize;
        for transaction in &ordered {
            if transaction.side != 0 {
                if side != 0 && side != transaction.side {
                    return Err("terrain transaction region sizes differ");
                }
                side = transaction.side;
            }
            sample_count = transaction
                .regions
                .iter()
                .try_fold(sample_count, |count, (_, deltas)| count.checked_add(deltas.len()))
                .ok_or("terrain transaction allocation failed")?;
        }
        let mut samples = Vec::<(i32, i32, usize, usize, f32, f32)>::new();
        samples.try_reserve_exact(sample_count).map_err(|_| "terrain transaction allocation failed")?;
        for (order, transaction) in ordered.iter().enumerate() {
            for (id, deltas) in &transaction.regions {
                for delta in deltas {
                    samples.push((id.0.x, id.0.y, delta.index, order, delta.replacement, delta.expected));
                }
            }
        }
        samples.sort_unstable_by_key(|&(x, y, index, order, _, _)| (x, y, index, order));
        let region_count = samples
            .windows(2)
            .filter(|pair| (pair[0].0, pair[0].1) != (pair[1].0, pair[1].1))
            .count()
            .saturating_add(usize::from(!samples.is_empty()));
        let mut merged = Self { side, ..Self::default() };
        merged.regions.try_reserve_exact(region_count).map_err(|_| "terrain transaction allocation failed")?;
        let mut region_start = 0;
        while region_start < samples.len() {
            let key = (samples[region_start].0, samples[region_start].1);
            let mut region_end = region_start + 1;
            while region_end < samples.len() && (samples[region_end].0, samples[region_end].1) == key {
                region_end += 1;
            }
            let mut deltas = Vec::new();
            deltas.try_reserve_exact(region_end - region_start).map_err(|_| "terrain transaction allocation failed")?;
            let mut sample_start = region_start;
            while sample_start < region_end {
                let index = samples[sample_start].2;
                let replacement = samples[sample_start].4;
                let mut expected = samples[sample_start].5;
                let mut sample_end = sample_start + 1;
                while sample_end < region_end && samples[sample_end].2 == index {
                    if expected != samples[sample_end].4 {
                        return Err("terrain transactions do not form a continuous chain");
                    }
                    expected = samples[sample_end].5;
                    sample_end += 1;
                }
                if replacement != expected {
                    deltas.push(HeightDelta { index, replacement, expected });
                }
                sample_start = sample_end;
            }
            if !deltas.is_empty() {
                merged.regions.push((RegionId(gv_terrain::IVec2Compat { x: key.0, y: key.1 }), deltas));
            }
            region_start = region_end;
        }
        Ok(merged)
    }

    /// Encode a height transaction for an editor journal.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.encoded_len()?).ok()?;
        self.encode_into(&mut bytes)?;
        Some(bytes)
    }

    pub(crate) fn encoded_len(&self) -> Option<usize> {
        if !(2..=1025).contains(&self.side) {
            return None;
        }
        let mut len = 16usize;
        u32::try_from(self.regions.len()).ok()?;
        for (_, deltas) in &self.regions {
            u32::try_from(deltas.len()).ok()?;
            len = len.checked_add(12)?.checked_add(deltas.len().checked_mul(12)?)?;
        }
        Some(len)
    }

    pub(crate) fn encode_into(&self, bytes: &mut Vec<u8>) -> Option<()> {
        u32::try_from(self.regions.len()).ok()?;
        bytes.extend_from_slice(b"GVHT");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&self.side.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(self.regions.len()).ok()?.to_le_bytes());
        for (id, deltas) in &self.regions {
            bytes.extend_from_slice(&id.0.x.to_le_bytes());
            bytes.extend_from_slice(&id.0.y.to_le_bytes());
            bytes.extend_from_slice(&u32::try_from(deltas.len()).ok()?.to_le_bytes());
            for delta in deltas {
                bytes.extend_from_slice(&u32::try_from(delta.index).ok()?.to_le_bytes());
                bytes.extend_from_slice(&delta.replacement.to_le_bytes());
                bytes.extend_from_slice(&delta.expected.to_le_bytes());
            }
        }
        Some(())
    }

    /// Decode with explicit sample and region-size limits. Reject duplicate,
    /// unordered, invalid or trailing data before exposing a transaction.
    pub fn decode(mut bytes: &[u8], side: u32, max_samples: usize) -> Option<Self> {
        if !(2..=1025).contains(&side) {
            return None;
        }
        fn take_u32(bytes: &mut &[u8]) -> Option<u32> {
            let (head, tail) = bytes.split_at_checked(4)?;
            *bytes = tail;
            Some(u32::from_le_bytes(head.try_into().ok()?))
        }
        let (magic, rest) = bytes.split_at_checked(4)?;
        if magic != b"GVHT" {
            return None;
        }
        bytes = rest;
        if take_u32(&mut bytes)? != 1 || take_u32(&mut bytes)? != side {
            return None;
        }
        let region_count = take_u32(&mut bytes)? as usize;
        if region_count > max_samples || region_count > bytes.len() / 12 {
            return None;
        }
        let mut transaction = Self { side, ..Self::default() };
        transaction.regions.try_reserve_exact(region_count).ok()?;
        let mut total = 0usize;
        let mut previous_region = None;
        for _ in 0..region_count {
            let key = (take_u32(&mut bytes)? as i32, take_u32(&mut bytes)? as i32);
            if previous_region.is_some_and(|previous| previous >= key) {
                return None;
            }
            previous_region = Some(key);
            let count = take_u32(&mut bytes)? as usize;
            total = total.checked_add(count)?;
            if count == 0 || total > max_samples || count > bytes.len() / 12 {
                return None;
            }
            let mut deltas = Vec::new();
            deltas.try_reserve_exact(count).ok()?;
            let mut previous_index = None;
            for _ in 0..count {
                let index = take_u32(&mut bytes)? as usize;
                let replacement = f32::from_bits(take_u32(&mut bytes)?);
                let expected = f32::from_bits(take_u32(&mut bytes)?);
                if index >= side as usize * side as usize
                    || previous_index.is_some_and(|previous| previous >= index)
                    || !replacement.is_finite()
                    || !expected.is_finite()
                    || replacement == expected
                {
                    return None;
                }
                previous_index = Some(index);
                deltas.push(HeightDelta { index, replacement, expected });
            }
            transaction.regions.push((RegionId(gv_terrain::IVec2Compat { x: key.0, y: key.1 }), deltas));
        }
        bytes.is_empty().then_some(transaction)
    }

    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Number of stored samples, including copies on shared borders.
    pub fn sample_count(&self) -> usize {
        self.regions.iter().fold(0usize, |total, (_, deltas)| total.saturating_add(deltas.len()))
    }

    /// Retained region and height-delta vector capacities, excluding allocator metadata.
    pub fn memory_bytes(&self) -> usize {
        self.regions.capacity().saturating_mul(std::mem::size_of::<(RegionId, Vec<HeightDelta>)>()).saturating_add(
            self.regions.iter().fold(0usize, |total, (_, deltas)| {
                total.saturating_add(deltas.capacity().saturating_mul(std::mem::size_of::<HeightDelta>()))
            }),
        )
    }

    pub fn regions(&self) -> impl Iterator<Item = RegionId> + '_ {
        self.regions.iter().map(|(id, _)| *id)
    }
}

/// Owns decoded terrain for resident partition assets. Region IDs must be unique.
pub struct PartitionTerrain {
    stream_id: Option<u64>,
    residency_revision: Option<u64>,
    content_revision: u64,
    side: u32,
    active: BTreeMap<String, TerrainRegion>,
    ids: HashMap<RegionId, String>,
    fingerprints: BTreeMap<String, u64>,
    rejected: HashSet<String>,
}

impl PartitionTerrain {
    pub fn new(side: u32) -> Option<Self> {
        if !(2..=1025).contains(&side) {
            return None;
        }
        Some(Self {
            stream_id: None,
            residency_revision: None,
            content_revision: 0,
            side,
            active: BTreeMap::new(),
            ids: HashMap::new(),
            fingerprints: BTreeMap::new(),
            rejected: HashSet::new(),
        })
    }

    pub fn region(&self, id: RegionId) -> Option<&TerrainRegion> {
        self.active.get(self.ids.get(&id)?)
    }

    fn region_mut(&mut self, id: RegionId) -> Option<&mut TerrainRegion> {
        let name = self.ids.get(&id)?;
        self.active.get_mut(name)
    }

    fn refresh_fingerprint(&mut self, id: RegionId) -> Result<bool, &'static str> {
        let name = self.ids.get(&id).ok_or("terrain region is not resident")?;
        let region = self.active.get(name).ok_or("terrain region is not resident")?;
        let fingerprint = terrain_fingerprint(region).ok_or("invalid terrain region")?;
        let changed = self.fingerprints.get(name).copied() != Some(fingerprint);
        if let Some(current) = self.fingerprints.get_mut(name) {
            *current = fingerprint;
        } else {
            self.fingerprints.insert(name.clone(), fingerprint);
        }
        Ok(changed)
    }

    fn refresh_changed_fingerprints(
        &mut self,
        candidates: impl IntoIterator<Item = RegionId>,
        mut changed: Vec<RegionId>,
    ) -> Result<Vec<RegionId>, &'static str> {
        let candidates = candidates.into_iter();
        let (lower, _) = candidates.size_hint();
        if lower > changed.capacity() {
            return Err("terrain fingerprint allocation failed");
        }
        for id in candidates {
            if self.refresh_fingerprint(id)? {
                changed.push(id);
            }
        }
        Ok(changed)
    }

    /// Monotonic revision advanced when resident terrain content changes.
    pub fn content_revision(&self) -> u64 {
        self.content_revision
    }

    /// Retained height, control and hole vector capacities for resident regions.
    /// Map nodes, asset-name strings and allocator metadata are excluded.
    pub fn region_payload_capacity_bytes(&self) -> usize {
        self.active.values().fold(0usize, |total, region| {
            let bytes =
                gv_terrain::memory::region_memory(region).and_then(|memory| memory.total()).unwrap_or(usize::MAX);
            total.saturating_add(bytes)
        })
    }

    fn advance_content_revision(&mut self) {
        self.content_revision = self.content_revision.checked_add(1).expect("terrain content revision exhausted");
    }

    /// Apply an edit atomically to a resident region. Invalid dimensions,
    /// identifiers or non-finite heights leave the original unchanged.
    /// Edits are resident-only and are lost when the asset is unloaded.
    pub fn edit_region(&mut self, id: RegionId, edit: impl FnOnce(&mut TerrainRegion)) -> Result<(), &'static str> {
        let source_name = self.ids.get(&id).ok_or("terrain region is not resident")?;
        let source = self.active.get(source_name).ok_or("terrain region is not resident")?;
        let active_name = try_clone_asset_name(source_name).ok_or("terrain edit allocation failed")?;
        let fingerprint_name = try_clone_asset_name(source_name).ok_or("terrain edit allocation failed")?;
        let mut region = try_clone_region(source)?;
        edit(&mut region);
        if region.id != id || region.resolution != UVec2::splat(self.side) {
            return Err("terrain region identity changed");
        }
        let fingerprint = terrain_fingerprint(&region).ok_or("invalid terrain region")?;
        let changed = self.fingerprints.get(source_name).copied() != Some(fingerprint);
        self.fingerprints.insert(fingerprint_name, fingerprint);
        self.active.insert(active_name, region);
        if changed {
            self.advance_content_revision();
        }
        Ok(())
    }

    /// Replace a resident region from an owned snapshot without cloning the
    /// previous terrain payload. The incoming region is validated before swap.
    #[cfg(feature = "async-collision")]
    pub(crate) fn replace_region(&mut self, id: RegionId, region: TerrainRegion) -> Result<(), &'static str> {
        if region.id != id || region.resolution != UVec2::splat(self.side) {
            return Err("terrain region identity changed");
        }
        let fingerprint = terrain_fingerprint(&region).ok_or("invalid terrain region")?;
        let name = self.ids.get(&id).ok_or("terrain region is not resident")?;
        let current = self.active.get_mut(name).ok_or("terrain region is not resident")?;
        let stored_fingerprint = self.fingerprints.get_mut(name).ok_or("terrain region fingerprint is not resident")?;
        let changed = *stored_fingerprint != fingerprint;
        if changed && self.content_revision.checked_add(1).is_none() {
            return Err("terrain content revision exhausted");
        }
        *current = region;
        *stored_fingerprint = fingerprint;
        if changed {
            self.advance_content_revision();
        }
        Ok(())
    }

    /// Export a resident region's height samples.
    pub fn export_heightfield(&self, id: RegionId) -> Option<gv_terrain::heightfield::HeightField> {
        gv_terrain::heightfield::HeightField::from_region(self.region(id)?)
    }

    pub(crate) fn heightfield_samples(
        &self,
        id: RegionId,
        field: &gv_terrain::heightfield::HeightField,
    ) -> Result<Vec<(i64, i64, f32)>, &'static str> {
        if field.size() != UVec2::splat(self.side) || self.region(id).is_none() {
            return Err("heightfield dimensions or region do not match");
        }
        let span = i64::from(self.side - 1);
        let x0 = i64::from(id.0.x) * span;
        let z0 = i64::from(id.0.y) * span;
        let heights = field.heights();
        let mut samples = Vec::new();
        samples.try_reserve_exact(heights.len()).map_err(|_| "terrain edit allocation failed")?;
        for (index, &height) in heights.iter().enumerate() {
            samples.push((x0 + (index % self.side as usize) as i64, z0 + (index / self.side as usize) as i64, height));
        }
        Ok(samples)
    }

    /// Import heights through the shared sample grid. Neighboring regions
    /// touching the border must be resident.
    pub fn import_heightfield(
        &mut self,
        id: RegionId,
        field: &gv_terrain::heightfield::HeightField,
    ) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.heightfield_samples(id, field)?;
        self.set_height_samples(&samples)
    }

    /// Set four material weights at shared world samples. Each weight vector
    /// must sum to 255. Border copies are updated atomically.
    pub fn set_control_samples(&mut self, samples: &[(i64, i64, [u8; 4])]) -> Result<Vec<RegionId>, &'static str> {
        let span = i64::from(self.side - 1);
        for &(x, z, weights) in samples {
            if weights.iter().map(|&v| u16::from(v)).sum::<u16>() != 255 {
                return Err("terrain material weights must sum to 255");
            }
            let (rx, rz) = (x.div_euclid(span), z.div_euclid(span));
            let (lx, lz) = (x.rem_euclid(span), z.rem_euclid(span));
            for dz in 0..=i64::from(lz == 0) {
                for dx in 0..=i64::from(lx == 0) {
                    let key = (
                        i32::try_from(rx.checked_sub(dx).ok_or("terrain coordinate out of range")?)
                            .map_err(|_| "terrain coordinate out of range")?,
                        i32::try_from(rz.checked_sub(dz).ok_or("terrain coordinate out of range")?)
                            .map_err(|_| "terrain coordinate out of range")?,
                    );
                    let id = RegionId(gv_terrain::IVec2Compat { x: key.0, y: key.1 });
                    if self.region(id).is_none() {
                        return Err("shared terrain region is not resident");
                    }
                }
            }
        }
        let mut changed = HashSet::new();
        let max_changed = samples.len().saturating_mul(4).min(self.active.len());
        changed.try_reserve(max_changed).map_err(|_| "terrain edit allocation failed")?;
        let mut changed_regions = Vec::new();
        changed_regions.try_reserve_exact(max_changed).map_err(|_| "terrain edit allocation failed")?;
        for &(x, z, weights) in samples {
            let (rx, rz) = (x.div_euclid(span), z.div_euclid(span));
            let (lx, lz) = (x.rem_euclid(span), z.rem_euclid(span));
            for dz in 0..=i64::from(lz == 0) {
                for dx in 0..=i64::from(lx == 0) {
                    let id = RegionId(gv_terrain::IVec2Compat {
                        x: i32::try_from(rx.checked_sub(dx).expect("validated terrain coordinate"))
                            .expect("validated terrain coordinate"),
                        y: i32::try_from(rz.checked_sub(dz).expect("validated terrain coordinate"))
                            .expect("validated terrain coordinate"),
                    });
                    let index = (lz + dz * span) as usize * self.side as usize + (lx + dx * span) as usize;
                    let region = self.region_mut(id).expect("validated resident terrain region");
                    if region.control[index] != weights {
                        region.control[index] = weights;
                        changed.insert((id.0.x, id.0.y));
                    }
                }
            }
        }
        let mut changed = self.refresh_changed_fingerprints(
            changed.into_iter().map(|(x, z)| RegionId(gv_terrain::IVec2Compat { x, y: z })),
            changed_regions,
        )?;
        changed.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        if !changed.is_empty() {
            self.advance_content_revision();
        }
        Ok(changed)
    }

    /// Set hole masks for world-space unit quads. Each quad belongs to the
    /// region containing its low corner. Invalid input leaves all regions unchanged.
    pub fn set_hole_cells(&mut self, cells: &[(i64, i64, bool)]) -> Result<Vec<RegionId>, &'static str> {
        let span = i64::from(self.side - 1);
        for &(x, z, _) in cells {
            let rx = i32::try_from(x.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let rz = i32::try_from(z.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let id = RegionId(gv_terrain::IVec2Compat { x: rx, y: rz });
            if self.region(id).is_none() {
                return Err("terrain region is not resident");
            }
        }
        let mut changed = HashSet::new();
        let max_changed = cells.len().min(self.active.len());
        changed.try_reserve(max_changed).map_err(|_| "terrain edit allocation failed")?;
        let mut changed_regions = Vec::new();
        changed_regions.try_reserve_exact(max_changed).map_err(|_| "terrain edit allocation failed")?;
        for &(x, z, hole) in cells {
            let id = RegionId(gv_terrain::IVec2Compat {
                x: i32::try_from(x.div_euclid(span)).expect("validated terrain coordinate"),
                y: i32::try_from(z.div_euclid(span)).expect("validated terrain coordinate"),
            });
            let index = z.rem_euclid(span) as usize * self.side as usize + x.rem_euclid(span) as usize;
            let region = self.region_mut(id).expect("validated resident terrain region");
            if region.holes[index] != hole {
                region.holes[index] = hole;
                changed.insert((id.0.x, id.0.y));
            }
        }
        let mut changed = self.refresh_changed_fingerprints(
            changed.into_iter().map(|(x, z)| RegionId(gv_terrain::IVec2Compat { x, y: z })),
            changed_regions,
        )?;
        changed.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        if !changed.is_empty() {
            self.advance_content_revision();
        }
        Ok(changed)
    }

    /// Set world-space integer height samples, including every shared border
    /// copy. All touching regions must be resident. Invalid input leaves the
    /// terrain unchanged. Repeated samples use the last supplied value.
    pub fn set_height_samples(&mut self, samples: &[(i64, i64, f32)]) -> Result<Vec<RegionId>, &'static str> {
        self.apply_height_samples(samples, false).map(|(changed, _)| changed)
    }

    /// Apply thermal erosion to one resident region with undo support.
    pub fn erode_region(
        &mut self,
        id: RegionId,
        config: gv_terrain::erosion::Erosion,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let samples = self.erosion_samples(id, config)?;
        self.height_transaction(&samples)
    }

    pub(crate) fn erosion_samples(
        &self,
        id: RegionId,
        config: gv_terrain::erosion::Erosion,
    ) -> Result<Vec<(i64, i64, f32)>, &'static str> {
        let region = self.region(id).ok_or("terrain region is not resident")?;
        let heights = gv_terrain::erosion::thermal(region, config).ok_or("invalid erosion input")?;
        let span = i64::from(self.side - 1);
        let origin = (i64::from(id.0.x) * span, i64::from(id.0.y) * span);
        let mut samples = Vec::new();
        samples.try_reserve_exact(heights.len()).map_err(|_| "terrain edit allocation failed")?;
        for (index, height) in heights.into_iter().enumerate() {
            if height != region.heights[index] {
                samples.push((
                    origin.0 + (index % self.side as usize) as i64,
                    origin.1 + (index / self.side as usize) as i64,
                    height,
                ));
            }
        }
        Ok(samples)
    }

    /// Apply samples and capture the previous heights for undo.
    pub fn height_transaction(
        &mut self,
        samples: &[(i64, i64, f32)],
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        self.apply_height_samples(samples, true)
    }

    fn apply_height_samples(
        &mut self,
        samples: &[(i64, i64, f32)],
        capture: bool,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        if !capture {
            return self.apply_height_samples_in_place(samples);
        }
        use gv_terrain::IVec2Compat;
        let span = i64::from(self.side - 1);
        let mut pending = Vec::<(i32, i32, usize, usize, f32, f32)>::new();
        pending
            .try_reserve_exact(samples.len().checked_mul(4).ok_or("terrain edit allocation failed")?)
            .map_err(|_| "terrain edit allocation failed")?;
        for (order, &(x, z, height)) in samples.iter().enumerate() {
            if !height.is_finite() {
                return Err("invalid terrain height");
            }
            let (rx, rz) = (x.div_euclid(span), z.div_euclid(span));
            let (lx, lz) = (x.rem_euclid(span), z.rem_euclid(span));
            for dz in 0..=i64::from(lz == 0) {
                for dx in 0..=i64::from(lx == 0) {
                    let key = (
                        i32::try_from(rx.checked_sub(dx).ok_or("terrain coordinate out of range")?)
                            .map_err(|_| "terrain coordinate out of range")?,
                        i32::try_from(rz.checked_sub(dz).ok_or("terrain coordinate out of range")?)
                            .map_err(|_| "terrain coordinate out of range")?,
                    );
                    let id = RegionId(IVec2Compat { x: key.0, y: key.1 });
                    self.region(id).ok_or("shared terrain region is not resident")?;
                    let ix = (lx + dx * span) as usize;
                    let iz = (lz + dz * span) as usize;
                    pending.push((key.0, key.1, iz * self.side as usize + ix, order, 0., height));
                }
            }
        }
        pending.sort_unstable_by_key(|&(x, y, index, order, _, _)| (x, y, index, order));
        let mut read = 0;
        let mut write = 0;
        while read < pending.len() {
            let (x, y, index, _, _, _) = pending[read];
            let mut end = read + 1;
            while end < pending.len() && pending[end].0 == x && pending[end].1 == y && pending[end].2 == index {
                end += 1;
            }
            let after = pending[end - 1].5;
            let id = RegionId(IVec2Compat { x, y });
            let before = *self
                .region(id)
                .and_then(|region| region.heights.get(index))
                .ok_or("shared terrain region is not resident")?;
            if before != after {
                let name = self.ids.get(&id).ok_or("terrain region is not resident")?;
                if !self.fingerprints.contains_key(name) {
                    return Err("terrain region fingerprint is not resident");
                }
                pending[write] = (x, y, index, 0, before, after);
                write += 1;
            }
            read = end;
        }
        pending.truncate(write);
        let region_count = pending
            .windows(2)
            .filter(|pair| (pair[0].0, pair[0].1) != (pair[1].0, pair[1].1))
            .count()
            .saturating_add(usize::from(!pending.is_empty()));
        let mut transaction = HeightTransaction { side: self.side, ..HeightTransaction::default() };
        transaction.regions.try_reserve_exact(region_count).map_err(|_| "terrain edit allocation failed")?;
        let mut changed = Vec::new();
        changed.try_reserve_exact(region_count).map_err(|_| "terrain edit allocation failed")?;
        let mut start = 0;
        while start < pending.len() {
            let key = (pending[start].0, pending[start].1);
            let mut end = start + 1;
            while end < pending.len() && (pending[end].0, pending[end].1) == key {
                end += 1;
            }
            let mut deltas = Vec::new();
            deltas.try_reserve_exact(end - start).map_err(|_| "terrain edit allocation failed")?;
            for &(_, _, index, _, before, after) in &pending[start..end] {
                deltas.push(HeightDelta { index, replacement: before, expected: after });
            }
            transaction.regions.push((RegionId(IVec2Compat { x: key.0, y: key.1 }), deltas));
            changed.push(RegionId(IVec2Compat { x: key.0, y: key.1 }));
            start = end;
        }
        if !changed.is_empty() && self.content_revision.checked_add(1).is_none() {
            return Err("terrain content revision exhausted");
        }
        for &(x, y, index, _, _, after) in &pending {
            self.region_mut(RegionId(IVec2Compat { x, y })).expect("validated resident terrain region").heights
                [index] = after;
        }
        for &id in &changed {
            self.refresh_fingerprint(id).expect("validated resident terrain region fingerprint");
        }
        if !changed.is_empty() {
            self.advance_content_revision();
        }
        Ok((changed, transaction))
    }

    fn apply_height_samples_in_place(
        &mut self,
        samples: &[(i64, i64, f32)],
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        let span = i64::from(self.side - 1);
        for &(x, z, height) in samples {
            if !height.is_finite() {
                return Err("invalid terrain height");
            }
            let (rx, rz) = (x.div_euclid(span), z.div_euclid(span));
            let (lx, lz) = (x.rem_euclid(span), z.rem_euclid(span));
            for dz in 0..=i64::from(lz == 0) {
                for dx in 0..=i64::from(lx == 0) {
                    let key = (
                        i32::try_from(rx.checked_sub(dx).ok_or("terrain coordinate out of range")?)
                            .map_err(|_| "terrain coordinate out of range")?,
                        i32::try_from(rz.checked_sub(dz).ok_or("terrain coordinate out of range")?)
                            .map_err(|_| "terrain coordinate out of range")?,
                    );
                    if self.region(RegionId(gv_terrain::IVec2Compat { x: key.0, y: key.1 })).is_none() {
                        return Err("shared terrain region is not resident");
                    }
                }
            }
        }
        let mut changed = HashSet::new();
        let max_changed = samples.len().saturating_mul(4).min(self.active.len());
        changed.try_reserve(max_changed).map_err(|_| "terrain edit allocation failed")?;
        let mut changed_regions = Vec::new();
        changed_regions.try_reserve_exact(max_changed).map_err(|_| "terrain edit allocation failed")?;
        for &(x, z, height) in samples {
            let (rx, rz) = (x.div_euclid(span), z.div_euclid(span));
            let (lx, lz) = (x.rem_euclid(span), z.rem_euclid(span));
            for dz in 0..=i64::from(lz == 0) {
                for dx in 0..=i64::from(lx == 0) {
                    let id = RegionId(gv_terrain::IVec2Compat {
                        x: i32::try_from(rx.checked_sub(dx).expect("validated terrain coordinate"))
                            .expect("validated terrain coordinate"),
                        y: i32::try_from(rz.checked_sub(dz).expect("validated terrain coordinate"))
                            .expect("validated terrain coordinate"),
                    });
                    let index = (lz + dz * span) as usize * self.side as usize + (lx + dx * span) as usize;
                    let region = self.region_mut(id).expect("validated resident terrain region");
                    if region.heights[index] != height {
                        region.heights[index] = height;
                        changed.insert((id.0.x, id.0.y));
                    }
                }
            }
        }
        let mut changed = self.refresh_changed_fingerprints(
            changed.into_iter().map(|(x, z)| RegionId(gv_terrain::IVec2Compat { x, y: z })),
            changed_regions,
        )?;
        changed.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        if !changed.is_empty() {
            self.advance_content_revision();
        }
        Ok((changed, HeightTransaction { side: self.side, ..HeightTransaction::default() }))
    }

    /// Swap a transaction with current heights. A conflicting edit or unloaded
    /// region leaves every region unchanged. The returned transaction supports redo.
    pub fn swap_height_transaction(
        &mut self,
        transaction: &HeightTransaction,
    ) -> Result<(Vec<RegionId>, HeightTransaction), &'static str> {
        if transaction.side != 0 && transaction.side != self.side {
            return Err("terrain transaction region size differs");
        }
        for (id, deltas) in &transaction.regions {
            let region = self.region(*id).ok_or("terrain region is not resident")?;
            if deltas.iter().any(|delta| region.heights.get(delta.index) != Some(&delta.expected)) {
                return Err("terrain height transaction conflicts with current heights");
            }
            if deltas.iter().any(|delta| !delta.replacement.is_finite() || !delta.expected.is_finite()) {
                return Err("invalid terrain height transaction");
            }
            let name = self.ids.get(id).ok_or("terrain region is not resident")?;
            if !self.fingerprints.contains_key(name) {
                return Err("terrain region fingerprint is not resident");
            }
        }
        let mut inverse = HeightTransaction { side: self.side, ..HeightTransaction::default() };
        let mut changed = Vec::new();
        inverse
            .regions
            .try_reserve_exact(transaction.regions.len())
            .map_err(|_| "terrain transaction allocation failed")?;
        changed.try_reserve_exact(transaction.regions.len()).map_err(|_| "terrain transaction allocation failed")?;
        for (id, deltas) in &transaction.regions {
            let mut reversed = Vec::new();
            reversed.try_reserve_exact(deltas.len()).map_err(|_| "terrain transaction allocation failed")?;
            for delta in deltas {
                if delta.replacement != delta.expected {
                    reversed.push(HeightDelta {
                        index: delta.index,
                        replacement: delta.expected,
                        expected: delta.replacement,
                    });
                }
            }
            if reversed.is_empty() {
                continue;
            }
            inverse.regions.push((*id, reversed));
            changed.push(*id);
        }
        if !changed.is_empty() && self.content_revision.checked_add(1).is_none() {
            return Err("terrain content revision exhausted");
        }
        for (id, deltas) in &transaction.regions {
            let region = self.region_mut(*id).expect("validated resident terrain transaction");
            for delta in deltas {
                if delta.replacement != delta.expected {
                    region.heights[delta.index] = delta.replacement;
                }
            }
        }
        for &id in &changed {
            self.refresh_fingerprint(id).expect("validated resident terrain transaction");
        }
        if !changed.is_empty() {
            self.advance_content_revision();
        }
        Ok((changed, inverse))
    }

    /// Calculate absolute heights for a radial brush. A brush requires all
    /// affected regions to be resident when its samples are applied.
    pub(crate) fn brush_samples(
        &self,
        center: (i64, i64),
        radius: u32,
        lift: f32,
    ) -> Result<Vec<(i64, i64, f32)>, &'static str> {
        self.brush_samples_with_falloff(center, radius, lift, BrushFalloff::Linear)
    }

    pub(crate) fn brush_samples_with_falloff(
        &self,
        center: (i64, i64),
        radius: u32,
        lift: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<(i64, i64, f32)>, &'static str> {
        if radius > 128 || !lift.is_finite() {
            return Err("invalid terrain brush");
        }
        if lift == 0. {
            return Ok(Vec::new());
        }
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(Self::brush_maximum_samples(radius)?)
            .map_err(|_| "terrain brush allocation failed")?;
        Self::visit_brush_footprint(center, radius, falloff, |x, z, weight| {
            let height = self.height_sample(x, z)? + lift * weight;
            if !height.is_finite() {
                return Err("invalid terrain height");
            }
            samples.push((x, z, height));
            Ok(())
        })?;
        Ok(samples)
    }

    fn brush_maximum_samples(radius: u32) -> Result<usize, &'static str> {
        if radius > 128 {
            return Err("invalid terrain brush");
        }
        let radius = i64::from(radius);
        let radius_squared = radius * radius;
        let mut samples = 0usize;
        for dz in -radius..=radius {
            let remaining = radius_squared - dz * dz;
            let mut row_radius = (remaining as f64).sqrt() as i64;
            while (row_radius + 1) * (row_radius + 1) <= remaining {
                row_radius += 1;
            }
            while row_radius * row_radius > remaining {
                row_radius -= 1;
            }
            samples = samples
                .checked_add(usize::try_from(row_radius * 2 + 1).map_err(|_| "terrain brush allocation failed")?)
                .ok_or("terrain brush allocation failed")?;
        }
        Ok(samples)
    }

    /// Visit circular brush coordinates and weights without a footprint buffer.
    fn visit_brush_footprint(
        center: (i64, i64),
        radius: u32,
        falloff: BrushFalloff,
        mut visit: impl FnMut(i64, i64, f32) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if radius > 128 {
            return Err("invalid terrain brush");
        }
        let radius = i64::from(radius);
        let radius_squared = radius * radius;
        for dz in -radius..=radius {
            let remaining = radius_squared - dz * dz;
            let mut row_radius = (remaining as f64).sqrt() as i64;
            while (row_radius + 1) * (row_radius + 1) <= remaining {
                row_radius += 1;
            }
            while row_radius * row_radius > remaining {
                row_radius -= 1;
            }
            for dx in -row_radius..=row_radius {
                let distance = ((dx * dx + dz * dz) as f32).sqrt();
                let x = center.0.checked_add(dx).ok_or("terrain coordinate out of range")?;
                let z = center.1.checked_add(dz).ok_or("terrain coordinate out of range")?;
                visit(x, z, falloff.weight(distance, radius as u32))?;
            }
        }
        Ok(())
    }

    fn height_sample(&self, x: i64, z: i64) -> Result<f32, &'static str> {
        let span = i64::from(self.side - 1);
        let rx = i32::try_from(x.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
        let rz = i32::try_from(z.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
        let region =
            self.region(RegionId(gv_terrain::IVec2Compat { x: rx, y: rz })).ok_or("terrain region is not resident")?;
        Ok(region.heights[z.rem_euclid(span) as usize * self.side as usize + x.rem_euclid(span) as usize])
    }

    /// Calculate a smoothing stroke using the four neighboring samples.
    /// All neighbors must be resident. Values are read before any edit is applied.
    pub(crate) fn smooth_samples(
        &self,
        center: (i64, i64),
        radius: u32,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<(i64, i64, f32)>, &'static str> {
        if !strength.is_finite() || !(0. ..=1.).contains(&strength) {
            return Err("invalid smooth brush");
        }
        if strength == 0. {
            return Ok(Vec::new());
        }
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(Self::brush_maximum_samples(radius)?)
            .map_err(|_| "terrain brush allocation failed")?;
        Self::visit_brush_footprint(center, radius, falloff, |x, z, radial_weight| {
            let left = x.checked_sub(1).ok_or("terrain coordinate out of range")?;
            let right = x.checked_add(1).ok_or("terrain coordinate out of range")?;
            let down = z.checked_sub(1).ok_or("terrain coordinate out of range")?;
            let up = z.checked_add(1).ok_or("terrain coordinate out of range")?;
            let average = self.height_sample(left, z)? * 0.25
                + self.height_sample(right, z)? * 0.25
                + self.height_sample(x, down)? * 0.25
                + self.height_sample(x, up)? * 0.25;
            let weight = radial_weight * strength;
            let height = self.height_sample(x, z)? * (1. - weight) + average * weight;
            if !height.is_finite() {
                return Err("invalid terrain height");
            }
            samples.push((x, z, height));
            Ok(())
        })?;
        Ok(samples)
    }

    /// Smooth a resident circular area toward its neighboring heights.
    pub fn smooth_brush(
        &mut self,
        center: (i64, i64),
        radius: u32,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.smooth_samples(center, radius, strength, falloff)?;
        self.set_height_samples(&samples)
    }

    /// Paint a material layer using a radial brush.
    pub fn paint_layer(
        &mut self,
        center: (i64, i64),
        radius: u32,
        layer: usize,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.paint_samples(center, radius, layer, strength, falloff)?;
        self.set_control_samples(&samples)
    }

    /// Calculate a material paint stroke. The selected layer is 0 through 3.
    pub(crate) fn paint_samples(
        &self,
        center: (i64, i64),
        radius: u32,
        layer: usize,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<TerrainControlSample>, &'static str> {
        if layer >= 4 || !strength.is_finite() || !(0. ..=1.).contains(&strength) {
            return Err("invalid terrain paint brush");
        }
        if strength == 0. {
            return Ok(Vec::new());
        }
        let span = i64::from(self.side - 1);
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(Self::brush_maximum_samples(radius)?)
            .map_err(|_| "terrain brush allocation failed")?;
        Self::visit_brush_footprint(center, radius, falloff, |x, z, radial_weight| {
            let rx = i32::try_from(x.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let rz = i32::try_from(z.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let region = self
                .region(RegionId(gv_terrain::IVec2Compat { x: rx, y: rz }))
                .ok_or("terrain region is not resident")?;
            let index = z.rem_euclid(span) as usize * self.side as usize + x.rem_euclid(span) as usize;
            let weight = strength * radial_weight;
            samples.push((x, z, blend_layer(region.control[index], layer, weight)));
            Ok(())
        })?;
        Ok(samples)
    }

    /// Calculate a flatten stroke toward a world height. Strength is in [0, 1].
    pub(crate) fn flatten_samples(
        &self,
        center: (i64, i64),
        radius: u32,
        target: f32,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<(i64, i64, f32)>, &'static str> {
        if !target.is_finite() || !strength.is_finite() || !(0. ..=1.).contains(&strength) {
            return Err("invalid flatten brush");
        }
        if strength == 0. {
            return Ok(Vec::new());
        }
        let span = i64::from(self.side - 1);
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(Self::brush_maximum_samples(radius)?)
            .map_err(|_| "terrain brush allocation failed")?;
        Self::visit_brush_footprint(center, radius, falloff, |x, z, radial_weight| {
            let rx = i32::try_from(x.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let rz = i32::try_from(z.div_euclid(span)).map_err(|_| "terrain coordinate out of range")?;
            let region = self
                .region(RegionId(gv_terrain::IVec2Compat { x: rx, y: rz }))
                .ok_or("terrain region is not resident")?;
            let index = z.rem_euclid(span) as usize * self.side as usize + x.rem_euclid(span) as usize;
            let old = region.heights[index];
            let weight = radial_weight * strength;
            let height = old * (1. - weight) + target * weight;
            if !height.is_finite() {
                return Err("invalid terrain height");
            }
            samples.push((x, z, height));
            Ok(())
        })?;
        Ok(samples)
    }

    /// Flatten a resident circular area toward the target height.
    pub fn flatten_brush(
        &mut self,
        center: (i64, i64),
        radius: u32,
        target: f32,
        strength: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.flatten_samples(center, radius, target, strength, falloff)?;
        self.set_height_samples(&samples)
    }

    /// Raise or lower a circular brush using the selected falloff.
    pub fn sculpt_with_falloff(
        &mut self,
        center: (i64, i64),
        radius: u32,
        lift: f32,
        falloff: BrushFalloff,
    ) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.brush_samples_with_falloff(center, radius, lift, falloff)?;
        self.set_height_samples(&samples)
    }

    /// Raise or lower a circular brush with linear radial falloff.
    pub fn sculpt_brush(&mut self, center: (i64, i64), radius: u32, lift: f32) -> Result<Vec<RegionId>, &'static str> {
        let samples = self.brush_samples(center, radius, lift)?;
        self.set_height_samples(&samples)
    }

    pub fn side(&self) -> u32 {
        self.side
    }

    /// Raycast against activated partition terrain. Unloaded regions and holes
    /// are skipped. Distance is measured along the normalized direction.
    pub fn raycast(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
    ) -> Option<crate::terrain_raycast::TerrainHit> {
        crate::terrain_raycast::raycast_resident_terrain(self.side, origin, direction, max_distance, |id| {
            self.region(id)
        })
    }

    /// Check that the horizontal segment crosses only resident, non-hole cells.
    /// Both neighbors are checked at crossed corners. Invalid or over-budget
    /// segments return false.
    pub fn segment_resident(&self, from: DVec3, to: DVec3) -> bool {
        crate::terrain_raycast::terrain_segment_resident(from, to, |x, z| self.height_at(x, z))
    }

    /// Sample the resident terrain triangle at world XZ, using unit-spaced
    /// vertices and the same diagonal as the partition terrain mesh.
    /// Missing regions, holes and invalid coordinates return None.
    pub fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        self.triangle_at(x, z).map(|(height, _, _)| height)
    }

    /// Return normalized material weights at a resident world-space point.
    pub fn material_at(&self, x: f64, z: f64) -> Option<[f32; 4]> {
        let id = gv_terrain::region_at(x, z, self.side)?;
        let span = f64::from(self.side - 1);
        gv_terrain::surface::material_weights(
            self.region(id)?,
            x - f64::from(id.0.x) * span,
            z - f64::from(id.0.y) * span,
        )
    }

    /// Return height and the upward unit normal of the resident mesh triangle.
    /// The diagonal belongs to the triangle on the positive Z side.
    pub fn surface_at(&self, x: f64, z: f64) -> Option<(f64, DVec3)> {
        let (height, dx, dz) = self.triangle_at(x, z)?;
        let normal = DVec3::new(-dx, 1., -dz).normalize();
        normal.is_finite().then_some((height, normal))
    }

    /// Generate deterministic instances over a resident region using its
    /// triangle slopes. Load neighboring regions for consistent edge spacing.
    pub fn scatter_region(
        &self,
        id: RegionId,
        config: gv_terrain::scatter::ScatterConfig,
        rules: gv_terrain::scatter::ScatterRules,
        variants: u32,
        mask: impl Fn(f64, f64) -> f64,
    ) -> Option<Vec<gv_terrain::scatter::Instance>> {
        self.region(id)?;
        let span = f64::from(self.side - 1);
        let min = [f64::from(id.0.x) * span, f64::from(id.0.y) * span];
        gv_terrain::scatter::scatter_with_rules(config, rules, min, [min[0] + span, min[1] + span], variants, |x, z| {
            self.triangle_at(x, z).map_or(
                gv_terrain::scatter::Surface { height: 0., normal_y: 0., mask: 0. },
                |(height, dx, dz)| gv_terrain::scatter::Surface {
                    height,
                    normal_y: 1. / (1. + dx * dx + dz * dz).sqrt(),
                    mask: mask(x, z),
                },
            )
        })
    }

    /// Scatter using a world-space density map shared across region boundaries.
    pub fn scatter_density_region(
        &self,
        id: RegionId,
        config: gv_terrain::scatter::ScatterConfig,
        rules: gv_terrain::scatter::ScatterRules,
        variants: u32,
        density: &gv_terrain::density_map::DensityMap,
    ) -> Option<Vec<gv_terrain::scatter::Instance>> {
        self.scatter_region(id, config, rules, variants, |x, z| density.sample(glam::DVec2::new(x, z)))
    }

    /// Apply shared density and exclusion rules to vegetation candidates.
    pub fn scatter_filtered_region(
        &self,
        id: RegionId,
        config: gv_terrain::scatter::ScatterConfig,
        rules: gv_terrain::scatter::ScatterRules,
        variants: u32,
        density: &gv_terrain::density_map::DensityMap,
        exclusions: &[gv_terrain::vegetation_exclusion::Exclusion],
    ) -> Option<Vec<gv_terrain::scatter::Instance>> {
        self.scatter_region(id, config, rules, variants, |x, z| {
            let point = glam::DVec2::new(x, z);
            density.sample(point) * gv_terrain::vegetation_exclusion::multiplier(exclusions, point)
        })
    }

    /// Recreate placement from a persisted scatter profile.
    pub fn scatter_profile_region(
        &self,
        id: RegionId,
        profile: gv_terrain::scatter_profile::ScatterProfile,
        density: &gv_terrain::density_map::DensityMap,
        exclusions: &[gv_terrain::vegetation_exclusion::Exclusion],
    ) -> Option<Vec<gv_terrain::scatter::Instance>> {
        self.scatter_filtered_region(id, profile.config, profile.rules, profile.variants, density, exclusions)
    }

    /// Apply terrain material affinity to the shared vegetation candidate mask.
    pub fn scatter_biome_region(
        &self,
        id: RegionId,
        config: gv_terrain::scatter::ScatterConfig,
        rules: gv_terrain::scatter::ScatterRules,
        variants: u32,
        biome: gv_terrain::biome::BiomeRule,
        mask: impl Fn(f64, f64) -> f64,
    ) -> Option<Vec<gv_terrain::scatter::Instance>> {
        self.scatter_region(id, config, rules, variants, |x, z| {
            let affinity = self.material_at(x, z).map_or(0., |weights| biome.density(weights));
            affinity * mask(x, z)
        })
    }

    fn triangle_at(&self, x: f64, z: f64) -> Option<(f64, f64, f64)> {
        let id = gv_terrain::region_at(x, z, self.side)?;
        let region = self.region(id)?;
        let span = f64::from(self.side - 1);
        let local_x = x - f64::from(id.0.x) * span;
        let local_z = z - f64::from(id.0.y) * span;
        let sample = gv_terrain::surface::sample(region, local_x, local_z)?;
        Some((sample.height, sample.dx, sample.dz))
    }

    pub fn regions(&self) -> impl Iterator<Item = &TerrainRegion> {
        self.active.values()
    }

    /// Iterate resident regions and their cached content signatures together.
    pub fn regions_with_fingerprints(&self) -> impl Iterator<Item = (&TerrainRegion, u64)> {
        self.active
            .iter()
            .filter_map(|(name, region)| self.fingerprints.get(name).copied().map(|fingerprint| (region, fingerprint)))
    }

    /// Cached content signature of a resident region.
    pub fn region_fingerprint(&self, id: RegionId) -> Option<u64> {
        self.fingerprints.get(self.ids.get(&id)?).copied()
    }

    /// Content signature for immutable resident regions. Computing it visits
    /// region names and cached hashes, avoiding a scan of all height samples.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        for (name, fingerprint) in &self.fingerprints {
            name.hash(&mut hash);
            fingerprint.hash(&mut hash);
        }
        hash.finish()
    }

    /// Decode at most `budget` new regions. Releases do not consume the budget.
    fn bind_stream(&mut self, id: u64) -> Option<TerrainChanges> {
        if self.stream_id == Some(id) {
            return Some(TerrainChanges::default());
        }
        let mut released = Vec::new();
        released.try_reserve_exact(self.ids.len()).ok()?;
        released.extend(self.ids.keys().copied());
        self.clear();
        self.stream_id = Some(id);
        self.residency_revision = None;
        Some(TerrainChanges { released, ..Default::default() })
    }

    /// Non-terrain assets are ignored. Invalid or conflicting payloads are
    /// suppressed until released or explicitly retried.
    pub fn sync(&mut self, stream: &PartitionStream, budget: usize) -> TerrainChanges {
        let resident_count = stream.resident_asset_count();
        let switching_stream = self.stream_id.is_some_and(|id| id != stream.id());
        let residency_revision = stream.residency_revision();
        let residency_changed = switching_stream || self.residency_revision != Some(residency_revision);
        let mut removed = Vec::new();
        if residency_changed && removed.try_reserve_exact(self.active.len()).is_err() {
            return TerrainChanges::default();
        }
        if residency_changed && !switching_stream {
            for name in self.active.keys().filter(|name| stream.asset(name).is_none()) {
                let Some(copy) = try_clone_asset_name(name) else { return TerrainChanges::default() };
                removed.push(copy);
            }
        }
        let Some(mut changes) = self.bind_stream(stream.id()) else { return TerrainChanges::default() };
        if changes.released.try_reserve(removed.len()).is_err() {
            return changes;
        }
        for name in removed {
            if let Some(region) = self.active.remove(&name) {
                self.ids.remove(&region.id);
                self.fingerprints.remove(&name);
                self.advance_content_revision();
                changes.released.push(region.id);
            }
        }
        if residency_changed {
            self.rejected.retain(|name| stream.asset(name).is_some());
            self.residency_revision = Some(residency_revision);
        }
        let processing_capacity = budget.min(resident_count);
        if changes.activated.try_reserve(processing_capacity).is_err()
            || changes.rejected.try_reserve(processing_capacity).is_err()
            || self.rejected.try_reserve(processing_capacity).is_err()
            || self.ids.try_reserve(processing_capacity).is_err()
        {
            return changes;
        }
        let mut attempted = 0;
        for (name, bytes) in stream.assets() {
            if attempted >= budget {
                break;
            }
            if !(bytes.starts_with(b"GVT1") || bytes.starts_with(b"GVZ1"))
                || self.active.contains_key(name)
                || self.rejected.contains(name)
            {
                continue;
            }
            attempted += 1;
            let count = (self.side as usize).pow(2);
            let region = region_codec::decode(bytes, count)
                .filter(|r| r.resolution == UVec2::splat(self.side) && !self.ids.contains_key(&r.id));
            if let Some(region) = region {
                if let Some(fingerprint) = terrain_fingerprint(&region) {
                    let Some(fingerprint_name) = try_clone_asset_name(name) else { return changes };
                    let Some(id_name) = try_clone_asset_name(name) else { return changes };
                    let Some(active_name) = try_clone_asset_name(name) else { return changes };
                    self.fingerprints.insert(fingerprint_name, fingerprint);
                    changes.activated.push(region.id);
                    self.ids.insert(region.id, id_name);
                    self.active.insert(active_name, region);
                    self.advance_content_revision();
                } else {
                    let Some(rejected_name) = try_clone_asset_name(name) else { return changes };
                    let Some(change_name) = try_clone_asset_name(name) else { return changes };
                    self.rejected.insert(rejected_name);
                    changes.rejected.push(change_name);
                    continue;
                }
            } else {
                let Some(rejected_name) = try_clone_asset_name(name) else { return changes };
                let Some(change_name) = try_clone_asset_name(name) else { return changes };
                self.rejected.insert(rejected_name);
                changes.rejected.push(change_name);
            }
        }
        changes
    }

    pub fn retry_rejected(&mut self) {
        self.rejected.clear();
    }

    pub fn clear(&mut self) {
        if !self.active.is_empty() {
            self.advance_content_revision();
        }
        self.stream_id = None;
        self.residency_revision = None;
        self.active.clear();
        self.ids.clear();
        self.fingerprints.clear();
        self.rejected.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{Cell, CellManifest, WorldPartition};
    use glam::DVec2;
    use gv_terrain::IVec2Compat;
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    fn insert_resident_region(terrain: &mut PartitionTerrain, name: &str, region: TerrainRegion) {
        let fingerprint = terrain_fingerprint(&region).expect("test region should have a valid fingerprint");
        terrain.ids.insert(region.id, name.to_owned());
        terrain.fingerprints.insert(name.to_owned(), fingerprint);
        terrain.active.insert(name.to_owned(), region);
    }

    #[cfg(feature = "physics")]
    #[test]
    fn physics_snapshot_changes_are_sorted_by_region_coordinates() {
        let current = HashMap::from([((1, 0), 1), ((-1, 0), 2), ((0, -2), 3)]);
        let known = HashSet::from([(2, 3), (-1, 1)]);
        let (loaded, unloaded) = snapshot_changes(&current, None, &known).unwrap();
        assert_eq!(
            loaded,
            vec![
                RegionId(IVec2Compat { x: -1, y: 0 }),
                RegionId(IVec2Compat { x: 0, y: -2 }),
                RegionId(IVec2Compat { x: 1, y: 0 }),
            ]
        );
        assert_eq!(unloaded, vec![RegionId(IVec2Compat { x: -1, y: 1 }), RegionId(IVec2Compat { x: 2, y: 3 })]);
    }

    #[test]
    fn region_payload_memory_counts_retained_vector_capacities() {
        let id = RegionId(IVec2Compat { x: 1, y: -2 });
        let mut region = TerrainRegion::new(id, UVec2::splat(5));
        region.heights.reserve(32);
        region.control.reserve(16);
        let expected = gv_terrain::memory::region_memory(&region).unwrap().total().unwrap();
        let mut terrain = PartitionTerrain::new(5).unwrap();
        terrain.active.insert("resident".into(), region);
        assert_eq!(terrain.region_payload_capacity_bytes(), expected);
    }

    #[test]
    fn switching_streams_releases_edited_terrain_and_fingerprints() {
        let id = RegionId(IVec2Compat { x: 1, y: 2 });
        let mut terrain = PartitionTerrain::new(5).unwrap();
        terrain.bind_stream(1).unwrap();
        terrain.ids.insert(id, "tile".into());
        terrain.active.insert("tile".into(), TerrainRegion::new(id, UVec2::splat(5)));
        terrain.fingerprints.insert("tile".into(), 42);
        assert!(terrain.bind_stream(1).unwrap().released.is_empty());
        assert!(terrain.region(id).is_some());
        assert_eq!(terrain.bind_stream(2).unwrap().released, vec![id]);
        assert!(terrain.region(id).is_none());
        assert!(terrain.fingerprints.is_empty());
    }

    #[cfg(feature = "async-collision")]
    #[test]
    fn history_journal_preserves_both_branches_and_limits() {
        use crate::terrain_history::TerrainHistory;
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut terrain = PartitionTerrain::new(5).unwrap();
        insert_resident_region(&mut terrain, "tile", TerrainRegion::new(id, UVec2::splat(5)));
        let (_, first) = terrain.height_transaction(&[(1, 1, 1.)]).unwrap();
        let (_, second) = terrain.height_transaction(&[(2, 1, 2.)]).unwrap();
        let (_, redo) = terrain.swap_height_transaction(&second).unwrap();
        let bytes = {
            // Build both branches through the journal format using valid edits.
            let mut history = TerrainHistory::new(4, 4).unwrap();
            history.record(first).unwrap();
            history.encode().unwrap()
        };
        let mut bytes = bytes;
        bytes[12..16].copy_from_slice(&1u32.to_le_bytes());
        let redo_bytes = redo.encode().unwrap();
        bytes.extend_from_slice(&(redo_bytes.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&redo_bytes);
        let restored = TerrainHistory::decode(&bytes, 5, 4, 4).unwrap();
        assert_eq!(restored.depths(), (1, 1));
        assert_eq!(restored.sample_count(), 2);
        assert_eq!(restored.encode().unwrap(), bytes);
        assert!(TerrainHistory::decode(&bytes, 5, 1, 4).is_none());
        assert!(TerrainHistory::decode(&bytes, 5, 4, 1).is_none());
        assert!(TerrainHistory::decode(&bytes, 4, 4, 4).is_none());
        assert!(TerrainHistory::decode(&bytes[..bytes.len() - 1], 5, 4, 4).is_none());
    }

    #[cfg(feature = "async-collision")]
    #[test]
    fn oversized_applied_edits_clear_stale_history() {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut terrain = PartitionTerrain::new(5).unwrap();
        insert_resident_region(&mut terrain, "tile", TerrainRegion::new(id, UVec2::splat(5)));
        let mut history = crate::terrain_history::TerrainHistory::new(1, 4).unwrap();
        let (_, first) = terrain.height_transaction(&[(1, 1, 1.)]).unwrap();
        assert!(history.record_applied(first));
        let (_, large) = terrain.height_transaction(&[(1, 1, 2.), (2, 1, 2.)]).unwrap();
        assert!(!history.record_applied(large));
        assert_eq!(history.depths(), (0, 0));
        assert_eq!(history.sample_count(), 0);
        assert_eq!(terrain.region(id).unwrap().heights[6], 2.);
    }

    #[test]
    fn height_journal_roundtrips_and_rejects_corruption() {
        let id = RegionId(IVec2Compat { x: -1, y: 2 });
        let mut terrain = PartitionTerrain::new(5).unwrap();
        insert_resident_region(&mut terrain, "tile", TerrainRegion::new(id, UVec2::splat(5)));
        let (_, edit) = terrain.height_transaction(&[(-3, 9, 2.), (-2, 9, 4.)]).unwrap();
        let bytes = edit.encode().unwrap();
        assert!(HeightTransaction::decode(&bytes, 5, 1).is_none());
        assert!(HeightTransaction::decode(&bytes, 1, 10).is_none());
        assert!(HeightTransaction::decode(&bytes, 4, 10).is_none());
        let mut wrong_size = PartitionTerrain::new(4).unwrap();
        assert!(wrong_size.swap_height_transaction(&edit).is_err());
        assert!(HeightTransaction::decode(&bytes[..bytes.len() - 1], 5, 10).is_none());
        let mut corrupt = bytes.clone();
        corrupt[32..36].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(HeightTransaction::decode(&corrupt, 5, 10).is_none());
        let decoded = HeightTransaction::decode(&bytes, 5, 10).unwrap();
        assert_eq!(decoded.encode().unwrap(), bytes);
        let (_, redo) = terrain.swap_height_transaction(&decoded).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights[6], 0.);
        terrain.swap_height_transaction(&redo).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights[6], 2.);
    }

    #[test]
    fn merged_height_transactions_validate_continuity_and_roundtrip() {
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut terrain = PartitionTerrain::new(5).unwrap();
        insert_resident_region(&mut terrain, "tile", TerrainRegion::new(id, UVec2::splat(5)));
        let (_, first) = terrain.height_transaction(&[(1, 1, 2.)]).unwrap();
        let (_, second) = terrain.height_transaction(&[(1, 1, 4.), (2, 1, 3.)]).unwrap();
        assert!(HeightTransaction::merge([&second, &first]).is_err());
        let merged = HeightTransaction::merge([&first, &second]).unwrap();
        assert_eq!(merged.sample_count(), 2);
        let (_, redo) = terrain.swap_height_transaction(&merged).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights[6], 0.);
        terrain.swap_height_transaction(&redo).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights[6], 4.);
        let (_, back) = terrain.height_transaction(&[(1, 1, 0.), (2, 1, 0.)]).unwrap();
        assert!(HeightTransaction::merge([&first, &second, &back]).unwrap().is_empty());
    }

    #[test]
    fn erosion_is_undoable_without_neighbor_regions() {
        let id = RegionId(IVec2Compat { x: -1, y: 2 });
        let mut region = TerrainRegion::new(id, UVec2::splat(5));
        region.heights[12] = 8.;
        let mut terrain = PartitionTerrain::new(5).unwrap();
        insert_resident_region(&mut terrain, "tile", region);
        let config = gv_terrain::erosion::Erosion { iterations: 2, talus: 0.5, rate: 0.2 };
        let (changed, undo) = terrain.erode_region(id, config).unwrap();
        assert_eq!(changed, vec![id]);
        assert!(terrain.region(id).unwrap().heights[12] < 8.);
        let (_, redo) = terrain.swap_height_transaction(&undo).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights[12], 8.);
        terrain.swap_height_transaction(&redo).unwrap();
        assert!(terrain.region(id).unwrap().heights[12] < 8.);
    }

    #[test]
    fn heightfield_import_updates_shared_neighbors_atomically() {
        use gv_terrain::heightfield::HeightField;
        let mut terrain = PartitionTerrain::new(3).unwrap();
        for z in -1..=1 {
            for x in -1..=1 {
                let id = RegionId(IVec2Compat { x, y: z });
                let name = format!("{x},{z}");
                terrain.ids.insert(id, name.clone());
                terrain.active.insert(name, TerrainRegion::new(id, UVec2::splat(3)));
            }
        }
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let field = HeightField::new(UVec2::splat(3), vec![4.; 9]).unwrap();
        assert_eq!(terrain.import_heightfield(id, &field).unwrap().len(), 9);
        assert_eq!(terrain.export_heightfield(id).unwrap(), field);
        let edge = RegionId(IVec2Compat { x: 1, y: 1 });
        assert!(terrain.import_heightfield(edge, &field).is_err());
        assert_eq!(terrain.export_heightfield(id).unwrap(), field);
        let wrong = HeightField::new(UVec2::splat(2), vec![1.; 4]).unwrap();
        assert!(terrain.import_heightfield(id, &wrong).is_err());
    }

    #[test]
    fn brush_falloff_presets_have_expected_weights() {
        assert_eq!(BrushFalloff::Linear.weight(1., 1), 0.5);
        assert_eq!(BrushFalloff::Smooth.weight(0., 3), 1.);
        assert!(BrushFalloff::Smooth.weight(1., 1) < BrushFalloff::Linear.weight(1., 1) + 1e-6);
        assert_eq!(BrushFalloff::Constant.weight(2., 3), 1.);
        for layer in 0..4 {
            for step in 0..=100 {
                let weights = blend_layer([15, 30, 45, 165], layer, step as f32 / 100.);
                assert_eq!(weights.iter().map(|&v| u16::from(v)).sum::<u16>(), 255);
            }
        }
        assert_eq!(blend_layer([0; 4], 2, 1.), [0, 0, 255, 0]);
        assert!(BrushFalloff::Smooth.weight(3., 3) < BrushFalloff::Linear.weight(3., 3));
    }

    #[test]
    fn shared_height_edits_are_atomic_across_negative_boundaries() {
        use gv_terrain::IVec2Compat;
        let mut terrain = PartitionTerrain::new(3).unwrap();
        for (x, z) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
            let id = RegionId(IVec2Compat { x, y: z });
            let name = format!("{x},{z}");
            terrain.ids.insert(id, name.clone());
            terrain.active.insert(name, TerrainRegion::new(id, UVec2::splat(3)));
        }
        let changed = terrain.set_height_samples(&[(0, 0, 4.), (-1, -1, 2.), (0, 0, 5.)]).unwrap();
        assert_eq!(changed.len(), 4);
        for id in changed {
            let region = terrain.region(id).unwrap();
            let ix = if id.0.x == -1 { 2 } else { 0 };
            let iz = if id.0.y == -1 { 2 } else { 0 };
            assert_eq!(region.heights[iz * 3 + ix], 5.);
        }
        assert!(terrain.set_height_samples(&[(0, 0, 5.)]).unwrap().is_empty());
        let brush = terrain.sculpt_brush((0, 0), 1, 2.).unwrap();
        assert_eq!(brush.len(), 4);
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        assert_eq!(terrain.region(id).unwrap().heights[0], 7.);
        assert!(terrain.flatten_brush((0, 0), 0, 1., f32::NAN, BrushFalloff::Linear).is_err());
        assert_eq!(terrain.flatten_brush((0, 0), 0, 3., 0.5, BrushFalloff::Smooth).unwrap().len(), 4);
        assert_eq!(terrain.region(id).unwrap().heights[0], 5.);
        terrain.set_height_samples(&[(0, 0, 7.)]).unwrap();
        terrain.set_height_samples(&[(-1, -1, 20.)]).unwrap();
        assert_eq!(terrain.smooth_brush((-1, -1), 0, 1., BrushFalloff::Linear).unwrap().len(), 1);
        assert!(terrain.height_sample(-1, -1).unwrap() < 20.);
        assert!(terrain.smooth_brush((2, 2), 0, 1., BrushFalloff::Linear).is_err());
        assert!(terrain.sculpt_brush((0, 0), 129, 1.).is_err());
        assert!(terrain.sculpt_brush((2, 2), 1, 1.).is_err());
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let before = terrain.region(id).unwrap().heights.clone();
        assert!(terrain.set_height_samples(&[(1, 1, 9.), (3, 1, 8.)]).is_err());
        assert!(terrain.set_height_samples(&[(1, 1, f32::NAN)]).is_err());
        assert!(terrain.set_height_samples(&[(i64::MIN, 0, 1.)]).is_err());
        let (changed, undo) = terrain.height_transaction(&[(0, 0, 11.)]).unwrap();
        assert_eq!(changed.len(), 4);
        let (_, redo) = terrain.swap_height_transaction(&undo).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights, before);
        let (_, undo_again) = terrain.swap_height_transaction(&redo).unwrap();
        terrain.set_height_samples(&[(1, 1, 99.)]).unwrap();
        let (_, redo_after_unrelated) = terrain.swap_height_transaction(&undo_again).unwrap();
        assert_eq!(terrain.region(id).unwrap().heights[4], 99.);
        let (_, undo_again) = terrain.swap_height_transaction(&redo_after_unrelated).unwrap();
        terrain.set_height_samples(&[(0, 0, 12.)]).unwrap();
        let neighbor = RegionId(IVec2Compat { x: -1, y: -1 });
        let neighbor_before = terrain.region(neighbor).unwrap().heights.clone();
        assert!(terrain.swap_height_transaction(&undo_again).is_err());
        assert_eq!(terrain.region(id).unwrap().heights[0], 12.);
        assert_eq!(terrain.region(neighbor).unwrap().heights, neighbor_before);
        let holes = terrain.set_hole_cells(&[(-1, -1, true), (0, 0, true)]).unwrap();
        assert_eq!(holes.len(), 2);
        assert!(terrain.region(id).unwrap().holes[0]);
        assert!(terrain.set_hole_cells(&[(0, 0, false), (10, 10, true)]).is_err());
        assert!(terrain.region(id).unwrap().holes[0]);
        assert!(terrain.set_hole_cells(&[(0, 0, true)]).unwrap().is_empty());
        assert_eq!(terrain.set_control_samples(&[(0, 0, [0, 255, 0, 0])]).unwrap().len(), 4);
        assert!(terrain.set_control_samples(&[(0, 0, [255, 0, 0, 0]), (1, 1, [1, 2, 3, 4])]).is_err());
        assert_eq!(terrain.region(id).unwrap().control[0], [0, 255, 0, 0]);
    }

    #[cfg(feature = "physics")]
    #[test]
    fn streamed_terrain_capsule_respects_bodies_and_missing_regions() {
        use crate::navigation_agent::{FollowStatus, PathFollower};
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut terrain = PartitionTerrain::new(3).unwrap();
        terrain.ids.insert(id, "tile".into());
        terrain.active.insert("tile".into(), TerrainRegion::new(id, UVec2::splat(3)));
        let mut physics = gv_jolt::Physics::new().unwrap();
        let body = physics.add_box(glam::Vec3::new(1., 0.9, 0.5), glam::Vec3::splat(0.2), false).unwrap();
        let start = DVec3::new(0.25, 0.9, 0.5);
        let end = DVec3::new(1.75, 0.9, 0.5);
        let mut follower = PathFollower::default();
        follower.set_path(&[end]);
        assert_eq!(
            follower.advance_on_partition_terrain_with_capsule(
                &terrain,
                &physics,
                DVec3::ZERO,
                start,
                5.,
                1.,
                0.3,
                0.6,
                0.05,
                None
            ),
            Some((start, FollowStatus::Blocked))
        );
        assert!(physics.remove(body));
        assert_eq!(
            follower.advance_on_partition_terrain_with_capsule(
                &terrain,
                &physics,
                DVec3::ZERO,
                start,
                5.,
                1.,
                0.3,
                0.6,
                0.05,
                None
            ),
            Some((end, FollowStatus::Arrived))
        );
        follower.set_path(&[end]);
        terrain.clear();
        assert_eq!(
            follower.advance_on_partition_terrain_with_capsule(
                &terrain,
                &physics,
                DVec3::ZERO,
                start,
                5.,
                1.,
                0.3,
                0.6,
                0.05,
                None
            ),
            Some((start, FollowStatus::Blocked))
        );
    }

    #[test]
    fn waypoint_following_blocks_holes_and_unloaded_terrain() {
        use crate::navigation_agent::{FollowStatus, PathFollower};
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        region.holes[1] = true;
        let mut terrain = PartitionTerrain::new(3).unwrap();
        terrain.ids.insert(id, "tile".into());
        terrain.active.insert("tile".into(), region);
        let mut follower = PathFollower::default();
        let start = DVec3::new(0.25, 0., 0.25);
        let safe = DVec3::new(0.25, 0., 1.25);
        let blocked = DVec3::new(1.75, 0., 0.25);
        assert!(follower.set_path(&[safe, blocked]));
        assert_eq!(
            follower.advance_on_partition_terrain(&terrain, start, 10., 1., 0.1),
            Some((safe, FollowStatus::Blocked))
        );
        terrain.clear();
        assert_eq!(
            follower.advance_on_partition_terrain(&terrain, safe, 10., 1., 0.1),
            Some((safe, FollowStatus::Blocked))
        );
        assert!(follower.advance_on_partition_terrain(&terrain, safe, 10., 1., f64::NAN).is_none());
    }

    #[test]
    fn samples_mesh_triangles_and_rejects_holes_or_missing_regions() {
        let id = RegionId(IVec2Compat { x: -1, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(3));
        region.heights[0] = 0.;
        region.heights[1] = 4.;
        region.heights[3] = 8.;
        region.heights[4] = 12.;
        region.holes[1] = true;
        region.control[0] = [255, 0, 0, 0];
        region.control[3] = [0, 255, 0, 0];
        region.control[4] = [0, 0, 255, 0];
        let mut terrain = PartitionTerrain::new(3).unwrap();
        terrain.ids.insert(id, "tile".into());
        terrain.active.insert("tile".into(), region);
        assert_eq!(terrain.material_at(-1.75, 0.75), Some([0.25, 0.5, 0.25, 0.]));
        assert_eq!(terrain.material_at(-0.5, 0.5), None);
        assert_eq!(terrain.material_at(0., 0.), None);
        assert_eq!(terrain.height_at(-1.75, 0.75), Some(7.));
        assert_eq!(terrain.height_at(-1.25, 0.25), Some(5.));
        assert_eq!(terrain.height_at(-0.5, 0.5), None);
        assert_eq!(terrain.height_at(0., 0.), None);
        assert_eq!(terrain.height_at(f64::NAN, 0.), None);
        let hit = terrain.raycast(DVec3::new(-1.75, 20., 0.75), -DVec3::Y * 3., 20.).unwrap();
        assert!((hit.position.y - 7.).abs() < 1e-9);
        assert!((hit.distance - 13.).abs() < 1e-9);
        assert!(hit.normal.y > 0.);
        assert!(terrain.raycast(DVec3::new(-0.5, 20., 0.5), -DVec3::Y, 30.).is_none());
        assert!(terrain.raycast(DVec3::new(-1.75, 20., 0.75), -DVec3::Y, 12.).is_none());
        let a = DVec3::new(-1.75, 0., 0.25);
        let b = DVec3::new(-0.25, 0., 1.75);
        assert!(!terrain.segment_resident(a, b));
        assert!(!terrain.segment_resident(b, a));
        assert!(terrain.segment_resident(a, DVec3::new(-1.25, 0., 1.75)));
        assert!(!terrain.segment_resident(a, DVec3::splat(f64::NAN)));
        terrain.active.get_mut("tile").unwrap().heights[4] = 16.;
        let (_, normal_z) = terrain.surface_at(-1.75, 0.75).unwrap();
        let (_, normal_x) = terrain.surface_at(-1.25, 0.25).unwrap();
        assert!((normal_z - DVec3::new(-8., 1., -8.).normalize()).length() < 1e-12);
        assert!((normal_x - DVec3::new(-4., 1., -12.).normalize()).length() < 1e-12);
        assert!(terrain.surface_at(-0.5, 0.5).is_none());
        let config = gv_terrain::scatter::ScatterConfig {
            cell_size: 0.25,
            minimum_spacing: 0.25,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 1000,
            seed: 42,
        };
        let rules = gv_terrain::scatter::ScatterRules { minimum_normal_y: 0.01, ..Default::default() };
        let density =
            gv_terrain::density_map::DensityMap::new(glam::DVec2::new(-2., 0.), 2., UVec2::splat(2), vec![255; 4])
                .unwrap();
        let mapped = terrain.scatter_density_region(id, config, rules, 2, &density).unwrap();
        let points = terrain.scatter_region(id, config, rules, 2, |_, _| 1.).unwrap();
        let exclusion = gv_terrain::vegetation_exclusion::Exclusion::new(
            gv_terrain::vegetation_exclusion::Shape::Circle { center: glam::DVec2::new(-1., 1.), radius: 10. },
            0.,
        )
        .unwrap();
        assert!(terrain.scatter_filtered_region(id, config, rules, 2, &density, &[exclusion]).unwrap().is_empty());
        let profile = gv_terrain::scatter_profile::ScatterProfile { config, rules, variants: 2 };
        let restored = gv_terrain::scatter_profile::ScatterProfile::decode(&profile.encode().unwrap()).unwrap();
        let reproduced = terrain.scatter_profile_region(id, restored, &density, &[]).unwrap();
        assert_eq!(
            reproduced.iter().map(|p| p.position).collect::<Vec<_>>(),
            mapped.iter().map(|p| p.position).collect::<Vec<_>>()
        );
        let biome = gv_terrain::biome::BiomeRule::new([0., 0., 0., 1.], 0., 1.).unwrap();
        assert!(terrain.scatter_biome_region(id, config, rules, 2, biome, |_, _| 1.).unwrap().is_empty());
        assert_eq!(mapped.len(), points.len());
        assert!(!points.is_empty());
        assert!(points
            .iter()
            .all(|p| (terrain.height_at(p.position.x, p.position.z).unwrap() - p.position.y).abs() < 1e-6));
        assert!(terrain.scatter_region(id, config, rules, 2, |_, _| 0.).unwrap().is_empty());
    }

    #[test]
    fn activates_releases_and_rejects_duplicate_regions() {
        let path = std::env::temp_dir().join(format!(
            "gv-terrain-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let id = RegionId(IVec2Compat { x: -1, y: 2 });
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let compressed = region_codec::encode_compressed(&region).unwrap();
        let raw = region_codec::encode(&region).unwrap();
        let pack =
            gv_assets::stream_pack::encode(&BTreeMap::from([("a".to_owned(), compressed), ("b".to_owned(), raw)]))
                .unwrap();
        std::fs::write(&path, pack).unwrap();
        let a = Cell { x: 0, z: 0 };
        let b = Cell { x: 1, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![
                (a, CellManifest { assets: vec!["a".into()], ..Default::default() }),
                (b, CellManifest { assets: vec!["b".into()], ..Default::default() }),
            ],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 1024, 512).unwrap();
        let mut terrain = PartitionTerrain::new(3).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() < 2 && Instant::now() < deadline {
            stream.update(&[a, b], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stream.assets().count(), 2);
        let empty_fingerprint = terrain.fingerprint();
        let first = terrain.sync(&stream, 1);
        assert_eq!(first.activated, vec![id]);
        assert!(terrain.region(id).is_some());
        let signatures: Vec<_> = terrain.regions_with_fingerprints().map(|(region, hash)| (region.id, hash)).collect();
        assert_eq!(signatures, vec![(id, terrain.region_fingerprint(id).unwrap())]);
        let config = gv_terrain::scatter::ScatterConfig {
            cell_size: 0.25,
            minimum_spacing: 0.25,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 1000,
            seed: 42,
        };
        let mut vegetation = crate::vegetation::VegetationCache::new(config, Default::default(), 2);
        let stats = vegetation.update_partition(&terrain, &first, 0, None, |_, _| 1.);
        assert_eq!(stats.pending, 1);
        let stats = vegetation.update_partition(&terrain, &TerrainChanges::default(), 1, None, |_, _| 1.);
        assert_eq!(stats.rebuilt, 1);
        assert!(!vegetation.instances(id).unwrap().is_empty());
        assert!(vegetation.set_partition_exclusions(
            &terrain,
            vec![crate::vegetation::Exclusion { min: [-10., -10.], max: [10., 10.] }]
        ));
        vegetation.update_partition(&terrain, &TerrainChanges::default(), 1, None, |_, _| 1.);
        assert!(vegetation.instances(id).unwrap().is_empty());
        assert!(!vegetation.set_partition_exclusions(
            &terrain,
            vec![crate::vegetation::Exclusion { min: [f64::NAN, 0.], max: [1., 1.] }]
        ));
        assert!(vegetation.set_partition_exclusions(&terrain, vec![]));
        vegetation.update_partition(&terrain, &TerrainChanges::default(), 1, None, |_, _| 0.);
        assert!(vegetation.instances(id).unwrap().is_empty());
        vegetation.invalidate_partition(&terrain);
        vegetation.update_partition(&terrain, &TerrainChanges::default(), 1, None, |_, _| 1.);
        assert!(!vegetation.instances(id).unwrap().is_empty());
        assert_ne!(terrain.fingerprint(), empty_fingerprint);
        // Snapshot updates detect edits even without activation events.
        let stats = vegetation.update_partition_snapshot(&terrain, 1, None, |_, _| 1.);
        assert_eq!(stats.rebuilt, 1);
        let original = terrain.region(id).unwrap().heights[0];
        terrain.edit_region(id, |region| region.heights[0] = original + 1.).unwrap();
        let stats = vegetation.update_partition_snapshot(&terrain, 0, None, |_, _| 1.);
        assert!(stats.pending > 0);
        let stats = vegetation.update_partition_snapshot(&terrain, 1, None, |_, _| 1.);
        assert_eq!(stats.rebuilt, 1);
        terrain.edit_region(id, |region| region.heights[0] = original).unwrap();
        vegetation.update_partition_snapshot(&terrain, 1, None, |_, _| 1.);
        #[cfg(feature = "physics")]
        let mut async_bridge = crate::async_physics::AsyncWorldPhysics::new(glam::DVec3::ZERO, 1, 2).unwrap();
        #[cfg(feature = "physics")]
        let mut async_physics = gv_jolt::Physics::new().unwrap();
        #[cfg(feature = "physics")]
        {
            let mapping = |cell| Some(if cell == a { vec![id] } else { vec![] });
            let start = DVec2::new(0.5, 0.5);
            let end = DVec2::new(1.5, 0.5);
            assert_eq!(stream.segment_physics_ready(start, end, &async_bridge, mapping), Some(false));
            async_bridge.update_partition(&terrain, &mut async_physics, &first, 1, 0, None);
            while !async_bridge.region_ready(id) {
                assert!(Instant::now() < deadline);
                let stats =
                    async_bridge.update_partition(&terrain, &mut async_physics, &TerrainChanges::default(), 1, 2, None);
                assert_eq!(stats.failed, 0);
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(stream.segment_physics_ready(start, end, &async_bridge, mapping), Some(true));
        }
        #[cfg(feature = "physics")]
        let (mut bridge, mut physics) = {
            use crate::physics::WorldPhysics;
            use glam::{DVec3, Vec3};
            let mut bridge = WorldPhysics::new(DVec3::ZERO).unwrap();
            let mut physics = gv_jolt::Physics::new().unwrap();
            let paused = bridge.update_partition_with_time_budget(&terrain, &mut physics, &first, 1, Duration::ZERO);
            assert_eq!((paused.installed, paused.pending), (0, 1));
            assert_eq!(bridge.update_partition(&terrain, &mut physics, &TerrainChanges::default(), 1).installed, 1);
            assert!(physics.ray(Vec3::new(-1.5, 2., 4.5), -Vec3::Y * 4.).is_some());
            let pending = bridge.update_partition_snapshot(&terrain, &mut physics, 0);
            assert_eq!(pending.pending, 1);
            assert!(!bridge.region_ready(id));
            assert_eq!(bridge.update_partition_snapshot(&terrain, &mut physics, 1).installed, 1);
            let height = terrain.region(id).unwrap().heights[0];
            terrain.edit_region(id, |region| region.heights[0] = height + 1.).unwrap();
            assert_eq!(bridge.update_partition_snapshot(&terrain, &mut physics, 0).pending, 1);
            assert!(!bridge.region_ready(id));
            assert_eq!(bridge.update_partition_snapshot(&terrain, &mut physics, 1).installed, 1);
            terrain.edit_region(id, |region| region.heights[0] = height).unwrap();
            assert_eq!(bridge.update_partition_snapshot(&terrain, &mut physics, 1).installed, 1);
            assert_eq!(bridge.update_partition_snapshot(&terrain, &mut physics, 1).installed, 0);
            (bridge, physics)
        };
        let second = terrain.sync(&stream, 1);
        assert_eq!(second.rejected, vec!["b"]);
        assert!(terrain.sync(&stream, 1).rejected.is_empty());
        #[cfg(feature = "physics")]
        {
            // Switching from events to snapshots rebuilds the known colliders.
            async_bridge.update_partition_snapshot(&terrain, &mut async_physics, 0, 0, None);
            assert!(!async_bridge.region_ready(id));
            let deadline = Instant::now() + Duration::from_secs(5);
            while !async_bridge.region_ready(id) {
                assert!(Instant::now() < deadline);
                let stats = async_bridge.update_partition_snapshot(&terrain, &mut async_physics, 1, 2, None);
                assert_eq!(stats.failed, 0);
                std::thread::sleep(Duration::from_millis(1));
            }
            let height = terrain.region(id).unwrap().heights[0];
            terrain.edit_region(id, |region| region.heights[0] = height + 1.).unwrap();
            async_bridge.update_partition_snapshot(&terrain, &mut async_physics, 0, 0, None);
            assert!(!async_bridge.region_ready(id));
            while !async_bridge.region_ready(id) {
                assert!(Instant::now() < deadline);
                let stats = async_bridge.update_partition_snapshot(&terrain, &mut async_physics, 1, 2, None);
                assert_eq!(stats.failed, 0);
                std::thread::sleep(Duration::from_millis(1));
            }
            terrain.edit_region(id, |region| region.heights[0] = height).unwrap();
            async_bridge.update_partition_snapshot(&terrain, &mut async_physics, 0, 0, None);
            assert!(!async_bridge.region_ready(id));
            while !async_bridge.region_ready(id) {
                assert!(Instant::now() < deadline);
                let stats = async_bridge.update_partition_snapshot(&terrain, &mut async_physics, 1, 2, None);
                assert_eq!(stats.failed, 0);
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        stream.update(&[], 0, 0).unwrap();
        let released = terrain.sync(&stream, 0);
        assert_eq!(released.released, vec![id]);
        let vegetation_stats = vegetation.update_partition(&terrain, &released, 1, None, |_, _| 1.);
        assert_eq!(vegetation_stats.pending, 0);
        assert!(vegetation.instances(id).is_none());
        #[cfg(feature = "physics")]
        {
            async_bridge.update_partition(&terrain, &mut async_physics, &released, 0, 0, None);
            assert!(!async_bridge.region_ready(id));
            assert_eq!(
                stream.segment_physics_ready(DVec2::new(0.5, 0.5), DVec2::new(1.5, 0.5), &async_bridge, |cell| Some(
                    if cell == a { vec![id] } else { vec![] }
                ),),
                Some(false)
            );
            async_bridge.clear(&mut async_physics);
        }
        #[cfg(feature = "physics")]
        {
            use glam::Vec3;
            bridge.update_partition(&terrain, &mut physics, &released, 0);
            assert!(physics.ray(Vec3::new(-1.5, 2., 4.5), -Vec3::Y * 4.).is_none());
            bridge.clear(&mut physics);
        }
        assert!(terrain.region(id).is_none());
        assert_eq!(terrain.fingerprint(), empty_fingerprint);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
