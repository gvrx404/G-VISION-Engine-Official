//! Runtime coordination for streamed terrain regions.
#[cfg(feature = "physics")]
pub mod async_physics;
#[cfg(all(feature = "physics", feature = "navigation"))]
pub mod background;
#[cfg(feature = "physics")]
pub mod physics;
use glam::{DVec3, UVec2};
use gv_assets::async_pack::{AsyncPackLoader, Outcome, Ticket};
use gv_terrain::{
    deformation::{EditTransaction, HeightEdits},
    region_at, region_codec,
    streaming::{LoadTicket, RegionStreamer},
    RegionId, TerrainRegion,
};
use std::{collections::HashMap, path::PathBuf};

pub mod camera_bookmarks;
pub mod camera_prediction;
pub mod navigation_agent;
pub mod partition;
pub mod partition_collision;
pub mod partition_entities;
#[cfg(feature = "navigation")]
pub mod partition_navigation;
pub mod partition_stream;
pub mod partition_terrain;
pub mod partition_water;
pub mod terrain_raycast;
pub mod vegetation;
pub mod water_snapshot_store;

struct Resident {
    base: TerrainRegion,
    edited: Option<TerrainRegion>,
}

fn edited_region(base: &TerrainRegion, edits: &HeightEdits) -> Option<Option<TerrainRegion>> {
    if edits.is_empty() || !edits.intersects(base.id, base.resolution)? {
        return Some(None);
    }
    let mut edited = base.clone();
    edits.apply(&mut edited)?;
    Some(Some(edited))
}

#[derive(Default, Debug)]
pub struct WorldChanges {
    /// Requests accepted by the IO loader during this update, in priority order.
    pub submitted: Vec<RegionId>,
    pub loaded: Vec<RegionId>,
    pub unloaded: Vec<RegionId>,
    pub failed: Vec<RegionId>,
    /// Reasons corresponding to failed activations in this update.
    pub failure_details: Vec<(RegionId, StreamFailure)>,
}

impl WorldChanges {
    fn clear(&mut self) {
        self.submitted.clear();
        self.loaded.clear();
        self.unloaded.clear();
        self.failed.clear();
        self.failure_details.clear();
    }

    /// Heap capacity of the streaming event arrays, excluding allocator overhead.
    pub fn capacity_bytes(&self) -> usize {
        self.submitted
            .capacity()
            .saturating_add(self.loaded.capacity())
            .saturating_add(self.unloaded.capacity())
            .saturating_add(self.failed.capacity())
            .saturating_mul(std::mem::size_of::<RegionId>())
            .saturating_add(
                self.failure_details.capacity().saturating_mul(std::mem::size_of::<(RegionId, StreamFailure)>()),
            )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamFailure {
    Missing,
    Io(std::io::ErrorKind),
    InvalidRegion,
    EditApplication,
    Cancelled,
}

/// Current streaming resource counts. Pending includes cancelled IO awaiting completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingStats {
    pub resident: usize,
    pub pending: usize,
    pub retrying: usize,
}

pub struct WorldStream {
    side: u32,
    io: AsyncPackLoader,
    planner: RegionStreamer,
    ticket_scratch: Vec<LoadTicket>,
    cancelled_scratch: Vec<LoadTicket>,
    unload_scratch: Vec<RegionId>,
    pending: HashMap<Ticket, LoadTicket>,
    resident: HashMap<RegionId, Resident>,
    failures: HashMap<RegionId, (u32, u64)>,
    frame: u64,
    edits: HeightEdits,
    max_pending: usize,
    keep_radius: i64,
    last_center: Option<RegionId>,
    last_prediction: Option<RegionId>,
}

pub fn region_entry(id: RegionId) -> String {
    format!("t_{}_{}", id.0.x, id.0.y)
}

impl WorldStream {
    /// Regions use square, unit-spaced samples and share their border row.
    pub fn new(
        path: PathBuf,
        side: u32,
        load_radius: u32,
        keep_radius: u32,
        workers: usize,
        max_pending: usize,
    ) -> Option<Self> {
        if !(2..=1025).contains(&side) {
            return None;
        }
        Some(Self {
            side,
            io: AsyncPackLoader::new(path, workers, max_pending)?,
            planner: RegionStreamer::new(load_radius, keep_radius)?,
            ticket_scratch: Vec::new(),
            cancelled_scratch: Vec::new(),
            unload_scratch: Vec::new(),
            pending: HashMap::new(),
            resident: HashMap::new(),
            failures: HashMap::new(),
            frame: 0,
            edits: HeightEdits::default(),
            max_pending,
            keep_radius: i64::from(keep_radius),
            last_center: None,
            last_prediction: None,
        })
    }

    /// Limit both submissions and completed region activation per update.
    pub fn update(&mut self, camera: DVec3, submit_budget: usize, activate_budget: usize) -> Option<WorldChanges> {
        self.update_with_prefetch(camera, None, submit_budget, activate_budget)
    }

    /// Update into caller-owned event arrays, retaining their capacities.
    pub fn update_into(
        &mut self,
        camera: DVec3,
        submit_budget: usize,
        activate_budget: usize,
        changes: &mut WorldChanges,
    ) -> Option<()> {
        self.update_with_activation_budget_into(camera, None, submit_budget, activate_budget, None, changes)
    }

    /// Request the current region first, then predicted regions and nearby regions.
    /// Prefetch is confined to the camera keep radius.
    pub fn update_with_prefetch(
        &mut self,
        camera: DVec3,
        predicted: Option<DVec3>,
        submit_budget: usize,
        activate_budget: usize,
    ) -> Option<WorldChanges> {
        self.update_with_activation_budget(camera, predicted, submit_budget, activate_budget, None)
    }

    /// Request current and predicted regions while reusing caller-owned event arrays.
    pub fn update_with_prefetch_into(
        &mut self,
        camera: DVec3,
        predicted: Option<DVec3>,
        submit_budget: usize,
        activate_budget: usize,
        changes: &mut WorldChanges,
    ) -> Option<()> {
        self.update_with_activation_budget_into(camera, predicted, submit_budget, activate_budget, None, changes)
    }

    /// Limit activation by count and optionally elapsed time. The time limit is
    /// checked between regions, so a single decode may exceed it.
    pub fn update_with_activation_budget(
        &mut self,
        camera: DVec3,
        predicted: Option<DVec3>,
        submit_budget: usize,
        activate_budget: usize,
        activation_time: Option<std::time::Duration>,
    ) -> Option<WorldChanges> {
        let mut changes = WorldChanges::default();
        self.update_with_activation_budget_into(
            camera,
            predicted,
            submit_budget,
            activate_budget,
            activation_time,
            &mut changes,
        )?;
        Some(changes)
    }

    /// Update streaming into caller-owned output vectors, retaining their
    /// capacities across frames. The output is cleared before validation.
    pub fn update_with_activation_budget_into(
        &mut self,
        camera: DVec3,
        predicted: Option<DVec3>,
        submit_budget: usize,
        activate_budget: usize,
        activation_time: Option<std::time::Duration>,
        changes: &mut WorldChanges,
    ) -> Option<()> {
        changes.clear();
        if !camera.is_finite() {
            return None;
        }
        let center = region_at(camera.x, camera.z, self.side)?;
        let ahead = match predicted {
            Some(p) if p.is_finite() => Some(region_at(p.x, p.z, self.side)?),
            Some(_) => return None,
            None => None,
        };
        let radius = self.keep_radius;
        let center_changed = self.last_center != Some(center);
        if center_changed {
            self.failures.retain(|id, _| {
                (i64::from(id.0.x) - i64::from(center.0.x)).abs().max((i64::from(id.0.y) - i64::from(center.0.y)).abs())
                    <= radius
            });
        }
        self.frame = self.frame.saturating_add(1);
        for (&id, (_, deadline)) in &mut self.failures {
            if *deadline <= self.frame {
                self.planner.mark_unloaded(id);
                *deadline = u64::MAX;
            }
        }
        if center_changed {
            self.last_center = Some(center);
            self.planner.cancel_outside_into(center, &mut self.cancelled_scratch);
            // Keep pending entries until completion so cancelled IO still counts
            // against loader capacity. Match generations to protect newer attempts.
            for (&key, &ticket) in &self.pending {
                let coords = (ticket.region.0.x, ticket.region.0.y);
                let index =
                    self.cancelled_scratch.binary_search_by_key(&coords, |entry| (entry.region.0.x, entry.region.0.y));
                if index.ok().and_then(|index| self.cancelled_scratch.get(index)) == Some(&ticket) {
                    self.io.cancel(key);
                }
            }
            self.planner.unload_candidates_into(center, &mut self.unload_scratch);
            for &id in &self.unload_scratch {
                let was_resident = self.resident.remove(&id).is_some();
                self.failures.remove(&id);
                self.planner.mark_unloaded(id);
                if was_resident {
                    changes.unloaded.push(id);
                }
            }
        }
        if center_changed || self.last_prediction != ahead {
            self.last_prediction = ahead;
            for (&key, ticket) in &self.pending {
                if self.planner.is_pending(*ticket) {
                    self.io.reprioritize(key, self.planner.dispatch_rank(ticket.region, center, ahead));
                }
            }
        }
        let activation_start = std::time::Instant::now();
        for _ in 0..activate_budget {
            if activation_time.is_some_and(|budget| activation_start.elapsed() >= budget) {
                break;
            }
            let Some(done) = self.io.poll() else { break };
            let Some(ticket) = self.pending.remove(&done.ticket) else { continue };
            // An old read may finish after cancellation or a newer reservation.
            // Discard it before decoding potentially large terrain arrays.
            if !self.planner.is_pending(ticket) {
                continue;
            }
            if matches!(done.outcome, Outcome::Missing) {
                // Remember absent pack entries until they leave the keep radius.
                if self.planner.complete(ticket, true) {
                    changes.failed.push(ticket.region);
                    changes.failure_details.push((ticket.region, StreamFailure::Missing));
                }
                continue;
            }
            let (region, failure) = match done.outcome {
                Outcome::Loaded(bytes) => (
                    region_codec::decode(&bytes, (self.side as usize).pow(2))
                        .filter(|r| r.id == ticket.region && r.resolution == UVec2::splat(self.side)),
                    StreamFailure::InvalidRegion,
                ),
                Outcome::Failed(error) => (None, StreamFailure::Io(error.kind())),
                Outcome::Cancelled => (None, StreamFailure::Cancelled),
                Outcome::Missing => unreachable!(),
            };
            let Some(base) = region else {
                if self.planner.complete(ticket, true) {
                    self.defer_failure(ticket.region);
                    changes.failed.push(ticket.region);
                    changes.failure_details.push((ticket.region, failure));
                }
                continue;
            };
            let Some(edited) = edited_region(&base, &self.edits) else {
                if self.planner.complete(ticket, true) {
                    self.defer_failure(ticket.region);
                    changes.failed.push(ticket.region);
                    changes.failure_details.push((ticket.region, StreamFailure::EditApplication));
                }
                continue;
            };
            if self.planner.complete(ticket, true) {
                self.failures.remove(&ticket.region);
                self.resident.insert(ticket.region, Resident { base, edited });
                changes.loaded.push(ticket.region);
            }
        }
        let limit = 20usize.checked_add((self.side as usize).pow(2).checked_mul(9)?)?;
        // Cancelled reads still occupy loader slots until their completions are polled.
        let submit_budget = submit_budget.min(self.io.available_capacity());
        let mut tickets = std::mem::take(&mut self.ticket_scratch);
        let mut reserved = 0usize;
        if let Some(ahead) = ahead {
            if submit_budget > 0 {
                self.planner.reserve_center_into(center, self.max_pending, &mut tickets);
                reserved = reserved.saturating_add(tickets.len());
                self.submit_tickets(&tickets, center, Some(ahead), limit, changes);
            }
            self.planner.reserve_prefetch_into(
                center,
                ahead,
                submit_budget.saturating_sub(reserved),
                self.max_pending,
                &mut tickets,
            );
            reserved = reserved.saturating_add(tickets.len());
            self.submit_tickets(&tickets, center, Some(ahead), limit, changes);
        }
        self.planner.reserve_into(center, submit_budget.saturating_sub(reserved), self.max_pending, &mut tickets);
        self.submit_tickets(&tickets, center, ahead, limit, changes);
        self.ticket_scratch = tickets;
        Some(())
    }

    fn submit_tickets(
        &mut self,
        tickets: &[LoadTicket],
        center: RegionId,
        ahead: Option<RegionId>,
        limit: usize,
        changes: &mut WorldChanges,
    ) {
        for &ticket in tickets {
            let rank = self.planner.dispatch_rank(ticket.region, center, ahead);
            if let Some(key) = self.io.request_ranked(region_entry(ticket.region), limit, rank) {
                self.pending.insert(key, ticket);
                changes.submitted.push(ticket.region);
            } else {
                self.planner.complete(ticket, false);
            }
        }
    }

    fn defer_failure(&mut self, id: RegionId) {
        let (attempt, _) = self.failures.get(&id).copied().unwrap_or((0, 0));
        let attempt = attempt.saturating_add(1);
        let delay = 60u64.saturating_mul(1u64 << attempt.saturating_sub(1).min(6));
        self.failures.insert(id, (attempt, self.frame.saturating_add(delay)));
    }

    pub fn region(&self, id: RegionId) -> Option<&TerrainRegion> {
        self.resident.get(&id).map(|r| r.edited.as_ref().unwrap_or(&r.base))
    }
    /// Retry state for a failed region, as attempt count and earliest retry frame.
    /// Missing pack entries are tracked separately and have no retry schedule.
    pub fn retry_state(&self, id: RegionId) -> Option<(u32, u64)> {
        self.failures.get(&id).copied()
    }

    /// Current streaming frame used by retry deadlines.
    pub fn streaming_frame(&self) -> u64 {
        self.frame
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub fn stats(&self) -> StreamingStats {
        StreamingStats { resident: self.resident.len(), pending: self.pending.len(), retrying: self.failures.len() }
    }

    /// Retained capacity for ticket output and nearest-region candidate scratch.
    /// Excludes allocator overhead and the planner's resident/pending hash tables.
    pub fn update_scratch_capacity_bytes(&self) -> usize {
        self.ticket_scratch
            .capacity()
            .saturating_mul(std::mem::size_of::<LoadTicket>())
            .saturating_add(self.cancelled_scratch.capacity().saturating_mul(std::mem::size_of::<LoadTicket>()))
            .saturating_add(self.unload_scratch.capacity().saturating_mul(std::mem::size_of::<RegionId>()))
            .saturating_add(self.planner.scratch_capacity_bytes())
    }

    /// Allocated heap capacity of resident terrain arrays, including edited copies.
    /// Excludes allocator overhead, IO buffers, GPU resources and other world state.
    pub fn resident_terrain_bytes(&self) -> usize {
        fn array_bytes(region: &TerrainRegion) -> usize {
            region
                .heights
                .capacity()
                .saturating_mul(std::mem::size_of::<f32>())
                .saturating_add(region.control.capacity().saturating_mul(std::mem::size_of::<[u8; 4]>()))
                .saturating_add(region.holes.capacity().saturating_mul(std::mem::size_of::<bool>()))
        }
        self.resident.values().fold(0usize, |total, region| {
            total
                .saturating_add(array_bytes(&region.base))
                .saturating_add(region.edited.as_ref().map_or(0, array_bytes))
        })
    }

    pub fn encode_edits(&self) -> Option<Vec<u8>> {
        self.edits.encode()
    }

    /// Write edits through a temporary file in the destination directory.
    pub fn save_edits(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::{
            io::{self, Write},
            time::{SystemTime, UNIX_EPOCH},
        };
        let bytes = self.encode_edits().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "too many edits"))?;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(io::Error::other)?.as_nanos();
        let temp = path.with_extension(format!("{}.{}.tmp", std::process::id(), stamp));
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let result = (|| {
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        result
    }

    /// Load a bounded edit file and refresh resident regions. Undo records from
    /// before the load must be discarded.
    pub fn load_edits(&mut self, path: &std::path::Path, max_samples: usize) -> std::io::Result<Vec<RegionId>> {
        use std::io::{self, Read};
        let limit = max_samples
            .checked_mul(20)
            .and_then(|n| n.checked_add(12))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "edit limit overflow"))?;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.take((limit as u64).saturating_add(1)).read_to_end(&mut bytes)?;
        self.restore_edits(&bytes, max_samples)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid edit file"))
    }

    /// Replace edits from a saved payload. Existing undo records become invalid.
    pub fn restore_edits(&mut self, bytes: &[u8], max_samples: usize) -> Option<Vec<RegionId>> {
        let edits = HeightEdits::decode(bytes, max_samples)?;
        let mut staged = Vec::with_capacity(self.resident.len());
        for (&id, region) in &self.resident {
            let edited = edited_region(&region.base, &edits)?;
            staged.push((id, edited));
        }
        self.edits = edits;
        let mut changed = Vec::with_capacity(staged.len());
        for (id, edited) in staged {
            self.resident.get_mut(&id)?.edited = edited;
            changed.push(id);
        }
        changed.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        Some(changed)
    }

    /// Sample the same triangle diagonal used by terrain geometry. Holes and
    /// nonresident regions have no surface.
    #[inline]
    pub fn height(&self, x: f64, z: f64) -> Option<f64> {
        self.sample_triangle(x, z).map(|(height, _, _)| height)
    }

    /// Water depth over resident terrain. Dry points return zero; holes and
    /// unloaded terrain return no result.
    pub fn water_depth(&self, water: &gv_terrain::water::WaterSurface, x: f64, z: f64, seconds: f64) -> Option<f64> {
        let ground = self.height(x, z)?;
        let surface = water.sample(glam::DVec2::new(x, z), seconds)?;
        Some((surface.height - ground).max(0.))
    }

    /// Sample height and the upward component of the triangle normal.
    pub fn surface(&self, x: f64, z: f64) -> Option<gv_terrain::scatter::Surface> {
        let (height, dx, dz) = self.sample_triangle(x, z)?;
        Some(gv_terrain::scatter::Surface { height, normal_y: 1. / (1. + dx * dx + dz * dz).sqrt(), mask: 1. })
    }

    // Height-only queries share the triangle interpolation without computing a normal.
    #[inline]
    fn sample_triangle(&self, x: f64, z: f64) -> Option<(f64, f64, f64)> {
        let id = region_at(x, z, self.side)?;
        let region = self.region(id)?;
        let span = f64::from(self.side - 1);
        let lx = (x - f64::from(id.0.x) * span).clamp(0., span);
        let lz = (z - f64::from(id.0.y) * span).clamp(0., span);
        let ix = (lx.floor() as u32).min(self.side - 2);
        let iz = (lz.floor() as u32).min(self.side - 2);
        let i = (iz * self.side + ix) as usize;
        if region.holes[i] {
            return None;
        }
        let fx = lx - f64::from(ix);
        let fz = lz - f64::from(iz);
        let a = f64::from(region.heights[i]);
        let b = f64::from(region.heights[i + self.side as usize]);
        let c = f64::from(region.heights[i + self.side as usize + 1]);
        let d = f64::from(region.heights[i + 1]);
        Some(if fz >= fx {
            (a + (b - a) * fz + (c - b) * fx, c - b, b - a)
        } else {
            (a + (d - a) * fx + (c - d) * fz, d - a, c - d)
        })
    }

    /// Scatter within a resident region using world-space terrain and a caller
    /// supplied density mask. Load neighboring regions for consistent edge spacing.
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
            self.surface(x, z).map_or(gv_terrain::scatter::Surface { height: 0., normal_y: 0., mask: 0. }, |s| {
                gv_terrain::scatter::Surface { mask: mask(x, z), ..s }
            })
        })
    }

    /// Apply an edit and refresh affected resident regions from their base.
    /// Return the undo record and region IDs requiring render/physics refresh.
    pub fn brush(&mut self, center: (i64, i64), radius: u32, lift: f32) -> Option<(EditTransaction, Vec<RegionId>)> {
        let transaction = self.edits.brush(center, radius, lift)?;
        self.finish_edit(transaction)
    }

    /// Smooth resident samples using a snapshot of their 3×3 neighborhoods.
    /// Missing neighbors are ignored. Strength is in the range 0..=1.
    pub fn smooth_brush(
        &mut self,
        center: (i64, i64),
        radius: u32,
        strength: f32,
    ) -> Option<(EditTransaction, Vec<RegionId>)> {
        if radius > 128 || !strength.is_finite() || !(0. ..=1.).contains(&strength) {
            return None;
        }
        let r = i64::from(radius);
        let mut deltas = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let distance = ((dx * dx + dz * dz) as f64).sqrt();
                if distance > r as f64 {
                    continue;
                }
                let x = center.0.checked_add(dx)?;
                let z = center.1.checked_add(dz)?;
                let Some(height) = self.height(x as f64, z as f64) else {
                    continue;
                };
                let mut sum = 0.;
                let mut count = 0;
                for nz in -1..=1 {
                    for nx in -1..=1 {
                        if let Some(h) = self.height(x.checked_add(nx)? as f64, z.checked_add(nz)? as f64) {
                            sum += h;
                            count += 1;
                        }
                    }
                }
                if count == 0 {
                    continue;
                }
                let weight = f64::from(strength) * (1. - distance / (r as f64 + 1.));
                let delta = f64::from(self.edits.get(x, z)) + (sum / f64::from(count) - height) * weight;
                deltas.push(((x, z), delta as f32));
            }
        }
        let transaction = self.edits.set_deltas(&deltas)?;
        self.finish_edit(transaction)
    }

    /// Blend resident samples toward a world-space elevation with radial falloff.
    pub fn flatten_brush(
        &mut self,
        center: (i64, i64),
        radius: u32,
        target: f64,
        strength: f32,
    ) -> Option<(EditTransaction, Vec<RegionId>)> {
        if radius > 128 || !target.is_finite() || !strength.is_finite() || !(0. ..=1.).contains(&strength) {
            return None;
        }
        let r = i64::from(radius);
        let mut deltas = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let distance = ((dx * dx + dz * dz) as f64).sqrt();
                if distance > r as f64 {
                    continue;
                }
                let x = center.0.checked_add(dx)?;
                let z = center.1.checked_add(dz)?;
                let Some(height) = self.height(x as f64, z as f64) else {
                    continue;
                };
                let weight = f64::from(strength) * (1. - distance / (r as f64 + 1.));
                let delta = f64::from(self.edits.get(x, z)) + (target - height) * weight;
                deltas.push(((x, z), delta as f32));
            }
        }
        let transaction = self.edits.set_deltas(&deltas)?;
        self.finish_edit(transaction)
    }

    fn finish_edit(&mut self, transaction: EditTransaction) -> Option<(EditTransaction, Vec<RegionId>)> {
        let affected = HeightEdits::affected(&transaction, UVec2::splat(self.side));
        let Some(refresh) = self.refresh(&affected) else {
            self.edits.undo(transaction);
            return None;
        };
        Some((transaction, refresh))
    }

    pub fn undo(&mut self, transaction: EditTransaction) -> Option<Vec<RegionId>> {
        self.apply_transaction(transaction).map(|(_, changed)| changed)
    }

    /// Undo a chronological group of applied edits as one transaction.
    /// Overlapping samples restore their value before the first edit.
    /// The inverse can be passed to apply_transaction for redo.
    pub fn undo_edit_group(
        &mut self,
        transactions: impl IntoIterator<Item = EditTransaction>,
    ) -> Option<(EditTransaction, Vec<RegionId>)> {
        self.apply_transaction(EditTransaction::merge(transactions))
    }

    /// Apply an undo or redo record and return its inverse and refreshed regions.
    pub fn apply_transaction(&mut self, transaction: EditTransaction) -> Option<(EditTransaction, Vec<RegionId>)> {
        let affected = HeightEdits::affected(&transaction, UVec2::splat(self.side));
        let inverse = self.edits.swap_transaction(transaction);
        if let Some(changed) = self.refresh(&affected) {
            Some((inverse, changed))
        } else {
            self.edits.swap_transaction(inverse);
            None
        }
    }

    fn refresh(&mut self, ids: &[RegionId]) -> Option<Vec<RegionId>> {
        let mut staged = Vec::new();
        for id in ids {
            if let Some(r) = self.resident.get(id) {
                let edited = edited_region(&r.base, &self.edits)?;
                staged.push((*id, edited));
            }
        }
        let changed = staged.iter().map(|(id, _)| *id).collect();
        for (id, edited) in staged {
            self.resident.get_mut(&id)?.edited = edited;
        }
        Some(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gv_assets::stream_pack;
    use gv_terrain::IVec2Compat;
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    fn id(x: i32, y: i32) -> RegionId {
        RegionId(IVec2Compat { x, y })
    }

    #[test]
    fn predicted_camera_prefetches_without_moving_the_camera() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-world-prefetch-{stamp}.gvs"));
        let mut entries = BTreeMap::new();
        for z in -2..=2 {
            for x in -2..=2 {
                let region = TerrainRegion::new(id(x, z), UVec2::splat(3));
                entries.insert(region_entry(region.id), region_codec::encode(&region).unwrap());
            }
        }
        std::fs::write(&path, stream_pack::encode(&entries).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 1, 2, 2, 20).unwrap();
        let mut changes = WorldChanges::default();
        world
            .update_with_activation_budget_into(
                DVec3::new(0.5, 0., 0.5),
                None,
                1,
                20,
                Some(Duration::ZERO),
                &mut changes,
            )
            .unwrap();
        assert_eq!(changes.submitted, vec![id(0, 0)]);
        let submitted_capacity = changes.submitted.capacity();
        let changes_capacity_bytes = changes.capacity_bytes();
        let ticket_scratch_bytes = world.update_scratch_capacity_bytes();
        assert!(ticket_scratch_bytes > 0);
        std::thread::sleep(Duration::from_millis(5));
        world
            .update_with_activation_budget_into(
                DVec3::new(0.5, 0., 0.5),
                None,
                0,
                20,
                Some(Duration::ZERO),
                &mut changes,
            )
            .unwrap();
        assert!(changes.loaded.is_empty());
        assert!(changes.submitted.is_empty());
        assert_eq!(changes.submitted.capacity(), submitted_capacity);
        assert_eq!(changes.capacity_bytes(), changes_capacity_bytes);
        assert_eq!(world.update_scratch_capacity_bytes(), ticket_scratch_bytes);
        assert_eq!(world.resident_count(), 0);
        let deadline = Instant::now() + Duration::from_secs(5);
        while world.region(id(0, 0)).is_none() {
            world.update_with_prefetch(DVec3::new(0.5, 0., 0.5), None, 0, 20).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        let prefetch =
            world.update_with_prefetch(DVec3::new(0.5, 0., 0.5), Some(DVec3::new(4.5, 0., 0.5)), 1, 20).unwrap();
        assert_eq!(prefetch.submitted, vec![id(2, 0)]);
        assert!(world.pending.values().any(|ticket| ticket.region == id(2, 0)));
        while world.region(id(2, 0)).is_none() {
            world.update_with_prefetch(DVec3::new(0.5, 0., 0.5), Some(DVec3::new(4.5, 0., 0.5)), 20, 20).unwrap();
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(world.region(id(0, 0)).is_some());
        changes.loaded.push(id(99, 99));
        let loaded_capacity = changes.loaded.capacity();
        assert!(world
            .update_with_activation_budget_into(DVec3::ZERO, Some(DVec3::splat(f64::NAN)), 1, 1, None, &mut changes,)
            .is_none());
        assert!(changes.loaded.is_empty());
        assert_eq!(changes.loaded.capacity(), loaded_capacity);
        assert!(world.update_with_prefetch(DVec3::ZERO, Some(DVec3::splat(f64::NAN)), 1, 1).is_none());
        drop(world);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn corrupt_regions_back_off_and_forget_after_leaving() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-world-invalid-{stamp}.gvs"));
        let pack = BTreeMap::from([(region_entry(id(0, 0)), vec![0])]);
        std::fs::write(&path, stream_pack::encode(&pack).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 0, 0, 1, 1).unwrap();
        assert!(world.retry_state(id(0, 0)).is_none());
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let changes = world.update(DVec3::ZERO, 1, 1).unwrap();
            if !changes.failed.is_empty() {
                assert_eq!(changes.failure_details, vec![(id(0, 0), StreamFailure::InvalidRegion)]);
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        let (attempt, retry) = world.retry_state(id(0, 0)).unwrap();
        assert_eq!(attempt, 1);
        assert!(retry >= world.streaming_frame() + 60);
        for _ in 0..59 {
            assert!(world.update(DVec3::ZERO, 1, 1).unwrap().failed.is_empty());
        }
        assert!(world.pending.is_empty());
        world.update(DVec3::new(10., 0., 10.), 0, 0).unwrap();
        assert!(world.failures.is_empty());
        drop(world);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_regions_do_not_emit_unload_events() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-world-missing-{stamp}.gvs"));
        let region = TerrainRegion::new(id(9, 9), UVec2::splat(3));
        let entries = BTreeMap::from([(region_entry(region.id), region_codec::encode(&region).unwrap())]);
        std::fs::write(&path, stream_pack::encode(&entries).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 0, 0, 1, 1).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let changes = world.update(DVec3::ZERO, 1, 1).unwrap();
            if !changes.failed.is_empty() {
                assert_eq!(changes.failure_details, vec![(id(0, 0), StreamFailure::Missing)]);
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(world.resident_count(), 0);
        assert!(world.update(DVec3::new(4., 0., 4.), 0, 0).unwrap().unloaded.is_empty());
        drop(world);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn loads_samples_edits_and_unloads_shared_regions() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-world-test-{stamp}.gvs"));
        let mut entries = BTreeMap::new();
        for z in -1..=1 {
            for x in -1..=1 {
                let mut r = TerrainRegion::new(id(x, z), UVec2::splat(3));
                for (i, h) in r.heights.iter_mut().enumerate() {
                    *h = (x * 2 + i as i32 % 3 + 2 * (z * 2 + i as i32 / 3)) as f32;
                }
                entries.insert(region_entry(r.id), region_codec::encode(&r).unwrap());
            }
        }
        std::fs::write(&path, stream_pack::encode(&entries).unwrap()).unwrap();
        let mut world = WorldStream::new(path.clone(), 3, 1, 1, 2, 12).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while world.resident_count() < 9 && Instant::now() < deadline {
            world.update(DVec3::new(0.5, 0., 0.5), 9, 9).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(world.resident_count(), 9);
        assert!(world.resident.values().all(|r| r.edited.is_none()));
        let base_bytes = world.resident_terrain_bytes();
        assert!(base_bytes >= 9 * 9 * (4 + 4 + 1));
        assert!((world.height(0.75, 0.25).unwrap() - 1.25).abs() < 1e-6);
        let water = gv_terrain::water::WaterSurface::new(5., vec![]).unwrap();
        assert!((world.water_depth(&water, 0.75, 0.25, 0.).unwrap() - 3.75).abs() < 1e-6);
        assert_eq!(world.water_depth(&water, 1.75, 1.75, 0.), Some(0.));
        assert!(world.water_depth(&water, 100., 100., 0.).is_none());
        let normal_y = world.surface(0.75, 0.25).unwrap().normal_y;
        assert!((normal_y - 1. / 6.0f64.sqrt()).abs() < 1e-6);
        for z in -7..=7 {
            for x in -7..=7 {
                let (x, z) = (f64::from(x) * 0.25, f64::from(z) * 0.25);
                assert_eq!(world.height(x, z), world.surface(x, z).map(|s| s.height));
            }
        }
        assert_eq!(world.height(f64::NAN, 0.), None);
        assert_eq!(world.surface(100., 100.).map(|s| s.height), world.height(100., 100.));
        let hit = world.raycast_terrain(DVec3::new(0.75, 10., 0.25), -DVec3::Y, 20.).unwrap();
        assert!((hit.position.y - 1.25).abs() < 1e-8);
        assert!((hit.normal.y - normal_y).abs() < 1e-8);
        assert!(world.raycast_terrain(DVec3::new(0.75, 10., 0.25), -DVec3::Y, 1.).is_none());
        assert!(world.raycast_terrain(DVec3::ZERO, DVec3::ZERO, 10.).is_none());
        let hit = world.raycast_terrain(DVec3::new(-1.5, 8., 0.25), DVec3::new(1., -4., 0.), 10.).unwrap();
        assert!((world.height(hit.position.x, hit.position.z).unwrap() - hit.position.y).abs() < 1e-8);
        world.resident.get_mut(&id(0, 0)).unwrap().base.holes[0] = true;
        assert!(world.raycast_terrain(DVec3::new(0.75, 10., 0.25), -DVec3::Y, 20.).is_none());
        world.resident.get_mut(&id(0, 0)).unwrap().base.holes[0] = false;
        let a = DVec3::new(-0.5, 0., 0.25);
        let b = DVec3::new(1.5, 0., 0.25);
        assert!(world.terrain_segment_resident(a, b));
        assert!(world.terrain_segment_resident(b, a));
        world.resident.get_mut(&id(0, 0)).unwrap().base.holes[0] = true;
        assert!(!world.terrain_segment_resident(a, b));
        assert!(!world.terrain_segment_resident(b, a));
        world.resident.get_mut(&id(0, 0)).unwrap().base.holes[0] = false;
        assert!(!world.terrain_segment_resident(a, DVec3::splat(f64::NAN)));
        let mut follower = navigation_agent::PathFollower::default();
        let start = DVec3::new(0.25, world.height(0.25, 0.25).unwrap(), 0.25);
        let end = DVec3::new(0.75, world.height(0.75, 0.25).unwrap(), 0.25);
        follower.set_path(&[end]);
        assert_eq!(
            follower.advance_on_terrain(&world, start, 10., 1., 0.2).unwrap(),
            (end, navigation_agent::FollowStatus::Arrived)
        );
        follower.set_path(&[DVec3::new(100., 0., 100.)]);
        assert_eq!(
            follower.advance_on_terrain(&world, start, 1000., 1., 0.2).unwrap(),
            (start, navigation_agent::FollowStatus::Blocked)
        );
        #[cfg(feature = "physics")]
        {
            let mut physics = gv_jolt::Physics::new().unwrap();
            let offset = DVec3::Y * (f64::from(0.2f32) + f64::from(0.4f32));
            let center_start = start + offset;
            let center_end = end + offset;
            follower.set_path(&[center_end]);
            assert_eq!(
                follower.advance_on_terrain_with_capsule(
                    &world,
                    &physics,
                    DVec3::ZERO,
                    center_start,
                    10.,
                    1.,
                    0.2,
                    0.4,
                    0.1,
                    None
                ),
                Some((center_end, navigation_agent::FollowStatus::Arrived))
            );
            let obstacle =
                physics.add_box(((center_start + center_end) * 0.5).as_vec3(), glam::Vec3::splat(0.1), false).unwrap();
            follower.set_path(&[center_end]);
            assert_eq!(
                follower.advance_on_terrain_with_capsule(
                    &world,
                    &physics,
                    DVec3::ZERO,
                    center_start,
                    10.,
                    1.,
                    0.2,
                    0.4,
                    0.1,
                    None
                ),
                Some((center_start, navigation_agent::FollowStatus::Blocked))
            );
            assert!(physics.remove(obstacle));
            world.resident.get_mut(&id(0, 0)).unwrap().base.holes[0] = true;
            assert_eq!(
                follower.advance_on_terrain_with_capsule(
                    &world,
                    &physics,
                    DVec3::ZERO,
                    center_start,
                    10.,
                    1.,
                    0.2,
                    0.4,
                    0.1,
                    None
                ),
                Some((center_start, navigation_agent::FollowStatus::Blocked))
            );
            world.resident.get_mut(&id(0, 0)).unwrap().base.holes[0] = false;
        }
        assert!(world.smooth_brush((1, 1), 1, f32::NAN).is_none());
        let original = world.height(1., 1.).unwrap();
        assert!(world.flatten_brush((1, 1), 1, f64::INFINITY, 1.).is_none());
        let (flat, _) = world.flatten_brush((1, 1), 1, original + 2., 1.).unwrap();
        assert!((world.height(1., 1.).unwrap() - original - 2.).abs() < 1e-6);
        world.undo(flat).unwrap();
        assert_eq!(world.height(1., 1.), Some(original));
        let (peak, _) = world.brush((1, 1), 0, 9.).unwrap();
        let (smooth, _) = world.smooth_brush((1, 1), 1, 1.).unwrap();
        assert!(world.height(1., 1.).unwrap() < original + 9.);
        world.undo(smooth).unwrap();
        assert!((world.height(1., 1.).unwrap() - original - 9.).abs() < 1e-6);
        world.undo(peak).unwrap();
        assert_eq!(world.height(1., 1.), Some(original));
        let config = gv_terrain::scatter::ScatterConfig {
            cell_size: 0.25,
            minimum_spacing: 0.25,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 1000,
            seed: 42,
        };
        let rules = gv_terrain::scatter::ScatterRules { minimum_normal_y: 0.3, ..Default::default() };
        let points = world.scatter_region(id(0, 0), config, rules, 2, |_, _| 1.).unwrap();
        assert!(!points.is_empty());
        assert!(points.iter().all(|p| (world.height(p.position.x, p.position.z).unwrap() - p.position.y).abs() < 1e-6));
        assert!(world.scatter_region(id(0, 0), config, rules, 2, |_, _| 0.).unwrap().is_empty());
        assert!(world.scatter_region(id(9, 9), config, rules, 2, |_, _| 1.).is_none());
        let mut vegetation = vegetation::VegetationCache::new(config, rules, 2);
        vegetation.invalidate_all(&world);
        let first = vegetation.update_near(&world, &WorldChanges::default(), &[], 1, DVec3::new(1., 0., 1.), |_, _| 1.);
        assert_eq!((first.rebuilt, first.pending), (1, 8));
        assert!(vegetation.instances(id(0, 0)).is_some());
        assert!(vegetation.is_dirty(id(-1, -1)));
        assert_eq!(vegetation.update(&world, &WorldChanges::default(), &[], 9, |_, _| 1.).rebuilt, 8);
        assert_eq!(vegetation.instances(id(0, 0)).unwrap().len(), points.len());
        let exclusion = vegetation::Exclusion { min: [-100., -100.], max: [100., 100.] };
        assert!(vegetation.set_exclusions(&world, vec![exclusion]));
        assert!(vegetation.is_dirty(id(0, 0)));
        assert!(!vegetation.set_exclusions(&world, vec![vegetation::Exclusion { min: [f64::NAN, 0.], max: [1., 1.] }]));
        vegetation.update(&world, &WorldChanges::default(), &[], 9, |_, _| 1.);
        assert!(vegetation.instances(id(0, 0)).unwrap().is_empty());
        assert!(vegetation.set_exclusions(&world, vec![]));
        vegetation.update(&world, &WorldChanges::default(), &[], 9, |_, _| 1.);
        assert_eq!(vegetation.instances(id(0, 0)).unwrap().len(), points.len());
        let local = vegetation::Exclusion { min: [1.4, 1.4], max: [1.6, 1.6] };
        let boundary = vegetation::Exclusion { min: [-0.1, -0.1], max: [0.1, 0.1] };
        for zones in [vec![local], vec![local, boundary], vec![boundary], vec![]] {
            assert!(vegetation.set_exclusions(&world, zones.clone()));
            if zones == [local] {
                assert!(vegetation.is_dirty(id(0, 0)));
                assert!(!vegetation.is_dirty(id(-1, -1)));
            }
            vegetation.update(&world, &WorldChanges::default(), &[], 9, |_, _| 1.);
            let mut full = vegetation::VegetationCache::new(config, rules, 2);
            full.set_exclusions(&world, zones);
            full.invalidate_all(&world);
            full.update(&world, &WorldChanges::default(), &[], 9, |_, _| 1.);
            for region in world.resident.keys() {
                let actual = vegetation.instances(*region).unwrap();
                let expected = full.instances(*region).unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(actual.iter().zip(expected).all(|(a, b)| a.position == b.position && a.variant == b.variant));
            }
        }
        let (undo, changed) = world.brush((2, 1), 0, 3.).unwrap();
        assert!(world.resident_terrain_bytes() > base_bytes);
        let invalidated = vegetation.update(&world, &WorldChanges::default(), &changed, 0, |_, _| 1.);
        assert_eq!(invalidated.pending, 9);
        assert!(vegetation.is_dirty(id(0, 0)));
        assert!(world.resident[&id(0, 0)].edited.is_some());
        assert!(world.resident[&id(-1, -1)].edited.is_none());
        assert!(changed.contains(&id(0, 0)) && changed.contains(&id(1, 0)));
        assert_eq!(world.height(2., 1.), Some(7.));
        let saved = world.encode_edits().unwrap();
        let edit_path = path.with_extension("gvhe");
        world.save_edits(&edit_path).unwrap();
        world.save_edits(&edit_path).unwrap();
        let (redo, _) = world.apply_transaction(undo).unwrap();
        assert_eq!(world.height(2., 1.), Some(4.));
        let (undo, _) = world.apply_transaction(redo).unwrap();
        assert_eq!(world.height(2., 1.), Some(7.));
        world.undo(undo).unwrap();
        assert_eq!(world.resident_terrain_bytes(), base_bytes);
        assert!(world.resident.values().all(|r| r.edited.is_none()));
        assert_eq!(world.height(2., 1.), Some(4.));
        let (first, _) = world.brush((2, 1), 0, 1.).unwrap();
        let (second, _) = world.brush((2, 1), 0, 2.).unwrap();
        assert_eq!(world.height(2., 1.), Some(7.));
        let (redo_group, changed) = world.undo_edit_group([first, second]).unwrap();
        assert!(!changed.is_empty());
        assert_eq!(world.height(2., 1.), Some(4.));
        let (undo_group, _) = world.apply_transaction(redo_group).unwrap();
        assert_eq!(world.height(2., 1.), Some(7.));
        world.undo(undo_group).unwrap();
        assert_eq!(world.height(2., 1.), Some(4.));
        assert!(world.restore_edits(&saved[..saved.len() - 1], 100).is_none());
        world.restore_edits(&saved, 100).unwrap();
        assert_eq!(world.height(2., 1.), Some(7.));
        world.load_edits(&edit_path, 100).unwrap();
        assert_eq!(world.height(2., 1.), Some(7.));
        std::fs::remove_file(edit_path).unwrap();
        let stationary = world.update(DVec3::new(0.75, 0., 0.75), 0, 0).unwrap();
        assert!(stationary.unloaded.is_empty());
        assert_eq!(world.resident_count(), 9);
        let changes = world.update(DVec3::new(20., 0., 20.), 0, 0).unwrap();
        assert_eq!(changes.unloaded.len(), 9);
        let cleared = vegetation.update(&world, &changes, &[], 0, |_, _| 1.);
        assert_eq!(cleared.pending, 0);
        assert!(vegetation.instances(id(0, 0)).is_none());
        assert!(world.height(0.5, 0.5).is_none());
        drop(world);
        std::fs::remove_file(path).unwrap();
    }
}

/// Coordinates partition streaming, terrain activation and background collision.
#[cfg(feature = "async-collision")]
pub mod streamed_collision_world;

/// Revision-scoped persistence for edited terrain regions.
pub mod terrain_edit_store;

#[cfg(feature = "async-collision")]
pub mod terrain_history;
