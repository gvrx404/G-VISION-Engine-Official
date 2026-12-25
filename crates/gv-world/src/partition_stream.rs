//! Bounded asynchronous loading of the assets referenced by world cells.
use crate::partition::{Cell, WorldPartition};
use glam::DVec2;
use gv_assets::async_pack::{AsyncPackLoader, Completion, Outcome, Ticket};
use std::{
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

fn try_clone_asset_name(name: &str) -> Option<String> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).ok()?;
    copy.push_str(name);
    Some(copy)
}

/// Per-update limits for submitting and processing completed reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamWorkBudget {
    pub submit: usize,
    pub complete: usize,
}

/// Optional frame-time feedback controller. The caller supplies measured frame
/// durations, including any GPU time it can reliably measure. Limits never
/// exceed the configured maximum or fall below one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamWorkController {
    target: Duration,
    maximum: StreamWorkBudget,
    current: StreamWorkBudget,
    slow: u8,
    fast: u8,
}

impl StreamWorkController {
    pub fn new(target: Duration, maximum: StreamWorkBudget) -> Option<Self> {
        if target.is_zero() || maximum.submit == 0 || maximum.complete == 0 {
            return None;
        }
        Some(Self { target, maximum, current: maximum, slow: 0, fast: 0 })
    }

    pub fn budget(&self) -> StreamWorkBudget {
        self.current
    }

    /// Reduce work after three slow frames. Recover gradually after eight
    /// frames below 75% of the target to avoid oscillation near the target.
    pub fn observe(&mut self, frame: Duration) -> StreamWorkBudget {
        if frame > self.target {
            self.slow = self.slow.saturating_add(1);
            self.fast = 0;
            if self.slow >= 3 {
                self.current.submit = (self.current.submit / 2).max(1);
                self.current.complete = (self.current.complete / 2).max(1);
                self.slow = 0;
            }
        } else if frame < self.target.mul_f64(0.75) {
            self.fast = self.fast.saturating_add(1);
            self.slow = 0;
            if self.fast >= 8 {
                self.current.submit = self.current.submit.saturating_add(1).min(self.maximum.submit);
                self.current.complete = self.current.complete.saturating_add(1).min(self.maximum.complete);
                self.fast = 0;
            }
        } else {
            self.slow = 0;
            self.fast = 0;
        }
        self.current
    }
}

#[derive(Debug, Default)]
pub struct PartitionChanges {
    /// Reads accepted by the loader during this update, in priority order.
    pub submitted: Vec<String>,
    pub loaded: Vec<String>,
    pub released: Vec<String>,
    pub missing: Vec<String>,
    pub failed: Vec<String>,
    /// IO error kinds corresponding to failed reads in this update.
    pub failure_details: Vec<(String, std::io::ErrorKind)>,
    pub budget_blocked: Vec<String>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PartitionStreamStats {
    pub wanted: usize,
    pub resident: usize,
    pub pending: usize,
    pub budget_blocked: usize,
    pub missing: usize,
    pub retrying: usize,
    pub resident_bytes: usize,
    pub max_bytes: usize,
    /// Consecutive updates with outstanding wanted assets and no loads.
    pub stalled_frames: u64,
}

/// Streaming payload bytes and retained vector capacities. Allocator overhead
/// and decoded runtime resources are excluded. In-flight reservations use the
/// loader's bounded decoded-size estimate.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StreamPayloadMemory {
    /// Manifest records, dependencies and asset-name capacities.
    pub partition_manifest: usize,
    /// Logical bytes in resident payloads.
    pub resident: usize,
    /// Retained allocation capacity for resident payload buffers.
    pub resident_capacity: usize,
    pub retained_evicted: usize,
    /// Retained allocation capacity for evicted payloads still shared by consumers.
    pub retained_evicted_capacity: usize,
    /// Capacity reserved by weak handles that track evicted payloads.
    pub retired_metadata_capacity: usize,
    pub in_flight_reserved: usize,
    pub resident_limit: usize,
    pub in_flight_limit: usize,
}

impl StreamPayloadMemory {
    pub fn accounted_upper_bound(self) -> usize {
        self.partition_manifest
            .saturating_add(self.resident_capacity)
            .saturating_add(self.retained_evicted_capacity)
            .saturating_add(self.retired_metadata_capacity)
            .saturating_add(self.in_flight_reserved)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetStreamState {
    Resident,
    Loading,
    /// A cancelled read is awaiting completion and cannot satisfy a new request.
    Cancelling,
    BudgetBlocked,
    Missing,
    Retrying,
    Queued,
    Unrequested,
}

/// Dependency closure and current asset states for a world cell.
#[derive(Debug)]
pub struct CellStreamReport {
    pub assets: Vec<(String, AssetStreamState)>,
}

impl CellStreamReport {
    pub fn is_ready(&self) -> bool {
        self.assets.iter().all(|(_, state)| *state == AssetStreamState::Resident)
    }
}

struct Retry {
    attempts: u32,
    next_frame: u64,
    missing: bool,
}

/// Retry information for an asset in the current partition selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryStatus {
    pub attempts: u32,
    pub next_frame: Option<u64>,
    pub missing: bool,
}

struct PendingRead {
    name: String,
    submitted: Instant,
    cancelled: bool,
}

/// Rolling request-to-poll latency for successfully admitted assets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamLatency {
    pub samples: usize,
    pub p50: Duration,
    pub p95: Duration,
    pub maximum: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingReadAge {
    pub asset: String,
    pub age: Duration,
    /// False when the request is awaiting completion after cancellation.
    pub wanted: bool,
    /// Cancellation was requested; the read remains reserved until polled.
    pub cancelled: bool,
}

const LATENCY_WINDOW: usize = 256;

/// Resources preventing a movement segment from being ready.
#[cfg(feature = "physics")]
#[derive(Debug, Default)]
pub struct TraversalReadiness {
    pub missing_assets: Vec<String>,
    pub pending_colliders: Vec<gv_terrain::RegionId>,
    pub unmapped_cells: Vec<Cell>,
}

#[cfg(feature = "physics")]
impl TraversalReadiness {
    pub fn is_ready(&self) -> bool {
        self.missing_assets.is_empty() && self.pending_colliders.is_empty() && self.unmapped_cells.is_empty()
    }
}

static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

fn next_stream_id() -> u64 {
    let mut id = NEXT_STREAM_ID.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).expect("stream identity exhausted");
        match NEXT_STREAM_ID.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return id,
            Err(current) => id = current,
        }
    }
}

/// Owns the pack loader and resident bytes for the current set of root cells.
/// The pack must remain immutable while this streamer is alive.
pub struct PartitionStream {
    id: u64,
    partition: WorldPartition,
    loader: AsyncPackLoader,
    completions: Vec<Completion>,
    roots: Vec<Cell>,
    preferred_roots: Vec<Cell>,
    wanted: BTreeSet<String>,
    priority: Vec<String>,
    pending: HashMap<Ticket, PendingRead>,
    latencies: VecDeque<Duration>,
    latency_scratch: Vec<Duration>,
    latency_p95: Option<Duration>,
    pending_names: BTreeMap<String, Ticket>,
    resident: BTreeMap<String, Arc<Vec<u8>>>,
    residency_revision: u64,
    retired: Vec<(Weak<Vec<u8>>, usize, usize)>,
    retry: BTreeMap<String, Retry>,
    blocked: BTreeSet<String>,
    resident_bytes: usize,
    resident_capacity_bytes: usize,
    max_bytes: usize,
    max_asset: usize,
    in_flight_budget: usize,
    frame: u64,
    stalled_frames: u64,
}

impl PartitionStream {
    pub fn new(
        partition: WorldPartition,
        path: PathBuf,
        workers: usize,
        max_pending: usize,
        max_bytes: usize,
        max_asset: usize,
    ) -> Option<Self> {
        if max_asset == 0 || max_asset > max_bytes {
            return None;
        }
        let in_flight_budget = max_pending.saturating_mul(max_asset);
        let mut loader = AsyncPackLoader::new(path, workers, max_pending)?;
        loader.set_byte_budget(in_flight_budget);
        Some(Self {
            id: next_stream_id(),
            partition,
            loader,
            completions: Vec::new(),
            roots: Vec::new(),
            preferred_roots: Vec::new(),
            wanted: BTreeSet::new(),
            priority: Vec::new(),
            pending: HashMap::new(),
            latencies: VecDeque::with_capacity(LATENCY_WINDOW),
            latency_scratch: Vec::with_capacity(LATENCY_WINDOW),
            latency_p95: None,
            pending_names: BTreeMap::new(),
            resident: BTreeMap::new(),
            residency_revision: 0,
            retired: Vec::new(),
            retry: BTreeMap::new(),
            blocked: BTreeSet::new(),
            resident_bytes: 0,
            resident_capacity_bytes: 0,
            max_bytes,
            max_asset,
            in_flight_budget,
            frame: 0,
            stalled_frames: 0,
        })
    }

    /// Identity of this immutable-pack stream, for caches shared across streams.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Monotonic revision advanced whenever resident asset membership changes.
    pub fn residency_revision(&self) -> u64 {
        self.residency_revision
    }

    fn advance_residency_revision(&mut self) {
        self.residency_revision = self.residency_revision.checked_add(1).expect("stream residency revision exhausted");
    }

    pub fn asset(&self, name: &str) -> Option<&[u8]> {
        self.resident.get(name).map(|bytes| bytes.as_slice())
    }

    /// Share a resident payload with a background consumer. The caller may
    /// retain it after eviction, which extends its allocation lifetime.
    pub fn shared_asset(&self, name: &str) -> Option<Arc<Vec<u8>>> {
        self.resident.get(name).cloned()
    }

    pub fn partition(&self) -> &WorldPartition {
        &self.partition
    }

    /// Iterate resident payloads in stable name order.
    pub fn assets(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.resident.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
    }

    /// Number of resident assets without traversing their payload index.
    pub fn resident_asset_count(&self) -> usize {
        self.resident.len()
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Retained allocation capacity for resident payload buffers.
    pub fn resident_capacity_bytes(&self) -> usize {
        self.resident_capacity_bytes
    }

    /// Payload bytes evicted from the stream but still held by consumers.
    /// These bytes are outside the resident budget.
    pub fn retained_evicted_bytes(&self) -> usize {
        self.retained_evicted_memory().0
    }

    /// Retained allocation capacity for evicted payloads still shared by consumers.
    pub fn retained_evicted_capacity_bytes(&self) -> usize {
        self.retained_evicted_memory().1
    }

    fn retained_evicted_memory(&self) -> (usize, usize) {
        self.retired
            .iter()
            .filter_map(|(payload, bytes, capacity)| (payload.strong_count() > 0).then_some((*bytes, *capacity)))
            .fold((0usize, 0usize), |(bytes_total, capacity_total), (bytes, capacity)| {
                (bytes_total.saturating_add(bytes), capacity_total.saturating_add(capacity))
            })
    }

    /// Snapshot payload allocations and reserved reads for memory diagnostics.
    /// Retained evictions can outlive the resident limit through shared handles.
    pub fn payload_memory(&self) -> StreamPayloadMemory {
        let (retained_evicted, retained_evicted_capacity) = self.retained_evicted_memory();
        StreamPayloadMemory {
            partition_manifest: self.partition.memory_bytes(),
            resident: self.resident_bytes,
            resident_capacity: self.resident_capacity_bytes,
            retained_evicted,
            retained_evicted_capacity,
            retired_metadata_capacity: self.retired.capacity().saturating_mul(std::mem::size_of::<(
                Weak<Vec<u8>>,
                usize,
                usize,
            )>()),
            in_flight_reserved: self.in_flight_reserved_bytes(),
            resident_limit: self.max_bytes,
            in_flight_limit: self.in_flight_budget,
        }
    }

    fn release_resident(&mut self, name: &str) -> bool {
        let Some(payload) = self.resident.remove(name) else { return false };
        self.advance_residency_revision();
        self.resident_bytes -= payload.len();
        self.resident_capacity_bytes -= payload.capacity();
        self.retired.push((Arc::downgrade(&payload), payload.len(), payload.capacity()));
        true
    }

    fn collect_retired(&mut self) {
        self.retired.retain(|(payload, _, _)| payload.strong_count() > 0);
        if self.retired.capacity() > 128 && self.retired.capacity() > self.retired.len().saturating_mul(2) {
            self.retired.shrink_to_fit();
        }
    }

    /// Change the resident payload budget. Shrinking releases lowest-priority
    /// assets first. The budget must still accommodate the configured max asset.
    /// Returns releases for callers to propagate to their runtime resources.
    pub fn set_resident_budget(&mut self, max_bytes: usize) -> Option<PartitionChanges> {
        if max_bytes < self.max_asset {
            return None;
        }
        self.collect_retired();
        let mut changes = PartitionChanges::default();
        if max_bytes == self.max_bytes {
            return Some(changes);
        }
        let mut releases = Vec::new();
        releases.try_reserve_exact(self.resident.len()).ok()?;
        let mut remaining = self.resident_bytes;
        for index in (0..self.priority.len()).rev() {
            if remaining <= max_bytes {
                break;
            }
            let name = &self.priority[index];
            let Some(payload) = self.resident.get(name) else { continue };
            remaining = remaining.saturating_sub(payload.len());
            releases.push((try_clone_asset_name(name)?, try_clone_asset_name(name)?, try_clone_asset_name(name)?));
        }
        if remaining > max_bytes
            || changes.released.try_reserve_exact(releases.len()).is_err()
            || changes.budget_blocked.try_reserve_exact(releases.len()).is_err()
            || self.retired.try_reserve(releases.len()).is_err()
        {
            return None;
        }
        self.max_bytes = max_bytes;
        self.blocked.clear();
        for (asset_name, blocked_name, report_name) in releases {
            if self.release_resident(&asset_name) {
                self.blocked.insert(blocked_name);
                changes.budget_blocked.push(report_name);
                changes.released.push(asset_name);
            }
        }
        Some(changes)
    }
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Make failed reads eligible for the next update. Missing entries in the
    /// immutable pack remain missing, and retry attempt counts are retained.
    pub fn retry_failed(&mut self) -> usize {
        let mut scheduled = 0;
        for retry in self.retry.values_mut() {
            if !retry.missing && retry.next_frame > self.frame {
                retry.next_frame = self.frame;
                scheduled += 1;
            }
        }
        scheduled
    }

    /// Expedite one failed read while retaining its attempt count.
    /// Returns false for missing assets and reads already eligible for retry.
    pub fn retry_asset(&mut self, name: &str) -> bool {
        let Some(retry) = self.retry.get_mut(name) else { return false };
        if retry.missing || retry.next_frame <= self.frame {
            return false;
        }
        retry.next_frame = self.frame;
        true
    }

    /// Maximum reserved decoded payload bytes for outstanding reads.
    pub fn in_flight_budget(&self) -> usize {
        self.in_flight_budget
    }

    /// Conservative reservation including cancelled reads until they are polled.
    pub fn in_flight_reserved_bytes(&self) -> usize {
        self.loader.reserved_bytes()
    }

    /// Change the read reservation budget. Existing reads drain if it shrinks.
    /// Reads reserve `max_asset` until the pack index is available, then
    /// new requests reserve their decoded size until polled.
    pub fn set_in_flight_budget(&mut self, bytes: usize) -> bool {
        if bytes < self.max_asset {
            return false;
        }
        self.in_flight_budget = bytes;
        true
    }

    /// Oldest in-flight reads first, including cancelled requests awaiting completion.
    /// `limit` bounds the returned diagnostic list. This does not cancel reads.
    pub fn pending_ages(&self, limit: usize) -> Vec<PendingReadAge> {
        let mut output = Vec::new();
        self.pending_ages_into(limit, &mut output);
        output
    }

    /// Write the oldest pending reads into reusable diagnostic storage.
    pub fn pending_ages_into(&self, limit: usize, output: &mut Vec<PendingReadAge>) {
        output.clear();
        if limit == 0 {
            return;
        }
        let capacity = limit.min(self.pending.len());
        if output.try_reserve(capacity).is_err() {
            return;
        }
        let now = Instant::now();
        // Keep the oldest requested entries without cloning every pending name.
        let mut oldest = BinaryHeap::new();
        if oldest.try_reserve(capacity).is_err() {
            return;
        }
        for read in self.pending.values() {
            let candidate = (read.submitted, read.name.as_str(), read.cancelled);
            if oldest.len() < limit {
                oldest.push(candidate);
            } else if oldest.peek().is_some_and(|worst| candidate < *worst) {
                oldest.pop();
                oldest.push(candidate);
            }
        }
        for (submitted, name, cancelled) in oldest.into_sorted_vec() {
            let Some(asset) = try_clone_asset_name(name) else {
                output.clear();
                return;
            };
            output.push(PendingReadAge {
                asset,
                age: now.saturating_duration_since(submitted),
                wanted: self.wanted.contains(name),
                cancelled,
            });
        }
    }

    /// Percentiles over the latest 256 admitted reads. Includes queue and polling delay.
    pub fn latency(&self) -> Option<StreamLatency> {
        let mut samples = Vec::new();
        samples.try_reserve_exact(LATENCY_WINDOW).ok()?;
        self.latency_with_scratch(&mut samples)
    }

    /// Calculate percentiles using caller-owned storage to avoid repeated allocations.
    pub fn latency_with_scratch(&self, samples: &mut Vec<Duration>) -> Option<StreamLatency> {
        samples.clear();
        if self.latencies.is_empty() {
            return None;
        }
        samples.try_reserve(self.latencies.len()).ok()?;
        samples.extend(self.latencies.iter().copied());
        samples.sort_unstable();
        let rank = |percent: usize| samples[(samples.len() * percent).div_ceil(100) - 1];
        Some(StreamLatency { samples: samples.len(), p50: rank(50), p95: rank(95), maximum: *samples.last()? })
    }

    /// Suggest a prefetch horizon from observed p95 read latency plus a margin.
    /// Before any reads complete, use the minimum. The result stays within
    /// the caller's bounds even when latency or the margin is very large.
    pub fn prefetch_horizon(&self, minimum: Duration, maximum: Duration, margin: Duration) -> Option<Duration> {
        if minimum > maximum {
            return None;
        }
        let horizon = self.latency_p95.map_or(minimum, |latency| latency.saturating_add(margin));
        Some(horizon.clamp(minimum, maximum))
    }

    fn record_latency(&mut self, elapsed: Duration) {
        if self.latencies.len() == LATENCY_WINDOW {
            self.latencies.pop_front();
        }
        self.latencies.push_back(elapsed);
        self.latency_scratch.clear();
        self.latency_scratch.extend(self.latencies.iter().copied());
        let rank = (self.latency_scratch.len() * 95).div_ceil(100) - 1;
        let (_, p95, _) = self.latency_scratch.select_nth_unstable(rank);
        self.latency_p95 = Some(*p95);
    }

    /// Inspect a cell and its dependencies in stable asset-name order.
    /// Unknown cells return None. This does not submit or load assets.
    pub fn cell_report(&self, cell: Cell) -> Option<CellStreamReport> {
        let mut names = BTreeSet::new();
        for required in self.partition.prioritized_cells(&[cell])? {
            names.extend(self.partition.manifest(required)?.assets.iter().cloned());
        }
        let assets = names
            .into_iter()
            .map(|name| {
                let state = self.asset_state(&name);
                (name, state)
            })
            .collect();
        Some(CellStreamReport { assets })
    }

    /// Return the retry schedule. Missing entries have no scheduled retry.
    pub fn retry_status(&self, name: &str) -> Option<RetryStatus> {
        self.retry.get(name).map(|retry| RetryStatus {
            attempts: retry.attempts,
            next_frame: (!retry.missing).then_some(retry.next_frame),
            missing: retry.missing,
        })
    }

    /// Frame used to evaluate retry deadlines.
    pub fn streaming_frame(&self) -> u64 {
        self.frame
    }

    /// Report the unique assets needed along a movement segment, including
    /// dependencies. Unknown cells and invalid segments return None.
    pub fn segment_report(&self, start: DVec2, end: DVec2) -> Option<CellStreamReport> {
        let cells = self.partition.prioritized_cells(&self.partition.segment_cells(start, end)?)?;
        let mut names = BTreeSet::new();
        for cell in cells {
            names.extend(self.partition.manifest(cell)?.assets.iter().cloned());
        }
        Some(CellStreamReport {
            assets: names
                .into_iter()
                .map(|name| {
                    let state = self.asset_state(&name);
                    (name, state)
                })
                .collect(),
        })
    }

    /// Inspect one asset without traversing a cell's dependencies.
    pub fn asset_state(&self, name: &str) -> AssetStreamState {
        if self.resident.contains_key(name) {
            AssetStreamState::Resident
        } else if let Some(ticket) = self.pending_names.get(name) {
            if self.pending[ticket].cancelled {
                AssetStreamState::Cancelling
            } else {
                AssetStreamState::Loading
            }
        } else if self.blocked.contains(name) {
            AssetStreamState::BudgetBlocked
        } else if let Some(retry) = self.retry.get(name) {
            if retry.missing {
                AssetStreamState::Missing
            } else {
                AssetStreamState::Retrying
            }
        } else if self.wanted.contains(name) {
            AssetStreamState::Queued
        } else {
            AssetStreamState::Unrequested
        }
    }

    /// Snapshot streaming pressure and retry state for runtime diagnostics.
    pub fn stats(&self) -> PartitionStreamStats {
        let missing = self.retry.values().filter(|retry| retry.missing).count();
        PartitionStreamStats {
            wanted: self.wanted.len(),
            resident: self.resident.len(),
            pending: self.pending.len(),
            budget_blocked: self.blocked.len(),
            missing,
            retrying: self.retry.len() - missing,
            resident_bytes: self.resident_bytes,
            max_bytes: self.max_bytes,
            stalled_frames: self.stalled_frames,
        }
    }

    /// Plan eviction of lower-priority residents only when the incoming asset
    /// can fit after eviction. Priority order is stable for the current roots.
    fn eviction_plan(&self, incoming: &str, bytes: usize) -> Option<Vec<String>> {
        if bytes > self.max_bytes {
            return None;
        }
        let rank = self.priority.iter().position(|name| name == incoming)?;
        let mut free = self.max_bytes - self.resident_bytes;
        let mut evict = Vec::new();
        let eviction_capacity =
            self.priority[rank + 1..].iter().filter(|name| self.resident.contains_key(*name)).count();
        evict.try_reserve_exact(eviction_capacity).ok()?;
        for name in self.priority[rank + 1..].iter().rev() {
            if free >= bytes {
                break;
            }
            if let Some(data) = self.resident.get(name) {
                free = free.saturating_add(data.len());
                evict.push(try_clone_asset_name(name)?);
            }
        }
        (free >= bytes).then_some(evict)
    }

    /// Whether every asset in this cell's dependency closure is resident.
    /// Returns None for an unknown cell.
    pub fn cell_ready(&self, cell: Cell) -> Option<bool> {
        let cells = self.partition.prioritized_cells(&[cell])?;
        for cell in cells {
            if self.partition.manifest(cell)?.assets.iter().any(|name| !self.resident.contains_key(name)) {
                return Some(false);
            }
        }
        Some(true)
    }

    /// Check residency at a world XZ position. Unknown or invalid positions return None.
    /// This checks the destination cell only; callers must check intermediate cells for long moves.
    pub fn position_ready(&self, xz: DVec2) -> Option<bool> {
        self.cell_ready(self.partition.cell_at(xz)?)
    }

    /// Check all cells touched by a movement segment, including corner neighbors.
    /// Unknown cells, invalid positions and segments beyond the step limit return None.
    pub fn segment_ready(&self, start: DVec2, end: DVec2) -> Option<bool> {
        self.segment_ready_with(start, end, |_| Some(true))
    }

    /// Check resident dependencies and an additional runtime gate for every
    /// required cell. A missing gate result makes the whole query unknown.
    /// The gate may check collision or other cell-specific runtime resources.
    pub fn segment_ready_with(
        &self,
        start: DVec2,
        end: DVec2,
        mut gate: impl FnMut(Cell) -> Option<bool>,
    ) -> Option<bool> {
        let cells = self.partition.segment_cells(start, end)?;
        let required = self.partition.prioritized_cells(&cells)?;
        let mut ready = true;
        for cell in required {
            ready &= self.partition.manifest(cell)?.assets.iter().all(|name| self.resident.contains_key(name));
            ready &= gate(cell)?;
        }
        Some(ready)
    }

    /// Check traversal against explicitly mapped terrain regions. Cells with no
    /// terrain may return an empty list. Unknown mappings return None.
    #[cfg(feature = "physics")]
    pub fn segment_physics_ready(
        &self,
        start: DVec2,
        end: DVec2,
        physics: &crate::async_physics::AsyncWorldPhysics,
        mut regions: impl FnMut(Cell) -> Option<Vec<gv_terrain::RegionId>>,
    ) -> Option<bool> {
        self.segment_ready_with(start, end, |cell| Some(regions(cell)?.into_iter().all(|id| physics.region_ready(id))))
    }

    /// Diagnose missing resources across the segment and its dependency closure.
    /// Invalid segments and unknown partition cells return None. Unmapped cells
    /// appear in the report and prevent readiness.
    #[cfg(feature = "physics")]
    pub fn traversal_readiness(
        &self,
        start: DVec2,
        end: DVec2,
        physics: &crate::async_physics::AsyncWorldPhysics,
        mut regions: impl FnMut(Cell) -> Option<Vec<gv_terrain::RegionId>>,
    ) -> Option<TraversalReadiness> {
        let cells = self.partition.prioritized_cells(&self.partition.segment_cells(start, end)?)?;
        let mut assets = BTreeSet::new();
        let mut colliders = BTreeSet::new();
        let mut report = TraversalReadiness::default();
        for cell in cells {
            for name in &self.partition.manifest(cell)?.assets {
                if !self.resident.contains_key(name) {
                    assets.insert(name.clone());
                }
            }
            if let Some(ids) = regions(cell) {
                for id in ids {
                    if !physics.region_ready(id) {
                        colliders.insert((id.0.x, id.0.y));
                    }
                }
            } else {
                report.unmapped_cells.push(cell);
            }
        }
        report.missing_assets = assets.into_iter().collect();
        report.pending_colliders =
            colliders.into_iter().map(|(x, y)| gv_terrain::RegionId(gv_terrain::IVec2Compat { x, y })).collect();
        Some(report)
    }

    /// Apply frame-time feedback to this update. Invalid roots leave the
    /// controller unchanged, as do rejected stream updates.
    pub fn update_adaptive(
        &mut self,
        roots: &[Cell],
        controller: &mut StreamWorkController,
        frame: Duration,
    ) -> Option<PartitionChanges> {
        let mut next = controller.clone();
        let budget = next.observe(frame);
        let changes = self.update(roots, budget.submit, budget.complete)?;
        *controller = next;
        Some(changes)
    }

    /// Update roots from the camera, retaining previously selected cells within
    /// the keep radius. Invalid positions or radii leave the stream unchanged.
    pub fn update_camera(
        &mut self,
        xz: DVec2,
        load_radius: u32,
        keep_radius: u32,
        submit_budget: usize,
        complete_budget: usize,
    ) -> Option<PartitionChanges> {
        let roots = self.partition.camera_roots(xz, load_radius, keep_radius, &self.roots)?;
        self.update(&roots, submit_budget, complete_budget)
    }

    /// Request current and predicted camera cells in priority order. Invalid
    /// positions leave the stream unchanged. The caller supplies the prediction.
    pub fn update_camera_with_prefetch(
        &mut self,
        xz: DVec2,
        predicted: Option<DVec2>,
        load_radius: u32,
        keep_radius: u32,
        submit_budget: usize,
        complete_budget: usize,
    ) -> Option<PartitionChanges> {
        let roots = self.partition.camera_roots_with_prefetch(xz, predicted, load_radius, keep_radius, &self.roots)?;
        // Reuse the selected roots to avoid scanning the partition again.
        // Retained roots may include earlier predictions, so prioritize only
        // those inside the immediate load radius.
        let center = self.partition.cell_at(xz)?;
        let current: Vec<_> = roots
            .iter()
            .copied()
            .filter(|cell| {
                (i64::from(cell.x) - i64::from(center.x)).abs() <= i64::from(load_radius)
                    && (i64::from(cell.z) - i64::from(center.z)).abs() <= i64::from(load_radius)
            })
            .collect();
        self.update_prioritized(&roots, &current, submit_budget, complete_budget)
    }

    /// Prefetch along the predicted path, including cells between the camera
    /// and its destination. Current cells retain submission priority.
    pub fn update_camera_with_corridor(
        &mut self,
        xz: DVec2,
        predicted: DVec2,
        load_radius: u32,
        keep_radius: u32,
        submit_budget: usize,
        complete_budget: usize,
    ) -> Option<PartitionChanges> {
        let current = self.partition.camera_roots(xz, load_radius, load_radius, &[])?;
        let roots = self.partition.camera_roots_with_corridor(xz, predicted, load_radius, keep_radius, &self.roots)?;
        self.update_prioritized(&roots, &current, submit_budget, complete_budget)
    }

    /// Sample camera motion and prioritize predicted cells during streaming.
    /// `delta_seconds` is elapsed time since the previous sample.
    /// Invalid samples or partition selections leave the predictor unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn update_camera_predicted(
        &mut self,
        predictor: &mut crate::camera_prediction::CameraPredictor,
        xz: DVec2,
        delta_seconds: f64,
        load_radius: u32,
        keep_radius: u32,
        submit_budget: usize,
        complete_budget: usize,
    ) -> Option<(PartitionChanges, crate::camera_prediction::MotionPrediction)> {
        use crate::camera_prediction::MotionPrediction;
        let mut next = predictor.clone();
        let motion = next.sample(xz, delta_seconds)?;
        let predicted = match motion {
            MotionPrediction::Tracking(point) => Some(point),
            MotionPrediction::Initial | MotionPrediction::Discontinuity => None,
        };
        let changes =
            self.update_camera_with_prefetch(xz, predicted, load_radius, keep_radius, submit_budget, complete_budget)?;
        *predictor = next;
        Some((changes, motion))
    }

    /// Predict camera motion and request the entire travel corridor.
    /// Invalid samples or oversized corridors leave both states unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn update_camera_predicted_corridor(
        &mut self,
        predictor: &mut crate::camera_prediction::CameraPredictor,
        xz: DVec2,
        delta_seconds: f64,
        load_radius: u32,
        keep_radius: u32,
        submit_budget: usize,
        complete_budget: usize,
    ) -> Option<(PartitionChanges, crate::camera_prediction::MotionPrediction)> {
        use crate::camera_prediction::MotionPrediction;
        let mut next = predictor.clone();
        let motion = next.sample(xz, delta_seconds)?;
        let changes = match motion {
            MotionPrediction::Tracking(predicted) => self.update_camera_with_corridor(
                xz,
                predicted,
                load_radius,
                keep_radius,
                submit_budget,
                complete_budget,
            )?,
            MotionPrediction::Initial | MotionPrediction::Discontinuity => {
                self.update_camera_with_prefetch(xz, None, load_radius, keep_radius, submit_budget, complete_budget)?
            }
        };
        *predictor = next;
        Some((changes, motion))
    }

    /// Request a corridor using a caller-selected forecast horizon.
    /// Invalid horizons or rejected corridors leave predictor state unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn update_camera_forecast_corridor(
        &mut self,
        predictor: &mut crate::camera_prediction::CameraPredictor,
        xz: DVec2,
        delta_seconds: f64,
        horizon_seconds: f64,
        load_radius: u32,
        keep_radius: u32,
        budget: StreamWorkBudget,
    ) -> Option<(PartitionChanges, crate::camera_prediction::MotionPrediction)> {
        use crate::camera_prediction::MotionPrediction;
        if !horizon_seconds.is_finite() || horizon_seconds < 0. {
            return None;
        }
        let mut next = predictor.clone();
        let motion = match next.sample(xz, delta_seconds)? {
            MotionPrediction::Tracking(_) => MotionPrediction::Tracking(next.forecast(horizon_seconds)?),
            other => other,
        };
        let changes = match motion {
            MotionPrediction::Tracking(predicted) => self.update_camera_with_corridor(
                xz,
                predicted,
                load_radius,
                keep_radius,
                budget.submit,
                budget.complete,
            )?,
            MotionPrediction::Initial | MotionPrediction::Discontinuity => {
                self.update_camera_with_prefetch(xz, None, load_radius, keep_radius, budget.submit, budget.complete)?
            }
        };
        *predictor = next;
        Some((changes, motion))
    }

    /// Use measured read latency to choose a forecast horizon and frame time
    /// to choose work limits. Rejected updates preserve both controllers.
    #[allow(clippy::too_many_arguments)]
    pub fn update_camera_latency_adaptive(
        &mut self,
        predictor: &mut crate::camera_prediction::CameraPredictor,
        controller: &mut StreamWorkController,
        xz: DVec2,
        delta_seconds: f64,
        frame: Duration,
        horizon_bounds: (Duration, Duration),
        margin: Duration,
        load_radius: u32,
        keep_radius: u32,
    ) -> Option<(PartitionChanges, crate::camera_prediction::MotionPrediction, Duration)> {
        let horizon = self.prefetch_horizon(horizon_bounds.0, horizon_bounds.1, margin)?;
        let mut next = controller.clone();
        let budget = next.observe(frame);
        let (changes, motion) = self.update_camera_forecast_corridor(
            predictor,
            xz,
            delta_seconds,
            horizon.as_secs_f64(),
            load_radius,
            keep_radius,
            budget,
        )?;
        *controller = next;
        Some((changes, motion, horizon))
    }

    /// Combine predicted corridor streaming with frame-time work limits.
    /// Rejected updates preserve both the predictor and work controller.
    #[allow(clippy::too_many_arguments)]
    pub fn update_camera_adaptive_corridor(
        &mut self,
        predictor: &mut crate::camera_prediction::CameraPredictor,
        controller: &mut StreamWorkController,
        xz: DVec2,
        delta_seconds: f64,
        frame: Duration,
        load_radius: u32,
        keep_radius: u32,
    ) -> Option<(PartitionChanges, crate::camera_prediction::MotionPrediction)> {
        let mut next = controller.clone();
        let budget = next.observe(frame);
        let result = self.update_camera_predicted_corridor(
            predictor,
            xz,
            delta_seconds,
            load_radius,
            keep_radius,
            budget.submit,
            budget.complete,
        )?;
        *controller = next;
        Some(result)
    }

    /// Current roots in submission priority order.
    pub fn roots(&self) -> &[Cell] {
        &self.roots
    }

    /// Update desired roots, poll at most `complete_budget` results and submit
    /// at most `submit_budget` reads. Unknown roots leave the current state intact.
    pub fn update(&mut self, roots: &[Cell], submit_budget: usize, complete_budget: usize) -> Option<PartitionChanges> {
        self.update_prioritized(roots, &[], submit_budget, complete_budget)
    }

    fn update_prioritized(
        &mut self,
        roots: &[Cell],
        preferred: &[Cell],
        submit_budget: usize,
        complete_budget: usize,
    ) -> Option<PartitionChanges> {
        self.collect_retired();
        let new_selection = if roots != self.roots || preferred != self.preferred_roots {
            let mut cells = self.partition.prioritized_cells(preferred)?;
            let mut seen: BTreeSet<_> = cells.iter().copied().collect();
            cells.extend(self.partition.prioritized_cells(roots)?.into_iter().filter(|cell| seen.insert(*cell)));
            let mut wanted = BTreeSet::new();
            let mut priority = Vec::new();
            for cell in cells {
                for name in &self.partition.manifest(cell)?.assets {
                    if wanted.insert(name.clone()) {
                        priority.push(name.clone());
                    }
                }
            }
            Some((wanted, priority))
        } else {
            None
        };
        let new_wanted = new_selection.map(|(wanted, priority)| {
            if self.priority != priority {
                self.blocked.clear();
                if !self.pending_names.is_empty() {
                    for (rank, name) in priority.iter().enumerate() {
                        if let Some(&ticket) = self.pending_names.get(name) {
                            self.loader.reprioritize(ticket, rank);
                        }
                    }
                }
            }
            self.priority = priority;
            wanted
        });
        self.frame = self.frame.saturating_add(1);
        let mut changes = PartitionChanges::default();
        if let Some(wanted) = new_wanted.filter(|wanted| *wanted != self.wanted) {
            self.stalled_frames = 0;
            self.blocked.clear();
            self.retry.retain(|name, _| wanted.contains(name));
            for (&ticket, read) in &mut self.pending {
                if !wanted.contains(&read.name) {
                    self.loader.cancel(ticket);
                    read.cancelled = true;
                }
            }
            let mut released: Vec<_> = self.resident.keys().filter(|name| !wanted.contains(*name)).cloned().collect();
            released.sort_unstable();
            for name in released {
                if self.release_resident(&name) {
                    changes.released.push(name);
                }
            }
            self.wanted = wanted;
        }
        if roots != self.roots {
            self.roots.clear();
            self.roots.extend_from_slice(roots);
        }
        if preferred != self.preferred_roots {
            self.preferred_roots.clear();
            self.preferred_roots.extend_from_slice(preferred);
        }
        self.loader.poll_into(complete_budget, &mut self.completions);
        let mut completions = std::mem::take(&mut self.completions);
        for done in completions.drain(..) {
            let Some(read) = self.pending.remove(&done.ticket) else { continue };
            let name = read.name;
            self.pending_names.remove(&name);
            // A read cancelled for an earlier selection cannot satisfy a later
            // request, even if the worker completed before cancellation.
            if read.cancelled || !self.wanted.contains(&name) {
                continue;
            }
            match done.outcome {
                Outcome::Loaded(bytes) => {
                    if bytes.len() > self.max_bytes - self.resident_bytes {
                        if let Some(evictions) = self.eviction_plan(&name, bytes.len()) {
                            for evicted in evictions {
                                if self.release_resident(&evicted) {
                                    self.blocked.insert(evicted.clone());
                                    changes.budget_blocked.push(evicted.clone());
                                    changes.released.push(evicted);
                                }
                            }
                        }
                    }
                    if bytes.len() <= self.max_bytes - self.resident_bytes {
                        self.record_latency(read.submitted.elapsed());
                        self.resident_bytes += bytes.len();
                        self.resident_capacity_bytes = self.resident_capacity_bytes.saturating_add(bytes.capacity());
                        self.retry.remove(&name);
                        changes.loaded.push(name.clone());
                        self.resident.insert(name, Arc::new(bytes));
                        self.advance_residency_revision();
                    } else {
                        self.blocked.insert(name.clone());
                        changes.budget_blocked.push(name);
                    }
                }
                Outcome::Missing => {
                    self.retry.insert(name.clone(), Retry { attempts: 0, next_frame: u64::MAX, missing: true });
                    changes.missing.push(name);
                }
                Outcome::Failed(error) => {
                    let attempts = self.retry.get(&name).map_or(1, |r| r.attempts.saturating_add(1));
                    let delay = 60u64 << attempts.saturating_sub(1).min(6);
                    self.retry.insert(
                        name.clone(),
                        Retry { attempts, next_frame: self.frame.saturating_add(delay), missing: false },
                    );
                    changes.failure_details.push((name.clone(), error.kind()));
                    changes.failed.push(name);
                }
                Outcome::Cancelled => {}
            }
        }
        self.completions = completions;
        // A reduced budget takes effect as outstanding reads drain. Keep the
        // loader's reservation limit synchronized without cancelling reads.
        let budget = self.in_flight_budget.max(self.loader.reserved_bytes());
        self.loader.set_byte_budget(budget);
        let available =
            if self.loader.reserved_bytes() > self.in_flight_budget { 0 } else { self.loader.available_capacity() };
        // Submit directly from the priority list to avoid allocating a
        // temporary candidate list on every streaming frame.
        let mut submitted = 0;
        for (rank, name) in self.priority.iter().enumerate() {
            if submitted == submit_budget.min(available) {
                break;
            }
            if self.resident.contains_key(name)
                || self.pending_names.contains_key(name)
                || self.blocked.contains(name)
                || self.retry.get(name).is_some_and(|r| r.missing || r.next_frame > self.frame)
            {
                continue;
            }
            let Some(ticket) = self.loader.request_ranked(name.clone(), self.max_asset, rank) else { break };
            self.pending_names.insert(name.clone(), ticket);
            changes.submitted.push(name.clone());
            self.pending
                .insert(ticket, PendingRead { name: name.clone(), submitted: Instant::now(), cancelled: false });
            submitted += 1;
        }
        if self.wanted.len() == self.resident.len() || !changes.loaded.is_empty() {
            self.stalled_frames = 0;
        } else {
            self.stalled_frames = self.stalled_frames.saturating_add(1);
        }
        Some(changes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::CellManifest;
    use glam::DVec2;

    #[test]
    fn adaptive_camera_rejects_invalid_samples_without_advancing_state() {
        use crate::camera_prediction::{CameraPredictor, MotionPrediction, PredictionConfig};
        let cells = (0..=8).map(|x| (Cell { x, z: 0 }, CellManifest::default())).collect();
        let partition = WorldPartition::new(DVec2::ZERO, 1., cells).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let mut predictor = CameraPredictor::new(PredictionConfig {
            horizon_seconds: 2.,
            max_distance: 5.,
            teleport_distance: 10.,
            smoothing_seconds: 0.,
            max_sample_seconds: 2.,
        })
        .unwrap();
        let mut controller =
            StreamWorkController::new(Duration::from_millis(16), StreamWorkBudget { submit: 4, complete: 4 }).unwrap();
        let before = controller.clone();
        assert!(stream
            .update_camera_adaptive_corridor(
                &mut predictor,
                &mut controller,
                DVec2::splat(f64::NAN),
                1.,
                Duration::from_millis(30),
                0,
                0
            )
            .is_none());
        assert_eq!(controller, before);
        let (_, motion) = stream
            .update_camera_adaptive_corridor(
                &mut predictor,
                &mut controller,
                DVec2::new(0.5, 0.5),
                1.,
                Duration::from_millis(30),
                0,
                0,
            )
            .unwrap();
        assert_eq!(motion, MotionPrediction::Initial);
        let (_, motion) = stream
            .update_camera_adaptive_corridor(
                &mut predictor,
                &mut controller,
                DVec2::new(1.5, 0.5),
                1.,
                Duration::from_millis(30),
                0,
                0,
            )
            .unwrap();
        assert!(matches!(motion, MotionPrediction::Tracking(_)));
        assert!(stream.roots().contains(&Cell { x: 2, z: 0 }));
        assert_eq!(controller.budget(), StreamWorkBudget { submit: 4, complete: 4 });
        controller.observe(Duration::from_millis(30));
        assert_eq!(controller.budget(), StreamWorkBudget { submit: 2, complete: 2 });
    }

    #[test]
    fn forecast_corridor_uses_requested_horizon_and_rejects_invalid_input() {
        use crate::camera_prediction::{CameraPredictor, MotionPrediction, PredictionConfig};
        let cells = (0..=8).map(|x| (Cell { x, z: 0 }, CellManifest::default())).collect();
        let partition = WorldPartition::new(DVec2::ZERO, 1., cells).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let mut predictor = CameraPredictor::new(PredictionConfig {
            horizon_seconds: 1.,
            max_distance: 5.,
            teleport_distance: 10.,
            smoothing_seconds: 0.,
            max_sample_seconds: 2.,
        })
        .unwrap();
        let budget = StreamWorkBudget { submit: 0, complete: 0 };
        stream.update_camera_forecast_corridor(&mut predictor, DVec2::new(0.5, 0.5), 1., 3., 0, 0, budget).unwrap();
        assert!(stream.update_camera_forecast_corridor(&mut predictor, DVec2::X, 1., f64::NAN, 0, 0, budget).is_none());
        let (_, motion) =
            stream.update_camera_forecast_corridor(&mut predictor, DVec2::new(1.5, 0.5), 1., 3., 0, 0, budget).unwrap();
        assert_eq!(motion, MotionPrediction::Tracking(DVec2::new(4.5, 0.5)));
        assert!(stream.roots().contains(&Cell { x: 3, z: 0 }));
        assert!(stream.roots().contains(&Cell { x: 4, z: 0 }));
    }

    #[test]
    fn work_controller_adapts_with_hysteresis_and_bounds() {
        let maximum = StreamWorkBudget { submit: 8, complete: 4 };
        let target = Duration::from_millis(16);
        assert!(StreamWorkController::new(Duration::ZERO, maximum).is_none());
        assert!(StreamWorkController::new(target, StreamWorkBudget { submit: 0, complete: 1 }).is_none());
        let mut controller = StreamWorkController::new(target, maximum).unwrap();
        for _ in 0..2 {
            assert_eq!(controller.observe(Duration::from_millis(20)), maximum);
        }
        assert_eq!(controller.observe(Duration::from_millis(20)), StreamWorkBudget { submit: 4, complete: 2 });
        for _ in 0..7 {
            controller.observe(Duration::from_millis(8));
        }
        assert_eq!(controller.budget(), StreamWorkBudget { submit: 4, complete: 2 });
        assert_eq!(controller.observe(Duration::from_millis(8)), StreamWorkBudget { submit: 5, complete: 3 });
        for _ in 0..100 {
            controller.observe(Duration::from_millis(20));
        }
        assert_eq!(controller.budget(), StreamWorkBudget { submit: 1, complete: 1 });
        for _ in 0..100 {
            controller.observe(Duration::from_millis(8));
        }
        assert_eq!(controller.budget(), maximum);
    }

    #[test]
    fn rejected_adaptive_update_preserves_controller() {
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![]).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let mut controller =
            StreamWorkController::new(Duration::from_millis(16), StreamWorkBudget { submit: 4, complete: 4 }).unwrap();
        let before = controller.clone();
        assert!(stream
            .update_adaptive(&[Cell { x: 123, z: 456 }], &mut controller, Duration::from_millis(30))
            .is_none());
        assert_eq!(controller, before);
        assert!(stream.update_adaptive(&[], &mut controller, Duration::from_millis(30)).is_some());
        assert_ne!(controller, before);
    }

    #[test]
    fn retry_failed_preserves_missing_entries_and_attempt_counts() {
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![]).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        stream.retry.insert("failed".into(), Retry { attempts: 3, next_frame: 60, missing: false });
        stream.retry.insert("missing".into(), Retry { attempts: 0, next_frame: u64::MAX, missing: true });
        assert_eq!(stream.retry_failed(), 1);
        assert_eq!(stream.retry_failed(), 0);
        assert_eq!(stream.retry["failed"].next_frame, stream.frame);
        assert_eq!(stream.retry["failed"].attempts, 3);
        assert_eq!(stream.retry["missing"].next_frame, u64::MAX);
    }

    #[test]
    fn changing_budget_releases_low_priority_assets_first() {
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![]).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 12, 4).unwrap();
        stream.priority = vec!["near".into(), "far".into(), "farther".into()];
        for name in &stream.priority {
            let capacity = if name == "far" { 8 } else { 4 };
            let mut payload = Vec::with_capacity(capacity);
            payload.resize(4, 0);
            stream.resident.insert(name.clone(), Arc::new(payload));
        }
        stream.resident_bytes = 12;
        stream.resident_capacity_bytes = stream.resident.values().map(|payload| payload.capacity()).sum();
        let initial_residency_revision = stream.residency_revision();
        assert_eq!(stream.resident_asset_count(), 3);
        let expected_resident_capacity = stream.resident["near"].capacity();
        let expected_retained_capacity = stream.resident["far"].capacity();
        let shared = stream.shared_asset("far").unwrap();
        assert!(Arc::ptr_eq(&shared, &stream.shared_asset("far").unwrap()));
        assert!(stream.set_resident_budget(3).is_none());
        assert_eq!(stream.resident_bytes(), 12);
        let changes = stream.set_resident_budget(4).unwrap();
        assert_eq!(changes.released, ["farther", "far"]);
        assert_eq!(stream.residency_revision(), initial_residency_revision + 2);
        assert_eq!(stream.resident_asset_count(), 1);
        assert_eq!(stream.resident_bytes(), 4);
        assert!(stream.shared_asset("far").is_none());
        assert_eq!(shared.as_slice(), &[0; 4]);
        assert_eq!(stream.retained_evicted_bytes(), 4);
        let memory = stream.payload_memory();
        assert_eq!(memory.resident, 4);
        assert_eq!(memory.resident_capacity, expected_resident_capacity);
        assert_eq!(memory.retained_evicted, 4);
        assert_eq!(memory.retained_evicted_capacity, expected_retained_capacity);
        assert_eq!(memory.resident_limit, 4);
        assert_eq!(
            memory.accounted_upper_bound(),
            memory.partition_manifest
                + memory.resident_capacity
                + memory.retained_evicted_capacity
                + memory.retired_metadata_capacity
                + memory.in_flight_reserved
        );

        drop(shared);
        assert_eq!(stream.retained_evicted_bytes(), 0);
        assert!(stream.asset("near").is_some());
        assert_eq!(stream.stats().budget_blocked, 2);
        assert!(stream.set_resident_budget(12).unwrap().released.is_empty());
        assert_eq!(stream.residency_revision(), initial_residency_revision + 2);
        assert_eq!(stream.resident_asset_count(), 1);
        assert_eq!(stream.stats().budget_blocked, 0);
    }

    #[test]
    fn indexed_read_sizes_share_a_budget_and_stay_charged_until_polled() {
        let path = std::env::temp_dir().join(format!(
            "gv-index-budget-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let entries = BTreeMap::from([
            ("a".into(), vec![1; 1]),
            ("b".into(), vec![2; 64]),
            ("c".into(), vec![3; 192]),
            ("d".into(), vec![4; 1]),
        ]);
        std::fs::write(&path, gv_assets::stream_pack::encode(&entries).unwrap()).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let manifest = CellManifest { assets: entries.keys().cloned().collect(), ..Default::default() };
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![(cell, manifest)]).unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 2, 4, 1024, 256).unwrap();
        assert!(stream.set_in_flight_budget(256));
        assert_eq!(stream.update(&[cell], 1, 0).unwrap().submitted, ["a"]);
        assert_eq!(stream.in_flight_reserved_bytes(), 256);
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.pending_count() != 0 {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 0, 1).unwrap();
            std::thread::yield_now();
        }
        assert_eq!(stream.update(&[cell], 4, 0).unwrap().submitted, ["b", "c"]);
        assert_eq!(stream.in_flight_reserved_bytes(), 256);
        stream.update(&[], 0, 0).unwrap();
        assert_eq!(stream.in_flight_reserved_bytes(), 256);
        while stream.pending_count() != 0 {
            assert!(Instant::now() < deadline);
            assert!(stream.update(&[], 0, 1).unwrap().loaded.is_empty());
            std::thread::yield_now();
        }
        assert_eq!(stream.in_flight_reserved_bytes(), 0);
        assert_eq!(stream.update(&[cell], 4, 0).unwrap().submitted, ["a", "b"]);
        assert_eq!(stream.in_flight_reserved_bytes(), 65);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn in_flight_budget_limits_submissions_until_completions_are_polled() {
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(cell, CellManifest { assets: vec!["a".into(), "b".into(), "c".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 3, 12, 4).unwrap();
        assert!(!stream.set_in_flight_budget(3));
        assert!(stream.set_in_flight_budget(4));
        stream.update(&[cell], 3, 0).unwrap();
        assert_eq!(stream.pending_count(), 1);
        assert_eq!(stream.in_flight_reserved_bytes(), 4);
        stream.update(&[], 3, 0).unwrap();
        assert_eq!(stream.in_flight_reserved_bytes(), 4);
        assert!(stream.set_in_flight_budget(8));
        stream.update(&[cell], 3, 0).unwrap();
        assert_eq!(stream.pending_count(), 2);
        assert_eq!(stream.in_flight_reserved_bytes(), 8);
        assert!(stream.set_in_flight_budget(4));
        stream.update(&[cell], usize::MAX, 0).unwrap();
        assert_eq!(stream.pending_count(), 2);
    }

    #[test]
    fn latency_adaptive_update_commits_only_valid_state() {
        use crate::camera_prediction::{CameraPredictor, MotionPrediction, PredictionConfig};
        let cells = (0..=8).map(|x| (Cell { x, z: 0 }, CellManifest::default())).collect();
        let partition = WorldPartition::new(DVec2::ZERO, 1., cells).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let mut predictor = CameraPredictor::new(PredictionConfig {
            horizon_seconds: 1.,
            max_distance: 5.,
            teleport_distance: 10.,
            smoothing_seconds: 0.,
            max_sample_seconds: 2.,
        })
        .unwrap();
        let mut controller =
            StreamWorkController::new(Duration::from_millis(16), StreamWorkBudget { submit: 4, complete: 4 }).unwrap();
        let before = controller.clone();
        let ms = Duration::from_millis;
        assert!(stream
            .update_camera_latency_adaptive(
                &mut predictor,
                &mut controller,
                DVec2::X,
                1.,
                ms(30),
                (ms(200), ms(20)),
                ms(10),
                0,
                0,
            )
            .is_none());
        assert_eq!(controller, before);
        assert!(predictor.state().previous.is_none());
        stream.record_latency(ms(90));
        let (_, motion, horizon) = stream
            .update_camera_latency_adaptive(
                &mut predictor,
                &mut controller,
                DVec2::new(0.5, 0.5),
                1.,
                ms(30),
                (ms(20), ms(200)),
                ms(10),
                0,
                0,
            )
            .unwrap();
        assert_eq!(motion, MotionPrediction::Initial);
        assert_eq!(horizon, ms(100));
        assert_eq!(predictor.state().previous, Some(DVec2::new(0.5, 0.5)));
    }

    #[test]
    fn prefetch_horizon_uses_bounded_latency_and_fallback() {
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![]).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let ms = Duration::from_millis;
        assert_eq!(stream.prefetch_horizon(ms(20), ms(200), ms(10)), Some(ms(20)));
        assert_eq!(stream.prefetch_horizon(ms(200), ms(20), ms(10)), None);
        for value in 1..=100 {
            stream.record_latency(ms(value));
        }
        assert_eq!(stream.prefetch_horizon(ms(20), ms(200), ms(10)), Some(ms(105)));
        assert_eq!(stream.prefetch_horizon(ms(20), ms(80), Duration::MAX), Some(ms(80)));
    }

    #[test]
    fn latency_window_is_bounded_and_uses_nearest_rank() {
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![]).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        assert!(stream.latency().is_none());
        for ms in 1..=300 {
            stream.record_latency(Duration::from_millis(ms));
        }
        let report = stream.latency().unwrap();
        let mut scratch = Vec::with_capacity(LATENCY_WINDOW);
        let allocation = scratch.as_ptr();
        let reused = stream.latency_with_scratch(&mut scratch).unwrap();
        assert_eq!(
            (reused.samples, reused.p50, reused.p95, reused.maximum),
            (report.samples, report.p50, report.p95, report.maximum)
        );
        assert_eq!(allocation, scratch.as_ptr());
        assert_eq!(report.samples, 256);
        assert_eq!(report.p50, Duration::from_millis(172));
        assert_eq!(report.p95, Duration::from_millis(288));
        assert_eq!(report.maximum, Duration::from_millis(300));
        assert_eq!(stream.latency_p95, Some(report.p95));
        assert_eq!(stream.latency_scratch.capacity(), LATENCY_WINDOW);
    }

    #[test]
    fn pending_diagnostics_include_cancelled_reads_until_polled() {
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(cell, CellManifest { assets: vec!["asset".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        stream.update(&[cell], 1, 0).unwrap();
        assert!(stream.pending_ages(0).is_empty());
        let mut scratch = Vec::with_capacity(4);
        let allocation = scratch.as_ptr();
        stream.pending_ages_into(1, &mut scratch);
        assert_eq!(scratch.len(), 1);
        assert_eq!(allocation, scratch.as_ptr());
        stream.pending_ages_into(0, &mut scratch);
        assert!(scratch.is_empty());
        let reads = stream.pending_ages(1);
        assert_eq!(reads[0].asset, "asset");
        assert!(reads[0].wanted);
        stream.update(&[], 0, 0).unwrap();
        assert!(!stream.pending_ages(1)[0].wanted);
        assert!(stream.pending_ages(1)[0].cancelled);
        stream.update(&[cell], 0, 0).unwrap();
        let read = &stream.pending_ages(1)[0];
        assert!(read.wanted && read.cancelled);
        assert_eq!(stream.cell_report(cell).unwrap().assets[0].1, AssetStreamState::Cancelling);
    }

    #[test]
    fn cancelled_read_is_resubmitted_when_cell_is_wanted_again() {
        let path = std::env::temp_dir().join(format!(
            "gv-cancel-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([("asset".into(), vec![7; 4])])).unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(cell, CellManifest { assets: vec!["asset".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 4, 4).unwrap();
        stream.update(&[cell], 1, 0).unwrap();
        stream.update(&[], 0, 0).unwrap();
        stream.update(&[cell], 1, 0).unwrap();
        assert_eq!(stream.cell_report(cell).unwrap().assets[0].1, AssetStreamState::Cancelling);
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.pending_count() != 0 {
            assert!(Instant::now() < deadline);
            assert!(stream.update(&[cell], 0, 1).unwrap().loaded.is_empty());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(stream.asset("asset").is_none());
        let mut loads = 0;
        while stream.asset("asset").is_none() {
            assert!(Instant::now() < deadline);
            let changes = stream.update(&[cell], 1, 1).unwrap();
            loads += changes.loaded.len();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(loads, 1);
        assert_eq!(stream.asset("asset"), Some([7; 4].as_slice()));
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_diagnostics_return_only_oldest_reads() {
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(cell, CellManifest { assets: vec!["a".into(), "b".into(), "c".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 3, 4, 4).unwrap();
        stream.update(&[cell], 3, 0).unwrap();
        let now = Instant::now();
        for read in stream.pending.values_mut() {
            let seconds = match read.name.as_str() {
                "a" => 1,
                "b" => 3,
                _ => 2,
            };
            read.submitted = now - Duration::from_secs(seconds);
        }
        let names: Vec<_> = stream.pending_ages(2).into_iter().map(|read| read.asset).collect();
        assert_eq!(names, ["b", "c"]);
    }

    #[test]
    fn stalled_frames_reset_when_selection_is_cleared() {
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![(cell, CellManifest { assets: vec!["missing".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        stream.update(&[cell], 0, 0).unwrap();
        stream.update(&[cell], 0, 0).unwrap();
        assert_eq!(stream.stats().stalled_frames, 2);
        stream.update(&[], 0, 0).unwrap();
        assert_eq!(stream.stats().stalled_frames, 0);
    }

    #[test]
    fn higher_priority_asset_evicts_lower_priority_resident() {
        let path = std::env::temp_dir().join(format!(
            "gv-priority-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let pack =
            gv_assets::stream_pack::encode(&BTreeMap::from([("a".into(), vec![1; 4]), ("b".into(), vec![2; 4])]))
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
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 4, 4).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.asset("b").is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[b], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(stream.latency().is_some_and(|latency| latency.samples >= 1));
        let mut released = false;
        while stream.asset("a").is_none() {
            assert!(Instant::now() < deadline);
            let changes = stream.update(&[a, b], 2, 2).unwrap();
            released |= changes.released.iter().any(|s| s == "b");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(released);
        assert_eq!(stream.cell_report(a).unwrap().assets[0].1, AssetStreamState::Resident);
        assert_eq!(stream.cell_report(b).unwrap().assets[0].1, AssetStreamState::BudgetBlocked);
        for _ in 0..5 {
            stream.update(&[a, b], 2, 2).unwrap();
        }
        assert_eq!(stream.resident_bytes(), 4);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    fn segment_gate_checks_corner_neighbors_and_dependencies() {
        let partition = WorldPartition::new(
            DVec2::ZERO,
            10.,
            vec![
                (Cell { x: 0, z: 0 }, CellManifest::default()),
                (Cell { x: 1, z: 1 }, CellManifest::default()),
                (Cell { x: 1, z: 0 }, CellManifest { assets: vec!["terrain".into()], ..Default::default() }),
                (Cell { x: 0, z: 1 }, CellManifest::default()),
            ],
        )
        .unwrap();
        let stream = PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        assert_eq!(stream.position_ready(DVec2::new(1., 1.)), Some(true));
        assert_eq!(stream.position_ready(DVec2::new(19., 19.)), Some(true));
        assert_eq!(stream.segment_ready(DVec2::new(1., 1.), DVec2::new(19., 19.)), Some(false));
        assert_eq!(stream.segment_ready(DVec2::new(19., 19.), DVec2::new(1., 1.)), Some(false));
        assert_eq!(stream.segment_ready(DVec2::new(1., 1.), DVec2::new(-1., 1.)), None);
        let start = DVec2::new(1., 1.);
        let end = DVec2::new(19., 19.);
        let mut visited = BTreeSet::new();
        assert_eq!(
            stream.segment_ready_with(start, end, |cell| {
                visited.insert(cell);
                Some(true)
            }),
            Some(false)
        );
        assert_eq!(visited.len(), 4);
        assert_eq!(
            stream.segment_ready_with(start, end, |cell| {
                if cell == (Cell { x: 0, z: 1 }) {
                    None
                } else {
                    Some(true)
                }
            }),
            None
        );
    }

    #[cfg(feature = "physics")]
    #[test]
    fn segment_physics_gate_requires_explicit_ready_regions() {
        use crate::async_physics::AsyncWorldPhysics;
        use glam::DVec3;
        use gv_terrain::{IVec2Compat, RegionId};
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![(cell, CellManifest::default())]).unwrap();
        let stream = PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 1).unwrap();
        let p = DVec2::ONE;
        let id = RegionId(IVec2Compat { x: 5, y: 8 });
        assert_eq!(stream.segment_physics_ready(p, p, &bridge, |_| Some(vec![id])), Some(false));
        assert_eq!(stream.segment_physics_ready(p, p, &bridge, |_| Some(vec![])), Some(true));
        assert_eq!(stream.segment_physics_ready(p, p, &bridge, |_| None), None);
        bridge.clear(&mut gv_jolt::Physics::new().unwrap());
    }

    #[cfg(feature = "physics")]
    #[test]
    fn traversal_report_deduplicates_missing_resources() {
        use crate::async_physics::AsyncWorldPhysics;
        use glam::DVec3;
        use gv_terrain::{IVec2Compat, RegionId};
        let a = Cell { x: 0, z: 0 };
        let b = Cell { x: 1, z: 0 };
        let manifest = CellManifest { assets: vec!["shared".into()], ..Default::default() };
        let partition = WorldPartition::new(DVec2::ZERO, 10., vec![(a, manifest.clone()), (b, manifest)]).unwrap();
        let stream = PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let bridge = AsyncWorldPhysics::new(DVec3::ZERO, 1, 1).unwrap();
        let id = RegionId(IVec2Compat { x: 2, y: 3 });
        let report = stream
            .traversal_readiness(DVec2::ONE, DVec2::new(11., 1.), &bridge, |cell| {
                if cell == a {
                    Some(vec![id, id])
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(report.missing_assets, vec!["shared"]);
        assert_eq!(report.pending_colliders, vec![id]);
        assert_eq!(report.unmapped_cells, vec![b]);
        assert!(!report.is_ready());
        assert!(stream.traversal_readiness(DVec2::ONE, DVec2::new(-1., 1.), &bridge, |_| Some(vec![])).is_none());
        bridge.clear(&mut gv_jolt::Physics::new().unwrap());
    }

    #[test]
    fn loads_dependencies_releases_and_respects_budget() {
        let path = std::env::temp_dir().join(format!(
            "gv-partition-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([
            ("a".to_owned(), vec![1; 4]),
            ("b".to_owned(), vec![2; 4]),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let a = Cell { x: 0, z: 0 };
        let b = Cell { x: 1, z: 0 };
        let root = Cell { x: 2, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            64.,
            vec![
                (a, CellManifest { assets: vec!["a".into()], ..Default::default() }),
                (b, CellManifest { assets: vec!["b".into()], ..Default::default() }),
                (root, CellManifest { dependencies: vec![a, b], assets: vec![] }),
            ],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 4, 4).unwrap();
        assert_eq!(stream.cell_ready(root), Some(false));
        assert_eq!(stream.cell_ready(Cell { x: 99, z: 0 }), None);
        assert_eq!(stream.position_ready(DVec2::new(130., 1.)), Some(false));
        assert_eq!(stream.position_ready(DVec2::splat(f64::NAN)), None);
        assert_eq!(stream.segment_ready(DVec2::new(1., 1.), DVec2::new(65., 1.)), Some(false));
        assert_eq!(stream.segment_ready(DVec2::ZERO, DVec2::splat(f64::NAN)), None);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut blocked = false;
        while Instant::now() < deadline && !blocked {
            let changes = stream.update(&[root], 2, 2).unwrap();
            blocked = !changes.budget_blocked.is_empty();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(blocked);
        let stats = stream.stats();
        assert_eq!(stats.wanted, 2);
        assert_eq!(stats.resident, 1);
        assert_eq!(stats.budget_blocked, 1);
        assert_eq!(stats.resident_bytes, stats.max_bytes);
        assert_eq!(stream.cell_ready(root), Some(false));
        assert_eq!(stream.cell_ready(a), Some(true));
        assert_eq!(stream.resident_bytes(), 4);
        assert_eq!(stream.asset("a"), Some([1; 4].as_slice()));
        assert!(stream.update(&[Cell { x: 99, z: 0 }], 2, 2).is_none());
        assert_eq!(stream.asset("a"), Some([1; 4].as_slice()));
        let changes = stream.update(&[b], 2, 2).unwrap();
        assert_eq!(changes.released, vec!["a"]);
        while stream.asset("b").is_none() && Instant::now() < deadline {
            stream.update(&[b], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stream.asset("b"), Some([2; 4].as_slice()));
        assert!(stream.cell_report(b).unwrap().is_ready());
        assert_eq!(stream.cell_report(b).unwrap().assets[0].1, AssetStreamState::Resident);
        assert_eq!(stream.cell_ready(b), Some(true));
        assert_eq!(stream.position_ready(DVec2::new(65., 1.)), Some(true));
        assert_eq!(stream.segment_ready(DVec2::new(65., 1.), DVec2::new(70., 2.)), Some(true));
        stream.update(&[], 0, 2).unwrap();
        assert_eq!(stream.resident_bytes(), 0);
        assert_eq!(stream.stats().wanted, 0);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn forecast_submits_current_assets_before_corridor_assets() {
        use crate::camera_prediction::{CameraPredictor, PredictionConfig};
        let path = std::env::temp_dir().join(format!(
            "gv-forecast-{}-{}.pack",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let entries: BTreeMap<_, _> = (0..=4).map(|x| (format!("a{x}"), vec![x as u8])).collect();
        std::fs::write(&path, gv_assets::stream_pack::encode(&entries).unwrap()).unwrap();
        let cells = (0..=4)
            .map(|x| (Cell { x, z: 0 }, CellManifest { assets: vec![format!("a{x}")], ..Default::default() }))
            .collect();
        let partition = WorldPartition::new(DVec2::ZERO, 1., cells).unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 4, 16, 4).unwrap();
        let mut predictor = CameraPredictor::new(PredictionConfig {
            horizon_seconds: 1.,
            max_distance: 5.,
            teleport_distance: 10.,
            smoothing_seconds: 0.,
            max_sample_seconds: 2.,
        })
        .unwrap();
        let no_work = StreamWorkBudget { submit: 0, complete: 0 };
        stream.update_camera_forecast_corridor(&mut predictor, DVec2::new(0.5, 0.5), 1., 3., 0, 0, no_work).unwrap();
        let budget = StreamWorkBudget { submit: 1, complete: 0 };
        let (changes, _) =
            stream.update_camera_forecast_corridor(&mut predictor, DVec2::new(1.5, 0.5), 1., 3., 0, 0, budget).unwrap();
        assert_eq!(changes.submitted, ["a1"]);
        assert!(stream.wanted.contains("a3"));
        let (changes, _) =
            stream.update_camera_forecast_corridor(&mut predictor, DVec2::new(1.5, 0.5), 1., 3., 0, 0, budget).unwrap();
        // With a stationary sample the old corridor is no longer wanted.
        assert!(changes.submitted.is_empty());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn teleport_drops_old_prediction_from_partition_roots() {
        use crate::camera_prediction::{CameraPredictor, MotionPrediction, PredictionConfig};
        let cells = (0..=10).map(|x| (Cell { x, z: 0 }, CellManifest::default())).collect();
        let partition = WorldPartition::new(DVec2::ZERO, 10., cells).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let mut predictor = CameraPredictor::new(PredictionConfig {
            horizon_seconds: 1.,
            max_distance: 20.,
            teleport_distance: 30.,
            smoothing_seconds: 0.,
            max_sample_seconds: 1.,
        })
        .unwrap();
        let (_, first) = stream.update_camera_predicted(&mut predictor, DVec2::new(5., 5.), 1., 0, 0, 0, 0).unwrap();
        assert_eq!(first, MotionPrediction::Initial);
        let mut expected = predictor.clone();
        assert!(stream.update_camera_predicted(&mut predictor, DVec2::new(15., 5.), 1., 2, 1, 0, 0).is_none());
        let (_, tracking) =
            stream.update_camera_predicted(&mut predictor, DVec2::new(15., 5.), 1., 0, 0, 0, 0).unwrap();
        assert_eq!(Some(tracking), expected.sample(DVec2::new(15., 5.), 1.));
        let (_, teleport) =
            stream.update_camera_predicted(&mut predictor, DVec2::new(95., 5.), 1., 0, 0, 0, 0).unwrap();
        assert_eq!(teleport, MotionPrediction::Discontinuity);
        assert_eq!(stream.roots(), &[Cell { x: 9, z: 0 }]);
    }

    #[test]
    fn current_dependencies_precede_predicted_assets() {
        let current = Cell { x: 0, z: 0 };
        let dependency = Cell { x: 10, z: 0 };
        let predicted = Cell { x: 2, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![
                (current, CellManifest { dependencies: vec![dependency], assets: vec!["current".into()] }),
                (dependency, CellManifest { assets: vec!["dependency".into()], ..Default::default() }),
                (predicted, CellManifest { assets: vec!["predicted".into()], ..Default::default() }),
            ],
        )
        .unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        stream.update_camera_with_prefetch(DVec2::splat(0.5), Some(DVec2::new(2.5, 0.5)), 0, 0, 0, 0).unwrap();
        assert_eq!(stream.priority, ["current", "dependency", "predicted"]);
        stream.update_camera_with_prefetch(DVec2::splat(0.5), None, 0, 2, 0, 0).unwrap();
        assert_eq!(stream.priority, ["current", "dependency", "predicted"]);
        stream.update(&[current, predicted], 0, 0).unwrap();
        assert_eq!(stream.priority, ["current", "predicted", "dependency"]);
    }

    #[test]
    fn predicted_cells_follow_current_cells_and_invalid_prediction_preserves_state() {
        let path = std::env::temp_dir().join(format!(
            "gv-prediction-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let cells: Vec<_> = (-2..=3)
            .map(|x| (Cell { x, z: 0 }, CellManifest { assets: vec![format!("asset_{x}")], ..Default::default() }))
            .collect();
        let partition = WorldPartition::new(DVec2::ZERO, 1., cells).unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 4, 16, 4).unwrap();
        stream.update_camera_with_prefetch(DVec2::splat(0.5), Some(DVec2::new(2.5, 0.5)), 1, 1, 0, 0).unwrap();
        assert_eq!(
            stream.roots(),
            &[Cell { x: 0, z: 0 }, Cell { x: -1, z: 0 }, Cell { x: 1, z: 0 }, Cell { x: 2, z: 0 }, Cell { x: 3, z: 0 }]
        );
        let roots = stream.roots().to_vec();
        assert!(stream.update_camera_with_prefetch(DVec2::ZERO, Some(DVec2::splat(f64::NAN)), 1, 1, 1, 1).is_none());
        assert_eq!(stream.roots(), roots);
        drop(stream);
        assert!(!path.exists());
    }

    #[test]
    fn predicted_corridor_streams_intermediate_cells_and_rejects_invalid_samples() {
        use crate::camera_prediction::{CameraPredictor, MotionPrediction, PredictionConfig};
        let cells = (0..=8).map(|x| (Cell { x, z: 0 }, CellManifest::default())).collect();
        let partition = WorldPartition::new(DVec2::ZERO, 1., cells).unwrap();
        let mut stream =
            PartitionStream::new(partition, std::env::temp_dir().join("unused-gv-pack"), 1, 1, 4, 4).unwrap();
        let mut predictor = CameraPredictor::new(PredictionConfig {
            horizon_seconds: 4.,
            max_distance: 10.,
            teleport_distance: 20.,
            smoothing_seconds: 0.,
            max_sample_seconds: 2.,
        })
        .unwrap();
        let (_, first) =
            stream.update_camera_predicted_corridor(&mut predictor, DVec2::new(0.5, 0.5), 1., 0, 0, 0, 0).unwrap();
        assert_eq!(first, MotionPrediction::Initial);
        assert!(stream
            .update_camera_predicted_corridor(&mut predictor, DVec2::new(2.5, 0.5), 0., 0, 0, 0, 0)
            .is_none());
        let (_, motion) =
            stream.update_camera_predicted_corridor(&mut predictor, DVec2::new(1.5, 0.5), 1., 0, 0, 0, 0).unwrap();
        assert_eq!(motion, MotionPrediction::Tracking(DVec2::new(5.5, 0.5)));
        assert_eq!(stream.roots(), &(1..=5).map(|x| Cell { x, z: 0 }).collect::<Vec<_>>());
    }

    #[test]
    fn camera_prioritizes_near_assets_and_preserves_state_on_invalid_input() {
        let path = std::env::temp_dir().join(format!(
            "gv-camera-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([
            ("far".to_owned(), vec![1]),
            ("near".to_owned(), vec![2]),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let near = Cell { x: 0, z: 0 };
        let far = Cell { x: 1, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![
                (far, CellManifest { assets: vec!["far".into()], ..Default::default() }),
                (near, CellManifest { assets: vec!["near".into()], ..Default::default() }),
            ],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 1, 1).unwrap();
        stream.update_camera(DVec2::ZERO, 1, 2, 1, 0).unwrap();
        assert_eq!(stream.roots(), &[near, far]);
        assert!(stream.pending_names.contains_key("near"));
        assert!(stream.update_camera(DVec2::splat(f64::NAN), 1, 2, 1, 0).is_none());
        assert_eq!(stream.roots(), &[near, far]);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_entries_are_not_repeated() {
        let path = std::env::temp_dir().join(format!(
            "gv-partition-missing-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::write(&path, gv_assets::stream_pack::encode(&BTreeMap::new()).unwrap()).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["absent".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 32, 32).unwrap();
        assert_eq!(stream.cell_report(cell).unwrap().assets, vec![("absent".into(), AssetStreamState::Unrequested)]);
        assert_eq!(stream.asset_state("absent"), AssetStreamState::Unrequested);
        stream.update(&[cell], 0, 0).unwrap();
        assert_eq!(stream.cell_report(cell).unwrap().assets[0].1, AssetStreamState::Queued);
        assert_eq!(stream.asset_state("absent"), AssetStreamState::Queued);
        stream.update(&[cell], 1, 0).unwrap();
        assert_eq!(stream.cell_report(cell).unwrap().assets[0].1, AssetStreamState::Loading);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut missing = false;
        while !missing && Instant::now() < deadline {
            missing = !stream.update(&[cell], 1, 1).unwrap().missing.is_empty();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(missing);
        let report = stream.cell_report(cell).unwrap();
        assert_eq!(report.assets[0].1, AssetStreamState::Missing);
        assert_eq!(stream.asset_state("absent"), AssetStreamState::Missing);
        assert!(!report.is_ready());
        assert!(stream.cell_report(Cell { x: 99, z: 0 }).is_none());
        for _ in 0..10 {
            stream.update(&[cell], 1, 1).unwrap();
        }
        assert_eq!(stream.pending_count(), 0);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
