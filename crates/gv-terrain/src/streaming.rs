//! CPU request planning for terrain regions. Loading is owned by the caller.
use crate::{IVec2Compat, RegionId};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

// Tickets can cross worker boundaries. Distinguish independent streamers too.
static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

fn allocate_stream_id() -> Option<u64> {
    let mut id = NEXT_STREAM_ID.load(Ordering::Relaxed);
    loop {
        match NEXT_STREAM_ID.compare_exchange_weak(id, id.checked_add(1)?, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(id),
            Err(current) => id = current,
        }
    }
}

/// Identifies one attempt, including retries for the same region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadTicket {
    pub region: RegionId,
    generation: u64,
    stream_id: u64,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct StreamPlan {
    pub load: Vec<RegionId>,
    pub unload: Vec<RegionId>,
}

pub struct RegionStreamer {
    resident: HashSet<RegionId>,
    pending: HashMap<RegionId, u64>,
    generation: u64,
    stream_id: u64,
    load_radius: i32,
    keep_radius: i32,
    candidate_scratch: Vec<RegionId>,
    candidate_heap_scratch: BinaryHeap<(i64, i32, i32)>,
}

impl RegionStreamer {
    /// The keep radius provides hysteresis around the load radius.
    pub fn new(load_radius: u32, keep_radius: u32) -> Option<Self> {
        if load_radius > keep_radius || keep_radius > 64 {
            return None;
        }
        let stream_id = allocate_stream_id()?;
        Some(Self {
            resident: HashSet::new(),
            pending: HashMap::new(),
            generation: 0,
            stream_id,
            load_radius: load_radius as i32,
            keep_radius: keep_radius as i32,
            candidate_scratch: Vec::new(),
            candidate_heap_scratch: BinaryHeap::new(),
        })
    }

    /// Call only after a region has actually loaded.
    pub fn mark_loaded(&mut self, id: RegionId) {
        self.pending.remove(&id);
        self.resident.insert(id);
    }

    /// Reserve requests before handing them to an asynchronous loader.
    pub fn reserve(&mut self, center: RegionId, budget: usize, max_pending: usize) -> Vec<LoadTicket> {
        let mut tickets = Vec::new();
        self.reserve_into(center, budget, max_pending, &mut tickets);
        tickets
    }

    /// Reserve requests into caller-owned storage, retaining ticket capacity.
    pub fn reserve_into(&mut self, center: RegionId, budget: usize, max_pending: usize, tickets: &mut Vec<LoadTicket>) {
        tickets.clear();
        let available = budget.min(max_pending.saturating_sub(self.pending.len()));
        load_candidates_into(
            &self.resident,
            &self.pending,
            (self.load_radius, self.keep_radius),
            center,
            available,
            None,
            (&mut self.candidate_scratch, &mut self.candidate_heap_scratch),
        );
        reserve_candidates_into(
            &mut self.pending,
            &mut self.generation,
            self.stream_id,
            &self.candidate_scratch,
            tickets,
        );
    }

    /// Reserve the center alone when it is missing, before speculative requests.
    pub fn reserve_center(&mut self, center: RegionId, max_pending: usize) -> Option<LoadTicket> {
        let mut tickets = Vec::new();
        self.reserve_center_into(center, max_pending, &mut tickets);
        tickets.pop()
    }

    /// Reserve the center into reusable caller-owned ticket storage.
    pub fn reserve_center_into(&mut self, center: RegionId, max_pending: usize, tickets: &mut Vec<LoadTicket>) {
        tickets.clear();
        if self.pending.len() >= max_pending || self.resident.contains(&center) || self.pending.contains_key(&center) {
            return;
        }
        if tickets.try_reserve(1).is_err() || self.pending.try_reserve(1).is_err() {
            return;
        }
        let Some(generation) = self.generation.checked_add(1) else { return };
        self.generation = generation;
        self.pending.insert(center, generation);
        tickets.push(LoadTicket { region: center, generation, stream_id: self.stream_id });
    }

    /// Reserve ahead of the camera while keeping every request inside its keep radius.
    pub fn reserve_prefetch(
        &mut self,
        center: RegionId,
        ahead: RegionId,
        budget: usize,
        max_pending: usize,
    ) -> Vec<LoadTicket> {
        let mut tickets = Vec::new();
        self.reserve_prefetch_into(center, ahead, budget, max_pending, &mut tickets);
        tickets
    }

    /// Reserve predicted requests into caller-owned storage, retaining ticket capacity.
    pub fn reserve_prefetch_into(
        &mut self,
        center: RegionId,
        ahead: RegionId,
        budget: usize,
        max_pending: usize,
        tickets: &mut Vec<LoadTicket>,
    ) {
        tickets.clear();
        let available = budget.min(max_pending.saturating_sub(self.pending.len()));
        if available == 0 {
            return;
        }
        let ahead = self.prefetch_center(center, ahead);
        load_candidates_into(
            &self.resident,
            &self.pending,
            (self.load_radius, self.keep_radius),
            ahead,
            available,
            Some(center),
            (&mut self.candidate_scratch, &mut self.candidate_heap_scratch),
        );
        reserve_candidates_into(
            &mut self.pending,
            &mut self.generation,
            self.stream_id,
            &self.candidate_scratch,
            tickets,
        );
    }

    fn prefetch_center(&self, center: RegionId, ahead: RegionId) -> RegionId {
        let clamp_axis = |value: i32, anchor: i32| {
            let anchor = i64::from(anchor);
            i64::from(value).clamp(anchor - i64::from(self.keep_radius), anchor + i64::from(self.keep_radius)) as i32
        };
        RegionId(IVec2Compat { x: clamp_axis(ahead.0.x, center.0.x), y: clamp_axis(ahead.0.y, center.0.y) })
    }

    /// Dispatch the camera center first, then predicted candidates, then
    /// nearby terrain. Old requests outside both load areas run last.
    pub fn dispatch_rank(&self, id: RegionId, center: RegionId, ahead: Option<RegionId>) -> usize {
        if id == center {
            return 0;
        }
        let radius = self.load_radius as usize;
        let distance = |anchor: RegionId| {
            let dx = id.0.x.abs_diff(anchor.0.x) as usize;
            let dy = id.0.y.abs_diff(anchor.0.y) as usize;
            (dx.max(dy) <= radius).then(|| dx * dx + dy * dy)
        };
        if let Some(d) = ahead.and_then(|target| distance(self.prefetch_center(center, target))) {
            return 1 + d;
        }
        distance(center).map_or(usize::MAX, |d| 2 + 2 * radius * radius + d)
    }

    /// Keep only the nearest requested candidates while scanning the load area.
    fn load_candidates(&self, center: RegionId, budget: usize, keep_center: Option<RegionId>) -> Vec<RegionId> {
        let mut candidates = Vec::new();
        load_candidates_into(
            &self.resident,
            &self.pending,
            (self.load_radius, self.keep_radius),
            center,
            budget,
            keep_center,
            (&mut candidates, &mut BinaryHeap::new()),
        );
        candidates
    }

    /// Retained capacity used by nearest-region reservation planning.
    pub fn scratch_capacity_bytes(&self) -> usize {
        self.candidate_scratch.capacity().saturating_mul(std::mem::size_of::<RegionId>()).saturating_add(
            self.candidate_heap_scratch.capacity().saturating_mul(std::mem::size_of::<(i64, i32, i32)>()),
        )
    }

    /// Accept only the current attempt. A failed attempt becomes eligible for retry.
    pub fn complete(&mut self, ticket: LoadTicket, success: bool) -> bool {
        if !self.is_pending(ticket) {
            return false;
        }
        self.pending.remove(&ticket.region);
        if success {
            self.resident.insert(ticket.region);
        }
        true
    }

    /// Whether a completion still belongs to the current request generation.
    pub fn is_pending(&self, ticket: LoadTicket) -> bool {
        ticket.stream_id == self.stream_id && self.pending.get(&ticket.region) == Some(&ticket.generation)
    }

    /// Invalidate requests outside the keep radius. The loader can cancel returned work.
    pub fn cancel_outside(&mut self, center: RegionId) -> Vec<LoadTicket> {
        let mut cancelled = Vec::new();
        self.cancel_outside_into(center, &mut cancelled);
        cancelled
    }

    /// Cancel outside requests into caller-owned storage, retaining its capacity.
    pub fn cancel_outside_into(&mut self, center: RegionId, cancelled: &mut Vec<LoadTicket>) {
        cancelled.clear();
        let outside = self
            .pending
            .keys()
            .filter(|region| {
                let dx = (i64::from(region.0.x) - i64::from(center.0.x)).abs();
                let dy = (i64::from(region.0.y) - i64::from(center.0.y)).abs();
                dx.max(dy) > i64::from(self.keep_radius)
            })
            .count();
        if cancelled.try_reserve_exact(outside).is_err() {
            return;
        }
        for (&region, &generation) in &self.pending {
            let dx = (i64::from(region.0.x) - i64::from(center.0.x)).abs();
            let dy = (i64::from(region.0.y) - i64::from(center.0.y)).abs();
            if dx.max(dy) > i64::from(self.keep_radius) {
                cancelled.push(LoadTicket { region, generation, stream_id: self.stream_id });
            }
        }
        cancelled.sort_unstable_by_key(|t| (t.region.0.x, t.region.0.y));
        for ticket in cancelled.iter() {
            self.pending.remove(&ticket.region);
        }
    }

    /// Call after releasing the region's resources.
    pub fn mark_unloaded(&mut self, id: RegionId) {
        self.resident.remove(&id);
    }

    /// List resident regions outside the keep radius in stable coordinate order.
    pub fn unload_candidates(&self, center: RegionId) -> Vec<RegionId> {
        let mut unload = Vec::new();
        self.unload_candidates_into(center, &mut unload);
        unload
    }

    /// List unload candidates into caller-owned storage, retaining its capacity.
    pub fn unload_candidates_into(&self, center: RegionId, unload: &mut Vec<RegionId>) {
        unload.clear();
        let distance = |id: RegionId| {
            let dx = i64::from(id.0.x) - i64::from(center.0.x);
            let dy = i64::from(id.0.y) - i64::from(center.0.y);
            dx.abs().max(dy.abs())
        };
        let outside = self.resident.iter().filter(|&&id| distance(id) > i64::from(self.keep_radius)).count();
        if unload.try_reserve_exact(outside).is_err() {
            return;
        }
        unload.extend(self.resident.iter().copied().filter(|&id| distance(id) > i64::from(self.keep_radius)));
        unload.sort_unstable_by_key(|id| (id.0.x, id.0.y));
    }

    /// Plan new requests, nearest first, and list regions to unload.
    pub fn plan(&self, center: RegionId, load_budget: usize) -> StreamPlan {
        StreamPlan { load: self.load_candidates(center, load_budget, None), unload: self.unload_candidates(center) }
    }
}

fn reserve_candidates_into(
    pending: &mut HashMap<RegionId, u64>,
    generation: &mut u64,
    stream_id: u64,
    candidates: &[RegionId],
    tickets: &mut Vec<LoadTicket>,
) {
    if tickets.try_reserve(candidates.len()).is_err() || pending.try_reserve(candidates.len()).is_err() {
        tickets.clear();
        return;
    }
    let Some(end_generation) = u64::try_from(candidates.len()).ok().and_then(|count| generation.checked_add(count))
    else {
        tickets.clear();
        return;
    };
    for &region in candidates {
        *generation += 1;
        pending.insert(region, *generation);
        tickets.push(LoadTicket { region, generation: *generation, stream_id });
    }
    debug_assert_eq!(*generation, end_generation);
}

fn load_candidates_into(
    resident: &HashSet<RegionId>,
    pending: &HashMap<RegionId, u64>,
    (load_radius, keep_radius): (i32, i32),
    center: RegionId,
    budget: usize,
    keep_center: Option<RegionId>,
    (candidates, nearest): (&mut Vec<RegionId>, &mut BinaryHeap<(i64, i32, i32)>),
) {
    candidates.clear();
    nearest.clear();
    if budget == 0 {
        return;
    }
    if budget == 1
        && !resident.contains(&center)
        && !pending.contains_key(&center)
        && keep_center.is_none_or(|keep| {
            (i64::from(center.0.x) - i64::from(keep.0.x)).abs().max((i64::from(center.0.y) - i64::from(keep.0.y)).abs())
                <= i64::from(keep_radius)
        })
    {
        if candidates.try_reserve(1).is_ok() {
            candidates.push(center);
        }
        return;
    }
    let side = load_radius as usize * 2 + 1;
    let capacity = budget.min(side * side);
    if candidates.try_reserve(capacity).is_err() {
        return;
    }
    if nearest.try_reserve(capacity).is_err() {
        return;
    }
    for ring in 0..=load_radius {
        let horizontal =
            (-ring..=ring).map(|x| (x, -ring)).chain((-ring..=ring).filter(|_| ring > 0).map(|x| (x, ring)));
        let vertical = (-ring + 1..ring).flat_map(|y| [(-ring, y), (ring, y)]);
        for (dx, dy) in horizontal.chain(vertical) {
            let (Some(x), Some(y)) = (center.0.x.checked_add(dx), center.0.y.checked_add(dy)) else { continue };
            if keep_center.is_some_and(|keep| {
                (i64::from(x) - i64::from(keep.0.x)).abs().max((i64::from(y) - i64::from(keep.0.y)).abs())
                    > i64::from(keep_radius)
            }) {
                continue;
            }
            let id = RegionId(IVec2Compat { x, y });
            if resident.contains(&id) || pending.contains_key(&id) {
                continue;
            }
            let candidate = (i64::from(dx).pow(2) + i64::from(dy).pow(2), x, y);
            if nearest.len() < budget {
                nearest.push(candidate);
            } else if nearest.peek().is_some_and(|worst| candidate < *worst) {
                nearest.pop();
                nearest.push(candidate);
            }
        }
        if nearest.len() == budget && nearest.peek().is_some_and(|worst| worst.0 < i64::from(ring + 1).pow(2)) {
            break;
        }
    }
    while let Some((_, x, y)) = nearest.pop() {
        candidates.push(RegionId(IVec2Compat { x, y }));
    }
    candidates.reverse();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(x: i32, y: i32) -> RegionId {
        RegionId(IVec2Compat { x, y })
    }

    #[test]
    fn single_request_prefers_center_and_respects_pending_and_keep_band() {
        let mut stream = RegionStreamer::new(2, 3).unwrap();
        let center = id(0, 0);
        assert_eq!(stream.plan(center, 1).load, [center]);
        let ticket = stream.reserve(center, 1, 4).pop().unwrap();
        assert_eq!(ticket.region, center);
        assert_ne!(stream.plan(center, 1).load, [center]);
        assert!(stream.load_candidates(id(20, 20), 1, Some(center)).is_empty());
    }

    #[test]
    fn prioritizes_loads_and_retains_regions_in_keep_band() {
        let mut stream = RegionStreamer::new(1, 2).unwrap();
        let plan = stream.plan(id(0, 0), 2);
        assert_eq!(plan.load[0], id(0, 0));
        assert_eq!(plan.load.len(), 2);
        stream.mark_loaded(id(0, 0));
        assert!(stream.plan(id(2, 0), 0).unload.is_empty());
        assert_eq!(stream.plan(id(3, 0), 0).unload, vec![id(0, 0)]);
        stream.mark_unloaded(id(0, 0));
        assert!(stream.plan(id(3, 0), 0).unload.is_empty());
    }

    #[test]
    fn handles_world_edges_and_invalid_radii() {
        assert!(RegionStreamer::new(2, 1).is_none());
        assert!(RegionStreamer::new(1, 65).is_none());
        let stream = RegionStreamer::new(1, 1).unwrap();
        assert_eq!(stream.plan(id(i32::MAX, i32::MIN), 20).load.len(), 4);
    }

    #[test]
    fn reservations_limit_concurrency_and_reject_stale_results() {
        let mut stream = RegionStreamer::new(0, 1).unwrap();
        let first = stream.reserve(id(0, 0), 5, 1)[0];
        assert!(stream.reserve(id(0, 0), 5, 1).is_empty());
        assert_eq!(stream.cancel_outside(id(2, 0)), vec![first]);
        let retry = stream.reserve(id(0, 0), 1, 1)[0];
        assert!(!stream.is_pending(first));
        assert!(stream.is_pending(retry));
        assert!(!stream.complete(first, true));
        assert!(stream.complete(retry, false));
        let final_attempt = stream.reserve(id(0, 0), 1, 1)[0];
        assert!(stream.complete(final_attempt, true));
        assert!(stream.reserve(id(0, 0), 1, 1).is_empty());
    }

    #[test]
    fn reserve_into_reuses_ticket_capacity_for_center_and_prefetch() {
        let mut stream = RegionStreamer::new(1, 2).unwrap();
        let center = id(0, 0);
        let mut tickets = Vec::with_capacity(8);
        stream.reserve_into(center, 1, 4, &mut tickets);
        assert_eq!(tickets.len(), 1);
        assert_eq!(tickets[0].region, center);
        let candidate_scratch_bytes = stream.scratch_capacity_bytes();
        assert!(candidate_scratch_bytes >= std::mem::size_of::<RegionId>());
        let capacity = tickets.capacity();
        assert!(stream.complete(tickets[0], true));

        stream.reserve_prefetch_into(center, id(1, 0), 1, 4, &mut tickets);
        assert_eq!(tickets.len(), 1);
        assert_eq!(tickets[0].region, id(1, 0));
        assert_eq!(tickets.capacity(), capacity);
        assert_eq!(stream.scratch_capacity_bytes(), candidate_scratch_bytes);
        stream.reserve_into(center, 0, 4, &mut tickets);
        assert!(tickets.is_empty());
        assert_eq!(tickets.capacity(), capacity);
    }

    #[test]
    fn tickets_cannot_complete_another_streamers_requests() {
        let mut first = RegionStreamer::new(0, 1).unwrap();
        let mut second = RegionStreamer::new(0, 1).unwrap();
        let a = first.reserve(id(0, 0), 1, 1)[0];
        let b = second.reserve(id(0, 0), 1, 1)[0];
        assert_ne!(a, b);
        assert!(!second.complete(a, true));
        assert!(second.complete(b, true));
        assert!(first.complete(a, true));
    }

    #[test]
    fn ring_search_matches_filtered_full_sort() {
        let mut stream = RegionStreamer::new(8, 10).unwrap();
        for ticket in stream.reserve(id(0, 0), 90, 100) {
            assert!(stream.complete(ticket, true));
        }
        for x in -12..=12 {
            let center = id(x, -x / 2);
            let keep = id(0, 0);
            let mut expected = Vec::new();
            for dy in -8i32..=8 {
                for dx in -8i32..=8 {
                    let region = id(center.0.x + dx, center.0.y + dy);
                    if region.0.x.abs().max(region.0.y.abs()) <= 10 && !stream.resident.contains(&region) {
                        expected.push((dx * dx + dy * dy, region.0.x, region.0.y));
                    }
                }
            }
            expected.sort_unstable();
            for budget in [1, 8, 64, usize::MAX] {
                let reference: Vec<_> = expected.iter().take(budget).map(|&(_, x, y)| id(x, y)).collect();
                assert_eq!(stream.load_candidates(center, budget, Some(keep)), reference);
            }
        }
    }

    #[test]
    fn bounded_candidates_match_full_sort_at_world_edges() {
        let mut stream = RegionStreamer::new(8, 10).unwrap();
        for ticket in stream.reserve(id(0, 0), 30, 50) {
            assert!(stream.complete(ticket, true));
        }
        for center in [id(0, 0), id(4, -3), id(i32::MAX, i32::MIN)] {
            let mut reference = Vec::new();
            for dy in -8i32..=8 {
                for dx in -8i32..=8 {
                    let (Some(x), Some(y)) = (center.0.x.checked_add(dx), center.0.y.checked_add(dy)) else { continue };
                    let region = id(x, y);
                    if !stream.resident.contains(&region) && !stream.pending.contains_key(&region) {
                        reference.push((dx * dx + dy * dy, x, y));
                    }
                }
            }
            reference.sort_unstable();
            for budget in [0, 1, 7, 100, usize::MAX] {
                let expected: Vec<_> = reference.iter().take(budget).map(|&(_, x, y)| id(x, y)).collect();
                assert_eq!(stream.plan(center, budget).load, expected);
            }
        }
    }

    #[test]
    fn dispatch_follows_camera_and_clamps_distant_predictions() {
        let stream = RegionStreamer::new(1, 3).unwrap();
        let center = id(0, 0);
        let ahead = Some(id(i32::MAX, 0));
        let rank = |region| stream.dispatch_rank(region, center, ahead);
        assert_eq!(rank(center), 0);
        assert!(rank(center) < rank(id(3, 0)));
        assert!(rank(id(3, 0)) < rank(id(2, 1)));
        assert!(rank(id(2, 1)) < rank(id(1, 0)));
        assert!(rank(id(1, 0)) < rank(id(-1, 1)));
        assert_eq!(rank(id(-3, 0)), usize::MAX);
        assert_eq!(stream.dispatch_rank(id(3, 0), center, None), usize::MAX);
        assert_eq!(stream.dispatch_rank(id(3, 0), id(3, 0), None), 0);
        assert_eq!(stream.dispatch_rank(id(i32::MIN, 0), id(i32::MAX, 0), None), usize::MAX);
    }

    #[test]
    fn prefetch_stays_inside_camera_keep_radius_and_respects_capacity() {
        let mut stream = RegionStreamer::new(1, 2).unwrap();
        for ticket in stream.reserve(id(0, 0), 9, 20) {
            assert!(stream.complete(ticket, true));
        }
        let ahead = stream.reserve_prefetch(id(0, 0), id(2, 0), 20, 3);
        assert_eq!(ahead.len(), 3);
        assert_eq!(ahead[0].region, id(2, 0));
        assert!(ahead.iter().all(|t| t.region.0.x.abs() <= 2 && t.region.0.y.abs() <= 2));
        let distant = stream.reserve_prefetch(id(0, 0), id(100, 100), 10, 20);
        assert!(!distant.is_empty());
        assert!(distant.iter().all(|t| t.region.0.x.abs() <= 2 && t.region.0.y.abs() <= 2));
        assert!(stream.cancel_outside(id(0, 0)).is_empty());
    }
}
