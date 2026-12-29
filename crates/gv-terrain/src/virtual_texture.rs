//! CPU residency and fallback table for sparse terrain material pages.
use std::collections::{BinaryHeap, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Page {
    pub mip: u8,
    pub x: u32,
    pub y: u32,
}

impl Page {
    fn parent(self) -> Self {
        Self { mip: self.mip + 1, x: self.x / 2, y: self.y / 2 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mapping {
    pub slot: u32,
    pub resident: Page,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageCacheStats {
    pub capacity: u32,
    pub resident: usize,
    pub pending: usize,
    pub requested: usize,
}

/// Extract an RGBA8 page with neighboring texels around its edges.
/// `image` is the complete square mip, and `side` is its page count per axis.
/// The outer image boundary is clamped. The returned image is
/// `(page_size + 2 * gutter)` texels wide and high.
pub fn extract_page_with_gutter(
    image: &[u8],
    side: u32,
    page_size: u32,
    x: u32,
    y: u32,
    gutter: u32,
) -> Option<Vec<u8>> {
    if side == 0 || page_size == 0 || x >= side || y >= side {
        return None;
    }
    let image_size = side.checked_mul(page_size)?;
    let image_bytes = u64::from(image_size).checked_mul(u64::from(image_size))?.checked_mul(4)?;
    if image_bytes != image.len() as u64 {
        return None;
    }
    let output_size = page_size.checked_add(gutter.checked_mul(2)?)?;
    let output_bytes = u64::from(output_size).checked_mul(u64::from(output_size))?.checked_mul(4)?;
    let mut output = Vec::new();
    output.try_reserve_exact(usize::try_from(output_bytes).ok()?).ok()?;
    for row in 0..output_size {
        let sy = (i64::from(y) * i64::from(page_size) + i64::from(row) - i64::from(gutter))
            .clamp(0, i64::from(image_size) - 1) as u64;
        for col in 0..output_size {
            let sx = (i64::from(x) * i64::from(page_size) + i64::from(col) - i64::from(gutter))
                .clamp(0, i64::from(image_size) - 1) as u64;
            let index = ((sy * u64::from(image_size) + sx) * 4) as usize;
            output.extend_from_slice(&image[index..index + 4]);
        }
    }
    Some(output)
}

pub struct PageCache {
    max_mip: u8,
    capacity: u32,
    frame: u64,
    resident: HashMap<Page, (u32, u64)>,
    pending: HashSet<Page>,
    feedback: HashMap<Page, u32>,
}

impl PageCache {
    /// Retained payload capacity for resident, pending, and feedback collections.
    /// Hash-table control bytes and allocator metadata are excluded.
    pub fn retained_cpu_bytes(&self) -> usize {
        let bytes = |capacity: usize, stride: usize| capacity.saturating_mul(stride);
        bytes(self.resident.capacity(), std::mem::size_of::<(Page, (u32, u64))>())
            .saturating_add(bytes(self.pending.capacity(), std::mem::size_of::<Page>()))
            .saturating_add(bytes(self.feedback.capacity(), std::mem::size_of::<(Page, u32)>()))
    }

    /// Snapshot of physical residency and outstanding requests for streaming diagnostics.
    pub fn stats(&self) -> PageCacheStats {
        PageCacheStats {
            capacity: self.capacity,
            resident: self.resident.len(),
            pending: self.pending.len(),
            requested: self.feedback.len(),
        }
    }
    pub fn entry_count(&self) -> u64 {
        (0..=self.max_mip).map(|m| 1u64 << (2 * u32::from(self.max_mip - m))).sum()
    }

    /// Decode the dense GPU table index used by `table`.
    pub fn page_at(&self, mut index: u64) -> Option<Page> {
        for mip in 0..=self.max_mip {
            let side = 1u64 << (self.max_mip - mip);
            let count = side * side;
            if index < count {
                return Some(Page { mip, x: (index % side) as u32, y: (index / side) as u32 });
            }
            index -= count;
        }
        None
    }
    /// Slot zero must be populated with the root page before rendering.
    pub fn new(max_mip: u8, capacity: u32) -> Option<Self> {
        if max_mip > 24 || capacity == 0 {
            return None;
        }
        let root = Page { mip: max_mip, x: 0, y: 0 };
        let mut resident = HashMap::new();
        resident.try_reserve(1).ok()?;
        resident.insert(root, (0, 0));
        Some(Self { max_mip, capacity, frame: 0, resident, pending: HashSet::new(), feedback: HashMap::new() })
    }
    fn valid(&self, p: Page) -> bool {
        p.mip <= self.max_mip && p.x < (1 << (self.max_mip - p.mip)) && p.y < (1 << (self.max_mip - p.mip))
    }
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.saturating_add(1);
        self.feedback.clear();
    }
    /// Record a GPU feedback count and touch the currently visible fallback.
    pub fn feedback(&mut self, page: Page, count: u32) -> bool {
        if !self.valid(page) {
            return false;
        }
        if count == 0 {
            return true;
        }
        if !self.feedback.contains_key(&page) && self.feedback.try_reserve(1).is_err() {
            return false;
        }
        let n = self.feedback.entry(page).or_default();
        *n = n.saturating_add(count);
        if let Some(mapping) = self.resolve(page) {
            if let Some((_, last)) = self.resident.get_mut(&mapping.resident) {
                *last = self.frame;
            }
        }
        true
    }
    pub fn resolve(&self, mut page: Page) -> Option<Mapping> {
        if !self.valid(page) {
            return None;
        }
        loop {
            if let Some(&(slot, _)) = self.resident.get(&page) {
                return Some(Mapping { slot, resident: page });
            }
            if page.mip == self.max_mip {
                return None;
            }
            page = page.parent();
        }
    }

    /// Dense GPU table ordered by mip, then row and column.
    pub fn table(&self, max_entries: usize) -> Option<Vec<[u32; 4]>> {
        let count: u64 = (0..=self.max_mip).map(|m| 1u64 << (2 * u32::from(self.max_mip - m))).sum();
        if count > max_entries as u64 {
            return None;
        }
        let count = usize::try_from(count).ok()?;
        let mut table = Vec::new();
        table.try_reserve_exact(count).ok()?;
        for mip in 0..=self.max_mip {
            let side = 1u32 << (self.max_mip - mip);
            for y in 0..side {
                for x in 0..side {
                    let mapping = self.resolve(Page { mip, x, y })?;
                    table.push([mapping.slot, u32::from(mapping.resident.mip), mapping.resident.x, mapping.resident.y]);
                }
            }
        }
        Some(table)
    }

    /// Refresh mappings covered by a changed resident page. Return contiguous
    /// ranges that actually changed so callers can upload only those entries.
    pub fn refresh_table(&self, page: Page, table: &mut [[u32; 4]]) -> Option<Vec<std::ops::Range<usize>>> {
        if !self.valid(page) || table.len() as u64 != self.entry_count() {
            return None;
        }
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
        let mut offset = 0usize;
        for mip in 0..=self.max_mip {
            let side = 1usize << (self.max_mip - mip);
            if mip <= page.mip {
                let scale = 1usize << (page.mip - mip);
                for y in page.y as usize * scale..(page.y as usize + 1) * scale {
                    for x in page.x as usize * scale..(page.x as usize + 1) * scale {
                        let index = offset + y * side + x;
                        let mapping = self.resolve(Page { mip, x: x as u32, y: y as u32 })?;
                        let entry =
                            [mapping.slot, u32::from(mapping.resident.mip), mapping.resident.x, mapping.resident.y];
                        if table[index] != entry {
                            table[index] = entry;
                            if let Some(last) = ranges.last_mut().filter(|last| last.end == index) {
                                last.end += 1;
                            } else {
                                ranges.try_reserve(1).ok()?;
                                ranges.push(index..index + 1);
                            }
                        }
                    }
                }
            }
            offset += side * side;
        }
        Some(ranges)
    }
    /// Reserve high-count missing pages, with coarser mips winning ties.
    pub fn reserve(&mut self, budget: usize) -> Vec<Page> {
        self.reserve_with_pending_limit(budget, self.capacity as usize)
    }

    /// Bound outstanding page requests across frames as well as new requests
    /// this frame. Completions, including failures, release their reservations.
    pub fn reserve_with_pending_limit(&mut self, budget: usize, max_pending: usize) -> Vec<Page> {
        let budget = budget.min(max_pending.saturating_sub(self.pending.len()));
        if budget == 0 {
            return Vec::new();
        }
        let mut candidates = BinaryHeap::new();
        if candidates.try_reserve(budget.min(self.feedback.len())).is_err() {
            return Vec::new();
        }
        for (&page, &count) in &self.feedback {
            if self.resident.contains_key(&page) || self.pending.contains(&page) {
                continue;
            }
            let priority = (std::cmp::Reverse(count), std::cmp::Reverse(page.mip), page.x, page.y);
            if candidates.len() < budget {
                candidates.push((priority, page));
            } else if candidates.peek().is_some_and(|(worst, _)| priority < *worst) {
                candidates.pop();
                candidates.push((priority, page));
            }
        }
        let mut pages = Vec::new();
        if pages.try_reserve_exact(candidates.len()).is_err() {
            return Vec::new();
        }
        pages.extend(candidates.into_sorted_vec().into_iter().map(|(_, page)| page));
        if self.pending.try_reserve(pages.len()).is_err() {
            return Vec::new();
        }
        self.pending.extend(pages.iter().copied());
        pages
    }
    /// Assign a slot after page data is ready. The caller uploads the page and
    /// updates its GPU page table before using the returned mapping.
    pub fn complete(&mut self, page: Page, success: bool) -> Option<(Mapping, Option<Page>)> {
        if !self.pending.remove(&page) || !success {
            return None;
        }
        if self.resident.len() < self.capacity as usize {
            self.resident.try_reserve(1).ok()?;
        }
        // Initial slots are assigned contiguously; a full-cache eviction reuses its slot.
        let (slot, evicted) = if self.resident.len() < self.capacity as usize {
            (u32::try_from(self.resident.len()).ok()?, None)
        } else {
            let (&old, &(slot, _)) = self
                .resident
                .iter()
                .filter(|(p, (_, last))| p.mip != self.max_mip && *last < self.frame)
                .min_by_key(|(p, (_, last))| (*last, **p))?;
            self.resident.remove(&old);
            (slot, Some(old))
        };
        self.resident.insert(page, (slot, self.frame));
        Some((Mapping { slot, resident: page }, evicted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gutters_copy_neighbors_and_clamp_image_edges() {
        let image: Vec<u8> = (0..16u8).flat_map(|v| [v, 0, 0, 255]).collect();
        let left = extract_page_with_gutter(&image, 2, 2, 0, 0, 1).unwrap();
        let right = extract_page_with_gutter(&image, 2, 2, 1, 0, 1).unwrap();
        let red = |page: &[u8], x: usize, y: usize| page[(y * 4 + x) * 4];
        assert_eq!(red(&left, 0, 0), 0);
        assert_eq!(red(&left, 3, 1), 2);
        assert_eq!(red(&right, 0, 1), 1);
        assert_eq!(red(&right, 3, 3), 11);
        assert!(extract_page_with_gutter(&image, 2, 2, 2, 0, 1).is_none());
        assert!(extract_page_with_gutter(&image[..4], 2, 2, 0, 0, 1).is_none());
    }
    #[test]
    fn budgeted_selection_matches_full_sort() {
        let mut reference = Vec::new();
        for mip in 0..3 {
            let side = 1 << (3 - mip);
            for y in 0..side {
                for x in 0..side {
                    let page = Page { mip, x, y };
                    let count = (x * 7 + y * 11 + u32::from(mip) * 3) % 9 + 1;
                    reference.push((page, count));
                }
            }
        }
        reference.sort_unstable_by_key(|&(p, n)| (std::cmp::Reverse(n), std::cmp::Reverse(p.mip), p.x, p.y));
        for budget in [0, 1, 3, 16, 100] {
            let mut cache = PageCache::new(3, 8).unwrap();
            cache.begin_frame();
            for &(page, count) in reference.iter().rev() {
                cache.feedback(page, count);
            }
            let expected: Vec<_> = reference.iter().take(budget).map(|&(page, _)| page).collect();
            assert_eq!(cache.reserve_with_pending_limit(budget, usize::MAX), expected);
            assert!(cache.reserve(budget).iter().all(|page| !expected.contains(page)));
        }
    }
    #[test]
    fn pending_limit_applies_across_frames_and_failed_loads_release_slots() {
        let mut cache = PageCache::new(3, 2).unwrap();
        let a = Page { mip: 0, x: 0, y: 0 };
        let b = Page { mip: 0, x: 1, y: 0 };
        cache.begin_frame();
        cache.feedback(a, 1);
        assert_eq!(cache.reserve_with_pending_limit(4, 1), [a]);
        cache.begin_frame();
        cache.feedback(b, 2);
        assert!(cache.reserve_with_pending_limit(4, 1).is_empty());
        assert!(cache.complete(a, false).is_none());
        assert_eq!(cache.reserve_with_pending_limit(4, 1), [b]);
    }

    #[test]
    fn stats_track_requests_and_completion() {
        let mut cache = PageCache::new(2, 2).unwrap();
        let page = Page { mip: 0, x: 0, y: 0 };
        cache.begin_frame();
        cache.feedback(page, 3);
        cache.reserve(1);
        assert_eq!(cache.stats(), PageCacheStats { capacity: 2, resident: 1, pending: 1, requested: 1 });
        cache.complete(page, true).unwrap();
        cache.begin_frame();
        assert_eq!(cache.stats(), PageCacheStats { capacity: 2, resident: 2, pending: 0, requested: 0 });
    }

    #[test]
    fn retained_cpu_bytes_follow_page_cache_capacity() {
        let mut cache = PageCache::new(3, 2).unwrap();
        let initial = cache.retained_cpu_bytes();
        assert!(initial >= std::mem::size_of::<(Page, (u32, u64))>());
        for x in 0..4 {
            assert!(cache.feedback(Page { mip: 0, x, y: 0 }, 1));
        }
        assert!(cache.retained_cpu_bytes() > initial);
    }

    #[test]
    fn zero_feedback_does_not_request_or_keep_pages_alive() {
        let mut cache = PageCache::new(2, 2).unwrap();
        let page = Page { mip: 0, x: 0, y: 0 };
        cache.begin_frame();
        assert!(cache.feedback(page, 0));
        assert!(cache.reserve(1).is_empty());
        cache.feedback(page, 1);
        assert_eq!(cache.reserve(1), vec![page]);
        cache.complete(page, true).unwrap();
        cache.begin_frame();
        cache.feedback(page, 0);
        let other = Page { mip: 0, x: 1, y: 0 };
        cache.feedback(other, 1);
        assert_eq!(cache.reserve(1), vec![other]);
        assert_eq!(cache.complete(other, true).unwrap().1, Some(page));
    }
    #[test]
    fn dense_indices_match_table_order() {
        let cache = PageCache::new(3, 2).unwrap();
        let mut index = 0;
        for mip in 0..=3 {
            let side = 1 << (3 - mip);
            for y in 0..side {
                for x in 0..side {
                    assert_eq!(cache.page_at(index), Some(Page { mip, x, y }));
                    index += 1;
                }
            }
        }
        assert_eq!(index, cache.entry_count());
        assert_eq!(cache.page_at(index), None);
    }

    #[test]
    fn incremental_table_matches_full_rebuild_after_residency_changes() {
        let mut cache = PageCache::new(4, 5).unwrap();
        let mut table = cache.table(1000).unwrap();
        for frame in 0..200u32 {
            cache.begin_frame();
            let mip = (frame % 4) as u8;
            let side = 1 << (4 - mip);
            let page = Page { mip, x: (frame * 7) % side, y: (frame * 11) % side };
            cache.feedback(page, 1);
            if cache.reserve(1).contains(&page) {
                if let Some((_, evicted)) = cache.complete(page, true) {
                    for changed in evicted.into_iter().chain(std::iter::once(page)) {
                        let ranges = cache.refresh_table(changed, &mut table).unwrap();
                        assert!(ranges.iter().all(|r| r.start < r.end && r.end <= table.len()));
                    }
                }
            }
            assert_eq!(table, cache.table(1000).unwrap());
        }
        assert!(cache.refresh_table(Page { mip: 5, x: 0, y: 0 }, &mut table).is_none());
    }
    #[test]
    fn fallback_priority_and_eviction() {
        let mut cache = PageCache::new(3, 2).unwrap();
        let a = Page { mip: 0, x: 1, y: 1 };
        let b = Page { mip: 0, x: 2, y: 1 };
        cache.begin_frame();
        assert_eq!(cache.resolve(a).unwrap().resident.mip, 3);
        assert!(cache.feedback(a, 10));
        assert_eq!(cache.reserve(1), vec![a]);
        assert_eq!(cache.complete(a, true).unwrap().0.slot, 1);
        cache.begin_frame();
        cache.feedback(b, 20);
        assert_eq!(cache.reserve(1), vec![b]);
        let (mapping, evicted) = cache.complete(b, true).unwrap();
        assert_eq!(mapping.slot, 1);
        assert_eq!(evicted, Some(a));
        assert_eq!(cache.resolve(a).unwrap().resident.mip, 3);
        assert!(!cache.feedback(Page { mip: 4, x: 0, y: 0 }, 1));
    }
    #[test]
    fn protects_current_frame_and_root() {
        let mut cache = PageCache::new(2, 2).unwrap();
        let a = Page { mip: 0, x: 0, y: 0 };
        let b = Page { mip: 0, x: 1, y: 0 };
        cache.begin_frame();
        cache.feedback(a, 1);
        cache.reserve(1);
        cache.complete(a, true).unwrap();
        cache.feedback(b, 1);
        cache.reserve(1);
        assert!(cache.complete(b, true).is_none());
        assert!(cache.resolve(a).unwrap().resident == a);
    }
}
