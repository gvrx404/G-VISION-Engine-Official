use super::{mesh_stitched_indexed, stitch_plan, LodChunk, SurfaceMesh};
use glam::{DVec3, I64Vec3};
use std::collections::{HashMap, HashSet, VecDeque};

/// Work completed during a single bounded processing call.
#[derive(Default)]
pub struct MeshBatch {
    pub meshes: Vec<(LodChunk, SurfaceMesh)>,
    pub failed: Vec<LodChunk>,
}

/// Synchronous, bounded-per-update voxel mesh work. The caller owns returned
/// meshes and must remove meshes reported by `update`.
pub struct SurfaceQueue {
    cells: u32,
    revision: Option<u64>,
    boundaries: HashMap<LodChunk, Vec<super::Boundary>>,
    completed: HashSet<LodChunk>,
    pending: VecDeque<LodChunk>,
}

impl SurfaceQueue {
    fn affected(&self, chunk: LodChunk, min: I64Vec3, max: I64Vec3) -> bool {
        let stride = 1i128 << chunk.level;
        let extent = i128::from(self.cells) * stride;
        // Stitched faces can sample the neighboring coarse grid.
        let padding = 2 * stride;
        (0..3).all(|axis| {
            let low = i128::from(chunk.origin[axis]) - padding;
            let high = i128::from(chunk.origin[axis]) + extent + padding;
            low <= i128::from(max[axis]) && high >= i128::from(min[axis])
        })
    }

    /// Invalidate chunks whose sampling bounds intersect an inclusive edit
    /// region. Return emitted meshes the caller must remove.
    pub fn invalidate_region(&mut self, min: I64Vec3, max: I64Vec3) -> Option<Vec<LodChunk>> {
        if min.cmpgt(max).any() {
            return None;
        }
        let affected: Vec<_> =
            self.boundaries.keys().copied().filter(|&chunk| self.affected(chunk, min, max)).collect();
        let mut removed = Vec::new();
        for chunk in affected {
            if self.completed.remove(&chunk) {
                removed.push(chunk);
            }
            if !self.pending.contains(&chunk) {
                self.pending.push_back(chunk);
            }
        }
        removed.sort_unstable_by_key(|chunk| (chunk.level, chunk.origin.to_array()));
        Some(removed)
    }

    pub fn new(cells: u32) -> Option<Self> {
        stitch_plan(&[], cells)?;
        Some(Self {
            cells,
            revision: None,
            boundaries: HashMap::new(),
            completed: HashSet::new(),
            pending: VecDeque::new(),
        })
    }

    /// Replace the desired set. Return previously emitted meshes that are
    /// obsolete because their chunk, seam boundaries or field revision changed.
    /// Invalid input leaves the queue unchanged.
    pub fn update(&mut self, chunks: &[LodChunk], revision: u64, camera: DVec3) -> Option<Vec<LodChunk>> {
        if !camera.is_finite() {
            return None;
        }
        let plan = stitch_plan(chunks, self.cells)?;
        let next: HashMap<_, _> = chunks
            .iter()
            .copied()
            .zip(plan)
            .map(|(chunk, mut faces)| {
                faces.sort_unstable_by_key(|face| (face.axis, face.high));
                (chunk, faces)
            })
            .collect();
        let mut removed = Vec::new();
        self.completed.retain(|chunk| {
            let keep = self.revision == Some(revision) && next.get(chunk) == self.boundaries.get(chunk);
            if !keep {
                removed.push(*chunk);
            }
            keep
        });
        let center_distance = |chunk: &LodChunk| {
            let width = f64::from(self.cells) * f64::from(1u32 << chunk.level);
            (chunk.origin.as_dvec3() + DVec3::splat(width * 0.5)).distance(camera)
        };
        let mut pending: Vec<_> = chunks.iter().copied().filter(|chunk| !self.completed.contains(chunk)).collect();
        pending.sort_unstable_by(|a, b| {
            center_distance(a)
                .total_cmp(&center_distance(b))
                .then_with(|| a.level.cmp(&b.level))
                .then_with(|| a.origin.to_array().cmp(&b.origin.to_array()))
        });
        removed.sort_unstable_by_key(|chunk| (chunk.level, chunk.origin.to_array()));
        self.boundaries = next;
        self.revision = Some(revision);
        self.pending = pending.into();
        Some(removed)
    }

    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Attempt at most `budget` meshes. Failed chunks are retried on a later
    /// call. Field samples must match the revision supplied to `update`.
    pub fn process(&mut self, budget: usize, field: impl Fn(i64, i64, i64) -> f32) -> MeshBatch {
        let mut batch = MeshBatch::default();
        for _ in 0..budget.min(self.pending.len()) {
            let chunk = self.pending.pop_front().expect("bounded by pending length");
            let faces = &self.boundaries[&chunk];
            if let Some(mesh) = mesh_stitched_indexed(chunk.origin, self.cells, 1u32 << chunk.level, faces, &field) {
                self.completed.insert(chunk);
                batch.meshes.push((chunk, mesh));
            } else {
                batch.failed.push(chunk);
                self.pending.push_back(chunk);
            }
        }
        batch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::I64Vec3;

    #[test]
    fn local_edits_preserve_unaffected_meshes() {
        let near = LodChunk { origin: I64Vec3::ZERO, level: 0 };
        let far = LodChunk { origin: I64Vec3::new(20, 0, 0), level: 0 };
        let mut queue = SurfaceQueue::new(4).unwrap();
        queue.update(&[near, far], 1, DVec3::ZERO).unwrap();
        assert_eq!(queue.process(2, |_, y, _| y as f32 - 1.5).meshes.len(), 2);
        assert!(queue.invalidate_region(I64Vec3::X, I64Vec3::ZERO).is_none());
        assert_eq!(queue.invalidate_region(I64Vec3::ZERO, I64Vec3::ZERO).unwrap(), vec![near]);
        assert_eq!(queue.pending(), 1);
        assert_eq!(queue.process(1, |_, y, _| y as f32 - 1.).meshes[0].0, near);
    }

    #[test]
    fn updates_invalidate_meshes_and_bound_work() {
        let a = LodChunk { origin: I64Vec3::new(4, 0, 0), level: 0 };
        let b = LodChunk { origin: I64Vec3::new(8, 0, 0), level: 1 };
        let mut queue = SurfaceQueue::new(4).unwrap();
        assert!(queue.update(&[a], 1, DVec3::ZERO).unwrap().is_empty());
        assert_eq!(queue.process(0, |_, _, _| 1.).meshes.len(), 0);
        assert_eq!(queue.process(1, |_, y, _| y as f32 - 1.5).meshes.len(), 1);
        assert_eq!(queue.update(&[a, b], 1, DVec3::ZERO).unwrap(), vec![a]);
        assert_eq!(queue.pending(), 2);
        assert!(queue.update(&[a, a], 2, DVec3::ZERO).is_none());
        assert_eq!(queue.pending(), 2);
        let failed = queue.process(1, |_, _, _| f32::NAN);
        assert_eq!(failed.failed.len(), 1);
        assert_eq!(queue.pending(), 2);
        assert_eq!(queue.process(2, |_, y, _| y as f32 - 1.5).meshes.len(), 2);
        assert_eq!(queue.update(&[a], 2, DVec3::ZERO).unwrap(), vec![a, b]);
        assert_eq!(queue.pending(), 1);
    }
}

use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};

/// Immutable field snapshot shared by background jobs.
pub type SurfaceField = Arc<dyn Fn(i64, i64, i64) -> f32 + Send + Sync>;

struct Work {
    chunk: LodChunk,
    ticket: u64,
    cells: u32,
    faces: Vec<super::Boundary>,
    field: SurfaceField,
    cancelled: Arc<AtomicBool>,
}

struct Done {
    chunk: LodChunk,
    ticket: u64,
    mesh: Option<SurfaceMesh>,
}

struct Flight {
    ticket: u64,
    cancelled: Arc<AtomicBool>,
}

/// Background worker wrapper with a bounded number of outstanding jobs.
pub struct AsyncSurfaceQueue {
    queue: SurfaceQueue,
    sender: Option<SyncSender<Work>>,
    results: Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
    flights: HashMap<LodChunk, Flight>,
    outstanding: usize,
    capacity: usize,
    ticket: u64,
}

#[derive(Default)]
pub struct AsyncMeshBatch {
    pub batch: MeshBatch,
    pub stale: usize,
}

impl AsyncSurfaceQueue {
    /// Invalidate local edits and cancel affected in-flight jobs. Submit the
    /// updated field snapshot for subsequent jobs.
    pub fn invalidate_region(&mut self, min: I64Vec3, max: I64Vec3) -> Option<Vec<LodChunk>> {
        let removed = self.queue.invalidate_region(min, max)?;
        let queue = &self.queue;
        self.flights.retain(|&chunk, flight| {
            if queue.affected(chunk, min, max) {
                flight.cancelled.store(true, Ordering::Release);
                false
            } else {
                true
            }
        });
        self.queue.pending.retain(|chunk| !self.flights.contains_key(chunk));
        Some(removed)
    }

    pub fn new(cells: u32, workers: usize, capacity: usize) -> Option<Self> {
        let queue = SurfaceQueue::new(cells)?;
        if !(1..=4).contains(&workers) || !(1..=256).contains(&capacity) {
            return None;
        }
        let (sender, jobs) = mpsc::sync_channel::<Work>(capacity);
        let jobs = Arc::new(Mutex::new(jobs));
        let (done, results) = mpsc::channel();
        let mut handles = Vec::new();
        for _ in 0..workers {
            let jobs = Arc::clone(&jobs);
            let done = done.clone();
            handles.push(thread::spawn(move || loop {
                let job = match jobs.lock() {
                    Ok(receiver) => match receiver.recv() {
                        Ok(job) => job,
                        Err(_) => break,
                    },
                    Err(_) => break,
                };
                let mesh = if job.cancelled.load(Ordering::Acquire) {
                    None
                } else {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        mesh_stitched_indexed(
                            job.chunk.origin,
                            job.cells,
                            1u32 << job.chunk.level,
                            &job.faces,
                            &*job.field,
                        )
                    }))
                    .ok()
                    .flatten()
                };
                if done.send(Done { chunk: job.chunk, ticket: job.ticket, mesh }).is_err() {
                    break;
                }
            }));
        }
        Some(Self {
            queue,
            sender: Some(sender),
            results,
            workers: handles,
            flights: HashMap::new(),
            outstanding: 0,
            capacity,
            ticket: 0,
        })
    }

    /// Keep jobs whose revision and seam plan are unchanged. Cancel obsolete
    /// jobs and return already emitted meshes that must be removed.
    pub fn update(&mut self, chunks: &[LodChunk], revision: u64, camera: DVec3) -> Option<Vec<LodChunk>> {
        let old_revision = self.queue.revision;
        let old_faces: HashMap<_, _> =
            self.flights.keys().map(|chunk| (*chunk, self.queue.boundaries.get(chunk).cloned())).collect();
        let removed = self.queue.update(chunks, revision, camera)?;
        self.flights.retain(|chunk, flight| {
            let keep = old_revision == Some(revision)
                && old_faces.get(chunk).and_then(|v| v.as_ref()) == self.queue.boundaries.get(chunk);
            if !keep {
                flight.cancelled.store(true, Ordering::Release);
            }
            keep
        });
        self.queue.pending.retain(|chunk| !self.flights.contains_key(chunk));
        Some(removed)
    }

    /// Submit up to `budget` jobs using the field snapshot for the current revision.
    pub fn submit(&mut self, budget: usize, field: SurfaceField) -> usize {
        let mut submitted = 0;
        while submitted < budget && self.outstanding < self.capacity {
            let Some(&chunk) = self.queue.pending.front() else { break };
            let Some(ticket) = self.ticket.checked_add(1) else { break };
            let cancelled = Arc::new(AtomicBool::new(false));
            let job = Work {
                chunk,
                ticket,
                cells: self.queue.cells,
                faces: self.queue.boundaries[&chunk].clone(),
                field: Arc::clone(&field),
                cancelled: Arc::clone(&cancelled),
            };
            if self.sender.as_ref().is_none_or(|sender| sender.try_send(job).is_err()) {
                break;
            }
            self.ticket = ticket;
            self.queue.pending.pop_front();
            self.flights.insert(chunk, Flight { ticket, cancelled });
            self.outstanding += 1;
            submitted += 1;
        }
        submitted
    }

    /// Collect bounded completions. Stale results are discarded and release
    /// their capacity only when collected.
    pub fn poll(&mut self, budget: usize) -> AsyncMeshBatch {
        let mut result = AsyncMeshBatch::default();
        for _ in 0..budget {
            let Ok(done) = self.results.try_recv() else { break };
            self.outstanding -= 1;
            if self.flights.get(&done.chunk).map(|f| f.ticket) != Some(done.ticket) {
                result.stale += 1;
                continue;
            }
            self.flights.remove(&done.chunk);
            if let Some(mesh) = done.mesh {
                self.queue.completed.insert(done.chunk);
                result.batch.meshes.push((done.chunk, mesh));
            } else {
                result.batch.failed.push(done.chunk);
                self.queue.pending.push_back(done.chunk);
            }
        }
        result
    }

    pub fn outstanding(&self) -> usize {
        self.outstanding
    }
}

impl Drop for AsyncSurfaceQueue {
    fn drop(&mut self) {
        for flight in self.flights.values() {
            flight.cancelled.store(true, Ordering::Release);
        }
        self.sender.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod async_tests {
    use super::*;
    use glam::I64Vec3;
    use std::time::{Duration, Instant};

    #[test]
    fn local_edit_cancels_only_intersecting_flights() {
        let near = LodChunk { origin: I64Vec3::ZERO, level: 0 };
        let far = LodChunk { origin: I64Vec3::new(20, 0, 0), level: 0 };
        let mut queue = AsyncSurfaceQueue::new(4, 1, 2).unwrap();
        queue.update(&[near, far], 1, DVec3::ZERO).unwrap();
        assert_eq!(queue.submit(2, Arc::new(|_, y, _| y as f32 - 1.5)), 2);
        assert!(queue.invalidate_region(I64Vec3::ZERO, I64Vec3::ZERO).unwrap().is_empty());
        assert!(!queue.flights.contains_key(&near));
        assert!(queue.flights.contains_key(&far));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stale = 0;
        let mut completed = Vec::new();
        while queue.outstanding() != 0 {
            assert!(Instant::now() < deadline);
            let result = queue.poll(2);
            stale += result.stale;
            completed.extend(result.batch.meshes.into_iter().map(|(chunk, _)| chunk));
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        assert_eq!(completed, vec![far]);
    }

    #[test]
    fn stale_jobs_are_discarded_and_capacity_is_released() {
        let chunk = LodChunk { origin: I64Vec3::ZERO, level: 0 };
        let field: SurfaceField = Arc::new(|_, y, _| y as f32 - 1.5);
        let mut queue = AsyncSurfaceQueue::new(4, 1, 1).unwrap();
        queue.update(&[chunk], 1, DVec3::ZERO).unwrap();
        assert_eq!(queue.submit(1, Arc::clone(&field)), 1);
        queue.update(&[chunk], 1, DVec3::X).unwrap();
        assert_eq!(queue.submit(1, Arc::clone(&field)), 0);
        queue.update(&[chunk], 2, DVec3::ZERO).unwrap();
        assert_eq!(queue.submit(1, Arc::clone(&field)), 0);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stale = 0;
        while queue.outstanding() != 0 {
            assert!(Instant::now() < deadline);
            stale += queue.poll(1).stale;
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        assert_eq!(queue.submit(1, field), 1);
        let mut meshes = 0;
        while queue.outstanding() != 0 {
            assert!(Instant::now() < deadline);
            meshes += queue.poll(1).batch.meshes.len();
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(meshes, 1);
        assert_eq!(queue.update(&[], 2, DVec3::ZERO).unwrap(), vec![chunk]);
    }
}
