//! Bounded worker pool using the Rust standard library.
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, SyncSender, TrySendError},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Maximum number of worker threads in one pool.
pub const MAX_JOB_WORKERS: usize = 64;
/// Maximum number of jobs retained by one pool's waiting queue.
pub const MAX_JOB_QUEUE_CAPACITY: usize = 65_535;

pub mod group;
pub mod task;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobPoolClosed;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    Full,
    Closed,
}

#[derive(Default)]
struct Metrics {
    submitted: AtomicU64,
    completed: AtomicU64,
    panicked: AtomicU64,
    rejected: AtomicU64,
    active: AtomicUsize,
}

/// A concurrent snapshot of pool activity. Counters may change while reading.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub submitted: u64,
    pub completed: u64,
    pub panicked: u64,
    pub rejected: u64,
    pub active: usize,
}

pub struct JobPool {
    sender: Option<SyncSender<Job>>,
    workers: Vec<JoinHandle<()>>,
    metrics: Arc<Metrics>,
}

impl JobPool {
    pub fn new(worker_count: usize) -> Self {
        Self::with_capacity(worker_count, 1024)
    }

    /// Create a pool with worker and queue settings clamped to engine limits.
    /// Panics if the operating system cannot create all workers. Use
    /// `try_with_capacity` when construction must remain fallible.
    pub fn with_capacity(worker_count: usize, capacity: usize) -> Self {
        Self::try_with_capacity(worker_count, capacity)
            .unwrap_or_else(|error| panic!("failed to create G-VISION job pool: {error}"))
    }

    /// Create a bounded pool, returning an error if the operating system
    /// cannot create all requested workers.
    pub fn try_with_capacity(worker_count: usize, capacity: usize) -> std::io::Result<Self> {
        let worker_count = worker_count.clamp(1, MAX_JOB_WORKERS);
        let capacity = capacity.clamp(1, MAX_JOB_QUEUE_CAPACITY);
        let (sender, receiver) = mpsc::sync_channel::<Job>(capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        let metrics = Arc::<Metrics>::default();
        let mut workers = Vec::new();
        workers.try_reserve_exact(worker_count).map_err(std::io::Error::other)?;
        for index in 0..worker_count {
            let rx = Arc::clone(&receiver);
            let metrics = Arc::clone(&metrics);
            let worker = thread::Builder::new().name(format!("gv-job-{index}")).spawn(move || loop {
                let job = match rx.lock() {
                    Ok(receiver) => receiver.recv(),
                    Err(_) => return,
                };
                let Ok(job) = job else { return };
                // A failed job must not permanently remove a worker.
                metrics.active.fetch_add(1, Ordering::Relaxed);
                if catch_unwind(AssertUnwindSafe(job)).is_err() {
                    metrics.panicked.fetch_add(1, Ordering::Relaxed);
                }
                metrics.active.fetch_sub(1, Ordering::Relaxed);
                metrics.completed.fetch_add(1, Ordering::Relaxed);
            });
            match worker {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    drop(sender);
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self { sender: Some(sender), workers, metrics })
    }

    /// Blocks when the queue is full. Workers submitting nested jobs should use try_submit.
    pub fn submit<F: FnOnce() + Send + 'static>(&self, job: F) -> Result<(), JobPoolClosed> {
        let result = self
            .sender
            .as_ref()
            .ok_or(JobPoolClosed)
            .and_then(|sender| sender.send(Box::new(job)).map_err(|_| JobPoolClosed));
        self.record_submission(result.is_ok());
        result
    }

    /// Nonblocking submission for frame-critical callers.
    pub fn try_submit<F: FnOnce() + Send + 'static>(&self, job: F) -> Result<(), SubmitError> {
        let result = self.sender.as_ref().ok_or(SubmitError::Closed).and_then(|sender| {
            sender.try_send(Box::new(job)).map_err(|e| match e {
                TrySendError::Full(_) => SubmitError::Full,
                TrySendError::Disconnected(_) => SubmitError::Closed,
            })
        });
        self.record_submission(result.is_ok());
        result
    }
    fn record_submission(&self, accepted: bool) {
        let counter = if accepted { &self.metrics.submitted } else { &self.metrics.rejected };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            submitted: self.metrics.submitted.load(Ordering::Relaxed),
            completed: self.metrics.completed.load(Ordering::Relaxed),
            panicked: self.metrics.panicked.load(Ordering::Relaxed),
            rejected: self.metrics.rejected.load(Ordering::Relaxed),
            active: self.metrics.active.load(Ordering::Relaxed),
        }
    }

    /// Close submissions while allowing already queued jobs to finish.
    pub fn begin_shutdown(&mut self) {
        self.sender.take();
    }

    /// Join only workers that have exited. Call after begin_shutdown from
    /// subsequent frames to avoid blocking on long-running jobs.
    pub fn poll_shutdown(&mut self) -> bool {
        if self.sender.is_some() {
            return false;
        }
        let mut index = 0;
        while index < self.workers.len() {
            if self.workers[index].is_finished() {
                let worker = self.workers.swap_remove(index);
                let _ = worker.join();
            } else {
                index += 1;
            }
        }
        self.workers.is_empty()
    }

    /// Close submissions and drain queued work. Call from outside the pool
    /// when completion must be synchronized before releasing resources.
    pub fn shutdown(&mut self) {
        self.begin_shutdown();
        let on_worker = self.workers.iter().any(|worker| worker.thread().id() == thread::current().id());
        for worker in self.workers.drain(..) {
            if !on_worker {
                let _ = worker.join();
            }
        }
    }
}

impl Drop for JobPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn shutdown_can_be_polled_while_jobs_are_running() {
        let mut pool = JobPool::new(1);
        let (started, start) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.submit(move || {
            started.send(()).unwrap();
            wait.recv().unwrap();
        })
        .unwrap();
        start.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(!pool.poll_shutdown());
        pool.begin_shutdown();
        assert!(!pool.poll_shutdown());
        assert_eq!(pool.try_submit(|| {}), Err(SubmitError::Closed));
        release.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !pool.poll_shutdown() {
            assert!(std::time::Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(pool.stats().completed, 1);
    }

    #[test]
    fn final_owner_can_be_released_inside_a_worker() {
        let pool = Arc::new(JobPool::new(2));
        let owner = Arc::clone(&pool);
        let (release_tx, release_rx) = mpsc::channel();
        let (unblock_tx, unblock_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        pool.submit(move || {
            release_rx.recv().unwrap();
            drop(owner);
            unblock_tx.send(()).unwrap();
        })
        .unwrap();
        pool.submit(move || {
            unblock_rx.recv().unwrap();
            done_tx.send(()).unwrap();
        })
        .unwrap();
        drop(pool);
        release_tx.send(()).unwrap();
        done_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn stats_include_completed_panics_and_rejections() {
        let mut pool = JobPool::new(1);
        pool.submit(|| {}).unwrap();
        pool.submit(|| panic!("test")).unwrap();
        pool.shutdown();
        assert_eq!(pool.try_submit(|| {}), Err(SubmitError::Closed));
        assert_eq!(pool.stats(), PoolStats { submitted: 2, completed: 2, panicked: 1, rejected: 1, active: 0 });
    }

    #[test]
    fn shutdown_drains_and_rejects_new_work() {
        let mut pool = JobPool::new(2);
        let (tx, rx) = mpsc::channel();
        pool.submit(move || tx.send(7).unwrap()).unwrap();
        pool.shutdown();
        assert_eq!(rx.recv().unwrap(), 7);
        assert_eq!(pool.try_submit(|| {}), Err(SubmitError::Closed));
        pool.shutdown();
    }

    #[test]
    fn bounded_queue_and_worker_survives_panic() {
        let pool = JobPool::with_capacity(1, 1);
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        pool.submit(move || {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
        .unwrap();
        started_rx.recv().unwrap();
        pool.try_submit(|| panic!("test job")).unwrap();
        assert_eq!(pool.try_submit(|| {}), Err(SubmitError::Full));
        release_tx.send(()).unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        pool.submit(move || done_tx.send(()).unwrap()).unwrap();
        done_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    }
}
