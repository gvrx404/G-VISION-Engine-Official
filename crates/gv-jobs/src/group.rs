//! Track a subsystem's jobs on a shared worker pool.
use crate::{JobPool, SubmitError};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
struct State {
    status: Mutex<GroupStatus>,
    drained: Condvar,
}

#[derive(Default)]
struct GroupStatus {
    pending: usize,
    closed: bool,
}

struct Reservation(Arc<State>);

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut status = self.0.status.lock().unwrap_or_else(|e| e.into_inner());
        status.pending -= 1;
        if status.pending == 0 {
            self.0.drained.notify_all();
        }
    }
}

/// Group-local pending work and activity of the entire shared pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupStats {
    pub pending: usize,
    pub pool: crate::PoolStats,
}

/// A group can drain its own work without closing the shared pool.
pub struct JobGroup {
    pool: Arc<JobPool>,
    state: Arc<State>,
    cancellation: crate::task::Cancellation,
    pending_limit: Option<usize>,
}

impl JobGroup {
    pub fn new(pool: Arc<JobPool>) -> Self {
        Self { pool, state: Arc::default(), cancellation: Default::default(), pending_limit: None }
    }

    /// Bound this subsystem's queued and running work independently of the pool.
    pub fn with_pending_limit(pool: Arc<JobPool>, limit: usize) -> Option<Self> {
        if limit == 0 {
            return None;
        }
        Some(Self { pending_limit: Some(limit), ..Self::new(pool) })
    }

    pub fn pending_limit(&self) -> Option<usize> {
        self.pending_limit
    }

    /// Stop accepting work. Previously accepted jobs continue to drain.
    pub fn close(&self) {
        self.state.status.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
    }

    /// Close the group and signal cancellation to its accepted work.
    /// Running work must cooperate with the token to stop early.
    pub fn cancel(&self) {
        self.close();
        self.cancellation.cancel();
    }

    pub fn is_closed(&self) -> bool {
        self.state.status.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    fn reserve(&self) -> Result<Reservation, SubmitError> {
        let mut status = self.state.status.lock().unwrap_or_else(|e| e.into_inner());
        if status.closed {
            return Err(SubmitError::Closed);
        }
        if self.pending_limit.is_some_and(|limit| status.pending >= limit) {
            return Err(SubmitError::Full);
        }
        status.pending = status.pending.checked_add(1).ok_or(SubmitError::Full)?;
        Ok(Reservation(Arc::clone(&self.state)))
    }

    pub fn try_submit(&self, work: impl FnOnce() + Send + 'static) -> Result<(), SubmitError> {
        let reservation = self.reserve()?;
        // A rejected closure also drops its reservation.
        let cancellation = self.cancellation.clone();
        self.pool.try_submit(move || {
            let _reservation = reservation;
            if !cancellation.is_cancelled() {
                work();
            }
        })
    }

    /// Submit a typed task tracked by this group until its work is released.
    pub fn try_task<T: Send + 'static>(
        &self,
        work: impl FnOnce(crate::task::Cancellation) -> T + Send + 'static,
    ) -> Result<crate::task::Task<T>, SubmitError> {
        let reservation = self.reserve()?;
        self.pool.try_task_with_cancellation(self.cancellation.child(), move |token| {
            let _reservation = reservation;
            work(token)
        })
    }

    pub fn pending(&self) -> usize {
        self.state.status.lock().unwrap_or_else(|e| e.into_inner()).pending
    }

    pub fn stats(&self) -> GroupStats {
        GroupStats { pending: self.pending(), pool: self.pool.stats() }
    }

    /// Wait up to the timeout for this group to drain. Returns false on timeout.
    /// Call outside the pool when waiting for work that may need its workers.
    pub fn wait_timeout(&self, timeout: std::time::Duration) -> bool {
        let status = self.state.status.lock().unwrap_or_else(|e| e.into_inner());
        let (status, _) = self
            .state
            .drained
            .wait_timeout_while(status, timeout, |s| s.pending != 0)
            .unwrap_or_else(|e| e.into_inner());
        status.pending == 0
    }

    /// Close submissions and wait for accepted work up to the timeout.
    /// A timeout leaves the group closed so callers can continue draining later.
    pub fn close_and_wait_timeout(&self, timeout: std::time::Duration) -> bool {
        self.close();
        self.wait_timeout(timeout)
    }

    /// Wait for this group's jobs. Call outside the pool and stop submitting
    /// first when a stable drain is required.
    pub fn wait(&self) {
        let mut status = self.state.status.lock().unwrap_or_else(|e| e.into_inner());
        while status.pending != 0 {
            status = self.state.drained.wait(status).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn pending_limit_is_local_and_released_after_completion() {
        let pool = Arc::new(JobPool::with_capacity(1, 4));
        assert!(JobGroup::with_pending_limit(Arc::clone(&pool), 0).is_none());
        let group = JobGroup::with_pending_limit(Arc::clone(&pool), 1).unwrap();
        let other = JobGroup::new(pool);
        let (release, blocked) = mpsc::channel();
        group.try_submit(move || blocked.recv().unwrap()).unwrap();
        assert_eq!(group.try_submit(|| {}), Err(SubmitError::Full));
        assert!(other.try_submit(|| {}).is_ok());
        release.send(()).unwrap();
        group.wait();
        assert!(group.try_submit(|| {}).is_ok());
        group.wait();
        other.wait();
    }

    #[test]
    fn group_cancellation_reaches_tasks_without_cancelling_other_groups() {
        let pool = Arc::new(JobPool::new(1));
        let group = JobGroup::new(Arc::clone(&pool));
        let other = JobGroup::new(pool);
        let (release, blocked) = mpsc::channel();
        let (started, ready) = mpsc::channel();
        let mut task = group
            .try_task(move |token| {
                started.send(()).unwrap();
                blocked.recv().unwrap();
                token.is_cancelled()
            })
            .unwrap();
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let mut independent = other.try_task(|token| token.is_cancelled()).unwrap();
        group.cancel();
        release.send(()).unwrap();
        assert_eq!(task.wait_timeout(std::time::Duration::from_secs(5)), Err(crate::task::TaskError::Cancelled));
        assert_eq!(independent.wait_timeout(std::time::Duration::from_secs(5)), Ok(Some(false)));
        assert_eq!(group.try_submit(|| {}), Err(SubmitError::Closed));
        assert!(group.wait_timeout(std::time::Duration::from_secs(5)));
    }

    #[test]
    fn timed_close_keeps_group_closed_until_drained() {
        let pool = Arc::new(JobPool::new(1));
        let group = JobGroup::new(pool);
        let (release, blocked) = mpsc::channel();
        group.try_submit(move || blocked.recv().unwrap()).unwrap();
        assert!(!group.close_and_wait_timeout(std::time::Duration::ZERO));
        assert_eq!(group.try_submit(|| {}), Err(SubmitError::Closed));
        release.send(()).unwrap();
        assert!(group.close_and_wait_timeout(std::time::Duration::from_secs(5)));
    }

    #[test]
    fn close_rejects_new_work_and_drains_existing_work() {
        let pool = Arc::new(JobPool::new(1));
        let group = JobGroup::new(Arc::clone(&pool));
        let (release, blocked) = mpsc::channel();
        group.try_submit(move || blocked.recv().unwrap()).unwrap();
        group.close();
        assert!(group.is_closed());
        assert_eq!(group.try_submit(|| {}), Err(SubmitError::Closed));
        assert!(matches!(group.try_task(|_| 42), Err(SubmitError::Closed)));
        assert!(!group.wait_timeout(std::time::Duration::ZERO));
        release.send(()).unwrap();
        group.wait();
        assert_eq!(group.pending(), 0);
        assert!(pool.try_submit(|| {}).is_ok());
    }

    #[test]
    fn groups_drain_independently_and_release_rejected_jobs() {
        let pool = Arc::new(JobPool::with_capacity(1, 1));
        let first = JobGroup::new(Arc::clone(&pool));
        let second = JobGroup::new(pool);
        let (release, blocked) = mpsc::channel();
        let (started, ready) = mpsc::channel();
        first
            .try_submit(move || {
                started.send(()).unwrap();
                blocked.recv().unwrap()
            })
            .unwrap();
        ready.recv().unwrap();
        assert_eq!(first.pending(), 1);
        second.wait();
        second.try_submit(|| {}).unwrap();
        assert_eq!(second.try_submit(|| {}), Err(SubmitError::Full));
        assert_eq!(second.pending(), 1);
        release.send(()).unwrap();
        first.wait();
        second.wait();
        assert_eq!((first.pending(), second.pending()), (0, 0));
    }

    #[test]
    fn typed_tasks_release_group_on_cancellation() {
        let pool = Arc::new(JobPool::with_capacity(1, 2));
        let group = JobGroup::new(pool);
        let (started, ready) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        group
            .try_submit(move || {
                started.send(()).unwrap();
                blocked.recv().unwrap();
            })
            .unwrap();
        ready.recv().unwrap();
        let mut task = group.try_task(|_| 42).unwrap();
        task.cancel();
        release.send(()).unwrap();
        group.wait();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match task.try_take() {
                Ok(None) if std::time::Instant::now() < deadline => std::thread::yield_now(),
                result => {
                    assert_eq!(result, Err(crate::task::TaskError::Cancelled));
                    break;
                }
            }
        }
        assert_eq!(group.pending(), 0);
    }

    #[test]
    fn timed_wait_reports_busy_and_drained_groups() {
        let group = JobGroup::new(Arc::new(JobPool::new(1)));
        let (release, blocked) = mpsc::channel();
        group.try_submit(move || blocked.recv().unwrap()).unwrap();
        assert!(!group.wait_timeout(std::time::Duration::ZERO));
        release.send(()).unwrap();
        assert!(group.wait_timeout(std::time::Duration::from_secs(5)));
        assert!(group.wait_timeout(std::time::Duration::ZERO));
    }

    #[test]
    fn panicking_jobs_release_reservations() {
        let group = JobGroup::new(Arc::new(JobPool::new(1)));
        group.try_submit(|| panic!("test")).unwrap();
        group.wait();
        assert_eq!(group.pending(), 0);
    }
}
