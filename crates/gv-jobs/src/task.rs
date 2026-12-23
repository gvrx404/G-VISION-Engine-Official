//! Pollable jobs with cooperative cancellation.
use crate::{JobPool, SubmitError};
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, TryRecvError},
        Arc,
    },
};

#[derive(Clone, Default)]
pub struct Cancellation {
    flag: Arc<AtomicBool>,
    parent: Option<Arc<AtomicBool>>,
}

impl Cancellation {
    pub(crate) fn child(&self) -> Self {
        Self { flag: Arc::default(), parent: Some(Arc::clone(&self.flag)) }
    }

    /// Request cancellation of all work sharing this token.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire) || self.parent.as_ref().is_some_and(|parent| parent.load(Ordering::Acquire))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskError {
    Cancelled,
    Panicked,
    Disconnected,
}

/// Dropping a handle requests cancellation. Running work can check its token.
pub struct Task<T> {
    cancellation: Cancellation,
    receiver: Option<Receiver<Result<T, TaskError>>>,
}

impl<T> Task<T> {
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// Clone the cancellation signal for coordinating related work.
    pub fn cancellation(&self) -> Cancellation {
        self.cancellation.clone()
    }

    /// Wait for a result up to the timeout. A timeout leaves the task available.
    /// Avoid waiting on a worker when the task may need that worker to run.
    pub fn wait_timeout(&mut self, timeout: std::time::Duration) -> Result<Option<T>, TaskError> {
        let receiver = self.receiver.as_ref().ok_or(TaskError::Disconnected)?;
        match receiver.recv_timeout(timeout) {
            Ok(result) => {
                self.receiver = None;
                if self.cancellation.is_cancelled() {
                    Err(TaskError::Cancelled)
                } else {
                    result.map(Some)
                }
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => {
                self.receiver = None;
                Err(TaskError::Disconnected)
            }
        }
    }

    /// Poll once. A completed task cannot be polled again.
    pub fn try_take(&mut self) -> Result<Option<T>, TaskError> {
        let receiver = self.receiver.as_ref().ok_or(TaskError::Disconnected)?;
        match receiver.try_recv() {
            Ok(result) => {
                self.receiver = None;
                if self.cancellation.is_cancelled() {
                    Err(TaskError::Cancelled)
                } else {
                    result.map(Some)
                }
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                self.receiver = None;
                Err(TaskError::Disconnected)
            }
        }
    }
}

impl<T> Drop for Task<T> {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl JobPool {
    /// Submit without blocking the calling thread.
    pub fn try_task<T: Send + 'static>(
        &self,
        work: impl FnOnce(Cancellation) -> T + Send + 'static,
    ) -> Result<Task<T>, SubmitError> {
        self.try_task_with_cancellation(Cancellation::default(), work)
    }

    pub(crate) fn try_task_with_cancellation<T: Send + 'static>(
        &self,
        cancellation: Cancellation,
        work: impl FnOnce(Cancellation) -> T + Send + 'static,
    ) -> Result<Task<T>, SubmitError> {
        let token = cancellation.clone();
        let (sender, receiver) = mpsc::channel();
        self.try_submit(move || {
            let result = if token.is_cancelled() {
                Err(TaskError::Cancelled)
            } else {
                catch_unwind(AssertUnwindSafe(|| work(token.clone()))).map_err(|_| TaskError::Panicked)
            };
            let _ = sender.send(result);
        })?;
        Ok(Task { cancellation, receiver: Some(receiver) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn wait<T>(task: &mut Task<T>) -> Result<Option<T>, TaskError> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match task.try_take() {
                Ok(None) if Instant::now() < deadline => std::thread::yield_now(),
                result => return result,
            }
        }
    }

    #[test]
    fn result_and_panic_are_reported_once() {
        let pool = JobPool::new(1);
        let mut task = pool.try_task(|_| 42).unwrap();
        assert_eq!(wait(&mut task), Ok(Some(42)));
        assert_eq!(task.try_take(), Err(TaskError::Disconnected));
        let mut panic_task = pool.try_task::<()>(|_| panic!("test")).unwrap();
        assert_eq!(wait(&mut panic_task), Err(TaskError::Panicked));
        let mut next = pool.try_task(|_| 7).unwrap();
        assert_eq!(wait(&mut next), Ok(Some(7)));
    }

    #[test]
    fn timed_wait_preserves_task_until_completion() {
        let pool = JobPool::new(1);
        let (release, blocked) = mpsc::channel();
        let mut task = pool
            .try_task(move |_| {
                blocked.recv().unwrap();
                42
            })
            .unwrap();
        assert_eq!(task.wait_timeout(Duration::ZERO), Ok(None));
        release.send(()).unwrap();
        assert_eq!(task.wait_timeout(Duration::from_secs(5)), Ok(Some(42)));
        assert_eq!(task.try_take(), Err(TaskError::Disconnected));
    }

    #[test]
    fn shared_token_cancels_task_from_another_owner() {
        let pool = JobPool::new(1);
        let (release, blocked) = mpsc::channel();
        let mut task = pool
            .try_task(move |token| {
                blocked.recv().unwrap();
                token.is_cancelled()
            })
            .unwrap();
        let cancellation = task.cancellation();
        cancellation.cancel();
        release.send(()).unwrap();
        assert!(cancellation.is_cancelled());
        assert_eq!(task.wait_timeout(Duration::from_secs(5)), Err(TaskError::Cancelled));
    }

    #[test]
    fn cancelled_task_does_not_publish_a_result() {
        let pool = JobPool::new(1);
        let (release, blocked) = mpsc::channel();
        let mut task = pool
            .try_task(move |token| {
                blocked.recv().unwrap();
                token.is_cancelled()
            })
            .unwrap();
        task.cancel();
        release.send(()).unwrap();
        assert_eq!(wait(&mut task), Err(TaskError::Cancelled));
    }
}
