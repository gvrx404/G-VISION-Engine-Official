//! Bounded background reads from a streaming pack.
use crate::stream_pack::{PackIndex, StreamPack};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError},
        Arc, Mutex, OnceLock,
    },
    thread::{self, JoinHandle},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket(u64);

#[derive(Debug)]
pub enum Outcome {
    Loaded(Vec<u8>),
    Missing,
    Cancelled,
    Failed(io::Error),
}

#[derive(Debug)]
pub struct Completion {
    pub ticket: Ticket,
    pub outcome: Outcome,
}

struct Pending {
    cancelled: Arc<AtomicBool>,
    reserved: usize,
}

struct Request {
    ticket: Ticket,
    name: String,
    limit: usize,
    cancelled: Arc<AtomicBool>,
}

// Readers have independent logical positions while sharing one opened file.
// This keeps the index and data on the same file even if the path is replaced.
#[derive(Clone)]
struct PackReader {
    file: Arc<Mutex<File>>,
    position: u64,
    length: u64,
}

impl Read for PackReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let mut file = self.file.lock().map_err(|_| io::Error::other("pack file lock poisoned"))?;
        file.seek(SeekFrom::Start(self.position))?;
        let count = file.read(buffer)?;
        self.position =
            self.position.checked_add(count as u64).ok_or_else(|| io::Error::other("pack offset overflow"))?;
        Ok(count)
    }
}

impl Seek for PackReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let next = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            SeekFrom::End(delta) => self.length.checked_add_signed(delta),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid pack seek"))?;
        self.position = next;
        Ok(next)
    }
}

struct OpenPack {
    reader: PackReader,
    index: PackIndex,
}

pub struct AsyncPackLoader {
    // The frame thread never waits on file open or index parsing.
    published_index: Arc<OnceLock<PackIndex>>,
    sender: Option<SyncSender<Request>>,
    completions: Receiver<Completion>,
    workers: Vec<JoinHandle<()>>,
    pending: HashMap<Ticket, Pending>,
    reserved_bytes: usize,
    byte_budget: usize,
    next: u64,
    capacity: usize,
}

impl AsyncPackLoader {
    /// Outstanding requests include completed reads until their completion is polled.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Number of requests that can be outstanding within the configured budget.
    /// The worker queue may still temporarily reject a submission.
    pub fn available_capacity(&self) -> usize {
        self.capacity.saturating_sub(self.pending.len())
    }

    /// Maximum decoded payload bytes reserved by outstanding requests.
    pub fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Refuse a budget smaller than existing reservations.
    pub fn set_byte_budget(&mut self, budget: usize) -> bool {
        if budget < self.reserved_bytes {
            return false;
        }
        self.byte_budget = budget;
        true
    }

    pub fn new(path: PathBuf, workers: usize, capacity: usize) -> Option<Self> {
        if workers == 0 || workers > 64 || capacity == 0 {
            return None;
        }
        let (sender, receiver) = mpsc::sync_channel::<Request>(capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        let (done, completions) = mpsc::channel();
        let index = Arc::new(Mutex::new(None::<OpenPack>));
        let published_index = Arc::new(OnceLock::new());
        let mut handles = Vec::new();
        for _ in 0..workers {
            let receiver = Arc::clone(&receiver);
            let done = done.clone();
            let path = path.clone();
            let index = Arc::clone(&index);
            let published_index = Arc::clone(&published_index);
            handles.push(thread::spawn(move || {
                // Each worker owns a logical seek position on the same file.
                let mut pack: Option<StreamPack<PackReader>> = None;
                let mut decode_scratch = Vec::new();
                loop {
                    let request = match receiver.lock() {
                        Ok(rx) => match rx.recv() {
                            Ok(r) => r,
                            Err(_) => break,
                        },
                        Err(_) => break,
                    };
                    let outcome = if request.cancelled.load(Ordering::Acquire) {
                        Outcome::Cancelled
                    } else {
                        let result = (|| {
                            if pack.is_none() {
                                let mut shared =
                                    index.lock().map_err(|_| io::Error::other("pack index lock poisoned"))?;
                                if shared.is_none() {
                                    let file = File::open(&path)?;
                                    let length = file.metadata()?.len();
                                    let reader = PackReader { file: Arc::new(Mutex::new(file)), position: 0, length };
                                    let opened = StreamPack::open(reader.clone())?;
                                    let _ = published_index.set(opened.index());
                                    *shared = Some(OpenPack { reader, index: opened.index() });
                                }
                                let opened = shared.as_ref().unwrap();
                                pack = Some(StreamPack::with_index(opened.reader.clone(), opened.index.clone()));
                            }
                            let mut output = Vec::new();
                            let found = pack.as_mut().unwrap().read_entry_into_until(
                                &request.name,
                                request.limit,
                                &mut output,
                                &mut decode_scratch,
                                || request.cancelled.load(Ordering::Acquire),
                            )?;
                            Ok(if found { Some(output) } else { None })
                        })();
                        if request.cancelled.load(Ordering::Acquire) {
                            Outcome::Cancelled
                        } else {
                            match result {
                                Ok(Some(bytes)) => Outcome::Loaded(bytes),
                                Ok(None) => Outcome::Missing,
                                Err(e) => Outcome::Failed(e),
                            }
                        }
                    };
                    if done.send(Completion { ticket: request.ticket, outcome }).is_err() {
                        break;
                    }
                }
            }));
        }
        Some(Self {
            published_index,
            sender: Some(sender),
            completions,
            workers: handles,
            pending: HashMap::new(),
            reserved_bytes: 0,
            byte_budget: usize::MAX,
            next: 0,
            capacity,
        })
    }

    /// Stop accepting requests and cooperatively cancel outstanding reads.
    /// Poll shutdown from later frames before dropping the loader.
    pub fn request_shutdown(&mut self) {
        for pending in self.pending.values() {
            pending.cancelled.store(true, Ordering::Release);
        }
        self.sender.take();
    }

    /// Join only workers that have already exited. Dropping before this
    /// returns true still joins synchronously.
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
        if self.workers.is_empty() {
            self.pending.clear();
            self.reserved_bytes = 0;
            while self.completions.try_recv().is_ok() {}
            true
        } else {
            false
        }
    }

    /// Before the initial open, charge the full read limit. Once the worker
    /// publishes the validated index, charge only the decoded payload size.
    /// Missing entries consume a ticket but have no decoded payload.
    pub fn reservation_for(&self, name: &str, limit: usize) -> usize {
        let Some(index) = self.published_index.get() else { return limit };
        index.entry_info(name).map_or(0, |entry| entry.raw_bytes.min(limit as u64) as usize)
    }

    /// Submit only when the outstanding request budget permits it.
    pub fn request(&mut self, name: String, limit: usize) -> Option<Ticket> {
        if self.pending.len() >= self.capacity || !crate::stream_pack::valid_name(&name) {
            return None;
        }
        let charge = self.reservation_for(&name, limit);
        let reserved = self.reserved_bytes.checked_add(charge)?;
        if reserved > self.byte_budget {
            return None;
        }
        let id = self.next.checked_add(1)?;
        let ticket = Ticket(id);
        let cancelled = Arc::new(AtomicBool::new(false));
        let request = Request { ticket, name, limit, cancelled: Arc::clone(&cancelled) };
        match self.sender.as_ref()?.try_send(request) {
            Ok(()) => {
                self.next = id;
                self.pending.insert(ticket, Pending { cancelled, reserved: charge });
                self.reserved_bytes = reserved;
                Some(ticket)
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => None,
        }
    }

    /// Submit requests in order, returning a ticket or rejection for each
    /// input. Accepted requests count against the same outstanding budget.
    pub fn request_batch_into(
        &mut self,
        requests: impl IntoIterator<Item = (String, usize)>,
        output: &mut Vec<Option<Ticket>>,
    ) {
        output.clear();
        for (name, limit) in requests {
            output.push(self.request(name, limit));
        }
    }

    /// Cancellation is cooperative around the read and decode operation.
    pub fn cancel(&self, ticket: Ticket) -> bool {
        if let Some(pending) = self.pending.get(&ticket) {
            pending.cancelled.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    pub fn poll(&mut self) -> Option<Completion> {
        let mut completion = self.completions.try_recv().ok()?;
        if let Some(pending) = self.pending.remove(&completion.ticket) {
            self.reserved_bytes -= pending.reserved;
            if pending.cancelled.load(Ordering::Acquire) {
                completion.outcome = Outcome::Cancelled;
            }
        }
        Some(completion)
    }

    /// Drain at most `budget` completions into reusable storage. Pending
    /// requests remain charged against capacity until polled.
    pub fn poll_into(&mut self, budget: usize, output: &mut Vec<Completion>) {
        output.clear();
        for _ in 0..budget.min(self.pending.len()) {
            let Some(completion) = self.poll() else { break };
            output.push(completion);
        }
    }
}

impl Drop for AsyncPackLoader {
    fn drop(&mut self) {
        self.request_shutdown();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant},
    };

    #[test]
    fn shutdown_rejects_requests_and_can_be_polled() {
        let path = std::env::temp_dir().join(format!("gv-shutdown-{}.bin", uuid::Uuid::new_v4()));
        let mut loader = AsyncPackLoader::new(path, 2, 4).unwrap();
        assert!(!loader.poll_shutdown());
        loader.request("missing".into(), 32);
        loader.request_shutdown();
        assert!(loader.request("another".into(), 32).is_none());
        let deadline = Instant::now() + Duration::from_secs(5);
        while !loader.poll_shutdown() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(loader.poll_shutdown());
        assert!(loader.poll().is_none());
    }

    #[test]
    fn replacing_pack_path_keeps_existing_loader_on_original_snapshot() {
        let path = std::env::temp_dir().join(format!("gv-snapshot-{}.bin", uuid::Uuid::new_v4()));
        let old = path.with_extension("old");
        let encode = |value| crate::stream_pack::encode(&BTreeMap::from([("tile".into(), vec![value; 64])])).unwrap();
        std::fs::write(&path, encode(7)).unwrap();
        let mut loader = AsyncPackLoader::new(path.clone(), 4, 8).unwrap();
        let wait = |loader: &mut AsyncPackLoader| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(completion) = loader.poll() {
                    break completion.outcome;
                }
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            }
        };
        loader.request("tile".into(), 1024).unwrap();
        assert!(matches!(wait(&mut loader), Outcome::Loaded(bytes) if bytes == vec![7; 64]));
        std::fs::rename(&path, &old).unwrap();
        std::fs::write(&path, encode(9)).unwrap();
        for _ in 0..4 {
            loader.request("tile".into(), 1024).unwrap();
        }
        for _ in 0..4 {
            assert!(matches!(wait(&mut loader), Outcome::Loaded(bytes) if bytes == vec![7; 64]));
        }
        drop(loader);
        let mut replacement = AsyncPackLoader::new(path.clone(), 1, 1).unwrap();
        replacement.request("tile".into(), 1024).unwrap();
        assert!(matches!(wait(&mut replacement), Outcome::Loaded(bytes) if bytes == vec![9; 64]));
        drop(replacement);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(old).unwrap();
    }

    #[test]
    fn batch_requests_report_partial_acceptance_in_order() {
        let path = std::env::temp_dir().join(format!("gv-submit-{}.bin", uuid::Uuid::new_v4()));
        std::fs::write(&path, crate::stream_pack::encode(&BTreeMap::from([("tile".into(), vec![1])])).unwrap())
            .unwrap();
        let mut loader = AsyncPackLoader::new(path.clone(), 1, 2).unwrap();
        let mut tickets = Vec::with_capacity(8);
        loader.request_batch_into(
            [("../bad".into(), 8), ("tile".into(), 8), ("missing".into(), 8), ("tile".into(), 8)],
            &mut tickets,
        );
        assert!(tickets[0].is_none());
        assert!(tickets[1].is_some() && tickets[2].is_some());
        assert!(tickets[3].is_none());
        assert_eq!(loader.pending_count(), 2);
        assert_eq!(tickets.capacity(), 8);
        loader.cancel(tickets[1].unwrap());
        drop(loader);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn batch_poll_respects_budget() {
        let path = std::env::temp_dir().join(format!("gv-batch-{}.bin", uuid::Uuid::new_v4()));
        std::fs::write(&path, crate::stream_pack::encode(&BTreeMap::from([("tile".into(), vec![1])])).unwrap())
            .unwrap();
        let mut loader = AsyncPackLoader::new(path.clone(), 1, 2).unwrap();
        loader.request("tile".into(), 10).unwrap();
        loader.request("tile".into(), 10).unwrap();
        let mut output = Vec::new();
        loader.poll_into(0, &mut output);
        assert_eq!(loader.pending_count(), 2);
        let deadline = Instant::now() + Duration::from_secs(5);
        for remaining in [1, 0] {
            while output.is_empty() {
                assert!(Instant::now() < deadline);
                loader.poll_into(1, &mut output);
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(output.len(), 1);
            assert_eq!(loader.pending_count(), remaining);
            output.clear();
        }
        drop(loader);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn bounded_load_cancel_and_missing() {
        let path = std::env::temp_dir().join(format!("gv-pack-{}.bin", uuid::Uuid::new_v4()));
        let bytes = crate::stream_pack::encode(&BTreeMap::from([("tile".into(), vec![7; 1024])])).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let mut loader = AsyncPackLoader::new(path.clone(), 2, 3).unwrap();
        assert!(loader.request("../invalid".into(), 2048).is_none());
        let a = loader.request("tile".into(), 2048).unwrap();
        let b = loader.request("missing".into(), 2048).unwrap();
        let c = loader.request("tile".into(), 2048).unwrap();
        assert_eq!(loader.pending_count(), 3);
        assert_eq!(loader.available_capacity(), 0);
        assert!(loader.request("tile".into(), 2048).is_none());
        assert!(loader.cancel(c));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut results = HashMap::new();
        while results.len() < 3 && Instant::now() < deadline {
            if let Some(done) = loader.poll() {
                results.insert(done.ticket, done.outcome);
            } else {
                thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(matches!(results.get(&a), Some(Outcome::Loaded(v)) if v.len()==1024));
        assert!(matches!(results.get(&b), Some(Outcome::Missing)));
        assert!(matches!(results.get(&c), Some(Outcome::Cancelled)));
        assert_eq!(loader.pending_count(), 0);
        assert_eq!(loader.available_capacity(), 3);
        drop(loader);
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
mod byte_budget_tests {
    use super::*;

    #[test]
    fn reservations_remain_charged_until_completion_is_polled() {
        let mut loader = AsyncPackLoader::new(PathBuf::from("missing-pack-for-budget-test"), 1, 3).unwrap();
        assert!(loader.set_byte_budget(10));
        let ticket = loader.request("one".into(), 8).unwrap();
        assert_eq!(loader.reserved_bytes(), 8);
        assert!(!loader.set_byte_budget(7));
        assert!(loader.request("two".into(), 3).is_none());
        assert!(loader.cancel(ticket));
        assert_eq!(loader.reserved_bytes(), 8);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(completion) = loader.poll() {
                assert!(matches!(completion.outcome, Outcome::Cancelled));
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(loader.reserved_bytes(), 0);
        assert!(loader.set_byte_budget(0));
        assert!(loader.request("three".into(), 1).is_none());
    }
}
