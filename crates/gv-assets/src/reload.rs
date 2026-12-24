//! Coordinate file changes, dependency loading and atomic cache updates.
use crate::{
    async_pack::AsyncPackLoader,
    cache::{AssetCache, AssetLoadReport},
    dependencies::{DependencyGraph, DependencyLoader, DependencyProgress},
    AssetId,
};
use std::path::PathBuf;

pub struct ReloadController {
    loader: Option<DependencyLoader>,
    pack: PathBuf,
    workers: usize,
    capacity: usize,
    dirty: bool,
    active_request: Option<ReloadRequest>,
    published_request: Option<ReloadRequest>,
    last_error: Option<String>,
    last_changed: Option<usize>,
    last_load_report: Option<AssetLoadReport>,
    observed_graph_revision: Option<u64>,
    observed_root_signature: Option<(AssetId, u64)>,
    stopping: bool,
}

/// Observable state of the reload service for editor diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReloadStatus {
    Pending,
    Loading { replacement_pending: bool },
    Ready,
    Stopping,
    Stopped,
    Failed(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ReloadRequest {
    pub root: AssetId,
    pub entry_limit: usize,
    pub total_limit: usize,
}

impl ReloadController {
    /// The pack is reopened for each reload to observe newly cooked files.
    pub fn new(pack: PathBuf, workers: usize, capacity: usize) -> Self {
        Self {
            loader: None,
            pack,
            workers,
            capacity,
            dirty: true,
            active_request: None,
            published_request: None,
            last_error: None,
            last_changed: None,
            last_load_report: None,
            observed_graph_revision: None,
            observed_root_signature: None,
            stopping: false,
        }
    }

    /// Stop accepting reloads and cancel any active load. Poll shutdown
    /// before dropping the controller to avoid joining workers on the frame thread.
    pub fn request_shutdown(&mut self) {
        self.stopping = true;
        self.dirty = false;
        if let Some(loader) = &mut self.loader {
            loader.request_shutdown();
        }
    }

    pub fn poll_shutdown(&mut self) -> bool {
        if !self.stopping {
            return false;
        }
        if let Some(loader) = &mut self.loader {
            if !loader.poll_shutdown() {
                return false;
            }
        }
        self.loader = None;
        self.active_request = None;
        true
    }

    /// Read frame-safe progress without consuming a completion.
    pub fn progress(&self) -> Option<DependencyProgress> {
        self.loader.as_ref().and_then(DependencyLoader::progress)
    }

    /// Number of changed payloads in the last successful publication.
    /// None means no load has been published yet.
    pub fn last_changed(&self) -> Option<usize> {
        self.last_changed
    }

    /// Snapshot from the most recently published cache load.
    pub fn last_load_report(&self) -> Option<AssetLoadReport> {
        self.last_load_report
    }

    pub fn status(&self) -> ReloadStatus {
        if self.stopping {
            return if self.loader.is_some() { ReloadStatus::Stopping } else { ReloadStatus::Stopped };
        }
        if self.loader.is_some() {
            ReloadStatus::Loading { replacement_pending: self.dirty }
        } else if self.dirty {
            ReloadStatus::Pending
        } else if let Some(error) = &self.last_error {
            ReloadStatus::Failed(error.clone())
        } else if self.published_request.is_some() {
            ReloadStatus::Ready
        } else {
            ReloadStatus::Pending
        }
    }

    /// Request a reload even if source metadata has not changed.
    pub fn invalidate(&mut self) {
        if !self.stopping {
            self.dirty = true;
        }
    }

    /// Pass the same scan results to every controller. Changes observed while
    /// loading schedule another pass. Failed loads preserve the cache.
    /// The caller recooks the pack before reporting source changes.
    pub fn update(
        &mut self,
        changed: &[AssetId],
        graph: &DependencyGraph,
        request: ReloadRequest,
        cache: &mut AssetCache,
        mut name: impl FnMut(AssetId) -> Option<String>,
    ) -> Option<Result<(), String>> {
        if self.stopping {
            return None;
        }
        if self.observed_graph_revision != Some(graph.revision())
            || self.observed_root_signature.is_none_or(|(root, _)| root != request.root)
        {
            let signature = graph.root_signature(request.root);
            if self
                .observed_root_signature
                .is_some_and(|(root, previous)| root == request.root && previous != signature)
            {
                self.dirty = true;
            }
            self.observed_root_signature = Some((request.root, signature));
            self.observed_graph_revision = Some(graph.revision());
        }
        if !changed.is_empty() && graph.affected_by(changed.iter().copied()).contains(&request.root) {
            self.dirty = true;
        }
        if self.active_request.or(self.published_request).is_some_and(|previous| previous != request) {
            self.dirty = true;
        }
        if let Some(loader) = &mut self.loader {
            let result = loader.poll()?;
            self.loader = None;
            let completed_request = self.active_request.take();
            // A newer source revision arrived while this load was running.
            // Keep the previous generation until the replacement is ready.
            if self.dirty {
                return None;
            }
            let applied = graph.load_order(request.root).map_err(|error| format!("{error:?}")).and_then(|ids| {
                let protected = ids.into_iter().collect();
                cache.apply_load_with_lru_eviction(result, &protected)
            });
            match &applied {
                Ok(report) => {
                    self.last_changed = Some(report.changed_entries);
                    self.last_load_report = Some(*report);
                    self.published_request = completed_request;
                    self.last_error = None;
                }
                Err(error) => self.last_error = Some(error.clone()),
            }
            return Some(applied.map(|_| ()));
        }
        if self.dirty {
            self.dirty = false;
            self.last_error = None;
            let Some(pack) = AsyncPackLoader::new(self.pack.clone(), self.workers, self.capacity) else {
                let error = "Invalid loader configuration".to_string();
                self.last_error = Some(error.clone());
                return Some(Err(error));
            };
            let mut loader = DependencyLoader::new(pack);
            match loader.start_with_budget(graph, request.root, request.entry_limit, request.total_limit, &mut name) {
                Ok(()) => {
                    self.loader = Some(loader);
                    self.active_request = Some(request);
                }
                Err(error) => {
                    self.last_error = Some(error.clone());
                    return Some(Err(error));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AssetServer;
    use std::{
        collections::BTreeMap,
        fs,
        time::{Duration, Instant},
    };

    #[test]
    fn shutdown_cancels_reload_without_publishing() {
        let root = AssetId(uuid::Uuid::new_v4());
        let mut graph = DependencyGraph::default();
        graph.insert(root, vec![]);
        let mut controller = ReloadController::new(std::env::temp_dir().join("unused-gv-pack"), 1, 1);
        let mut cache = AssetCache::new(32);
        let request = ReloadRequest { root, entry_limit: 32, total_limit: 32 };
        controller.update(&[], &graph, request, &mut cache, |_| Some("root".into()));
        controller.request_shutdown();
        assert_eq!(controller.status(), ReloadStatus::Stopping);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !controller.poll_shutdown() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        controller.invalidate();
        assert!(controller.update(&[], &graph, request, &mut cache, |_| Some("root".into())).is_none());
        assert_eq!(controller.status(), ReloadStatus::Stopped);
        assert_eq!(cache.generation(), 0);
    }

    #[test]
    fn unrelated_graph_edits_do_not_change_root_signature() {
        let root = AssetId(uuid::Uuid::from_u128(1));
        let dep = AssetId(uuid::Uuid::from_u128(2));
        let other = AssetId(uuid::Uuid::from_u128(3));
        let mut graph = DependencyGraph::default();
        graph.insert(root, vec![dep]);
        graph.insert(dep, vec![]);
        let signature = graph.root_signature(root);
        graph.insert(other, vec![]);
        assert_eq!(graph.root_signature(root), signature);
        graph.insert(dep, vec![other]);
        assert_ne!(graph.root_signature(root), signature);
    }

    #[test]
    fn graph_change_during_load_restarts_before_publish() {
        let dir = std::env::temp_dir().join(format!("gv-graph-reload-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let pack = dir.join("pack");
        fs::write(
            &pack,
            crate::stream_pack::encode(&BTreeMap::from([("root".into(), vec![1]), ("dep".into(), vec![2])])).unwrap(),
        )
        .unwrap();
        let root = AssetId(uuid::Uuid::new_v4());
        let dep = AssetId(uuid::Uuid::new_v4());
        let mut graph = DependencyGraph::default();
        graph.insert(root, vec![]);
        let revision = graph.revision();
        graph.insert(root, vec![]);
        assert_eq!(graph.revision(), revision);
        let mut controller = ReloadController::new(pack, 1, 2);
        let mut cache = AssetCache::new(32);
        let request = ReloadRequest { root, entry_limit: 32, total_limit: 32 };
        assert!(controller.update(&[], &graph, request, &mut cache, |_| Some("root".into())).is_none());
        graph.insert(dep, vec![]);
        graph.insert(root, vec![dep]);
        assert_ne!(graph.revision(), revision);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(result) = controller
                .update(&[], &graph, request, &mut cache, |id| Some(if id == root { "root" } else { "dep" }.into()))
            {
                result.unwrap();
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(cache.generation(), 1);
        assert_eq!(&*cache.get(dep).unwrap(), &[2]);
        graph.insert(AssetId(uuid::Uuid::from_u128(100)), vec![]);
        assert!(controller.update(&[], &graph, request, &mut cache, |_| None).is_none());
        assert_eq!(controller.status(), ReloadStatus::Ready);
        assert_eq!(cache.generation(), 1);
        assert_eq!(controller.last_changed(), Some(2));
        controller.invalidate();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(result) = controller
                .update(&[], &graph, request, &mut cache, |id| Some(if id == root { "root" } else { "dep" }.into()))
            {
                result.unwrap();
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(controller.last_changed(), Some(0));
        assert_eq!(cache.generation(), 1);
        drop(controller);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn status_reports_invalid_requests_and_retry() {
        let pack = std::env::temp_dir().join(format!("gv-missing-{}", uuid::Uuid::new_v4()));
        let root = AssetId(uuid::Uuid::new_v4());
        let graph = DependencyGraph::default();
        let mut controller = ReloadController::new(pack, 1, 1);
        let mut cache = AssetCache::new(32);
        let request = ReloadRequest { root, entry_limit: 32, total_limit: 32 };
        assert_eq!(controller.status(), ReloadStatus::Pending);
        assert!(controller.update(&[], &graph, request, &mut cache, |_| None).unwrap().is_err());
        assert!(matches!(controller.status(), ReloadStatus::Failed(_)));
        controller.invalidate();
        assert_eq!(controller.status(), ReloadStatus::Pending);
        assert_eq!(cache.generation(), 0);
    }

    #[test]
    fn changing_root_after_publish_starts_a_new_load() {
        let dir = std::env::temp_dir().join(format!("gv-root-switch-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let pack = dir.join("pack");
        fs::write(
            &pack,
            crate::stream_pack::encode(&BTreeMap::from([("a".into(), vec![1]), ("b".into(), vec![2])])).unwrap(),
        )
        .unwrap();
        let a = AssetId(uuid::Uuid::new_v4());
        let b = AssetId(uuid::Uuid::new_v4());
        let mut graph = DependencyGraph::default();
        graph.insert(a, vec![]);
        graph.insert(b, vec![]);
        let mut controller = ReloadController::new(pack, 1, 1);
        let mut cache = AssetCache::new(32);
        for (root, expected) in [(a, 1), (b, 2)] {
            let request = ReloadRequest { root, entry_limit: 32, total_limit: 32 };
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(result) = controller
                    .update(&[], &graph, request, &mut cache, |id| Some(if id == a { "a" } else { "b" }.into()))
                {
                    result.unwrap();
                    break;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(&*cache.get(root).unwrap(), &[expected]);
        }
        drop(controller);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalidation_during_load_does_not_publish_stale_generation() {
        let dir = std::env::temp_dir().join(format!("gv-stale-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let pack = dir.join("pack");
        let write = |n| {
            fs::write(&pack, crate::stream_pack::encode(&BTreeMap::from([("root".into(), vec![n])])).unwrap()).unwrap()
        };
        write(1);
        let root = AssetId(uuid::Uuid::new_v4());
        let mut graph = DependencyGraph::default();
        graph.insert(root, vec![]);
        let request = ReloadRequest { root, entry_limit: 32, total_limit: 32 };
        let mut controller = ReloadController::new(pack.clone(), 1, 1);
        let mut cache = AssetCache::new(32);
        assert!(controller.update(&[], &graph, request, &mut cache, |_| Some("root".into())).is_none());
        assert_eq!(controller.status(), ReloadStatus::Loading { replacement_pending: false });
        assert_eq!(controller.progress().unwrap().queued, 1);
        controller.invalidate();
        assert_eq!(controller.status(), ReloadStatus::Loading { replacement_pending: true });
        write(2);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(result) = controller.update(&[], &graph, request, &mut cache, |_| Some("root".into())) {
                result.unwrap();
                break;
            }
            assert_eq!(cache.generation(), 0);
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(&*cache.get(root).unwrap(), &[2]);
        assert_eq!(cache.generation(), 1);
        drop(controller);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reload_reopens_pack_and_preserves_cache_on_failure() {
        let dir = std::env::temp_dir().join(format!("gv-reload-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let source = dir.join("source");
        let pack = dir.join("pack");
        fs::write(&source, b"1").unwrap();
        let write_pack = |value| {
            fs::write(&pack, crate::stream_pack::encode(&BTreeMap::from([("root".into(), vec![value])])).unwrap())
                .unwrap()
        };
        write_pack(1);
        let mut server = AssetServer::default();
        let root = server.register(&source);
        let mut graph = DependencyGraph::default();
        graph.insert(root, vec![]);
        let request = ReloadRequest { root, entry_limit: 64, total_limit: 64 };
        let mut controller = ReloadController::new(pack.clone(), 1, 1);
        let mut cache = AssetCache::new(64);
        let mut update = |controller: &mut ReloadController, cache: &mut AssetCache| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(result) =
                    controller.update(&server.scan_changes(), &graph, request, cache, |_| Some("root".into()))
                {
                    break result;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        update(&mut controller, &mut cache).unwrap();
        assert_eq!(&*cache.get(root).unwrap(), &[1]);
        fs::write(&source, b"changed").unwrap();
        write_pack(2);
        update(&mut controller, &mut cache).unwrap();
        assert_eq!(&*cache.get(root).unwrap(), &[2]);
        fs::write(&pack, b"invalid").unwrap();
        controller.invalidate();
        assert!(update(&mut controller, &mut cache).is_err());
        assert_eq!(&*cache.get(root).unwrap(), &[2]);
        drop(controller);
        fs::remove_dir_all(dir).unwrap();
    }
}
