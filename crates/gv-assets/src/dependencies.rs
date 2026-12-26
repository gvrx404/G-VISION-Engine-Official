//! Dependency ordering for cooked asset loading.
use crate::AssetId;
use std::collections::{HashMap, HashSet};

const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
const MAX_MANIFEST_ENTRIES: usize = 100_000;

#[derive(Debug, PartialEq, Eq)]
pub enum DependencyError {
    Missing(AssetId),
    Cycle(AssetId),
}

#[derive(Default)]
pub struct DependencyGraph {
    dependencies: HashMap<AssetId, Vec<AssetId>>,
    revision: u64,
}

static NEXT_GRAPH_REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    entries: Vec<ManifestEntry>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestEntry {
    id: AssetId,
    dependencies: Vec<AssetId>,
}

impl DependencyGraph {
    /// Process-local revision for detecting changes during asynchronous loads.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Hash the reachable dependency structure, including missing IDs.
    /// Unrelated graph edits leave this signature unchanged.
    pub fn root_signature(&self, root: AssetId) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut visited = HashSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if visited.insert(id) {
                if let Some(deps) = self.dependencies.get(&id) {
                    pending.extend(deps);
                }
            }
        }
        let mut ids: Vec<_> = visited.into_iter().collect();
        ids.sort_unstable();
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        for id in ids {
            id.hash(&mut hash);
            self.dependencies.get(&id).hash(&mut hash);
        }
        hash.finish()
    }

    pub fn contains(&self, id: AssetId) -> bool {
        self.dependencies.contains_key(&id)
    }
    /// Serialize in stable ID order for cooked asset manifests.
    pub fn manifest_json(&self) -> Result<String, String> {
        if self.dependencies.len() > MAX_MANIFEST_ENTRIES {
            return Err("Dependency manifest exceeds entry limit".into());
        }
        if self.dependencies.values().flatten().any(|id| !self.dependencies.contains_key(id)) {
            return Err("Dependency manifest contains a missing asset ID".into());
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.dependencies.len()).map_err(|e| e.to_string())?;
        let mut estimated_bytes = 64usize;
        for (&id, deps) in &self.dependencies {
            // UUIDs occupy 36 bytes in JSON. This bound includes pretty-print
            // punctuation and indentation, so oversized graphs fail preflight.
            let entry_bytes = deps
                .len()
                .checked_mul(48)
                .and_then(|bytes| bytes.checked_add(128))
                .ok_or_else(|| "Dependency manifest size overflow".to_owned())?;
            estimated_bytes = estimated_bytes
                .checked_add(entry_bytes)
                .ok_or_else(|| "Dependency manifest size overflow".to_owned())?;
            if estimated_bytes > MAX_MANIFEST_BYTES {
                return Err("Dependency manifest exceeds size limit".into());
            }
            let mut dependencies = Vec::new();
            dependencies.try_reserve_exact(deps.len()).map_err(|e| e.to_string())?;
            dependencies.extend_from_slice(deps);
            entries.push(ManifestEntry { id, dependencies });
        }
        entries.sort_unstable_by_key(|entry| entry.id);
        let json = serde_json::to_string_pretty(&Manifest { version: 1, entries }).map_err(|e| e.to_string())?;
        if json.len() > MAX_MANIFEST_BYTES {
            return Err("Dependency manifest exceeds size limit".into());
        }
        Ok(json)
    }

    /// Read a bounded manifest. Cycles are checked when a root is requested.
    pub fn from_manifest_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_MANIFEST_BYTES {
            return Err("Dependency manifest exceeds size limit".into());
        }
        let manifest: Manifest = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if manifest.version != 1 || manifest.entries.len() > MAX_MANIFEST_ENTRIES {
            return Err("Unsupported dependency manifest".into());
        }
        let mut graph = Self::default();
        graph.dependencies.try_reserve(manifest.entries.len()).map_err(|e| e.to_string())?;
        for entry in manifest.entries {
            if graph.dependencies.contains_key(&entry.id) {
                return Err("Duplicate asset ID".into());
            }
            graph.insert(entry.id, entry.dependencies);
        }
        if graph.dependencies.values().flatten().any(|id| !graph.dependencies.contains_key(id)) {
            return Err("Missing dependency ID".into());
        }
        Ok(graph)
    }

    pub fn insert(&mut self, id: AssetId, mut dependencies: Vec<AssetId>) {
        dependencies.sort_unstable();
        dependencies.dedup();
        if self.dependencies.get(&id) != Some(&dependencies) {
            self.dependencies.insert(id, dependencies);
            self.revision = NEXT_GRAPH_REVISION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Apply a batch of dependency updates atomically. The final graph must
    /// have no missing dependencies or cycles. Repeated IDs use the last update.
    /// Returns false when the normalized graph is unchanged.
    pub fn update_checked(
        &mut self,
        updates: impl IntoIterator<Item = (AssetId, Vec<AssetId>)>,
    ) -> Result<bool, DependencyError> {
        let mut staged = Self { dependencies: self.dependencies.clone(), revision: self.revision };
        for (id, mut dependencies) in updates {
            dependencies.sort_unstable();
            dependencies.dedup();
            staged.dependencies.insert(id, dependencies);
        }
        staged.validate_all()?;
        if staged.dependencies == self.dependencies {
            return Ok(false);
        }
        self.dependencies = staged.dependencies;
        self.revision = NEXT_GRAPH_REVISION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// Include changed assets and every transitive consumer that needs reloading.
    /// Results are sorted by ID and contain each asset once, even for cycles.
    pub fn affected_by(&self, changed: impl IntoIterator<Item = AssetId>) -> Vec<AssetId> {
        let mut reverse: HashMap<AssetId, Vec<AssetId>> = HashMap::new();
        for (&consumer, dependencies) in &self.dependencies {
            for &dependency in dependencies {
                reverse.entry(dependency).or_default().push(consumer);
            }
        }
        let mut seen = HashSet::new();
        let mut pending: Vec<_> = changed.into_iter().collect();
        while let Some(id) = pending.pop() {
            if seen.insert(id) {
                if let Some(consumers) = reverse.get(&id) {
                    pending.extend(consumers);
                }
            }
        }
        let mut affected: Vec<_> = seen.into_iter().collect();
        affected.sort_unstable();
        affected
    }

    /// Plan reloads in dependency order, including only changed assets and
    /// their consumers. Unchanged prerequisites are assumed to be resident.
    /// Missing assets and cycles in the relevant graph are rejected.
    pub fn reload_order(&self, changed: impl IntoIterator<Item = AssetId>) -> Result<Vec<AssetId>, DependencyError> {
        let affected = self.affected_by(changed);
        let affected_set: HashSet<_> = affected.iter().copied().collect();
        let order = self.load_order_many(affected)?;
        Ok(order.into_iter().filter(|id| affected_set.contains(id)).collect())
    }

    /// Find release candidates while retaining dependencies shared by live roots.
    /// Validate both root sets before returning any candidates.
    pub fn release_candidates(
        &self,
        released_roots: impl IntoIterator<Item = AssetId>,
        retained_roots: impl IntoIterator<Item = AssetId>,
    ) -> Result<Vec<AssetId>, DependencyError> {
        let released = self.load_order_many(released_roots)?;
        let retained: HashSet<_> = self.load_order_many(retained_roots)?.into_iter().collect();
        let mut candidates: Vec<_> = released.into_iter().filter(|id| !retained.contains(id)).collect();
        candidates.sort_unstable();
        Ok(candidates)
    }

    /// Release consumers before their dependencies, keeping assets reachable
    /// from retained roots alive. Both root sets are validated first.
    pub fn release_order(
        &self,
        released_roots: impl IntoIterator<Item = AssetId>,
        retained_roots: impl IntoIterator<Item = AssetId>,
    ) -> Result<Vec<AssetId>, DependencyError> {
        let released = self.load_order_many(released_roots)?;
        let retained: HashSet<_> = self.load_order_many(retained_roots)?.into_iter().collect();
        Ok(released.into_iter().rev().filter(|id| !retained.contains(id)).collect())
    }

    /// Validate every component, including roots not referenced by other assets.
    /// The returned order is deterministic for an unchanged graph.
    pub fn validate_all(&self) -> Result<Vec<AssetId>, DependencyError> {
        let mut roots: Vec<_> = self.dependencies.keys().copied().collect();
        roots.sort_unstable();
        self.load_order_many(roots)
    }

    /// Return each dependency before its consumer. Reject missing assets and
    /// cycles before a caller starts loading any files.
    pub fn load_order(&self, root: AssetId) -> Result<Vec<AssetId>, DependencyError> {
        self.load_order_many([root])
    }

    /// Resolve multiple roots in caller order, loading shared dependencies once.
    pub fn load_order_many(&self, roots: impl IntoIterator<Item = AssetId>) -> Result<Vec<AssetId>, DependencyError> {
        let roots: Vec<_> = roots.into_iter().collect();
        let mut visiting = HashSet::new();
        let mut complete = HashSet::new();
        let mut result = Vec::new();
        let mut stack: Vec<_> = roots.into_iter().rev().map(|root| (root, false)).collect();
        while let Some((id, exiting)) = stack.pop() {
            if exiting {
                visiting.remove(&id);
                complete.insert(id);
                result.push(id);
                continue;
            }
            if complete.contains(&id) {
                continue;
            }
            if !visiting.insert(id) {
                return Err(DependencyError::Cycle(id));
            }
            let deps = self.dependencies.get(&id).ok_or(DependencyError::Missing(id))?;
            stack.push((id, true));
            for &dependency in deps.iter().rev() {
                stack.push((dependency, false));
            }
        }
        Ok(result)
    }
}

use crate::async_pack::{AsyncPackLoader, Outcome, Ticket};

/// Progress of the current dependency load. Bytes count completed payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DependencyProgress {
    pub completed: usize,
    pub queued: usize,
    pub in_flight: bool,
    pub loaded_bytes: usize,
    pub byte_limit: usize,
}

pub struct DependencyLoader {
    loader: AsyncPackLoader,
    queue: std::collections::VecDeque<(AssetId, String)>,
    active: Option<(AssetId, Ticket)>,
    loaded: HashMap<AssetId, Vec<u8>>,
    limit: usize,
    total_limit: usize,
    loaded_bytes: usize,
    running: bool,
    stopping: bool,
}

pub enum DependencyLoad {
    Complete(HashMap<AssetId, Vec<u8>>),
    Failed(AssetId, Outcome),
}

impl DependencyLoader {
    /// Cancel the current dependency load and stop its worker pool.
    pub fn request_shutdown(&mut self) {
        self.stopping = true;
        self.cancel();
        self.loader.request_shutdown();
    }

    /// Poll worker shutdown without waiting for IO on the caller's thread.
    pub fn poll_shutdown(&mut self) -> bool {
        if !self.stopping || !self.loader.poll_shutdown() {
            return false;
        }
        self.active = None;
        self.loaded_bytes = 0;
        true
    }

    pub fn progress(&self) -> Option<DependencyProgress> {
        self.running.then_some(DependencyProgress {
            completed: self.loaded.len(),
            queued: self.queue.len(),
            in_flight: self.active.is_some(),
            loaded_bytes: self.loaded_bytes,
            byte_limit: self.total_limit,
        })
    }

    pub fn new(loader: AsyncPackLoader) -> Self {
        Self {
            loader,
            queue: Default::default(),
            active: None,
            loaded: HashMap::new(),
            limit: 0,
            total_limit: 0,
            loaded_bytes: 0,
            running: false,
            stopping: false,
        }
    }

    /// Resolve all names before starting any reads. The loader is owned exclusively
    /// so completions cannot be consumed by another caller.
    pub fn start(
        &mut self,
        graph: &DependencyGraph,
        root: AssetId,
        limit: usize,
        name: impl FnMut(AssetId) -> Option<String>,
    ) -> Result<(), String> {
        self.start_with_budget(graph, root, limit, usize::MAX, name)
    }

    /// Limit the combined retained bytes for the entire dependency load.
    pub fn start_with_budget(
        &mut self,
        graph: &DependencyGraph,
        root: AssetId,
        limit: usize,
        total_limit: usize,
        name: impl FnMut(AssetId) -> Option<String>,
    ) -> Result<(), String> {
        self.start_many_with_budget(graph, [root], limit, total_limit, name)
    }

    /// Load the union of several dependency trees under one retained-byte budget.
    pub fn start_many_with_budget(
        &mut self,
        graph: &DependencyGraph,
        roots: impl IntoIterator<Item = AssetId>,
        limit: usize,
        total_limit: usize,
        mut name: impl FnMut(AssetId) -> Option<String>,
    ) -> Result<(), String> {
        if self.stopping {
            return Err("Dependency loader has stopped".into());
        }
        if self.running || self.active.is_some() || self.loader.pending_count() != 0 {
            return Err("A dependency load is already active".into());
        }
        let order = graph.load_order_many(roots).map_err(|e| format!("{e:?}"))?;
        let mut queue = std::collections::VecDeque::new();
        queue.try_reserve(order.len()).map_err(|_| "Unable to allocate dependency load queue")?;
        for id in order {
            let name = name(id).filter(|n| crate::stream_pack::valid_name(n)).ok_or("Invalid pack entry name")?;
            queue.push_back((id, name));
        }
        self.loaded.try_reserve(queue.len()).map_err(|_| "Unable to allocate dependency load result map")?;
        self.queue = queue;
        self.loaded.clear();
        self.limit = limit;
        self.total_limit = total_limit;
        self.loaded_bytes = 0;
        self.running = true;
        Ok(())
    }

    /// Poll from the frame loop. Dependencies are read before their consumers.
    pub fn poll(&mut self) -> Option<DependencyLoad> {
        if !self.running {
            return None;
        }
        if let Some((id, ticket)) = self.active {
            let completion = self.loader.poll()?;
            debug_assert_eq!(completion.ticket, ticket);
            self.active = None;
            match completion.outcome {
                Outcome::Loaded(bytes) => {
                    let Some(total) = self.loaded_bytes.checked_add(bytes.len()).filter(|&n| n <= self.total_limit)
                    else {
                        self.running = false;
                        self.queue.clear();
                        self.loaded.clear();
                        return Some(DependencyLoad::Failed(
                            id,
                            Outcome::Failed(std::io::Error::other("Dependency load exceeds byte budget")),
                        ));
                    };
                    self.loaded_bytes = total;
                    self.loaded.insert(id, bytes);
                }
                failure => {
                    self.running = false;
                    self.queue.clear();
                    self.loaded.clear();
                    return Some(DependencyLoad::Failed(id, failure));
                }
            }
        }
        if let Some((id, name)) = self.queue.pop_front() {
            // This loader has exclusive access and only one active ticket.
            // A rejected submission cannot be resolved by waiting for another read.
            let limit =
                self.limit.min(self.total_limit.saturating_sub(self.loaded_bytes)).min(self.loader.byte_budget());
            let Some(ticket) = self.loader.request(name, limit) else {
                self.running = false;
                self.queue.clear();
                self.loaded.clear();
                return Some(DependencyLoad::Failed(
                    id,
                    Outcome::Failed(std::io::Error::other("Dependency read submission rejected")),
                ));
            };
            self.active = Some((id, ticket));
            None
        } else {
            self.running = false;
            Some(DependencyLoad::Complete(std::mem::take(&mut self.loaded)))
        }
    }

    pub fn cancel(&mut self) {
        self.running = false;
        self.queue.clear();
        self.loaded.clear();
        if let Some((_, ticket)) = self.active.take() {
            self.loader.cancel(ticket);
            // Drain the cancelled request before accepting a new load.
            self.active = Some((AssetId(uuid::Uuid::nil()), ticket));
        }
    }

    /// Drain a cancelled request before starting another load.
    pub fn drain_cancelled(&mut self) -> bool {
        if self.running {
            return false;
        }
        if self.active.is_some() && self.loader.poll().is_some() {
            self.active = None;
        }
        self.active.is_none()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_order_keeps_shared_dependencies_and_releases_consumers_first() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2), id(3)]);
        graph.insert(id(2), vec![id(4)]);
        graph.insert(id(3), vec![id(4)]);
        graph.insert(id(4), vec![]);
        graph.insert(id(5), vec![id(3)]);
        let order = graph.release_order([id(1)], [id(5)]).unwrap();
        assert_eq!(order, [id(1), id(2)]);
        let all = graph.release_order([id(1)], []).unwrap();
        let at = |id| all.iter().position(|&item| item == id).unwrap();
        assert!(at(id(1)) < at(id(2)) && at(id(1)) < at(id(3)));
        assert!(at(id(2)) < at(id(4)) && at(id(3)) < at(id(4)));
        assert!(graph.release_order([id(1)], [id(9)]).is_err());
    }

    fn id(n: u128) -> AssetId {
        AssetId(uuid::Uuid::from_u128(n))
    }

    #[test]
    fn checked_updates_preserve_graph_and_revision_on_failure() {
        let mut graph = DependencyGraph::default();
        assert!(graph.update_checked([(id(1), vec![id(2)]), (id(2), vec![])]).unwrap());
        let revision = graph.revision();
        assert!(!graph.update_checked([(id(1), vec![id(2), id(2)])]).unwrap());
        assert_eq!(graph.revision(), revision);
        assert!(matches!(graph.update_checked([(id(2), vec![id(1)])]), Err(DependencyError::Cycle(_))));
        assert_eq!(graph.revision(), revision);
        assert_eq!(graph.load_order(id(1)).unwrap(), [id(2), id(1)]);
        assert_eq!(graph.update_checked([(id(2), vec![id(3)])]), Err(DependencyError::Missing(id(3))));
        assert_eq!(graph.revision(), revision);
    }

    #[test]
    fn dependency_shutdown_prevents_new_loads() {
        let path = std::env::temp_dir().join(format!("gv-deps-{}.bin", uuid::Uuid::new_v4()));
        let mut loader = DependencyLoader::new(AsyncPackLoader::new(path, 1, 1).unwrap());
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![]);
        loader.start(&graph, id(1), 32, |_| Some("entry".into())).unwrap();
        loader.poll();
        loader.request_shutdown();
        assert!(loader.start(&graph, id(1), 32, |_| Some("entry".into())).is_err());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !loader.poll_shutdown() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(loader.progress().is_none());
    }

    #[test]
    fn dependency_order_matches_canonical_uuid_order() {
        let ids = [id(u128::MAX), id(0), id(0x10000000000000000), id(0xff)];
        let mut by_id = ids;
        by_id.sort_unstable();
        let mut by_text = ids;
        by_text.sort_unstable_by_key(ToString::to_string);
        assert_eq!(by_id, by_text);
    }

    #[test]
    fn manifest_roundtrip_and_validation() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2)]);
        graph.insert(id(2), vec![]);
        let json = graph.manifest_json().unwrap();
        let loaded = DependencyGraph::from_manifest_json(&json).unwrap();
        assert_eq!(loaded.load_order(id(1)).unwrap(), vec![id(2), id(1)]);
        assert_eq!(loaded.manifest_json().unwrap(), json);
        graph.insert(id(2), vec![id(3)]);
        assert!(graph.manifest_json().is_err());
        let missing_dependency = serde_json::to_string(&Manifest {
            version: 1,
            entries: vec![ManifestEntry { id: id(2), dependencies: vec![id(3)] }],
        })
        .unwrap();
        assert!(DependencyGraph::from_manifest_json(&missing_dependency).is_err());
        assert!(DependencyGraph::from_manifest_json(r#"{"version":2,"entries":[]}"#).is_err());
    }

    #[test]
    fn reload_invalidation_reaches_transitive_consumers_once() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2), id(3)]);
        graph.insert(id(2), vec![id(4)]);
        graph.insert(id(3), vec![id(4)]);
        graph.insert(id(4), vec![]);
        graph.insert(id(5), vec![]);
        assert_eq!(graph.affected_by([id(4), id(4)]), vec![id(1), id(2), id(3), id(4)]);
        graph.insert(id(4), vec![id(1)]);
        assert_eq!(graph.affected_by([id(4)]).len(), 4);
    }

    #[test]
    fn releasing_roots_keeps_shared_dependencies() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(3), id(4)]);
        graph.insert(id(2), vec![id(3)]);
        graph.insert(id(3), vec![id(5)]);
        graph.insert(id(4), vec![]);
        graph.insert(id(5), vec![]);
        assert_eq!(graph.release_candidates([id(1)], [id(2)]).unwrap(), [id(1), id(4)]);
        assert!(graph.release_candidates([id(1)], [id(9)]).is_err());
        assert!(graph.release_candidates([id(1)], [id(1)]).unwrap().is_empty());
    }

    #[test]
    fn reload_order_excludes_unchanged_dependencies_and_rejects_cycles() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2), id(3)]);
        graph.insert(id(2), vec![id(4)]);
        graph.insert(id(3), vec![id(4), id(5)]);
        graph.insert(id(4), vec![]);
        graph.insert(id(5), vec![]);
        assert_eq!(graph.reload_order([id(4), id(4)]).unwrap(), [id(4), id(2), id(3), id(1)]);
        assert!(graph.reload_order([]).unwrap().is_empty());
        assert_eq!(graph.reload_order([id(6)]), Err(DependencyError::Missing(id(6))));
        graph.insert(id(4), vec![id(1)]);
        assert!(matches!(graph.reload_order([id(4)]), Err(DependencyError::Cycle(_))));
    }

    #[test]
    fn shared_dependencies_load_once_before_consumers() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2), id(3)]);
        graph.insert(id(2), vec![id(4)]);
        graph.insert(id(3), vec![id(4)]);
        graph.insert(id(4), vec![]);
        assert_eq!(graph.load_order(id(1)).unwrap(), vec![id(4), id(2), id(3), id(1)]);
    }

    #[test]
    fn multiple_roots_share_dependencies_and_validate_all_roots() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(3)]);
        graph.insert(id(2), vec![id(3)]);
        graph.insert(id(3), vec![]);
        assert_eq!(graph.load_order_many([id(1), id(2), id(1)]).unwrap(), [id(3), id(1), id(2)]);
        assert_eq!(graph.load_order_many([id(1), id(4)]), Err(DependencyError::Missing(id(4))));
        assert!(graph.load_order_many([]).unwrap().is_empty());
    }

    #[test]
    fn whole_graph_validation_checks_disconnected_components() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![]);
        graph.insert(id(2), vec![id(3)]);
        graph.insert(id(3), vec![id(2)]);
        assert_eq!(graph.load_order(id(1)).unwrap(), vec![id(1)]);
        assert!(matches!(graph.validate_all(), Err(DependencyError::Cycle(_))));
        graph.insert(id(3), vec![id(4)]);
        assert_eq!(graph.validate_all(), Err(DependencyError::Missing(id(4))));
        graph.insert(id(4), vec![]);
        let order = graph.validate_all().unwrap();
        assert_eq!(order.len(), 4);
        assert!(order.iter().position(|v| *v == id(4)).unwrap() < order.iter().position(|v| *v == id(3)).unwrap());
        assert_eq!(order, graph.validate_all().unwrap());
    }

    #[test]
    fn rejects_cycles_and_missing_dependencies() {
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2)]);
        assert_eq!(graph.load_order(id(1)), Err(DependencyError::Missing(id(2))));
        graph.insert(id(2), vec![id(1)]);
        assert_eq!(graph.load_order(id(1)), Err(DependencyError::Cycle(id(1))));
    }

    #[test]
    fn async_loader_returns_dependencies_and_root() {
        let path = std::env::temp_dir().join(format!("gv-dependencies-{}.bin", uuid::Uuid::new_v4()));
        let entries = std::collections::BTreeMap::from([("a".into(), vec![1]), ("b".into(), vec![2])]);
        std::fs::write(&path, crate::stream_pack::encode(&entries).unwrap()).unwrap();
        let mut graph = DependencyGraph::default();
        graph.insert(id(1), vec![id(2)]);
        graph.insert(id(2), vec![]);
        let mut pack = AsyncPackLoader::new(path.clone(), 1, 2).unwrap();
        // Each entry fits, even though the requested per-asset limit is larger.
        assert!(pack.set_byte_budget(1));
        let mut loader = DependencyLoader::new(pack);
        loader.start(&graph, id(1), 32, |asset| Some(if asset == id(1) { "a" } else { "b" }.into())).unwrap();
        assert_eq!(
            loader.progress(),
            Some(DependencyProgress {
                completed: 0,
                queued: 2,
                in_flight: false,
                loaded_bytes: 0,
                byte_limit: usize::MAX,
            })
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(result) = loader.poll() {
                match result {
                    DependencyLoad::Complete(bytes) => {
                        assert_eq!(bytes[&id(1)], vec![1]);
                        assert_eq!(bytes[&id(2)], vec![2]);
                    }
                    DependencyLoad::Failed(..) => panic!("dependency load failed"),
                }
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(loader.progress(), None);
        let mut named = Vec::new();
        loader
            .start_many_with_budget(&graph, [id(1), id(2)], 32, 2, |asset| {
                named.push(asset);
                Some(if asset == id(1) { "a" } else { "b" }.into())
            })
            .unwrap();
        assert_eq!(named, [id(2), id(1)]);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(result) = loader.poll() {
                assert!(matches!(result, DependencyLoad::Complete(ref bytes) if bytes.len() == 2));
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        loader
            .start_with_budget(&graph, id(1), 32, 1, |asset| Some(if asset == id(1) { "a" } else { "b" }.into()))
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(result) = loader.poll() {
                assert!(matches!(result, DependencyLoad::Failed(_, Outcome::Failed(_))));
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        loader.start(&graph, id(1), 32, |asset| Some(if asset == id(1) { "a" } else { "b" }.into())).unwrap();
        assert!(loader.poll().is_none());
        loader.cancel();
        assert!(loader.start(&graph, id(1), 32, |_| Some("a".into())).is_err());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !loader.drain_cancelled() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(loader.start(&graph, id(1), 32, |_| Some("a".into())).is_ok());
        loader.cancel();
        drop(loader);
        std::fs::remove_file(path).unwrap();
    }
}
