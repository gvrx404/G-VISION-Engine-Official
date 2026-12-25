//! Single-assignment frame graph compilation and transient lifetime planning.
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceDesc {
    pub bytes: u64,
    /// Identifies compatible resource kinds and formats within the backend.
    pub class: u32,
}

#[derive(Debug, Clone)]
struct Resource {
    desc: ResourceDesc,
    imported: bool,
}

#[derive(Debug, Clone)]
struct Pass {
    reads: Vec<ResourceId>,
    writes: Vec<ResourceId>,
}

fn try_clone_pass(pass: &Pass) -> Result<Pass, GraphError> {
    let mut reads = Vec::new();
    reads.try_reserve_exact(pass.reads.len()).map_err(|_| GraphError::AllocationFailed)?;
    reads.extend_from_slice(&pass.reads);
    let mut writes = Vec::new();
    writes.try_reserve_exact(pass.writes.len()).map_err(|_| GraphError::AllocationFailed)?;
    writes.extend_from_slice(&pass.writes);
    Ok(Pass { reads, writes })
}

#[derive(Debug, Default)]
pub struct FrameGraph {
    resources: Vec<Resource>,
    passes: Vec<Pass>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    UnknownResource(ResourceId),
    UnknownPass(usize),
    MultipleWriters(ResourceId),
    MissingWriter(ResourceId),
    ReadWriteSamePass(ResourceId),
    Cycle,
    TransientSizeOverflow,
    InvalidLifetime,
    AllocationFailed,
    TransientBudgetExceeded { required: u64, budget: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lifetime {
    pub first: usize,
    pub last: usize,
    /// Imported resources have no transient allocation slot.
    pub slot: Option<usize>,
}

/// A transient slot changes ownership after the previous resource's last use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AliasHandoff {
    pub slot: usize,
    pub previous: ResourceId,
    pub next: ResourceId,
    pub position: usize,
}

#[derive(Debug)]
pub struct CompiledGraph {
    pub order: Vec<usize>,
    pub lifetimes: Vec<Option<Lifetime>>,
    pub slots: Vec<ResourceDesc>,
}

/// Logical access required by a frame graph pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceAccess {
    Read,
    Write,
}

/// An access change before a pass. Backends map these to their own barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceTransition {
    pub resource: ResourceId,
    pub before: Option<ResourceAccess>,
    pub after: ResourceAccess,
    pub position: usize,
    pub pass: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientPeak {
    /// Logical bytes live at the busiest execution position.
    pub bytes: u64,
    pub position: Option<usize>,
}

impl CompiledGraph {
    /// Return slot ownership changes in execution order for backend diagnostics.
    /// Reject overlapping or malformed transient lifetimes.
    pub fn alias_handoffs(&self) -> Result<Vec<AliasHandoff>, GraphError> {
        let mut occupants = Vec::new();
        occupants.try_reserve_exact(self.lifetimes.len()).map_err(|_| GraphError::AllocationFailed)?;
        for (id, life) in self.lifetimes.iter().enumerate() {
            let Some(life) = life else { continue };
            if life.first > life.last || life.last >= self.order.len() {
                return Err(GraphError::InvalidLifetime);
            }
            if let Some(slot) = life.slot {
                if slot >= self.slots.len() {
                    return Err(GraphError::InvalidLifetime);
                }
                occupants.push((slot, life.first, life.last, ResourceId(id)));
            }
        }
        let mut handoffs = Vec::new();
        handoffs.try_reserve_exact(self.lifetimes.len()).map_err(|_| GraphError::AllocationFailed)?;
        occupants.sort_unstable_by_key(|&(slot, first, _, id)| (slot, first, id.0));
        for pair in occupants.windows(2) {
            let (previous_slot, _, previous_last, previous) = pair[0];
            let (next_slot, next_first, _, next) = pair[1];
            if previous_slot == next_slot {
                if previous_last >= next_first {
                    return Err(GraphError::InvalidLifetime);
                }
                handoffs.push(AliasHandoff { slot: next_slot, previous, next, position: next_first });
            }
        }
        handoffs.sort_unstable_by_key(|h| (h.position, h.slot));
        Ok(handoffs)
    }

    /// Peak live transient bytes in execution order. Imported resources and
    /// unused resources are excluded. Slot allocation size can exceed the peak.
    pub fn transient_peak(&self) -> Result<TransientPeak, GraphError> {
        let mut starts = Vec::new();
        starts.try_reserve_exact(self.order.len()).map_err(|_| GraphError::AllocationFailed)?;
        starts.resize(self.order.len(), 0_u64);
        let mut ends = Vec::new();
        ends.try_reserve_exact(self.order.len()).map_err(|_| GraphError::AllocationFailed)?;
        ends.resize(self.order.len(), 0_u64);
        for life in self.lifetimes.iter().flatten() {
            let Some(slot) = life.slot else { continue };
            let desc = self.slots.get(slot).ok_or(GraphError::InvalidLifetime)?;
            if life.first > life.last || life.last >= self.order.len() {
                return Err(GraphError::InvalidLifetime);
            }
            starts[life.first] = starts[life.first].checked_add(desc.bytes).ok_or(GraphError::TransientSizeOverflow)?;
            ends[life.last] = ends[life.last].checked_add(desc.bytes).ok_or(GraphError::TransientSizeOverflow)?;
        }
        let mut live = 0_u64;
        let mut peak = TransientPeak { bytes: 0, position: None };
        for position in 0..self.order.len() {
            live = live.checked_add(starts[position]).ok_or(GraphError::TransientSizeOverflow)?;
            if live > peak.bytes {
                peak = TransientPeak { bytes: live, position: Some(position) };
            }
            live = live.checked_sub(ends[position]).ok_or(GraphError::InvalidLifetime)?;
        }
        Ok(peak)
    }

    /// Total bytes of allocated transient slots after lifetime aliasing.
    /// Imported resources are excluded.
    pub fn transient_bytes(&self) -> Result<u64, GraphError> {
        self.slots
            .iter()
            .try_fold(0_u64, |sum, slot| sum.checked_add(slot.bytes).ok_or(GraphError::TransientSizeOverflow))
    }
}

impl FrameGraph {
    pub fn resource(&mut self, desc: ResourceDesc, imported: bool) -> ResourceId {
        let id = ResourceId(self.resources.len());
        self.resources.push(Resource { desc, imported });
        id
    }

    pub fn pass(&mut self, reads: &[ResourceId], writes: &[ResourceId]) -> usize {
        let id = self.passes.len();
        self.passes.push(Pass { reads: reads.to_vec(), writes: writes.to_vec() });
        id
    }

    /// Plan logical resource access changes for a compiled execution order.
    /// The initial state is unknown for both imported and transient resources.
    pub fn access_transitions(&self, compiled: &CompiledGraph) -> Result<Vec<ResourceTransition>, GraphError> {
        let mut states = Vec::new();
        states.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        states.resize(self.resources.len(), None);
        let mut visited = Vec::new();
        visited.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        visited.resize(self.passes.len(), false);
        let access_count = self
            .passes
            .iter()
            .try_fold(0usize, |count, pass| count.checked_add(pass.reads.len())?.checked_add(pass.writes.len()))
            .ok_or(GraphError::AllocationFailed)?;
        let mut transitions = Vec::new();
        transitions.try_reserve_exact(access_count).map_err(|_| GraphError::AllocationFailed)?;
        for (position, &id) in compiled.order.iter().enumerate() {
            let pass = self.passes.get(id).ok_or(GraphError::UnknownPass(id))?;
            if std::mem::replace(&mut visited[id], true) {
                return Err(GraphError::InvalidLifetime);
            }
            for &resource in &pass.reads {
                if pass.writes.contains(&resource) {
                    return Err(GraphError::ReadWriteSamePass(resource));
                }
            }
            for (resources, access) in [(&pass.reads, ResourceAccess::Read), (&pass.writes, ResourceAccess::Write)] {
                for &resource in resources {
                    let desc = self.resources.get(resource.0).ok_or(GraphError::UnknownResource(resource))?;
                    let state = &mut states[resource.0];
                    if access == ResourceAccess::Read && state.is_none() && !desc.imported {
                        return Err(GraphError::MissingWriter(resource));
                    }
                    if *state != Some(access) {
                        transitions.push(ResourceTransition {
                            resource,
                            before: *state,
                            after: access,
                            position,
                            pass: id,
                        });
                        *state = Some(access);
                    }
                }
            }
        }
        Ok(transitions)
    }

    /// Group consecutive passes that can execute without resource hazards.
    /// Transient resources sharing a slot are treated as the same allocation.
    /// Pass order within and across groups remains the compiled order.
    pub fn parallel_pass_batches(&self, compiled: &CompiledGraph) -> Result<Vec<Vec<usize>>, GraphError> {
        self.access_transitions(compiled)?;
        compiled.alias_handoffs()?;
        let mut batches = Vec::new();
        batches.try_reserve_exact(compiled.order.len()).map_err(|_| GraphError::AllocationFailed)?;
        let mut batch = Vec::new();
        batch.try_reserve_exact(compiled.order.len()).map_err(|_| GraphError::AllocationFailed)?;
        let mut accesses = HashMap::<(bool, usize), ResourceAccess>::new();
        let max_pass_accesses = self
            .passes
            .iter()
            .try_fold(0usize, |maximum, pass| {
                pass.reads.len().checked_add(pass.writes.len()).map(|count| maximum.max(count))
            })
            .ok_or(GraphError::AllocationFailed)?;
        let access_capacity =
            compiled.slots.len().checked_add(self.resources.len()).ok_or(GraphError::AllocationFailed)?;
        accesses.try_reserve(access_capacity).map_err(|_| GraphError::AllocationFailed)?;
        let mut current = Vec::new();
        current.try_reserve_exact(max_pass_accesses).map_err(|_| GraphError::AllocationFailed)?;
        for (position, &pass_id) in compiled.order.iter().enumerate() {
            let pass = self.passes.get(pass_id).ok_or(GraphError::UnknownPass(pass_id))?;
            current.clear();
            for (resources, access) in [(&pass.reads, ResourceAccess::Read), (&pass.writes, ResourceAccess::Write)] {
                for &resource in resources {
                    let life = compiled
                        .lifetimes
                        .get(resource.0)
                        .and_then(Option::as_ref)
                        .ok_or(GraphError::InvalidLifetime)?;
                    if position < life.first || position > life.last {
                        return Err(GraphError::InvalidLifetime);
                    }
                    let key = match life.slot {
                        Some(slot) if slot < compiled.slots.len() => (true, slot),
                        Some(_) => return Err(GraphError::InvalidLifetime),
                        None => (false, resource.0),
                    };
                    current.push((key, access));
                }
            }
            let conflict = current.iter().any(|(key, access)| {
                accesses
                    .get(key)
                    .is_some_and(|previous| *previous == ResourceAccess::Write || *access == ResourceAccess::Write)
            });
            if conflict {
                batches.push(std::mem::take(&mut batch));
                accesses.clear();
            }
            accesses.extend(current.iter().copied());
            batch.try_reserve(1).map_err(|_| GraphError::AllocationFailed)?;
            batch.push(pass_id);
        }
        if !batch.is_empty() {
            batches.push(batch);
        }
        Ok(batches)
    }

    /// Compile and reject plans whose transient slots exceed the byte budget.
    pub fn compile_with_budget(&self, budget: u64) -> Result<CompiledGraph, GraphError> {
        let compiled = self.compile()?;
        let required = compiled.transient_bytes()?;
        if required > budget {
            return Err(GraphError::TransientBudgetExceeded { required, budget });
        }
        Ok(compiled)
    }

    /// Compile the requested outputs and side effects within a transient slot budget.
    pub fn compile_outputs_with_budget(
        &self,
        outputs: &[ResourceId],
        required_passes: &[usize],
        budget: u64,
    ) -> Result<CompiledGraph, GraphError> {
        let compiled = self.compile_for_outputs_and_passes(outputs, required_passes)?;
        let required = compiled.transient_bytes()?;
        if required > budget {
            return Err(GraphError::TransientBudgetExceeded { required, budget });
        }
        Ok(compiled)
    }

    /// Compile only passes needed to produce the requested outputs. The complete
    /// graph is validated first, including passes that will be removed. Pass IDs
    /// in the returned order refer to the original graph. Requested outputs stay
    /// live through the final pass so their slots cannot be reused early.
    pub fn compile_for_outputs(&self, outputs: &[ResourceId]) -> Result<CompiledGraph, GraphError> {
        self.compile_for_outputs_and_passes(outputs, &[])
    }

    /// Keep explicitly requested passes, such as read-only queries or external
    /// side effects, and all their dependencies alongside the requested outputs.
    pub fn compile_for_outputs_and_passes(
        &self,
        outputs: &[ResourceId],
        required_passes: &[usize],
    ) -> Result<CompiledGraph, GraphError> {
        self.compile()?;
        let mut writers = Vec::new();
        writers.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        writers.resize(self.resources.len(), None);
        for (index, pass) in self.passes.iter().enumerate() {
            for resource in &pass.writes {
                writers[resource.0] = Some(index);
            }
        }
        let mut needed = Vec::new();
        needed.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        needed.resize(self.passes.len(), false);
        let stack_capacity = self
            .passes
            .iter()
            .try_fold(
                outputs.len().checked_add(required_passes.len()).ok_or(GraphError::AllocationFailed)?,
                |count, pass| count.checked_add(pass.reads.len()),
            )
            .ok_or(GraphError::AllocationFailed)?;
        let mut stack = Vec::new();
        stack.try_reserve_exact(stack_capacity).map_err(|_| GraphError::AllocationFailed)?;
        stack.extend_from_slice(outputs);
        for &id in required_passes {
            let pass = self.passes.get(id).ok_or(GraphError::UnknownPass(id))?;
            if !needed[id] {
                needed[id] = true;
                stack.extend(pass.reads.iter().copied());
            }
        }
        while let Some(resource) = stack.pop() {
            let Some(desc) = self.resources.get(resource.0) else {
                return Err(GraphError::UnknownResource(resource));
            };
            match writers[resource.0] {
                Some(writer) if !needed[writer] => {
                    needed[writer] = true;
                    stack.extend(self.passes[writer].reads.iter().copied());
                }
                None if !desc.imported => return Err(GraphError::MissingWriter(resource)),
                _ => {}
            }
        }
        let mut original = Vec::new();
        original.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        original.extend(needed.iter().enumerate().filter_map(|(id, &keep)| keep.then_some(id)));
        let mut resources = Vec::new();
        resources.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        resources.extend(self.resources.iter().cloned());
        let mut passes = Vec::new();
        passes.try_reserve_exact(original.len()).map_err(|_| GraphError::AllocationFailed)?;
        for &id in &original {
            passes.push(try_clone_pass(&self.passes[id])?);
        }
        let filtered = Self { resources, passes };
        let mut compiled = filtered.compile_with_exports(outputs)?;
        for id in &mut compiled.order {
            *id = original[*id];
        }
        Ok(compiled)
    }

    pub fn compile(&self) -> Result<CompiledGraph, GraphError> {
        self.compile_with_exports(&[])
    }

    fn compile_with_exports(&self, exports: &[ResourceId]) -> Result<CompiledGraph, GraphError> {
        let mut writers = Vec::new();
        writers.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        writers.resize(self.resources.len(), None);
        for (pass_id, pass) in self.passes.iter().enumerate() {
            for &resource in pass.reads.iter().chain(&pass.writes) {
                if resource.0 >= self.resources.len() {
                    return Err(GraphError::UnknownResource(resource));
                }
            }
            for &resource in &pass.writes {
                if pass.reads.contains(&resource) {
                    return Err(GraphError::ReadWriteSamePass(resource));
                }
                if writers[resource.0].replace(pass_id).is_some() {
                    return Err(GraphError::MultipleWriters(resource));
                }
            }
        }
        let total_reads = self
            .passes
            .iter()
            .try_fold(0usize, |count, pass| count.checked_add(pass.reads.len()))
            .ok_or(GraphError::AllocationFailed)?;
        let mut dependencies = Vec::new();
        dependencies.try_reserve_exact(total_reads).map_err(|_| GraphError::AllocationFailed)?;
        let mut dependency_offsets = Vec::new();
        dependency_offsets
            .try_reserve_exact(self.passes.len().checked_add(1).ok_or(GraphError::AllocationFailed)?)
            .map_err(|_| GraphError::AllocationFailed)?;
        dependency_offsets.push(0usize);
        let max_reads = self.passes.iter().map(|pass| pass.reads.len()).max().unwrap_or(0);
        let mut dependency_scratch = Vec::new();
        dependency_scratch.try_reserve_exact(max_reads).map_err(|_| GraphError::AllocationFailed)?;
        for pass in &self.passes {
            dependency_scratch.clear();
            for &resource in &pass.reads {
                match writers[resource.0] {
                    Some(writer) => dependency_scratch.push(writer),
                    None if !self.resources[resource.0].imported => return Err(GraphError::MissingWriter(resource)),
                    None => {}
                }
            }
            dependency_scratch.sort_unstable();
            dependency_scratch.dedup();
            dependencies.extend_from_slice(&dependency_scratch);
            dependency_offsets.push(dependencies.len());
        }
        let mut dependent_counts = Vec::new();
        dependent_counts.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        dependent_counts.resize(self.passes.len(), 0usize);
        for &dependency in &dependencies {
            dependent_counts[dependency] =
                dependent_counts[dependency].checked_add(1).ok_or(GraphError::AllocationFailed)?;
        }
        let mut dependent_offsets = Vec::new();
        dependent_offsets
            .try_reserve_exact(self.passes.len().checked_add(1).ok_or(GraphError::AllocationFailed)?)
            .map_err(|_| GraphError::AllocationFailed)?;
        dependent_offsets.push(0usize);
        for count in dependent_counts {
            let next =
                dependent_offsets.last().copied().unwrap().checked_add(count).ok_or(GraphError::AllocationFailed)?;
            dependent_offsets.push(next);
        }
        let dependent_count = *dependent_offsets.last().ok_or(GraphError::AllocationFailed)?;
        let mut dependents = Vec::new();
        dependents.try_reserve_exact(dependent_count).map_err(|_| GraphError::AllocationFailed)?;
        dependents.resize(dependent_count, 0usize);
        let mut dependent_cursors = Vec::new();
        dependent_cursors.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        dependent_cursors.extend_from_slice(&dependent_offsets[..self.passes.len()]);
        let mut remaining = Vec::new();
        remaining.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        remaining.extend(dependency_offsets.windows(2).map(|pair| pair[1] - pair[0]));
        let mut ready = BinaryHeap::new();
        ready.try_reserve(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        for pass in 0..self.passes.len() {
            let deps = &dependencies[dependency_offsets[pass]..dependency_offsets[pass + 1]];
            if deps.is_empty() {
                ready.push(Reverse(pass));
            }
            for &dependency in deps {
                let cursor = &mut dependent_cursors[dependency];
                dependents[*cursor] = pass;
                *cursor += 1;
            }
        }
        let mut order = Vec::new();
        order.try_reserve_exact(self.passes.len()).map_err(|_| GraphError::AllocationFailed)?;
        while let Some(Reverse(next)) = ready.pop() {
            order.push(next);
            for &dependent in &dependents[dependent_offsets[next]..dependent_offsets[next + 1]] {
                remaining[dependent] -= 1;
                if remaining[dependent] == 0 {
                    ready.push(Reverse(dependent));
                }
            }
        }
        if order.len() != self.passes.len() {
            return Err(GraphError::Cycle);
        }
        let mut lifetimes = Vec::new();
        lifetimes.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        lifetimes.resize_with(self.resources.len(), || None);
        for (position, &pass_id) in order.iter().enumerate() {
            let pass = &self.passes[pass_id];
            for &resource in pass.reads.iter().chain(&pass.writes) {
                let life =
                    lifetimes[resource.0].get_or_insert(Lifetime { first: position, last: position, slot: None });
                life.last = position;
            }
        }
        for &resource in exports {
            let life = lifetimes.get_mut(resource.0).ok_or(GraphError::UnknownResource(resource))?;
            if let Some(life) = life {
                life.last = order.len() - 1;
            }
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        let mut by_start = Vec::new();
        by_start.try_reserve_exact(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        by_start.extend(lifetimes.iter().enumerate().filter_map(|(i, l)| l.as_ref().map(|l| (l.first, i))));
        by_start.sort_unstable();
        // Track the earliest available slot per descriptor in logarithmic time.
        let mut candidate_counts = HashMap::<ResourceDesc, usize>::new();
        candidate_counts.try_reserve(self.resources.len()).map_err(|_| GraphError::AllocationFailed)?;
        for (resource, life) in lifetimes.iter().enumerate() {
            if life.is_some() && !self.resources[resource].imported {
                let count = candidate_counts.entry(self.resources[resource].desc).or_default();
                *count = count.checked_add(1).ok_or(GraphError::AllocationFailed)?;
            }
        }
        let mut compatible: HashMap<ResourceDesc, BinaryHeap<Reverse<(usize, usize)>>> = HashMap::new();
        compatible.try_reserve(candidate_counts.len()).map_err(|_| GraphError::AllocationFailed)?;
        for (desc, count) in candidate_counts {
            let mut candidates = BinaryHeap::new();
            candidates.try_reserve_exact(count).map_err(|_| GraphError::AllocationFailed)?;
            compatible.insert(desc, candidates);
        }
        for (_, resource) in by_start {
            if self.resources[resource].imported {
                continue;
            }
            let life = lifetimes[resource].as_mut().unwrap();
            let desc = self.resources[resource].desc;
            let candidates = compatible.get_mut(&desc).ok_or(GraphError::InvalidLifetime)?;
            let slot = match candidates.peek().copied().map(|Reverse(candidate)| candidate) {
                Some((last, slot)) if last < life.first => {
                    candidates.pop();
                    slot
                }
                _ => {
                    let slot = slots.len();
                    slots.push(desc);
                    slot
                }
            };
            candidates.push(Reverse((life.last, slot)));
            life.slot = Some(slot);
        }
        Ok(CompiledGraph { order, lifetimes, slots })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn transient_slots_match_maximum_overlapping_lifetimes() {
        let mut graph = FrameGraph::default();
        let resources: Vec<_> = (0..200).map(|_| graph.resource(ResourceDesc { bytes: 32, class: 1 }, false)).collect();
        let mut ends = vec![Vec::new(); 216];
        for (i, &resource) in resources.iter().enumerate() {
            ends[i + 1 + (i * 17 % 15)].push(resource);
        }
        for (i, reads) in ends.iter().enumerate() {
            let writes = resources.get(i).map(std::slice::from_ref).unwrap_or(&[]);
            graph.pass(reads, writes);
        }
        let compiled = graph.compile().unwrap();
        let mut peak = 0;
        for pos in 0..compiled.order.len() {
            let live = compiled.lifetimes.iter().flatten().filter(|life| life.first <= pos && pos <= life.last).count();
            peak = peak.max(live);
        }
        assert_eq!(compiled.slots.len(), peak);
        compiled.alias_handoffs().unwrap();
    }

    #[test]
    fn parallel_batches_respect_reads_and_transient_aliases() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(ResourceDesc { bytes: 16, class: 1 }, false);
        let b = graph.resource(ResourceDesc { bytes: 16, class: 1 }, false);
        let input = graph.resource(ResourceDesc { bytes: 16, class: 2 }, true);
        let first = graph.pass(&[input], &[a]);
        let second = graph.pass(&[input], &[]);
        let consume = graph.pass(&[a], &[]);
        let reuse = graph.pass(&[], &[b]);
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.lifetimes[a.0].as_ref().unwrap().slot, compiled.lifetimes[b.0].as_ref().unwrap().slot);
        assert_eq!(
            graph.parallel_pass_batches(&compiled).unwrap(),
            vec![vec![first, second], vec![consume], vec![reuse]]
        );
        let mut invalid = graph.compile().unwrap();
        invalid.lifetimes[a.0] = None;
        assert_eq!(graph.parallel_pass_batches(&invalid), Err(GraphError::InvalidLifetime));
    }

    #[test]
    fn access_plan_rejects_invalid_execution_order() {
        let mut graph = FrameGraph::default();
        let resource = graph.resource(ResourceDesc { bytes: 8, class: 0 }, false);
        graph.pass(&[], &[resource]);
        graph.pass(&[resource], &[]);
        let mut compiled = graph.compile().unwrap();
        compiled.order.swap(0, 1);
        assert_eq!(graph.access_transitions(&compiled), Err(GraphError::MissingWriter(resource)));
        compiled.order = vec![0, 0];
        assert_eq!(graph.access_transitions(&compiled), Err(GraphError::InvalidLifetime));
    }

    #[test]
    fn access_plan_tracks_writes_and_reads_in_execution_order() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(ResourceDesc { bytes: 16, class: 1 }, false);
        let b = graph.resource(ResourceDesc { bytes: 16, class: 1 }, false);
        let writer = graph.pass(&[], &[a]);
        let reader = graph.pass(&[a], &[b]);
        graph.pass(&[a, b], &[]);
        let compiled = graph.compile().unwrap();
        let transitions = graph.access_transitions(&compiled).unwrap();
        assert!(transitions.contains(&ResourceTransition {
            resource: a,
            before: None,
            after: ResourceAccess::Write,
            position: 0,
            pass: writer,
        }));
        assert!(transitions.contains(&ResourceTransition {
            resource: a,
            before: Some(ResourceAccess::Write),
            after: ResourceAccess::Read,
            position: 1,
            pass: reader,
        }));
        assert_eq!(transitions.len(), 4);
    }

    use super::*;

    const IMAGE: ResourceDesc = ResourceDesc { bytes: 4096, class: 1 };

    #[test]
    fn output_compilation_culls_unused_passes_and_allocations() {
        let mut graph = FrameGraph::default();
        let input = graph.resource(IMAGE, true);
        let intermediate = graph.resource(IMAGE, false);
        let output = graph.resource(IMAGE, true);
        let unused = graph.resource(ResourceDesc { bytes: u64::MAX, class: 2 }, false);
        let finish = graph.pass(&[intermediate], &[output]);
        graph.pass(&[], &[unused]);
        let start = graph.pass(&[input], &[intermediate]);
        let compiled = graph.compile_for_outputs(&[output]).unwrap();
        assert_eq!(compiled.order, [start, finish]);
        assert_eq!(compiled.transient_bytes(), Ok(4096));
        assert!(compiled.lifetimes[unused.0].is_none());
        assert!(graph.compile_for_outputs(&[]).unwrap().order.is_empty());
        assert!(matches!(graph.compile_for_outputs(&[ResourceId(99)]), Err(GraphError::UnknownResource(_))));
    }

    #[test]
    fn output_budget_excludes_culled_resources_and_counts_exports() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, false);
        let b = graph.resource(IMAGE, false);
        let unused = graph.resource(ResourceDesc { bytes: 100_000, class: 2 }, false);
        graph.pass(&[], &[a]);
        graph.pass(&[], &[b]);
        graph.pass(&[], &[unused]);
        assert_eq!(
            graph.compile_outputs_with_budget(&[a, b], &[], 4096).unwrap_err(),
            GraphError::TransientBudgetExceeded { required: 8192, budget: 4096 }
        );
        let compiled = graph.compile_outputs_with_budget(&[a], &[], 4096).unwrap();
        assert_eq!(compiled.transient_bytes(), Ok(4096));
        assert!(compiled.lifetimes[unused.0].is_none());
    }

    #[test]
    fn alias_handoffs_validate_slot_ownership() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, false);
        let b = graph.resource(IMAGE, false);
        let c = graph.resource(IMAGE, false);
        graph.pass(&[], &[a]);
        graph.pass(&[a], &[b]);
        graph.pass(&[b], &[c]);
        let mut compiled = graph.compile().unwrap();
        let slot = compiled.lifetimes[a.0].as_ref().unwrap().slot.unwrap();
        assert_eq!(compiled.alias_handoffs().unwrap(), [AliasHandoff { slot, previous: a, next: c, position: 2 }]);
        compiled.lifetimes[c.0].as_mut().unwrap().first = 0;
        assert_eq!(compiled.alias_handoffs(), Err(GraphError::InvalidLifetime));
    }

    #[test]
    fn exported_resources_cannot_alias_later_transients() {
        let mut graph = FrameGraph::default();
        let exported = graph.resource(IMAGE, false);
        let intermediate = graph.resource(IMAGE, false);
        let final_output = graph.resource(IMAGE, false);
        graph.pass(&[], &[exported]);
        graph.pass(&[], &[intermediate]);
        graph.pass(&[intermediate], &[final_output]);
        let compiled = graph.compile_for_outputs(&[exported, final_output]).unwrap();
        let a = compiled.lifetimes[exported.0].as_ref().unwrap();
        let b = compiled.lifetimes[intermediate.0].as_ref().unwrap();
        assert_eq!(a.last, compiled.order.len() - 1);
        assert_ne!(a.slot, b.slot);
    }

    #[test]
    fn explicit_pass_roots_preserve_side_effects_and_dependencies() {
        let mut graph = FrameGraph::default();
        let data = graph.resource(IMAGE, false);
        let producer = graph.pass(&[], &[data]);
        let query = graph.pass(&[data], &[]);
        graph.pass(&[], &[]);
        assert!(graph.compile_for_outputs(&[]).unwrap().order.is_empty());
        assert_eq!(graph.compile_for_outputs_and_passes(&[], &[query, query]).unwrap().order, [producer, query]);
        assert_eq!(graph.compile_for_outputs_and_passes(&[], &[99]).unwrap_err(), GraphError::UnknownPass(99));
    }

    #[test]
    fn peak_tracks_overlapping_lifetimes() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, false);
        let b = graph.resource(IMAGE, false);
        let c = graph.resource(IMAGE, false);
        graph.pass(&[], &[a]);
        graph.pass(&[a], &[b]);
        graph.pass(&[b], &[c]);
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.transient_peak(), Ok(TransientPeak { bytes: 8192, position: Some(1) }));
        let mut invalid = compiled;
        invalid.lifetimes[a.0].as_mut().unwrap().last = 99;
        assert_eq!(invalid.transient_peak(), Err(GraphError::InvalidLifetime));
        assert_eq!(FrameGraph::default().compile().unwrap().transient_peak().unwrap().bytes, 0);
    }

    #[test]
    fn transient_budget_counts_slots_after_aliasing() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, false);
        let b = graph.resource(IMAGE, false);
        let c = graph.resource(IMAGE, false);
        let external = graph.resource(ResourceDesc { bytes: u64::MAX, class: 2 }, true);
        graph.pass(&[], &[a]);
        graph.pass(&[a, external], &[b]);
        graph.pass(&[b], &[c]);
        assert_eq!(graph.compile_with_budget(8192).unwrap().transient_bytes(), Ok(8192));
        assert_eq!(
            graph.compile_with_budget(8191).unwrap_err(),
            GraphError::TransientBudgetExceeded { required: 8192, budget: 8191 }
        );
    }

    #[test]
    fn transient_byte_sum_detects_overflow() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(ResourceDesc { bytes: u64::MAX, class: 1 }, false);
        let b = graph.resource(ResourceDesc { bytes: 1, class: 2 }, false);
        graph.pass(&[], &[a, b]);
        assert_eq!(graph.compile_with_budget(u64::MAX).unwrap_err(), GraphError::TransientSizeOverflow);
    }

    #[test]
    fn orders_long_reverse_chain_and_independent_passes_deterministically() {
        let mut graph = FrameGraph::default();
        let resources: Vec<_> = (0..512).map(|_| graph.resource(IMAGE, false)).collect();
        for i in (1..resources.len()).rev() {
            graph.pass(&[resources[i - 1]], &[resources[i]]);
        }
        let root = graph.pass(&[], &[resources[0]]);
        let independent = graph.pass(&[], &[]);
        let compiled = graph.compile().unwrap();
        let expected: Vec<_> = std::iter::once(root).chain((0..root).rev()).chain([independent]).collect();
        assert_eq!(compiled.order, expected);
    }

    #[test]
    fn orders_dependencies_and_reuses_only_disjoint_lifetimes() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, false);
        let b = graph.resource(IMAGE, false);
        let c = graph.resource(IMAGE, false);
        let output = graph.resource(IMAGE, true);
        let finish = graph.pass(&[c], &[output]);
        let middle = graph.pass(&[a], &[b]);
        let next = graph.pass(&[b], &[c]);
        let start = graph.pass(&[], &[a]);
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.order, vec![start, middle, next, finish]);
        assert_eq!(compiled.slots.len(), 2);
        assert_eq!(compiled.lifetimes[a.0].as_ref().unwrap().slot, compiled.lifetimes[c.0].as_ref().unwrap().slot);
        assert_ne!(compiled.lifetimes[a.0].as_ref().unwrap().slot, compiled.lifetimes[b.0].as_ref().unwrap().slot);
        assert_eq!(compiled.lifetimes[output.0].as_ref().unwrap().slot, None);
    }

    #[test]
    fn rejects_invalid_graphs() {
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, false);
        graph.pass(&[a], &[]);
        assert_eq!(graph.compile().unwrap_err(), GraphError::MissingWriter(a));
        graph.pass(&[], &[a]);
        graph.pass(&[], &[a]);
        assert_eq!(graph.compile().unwrap_err(), GraphError::MultipleWriters(a));

        let mut cycle = FrameGraph::default();
        let a = cycle.resource(IMAGE, false);
        let b = cycle.resource(IMAGE, false);
        cycle.pass(&[a], &[b]);
        cycle.pass(&[b], &[a]);
        assert_eq!(cycle.compile().unwrap_err(), GraphError::Cycle);
    }

    #[test]
    fn rejects_unknown_and_read_write_resources() {
        let mut graph = FrameGraph::default();
        graph.pass(&[ResourceId(99)], &[]);
        assert_eq!(graph.compile().unwrap_err(), GraphError::UnknownResource(ResourceId(99)));
        let mut graph = FrameGraph::default();
        let a = graph.resource(IMAGE, true);
        graph.pass(&[a], &[a]);
        assert_eq!(graph.compile().unwrap_err(), GraphError::ReadWriteSamePass(a));
    }
}
