//! GPU buffers backed by the frame graph's non-overlapping lifetime slots.
use gv_render::frame_graph::{CompiledGraph, ResourceDesc, ResourceId};
use wgpu::*;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TransientError {
    #[error("resource class has no buffer usage")]
    InvalidClass,
    #[error("buffer size or usage exceeds device limits")]
    InvalidSize,
    #[error("compiled graph contains an invalid slot")]
    InvalidSlot,
    #[error("unable to allocate transient buffer metadata")]
    AllocationFailed,
    #[error("transient buffers require {required} bytes, exceeding budget {budget}")]
    BudgetExceeded { required: u64, budget: u64 },
}

pub(super) fn buffer_bytes(slots: &[ResourceDesc]) -> Result<u64, TransientError> {
    slots.iter().try_fold(0_u64, |sum, desc| {
        let size = desc.bytes.checked_add(3).map(|n| n & !3).ok_or(TransientError::InvalidSize)?;
        sum.checked_add(size).ok_or(TransientError::InvalidSize)
    })
}

#[derive(Default, Clone)]
pub struct TransientBuffers {
    device: Option<Device>,
    descriptors: Vec<(ResourceDesc, BufferUsages)>,
    buffers: Vec<Buffer>,
    resource_slots: Vec<Option<usize>>,
}

impl TransientBuffers {
    /// Prepare only if the aligned buffer allocations fit the byte budget.
    /// A budget failure leaves the existing pool unchanged.
    pub fn prepare_with_budget(
        &mut self,
        device: &Device,
        graph: &CompiledGraph,
        classes: &[BufferUsages],
        budget: u64,
    ) -> Result<(), TransientError> {
        let required = buffer_bytes(&graph.slots)?;
        if required > budget {
            return Err(TransientError::BudgetExceeded { required, budget });
        }
        self.prepare(device, graph, classes)
    }

    /// Reuse allocations when slot descriptors and class usages are unchanged.
    /// Each class index maps to the caller's required buffer usage.
    pub fn prepare(
        &mut self,
        device: &Device,
        graph: &CompiledGraph,
        classes: &[BufferUsages],
    ) -> Result<(), TransientError> {
        // Reject overlapping slot ownership before allocating or changing the pool.
        graph.alias_handoffs().map_err(|_| TransientError::InvalidSlot)?;
        let mut descriptors = Vec::new();
        descriptors.try_reserve_exact(graph.slots.len()).map_err(|_| TransientError::AllocationFailed)?;
        for &desc in &graph.slots {
            let usage = *classes.get(desc.class as usize).ok_or(TransientError::InvalidClass)?;
            if usage.is_empty() || usage.intersects(BufferUsages::MAP_READ | BufferUsages::MAP_WRITE) {
                return Err(TransientError::InvalidClass);
            }
            let size = desc.bytes.checked_add(3).map(|n| n & !3).ok_or(TransientError::InvalidSize)?;
            let limits = device.limits();
            if size == 0
                || size > limits.max_buffer_size
                || (usage.contains(BufferUsages::STORAGE) && size > limits.max_storage_buffer_binding_size)
                || (usage.contains(BufferUsages::UNIFORM) && size > limits.max_uniform_buffer_binding_size)
            {
                return Err(TransientError::InvalidSize);
            }
            descriptors.push((desc, usage));
        }
        let mut resource_slots = Vec::new();
        resource_slots.try_reserve_exact(graph.lifetimes.len()).map_err(|_| TransientError::AllocationFailed)?;
        resource_slots.extend(graph.lifetimes.iter().map(|life| life.as_ref().and_then(|l| l.slot)));
        if resource_slots.iter().flatten().any(|&slot| slot >= descriptors.len()) {
            return Err(TransientError::InvalidSlot);
        }
        if self.descriptors != descriptors || self.device.as_ref() != Some(device) {
            let same_device = self.device.as_ref() == Some(device);
            let mut buffers = Vec::new();
            buffers.try_reserve_exact(descriptors.len()).map_err(|_| TransientError::AllocationFailed)?;
            for (slot, (desc, usage)) in descriptors.iter().enumerate() {
                if same_device && self.descriptors.get(slot) == Some(&(*desc, *usage)) {
                    if let Some(buffer) = self.buffers.get(slot) {
                        buffers.push(buffer.clone());
                        continue;
                    }
                }
                buffers.push(device.create_buffer(&BufferDescriptor {
                    label: Some("frame graph transient buffer"),
                    size: (desc.bytes + 3) & !3,
                    usage: *usage,
                    mapped_at_creation: false,
                }));
            }
            self.buffers = buffers;
            self.descriptors = descriptors;
            self.device = Some(device.clone());
        }
        self.resource_slots = resource_slots;
        Ok(())
    }

    /// Imported and unused resources have no pool allocation.
    pub fn buffer(&self, resource: ResourceId) -> Option<&Buffer> {
        let slot = self.resource_slots.get(resource.0).copied().flatten()?;
        self.buffers.get(slot)
    }

    /// Bytes requested for the currently owned, aligned buffer slots.
    pub fn allocated_bytes(&self) -> u64 {
        self.buffers.iter().map(Buffer::size).fold(0, u64::saturating_add)
    }

    pub fn slot_count(&self) -> usize {
        self.buffers.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use gv_render::frame_graph::{FrameGraph, ResourceDesc};
    use std::time::Duration;
    use wgpu::util::DeviceExt;

    #[test]
    fn buffer_budget_accounts_for_alignment_and_overflow() {
        let desc = |bytes| ResourceDesc { bytes, class: 0 };
        assert_eq!(buffer_bytes(&[desc(1), desc(5), desc(4)]), Ok(16));
        assert_eq!(buffer_bytes(&[desc(u64::MAX)]), Err(TransientError::InvalidSize));
        assert_eq!(buffer_bytes(&[desc(u64::MAX - 3), desc(4)]), Err(TransientError::InvalidSize));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn aliases_disjoint_buffers_and_reuses_allocations() {
        let gpu = GpuContext::headless().unwrap();
        let mut graph = FrameGraph::default();
        let desc = ResourceDesc { bytes: 4, class: 0 };
        let a = graph.resource(desc, false);
        let b = graph.resource(desc, false);
        graph.pass(&[], &[a]);
        graph.pass(&[a], &[]);
        graph.pass(&[], &[b]);
        graph.pass(&[b], &[]);
        let compiled = graph.compile().unwrap();
        let usage = [BufferUsages::COPY_SRC | BufferUsages::COPY_DST];
        let mut pool = TransientBuffers::default();
        pool.prepare(&gpu.device, &compiled, &usage).unwrap();
        assert_eq!(pool.slot_count(), 1);
        assert!(std::ptr::eq(pool.buffer(a).unwrap(), pool.buffer(b).unwrap()));
        let source = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[11u32, 22]),
            usage: BufferUsages::COPY_SRC,
        });
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&source, 0, pool.buffer(a).unwrap(), 0, 4);
        encoder.copy_buffer_to_buffer(pool.buffer(a).unwrap(), 0, &read, 0, 4);
        encoder.copy_buffer_to_buffer(&source, 4, pool.buffer(b).unwrap(), 0, 4);
        encoder.copy_buffer_to_buffer(pool.buffer(b).unwrap(), 0, &read, 4, 4);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let data = read.slice(..).get_mapped_range().unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, u32>(&data), [11, 22]);
        drop(data);
        read.unmap();
        let original = pool.buffer(a).unwrap() as *const Buffer;
        assert_eq!(
            pool.prepare_with_budget(&gpu.device, &compiled, &usage, 3),
            Err(TransientError::BudgetExceeded { required: 4, budget: 3 })
        );
        assert_eq!(original, pool.buffer(a).unwrap() as *const Buffer);
        pool.prepare_with_budget(&gpu.device, &compiled, &usage, 4).unwrap();
        pool.prepare(&gpu.device, &compiled, &usage).unwrap();
        assert_eq!(pool.slot_count(), 1);
        assert_eq!(original, pool.buffer(a).unwrap() as *const Buffer);
        assert_eq!(pool.prepare(&gpu.device, &compiled, &[]), Err(TransientError::InvalidClass));
        let retained = pool.buffer(a).unwrap().clone();
        let mut changed = FrameGraph::default();
        let first = changed.resource(desc, false);
        let second = changed.resource(ResourceDesc { bytes: 8, class: 0 }, false);
        changed.pass(&[], &[first, second]);
        pool.prepare(&gpu.device, &changed.compile().unwrap(), &usage).unwrap();
        assert_eq!(pool.slot_count(), 2);
        assert_eq!(pool.buffer(first).unwrap(), &retained);
    }
}
