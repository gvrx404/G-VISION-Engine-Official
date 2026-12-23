//! Combined logical budget for separate transient buffer and texture pools.
use crate::{
    transient_buffers::{buffer_bytes, TransientBuffers, TransientError},
    transient_textures::{TextureClass, TexturePoolError, TransientTextures},
};
use gv_render::frame_graph::CompiledGraph;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientBudget {
    pub buffers: u64,
    pub textures: u64,
    pub total: u64,
}

/// Logical bytes currently owned by both transient pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientUsage {
    pub buffers: u64,
    pub textures: u64,
    pub total: u64,
}

impl TransientUsage {
    /// Remaining logical bytes under a budget. None means usage exceeds it.
    pub fn remaining(self, budget: u64) -> Option<u64> {
        budget.checked_sub(self.total)
    }
}

pub fn current_usage(buffers: &TransientBuffers, textures: &TransientTextures) -> Result<TransientUsage, BudgetError> {
    let buffers = buffers.allocated_bytes();
    let textures = textures.allocated_bytes()?;
    let total = buffers.checked_add(textures).ok_or(BudgetError::Overflow)?;
    Ok(TransientUsage { buffers, textures, total })
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum BudgetError {
    #[error(transparent)]
    Buffer(#[from] TransientError),
    #[error(transparent)]
    Texture(#[from] TexturePoolError),
    #[error("combined transient size overflow")]
    Overflow,
    #[error("combined transient allocation requires {required} bytes, exceeding {budget}")]
    Exceeded { required: u64, budget: u64 },
}

/// Estimate aligned buffer and logical texture bytes before preparing either pool.
/// Driver padding and external allocations are excluded.
pub fn check_budget(
    buffers: &CompiledGraph,
    textures: &CompiledGraph,
    classes: &[TextureClass],
    budget: u64,
) -> Result<TransientBudget, BudgetError> {
    buffers.alias_handoffs().map_err(|_| TransientError::InvalidSlot)?;
    textures.alias_handoffs().map_err(|_| TexturePoolError::InvalidSlot)?;
    let buffers = buffer_bytes(&buffers.slots)?;
    let textures = TransientTextures::estimated_bytes(textures, classes)?;
    let total = buffers.checked_add(textures).ok_or(BudgetError::Overflow)?;
    if total > budget {
        return Err(BudgetError::Exceeded { required: total, budget });
    }
    Ok(TransientBudget { buffers, textures, total })
}

/// Frame graph and class definitions for both transient pools.
pub struct TransientPlan<'a> {
    pub buffer_graph: &'a CompiledGraph,
    pub texture_graph: &'a CompiledGraph,
    pub buffer_classes: &'a [wgpu::BufferUsages],
    pub texture_classes: &'a [TextureClass],
}

/// Check the combined budget before preparing the two pools.
/// Both pools retain their previous state if preparation returns an error.
/// Device validation errors reported asynchronously remain subject to wgpu error handling.
pub fn prepare_with_budget(
    device: &wgpu::Device,
    buffers: &mut TransientBuffers,
    textures: &mut TransientTextures,
    plan: TransientPlan<'_>,
    budget: u64,
) -> Result<TransientBudget, BudgetError> {
    let usage = check_budget(plan.buffer_graph, plan.texture_graph, plan.texture_classes, budget)?;
    // Clone handles to retain reusable allocations while staging both pools.
    let mut next_buffers = buffers.clone();
    let mut next_textures = textures.clone();
    next_buffers.prepare(device, plan.buffer_graph, plan.buffer_classes)?;
    next_textures.prepare(device, plan.texture_graph, plan.texture_classes)?;
    *buffers = next_buffers;
    *textures = next_textures;
    Ok(usage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gv_render::frame_graph::{FrameGraph, ResourceDesc};
    use wgpu::{TextureFormat, TextureUsages};

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn failed_combined_prepare_preserves_existing_pools() {
        let gpu = crate::GpuContext::headless().unwrap();
        let mut graph = FrameGraph::default();
        let resource = graph.resource(ResourceDesc { bytes: 4, class: 0 }, false);
        graph.pass(&[], &[resource]);
        let graph = graph.compile().unwrap();
        let class = TextureClass {
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
        };
        let mut buffers = TransientBuffers::default();
        let mut textures = TransientTextures::default();
        let usage = [wgpu::BufferUsages::COPY_DST];
        let classes = [class];
        let plan = || TransientPlan {
            buffer_graph: &graph,
            texture_graph: &graph,
            buffer_classes: &usage,
            texture_classes: &classes,
        };
        prepare_with_budget(&gpu.device, &mut buffers, &mut textures, plan(), 100).unwrap();
        let original = buffers.buffer(resource).unwrap().clone();
        let original_texture = textures.texture(resource).unwrap().clone();
        let invalid = TransientPlan {
            buffer_graph: &graph,
            texture_graph: &graph,
            buffer_classes: &[wgpu::BufferUsages::COPY_SRC],
            texture_classes: &[TextureClass { width: gpu.device.limits().max_texture_dimension_2d + 1, ..class }],
        };
        assert!(prepare_with_budget(&gpu.device, &mut buffers, &mut textures, invalid, u64::MAX).is_err());
        assert_eq!(buffers.buffer(resource).unwrap(), &original);
        assert_eq!(textures.texture(resource).unwrap(), &original_texture);
    }

    #[test]
    fn usage_reports_budget_headroom() {
        let usage = current_usage(&TransientBuffers::default(), &TransientTextures::default()).unwrap();
        assert_eq!(usage.total, 0);
        assert_eq!(usage.remaining(0), Some(0));
        let usage = TransientUsage { buffers: 8, textures: 64, total: 72 };
        assert_eq!(usage.remaining(100), Some(28));
        assert_eq!(usage.remaining(71), None);
    }

    #[test]
    fn combined_budget_counts_alignment_and_texture_storage() {
        let graph = |bytes| {
            let mut graph = FrameGraph::default();
            let resource = graph.resource(ResourceDesc { bytes, class: 0 }, false);
            graph.pass(&[], &[resource]);
            graph.compile().unwrap()
        };
        let class = TextureClass {
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
        };
        let (buffers, textures) = (graph(5), graph(1));
        assert_eq!(
            check_budget(&buffers, &textures, &[class], 71),
            Err(BudgetError::Exceeded { required: 72, budget: 71 })
        );
        assert_eq!(
            check_budget(&buffers, &textures, &[class], 72),
            Ok(TransientBudget { buffers: 8, textures: 64, total: 72 })
        );
        assert_eq!(
            check_budget(&buffers, &textures, &[], 72),
            Err(BudgetError::Texture(TexturePoolError::InvalidClass))
        );
    }
}
