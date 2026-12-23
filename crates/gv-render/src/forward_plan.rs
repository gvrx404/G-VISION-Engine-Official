//! Dependency schedule for the forward renderer's fixed passes.
use crate::frame_graph::{FrameGraph, ResourceAccess, ResourceDesc};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardPass {
    Shadow,
    Opaque,
    Sprites,
    Water,
    Tonemap,
}

/// Logical attachments used by the forward pass schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardResource {
    Shadow,
    Opaque,
    Depth,
    Composited,
    Water,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardAccess {
    pub resource: ForwardResource,
    pub before: Option<ResourceAccess>,
    pub after: ResourceAccess,
    pub pass: ForwardPass,
    pub position: usize,
}

struct ForwardPlan {
    order: Vec<ForwardPass>,
    accesses: Vec<ForwardAccess>,
}

fn plan() -> &'static ForwardPlan {
    static PLAN: OnceLock<ForwardPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut graph = FrameGraph::default();
        let token = |class| ResourceDesc { bytes: 0, class };
        let shadow = graph.resource(token(0), false);
        let opaque = graph.resource(token(1), false);
        let depth = graph.resource(token(2), false);
        let composited = graph.resource(token(3), false);
        let water = graph.resource(token(4), false);
        let output = graph.resource(token(5), true);
        graph.pass(&[], &[shadow]);
        graph.pass(&[shadow], &[opaque, depth]);
        graph.pass(&[opaque, depth], &[composited]);
        graph.pass(&[composited, depth], &[water]);
        graph.pass(&[water], &[output]);
        let passes =
            [ForwardPass::Shadow, ForwardPass::Opaque, ForwardPass::Sprites, ForwardPass::Water, ForwardPass::Tonemap];
        let resources = [
            ForwardResource::Shadow,
            ForwardResource::Opaque,
            ForwardResource::Depth,
            ForwardResource::Composited,
            ForwardResource::Water,
            ForwardResource::Output,
        ];
        let compiled = graph.compile().expect("valid built-in forward graph");
        let accesses = graph
            .access_transitions(&compiled)
            .expect("valid built-in access plan")
            .into_iter()
            .map(|t| ForwardAccess {
                resource: resources[t.resource.0],
                before: t.before,
                after: t.after,
                pass: passes[t.pass],
                position: t.position,
            })
            .collect();
        let order = compiled.order.into_iter().map(|id| passes[id]).collect();
        ForwardPlan { order, accesses }
    })
}

/// Logical dependencies only. Attachment allocation remains owned by the backend.
pub fn forward_schedule() -> &'static [ForwardPass] {
    &plan().order
}

/// Logical access changes for diagnostics and backend planning.
pub fn forward_accesses() -> &'static [ForwardAccess] {
    &plan().accesses
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_accesses_describe_depth_and_output() {
        let accesses = forward_accesses();
        assert!(accesses.iter().any(|a| a.resource == ForwardResource::Depth
            && a.before == Some(ResourceAccess::Write)
            && a.after == ResourceAccess::Read
            && a.pass == ForwardPass::Sprites));
        assert!(accesses.iter().any(|a| a.resource == ForwardResource::Output
            && a.after == ResourceAccess::Write
            && a.pass == ForwardPass::Tonemap));
        assert!(accesses.iter().all(|a| forward_schedule()[a.position] == a.pass));
    }

    #[test]
    fn orders_forward_dependencies() {
        assert_eq!(
            forward_schedule(),
            &[ForwardPass::Shadow, ForwardPass::Opaque, ForwardPass::Sprites, ForwardPass::Water, ForwardPass::Tonemap]
        );
    }
}
