use glam::{Mat4, Vec3};

pub mod atmosphere;
pub mod bounds_tree;
pub mod environment;
pub mod forward_plan;
pub mod frame_graph;
pub mod frustum;
pub mod light_clusters;
pub mod meshlets;
pub mod photometry;
pub mod precipitation;
pub mod reflection_probes;
pub mod shadow_atlas;
pub mod shadow_cascades;
pub mod surface_materials;

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub view: Mat4,
    pub projection: Mat4,
    pub position: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassId(pub u32);

#[derive(Debug, Default)]
pub struct RenderGraph {
    passes: Vec<(PassId, String)>,
}

impl RenderGraph {
    /// The resolve reads the HDR color attachment produced by the geometry pass.
    pub fn forward() -> Self {
        let mut graph = Self::default();
        graph.add_pass("shadow");
        graph.add_pass("opaque");
        graph.add_pass("sprites");
        graph.add_pass("tonemap");
        graph
    }

    pub fn is_forward(&self) -> bool {
        self.passes().map(|(_, name)| name).eq(["shadow", "opaque", "sprites", "tonemap"])
    }
    pub fn add_pass(&mut self, name: impl Into<String>) -> PassId {
        let id = PassId(self.passes.len() as u32);
        self.passes.push((id, name.into()));
        id
    }
    pub fn passes(&self) -> impl Iterator<Item = (PassId, &str)> {
        self.passes.iter().map(|(id, name)| (*id, name.as_str()))
    }
}

#[test]
fn resolve_requires_color_producer() {
    assert!(RenderGraph::forward().is_forward());
    let mut bad = RenderGraph::default();
    bad.add_pass("tonemap");
    bad.add_pass("opaque");
    assert!(!bad.is_forward());
}

pub trait RenderBackend: Send {
    type Error;
    fn begin_frame(&mut self, camera: Camera) -> Result<(), Self::Error>;
    fn execute(&mut self, graph: &RenderGraph) -> Result<(), Self::Error>;
    fn end_frame(&mut self) -> Result<(), Self::Error>;
}

#[derive(Default)]
pub struct NullRenderer {
    pub frames: u64,
    pub passes: u64,
}

impl RenderBackend for NullRenderer {
    type Error = std::convert::Infallible;
    fn begin_frame(&mut self, _camera: Camera) -> Result<(), Self::Error> {
        Ok(())
    }
    fn execute(&mut self, graph: &RenderGraph) -> Result<(), Self::Error> {
        self.passes += graph.passes.len() as u64;
        Ok(())
    }
    fn end_frame(&mut self) -> Result<(), Self::Error> {
        self.frames += 1;
        Ok(())
    }
}
