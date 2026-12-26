//! Authored scene state shared by editor and runtime hosts.
use glam::{Quat, Vec3};
use uuid::Uuid;

use crate::visual_script::{graph::Graph, Action, Event, Link, Script};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov: f32,
}

impl PlayCamera {
    pub fn decode(value: &str) -> Option<Self> {
        let mut values = value.split_whitespace();
        let mut read = || values.next()?.parse::<f32>().ok();
        let view = Self { yaw: read()?, pitch: read()?, distance: read()?, fov: read()? };
        (values.next().is_none()
            && (-std::f32::consts::PI..=std::f32::consts::PI).contains(&view.yaw)
            && (-1.53..=1.53).contains(&view.pitch)
            && (0.1..=5000.).contains(&view.distance)
            && (15.0..=110.).contains(&view.fov))
        .then_some(view)
    }

    pub fn eye(self, target: Vec3) -> Vec3 {
        target
            + self.distance
                * Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), self.yaw.cos() * self.pitch.cos())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SceneProgram {
    Links(Script),
    Graph(Graph),
}

impl Default for SceneProgram {
    fn default() -> Self {
        Self::Links(Script::default())
    }
}

impl SceneProgram {
    pub fn links(&self) -> &[Link] {
        match self {
            Self::Links(script) => script.links(),
            Self::Graph(_) => &[],
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Links(script) => script.links().len(),
            Self::Graph(graph) => graph.nodes().len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn history_bytes(&self) -> usize {
        match self {
            Self::Links(script) => std::mem::size_of_val(script.links()),
            Self::Graph(graph) => std::mem::size_of_val(graph.nodes()) + std::mem::size_of_val(graph.defaults()),
        }
    }

    pub fn uses_contact(&self) -> bool {
        match self {
            Self::Links(script) => script.links().iter().any(|link| link.event == Event::Contact),
            Self::Graph(graph) => graph.nodes().iter().any(|node| node.event == Event::Contact),
        }
    }

    pub fn uses_impulse(&self) -> bool {
        match self {
            Self::Links(script) => script.links().iter().any(|link| matches!(link.action, Action::Impulse(_))),
            Self::Graph(graph) => graph
                .nodes()
                .iter()
                .any(|node| matches!(node.op, crate::visual_script::graph::Op::Act { action: Action::Impulse(_), .. })),
        }
    }

    pub fn graph(&self) -> Graph {
        match self {
            Self::Links(script) => Graph::from_script(script),
            Self::Graph(graph) => graph.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneObject {
    pub id: Uuid,
    pub parent: Option<Uuid>,
    pub name: String,
    pub position: Vec3,
    pub size: Vec3,
    pub rotation: Quat,
    pub mesh: Option<String>,
    pub material: [f32; 4],
    pub pbr_override: Option<[f32; 2]>,
    pub dynamic_body: bool,
    pub script: SceneProgram,
    pub camera: Option<PlayCamera>,
}

impl SceneObject {
    pub fn is_terrain(&self) -> bool {
        self.mesh.as_deref().is_some_and(|name| name.ends_with(".gvc"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_camera_parser_rejects_non_finite_and_out_of_range_data() {
        assert!(PlayCamera::decode("0.5 -0.2 8 60").is_some());
        assert!(PlayCamera::decode("0.5 -0.2 8 60 trailing").is_none());
        assert!(PlayCamera::decode("NaN 0 8 60").is_none());
        assert!(PlayCamera::decode("0 0 8 111").is_none());
    }

    #[test]
    fn shared_scene_program_keeps_legacy_links_and_graph_semantics() {
        let link = Link {
            event: Event::Contact,
            condition: crate::visual_script::Condition::Always,
            action: Action::Impulse([0., 1., 0.]),
        };
        let program = SceneProgram::Links(Script::try_compile(&[link]).unwrap());
        assert!(program.uses_contact());
        assert!(program.uses_impulse());
        assert_eq!(program.links(), &[link]);
        assert_eq!(program.len(), 1);
        assert!(!program.is_empty());
        assert_eq!(program.graph().nodes().len(), 1);
    }

    #[test]
    fn terrain_identity_uses_the_project_mesh_extension() {
        let object = SceneObject {
            id: Uuid::nil(),
            parent: None,
            name: "terrain".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: Some("region.gvc".into()),
            material: [1.; 4],
            pbr_override: None,
            dynamic_body: false,
            script: SceneProgram::default(),
            camera: None,
        };
        assert!(object.is_terrain());
    }
}
