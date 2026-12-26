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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum SceneToneMapper {
    #[default]
    Filmic = 0,
    Reinhard = 1,
    Linear = 2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunSettings {
    pub azimuth: f32,
    pub elevation: f32,
    pub intensity: f32,
    pub ambient: f32,
    pub shadow_bias: f32,
    pub shadow_radius: u32,
    pub exposure_ev: f32,
    pub tone_mapper: SceneToneMapper,
}

impl Default for SunSettings {
    fn default() -> Self {
        Self {
            azimuth: 142.6,
            elevation: 49.4,
            intensity: 1.,
            ambient: 1.,
            shadow_bias: 0.00065,
            shadow_radius: 1,
            exposure_ev: 0.,
            tone_mapper: SceneToneMapper::Filmic,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointSettings {
    pub enabled: bool,
    pub position: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub radius: f32,
}

impl Default for PointSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            position: Vec3::new(2., 3., 2.),
            color: Vec3::new(1., 0.75, 0.5),
            intensity: 8.,
            radius: 8.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotSettings {
    pub enabled: bool,
    pub position: Vec3,
    pub azimuth: f32,
    pub elevation: f32,
    pub color: Vec3,
    pub intensity: f32,
    pub range: f32,
    pub inner_angle: f32,
    pub outer_angle: f32,
}

impl Default for SpotSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            position: Vec3::new(0., 4., 4.),
            azimuth: -90.,
            elevation: -45.,
            color: Vec3::new(1., 1., 0.8),
            intensity: 10.,
            range: 12.,
            inner_angle: 20.,
            outer_angle: 35.,
        }
    }
}

/// Complete editor-authored scene state shared with runtime hosts.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneDocument {
    pub objects: Vec<SceneObject>,
    pub sun: SunSettings,
    pub point: PointSettings,
    pub spot: SpotSettings,
}

pub const DEFAULT_SCENE_MATERIAL: [f32; 4] = [0.22, 0.48, 0.63, 0.];

/// Return whether a project mesh reference is a safe, supported asset filename.
pub fn valid_mesh_name(name: &str) -> bool {
    let Some((stem, extension)) = name.rsplit_once('.') else { return false };
    matches!(extension, "obj" | "glb" | "gltf" | "gvc" | "gvm")
        && !stem.is_empty()
        && name.len() <= 80
        && stem.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

/// Encode object records using the current GVSC version selected by their data.
/// The returned text begins with a GVSC version line and contains no light header.
pub fn encode_objects(objects: &[SceneObject]) -> String {
    use std::fmt::Write as _;
    let graphs = objects.iter().any(|object| matches!(object.script, SceneProgram::Graph(_)));
    let scripted = graphs || objects.iter().any(|object| object.camera.is_some() || !object.script.links().is_empty());
    let conditional = objects.iter().any(|object| {
        object.script.links().iter().any(|link| !matches!(link.condition, crate::visual_script::Condition::Always))
    });
    let version = if graphs {
        "GVSC21"
    } else if conditional {
        "GVSC20"
    } else if scripted {
        "GVSC19"
    } else {
        "GVSC18"
    };
    let mut data = format!("{version}\n");
    for object in objects {
        let factors = object.pbr_override.unwrap_or([-1., -1.]);
        let _ = write!(
            data,
            "{}\t{}\t{} {} {} {} {} {} {} {} {} {}\t{}\t{}\t{} {} {} {} {} {} {}",
            object.id,
            object.parent.map_or_else(|| "-".to_owned(), |id| id.to_string()),
            object.position.x,
            object.position.y,
            object.position.z,
            object.size.x,
            object.size.y,
            object.size.z,
            object.rotation.x,
            object.rotation.y,
            object.rotation.z,
            object.rotation.w,
            object.name,
            object.mesh.as_deref().unwrap_or("-"),
            object.material[0],
            object.material[1],
            object.material[2],
            object.material[3],
            factors[0],
            factors[1],
            u8::from(object.dynamic_body)
        );
        if scripted {
            data.push('\t');
            crate::visual_script::codec::encode(&object.script, &mut data);
            if let Some(camera) = object.camera {
                let _ = write!(data, "\t{} {} {} {}", camera.yaw, camera.pitch, camera.distance, camera.fov);
            } else {
                data.push_str("\t-");
            }
        }
        data.push('\n');
    }
    data
}

/// Decode GVSC object records. The caller may apply host-specific transform checks.
pub fn decode_objects(data: &str) -> std::io::Result<Vec<SceneObject>> {
    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidData);
    let mut lines = data.lines();
    let version = lines.next();
    let graphs = version == Some("GVSC21");
    let scripted = graphs || matches!(version, Some("GVSC19" | "GVSC20"));
    let version = if scripted { Some("GVSC18") } else { version };
    if !matches!(
        version,
        Some("GVSC1" | "GVSC2" | "GVSC3" | "GVSC4" | "GVSC5" | "GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")
    ) {
        return Err(invalid());
    }
    let object_count = lines.clone().count();
    if !(1..=4096).contains(&object_count) {
        return Err(invalid());
    }
    let mut objects = Vec::new();
    objects.try_reserve_exact(object_count).map_err(|_| std::io::Error::other("Unable to allocate scene objects"))?;
    let mut ids = std::collections::HashSet::new();
    ids.try_reserve(object_count).map_err(|_| std::io::Error::other("Unable to allocate scene object IDs"))?;
    for line in lines {
        let (line, script, camera) = if scripted {
            let (line, camera) = line.rsplit_once('\t').ok_or_else(invalid)?;
            let camera = if camera == "-" { None } else { Some(PlayCamera::decode(camera).ok_or_else(invalid)?) };
            let (line, script) = line.rsplit_once('\t').ok_or_else(invalid)?;
            let script = crate::visual_script::codec::decode(script).ok_or_else(invalid)?;
            if !graphs && matches!(script, SceneProgram::Graph(_)) {
                return Err(invalid());
            }
            (line, script, camera)
        } else {
            (line, SceneProgram::default(), None)
        };
        let (id, line) =
            if matches!(version, Some("GVSC3" | "GVSC4" | "GVSC5" | "GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18"))
            {
                let (id, rest) = line.split_once('\t').ok_or_else(invalid)?;
                (Uuid::parse_str(id).map_err(|_| invalid())?, rest)
            } else {
                (Uuid::new_v4(), line)
            };
        if id.is_nil() || !ids.insert(id) {
            return Err(invalid());
        }
        let (parent, line) =
            if matches!(version, Some("GVSC4" | "GVSC5" | "GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")) {
                let (parent, rest) = line.split_once('\t').ok_or_else(invalid)?;
                let parent = if parent == "-" { None } else { Some(Uuid::parse_str(parent).map_err(|_| invalid())?) };
                (parent, rest)
            } else {
                (None, line)
            };
        let mut mesh = None;
        let mut material = DEFAULT_SCENE_MATERIAL;
        let mut pbr_override = None;
        let mut dynamic_body = true;
        let (numbers, name) = if matches!(
            version,
            Some("GVSC2" | "GVSC3" | "GVSC4" | "GVSC5" | "GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")
        ) {
            let (numbers, name) = line.split_once('\t').ok_or_else(invalid)?;
            let name = if matches!(version, Some("GVSC8" | "GVSC10" | "GVSC18")) {
                let (name, rest) = name.split_once('\t').ok_or_else(invalid)?;
                let (reference, values) = rest.split_once('\t').ok_or_else(invalid)?;
                let expected_material_values = if version == Some("GVSC18") {
                    7
                } else if version == Some("GVSC10") {
                    6
                } else {
                    4
                };
                if values.split_whitespace().count() != expected_material_values {
                    return Err(invalid());
                }
                let values: Vec<f32> =
                    values.split_whitespace().map(str::parse).collect::<Result<_, _>>().map_err(|_| invalid())?;
                if values.len() != expected_material_values
                    || values[..4].iter().any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
                {
                    return Err(invalid());
                }
                material.copy_from_slice(&values[..4]);
                if matches!(version, Some("GVSC10" | "GVSC18")) {
                    pbr_override = match [values[4], values[5]] {
                        [-1., -1.] => None,
                        [metallic, roughness]
                            if metallic.is_finite()
                                && roughness.is_finite()
                                && (0. ..=1.).contains(&metallic)
                                && (0. ..=1.).contains(&roughness) =>
                        {
                            Some([metallic, roughness])
                        }
                        _ => return Err(invalid()),
                    };
                }
                if version == Some("GVSC18") {
                    dynamic_body = match values[6] {
                        0. => false,
                        1. => true,
                        _ => return Err(invalid()),
                    };
                } else if reference != "-" {
                    dynamic_body = false;
                }
                if reference != "-" {
                    if !valid_mesh_name(reference) {
                        return Err(invalid());
                    }
                    mesh = Some(reference.to_owned());
                }
                name
            } else if version == Some("GVSC7") {
                let (name, reference) = name.split_once('\t').ok_or_else(invalid)?;
                if reference != "-" {
                    if !valid_mesh_name(reference) {
                        return Err(invalid());
                    }
                    mesh = Some(reference.to_owned());
                }
                name
            } else {
                name
            };
            if name.is_empty() || name.chars().count() > 64 || name.chars().any(char::is_control) {
                return Err(invalid());
            }
            (numbers, name.to_owned())
        } else {
            (line, format!("Cube {:02}", objects.len() + 1))
        };
        let expected_values =
            if matches!(version, Some("GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")) { 10 } else { 6 };
        if numbers.split_whitespace().count() != expected_values {
            return Err(invalid());
        }
        let values: Vec<f32> =
            numbers.split_whitespace().map(str::parse).collect::<Result<_, _>>().map_err(|_| invalid())?;
        if values.len() != expected_values
            || values.iter().any(|value| !value.is_finite() || value.abs() > 1_000_000.)
            || values[3..6].iter().any(|value| *value < 0.000001)
        {
            return Err(invalid());
        }
        let rotation = if matches!(version, Some("GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")) {
            let rotation = Quat::from_xyzw(values[6], values[7], values[8], values[9]);
            if (rotation.length_squared() - 1.).abs() > 0.01 {
                return Err(invalid());
            }
            rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        if mesh.is_some() && dynamic_body {
            return Err(invalid());
        }
        objects.push(SceneObject {
            material,
            pbr_override,
            dynamic_body,
            script,
            camera,
            mesh,
            rotation,
            id,
            parent,
            name,
            position: Vec3::new(values[0], values[1], values[2]),
            size: Vec3::new(values[3], values[4], values[5]),
        });
    }
    if version == Some("GVSC4") {
        let sizes: std::collections::HashMap<_, _> = objects.iter().map(|object| (object.id, object.size)).collect();
        for object in &mut objects {
            if let Some(parent) = object.parent {
                let size = *sizes.get(&parent).ok_or_else(invalid)?;
                object.position /= size;
                object.size /= size;
            }
        }
    }
    if objects.iter().filter(|object| object.camera.is_some()).count() > 1 {
        return Err(invalid());
    }
    Ok(objects)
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

    #[test]
    fn current_object_records_roundtrip_shared_scene_data() {
        let object = SceneObject {
            id: Uuid::from_u128(7),
            parent: None,
            name: "Runtime Object".into(),
            position: Vec3::new(1., 2., 3.),
            size: Vec3::new(2., 1., 0.5),
            rotation: Quat::IDENTITY,
            mesh: Some("sample.glb".into()),
            material: [0.2, 0.3, 0.4, 0.1],
            pbr_override: Some([0.75, 0.25]),
            dynamic_body: false,
            script: SceneProgram::default(),
            camera: None,
        };
        let encoded = encode_objects(std::slice::from_ref(&object));
        assert!(encoded.starts_with("GVSC18\n"));
        assert_eq!(decode_objects(&encoded).unwrap(), [object]);
    }

    #[test]
    fn shared_scene_document_carries_lighting_without_renderer_types() {
        assert_eq!(SceneToneMapper::Filmic as u32, 0);
        assert_eq!(SceneToneMapper::Reinhard as u32, 1);
        assert_eq!(SceneToneMapper::Linear as u32, 2);

        let document = SceneDocument {
            objects: Vec::new(),
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        assert_eq!(document.sun.tone_mapper, SceneToneMapper::Filmic);
        assert_eq!(document, document.clone());
    }
}
