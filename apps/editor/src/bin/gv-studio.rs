use eframe::egui::*;
use glam::{EulerRot, Mat4, Quat, Vec3};
use gv_render_wgpu::{PointLight, SpotLight, ToneMapper};
#[path = "../camera_recording.rs"]
mod camera_recording;
#[path = "../studio_animation.rs"]
mod studio_animation;
#[cfg(all(windows, feature = "audio"))]
#[path = "../studio_audio.rs"]
mod studio_audio;
#[path = "../studio_gpu.rs"]
mod studio_gpu;
#[path = "../studio_mesh.rs"]
mod studio_mesh;
#[path = "../studio_project.rs"]
mod studio_project;
#[path = "../studio_recovery.rs"]
mod studio_recovery;
#[path = "../studio_script.rs"]
mod studio_script;
#[path = "../studio_terrain.rs"]
mod studio_terrain;
use studio_mesh::valid_mesh_name;

fn read_editor_preference(path: &std::path::Path) -> Option<String> {
    use std::io::Read;
    const MAX_BYTES: u64 = 64;
    let mut value = String::new();
    std::fs::File::open(path).ok()?.take(MAX_BYTES + 1).read_to_string(&mut value).ok()?;
    (value.len() as u64 <= MAX_BYTES).then_some(value)
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Select,
    Move,
    Scale,
    Rotate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StudioCommand {
    Select,
    Move,
    Scale,
    Rotate,
    Undo,
    Redo,
    AddCube,
    AddGround,
    Duplicate,
    Delete,
    Frame,
    FrameAll,
    NewScene,
    Save,
    Load,
    Play,
    VisualScript,
    QualityLow,
    QualityBalanced,
    QualityHigh,
}

impl StudioCommand {
    const ALL: [Self; 20] = [
        Self::Select,
        Self::Move,
        Self::Scale,
        Self::Rotate,
        Self::Undo,
        Self::Redo,
        Self::AddCube,
        Self::AddGround,
        Self::Duplicate,
        Self::Delete,
        Self::Frame,
        Self::FrameAll,
        Self::NewScene,
        Self::Save,
        Self::Load,
        Self::Play,
        Self::VisualScript,
        Self::QualityLow,
        Self::QualityBalanced,
        Self::QualityHigh,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Select => "Select tool",
            Self::Move => "Move tool",
            Self::Scale => "Scale tool",
            Self::Rotate => "Rotate tool",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::AddCube => "Add cube",
            Self::AddGround => "Add ground",
            Self::Duplicate => "Duplicate primary",
            Self::Delete => "Delete selected",
            Self::Frame => "Frame selection",
            Self::FrameAll => "Frame all objects",
            Self::NewScene => "New scene",
            Self::Save => "Save scene",
            Self::Load => "Load scene",
            Self::VisualScript => "Visual scripting / Edit object script",
            Self::Play => "Play / Stop",
            Self::QualityLow => "Render quality low",
            Self::QualityBalanced => "Render quality balanced",
            Self::QualityHigh => "Render quality high",
        }
    }

    fn matches(self, query: &str) -> bool {
        let label = self.label().to_lowercase();
        query.split_whitespace().all(|word| label.contains(&word.to_lowercase()))
    }
}

#[cfg(test)]
mod command_tests {
    use super::StudioCommand;

    #[test]
    fn search_matches_all_words_without_case_sensitivity() {
        assert!(StudioCommand::AddCube.matches("CUBE add"));
        assert!(StudioCommand::Frame.matches("frame select"));
        assert!(!StudioCommand::Save.matches("load"));
        assert!(StudioCommand::NewScene.matches("new scene"));
        assert!(StudioCommand::Delete.matches("delete selected"));
        assert!(StudioCommand::ALL.iter().all(|command| command.matches("")));
        assert!(StudioCommand::QualityHigh.matches("quality high"));
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum RenderResolution {
    Hd,
    FullHd,
}

impl RenderResolution {
    const ALL: [Self; 2] = [Self::Hd, Self::FullHd];

    fn label(self) -> &'static str {
        match self {
            Self::Hd => "1280 x 720 (HD)",
            Self::FullHd => "1920 x 1080 (Full HD)",
        }
    }

    fn size(self) -> [u32; 2] {
        match self {
            Self::Hd => [1280, 720],
            Self::FullHd => [1920, 1080],
        }
    }

    fn preferences_path() -> Option<std::path::PathBuf> {
        std::env::var_os("APPDATA")
            .map(|dir| std::path::PathBuf::from(dir).join("G-VISION").join("studio-resolution.txt"))
    }

    fn load() -> Self {
        let width = Self::preferences_path()
            .and_then(|path| read_editor_preference(&path))
            .and_then(|value| value.trim().parse::<u32>().ok());
        Self::ALL.into_iter().find(|preset| Some(preset.size()[0]) == width).unwrap_or(Self::FullHd)
    }

    fn save(self) -> std::io::Result<()> {
        let path = Self::preferences_path().ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(path, self.size()[0].to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScreenAttachmentBudget {
    Unlimited,
    MiB64,
    MiB128,
    MiB256,
    MiB512,
}

impl ScreenAttachmentBudget {
    const ALL: [Self; 5] = [Self::Unlimited, Self::MiB64, Self::MiB128, Self::MiB256, Self::MiB512];

    fn label(self) -> &'static str {
        match self {
            Self::Unlimited => "Unlimited",
            Self::MiB64 => "64 MiB",
            Self::MiB128 => "128 MiB",
            Self::MiB256 => "256 MiB",
            Self::MiB512 => "512 MiB",
        }
    }

    fn bytes(self) -> Option<u64> {
        match self {
            Self::Unlimited => None,
            Self::MiB64 => Some(64 * 1_048_576),
            Self::MiB128 => Some(128 * 1_048_576),
            Self::MiB256 => Some(256 * 1_048_576),
            Self::MiB512 => Some(512 * 1_048_576),
        }
    }

    fn preferences_path() -> Option<std::path::PathBuf> {
        std::env::var_os("APPDATA")
            .map(|dir| std::path::PathBuf::from(dir).join("G-VISION").join("studio-screen-budget.txt"))
    }

    fn load() -> Self {
        let mib = Self::preferences_path()
            .and_then(|path| read_editor_preference(&path))
            .and_then(|value| value.trim().parse::<u64>().ok());
        match mib {
            Some(64) => Self::MiB64,
            Some(128) => Self::MiB128,
            Some(256) => Self::MiB256,
            Some(512) => Self::MiB512,
            _ => Self::Unlimited,
        }
    }

    fn save(self) -> std::io::Result<()> {
        let path = Self::preferences_path().ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
        std::fs::create_dir_all(path.parent().unwrap())?;
        let mib = self.bytes().map_or(0, |bytes| bytes / 1_048_576);
        std::fs::write(path, mib.to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RendererPayloadBudget {
    Unlimited,
    MiB512,
    MiB1024,
    MiB2048,
    MiB4096,
}

impl RendererPayloadBudget {
    const ALL: [Self; 5] = [Self::Unlimited, Self::MiB512, Self::MiB1024, Self::MiB2048, Self::MiB4096];

    fn label(self) -> &'static str {
        match self {
            Self::Unlimited => "Unlimited",
            Self::MiB512 => "512 MiB",
            Self::MiB1024 => "1024 MiB",
            Self::MiB2048 => "2048 MiB",
            Self::MiB4096 => "4096 MiB",
        }
    }

    fn bytes(self) -> Option<u64> {
        match self {
            Self::Unlimited => None,
            Self::MiB512 => Some(512 * 1_048_576),
            Self::MiB1024 => Some(1024 * 1_048_576),
            Self::MiB2048 => Some(2048 * 1_048_576),
            Self::MiB4096 => Some(4096 * 1_048_576),
        }
    }

    fn preferences_path() -> Option<std::path::PathBuf> {
        std::env::var_os("APPDATA")
            .map(|dir| std::path::PathBuf::from(dir).join("G-VISION").join("studio-renderer-payload-budget.txt"))
    }

    fn load() -> Self {
        let mib = Self::preferences_path()
            .and_then(|path| read_editor_preference(&path))
            .and_then(|value| value.trim().parse::<u64>().ok());
        match mib {
            Some(512) => Self::MiB512,
            Some(1024) => Self::MiB1024,
            Some(2048) => Self::MiB2048,
            Some(4096) => Self::MiB4096,
            _ => Self::Unlimited,
        }
    }

    fn save(self) -> std::io::Result<()> {
        let path = Self::preferences_path().ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(path, self.bytes().map_or(0, |bytes| bytes / 1_048_576).to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct StudioQuality(gv_render_wgpu::RenderQuality);

impl StudioQuality {
    const ALL: [Self; 3] = [
        Self(gv_render_wgpu::RenderQuality::Low),
        Self(gv_render_wgpu::RenderQuality::Balanced),
        Self(gv_render_wgpu::RenderQuality::High),
    ];

    fn label(self) -> &'static str {
        match self.0 {
            gv_render_wgpu::RenderQuality::Low => "Low",
            gv_render_wgpu::RenderQuality::Balanced => "Balanced",
            gv_render_wgpu::RenderQuality::High => "High",
        }
    }

    fn path() -> Option<std::path::PathBuf> {
        std::env::var_os("APPDATA").map(|dir| std::path::PathBuf::from(dir).join("G-VISION").join("studio-quality.txt"))
    }

    fn load() -> Self {
        let label = Self::path().and_then(|path| read_editor_preference(&path));
        Self::ALL
            .into_iter()
            .find(|quality| label.as_deref().is_some_and(|s| s.trim() == quality.label()))
            .unwrap_or(Self(gv_render_wgpu::RenderQuality::default()))
    }

    fn save(self) -> std::io::Result<()> {
        let path = Self::path().ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(path, self.label())
    }
}

const DEFAULT_MATERIAL: [f32; 4] = [0.22, 0.48, 0.63, 0.];

#[derive(Clone, Copy, Debug, PartialEq)]
struct SunSettings {
    azimuth: f32,
    elevation: f32,
    intensity: f32,
    ambient: f32,
    shadow_bias: f32,
    shadow_radius: u32,
    exposure_ev: f32,
    tone_mapper: ToneMapper,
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
            tone_mapper: ToneMapper::Filmic,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PointSettings {
    enabled: bool,
    position: Vec3,
    color: Vec3,
    intensity: f32,
    radius: f32,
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

impl PointSettings {
    fn light(self) -> Option<PointLight> {
        self.enabled.then_some(PointLight {
            position: self.position,
            radiance: self.color * self.intensity,
            radius: self.radius,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SpotSettings {
    enabled: bool,
    position: Vec3,
    azimuth: f32,
    elevation: f32,
    color: Vec3,
    intensity: f32,
    range: f32,
    inner_angle: f32,
    outer_angle: f32,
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

impl SpotSettings {
    fn light(self) -> Option<SpotLight> {
        let azimuth = self.azimuth.to_radians();
        let elevation = self.elevation.to_radians();
        self.enabled.then_some(SpotLight {
            position: self.position,
            direction: Vec3::new(elevation.cos() * azimuth.cos(), elevation.sin(), elevation.cos() * azimuth.sin()),
            radiance: self.color * self.intensity,
            range: self.range,
            inner_angle: self.inner_angle.to_radians(),
            outer_angle: self.outer_angle.to_radians(),
        })
    }
}

#[derive(Clone)]
struct SceneDocument {
    objects: Vec<Object>,
    sun: SunSettings,
    point: PointSettings,
    spot: SpotSettings,
}

#[derive(Clone, Debug, PartialEq)]
struct Object {
    id: uuid::Uuid,
    parent: Option<uuid::Uuid>,
    name: String,
    position: Vec3,
    size: Vec3,
    rotation: Quat,
    mesh: Option<String>,
    material: [f32; 4],
    pbr_override: Option<[f32; 2]>,
    dynamic_body: bool,
    script: studio_script::Program,
    camera: Option<PlayCamera>,
}

impl Object {
    fn is_terrain(&self) -> bool {
        self.mesh.as_deref().is_some_and(|name| name.ends_with(".gvc"))
    }
}

fn starter_scene_objects() -> Vec<Object> {
    [
        Object {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Ground".into(),
            position: Vec3::new(0., -0.25, 0.),
            size: Vec3::new(24., 0.5, 24.),
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.28, 0.32, 0.27, 0.],
            pbr_override: None,
            dynamic_body: false,
            script: Default::default(),
            camera: None,
        },
        Object {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Cube".into(),
            position: Vec3::Y * 2.,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: DEFAULT_MATERIAL,
            pbr_override: None,
            dynamic_body: true,
            script: Default::default(),
            camera: None,
        },
    ]
    .into()
}

const HISTORY_MAX_ENTRIES: usize = 64;
const HISTORY_MAX_BYTES: usize = 64 * 1024 * 1024;

// Count allocated object and string storage. Allocator bookkeeping is excluded.
fn history_bytes(scene: &Vec<Object>) -> usize {
    scene.iter().fold(scene.capacity().saturating_mul(std::mem::size_of::<Object>()), |bytes, object| {
        bytes
            .saturating_add(object.script.history_bytes())
            .saturating_add(object.name.capacity())
            .saturating_add(object.mesh.as_ref().map_or(0, String::capacity))
    })
}

fn trim_history(undo: &mut Vec<Vec<Object>>, redo: &mut Vec<Vec<Object>>, max_entries: usize, max_bytes: usize) {
    let mut bytes = undo.iter().chain(redo.iter()).fold(0usize, |n, scene| n.saturating_add(history_bytes(scene)));
    while undo.len() + redo.len() > max_entries || bytes > max_bytes {
        let removed = if !undo.is_empty() {
            undo.remove(0)
        } else if !redo.is_empty() {
            redo.remove(0)
        } else {
            break;
        };
        bytes = bytes.saturating_sub(history_bytes(&removed));
    }
}

/// A perspective view anchored to the owning object's world position.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PlayCamera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    fov: f32,
}

impl PlayCamera {
    fn decode(value: &str) -> Option<Self> {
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

    fn eye(self, target: Vec3) -> Vec3 {
        target
            + self.distance
                * Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), self.yaw.cos() * self.pitch.cos())
    }
}

struct PlaySnapshot {
    camera: Option<usize>,
    objects: Vec<Object>,
    sun: SunSettings,
    point: PointSettings,
    spot: SpotSettings,
    selected_id: uuid::Uuid,
    extra_selection: std::collections::HashSet<uuid::Uuid>,
    focus: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

struct ProjectDialog {
    path: String,
    create: bool,
}

struct MigrationBackupDialog {
    candidates: Vec<std::path::PathBuf>,
    selected: Option<std::path::PathBuf>,
    validation: Option<(std::path::PathBuf, Result<(), String>)>,
}

enum PendingSceneChange {
    Load(std::path::PathBuf),
    New,
}

fn parse_interact_key(input: &str) -> Option<Key> {
    match input.strip_prefix("Interact ")? {
        "Space" => Some(Key::Space),
        "E" => Some(Key::E),
        "F" => Some(Key::F),
        "Q" => Some(Key::Q),
        "R" => Some(Key::R),
        _ => None,
    }
}

fn load_project_interact_key(root: &std::path::Path) -> Key {
    std::fs::read_to_string(root.join(".gvision-input"))
        .ok()
        .and_then(|value| parse_interact_key(value.trim()))
        .unwrap_or(Key::Space)
}

fn load_project_recovery(root: &std::path::Path) -> Option<SceneDocument> {
    let directory = studio_recovery::directory(Some(root)).ok()?;
    let text = studio_recovery::latest(&directory, |text| decode_scene_document(text).is_ok())?;
    decode_scene_document(&text).ok()
}

fn normalize_project_path(input: &str) -> &str {
    input.trim().trim_matches('"').trim()
}

struct Studio {
    project: Option<std::path::PathBuf>,
    project_dialog: Option<ProjectDialog>,
    migration_backup_dialog: Option<MigrationBackupDialog>,
    pending_migration_restore: Option<std::path::PathBuf>,
    pending_scene_change: Option<PendingSceneChange>,
    saved_scene: Option<SceneDocument>,
    pending_recovery: Option<SceneDocument>,
    last_recovery_checkpoint: std::time::Instant,
    cached_scene_dirty: bool,
    last_scene_dirty_check: std::time::Instant,
    palette_open: bool,
    palette_query: String,
    palette_command: Option<StudioCommand>,
    animation_preview: studio_animation::AnimationPreview,
    #[cfg(all(windows, feature = "audio"))]
    audio_preview: studio_audio::AudioPreview,
    camera_recording: Option<camera_recording::CameraRecording>,
    objects: Vec<Object>,
    material_clipboard: Option<([f32; 4], Option<[f32; 2]>)>,
    extra_selection: std::collections::HashSet<uuid::Uuid>,
    pointer_edit_recorded: bool,
    undo: Vec<Vec<Object>>,
    redo: Vec<Vec<Object>>,
    selected: usize,
    tool: Tool,
    active_axis: Option<usize>,
    snap_enabled: bool,
    snap_remainder: f32,
    grid_step: f32,
    marquee_start: Option<Pos2>,
    marquee_additive: bool,
    render_resolution: RenderResolution,
    render_quality: StudioQuality,
    screen_attachment_budget: ScreenAttachmentBudget,
    renderer_payload_budget: RendererPayloadBudget,
    gpu: Option<studio_gpu::GpuViewport>,
    gpu_state: Option<egui_wgpu::RenderState>,
    gpu_failed: bool,
    assets_open: bool,
    asset_index: studio_mesh::AssetIndex,
    asset_validation: Option<Vec<String>>,
    asset_name: String,
    asset_filter: String,
    asset_import_path: String,
    meshes: studio_mesh::MeshLibrary,
    transform_scratch: TransformScratch,
    viewport_bounds: Vec<Transform>,
    viewport_faces: Vec<(f32, usize, usize, [Pos2; 4])>,
    viewport_boxes: Vec<gv_render_wgpu::BoxInstance>,
    pose_positions: Vec<Vec3>,
    pose_rotations: Vec<Quat>,
    terrain_brush: Option<studio_terrain::TerrainBrush>,
    #[cfg(feature = "native")]
    terrain_route: Option<(uuid::Uuid, Vec<[f32; 3]>)>,
    #[cfg(feature = "native")]
    route_endpoints: [glam::UVec2; 2],
    uploaded_mesh_revision: Option<u64>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    sun: SunSettings,
    point: PointSettings,
    spot: SpotSettings,
    focus: Vec3,
    frame_selection: bool,
    frame_all: bool,
    smoke: bool,
    script_open: bool,
    scripts: studio_script::Playback,
    #[cfg(not(feature = "native"))]
    contact_pairs: Vec<(usize, usize)>,
    interact_key: Key,
    playing: bool,
    snapshot: Option<PlaySnapshot>,
    paused: bool,
    step_requested: bool,
    status: String,
    last: std::time::Instant,
    #[cfg(feature = "native")]
    physics: Option<(gv_jolt::Physics, Vec<gv_jolt::RigidBody>)>,
    clock: gv_core::FixedClock,
    #[cfg(not(feature = "native"))]
    box_physics: Option<gv_physics::box_world::BoxWorld>,
}

impl Studio {
    fn restore_edit(&mut self, redo: bool) -> bool {
        if self.playing {
            return false;
        }
        let (source, dest) = if redo { (&mut self.redo, &mut self.undo) } else { (&mut self.undo, &mut self.redo) };
        let Some(scene) = source.pop() else {
            return false;
        };
        dest.push(std::mem::replace(&mut self.objects, scene));
        trim_history(&mut self.undo, &mut self.redo, HISTORY_MAX_ENTRIES, HISTORY_MAX_BYTES);
        self.selected = self.selected.min(self.objects.len() - 1);
        self.extra_selection.clear();
        self.asset_validation = None;
        true
    }

    fn record_edit(&mut self, before: Vec<Object>, pointer_down: bool) {
        if self.playing || self.objects == before {
            return;
        }
        self.asset_validation = None;
        if !pointer_down || !self.pointer_edit_recorded {
            self.undo.push(before);
            self.pointer_edit_recorded = pointer_down;
        }
        self.redo.clear();
        trim_history(&mut self.undo, &mut self.redo, HISTORY_MAX_ENTRIES, HISTORY_MAX_BYTES);
    }

    fn attach_play_camera(&mut self) {
        for object in &mut self.objects {
            object.camera = None;
        }
        self.objects[self.selected].camera = Some(PlayCamera {
            yaw: self.yaw.sin().atan2(self.yaw.cos()),
            pitch: self.pitch,
            distance: self.distance.clamp(0.1, 5000.),
            fov: 60.,
        });
    }

    fn active_camera(&self) -> Option<(PlayCamera, Vec3)> {
        let index = self.snapshot.as_ref()?.camera?;
        Some((self.objects.get(index)?.camera?, self.transform_scratch.output.get(index)?.position))
    }

    fn toggle_play(&mut self) {
        if self.playing {
            #[cfg(feature = "native")]
            {
                self.physics = None;
            }
            #[cfg(not(feature = "native"))]
            {
                self.box_physics = None;
            }
            if let Some(snapshot) = self.snapshot.take() {
                self.objects = snapshot.objects;
                self.sun = snapshot.sun;
                self.point = snapshot.point;
                self.spot = snapshot.spot;
                self.selected = self.objects.iter().position(|object| object.id == snapshot.selected_id).unwrap_or(0);
                self.extra_selection = snapshot.extra_selection;
                self.focus = snapshot.focus;
                self.yaw = snapshot.yaw;
                self.pitch = snapshot.pitch;
                self.distance = snapshot.distance;
            }
            self.scripts = Default::default();
            self.playing = false;
            self.paused = false;
            self.step_requested = false;
            self.status = "Stopped play session".into();
        } else {
            let scripts = match studio_script::Playback::prepare(&self.objects) {
                Ok(scripts) => scripts,
                Err(message) => {
                    self.status = message;
                    return;
                }
            };
            #[cfg(not(feature = "native"))]
            {
                self.box_physics = scene_box_world(&self.objects, &self.meshes);
                if self.box_physics.is_none() {
                    self.status = "Invalid primitive physics geometry".into();
                    return;
                }
            }
            #[cfg(feature = "native")]
            {
                let world = gv_jolt::Physics::new().and_then(|mut physics| {
                    if !self.objects.iter().any(Object::is_terrain) {
                        physics.add_box(Vec3::new(0., -1., 0.), Vec3::new(100., 1., 100.), false)?;
                    }
                    let transforms = world_transforms(&self.objects)?;
                    let bodies = transforms
                        .into_iter()
                        .zip(&self.objects)
                        .map(|(t, object)| {
                            if let Some(name) = &object.mesh {
                                let mesh = self.meshes.get(name)?;
                                let vertices: Vec<_> = mesh.vertices.iter().map(|v| v.position * t.scale).collect();
                                physics.add_static_mesh(t.position, t.rotation, &vertices, &mesh.indices)
                            } else {
                                physics.add_rotated_box(t.position, t.scale * 0.5, t.rotation, object.dynamic_body)
                            }
                        })
                        .collect::<Option<Vec<_>>>()?;
                    Some((physics, bodies))
                });
                if world.is_none() {
                    self.status = "Could not create physics world".into();
                    return;
                }
                self.physics = world;
            }
            self.clock = gv_core::FixedClock::new(std::time::Duration::from_nanos(7_812_500), 8);
            self.snapshot = Some(PlaySnapshot {
                camera: self.objects.iter().position(|o| o.camera.is_some()),
                objects: self.objects.clone(),
                sun: self.sun,
                point: self.point,
                spot: self.spot,
                selected_id: self.objects[self.selected].id,
                extra_selection: self.extra_selection.clone(),
                focus: self.focus,
                yaw: self.yaw,
                pitch: self.pitch,
                distance: self.distance,
            });
            self.scripts = scripts;
            self.active_axis = None;
            self.marquee_start = None;
            self.playing = true;
            self.paused = false;
            self.step_requested = false;
            self.status = "Playing scene".into();
        }
    }

    fn advance_play(&mut self, dt: f32) {
        let node_step_requested = self.scripts.take_node_step_request();
        if self.playing && (!self.paused || self.step_requested || node_step_requested) {
            let delta = if self.step_requested || node_step_requested {
                self.clock.state().fixed_delta
            } else {
                std::time::Duration::from_secs_f32(dt)
            };
            self.step_requested = false;
            let frame = self.clock.advance(delta);
            #[cfg(feature = "native")]
            if let Some((physics, bodies)) = &mut self.physics {
                for _ in 0..frame.fixed_steps {
                    match self.scripts.tick_debug(&mut self.objects, frame.fixed_delta, |_, _| false) {
                        studio_script::TickResult::PausedAt { object, node } => {
                            self.paused = true;
                            self.status =
                                format!("Paused at script node #{node} on object {}", self.objects[object].name);
                            break;
                        }
                        studio_script::TickResult::Failed => {
                            self.paused = true;
                            self.status = "Script or physics step failed. Stop to restore the authored scene.".into();
                            break;
                        }
                        studio_script::TickResult::Complete if physics.step(128) => {}
                        studio_script::TickResult::Complete => {
                            self.paused = true;
                            self.status = "Script or physics step failed. Stop to restore the authored scene.".into();
                            break;
                        }
                    }
                }
                self.pose_positions.clear();
                self.pose_rotations.clear();
                if self.pose_positions.try_reserve(bodies.len()).is_err()
                    || self.pose_rotations.try_reserve(bodies.len()).is_err()
                {
                    self.status = "Physics pose buffer allocation failed".into();
                } else {
                    let mut valid = true;
                    for body in bodies.iter() {
                        let (Some(position), Some(rotation)) = (physics.position(*body), physics.rotation(*body))
                        else {
                            valid = false;
                            break;
                        };
                        self.pose_positions.push(position);
                        self.pose_rotations.push(rotation);
                    }
                    if valid {
                        set_world_poses(&mut self.objects, &self.pose_positions, &self.pose_rotations);
                    }
                }
            }
            #[cfg(not(feature = "native"))]
            if let Some(physics) = &mut self.box_physics {
                for _ in 0..frame.fixed_steps {
                    match self.scripts.tick_debug(&mut self.objects, frame.fixed_delta, |index, value| {
                        physics.apply_impulse(index, value)
                    }) {
                        studio_script::TickResult::PausedAt { object, node } => {
                            self.paused = true;
                            self.status =
                                format!("Paused at script node #{node} on object {}", self.objects[object].name);
                            break;
                        }
                        studio_script::TickResult::Failed => {
                            self.paused = true;
                            self.status =
                                "Script, physics, or contact processing failed. Stop to restore the authored scene."
                                    .into();
                            break;
                        }
                        studio_script::TickResult::Complete => {
                            if !physics.step(frame.fixed_delta.as_secs_f32())
                                || !physics.contact_pairs(&mut self.contact_pairs)
                                || !self.scripts.queue_contacts(&self.contact_pairs)
                            {
                                self.paused = true;
                                self.status = "Script, physics, or contact processing failed. Stop to restore the authored scene.".into();
                                break;
                            }
                        }
                    }
                }
                if let Some(transforms) = world_transforms(&self.objects) {
                    let bodies = physics.bodies();
                    self.pose_positions.clear();
                    self.pose_rotations.clear();
                    if bodies.len() != transforms.len() {
                        self.status = "Physics body count does not match the scene".into();
                    } else if self.pose_positions.try_reserve(bodies.len()).is_err()
                        || self.pose_rotations.try_reserve(transforms.len()).is_err()
                    {
                        self.status = "Physics pose buffer allocation failed".into();
                    } else {
                        self.pose_positions.extend(bodies.iter().map(|body| body.position));
                        self.pose_rotations.extend(transforms.iter().map(|transform| transform.rotation));
                        set_world_poses(&mut self.objects, &self.pose_positions, &self.pose_rotations);
                    }
                }
            }
        }
    }

    fn shortcuts_available(&self, ctx: &Context) -> bool {
        !ctx.egui_wants_keyboard_input()
            && self.project_dialog.is_none()
            && self.pending_scene_change.is_none()
            && self.terrain_brush.is_none()
            && !self.palette_open
    }

    fn project_input_path(&self) -> std::path::PathBuf {
        self.project.as_deref().map_or_else(|| ".gvision-input".into(), |root| root.join(".gvision-input"))
    }

    fn set_interact_key(&mut self, key: Key) {
        self.interact_key = key;
        let value = match key {
            Key::E => "E",
            Key::F => "F",
            Key::Q => "Q",
            Key::R => "R",
            _ => "Space",
        };
        self.status = match std::fs::write(self.project_input_path(), format!("Interact {value}\n")) {
            Ok(()) => format!("Interact bound to {value}"),
            Err(error) => format!("Binding changed for this session, could not save it: {error}"),
        };
    }

    fn import_mesh_file(&mut self, path: &std::path::Path) -> Result<String, String> {
        let name = studio_mesh::import_file_for_project(path, self.project.as_deref())?;
        self.asset_index.refresh();
        self.meshes.invalidate(&name);
        self.asset_validation = None;
        Ok(name)
    }

    fn reimport_mesh_file(&mut self, path: &std::path::Path) -> Result<String, String> {
        let name = studio_mesh::reimport_file_for_project(path, self.project.as_deref())?;
        self.asset_index.refresh();
        self.meshes.invalidate(&name);
        self.asset_validation = None;
        Ok(name)
    }

    fn repair_mesh_references(&mut self, missing: &str, replacement: &str) -> Result<usize, String> {
        if self.playing {
            return Err("Stop Play before repairing project assets".into());
        }
        if !valid_mesh_name(replacement) || !self.asset_index.meshes().iter().any(|entry| entry.name == replacement) {
            return Err("Choose a mesh from this project's asset library".into());
        }
        let before = self.objects.clone();
        let mut repaired = 0;
        for object in &mut self.objects {
            if object.mesh.as_deref() == Some(missing) {
                object.mesh = Some(replacement.to_owned());
                repaired += 1;
            }
        }
        if repaired == 0 {
            return Err("The missing reference no longer appears in the scene".into());
        }
        self.record_edit(before, false);
        self.meshes.invalidate(missing);
        self.meshes.invalidate(replacement);
        self.meshes.refresh();
        self.asset_validation = Some(self.asset_index.export_asset_preflight(&self.objects));
        Ok(repaired)
    }

    fn bind_project_asset_libraries(&mut self, root: std::path::PathBuf) {
        self.meshes = studio_mesh::MeshLibrary::default();
        self.meshes.set_project_root(Some(root.clone()));
        self.asset_index = studio_mesh::AssetIndex::for_project(root);
        self.asset_validation = None;
    }

    fn scene_document(&self) -> SceneDocument {
        SceneDocument { objects: self.objects.clone(), sun: self.sun, point: self.point, spot: self.spot }
    }

    fn scene_is_dirty(&self) -> bool {
        let (objects, sun, point, spot) =
            self.snapshot.as_ref().map_or((self.objects.as_slice(), self.sun, self.point, self.spot), |snapshot| {
                (snapshot.objects.as_slice(), snapshot.sun, snapshot.point, snapshot.spot)
            });
        self.saved_scene.as_ref().is_some_and(|saved| {
            saved.objects != objects || saved.sun != sun || saved.point != point || saved.spot != spot
        })
    }

    fn project_scene_path(&self) -> std::path::PathBuf {
        self.project.as_deref().map(studio_project::scene_path).unwrap_or_else(|| "studio-scene.gvscene".into())
    }

    fn has_unsaved_scene_changes(&self) -> bool {
        self.cached_scene_dirty || self.scene_is_dirty()
    }

    fn request_migration_restore(&mut self, backup_path: std::path::PathBuf) {
        stage_migration_restore(&mut self.pending_migration_restore, backup_path);
    }

    fn open_migration_backup_dialog(&mut self) {
        if self.playing {
            self.status = "Stop Play before restoring a scene backup".into();
            return;
        }
        match migration_backup_candidates(&self.project_scene_path()) {
            Ok(candidates) => {
                let selected = candidates.first().cloned();
                self.migration_backup_dialog = Some(MigrationBackupDialog { candidates, selected, validation: None });
            }
            Err(error) => self.status = format!("Could not scan scene backups: {error}"),
        }
    }

    fn migration_backup_dialog(&mut self, ctx: &Context) {
        let Some(mut dialog) = self.migration_backup_dialog.take() else { return };
        let mut open = true;
        let mut close_requested = false;
        let mut validate = false;
        let mut restore = false;
        Window::new("Pre-migration scene backups").open(&mut open).collapsible(false).resizable(false).show(
            ctx,
            |ui| {
                ui.label("Choose a backup created before a scene format upgrade.");
                if dialog.candidates.is_empty() {
                    ui.label("No pre-migration backups were found for the current scene.");
                } else {
                    let selected_name = dialog
                        .selected
                        .as_ref()
                        .and_then(|path| path.file_name())
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Select backup".into());
                    ComboBox::from_id_salt("migration-backup-selection").selected_text(selected_name).show_ui(
                        ui,
                        |ui| {
                            for candidate in &dialog.candidates {
                                let label = candidate
                                    .file_name()
                                    .map(|name| name.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| candidate.display().to_string());
                                if ui.selectable_label(dialog.selected.as_ref() == Some(candidate), label).clicked() {
                                    dialog.selected = Some(candidate.clone());
                                    dialog.validation = None;
                                }
                            }
                        },
                    );
                    let selected_is_valid = dialog.selected.as_ref().is_some_and(|selected| {
                        dialog
                            .validation
                            .as_ref()
                            .is_some_and(|(validated, result)| validated == selected && result.is_ok())
                    });
                    ui.horizontal(|ui| {
                        validate = ui.button("Validate selected backup").clicked();
                        restore = ui.add_enabled(selected_is_valid, Button::new("Restore…")).clicked();
                    });
                    if let Some((validated, result)) = &dialog.validation {
                        if dialog.selected.as_ref() == Some(validated) {
                            match result {
                                Ok(()) => ui
                                    .colored_label(
                                        Color32::GREEN,
                                        "Backup is valid; Studio will validate it again before restoring.",
                                    )
                                    .on_hover_text(validated.display().to_string()),
                                Err(error) => ui.colored_label(
                                    Color32::YELLOW,
                                    format!("Backup is corrupted or unsupported: {error}"),
                                ),
                            };
                        }
                    }
                }
                if ui.button("Close").clicked() {
                    close_requested = true;
                }
            },
        );
        if close_requested {
            open = false;
        }
        if validate {
            if let Some(selected) = dialog.selected.as_ref() {
                let result = load_scene_at(selected).map(|_| ()).map_err(|error| error.to_string());
                dialog.validation = Some((selected.clone(), result));
            }
        }
        if restore {
            if let Some((selected, Ok(()))) = dialog.validation {
                if Some(selected.clone()) == dialog.selected {
                    self.request_migration_restore(selected);
                }
            }
        } else if open {
            self.migration_backup_dialog = Some(dialog);
        }
    }

    fn migration_restore_dialog(&mut self, ctx: &Context) {
        let Some(backup_path) = self.pending_migration_restore.take() else { return };
        if self.playing {
            self.status = "Stop Play before restoring a scene backup".into();
            return;
        }
        let dirty = self.has_unsaved_scene_changes();
        let mut open = true;
        let mut close_requested = false;
        let mut restore = false;
        Window::new("Restore pre-migration backup").open(&mut open).collapsible(false).resizable(false).show(
            ctx,
            |ui| {
                ui.label(backup_path.file_name().unwrap_or_default().to_string_lossy());
                if dirty {
                    ui.colored_label(Color32::YELLOW, "Restoring will discard the current scene's unsaved changes.");
                } else {
                    ui.label("The current saved scene will be replaced by this backup.");
                }
                ui.label("Studio validates the backup again before atomically replacing the scene file.");
                restore =
                    ui.button(if dirty { "Discard changes and restore backup" } else { "Restore backup" }).clicked();
                if ui.button("Cancel").clicked() {
                    close_requested = true;
                }
            },
        );
        if close_requested {
            open = false;
        }
        if restore {
            let scene_path = self.project_scene_path();
            match restore_scene_backup_at(&backup_path, &scene_path) {
                Ok(scene) => {
                    self.install_scene_document(&scene_path, scene);
                    self.status = format!("Restored scene backup {}", backup_path.display());
                }
                Err(error) => self.status = format!("Could not restore scene backup: {error}"),
            }
        } else if open {
            self.pending_migration_restore = Some(backup_path);
        }
    }

    fn install_scene_document(&mut self, path: &std::path::Path, scene: SceneDocument) {
        let checkpoint_cleanup = if path == self.project_scene_path() {
            studio_recovery::clear(&self.recovery_directory()).err()
        } else {
            None
        };
        self.objects = scene.objects;
        self.sun = scene.sun;
        self.point = scene.point;
        self.spot = scene.spot;
        if path == self.project_scene_path() {
            self.saved_scene = Some(self.scene_document());
            self.pending_recovery = None;
        }
        self.selected = 0;
        self.extra_selection.clear();
        self.undo.clear();
        self.redo.clear();
        self.active_axis = None;
        self.marquee_start = None;
        self.snap_remainder = 0.;
        self.meshes.refresh();
        self.uploaded_mesh_revision = None;
        self.frame_selection = true;
        self.frame_all = true;
        self.cached_scene_dirty = self.scene_is_dirty();
        #[cfg(feature = "native")]
        {
            self.terrain_route = None;
            self.route_endpoints = [glam::UVec2::splat(2), glam::UVec2::splat(29)];
        }
        self.status = checkpoint_cleanup.map_or_else(
            || format!("Loaded {}", path.display()),
            |error| format!("Loaded {}; could not clear recovery checkpoint: {error}", path.display()),
        );
    }

    fn load_scene_from(&mut self, path: &std::path::Path) {
        match load_scene_at(path) {
            Ok(scene) => self.install_scene_document(path, scene),
            Err(error) => self.status = format!("Could not load scene: {error}"),
        }
    }

    fn request_scene_load(&mut self, path: std::path::PathBuf) {
        if self.terrain_brush.is_some() {
            self.status = "Close the terrain brush before loading a scene".into();
        } else if self.scene_is_dirty() {
            self.pending_scene_change = Some(PendingSceneChange::Load(path));
        } else {
            self.load_scene_from(&path);
        }
    }

    fn request_new_scene(&mut self) {
        if self.terrain_brush.is_some() {
            self.status = "Close the terrain brush before creating a scene".into();
        } else if self.scene_is_dirty() {
            self.pending_scene_change = Some(PendingSceneChange::New);
        } else {
            self.create_starter_scene();
        }
    }

    fn create_starter_scene(&mut self) {
        self.objects = starter_scene_objects();
        self.sun = SunSettings::default();
        self.point = PointSettings::default();
        self.spot = SpotSettings::default();
        self.selected = 1;
        self.extra_selection.clear();
        self.undo.clear();
        self.redo.clear();
        self.meshes.refresh();
        self.uploaded_mesh_revision = None;
        #[cfg(feature = "native")]
        {
            self.terrain_route = None;
            self.route_endpoints = [glam::UVec2::splat(2), glam::UVec2::splat(29)];
        }
        self.frame_selection = true;
        self.frame_all = true;
        self.cached_scene_dirty = true;
        self.status = "New scene created · Save to keep it".into();
    }

    fn scene_load_dialog(&mut self, ctx: &Context) {
        let Some(change) = self.pending_scene_change.take() else { return };
        if self.playing {
            return;
        }
        let description = match &change {
            PendingSceneChange::Load(path) => format!("Load {}?", path.display()),
            PendingSceneChange::New => "Create a new starter scene?".into(),
        };
        let mut discard = false;
        let mut cancel = false;
        Window::new(if matches!(&change, PendingSceneChange::New) {
            "Discard scene changes?"
        } else {
            "Load another scene?"
        })
        .collapsible(false)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label("The current scene has unsaved changes.");
            ui.label(description);
            ui.horizontal(|ui| {
                discard = ui
                    .button(if matches!(&change, PendingSceneChange::New) {
                        "Discard changes and create"
                    } else {
                        "Discard changes and load"
                    })
                    .clicked();
                cancel = ui.button("Cancel").clicked();
            });
        });
        if discard {
            match change {
                PendingSceneChange::Load(path) => self.load_scene_from(&path),
                PendingSceneChange::New => self.create_starter_scene(),
            }
        } else if !cancel {
            self.pending_scene_change = Some(change);
        }
    }

    fn activate_project(&mut self, root: std::path::PathBuf, scene: SceneDocument) -> Result<(), String> {
        let recovered = load_project_recovery(&root);
        std::env::set_current_dir(&root).map_err(|error| error.to_string())?;
        self.project = Some(root);
        self.interact_key = load_project_interact_key(self.project.as_deref().expect("project just assigned"));
        self.objects = scene.objects;
        self.sun = scene.sun;
        self.point = scene.point;
        self.spot = scene.spot;
        self.saved_scene = Some(self.scene_document());
        self.pending_recovery = recovered;
        self.last_recovery_checkpoint = std::time::Instant::now();
        self.cached_scene_dirty = false;
        self.selected = 0;
        self.extra_selection.clear();
        self.undo.clear();
        self.redo.clear();
        self.material_clipboard = None;
        if let Some(recording) = self.camera_recording.take() {
            self.status = match recording.finish() {
                Ok(path) => format!("Camera recording saved to {}", path.display()),
                Err(error) => format!("Camera recording failed: {error}"),
            };
        }
        self.palette_query.clear();
        self.palette_command = None;
        self.bind_project_asset_libraries(self.project.clone().expect("project just assigned"));
        self.pending_scene_change = None;
        self.asset_name.clear();
        self.asset_filter.clear();
        self.assets_open = false;
        self.terrain_brush = None;
        self.animation_preview = studio_animation::AnimationPreview::default();
        #[cfg(all(windows, feature = "audio"))]
        {
            self.audio_preview = studio_audio::AudioPreview::default();
        }
        #[cfg(feature = "native")]
        {
            self.terrain_route = None;
            self.route_endpoints = [glam::UVec2::splat(2), glam::UVec2::splat(29)];
        }
        self.gpu = None;
        self.gpu_failed = false;
        self.uploaded_mesh_revision = None;
        self.frame_selection = true;
        self.frame_all = true;
        self.status = if self.pending_recovery.is_some() {
            "A valid recovery checkpoint is available".into()
        } else {
            "Project opened".into()
        };
        Ok(())
    }

    fn recovery_directory(&self) -> std::path::PathBuf {
        studio_recovery::directory(self.project.as_deref()).unwrap_or_else(|_| ".gvision/recovery".into())
    }

    fn checkpoint_recovery(&mut self, now: std::time::Instant) {
        if self.project.is_none()
            || self.playing
            || !self.scene_is_dirty()
            || now.duration_since(self.last_recovery_checkpoint).as_secs() < 5
        {
            return;
        }
        let data = encode_scene_document(&self.objects, self.sun, self.point, self.spot);
        self.status = match studio_recovery::save(&self.recovery_directory(), &data) {
            Ok(()) => "Recovery checkpoint saved".into(),
            Err(error) => format!("Could not save recovery checkpoint: {error}"),
        };
        self.last_recovery_checkpoint = now;
    }

    fn apply_recovery(&mut self, scene: SceneDocument) {
        self.objects = scene.objects;
        self.sun = scene.sun;
        self.point = scene.point;
        self.spot = scene.spot;
        self.selected = 0;
        self.extra_selection.clear();
        self.undo.clear();
        self.redo.clear();
        self.meshes.refresh();
        self.uploaded_mesh_revision = None;
        self.frame_selection = true;
        self.frame_all = true;
        self.cached_scene_dirty = true;
        self.pending_recovery = None;
        self.status = "Recovered scene as unsaved work".into();
    }

    fn recovery_dialog(&mut self, ctx: &Context) {
        let Some(scene) = self.pending_recovery.take() else { return };
        let mut recover = false;
        let mut discard = false;
        Window::new("Recover unsaved scene").collapsible(false).resizable(false).show(ctx, |ui| {
            ui.label("A valid scene checkpoint was found from an earlier Studio session.");
            ui.label("Recover it as unsaved work, or discard the checkpoint and open the saved scene.");
            ui.horizontal(|ui| {
                recover = ui.button("Recover changes").clicked();
                discard = ui.button("Discard recovery").clicked();
            });
        });
        if recover {
            self.apply_recovery(scene);
        } else if discard {
            self.status = match studio_recovery::clear(&self.recovery_directory()) {
                Ok(()) => "Recovery checkpoint discarded".into(),
                Err(error) => format!("Could not discard recovery checkpoint: {error}"),
            };
        } else {
            self.pending_recovery = Some(scene);
        }
    }

    fn project_dialog(&mut self, ctx: &Context) {
        let Some(mut dialog) = self.project_dialog.take() else { return };
        let mut submit = false;
        let mut close = false;
        Window::new(if dialog.create { "New project" } else { "Open project" })
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label("Project folder");
                let path_hint = if cfg!(windows) { "C:\\Games\\MyProject" } else { "path/to/MyProject" };
                let path = ui.add(TextEdit::singleline(&mut dialog.path).desired_width(360.).hint_text(path_hint));
                if dialog.path.is_empty() {
                    path.request_focus();
                }
                if path.lost_focus() && ui.input(|input| input.key_pressed(Key::Enter)) {
                    submit = true;
                }
                ui.horizontal(|ui| {
                    submit |= ui.button(if dialog.create { "Create" } else { "Open" }).clicked();
                    close = ui.button("Cancel").clicked();
                });
            });
        close |= ctx.input(|input| input.key_pressed(Key::Escape));
        if submit {
            if self.terrain_brush.is_some() {
                self.status = "Close the terrain brush before switching projects".into();
                self.project_dialog = Some(dialog);
                return;
            }
            if self.scene_is_dirty() {
                self.status = "Save the current scene before switching projects".into();
                self.project_dialog = Some(dialog);
                return;
            }
            let path = std::path::Path::new(normalize_project_path(&dialog.path));
            let result = if dialog.create {
                let scene = encode_scene_document(
                    &starter_scene_objects(),
                    SunSettings::default(),
                    PointSettings::default(),
                    SpotSettings::default(),
                );
                studio_project::create(path, &scene)
            } else {
                studio_project::open(path)
            }
            .and_then(|root| {
                let scene = load_scene_at(&studio_project::scene_path(&root)).map_err(|error| error.to_string())?;
                Ok((root, scene))
            });
            match result {
                Ok((root, scene)) => {
                    if let Err(error) = self.activate_project(root, scene) {
                        self.status = error.to_string();
                        self.project_dialog = Some(dialog);
                    }
                }
                Err(error) => {
                    self.status = error;
                    self.project_dialog = Some(dialog);
                }
            }
        } else if !close {
            self.project_dialog = Some(dialog);
        }
    }

    fn apply_quality(&mut self, quality: StudioQuality) {
        self.render_quality = quality;
        self.status = match quality.save() {
            Ok(()) => format!("Render quality set to {}", quality.label()),
            Err(error) => format!("Quality applied, preferences could not be saved: {error}"),
        };
    }

    fn apply_screen_attachment_budget(&mut self, budget: ScreenAttachmentBudget) {
        if let Some(gpu) = &mut self.gpu {
            if let Err(error) = gpu.set_screen_attachment_budget(budget.bytes()) {
                self.status = format!("Screen attachment budget was not applied: {error}");
                return;
            }
        }
        self.screen_attachment_budget = budget;
        self.status = match budget.save() {
            Ok(()) => format!("Screen attachment budget set to {}", budget.label()),
            Err(error) => format!("Budget applied, preferences could not be saved: {error}"),
        };
    }

    fn apply_renderer_payload_budget(&mut self, budget: RendererPayloadBudget) {
        if let Some(gpu) = &mut self.gpu {
            if let Err(error) = gpu.set_renderer_gpu_payload_budget(budget.bytes()) {
                self.status = format!("Renderer payload budget was not applied: {error}");
                return;
            }
        }
        self.renderer_payload_budget = budget;
        self.status = match budget.save() {
            Ok(()) => format!("Renderer payload budget set to {}", budget.label()),
            Err(error) => format!("Budget applied, preferences could not be saved: {error}"),
        };
    }

    fn command_enabled(&self, command: StudioCommand) -> bool {
        use StudioCommand::*;
        match command {
            Undo => !self.playing && !self.undo.is_empty(),
            Redo => !self.playing && !self.redo.is_empty(),
            AddCube | AddGround | Duplicate => !self.playing && self.objects.len() < 4096,
            Delete => !self.playing && self.objects.len() > self.extra_selection.len() + 1,
            Save | Load | Select | Move | Scale | Rotate => !self.playing,
            NewScene => !self.playing,
            Frame => !self.playing,
            FrameAll => !self.playing,
            Play | VisualScript | QualityLow | QualityBalanced | QualityHigh => true,
        }
    }

    fn command_palette(&mut self, ctx: &Context) {
        if !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::P)) {
            self.palette_open = !self.palette_open;
            self.palette_query.clear();
        }
        if !self.palette_open {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
            self.palette_open = false;
            return;
        }
        let mut chosen = None;
        let mut focus = self.palette_query.is_empty();
        Window::new("Command palette").collapsible(false).resizable(false).anchor(Align2::CENTER_TOP, [0., 70.]).show(
            ctx,
            |ui| {
                let response = ui.add(
                    TextEdit::singleline(&mut self.palette_query).hint_text("Search commands").desired_width(320.),
                );
                if focus {
                    response.request_focus();
                    focus = false;
                }
                let enter = ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
                for command in StudioCommand::ALL {
                    if !command.matches(&self.palette_query) {
                        continue;
                    }
                    let enabled = self.command_enabled(command);
                    if enabled && enter && chosen.is_none() {
                        chosen = Some(command);
                    }
                    if ui.add_enabled(enabled, Button::new(command.label())).clicked() {
                        chosen = Some(command);
                    }
                }
            },
        );
        if let Some(command) = chosen {
            self.palette_open = false;
            match command {
                StudioCommand::VisualScript => self.script_open = true,
                StudioCommand::Select => self.tool = Tool::Select,
                StudioCommand::Move => self.tool = Tool::Move,
                StudioCommand::Scale => self.tool = Tool::Scale,
                StudioCommand::Rotate => self.tool = Tool::Rotate,
                StudioCommand::QualityLow => self.apply_quality(StudioQuality::ALL[0]),
                StudioCommand::QualityBalanced => self.apply_quality(StudioQuality::ALL[1]),
                StudioCommand::QualityHigh => self.apply_quality(StudioQuality::ALL[2]),
                _ => self.palette_command = Some(command),
            }
        }
    }

    fn take_palette_command(&mut self, command: StudioCommand) -> bool {
        if self.palette_command == Some(command) {
            self.palette_command = None;
            true
        } else {
            false
        }
    }

    fn toggle_camera_recording(&mut self) {
        if let Some(recording) = self.camera_recording.take() {
            self.status = match recording.finish() {
                Ok(path) => format!("Camera recording saved to {}", path.display()),
                Err(error) => format!("Camera recording failed: {error}"),
            };
        } else {
            let path =
                std::env::current_dir().map(|dir| dir.join(format!("camera-recording-{}.csv", uuid::Uuid::new_v4())));
            match path.and_then(|path| camera_recording::CameraRecording::start(&path)) {
                Ok(recording) => {
                    self.camera_recording = Some(recording);
                    self.status = "Recording viewport camera".into();
                }
                Err(error) => self.status = format!("Could not start camera recording: {error}"),
            }
        }
    }

    fn select_object(&mut self, index: usize, additive: bool) {
        let id = self.objects[index].id;
        if !additive {
            self.selected = index;
            self.extra_selection.clear();
        } else if index == self.selected {
            if let Some(next) = self.objects.iter().position(|o| self.extra_selection.contains(&o.id)) {
                self.extra_selection.remove(&self.objects[next].id);
                self.selected = next;
            }
        } else if !self.extra_selection.remove(&id) {
            self.extra_selection.insert(id);
        }
    }

    fn add_mesh(&mut self, name: String) {
        let terrain = name.ends_with(".gvc");
        let authored_colors = terrain || name.ends_with(".glb") || name.ends_with(".gltf") || name.ends_with(".gvm");
        self.objects.push(Object {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: name.chars().take(64).collect(),
            position: if terrain { Vec3::ZERO } else { self.focus + Vec3::Y },
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: Some(name),
            material: if authored_colors { [1., 1., 1., 0.] } else { DEFAULT_MATERIAL },
            pbr_override: None,
            dynamic_body: false,
            script: Default::default(),
            camera: None,
        });
        self.select_object(self.objects.len() - 1, false);
        self.frame_selection |= terrain;
    }

    fn draw_terrain_brush(&mut self, ctx: &Context) {
        let Some(mut brush) = self.terrain_brush.take() else { return };
        let mut close = false;
        Window::new("Terrain brush").default_width(438.).resizable(false).show(ctx, |ui| {
            if let Some((_, source)) = &brush.target {
                ui.label(format!("Editing {source}"));
            }
            ui.add_enabled_ui(!self.playing, |ui| {
                brush.draw(ui);
                ui.horizontal(|ui| {
                    ui.add(TextEdit::singleline(&mut brush.name).hint_text("New terrain asset name"));
                    if ui.button("Save and apply").clicked() {
                        match self.apply_terrain_brush(&brush) {
                            Ok(()) => {
                                close = true;
                                ctx.request_repaint();
                            }
                            Err(error) => brush.message = error,
                        }
                    }
                });
            });
            close |= ui.button("Discard draft").clicked();
        });
        if !close {
            self.terrain_brush = Some(brush);
        }
    }

    fn apply_terrain_brush(&mut self, brush: &studio_terrain::TerrainBrush) -> Result<(), String> {
        let target = if let Some((id, source)) = &brush.target {
            Some(
                self.objects
                    .iter()
                    .position(|o| o.id == *id && o.mesh.as_ref() == Some(source))
                    .ok_or("The source terrain changed. Discard this draft and reopen the terrain brush.")?,
            )
        } else {
            if self.objects.len() >= 4096 {
                return Err("Scene object limit reached".into());
            }
            None
        };
        let name = format!("{}.gvc", brush.name.trim());
        studio_mesh::save_terrain(&name, brush.cell())?;
        if let Some(index) = target {
            self.objects[index].mesh = Some(name.clone());
            self.select_object(index, false);
        } else {
            self.add_mesh(name.clone());
        }
        #[cfg(feature = "native")]
        {
            self.terrain_route = None;
        }
        self.asset_index.refresh();
        self.status = format!("Applied {name} · Save scene to keep the new asset reference");
        Ok(())
    }
}

// Apply a gizmo edit only to selected roots so selected children inherit it once.
fn selection_roots(
    objects: &[Object],
    primary: usize,
    extra: &std::collections::HashSet<uuid::Uuid>,
    indices: &std::collections::HashMap<uuid::Uuid, usize>,
    roots: &mut Vec<usize>,
) -> bool {
    let Some(primary_id) = objects.get(primary).map(|object| object.id) else { return false };
    let selected = |id| id == primary_id || extra.contains(&id);
    roots.clear();
    if roots.try_reserve_exact(extra.len().saturating_add(1).min(objects.len())).is_err() {
        return false;
    }
    for (index, object) in objects.iter().enumerate() {
        if !selected(object.id) {
            continue;
        }
        let mut parent = object.parent;
        while let Some(id) = parent {
            if selected(id) {
                break;
            }
            let Some(&index) = indices.get(&id) else { return false };
            parent = objects[index].parent;
        }
        if !parent.is_some_and(selected) {
            roots.push(index);
        }
    }
    true
}

#[cfg(test)]
fn edit_selection(
    objects: &mut [Object],
    primary: usize,
    extra: &std::collections::HashSet<uuid::Uuid>,
    tool: Tool,
    axis: usize,
    amount: f32,
) -> bool {
    edit_selection_with_scratch(objects, primary, extra, tool, axis, amount, &mut TransformScratch::default())
}

fn edit_selection_with_scratch(
    objects: &mut [Object],
    primary: usize,
    extra: &std::collections::HashSet<uuid::Uuid>,
    tool: Tool,
    axis: usize,
    amount: f32,
    scratch: &mut TransformScratch,
) -> bool {
    if !world_transforms_into(objects, scratch) {
        return false;
    }
    if !selection_roots(objects, primary, extra, &scratch.indices, &mut scratch.roots) {
        return false;
    }
    scratch.rollback.clear();
    if scratch.rollback.try_reserve_exact(scratch.roots.len()).is_err() {
        return false;
    }
    scratch.rollback.extend(scratch.roots.iter().map(|&index| {
        let object = &objects[index];
        (index, object.position, object.size, object.rotation)
    }));
    let direction = [Vec3::X, Vec3::Y, Vec3::Z][axis];
    for &i in &scratch.roots {
        let parent = objects[i]
            .parent
            .and_then(|id| scratch.indices.get(&id))
            .map_or(Transform::IDENTITY, |&j| scratch.output[j]);
        match tool {
            Tool::Move => {
                let delta = parent.rotation.inverse() * (direction * amount) / parent.scale;
                objects[i].position += delta;
            }
            Tool::Rotate => {
                let rotation = Quat::from_axis_angle(direction, amount);
                let position = scratch.output[primary].position
                    + rotation * (scratch.output[i].position - scratch.output[primary].position);
                objects[i].position = (parent.rotation.inverse() * (position - parent.position)) / parent.scale;
                objects[i].rotation = (parent.rotation.inverse() * rotation * scratch.output[i].rotation).normalize();
            }
            Tool::Scale => {
                let factor = (1. + amount).clamp(0.01, 100.);
                objects[i].size[axis] *= factor;
            }
            Tool::Select => {}
        }
    }
    if !world_transforms_into(objects, scratch) {
        for &(index, position, size, rotation) in &scratch.rollback {
            objects[index].position = position;
            objects[index].size = size;
            objects[index].rotation = rotation;
        }
        return false;
    }
    true
}

fn delete_selection(objects: &mut Vec<Object>, primary: usize, extra: &std::collections::HashSet<uuid::Uuid>) -> bool {
    let mut removed = extra.clone();
    removed.insert(objects[primary].id);
    if objects.iter().all(|o| removed.contains(&o.id)) {
        return false;
    }
    let Some(world) = world_transforms(objects) else { return false };
    for (i, object) in objects.iter_mut().enumerate() {
        if object.parent.is_some_and(|id| removed.contains(&id)) {
            object.parent = None;
            object.position = world[i].position;
            object.size = world[i].scale;
            object.rotation = world[i].rotation;
        }
    }
    objects.retain(|o| !removed.contains(&o.id));
    true
}

#[cfg(test)]
fn encode_scene(objects: &[Object]) -> String {
    let mut data = String::from("GVSC8\n");
    for o in objects {
        data.push_str(&format!(
            "{}\t{}\t{} {} {} {} {} {} {} {} {} {}\t{}\t{}\t{} {} {} {}\n",
            o.id,
            o.parent.map(|id| id.to_string()).unwrap_or_else(|| "-".into()),
            o.position.x,
            o.position.y,
            o.position.z,
            o.size.x,
            o.size.y,
            o.size.z,
            o.rotation.x,
            o.rotation.y,
            o.rotation.z,
            o.rotation.w,
            o.name,
            o.mesh.as_deref().unwrap_or("-"),
            o.material[0],
            o.material[1],
            o.material[2],
            o.material[3]
        ));
    }
    data
}

fn encode_scene_document(objects: &[Object], sun: SunSettings, point: PointSettings, spot: SpotSettings) -> String {
    use std::fmt::Write as _;
    let graphs = objects.iter().any(|object| matches!(object.script, studio_script::Program::Graph(_)));
    let scripted = graphs || objects.iter().any(|object| object.camera.is_some() || !object.script.links().is_empty());
    let conditional = objects.iter().any(|object| {
        object.script.links().iter().any(|link| !matches!(link.condition, gv_core::visual_script::Condition::Always))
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
    let mut data = format!(
        "{version}\nSUN {} {} {} {} {} {} {} {}\nPOINT {} {} {} {} {} {} {} {} {}\nSPOT {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        sun.azimuth,
        sun.elevation,
        sun.intensity,
        sun.ambient,
        sun.shadow_bias,
        sun.shadow_radius,
        sun.exposure_ev,
        sun.tone_mapper as u32,
        u8::from(point.enabled),
        point.position.x,
        point.position.y,
        point.position.z,
        point.color.x,
        point.color.y,
        point.color.z,
        point.intensity,
        point.radius,
        u8::from(spot.enabled),
        spot.position.x,
        spot.position.y,
        spot.position.z,
        spot.azimuth,
        spot.elevation,
        spot.color.x,
        spot.color.y,
        spot.color.z,
        spot.intensity,
        spot.range,
        spot.inner_angle,
        spot.outer_angle
    );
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
            studio_script::encode(&object.script, &mut data);
            if let Some(c) = object.camera {
                let _ = write!(data, "\t{} {} {} {}", c.yaw, c.pitch, c.distance, c.fov);
            } else {
                data.push_str("\t-");
            }
        }
        data.push('\n');
    }
    data
}

const MAX_SCENE_BYTES: u64 = 1_000_000;

fn save_scene_at(
    objects: &[Object],
    sun: SunSettings,
    point: PointSettings,
    spot: SpotSettings,
    path: &std::path::Path,
) -> std::io::Result<()> {
    use std::io::Read;
    let data = encode_scene_document(objects, sun, point, spot);
    if data.len() as u64 > MAX_SCENE_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Scene exceeds the 1 MB load limit"));
    }
    // Keep the previous file intact if the document cannot be loaded.
    decode_scene_document(&data)?;
    if path.exists() {
        let mut previous = Vec::new();
        std::fs::File::open(path)?.take(MAX_SCENE_BYTES + 1).read_to_end(&mut previous)?;
        if previous.len() as u64 <= MAX_SCENE_BYTES {
            if let Ok(previous_text) = std::str::from_utf8(&previous) {
                let old_version = scene_format_version(previous_text);
                let new_version = scene_format_version(&data);
                if old_version.zip(new_version).is_some_and(|(old, new)| old < new)
                    && decode_scene_document(previous_text).is_ok()
                {
                    write_migration_backup(path, &previous)?;
                }
            }
        }
    }
    let temp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    replace_scene_bytes(path, &temp, data.as_bytes())
}

fn replace_scene_bytes(path: &std::path::Path, temp: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let result = (|| {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(temp)?;
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(temp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result
}

fn migration_backup_candidates(scene_path: &std::path::Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    let Some(parent) = scene_path.parent() else { return Ok(Vec::new()) };
    let Some(scene_name) = scene_path.file_name() else { return Ok(Vec::new()) };
    if !parent.is_dir() {
        return Ok(Vec::new());
    }
    let prefix = format!("{}.pre-migration-", scene_name.to_string_lossy());
    let mut candidates = std::fs::read_dir(parent)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path.file_name().is_some_and(|name| {
                    let name = name.to_string_lossy();
                    name.starts_with(&prefix) && name.ends_with(".bak")
                })
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| {
        let left_modified = left.metadata().and_then(|metadata| metadata.modified()).ok();
        let right_modified = right.metadata().and_then(|metadata| metadata.modified()).ok();
        right_modified.cmp(&left_modified).then_with(|| left.cmp(right))
    });
    Ok(candidates)
}

fn is_migration_backup_for(scene_path: &std::path::Path, backup_path: &std::path::Path) -> bool {
    if scene_path.parent() != backup_path.parent() {
        return false;
    }
    let Some(scene_name) = scene_path.file_name() else { return false };
    let Some(backup_name) = backup_path.file_name() else { return false };
    let prefix = format!("{}.pre-migration-", scene_name.to_string_lossy());
    let backup_name = backup_name.to_string_lossy();
    backup_name.starts_with(&prefix) && backup_name.ends_with(".bak")
}

fn stage_migration_restore(pending: &mut Option<std::path::PathBuf>, backup_path: std::path::PathBuf) {
    *pending = Some(backup_path);
}

fn read_scene_bytes(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take(MAX_SCENE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_SCENE_BYTES {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(bytes)
}

fn restore_scene_backup_at(
    backup_path: &std::path::Path,
    scene_path: &std::path::Path,
) -> std::io::Result<SceneDocument> {
    if !is_migration_backup_for(scene_path, backup_path) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "Backup does not belong to this scene"));
    }
    let bytes = read_scene_bytes(backup_path)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| std::io::ErrorKind::InvalidData)?;
    let scene = decode_scene_document(text)?;
    let temp = scene_path.with_extension(format!("{}.restore.tmp", uuid::Uuid::new_v4()));
    replace_scene_bytes(scene_path, &temp, &bytes)?;
    Ok(scene)
}

fn scene_format_version(data: &str) -> Option<u32> {
    data.lines().next()?.strip_prefix("GVSC")?.parse().ok()
}

fn write_migration_backup(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<std::path::PathBuf> {
    use std::io::Write;
    let mut name = path.file_name().ok_or(std::io::ErrorKind::InvalidInput)?.to_os_string();
    name.push(format!(".pre-migration-{}.bak", uuid::Uuid::new_v4()));
    let backup = path.with_file_name(name);
    let result = (|| {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&backup)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(backup.clone())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&backup);
    }
    result
}

fn load_scene_at(path: &std::path::Path) -> std::io::Result<SceneDocument> {
    let bytes = read_scene_bytes(path)?;
    let data = std::str::from_utf8(&bytes).map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidData))?;
    decode_scene_document(data)
}

fn decode_scene_document(data: &str) -> std::io::Result<SceneDocument> {
    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidData);
    let (version, objects, has_point, has_spot) = if let Some(objects) = data
        .strip_prefix("GVSC21\n")
        .or_else(|| data.strip_prefix("GVSC21\r\n"))
        .or_else(|| data.strip_prefix("GVSC20\n"))
        .or_else(|| data.strip_prefix("GVSC20\r\n"))
        .or_else(|| data.strip_prefix("GVSC19\n"))
        .or_else(|| data.strip_prefix("GVSC19\r\n"))
        .or_else(|| data.strip_prefix("GVSC18\n"))
        .or_else(|| data.strip_prefix("GVSC18\r\n"))
        .or_else(|| data.strip_prefix("GVSC17\n"))
        .or_else(|| data.strip_prefix("GVSC17\r\n"))
        .or_else(|| data.strip_prefix("GVSC16\n"))
        .or_else(|| data.strip_prefix("GVSC16\r\n"))
        .or_else(|| data.strip_prefix("GVSC15\n"))
        .or_else(|| data.strip_prefix("GVSC15\r\n"))
        .or_else(|| data.strip_prefix("GVSC14\n"))
        .or_else(|| data.strip_prefix("GVSC14\r\n"))
        .or_else(|| data.strip_prefix("GVSC13\n"))
        .or_else(|| data.strip_prefix("GVSC13\r\n"))
        .or_else(|| data.strip_prefix("GVSC12\n"))
        .or_else(|| data.strip_prefix("GVSC12\r\n"))
    {
        (
            if data.starts_with("GVSC21") {
                "GVSC21"
            } else if data.starts_with("GVSC20") {
                "GVSC20"
            } else if data.starts_with("GVSC19") {
                "GVSC19"
            } else if data.starts_with("GVSC18") {
                "GVSC18"
            } else {
                "GVSC10"
            },
            objects,
            true,
            true,
        )
    } else if let Some(objects) = data.strip_prefix("GVSC11\n").or_else(|| data.strip_prefix("GVSC11\r\n")) {
        ("GVSC10", objects, true, false)
    } else if let Some(objects) = data.strip_prefix("GVSC10\n").or_else(|| data.strip_prefix("GVSC10\r\n")) {
        ("GVSC10", objects, false, false)
    } else if let Some(objects) = data.strip_prefix("GVSC9\n").or_else(|| data.strip_prefix("GVSC9\r\n")) {
        ("GVSC8", objects, false, false)
    } else {
        return Ok(SceneDocument {
            objects: decode_scene_objects(data)?,
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        });
    };
    let (settings, objects) = objects.split_once('\n').ok_or_else(invalid)?;
    let expected = match data.lines().next() {
        Some("GVSC21" | "GVSC20" | "GVSC19" | "GVSC18" | "GVSC17") => 9,
        Some("GVSC16") => 8,
        Some("GVSC15") => 7,
        Some("GVSC14") => 6,
        Some("GVSC13") => 5,
        _ => 4,
    };
    if settings.split_whitespace().count() != expected {
        return Err(invalid());
    }
    let settings = settings.split_whitespace().collect::<Vec<_>>();
    if settings.len() != expected || settings[0] != "SUN" {
        return Err(invalid());
    }
    let values =
        settings[1..].iter().map(|value| value.parse::<f32>()).collect::<Result<Vec<_>, _>>().map_err(|_| invalid())?;
    if !(-180. ..=180.).contains(&values[0])
        || !(-89. ..=89.).contains(&values[1])
        || !(0. ..=5.).contains(&values[2])
        || values.get(3).is_some_and(|v| !(0. ..=10.).contains(v))
        || values.get(4).is_some_and(|v| !(0. ..=0.02).contains(v))
        || values.get(5).is_some_and(|v| !(0. ..=3.).contains(v) || v.fract() != 0.)
        || values.get(6).is_some_and(|v| !(-10. ..=10.).contains(v))
        || values.get(7).is_some_and(|v| !(0. ..=2.).contains(v) || v.fract() != 0.)
        || values.iter().any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let (point, objects) = if has_point {
        let (settings, objects) = objects.split_once('\n').ok_or_else(invalid)?;
        (decode_point_settings(settings)?, objects)
    } else {
        (PointSettings::default(), objects)
    };
    let (spot, objects) = if has_spot {
        let (settings, objects) = objects.split_once('\n').ok_or_else(invalid)?;
        (decode_spot_settings(settings)?, objects)
    } else {
        (SpotSettings::default(), objects)
    };
    let body = format!("{version}\n{objects}");
    Ok(SceneDocument {
        objects: decode_scene_objects(&body)?,
        sun: SunSettings {
            azimuth: values[0],
            elevation: values[1],
            intensity: values[2],
            ambient: values.get(3).copied().unwrap_or(1.),
            shadow_bias: values.get(4).copied().unwrap_or(0.00065),
            shadow_radius: values.get(5).copied().unwrap_or(1.) as u32,
            exposure_ev: values.get(6).copied().unwrap_or(0.),
            tone_mapper: match values.get(7).copied().unwrap_or(0.) as u32 {
                1 => ToneMapper::Reinhard,
                2 => ToneMapper::Linear,
                _ => ToneMapper::Filmic,
            },
        },
        point,
        spot,
    })
}

fn decode_point_settings(line: &str) -> std::io::Result<PointSettings> {
    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidData);
    if line.split_whitespace().count() != 10 {
        return Err(invalid());
    }
    let tokens = line.split_whitespace().collect::<Vec<_>>();
    if tokens.len() != 10 || tokens[0] != "POINT" || !matches!(tokens[1], "0" | "1") {
        return Err(invalid());
    }
    let values =
        tokens[2..].iter().map(|value| value.parse::<f32>()).collect::<Result<Vec<_>, _>>().map_err(|_| invalid())?;
    if values.iter().any(|value| !value.is_finite())
        || values[..3].iter().any(|value| value.abs() > 1_000.)
        || values[3..6].iter().any(|value| !(0. ..=1.).contains(value))
        || !(0. ..=20.).contains(&values[6])
        || !(0.1..=100.).contains(&values[7])
    {
        return Err(invalid());
    }
    Ok(PointSettings {
        enabled: tokens[1] == "1",
        position: Vec3::from_array([values[0], values[1], values[2]]),
        color: Vec3::from_array([values[3], values[4], values[5]]),
        intensity: values[6],
        radius: values[7],
    })
}

fn decode_spot_settings(line: &str) -> std::io::Result<SpotSettings> {
    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidData);
    if line.split_whitespace().count() != 14 {
        return Err(invalid());
    }
    let tokens = line.split_whitespace().collect::<Vec<_>>();
    if tokens.len() != 14 || tokens[0] != "SPOT" || !matches!(tokens[1], "0" | "1") {
        return Err(invalid());
    }
    let values =
        tokens[2..].iter().map(|value| value.parse::<f32>()).collect::<Result<Vec<_>, _>>().map_err(|_| invalid())?;
    if values.iter().any(|value| !value.is_finite())
        || values[..3].iter().any(|value| value.abs() > 1_000.)
        || !(-180. ..=180.).contains(&values[3])
        || !(-89. ..=89.).contains(&values[4])
        || values[5..8].iter().any(|value| !(0. ..=1.).contains(value))
        || !(0. ..=20.).contains(&values[8])
        || !(0.1..=100.).contains(&values[9])
        || !(1. ..=84.).contains(&values[10])
        || values[11] < values[10] + 1.
        || values[11] > 85.
    {
        return Err(invalid());
    }
    Ok(SpotSettings {
        enabled: tokens[1] == "1",
        position: Vec3::from_array([values[0], values[1], values[2]]),
        azimuth: values[3],
        elevation: values[4],
        color: Vec3::from_array([values[5], values[6], values[7]]),
        intensity: values[8],
        range: values[9],
        inner_angle: values[10],
        outer_angle: values[11],
    })
}

fn scene_asset_path(name: &str) -> Option<std::path::PathBuf> {
    let name = name.trim();
    if name.is_empty()
        || name.len() > 64
        || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == ' ' || c == '-' || c == '_')
    {
        return None;
    }
    Some(std::path::Path::new("assets/scenes").join(format!("{name}.gvscene")))
}

#[cfg(test)]
fn decode_scene(data: &str) -> std::io::Result<Vec<Object>> {
    decode_scene_document(data).map(|scene| scene.objects)
}

fn decode_scene_objects(data: &str) -> std::io::Result<Vec<Object>> {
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
            let script = studio_script::decode(script).ok_or_else(invalid)?;
            if !graphs && matches!(script, studio_script::Program::Graph(_)) {
                return Err(invalid());
            }
            (line, script, camera)
        } else {
            (line, Default::default(), None)
        };
        let (id, line) =
            if matches!(version, Some("GVSC3" | "GVSC4" | "GVSC5" | "GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18"))
            {
                let (id, rest) = line.split_once('\t').ok_or_else(invalid)?;
                (uuid::Uuid::parse_str(id).map_err(|_| invalid())?, rest)
            } else {
                (uuid::Uuid::new_v4(), line)
            };
        if id.is_nil() || !ids.insert(id) {
            return Err(invalid());
        }
        let (parent, line) =
            if matches!(version, Some("GVSC4" | "GVSC5" | "GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")) {
                let (parent, rest) = line.split_once('\t').ok_or_else(invalid)?;
                let parent =
                    if parent == "-" { None } else { Some(uuid::Uuid::parse_str(parent).map_err(|_| invalid())?) };
                (parent, rest)
            } else {
                (None, line)
            };
        let mut mesh = None;
        let mut material = DEFAULT_MATERIAL;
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
        let v: Vec<f32> =
            numbers.split_whitespace().map(str::parse).collect::<Result<_, _>>().map_err(|_| invalid())?;
        if v.len() != expected_values
            || v.iter().any(|x| !x.is_finite() || x.abs() > 1_000_000.)
            || v[3..6].iter().any(|x| *x < 0.000001)
        {
            return Err(invalid());
        }
        let rotation = if matches!(version, Some("GVSC6" | "GVSC7" | "GVSC8" | "GVSC10" | "GVSC18")) {
            let q = Quat::from_xyzw(v[6], v[7], v[8], v[9]);
            if (q.length_squared() - 1.).abs() > 0.01 {
                return Err(invalid());
            }
            q.normalize()
        } else {
            Quat::IDENTITY
        };
        if mesh.is_some() && dynamic_body {
            return Err(invalid());
        }
        objects.push(Object {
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
            position: Vec3::new(v[0], v[1], v[2]),
            size: Vec3::new(v[3], v[4], v[5]),
        });
    }
    if version == Some("GVSC4") {
        let sizes: std::collections::HashMap<_, _> = objects.iter().map(|o| (o.id, o.size)).collect();
        for object in &mut objects {
            if let Some(parent) = object.parent {
                let size = *sizes.get(&parent).ok_or_else(invalid)?;
                object.position /= size;
                object.size /= size;
            }
        }
    }
    if objects.iter().filter(|o| o.camera.is_some()).count() > 1 || world_transforms(&objects).is_none() {
        return Err(invalid());
    }
    Ok(objects)
}

#[derive(Clone, Copy, PartialEq)]
struct Transform {
    position: Vec3,
    scale: Vec3,
    rotation: Quat,
}

impl Transform {
    const IDENTITY: Self = Self { position: Vec3::ZERO, scale: Vec3::ONE, rotation: Quat::IDENTITY };
}

#[derive(Default)]
struct TransformScratch {
    indices: std::collections::HashMap<uuid::Uuid, usize>,
    positions: Vec<Option<Transform>>,
    chain: Vec<usize>,
    output: Vec<Transform>,
    roots: Vec<usize>,
    rollback: Vec<(usize, Vec3, Vec3, Quat)>,
}

// Cubes use their local size as scale. Child offsets and sizes inherit parent scale.
fn world_transforms(objects: &[Object]) -> Option<Vec<Transform>> {
    let mut scratch = TransformScratch::default();
    world_transforms_into(objects, &mut scratch).then_some(scratch.output)
}

fn world_transforms_into(objects: &[Object], scratch: &mut TransformScratch) -> bool {
    scratch.indices.clear();
    if scratch.indices.try_reserve(objects.len()).is_err() {
        return false;
    }
    for (index, object) in objects.iter().enumerate() {
        if scratch.indices.insert(object.id, index).is_some() {
            return false;
        }
    }
    scratch.positions.clear();
    if scratch.positions.try_reserve_exact(objects.len()).is_err() {
        return false;
    }
    scratch.positions.resize(objects.len(), None);
    scratch.chain.clear();
    if scratch.chain.try_reserve_exact(objects.len()).is_err() {
        return false;
    }
    for start in 0..objects.len() {
        scratch.chain.clear();
        let mut cursor = Some(start);
        let mut base = Transform::IDENTITY;
        while let Some(i) = cursor {
            if let Some(pos) = scratch.positions[i] {
                base = pos;
                break;
            }
            if scratch.chain.len() >= objects.len() {
                return false;
            }
            scratch.chain.push(i);
            cursor = match objects[i].parent {
                Some(id) => match scratch.indices.get(&id) {
                    Some(&index) => Some(index),
                    None => return false,
                },
                None => None,
            };
        }
        for &i in scratch.chain.iter().rev() {
            if !objects[i].position.is_finite()
                || objects[i].position.abs().max_element() > 1_000_000.
                || !objects[i].size.is_finite()
                || objects[i].size.min_element() < 0.000001
                || objects[i].size.max_element() > 1_000_000.
                || !objects[i].rotation.is_finite()
                || (objects[i].rotation.length_squared() - 1.).abs() > 0.001
            {
                return false;
            }
            base = Transform {
                position: base.position + base.rotation * (objects[i].position * base.scale),
                rotation: (base.rotation * objects[i].rotation).normalize(),
                scale: base.scale * objects[i].size,
            };
            if !base.position.is_finite()
                || !base.scale.is_finite()
                || base.scale.min_element() < 0.000001
                || base.scale.max_element() > 1_000_000.
                || base.position.abs().max_element() > 1_000_000.
            {
                return false;
            }
            scratch.positions[i] = Some(base);
        }
    }
    if scratch.output.try_reserve_exact(scratch.positions.len().saturating_sub(scratch.output.len())).is_err() {
        return false;
    }
    scratch.output.clear();
    for position in &scratch.positions {
        let Some(position) = position else { return false };
        scratch.output.push(*position);
    }
    true
}

#[cfg(test)]
fn world_positions(objects: &[Object]) -> Option<Vec<Vec3>> {
    Some(world_transforms(objects)?.into_iter().map(|t| t.position).collect())
}

fn selection_frame(bounds: impl Iterator<Item = Transform>, aspect: f32) -> Option<(Vec3, f32)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for bound in bounds {
        let rotation = glam::Mat3::from_quat(bound.rotation);
        let half = bound.scale * 0.5;
        let extent = rotation.x_axis.abs() * half.x + rotation.y_axis.abs() * half.y + rotation.z_axis.abs() * half.z;
        min = min.min(bound.position - extent);
        max = max.max(bound.position + extent);
    }
    if !min.is_finite() || !max.is_finite() {
        return None;
    }
    let radius = (max - min).length() * 0.5;
    let distance = (radius * 2.1 / aspect.clamp(0.1, 1.)).clamp(2., 5000.);
    Some(((min + max) * 0.5, distance))
}

fn projected_bounds_overlap(bounds: Transform, selection: Rect, project: impl Fn(Vec3) -> Pos2) -> bool {
    let mut min = Pos2::new(f32::INFINITY, f32::INFINITY);
    let mut max = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
    for bits in 0..8 {
        let local = Vec3::new(
            if bits & 1 == 0 { -0.5 } else { 0.5 },
            if bits & 2 == 0 { -0.5 } else { 0.5 },
            if bits & 4 == 0 { -0.5 } else { 0.5 },
        ) * bounds.scale;
        let point = project(bounds.position + bounds.rotation * local);
        min.x = min.x.min(point.x);
        min.y = min.y.min(point.y);
        max.x = max.x.max(point.x);
        max.y = max.y.max(point.y);
    }
    Rect::from_min_max(min, max).intersects(selection)
}

fn apply_marquee_selection(
    objects: &[Object],
    selected: &mut usize,
    extra_selection: &mut std::collections::HashSet<uuid::Uuid>,
    hits: &[usize],
    additive: bool,
) {
    if additive {
        extra_selection.extend(
            hits.iter()
                .copied()
                .filter(|&index| index != *selected)
                .filter_map(|index| objects.get(index).map(|object| object.id)),
        );
    } else if let Some(&primary) = hits.iter().find(|&&index| index < objects.len()) {
        *selected = primary;
        extra_selection.clear();
        extra_selection.extend(
            hits.iter()
                .copied()
                .filter(|&index| index != primary)
                .filter_map(|index| objects.get(index).map(|object| object.id)),
        );
    } else {
        extra_selection.clear();
    }
}

fn can_parent(objects: &[Object], child: usize, parent: Option<uuid::Uuid>) -> bool {
    let mut cursor = parent;
    for _ in 0..=objects.len() {
        let Some(id) = cursor else { return true };
        if id == objects[child].id {
            return false;
        }
        let Some(object) = objects.iter().find(|o| o.id == id) else { return false };
        cursor = object.parent;
    }
    false
}

fn reparent(objects: &mut [Object], child: usize, parent: Option<uuid::Uuid>) -> bool {
    if !can_parent(objects, child, parent) {
        return false;
    }
    let Some(world) = world_transforms(objects) else { return false };
    let parent_transform =
        parent.and_then(|id| objects.iter().position(|o| o.id == id)).map_or(Transform::IDENTITY, |i| world[i]);
    let previous = objects[child].clone();
    objects[child].parent = parent;
    objects[child].position = (parent_transform.rotation.inverse()
        * (world[child].position - parent_transform.position))
        / parent_transform.scale;
    objects[child].rotation = (parent_transform.rotation.inverse() * world[child].rotation).normalize();
    objects[child].size = world[child].scale / parent_transform.scale;
    if world_transforms(objects).is_none() {
        objects[child] = previous;
        return false;
    }
    true
}

fn set_world_poses(objects: &mut [Object], positions: &[Vec3], rotations: &[Quat]) {
    let transforms = world_transforms(objects).expect("valid scene transforms");
    let indices: std::collections::HashMap<_, _> = objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
    for (i, object) in objects.iter_mut().enumerate() {
        let (parent, scale, rotation) = object
            .parent
            .and_then(|id| indices.get(&id))
            .map_or((Vec3::ZERO, Vec3::ONE, Quat::IDENTITY), |&j| (positions[j], transforms[j].scale, rotations[j]));
        object.position = (rotation.inverse() * (positions[i] - parent)) / scale;
        object.rotation = (rotation.inverse() * rotations[i]).normalize();
    }
}

#[cfg(not(feature = "native"))]
fn scene_box_world(objects: &[Object], meshes: &studio_mesh::MeshLibrary) -> Option<gv_physics::box_world::BoxWorld> {
    use gv_physics::box_world::{BoxBody, BoxWorld};
    let transforms = world_transforms(objects)?;
    let bodies = transforms
        .iter()
        .zip(objects)
        .map(|(transform, object)| {
            let half = meshes.bounds(object, *transform).map_or(transform.scale, |bounds| bounds.scale) * 0.5;
            let x = (transform.rotation * Vec3::X).abs() * half.x;
            let y = (transform.rotation * Vec3::Y).abs() * half.y;
            let z = (transform.rotation * Vec3::Z).abs() * half.z;
            BoxBody {
                position: transform.position,
                velocity: Vec3::ZERO,
                half: x + y + z,
                inverse_mass: f32::from(object.dynamic_body && object.mesh.is_none()),
            }
        })
        .collect();
    let floor = (!objects.iter().any(Object::is_terrain)).then_some(0.);
    BoxWorld::new(bodies, floor)
}

fn hierarchy_order(objects: &[Object]) -> Vec<(usize, usize)> {
    let indices: std::collections::HashMap<_, _> = objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
    let mut children = vec![Vec::new(); objects.len()];
    let mut roots = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        if let Some(parent) = object.parent.and_then(|id| indices.get(&id)) {
            children[*parent].push(i);
        } else {
            roots.push(i);
        }
    }
    let mut stack: Vec<_> = roots.into_iter().rev().map(|i| (i, 0)).collect();
    let mut order = Vec::new();
    while let Some((i, depth)) = stack.pop() {
        order.push((i, depth));
        stack.extend(children[i].iter().rev().map(|&child| (child, depth + 1)));
    }
    order
}

fn snap_delta(remainder: &mut f32, delta: f32, step: f32) -> f32 {
    *remainder += delta;
    let applied = (*remainder / step).trunc() * step;
    *remainder -= applied;
    applied
}

fn nearest_ring_segment(points: &[Pos2], pointer: Pos2) -> (f32, Vec2) {
    points
        .windows(2)
        .map(|pair| {
            let d = pair[1] - pair[0];
            let t = ((pointer - pair[0]).dot(d) / d.length_sq().max(0.0001)).clamp(0., 1.);
            (pointer.distance(pair[0] + d * t), d)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or((f32::INFINITY, Vec2::ZERO))
}

fn camera_fly_direction(yaw: f32, forward: f32, lateral: f32, vertical: f32) -> Vec3 {
    Vec3::new(yaw.cos() * lateral, vertical, -yaw.sin() * lateral) + Vec3::new(-yaw.sin(), 0., -yaw.cos()) * forward
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = std::time::Instant::now();
        if now.duration_since(self.last_scene_dirty_check) >= std::time::Duration::from_millis(250) {
            self.cached_scene_dirty = self.scene_is_dirty();
            self.last_scene_dirty_check = now;
        }
        self.checkpoint_recovery(now);
        for name in self.asset_index.poll_changed_meshes(now) {
            self.meshes.invalidate(&name);
        }
        ctx.request_repaint_after(std::time::Duration::from_secs(1));
        let dt = (now - self.last).as_secs_f32().min(0.05);
        self.last = now;
        if !self.playing {
            let dropped = ctx.input(|i| i.raw.dropped_files.clone());
            for file in dropped {
                let path = file.path();
                #[cfg(all(windows, feature = "audio"))]
                if studio_audio::is_wave(path) {
                    self.audio_preview.load_dropped(path);
                    continue;
                }
                if !path.as_os_str().is_empty() {
                    match self.import_mesh_file(path) {
                        Ok(name) => {
                            self.status = format!("Imported {name}");
                            self.assets_open = true;
                        }
                        Err(error) => self.status = error,
                    }
                }
            }
        }
        if self.playing
            && !self.paused
            && self.shortcuts_available(&ctx)
            && ctx.input(|input| {
                input.events.iter().any(|event| studio_script::is_action_press(event, self.interact_key))
            })
        {
            self.scripts.queue_space();
        }
        self.advance_play(dt);
        if self.playing && !self.paused {
            ctx.request_repaint();
        }
        let pointer_down = ctx.input(|i| i.pointer.any_down());
        if !pointer_down {
            self.pointer_edit_recorded = false;
        }
        let before = (!self.playing).then(|| self.objects.clone());
        let mut paste_to_selection = false;
        let mut restored = false;
        if !self.playing && self.shortcuts_available(&ctx) {
            let redo = ctx.input_mut(|i| {
                i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z)
                    || i.consume_key(Modifiers::COMMAND, Key::Y)
            });
            let undo = !redo && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Z));
            let delete = !undo && !redo && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Delete));
            let select_all =
                !undo && !redo && !delete && ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::A));
            let clear_multi = !undo
                && !redo
                && !delete
                && !select_all
                && !self.extra_selection.is_empty()
                && ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape));
            if undo {
                restored = self.restore_edit(false);
            } else if redo {
                restored = self.restore_edit(true);
            } else if delete && delete_selection(&mut self.objects, self.selected, &self.extra_selection) {
                self.extra_selection.clear();
                self.selected = self.selected.min(self.objects.len() - 1);
            } else if select_all {
                self.extra_selection = self
                    .objects
                    .iter()
                    .enumerate()
                    .filter_map(|(index, object)| (index != self.selected).then_some(object.id))
                    .collect();
            } else if clear_multi {
                self.extra_selection.clear();
            }
            self.selected = self.selected.min(self.objects.len() - 1);
            if restored {
                self.extra_selection.clear();
            }
        }
        self.command_palette(&ctx);
        self.project_dialog(&ctx);
        self.migration_backup_dialog(&ctx);
        self.migration_restore_dialog(&ctx);
        self.scene_load_dialog(&ctx);
        self.recovery_dialog(&ctx);
        if !self.playing
            && self.shortcuts_available(&ctx)
            && ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::F))
        {
            self.frame_selection = true;
        }
        if !self.playing
            && self.shortcuts_available(&ctx)
            && ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Home))
        {
            self.frame_all = true;
        }
        Panel::top("tools").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("G-VISION   /   Studio");
                if let Some(project) = &self.project {
                    let name = project.file_name().and_then(|name| name.to_str()).unwrap_or("Project");
                    ui.label(format!("Project: {name}")).on_hover_text(project.display().to_string());
                } else {
                    ui.label("Untitled scene");
                }
                if ui.add_enabled(!self.playing, Button::new("New project")).clicked() {
                    self.project_dialog = Some(ProjectDialog { path: String::new(), create: true });
                }
                if ui.add_enabled(!self.playing, Button::new("Open project")).clicked() {
                    self.project_dialog = Some(ProjectDialog { path: String::new(), create: false });
                }
                if ui.button("Commands (Ctrl/⌘+P)").clicked() {
                    self.palette_open = !self.palette_open;
                    self.palette_query.clear();
                }
                let new_scene_shortcut = !self.playing
                    && self.shortcuts_available(&ctx)
                    && ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::N));
                if ui.add_enabled(!self.playing, Button::new("New scene · Ctrl/⌘+N")).clicked()
                    || self.take_palette_command(StudioCommand::NewScene)
                    || new_scene_shortcut
                {
                    self.request_new_scene();
                }
                ui.menu_button("Settings", |ui| {
                    ui.label("Viewport render resolution");
                    for preset in RenderResolution::ALL {
                        let memory = self
                            .gpu
                            .as_ref()
                            .and_then(|gpu| gpu.screen_attachment_memory_for_resolution(preset.size()).ok());
                        let over_budget = memory.is_some_and(|memory| {
                            self.screen_attachment_budget.bytes().is_some_and(|budget| memory.total > budget)
                        });
                        let label = memory.map_or_else(
                            || preset.label().to_owned(),
                            |memory| {
                                format!(
                                    "{} · {:.1} MiB{}",
                                    preset.label(),
                                    memory.total as f64 / 1_048_576.,
                                    if over_budget { " · over budget" } else { "" }
                                )
                            },
                        );
                        if ui.selectable_label(self.render_resolution == preset, label).clicked() {
                            self.render_resolution = preset;
                            self.status = match preset.save() {
                                Ok(()) => format!("Render resolution set to {}", preset.label()),
                                Err(error) => format!("Resolution applied, preferences could not be saved: {error}"),
                            };
                        }
                    }
                    ui.separator();
                    ui.label("Screen target memory budget");
                    for preset in ScreenAttachmentBudget::ALL {
                        if ui.selectable_label(self.screen_attachment_budget == preset, preset.label()).clicked() {
                            self.apply_screen_attachment_budget(preset);
                        }
                    }
                    ui.small("Caps HDR, depth, and enabled post-effect targets only.");
                    ui.separator();
                    ui.label("Tracked renderer payload budget");
                    for preset in RendererPayloadBudget::ALL {
                        if ui.selectable_label(self.renderer_payload_budget == preset, preset.label()).clicked() {
                            self.apply_renderer_payload_budget(preset);
                        }
                    }
                    ui.small("Logical payload estimate. Admission covers screen targets, renderer meshes, water, environment, reflection probes, virtual materials, and streamed mesh textures; other resource growth is not covered by this cap.");
                    ui.label("Render quality");
                    for preset in StudioQuality::ALL {
                        if ui.selectable_label(self.render_quality == preset, preset.label()).clicked() {
                            self.apply_quality(preset);
                        }
                    }
                    ui.label("Higher resolutions use more GPU memory.");
                });
                ui.toggle_value(&mut self.animation_preview.open, "Animation preview");
                #[cfg(all(windows, feature = "audio"))]
                ui.toggle_value(&mut self.audio_preview.open, "Audio");
                ui.separator();
                if ui
                    .button(if self.camera_recording.is_some() { "Stop camera capture" } else { "Capture camera" })
                    .clicked()
                {
                    self.toggle_camera_recording();
                }
                if ui.button(if self.playing { "Stop" } else { "Play" }).clicked()
                    || self.take_palette_command(StudioCommand::Play)
                {
                    self.toggle_play();
                }
                if ui.add_enabled(self.playing, Button::new(if self.paused { "Resume" } else { "Pause" })).clicked() {
                    if self.paused && self.scripts.paused_at().is_some() {
                        self.scripts.continue_from_breakpoint();
                    }
                    self.paused = !self.paused;
                    self.status = if self.paused { "Simulation paused" } else { "Simulation resumed" }.into();
                }
                if ui.add_enabled(self.playing && self.paused, Button::new("Step")).clicked() {
                    if self.scripts.paused_at().is_some() {
                        self.scripts.continue_from_breakpoint();
                    }
                    self.step_requested = true;
                }
                let save_shortcut = !self.playing
                    && self.shortcuts_available(&ctx)
                    && ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::S));
                if ui.add_enabled(!self.playing, Button::new("Save · Ctrl/⌘+S")).clicked()
                    || self.take_palette_command(StudioCommand::Save)
                    || save_shortcut
                {
                    self.status =
                        match save_scene_at(&self.objects, self.sun, self.point, self.spot, &self.project_scene_path())
                        {
                            Ok(()) => {
                                self.saved_scene = Some(self.scene_document());
                                self.cached_scene_dirty = false;
                                self.pending_scene_change = None;
                                self.pending_recovery = None;
                                match studio_recovery::clear(&self.recovery_directory()) {
                                    Ok(()) => format!("Saved {}", self.project_scene_path().display()),
                                    Err(error) => format!(
                                        "Saved {}, but could not clear recovery checkpoints: {error}",
                                        self.project_scene_path().display()
                                    ),
                                }
                            }
                            Err(e) => e.to_string(),
                        };
                }
                let load_shortcut = !self.playing
                    && self.shortcuts_available(&ctx)
                    && ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::L));
                if ui.add_enabled(!self.playing, Button::new("Load · Ctrl/⌘+L")).clicked()
                    || self.take_palette_command(StudioCommand::Load)
                    || load_shortcut
                {
                    self.request_scene_load(self.project_scene_path());
                }
                if ui.add_enabled(!self.playing, Button::new("Migration backups…")).clicked() {
                    self.open_migration_backup_dialog();
                }
                ui.separator();
                ui.selectable_value(&mut self.tool, Tool::Select, "Select");
                ui.selectable_value(&mut self.tool, Tool::Move, "Move");
                ui.selectable_value(&mut self.tool, Tool::Scale, "Scale");
                ui.selectable_value(&mut self.tool, Tool::Rotate, "Rotate");
                ui.checkbox(&mut self.snap_enabled, "Snap");
                if self.snap_enabled {
                    ui.add(DragValue::new(&mut self.grid_step).speed(0.05).range(0.01..=100.).prefix("Grid "));
                }
                if ui.toggle_value(&mut self.assets_open, "Assets").clicked() && self.assets_open {
                    self.asset_index.refresh();
                    self.meshes.refresh();
                    #[cfg(feature = "native")]
                    {
                        self.terrain_route = None;
                    }
                }
                ui.add_enabled_ui(!self.playing, |ui| {
                    if ui.add_enabled(!self.undo.is_empty(), Button::new("Undo")).clicked()
                        || self.take_palette_command(StudioCommand::Undo)
                    {
                        restored = self.restore_edit(false);
                    }
                    if ui.add_enabled(!self.redo.is_empty(), Button::new("Redo")).clicked()
                        || self.take_palette_command(StudioCommand::Redo)
                    {
                        restored = self.restore_edit(true);
                    }
                    if ui.add_enabled(self.objects.len() < 4096 && !self.playing, Button::new("+ Cube")).clicked()
                        || self.take_palette_command(StudioCommand::AddCube)
                    {
                        self.extra_selection.clear();
                        self.selected = self.objects.len();
                        self.objects.push(Object {
                            id: uuid::Uuid::new_v4(),
                            parent: None,
                            rotation: Quat::IDENTITY,
                            mesh: None,
                            material: DEFAULT_MATERIAL,
                            pbr_override: None,
                            dynamic_body: true,
                            script: Default::default(),
                            camera: None,
                            name: format!("Cube {:02}", self.objects.len() + 1),
                            position: self.focus + Vec3::Y,
                            size: Vec3::ONE,
                        });
                    }
                    if ui.add_enabled(self.objects.len() < 4096 && !self.playing, Button::new("+ Ground")).clicked()
                        || self.take_palette_command(StudioCommand::AddGround)
                    {
                        self.extra_selection.clear();
                        self.selected = self.objects.len();
                        self.objects.push(Object {
                            id: uuid::Uuid::new_v4(),
                            parent: None,
                            rotation: Quat::IDENTITY,
                            mesh: None,
                            material: [0.35, 0.37, 0.33, 0.],
                            pbr_override: None,
                            dynamic_body: false,
                            script: Default::default(),
                            camera: None,
                            name: format!("Ground {:02}", self.objects.len() + 1),
                            position: Vec3::new(self.focus.x, -0.25, self.focus.z),
                            size: Vec3::new(10., 0.5, 10.),
                        });
                    }
                    let duplicate_shortcut = self.objects.len() < 4096
                        && !self.playing
                        && self.shortcuts_available(&ctx)
                        && ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::D));
                    if ui
                        .add_enabled(self.objects.len() < 4096 && !self.playing, Button::new("Duplicate primary"))
                        .clicked()
                        || self.take_palette_command(StudioCommand::Duplicate)
                        || duplicate_shortcut
                    {
                        self.extra_selection.clear();
                        let mut copy = self.objects[self.selected].clone();
                        copy.id = uuid::Uuid::new_v4();
                        copy.camera = None;
                        let base_name = copy.name.clone();
                        let mut suffix = 2;
                        loop {
                            let ending = format!(" ({suffix})");
                            let prefix: String = base_name.chars().take(64 - ending.chars().count()).collect();
                            let candidate = format!("{prefix}{ending}");
                            if !self.objects.iter().any(|object| object.name == candidate) {
                                copy.name = candidate;
                                break;
                            }
                            suffix += 1;
                        }
                        copy.position.x += copy.size.x + 0.5;
                        self.selected = self.objects.len();
                        self.objects.push(copy);
                    }
                    if ui.button("Frame selection").clicked() || self.take_palette_command(StudioCommand::Frame) {
                        self.frame_selection = true;
                    }
                    if ui.button("Frame all").clicked() || self.take_palette_command(StudioCommand::FrameAll) {
                        self.frame_all = true;
                    }
                    if (ui
                        .add_enabled(
                            !self.playing && self.objects.len() > self.extra_selection.len() + 1,
                            Button::new("Delete selected"),
                        )
                        .clicked()
                        || self.take_palette_command(StudioCommand::Delete))
                        && delete_selection(&mut self.objects, self.selected, &self.extra_selection)
                    {
                        self.extra_selection.clear();
                        self.selected = self.selected.min(self.objects.len() - 1);
                    }
                });
                if let Some(root) = &self.project {
                    ui.label(root.file_name().unwrap_or_default().to_string_lossy());
                }
                ui.label(format!("{} objects", self.objects.len()));
                ui.label(format!("Selected: {}", self.objects[self.selected].name));
                if self.cached_scene_dirty {
                    ui.label("Unsaved changes");
                }
                ui.label(&self.status);
            });
        });
        #[cfg(all(windows, feature = "audio"))]
        self.audio_preview.show(&ctx);
        self.animation_preview.show(&ctx, self.gpu_state.as_ref());
        Panel::left("outliner").default_size(180.).show(ui, |ui| {
            ui.heading("Scene");
            ui.small("Ctrl/⌘+click to multi-select");
            if let Some(gpu) = &mut self.gpu {
                let viewport = gpu.viewport_stats();
                ui.collapsing("Tracked viewport resources", |ui| {
                    ui.label(format!("Render size: {} x {}", viewport.size[0], viewport.size[1]));
                    let timestamps_enabled = viewport
                        .gpu_capabilities
                        .enabled_features
                        .contains(wgpu::Features::TIMESTAMP_QUERY);
                    let mut capture_timestamps = viewport.gpu_timing_enabled;
                    ui.add_enabled(
                        timestamps_enabled,
                        Checkbox::new(&mut capture_timestamps, "Capture GPU render-pass time"),
                    );
                    if timestamps_enabled && capture_timestamps != viewport.gpu_timing_enabled {
                        if let Err(error) = gpu.set_gpu_timing_enabled(capture_timestamps) {
                            self.status = format!("Could not enable GPU timing: {error}");
                        }
                    }
                    if !timestamps_enabled {
                        ui.small("GPU timestamp queries are unavailable on this device.");
                    } else if capture_timestamps {
                        match viewport.gpu_render_time {
                            Some(time) => ui.label(format!("GPU opaque-to-tonemap: {:.3} ms", time.as_secs_f64() * 1000.)),
                            None => ui.label("GPU opaque-to-tonemap: waiting for readback"),
                        };
                        if viewport.gpu_water_pass_present {
                            match viewport.gpu_water_time {
                                Some(time) => ui.label(format!("GPU water draw: {:.3} ms", time.as_secs_f64() * 1000.)),
                                None => ui.label("GPU water draw: waiting for readback"),
                            };
                        } else {
                            ui.small("GPU water draw: no water surfaces in the captured frame");
                        }
                    }
                    if let Some(error) = &viewport.gpu_timing_error {
                        ui.colored_label(Color32::LIGHT_RED, format!("GPU timing: {error}"));
                    }
                    ui.collapsing("GPU adapter capabilities", |ui| {
                        let capabilities = &viewport.gpu_capabilities;
                        ui.label(format!(
                            "{} · {:?} · {:?}",
                            capabilities.adapter.name,
                            capabilities.adapter.backend,
                            capabilities.adapter.device_type
                        ));
                        ui.small(format!("Driver: {} {}", capabilities.adapter.driver, capabilities.adapter.driver_info));
                        ui.small(format!(
                            "Limits: {}px 2D textures · {:.1} GiB buffers · {:.0} MiB storage bindings · {} bind groups",
                            capabilities.limits.max_texture_dimension_2d,
                            capabilities.limits.max_buffer_size as f64 / 1_073_741_824.,
                            capabilities.limits.max_storage_buffer_binding_size as f64 / 1_048_576.,
                            capabilities.limits.max_bind_groups
                        ));
                        let timestamp_supported =
                            capabilities.supported_features.contains(wgpu::Features::TIMESTAMP_QUERY);
                        let timestamp_enabled = capabilities.enabled_features.contains(wgpu::Features::TIMESTAMP_QUERY);
                        ui.small(format!(
                            "Timestamp queries: {} by adapter, {} on device",
                            if timestamp_supported { "supported" } else { "unsupported" },
                            if timestamp_enabled { "enabled" } else { "not enabled" }
                        ));
                    });
                    let decoded_mesh_bytes = self.meshes.decoded_mesh_cache_bytes();
                    let collision_bytes = self.meshes.collision_cache_bytes();
                    let scene_scratch_bytes = self.meshes.scene_scratch_capacity_bytes();
                    ui.label(format!(
                        "Viewport color target: {:.1} MiB",
                        viewport.viewport_color_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Scene texture source + mip payload: {:.1} MiB",
                        viewport.mesh_texture_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Scene mesh GPU buffers: {:.1} MiB",
                        viewport.mesh_buffer_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Mesh CPU buffers and scratch: {:.1} MiB",
                        viewport.mesh_cpu_buffer_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Water geometry GPU buffers: {:.1} MiB",
                        viewport.water_geometry_buffer_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Indexed material GPU payload estimate: {:.1} MiB",
                        viewport.indexed_material_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Fallback mesh textures: {:.2} MiB",
                        viewport.fallback_mesh_texture_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Shadow depth textures: {:.1} MiB",
                        viewport.shadow_texture_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Clustered light GPU buffers: {:.1} MiB",
                        viewport.clustered_light_gpu_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!(
                        "Clustered light CPU tables: {:.1} MiB",
                        viewport.clustered_light_cpu_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!("Sky panoramas: {:.2} MiB", viewport.sky_texture_bytes as f64 / 1_048_576.));
                    ui.label(format!(
                        "Environment + probes: {:.2} MiB",
                        viewport.environment_memory_bytes as f64 / 1_048_576.
                    ));
                    ui.label(format!("Decoded mesh cache: {:.1} MiB", decoded_mesh_bytes as f64 / 1_048_576.));
                    ui.label(format!("Collision cache: {:.1} MiB", collision_bytes as f64 / 1_048_576.));
                    ui.label(format!("Scene mesh scratch: {:.1} MiB", scene_scratch_bytes as f64 / 1_048_576.));
                    if let Some(bytes) = viewport.water_cpu_update_bytes {
                        ui.label(format!("Water update storage: {:.1} MiB", bytes as f64 / 1_048_576.));
                    }
                    if ui
                        .add_enabled(
                            viewport.water_geometry_buffer_bytes > 0,
                            Button::new("Trim retained water buffers"),
                        )
                        .clicked()
                    {
                        self.status = match gpu.trim_water_geometry_capacity() {
                            Ok((gpu_bytes, cpu_bytes)) => format!(
                                "Released {:.1} MiB GPU and {:.1} MiB CPU water capacity",
                                gpu_bytes as f64 / 1_048_576.,
                                cpu_bytes as f64 / 1_048_576.
                            ),
                            Err(error) => format!("Water capacity trim failed: {error}"),
                        };
                    }
                    ui.small("Releases retained capacity after large water footprint changes.");
                    let tracked_cpu_bytes = decoded_mesh_bytes
                        .saturating_add(viewport.mesh_texture_bytes)
                        .saturating_add(collision_bytes)
                        .saturating_add(scene_scratch_bytes)
                        .saturating_add(viewport.renderer_cpu_memory_bytes.unwrap_or(0));
                    ui.label(format!("Tracked CPU subtotal: {:.1} MiB", tracked_cpu_bytes as f64 / 1_048_576.));
                    ui.small(format!(
                        "Box visibility and culling scratch: {:.2} MiB",
                        viewport.visibility_cpu_buffer_bytes as f64 / 1_048_576.
                    ));
                    ui.small(format!(
                        "Virtual material page-table mirror: {:.2} MiB",
                        viewport.virtual_material_cpu_memory_bytes as f64 / 1_048_576.
                    ));
                    ui.small("Logical retained payload; excludes bounds-tree storage and allocator metadata.");
                    ui.small(format!(
                        "Renderer shader source: {:.2} MiB",
                        viewport.renderer_shader_source_bytes as f64 / 1_048_576.
                    ));
                    ui.small(format!(
                        "Bloom bind-group handles: {:.2} MiB",
                        viewport.bloom_cpu_memory_bytes as f64 / 1_048_576.
                    ));
                    if let Some(memory) = viewport.screen_attachment_memory {
                        ui.label(format!("Screen attachments: {:.1} MiB", memory.total as f64 / 1_048_576.));
                        if let Some(budget) = viewport.screen_attachment_budget_bytes {
                            let remaining = viewport.screen_attachment_budget_remaining_bytes.unwrap_or(0);
                            ui.label(format!(
                                "Attachment budget: {:.0} MiB ({:.1} MiB remaining)",
                                budget as f64 / 1_048_576.,
                                remaining as f64 / 1_048_576.
                            ));
                        }
                        ui.collapsing("Screen attachment breakdown", |ui| {
                            let mib = |bytes: u64| bytes as f64 / 1_048_576.;
                            ui.label(format!("HDR: {:.1} MiB", mib(memory.hdr)));
                            ui.label(format!("Depth: {:.1} MiB", mib(memory.depth)));
                            ui.label(format!("Surface data: {:.1} MiB", mib(memory.surface)));
                            ui.label(format!("Motion: {:.1} MiB", mib(memory.motion)));
                            ui.label(format!("Cloud history: {:.1} MiB", mib(memory.clouds)));
                            ui.label(format!("Bloom: {:.1} MiB", mib(memory.bloom)));
                            ui.label(format!("Ambient occlusion: {:.1} MiB", mib(memory.ambient_occlusion)));
                            ui.label(format!("Reflections: {:.1} MiB", mib(memory.reflections)));
                            ui.label(format!("Temporal history + resolve: {:.1} MiB", mib(memory.temporal)));
                            ui.label(format!("Water refraction scene: {:.1} MiB", mib(memory.water_refraction)));
                        });
                        let tracked_gpu_bytes = viewport
                            .viewport_color_bytes
                            .saturating_add(viewport.mesh_texture_bytes as u64)
                            .saturating_add(viewport.renderer_gpu_memory_bytes.unwrap_or(0));
                        ui.label(format!("Tracked GPU subtotal: {:.1} MiB", tracked_gpu_bytes as f64 / 1_048_576.));
                        if let Some(budget) = viewport.renderer_gpu_payload_budget_bytes {
                            let remaining = viewport.renderer_gpu_payload_budget_remaining_bytes.unwrap_or(0);
                            ui.label(format!(
                                "Renderer payload budget: {:.0} MiB ({:.1} MiB remaining)",
                                budget as f64 / 1_048_576.,
                                remaining as f64 / 1_048_576.
                            ));
                            ui.small("Renderer subtotal excludes streamed-cache bytes; remaining headroom includes streamed mesh textures. Screen, mesh, water, environment, reflection-probe, and virtual-material growth are admitted against the combined budget.");
                        }
                        ui.small(format!(
                            "Box visibility and sprite buffers: {:.2} MiB",
                            viewport.visibility_buffer_bytes as f64 / 1_048_576.
                        ));
                        ui.small(format!(
                            "Virtual material and feedback: {:.2} MiB",
                            viewport.virtual_material_memory_bytes as f64 / 1_048_576.
                        ));
                        ui.small(format!(
                            "Water surface parameters: {:.2} MiB",
                            viewport.water_parameter_buffer_bytes as f64 / 1_048_576.
                        ));
                        ui.small(format!(
                            "Shadow caster and matrix buffers: {:.2} MiB",
                            viewport.shadow_buffer_bytes as f64 / 1_048_576.
                        ));
                        ui.small(format!(
                            "Frame and effect parameter buffers: {:.2} MiB",
                            viewport.renderer_parameter_buffer_bytes as f64 / 1_048_576.
                        ));
                        ui.small(format!(
                            "Shadow caster CPU scratch: {:.2} MiB",
                            viewport.shadow_cpu_buffer_bytes as f64 / 1_048_576.
                        ));
                        ui.small(
                            "Logical payload estimate; excludes driver overhead and GPU allocations not listed above.",
                        );
                    }
                    if let Some(time) = viewport.last_submit_time {
                        ui.label(format!("CPU submission: {:.2} ms", time.as_secs_f64() * 1000.));
                    }
                });
                let stats = gpu.box_visibility_stats();
                ui.collapsing("Box visibility", |ui| {
                    ui.label(format!("Total: {}", stats.total));
                    ui.label(format!("Opaque: {}", stats.opaque));
                    ui.label(format!("Sun shadow: {}", stats.shadow));
                });
                let mesh = gpu.mesh_visibility_stats();
                ui.collapsing("Mesh section visibility", |ui| {
                    ui.label(format!("Total: {}", mesh.total));
                    ui.label(format!("Opaque: {}", mesh.opaque));
                    ui.label(format!("Sun shadow: {}", mesh.shadow));
                });
            }
            ScrollArea::vertical().show(ui, |ui| {
                for (i, depth) in hierarchy_order(&self.objects) {
                    ui.horizontal(|ui| {
                        ui.add_space(depth.min(12) as f32 * 12.);
                        let selected = i == self.selected || self.extra_selection.contains(&self.objects[i].id);
                        if ui.selectable_label(selected, &self.objects[i].name).clicked() {
                            let additive = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
                            self.select_object(i, additive);
                        }
                    });
                }
            });
        });
        Panel::right("inspector").default_size(224.).show(ui, |ui| {
            ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Inspector");
                ui.add_enabled_ui(!self.playing, |ui| {
                    if let Some(camera) = self.objects[self.selected].camera.as_mut() {
                        ui.label("Play camera · follow");
                        ui.add(Slider::new(&mut camera.fov, 15.0..=110.).text("FOV °"));
                        ui.add(Slider::new(&mut camera.distance, 0.1..=5000.).logarithmic(true).text("Distance"));
                        ui.add(Slider::new(&mut camera.pitch, -1.53..=1.53).text("Pitch"));
                        ui.add(Slider::new(&mut camera.yaw, -std::f32::consts::PI..=std::f32::consts::PI).text("Yaw"));
                        if ui.button("Remove Play camera").clicked() {
                            self.objects[self.selected].camera = None;
                        }
                    } else if ui
                        .button("Follow in Play")
                        .on_hover_text("Use this object as the only Play camera target")
                        .clicked()
                    {
                        self.attach_play_camera();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Interact");
                    let selected = format!("{:?}", self.interact_key);
                    ComboBox::from_id_salt("project-interact-key").selected_text(&selected).show_ui(ui, |ui| {
                        for (key, label) in
                            [(Key::Space, "Space"), (Key::E, "E"), (Key::F, "F"), (Key::Q, "Q"), (Key::R, "R")]
                        {
                            if ui.selectable_label(self.interact_key == key, label).clicked() {
                                self.set_interact_key(key);
                            }
                        }
                    });
                });
                let count = self.objects[self.selected].script.len();
                if ui.button(format!("Visual scripting ({count})")).clicked() {
                    self.script_open = true;
                }
                if !self.extra_selection.is_empty() {
                    ui.label(format!("{} selected · primary object", self.extra_selection.len() + 1));
                }
                ui.separator();
                let mut parent = self.objects[self.selected].parent;
                ui.add_enabled_ui(!self.playing, |ui| {
                    ComboBox::from_label("Parent")
                        .selected_text(
                            parent
                                .and_then(|id| self.objects.iter().find(|o| o.id == id))
                                .map_or("Scene root", |o| o.name.as_str()),
                        )
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut parent, None, "Scene root");
                            for object in &self.objects {
                                if can_parent(&self.objects, self.selected, Some(object.id)) {
                                    ui.selectable_value(&mut parent, Some(object.id), &object.name);
                                }
                            }
                        });
                });
                if parent != self.objects[self.selected].parent && !reparent(&mut self.objects, self.selected, parent) {
                    self.status = "Cannot reparent within transform limits".into();
                }
                let o = &mut self.objects[self.selected];
                if let Some(source) = o.mesh.as_deref().filter(|name| name.ends_with(".gvc")) {
                    let available = !self.playing && self.terrain_brush.is_none();
                    if ui.add_enabled(available, Button::new("Edit terrain")).clicked() {
                        match studio_mesh::load_terrain(source) {
                            Ok(cell) => {
                                self.terrain_brush =
                                    Some(studio_terrain::TerrainBrush::new(Some((o.id, source.to_owned())), cell))
                            }
                            Err(error) => self.status = error,
                        }
                    }
                }
                #[cfg(feature = "native")]
                if o.is_terrain() {
                    ui.add_enabled_ui(!self.playing, |ui| {
                        ui.collapsing("Route endpoints", |ui| {
                            for (label, point) in ["Start", "Goal"].into_iter().zip(&mut self.route_endpoints) {
                                ui.horizontal(|ui| {
                                    ui.label(label);
                                    for (axis, coordinate) in [("X ", &mut point.x), ("Z ", &mut point.y)] {
                                        if ui
                                            .add(DragValue::new(coordinate).range(0..=gv_editor::SIDE - 1).prefix(axis))
                                            .changed()
                                        {
                                            self.terrain_route = None;
                                        }
                                    }
                                });
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("Bake route preview").clicked() {
                                let [start, goal] = self.route_endpoints;
                                match studio_mesh::terrain_route(o.mesh.as_deref().unwrap_or_default(), start, goal) {
                                    Ok(path) => {
                                        self.status = format!("Terrain route · {} waypoints", path.len());
                                        self.terrain_route = Some((o.id, path));
                                    }
                                    Err(error) => {
                                        self.status = error;
                                        self.terrain_route = None;
                                    }
                                }
                            }
                            if ui.button("Clear route").clicked() {
                                self.terrain_route = None;
                            }
                        });
                    });
                }
                ui.add_enabled_ui(!self.playing, |ui| {
                    ui.label("Name");
                    let previous = o.name.clone();
                    if ui.text_edit_singleline(&mut o.name).changed() {
                        o.name.retain(|c| !c.is_control());
                        o.name = o.name.chars().take(64).collect();
                        if o.name.is_empty() {
                            o.name = previous;
                        }
                    }
                    ui.separator();
                    for (label, v, lo) in
                        [("Local position", &mut o.position, -1000.), ("Local scale", &mut o.size, 0.000001)]
                    {
                        ui.strong(label);
                        for i in 0..3 {
                            ui.horizontal(|ui| {
                                ui.label(["X", "Y", "Z"][i]);
                                ui.add(DragValue::new(&mut v[i]).speed(0.05).range(lo..=1000.));
                            });
                        }
                        ui.add_space(12.);
                    }
                    ui.strong("Local rotation (degrees)");
                    let (x, y, z) = o.rotation.to_euler(EulerRot::XYZ);
                    let mut angles = Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees());
                    let mut changed = false;
                    for i in 0..3 {
                        ui.horizontal(|ui| {
                            ui.label(["X", "Y", "Z"][i]);
                            changed |=
                                ui.add(DragValue::new(&mut angles[i]).speed(0.5).range(-360.0..=360.0)).changed();
                        });
                    }
                    if changed {
                        o.rotation = Quat::from_euler(
                            EulerRot::XYZ,
                            angles.x.to_radians(),
                            angles.y.to_radians(),
                            angles.z.to_radians(),
                        );
                    }
                    ui.separator();
                    ui.strong("Physics");
                    ui.add_enabled(o.mesh.is_none(), Checkbox::new(&mut o.dynamic_body, "Dynamic rigid body"));
                    ui.separator();
                    ui.strong("Material");
                    ui.horizontal(|ui| {
                        if ui.button("Copy settings").clicked() {
                            self.material_clipboard = Some((o.material, o.pbr_override));
                        }
                        if ui.add_enabled(self.material_clipboard.is_some(), Button::new("Paste settings")).clicked() {
                            if let Some((material, factors)) = self.material_clipboard {
                                o.material = material;
                                o.pbr_override = factors;
                            }
                        }
                        if ui
                            .add_enabled(
                                self.material_clipboard.is_some() && !self.extra_selection.is_empty(),
                                Button::new("Paste to selection"),
                            )
                            .clicked()
                        {
                            paste_to_selection = true;
                        }
                    });
                    let mut color = [o.material[0], o.material[1], o.material[2]];
                    if ui.color_edit_button_rgb(&mut color).changed() {
                        o.material[..3].copy_from_slice(&color);
                    }
                    ui.add(Slider::new(&mut o.material[3], 0.0..=1.0).text("Emission"));
                    if o.mesh.is_some() {
                        let mut enabled = o.pbr_override.is_some();
                        if ui.checkbox(&mut enabled, "Override mesh PBR").changed() {
                            o.pbr_override = enabled.then_some([0., 0.5]);
                        }
                        if let Some(factors) = &mut o.pbr_override {
                            ui.add(Slider::new(&mut factors[0], 0.0..=1.0).text("Metallic"));
                            ui.add(Slider::new(&mut factors[1], 0.0..=1.0).text("Roughness"));
                            if ui.button("Reset PBR factors").clicked() {
                                *factors = [0., 0.5];
                            }
                        }
                    }
                });
                ui.separator();
                ui.strong("Sun light");
                ui.add(Slider::new(&mut self.sun.azimuth, -180.0..=180.0).text("Azimuth"));
                ui.add(Slider::new(&mut self.sun.elevation, -89.0..=89.0).text("Elevation"));
                ui.add(Slider::new(&mut self.sun.intensity, 0.0..=5.0).text("Intensity"));
                ui.add(Slider::new(&mut self.sun.ambient, 0.0..=10.0).text("Ambient"));
                ui.add(Slider::new(&mut self.sun.shadow_bias, 0.0..=0.02).logarithmic(true).text("Shadow bias"));
                ui.add(Slider::new(&mut self.sun.shadow_radius, 0..=3).text("Shadow filter radius"));
                ui.add(Slider::new(&mut self.sun.exposure_ev, -10.0..=10.0).text("Exposure EV"));
                ComboBox::from_label("Tone mapping").selected_text(format!("{:?}", self.sun.tone_mapper)).show_ui(
                    ui,
                    |ui| {
                        for mode in [ToneMapper::Filmic, ToneMapper::Reinhard, ToneMapper::Linear] {
                            ui.selectable_value(&mut self.sun.tone_mapper, mode, format!("{mode:?}"));
                        }
                    },
                );
                ui.separator();
                ui.strong("Point light");
                ui.checkbox(&mut self.point.enabled, "Enabled");
                if self.point.enabled {
                    ui.label("Position");
                    for axis in 0..3 {
                        ui.add(Slider::new(&mut self.point.position[axis], -100.0..=100.0).text(["X", "Y", "Z"][axis]));
                    }
                    let mut color = self.point.color.to_array();
                    if ui.color_edit_button_rgb(&mut color).changed() {
                        self.point.color = Vec3::from_array(color);
                    }
                    ui.add(Slider::new(&mut self.point.intensity, 0.0..=20.0).text("Intensity"));
                    ui.add(Slider::new(&mut self.point.radius, 0.1..=100.0).text("Radius"));
                }
                ui.separator();
                ui.strong("Spot light");
                ui.checkbox(&mut self.spot.enabled, "Enabled");
                if self.spot.enabled {
                    ui.label("Position");
                    for axis in 0..3 {
                        ui.add(Slider::new(&mut self.spot.position[axis], -100.0..=100.0).text(["X", "Y", "Z"][axis]));
                    }
                    ui.add(Slider::new(&mut self.spot.azimuth, -180.0..=180.0).text("Azimuth"));
                    ui.add(Slider::new(&mut self.spot.elevation, -89.0..=89.0).text("Elevation"));
                    let mut color = self.spot.color.to_array();
                    if ui.color_edit_button_rgb(&mut color).changed() {
                        self.spot.color = Vec3::from_array(color);
                    }
                    ui.add(Slider::new(&mut self.spot.intensity, 0.0..=20.0).text("Intensity"));
                    ui.add(Slider::new(&mut self.spot.range, 0.1..=100.0).text("Range"));
                    ui.add(Slider::new(&mut self.spot.outer_angle, 5.0..=85.0).text("Outer cone"));
                    self.spot.inner_angle = self.spot.inner_angle.min(self.spot.outer_angle - 1.);
                    ui.add(
                        Slider::new(&mut self.spot.inner_angle, 1.0..=self.spot.outer_angle - 1.).text("Inner cone"),
                    );
                }
                ui.label("Drag to orbit, scroll to zoom, and click an object to select it.");
                ui.separator();
                ui.label("Scene file: studio-scene.gvscene");
            });
        });
        if self.assets_open {
            let mut repair_request = None;
            Panel::bottom("scene_assets").resizable(true).default_size(150.).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("Assets");
                    ui.add(
                        TextEdit::singleline(&mut self.asset_filter)
                            .hint_text("Search · type:mesh · ext:glb · size:>1024"),
                    )
                    .on_hover_text("Filter by name, type, extension or size in bytes. Combine filters with spaces.");
                    if ui.button("Refresh").clicked() {
                        self.asset_index.refresh();
                        self.meshes.refresh();
                        self.asset_validation = None;
                        #[cfg(feature = "native")]
                        {
                            self.terrain_route = None;
                        }
                    }
                    if ui.button("Save asset IDs").clicked() {
                        self.status = match self.asset_index.save_registry() {
                            Ok(()) => "Asset registry saved to assets/asset-registry.json".into(),
                            Err(error) => error,
                        };
                    }
                });
                let query = self.asset_filter.trim().to_lowercase();
                ui.add_enabled_ui(!self.playing, |ui| {
                    ScrollArea::vertical().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.strong("Meshes · assets/meshes");
                            let available = self.objects.len() < 4096 && self.terrain_brush.is_none();
                            if ui.add_enabled(available, Button::new("New terrain")).clicked() {
                                self.terrain_brush =
                                    Some(studio_terrain::TerrainBrush::new(None, gv_editor::Cell::default()));
                            }
                        });
                        if ui.button("Preflight referenced assets").clicked() {
                            self.asset_validation = Some(self.asset_index.export_asset_preflight(&self.objects));
                        }
                        if let Some(missing_meshes) = &self.asset_validation {
                            if missing_meshes.is_empty() {
                                ui.colored_label(Color32::from_rgb(75, 205, 125), "Referenced mesh assets: valid");
                            } else {
                                let shown = missing_meshes.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
                                ui.colored_label(
                                    Color32::from_rgb(245, 178, 72),
                                    format!(
                                        "{} project asset issue(s): {}{}",
                                        missing_meshes.len(),
                                        shown,
                                        if missing_meshes.len() > 8 { " …" } else { "" }
                                    ),
                                );
                                if missing_meshes.len() > 8 {
                                    ui.collapsing("Show all project asset issues", |ui| {
                                        let row_height = ui.text_style_height(&TextStyle::Body);
                                        ScrollArea::vertical().max_height(120.).show_rows(
                                            ui,
                                            row_height,
                                            missing_meshes.len(),
                                            |ui, rows| {
                                                for row in rows {
                                                    ui.label(&missing_meshes[row]);
                                                }
                                            },
                                        );
                                    });
                                }
                            }
                        }
                        let missing_references = self.asset_index.missing_mesh_references(&self.objects);
                        let replacement_names =
                            self.asset_index.meshes().into_iter().map(|entry| entry.name.clone()).collect::<Vec<_>>();
                        if !missing_references.is_empty() {
                            ui.collapsing("Repair missing mesh references", |ui| {
                                if replacement_names.is_empty() {
                                    ui.weak("Import a valid mesh into this project before repairing references.");
                                } else {
                                    for missing in &missing_references {
                                        let state_id = ui.make_persistent_id(("mesh-reference-repair", missing));
                                        let mut replacement = ui
                                            .data_mut(|data| data.get_temp::<String>(state_id))
                                            .filter(|name| replacement_names.contains(name))
                                            .unwrap_or_else(|| replacement_names[0].clone());
                                        ui.horizontal(|ui| {
                                            ui.label(missing);
                                            ComboBox::from_id_salt(state_id).selected_text(&replacement).show_ui(
                                                ui,
                                                |ui| {
                                                    for name in &replacement_names {
                                                        ui.selectable_value(&mut replacement, name.clone(), name);
                                                    }
                                                },
                                            );
                                            if ui.button("Replace references").clicked() {
                                                repair_request = Some((missing.clone(), replacement.clone()));
                                            }
                                        });
                                        ui.data_mut(|data| data.insert_temp(state_id, replacement));
                                    }
                                    ui.small("Replacement updates every matching scene reference and can be undone.");
                                }
                            });
                        }
                        ui.small("Drop a supported file onto Studio or enter its path here.");
                        let mut import_path = None;
                        let mut reimport = false;
                        ui.horizontal(|ui| {
                            let path =
                                ui.add(TextEdit::singleline(&mut self.asset_import_path).hint_text("Source file path"));
                            let enter = path.lost_focus() && ui.input(|input| input.key_pressed(Key::Enter));
                            if ui.button("Import file").clicked() || enter {
                                import_path =
                                    Some(std::path::PathBuf::from(normalize_project_path(&self.asset_import_path)));
                            } else if ui.button("Reimport existing").clicked() {
                                reimport = true;
                                import_path =
                                    Some(std::path::PathBuf::from(normalize_project_path(&self.asset_import_path)));
                            }
                        });
                        if let Some(path) = import_path {
                            let result =
                                if reimport { self.reimport_mesh_file(&path) } else { self.import_mesh_file(&path) };
                            match result {
                                Ok(name) => {
                                    self.status =
                                        format!("{} {name}", if reimport { "Reimported" } else { "Imported" });
                                    self.asset_import_path.clear();
                                }
                                Err(error) => self.status = error,
                            }
                        }
                        let mut add = None;
                        ui.horizontal_wrapped(|ui| {
                            let mesh_entries = self.asset_index.meshes();
                            let mut matches = mesh_entries
                                .iter()
                                .filter(|entry| studio_mesh::asset_matches(entry, &query))
                                .peekable();
                            if matches.peek().is_none() {
                                ui.weak("No matching meshes");
                            }
                            for entry in matches {
                                if ui
                                    .add_enabled(self.objects.len() < 4096, Button::new(format!("Add {}", entry.name)))
                                    .on_hover_text(format!(
                                        "ID {} · {} bytes · modified {:?}",
                                        entry.id, entry.size, entry.modified
                                    ))
                                    .clicked()
                                {
                                    add = Some(entry.name.clone());
                                }
                            }
                        });
                        if let Some(name) = add {
                            self.add_mesh(name);
                        }
                        ui.separator();
                        ui.strong("Scenes · assets/scenes");
                        ui.horizontal(|ui| {
                            ui.text_edit_singleline(&mut self.asset_name);
                            let path = scene_asset_path(&self.asset_name);
                            if ui
                                .add_enabled(path.as_ref().is_some_and(|p| !p.exists()), Button::new("Save new scene"))
                                .clicked()
                            {
                                if let Some(path) = path {
                                    let result = std::fs::create_dir_all("assets/scenes").and_then(|_| {
                                        save_scene_at(&self.objects, self.sun, self.point, self.spot, &path)
                                    });
                                    self.status = match result {
                                        Ok(()) => {
                                            self.asset_index.refresh();
                                            "Scene asset saved".into()
                                        }
                                        Err(error) => error.to_string(),
                                    };
                                }
                            }
                        });
                        let mut open = None;
                        let scene_entries = self.asset_index.scenes();
                        let mut matches =
                            scene_entries.iter().filter(|entry| studio_mesh::asset_matches(entry, &query)).peekable();
                        if matches.peek().is_none() {
                            ui.weak("No matching scenes");
                        }
                        for entry in matches {
                            if ui
                                .button(&entry.name)
                                .on_hover_text(format!(
                                    "ID {} · {} bytes · modified {:?}",
                                    entry.id, entry.size, entry.modified
                                ))
                                .clicked()
                            {
                                open = Some(entry.path.clone());
                            }
                        }
                        if let Some(path) = open {
                            self.request_scene_load(path);
                        }
                    });
                });
            });
            if let Some((missing, replacement)) = repair_request {
                self.status = match self.repair_mesh_references(&missing, &replacement) {
                    Ok(count) => format!("Repaired {count} reference(s): {missing} → {replacement}"),
                    Err(error) => error,
                };
            }
        }
        if let Some(previous) = &before {
            if world_transforms(&self.objects).is_none() {
                self.objects.clone_from(previous);
                self.status = "Transform exceeds scene limits".into();
            }
        }
        CentralPanel::default().show(ui, |ui| {
            let (r, p) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
            let aspect = r.rect.width() / r.rect.height().max(1.);
            let frame_all = std::mem::take(&mut self.frame_all);
            if frame_all || std::mem::take(&mut self.frame_selection) {
                let transforms = world_transforms(&self.objects).expect("validated scene");
                self.meshes.update(&self.objects, &transforms);
                let selected_bounds = self
                    .objects
                    .iter()
                    .zip(transforms)
                    .enumerate()
                    .filter(|(i, (object, _))| {
                        frame_all || *i == self.selected || self.extra_selection.contains(&object.id)
                    })
                    .map(|(_, (object, transform))| self.meshes.bounds(object, transform).unwrap_or(transform));
                if let Some((focus, distance)) = selection_frame(selected_bounds, aspect) {
                    self.focus = focus;
                    self.distance = distance;
                }
            }
            if r.hovered() && !self.playing {
                self.distance =
                    (self.distance * (-ctx.input(|i| i.smooth_scroll_delta.y) * 0.003).exp()).clamp(2., 5000.);
            }
            if r.hovered() && !self.playing && !ctx.egui_wants_keyboard_input() {
                let (forward, backward, left, right, down, up, fast) = ctx.input(|input| {
                    (
                        input.key_down(Key::W),
                        input.key_down(Key::S),
                        input.key_down(Key::A),
                        input.key_down(Key::D),
                        input.key_down(Key::Q),
                        input.key_down(Key::E),
                        input.modifiers.shift,
                    )
                });
                let horizontal = (forward as i8 - backward as i8) as f32;
                let lateral = (right as i8 - left as i8) as f32;
                let vertical = (up as i8 - down as i8) as f32;
                let movement = camera_fly_direction(self.yaw, horizontal, lateral, vertical);
                if movement != Vec3::ZERO {
                    let speed = self.distance * if fast { 2.4 } else { 0.8 };
                    self.focus += movement.normalize() * speed * dt;
                    ctx.request_repaint();
                }
            }
            if r.hovered() && !self.playing {
                let (pointer_delta, look, pan) = ctx.input(|input| {
                    (
                        input.pointer.delta(),
                        input.pointer.button_down(PointerButton::Secondary),
                        input.pointer.button_down(PointerButton::Middle),
                    )
                });
                if look {
                    self.yaw -= pointer_delta.x * 0.009;
                    self.pitch = (self.pitch + pointer_delta.y * 0.009).clamp(0.05, 1.53);
                }
                if pan {
                    let direction = Vec3::new(
                        -self.yaw.sin() * self.pitch.cos(),
                        -self.pitch.sin(),
                        -self.yaw.cos() * self.pitch.cos(),
                    );
                    let right = direction.cross(Vec3::Y).normalize_or_zero();
                    let up = right.cross(direction).normalize_or_zero();
                    let scale = self.distance / r.rect.height().max(1.) * 1.7;
                    self.focus += (-right * pointer_delta.x + up * pointer_delta.y) * scale;
                }
            }
            if !world_transforms_into(&self.objects, &mut self.transform_scratch) {
                self.status = "Could not resolve scene transforms".into();
                return;
            }
            let active_camera = self.active_camera();
            let (camera, target) = active_camera.unwrap_or((
                PlayCamera { yaw: self.yaw, pitch: self.pitch, distance: self.distance, fov: 60. },
                self.focus,
            ));
            let eye = camera.eye(target);
            if let Some(recording) = self.camera_recording.as_mut() {
                if let Err(error) = recording.sample(eye.x, eye.z) {
                    self.camera_recording = None;
                    self.status = format!("Camera recording failed: {error}");
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_millis(16));
                }
            }
            let view = Mat4::look_at_rh(eye, target, Vec3::Y);
            let distance = camera.distance;
            let fov = active_camera.map(|(camera, _)| camera.fov);
            let project = |v: Vec3| {
                let q = view.transform_point3(v);
                let factor = if let Some(fov) = fov {
                    0.5 / ((0.5 * fov.to_radians()).tan() * (-q.z).max(0.01))
                } else {
                    0.85 / distance
                };
                r.rect.center() + vec2(q.x, -q.y) * (r.rect.height() * factor)
            };
            let selected_transform = self.transform_scratch.output[self.selected];
            let selected_position = selected_transform.position;
            let origin = project(selected_position);
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let gizmo_len = self.distance * 0.12;
            let ends = axes.map(|a| {
                let axis = if self.tool == Tool::Scale { selected_transform.rotation * a } else { a };
                project(selected_position + axis * gizmo_len)
            });
            let rings = (!self.playing && self.tool == Tool::Rotate).then(|| {
                axes.map(|axis| {
                    let u = if axis.x > 0.5 { Vec3::Y } else { Vec3::X };
                    let v = axis.cross(u);
                    (0..=64)
                        .map(|j| {
                            let angle = std::f32::consts::TAU * j as f32 / 64.;
                            project(selected_position + (u * angle.cos() + v * angle.sin()) * gizmo_len)
                        })
                        .collect::<Vec<_>>()
                })
            });
            if r.drag_started_by(PointerButton::Primary) && ui.input(|i| i.modifiers.shift) && !self.playing {
                self.marquee_start = ui.input(|i| i.pointer.press_origin());
                self.marquee_additive = true;
            }
            if r.drag_started_by(PointerButton::Primary)
                && self.marquee_start.is_none()
                && self.tool != Tool::Select
                && !self.playing
            {
                self.snap_remainder = 0.;
                if let Some(pointer) = r.interact_pointer_pos() {
                    self.active_axis = (0..3)
                        .filter_map(|i| {
                            if self.tool == Tool::Rotate {
                                let (distance, _) = nearest_ring_segment(&rings.as_ref()?[i], pointer);
                                return (distance < 12.).then_some((i, distance));
                            }
                            let d = ends[i] - origin;
                            let t = ((pointer - origin).dot(d) / d.length_sq().max(0.001)).clamp(0., 1.);
                            let distance = pointer.distance(origin + d * t);
                            (distance < 14. && t > 0.12).then_some((i, distance))
                        })
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|v| v.0);
                }
            }
            if !self.playing && r.dragged_by(PointerButton::Primary) && self.marquee_start.is_none() {
                if let Some(i) = self.active_axis {
                    let d = ends[i] - origin;
                    let delta = r.drag_delta().dot(d) / d.length_sq().max(0.001) * gizmo_len;
                    match self.tool {
                        Tool::Move => {
                            let delta = if self.snap_enabled {
                                snap_delta(&mut self.snap_remainder, delta, self.grid_step)
                            } else {
                                delta
                            };
                            edit_selection_with_scratch(
                                &mut self.objects,
                                self.selected,
                                &self.extra_selection,
                                Tool::Move,
                                i,
                                delta,
                                &mut self.transform_scratch,
                            );
                        }
                        Tool::Scale => {
                            let amount = delta / selected_transform.scale[i].max(0.000001);
                            edit_selection_with_scratch(
                                &mut self.objects,
                                self.selected,
                                &self.extra_selection,
                                Tool::Scale,
                                i,
                                amount,
                                &mut self.transform_scratch,
                            );
                        }
                        Tool::Rotate => {
                            let pointer = r.interact_pointer_pos().unwrap_or(origin);
                            let (_, tangent) = nearest_ring_segment(&rings.as_ref().unwrap()[i], pointer);
                            let angle = r.drag_delta().dot(tangent) / tangent.length_sq().max(0.01)
                                * std::f32::consts::TAU
                                / 64.;
                            let angle = if self.snap_enabled {
                                snap_delta(&mut self.snap_remainder, angle, 15_f32.to_radians())
                            } else {
                                angle
                            };
                            edit_selection_with_scratch(
                                &mut self.objects,
                                self.selected,
                                &self.extra_selection,
                                Tool::Rotate,
                                i,
                                angle,
                                &mut self.transform_scratch,
                            );
                        }
                        Tool::Select => {}
                    }
                } else {
                    self.yaw -= r.drag_delta().x * 0.009;
                    self.pitch = (self.pitch + r.drag_delta().y * 0.009).clamp(0.05, 1.53);
                }
            }
            if r.drag_stopped() {
                self.active_axis = None;
                self.snap_remainder = 0.;
            }
            p.rect_filled(r.rect, 0., Color32::from_rgb(27, 37, 48));
            if !self.playing {
                for i in -30..=30 {
                    let x = i as f32;
                    for (a, b) in [(Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X)] {
                        p.line_segment(
                            [project(a * x - b * 30.), project(a * x + b * 30.)],
                            Stroke::new(1.0_f32, Color32::from_rgb(49, 66, 80)),
                        );
                    }
                }
            }
            self.meshes.update(&self.objects, &self.transform_scratch.output);
            self.viewport_bounds.clear();
            if self.viewport_bounds.try_reserve(self.transform_scratch.output.len()).is_err() {
                self.status = "Viewport transform buffer allocation failed".into();
                return;
            }
            self.viewport_bounds.extend(
                self.objects
                    .iter()
                    .zip(&self.transform_scratch.output)
                    .map(|(object, &transform)| self.meshes.bounds(object, transform).unwrap_or(transform)),
            );
            if self.gpu.is_none() && !self.gpu_failed {
                match self
                    .gpu_state
                    .as_ref()
                    .ok_or_else(|| "Studio GPU renderer unavailable".to_string())
                    .and_then(studio_gpu::GpuViewport::new)
                {
                    Ok(mut gpu) => {
                        if let Err(error) = gpu.set_screen_attachment_budget(self.screen_attachment_budget.bytes()) {
                            self.status = format!("Saved screen attachment budget was not applied: {error}");
                            self.screen_attachment_budget = ScreenAttachmentBudget::Unlimited;
                            let _ = self.screen_attachment_budget.save();
                        }
                        if let Err(error) = gpu.set_renderer_gpu_payload_budget(self.renderer_payload_budget.bytes()) {
                            self.status = format!("Saved renderer payload budget was not applied: {error}");
                            self.renderer_payload_budget = RendererPayloadBudget::Unlimited;
                            let _ = self.renderer_payload_budget.save();
                        }
                        self.gpu = Some(gpu);
                    }
                    Err(error) => {
                        self.gpu_failed = true;
                        self.status = format!("GPU viewport unavailable: {error}");
                    }
                }
            }
            if let Some(error) = &self.meshes.error {
                self.status = error.clone();
            }
            let mut gpu_image = None;
            if let Some(gpu) = &mut self.gpu {
                use gv_render_wgpu::BoxInstance;
                if self.uploaded_mesh_revision != Some(self.meshes.revision) {
                    match gpu.upload_mesh(&self.meshes.vertices, &self.meshes.indices, &self.meshes.sections) {
                        Ok(()) => self.uploaded_mesh_revision = Some(self.meshes.revision),
                        Err(error) => self.status = error,
                    }
                }
                self.viewport_boxes.clear();
                let Some(box_capacity) = self.transform_scratch.output.len().checked_add(123) else {
                    self.status = "Viewport instance count overflow".into();
                    return;
                };
                if self.viewport_boxes.try_reserve(box_capacity).is_err() {
                    self.status = "Viewport instance buffer allocation failed".into();
                    return;
                }
                let identity = [0., 0., 0., 1.];
                if !self.playing && !self.objects.iter().any(Object::is_terrain) {
                    self.viewport_boxes.push(BoxInstance {
                        center: [0., -0.07, 0.],
                        half_size: [30., 0.05, 30.],
                        material: [0.035, 0.045, 0.055, 0.],
                        rotation: identity,
                    });
                    for i in -30..=30 {
                        let x = i as f32;
                        for (center, half_size) in
                            [([x, -0.012, 0.], [0.008, 0.005, 30.]), ([0., -0.012, x], [30., 0.005, 0.008])]
                        {
                            self.viewport_boxes.push(BoxInstance {
                                center,
                                half_size,
                                material: [0.09, 0.12, 0.15, 0.],
                                rotation: identity,
                            });
                        }
                    }
                }
                for (i, transform) in self.transform_scratch.output.iter().enumerate() {
                    if self.meshes.bounds(&self.objects[i], *transform).is_some() {
                        continue;
                    }
                    let selected =
                        !self.playing && (i == self.selected || self.extra_selection.contains(&self.objects[i].id));
                    self.viewport_boxes.push(BoxInstance {
                        center: transform.position.to_array(),
                        half_size: (transform.scale * 0.5).to_array(),
                        material: if selected {
                            let [r, g, b, e] = self.objects[i].material;
                            [r * 0.8 + 0.2, g * 0.8 + 0.084, b * 0.8 + 0.012, e]
                        } else {
                            self.objects[i].material
                        },
                        rotation: transform.rotation.to_array(),
                    });
                }
                let azimuth = self.sun.azimuth.to_radians();
                let elevation = self.sun.elevation.to_radians();
                let sun = [
                    elevation.cos() * azimuth.cos(),
                    elevation.sin(),
                    elevation.cos() * azimuth.sin(),
                    self.sun.intensity,
                ];
                let lights = studio_gpu::ViewportLights {
                    sun,
                    ambient: self.sun.ambient,
                    shadow_bias: self.sun.shadow_bias,
                    shadow_radius: self.sun.shadow_radius,
                    exposure_ev: self.sun.exposure_ev,
                    tone_mapper: self.sun.tone_mapper,
                    point: self.point.light(),
                    spot: self.spot.light(),
                };
                gpu.set_render_resolution(self.render_resolution.size());
                gpu.set_render_quality(self.render_quality.0);
                gpu.play_fov = fov;
                match gpu.render(&ctx, &self.viewport_boxes, view, eye, [distance, aspect], lights) {
                    Ok(image) => gpu_image = image,
                    Err(error) => {
                        self.gpu_failed = true;
                        self.status = format!("GPU viewport unavailable: {error}");
                    }
                }
                if let Some(error) = gpu.take_resolution_error() {
                    self.status = error;
                }
            }
            if self.gpu_failed {
                self.gpu = None;
            }
            if let Some(texture) = gpu_image {
                p.image(texture, r.rect, Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)), Color32::WHITE);
                if self.playing {
                    return;
                }
            }
            if !self.playing {
                let navigation_hint = Rect::from_min_size(r.rect.left_top() + vec2(8., 8.), vec2(540., 25.));
                p.rect_filled(navigation_hint, 5., Color32::from_black_alpha(165));
                p.text(
                    navigation_hint.left_center() + vec2(7., 0.),
                    Align2::LEFT_TOP,
                    "WASD move · Q/E lower/raise · Shift fast · RMB look · MMB pan · F frame · wheel zoom",
                    FontId::proportional(12.),
                    Color32::from_gray(190),
                );
            }
            if let Some(start) = self.marquee_start {
                if let Some(pointer) = r.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.latest_pos())) {
                    let rect = Rect::from_two_pos(start, pointer);
                    p.rect_filled(rect, 0., Color32::from_rgba_unmultiplied(80, 160, 255, 35));
                    p.rect_stroke(rect, 0., Stroke::new(1.0_f32, Color32::LIGHT_BLUE), StrokeKind::Inside);
                    if r.drag_stopped() {
                        let selected: Vec<_> = self
                            .viewport_bounds
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &bound)| projected_bounds_overlap(bound, rect, project).then_some(i))
                            .collect();
                        apply_marquee_selection(
                            &self.objects,
                            &mut self.selected,
                            &mut self.extra_selection,
                            &selected,
                            self.marquee_additive,
                        );
                    }
                }
                if r.drag_stopped() {
                    self.marquee_start = None;
                    self.marquee_additive = false;
                }
            }
            // The viewport projection is orthographic. Query in world space so
            // imported meshes are selected using their actual triangles.
            if r.clicked() && !self.playing && self.tool == Tool::Select {
                if let Some(pointer) = r.interact_pointer_pos() {
                    let pixel = pointer - r.rect.center();
                    let units_per_pixel = distance / (r.rect.height() * 0.85);
                    let camera_to_world = view.inverse();
                    let right = camera_to_world.transform_vector3(Vec3::X);
                    let up = camera_to_world.transform_vector3(Vec3::Y);
                    let ray = gv_physics::Ray {
                        origin: eye + right * pixel.x * units_per_pixel - up * pixel.y * units_per_pixel,
                        direction: (self.focus - eye).normalize_or_zero(),
                        max_distance: 100_000.,
                    };
                    let hit = self
                        .objects
                        .iter()
                        .zip(&self.transform_scratch.output)
                        .enumerate()
                        .filter_map(|(i, (object, &transform))| {
                            self.meshes.raycast_object(object, transform, ray).map(|distance| (i, distance))
                        })
                        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                    if let Some((index, _)) = hit {
                        let additive = ui.input(|input| input.modifiers.ctrl || input.modifiers.command);
                        self.select_object(index, additive);
                    }
                }
            }
            self.viewport_faces.clear();
            if self.viewport_faces.try_reserve(self.viewport_bounds.len().saturating_mul(3)).is_err() {
                self.status = "Viewport face buffer allocation failed".into();
                return;
            }
            for (i, bound) in self.viewport_bounds.iter().enumerate() {
                for axis in 0..3 {
                    let mut n = Vec3::ZERO;
                    let local_eye = bound.rotation.inverse() * (eye - bound.position);
                    n[axis] = if local_eye[axis] >= 0. { 1. } else { -1. };
                    let mut u = Vec3::ZERO;
                    u[(axis + 1) % 3] = 1.;
                    let v = n.cross(u);
                    let c = bound.position + bound.rotation * (n * bound.scale * 0.5);
                    let corners = [-u - v, u - v, u + v, -u + v].map(|d| c + bound.rotation * (d * bound.scale * 0.5));
                    if fov.is_some() && corners.iter().any(|&point| view.transform_point3(point).z >= -0.01) {
                        continue;
                    }
                    let pts = corners.map(project);
                    self.viewport_faces.push((view.transform_point3(c).z, i, axis, pts));
                }
            }
            self.viewport_faces.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, i, axis, pts) in &self.viewport_faces {
                let selected =
                    !self.playing && (i == self.selected || self.extra_selection.contains(&self.objects[i].id));
                let color = if selected { Color32::from_rgb(255, 167, 60) } else { Color32::from_rgb(119, 176, 201) };
                if gpu_image.is_none() {
                    p.add(Shape::convex_polygon(
                        pts.to_vec(),
                        color.gamma_multiply([0.62, 1., 0.82][axis]),
                        Stroke::new(1.0_f32, if selected { Color32::GOLD } else { Color32::from_black_alpha(80) }),
                    ));
                }
            }
            if gpu_image.is_some() {
                for (i, object) in self.objects.iter().enumerate() {
                    if object.mesh.is_none() || (i != self.selected && !self.extra_selection.contains(&object.id)) {
                        continue;
                    }
                    let t = self.viewport_bounds[i];
                    let corners: Vec<_> = (0..8)
                        .map(|bits| {
                            let local = Vec3::new(
                                if bits & 1 == 0 { -0.5 } else { 0.5 },
                                if bits & 2 == 0 { -0.5 } else { 0.5 },
                                if bits & 4 == 0 { -0.5 } else { 0.5 },
                            ) * t.scale;
                            project(t.position + t.rotation * local)
                        })
                        .collect();
                    for a in 0..8 {
                        for bit in [1, 2, 4] {
                            if a & bit == 0 {
                                p.line_segment([corners[a], corners[a | bit]], Stroke::new(1.5_f32, Color32::GOLD));
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "native")]
            if let Some((id, route)) = &self.terrain_route {
                if self.objects[self.selected].id == *id {
                    let transform = self.transform_scratch.output[self.selected];
                    let local_to_view = |point: [f32; 3]| {
                        project(transform.position + transform.rotation * (Vec3::from(point) * transform.scale))
                    };
                    let mut route_points = route.iter().copied().map(local_to_view);
                    if let Some(mut previous) = route_points.next() {
                        for point in route_points {
                            p.line_segment([previous, point], Stroke::new(2.5_f32, Color32::YELLOW));
                            previous = point;
                        }
                    }
                    for endpoint in route.first().into_iter().chain(route.last()) {
                        p.circle_filled(local_to_view(*endpoint), 4., Color32::WHITE);
                    }
                }
            }
            if self.tool != Tool::Select && !self.playing {
                for (i, color) in [Color32::RED, Color32::GREEN, Color32::LIGHT_BLUE].into_iter().enumerate() {
                    if self.tool == Tool::Rotate {
                        p.add(Shape::line(rings.as_ref().unwrap()[i].clone(), Stroke::new(2.0_f32, color)));
                        continue;
                    }
                    p.line_segment([origin, ends[i]], Stroke::new(3.0_f32, color));
                    if self.tool == Tool::Scale {
                        p.rect_filled(Rect::from_center_size(ends[i], vec2(9., 9.)), 0., color);
                    } else {
                        p.circle_filled(ends[i], 5., color);
                    }
                }
            }
        });
        self.draw_terrain_brush(&ctx);
        if self.script_open {
            studio_script::editor(
                &ctx,
                &mut self.script_open,
                &mut self.objects[self.selected],
                self.playing.then_some((&mut self.scripts, self.selected)),
            );
        }
        if paste_to_selection {
            if let Some((material, factors)) = self.material_clipboard {
                for (index, object) in self.objects.iter_mut().enumerate() {
                    if index == self.selected || self.extra_selection.contains(&object.id) {
                        object.material = material;
                        object.pbr_override = factors;
                    }
                }
            }
        }
        if let Some(previous) = before.filter(|_| !restored) {
            self.record_edit(previous, pointer_down);
        }
        if restored {
            self.extra_selection.clear();
            #[cfg(feature = "native")]
            {
                self.terrain_route = None;
            }
        }
        if self.smoke {
            ctx.send_viewport_cmd(ViewportCommand::Close)
        }
    }
}

fn optional_studio_gpu_features(supported: wgpu::Features) -> wgpu::Features {
    supported & wgpu::Features::TIMESTAMP_QUERY
}

fn initial_studio() -> Studio {
    let app = Studio {
        project: None,
        project_dialog: None,
        migration_backup_dialog: None,
        pending_migration_restore: None,
        pending_scene_change: None,
        saved_scene: None,
        pending_recovery: None,
        last_recovery_checkpoint: std::time::Instant::now(),
        cached_scene_dirty: false,
        last_scene_dirty_check: std::time::Instant::now(),
        palette_open: false,
        palette_query: String::new(),
        palette_command: None,
        animation_preview: studio_animation::AnimationPreview::default(),
        #[cfg(all(windows, feature = "audio"))]
        audio_preview: studio_audio::AudioPreview::default(),
        camera_recording: None,
        material_clipboard: None,
        extra_selection: std::collections::HashSet::new(),
        objects: [(-3., 2.), (0., 3.), (3., 1.)]
            .into_iter()
            .enumerate()
            .map(|(i, (x, h))| Object {
                id: uuid::Uuid::new_v4(),
                parent: None,
                rotation: Quat::IDENTITY,
                mesh: None,
                material: DEFAULT_MATERIAL,
                pbr_override: None,
                dynamic_body: true,
                script: Default::default(),
                camera: None,
                name: format!("Cube {:02}", i + 1),
                position: Vec3::new(x, h / 2., 0.),
                size: Vec3::new(2., h, 2.),
            })
            .collect::<Vec<_>>(),
        pointer_edit_recorded: false,
        undo: Vec::new(),
        redo: Vec::new(),
        tool: Tool::Move,
        active_axis: None,
        snap_enabled: false,
        snap_remainder: 0.,
        grid_step: 0.5,
        marquee_start: None,
        marquee_additive: false,
        render_resolution: RenderResolution::load(),
        render_quality: StudioQuality::load(),
        screen_attachment_budget: ScreenAttachmentBudget::load(),
        renderer_payload_budget: RendererPayloadBudget::load(),
        gpu: None,
        gpu_state: None,
        gpu_failed: false,
        assets_open: false,
        asset_index: studio_mesh::AssetIndex::default(),
        asset_validation: None,
        asset_name: String::new(),
        asset_filter: String::new(),
        asset_import_path: String::new(),
        meshes: studio_mesh::MeshLibrary::default(),
        transform_scratch: TransformScratch::default(),
        viewport_bounds: Vec::new(),
        viewport_faces: Vec::new(),
        viewport_boxes: Vec::new(),
        pose_positions: Vec::new(),
        pose_rotations: Vec::new(),
        terrain_brush: None,
        #[cfg(feature = "native")]
        terrain_route: None,
        #[cfg(feature = "native")]
        route_endpoints: [glam::UVec2::splat(2), glam::UVec2::splat(29)],
        uploaded_mesh_revision: None,
        selected: 1,
        yaw: 0.6,
        pitch: 0.52,
        distance: 11.,
        sun: SunSettings::default(),
        point: PointSettings::default(),
        spot: SpotSettings::default(),
        focus: Vec3::Y,
        frame_selection: false,
        frame_all: false,
        smoke: std::env::args().any(|s| s == "--smoke"),
        script_open: false,
        scripts: Default::default(),
        #[cfg(not(feature = "native"))]
        contact_pairs: Vec::new(),
        interact_key: Key::Space,
        playing: false,
        snapshot: None,
        paused: false,
        step_requested: false,
        status: String::new(),
        last: std::time::Instant::now(),
        #[cfg(feature = "native")]
        physics: None,
        clock: gv_core::FixedClock::new(std::time::Duration::from_nanos(7_812_500), 8),
        #[cfg(not(feature = "native"))]
        box_physics: None,
    };
    let mut app = app;
    app.saved_scene = Some(app.scene_document());
    app
}

fn main() -> eframe::Result {
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    if arguments.first().is_some_and(|arg| arg == "--check-project") {
        let Some(path) = arguments.get(1) else {
            eprintln!("Missing project folder after --check-project");
            std::process::exit(2);
        };
        match check_project_startup(std::path::Path::new(path)) {
            Ok(summary) => println!("{summary}"),
            Err(error) => {
                eprintln!("Could not open startup project: {error}");
                std::process::exit(2);
            }
        }
        return Ok(());
    }

    let mut app = initial_studio();
    let mut args = arguments.into_iter();
    while let Some(arg) = args.next() {
        if arg == "--project" {
            let result = args.next().ok_or_else(|| "Missing project folder".to_owned()).and_then(|path| {
                let root = studio_project::open(std::path::Path::new(&path))?;
                let scene = load_scene_at(&studio_project::scene_path(&root)).map_err(|error| error.to_string())?;
                app.activate_project(root, scene)
            });
            if let Err(error) = result {
                eprintln!("Could not open startup project: {error}");
                app.status = format!("Could not open startup project: {error}");
            }
        }
        if arg == "--scene" {
            match args
                .next()
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))
                .and_then(|path| load_scene_at(std::path::Path::new(&path)))
            {
                Ok(scene) => {
                    app.objects = scene.objects;
                    app.sun = scene.sun;
                    app.point = scene.point;
                    app.spot = scene.spot;
                    app.saved_scene = Some(app.scene_document());
                    app.selected = 0;
                    app.frame_selection = true;
                    app.frame_all = true;
                }
                Err(error) => {
                    eprintln!("Could not load startup scene: {error}");
                    app.status = format!("Could not load startup scene: {error}");
                }
            }
        }
    }
    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(setup) = &mut wgpu_options.wgpu_setup {
        let device_descriptor = std::sync::Arc::clone(&setup.device_descriptor);
        setup.device_descriptor = std::sync::Arc::new(move |adapter| {
            let mut descriptor = device_descriptor(adapter);
            descriptor.required_features |= optional_studio_gpu_features(adapter.features());
            descriptor
        });
    }
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default().with_inner_size([1920., 1080.]).with_maximized(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };
    eframe::run_native(
        "G-VISION Studio",
        options,
        Box::new(move |cc| {
            let mut app = app;
            app.gpu_state = cc.wgpu_render_state.clone();
            Ok(Box::new(app))
        }),
    )
}

fn check_project_startup(path: &std::path::Path) -> Result<String, String> {
    let root = studio_project::open(path)?;
    let scene = load_scene_at(&studio_project::scene_path(&root)).map_err(|error| error.to_string())?;
    let mut app = initial_studio();
    app.activate_project(root.clone(), scene)?;
    let asset_issues = app.asset_index.export_asset_preflight(&app.objects);
    if !asset_issues.is_empty() {
        return Err(format!("Project asset preflight failed: {}", asset_issues.join("; ")));
    }
    Ok(format!(
        "Opened project {} · {} scene object(s) · {} mesh asset(s)",
        root.display(),
        app.objects.len(),
        app.asset_index.meshes().len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_payload_budget_presets_have_stable_labels_and_bytes() {
        assert_eq!(
            RendererPayloadBudget::ALL.map(RendererPayloadBudget::label),
            ["Unlimited", "512 MiB", "1024 MiB", "2048 MiB", "4096 MiB",]
        );
        assert_eq!(
            RendererPayloadBudget::ALL.map(RendererPayloadBudget::bytes),
            [None, Some(512 << 20), Some(1024 << 20), Some(2048 << 20), Some(4096 << 20)]
        );
    }

    #[test]
    fn studio_requests_only_adapter_supported_optional_timestamp_queries() {
        let timestamp = wgpu::Features::TIMESTAMP_QUERY;
        assert_eq!(optional_studio_gpu_features(wgpu::Features::empty()), wgpu::Features::empty());
        assert_eq!(optional_studio_gpu_features(timestamp), timestamp);
        assert_eq!(optional_studio_gpu_features(timestamp | wgpu::Features::TEXTURE_COMPRESSION_BC), timestamp);
    }

    #[test]
    fn framing_centers_multiple_bounds_and_accounts_for_viewport_aspect() {
        let a = Transform { position: -Vec3::X * 8., ..Transform::IDENTITY };
        let b = Transform { position: Vec3::X * 12., ..Transform::IDENTITY };
        let (center, wide) = selection_frame([a, b].into_iter(), 1.5).unwrap();
        let (_, narrow) = selection_frame([a, b].into_iter(), 0.5).unwrap();
        assert_eq!(center, Vec3::X * 2.);
        assert!(narrow > wide);
        assert!(selection_frame(std::iter::empty(), 1.).is_none());
    }

    #[test]
    fn marquee_selects_projected_bounds_even_when_origin_is_outside() {
        let bounds = Transform { position: Vec3::ZERO, scale: Vec3::splat(10.), rotation: Quat::IDENTITY };
        let project = |point: Vec3| pos2(point.x, point.y);
        assert!(projected_bounds_overlap(bounds, Rect::from_min_max(pos2(4., 4.), pos2(6., 6.)), project));
        assert!(!projected_bounds_overlap(bounds, Rect::from_min_max(pos2(8., 8.), pos2(9., 9.)), project));
    }

    #[test]
    fn shift_marquee_adds_selection_and_normal_marquee_replaces_it() {
        let objects = vec![object(Vec3::ZERO, None), object(Vec3::X, None), object(Vec3::Y, None)];
        let mut primary = 0;
        let mut extra = std::collections::HashSet::new();
        extra.insert(objects[2].id);
        apply_marquee_selection(&objects, &mut primary, &mut extra, &[1], true);
        assert_eq!(primary, 0);
        assert!(extra.contains(&objects[1].id) && extra.contains(&objects[2].id));
        apply_marquee_selection(&objects, &mut primary, &mut extra, &[1, 2], false);
        assert_eq!(primary, 1);
        assert_eq!(extra, [objects[2].id].into_iter().collect());
        apply_marquee_selection(&objects, &mut primary, &mut extra, &[], false);
        assert!(extra.is_empty());
    }

    fn object(position: Vec3, parent: Option<uuid::Uuid>) -> Object {
        Object {
            id: uuid::Uuid::new_v4(),
            parent,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: DEFAULT_MATERIAL,
            pbr_override: None,
            dynamic_body: true,
            script: Default::default(),
            camera: None,
            name: "Cube".into(),
            position,
            size: Vec3::ONE,
        }
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn visual_script_project_edit_undo_reopen_play_step_and_stop() {
        let mut studio = initial_studio();
        studio.objects = starter_scene_objects();
        studio.saved_scene = Some(studio.scene_document());
        let before = studio.objects.clone();
        let links = "start,tint,0.2,0.3,0.4;space,impulse,0,6,0;fixed,pulse,1;space,tint,0,1,0";
        studio.objects[1].script = studio_script::decode(links).unwrap();
        studio.record_edit(before.clone(), false);
        assert!(studio.scene_is_dirty());
        assert!(studio.restore_edit(false));
        assert_eq!(studio.objects, before);
        assert!(!studio.scene_is_dirty());
        assert!(studio.restore_edit(true));
        let authored = studio.objects.clone();
        let root = std::env::temp_dir().join(format!("gv-script-{}", uuid::Uuid::new_v4()));
        let text = encode_scene_document(&authored, studio.sun, studio.point, studio.spot);
        assert!(text.starts_with("GVSC19\n"));
        assert_eq!(decode_scene_document(&text.replace('\n', "\r\n")).unwrap().objects, authored);
        studio_project::create(&root, &text).unwrap();
        studio.project = Some(studio_project::open(&root).unwrap());
        let path = studio.project_scene_path();
        save_scene_at(&authored, studio.sun, studio.point, studio.spot, &path).unwrap();
        studio.objects = before;
        studio.load_scene_from(&path);
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(studio.objects, authored);
        assert!(!studio.scene_is_dirty());
        let selected = studio.selected;
        for _ in 0..2 {
            studio.toggle_play();
            assert!(studio.playing);
            studio.advance_play(1. / 128.);
            assert_eq!(studio.objects[1].material[..3], [0.2, 0.3, 0.4]);
            assert!(studio.objects[1].material[3] > 0.);
            assert!(studio.objects[1].position.y < authored[1].position.y);
            studio.scripts.queue_space();
            studio.advance_play(0.);
            assert_eq!(studio.objects[1].material[..3], [0.2, 0.3, 0.4]);
            studio.advance_play(3. / 128.);
            assert_eq!(studio.objects[1].material[..3], [0., 1., 0.]);
            let vy = studio.box_physics.as_ref().unwrap().bodies()[1].velocity.y;
            assert!((5.0..6.0).contains(&vy), "impulse fired more or less than once");
            studio.paused = true;
            let paused = studio.objects.clone();
            studio.advance_play(0.04);
            assert_eq!(studio.objects, paused);
            studio.step_requested = true;
            studio.advance_play(0.04);
            assert!(studio.objects[1].position.y > paused[1].position.y);
            let stepped = studio.objects.clone();
            studio.advance_play(0.04);
            assert_eq!(studio.objects, stepped);
            assert!(!studio.scene_is_dirty());
            studio.toggle_play();
            assert!(!studio.playing && studio.snapshot.is_none() && studio.box_physics.is_none());
            assert_eq!(studio.objects, authored);
            assert_eq!(studio.selected, selected);
        }
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn script_breakpoint_and_node_step_hold_physics_until_fixed_tick_resumes() {
        use gv_core::visual_script::graph::{Comparison, Graph, Input, Node, Op, Value};
        use gv_core::visual_script::{Action, Condition, Event as ScriptEvent};

        let mut studio = initial_studio();
        studio.objects = starter_scene_objects();
        studio.objects[1].script = studio_script::Program::Graph(
            Graph::compile(
                &[Value::Bool(false)],
                &[
                    Node {
                        event: ScriptEvent::Start,
                        op: Op::Set { slot: 0, value: Input::Literal(Value::Bool(true)), next: Some(1) },
                    },
                    Node {
                        event: ScriptEvent::Start,
                        op: Op::Branch {
                            left: Input::Variable(0),
                            compare: Comparison::Equal,
                            right: Input::Literal(Value::Bool(true)),
                            yes: Some(2),
                            no: None,
                        },
                    },
                    Node {
                        event: ScriptEvent::Start,
                        op: Op::Act { condition: Condition::Always, action: Action::Emission(0.75), next: None },
                    },
                ],
            )
            .unwrap(),
        );
        studio.saved_scene = Some(studio.scene_document());
        let initial_y = studio.objects[1].position.y;

        studio.toggle_play();
        assert!(studio.playing);
        studio.scripts.set_breakpoint(1, 1, true);
        studio.advance_play(1. / 128.);
        assert_eq!(studio.scripts.paused_at(), Some((1, 1)));
        assert_eq!(studio.objects[1].position.y, initial_y);
        assert_eq!(studio.objects[1].material[3], DEFAULT_MATERIAL[3]);

        studio.scripts.step_one_node();
        studio.advance_play(0.);
        assert_eq!(studio.scripts.paused_at(), Some((1, 2)));
        assert_eq!(studio.scripts.node_hits(1, 1), Some(1));
        assert_eq!(studio.objects[1].position.y, initial_y);
        assert_eq!(studio.objects[1].material[3], DEFAULT_MATERIAL[3]);

        studio.scripts.continue_from_breakpoint();
        studio.paused = false;
        studio.advance_play(1. / 128.);
        assert_eq!(studio.objects[1].material[3], 0.75);
        assert!(studio.objects[1].position.y < initial_y);
        studio.toggle_play();
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn play_dispatches_contacts_from_physics_after_scene_reload() {
        let mut wall = object(Vec3::new(0., 2., 0.), None);
        wall.name = "Wall".into();
        wall.dynamic_body = false;
        let mut touching = object(Vec3::new(0.75, 2., 0.), None);
        touching.name = "Touching".into();
        touching.script = studio_script::decode("contact,tint,1,0,0").unwrap();
        let mut separate = object(Vec3::new(4., 2., 0.), None);
        separate.name = "Separate".into();
        separate.script = studio_script::decode("contact,tint,0,1,0").unwrap();
        let untouched = separate.material;

        let mut studio = initial_studio();
        studio.objects = vec![wall, touching, separate];
        studio.saved_scene = Some(studio.scene_document());
        let saved = encode_scene_document(&studio.objects, studio.sun, studio.point, studio.spot);
        let loaded = decode_scene_document(&saved).unwrap();
        assert_eq!(loaded.objects, studio.objects);
        let authored = loaded.objects.clone();
        studio.objects = loaded.objects.clone();

        studio.toggle_play();
        assert!(studio.playing);
        studio.advance_play(1. / 128.);
        assert_eq!(&studio.objects[1].material[..3], &DEFAULT_MATERIAL[..3]);
        studio.advance_play(1. / 128.);
        assert_eq!(&studio.objects[1].material[..3], &[1., 0., 0.]);
        assert_eq!(studio.objects[2].material, untouched);
        studio.toggle_play();
        assert_eq!(studio.objects, authored);
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn play_camera_persists_follows_and_restores_the_edit_view() {
        let mut studio = initial_studio();
        studio.objects = starter_scene_objects();
        studio.selected = 0;
        studio.attach_play_camera();
        studio.selected = 1;
        studio.attach_play_camera();
        assert!(studio.objects[0].camera.is_none());
        studio.objects[1].camera.as_mut().unwrap().fov = 72.;
        studio.objects[1].script = studio_script::decode("start,impulse,0,6,0").unwrap();
        let scene = encode_scene_document(&studio.objects, studio.sun, studio.point, studio.spot);
        let mut duplicate = studio.objects.clone();
        duplicate[0].camera = duplicate[1].camera;
        assert!(
            decode_scene_document(&encode_scene_document(&duplicate, studio.sun, studio.point, studio.spot)).is_err()
        );
        for invalid in ["NaN", "180", "60 45"] {
            assert!(decode_scene_document(&scene.replace(" 72\n", &format!(" {invalid}\n"))).is_err());
        }
        let loaded = decode_scene_document(&scene).unwrap();
        assert_eq!(loaded.objects, studio.objects);
        studio.objects = loaded.objects;
        studio.focus = Vec3::X;
        studio.distance = 300.;
        studio.selected = 0;
        studio.toggle_play();
        assert!(world_transforms_into(&studio.objects, &mut studio.transform_scratch));
        let (camera, target) = studio.active_camera().unwrap();
        assert_eq!(camera.fov, 72.);
        assert_eq!(target, studio.objects[1].position);
        studio.advance_play(0.03);
        assert!(world_transforms_into(&studio.objects, &mut studio.transform_scratch));
        let (_, moved) = studio.active_camera().unwrap();
        assert!(moved.y > target.y);
        assert!((camera.eye(moved) - camera.eye(target)).abs_diff_eq(moved - target, 0.00001));
        studio.toggle_play();
        assert!(studio.active_camera().is_none());
        assert_eq!((studio.focus, studio.distance), (Vec3::X, 300.));
        assert_eq!(studio.objects[1].position, target);
    }

    #[test]
    fn script_errors_reject_invalid_data_and_block_incompatible_play_without_edits() {
        let mut studio = initial_studio();
        studio.objects = starter_scene_objects();
        studio.objects[0].script = studio_script::decode("start,impulse,0,1,0").unwrap();
        let before = studio.objects.clone();
        studio.toggle_play();
        assert!(!studio.playing && studio.snapshot.is_none());
        assert!(studio.status.contains("Ground") && studio.status.contains("dynamic"));
        assert_eq!(studio.objects, before);
        let text = encode_scene_document(&before, studio.sun, studio.point, studio.spot);
        for bad in [
            "",
            "start,pulse,2",
            "space,emit,NaN",
            "fixed,impulse,0,1,0",
            "other,tint,1,0,0",
            "space,emit,0.3,0",
            "space,impulse,0,1",
            "start,emit,1;",
        ] {
            assert!(decode_scene_document(&text.replace("start,impulse,0,1,0", bad)).is_err(), "{bad}");
        }
        assert!(studio_script::decode(&["start,emit,1"; 17].join(";")).is_none());
        assert!(StudioCommand::VisualScript.matches("visual script"));
    }

    #[test]
    fn project_recovery_restores_unsaved_work_and_keeps_checkpoint_until_save() {
        let root = std::env::temp_dir().join(format!("gv-studio-recovery-{}", uuid::Uuid::new_v4()));
        let mut studio = initial_studio();
        studio.objects = starter_scene_objects();
        studio.saved_scene = Some(studio.scene_document());
        let saved = studio.scene_document();
        let saved_text = encode_scene_document(&saved.objects, saved.sun, saved.point, saved.spot);
        studio_project::create(&root, &saved_text).unwrap();
        studio.project = Some(root.clone());
        let mut recovered = saved.clone();
        recovered.objects[1].position.x += 3.0;
        let directory = studio_recovery::directory(Some(&root)).unwrap();
        studio_recovery::save(
            &directory,
            &encode_scene_document(&recovered.objects, recovered.sun, recovered.point, recovered.spot),
        )
        .unwrap();

        let checkpoint = load_project_recovery(&root).expect("valid recovery scene is found");
        studio.pending_recovery = Some(checkpoint.clone());
        studio.apply_recovery(checkpoint);
        assert_eq!(studio.objects, recovered.objects);
        assert!(studio.scene_is_dirty());

        let now = std::time::Instant::now();
        studio.last_recovery_checkpoint = now - std::time::Duration::from_secs(5);
        studio.checkpoint_recovery(now);
        assert_eq!(load_project_recovery(&root).unwrap().objects, recovered.objects);
        assert!(directory.exists());
        assert_eq!(load_scene_at(&studio_project::scene_path(&root)).unwrap().objects, saved.objects);
        let _ = studio_recovery::clear(&directory);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn studio_import_repairs_missing_project_mesh_after_relocation() {
        let workspace = std::env::temp_dir().join(format!("gv-studio-mesh-{}", uuid::Uuid::new_v4()));
        let project = workspace.join("Project");
        let moved = workspace.join("MovedProject");
        std::fs::create_dir_all(&workspace).unwrap();
        let source = workspace.join("sample.obj");
        std::fs::write(&source, b"v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();

        let mut studio = initial_studio();
        studio.project = Some(project.clone());
        studio.bind_project_asset_libraries(project.clone());
        let mut mesh_object = object(Vec3::ZERO, None);
        mesh_object.mesh = Some("sample.obj".into());
        mesh_object.pbr_override = Some([0.8, 0.2]);
        studio.objects = vec![mesh_object];
        studio.undo = vec![studio.objects.clone()];
        studio.redo = vec![vec![object(Vec3::new(3., 0., 0.), None)]];
        let undo_before_import = studio.undo.clone();
        let redo_before_import = studio.redo.clone();
        assert_eq!(studio.asset_index.missing_mesh_references(&studio.objects), ["sample.obj"]);
        studio.meshes.update(&studio.objects, &[Transform::IDENTITY]);
        assert!(studio.meshes.error.is_some());

        assert_eq!(studio.import_mesh_file(&source).unwrap(), "sample.obj");
        assert_eq!(
            studio.asset_index.meshes().iter().map(|entry| entry.name.as_str()).collect::<Vec<_>>(),
            ["sample.obj"]
        );
        assert!(studio.asset_index.missing_mesh_references(&studio.objects).is_empty());
        assert_eq!(studio.undo, undo_before_import);
        assert_eq!(studio.redo, redo_before_import);
        studio.meshes.update(&studio.objects, &[Transform::IDENTITY]);
        assert!(studio.meshes.error.is_none());
        assert!(!studio.meshes.vertices.is_empty());
        assert_eq!(studio.meshes.vertices[0].pbr, [0.8, 0.2]);

        let imported_bytes = std::fs::read(project.join("assets/meshes/sample.obj")).unwrap();
        std::fs::write(&source, b"not a valid mesh").unwrap();
        assert!(studio.reimport_mesh_file(&source).is_err());
        assert_eq!(studio.undo, undo_before_import);
        assert_eq!(studio.redo, redo_before_import);
        assert_eq!(std::fs::read(project.join("assets/meshes/sample.obj")).unwrap(), imported_bytes);
        std::fs::write(&source, b"v 0 0 0\nv 2 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();
        assert_eq!(studio.reimport_mesh_file(&source).unwrap(), "sample.obj");
        assert_eq!(studio.undo, undo_before_import);
        assert_eq!(studio.redo, redo_before_import);
        studio.meshes.update(&studio.objects, &[Transform::IDENTITY]);
        assert!(studio.meshes.vertices.iter().any(|vertex| vertex.position[0] == 2.));
        assert_eq!(studio.meshes.vertices[0].pbr, [0.8, 0.2]);

        std::fs::rename(&project, &moved).unwrap();
        studio.project = Some(moved.clone());
        studio.bind_project_asset_libraries(moved.clone());
        studio.meshes.update(&studio.objects, &[Transform::IDENTITY]);
        assert_eq!(studio.asset_index.meshes().len(), 1);
        assert!(studio.meshes.error.is_none());
        assert!(!studio.meshes.vertices.is_empty());
        std::fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn missing_project_mesh_can_be_reassigned_and_undo_redo_is_safe() {
        let workspace = std::env::temp_dir().join(format!("gv-studio-repair-{}", uuid::Uuid::new_v4()));
        let project = workspace.join("Project");
        std::fs::create_dir_all(&workspace).unwrap();
        let source = workspace.join("replacement.obj");
        std::fs::write(&source, b"v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();

        let mut studio = initial_studio();
        let mut first = object(Vec3::ZERO, None);
        first.mesh = Some("old-name.obj".into());
        let mut second = object(Vec3::X, None);
        second.mesh = Some("old-name.obj".into());
        studio.objects = vec![first, second];
        studio.saved_scene = Some(studio.scene_document());
        let saved_text = encode_scene_document(&studio.objects, studio.sun, studio.point, studio.spot);
        studio_project::create(&project, &saved_text).unwrap();
        studio.project = Some(project.clone());
        studio.bind_project_asset_libraries(project);

        assert_eq!(studio.asset_index.missing_mesh_references(&studio.objects), ["old-name.obj"]);
        assert_eq!(studio.import_mesh_file(&source).unwrap(), "replacement.obj");
        let unchanged = studio.objects.clone();
        assert!(studio.repair_mesh_references("old-name.obj", "../outside.obj").is_err());
        assert_eq!(studio.objects, unchanged);
        assert!(studio.undo.is_empty());
        studio.playing = true;
        assert!(studio.repair_mesh_references("old-name.obj", "replacement.obj").is_err());
        studio.playing = false;
        assert_eq!(studio.objects, unchanged);
        assert!(studio.undo.is_empty());

        assert_eq!(studio.repair_mesh_references("old-name.obj", "replacement.obj").unwrap(), 2);
        assert!(studio.scene_is_dirty());
        assert!(studio.objects.iter().all(|object| object.mesh.as_deref() == Some("replacement.obj")));
        assert!(studio.asset_index.export_asset_preflight(&studio.objects).is_empty());

        assert!(studio.restore_edit(false));
        assert!(studio.objects.iter().all(|object| object.mesh.as_deref() == Some("old-name.obj")));
        assert_eq!(studio.asset_index.missing_mesh_references(&studio.objects), ["old-name.obj"]);
        assert!(studio.restore_edit(true));
        assert!(studio.objects.iter().all(|object| object.mesh.as_deref() == Some("replacement.obj")));
        assert!(studio.asset_index.export_asset_preflight(&studio.objects).is_empty());
        std::fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn mesh_validation_result_is_invalidated_by_scene_edit_and_undo() {
        let mut studio = initial_studio();
        studio.asset_validation = Some(Vec::new());
        let before = studio.objects.clone();
        studio.objects[0].mesh = Some("missing.obj".into());
        studio.record_edit(before, false);
        assert!(studio.asset_validation.is_none());

        studio.asset_validation = Some(Vec::new());
        assert!(studio.restore_edit(false));
        assert!(studio.asset_validation.is_none());
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn project_material_override_survives_save_reload_and_play_render_data() {
        let workspace = std::env::temp_dir().join(format!("gv-studio-material-{}", uuid::Uuid::new_v4()));
        let root = workspace.join("Project");
        std::fs::create_dir_all(&workspace).unwrap();
        let starter = starter_scene_objects();
        let starter_text =
            encode_scene_document(&starter, SunSettings::default(), PointSettings::default(), SpotSettings::default());
        studio_project::create(&root, &starter_text).unwrap();
        let source = workspace.join("material.obj");
        std::fs::write(&source, b"v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n").unwrap();
        studio_mesh::import_file_for_project(&source, Some(&root)).unwrap();

        let mut mesh_object = object(Vec3::new(0., 2., 0.), None);
        mesh_object.name = "Material mesh".into();
        mesh_object.mesh = Some("material.obj".into());
        mesh_object.dynamic_body = false;
        mesh_object.material = [0.7, 0.4, 0.2, 0.3];
        mesh_object.pbr_override = Some([0.8, 0.2]);
        let authored = vec![mesh_object];
        let scene_path = studio_project::scene_path(&root);
        save_scene_at(
            &authored,
            SunSettings::default(),
            PointSettings::default(),
            SpotSettings::default(),
            &scene_path,
        )
        .unwrap();
        let loaded = load_scene_at(&scene_path).unwrap();
        assert_eq!(loaded.objects, authored);

        let mut studio = initial_studio();
        studio.project = Some(root.clone());
        studio.objects = loaded.objects.clone();
        studio.saved_scene = Some(loaded);
        studio.selected = 0;
        studio.meshes.set_project_root(Some(root));
        let transforms = world_transforms(&studio.objects).unwrap();
        studio.meshes.update(&studio.objects, &transforms);
        assert_eq!(studio.meshes.vertices[0].material, [0.7, 0.4, 0.2, 0.3]);
        assert_eq!(studio.meshes.vertices[0].pbr, [0.8, 0.2]);

        studio.toggle_play();
        studio.advance_play(1. / 128.);
        let transforms = world_transforms(&studio.objects).unwrap();
        studio.meshes.update(&studio.objects, &transforms);
        assert_eq!(studio.meshes.vertices[0].material, [0.7, 0.4, 0.2, 0.3]);
        assert_eq!(studio.meshes.vertices[0].pbr, [0.8, 0.2]);
        studio.toggle_play();
        assert_eq!(studio.objects[0], authored[0]);
        std::fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn history_respects_combined_entry_and_memory_limits() {
        let scene = || vec![object(Vec3::ZERO, None)];
        let mut undo = vec![scene(), scene(), scene()];
        let mut redo = vec![scene()];
        let one = history_bytes(&undo[0]);
        trim_history(&mut undo, &mut redo, 3, usize::MAX);
        assert_eq!((undo.len(), redo.len()), (2, 1));
        trim_history(&mut undo, &mut redo, 64, one);
        assert_eq!((undo.len(), redo.len()), (0, 1));
        trim_history(&mut undo, &mut redo, 64, 0);
        assert!(undo.is_empty() && redo.is_empty());
    }

    #[test]
    fn scene_file_replacement_and_invalid_data_preserve_previous_save() {
        let dir = std::env::temp_dir().join(format!("gv-studio-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("scene.gvscene");
        let mut objects = vec![object(Vec3::ZERO, None)];
        let sun = SunSettings::default();
        let point = PointSettings::default();
        let spot = SpotSettings::default();
        save_scene_at(&objects, sun, point, spot, &path).unwrap();
        objects[0].position = Vec3::X;
        save_scene_at(&objects, sun, point, spot, &path).unwrap();
        assert!(load_scene_at(&path).unwrap().objects == objects);
        let previous = std::fs::read(&path).unwrap();
        objects[0].position.x = f32::NAN;
        assert!(save_scene_at(&objects, sun, point, spot, &path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), previous);
        std::fs::write(&path, vec![b' '; MAX_SCENE_BYTES as usize + 1]).unwrap();
        assert_eq!(load_scene_at(&path).err().unwrap().kind(), std::io::ErrorKind::InvalidData);
        std::fs::write(&path, [0xff]).unwrap();
        assert_eq!(load_scene_at(&path).err().unwrap().kind(), std::io::ErrorKind::InvalidData);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saving_a_legacy_scene_creates_one_synced_pre_migration_backup() {
        let dir = std::env::temp_dir().join(format!("gv-scene-migration-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("scene.gvscene");
        let legacy = "GVSC1\n0 1 0 1 1 1\n";
        std::fs::write(&path, legacy).unwrap();
        let objects = [object(Vec3::ZERO, None)];
        save_scene_at(&objects, SunSettings::default(), PointSettings::default(), SpotSettings::default(), &path)
            .unwrap();

        let backups = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|entry| entry.file_name().is_some_and(|name| name.to_string_lossy().contains(".pre-migration-")))
            .collect::<Vec<_>>();
        assert_eq!(backups.len(), 1);
        assert_eq!(std::fs::read_to_string(&backups[0]).unwrap(), legacy);
        assert!(std::fs::read_to_string(&path).unwrap().starts_with("GVSC18\n"));
        save_scene_at(&objects, SunSettings::default(), PointSettings::default(), SpotSettings::default(), &path)
            .unwrap();
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn migration_backup_discovery_lists_only_adjacent_matching_backups_newest_first() {
        let dir = std::env::temp_dir().join(format!("gv-scene-backup-discovery-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let scene = dir.join("scene.gvscene");
        let older = write_migration_backup(&scene, b"GVSC1\n0 1 0 1 1 1\n").unwrap();
        let newer = write_migration_backup(&scene, b"GVSC1\n0 1 0 1 1 1\n").unwrap();
        std::fs::write(dir.join("other.gvscene.pre-migration-random.bak"), b"not our scene").unwrap();
        std::fs::write(dir.join("scene.gvscene.pre-migration-not-a-backup.txt"), b"ignored").unwrap();
        let elsewhere = std::env::temp_dir().join(format!("scene.gvscene.pre-migration-{}.bak", uuid::Uuid::new_v4()));
        std::fs::write(&elsewhere, b"GVSC1\n0 1 0 1 1 1\n").unwrap();

        let candidates = migration_backup_candidates(&scene).unwrap();
        assert_eq!(candidates.len(), 2);
        assert!(candidates.contains(&older) && candidates.contains(&newer));
        assert!(candidates.iter().all(|candidate| is_migration_backup_for(&scene, candidate)));
        assert!(!is_migration_backup_for(&scene, &elsewhere));

        std::fs::remove_file(elsewhere).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn valid_migration_backup_restores_scene_and_returns_decoded_document() {
        let dir = std::env::temp_dir().join(format!("gv-scene-backup-restore-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let scene_path = dir.join("scene.gvscene");
        let current = encode_scene_document(
            &[object(Vec3::X * 4., None)],
            SunSettings::default(),
            PointSettings::default(),
            SpotSettings::default(),
        );
        std::fs::write(&scene_path, current).unwrap();
        let legacy = "GVSC1\n0 1 0 1 1 1\n";
        let backup = write_migration_backup(&scene_path, legacy.as_bytes()).unwrap();

        let restored = restore_scene_backup_at(&backup, &scene_path).unwrap();
        assert_eq!(restored.objects.len(), 1);
        assert_eq!(restored.objects[0].position, Vec3::Y);
        assert_eq!(std::fs::read_to_string(&scene_path).unwrap(), legacy);

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn corrupted_or_unrelated_backup_never_changes_scene_bytes() {
        let dir = std::env::temp_dir().join(format!("gv-scene-corrupt-backup-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let scene_path = dir.join("scene.gvscene");
        let original = b"saved scene remains unchanged";
        std::fs::write(&scene_path, original).unwrap();
        let corrupt = write_migration_backup(&scene_path, b"not a GVSC document").unwrap();
        assert!(matches!(
            restore_scene_backup_at(&corrupt, &scene_path),
            Err(ref error) if error.kind() == std::io::ErrorKind::InvalidData
        ));
        assert_eq!(std::fs::read(&scene_path).unwrap(), original);

        let unrelated = dir.join("other.gvscene.pre-migration-test.bak");
        std::fs::write(&unrelated, "GVSC1\n0 1 0 1 1 1\n").unwrap();
        assert!(matches!(
            restore_scene_backup_at(&unrelated, &scene_path),
            Err(ref error) if error.kind() == std::io::ErrorKind::InvalidInput
        ));
        assert_eq!(std::fs::read(&scene_path).unwrap(), original);

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn restore_replacement_failure_rolls_back_and_cleans_temporary_file() {
        let dir = std::env::temp_dir().join(format!("gv-scene-restore-rollback-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let scene_path = dir.join("scene.gvscene");
        std::fs::create_dir(&scene_path).unwrap();
        let sentinel = scene_path.join("keep.txt");
        std::fs::write(&sentinel, b"preserve target").unwrap();
        let backup = write_migration_backup(&scene_path, b"GVSC1\n0 1 0 1 1 1\n").unwrap();

        assert!(restore_scene_backup_at(&backup, &scene_path).is_err());
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"preserve target");
        let leftovers = std::fs::read_dir(&dir).unwrap().filter_map(Result::ok).count();
        assert_eq!(leftovers, 2, "failed restore must remove its temporary file");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn requesting_backup_restore_stages_confirmation_without_touching_scene_file() {
        let dir = std::env::temp_dir().join(format!("gv-scene-restore-confirm-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let scene_path = dir.join("scene.gvscene");
        let original = b"unsaved user scene bytes stay put until confirmation";
        std::fs::write(&scene_path, original).unwrap();
        let backup_path = dir.join("scene.gvscene.pre-migration-test.bak");
        let mut pending = None;

        stage_migration_restore(&mut pending, backup_path.clone());
        assert_eq!(pending, Some(backup_path));
        assert_eq!(std::fs::read(&scene_path).unwrap(), original);

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scene_lights_round_trip_and_legacy_default() {
        let mut objects = vec![object(Vec3::X, None)];
        objects[0].pbr_override = Some([0.8, 0.2]);
        let sun = SunSettings {
            azimuth: -65.,
            elevation: 22.5,
            intensity: 2.25,
            ambient: 0.6,
            shadow_bias: 0.001,
            shadow_radius: 2,
            exposure_ev: 1.5,
            tone_mapper: ToneMapper::Reinhard,
        };
        let point = PointSettings { enabled: true, position: Vec3::new(1., 2., -3.), ..PointSettings::default() };
        let spot = SpotSettings { enabled: true, azimuth: 45., elevation: -30., ..SpotSettings::default() };
        let encoded = encode_scene_document(&objects, sun, point, spot);
        assert!(encoded.starts_with("GVSC18\n"));
        let restored = decode_scene_document(&encoded).unwrap();
        assert_eq!(restored.sun, sun);
        assert_eq!(restored.point, point);
        assert_eq!(restored.spot, spot);
        assert!(restored.objects == objects);
        assert_eq!(decode_scene_document(&encoded.replace('\n', "\r\n")).unwrap().spot, spot);
        assert_eq!(decode_scene_document(&encode_scene(&objects)).unwrap().sun, SunSettings::default());
        assert_eq!(decode_scene_document(&encode_scene(&objects)).unwrap().point, PointSettings::default());
        assert_eq!(decode_scene_document(&encode_scene(&objects)).unwrap().objects[0].pbr_override, None);
        assert!(decode_scene_document(&encoded.replace("SUN -65 22.5 2.25", "SUN NaN 22.5 2.25")).is_err());
        assert!(decode_scene_document(&encoded.replace("SUN -65 22.5 2.25", "SUN -65 90 2.25")).is_err());
        assert!(decode_scene_document(&encoded.replace("0.8 0.2", "NaN 0.2")).is_err());
        assert!(decode_scene_document(&encoded.replace("0.8 0.2", "-1 0.2")).is_err());
        assert!(decode_scene_document(&encoded.replacen("POINT 1 ", "POINT 2 ", 1)).is_err());
        assert!(decode_scene_document(&encoded.replacen("SPOT 1 ", "SPOT 2 ", 1)).is_err());
        assert!(decode_scene_document(&encoded.replacen("20 35\n", "40 35\n", 1)).is_err());
        let spot_line = encoded.lines().nth(3).unwrap();
        let legacy_body = encoded
            .lines()
            .enumerate()
            .map(|(index, line)| if index > 3 { line.rsplit_once(' ').unwrap().0.to_owned() } else { line.to_owned() })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let previous_point = legacy_body
            .replacen("GVSC18\n", "GVSC11\n", 1)
            .replacen("SUN -65 22.5 2.25 0.6 0.001 2 1.5 1\n", "SUN -65 22.5 2.25\n", 1)
            .replacen(&format!("{spot_line}\n"), "", 1);
        let previous_point_scene = decode_scene_document(&previous_point).unwrap();
        assert_eq!(previous_point_scene.spot, SpotSettings::default());
        assert_eq!(previous_point_scene.point, point);
        assert_eq!(previous_point_scene.sun.ambient, 1.);
        let point_line = previous_point.lines().nth(2).unwrap();
        let previous = previous_point.replacen("GVSC11\n", "GVSC10\n", 1).replacen(&format!("{point_line}\n"), "", 1);
        let previous_scene = decode_scene_document(&previous).unwrap();
        assert_eq!(previous_scene.point, PointSettings::default());
        assert_eq!(previous_scene.objects[0].pbr_override, Some([0.8, 0.2]));
        let legacy = format!("GVSC9\nSUN -65 22.5 2.25\n{}", encode_scene(&objects).strip_prefix("GVSC8\n").unwrap());
        assert_eq!(decode_scene_document(&legacy).unwrap().objects[0].pbr_override, None);
    }

    #[test]
    fn conditional_script_scene_round_trips_and_legacy_script_version_stays_readable() {
        let mut objects = vec![object(Vec3::X, None)];
        objects[0].script = studio_script::decode("start,emit,0.8;start,gt,0.5,tint,1,0,0").unwrap();
        let encoded =
            encode_scene_document(&objects, SunSettings::default(), PointSettings::default(), SpotSettings::default());
        assert!(encoded.starts_with("GVSC20\n"));
        assert_eq!(decode_scene_document(&encoded).unwrap().objects, objects);

        let mut legacy_objects = vec![object(Vec3::X, None)];
        legacy_objects[0].script = studio_script::decode("start,emit,0.4").unwrap();
        let legacy = encode_scene_document(
            &legacy_objects,
            SunSettings::default(),
            PointSettings::default(),
            SpotSettings::default(),
        );
        assert!(legacy.starts_with("GVSC19\n"));
        assert_eq!(decode_scene_document(&legacy).unwrap().objects, legacy_objects);
    }

    #[test]
    fn starter_project_scene_has_editable_static_ground_and_dynamic_cube() {
        let objects = starter_scene_objects();
        assert_eq!(objects.len(), 2);
        assert_eq!(objects[0].name, "Ground");
        assert!(!objects[0].dynamic_body);
        assert_eq!(objects[1].name, "Cube");
        assert!(objects[1].dynamic_body);
        let encoded =
            encode_scene_document(&objects, SunSettings::default(), PointSettings::default(), SpotSettings::default());
        let decoded = decode_scene_document(&encoded).unwrap();
        assert_eq!(decoded.objects, objects);
    }

    #[test]
    fn project_path_input_trims_copied_quotes_and_spaces() {
        assert_eq!(normalize_project_path("  \"C:\\Games\\My Project\"  "), "C:\\Games\\My Project");
        assert_eq!(normalize_project_path("  C:\\Games\\My Project  "), "C:\\Games\\My Project");
        assert!(normalize_project_path("  \"  ").is_empty());
    }

    #[test]
    fn free_camera_forward_right_and_vertical_axes_are_consistent() {
        assert!(camera_fly_direction(0., 1., 0., 0.).abs_diff_eq(-Vec3::Z, 1e-6));
        assert!(camera_fly_direction(0., 0., 1., 0.).abs_diff_eq(Vec3::X, 1e-6));
        assert!(camera_fly_direction(0., 0., 0., 1.).abs_diff_eq(Vec3::Y, 1e-6));
        assert!(camera_fly_direction(std::f32::consts::FRAC_PI_2, 1., 0., 0.).abs_diff_eq(-Vec3::X, 1e-6));
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn starter_project_cube_lands_on_its_ground() {
        let mut objects = starter_scene_objects();
        let mut physics = scene_box_world(&objects, &studio_mesh::MeshLibrary::default()).unwrap();
        for _ in 0..256 {
            assert!(physics.step(1. / 128.));
        }
        let positions: Vec<_> = physics.bodies().iter().map(|body| body.position).collect();
        let rotations = vec![Quat::IDENTITY; objects.len()];
        set_world_poses(&mut objects, &positions, &rotations);
        assert_eq!(objects[0].position.y, -0.25);
        assert!((objects[1].position.y - 0.5).abs() < 0.05);
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn imported_meshes_stay_static_in_default_play_physics() {
        let mut mesh = object(Vec3::ZERO, None);
        mesh.mesh = Some("imported.glb".into());
        mesh.dynamic_body = true;
        let physics = scene_box_world(&[mesh], &studio_mesh::MeshLibrary::default()).unwrap();
        assert_eq!(physics.bodies()[0].inverse_mass, 0.);
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn authored_static_ground_and_dynamic_cube_play_and_restore() {
        let mut ground = object(Vec3::new(0., -0.25, 0.), None);
        ground.name = "Ground".into();
        ground.size = Vec3::new(10., 0.5, 10.);
        ground.dynamic_body = false;
        let mut cube = object(Vec3::new(0., 3., 0.), None);
        cube.name = "Falling cube".into();
        let authored = vec![ground, cube];
        let encoded =
            encode_scene_document(&authored, SunSettings::default(), PointSettings::default(), SpotSettings::default());
        let mut runtime = decode_scene_document(&encoded).unwrap().objects;
        assert_eq!(runtime, authored);
        let mut physics = scene_box_world(&runtime, &studio_mesh::MeshLibrary::default()).unwrap();
        for _ in 0..240 {
            assert!(physics.step(1. / 128.));
        }
        let positions: Vec<_> = physics.bodies().iter().map(|body| body.position).collect();
        let rotations = vec![Quat::IDENTITY; runtime.len()];
        set_world_poses(&mut runtime, &positions, &rotations);
        assert_eq!(runtime[0].position, authored[0].position);
        assert!((runtime[1].position.y - 0.5).abs() < 0.05);
        runtime = authored.clone();
        assert_eq!(runtime, decode_scene_document(&encoded).unwrap().objects);
        assert!(decode_scene_document(&encoded.replace(" 1\n", " 2\n")).is_err());
    }

    #[test]
    fn project_scene_round_trip_preserves_authored_physics() {
        let root = std::env::temp_dir().join(format!("gv-studio-project-{}", uuid::Uuid::new_v4()));
        let mut cube = object(Vec3::new(1., 4., 2.), None);
        cube.dynamic_body = false;
        let authored = vec![cube];
        let scene =
            encode_scene_document(&authored, SunSettings::default(), PointSettings::default(), SpotSettings::default());
        studio_project::create(&root, &scene).unwrap();
        let opened = studio_project::open(&root).unwrap();
        let path = studio_project::scene_path(&opened);
        assert_eq!(load_scene_at(&path).unwrap().objects, authored);
        save_scene_at(&authored, SunSettings::default(), PointSettings::default(), SpotSettings::default(), &path)
            .unwrap();
        assert_eq!(load_scene_at(&path).unwrap().objects, authored);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selected_children_inherit_group_move_once() {
        let parent = object(Vec3::ZERO, None);
        let child = object(Vec3::Y, Some(parent.id));
        let extra = std::collections::HashSet::from([child.id]);
        let mut scene = vec![parent, child];
        let indices: std::collections::HashMap<_, _> =
            scene.iter().enumerate().map(|(index, object)| (object.id, index)).collect();
        let mut roots = Vec::new();
        assert!(selection_roots(&scene, 0, &extra, &indices, &mut roots));
        assert_eq!(roots, vec![0]);
        assert!(edit_selection(&mut scene, 0, &extra, Tool::Move, 0, 2.));
        let world = world_positions(&scene).unwrap();
        assert_eq!(world[0], Vec3::X * 2.);
        assert_eq!(world[1], Vec3::new(2., 1., 0.));
    }

    #[test]
    fn deleting_parent_keeps_unselected_child_in_world_space() {
        let mut parent = object(Vec3::X, None);
        parent.rotation = Quat::from_rotation_y(0.8);
        parent.size = Vec3::splat(2.);
        let child = object(Vec3::Z, Some(parent.id));
        let mut scene = vec![parent, child];
        let before = world_transforms(&scene).unwrap()[1];
        assert!(delete_selection(&mut scene, 0, &Default::default()));
        let after = world_transforms(&scene).unwrap()[0];
        assert!(before.position.abs_diff_eq(after.position, 0.0001));
        assert!(before.rotation.abs_diff_eq(after.rotation, 0.0001));
        assert_eq!(before.scale, after.scale);
        assert!(scene[0].parent.is_none());
    }

    #[test]
    fn group_rotation_uses_primary_pivot() {
        let a = object(Vec3::ZERO, None);
        let b = object(Vec3::X, None);
        let extra = std::collections::HashSet::from([b.id]);
        let mut scene = vec![a, b];
        assert!(edit_selection(&mut scene, 0, &extra, Tool::Rotate, 1, std::f32::consts::FRAC_PI_2));
        assert!(world_positions(&scene).unwrap()[1].abs_diff_eq(-Vec3::Z, 0.0001));
    }

    #[test]
    fn snapping_accumulates_small_drag_deltas() {
        let mut remainder = 0.;
        assert_eq!(snap_delta(&mut remainder, 0.2, 0.5), 0.);
        assert_eq!(snap_delta(&mut remainder, 0.4, 0.5), 0.5);
        assert!((remainder - 0.1).abs() < 0.0001);
        assert_eq!(snap_delta(&mut remainder, -0.7, 0.5), -0.5);
    }

    #[test]
    fn scene_asset_names_stay_in_library() {
        assert!(scene_asset_path("Forest_01").is_some());
        assert!(scene_asset_path("../outside").is_none());
        assert!(scene_asset_path("").is_none());
        assert!(scene_asset_path("a/b").is_none());
    }

    #[test]
    fn mesh_references_round_trip_and_reject_paths() {
        let mut mesh = object(Vec3::ZERO, None);
        for name in ["Pyramid.obj", "Tetrahedron.gltf", "Level.glb", "terrain.gvc"] {
            mesh.mesh = Some(name.into());
            mesh.dynamic_body = false;
            let encoded = encode_scene(std::slice::from_ref(&mesh));
            assert!(decode_scene(&encoded).unwrap()[0] == mesh);
            assert!(decode_scene(&encoded.replace(name, &format!("../{name}"))).is_err());
        }
    }

    #[test]
    fn materials_round_trip_and_reject_invalid_values() {
        let mut scene = object(Vec3::ZERO, None);
        scene.material = [0.1, 0.3, 0.7, 0.4];
        let encoded = encode_scene(&[scene.clone()]);
        assert_eq!(decode_scene(&encoded).unwrap()[0].material, scene.material);
        assert!(decode_scene(&encoded.replace("0.1 0.3 0.7 0.4", "NaN 0.3 0.7 0.4")).is_err());
    }

    #[test]
    fn inherited_scale_rotation_and_reparent() {
        let mut root = object(Vec3::new(3., 0., 0.), None);
        root.size = Vec3::new(2., 3., 4.);
        root.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let child = object(Vec3::X, Some(root.id));
        let mut scene = vec![root, child];
        let before = world_transforms(&scene).unwrap()[1];
        assert!(before.position.abs_diff_eq(Vec3::new(3., 0., -2.), 0.0001));
        assert_eq!(before.scale, Vec3::new(2., 3., 4.));
        assert!(reparent(&mut scene, 1, None));
        let after = world_transforms(&scene).unwrap()[1];
        assert!(before.position.abs_diff_eq(after.position, 0.0001));
        assert!(before.rotation.abs_diff_eq(after.rotation, 0.0001));
        assert_eq!(before.scale, after.scale);
        let saved = decode_scene(&encode_scene(&scene)).unwrap();
        assert!(saved[1].rotation.abs_diff_eq(scene[1].rotation, 0.0001));
    }

    #[test]
    fn legacy_hierarchy_preserves_geometry() {
        let root = uuid::Uuid::new_v4();
        let child = uuid::Uuid::new_v4();
        let scene = format!("GVSC4\n{root}\t-\t3 0 0 2 3 4\tRoot\n{child}\t{root}\t1 0 0 1 1 1\tChild\n");
        let objects = decode_scene(&scene).unwrap();
        let world = world_transforms(&objects).unwrap();
        assert_eq!(world[1].position, Vec3::new(4., 0., 0.));
        assert_eq!(world[1].scale, Vec3::ONE);
    }

    #[test]
    fn hierarchy_propagates_and_reparent_preserves_world_position() {
        let root = object(Vec3::new(3., 0., 0.), None);
        let child = object(Vec3::Y, Some(root.id));
        let mut scene = vec![root, child];
        assert_eq!(world_positions(&scene).unwrap()[1], Vec3::new(3., 1., 0.));
        let child_id = scene[1].id;
        assert!(!reparent(&mut scene, 0, Some(child_id)));
        assert!(reparent(&mut scene, 1, None));
        assert_eq!(scene[1].position, Vec3::new(3., 1., 0.));
        let decoded = decode_scene(&encode_scene(&scene)).unwrap();
        assert!(decoded == scene);
    }

    #[test]
    fn hierarchy_rejects_cycles_and_missing_parents() {
        let mut a = object(Vec3::ZERO, None);
        let b = object(Vec3::Y, Some(a.id));
        a.parent = Some(b.id);
        assert!(decode_scene(&encode_scene(&[a, b])).is_err());
        let orphan = object(Vec3::ZERO, Some(uuid::Uuid::new_v4()));
        assert!(decode_scene(&encode_scene(&[orphan])).is_err());
    }

    #[test]
    fn duplicate_identifiers_are_rejected() {
        let id = uuid::Uuid::new_v4();
        let scene = format!("GVSC3\n{id}\t0 0 0 1 1 1\tA\n{id}\t0 0 0 1 1 1\tB\n");
        assert!(decode_scene(&scene).is_err());
    }

    #[test]
    fn legacy_identifiers_survive_resaving() {
        let scene = decode_scene("GVSC1\n0 0 0 1 1 1\n0 1 0 1 1 1\n").unwrap();
        assert_ne!(scene[0].id, scene[1].id);
        let saved = decode_scene(&encode_scene(&scene)).unwrap();
        assert_eq!(scene[0].id, saved[0].id);
    }

    #[test]
    fn named_scene_round_trip() {
        let objects = vec![Object {
            id: uuid::Uuid::new_v4(),
            parent: None,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: DEFAULT_MATERIAL,
            pbr_override: None,
            dynamic_body: true,
            script: Default::default(),
            camera: None,
            name: "Rock formation".into(),
            position: Vec3::new(1., 2., 3.),
            size: Vec3::new(2., 3., 4.),
        }];
        assert!(decode_scene(&encode_scene(&objects)).unwrap() == objects);
    }

    #[test]
    fn legacy_and_invalid_scenes() {
        let old = decode_scene("GVSC1\n0 1 0 1 1 1\n").unwrap();
        assert_eq!(old[0].name, "Cube 01");
        assert!(decode_scene("GVSC2\nNaN 0 0 1 1 1\tBad\n").is_err());
        assert!(decode_scene("GVSC2\n0 0 0 0 1 1\tBad\n").is_err());
        assert!(decode_scene("GVSC2\n0 0 0 1 1 1\t\n").is_err());
    }
}
