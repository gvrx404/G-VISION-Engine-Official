use eframe::egui;
use glam::{Mat4, Vec3};
use gv_core::scene::{PlayCamera, SceneDocument, SceneToneMapper};
use gv_render_wgpu::{PointLight, SpotLight, ToneMapper};
use gv_viewport::{GpuViewport, SceneRenderData, ViewportLights};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

mod package;

const PLAYER_USAGE: &str = "Usage:\n  gv-player --project <project-folder>\n  gv-player --check-project <project-folder>\n  gv-player --package <project-folder> <new-output-folder>\n  gv-player --verify-package <package-folder>\n";
const PLAYER_CONTROLS: &str =
    "RMB orbit · MMB pan · wheel zoom · WASD/QE fly · Shift fast · Space interact (focus viewport first)";

struct Player {
    root: PathBuf,
    scene: SceneDocument,
    render_data: SceneRenderData,
    gpu_state: Option<egui_wgpu::RenderState>,
    viewport: Option<GpuViewport>,
    viewport_error: Option<String>,
    simulation: Option<gv_runtime::PlaySession>,
    simulation_objects: Option<Vec<gv_core::scene::SceneObject>>,
    simulation_error: Option<String>,
    step_requested: bool,
    last_frame: std::time::Instant,
    camera_target: Vec3,
    camera: PlayCamera,
}

impl Player {
    fn open(root: &Path, gpu_state: Option<egui_wgpu::RenderState>) -> Result<Self, String> {
        let project = gv_project::open_document_readonly(root)?;
        let issues = gv_project::validate_scene_assets(&project.root, &project.scene);
        if !issues.is_empty() {
            return Err(format!("Project asset preflight failed: {}", issues.join("; ")));
        }
        let render_data = gv_viewport::prepare_project_scene(&project.root, &project.scene)?;
        let (scene_center, radius) = scene_bounds(&render_data);
        let transforms = gv_core::scene::scene_world_transforms(&project.scene.objects)
            .ok_or_else(|| "Project scene hierarchy became invalid during player startup".to_owned())?;
        let camera_target = project
            .scene
            .objects
            .iter()
            .zip(transforms)
            .find_map(|(object, transform)| object.camera.map(|_| transform.position))
            .unwrap_or(scene_center);
        let camera = project.scene.objects.iter().find_map(|object| object.camera).unwrap_or(PlayCamera {
            yaw: 0.65,
            pitch: -0.2,
            distance: radius * 2.8,
            fov: 60.,
        });
        Ok(Self {
            root: project.root,
            scene: project.scene,
            render_data,
            gpu_state,
            viewport: None,
            viewport_error: None,
            simulation: None,
            simulation_objects: None,
            simulation_error: None,
            step_requested: false,
            last_frame: std::time::Instant::now(),
            camera_target,
            camera,
        })
    }

    fn initialize_viewport(&mut self) {
        if self.viewport.is_some() || self.viewport_error.is_some() {
            return;
        }
        let Some(state) = &self.gpu_state else {
            self.viewport_error = Some("The WGPU render state is unavailable".into());
            return;
        };
        match GpuViewport::new(state) {
            Ok(mut viewport) => {
                viewport.play_fov = Some(self.camera.fov);
                if let Err(error) = viewport.upload_mesh(
                    &self.render_data.mesh_vertices,
                    &self.render_data.mesh_indices,
                    &self.render_data.mesh_sections,
                ) {
                    self.viewport_error = Some(error);
                } else {
                    self.viewport = Some(viewport);
                }
            }
            Err(error) => self.viewport_error = Some(error),
        }
    }

    fn lights(&self) -> ViewportLights {
        let sun = self.scene.sun;
        let azimuth = sun.azimuth.to_radians();
        let elevation = sun.elevation.to_radians();
        let point = self.scene.point.enabled.then_some(PointLight {
            position: self.scene.point.position,
            radiance: self.scene.point.color * self.scene.point.intensity,
            radius: self.scene.point.radius,
        });
        let spot = self.scene.spot.enabled.then_some(SpotLight {
            position: self.scene.spot.position,
            direction: Vec3::new(
                self.scene.spot.elevation.to_radians().cos() * self.scene.spot.azimuth.to_radians().cos(),
                self.scene.spot.elevation.to_radians().sin(),
                self.scene.spot.elevation.to_radians().cos() * self.scene.spot.azimuth.to_radians().sin(),
            ),
            radiance: self.scene.spot.color * self.scene.spot.intensity,
            range: self.scene.spot.range,
            inner_angle: self.scene.spot.inner_angle.to_radians(),
            outer_angle: self.scene.spot.outer_angle.to_radians(),
        });
        ViewportLights {
            sun: [elevation.cos() * azimuth.cos(), elevation.sin(), elevation.cos() * azimuth.sin(), sun.intensity],
            ambient: sun.ambient,
            shadow_bias: sun.shadow_bias,
            shadow_radius: sun.shadow_radius,
            exposure_ev: sun.exposure_ev,
            tone_mapper: match sun.tone_mapper {
                SceneToneMapper::Filmic => ToneMapper::Filmic,
                SceneToneMapper::Reinhard => ToneMapper::Reinhard,
                SceneToneMapper::Linear => ToneMapper::Linear,
            },
            point,
            spot,
        }
    }

    fn start_play(&mut self) {
        let started = gv_runtime::box_world_for_scene(&self.scene.objects, &self.render_data.mesh_local_half_extents)
            .ok_or_else(|| "Could not create the built-in box physics world".to_owned())
            .and_then(|physics| {
                let objects = self.scene.objects.clone();
                gv_runtime::PlaySession::new(
                    &objects,
                    physics,
                    gv_runtime::DEFAULT_FIXED_DELTA,
                    gv_runtime::DEFAULT_MAX_STEPS,
                )
                .map(|session| (session, objects))
            });
        match started {
            Ok((simulation, objects)) => {
                self.simulation = Some(simulation);
                self.simulation_objects = Some(objects);
                self.simulation_error = None;
                self.step_requested = false;
                self.last_frame = std::time::Instant::now();
            }
            Err(error) => self.simulation_error = Some(error),
        }
    }

    fn stop_play(&mut self) {
        self.simulation = None;
        self.simulation_objects = None;
        self.simulation_error = None;
        self.step_requested = false;
        self.render_data.boxes = gv_viewport::document_box_instances(&self.scene).unwrap_or_default();
    }

    fn advance_simulation(&mut self, frame_delta: std::time::Duration) -> Result<(), String> {
        let (Some(simulation), Some(objects)) = (&mut self.simulation, &mut self.simulation_objects) else {
            return Ok(());
        };
        simulation.advance(objects, frame_delta)?;
        self.render_data.boxes = gv_viewport::scene_box_instances(objects)
            .ok_or_else(|| "Could not prepare the advanced Player scene for rendering".to_owned())?;
        Ok(())
    }

    fn step_simulation(&mut self) -> Result<(), String> {
        let (Some(simulation), Some(objects)) = (&mut self.simulation, &mut self.simulation_objects) else {
            return Ok(());
        };
        match simulation.step_fixed(objects) {
            gv_core::visual_script::playback::TickResult::Complete => {}
            gv_core::visual_script::playback::TickResult::PausedAt { object, node } => {
                return Err(format!("Playback paused at node #{node} on {}", objects[object].name));
            }
            gv_core::visual_script::playback::TickResult::Failed => {
                return Err("Player fixed simulation step failed".into());
            }
        }
        self.render_data.boxes = gv_viewport::scene_box_instances(objects)
            .ok_or_else(|| "Could not prepare the stepped Player scene for rendering".to_owned())?;
        Ok(())
    }
}

impl eframe::App for Player {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.initialize_viewport();
        ui.horizontal_wrapped(|ui| {
            ui.strong("G-VISION Player");
            ui.separator();
            ui.label(project_display_name(&self.root)).on_hover_text(self.root.display().to_string());
            ui.separator();
            ui.label(format!("{} scene objects", self.scene.objects.len()));
            ui.separator();
            ui.label("Controls").on_hover_text(PLAYER_CONTROLS);
            ui.separator();
            if self.simulation.is_some() {
                if ui.button("Stop").clicked() {
                    self.stop_play();
                }
                let paused = self.simulation.as_ref().is_some_and(gv_runtime::PlaySession::is_paused);
                if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                    if let Some(simulation) = &mut self.simulation {
                        if simulation.is_paused() {
                            simulation.resume();
                        } else {
                            simulation.pause();
                        }
                    }
                    self.step_requested = false;
                }
                if ui.add_enabled(paused, egui::Button::new("Step")).clicked() {
                    self.step_requested = true;
                }
                let ticks = self.simulation.as_ref().map_or(0, gv_runtime::PlaySession::ticks);
                ui.label(format!("{} · tick {ticks}", if paused { "Paused" } else { "Playing" }));
            } else if ui.button("Play").clicked() {
                self.start_play();
            }
        });
        ui.separator();
        if let Some(error) = &self.simulation_error {
            ui.colored_label(egui::Color32::LIGHT_RED, format!("Simulation stopped: {error}"));
        }
        let now = std::time::Instant::now();
        let frame_delta = now.duration_since(self.last_frame).min(std::time::Duration::from_millis(250));
        self.last_frame = now;
        let size = ui.available_size().max(egui::vec2(1., 1.));
        let (viewport_rect, viewport_response) = ui.allocate_exact_size(size, egui::Sense::hover());
        let viewport_keyboard_allowed =
            viewport_keyboard_allowed(viewport_response.hovered(), ctx.egui_wants_keyboard_input());
        self.update_camera(&ctx, frame_delta, viewport_keyboard_allowed);
        if let Some(simulation) = &mut self.simulation {
            if viewport_keyboard_allowed && ctx.input(|input| input.key_pressed(egui::Key::Space)) {
                simulation.queue_space();
            }
        }
        let simulation_result = if self.step_requested {
            self.step_requested = false;
            self.step_simulation()
        } else if self.simulation.is_some() {
            self.advance_simulation(frame_delta)
        } else {
            Ok(())
        };
        if let Err(error) = simulation_result {
            self.simulation_error = Some(error);
            self.simulation = None;
            self.simulation_objects = None;
        } else if self.simulation.as_ref().is_some_and(|simulation| !simulation.is_paused()) {
            ctx.request_repaint_after(std::time::Duration::from_millis(8));
        } else if self.simulation.as_ref().is_some_and(gv_runtime::PlaySession::is_paused) {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if let Some(error) = &self.viewport_error {
            ui.colored_label(egui::Color32::LIGHT_RED, format!("Viewport initialization failed: {error}"));
            return;
        }
        let aspect = size.x / size.y;
        let eye = self.camera.eye(self.camera_target);
        let view = Mat4::look_at_rh(eye, self.camera_target, Vec3::Y);
        let distance = self.camera.distance.max(0.1);
        let lights = self.lights();
        let output = self.viewport.as_mut().expect("viewport initialized").render(
            &ctx,
            &self.render_data.boxes,
            view,
            eye,
            [distance, aspect],
            lights,
        );
        match output {
            Ok(Some(texture)) => {
                ui.put(viewport_rect, egui::Image::new((texture, size)));
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            Ok(None) => {
                ui.painter().text(
                    viewport_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Preparing viewport…",
                    egui::FontId::default(),
                    egui::Color32::WHITE,
                );
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            Err(error) => {
                self.viewport_error = Some(error);
            }
        }
    }
}

fn project_display_name(root: &Path) -> &str {
    root.file_name().and_then(OsStr::to_str).filter(|name| !name.is_empty()).unwrap_or("Project")
}

impl Player {
    fn update_camera(&mut self, ctx: &egui::Context, frame_delta: std::time::Duration, viewport_hovered: bool) {
        let (orbit, pan, zoom, movement, fast) = ctx.input(|input| {
            let orbit = if input.pointer.button_down(egui::PointerButton::Secondary) {
                input.pointer.delta()
            } else {
                egui::Vec2::ZERO
            };
            let pan = if input.pointer.button_down(egui::PointerButton::Middle) {
                input.pointer.delta()
            } else {
                egui::Vec2::ZERO
            };
            let movement = Vec3::new(
                (input.key_down(egui::Key::D) as i8 - input.key_down(egui::Key::A) as i8) as f32,
                (input.key_down(egui::Key::E) as i8 - input.key_down(egui::Key::Q) as i8) as f32,
                (input.key_down(egui::Key::W) as i8 - input.key_down(egui::Key::S) as i8) as f32,
            );
            (
                orbit,
                pan,
                if viewport_hovered { input.smooth_scroll_delta.y } else { 0. },
                movement,
                input.modifiers.shift,
            )
        });
        apply_camera_input(
            &mut self.camera,
            &mut self.camera_target,
            viewport_hovered && !ctx.egui_wants_keyboard_input(),
            orbit,
            pan,
            zoom,
            movement,
            fast,
            frame_delta,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_camera_input(
    camera: &mut PlayCamera,
    target: &mut Vec3,
    viewport_active: bool,
    orbit: egui::Vec2,
    pan: egui::Vec2,
    zoom: f32,
    movement: Vec3,
    fast: bool,
    frame_delta: std::time::Duration,
) {
    if !viewport_active {
        return;
    }
    camera.yaw =
        (camera.yaw - orbit.x * 0.009 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    camera.pitch = (camera.pitch + orbit.y * 0.009).clamp(-1.52, 1.52);
    camera.distance = (camera.distance * (-zoom * 0.003).exp()).clamp(0.1, 5000.);
    let eye = camera.eye(*target);
    let direction = (*target - eye).normalize_or_zero();
    let right = direction.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(direction).normalize_or_zero();
    let pan_scale = camera.distance / 600.;
    *target += (-right * pan.x + up * pan.y) * pan_scale;
    let speed = camera.distance.max(1.) * frame_delta.as_secs_f32() * if fast { 2.4 } else { 0.8 };
    let (forward_axis, right_axis) = camera_planar_axes(camera.yaw);
    let translation = forward_axis * movement.z + right_axis * movement.x + Vec3::Y * movement.y;
    *target += translation.normalize_or_zero() * speed;
}

fn camera_planar_axes(yaw: f32) -> (Vec3, Vec3) {
    (Vec3::new(-yaw.sin(), 0., -yaw.cos()), Vec3::new(yaw.cos(), 0., -yaw.sin()))
}

fn viewport_keyboard_allowed(viewport_hovered: bool, egui_wants_keyboard_input: bool) -> bool {
    viewport_hovered && !egui_wants_keyboard_input
}

fn scene_bounds(data: &SceneRenderData) -> (Vec3, f32) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for instance in &data.boxes {
        let center = Vec3::from_array(instance.center);
        let half = Vec3::from_array(instance.half_size);
        min = min.min(center - half);
        max = max.max(center + half);
    }
    for vertex in &data.mesh_vertices {
        let position = Vec3::from_array(vertex.position);
        min = min.min(position);
        max = max.max(position);
    }
    if !min.is_finite() || !max.is_finite() {
        return (Vec3::ZERO, 4.);
    }
    let center = (min + max) * 0.5;
    (center, (max - min).length().max(1.) * 0.5)
}

fn check_project(root: &Path) -> Result<String, String> {
    let project = gv_project::open_document_readonly(root)?;
    let issues = gv_project::validate_scene_assets(&project.root, &project.scene);
    if !issues.is_empty() {
        return Err(format!("Project asset preflight failed: {}", issues.join("; ")));
    }
    let render_data = gv_viewport::prepare_project_scene(&project.root, &project.scene)?;
    Ok(format!(
        "Opened {} · {} scene object(s) · {} mesh vertex/{} index records",
        project.root.display(),
        project.scene.objects.len(),
        render_data.mesh_vertices.len(),
        render_data.mesh_indices.len()
    ))
}

fn exact_mode_argument<'a>(args: &'a [OsString], mode: &str) -> Option<&'a OsStr> {
    (args.len() == 2 && args[0] == mode).then(|| args[1].as_os_str())
}

fn run() -> eframe::Result {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|arg| arg == "--help" || arg == "-h") {
        println!("{PLAYER_USAGE}");
        return Ok(());
    }
    if args.first().is_some_and(|arg| arg == "--package") {
        if args.len() != 3 {
            eprintln!("Usage: gv-player --package <project-folder> <new-output-folder>");
            std::process::exit(2);
        }
        let executable = match std::env::current_exe() {
            Ok(path) => path,
            Err(error) => {
                eprintln!("Could not locate player executable: {error}");
                std::process::exit(2);
            }
        };
        match package::package_project(Path::new(&args[1]), Path::new(&args[2]), &executable) {
            Ok(path) => println!("Packaged player and project at {}", path.display()),
            Err(error) => {
                eprintln!("Could not package project: {error}");
                std::process::exit(2);
            }
        }
        return Ok(());
    }
    if args.first().is_some_and(|arg| arg == "--verify-package") {
        if args.len() != 2 {
            eprintln!("Usage: gv-player --verify-package <package-folder>");
            std::process::exit(2);
        }
        match package::verify_package(Path::new(&args[1])) {
            Ok(files) => println!("Package verified: {files} inventoried file(s)"),
            Err(error) => {
                eprintln!("Package verification failed: {error}");
                std::process::exit(2);
            }
        }
        return Ok(());
    }
    if args.first().is_some_and(|arg| arg == "--check-project") {
        let Some(root) = exact_mode_argument(&args, "--check-project") else {
            eprintln!("Expected exactly one project folder after --check-project.\n{PLAYER_USAGE}");
            std::process::exit(2);
        };
        match check_project(Path::new(root)) {
            Ok(summary) => println!("{summary}"),
            Err(error) => {
                eprintln!("Could not open startup project: {error}");
                std::process::exit(2);
            }
        }
        return Ok(());
    }

    let Some(project_root) = exact_mode_argument(&args, "--project") else {
        eprintln!("Expected exactly one project folder after --project.\n{PLAYER_USAGE}");
        std::process::exit(2);
    };
    let root = PathBuf::from(project_root);
    let options = eframe::NativeOptions { renderer: eframe::Renderer::Wgpu, ..Default::default() };
    eframe::run_native(
        "G-VISION Player",
        options,
        Box::new(move |cc| Ok(Box::new(Player::open(&root, cc.wgpu_render_state.clone())?))),
    )
}

fn main() {
    if let Err(error) = run() {
        eprintln!("G-VISION Player failed: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn free_camera_forward_and_right_axes_are_orthogonal() {
        let (forward, right) = camera_planar_axes(0.);
        assert_eq!(forward, -Vec3::Z);
        assert_eq!(right, Vec3::X);
        assert!(forward.dot(right).abs() < f32::EPSILON);
        assert!((camera_planar_axes(0.7).0.length() - 1.).abs() < f32::EPSILON);
    }

    #[test]
    fn player_help_lists_every_supported_cli_mode() {
        for mode in ["--project", "--check-project", "--package", "--verify-package"] {
            assert!(PLAYER_USAGE.contains(mode), "missing CLI help for {mode}");
        }
    }

    #[test]
    fn player_project_modes_accept_exactly_one_root() {
        let valid = vec!["--project".into(), "project".into()];
        let extra = vec!["--project".into(), "project".into(), "ignored".into()];
        let missing = vec!["--check-project".into()];
        assert_eq!(exact_mode_argument(&valid, "--project"), Some(OsStr::new("project")));
        assert_eq!(exact_mode_argument(&extra, "--project"), None);
        assert_eq!(exact_mode_argument(&missing, "--check-project"), None);
        assert_eq!(exact_mode_argument(&valid, "--check-project"), None);
    }

    #[test]
    fn player_toolbar_uses_project_name_instead_of_full_path() {
        assert_eq!(project_display_name(Path::new(r"C:\Users\Player\Projects\Island")), "Island");
        assert_eq!(project_display_name(Path::new(".")), "Project");
    }

    #[test]
    fn free_camera_input_is_gated_by_viewport_focus() {
        let mut camera = PlayCamera { yaw: 0.3, pitch: -0.2, distance: 10., fov: 60. };
        let initial_camera = camera;
        let mut target = Vec3::new(1., 2., 3.);
        let initial_target = target;
        apply_camera_input(
            &mut camera,
            &mut target,
            false,
            egui::vec2(80., -30.),
            egui::vec2(20., 15.),
            200.,
            Vec3::new(1., 0., 1.),
            true,
            std::time::Duration::from_secs(1),
        );
        assert_eq!(camera, initial_camera);
        assert_eq!(target, initial_target);
    }

    #[test]
    fn viewport_shortcuts_require_hover_and_no_egui_keyboard_capture() {
        assert!(viewport_keyboard_allowed(true, false));
        assert!(!viewport_keyboard_allowed(false, false));
        assert!(!viewport_keyboard_allowed(true, true));
        assert!(!viewport_keyboard_allowed(false, true));
    }

    #[test]
    fn free_camera_combines_orbit_pan_and_normalized_fast_flight() {
        let mut camera = PlayCamera { yaw: 0., pitch: 0., distance: 10., fov: 60. };
        let mut target = Vec3::ZERO;
        apply_camera_input(
            &mut camera,
            &mut target,
            true,
            egui::vec2(10., 10.),
            egui::Vec2::ZERO,
            0.,
            Vec3::new(1., 0., 1.),
            true,
            std::time::Duration::from_secs(1),
        );
        assert!((camera.yaw + 0.09).abs() < 1e-6);
        assert!((camera.pitch - 0.09).abs() < 1e-6);
        assert!((target.length() - 24.).abs() < 1e-5, "diagonal flight should retain the configured fast speed");

        let mut camera = PlayCamera { yaw: 0., pitch: 0., distance: 600., fov: 60. };
        let mut target = Vec3::ZERO;
        apply_camera_input(
            &mut camera,
            &mut target,
            true,
            egui::Vec2::ZERO,
            egui::vec2(10., 0.),
            0.,
            Vec3::ZERO,
            false,
            std::time::Duration::ZERO,
        );
        assert!((target.length() - 10.).abs() < 1e-5, "middle drag pan should scale with camera distance");
    }

    #[test]
    fn free_camera_input_keeps_pitch_and_zoom_within_authored_limits() {
        let mut camera = PlayCamera { yaw: 3.13, pitch: 1.5, distance: 10., fov: 60. };
        let mut target = Vec3::ZERO;
        apply_camera_input(
            &mut camera,
            &mut target,
            true,
            egui::vec2(-1000., 1000.),
            egui::Vec2::ZERO,
            -100_000.,
            Vec3::ZERO,
            false,
            std::time::Duration::ZERO,
        );
        assert!((-std::f32::consts::PI..std::f32::consts::PI).contains(&camera.yaw));
        assert_eq!(camera.pitch, 1.52);
        assert_eq!(camera.distance, 5000.);
    }
    use gv_core::scene::{
        encode_document, PointSettings, SceneDocument, SceneObject, SceneProgram, SpotSettings, SunSettings,
    };

    #[test]
    fn player_project_check_uses_shared_project_render_preparation() {
        let root = std::env::temp_dir().join(format!("gv-player-project-{}", uuid::Uuid::new_v4()));
        let scene = SceneDocument {
            objects: vec![SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "Box".into(),
                position: Vec3::ZERO,
                size: Vec3::ONE,
                rotation: Quat::IDENTITY,
                mesh: None,
                material: [0.3, 0.5, 0.8, 0.],
                pbr_override: None,
                dynamic_body: false,
                script: SceneProgram::default(),
                camera: None,
            }],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        gv_project::create(&root, &encode_document(&scene)).unwrap();
        let summary = check_project(&root).unwrap();
        assert!(summary.contains("1 scene object(s)"));
        assert!(summary.contains("0 mesh vertex/0 index records"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_play_runs_shared_script_and_physics_then_stop_restores_authored_scene() {
        use gv_core::visual_script::{Action, Event, Link};

        let root = std::env::temp_dir().join(format!("gv-player-play-{}", uuid::Uuid::new_v4()));
        let object = SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Dynamic scripted body".into(),
            position: Vec3::new(0., 2., 0.),
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.3, 0.5, 0.8, 0.],
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::Links(
                gv_core::visual_script::Script::compile(&[Link {
                    event: Event::Start,
                    condition: Default::default(),
                    action: Action::Impulse([0., 5., 0.]),
                }])
                .unwrap(),
            ),
            camera: None,
        };
        let scene = SceneDocument {
            objects: vec![object.clone()],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        gv_project::create(&root, &encode_document(&scene)).unwrap();
        let mut player = Player::open(&root, None).unwrap();
        player.start_play();
        assert!(player.simulation.is_some(), "player should create a shared play session");
        player
            .simulation
            .as_mut()
            .unwrap()
            .advance(player.simulation_objects.as_mut().unwrap(), gv_runtime::DEFAULT_FIXED_DELTA)
            .unwrap();
        assert!(player.simulation_objects.as_ref().unwrap()[0].position.y > object.position.y);
        assert_eq!(player.scene.objects[0], object, "play should not mutate the authored scene");

        player.stop_play();
        assert!(player.simulation.is_none());
        assert!(player.simulation_objects.is_none());
        assert_eq!(player.scene.objects[0], object);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn player_pause_freezes_shared_session_and_step_advances_one_fixed_tick() {
        let root = std::env::temp_dir().join(format!("gv-player-pause-{}", uuid::Uuid::new_v4()));
        let scene = SceneDocument {
            objects: vec![SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "Paused dynamic body".into(),
                position: Vec3::new(0., 2., 0.),
                size: Vec3::ONE,
                rotation: Quat::IDENTITY,
                mesh: None,
                material: [0.3, 0.5, 0.8, 0.],
                pbr_override: None,
                dynamic_body: true,
                script: SceneProgram::default(),
                camera: None,
            }],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        gv_project::create(&root, &encode_document(&scene)).unwrap();
        let mut player = Player::open(&root, None).unwrap();
        player.start_play();
        player.simulation.as_mut().unwrap().pause();

        player.advance_simulation(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(player.simulation.as_ref().unwrap().ticks(), 0, "paused time must not run simulation ticks");

        player.step_simulation().unwrap();
        assert_eq!(player.simulation.as_ref().unwrap().ticks(), 1);
        player.step_simulation().unwrap();
        assert_eq!(player.simulation.as_ref().unwrap().ticks(), 2);

        player.simulation.as_mut().unwrap().resume();
        player.advance_simulation(gv_runtime::DEFAULT_FIXED_DELTA).unwrap();
        assert_eq!(player.simulation.as_ref().unwrap().ticks(), 3, "resume must continue from the fixed clock");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn player_host_renders_a_project_frame_through_the_shared_viewport() {
        let root = std::env::temp_dir().join(format!("gv-player-gpu-{}", uuid::Uuid::new_v4()));
        let scene = SceneDocument {
            objects: vec![SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "GPU frame box".into(),
                position: Vec3::ZERO,
                size: Vec3::ONE,
                rotation: Quat::IDENTITY,
                mesh: None,
                material: [0.3, 0.5, 0.8, 0.],
                pbr_override: None,
                dynamic_body: false,
                script: SceneProgram::default(),
                camera: None,
            }],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        gv_project::create(&root, &encode_document(&scene)).unwrap();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            egui_wgpu::RendererOptions::default(),
        ))
        .expect("GPU adapter required for player render test");
        let mut player = Player::open(&root, Some(state)).unwrap();
        player.initialize_viewport();
        let eye = player.camera.eye(player.camera_target);
        let view = Mat4::look_at_rh(eye, player.camera_target, Vec3::Y);
        let lights = player.lights();
        let boxes = &player.render_data.boxes;
        let viewport = player.viewport.as_mut().expect("player viewport initialized");
        let output = viewport.render(&egui::Context::default(), boxes, view, eye, [8., 1.6], lights).unwrap();
        assert!(output.is_some(), "player should submit a rendered viewport texture");
        std::fs::remove_dir_all(root).unwrap();
    }
}
