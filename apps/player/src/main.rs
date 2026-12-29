use eframe::egui;
use glam::{Mat4, Vec3};
use gv_core::scene::{PlayCamera, SceneDocument, SceneToneMapper};
use gv_render_wgpu::{PointLight, SpotLight, ToneMapper};
use gv_viewport::{GpuViewport, SceneRenderData, ViewportLights};
use std::path::{Path, PathBuf};

#[cfg(all(windows, feature = "audio"))]
mod footstep_audio;
mod package;
mod player_input;

struct Player {
    root: PathBuf,
    scene: SceneDocument,
    render_data: SceneRenderData,
    water_settings: Option<gv_runtime::water_config::WaterProjectSettings>,
    project_water: Vec<gv_runtime::ProjectWaterBody>,
    gpu_state: Option<egui_wgpu::RenderState>,
    viewport: Option<GpuViewport>,
    scene_skin: Option<gv_viewport::SceneSkin>,
    viewport_error: Option<String>,
    simulation: Option<gv_runtime::PlaySession>,
    simulation_objects: Option<Vec<gv_core::scene::SceneObject>>,
    simulation_error: Option<String>,
    last_frame: std::time::Instant,
    camera_target: Vec3,
    camera: PlayCamera,
    camera_follow: gv_runtime::CameraFollow,
    #[cfg(all(windows, feature = "audio"))]
    footstep_audio: Option<footstep_audio::FootstepAudio>,
    #[cfg(all(windows, feature = "audio"))]
    audio_error: Option<String>,
    #[cfg(all(windows, feature = "audio"))]
    footstep_events: Vec<gv_runtime::FootstepEvent>,
}

impl Player {
    fn open(root: &Path, gpu_state: Option<egui_wgpu::RenderState>) -> Result<Self, String> {
        let project = gv_project::open_document(root)?;
        let render_data = gv_viewport::prepare_project_scene(&project.root, &project.scene)?;
        let water_relative = Path::new("assets/water.gvwater");
        let water_settings = if project.root.join(water_relative).is_file() {
            let path = gv_project::resolve_asset(&project.root, water_relative)?;
            Some(gv_runtime::water_config::WaterProjectSettings::read_file(&path)?)
        } else {
            None
        };
        let project_water =
            water_settings.as_ref().map_or_else(|| Ok(Vec::new()), |settings| settings.water_bodies())?;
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
        #[cfg(all(windows, feature = "audio"))]
        let (footstep_audio, audio_error) = match footstep_audio::FootstepAudio::load_project(&project.root) {
            Ok(audio) => (Some(audio), None),
            Err(error) => (None, Some(error)),
        };
        Ok(Self {
            root: project.root,
            scene: project.scene,
            render_data,
            water_settings,
            project_water,
            gpu_state,
            viewport: None,
            scene_skin: None,
            viewport_error: None,
            simulation: None,
            simulation_objects: None,
            simulation_error: None,
            last_frame: std::time::Instant::now(),
            camera_target,
            camera,
            camera_follow: camera_follow_from_config(include_str!("../data/camera_follow.txt"))?,
            #[cfg(all(windows, feature = "audio"))]
            footstep_audio,
            #[cfg(all(windows, feature = "audio"))]
            audio_error,
            #[cfg(all(windows, feature = "audio"))]
            footstep_events: Vec::new(),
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
                let terrain_surfaces =
                    match gv_viewport::terrain_surface_instances(&self.render_data, &self.scene.objects) {
                        Ok(surfaces) => surfaces,
                        Err(error) => {
                            self.viewport_error = Some(error);
                            return;
                        }
                    };
                let skinned = std::mem::take(&mut self.render_data.skinned_primitives);
                let result = match skinned.len() {
                    0 => viewport
                        .upload_mesh(
                            &self.render_data.mesh_vertices,
                            &self.render_data.mesh_indices,
                            &self.render_data.mesh_sections,
                        )
                        .map(|()| None),
                    1 => {
                        let Some((object_index, transform, animated)) = skinned.into_iter().next() else {
                            self.viewport_error = Some("Skinned project primitive is missing".into());
                            return;
                        };
                        viewport
                            .upload_project_skin(
                                &self.render_data.mesh_vertices,
                                &self.render_data.mesh_indices,
                                &self.render_data.mesh_sections,
                                object_index,
                                animated,
                                terrain_surfaces,
                            )
                            .and_then(|mut skin| {
                                viewport.update_project_skin(&mut skin, 0, transform)?;
                                Ok(Some(skin))
                            })
                    }
                    _ => Err("Play currently supports one skinned character primitive per scene".into()),
                };
                match result {
                    Ok(scene_skin) => {
                        if let Err(error) = viewport.upload_project_water(&self.project_water, 0.0) {
                            self.viewport_error = Some(error);
                            return;
                        }
                        self.scene_skin = scene_skin;
                        self.viewport = Some(viewport);
                    }
                    Err(error) => self.viewport_error = Some(error),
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
        let started = (|| -> Result<_, String> {
            let objects = self.scene.objects.clone();
            let physics = gv_runtime::box_world_for_scene(&objects, &self.render_data.mesh_local_half_extents)
                .ok_or_else(|| "Could not create the built-in box physics world".to_owned())?;
            let mut session =
                gv_runtime::PlaySession::new(&objects, physics, std::time::Duration::from_nanos(7_812_500), 8)?;
            if let Some(settings) = self.water_settings.clone() {
                session.configure_water(settings)?;
            }
            let delivery_relative = Path::new("assets/delivery.json");
            if self.root.join(delivery_relative).is_file() {
                let path = gv_project::resolve_asset(&self.root, delivery_relative)?;
                let settings = gv_runtime::DeliverySettings::read_file(&path)?;
                let save_relative = Path::new("saves/delivery.gvsave");
                if self.root.join(save_relative).exists() {
                    let bytes = gv_project::read_asset(&self.root, save_relative, 4096)?;
                    let source = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
                    session.load_delivery(settings, source)?;
                } else {
                    session.start_delivery(settings)?;
                }
            }
            if let Some(transforms) = gv_core::scene::scene_world_transforms(&objects) {
                for (index, region) in &self.render_data.terrain_surfaces {
                    if let Some(transform) = transforms.get(*index).copied() {
                        session.register_terrain_surface(region.clone(), transform);
                    }
                }
            }
            #[cfg(feature = "native")]
            let session = {
                let vertices = self
                    .render_data
                    .mesh_vertices
                    .iter()
                    .map(|vertex| Vec3::from_array(vertex.position))
                    .collect::<Vec<_>>();
                let jolt = gv_runtime::jolt::world_for_scene(&objects, &vertices, &self.render_data.mesh_indices)?;
                session.with_jolt_backend(jolt.physics, jolt.bodies, jolt.character_index, jolt.character_motion)?
            };
            Ok((session, objects))
        })();
        match started {
            Ok((simulation, objects)) => {
                self.camera_follow.reset();
                self.simulation = Some(simulation);
                self.simulation_objects = Some(objects);
                self.simulation_error = None;
                self.last_frame = std::time::Instant::now();
            }
            Err(error) => self.simulation_error = Some(error),
        }
    }

    fn stop_play(&mut self) {
        self.camera_follow.reset();
        self.simulation = None;
        self.simulation_objects = None;
        self.simulation_error = None;
        self.render_data.boxes = gv_viewport::document_box_instances(&self.scene).unwrap_or_default();
    }
}

impl eframe::App for Player {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.initialize_viewport();
        ui.horizontal(|ui| {
            ui.strong("G-VISION Player");
            ui.separator();
            ui.label(self.root.display().to_string());
            ui.separator();
            ui.label(format!("{} scene objects", self.scene.objects.len()));
            ui.separator();
            ui.label("RMB orbit · wheel zoom · Play: WASD move · Shift run · C crouch · Q/E brace · Space interact");
            ui.separator();
            if self.simulation.is_some() {
                if ui.button("Stop").clicked() {
                    self.stop_play();
                }
            } else if ui.button("Play").clicked() {
                self.start_play();
            }
            if let Some(phase) = self.simulation.as_ref().and_then(gv_runtime::PlaySession::delivery_phase) {
                let label = match phase {
                    gv_runtime::DeliveryPhase::WaitingForPickup => "Cargo: waiting at pickup",
                    gv_runtime::DeliveryPhase::Carrying => "Cargo: carrying",
                    gv_runtime::DeliveryPhase::Delivered => "Cargo: delivered",
                };
                ui.label(label);
                if let Some(cargo) = self.simulation.as_ref().and_then(gv_runtime::PlaySession::cargo_balance) {
                    ui.label(format!("Stamina {:.0}% · Balance {:+.2}", cargo.stamina(), cargo.balance()));
                    ui.label(format!("Cargo {:.0}%", cargo.cargo_integrity()));
                    if cargo.stumbling() {
                        ui.colored_label(egui::Color32::YELLOW, "Stumbling · brace to recover");
                    }
                }
                if let Some(result) = self.simulation.as_ref().and_then(gv_runtime::PlaySession::delivery_result) {
                    ui.label(format!("Score {} · {}% integrity", result.score, result.cargo_integrity_percent));
                }
                if ui.button("Save Delivery").clicked() {
                    self.simulation_error = match self.simulation.as_ref() {
                        Some(session) => match session.save_delivery() {
                            Ok(Some(source)) => gv_project::write_asset(
                                &self.root,
                                Path::new("saves/delivery.gvsave"),
                                source.as_bytes(),
                                4096,
                            )
                            .map(|()| "Saved delivery progress".to_owned())
                            .err(),
                            Ok(None) => Some("No delivery route is active".into()),
                            Err(error) => Some(error),
                        },
                        None => Some("No delivery route is active".into()),
                    };
                }
            }
            if let Some(skin) = &mut self.scene_skin {
                if skin.clip_count() > 1 {
                    let current = skin.current_clip().unwrap_or(0);
                    let mut selected = current;
                    egui::ComboBox::from_id_salt("player-animation-clip")
                        .selected_text(skin.clip_label(current).unwrap_or_else(|| "Animation".into()))
                        .show_ui(ui, |ui| {
                            for index in 0..skin.clip_count() {
                                ui.selectable_value(
                                    &mut selected,
                                    index,
                                    skin.clip_label(index).unwrap_or_else(|| "Animation".into()),
                                );
                            }
                        });
                    if selected != current {
                        if let Err(error) = skin.transition_to_clip(selected) {
                            self.simulation_error = Some(format!("Could not transition animation: {error}"));
                        }
                    }
                }
            }
        });
        if let Some(viewport) = self.viewport.as_mut() {
            egui::CollapsingHeader::new("Performance").show(ui, |ui| {
                let mut stats = viewport.viewport_stats();
                if let Some(loss) = &stats.device_loss {
                    ui.colored_label(
                        egui::Color32::LIGHT_RED,
                        format!("GPU device lost ({:?}): {}. Restart Player to continue.", loss.reason, loss.message),
                    );
                }
                let mut enabled = stats.gpu_timing_enabled;
                if ui.checkbox(&mut enabled, "Capture GPU timestamps").changed() {
                    if let Err(error) = viewport.set_gpu_timing_enabled(enabled) {
                        ui.colored_label(egui::Color32::YELLOW, error);
                    }
                    stats = viewport.viewport_stats();
                }
                if let Some(cpu) = frame.info().cpu_usage {
                    ui.label(format!("Frame CPU: {:.2} ms", f64::from(cpu) * 1_000.0));
                }
                let gpu = stats
                    .gpu_render_time
                    .map_or_else(|| "pending".to_owned(), |time| format!("{:.2} ms", time.as_secs_f64() * 1_000.0));
                ui.label(format!("GPU render: {gpu}"));
                if let Some(water) = stats.gpu_water_time {
                    ui.label(format!("GPU water: {:.2} ms", water.as_secs_f64() * 1_000.0));
                }
                if let Some(bytes) = stats.renderer_gpu_memory_bytes {
                    ui.label(format!("Reported renderer GPU memory: {:.1} MiB", bytes as f64 / (1024.0 * 1024.0)));
                }
                if let Some(error) = &stats.gpu_timing_error {
                    ui.colored_label(egui::Color32::YELLOW, error);
                }
            });
        }
        ui.separator();
        if let Some(error) = &self.simulation_error {
            ui.colored_label(egui::Color32::LIGHT_RED, format!("Simulation stopped: {error}"));
        }
        #[cfg(all(windows, feature = "audio"))]
        if let Some(error) = &self.audio_error {
            ui.colored_label(egui::Color32::YELLOW, format!("Footstep audio unavailable: {error}"));
        }
        let now = std::time::Instant::now();
        let frame_delta = now.duration_since(self.last_frame).min(std::time::Duration::from_millis(250));
        self.last_frame = now;
        self.update_camera(&ctx, frame_delta, self.simulation.is_none());
        if let (Some(simulation), Some(objects)) = (&mut self.simulation, &mut self.simulation_objects) {
            let controls = player_input::sample(&ctx, self.camera.yaw);
            simulation.set_character_input(controls.wish_direction, controls.run, controls.crouch, controls.jump);
            simulation.set_cargo_bracing(controls.brace_left, controls.brace_right);
            if controls.jump {
                simulation.queue_space();
                if simulation.delivery_phase().is_some() {
                    if let Some(index) = simulation.controlled_body_index() {
                        if let Some(transform) =
                            gv_core::scene::scene_world_transforms(objects).and_then(|poses| poses.get(index).copied())
                        {
                            if let Err(error) = simulation.interact_delivery(transform.position) {
                                self.simulation_error = Some(error);
                            }
                        }
                    }
                }
            }
            match simulation.advance(objects, frame_delta) {
                Ok(_) => {
                    if let Some(boxes) = gv_viewport::scene_box_instances(objects) {
                        self.render_data.boxes = boxes;
                    }
                    #[cfg(all(windows, feature = "audio"))]
                    {
                        self.footstep_events.clear();
                        simulation.take_footstep_events(&mut self.footstep_events);
                        if let (Some(audio), Some(position)) =
                            (self.footstep_audio.as_mut(), controlled_character_position(simulation, objects))
                        {
                            let listener = gv_audio::Listener {
                                position: self.camera.eye(self.camera_target),
                                right: Vec3::new(self.camera.yaw.cos(), 0.0, -self.camera.yaw.sin()),
                            };
                            for event in &self.footstep_events {
                                if let Err(error) = audio.play(event.sound, position, listener) {
                                    self.audio_error = Some(error);
                                    break;
                                }
                            }
                        }
                    }
                    ctx.request_repaint_after(std::time::Duration::from_millis(8));
                }
                Err(error) => {
                    self.simulation_error = Some(error);
                    self.simulation = None;
                    self.simulation_objects = None;
                }
            }
        }
        if let (Some(simulation), Some(objects)) = (&self.simulation, &self.simulation_objects) {
            if let Some(target) = controlled_character_position(simulation, objects) {
                self.camera_target = smoothed_play_target(&mut self.camera_follow, target, frame_delta);
            }
        }
        if let Some(error) = &self.viewport_error {
            ui.colored_label(egui::Color32::LIGHT_RED, format!("Viewport initialization failed: {error}"));
            return;
        }
        let size = ui.available_size().max(egui::vec2(1., 1.));
        let aspect = size.x / size.y;
        let eye = self.camera.eye(self.camera_target);
        let view = Mat4::look_at_rh(eye, self.camera_target, Vec3::Y);
        let distance = self.camera.distance.max(0.1);
        let lights = self.lights();
        let transform = self.scene_skin.as_ref().and_then(|skin| {
            let objects = self.simulation_objects.as_deref().unwrap_or(&self.scene.objects);
            let index = self
                .simulation
                .as_ref()
                .and_then(gv_runtime::PlaySession::controlled_body_index)
                .unwrap_or(skin.object_index);
            gv_core::scene::scene_world_transforms(objects)?.get(index).copied()
        });
        let water_seconds = self.simulation.as_ref().map_or(0.0, |simulation| simulation.ticks() as f64 * 0.0078125);
        if let Err(error) = self.viewport.as_mut().expect("viewport initialized").update_project_water(water_seconds) {
            self.viewport_error = Some(error);
            return;
        }
        if let (Some(scene_skin), Some(transform)) = (&mut self.scene_skin, transform) {
            let tick = self.simulation.as_ref().map_or(0, gv_runtime::PlaySession::ticks);
            if let Err(error) =
                self.viewport.as_mut().expect("viewport initialized").update_project_skin(scene_skin, tick, transform)
            {
                self.viewport_error = Some(error);
                return;
            }
        }
        let output = self.viewport.as_mut().expect("viewport initialized").render_with_skin(
            &ctx,
            &self.render_data.boxes,
            view,
            eye,
            [distance, aspect],
            lights,
            self.scene_skin.as_ref().map(gv_viewport::SceneSkin::skin),
        );
        match output {
            Ok(Some(texture)) => {
                ui.image((texture, size));
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            Ok(None) => {
                ui.spinner();
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            Err(error) => {
                self.viewport_error = Some(error);
            }
        }
    }
}

impl Player {
    fn update_camera(&mut self, ctx: &egui::Context, frame_delta: std::time::Duration, allow_keyboard: bool) {
        let keyboard_allowed = allow_keyboard && !ctx.egui_wants_keyboard_input();
        let (orbit, zoom, forward, backward, left, right, down, up, keyboard_allowed) = ctx.input(|input| {
            let orbit = if input.pointer.button_down(egui::PointerButton::Secondary) {
                input.pointer.delta()
            } else {
                egui::Vec2::ZERO
            };
            (
                orbit,
                input.smooth_scroll_delta.y,
                input.key_down(egui::Key::W),
                input.key_down(egui::Key::S),
                input.key_down(egui::Key::A),
                input.key_down(egui::Key::D),
                input.key_down(egui::Key::Q),
                input.key_down(egui::Key::E),
                keyboard_allowed,
            )
        });
        self.camera.yaw = (self.camera.yaw + orbit.x * 0.005 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        self.camera.pitch = (self.camera.pitch - orbit.y * 0.005).clamp(-1.52, 1.52);
        self.camera.distance = (self.camera.distance * (-zoom * 0.001).exp()).clamp(0.1, 5000.);
        if !keyboard_allowed {
            return;
        }
        let speed = self.camera.distance.max(1.) * frame_delta.as_secs_f32() * 0.8;
        let (forward_axis, right_axis) = camera_planar_axes(self.camera.yaw);
        let pressed = |value| if value { 1. } else { 0. };
        self.camera_target += forward_axis * (pressed(forward) - pressed(backward)) * speed;
        self.camera_target += right_axis * (pressed(right) - pressed(left)) * speed;
        self.camera_target.y += (pressed(up) - pressed(down)) * speed;
    }
}

fn camera_planar_axes(yaw: f32) -> (Vec3, Vec3) {
    (Vec3::new(-yaw.sin(), 0., -yaw.cos()), Vec3::new(yaw.cos(), 0., -yaw.sin()))
}

fn controlled_character_position(
    simulation: &gv_runtime::PlaySession,
    objects: &[gv_core::scene::SceneObject],
) -> Option<Vec3> {
    let index = simulation.controlled_body_index()?;
    gv_core::scene::scene_world_transforms(objects)?.get(index).map(|transform| transform.position)
}

fn smoothed_play_target(follow: &mut gv_runtime::CameraFollow, target: Vec3, delta: std::time::Duration) -> Vec3 {
    follow.step(target, delta.as_secs_f32()).unwrap_or(target)
}

fn camera_follow_from_config(source: &str) -> Result<gv_runtime::CameraFollow, String> {
    let mut values = source.split_whitespace();
    let response_seconds = values
        .next()
        .ok_or("Camera follow data is missing response seconds")?
        .parse::<f32>()
        .map_err(|error| error.to_string())?;
    let snap_distance = values
        .next()
        .ok_or("Camera follow data is missing snap distance")?
        .parse::<f32>()
        .map_err(|error| error.to_string())?;
    if values.next().is_some() {
        return Err("Camera follow data has extra values".into());
    }
    gv_runtime::CameraFollow::new(response_seconds, snap_distance)
        .ok_or_else(|| "Camera follow data contains invalid values".to_owned())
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
    for (_, transform, animated) in &data.skinned_primitives {
        for vertex in &animated.geometry.mesh.vertices {
            let position = transform.position + transform.rotation * (vertex.position * transform.scale);
            min = min.min(position);
            max = max.max(position);
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return (Vec3::ZERO, 4.);
    }
    let center = (min + max) * 0.5;
    (center, (max - min).length().max(1.) * 0.5)
}

fn check_project(root: &Path) -> Result<String, String> {
    let project = gv_project::open_document(root)?;
    let render_data = gv_viewport::prepare_project_scene(&project.root, &project.scene)?;
    Ok(format!(
        "Opened {} · {} scene object(s) · {} mesh vertex/{} index records",
        project.root.display(),
        project.scene.objects.len(),
        render_data.mesh_vertices.len(),
        render_data.mesh_indices.len()
    ))
}

fn smoke_project(root: &Path) -> Result<String, String> {
    let mut player = Player::open(root, None)?;
    player.start_play();
    if let Some(error) = player.simulation_error.take() {
        return Err(error);
    }
    let simulation = player.simulation.as_mut().ok_or("Player did not create a PlaySession")?;
    let objects = player.simulation_objects.as_mut().ok_or("Player did not prepare runtime scene objects")?;
    match simulation.tick_fixed(objects, std::time::Duration::from_nanos(7_812_500)) {
        gv_core::visual_script::playback::TickResult::Complete => {}
        gv_core::visual_script::playback::TickResult::PausedAt { object, node } => {
            return Err(format!("Player Play smoke paused at object {object}, node {node}"));
        }
        gv_core::visual_script::playback::TickResult::Failed => {
            return Err("Player Play smoke failed to advance one fixed tick".into());
        }
    }
    Ok(format!("Player Play smoke passed: {} object(s), one fixed tick", objects.len()))
}

fn run() -> eframe::Result {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|arg| arg == "--package") {
        if args.len() != 3 {
            eprintln!("Usage: gv-player --package <project-folder> <new-output-folder>");
            std::process::exit(2);
        }
        let executable = std::env::current_exe().unwrap_or_else(|error| {
            eprintln!("Could not locate player executable: {error}");
            std::process::exit(2);
        });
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
        let Some(root) = args.get(1) else {
            eprintln!("Missing project folder after --check-project");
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
    if args.first().is_some_and(|arg| arg == "--smoke-project") {
        if args.len() != 2 {
            eprintln!("Usage: gv-player --smoke-project <project-folder>");
            std::process::exit(2);
        }
        match smoke_project(Path::new(&args[1])) {
            Ok(summary) => println!("{summary}"),
            Err(error) => {
                eprintln!("Player Play smoke failed: {error}");
                std::process::exit(2);
            }
        }
        return Ok(());
    }

    let Some(project_root) = args.iter().position(|arg| arg == "--project").and_then(|i| args.get(i + 1)) else {
        eprintln!("Usage: gv-player --project <project-folder> | --check-project <project-folder> | --smoke-project <project-folder> | --package <project-folder> <new-output-folder> | --verify-package <package-folder>");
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
    fn play_camera_target_tracks_the_shared_controlled_character() {
        let object = SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Character".into(),
            position: Vec3::new(4.0, 0.5, -3.0),
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.3, 0.5, 0.8, 0.],
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::default(),
            camera: None,
        };
        let objects = vec![object.clone()];
        let physics = gv_runtime::box_world_for_scene(&objects, &[None]).unwrap();
        let simulation =
            gv_runtime::PlaySession::new(&objects, physics, std::time::Duration::from_nanos(7_812_500), 8).unwrap();
        assert_eq!(controlled_character_position(&simulation, &objects), Some(object.position));
    }

    #[test]
    fn play_camera_smooths_small_motion_and_snaps_large_teleports() {
        let mut follow = gv_runtime::CameraFollow::new(0.15, 10.0).unwrap();
        assert_eq!(smoothed_play_target(&mut follow, Vec3::ZERO, std::time::Duration::ZERO), Vec3::ZERO);
        let target = smoothed_play_target(&mut follow, Vec3::X, std::time::Duration::from_millis(16));
        assert!(target.x > 0.0 && target.x < 1.0);
        assert_eq!(
            smoothed_play_target(&mut follow, Vec3::X * 20.0, std::time::Duration::from_millis(16)),
            Vec3::X * 20.0
        );
    }

    #[test]
    fn camera_input_sampling_does_not_reenter_the_egui_context_lock() {
        let root = std::env::temp_dir().join(format!("gv-player-camera-input-{}", uuid::Uuid::new_v4()));
        let scene = SceneDocument {
            objects: vec![SceneObject {
                id: uuid::Uuid::new_v4(),
                parent: None,
                name: "Camera input test".into(),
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
        let mut player = Player::open(&root, None).unwrap();
        let context = egui::Context::default();
        let mut output = context.run_ui(Default::default(), |ui| {
            player.update_camera(ui.ctx(), std::time::Duration::from_millis(16), true);
        });
        output.textures_delta.clear();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn camera_follow_data_rejects_invalid_or_extra_values() {
        assert!(camera_follow_from_config("0.15 10.0\n").is_ok());
        assert!(camera_follow_from_config("NaN 10.0").is_err());
        assert!(camera_follow_from_config("0.15 10.0 unexpected").is_err());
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
            .advance(player.simulation_objects.as_mut().unwrap(), std::time::Duration::from_nanos(7_812_500))
            .unwrap();
        assert!(
            player.simulation_objects.as_ref().unwrap()[0].position.y > object.position.y,
            "before={:?}, after={:?}",
            object.position,
            player.simulation_objects.as_ref().unwrap()[0].position
        );
        assert_eq!(player.scene.objects[0], object, "play should not mutate the authored scene");

        player.stop_play();
        assert!(player.simulation.is_none());
        assert!(player.simulation_objects.is_none());
        assert_eq!(player.scene.objects[0], object);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_water_file_is_loaded_before_player_play() {
        let root = std::env::temp_dir().join(format!("gv-player-water-{}", uuid::Uuid::new_v4()));
        let object = SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "River character".into(),
            position: Vec3::new(0.0, 0.5, 0.0),
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.3, 0.5, 0.8, 0.],
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::default(),
            camera: None,
        };
        let scene = SceneDocument {
            objects: vec![object.clone()],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        gv_project::create(&root, &encode_document(&scene)).unwrap();
        std::fs::write(root.join("assets/water.gvwater"), "GWW1 0\nbody -5 -5 5 5 1 2 0\n").unwrap();
        let mut player = Player::open(&root, None).unwrap();
        player.start_play();
        assert!(player.simulation.is_some(), "player should create a shared play session");
        for _ in 0..50 {
            player
                .simulation
                .as_mut()
                .unwrap()
                .advance(player.simulation_objects.as_mut().unwrap(), std::time::Duration::from_nanos(7_812_500))
                .unwrap();
        }
        let played_position = player.simulation_objects.as_ref().unwrap()[0].position;
        assert!(played_position.x > 0.0, "project current should move the character: {played_position:?}");
        player.stop_play();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_delivery_file_wires_pickup_into_shared_player_session() {
        let root = std::env::temp_dir().join(format!("gv-player-delivery-{}", uuid::Uuid::new_v4()));
        let object = SceneObject {
            id: uuid::Uuid::new_v4(),
            parent: None,
            name: "Delivery character".into(),
            position: Vec3::new(0.0, 0.55, 0.0),
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.3, 0.5, 0.8, 0.],
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::default(),
            camera: None,
        };
        let scene = SceneDocument {
            objects: vec![object],
            sun: SunSettings::default(),
            point: PointSettings::default(),
            spot: SpotSettings::default(),
        };
        gv_project::create(&root, &encode_document(&scene)).unwrap();
        std::fs::write(
            root.join("assets/delivery.json"),
            r#"{"pickup_position":[0.0,0.55,0.0],"delivery_position":[10.0,0.55,0.0],"pickup_radius_m":1.0,"delivery_radius_m":1.0,"cargo_mass_kg":20.0,"cargo_mount_position":[0.0,0.0,0.0],"time_limit_ticks":20,"time_score_per_tick":1,"integrity_score_per_percent":1}"#,
        )
        .unwrap();
        let mut player = Player::open(&root, None).unwrap();
        player.start_play();
        let session = player.simulation.as_mut().unwrap();
        assert_eq!(session.delivery_phase(), Some(gv_runtime::DeliveryPhase::WaitingForPickup));
        assert!(session.interact_delivery(Vec3::new(0.0, 0.55, 0.0)).unwrap());
        assert_eq!(session.delivery_phase(), Some(gv_runtime::DeliveryPhase::Carrying));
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
        std::fs::write(root.join("assets/water.gvwater"), "GWW1 0.2\nbody -5 -5 5 5 0.0 0.0 0.0\n").unwrap();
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
