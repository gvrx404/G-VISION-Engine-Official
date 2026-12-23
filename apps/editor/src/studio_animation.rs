//! Local glTF animation audition in the Studio GPU viewport.
use crate::studio_gpu::{GpuViewport, DEFAULT_LIGHTS};
use eframe::egui;
use glam::{Mat4, Vec3};
use gv_animation::{player::PlaybackClock, Playback};
use gv_assets::gltf_animation::{NamedClip, SkinnedPrimitiveInfo};
use gv_render_wgpu::asset_skinning::{ImportedSkinning, SkinLodEvaluator};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

struct ValidationResult {
    clip_index: usize,
    tolerance: f32,
    report: Result<Option<gv_assets::gltf_skeleton::ClipLodError>, String>,
}

struct ValidationJob {
    receiver: std::sync::mpsc::Receiver<ValidationResult>,
    cancelled: Arc<AtomicBool>,
}

pub struct AnimationPreview {
    pub open: bool,
    path: String,
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
    entries: Vec<SkinnedPrimitiveInfo>,
    entry_filter: String,
    entry: Option<usize>,
    viewport: Option<GpuViewport>,
    skin: Option<ImportedSkinning>,
    lod: Option<SkinLodEvaluator>,
    reduced_clips: Vec<gv_animation::AnimationClip>,
    lod_joint_limit: usize,
    retained_joints: Vec<bool>,
    built_config: Option<(usize, bool, Vec<bool>)>,
    importance: Option<gv_assets::gltf_skeleton::JointImportance>,
    validation_skin: Option<gv_assets::gltf_skeleton::ImportedPrimitiveSkin>,
    validation: Option<ValidationJob>,
    validation_samples: usize,
    validation_tolerance: f32,
    weighted_lod: bool,
    joint_filter: String,
    use_lod: bool,
    auto_lod: bool,
    lod_zoom: f32,
    clips: Vec<NamedClip>,
    clip_filter: String,
    selected: usize,
    clock: Option<PlaybackClock>,
    playing: bool,
    speed: f64,
    looping: bool,
    reverse: bool,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    last: Instant,
    status: String,
}

impl Default for AnimationPreview {
    fn default() -> Self {
        Self {
            open: false,
            path: String::new(),
            mesh_index: 0,
            primitive_index: 0,
            skin_index: 0,
            entries: Vec::new(),
            entry_filter: String::new(),
            entry: None,
            viewport: None,
            skin: None,
            lod: None,
            reduced_clips: Vec::new(),
            lod_joint_limit: 32,
            retained_joints: Vec::new(),
            built_config: None,
            importance: None,
            validation_skin: None,
            validation: None,
            validation_samples: 9,
            validation_tolerance: 0.05,
            weighted_lod: false,
            joint_filter: String::new(),
            use_lod: false,
            auto_lod: false,
            lod_zoom: 2.,
            clips: Vec::new(),
            clip_filter: String::new(),
            selected: 0,
            clock: None,
            playing: false,
            speed: 1.,
            looping: true,
            reverse: false,
            yaw: 0.7,
            pitch: 0.46365,
            zoom: 1.,
            last: Instant::now(),
            status: String::new(),
        }
    }
}

// Return whether playback reached an end and should pause.
fn advance_preview(
    clock: &mut PlaybackClock,
    delta: f64,
    speed: f64,
    duration: f64,
    looping: bool,
) -> Result<bool, String> {
    if !delta.is_finite() || delta < 0. || !speed.is_finite() || !duration.is_finite() || duration <= 0. {
        return Err("Invalid playback parameters".into());
    }
    let next = clock.sample_time() + delta * speed;
    if !next.is_finite() {
        return Err("Playback time overflow".into());
    }
    let ended = !looping && ((speed > 0. && next >= duration) || (speed < 0. && next <= 0.));
    let time = if looping { next.rem_euclid(duration) } else { next.clamp(0., duration) };
    clock.seek(time).map_err(|error| error.to_string())?;
    Ok(ended)
}

fn preview_joint_selection(count: usize, prefix: usize, extra: &[bool]) -> impl Iterator<Item = usize> + '_ {
    (0..count).filter(move |&i| i < prefix || extra.get(i).copied().unwrap_or(false))
}

// Zoom is relative to the preview bounds. Keep a band around the threshold
// so small camera movements do not repeatedly switch levels.
fn preview_lod_active(previous: bool, zoom: f32, threshold: f32) -> bool {
    if previous {
        zoom >= threshold * 0.8
    } else {
        zoom >= threshold
    }
}

impl AnimationPreview {
    fn load(&mut self, state: Option<&egui_wgpu::RenderState>) -> Result<(), String> {
        let state = state.ok_or("Studio GPU renderer unavailable")?;
        let asset = gv_assets::gltf_animation::import_animated_primitive_file(
            std::path::Path::new(&self.path),
            self.mesh_index,
            self.primitive_index,
            self.skin_index,
        )?;
        let validation_skin = asset.geometry.skin.clone();
        let importance = asset.geometry.skin.joint_importance().map_err(|e| e.to_string())?;
        let mut viewport = GpuViewport::new(state)?;
        let skin = viewport.upload_skin(asset.geometry)?;
        let clock = asset
            .clips
            .first()
            .map(|clip| PlaybackClock::for_clip(&clip.clip, Playback::Clamp))
            .transpose()
            .map_err(|e| e.to_string())?;
        if let Some(clip) = asset.clips.first() {
            viewport.update_skin_clip(&skin, &clip.clip, 0.)?;
        }
        self.status = format!("Loaded {} animation clips", asset.clips.len());
        self.viewport = Some(viewport);
        self.retained_joints = vec![false; skin.skeleton().joints().len()];
        self.built_config = None;
        self.importance = Some(importance);
        self.validation_skin = Some(validation_skin);
        self.discard_validation();
        self.weighted_lod = false;
        self.joint_filter.clear();
        self.skin = Some(skin);
        self.lod = None;
        self.reduced_clips.clear();
        self.use_lod = false;
        self.auto_lod = false;
        self.clips = asset.clips;
        self.clip_filter.clear();
        self.clock = clock;
        self.selected = 0;
        self.playing = false;
        self.last = Instant::now();
        Ok(())
    }

    fn build_lod(&mut self) -> Result<(), String> {
        let skin = self.skin.as_ref().ok_or("Load a skin first")?;
        let count = skin.skeleton().joints().len();
        let selected: Vec<_> = if self.weighted_lod {
            let required: Vec<_> =
                self.retained_joints.iter().enumerate().filter_map(|(i, &keep)| keep.then_some(i)).collect();
            self.importance
                .as_ref()
                .ok_or("Joint weights unavailable")?
                .select(self.lod_joint_limit, &required)
                .map_err(|e| e.to_string())?
        } else {
            preview_joint_selection(count, self.lod_joint_limit, &self.retained_joints).collect()
        };
        let layout =
            gv_animation::skeleton_lod::SkeletonLod::new(skin.skeleton(), &selected).map_err(|e| e.to_string())?;
        let clips = self
            .clips
            .iter()
            .map(|clip| layout.reduce_clip(&clip.clip))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let evaluator = skin.create_lod_evaluator(&layout).map_err(|e| e.to_string())?;
        self.built_config = Some((self.lod_joint_limit, self.weighted_lod, self.retained_joints.clone()));
        self.discard_validation();
        self.lod = Some(evaluator);
        self.reduced_clips = clips;
        self.use_lod = true;
        let coverage =
            self.importance.as_ref().and_then(|importance| importance.retained_fraction(layout.source_indices()).ok());
        self.status = match coverage {
            Some(fraction) => format!(
                "Built LOD with {} of {} joints, {:.1}% weight coverage",
                layout.source_indices().len(),
                count,
                fraction * 100.
            ),
            None => format!("Built LOD with {} of {} joints", layout.source_indices().len(), count),
        };
        Ok(())
    }

    fn discard_validation(&mut self) {
        if let Some(job) = self.validation.take() {
            job.cancelled.store(true, Ordering::Relaxed);
        }
    }

    fn start_validation(&mut self) -> Result<(), String> {
        let skin = self.skin.as_ref().ok_or("Load a skin first")?;
        let source = self.validation_skin.as_ref().ok_or("Source skin unavailable")?.clone();
        let layout = self.lod.as_ref().ok_or("Build an LOD first")?.layout().clone();
        let clip = self.clips.get(self.selected).ok_or("Select a clip")?.clip.clone();
        let positions: Vec<_> = skin.mesh.vertices.iter().map(|v| v.position).collect();
        let clip_index = self.clips[self.selected].source_index;
        let samples = self.validation_samples;
        let tolerance = self.validation_tolerance;
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("lod-validation".into())
            .spawn(move || {
                let times: Vec<_> = (0..samples).map(|i| clip.duration() * i as f32 / (samples - 1) as f32).collect();
                let result = source
                    .measure_clip_lod_error_until(&layout, &clip, &times, &positions, || {
                        worker_cancelled.load(Ordering::Relaxed)
                    })
                    .map_err(|e| e.to_string());
                let _ = send.send(ValidationResult { clip_index, tolerance, report: result });
            })
            .map_err(|e| e.to_string())?;
        self.validation = Some(ValidationJob { receiver: receive, cancelled });
        self.status = "Validating LOD deformation...".into();
        Ok(())
    }

    fn poll_validation(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.validation else { return };
        match job.receiver.try_recv() {
            Ok(ValidationResult { clip_index, tolerance, report: result }) => {
                self.status = match result {
                    Ok(Some(report)) => format!(
                        "Clip {}: {} | max {:.4}, RMS {:.4}, worst at {:.3}s ({} samples, tolerance {:.4})",
                        clip_index,
                        if report.max_distance <= tolerance { "PASS" } else { "FAIL" },
                        report.max_distance,
                        report.rms_distance,
                        report.worst_time,
                        report.samples,
                        tolerance
                    ),
                    Ok(None) => "LOD validation cancelled".into(),
                    Err(error) => error,
                };
                self.validation = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(100))
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.status = "LOD validation worker stopped".into();
                self.validation = None;
            }
        }
    }

    pub fn show(&mut self, ctx: &egui::Context, state: Option<&egui_wgpu::RenderState>) {
        if !self.open {
            self.discard_validation();
            self.last = Instant::now();
            return;
        }
        self.poll_validation(ctx);
        let mut open = self.open;
        egui::Window::new("Animation preview").open(&mut open).default_width(540.).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Local glTF / GLB");
                if ui.text_edit_singleline(&mut self.path).changed() {
                    self.entries.clear();
                    self.entry = None;
                }
                if ui.button("Inspect").clicked() {
                    match gv_assets::gltf_animation::list_skinned_primitives_file(std::path::Path::new(&self.path)) {
                        Ok(entries) => {
                            self.status = format!("Found {} skinned primitives", entries.len());
                            self.entry = None;
                            self.entries = entries;
                        }
                        Err(error) => {
                            self.entries.clear();
                            self.entry = None;
                            self.status = error;
                        }
                    }
                }
            });
            if !self.entries.is_empty() {
                ui.horizontal(|ui| {
                    ui.label("Filter");
                    ui.text_edit_singleline(&mut self.entry_filter);
                    if ui.button("Clear").clicked() {
                        self.entry_filter.clear();
                    }
                });
                let filter = self.entry_filter.trim().to_lowercase();
                let label = |entry: &SkinnedPrimitiveInfo| {
                    format!(
                        "{} | mesh {} / primitive {} / skin {} ({})",
                        entry.mesh_name.as_deref().unwrap_or("Mesh"),
                        entry.mesh_index,
                        entry.primitive_index,
                        entry.skin_index,
                        entry.skin_name.as_deref().unwrap_or("Unnamed")
                    )
                };
                egui::ComboBox::from_id_salt("skinned-primitive")
                    .selected_text(
                        self.entry
                            .and_then(|i| self.entries.get(i))
                            .map(label)
                            .unwrap_or_else(|| "Select skinned primitive".into()),
                    )
                    .show_ui(ui, |ui| {
                        for (i, entry) in self.entries.iter().enumerate() {
                            let text = label(entry);
                            if !text.to_lowercase().contains(&filter) {
                                continue;
                            }
                            if ui.selectable_value(&mut self.entry, Some(i), text).clicked() {
                                self.mesh_index = entry.mesh_index;
                                self.primitive_index = entry.primitive_index;
                                self.skin_index = entry.skin_index;
                            }
                        }
                    });
            }
            ui.horizontal(|ui| {
                for (label, value) in [
                    ("Mesh", &mut self.mesh_index),
                    ("Primitive", &mut self.primitive_index),
                    ("Skin", &mut self.skin_index),
                ] {
                    ui.label(label);
                    if ui.add(egui::DragValue::new(value).range(0..=4095)).changed() {
                        self.entry = None;
                    }
                }
                if ui.button("Load").clicked() {
                    if let Err(error) = self.load(state) {
                        self.status = error;
                    }
                }
            });
            let now = Instant::now();
            let dt = (now - self.last).as_secs_f64().min(0.1);
            self.last = now;
            let mut sample = false;
            if let Some(skin) = &self.skin {
                let count = skin.skeleton().joints().len();
                if count > 0 && !self.clips.is_empty() {
                    self.lod_joint_limit = self.lod_joint_limit.clamp(1, count);
                    egui::CollapsingHeader::new("Additional joints to retain").show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Filter joints");
                            ui.text_edit_singleline(&mut self.joint_filter);
                            if ui.button("Clear").clicked() {
                                self.joint_filter.clear();
                            }
                        });
                        let filter = self.joint_filter.trim().to_lowercase();
                        egui::ScrollArea::vertical().max_height(160.).show(ui, |ui| {
                            for (i, joint) in skin.skeleton().joints().iter().enumerate() {
                                if !joint.name.to_lowercase().contains(&filter) {
                                    continue;
                                }
                                if let Some(retain) = self.retained_joints.get_mut(i) {
                                    ui.add_enabled(
                                        self.weighted_lod || i >= self.lod_joint_limit,
                                        egui::Checkbox::new(retain, format!("{i}: {}", joint.name)),
                                    );
                                }
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.lod_joint_limit).range(1..=count).prefix("Joints "));
                        ui.checkbox(&mut self.weighted_lod, "Use vertex weights");
                        if ui.button("Build LOD").clicked() {
                            match self.build_lod() {
                                Ok(()) => sample = true,
                                Err(error) => self.status = error,
                            }
                        }
                        if ui
                            .add_enabled(self.lod.is_some(), egui::Checkbox::new(&mut self.auto_lod, "Auto LOD"))
                            .changed()
                        {
                            sample = true;
                        }
                        if ui
                            .add_enabled(
                                self.lod.is_some() && !self.auto_lod,
                                egui::Checkbox::new(&mut self.use_lod, "Use LOD"),
                            )
                            .changed()
                        {
                            sample = true;
                        }
                    });
                    if self.lod.is_some() {
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut self.validation_samples).range(2..=33).prefix("Samples "));
                            ui.add(
                                egui::DragValue::new(&mut self.validation_tolerance)
                                    .range(0.0..=1000.)
                                    .speed(0.005)
                                    .prefix("Tolerance "),
                            );
                        });
                    }
                    if self.lod.is_some()
                        && ui
                            .add_enabled(self.validation.is_none(), egui::Button::new("Validate LOD deformation"))
                            .clicked()
                    {
                        if let Err(error) = self.start_validation() {
                            self.status = error;
                        }
                        ctx.request_repaint();
                    }
                    if let Some(job) = &self.validation {
                        if ui.button("Cancel validation").clicked() {
                            job.cancelled.store(true, Ordering::Relaxed);
                            self.status = "Cancelling LOD validation...".into();
                            ctx.request_repaint();
                        }
                    }
                    if self.lod.is_some()
                        && !self.built_config.as_ref().is_some_and(|(limit, weighted, retained)| {
                            *limit == self.lod_joint_limit
                                && *weighted == self.weighted_lod
                                && *retained == self.retained_joints
                        })
                    {
                        ui.label("Build LOD to apply the updated joint selection.");
                    }
                }
            }
            if self.lod.is_some() && self.auto_lod {
                ui.add(egui::Slider::new(&mut self.lod_zoom, 0.5..=6.).text("LOD zoom threshold"));
                let active = preview_lod_active(self.use_lod, self.zoom, self.lod_zoom);
                if active != self.use_lod {
                    self.use_lod = active;
                    sample = true;
                }
            }
            if !self.clips.is_empty() {
                let label = |clip: &NamedClip| {
                    let name = clip.name.clone().unwrap_or_else(|| format!("Animation {}", clip.source_index));
                    format!("{} | {:.2} s", name, clip.clip.duration())
                };
                if self.clips.len() > 8 {
                    ui.horizontal(|ui| {
                        ui.label("Filter clips");
                        ui.text_edit_singleline(&mut self.clip_filter);
                        if ui.button("Clear").clicked() {
                            self.clip_filter.clear();
                        }
                    });
                }
                let filter = self.clip_filter.trim().to_lowercase();
                let old = self.selected;
                egui::ComboBox::from_id_salt("animation-clip")
                    .selected_text(label(&self.clips[self.selected]))
                    .show_ui(ui, |ui| {
                        for (i, clip) in self.clips.iter().enumerate() {
                            let text = label(clip);
                            if text.to_lowercase().contains(&filter) {
                                ui.selectable_value(&mut self.selected, i, text);
                            }
                        }
                    });
                if old != self.selected {
                    self.clock = PlaybackClock::for_clip(&self.clips[self.selected].clip, Playback::Clamp).ok();
                    sample = true;
                }
                if let Some(clock) = &mut self.clock {
                    ui.horizontal(|ui| {
                        if ui.button(if self.playing { "Pause" } else { "Play" }).clicked() {
                            self.playing = !self.playing;
                            if self.playing {
                                let duration = f64::from(self.clips[self.selected].clip.duration());
                                if self.reverse && clock.sample_time() <= 0. {
                                    let _ = clock.seek(duration);
                                } else if !self.reverse && clock.sample_time() >= duration {
                                    let _ = clock.seek(0.);
                                }
                                sample = true;
                            }
                        }
                        if ui.button("Start").clicked() {
                            let _ = clock.seek(0.);
                            sample = true;
                        }
                        ui.checkbox(&mut self.looping, "Loop");
                        ui.checkbox(&mut self.reverse, "Reverse");
                        if ui.button("-1 frame").clicked() {
                            self.playing = false;
                            let _ = clock.seek(clock.sample_time() - 1. / 30.);
                            sample = true;
                        }
                        if ui.button("+1 frame").clicked() {
                            self.playing = false;
                            let _ = clock.seek(clock.sample_time() + 1. / 30.);
                            sample = true;
                        }
                    });
                    ui.add(egui::Slider::new(&mut self.speed, 0.1..=3.).text("Speed"));
                    let duration = f64::from(self.clips[self.selected].clip.duration());
                    let mut time = clock.sample_time();
                    if ui.add(egui::Slider::new(&mut time, 0. ..=duration).text("Time")).changed() {
                        let _ = clock.seek(time);
                        sample = true;
                    }
                    if self.playing {
                        let speed = if self.reverse { -self.speed } else { self.speed };
                        match advance_preview(clock, dt, speed, duration, self.looping) {
                            Ok(ended) => {
                                self.playing = !ended;
                                sample = true;
                            }
                            Err(error) => {
                                self.status = error;
                                self.playing = false;
                            }
                        }
                        ctx.request_repaint();
                    }
                    if sample {
                        if let (Some(viewport), Some(skin)) = (&mut self.viewport, &self.skin) {
                            let result = if self.use_lod {
                                match (self.lod.as_mut(), self.reduced_clips.get(self.selected)) {
                                    (Some(lod), Some(clip)) => {
                                        viewport.update_skin_lod(skin, lod, clip, clock.sample_time() as f32)
                                    }
                                    _ => Err("Reduced clip unavailable".into()),
                                }
                            } else {
                                viewport.update_skin_clip(
                                    skin,
                                    &self.clips[self.selected].clip,
                                    clock.sample_time() as f32,
                                )
                            };
                            if let Err(error) = result {
                                self.status = error;
                                self.playing = false;
                            }
                        }
                    }
                }
            }
            ui.horizontal(|ui| {
                ui.label("Drag to orbit | Scroll to zoom");
                if ui.button("Reset view").clicked() {
                    self.yaw = 0.7;
                    self.pitch = 0.46365;
                    self.zoom = 1.;
                }
            });
            if let (Some(viewport), Some(skin)) = (&mut self.viewport, &self.skin) {
                let center = (skin.mesh.bounds_min + skin.mesh.bounds_max) * 0.5;
                let distance = (skin.mesh.bounds_max - skin.mesh.bounds_min).length().max(0.1) * 1.2 * self.zoom;
                let eye = center
                    + Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), self.yaw.cos() * self.pitch.cos())
                        * distance
                        * 2.;
                let view = Mat4::look_at_rh(eye, center, Vec3::Y);
                match viewport.render_with_skin(ctx, &[], view, eye, [distance, 1.5], DEFAULT_LIGHTS, Some(skin)) {
                    Ok(Some(texture)) => {
                        let response =
                            ui.add(egui::Image::new((texture, egui::vec2(480., 320.))).sense(egui::Sense::drag()));
                        if response.dragged() {
                            let delta = response.drag_delta();
                            self.yaw = (self.yaw - delta.x * 0.01).rem_euclid(std::f32::consts::TAU);
                            self.pitch = (self.pitch + delta.y * 0.01).clamp(-1.5, 1.5);
                            ctx.request_repaint();
                        }
                        if response.hovered() {
                            let scroll = ctx.input(|input| input.smooth_scroll_delta.y);
                            if scroll != 0. {
                                self.zoom = (self.zoom * (-scroll * 0.003).exp()).clamp(0.15, 8.);
                                ctx.request_repaint();
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(error) => self.status = error,
                }
            }
            ui.label(&self.status);
        });
        self.open = open;
        if !open {
            self.playing = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_selection_keeps_prefix_and_explicit_joints() {
        assert_eq!(
            preview_joint_selection(5, 2, &[false, true, false, true, false]).collect::<Vec<_>>(),
            vec![0, 1, 3]
        );
        assert_eq!(preview_joint_selection(2, 9, &[]).collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn preview_lod_holds_until_zoom_leaves_hysteresis_band() {
        assert!(!preview_lod_active(false, 1.9, 2.));
        assert!(preview_lod_active(false, 2., 2.));
        assert!(preview_lod_active(true, 1.7, 2.));
        assert!(!preview_lod_active(true, 1.5, 2.));
    }

    #[test]
    fn playback_wraps_in_both_directions_and_stops_at_endpoints() {
        let mut clock = PlaybackClock::new(1., Playback::Clamp).unwrap();
        clock.seek(0.9).unwrap();
        assert!(!advance_preview(&mut clock, 0.4, 1., 1., true).unwrap());
        assert!((clock.sample_time() - 0.3).abs() < 1e-9);
        assert!(!advance_preview(&mut clock, 0.5, -1., 1., true).unwrap());
        assert!((clock.sample_time() - 0.8).abs() < 1e-9);
        assert!(advance_preview(&mut clock, 0.5, 1., 1., false).unwrap());
        assert_eq!(clock.sample_time(), 1.);
        assert!(advance_preview(&mut clock, 2., -1., 1., false).unwrap());
        assert_eq!(clock.sample_time(), 0.);
        assert!(advance_preview(&mut clock, f64::NAN, 1., 1., true).is_err());
        assert_eq!(clock.sample_time(), 0.);
    }
}
