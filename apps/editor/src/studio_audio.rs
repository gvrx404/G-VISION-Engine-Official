//! Windows Studio audition panel for local WAVE files.
use eframe::egui::{self, Context};
use glam::Vec3;
use gv_audio::{device::DeviceOutput, wav, Listener, PcmClip, SpatialEmitter, VoiceId, VoiceSettings};
use std::{io::Read, time::Duration};

pub fn is_wave(path: &std::path::Path) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
}

pub struct AudioPreview {
    pub open: bool,
    path: String,
    clip: Option<PcmClip>,
    peaks: Vec<f32>,
    output: Option<DeviceOutput>,
    voice: Option<VoiceId>,
    paused: bool,
    gain: f32,
    pitch: f64,
    looping: bool,
    position: usize,
    devices: Vec<String>,
    selected_device: Option<String>,
    status: String,
    pub use_for_play_footsteps: bool,
    footstep_paths: [String; 4],
    footstep_clips: [Option<PcmClip>; 4],
}

impl Default for AudioPreview {
    fn default() -> Self {
        Self {
            open: false,
            path: String::new(),
            clip: None,
            peaks: Vec::new(),
            output: None,
            voice: None,
            paused: false,
            gain: 1.,
            pitch: 1.,
            looping: false,
            position: 0,
            devices: Vec::new(),
            selected_device: None,
            status: String::new(),
            use_for_play_footsteps: false,
            footstep_paths: std::array::from_fn(|_| String::new()),
            footstep_clips: std::array::from_fn(|_| None),
        }
    }
}

impl AudioPreview {
    fn load(&mut self) -> Result<(), String> {
        let path = std::path::PathBuf::from(&self.path);
        self.load_path(&path)
    }

    pub fn load_dropped(&mut self, path: &std::path::Path) {
        self.open = true;
        self.path = path.display().to_string();
        if let Err(error) = self.load_path(path) {
            self.status = error;
        }
    }

    fn load_path(&mut self, path: &std::path::Path) -> Result<(), String> {
        const MAX_BYTES: u64 = 128 * 1024 * 1024;
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("WAVE file exceeds 128 MiB".into());
        }
        let clip = wav::decode(&bytes, 10_000_000).map_err(|e| e.to_string())?;
        self.stop();
        self.status = format!("Loaded {} source frames", clip.frames());
        self.peaks = clip.peak_envelope(512);
        self.clip = Some(clip);
        self.position = 0;
        Ok(())
    }

    fn stop(&mut self) {
        if let (Some(output), Some(voice)) = (&self.output, self.voice.take()) {
            if let Ok(mut mixer) = output.mixer().lock() {
                mixer.stop(voice);
            }
        }
        self.paused = false;
        self.position = 0;
    }

    fn play(&mut self) -> Result<(), String> {
        let clip = self.clip.clone().ok_or("Load a WAVE file first")?;
        let position = self.position;
        if self.output.is_none() {
            self.output = Some(DeviceOutput::open_named(16, self.selected_device.as_deref())?);
        }
        self.stop();
        let output = self.output.as_ref().unwrap();
        let mut mixer = output.mixer().lock().map_err(|_| "Mixer lock poisoned")?;
        let voice = mixer
            .play(clip, VoiceSettings { gain: self.gain, looping: self.looping, ..Default::default() })
            .map_err(|e| e.to_string())?;
        mixer.seek_voice(voice, position).map_err(|e| e.to_string())?;
        mixer.set_voice_pitch(voice, self.pitch, 0).map_err(|e| e.to_string())?;
        self.position = position;
        self.voice = Some(voice);
        self.status = format!("Playing on {}", output.name());
        Ok(())
    }

    fn apply_device(&mut self) -> Result<(), String> {
        if let Some(output) = &mut self.output {
            output.switch_device(self.selected_device.as_deref())?;
        } else {
            self.output = Some(DeviceOutput::open_named(16, self.selected_device.as_deref())?);
        }
        self.status = format!("Output device {}", self.output.as_ref().unwrap().name());
        Ok(())
    }

    pub fn play_footstep(
        &mut self,
        sound: gv_runtime::FootstepSoundId,
        position: Vec3,
        listener: Listener,
    ) -> Result<(), String> {
        let slot = footstep_slot(sound);
        let clip = self.footstep_clips[slot]
            .clone()
            .or_else(|| self.use_for_play_footsteps.then(|| self.clip.clone()).flatten());
        let Some(clip) = clip else { return Ok(()) };
        if self.output.is_none() {
            self.output = Some(DeviceOutput::open_named(16, self.selected_device.as_deref())?);
        }
        let output = self.output.as_ref().ok_or("Audio output did not initialize")?;
        let mut mixer = output.mixer().lock().map_err(|_| "Mixer lock poisoned")?;
        mixer.set_listener(listener).map_err(|error| error.to_string())?;
        mixer
            .play_spatial(
                clip,
                VoiceSettings { gain: self.gain, ..Default::default() },
                SpatialEmitter { position, near: 0.5, far: 16.0 },
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn show(&mut self, ctx: &Context) {
        if !self.open {
            return;
        }
        let mut open = self.open;
        egui::Window::new("Audio audition").open(&mut open).show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Refresh devices").clicked() {
                    match DeviceOutput::available_devices() {
                        Ok(devices) => self.devices = devices,
                        Err(error) => self.status = error,
                    }
                }
                egui::ComboBox::from_id_salt("audio-output-device")
                    .selected_text(self.selected_device.as_deref().unwrap_or("System default"))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.selected_device, None, "System default");
                        for device in &self.devices {
                            ui.selectable_value(&mut self.selected_device, Some(device.clone()), device);
                        }
                    });
                if ui.button("Apply output").clicked() {
                    if let Err(error) = self.apply_device() {
                        self.status = error;
                    }
                }
            });
            if let Some(output) = &self.output {
                ui.small(format!("Active output {}", output.name()));
                if output.has_stream_error() {
                    ui.colored_label(egui::Color32::YELLOW, "Stream failed. Select an output and apply it to retry.");
                }
            }
            if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                if let Ok(mixer) = output.mixer().lock() {
                    if let Some(position) = mixer.voice_position(voice) {
                        self.position = position as usize;
                    }
                }
            }
            ui.label("WAVE file path");
            ui.text_edit_singleline(&mut self.path);
            if ui.button("Load").clicked() {
                if let Err(error) = self.load() {
                    self.status = error;
                }
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(self.clip.is_some(), egui::Button::new("Play")).clicked() {
                    if let Err(error) = self.play() {
                        self.status = error;
                    }
                }
                if ui.button(if self.paused { "Resume" } else { "Pause" }).clicked() {
                    if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                        if let Ok(mut mixer) = output.mixer().lock() {
                            if mixer.set_voice_paused(voice, !self.paused) {
                                self.paused = !self.paused;
                            }
                        }
                    }
                }
                if ui.button("Stop").clicked() {
                    self.stop();
                    self.status = "Stopped".into();
                }
            });
            ui.collapsing("Surface-specific Play footsteps", |ui| {
                for slot in 0..4 {
                    ui.horizontal(|ui| {
                        ui.label(footstep_name(slot));
                        ui.text_edit_singleline(&mut self.footstep_paths[slot]);
                        if ui.button("Load").clicked() {
                            let path = std::path::PathBuf::from(&self.footstep_paths[slot]);
                            match load_wave(&path) {
                                Ok(clip) => {
                                    self.footstep_clips[slot] = Some(clip);
                                    self.status = format!("Loaded {} footstep clip", footstep_name(slot));
                                }
                                Err(error) => self.status = error,
                            }
                        }
                        if self.footstep_clips[slot].is_some() {
                            ui.label("Loaded");
                        }
                    });
                }
            });
            if let Some(clip) = &self.clip {
                ui.checkbox(&mut self.use_for_play_footsteps, "Use this WAVE for unmapped Play footsteps");
                let last = clip.frames() - 1;
                self.position = self.position.min(last);
                let (rect, response) = ui
                    .allocate_exact_size(egui::vec2(ui.available_width().max(1.), 64.), egui::Sense::click_and_drag());
                let painter = ui.painter_at(rect);
                let mid = rect.center().y;
                let width = rect.width();
                for (index, peak) in self.peaks.iter().enumerate() {
                    let x = rect.left() + (index as f32 + 0.5) / self.peaks.len() as f32 * width;
                    let height = peak * rect.height() * 0.45;
                    painter.line_segment(
                        [egui::pos2(x, mid - height), egui::pos2(x, mid + height)],
                        egui::Stroke::new(1., egui::Color32::LIGHT_BLUE),
                    );
                }
                let x = rect.left() + self.position as f32 / last.max(1) as f32 * width;
                painter.line_segment(
                    [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                    egui::Stroke::new(1.5, egui::Color32::YELLOW),
                );
                if let Some(pointer) = response.interact_pointer_pos() {
                    let fraction = ((pointer.x - rect.left()) / width).clamp(0., 1.);
                    self.position = (fraction * last as f32).round() as usize;
                    if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                        if let Ok(mut mixer) = output.mixer().lock() {
                            let _ = mixer.seek_voice(voice, self.position);
                        }
                    }
                }
                if ui.add(egui::Slider::new(&mut self.position, 0..=last).text("Source frame")).changed() {
                    if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                        if let Ok(mut mixer) = output.mixer().lock() {
                            let _ = mixer.seek_voice(voice, self.position);
                        }
                    }
                }
                ui.small(format!(
                    "{:.2} / {:.2} s",
                    self.position as f64 / f64::from(clip.sample_rate()),
                    clip.frames() as f64 / f64::from(clip.sample_rate())
                ));
            }
            if ui.add(egui::Slider::new(&mut self.gain, 0. ..=1.).text("Volume")).changed() {
                if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                    if let Ok(mut mixer) = output.mixer().lock() {
                        let _ = mixer.set_voice_gain(voice, self.gain, 256);
                    }
                }
            }
            if ui.checkbox(&mut self.looping, "Loop playback").changed() {
                if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                    if let Ok(mut mixer) = output.mixer().lock() {
                        mixer.set_voice_looping(voice, self.looping);
                    }
                }
            }
            if ui.add(egui::Slider::new(&mut self.pitch, 0.25..=4.).logarithmic(true).text("Pitch")).changed() {
                if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                    if let Ok(mut mixer) = output.mixer().lock() {
                        let _ = mixer.set_voice_pitch(voice, self.pitch, 256);
                    }
                }
            }
            if let (Some(output), Some(voice)) = (&self.output, self.voice) {
                if output.mixer().lock().is_ok_and(|m| !m.contains_voice(voice)) {
                    self.voice = None;
                    self.paused = false;
                    self.position = 0;
                    self.status = "Playback finished".into();
                } else {
                    ctx.request_repaint_after(Duration::from_millis(100));
                }
            }
            if ui.button("Release audio device").clicked() {
                self.stop();
                self.output = None;
            }
            ui.label(&self.status);
        });
        self.open = open;
    }
}

fn load_wave(path: &std::path::Path) -> Result<PcmClip, String> {
    const MAX_BYTES: u64 = 128 * 1024 * 1024;
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes).map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("WAVE file exceeds 128 MiB".into());
    }
    wav::decode(&bytes, 10_000_000).map_err(|error| error.to_string())
}

fn footstep_slot(sound: gv_runtime::FootstepSoundId) -> usize {
    match sound {
        gv_runtime::FootstepSoundId::SoftStep => 0,
        gv_runtime::FootstepSoundId::StoneStep => 1,
        gv_runtime::FootstepSoundId::WetStep => 2,
        gv_runtime::FootstepSoundId::Splash => 3,
    }
}

fn footstep_name(slot: usize) -> &'static str {
    ["SoftStep / soil", "StoneStep / rock", "WetStep / mud", "Splash / water"].get(slot).copied().unwrap_or("Footstep")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_wave_drops_case_insensitively() {
        assert!(is_wave(std::path::Path::new("sound.WAV")));
        assert!(!is_wave(std::path::Path::new("sound.wav.glb")));
        assert!(!is_wave(std::path::Path::new("sound")));
    }

    #[test]
    fn maps_each_runtime_footstep_sound_to_a_stable_clip_slot() {
        assert_eq!(footstep_slot(gv_runtime::FootstepSoundId::SoftStep), 0);
        assert_eq!(footstep_slot(gv_runtime::FootstepSoundId::StoneStep), 1);
        assert_eq!(footstep_slot(gv_runtime::FootstepSoundId::WetStep), 2);
        assert_eq!(footstep_slot(gv_runtime::FootstepSoundId::Splash), 3);
    }
}
