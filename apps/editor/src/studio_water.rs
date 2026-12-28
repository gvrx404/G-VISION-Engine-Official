use eframe::egui::{self, Context};
use gv_runtime::water_config::WaterProjectSettings;
use std::path::{Path, PathBuf};

const WATER_FILE: &str = "assets/water.gvwater";

#[derive(Default)]
pub(crate) struct WaterEditor {
    open: bool,
    project: Option<PathBuf>,
    source: String,
    error: Option<String>,
}

impl WaterEditor {
    pub(crate) fn toggle(&mut self, project: Option<&Path>) {
        self.open = !self.open;
        if self.open {
            self.load(project);
        }
    }

    fn load(&mut self, project: Option<&Path>) {
        self.project = project.map(Path::to_path_buf);
        self.error = None;
        self.source = match project {
            Some(root) => match gv_project::resolve_asset(root, Path::new(WATER_FILE)) {
                Ok(path) => match WaterProjectSettings::read_file(&path) {
                    Ok(settings) => settings.to_text(),
                    Err(error) => {
                        self.error = Some(error);
                        String::new()
                    }
                },
                Err(_) => "GWW1 0.0\n".into(),
            },
            None => {
                self.error = Some("Open a project before editing water settings".into());
                String::new()
            }
        };
    }

    pub(crate) fn show(&mut self, ctx: &Context, project: Option<&Path>, playing: bool, status: &mut String) {
        if !self.open {
            return;
        }
        if project != self.project.as_deref() {
            self.load(project);
        }
        let mut open = self.open;
        egui::Window::new("Project water").open(&mut open).show(ctx, |ui| {
            ui.label("GWW1 rain intensity, then one body row per river region:");
            ui.monospace("body min_x min_z max_x max_z level current_x current_z");
            ui.add_enabled_ui(!playing, |ui| {
                ui.add(egui::TextEdit::multiline(&mut self.source).desired_rows(12).desired_width(420.));
                if ui.button("Save water settings").clicked() {
                    match save(project, &self.source) {
                        Ok(()) => {
                            self.error = None;
                            *status = "Saved project water settings".into();
                        }
                        Err(error) => self.error = Some(error),
                    }
                }
            });
            if playing {
                ui.label("Stop Play to edit project water settings.");
            }
            if let Some(error) = &self.error {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
            }
        });
        self.open = open;
    }
}

fn save(project: Option<&Path>, source: &str) -> Result<(), String> {
    let settings = WaterProjectSettings::parse(source)?;
    let root =
        project.ok_or("Open a project before saving water settings")?.canonicalize().map_err(|e| e.to_string())?;
    let assets = root.join("assets");
    std::fs::create_dir_all(&assets).map_err(|e| e.to_string())?;
    let canonical_assets = assets.canonicalize().map_err(|e| e.to_string())?;
    if !canonical_assets.starts_with(&root) {
        return Err("Project assets folder resolves outside the project".into());
    }
    let target = canonical_assets.join("water.gvwater");
    if target.exists() {
        gv_project::resolve_asset(&root, Path::new(WATER_FILE))?;
    }
    std::fs::write(target, settings.to_text()).map_err(|error| format!("Could not save water settings: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_valid_water_settings_under_project_assets() {
        let root = std::env::temp_dir().join(format!("gv-studio-water-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let text = "GWW1 0.25\nbody -2 -3 5 7 1.5 0.2 -0.4\n";
        assert!(save(Some(&root), text).is_ok());
        let saved = WaterProjectSettings::read_file(&root.join(WATER_FILE)).unwrap();
        assert_eq!(saved.rain_intensity, 0.25);
        assert_eq!(saved.bodies.len(), 1);
        assert!(save(Some(&root), "GWW1 3").is_err());
        let _ = std::fs::remove_dir_all(root);
    }
}
