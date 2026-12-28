use eframe::egui::{self, Context};
use gv_runtime::DeliverySettings;
use std::path::{Path, PathBuf};

const ROUTE_FILE: &str = "assets/delivery.json";

#[derive(Default)]
pub(crate) struct DeliveryEditor {
    open: bool,
    project: Option<PathBuf>,
    source: String,
    error: Option<String>,
}

impl DeliveryEditor {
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
            Some(root) => match gv_project::resolve_asset(root, Path::new(ROUTE_FILE)) {
                Ok(path) => match DeliverySettings::read_file(&path) {
                    Ok(settings) => settings.to_json_pretty().unwrap_or_default(),
                    Err(error) => {
                        self.error = Some(error);
                        String::new()
                    }
                },
                Err(_) => DeliverySettings::defaults().and_then(DeliverySettings::to_json_pretty).unwrap_or_default(),
            },
            None => {
                self.error = Some("Open a project before editing the delivery route".into());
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
        egui::Window::new("Delivery route").open(&mut open).show(ctx, |ui| {
            ui.label("Route points and radii use world meters. Cargo mass is kilograms.");
            ui.add_enabled_ui(!playing, |ui| {
                ui.add(egui::TextEdit::multiline(&mut self.source).desired_rows(14).desired_width(460.));
                if ui.button("Save route").clicked() {
                    match save(project, &self.source) {
                        Ok(()) => {
                            self.error = None;
                            *status = "Saved delivery route; restart Play to load it".into();
                        }
                        Err(error) => self.error = Some(error),
                    }
                }
            });
            if playing {
                ui.label("Stop Play to edit the delivery route.");
            }
            if let Some(error) = &self.error {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
            }
        });
        self.open = open;
    }
}

fn save(project: Option<&Path>, source: &str) -> Result<(), String> {
    let settings = DeliverySettings::from_json(source)?;
    let text = settings.to_json_pretty()?;
    let root = project.ok_or("Open a project before saving the delivery route")?;
    gv_project::write_asset(root, Path::new(ROUTE_FILE), text.as_bytes(), 4096)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_valid_route_and_rejects_invalid_settings() {
        let root = std::env::temp_dir().join(format!("gv-studio-delivery-editor-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let source = DeliverySettings::defaults().unwrap().to_json_pretty().unwrap();
        assert!(save(Some(&root), &source).is_ok());
        assert!(DeliverySettings::read_file(&root.join(ROUTE_FILE)).is_ok());
        assert!(save(Some(&root), "{\"pickup_radius_m\":-1}").is_err());
        let _ = std::fs::remove_dir_all(root);
    }
}
