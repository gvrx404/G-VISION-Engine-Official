use eframe::egui::{self, Color32, Rect, Sense, Stroke, Vec2};
use glam::{IVec2, UVec2};
use gv_editor::{Cell, History, Tool, SIDE};
use uuid::Uuid;

pub struct TerrainBrush {
    pub target: Option<(Uuid, String)>,
    pub name: String,
    pub message: String,
    history: History,
    tool: Tool,
    radius: u32,
    strength: f32,
    last_sample: Option<UVec2>,
    lighting_preview: bool,
    light_azimuth: f32,
    light_elevation: f32,
}

impl TerrainBrush {
    pub fn new(target: Option<(Uuid, String)>, cell: Cell) -> Self {
        let stem = target.as_ref().and_then(|(_, name)| name.strip_suffix(".gvc")).unwrap_or("Terrain");
        let name =
            format!("{}-{}", stem.chars().take(48).collect::<String>(), &Uuid::new_v4().simple().to_string()[..8]);
        let mut history = History::default();
        history.cell = cell;
        Self {
            target,
            name,
            message: String::new(),
            history,
            tool: Tool::Raise,
            radius: 1,
            strength: 0.5,
            last_sample: None,
            lighting_preview: false,
            light_azimuth: 45.,
            light_elevation: 45.,
        }
    }

    pub fn cell(&self) -> &Cell {
        &self.history.cell
    }

    fn erode(&mut self, config: gv_terrain::erosion::Erosion) -> bool {
        let Some(heights) = gv_terrain::erosion::thermal(&self.history.cell.terrain, config) else {
            self.message = "Invalid erosion settings".into();
            return false;
        };
        if heights == self.history.cell.terrain.heights {
            self.message = "Erosion made no changes".into();
            return false;
        }
        self.history.checkpoint();
        self.history.cell.terrain.heights = heights;
        self.message = "Thermal erosion applied".into();
        true
    }

    fn paint(&mut self, sample: UVec2) {
        match self.tool {
            Tool::Raise => self.history.cell.sculpt(sample, self.radius, self.strength),
            Tool::Lower => self.history.cell.sculpt(sample, self.radius, -self.strength),
            tool => self.history.cell.apply(sample, tool, self.radius),
        }
    }

    pub fn draw(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for tool in
                [Tool::Raise, Tool::Lower, Tool::Grass, Tool::Stone, Tool::Hole, Tool::Fill, Tool::Build, Tool::Erase]
            {
                ui.selectable_value(&mut self.tool, tool, format!("{tool:?}"));
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.radius, 0..=5).text("Radius"));
            if ui.add_enabled(self.history.can_undo(), egui::Button::new("Undo stroke")).clicked() {
                self.history.undo();
            }
            if ui.add_enabled(self.history.can_redo(), egui::Button::new("Redo stroke")).clicked() {
                self.history.redo();
            }
        });

        if matches!(self.tool, Tool::Raise | Tool::Lower) {
            ui.add(egui::Slider::new(&mut self.strength, 0.05..=2.0).text("Elevation per sample"));
        }
        if ui.button("Apply thermal erosion").clicked() {
            self.erode(gv_terrain::erosion::Erosion { iterations: 4, talus: 0.25, rate: 0.2 });
        }
        ui.checkbox(&mut self.lighting_preview, "Directional lighting preview");
        let preview_light = if self.lighting_preview {
            ui.add(egui::Slider::new(&mut self.light_azimuth, 0. ..=360.).text("Light azimuth"));
            ui.add(egui::Slider::new(&mut self.light_elevation, 1. ..=90.).text("Light elevation"));
            let azimuth = f64::from(self.light_azimuth).to_radians();
            let elevation = f64::from(self.light_elevation).to_radians();
            let direction =
                glam::DVec3::new(azimuth.cos() * elevation.cos(), elevation.sin(), azimuth.sin() * elevation.cos());
            gv_terrain::preview_light::PreviewLight::new(direction, 0.25, 0.75)
        } else {
            None
        };

        let side = ui.available_width().clamp(248., 512.);
        let (response, painter) = ui.allocate_painter(Vec2::splat(side), Sense::click_and_drag());
        let step = side / SIDE as f32;
        let sample = response.interact_pointer_pos().filter(|point| response.rect.contains(*point)).map(|point| {
            let local = (point - response.rect.min) / step;
            UVec2::new(local.x as u32, local.y as u32).min(UVec2::splat(SIDE - 1))
        });
        let painting = response.is_pointer_button_down_on() || response.clicked();
        if let Some(sample) = sample.filter(|_| painting) {
            if let Some(previous) = self.last_sample {
                for point in stroke_samples(previous, sample) {
                    self.paint(point);
                }
            } else {
                self.history.begin_stroke();
                self.paint(sample);
            }
            self.last_sample = Some(sample);
        }
        if !response.is_pointer_button_down_on() {
            self.history.end_stroke();
            self.last_sample = None;
        }

        for z in 0..SIDE {
            for x in 0..SIDE {
                let index = (z * SIDE + x) as usize;
                let cell = &self.history.cell;
                let color = if cell.block(UVec2::new(x, z)) {
                    let [r, g, b] = gv_editor::BLOCK_COLOR.to_array();
                    egui::Rgba::from_rgb(r, g, b).into()
                } else if cell.terrain.holes[index] {
                    Color32::from_rgb(18, 23, 30)
                } else {
                    let height = cell.terrain.heights[index];
                    let shade = preview_light.and_then(|light| {
                        let x = f64::from(x.min(SIDE - 2)) + 0.5;
                        let z = f64::from(z.min(SIDE - 2)) + 0.5;
                        light.shade(&cell.terrain, x, z)
                    });
                    let brightness = shade.unwrap_or(1. + height / 12.);
                    let [r, g, b] = (cell.surface_color(index) * brightness).to_array();
                    egui::Rgba::from_rgb(r, g, b).into()
                };
                let origin = response.rect.min + Vec2::new(x as f32, z as f32) * step;
                painter.rect_filled(Rect::from_min_size(origin, Vec2::splat(step - 0.5)), 0., color);
            }
        }
        if let Some(point) = response.hover_pos() {
            painter.circle_stroke(point, step * (self.radius as f32 + 0.5), Stroke::new(1.5_f32, Color32::WHITE));
        }
        if !self.message.is_empty() {
            ui.label(&self.message);
        }
    }
}

fn stroke_samples(start: UVec2, end: UVec2) -> impl Iterator<Item = UVec2> {
    let start = start.as_ivec2();
    let delta = end.as_ivec2() - start;
    let steps = delta.abs().max_element();
    (1..=steps).map(move |step| {
        let offset = (delta.as_vec2() * (step as f32 / steps as f32)).round().as_ivec2();
        (start + offset).max(IVec2::ZERO).as_uvec2()
    })
}

#[cfg(test)]
#[test]
fn fast_brush_strokes_fill_skipped_samples_without_repeating_the_start() {
    let start = UVec2::new(1, 3);
    let end = UVec2::new(5, 3);
    assert_eq!(stroke_samples(start, end).collect::<Vec<_>>(), (2..=5).map(|x| UVec2::new(x, 3)).collect::<Vec<_>>());
    assert_eq!(stroke_samples(start, start).count(), 0);
}

#[cfg(test)]
#[test]
fn erosion_can_be_undone_in_the_brush() {
    let mut cell = Cell::default();
    let index = (SIDE * (SIDE / 2) + SIDE / 2) as usize;
    cell.terrain.heights[index] = 8.;
    let mut brush = TerrainBrush::new(None, cell);
    let config = gv_terrain::erosion::Erosion { iterations: 2, talus: 0.5, rate: 0.2 };
    assert!(brush.erode(config));
    assert!(brush.cell().terrain.heights[index] < 8.);
    brush.history.undo();
    assert_eq!(brush.cell().terrain.heights[index], 8.);
}
