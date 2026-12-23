use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use glam::UVec2;
use gv_editor::{Cell, History, Tool, SIDE};
use std::{fs, io::Write, path::PathBuf};

struct Editor {
    state: History,
    tool: Tool,
    radius: u32,
    last: Option<UVec2>,
    path: PathBuf,
    message: String,
    route: Vec<[f32; 3]>,
    smoke: bool,
    frames: u32,
}

impl Editor {
    fn save(&self) -> std::io::Result<()> {
        let bytes = self.state.cell.encode();
        let temp = self.path.with_extension("gvc.part");
        let mut file = fs::File::create_new(&temp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(temp, &self.path)
    }

    fn load(&mut self) -> std::io::Result<()> {
        if fs::metadata(&self.path)?.len() != 10244 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let cell = Cell::decode(&fs::read(&self.path)?).ok_or(std::io::ErrorKind::InvalidData)?;
        self.state.checkpoint();
        self.state.cell = cell;
        self.route.clear();
        Ok(())
    }

    fn tools(&mut self, ui: &mut egui::Ui) {
        ui.heading("Terrain");
        ui.label("32 × 32    /    Cell 00");
        ui.add_space(12.);
        for (label, tools) in [
            ("Elevation", [Tool::Raise, Tool::Lower]),
            ("Material", [Tool::Grass, Tool::Stone]),
            ("Surface", [Tool::Hole, Tool::Fill]),
            ("Blocks", [Tool::Build, Tool::Erase]),
        ] {
            ui.strong(label);
            ui.horizontal(|ui| {
                for tool in tools {
                    ui.selectable_value(&mut self.tool, tool, format!("{tool:?}"));
                }
            });
            ui.add_space(8.);
        }
        ui.add(egui::Slider::new(&mut self.radius, 0..=5).text("Radius"));
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Undo").clicked() {
                self.state.undo();
                self.route.clear()
            }
            if ui.button("Redo").clicked() {
                self.state.redo();
                self.route.clear()
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Save cell").clicked() {
                self.message = match self.save() {
                    Ok(()) => format!("Saved {}", self.path.display()),
                    Err(e) => e.to_string(),
                };
            }
            if ui.button("Load").clicked() {
                self.message = match self.load() {
                    Ok(()) => "Loaded cell".into(),
                    Err(e) => e.to_string(),
                };
            }
        });
        #[cfg(feature = "native")]
        if ui.button("Bake route").clicked() {
            self.route = self.state.cell.route().unwrap_or_default();
            self.message = if self.route.is_empty() {
                "No complete route".into()
            } else {
                format!("{} waypoints", self.route.len())
            };
        }
        ui.add_space(8.);
        ui.label(&self.message);
    }

    fn map(&mut self, ui: &mut egui::Ui) {
        let side = ui.available_size().min_elem().max(1.);
        let (response, painter) = ui.allocate_painter(Vec2::splat(side), egui::Sense::click_and_drag());
        let origin = response.rect.min;
        let step = side / SIDE as f32;
        let point = |x: f32, y: f32| origin + Vec2::new(x, y) * step;
        let hover = response.hover_pos().map(|pos| {
            let local = (pos - origin) / step;
            UVec2::new(local.x as u32, local.y as u32).min(UVec2::splat(SIDE - 1))
        });
        if response.is_pointer_button_down_on() || response.clicked() {
            if let Some(p) = hover {
                if self.last.is_none() {
                    self.state.checkpoint()
                }
                if self.last != Some(p) {
                    self.state.cell.apply(p, self.tool, self.radius);
                    self.last = Some(p);
                    self.route.clear();
                    self.message = "Edited · Save cell to keep changes".into();
                }
            }
        } else {
            self.last = None
        }
        let cell = &self.state.cell;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let i = (y * SIDE + x) as usize;
                let h = cell.terrain.heights[i];
                let base = if cell.block(UVec2::new(x, y)) {
                    Color32::from_rgb(234, 154, 66)
                } else if cell.terrain.holes[i] {
                    Color32::from_rgb(12, 17, 27)
                } else if cell.terrain.control[i][0] > 0 {
                    Color32::from_rgb(72, 165, 113)
                } else if cell.terrain.control[i][1] > 0 {
                    Color32::from_rgb(152, 146, 164)
                } else {
                    Color32::from_rgb(85, 138, 157)
                };
                let rect = egui::Rect::from_min_size(point(x as f32, y as f32), Vec2::splat((step - 1.).max(0.1)));
                painter.rect_filled(rect, 1., base.gamma_multiply((0.95 + h * 0.075).clamp(0.35, 1.55)));
            }
        }
        for pair in self.route.windows(2) {
            let at = |p: [f32; 3]| point(p[0] + 0.5, p[2] + 0.5);
            painter.line_segment([at(pair[0]), at(pair[1])], Stroke::new(3.0_f32, Color32::YELLOW));
        }
        for i in [2.5, 29.5] {
            painter.circle_filled(point(i, i), step * 0.3, Color32::WHITE);
        }
        if let Some(p) = hover {
            let center: Pos2 = point(p.x as f32 + 0.5, p.y as f32 + 0.5);
            painter.circle_stroke(center, step * (self.radius as f32 + 0.5), Stroke::new(2.0_f32, Color32::WHITE));
            let i = (p.y * SIDE + p.x) as usize;
            response.on_hover_text(format!("{}, {}    {:.2} m", p.x, p.y, cell.terrain.heights[i]));
        }
    }
}

impl eframe::App for Editor {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("title").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("G-VISION");
                ui.separator();
                ui.label("World editor     /     Drag to brush · White dots mark route endpoints");
            });
        });
        egui::Panel::left("toolbox").default_size(210.).show(ui, |ui| self.tools(ui));
        egui::CentralPanel::default().show(ui, |ui| self.map(ui));
        if self.smoke {
            self.frames += 1;
            if self.frames >= 3 {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close)
            }
            ctx.request_repaint()
        }
    }
}

fn main() -> eframe::Result {
    let app = Editor {
        state: History::default(),
        tool: Tool::Raise,
        radius: 1,
        last: None,
        path: "terrain.gvc".into(),
        message: "Save writes terrain.gvc to the working directory.".into(),
        route: Vec::new(),
        smoke: std::env::args().any(|a| a == "--smoke"),
        frames: 0,
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([980., 760.]),
        ..Default::default()
    };
    eframe::run_native("G-VISION / World editor", options, Box::new(move |_| Ok(Box::new(app))))
}
