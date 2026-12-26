use super::Object;
use eframe::egui::{self, Color32, ComboBox, Context, DragValue, Ui};
use glam::Vec3;
use gv_core::visual_script::{Action, Effect, Event, Link, Script, MAX_ACTIONS};
use std::fmt::Write;
use std::time::Duration;

pub fn encode(script: &Script, data: &mut String) {
    if script.links().is_empty() {
        data.push('-');
    }
    for (i, link) in script.links().iter().enumerate() {
        if i > 0 {
            data.push(';');
        }
        data.push_str(match link.event {
            Event::Start => "start,",
            Event::SpacePressed => "space,",
            Event::FixedUpdate => "fixed,",
        });
        match link.action {
            Action::Tint([r, g, b]) => write!(data, "tint,{r},{g},{b}"),
            Action::Emission(v) => write!(data, "emit,{v}"),
            Action::Pulse { hz } => write!(data, "pulse,{hz}"),
            Action::Impulse([x, y, z]) => write!(data, "impulse,{x},{y},{z}"),
        }
        .expect("writing to a String");
    }
}

pub fn decode(text: &str) -> Option<Script> {
    if text == "-" {
        return Some(Script::default());
    }
    let mut links = Vec::new();
    for encoded in text.split(';') {
        if links.len() == MAX_ACTIONS {
            return None;
        }
        let mut fields = encoded.split(',');
        let event = match fields.next()? {
            "start" => Event::Start,
            "space" => Event::SpacePressed,
            "fixed" => Event::FixedUpdate,
            _ => return None,
        };
        let kind = fields.next()?;
        let mut value = || fields.next()?.parse().ok();
        let action = match kind {
            "tint" => Action::Tint([value()?, value()?, value()?]),
            "emit" => Action::Emission(value()?),
            "pulse" => Action::Pulse { hz: value()? },
            "impulse" => Action::Impulse([value()?, value()?, value()?]),
            _ => return None,
        };
        if fields.next().is_some() {
            return None;
        }
        links.push(Link { event, action });
    }
    Script::compile(&links)
}

struct Target {
    index: usize,
    hits: [u64; MAX_ACTIONS],
}

#[derive(Default)]
pub struct Playback {
    targets: Vec<Target>,
    ticks: u64,
    elapsed: Duration,
    space: bool,
}

fn impulse_supported(object: &Object) -> bool {
    cfg!(not(feature = "native")) && object.dynamic_body && object.mesh.is_none()
}

fn conflict(object: &Object) -> bool {
    !impulse_supported(object) && object.script.links().iter().any(|link| matches!(link.action, Action::Impulse(_)))
}

const IMPULSE_HINT: &str = "Apply impulse needs a dynamic primitive in the default physics backend.";

impl Playback {
    pub fn prepare(objects: &[Object]) -> Result<Self, String> {
        let mut playback = Self::default();
        for (index, object) in objects.iter().enumerate() {
            if conflict(object) {
                return Err(format!("{} · {IMPULSE_HINT}", object.name));
            }
            if !object.script.links().is_empty() {
                playback.targets.push(Target { index, hits: [0; MAX_ACTIONS] });
            }
        }
        Ok(playback)
    }

    pub fn queue_space(&mut self) {
        self.space = true;
    }

    pub fn tick(
        &mut self,
        objects: &mut [Object],
        delta: Duration,
        mut impulse: impl FnMut(usize, Vec3) -> bool,
    ) -> bool {
        let start = self.ticks == 0;
        self.ticks = self.ticks.saturating_add(1);
        self.elapsed = self.elapsed.saturating_add(delta);
        let space = std::mem::take(&mut self.space);
        for target in &mut self.targets {
            let object = &mut objects[target.index];
            for event in [start.then_some(Event::Start), space.then_some(Event::SpacePressed), Some(Event::FixedUpdate)]
                .into_iter()
                .flatten()
            {
                for (index, effect) in object.script.dispatch(event, self.elapsed) {
                    match effect {
                        Effect::Tint(rgb) => object.material[..3].copy_from_slice(&rgb),
                        Effect::Emission(value) => object.material[3] = value,
                        Effect::Impulse(value) => {
                            if !impulse(target.index, Vec3::from_array(value)) {
                                return false;
                            }
                        }
                    }
                    target.hits[index] = target.hits[index].saturating_add(1);
                }
            }
        }
        true
    }
}

fn event_label(event: Event) -> &'static str {
    match event {
        Event::Start => "On Play",
        Event::SpacePressed => "Space pressed",
        Event::FixedUpdate => "Fixed update",
    }
}

fn action_label(action: Action) -> &'static str {
    match action {
        Action::Tint(_) => "Set tint",
        Action::Emission(_) => "Set emission",
        Action::Pulse { .. } => "Pulse emission",
        Action::Impulse(_) => "Apply impulse",
    }
}

fn draw_link(ui: &mut Ui, link: &mut Link, allow_impulse: bool) {
    ui.horizontal(|ui| {
        let source = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                ui.colored_label(Color32::from_rgb(125, 189, 255), "EVENT");
                ComboBox::from_id_salt("event").width(116.).selected_text(event_label(link.event)).show_ui(ui, |ui| {
                    for event in [Event::Start, Event::SpacePressed, Event::FixedUpdate] {
                        let valid = Link { event, ..*link }.valid();
                        ui.add_enabled_ui(valid, |ui| ui.selectable_value(&mut link.event, event, event_label(event)));
                    }
                });
            })
            .response
            .rect;
        ui.add_space(28.);
        let sink = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                ui.colored_label(Color32::from_rgb(101, 226, 161), "ACTION  /  SELF");
                ComboBox::from_id_salt("action").width(125.).selected_text(action_label(link.action)).show_ui(
                    ui,
                    |ui| {
                        for action in [
                            Action::Tint([1.; 3]),
                            Action::Emission(1.),
                            Action::Pulse { hz: 1. },
                            Action::Impulse([0., 5., 0.]),
                        ] {
                            let current = action_label(link.action) == action_label(action);
                            let enabled = allow_impulse || !matches!(action, Action::Impulse(_));
                            if ui
                                .add_enabled(enabled, egui::Button::selectable(current, action_label(action)))
                                .clicked()
                                && !current
                            {
                                link.action = action;
                                if !link.valid() {
                                    link.event = if matches!(action, Action::Pulse { .. }) {
                                        Event::FixedUpdate
                                    } else {
                                        Event::Start
                                    };
                                }
                            }
                        }
                    },
                );
                match &mut link.action {
                    Action::Tint(rgb) => {
                        ui.color_edit_button_rgb(rgb);
                    }
                    Action::Emission(v) => {
                        ui.add(DragValue::new(v).speed(0.01).range(0.0..=1.0));
                    }
                    Action::Pulse { hz } => {
                        ui.add(DragValue::new(hz).speed(0.05).range(0.05..=10.).suffix(" Hz"));
                    }
                    Action::Impulse(xyz) => {
                        ui.horizontal(|ui| {
                            for (axis, value) in ["X ", "Y ", "Z "].into_iter().zip(xyz) {
                                ui.add(DragValue::new(value).speed(0.1).range(-100.0..=100.).prefix(axis));
                            }
                        });
                    }
                }
            })
            .response
            .rect;
        let color = Color32::from_rgb(135, 204, 240);
        let from = source.right_center();
        let to = sink.left_center();
        ui.painter().circle_filled(from, 4., color);
        ui.painter().arrow(from, to - from, (2., color));
    });
}

pub fn editor(ctx: &Context, open: &mut bool, object: &mut Object, runtime: Option<(&Playback, usize)>) {
    egui::Window::new("Visual scripting").open(open).default_width(525.).vscroll(true).show(ctx, |ui| {
        ui.heading(&object.name);
        let trace = runtime.and_then(|(play, index)| play.targets.iter().find(|target| target.index == index));
        if let Some((play, _)) = runtime {
            ui.label(format!("Play · tick {} · stop to edit", play.ticks));
        } else {
            ui.label("Choose an event and an action. Connections run top to bottom for each event.");
        }
        if !impulse_supported(object) {
            ui.colored_label(
                if conflict(object) { Color32::YELLOW } else { ui.visuals().weak_text_color() },
                IMPULSE_HINT,
            );
        }
        ui.separator();
        let mut links = object.script.links().to_vec();
        let mut remove = None;
        let mut swap = None;
        ui.add_enabled_ui(runtime.is_none(), |ui| {
            let len = links.len();
            for (index, link) in links.iter_mut().enumerate() {
                ui.push_id((object.id, index), |ui| {
                    ui.horizontal(|ui| {
                        ui.label(format!("#{}", index + 1));
                        if ui.add_enabled(index > 0, egui::Button::new("Up")).clicked() {
                            swap = Some((index, index - 1));
                        }
                        if ui.add_enabled(index + 1 < len, egui::Button::new("Down")).clicked() {
                            swap = Some((index, index + 1));
                        }
                        if ui.small_button("Remove").clicked() {
                            remove = Some(index);
                        }
                        if let Some(target) = trace {
                            ui.monospace(format!("Runs · {}", target.hits[index]));
                        }
                    });
                    draw_link(ui, link, impulse_supported(object));
                    ui.separator();
                });
            }
            if ui.add_enabled(len < MAX_ACTIONS, egui::Button::new("+ Connect event to action")).clicked() {
                links.push(Link { event: Event::Start, action: Action::Tint([0.1, 0.6, 1.]) });
            }
        });
        if let Some(index) = remove {
            links.remove(index);
        }
        if let Some((a, b)) = swap {
            links.swap(a, b);
        }
        if runtime.is_none() && links != object.script.links() {
            if let Some(script) = Script::compile(&links) {
                object.script = script;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2, FullOutput, PointerButton, Pos2, RawInput, Rect, Shape};

    fn frame(ctx: &Context, obj: &mut Object, events: Vec<egui::Event>, play: Option<&Playback>) -> FullOutput {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1024., 768.))),
            events,
            ..Default::default()
        };
        ctx.run_pass(input, |ctx| editor(ctx, &mut true, obj, play.map(|play| (play, 0))))
    }

    fn find(output: &FullOutput, label: &str) -> Pos2 {
        output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                Shape::Text(text) if text.galley.text() == label => Some(text.visual_bounding_rect().center()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing control {label}"))
    }

    fn click(ctx: &Context, obj: &mut Object, label: &str, play: Option<&Playback>) {
        // Allow the window and any open combo popup to finish sizing before picking.
        frame(ctx, obj, vec![], play).drop_without_applying_deltas();
        let output = frame(ctx, obj, vec![], play);
        let pos = find(&output, label);
        output.drop_without_applying_deltas();
        for pressed in [true, false] {
            let event = egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            frame(ctx, obj, vec![egui::Event::PointerMoved(pos), event], play).drop_without_applying_deltas();
        }
    }

    #[test]
    fn script_window_connects_and_rewires_actions_and_shows_read_only_trace() {
        let ctx = Context::default();
        let mut cube = super::super::starter_scene_objects().pop().unwrap();
        click(&ctx, &mut cube, "+ Connect event to action", None);
        assert_eq!(cube.script.links().len(), 1);
        click(&ctx, &mut cube, "On Play", None);
        click(&ctx, &mut cube, "Space pressed", None);
        assert_eq!(cube.script.links()[0].event, Event::SpacePressed);
        click(&ctx, &mut cube, "Set tint", None);
        click(&ctx, &mut cube, "Pulse emission", None);
        assert_eq!(cube.script.links()[0].event, Event::FixedUpdate);
        let mut play = Playback::prepare(std::slice::from_ref(&cube)).unwrap();
        for _ in 0..2 {
            assert!(play.tick(std::slice::from_mut(&mut cube), Duration::from_millis(125), |_, _| false));
        }
        assert!((cube.material[3] - 0.5).abs() < 0.001);
        click(&ctx, &mut cube, "Remove", Some(&play));
        assert_eq!(cube.script.links().len(), 1);
        let output = frame(&ctx, &mut cube, vec![], Some(&play));
        find(&output, "Runs · 2");
        output.drop_without_applying_deltas();
        click(&ctx, &mut cube, "Remove", None);
        assert!(cube.script.links().is_empty());
    }
}
