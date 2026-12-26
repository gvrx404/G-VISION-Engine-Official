use super::Object;
use eframe::egui::{self, Color32, ComboBox, Context, DragValue, Ui};
use glam::Vec3;
use gv_core::visual_script::{Action, Condition, Effect, Event, Link, Script, MAX_ACTIONS};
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
            Event::Contact => "contact,",
            Event::FixedUpdate => "fixed,",
        });
        match link.condition {
            Condition::Always => {}
            Condition::EmissionAbove(value) => write!(data, "gt,{value},").expect("writing to a String"),
            Condition::EmissionBelow(value) => write!(data, "lt,{value},").expect("writing to a String"),
        }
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
            "contact" => Event::Contact,
            "fixed" => Event::FixedUpdate,
            _ => return None,
        };
        let mut kind = fields.next()?;
        let condition = match kind {
            "gt" => {
                let threshold = next_value(&mut fields)?;
                kind = fields.next()?;
                Condition::EmissionAbove(threshold)
            }
            "lt" => {
                let threshold = next_value(&mut fields)?;
                kind = fields.next()?;
                Condition::EmissionBelow(threshold)
            }
            _ => Condition::Always,
        };
        let action = match kind {
            "tint" => Action::Tint([next_value(&mut fields)?, next_value(&mut fields)?, next_value(&mut fields)?]),
            "emit" => Action::Emission(next_value(&mut fields)?),
            "pulse" => Action::Pulse { hz: next_value(&mut fields)? },
            "impulse" => {
                Action::Impulse([next_value(&mut fields)?, next_value(&mut fields)?, next_value(&mut fields)?])
            }
            _ => return None,
        };
        if fields.next().is_some() {
            return None;
        }
        links.push(Link { event, condition, action });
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
    contacts: Vec<usize>,
}

fn impulse_supported(object: &Object) -> bool {
    cfg!(not(feature = "native")) && object.dynamic_body && object.mesh.is_none()
}

fn conflict(object: &Object) -> bool {
    !impulse_supported(object) && object.script.links().iter().any(|link| matches!(link.action, Action::Impulse(_)))
}

pub fn is_action_press(event: &egui::Event, binding: egui::Key) -> bool {
    matches!(event, egui::Event::Key { key, pressed: true, repeat: false, modifiers, .. }
        if *key == binding && modifiers.is_none())
}

const IMPULSE_HINT: &str = "Apply impulse needs a dynamic primitive in the default physics backend.";
const CONTACT_HINT: &str =
    "Contact events need the default box physics backend; native contact callbacks are not integrated yet.";

fn next_value(fields: &mut std::str::Split<'_, char>) -> Option<f32> {
    fields.next()?.parse().ok()
}

impl Playback {
    pub fn prepare(objects: &[Object]) -> Result<Self, String> {
        let mut playback = Self::default();
        for (index, object) in objects.iter().enumerate() {
            if conflict(object) {
                return Err(format!("{} · {IMPULSE_HINT}", object.name));
            }
            if cfg!(feature = "native") && object.script.links().iter().any(|link| link.event == Event::Contact) {
                return Err(format!("{} · {CONTACT_HINT}", object.name));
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

    /// Queue both participants from the latest fixed physics step. Contact
    /// events are consumed by the next script tick and delivered per object.
    #[cfg(not(feature = "native"))]
    pub fn queue_contacts(&mut self, pairs: &[(usize, usize)]) -> bool {
        let Some(additional) = pairs.len().checked_mul(2) else {
            return false;
        };
        if self.contacts.try_reserve(additional).is_err() {
            self.contacts.clear();
            return false;
        }
        for &(left, right) in pairs {
            self.contacts.push(left);
            self.contacts.push(right);
        }
        self.contacts.sort_unstable();
        self.contacts.dedup();
        true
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
        let contacts = &self.contacts;
        for target in &mut self.targets {
            let object = &mut objects[target.index];
            for event in [
                start.then_some(Event::Start),
                space.then_some(Event::SpacePressed),
                contacts.binary_search(&target.index).is_ok().then_some(Event::Contact),
                Some(Event::FixedUpdate),
            ]
            .into_iter()
            .flatten()
            {
                for (index, effect) in object.script.dispatch_ordered(event, self.elapsed, object.material[3]) {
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
        self.contacts.clear();
        true
    }
}

fn event_label(event: Event) -> &'static str {
    match event {
        Event::Start => "On Play",
        Event::SpacePressed => "Interact pressed",
        Event::Contact => "On contact",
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
                    for event in [Event::Start, Event::SpacePressed, Event::Contact, Event::FixedUpdate] {
                        let valid = Link { event, ..*link }.valid();
                        ui.add_enabled_ui(valid, |ui| ui.selectable_value(&mut link.event, event, event_label(event)));
                    }
                });
                let condition_label = match link.condition {
                    Condition::Always => "Always",
                    Condition::EmissionAbove(_) => "Emission >",
                    Condition::EmissionBelow(_) => "Emission <",
                };
                let threshold = match link.condition {
                    Condition::Always => 0.5,
                    Condition::EmissionAbove(value) | Condition::EmissionBelow(value) => value,
                };
                ComboBox::from_id_salt("condition").width(116.).selected_text(condition_label).show_ui(ui, |ui| {
                    for (label, condition) in [
                        ("Always", Condition::Always),
                        ("Emission >", Condition::EmissionAbove(threshold)),
                        ("Emission <", Condition::EmissionBelow(threshold)),
                    ] {
                        let current = matches!(
                            (link.condition, condition),
                            (Condition::Always, Condition::Always)
                                | (Condition::EmissionAbove(_), Condition::EmissionAbove(_))
                                | (Condition::EmissionBelow(_), Condition::EmissionBelow(_))
                        );
                        if ui.add_enabled(!current, egui::Button::selectable(current, label)).clicked() {
                            link.condition = condition;
                        }
                    }
                });
                match &mut link.condition {
                    Condition::Always => {}
                    Condition::EmissionAbove(value) | Condition::EmissionBelow(value) => {
                        ui.add(DragValue::new(value).speed(0.01).range(0.0..=1.0).prefix("Threshold "));
                    }
                }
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
        if cfg!(feature = "native") && object.script.links().iter().any(|link| link.event == Event::Contact) {
            ui.colored_label(Color32::YELLOW, CONTACT_HINT);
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
                links.push(Link {
                    event: Event::Start,
                    condition: Condition::Always,
                    action: Action::Tint([0.1, 0.6, 1.]),
                });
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
    fn conditional_script_encoding_reads_legacy_links_and_roundtrips_guards() {
        let legacy = decode("start,emit,0.4").unwrap();
        assert_eq!(legacy.links()[0].condition, Condition::Always);

        let guarded = decode("start,emit,0.8;start,gt,0.5,tint,1,0,0;fixed,lt,0.2,emit,0.1").unwrap();
        let mut encoded = String::new();
        encode(&guarded, &mut encoded);
        assert_eq!(decode(&encoded).unwrap(), guarded);
    }

    #[test]
    fn visual_scripting_window_authors_a_guard_from_the_condition_picker() {
        let ctx = Context::default();
        let mut object = super::super::starter_scene_objects().pop().unwrap();
        object.script = decode("start,tint,1,0,0").unwrap();
        click(&ctx, &mut object, "Always", None);
        click(&ctx, &mut object, "Emission >", None);
        assert_eq!(object.script.links()[0].condition, Condition::EmissionAbove(0.5));
    }

    #[test]
    fn playback_evaluates_later_branch_using_effects_from_prior_links() {
        let mut object = super::super::starter_scene_objects().pop().unwrap();
        object.script = decode("start,emit,0.8;start,gt,0.5,tint,1,0,0").unwrap();
        let mut playback = Playback::prepare(std::slice::from_ref(&object)).unwrap();
        assert!(playback.tick(std::slice::from_mut(&mut object), Duration::ZERO, |_, _| false));
        assert_eq!(&object.material[..3], &[1., 0., 0.]);
    }

    #[test]
    fn script_window_connects_and_rewires_actions_and_shows_read_only_trace() {
        let ctx = Context::default();
        let mut cube = super::super::starter_scene_objects().pop().unwrap();
        click(&ctx, &mut cube, "+ Connect event to action", None);
        assert_eq!(cube.script.links().len(), 1);
        click(&ctx, &mut cube, "On Play", None);
        click(&ctx, &mut cube, "Interact pressed", None);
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

    #[cfg(not(feature = "native"))]
    #[test]
    fn contact_pairs_are_queued_once_for_each_participating_object() {
        let mut left = super::super::starter_scene_objects().pop().unwrap();
        left.dynamic_body = false;
        left.name = "Wall".into();
        left.position = Vec3::ZERO;
        let mut touching = left.clone();
        touching.id = uuid::Uuid::new_v4();
        touching.dynamic_body = true;
        touching.name = "Touching".into();
        touching.script = decode("contact,tint,1,0,0").unwrap();
        let mut separate = touching.clone();
        separate.id = uuid::Uuid::new_v4();
        separate.position = Vec3::X * 4.;
        separate.name = "Separate".into();
        separate.script = decode("contact,tint,0,1,0").unwrap();
        let separate_material = separate.material;
        let mut objects = vec![left, touching, separate];
        let mut playback = Playback::prepare(&objects).unwrap();

        assert!(playback.queue_contacts(&[(0, 1), (1, 0)]));
        assert!(playback.tick(&mut objects, Duration::from_millis(8), |_, _| false));
        assert_eq!(&objects[1].material[..3], &[1., 0., 0.]);
        assert_eq!(objects[2].material, separate_material);
        assert_eq!(playback.targets[0].hits[0], 1);
        assert!(playback.tick(&mut objects, Duration::from_millis(8), |_, _| false));
        assert_eq!(&objects[1].material[..3], &[1., 0., 0.]);
        assert_eq!(objects[2].material, separate_material);
        assert_eq!(playback.targets[0].hits[0], 1);
    }

    #[cfg(feature = "native")]
    #[test]
    fn native_backend_rejects_unwired_contact_events_before_play() {
        let mut cube = super::super::starter_scene_objects().pop().unwrap();
        cube.script = decode("contact,tint,1,0,0").unwrap();
        let error = match Playback::prepare(&[cube]) {
            Err(error) => error,
            Ok(_) => panic!("native Play accepted a contact script without contact callbacks"),
        };
        assert!(error.contains("native contact callbacks are not integrated"));
    }

    #[test]
    fn project_interact_binding_survives_reload_and_filters_key_repeats() {
        let root = std::env::temp_dir().join(format!("gv-input-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let mut studio = super::super::initial_studio();
        studio.project = Some(root.clone());
        studio.set_interact_key(egui::Key::E);
        assert_eq!(std::fs::read_to_string(root.join(".gvision-input")).unwrap(), "Interact E\n");
        let restored = std::fs::read_to_string(root.join(".gvision-input")).unwrap();
        assert_eq!(super::super::parse_interact_key(restored.trim()), Some(egui::Key::E));
        assert_eq!(super::super::load_project_interact_key(&root), egui::Key::E);
        assert_eq!(super::super::load_project_interact_key(&root.join("missing")), egui::Key::Space);

        let key_event = |key, repeat, modifiers| egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat,
            modifiers,
        };
        assert!(is_action_press(&key_event(egui::Key::E, false, egui::Modifiers::NONE), egui::Key::E));
        assert!(!is_action_press(&key_event(egui::Key::E, true, egui::Modifiers::NONE), egui::Key::E));
        assert!(!is_action_press(&key_event(egui::Key::Space, false, egui::Modifiers::NONE), egui::Key::E));
        assert!(!is_action_press(&key_event(egui::Key::E, false, egui::Modifiers::SHIFT), egui::Key::E));
        std::fs::remove_dir_all(root).unwrap();
    }
}
