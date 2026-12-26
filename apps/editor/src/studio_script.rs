use super::Object;
use eframe::egui::{self, Color32, ComboBox, Context, DragValue, Ui};
use glam::Vec3;
use gv_core::visual_script::graph::{DispatchCursor, Graph, Instance, Op, Step};
use gv_core::visual_script::{Action, Condition, Effect, Event, Link, Script, MAX_ACTIONS};
use std::time::Duration;

#[path = "studio_script/codec.rs"]
mod codec;
#[path = "studio_script/graph_ui.rs"]
mod graph_ui;
pub use codec::{decode, encode};

#[derive(Clone, Debug, PartialEq)]
pub enum Program {
    Links(Script),
    Graph(Graph),
}

impl Default for Program {
    fn default() -> Self {
        Self::Links(Script::default())
    }
}

impl Program {
    pub fn links(&self) -> &[Link] {
        match self {
            Self::Links(script) => script.links(),
            Self::Graph(_) => &[],
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Links(script) => script.links().len(),
            Self::Graph(graph) => graph.nodes().len(),
        }
    }

    pub fn history_bytes(&self) -> usize {
        match self {
            Self::Links(script) => std::mem::size_of_val(script.links()),
            Self::Graph(graph) => std::mem::size_of_val(graph.nodes()) + std::mem::size_of_val(graph.defaults()),
        }
    }

    fn uses_contact(&self) -> bool {
        match self {
            Self::Links(s) => s.links().iter().any(|l| l.event == Event::Contact),
            Self::Graph(g) => g.nodes().iter().any(|n| n.event == Event::Contact),
        }
    }

    fn uses_impulse(&self) -> bool {
        match self {
            Self::Links(s) => s.links().iter().any(|l| matches!(l.action, Action::Impulse(_))),
            Self::Graph(g) => g.nodes().iter().any(|n| matches!(n.op, Op::Act { action: Action::Impulse(_), .. })),
        }
    }

    fn graph(&self) -> Graph {
        match self {
            Self::Links(script) => Graph::from_script(script),
            Self::Graph(graph) => graph.clone(),
        }
    }
}

struct Target {
    state: Instance,
    branches: [Option<bool>; MAX_ACTIONS],
    index: usize,
    hits: [u64; MAX_ACTIONS],
    breakpoints: u16,
    skip_breakpoint_once: bool,
    events: [Option<Event>; 4],
    event_count: usize,
    event_index: usize,
    cursor: Option<DispatchCursor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickResult {
    Complete,
    PausedAt { object: usize, node: usize },
    Failed,
}

#[derive(Default)]
pub struct Playback {
    targets: Vec<Target>,
    ticks: u64,
    elapsed: Duration,
    space: bool,
    contacts: Vec<usize>,
    active_tick: bool,
    paused_at: Option<(usize, usize)>,
    pause_after_node: bool,
    node_step_requested: bool,
}

fn impulse_supported(object: &Object) -> bool {
    cfg!(not(feature = "native")) && object.dynamic_body && object.mesh.is_none()
}

fn conflict(object: &Object) -> bool {
    !impulse_supported(object) && object.script.uses_impulse()
}

pub fn is_action_press(event: &egui::Event, binding: egui::Key) -> bool {
    matches!(event, egui::Event::Key { key, pressed: true, repeat: false, modifiers, .. }
        if *key == binding && modifiers.is_none())
}

const IMPULSE_HINT: &str = "Apply impulse needs a dynamic primitive in the default physics backend.";
const CONTACT_HINT: &str =
    "Contact events need the default box physics backend; native contact callbacks are not integrated yet.";

impl Playback {
    pub fn prepare(objects: &[Object]) -> Result<Self, String> {
        let mut playback = Self::default();
        for (index, object) in objects.iter().enumerate() {
            if conflict(object) {
                return Err(format!("{} · {IMPULSE_HINT}", object.name));
            }
            if cfg!(feature = "native") && object.script.uses_contact() {
                return Err(format!("{} · {CONTACT_HINT}", object.name));
            }
            if object.script.len() > 0 {
                playback.targets.push(Target {
                    index,
                    hits: [0; MAX_ACTIONS],
                    state: object.script.graph().start(),
                    branches: [None; MAX_ACTIONS],
                    breakpoints: 0,
                    skip_breakpoint_once: false,
                    events: [None; 4],
                    event_count: 0,
                    event_index: 0,
                    cursor: None,
                });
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

    #[cfg(test)]
    fn tick(&mut self, objects: &mut [Object], delta: Duration, impulse: impl FnMut(usize, Vec3) -> bool) -> bool {
        self.tick_debug(objects, delta, impulse) == TickResult::Complete
    }

    pub fn tick_debug(
        &mut self,
        objects: &mut [Object],
        delta: Duration,
        mut impulse: impl FnMut(usize, Vec3) -> bool,
    ) -> TickResult {
        if !self.active_tick {
            let start = self.ticks == 0;
            self.ticks = self.ticks.saturating_add(1);
            self.elapsed = self.elapsed.saturating_add(delta);
            let space = std::mem::take(&mut self.space);
            for target in &mut self.targets {
                target.events = [None; 4];
                target.event_count = 0;
                target.event_index = 0;
                target.cursor = None;
                let mut push = |event| {
                    target.events[target.event_count] = Some(event);
                    target.event_count += 1;
                };
                if start {
                    push(Event::Start);
                }
                if space {
                    push(Event::SpacePressed);
                }
                if self.contacts.binary_search(&target.index).is_ok() {
                    push(Event::Contact);
                }
                push(Event::FixedUpdate);
            }
            self.active_tick = true;
        }
        for target in &mut self.targets {
            let object = &mut objects[target.index];
            while target.event_index < target.event_count {
                if target.cursor.is_none() {
                    let Some(event) = target.events[target.event_index] else { break };
                    match target.state.begin_dispatch(event, self.elapsed, object.material[3]) {
                        Ok(cursor) => target.cursor = Some(cursor),
                        Err(_) => {
                            self.active_tick = false;
                            self.contacts.clear();
                            return TickResult::Failed;
                        }
                    }
                }
                let cursor = target.cursor.as_mut().expect("dispatch cursor was just created");
                if let Some(index) = cursor.next_node() {
                    let bypass_current = std::mem::take(&mut target.skip_breakpoint_once);
                    if self.pause_after_node && !bypass_current {
                        self.pause_after_node = false;
                        self.paused_at = Some((target.index, index));
                        return TickResult::PausedAt { object: target.index, node: index };
                    }
                    if !bypass_current && target.breakpoints & (1 << index) != 0 {
                        self.paused_at = Some((target.index, index));
                        return TickResult::PausedAt { object: target.index, node: index };
                    }
                }
                match target.state.step(cursor) {
                    Ok(Some((index, step))) => {
                        match step {
                            Step::Set => {}
                            Step::Branch(taken) => target.branches[index] = Some(taken),
                            Step::Effect(Effect::Tint(rgb)) => object.material[..3].copy_from_slice(&rgb),
                            Step::Effect(Effect::Emission(value)) => object.material[3] = value,
                            Step::Effect(Effect::Impulse(value)) => {
                                if !impulse(target.index, Vec3::from_array(value)) {
                                    self.active_tick = false;
                                    self.contacts.clear();
                                    return TickResult::Failed;
                                }
                            }
                        }
                        target.hits[index] = target.hits[index].saturating_add(1);
                    }
                    Ok(None) => {
                        target.cursor = None;
                        target.event_index += 1;
                    }
                    Err(_) => {
                        self.active_tick = false;
                        self.contacts.clear();
                        return TickResult::Failed;
                    }
                }
            }
        }
        self.active_tick = false;
        self.paused_at = None;
        self.contacts.clear();
        TickResult::Complete
    }

    pub fn set_breakpoint(&mut self, object: usize, node: usize, enabled: bool) {
        if node >= MAX_ACTIONS {
            return;
        }
        if let Some(target) = self.targets.iter_mut().find(|target| target.index == object) {
            let mask = 1 << node;
            if enabled {
                target.breakpoints |= mask;
            } else {
                target.breakpoints &= !mask;
            }
        }
    }

    pub fn has_breakpoint(&self, object: usize, node: usize) -> bool {
        self.targets
            .iter()
            .find(|target| target.index == object)
            .is_some_and(|target| node < MAX_ACTIONS && target.breakpoints & (1 << node) != 0)
    }

    pub fn paused_at(&self) -> Option<(usize, usize)> {
        self.paused_at
    }

    /// Request one effective graph operation, then pause before its successor.
    pub fn step_one_node(&mut self) {
        let Some((object, _)) = self.paused_at.take() else { return };
        if let Some(target) = self.targets.iter_mut().find(|target| target.index == object) {
            target.skip_breakpoint_once = true;
            self.pause_after_node = true;
            self.node_step_requested = true;
        }
    }

    pub fn take_node_step_request(&mut self) -> bool {
        std::mem::take(&mut self.node_step_requested)
    }

    pub fn variables(&self, object: usize) -> Option<&[gv_core::visual_script::graph::Value]> {
        self.targets.iter().find(|target| target.index == object).map(|target| target.state.variables())
    }

    pub fn node_hits(&self, object: usize, node: usize) -> Option<u64> {
        (node < MAX_ACTIONS)
            .then(|| self.targets.iter().find(|target| target.index == object).map(|target| target.hits[node]))
            .flatten()
    }

    pub fn branch_result(&self, object: usize, node: usize) -> Option<bool> {
        (node < MAX_ACTIONS)
            .then(|| self.targets.iter().find(|target| target.index == object).and_then(|target| target.branches[node]))
            .flatten()
    }

    /// Continue the suspended fixed tick, bypassing only its current breakpoint.
    pub fn continue_from_breakpoint(&mut self) {
        let Some((object, _)) = self.paused_at.take() else { return };
        if let Some(target) = self.targets.iter_mut().find(|target| target.index == object) {
            target.skip_breakpoint_once = true;
        }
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

pub fn editor(ctx: &Context, open: &mut bool, object: &mut Object, mut runtime: Option<(&mut Playback, usize)>) {
    egui::Window::new("Visual scripting").open(open).default_width(525.).vscroll(true).show(ctx, |ui| {
        ui.heading(&object.name);
        if let Some((play, _)) = runtime.as_ref() {
            ui.label(format!("Play · tick {} · stop to edit", play.ticks));
        }
        if !impulse_supported(object) {
            ui.colored_label(
                if conflict(object) { Color32::YELLOW } else { ui.visuals().weak_text_color() },
                IMPULSE_HINT,
            );
        }
        if cfg!(feature = "native") && object.script.uses_contact() {
            ui.colored_label(Color32::YELLOW, CONTACT_HINT);
        }
        ui.separator();
        if graph_ui::show(ui, object, runtime.as_mut().map(|(play, index)| (&mut **play, *index))) {
            return;
        }
        let trace =
            runtime.as_ref().and_then(|(play, index)| play.targets.iter().find(|target| target.index == *index));
        if runtime.is_none() {
            ui.label("Choose an event and an action. Connections run top to bottom for each event.");
        }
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
                object.script = Program::Links(script);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2, FullOutput, PointerButton, Pos2, RawInput, Rect, Shape};

    fn frame(ctx: &Context, obj: &mut Object, events: Vec<egui::Event>, mut play: Option<&mut Playback>) -> FullOutput {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1024., 768.))),
            events,
            ..Default::default()
        };
        ctx.run_pass(input, |ctx| editor(ctx, &mut true, obj, play.as_deref_mut().map(|play| (play, 0))))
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

    fn click(ctx: &Context, obj: &mut Object, label: &str, mut play: Option<&mut Playback>) {
        // Allow the window and any open combo popup to finish sizing before picking.
        frame(ctx, obj, vec![], play.as_deref_mut()).drop_without_applying_deltas();
        let output = frame(ctx, obj, vec![], play.as_deref_mut());
        let pos = find(&output, label);
        output.drop_without_applying_deltas();
        for pressed in [true, false] {
            let event = egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            frame(ctx, obj, vec![egui::Event::PointerMoved(pos), event], play.as_deref_mut())
                .drop_without_applying_deltas();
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
    fn breakpoint_pauses_before_node_and_resume_finishes_the_same_fixed_tick() {
        use gv_core::visual_script::graph::{Comparison, Input, Node, Value};

        let mut object = super::super::starter_scene_objects().pop().unwrap();
        object.script = Program::Graph(
            Graph::compile(
                &[Value::Bool(false)],
                &[
                    Node {
                        event: Event::Start,
                        op: Op::Set { slot: 0, value: Input::Literal(Value::Bool(true)), next: Some(1) },
                    },
                    Node {
                        event: Event::Start,
                        op: Op::Branch {
                            left: Input::Variable(0),
                            compare: Comparison::Equal,
                            right: Input::Literal(Value::Bool(true)),
                            yes: Some(2),
                            no: Some(3),
                        },
                    },
                    Node {
                        event: Event::Start,
                        op: Op::Act { condition: Condition::Always, action: Action::Emission(0.75), next: None },
                    },
                    Node {
                        event: Event::Start,
                        op: Op::Act { condition: Condition::Always, action: Action::Emission(0.25), next: None },
                    },
                ],
            )
            .unwrap(),
        );
        let mut playback = Playback::prepare(std::slice::from_ref(&object)).unwrap();
        assert!(!playback.has_breakpoint(0, 1));
        playback.set_breakpoint(0, 1, true);
        assert!(playback.has_breakpoint(0, 1));
        assert_eq!(
            playback.tick_debug(std::slice::from_mut(&mut object), Duration::from_millis(8), |_, _| false),
            TickResult::PausedAt { object: 0, node: 1 }
        );
        assert_eq!(playback.paused_at(), Some((0, 1)));
        assert_eq!(playback.variables(0), Some(&[Value::Bool(true)][..]));
        assert_eq!(playback.node_hits(0, 0), Some(1));
        assert_eq!(playback.node_hits(0, 1), Some(0));

        playback.step_one_node();
        assert!(playback.take_node_step_request());
        assert!(!playback.take_node_step_request());
        assert_eq!(
            playback.tick_debug(std::slice::from_mut(&mut object), Duration::from_millis(8), |_, _| false),
            TickResult::PausedAt { object: 0, node: 2 }
        );
        assert_eq!(playback.branch_result(0, 1), Some(true));
        assert_eq!(playback.node_hits(0, 1), Some(1));
        assert_eq!(playback.node_hits(0, 2), Some(0));

        playback.continue_from_breakpoint();
        assert_eq!(playback.paused_at(), None);
        assert_eq!(
            playback.tick_debug(std::slice::from_mut(&mut object), Duration::from_millis(8), |_, _| false),
            TickResult::Complete
        );
        assert_eq!(object.material[3], 0.75);
        assert_eq!(playback.node_hits(0, 1), Some(1));
        assert_eq!(playback.node_hits(0, 2), Some(1));
        playback.set_breakpoint(0, 1, false);
        assert!(!playback.has_breakpoint(0, 1));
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
        click(&ctx, &mut cube, "Remove", Some(&mut play));
        assert_eq!(cube.script.links().len(), 1);
        let output = frame(&ctx, &mut cube, vec![], Some(&mut play));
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

    #[test]
    fn graph_draft_reports_invalid_edges_and_keeps_authoring_transactional() {
        let ctx = Context::default();
        let mut object = super::super::starter_scene_objects().pop().unwrap();
        let original = object.clone();
        click(&ctx, &mut object, "Edit graph", None);
        click(&ctx, &mut object, "+ Branch", None);
        click(&ctx, &mut object, "+ Action", None);
        let output = frame(&ctx, &mut object, vec![], None);
        find(&output, "node 1: unreachable from the event entry");
        output.drop_without_applying_deltas();
        click(&ctx, &mut object, "Apply graph", None);
        assert_eq!(object, original);
        click(&ctx, &mut object, "Cancel", None);
        assert_eq!(object, original);
        click(&ctx, &mut object, "Edit graph", None);
        click(&ctx, &mut object, "Use Interact toggle", None);
        click(&ctx, &mut object, "Apply graph", None);
        assert_eq!(object.script.len(), 5);
        let mut play = Playback::prepare(std::slice::from_ref(&object)).unwrap();
        for (expected, choice) in [(1., "False"), (0., "True")] {
            play.queue_space();
            assert!(play.tick(std::slice::from_mut(&mut object), Duration::ZERO, |_, _| false));
            assert_eq!(object.material[3], expected);
            frame(&ctx, &mut object, vec![], Some(&mut play)).drop_without_applying_deltas();
            let output = frame(&ctx, &mut object, vec![], Some(&mut play));
            find(&output, choice);
            find(&output, if expected > 0. { "V0 = true" } else { "V0 = false" });
            output.drop_without_applying_deltas();
        }
        assert_eq!(play.targets[0].hits[..5], [2, 1, 1, 1, 1]);
    }

    #[test]
    fn graph_codec_rejects_malformed_or_unbounded_programs() {
        for invalid in [
            "graph:|",
            "graph:true|start,set,1,false,-",
            "graph:NaN|start,set,0,1,-",
            "graph:true|start,set,0,1,-",
            "graph:|start,act,0,emit,1",
            "graph:|start,if,1,lt,0,-,2",
            "graph:|start,act,-,emit,1,extra",
            "graph:|start,act,-,emit,1;",
            "graph:|space,if,true,gt,false,-,-",
            "graph:0|start,set,0,emission,-,extra",
            "graph:|space,act,1,emit,1;start,act,-,emit,0",
        ] {
            assert!(decode(invalid).is_none(), "{invalid}");
        }
        let excess = ["true"; 17].join(",");
        assert!(decode(&format!("graph:{excess}|start,act,-,emit,1")).is_none());
        for text in [
            "graph:0.1,true|start,set,0,emission,1;start,if,v0,lt,0.4,2,-;start,act,-,gt,0.2,tint,0,1,0",
            "graph:|fixed,act,-,pulse,2;space,act,-,impulse,0,1,0;contact,act,-,lt,0.1,emit,0.2",
            "graph:1,0|start,set,1,v0,1;start,if,v1,gt,0.5,-,-",
        ] {
            let mut encoded = String::new();
            encode(&decode(text).unwrap(), &mut encoded);
            assert_eq!(encoded, text);
        }
    }

    #[test]
    fn graph_impulses_cannot_bypass_body_validation() {
        let mut object = super::super::starter_scene_objects().pop().unwrap();
        object.dynamic_body = false;
        object.script = decode("graph:|space,act,-,impulse,0,1,0").unwrap();
        assert!(matches!(Playback::prepare(&[object]), Err(e) if e.contains(IMPULSE_HINT)));
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn gvsc21_reopens_graph_with_legacy_sibling_and_resets_each_play() {
        use super::super::{
            decode_scene_document, encode_scene_document, initial_studio, save_scene_at, starter_scene_objects,
            studio_project,
        };
        let mut studio = initial_studio();
        studio.objects = starter_scene_objects();
        studio.objects[0].script = decode("start,gt,0.2,emit,0.5").unwrap();
        studio.saved_scene = Some(studio.scene_document());
        let before = studio.objects.clone();
        let root = std::env::temp_dir().join(format!("gv-graph-{}", uuid::Uuid::new_v4()));
        let old = encode_scene_document(&before, studio.sun, studio.point, studio.spot);
        studio_project::create(&root, &old).unwrap();
        studio.project = Some(studio_project::open(&root).unwrap());
        let ctx = Context::default();
        for label in ["Edit graph", "Use Interact toggle", "Apply graph"] {
            click(&ctx, &mut studio.objects[1], label, None);
        }
        studio.record_edit(before.clone(), false);
        assert!(studio.scene_is_dirty());
        assert!(studio.restore_edit(false));
        assert_eq!(studio.objects, before);
        assert!(studio.restore_edit(true));
        let authored = studio.objects.clone();
        let path = studio.project_scene_path();
        save_scene_at(&authored, studio.sun, studio.point, studio.spot, &path).unwrap();
        let data = std::fs::read_to_string(&path).unwrap();
        assert!(data.starts_with("GVSC21\n"));
        assert_eq!(decode_scene_document(&data.replace('\n', "\r\n")).unwrap().objects, authored);
        assert!(decode_scene_document(&data.replacen("GVSC21", "GVSC20", 1)).is_err());
        assert!(std::fs::read_dir(path.parent().unwrap()).unwrap().flatten().any(|f| {
            f.file_name().to_string_lossy().contains(".pre-migration-")
                && std::fs::read_to_string(f.path()).unwrap() == old
        }));
        let mut reopened = initial_studio();
        reopened.project = Some(studio_project::open(&root).unwrap());
        reopened.load_scene_from(&path);
        assert_eq!(reopened.objects, authored);
        for _ in 0..2 {
            reopened.toggle_play();
            assert!(reopened.playing);
            reopened.scripts.queue_space();
            reopened.advance_play(1. / 128.);
            assert_eq!(reopened.objects[1].material[3], 1.);
            reopened.paused = true;
            reopened.scripts.queue_space();
            reopened.advance_play(0.02);
            assert_eq!(reopened.objects[1].material[3], 1.);
            reopened.step_requested = true;
            reopened.advance_play(0.02);
            assert_eq!(reopened.objects[1].material[3], 0.);
            reopened.scripts.queue_space();
            reopened.step_requested = true;
            reopened.advance_play(0.02);
            assert_eq!(reopened.objects[1].material[3], 1.);
            reopened.toggle_play();
            assert_eq!(reopened.objects, authored);
            assert!(!reopened.scene_is_dirty());
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
