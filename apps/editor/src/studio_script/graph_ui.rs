//! Keep incomplete connections outside the authored document until Apply.
use super::{
    draw_link, event_label, impulse_supported, Action, Condition, Event, Graph, Link, Object, Op, Program, MAX_ACTIONS,
};
use eframe::egui::{self, Color32, ComboBox, DragValue, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use gv_core::visual_script::graph::{Comparison, Input, Node, Value, MAX_VARIABLES};

#[derive(Clone, Default)]
struct Draft {
    source: Program,
    defaults: Vec<Value>,
    nodes: Vec<Node>,
    positions: Vec<Pos2>,
    pending_connection: Option<(usize, Port)>,
    connection_error: Option<String>,
    drag_origin: Option<(usize, Pos2)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Port {
    Next,
    True,
    False,
}

impl Draft {
    fn new(source: &Program) -> Self {
        let graph = source.graph();
        let nodes = graph.nodes().to_vec();
        Self {
            source: source.clone(),
            defaults: graph.defaults().to_vec(),
            nodes,
            positions: Vec::new(),
            pending_connection: None,
            connection_error: None,
            drag_origin: None,
        }
    }

    fn toggle(&mut self) {
        let event = Event::SpacePressed;
        let set = |b, next| Op::Set { slot: 0, value: Input::Literal(Value::Bool(b)), next: Some(next) };
        let emit = |v| Op::Act { condition: Condition::Always, action: Action::Emission(v), next: None };
        self.defaults = vec![Value::Bool(false)];
        self.nodes = [
            Op::Branch {
                left: Input::Variable(0),
                compare: Comparison::Equal,
                right: Input::Literal(Value::Bool(true)),
                yes: Some(1),
                no: Some(3),
            },
            set(false, 2),
            emit(0.),
            set(true, 4),
            emit(1.),
        ]
        .into_iter()
        .map(|op| Node { event, op })
        .collect();
        self.positions.clear();
        self.pending_connection = None;
        self.connection_error = None;
        self.drag_origin = None;
    }

    fn remove_node(&mut self, index: usize) {
        self.nodes.remove(index);
        self.positions.remove(index);
        self.pending_connection = None;
        self.connection_error = None;
        self.drag_origin = None;
        // Disconnect deleted destinations. Never silently retarget the following node.
        let adjust = |edge: &mut Option<usize>| {
            *edge = match *edge {
                Some(i) if i == index => None,
                Some(i) if i > index => Some(i - 1),
                other => other,
            };
        };
        for node in &mut self.nodes {
            match &mut node.op {
                Op::Act { next, .. } | Op::Set { next, .. } => adjust(next),
                Op::Branch { yes, no, .. } => {
                    adjust(yes);
                    adjust(no);
                }
            }
        }
    }
}

fn set_connection(draft: &mut Draft, source: usize, port: Port, target: Option<usize>) -> Result<(), String> {
    let Some(source_node) = draft.nodes.get(source).copied() else { return Err("Source node was removed".into()) };
    if let Some(target) = target {
        let Some(target_node) = draft.nodes.get(target) else { return Err(format!("Target #{target} does not exist")) };
        if target <= source {
            return Err("Connections must point to a later node".into());
        }
        if target_node.event != source_node.event {
            return Err("Connections must stay within the same event".into());
        }
    }
    let edge = match (&mut draft.nodes[source].op, port) {
        (Op::Set { next, .. } | Op::Act { next, .. }, Port::Next) => next,
        (Op::Branch { yes, .. }, Port::True) => yes,
        (Op::Branch { no, .. }, Port::False) => no,
        _ => return Err("That node does not have the selected output pin".into()),
    };
    *edge = target;
    Ok(())
}

fn output_ports(node: Node) -> &'static [(Port, &'static str)] {
    match node.op {
        Op::Branch { .. } => &[(Port::True, "True"), (Port::False, "False")],
        Op::Set { .. } | Op::Act { .. } => &[(Port::Next, "Next")],
    }
}

fn output_target(node: Node, port: Port) -> Option<usize> {
    match (node.op, port) {
        (Op::Set { next, .. } | Op::Act { next, .. }, Port::Next) => next,
        (Op::Branch { yes, .. }, Port::True) => yes,
        (Op::Branch { no, .. }, Port::False) => no,
        _ => None,
    }
}

fn node_title(node: Node) -> String {
    let operation = match node.op {
        Op::Set { slot, .. } => format!("Set V{slot}"),
        Op::Branch { .. } => "Branch".into(),
        Op::Act { action, .. } => super::action_label(action).into(),
    };
    format!("{} · {operation}", event_label(node.event))
}

fn draw_canvas(ui: &mut Ui, draft: &mut Draft) {
    let width = ui.available_width().max(300.);
    let columns = ((width / 220.).floor() as usize).clamp(1, 4);
    let rows = draft.nodes.len().max(1).div_ceil(columns);
    let height = (36. + rows as f32 * 92.).max(140.);
    let (response, painter) = ui.allocate_painter(Vec2::new(width, height), Sense::hover());
    let canvas = response.rect;
    painter.rect_filled(canvas, 5., Color32::from_rgb(17, 20, 25));
    painter.rect_stroke(canvas, 5., Stroke::new(1., Color32::from_rgb(52, 59, 69)), egui::StrokeKind::Inside);

    while draft.positions.len() < draft.nodes.len() {
        let i = draft.positions.len();
        draft.positions.push(Pos2::new(18. + (i % columns) as f32 * 220., 18. + (i / columns) as f32 * 92.));
    }
    draft.positions.truncate(draft.nodes.len());
    let node_size = Vec2::new(190., 62.);
    for (index, node) in draft.nodes.iter().copied().enumerate() {
        draft.positions[index].x = draft.positions[index].x.clamp(8., (width - node_size.x - 10.).max(8.));
        draft.positions[index].y = draft.positions[index].y.clamp(8., (height - node_size.y - 10.).max(8.));
        let source = canvas.min + draft.positions[index].to_vec2();
        for (port_index, (port, _)) in output_ports(node).iter().copied().enumerate() {
            if let Some(target) = output_target(node, port).filter(|target| *target < draft.nodes.len()) {
                let start = Pos2::new(source.x + node_size.x, source.y + 29. + port_index as f32 * 18.);
                let end =
                    Pos2::new(canvas.min.x + draft.positions[target].x, canvas.min.y + draft.positions[target].y + 31.);
                let bend = (end.x - start.x).abs().max(28.) * 0.5;
                let color = match port {
                    Port::True => Color32::from_rgb(70, 205, 135),
                    Port::False => Color32::from_rgb(230, 105, 90),
                    Port::Next => Color32::from_rgb(100, 170, 235),
                };
                painter.add(egui::Shape::CubicBezier(egui::epaint::CubicBezierShape::from_points_stroke(
                    [start, start + Vec2::X * bend, end - Vec2::X * bend, end],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2., color),
                )));
            }
        }
    }

    let mut pending_target = None;
    let mut output_clicked = None;
    let mut disconnect_output = None;
    for (index, node) in draft.nodes.iter().copied().enumerate() {
        let local = draft.positions[index];
        let card = Rect::from_min_size(canvas.min + local.to_vec2(), node_size);
        painter.rect_filled(card, 5., Color32::from_rgb(34, 40, 49));
        painter.rect_stroke(card, 5., Stroke::new(1., Color32::from_rgb(93, 106, 122)), egui::StrokeKind::Inside);
        painter.text(
            card.left_top() + Vec2::new(10., 9.),
            egui::Align2::LEFT_TOP,
            format!("#{index} · {}", node_title(node)),
            egui::FontId::proportional(13.),
            Color32::WHITE,
        );
        let input_center = Pos2::new(card.left(), card.center().y + 4.);
        let input_rect = Rect::from_center_size(input_center, Vec2::splat(16.));
        painter.circle_filled(input_center, 5., Color32::from_rgb(190, 200, 215));
        let input_response = ui
            .interact(input_rect, ui.scope_id().with(("graph-input", index)), Sense::click())
            .on_hover_text("Input pin · click after choosing an output pin");
        if input_response.clicked() {
            pending_target = Some(index);
        }

        let header = Rect::from_min_max(card.min, Pos2::new(card.right(), card.top() + 25.));
        let drag = ui.interact(header, ui.scope_id().with(("graph-node-drag", index)), Sense::drag());
        if drag.drag_started() {
            draft.drag_origin = Some((index, draft.positions[index]));
        }
        if drag.dragged() {
            let available = Vec2::new((width - node_size.x - 10.).max(0.), (height - node_size.y - 10.).max(0.));
            let origin =
                draft.drag_origin.filter(|(dragged, _)| *dragged == index).map_or(draft.positions[index], |(_, p)| p);
            let delta = drag.drag_delta();
            draft.positions[index] = Pos2::new(
                (origin.x + delta.x).clamp(8., available.x.max(8.)),
                (origin.y + delta.y).clamp(8., available.y.max(8.)),
            );
        }
        if drag.drag_stopped() && draft.drag_origin.is_some_and(|(dragged, _)| dragged == index) {
            draft.drag_origin = None;
        }
        drag.on_hover_text("Drag node to arrange the graph");

        for (port_index, (port, label)) in output_ports(node).iter().copied().enumerate() {
            let center = Pos2::new(card.right(), card.top() + 29. + port_index as f32 * 18.);
            let pin_rect = Rect::from_center_size(center, Vec2::splat(18.));
            let color = match port {
                Port::True => Color32::from_rgb(70, 205, 135),
                Port::False => Color32::from_rgb(230, 105, 90),
                Port::Next => Color32::from_rgb(100, 170, 235),
            };
            painter.circle_filled(center, 5., color);
            painter.text(
                Pos2::new(card.right() - 10., center.y + 1.),
                egui::Align2::RIGHT_CENTER,
                label,
                egui::FontId::proportional(10.),
                color,
            );
            let output = ui.interact(pin_rect, ui.scope_id().with(("graph-output", index, port)), Sense::click());
            if output.secondary_clicked() {
                disconnect_output = Some((index, port));
            } else if output.clicked() {
                output_clicked = Some((index, port));
            }
        }
    }
    if let Some((source, port)) = disconnect_output {
        match set_connection(draft, source, port, None) {
            Ok(()) => draft.connection_error = None,
            Err(error) => draft.connection_error = Some(error),
        }
        draft.pending_connection = None;
    } else if let Some(output) = output_clicked {
        draft.pending_connection = Some(output);
        draft.connection_error = None;
    }
    if let (Some((source, port)), Some(target)) = (draft.pending_connection, pending_target) {
        match set_connection(draft, source, port, Some(target)) {
            Ok(()) => draft.connection_error = None,
            Err(error) => draft.connection_error = Some(error),
        }
        draft.pending_connection = None;
    }
    ui.horizontal_wrapped(|ui| {
        if let Some((source, port)) = draft.pending_connection {
            ui.strong(format!("Connecting #{source} {} · click an input pin", port_label(port)));
            if ui.small_button("Cancel connection").clicked() {
                draft.pending_connection = None;
            }
        } else {
            ui.weak("Drag node headers to arrange. Click an output, then an input to connect; right-click an output to disconnect.");
        }
        if let Some(error) = &draft.connection_error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
    });
}

fn port_label(port: Port) -> &'static str {
    match port {
        Port::Next => "Next",
        Port::True => "True",
        Port::False => "False",
    }
}

fn value_label(value: Value) -> String {
    match value {
        Value::Bool(b) => b.to_string(),
        Value::Number(v) => v.to_string(),
    }
}

fn edit_value(ui: &mut Ui, value: &mut Value) {
    match value {
        Value::Bool(v) => {
            let label = v.to_string();
            ui.checkbox(v, label);
        }
        Value::Number(v) => {
            ui.add(DragValue::new(v).speed(0.01));
        }
    }
}

fn input(ui: &mut Ui, id: &str, pin: &mut Input, defaults: &[Value]) {
    let label = match pin {
        Input::Variable(i) => format!("V{i}"),
        Input::Emission => "Emission".into(),
        Input::Literal(Value::Bool(_)) => "Boolean".into(),
        Input::Literal(Value::Number(_)) => "Number".into(),
    };
    ComboBox::from_id_salt(id).width(85.).selected_text(label).show_ui(ui, |ui| {
        ui.selectable_value(pin, Input::Emission, "Emission");
        ui.selectable_value(pin, Input::Literal(Value::Bool(true)), "Boolean");
        ui.selectable_value(pin, Input::Literal(Value::Number(0.5)), "Number");
        for (i, v) in defaults.iter().enumerate() {
            let kind = if matches!(v, Value::Bool(_)) { "Boolean" } else { "Number" };
            ui.selectable_value(pin, Input::Variable(i), format!("V{i} · {kind}"));
        }
    });
    if let Input::Literal(v) = pin {
        edit_value(ui, v);
    }
}

fn edge(ui: &mut Ui, label: &str, target: &mut Option<usize>, index: usize, event: Event, nodes: &[Node]) {
    ui.label(label);
    let selected = target.map_or_else(|| "End".into(), |i| format!("#{i}"));
    ComboBox::from_id_salt(label).width(62.).selected_text(selected).show_ui(ui, |ui| {
        ui.selectable_value(target, None, "End");
        for (i, node) in nodes.iter().enumerate().skip(index + 1) {
            if node.event == event {
                ui.selectable_value(target, Some(i), format!("#{i}"));
            }
        }
    });
}

fn edit_node(ui: &mut Ui, draft: &mut Draft, index: usize, allow_impulse: bool) {
    let mut node = draft.nodes[index];
    if !matches!(node.op, Op::Act { .. }) {
        ComboBox::from_id_salt("event").selected_text(event_label(node.event)).show_ui(ui, |ui| {
            for event in [Event::Start, Event::SpacePressed, Event::Contact, Event::FixedUpdate] {
                ui.selectable_value(&mut node.event, event, event_label(event));
            }
        });
    }
    match &mut node.op {
        Op::Act { condition, action, next } => {
            let mut link = Link { event: node.event, condition: *condition, action: *action };
            draw_link(ui, &mut link, allow_impulse);
            node.event = link.event;
            *condition = link.condition;
            *action = link.action;
            ui.horizontal(|ui| edge(ui, "Next", next, index, node.event, &draft.nodes));
        }
        Op::Set { slot, value, next } => {
            ui.horizontal_wrapped(|ui| {
                ui.label("Set");
                ComboBox::from_id_salt("slot").width(60.).selected_text(format!("V{slot}")).show_ui(ui, |ui| {
                    for i in 0..draft.defaults.len() {
                        ui.selectable_value(slot, i, format!("V{i}"));
                    }
                });
                ui.label("=");
                input(ui, "value", value, &draft.defaults);
                edge(ui, "Next", next, index, node.event, &draft.nodes);
            });
        }
        Op::Branch { left, compare, right, yes, no } => {
            ui.horizontal_wrapped(|ui| {
                ui.label("If");
                input(ui, "left", left, &draft.defaults);
                let label = match compare {
                    Comparison::Equal => "=",
                    Comparison::Less => "<",
                    Comparison::Greater => ">",
                };
                ComboBox::from_id_salt("compare").width(44.).selected_text(label).show_ui(ui, |ui| {
                    ui.selectable_value(compare, Comparison::Equal, "=");
                    ui.selectable_value(compare, Comparison::Less, "<");
                    ui.selectable_value(compare, Comparison::Greater, ">");
                });
                input(ui, "right", right, &draft.defaults);
            });
            ui.horizontal(|ui| {
                edge(ui, "True", yes, index, node.event, &draft.nodes);
                edge(ui, "False", no, index, node.event, &draft.nodes);
            });
        }
    }
    draft.nodes[index] = node;
}

fn draw_draft(ui: &mut Ui, draft: &mut Draft, allow_impulse: bool) {
    ui.weak("Draft · Apply before saving or playing. The first node of each event runs first.");
    if draft.defaults.is_empty() && draft.nodes.is_empty() && ui.button("Use Interact toggle").clicked() {
        draft.toggle();
    }
    ui.horizontal_wrapped(|ui| {
        ui.strong("Variables");
        ui.add_enabled_ui(draft.defaults.len() < MAX_VARIABLES, |ui| {
            if ui.button("+ Boolean").clicked() {
                draft.defaults.push(Value::Bool(false));
            }
            if ui.button("+ Number").clicked() {
                draft.defaults.push(Value::Number(0.));
            }
        });
        if !draft.defaults.is_empty() && ui.small_button("Remove last variable").clicked() {
            draft.defaults.pop();
        }
    });
    for (i, value) in draft.defaults.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.label(format!("V{i} · initial value"));
            edit_value(ui, value);
        });
    }
    ui.add_enabled_ui(draft.nodes.len() < MAX_ACTIONS, |ui| {
        ui.horizontal_wrapped(|ui| {
            let event = draft.nodes.last().map_or(Event::Start, |n| n.event);
            if ui.button("+ Branch").clicked() {
                draft.nodes.push(Node {
                    event,
                    op: Op::Branch {
                        left: Input::Emission,
                        compare: Comparison::Greater,
                        right: Input::Literal(Value::Number(0.5)),
                        yes: None,
                        no: None,
                    },
                });
            }
            if ui.add_enabled(!draft.defaults.is_empty(), egui::Button::new("+ Set variable")).clicked() {
                draft.nodes.push(Node {
                    event,
                    op: Op::Set { slot: 0, value: Input::Literal(draft.defaults[0]), next: None },
                });
            }
            if ui.button("+ Action").clicked() {
                draft.nodes.push(Node {
                    event,
                    op: Op::Act { condition: Condition::Always, action: Action::Emission(1.), next: None },
                });
            }
        });
    });
    ui.label("Graph canvas");
    draw_canvas(ui, draft);
    let mut remove = None;
    for i in 0..draft.nodes.len() {
        ui.push_id(i, |ui| {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("#{i}"));
                    if ui.small_button("Delete node").clicked() {
                        remove = Some(i);
                    }
                });
                edit_node(ui, draft, i, allow_impulse);
            });
        });
    }
    if let Some(i) = remove {
        draft.remove_node(i);
    }
}

fn summary<P: super::RuntimePlayback>(ui: &mut Ui, graph: &Graph, mut runtime: Option<(&mut P, usize)>) {
    if let Some((play, _)) = runtime.as_mut() {
        let can_step = play.paused_at().is_some();
        if ui.add_enabled(can_step, egui::Button::new("Step node")).clicked() {
            play.step_one_node();
        }
        if can_step {
            ui.weak("Runs one effective operation, then pauses at its next node.");
        }
    }
    let values =
        runtime.as_ref().and_then(|(play, object)| play.variables(*object)).unwrap_or_else(|| graph.defaults());
    ui.horizontal_wrapped(|ui| {
        for (i, value) in values.iter().enumerate() {
            ui.monospace(format!("V{i} = {}", value_label(*value)));
        }
    });
    for (i, node) in graph.nodes().iter().enumerate() {
        let label = match node.op {
            Op::Set { slot, .. } => format!("Set V{slot}"),
            Op::Branch { .. } => "Branch".into(),
            Op::Act { action, .. } => super::action_label(action).into(),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("#{i} · {} · {label}", event_label(node.event)));
            if let Some((play, object)) = runtime.as_ref() {
                if let Some(hits) = play.node_hits(*object, i) {
                    ui.monospace(format!("Runs · {hits}"));
                }
                if let Some(taken) = play.branch_result(*object, i) {
                    ui.strong(if taken { "True" } else { "False" });
                }
            }
            if let Some((play, object)) = runtime.as_mut() {
                let mut breakpoint = play.has_breakpoint(*object, i);
                if ui.checkbox(&mut breakpoint, "Pause before").changed() {
                    play.set_breakpoint(*object, i, breakpoint);
                }
                if play.paused_at() == Some((*object, i)) {
                    ui.strong("Paused here");
                }
            }
        });
    }
}

/// Return true when the graph UI owns the window instead of the legacy link list.
pub(super) fn show<P: super::RuntimePlayback>(
    ui: &mut Ui,
    object: &mut Object,
    runtime: Option<(&mut P, usize)>,
) -> bool {
    let playing = runtime.is_some();
    let key = ui.scope_id().with(("graph-draft", object.id));
    if !playing {
        let draft = ui.data_mut(|d| d.remove_temp::<Draft>(key));
        if let Some(mut draft) = draft.filter(|d| d.source == object.script) {
            let result = if draft.nodes.is_empty() && draft.defaults.is_empty() {
                Ok(Program::default())
            } else if draft.nodes.is_empty() {
                Err("Add a node or remove unused variables".to_owned())
            } else {
                Graph::compile(&draft.defaults, &draft.nodes).map(Program::Graph).map_err(|e| e.to_string())
            };
            let (apply, cancel) = ui
                .horizontal(|ui| {
                    let apply = ui.add_enabled(result.is_ok(), egui::Button::new("Apply graph")).clicked();
                    let cancel = ui.button("Cancel").clicked();
                    if draft.nodes.is_empty() && draft.defaults.is_empty() {
                        ui.weak("Apply to clear this script");
                    }
                    (apply, cancel)
                })
                .inner;
            if cancel {
                return true;
            }
            match result {
                Ok(program) if apply => {
                    object.script = program;
                    return true;
                }
                Err(message) => {
                    ui.colored_label(ui.visuals().error_fg_color, message);
                }
                _ => {}
            }
            draw_draft(ui, &mut draft, impulse_supported(object));
            ui.data_mut(|d| d.insert_temp(key, draft));
            return true;
        }
        if ui.button("Edit graph").clicked() {
            ui.data_mut(|d| d.insert_temp(key, Draft::new(&object.script)));
            return true;
        }
    }
    if let Program::Graph(graph) = &object.script {
        summary(ui, graph, runtime);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{PointerButton, RawInput};

    fn draft(nodes: Vec<Node>) -> Draft {
        Draft {
            source: Program::default(),
            defaults: Vec::new(),
            positions: (0..nodes.len()).map(|i| Pos2::new(i as f32 * 20., 0.)).collect(),
            nodes,
            pending_connection: None,
            connection_error: None,
            drag_origin: None,
        }
    }

    fn canvas_frame(ctx: &egui::Context, draft: &mut Draft, events: Vec<egui::Event>) -> Pos2 {
        let mut origin = Pos2::ZERO;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800., 600.))),
            events,
            ..Default::default()
        };
        ctx.run_pass(input, |ctx| {
            egui::Window::new("Graph canvas test").fixed_pos(Pos2::ZERO).show(ctx, |ui| {
                origin = ui.cursor().min;
                draw_canvas(ui, draft);
            });
        })
        .drop_without_applying_deltas();
        origin
    }

    fn click_canvas(ctx: &egui::Context, draft: &mut Draft, pos: Pos2) {
        for pressed in [true, false] {
            let event = egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            canvas_frame(ctx, draft, vec![egui::Event::PointerMoved(pos), event]);
        }
    }

    #[test]
    fn canvas_connections_accept_later_same_event_targets_and_disconnect_explicitly() {
        let mut draft = draft(vec![
            Node {
                event: Event::Start,
                op: Op::Branch {
                    left: Input::Literal(Value::Bool(true)),
                    compare: Comparison::Equal,
                    right: Input::Literal(Value::Bool(true)),
                    yes: None,
                    no: None,
                },
            },
            Node {
                event: Event::Start,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.5), next: None },
            },
            Node {
                event: Event::Contact,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.5), next: None },
            },
        ]);
        set_connection(&mut draft, 0, Port::True, Some(1)).unwrap();
        assert_eq!(Graph::compile(&[], &draft.nodes).unwrap().nodes()[0].op, draft.nodes[0].op);
        assert!(set_connection(&mut draft, 0, Port::False, Some(2)).unwrap_err().contains("same event"));
        assert!(set_connection(&mut draft, 0, Port::True, Some(0)).unwrap_err().contains("later node"));
        assert_eq!(output_target(draft.nodes[0], Port::True), Some(1));
        set_connection(&mut draft, 0, Port::True, None).unwrap();
        assert_eq!(output_target(draft.nodes[0], Port::True), None);
    }

    #[test]
    fn deleting_canvas_node_keeps_connections_aligned_with_their_targets() {
        let mut draft = draft(vec![
            Node {
                event: Event::Start,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.5), next: Some(2) },
            },
            Node {
                event: Event::Start,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.4), next: None },
            },
            Node {
                event: Event::Start,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.3), next: None },
            },
        ]);
        draft.remove_node(1);
        assert_eq!(draft.positions.len(), draft.nodes.len());
        assert_eq!(output_target(draft.nodes[0], Port::Next), Some(1));
        assert!(Graph::compile(&[], &draft.nodes).is_ok());
        assert!(Graph::compile(&[], &[]).is_ok());
    }

    #[test]
    fn canvas_pointer_input_connects_pins_and_moves_a_node() {
        let mut draft = draft(vec![
            Node {
                event: Event::Start,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.5), next: None },
            },
            Node {
                event: Event::Start,
                op: Op::Act { condition: Condition::Always, action: Action::Emission(0.2), next: None },
            },
        ]);
        let ctx = egui::Context::default();
        let origin = canvas_frame(&ctx, &mut draft, vec![]);
        canvas_frame(&ctx, &mut draft, vec![]);

        let output = origin + draft.positions[0].to_vec2() + Vec2::new(190., 29.);
        let input = origin + draft.positions[1].to_vec2() + Vec2::new(0., 35.);
        click_canvas(&ctx, &mut draft, output);
        click_canvas(&ctx, &mut draft, input);
        assert_eq!(output_target(draft.nodes[0], Port::Next), Some(1));
        assert!(draft.connection_error.is_none());

        let start = origin + draft.positions[1].to_vec2() + Vec2::new(80., 12.);
        let end = start + Vec2::new(65., 34.);
        canvas_frame(
            &ctx,
            &mut draft,
            vec![
                egui::Event::PointerMoved(start),
                egui::Event::PointerButton {
                    pos: start,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        canvas_frame(&ctx, &mut draft, vec![egui::Event::PointerMoved(end)]);
        canvas_frame(
            &ctx,
            &mut draft,
            vec![egui::Event::PointerButton {
                pos: end,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        assert!(draft.positions[1].distance(Pos2::new(238., 18.)) > 50.);
    }
}
