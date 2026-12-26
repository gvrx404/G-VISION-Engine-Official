//! Keep incomplete connections outside the authored document until Apply.
use super::{
    draw_link, event_label, impulse_supported, Action, Condition, Event, Graph, Link, Object, Op, Program, Target,
    MAX_ACTIONS,
};
use eframe::egui::{self, ComboBox, DragValue, Ui};
use gv_core::visual_script::graph::{Comparison, Input, Node, Value, MAX_VARIABLES};

#[derive(Clone, Default)]
struct Draft {
    source: Program,
    defaults: Vec<Value>,
    nodes: Vec<Node>,
}

impl Draft {
    fn new(source: &Program) -> Self {
        let graph = source.graph();
        Self { source: source.clone(), defaults: graph.defaults().to_vec(), nodes: graph.nodes().to_vec() }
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
    }

    fn remove_node(&mut self, index: usize) {
        self.nodes.remove(index);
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

fn summary(ui: &mut Ui, graph: &Graph, trace: Option<&Target>) {
    let values = trace.map_or(graph.defaults(), |t| t.state.variables());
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
            if let Some(t) = trace {
                ui.monospace(format!("Runs · {}", t.hits[i]));
                if let Some(taken) = t.branches[i] {
                    ui.strong(if taken { "True" } else { "False" });
                }
            }
        });
    }
}

/// Return true when the graph UI owns the window instead of the legacy link list.
pub(super) fn show(ui: &mut Ui, object: &mut Object, playing: bool, trace: Option<&Target>) -> bool {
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
        summary(ui, graph, trace);
        return true;
    }
    false
}
