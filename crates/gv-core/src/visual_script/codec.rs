use super::{
    graph::{Comparison, Graph, Input, Node, Op, Value, MAX_VARIABLES},
    Action, Condition, Event, Link, Script, MAX_ACTIONS,
};
use crate::scene::SceneProgram as Program;
use std::fmt::Write;

pub fn encode(script: &Program, data: &mut String) {
    if let Program::Graph(graph) = script {
        encode_graph(graph, data);
        return;
    }
    if script.links().is_empty() {
        data.push('-');
    }
    for (i, link) in script.links().iter().enumerate() {
        if i > 0 {
            data.push(';');
        }
        encode_link(*link, data);
    }
}

fn encode_link(link: Link, data: &mut String) {
    data.push_str(event_tag(link.event));
    encode_action(link.condition, link.action, data);
}

fn event_tag(event: Event) -> &'static str {
    match event {
        Event::Start => "start,",
        Event::SpacePressed => "space,",
        Event::Contact => "contact,",
        Event::FixedUpdate => "fixed,",
    }
}
fn encode_action(condition: Condition, action: Action, data: &mut String) {
    match condition {
        Condition::Always => {}
        Condition::EmissionAbove(value) => write!(data, "gt,{value},").expect("writing to a String"),
        Condition::EmissionBelow(value) => write!(data, "lt,{value},").expect("writing to a String"),
    }
    match action {
        Action::Tint([r, g, b]) => write!(data, "tint,{r},{g},{b}"),
        Action::Emission(v) => write!(data, "emit,{v}"),
        Action::Pulse { hz } => write!(data, "pulse,{hz}"),
        Action::Impulse([x, y, z]) => write!(data, "impulse,{x},{y},{z}"),
    }
    .expect("writing to a String");
}

pub fn decode(text: &str) -> Option<Program> {
    if let Some(graph) = text.strip_prefix("graph:") {
        return decode_graph(graph).map(Program::Graph);
    }
    if text == "-" {
        return Some(Program::default());
    }
    let mut links = Vec::new();
    for encoded in text.split(';') {
        if links.len() == MAX_ACTIONS {
            return None;
        }
        links.push(decode_link(encoded)?);
    }
    Script::compile(&links).map(Program::Links)
}

fn decode_link(encoded: &str) -> Option<Link> {
    let mut fields = encoded.split(',');
    let event = parse_event(fields.next()?)?;
    let (condition, action) = decode_action(fields)?;
    Some(Link { event, condition, action })
}

fn parse_event(text: &str) -> Option<Event> {
    Some(match text {
        "start" => Event::Start,
        "space" => Event::SpacePressed,
        "contact" => Event::Contact,
        "fixed" => Event::FixedUpdate,
        _ => return None,
    })
}

fn decode_action(mut fields: std::str::Split<'_, char>) -> Option<(Condition, Action)> {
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
        "impulse" => Action::Impulse([next_value(&mut fields)?, next_value(&mut fields)?, next_value(&mut fields)?]),
        _ => return None,
    };
    if fields.next().is_some() {
        return None;
    }
    Some((condition, action))
}

fn next_value(fields: &mut std::str::Split<'_, char>) -> Option<f32> {
    fields.next()?.parse().ok()
}

// GVSC21 keeps each script in one tab-separated field. Indices are zero based.
// graph:<defaults>|<event>,<op>,<operands>;<event>,...  A dash ends a path.
fn encode_graph(graph: &Graph, data: &mut String) {
    data.push_str("graph:");
    for (i, &value) in graph.defaults().iter().enumerate() {
        if i > 0 {
            data.push(',');
        }
        write_input(Input::Literal(value), data);
    }
    data.push('|');
    for (i, node) in graph.nodes().iter().enumerate() {
        if i > 0 {
            data.push(';');
        }
        data.push_str(event_tag(node.event));
        match node.op {
            Op::Set { slot, value, next } => {
                write!(data, "set,{slot},").unwrap();
                write_input(value, data);
                write_edge(next, data);
            }
            Op::Branch { left, compare, right, yes, no } => {
                data.push_str("if,");
                write_input(left, data);
                data.push_str(match compare {
                    Comparison::Equal => ",eq,",
                    Comparison::Greater => ",gt,",
                    Comparison::Less => ",lt,",
                });
                write_input(right, data);
                write_edge(yes, data);
                write_edge(no, data);
            }
            Op::Act { condition, action, next } => {
                data.push_str("act");
                write_edge(next, data);
                data.push(',');
                encode_action(condition, action, data);
            }
        }
    }
}

fn write_edge(target: Option<usize>, out: &mut String) {
    match target {
        Some(i) => write!(out, ",{i}").unwrap(),
        None => out.push_str(",-"),
    }
}

fn write_input(input: Input, out: &mut String) {
    match input {
        Input::Emission => out.push_str("emission"),
        Input::Variable(i) => write!(out, "v{i}").unwrap(),
        Input::Literal(Value::Bool(b)) => write!(out, "{b}").unwrap(),
        Input::Literal(Value::Number(n)) => write!(out, "{n}").unwrap(),
    }
}

fn parse_input(s: &str) -> Option<Input> {
    Some(match s {
        "emission" => Input::Emission,
        "true" | "false" => Input::Literal(Value::Bool(s == "true")),
        _ if s.starts_with('v') => Input::Variable(s[1..].parse().ok()?),
        _ => Input::Literal(Value::Number(s.parse().ok()?)),
    })
}

fn edge(s: &str) -> Option<Option<usize>> {
    if s == "-" {
        Some(None)
    } else {
        s.parse().ok().map(Some)
    }
}

fn decode_graph(text: &str) -> Option<Graph> {
    let (values, body) = text.split_once('|')?;
    let mut defaults = Vec::new();
    if !values.is_empty() {
        for value in values.split(',') {
            if defaults.len() >= MAX_VARIABLES {
                return None;
            }
            let Input::Literal(value) = parse_input(value)? else { return None };
            defaults.push(value);
        }
    }
    let mut nodes = Vec::new();
    for encoded in body.split(';') {
        if nodes.len() >= MAX_ACTIONS {
            return None;
        }
        let mut fields = encoded.split(',');
        let event = parse_event(fields.next()?)?;
        let op = match fields.next()? {
            "set" => Op::Set {
                slot: fields.next()?.parse().ok()?,
                value: parse_input(fields.next()?)?,
                next: edge(fields.next()?)?,
            },
            "if" => Op::Branch {
                left: parse_input(fields.next()?)?,
                compare: match fields.next()? {
                    "eq" => Comparison::Equal,
                    "lt" => Comparison::Less,
                    "gt" => Comparison::Greater,
                    _ => return None,
                },
                right: parse_input(fields.next()?)?,
                yes: edge(fields.next()?)?,
                no: edge(fields.next()?)?,
            },
            "act" => {
                let next = edge(fields.next()?)?;
                let (condition, action) = decode_action(fields)?;
                nodes.push(Node { event, op: Op::Act { condition, action, next } });
                continue;
            }
            _ => return None,
        };
        if fields.next().is_some() {
            return None;
        }
        nodes.push(Node { event, op });
    }
    Graph::compile(&defaults, &nodes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(program: Program) {
        let mut encoded = String::new();
        encode(&program, &mut encoded);
        assert_eq!(decode(&encoded), Some(program));
    }

    #[test]
    fn empty_and_guarded_link_programs_keep_their_serialized_form() {
        roundtrip(Program::default());
        let script = Script::try_compile(&[
            Link { event: Event::Start, condition: Condition::Always, action: Action::Emission(0.8) },
            Link { event: Event::Start, condition: Condition::EmissionAbove(0.5), action: Action::Tint([1., 0., 0.]) },
        ])
        .unwrap();
        roundtrip(Program::Links(script));
    }

    #[test]
    fn graph_program_roundtrips_and_malformed_programs_are_rejected() {
        let script = Script::try_compile(&[Link {
            event: Event::FixedUpdate,
            condition: Condition::Always,
            action: Action::Pulse { hz: 1.5 },
        }])
        .unwrap();
        roundtrip(Program::Graph(Graph::from_script(&script)));
        assert!(decode("graph:|start,act,-,emit,NaN").is_none());
        assert!(decode("start,emit,0.5,trailing").is_none());
    }
}
