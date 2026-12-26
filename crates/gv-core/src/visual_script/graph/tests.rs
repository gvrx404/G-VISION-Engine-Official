use super::*;
use Event::{Contact, FixedUpdate, Start};
use Input::{Emission, Literal, Variable};
use Value::{Bool, Number};

fn node(event: Event, op: Op) -> Node {
    Node { event, op }
}

fn emit(event: Event, value: f32, next: Option<usize>) -> Node {
    node(event, Op::Act { condition: Condition::Always, action: Action::Emission(value), next })
}

fn run(instance: &mut Instance, event: Event, emission: f32) -> Vec<(usize, Effect)> {
    let mut output = Vec::new();
    instance.dispatch(event, Duration::ZERO, emission, |i, effect| output.push((i, effect))).unwrap();
    output
}

#[test]
fn variables_persist_between_events_but_not_between_objects_or_plays() {
    let nodes = [
        node(Start, Op::Set { slot: 0, value: Literal(Bool(true)), next: None }),
        node(
            Contact,
            Op::Branch {
                left: Variable(0),
                compare: Comparison::Equal,
                right: Literal(Bool(true)),
                yes: Some(2),
                no: Some(3),
            },
        ),
        emit(Contact, 0.75, Some(4)),
        emit(Contact, 0.25, Some(4)),
        node(Contact, Op::Set { slot: 1, value: Emission, next: None }),
    ];
    let graph = Graph::compile(&[Bool(false), Number(0.)], &nodes).unwrap();
    let mut a = graph.start();
    let mut b = graph.start();
    assert!(run(&mut a, Start, 0.).is_empty());
    assert_eq!(run(&mut a, Contact, 0.), [(2, Effect::Emission(0.75))]);
    assert_eq!(run(&mut b, Contact, 1.), [(3, Effect::Emission(0.25))]);
    assert_eq!(a.variables(), &[Bool(true), Number(0.75)]);
    assert_eq!(b.variables(), &[Bool(false), Number(0.25)]);
    assert_eq!(graph.start().variables(), &[Bool(false), Number(0.)]);
}

#[test]
fn comparisons_use_current_emission_and_strict_boundaries() {
    for (compare, emission, taken) in [
        (Comparison::Less, 0.25, true),
        (Comparison::Less, 0.5, false),
        (Comparison::Greater, 0.5, false),
        (Comparison::Greater, 0.75, true),
        (Comparison::Equal, 0.5, true),
        (Comparison::Equal, 0.75, false),
    ] {
        let graph = Graph::compile(
            &[Number(0.5)],
            &[
                emit(Start, emission, Some(1)),
                node(Start, Op::Branch { left: Emission, compare, right: Variable(0), yes: Some(2), no: None }),
                emit(Start, 1., None),
            ],
        )
        .unwrap();
        let mut instance = graph.start();
        let output = run(&mut instance, Start, 1. - emission);
        assert_eq!(output.len(), if taken { 2 } else { 1 });
        assert_eq!(run(&mut instance, Start, 0.), output);
    }
}

#[test]
fn rejects_invalid_types_slots_and_actions_with_authored_index() {
    let invalid = [
        (Op::Set { slot: 9, value: Emission, next: None }, NodeError::UnknownVariable(9)),
        (Op::Set { slot: 0, value: Variable(2), next: None }, NodeError::UnknownVariable(2)),
        (Op::Set { slot: 0, value: Emission, next: None }, NodeError::TypeMismatch),
        (Op::Set { slot: 1, value: Literal(Number(f32::NAN)), next: None }, NodeError::NonFiniteLiteral),
        (
            Op::Branch { left: Variable(0), compare: Comparison::Equal, right: Variable(1), yes: None, no: None },
            NodeError::TypeMismatch,
        ),
        (
            Op::Branch {
                left: Variable(0),
                compare: Comparison::Less,
                right: Literal(Bool(true)),
                yes: None,
                no: None,
            },
            NodeError::ExpectedNumbers,
        ),
        (
            Op::Act { condition: Condition::Always, action: Action::Pulse { hz: 1. }, next: None },
            NodeError::InvalidAction,
        ),
    ];
    for (op, reason) in invalid {
        let nodes = [emit(Start, 0., Some(1)), node(Start, op)];
        assert_eq!(
            Graph::compile(&[Bool(false), Number(1.)], &nodes).unwrap_err(),
            GraphError::Node { index: 1, reason }
        );
    }
    assert_eq!(Graph::compile(&[Number(f32::INFINITY)], &[]).unwrap_err(), GraphError::InvalidDefault(0));
}

#[test]
fn validates_both_edges_even_when_a_branch_is_statically_true() {
    for (target, reason) in [
        (0, NodeError::BackEdge(0)),
        (1, NodeError::BackEdge(1)),
        (2, NodeError::CrossEvent(2)),
        (3, NodeError::MissingTarget(3)),
    ] {
        let nodes = [
            emit(Start, 0., Some(1)),
            node(
                Start,
                Op::Branch { left: Emission, compare: Comparison::Equal, right: Emission, yes: None, no: Some(target) },
            ),
            emit(Contact, 0., None),
        ];
        assert_eq!(Graph::compile(&[], &nodes).unwrap_err(), GraphError::Node { index: 1, reason });
    }
    assert_eq!(
        Graph::compile(&[], &[emit(Start, 0., None); 2]).unwrap_err(),
        GraphError::Node { index: 1, reason: NodeError::Unreachable }
    );
}

#[test]
fn accepts_exact_capacity_and_rejects_overflow() {
    let mut nodes: [Node; MAX_ACTIONS] = std::array::from_fn(|i| emit(Start, 0., Some(i + 1)));
    nodes[MAX_ACTIONS - 1] = emit(Start, 1., None);
    let graph = Graph::compile(&[Bool(true); MAX_VARIABLES], &nodes).unwrap();
    let mut instance = graph.start();
    assert_eq!(run(&mut instance, Start, 0.).len(), MAX_ACTIONS);
    assert!(run(&mut instance, Contact, 0.).is_empty());
    assert_eq!(Graph::compile(&[], &[nodes[0]; MAX_ACTIONS + 1]).unwrap_err(), GraphError::TooManyNodes);
    assert_eq!(Graph::compile(&[Bool(false); MAX_VARIABLES + 1], &[]).unwrap_err(), GraphError::TooManyVariables);
}

#[test]
fn rejects_nonfinite_input_before_mutating_state_or_emitting() {
    let nodes = [node(Start, Op::Set { slot: 0, value: Emission, next: Some(1) }), emit(Start, 0., None)];
    let graph = Graph::compile(&[Number(0.5)], &nodes).unwrap();
    let mut instance = graph.start();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(instance.dispatch(Start, Duration::ZERO, bad, |_, _| panic!()), Err(InvalidEmission));
        assert_eq!(instance.variables(), &[Number(0.5)]);
    }
}

#[test]
fn legacy_adapter_matches_ordered_effects_and_indices() {
    let script = Script::compile(&[
        Link { event: Start, condition: Condition::EmissionBelow(0.4), action: Action::Emission(0.8) },
        Link { event: FixedUpdate, condition: Condition::Always, action: Action::Pulse { hz: 2. } },
        Link { event: Start, condition: Condition::EmissionAbove(0.5), action: Action::Tint([1., 0., 0.]) },
        Link { event: FixedUpdate, condition: Condition::EmissionBelow(0.5), action: Action::Emission(0.7) },
    ])
    .unwrap();
    for script in [script, Script::default()] {
        let graph = Graph::from_script(&script);
        let mut instance = graph.start();
        for event in [Start, FixedUpdate, Contact] {
            for ms in [0, 250, 500] {
                for emission in [0., 0.5, 1.] {
                    let elapsed = Duration::from_millis(ms);
                    let expected = script.dispatch_ordered(event, elapsed, emission).collect::<Vec<_>>();
                    let mut actual = Vec::new();
                    instance.dispatch(event, elapsed, emission, |i, effect| actual.push((i, effect))).unwrap();
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[test]
fn trace_stops_at_failed_effect_and_never_runs_later_assignments() {
    let mut state = Graph::compile(
        &[Bool(false)],
        &[
            node(
                Start,
                Op::Branch {
                    left: Variable(0),
                    compare: Comparison::Equal,
                    right: Literal(Bool(true)),
                    yes: None,
                    no: Some(1),
                },
            ),
            emit(Start, 1., Some(2)),
            node(Start, Op::Set { slot: 0, value: Literal(Bool(true)), next: None }),
        ],
    )
    .unwrap()
    .start();
    let mut trace = Vec::new();
    let result = state.dispatch_while(Start, Duration::ZERO, 0., |i, step| {
        trace.push((i, step));
        i != 1
    });
    assert_eq!(result, Ok(false));
    assert_eq!(trace, [(0, Step::Branch(false)), (1, Step::Effect(Effect::Emission(1.)))]);
    assert_eq!(state.variables(), &[Bool(false)]);
}

#[test]
fn dispatch_cursor_pauses_before_a_node_and_resumes_with_branch_and_variable_state() {
    let graph = Graph::compile(
        &[Bool(false)],
        &[
            node(Start, Op::Set { slot: 0, value: Literal(Bool(true)), next: Some(1) }),
            node(
                Start,
                Op::Branch {
                    left: Variable(0),
                    compare: Comparison::Equal,
                    right: Literal(Bool(true)),
                    yes: Some(2),
                    no: Some(3),
                },
            ),
            emit(Start, 0.75, None),
            emit(Start, 0.25, None),
        ],
    )
    .unwrap();
    let mut instance = graph.start();
    let mut cursor = instance.begin_dispatch(Start, Duration::from_millis(40), 0.1).unwrap();
    assert_eq!(cursor.next_node(), Some(0));
    assert_eq!(instance.step(&mut cursor).unwrap(), Some((0, Step::Set)));
    assert_eq!(instance.variables(), &[Bool(true)]);

    // A debugger can stop here without consuming node 1 or resetting V0.
    assert_eq!(cursor.next_node(), Some(1));
    assert_eq!(instance.step(&mut cursor).unwrap(), Some((1, Step::Branch(true))));
    assert_eq!(cursor.next_node(), Some(2));
    assert_eq!(instance.step(&mut cursor).unwrap(), Some((2, Step::Effect(Effect::Emission(0.75)))));
    assert_eq!(cursor.next_node(), None);
    assert_eq!(instance.step(&mut cursor).unwrap(), None);
}

#[test]
fn dispatch_cursor_skips_false_guards_without_losing_the_successor() {
    let graph = Graph::compile(
        &[Bool(false)],
        &[
            node(
                Start,
                Op::Act { condition: Condition::EmissionAbove(0.8), action: Action::Tint([1., 0., 0.]), next: Some(1) },
            ),
            node(Start, Op::Set { slot: 0, value: Literal(Bool(true)), next: None }),
        ],
    )
    .unwrap();
    let mut instance = graph.start();
    let mut cursor = instance.begin_dispatch(Start, Duration::ZERO, 0.4).unwrap();
    assert_eq!(instance.step(&mut cursor).unwrap(), Some((1, Step::Set)));
    assert_eq!(instance.variables(), &[Bool(true)]);
    assert_eq!(cursor.next_node(), None);
}
