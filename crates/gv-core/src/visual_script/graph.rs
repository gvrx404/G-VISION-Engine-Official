//! Typed, bounded control flow for one object's visual scripts.
//!
//! The first node for each event is its entry. Edges are zero-based indices
//! into the authored node list, or `None` to return. Requiring forward edges
//! within one event rules out loops and bounds a dispatch to MAX_ACTIONS steps.
//! Compile once, then start an independent instance for each Play session.

use super::{Action, Condition, Effect, Event, Link, Script, MAX_ACTIONS};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;

pub const MAX_VARIABLES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    Number(f32),
}

impl Value {
    fn is_finite(self) -> bool {
        !matches!(self, Self::Number(n) if !n.is_finite())
    }

    fn same_type(self, other: Self) -> bool {
        matches!((self, other), (Self::Number(_), Self::Number(_)) | (Self::Bool(_), Self::Bool(_)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    Literal(Value),
    Variable(usize),
    /// Current value, including any earlier emission effects in this dispatch.
    Emission,
}

impl Input {
    fn read(self, vars: &[Value], emission: f32) -> Value {
        match self {
            Self::Literal(value) => value,
            Self::Variable(slot) => vars[slot],
            Self::Emission => Value::Number(emission),
        }
    }

    fn validate(self, defaults: &[Value]) -> Result<Value, NodeError> {
        match self {
            Self::Variable(slot) if slot >= defaults.len() => Err(NodeError::UnknownVariable(slot)),
            Self::Literal(value) if !value.is_finite() => Err(NodeError::NonFiniteLiteral),
            _ => Ok(self.read(defaults, 0.0)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    Equal,
    Less,
    Greater,
}

impl Comparison {
    fn test(self, left: Value, right: Value) -> bool {
        match (self, left, right) {
            (Self::Equal, a, b) => a == b,
            (Self::Less, Value::Number(a), Value::Number(b)) => a < b,
            (Self::Greater, Value::Number(a), Value::Number(b)) => a > b,
            _ => unreachable!("ordered operands validated at compile time"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub event: Event,
    pub op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Set {
        slot: usize,
        value: Input,
        next: Option<usize>,
    },
    Branch {
        left: Input,
        compare: Comparison,
        right: Input,
        yes: Option<usize>,
        no: Option<usize>,
    },
    /// A false guard skips the action but still follows the next edge.
    Act {
        condition: Condition,
        action: Action,
        next: Option<usize>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum GraphError {
    #[error("exceeds the limit of {MAX_VARIABLES} variables")]
    TooManyVariables,
    #[error("variable {0} needs a finite default")]
    InvalidDefault(usize),
    #[error("exceeds the limit of {MAX_ACTIONS} nodes")]
    TooManyNodes,
    #[error("node {index}: {reason}")]
    Node { index: usize, reason: NodeError },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum NodeError {
    #[error("unknown variable {0}")]
    UnknownVariable(usize),
    #[error("numeric literals must be finite")]
    NonFiniteLiteral,
    #[error("inputs must have matching types")]
    TypeMismatch,
    #[error("ordered comparisons require numbers")]
    ExpectedNumbers,
    #[error("invalid action, event or guard")]
    InvalidAction,
    #[error("target {0} is out of range")]
    MissingTarget(usize),
    #[error("target {0} must be after this node")]
    BackEdge(usize),
    #[error("target {0} belongs to another event")]
    CrossEvent(usize),
    #[error("unreachable from the event entry")]
    Unreachable,
}

impl Node {
    fn validate(self, defaults: &[Value]) -> Result<[Option<usize>; 2], NodeError> {
        match self.op {
            Op::Set { slot, value, next } => {
                let target = Input::Variable(slot).validate(defaults)?;
                if !target.same_type(value.validate(defaults)?) {
                    return Err(NodeError::TypeMismatch);
                }
                Ok([next, None])
            }
            Op::Branch { left, compare, right, yes, no } => {
                let a = left.validate(defaults)?;
                let b = right.validate(defaults)?;
                if !a.same_type(b) {
                    return Err(NodeError::TypeMismatch);
                }
                if compare != Comparison::Equal && matches!(a, Value::Bool(_)) {
                    return Err(NodeError::ExpectedNumbers);
                }
                Ok([yes, no])
            }
            Op::Act { condition, action, next } => {
                let link = Link { event: self.event, condition, action };
                if !link.valid() {
                    return Err(NodeError::InvalidAction);
                }
                Ok([next, None])
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    defaults: Arc<[Value]>,
    nodes: Arc<[Node]>,
}

impl Graph {
    /// Initial values declare the types of the corresponding variable slots.
    pub fn compile(defaults: &[Value], nodes: &[Node]) -> Result<Self, GraphError> {
        if defaults.len() > MAX_VARIABLES {
            return Err(GraphError::TooManyVariables);
        }
        if nodes.len() > MAX_ACTIONS {
            return Err(GraphError::TooManyNodes);
        }
        if let Some(slot) = defaults.iter().position(|v| !v.is_finite()) {
            return Err(GraphError::InvalidDefault(slot));
        }

        // In topological order, every incoming edge is already known.
        let mut reached = [false; MAX_ACTIONS];
        for (index, node) in nodes.iter().enumerate() {
            let error = |reason| GraphError::Node { index, reason };
            if !reached[index] && nodes[..index].iter().any(|other| other.event == node.event) {
                return Err(error(NodeError::Unreachable));
            }
            for target in node.validate(defaults).map_err(error)?.into_iter().flatten() {
                let dest = nodes.get(target).ok_or_else(|| error(NodeError::MissingTarget(target)))?;
                if target <= index {
                    return Err(error(NodeError::BackEdge(target)));
                }
                if dest.event != node.event {
                    return Err(error(NodeError::CrossEvent(target)));
                }
                reached[target] = true;
            }
        }
        Ok(Self { defaults: defaults.into(), nodes: nodes.into() })
    }

    /// Preserve original link indices and ordered dispatch, even when events interleave.
    pub fn from_script(script: &Script) -> Self {
        let links = script.links();
        let nodes = links
            .iter()
            .enumerate()
            .map(|(i, link)| {
                let next = (i + 1..links.len()).find(|&j| links[j].event == link.event);
                Node { event: link.event, op: Op::Act { condition: link.condition, action: link.action, next } }
            })
            .collect();
        Self { defaults: Arc::default(), nodes }
    }

    pub fn defaults(&self) -> &[Value] {
        &self.defaults
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Share the immutable program so the play session can outlive its source object.
    pub fn start(&self) -> Instance {
        let mut values = [Value::Bool(false); MAX_VARIABLES];
        values[..self.defaults.len()].copy_from_slice(&self.defaults);
        Instance { graph: self.clone(), values }
    }
}

/// Per-object state. Discard on Stop. Dispatch performs no heap allocations.
pub struct Instance {
    graph: Graph,
    values: [Value; MAX_VARIABLES],
}

/// In-progress event dispatch. Keep this value to pause and resume at a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispatchCursor {
    event: Event,
    elapsed: Duration,
    emission: f32,
    next_node: Option<usize>,
}

impl DispatchCursor {
    /// Authored node that will execute on the next call to `Instance::step`.
    pub fn next_node(&self) -> Option<usize> {
        self.next_node
    }
}

/// An executed operation. An action with a false guard produces no step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Step {
    Set,
    Branch(bool),
    Effect(Effect),
}

impl Instance {
    pub fn variables(&self) -> &[Value] {
        &self.values[..self.graph.defaults.len()]
    }

    /// Emit (authored node index, effect) in execution order. Invalid host
    /// samples are rejected before any state change or callback.
    pub fn dispatch(
        &mut self,
        event: Event,
        elapsed: Duration,
        emission: f32,
        mut emit: impl FnMut(usize, Effect),
    ) -> Result<(), InvalidEmission> {
        self.dispatch_while(event, elapsed, emission, |index, step| {
            if let Step::Effect(effect) = step {
                emit(index, effect);
            }
            true
        })
        .map(|_| ())
    }

    /// Observe assignments, branch choices and applied effects in execution order.
    /// Returning false from the visitor interrupts the dispatch immediately and
    /// returns Ok(false). Earlier operations remain committed.
    pub fn dispatch_while(
        &mut self,
        event: Event,
        elapsed: Duration,
        emission: f32,
        mut visit: impl FnMut(usize, Step) -> bool,
    ) -> Result<bool, InvalidEmission> {
        let mut cursor = self.begin_dispatch(event, elapsed, emission)?;
        while let Some((index, step)) = self.step(&mut cursor)? {
            if !visit(index, step) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Begin an event at its first authored node. The cursor owns event-local
    /// timing and emission state and can be retained while execution is paused.
    pub fn begin_dispatch(
        &self,
        event: Event,
        elapsed: Duration,
        emission: f32,
    ) -> Result<DispatchCursor, InvalidEmission> {
        if !emission.is_finite() {
            return Err(InvalidEmission);
        }
        Ok(DispatchCursor {
            event,
            elapsed,
            emission,
            next_node: self.graph.nodes.iter().position(|n| n.event == event),
        })
    }

    /// Execute one effective node, retaining the selected successor and event
    /// state in `cursor`. False action guards are skipped internally.
    pub fn step(&mut self, cursor: &mut DispatchCursor) -> Result<Option<(usize, Step)>, InvalidEmission> {
        loop {
            let Some(index) = cursor.next_node else { return Ok(None) };
            let node = self.graph.nodes[index];
            match node.op {
                Op::Set { slot, value, next } => {
                    self.values[slot] = value.read(&self.values, cursor.emission);
                    cursor.next_node = next;
                    return Ok(Some((index, Step::Set)));
                }
                Op::Branch { left, compare, right, yes, no } => {
                    let taken = compare
                        .test(left.read(&self.values, cursor.emission), right.read(&self.values, cursor.emission));
                    cursor.next_node = if taken { yes } else { no };
                    return Ok(Some((index, Step::Branch(taken))));
                }
                Op::Act { condition, action, next } => {
                    cursor.next_node = next;
                    let link = Link { event: cursor.event, condition, action };
                    let Some(effect) = link.effect(cursor.event, cursor.elapsed, cursor.emission) else { continue };
                    if let Effect::Emission(value) = effect {
                        cursor.emission = value;
                    }
                    return Ok(Some((index, Step::Effect(effect))));
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("host emission must be finite")]
pub struct InvalidEmission;

#[cfg(test)]
mod tests;
