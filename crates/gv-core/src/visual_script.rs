//! Bounded per-object event graphs shared by authoring tools and simulation.
//! Each event fans out to actions in authored order. The optional [graph]
//! module adds variables and forward branches without loops or dynamic calls.
use std::sync::Arc;

pub mod codec;
pub mod graph;
pub mod playback;

pub const MAX_ACTIONS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Start,
    SpacePressed,
    Contact,
    FixedUpdate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    Tint([f32; 3]),
    Emission(f32),
    Pulse { hz: f32 },
    Impulse([f32; 3]),
}

/// Optional typed guard evaluated against the object's current emission value.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Condition {
    #[default]
    Always,
    EmissionAbove(f32),
    EmissionBelow(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    pub event: Event,
    pub condition: Condition,
    pub action: Action,
}

impl Link {
    pub fn valid(self) -> bool {
        let condition_valid = match self.condition {
            Condition::Always => true,
            Condition::EmissionAbove(value) | Condition::EmissionBelow(value) => (0.0..=1.0).contains(&value),
        };
        if !condition_valid {
            return false;
        }
        match self.action {
            Action::Tint(rgb) => rgb.iter().all(|v| (0.0..=1.0).contains(v)),
            Action::Emission(value) => (0.0..=1.0).contains(&value),
            Action::Pulse { hz } => self.event == Event::FixedUpdate && (0.05..=10.0).contains(&hz),
            Action::Impulse(xyz) => {
                self.event != Event::FixedUpdate && xyz.iter().all(|v| (-100.0..=100.0).contains(v))
            }
        }
    }

    pub fn effect(self, event: Event, elapsed: std::time::Duration, emission: f32) -> Option<Effect> {
        if self.event != event || !condition_matches(self.condition, emission) {
            return None;
        }
        Some(match self.action {
            Action::Tint(rgb) => Effect::Tint(rgb),
            Action::Emission(value) => Effect::Emission(value),
            Action::Impulse(xyz) => Effect::Impulse(xyz),
            Action::Pulse { hz } => {
                let phase = elapsed.as_secs_f64() * f64::from(hz) * std::f64::consts::TAU;
                Effect::Emission((0.5 - 0.5 * phase.cos()) as f32)
            }
        })
    }
}

/// Immutable while running. Empty objects allocate nothing and history can share the graph.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Script(Option<Arc<[Link]>>);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Effect {
    Tint([f32; 3]),
    Emission(f32),
    Impulse([f32; 3]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ScriptError {
    #[error("exceeds the limit of {MAX_ACTIONS} links")]
    TooManyLinks,
    #[error("link {index}: invalid action, event or guard")]
    InvalidLink { index: usize },
}

impl Script {
    pub fn compile(links: &[Link]) -> Option<Self> {
        Self::try_compile(links).ok()
    }

    /// Report the first invalid link by its zero-based index in the editor.
    pub fn try_compile(links: &[Link]) -> Result<Self, ScriptError> {
        if links.len() > MAX_ACTIONS {
            return Err(ScriptError::TooManyLinks);
        }
        if let Some(index) = links.iter().position(|link| !link.valid()) {
            return Err(ScriptError::InvalidLink { index });
        }
        Ok(Self((!links.is_empty()).then(|| Arc::from(links))))
    }

    pub fn links(&self) -> &[Link] {
        self.0.as_deref().unwrap_or_default()
    }

    /// The host supplies simulation time, so pausing or skipping a render frame
    /// cannot advance a pulse. This convenience method samples emission as 0;
    /// hosts with object state should use [`Self::dispatch_if`].
    pub fn dispatch(&self, event: Event, elapsed: std::time::Duration) -> impl Iterator<Item = (usize, Effect)> + '_ {
        self.dispatch_if(event, elapsed, 0.)
    }

    /// Evaluate an event against an emission value sampled by the host.
    pub fn dispatch_if(
        &self,
        event: Event,
        elapsed: std::time::Duration,
        emission: f32,
    ) -> impl Iterator<Item = (usize, Effect)> + '_ {
        self.links()
            .iter()
            .enumerate()
            .filter_map(move |(index, link)| link.effect(event, elapsed, emission).map(|effect| (index, effect)))
    }

    /// Evaluate links in authored order, carrying emitted values forward to
    /// later guards in the same event dispatch.
    pub fn dispatch_ordered(&self, event: Event, elapsed: std::time::Duration, emission: f32) -> OrderedDispatch<'_> {
        OrderedDispatch { links: self.links().iter().enumerate(), event, elapsed, emission }
    }
}

pub struct OrderedDispatch<'a> {
    links: std::iter::Enumerate<std::slice::Iter<'a, Link>>,
    event: Event,
    elapsed: std::time::Duration,
    emission: f32,
}

impl Iterator for OrderedDispatch<'_> {
    type Item = (usize, Effect);

    fn next(&mut self) -> Option<Self::Item> {
        for (index, link) in self.links.by_ref() {
            let Some(effect) = link.effect(self.event, self.elapsed, self.emission) else { continue };
            if let Effect::Emission(value) = effect {
                self.emission = value;
            }
            return Some((index, effect));
        }
        None
    }
}

fn condition_matches(condition: Condition, emission: f32) -> bool {
    match condition {
        Condition::Always => true,
        Condition::EmissionAbove(value) => emission > value,
        Condition::EmissionBelow(value) => emission < value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn checked_compilation_reports_the_first_bad_link_without_changing_legacy_results() {
        let good = Link { event: Event::Start, condition: Condition::Always, action: Action::Emission(0.1) };
        let bad = Link { condition: Condition::EmissionAbove(f32::NAN), ..good };
        assert_eq!(Script::try_compile(&[good, bad, bad]), Err(ScriptError::InvalidLink { index: 1 }));
        assert_eq!(Script::try_compile(&[good; MAX_ACTIONS + 1]), Err(ScriptError::TooManyLinks));
        assert_eq!(Script::try_compile(&[good]).ok(), Script::compile(&[good]));
        assert!(Script::compile(&[good, bad]).is_none());
    }

    #[test]
    fn dispatch_filters_and_keeps_authored_order() {
        let script = Script::compile(&[
            Link { event: Event::Start, condition: Condition::Always, action: Action::Emission(0.3) },
            Link { event: Event::SpacePressed, condition: Condition::Always, action: Action::Tint([1., 0., 0.]) },
            Link { event: Event::Start, condition: Condition::Always, action: Action::Emission(0.7) },
        ])
        .unwrap();
        assert_eq!(
            script.dispatch(Event::Start, Duration::ZERO).collect::<Vec<_>>(),
            [(0, Effect::Emission(0.3)), (2, Effect::Emission(0.7))]
        );
        assert_eq!(script.dispatch(Event::FixedUpdate, Duration::ZERO).count(), 0);
    }

    #[test]
    fn pulse_uses_simulation_time_and_invalid_links_fail_closed() {
        let pulse = Link { event: Event::FixedUpdate, condition: Condition::Always, action: Action::Pulse { hz: 2.0 } };
        let script = Script::compile(&[pulse]).unwrap();
        for (ms, value) in [(0, 0.), (250, 1.), (500, 0.)] {
            assert_eq!(
                script.dispatch(Event::FixedUpdate, Duration::from_millis(ms)).next(),
                Some((0, Effect::Emission(value)))
            );
        }
        assert!(Script::compile(&[pulse; MAX_ACTIONS + 1]).is_none());
        assert!(Script::compile(&[Link { event: Event::Start, ..pulse }]).is_none());
        for action in [
            Action::Emission(f32::NAN),
            Action::Tint([-1.; 3]),
            Action::Impulse([0.; 3]),
            Action::Pulse { hz: f32::INFINITY },
        ] {
            assert!(Script::compile(&[Link { action, ..pulse }]).is_none());
        }
    }

    #[test]
    fn guarded_links_compare_the_emission_value_sampled_by_the_host() {
        let script = Script::compile(&[
            Link { event: Event::Start, condition: Condition::Always, action: Action::Emission(0.8) },
            Link { event: Event::Start, condition: Condition::EmissionAbove(0.5), action: Action::Tint([1., 0., 0.]) },
            Link { event: Event::Start, condition: Condition::EmissionBelow(0.5), action: Action::Tint([0., 0., 1.]) },
        ])
        .unwrap();
        assert_eq!(
            script.dispatch_if(Event::Start, Duration::ZERO, 0.8).collect::<Vec<_>>(),
            [(0, Effect::Emission(0.8)), (1, Effect::Tint([1., 0., 0.]))]
        );
        assert_eq!(
            script.dispatch_if(Event::Start, Duration::ZERO, 0.5).collect::<Vec<_>>(),
            [(0, Effect::Emission(0.8))],
            "threshold comparisons are strict"
        );
        assert_eq!(
            script.dispatch_if(Event::Start, Duration::ZERO, 0.3).collect::<Vec<_>>(),
            [(0, Effect::Emission(0.8)), (2, Effect::Tint([0., 0., 1.]))]
        );
        assert_eq!(script.dispatch_if(Event::SpacePressed, Duration::ZERO, 0.8).count(), 0);
        assert_eq!(
            script.dispatch_ordered(Event::Start, Duration::ZERO, 0.3).collect::<Vec<_>>(),
            [(0, Effect::Emission(0.8)), (1, Effect::Tint([1., 0., 0.]))]
        );
        assert!(Script::compile(&[Link {
            event: Event::Start,
            condition: Condition::EmissionAbove(f32::NAN),
            action: Action::Emission(0.5),
        }])
        .is_none());
    }
}
