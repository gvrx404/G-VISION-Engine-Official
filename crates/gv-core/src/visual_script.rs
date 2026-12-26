//! Bounded per-object event graphs shared by authoring tools and simulation.
//! Each event fans out to actions in authored order. No loops or dynamic calls.
use std::sync::Arc;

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    pub event: Event,
    pub action: Action,
}

impl Link {
    pub fn valid(self) -> bool {
        match self.action {
            Action::Tint(rgb) => rgb.iter().all(|v| (0.0..=1.0).contains(v)),
            Action::Emission(value) => (0.0..=1.0).contains(&value),
            Action::Pulse { hz } => self.event == Event::FixedUpdate && (0.05..=10.0).contains(&hz),
            Action::Impulse(xyz) => {
                self.event != Event::FixedUpdate && xyz.iter().all(|v| (-100.0..=100.0).contains(v))
            }
        }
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

impl Script {
    pub fn compile(links: &[Link]) -> Option<Self> {
        if links.len() > MAX_ACTIONS || !links.iter().all(|link| link.valid()) {
            return None;
        }
        Some(Self((!links.is_empty()).then(|| Arc::from(links))))
    }

    pub fn links(&self) -> &[Link] {
        self.0.as_deref().unwrap_or_default()
    }

    /// The host supplies simulation time, so pausing or skipping a render frame
    /// cannot advance a pulse. Report the link index for the editor debugger.
    pub fn dispatch(&self, event: Event, elapsed: std::time::Duration) -> impl Iterator<Item = (usize, Effect)> + '_ {
        self.links().iter().enumerate().filter_map(move |(index, link)| {
            if link.event != event {
                return None;
            }
            let effect = match link.action {
                Action::Tint(rgb) => Effect::Tint(rgb),
                Action::Emission(value) => Effect::Emission(value),
                Action::Impulse(xyz) => Effect::Impulse(xyz),
                Action::Pulse { hz } => {
                    let phase = elapsed.as_secs_f64() * f64::from(hz) * std::f64::consts::TAU;
                    Effect::Emission((0.5 - 0.5 * phase.cos()) as f32)
                }
            };
            Some((index, effect))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn dispatch_filters_and_keeps_authored_order() {
        let script = Script::compile(&[
            Link { event: Event::Start, action: Action::Emission(0.3) },
            Link { event: Event::SpacePressed, action: Action::Tint([1., 0., 0.]) },
            Link { event: Event::Start, action: Action::Emission(0.7) },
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
        let pulse = Link { event: Event::FixedUpdate, action: Action::Pulse { hz: 2.0 } };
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
}
