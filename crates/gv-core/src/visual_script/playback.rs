//! Runtime execution of authored scene visual scripts without editor UI dependencies.
use crate::scene::SceneObject;
use crate::visual_script::graph::{DispatchCursor, Instance, Step, Value};
use crate::visual_script::{Effect, Event, MAX_ACTIONS};
use glam::Vec3;
use std::time::Duration;

struct Target {
    state: Instance,
    branches: [Option<bool>; MAX_ACTIONS],
    id: uuid::Uuid,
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

impl Playback {
    pub fn prepare(objects: &[SceneObject]) -> Result<Self, String> {
        let mut playback = Self::default();
        playback.targets.try_reserve(objects.len()).map_err(|_| "Unable to allocate script targets".to_owned())?;
        for (index, object) in objects.iter().enumerate() {
            if !object.script.is_empty() {
                playback.targets.push(Target {
                    index,
                    id: object.id,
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

    pub fn tick_debug(
        &mut self,
        objects: &mut [SceneObject],
        delta: Duration,
        mut impulse: impl FnMut(usize, Vec3) -> bool,
    ) -> TickResult {
        if self.targets.iter().any(|target| objects.get(target.index).map(|object| object.id) != Some(target.id)) {
            self.active_tick = false;
            self.paused_at = None;
            self.contacts.clear();
            return TickResult::Failed;
        }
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

    pub fn ticks(&self) -> u64 {
        self.ticks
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

    pub fn variables(&self, object: usize) -> Option<&[Value]> {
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

#[cfg(test)]
mod tests {
    use super::{Playback, TickResult};
    use crate::scene::{decode_document, encode_document, SceneDocument, SceneObject, SceneProgram};
    use crate::visual_script::{Action, Event, Link, Script};
    use glam::{Quat, Vec3};
    use std::time::Duration;
    use uuid::Uuid;

    fn object(event: Event, action: Action) -> SceneObject {
        SceneObject {
            id: Uuid::from_u128(1),
            parent: None,
            name: "Runtime script target".into(),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: Quat::IDENTITY,
            mesh: None,
            material: [0.2, 0.3, 0.4, 0.],
            pbr_override: None,
            dynamic_body: true,
            script: SceneProgram::Links(
                Script::compile(&[Link { event, condition: crate::visual_script::Condition::Always, action }]).unwrap(),
            ),
            camera: None,
        }
    }

    #[test]
    fn shared_playback_runs_authored_events_and_reports_effect_failure() {
        let mut target = object(Event::Start, Action::Tint([0.1, 0.5, 0.9]));
        let mut playback = Playback::prepare(std::slice::from_ref(&target)).unwrap();
        assert_eq!(
            playback.tick_debug(std::slice::from_mut(&mut target), Duration::ZERO, |_, _| false),
            TickResult::Complete
        );
        assert_eq!(&target.material[..3], &[0.1, 0.5, 0.9]);
        assert_eq!(playback.node_hits(0, 0), Some(1));

        let mut target = object(Event::SpacePressed, Action::Impulse([1., 0., 0.]));
        let mut playback = Playback::prepare(std::slice::from_ref(&target)).unwrap();
        playback.queue_space();
        assert_eq!(
            playback.tick_debug(std::slice::from_mut(&mut target), Duration::from_millis(8), |_, _| false),
            TickResult::Failed
        );
    }

    #[test]
    fn shared_playback_rejects_a_replaced_or_shorter_scene_without_indexing_it() {
        let authored = object(Event::Start, Action::Emission(0.75));
        let playback = Playback::prepare(std::slice::from_ref(&authored)).unwrap();
        let mut replacement = authored.clone();
        replacement.id = Uuid::from_u128(2);
        assert_eq!(playback.node_hits(0, 0), Some(0));
        let mut playback = playback;
        assert_eq!(playback.tick_debug(&mut [replacement], Duration::ZERO, |_, _| false), TickResult::Failed);
        assert_eq!(playback.tick_debug(&mut [], Duration::ZERO, |_, _| false), TickResult::Failed);
        assert_eq!(authored.material[3], 0.);
    }

    #[test]
    fn decoded_document_executes_in_shared_runtime_without_editor_state() {
        let authored = object(Event::Start, Action::Emission(0.75));
        let document = SceneDocument {
            objects: vec![authored],
            sun: crate::scene::SunSettings::default(),
            point: crate::scene::PointSettings::default(),
            spot: crate::scene::SpotSettings::default(),
        };
        let encoded = encode_document(&document);
        let mut runtime_document = decode_document(&encoded).unwrap();
        let mut playback = Playback::prepare(&runtime_document.objects).unwrap();
        assert_eq!(
            playback.tick_debug(&mut runtime_document.objects, Duration::ZERO, |_, _| false),
            TickResult::Complete
        );
        assert_eq!(runtime_document.objects[0].material[3], 0.75);
    }
}
