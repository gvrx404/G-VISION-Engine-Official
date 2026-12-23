//! Sequential system execution with deferred commands applied after each system.
use crate::{
    commands::{ApplyReport, CommandBuffer},
    World,
};

use std::time::{Duration, Instant};

type System = Box<dyn FnMut(&mut World, &mut CommandBuffer) -> Result<(), String> + Send>;

struct ScheduledSystem {
    name: &'static str,
    run: System,
    enabled: bool,
    interval: u32,
    phase: u32,
}

#[derive(Default)]
pub struct Schedule {
    systems: Vec<ScheduledSystem>,
    commands: CommandBuffer,
    run_index: u64,
}

/// Scheduling configuration for an existing registered system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemScheduleState {
    pub name: &'static str,
    pub enabled: bool,
    pub interval: u32,
    pub phase: u32,
}

/// In-memory schedule checkpoint. System closures and world state are owned
/// by the caller and must be restored separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleState {
    pub run_index: u64,
    pub systems: Vec<SystemScheduleState>,
}

impl ScheduleState {
    /// Encode scheduling settings. System names are resolved against a
    /// registered schedule on decode.
    pub fn encode(&self) -> Option<Vec<u8>> {
        self.encode_bounded(usize::MAX)
    }

    /// Encode within an explicit total byte limit, including headers.
    pub fn encode_bounded(&self, max_bytes: usize) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        if max_bytes < 20 {
            return None;
        }
        bytes.try_reserve(20).ok()?;
        bytes.extend_from_slice(b"GVSC");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&self.run_index.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(self.systems.len()).ok()?.to_le_bytes());
        for system in &self.systems {
            if system.interval == 0 || system.phase >= system.interval {
                return None;
            }
            let name_len = u32::try_from(system.name.len()).ok()?;
            let next_len = bytes.len().checked_add(13)?.checked_add(system.name.len())?;
            if next_len > max_bytes {
                return None;
            }
            bytes.try_reserve(next_len - bytes.len()).ok()?;
            bytes.extend_from_slice(&name_len.to_le_bytes());
            bytes.extend_from_slice(system.name.as_bytes());
            bytes.push(u8::from(system.enabled));
            bytes.extend_from_slice(&system.interval.to_le_bytes());
            bytes.extend_from_slice(&system.phase.to_le_bytes());
        }
        Some(bytes)
    }
}

/// Timing for one system and its deferred command application.
#[derive(Debug, Clone, Copy)]
pub struct SystemTiming {
    pub system: &'static str,
    pub execution: Duration,
    /// None when the system failed and its commands were discarded.
    pub commands: Option<Duration>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SystemFailure {
    pub system: &'static str,
    pub message: String,
    /// Commands applied by systems that completed before the failure.
    pub completed: ApplyReport,
}

impl Schedule {
    /// Register in execution order. Returns false for a duplicate name.
    pub fn add(
        &mut self,
        name: &'static str,
        system: impl FnMut(&mut World, &mut CommandBuffer) -> Result<(), String> + Send + 'static,
    ) -> bool {
        if self.systems.iter().any(|system| system.name == name) {
            return false;
        }
        self.systems.push(ScheduledSystem { name, run: Box::new(system), enabled: true, interval: 1, phase: 0 });
        true
    }

    /// Run a system on schedule invocations where index % interval == phase.
    /// Invalid settings leave the system unchanged. Disabled systems retain
    /// their phase as the schedule advances.
    pub fn set_interval(&mut self, name: &str, interval: u32, phase: u32) -> bool {
        if interval == 0 || phase >= interval {
            return false;
        }
        let Some(system) = self.systems.iter_mut().find(|system| system.name == name) else {
            return false;
        };
        system.interval = interval;
        system.phase = phase;
        true
    }

    pub fn state(&self) -> ScheduleState {
        ScheduleState {
            run_index: self.run_index,
            systems: self
                .systems
                .iter()
                .map(|system| SystemScheduleState {
                    name: system.name,
                    enabled: system.enabled,
                    interval: system.interval,
                    phase: system.phase,
                })
                .collect(),
        }
    }

    /// Decode against existing registrations without allocating or leaking
    /// system names. The schedule itself is unchanged.
    pub fn decode_state(&self, mut bytes: &[u8]) -> Option<ScheduleState> {
        fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
            let (head, tail) = bytes.split_at_checked(count)?;
            *bytes = tail;
            Some(head)
        }
        if take(&mut bytes, 4)? != b"GVSC" || u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?) != 1 {
            return None;
        }
        let run_index = u64::from_le_bytes(take(&mut bytes, 8)?.try_into().ok()?);
        let count = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?) as usize;
        if count != self.systems.len() {
            return None;
        }
        let mut systems = Vec::with_capacity(count);
        for system in &self.systems {
            let len = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?) as usize;
            if take(&mut bytes, len)? != system.name.as_bytes() {
                return None;
            }
            let enabled = match take(&mut bytes, 1)?[0] {
                0 => false,
                1 => true,
                _ => return None,
            };
            let interval = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?);
            let phase = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().ok()?);
            if interval == 0 || phase >= interval {
                return None;
            }
            systems.push(SystemScheduleState { name: system.name, enabled, interval, phase });
        }
        bytes.is_empty().then_some(ScheduleState { run_index, systems })
    }

    /// Check registration order and timing before restoring any settings.
    pub fn accepts_state(&self, state: &ScheduleState) -> bool {
        self.systems.len() == state.systems.len()
            && self
                .systems
                .iter()
                .zip(&state.systems)
                .all(|(system, saved)| system.name == saved.name && saved.interval > 0 && saved.phase < saved.interval)
    }

    /// Restore scheduling settings for the same ordered systems. Invalid
    /// checkpoints leave the entire schedule unchanged.
    pub fn restore_state(&mut self, state: &ScheduleState) -> bool {
        if !self.accepts_state(state) {
            return false;
        }
        self.run_index = state.run_index;
        for (system, saved) in self.systems.iter_mut().zip(&state.systems) {
            system.enabled = saved.enabled;
            system.interval = saved.interval;
            system.phase = saved.phase;
        }
        true
    }

    /// Index used by the next invocation.
    pub fn run_index(&self) -> u64 {
        self.run_index
    }

    /// Restore scheduling phase alongside the corresponding world checkpoint.
    pub fn restore_run_index(&mut self, index: u64) {
        self.run_index = index;
    }

    /// Enable or disable a registered system between runs.
    /// Its registration order and captured state are preserved.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        let Some(system) = self.systems.iter_mut().find(|system| system.name == name) else {
            return false;
        };
        system.enabled = enabled;
        true
    }

    pub fn is_enabled(&self, name: &str) -> Option<bool> {
        self.systems.iter().find(|system| system.name == name).map(|system| system.enabled)
    }

    /// Apply each system's commands before the next system runs. On failure,
    /// discard that system's pending commands. Direct world writes remain.
    pub fn run(&mut self, world: &mut World) -> Result<ApplyReport, SystemFailure> {
        self.run_inner(world, None)
    }

    /// Run with per-system CPU timings, including the failed system if one fails.
    /// Clear the supplied storage before collecting this run's timings.
    pub fn run_profiled(
        &mut self,
        world: &mut World,
        timings: &mut Vec<SystemTiming>,
    ) -> Result<ApplyReport, SystemFailure> {
        timings.clear();
        self.run_inner(world, Some(timings))
    }

    fn run_inner(
        &mut self,
        world: &mut World,
        mut timings: Option<&mut Vec<SystemTiming>>,
    ) -> Result<ApplyReport, SystemFailure> {
        let index = self.run_index;
        self.run_index = self.run_index.wrapping_add(1);
        let mut total = ApplyReport::default();
        for system in &mut self.systems {
            if !system.enabled || index % u64::from(system.interval) != u64::from(system.phase) {
                continue;
            }
            let name = system.name;
            let started = timings.as_ref().map(|_| Instant::now());
            let result = (system.run)(world, &mut self.commands);
            let execution = started.map(|start| start.elapsed());
            if let Err(message) = result {
                if let (Some(timings), Some(execution)) = (&mut timings, execution) {
                    timings.push(SystemTiming { system: name, execution, commands: None });
                }
                self.commands.clear();
                return Err(SystemFailure { system: name, message, completed: total });
            }
            let started = timings.as_ref().map(|_| Instant::now());
            let report = self.commands.apply(world);
            if let (Some(timings), Some(execution), Some(start)) = (&mut timings, execution, started) {
                timings.push(SystemTiming { system: name, execution, commands: Some(start.elapsed()) });
            }
            total.applied += report.applied;
            total.skipped += report.skipped;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_checkpoint_encoding_obeys_total_byte_budget() {
        let mut schedule = Schedule::default();
        schedule.add("physics", |_, _| Ok(()));
        assert!(schedule.state().encode_bounded(19).is_none());
        assert!(schedule.state().encode_bounded(39).is_none());
        let bytes = schedule.state().encode_bounded(40).unwrap();
        assert_eq!(bytes.len(), 40);
        assert_eq!(schedule.decode_state(&bytes), Some(schedule.state()));
    }

    #[test]
    fn schedule_journal_requires_matching_registrations() {
        let mut schedule = Schedule::default();
        schedule.add("movement", |_, _| Ok(()));
        schedule.set_interval("movement", 4, 2);
        schedule.set_enabled("movement", false);
        schedule.restore_run_index(42);
        let state = schedule.state();
        let bytes = state.encode().unwrap();
        assert_eq!(schedule.decode_state(&bytes), Some(state));
        assert!(schedule.decode_state(&bytes[..bytes.len() - 1]).is_none());
        let mut other = Schedule::default();
        other.add("animation", |_, _| Ok(()));
        assert!(other.decode_state(&bytes).is_none());
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 255;
        assert!(schedule.decode_state(&invalid).is_none());
    }

    #[test]
    fn restores_configuration_without_partial_changes() {
        let mut schedule = Schedule::default();
        schedule.add("first", |_, _| Ok(()));
        schedule.add("second", |_, _| Ok(()));
        schedule.set_interval("first", 3, 2);
        schedule.set_enabled("second", false);
        schedule.restore_run_index(5);
        let saved = schedule.state();
        schedule.set_interval("first", 1, 0);
        schedule.set_enabled("second", true);
        schedule.restore_run_index(9);
        let before = schedule.state();
        let mut invalid = saved.clone();
        invalid.systems[1].phase = invalid.systems[1].interval;
        assert!(!schedule.restore_state(&invalid));
        assert_eq!(schedule.state(), before);
        assert!(schedule.restore_state(&saved));
        assert_eq!(schedule.state(), saved);
        invalid = saved.clone();
        invalid.systems.swap(0, 1);
        assert!(!schedule.restore_state(&invalid));
    }

    #[test]
    fn intervals_distribute_work_across_runs() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        let mut count = 0u32;
        schedule.add("stream", move |_, commands| {
            count += 1;
            commands.insert_resource(count);
            Ok(())
        });
        assert!(!schedule.set_interval("stream", 0, 0));
        assert!(!schedule.set_interval("stream", 3, 3));
        assert!(schedule.set_interval("stream", 3, 1));
        for expected in [None, Some(1), Some(1), Some(1), Some(2)] {
            schedule.run(&mut world).unwrap();
            assert_eq!(world.resource::<u32>().copied(), expected);
        }
        assert_eq!(schedule.run_index(), 5);
        schedule.restore_run_index(7);
        schedule.run(&mut world).unwrap();
        assert_eq!(world.resource::<u32>(), Some(&3));
    }

    #[test]
    fn disabled_systems_preserve_state_and_do_not_apply_commands() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        let mut count = 0u32;
        schedule.add("counter", move |_, commands| {
            count += 1;
            commands.insert_resource(count);
            Ok(())
        });
        assert_eq!(schedule.is_enabled("counter"), Some(true));
        schedule.run(&mut world).unwrap();
        assert_eq!(world.resource::<u32>(), Some(&1));
        assert!(schedule.set_enabled("counter", false));
        assert!(!schedule.set_enabled("missing", true));
        let mut timings = Vec::new();
        assert_eq!(schedule.run_profiled(&mut world, &mut timings).unwrap().applied, 0);
        assert!(timings.is_empty());
        assert_eq!(world.resource::<u32>(), Some(&1));
        schedule.set_enabled("counter", true);
        schedule.run(&mut world).unwrap();
        assert_eq!(world.resource::<u32>(), Some(&2));
    }

    #[test]
    fn profiling_includes_failures_and_clears_old_samples() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add("first", |_, commands| {
            commands.insert_resource(1u32);
            Ok(())
        });
        schedule.add("failed", |_, commands| {
            commands.insert_resource(2u64);
            Err("retry".into())
        });
        let mut timings = Vec::new();
        for _ in 0..2 {
            assert!(schedule.run_profiled(&mut world, &mut timings).is_err());
            assert_eq!(timings.len(), 2);
            assert_eq!(timings[0].system, "first");
            assert!(timings[0].commands.is_some());
            assert_eq!(timings[1].system, "failed");
            assert!(timings[1].commands.is_none());
            assert!(world.resource::<u64>().is_none());
        }
    }

    #[test]
    fn failed_commands_do_not_leak_into_the_next_run() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        let mut first = true;
        schedule.add("retry", move |_, commands| {
            if first {
                first = false;
                commands.insert_resource(42u32);
                return Err("retry".into());
            }
            commands.insert_resource(7u64);
            Ok(())
        });
        assert!(schedule.run(&mut world).is_err());
        assert_eq!(schedule.run(&mut world).unwrap().applied, 1);
        assert!(world.resource::<u32>().is_none());
        assert_eq!(world.resource::<u64>(), Some(&7));
    }

    #[test]
    fn systems_observe_applied_commands_and_discard_failed_queue() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        assert!(schedule.add("spawn", |_, commands| {
            commands.spawn(|entity, world| {
                world.insert(entity, 7u32);
            });
            Ok(())
        }));
        assert!(!schedule.add("spawn", |_, _| Ok(())));
        schedule.add("inspect", |world, commands| {
            assert_eq!(world.components::<u32>().count(), 1);
            commands.insert_resource(9u32);
            Err("stop".into())
        });
        assert_eq!(
            schedule.run(&mut world),
            Err(SystemFailure {
                system: "inspect",
                message: "stop".into(),
                completed: ApplyReport { applied: 1, skipped: 0 }
            })
        );
        assert!(world.resource::<u32>().is_none());
        assert_eq!(world.components::<u32>().count(), 1);
    }
}
