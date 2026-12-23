//! Connect ECS schedules to the engine's fixed and frame updates.
use crate::{EngineError, FrameTime, Plugin};
use gv_ecs::{
    schedule::{Schedule, ScheduleState, SystemTiming},
    World,
};
use std::sync::{Arc, Mutex};

pub type WorldHandle = Arc<Mutex<World>>;

/// Cumulative schedule diagnostics, published as an ECS resource after each run.
/// Command totals include completed systems in failed schedules.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EcsRunStats {
    pub fixed_runs: u64,
    pub frame_runs: u64,
    pub commands_applied: u64,
    pub commands_skipped: u64,
    pub failures: u64,
}

/// Latest profiled schedule runs, available as an ECS resource after execution.
#[derive(Debug, Default)]
pub struct EcsProfiles {
    pub fixed: Vec<SystemTiming>,
    pub frame: Vec<SystemTiming>,
    pub fixed_tick: Option<u64>,
    pub frame_tick: Option<u64>,
}

/// Schedule phases to restore with an ECS world checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcsScheduleState {
    pub fixed_run_index: u64,
    pub frame_run_index: u64,
}

impl EcsScheduleState {
    /// Encode schedule phases for a replay checkpoint.
    pub fn to_bytes(self) -> [u8; 20] {
        let mut bytes = [0; 20];
        bytes[..4].copy_from_slice(b"GVE1");
        bytes[4..12].copy_from_slice(&self.fixed_run_index.to_le_bytes());
        bytes[12..20].copy_from_slice(&self.frame_run_index.to_le_bytes());
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, EngineError> {
        if bytes.len() != 20 || &bytes[..4] != b"GVE1" {
            return Err(EngineError::Configuration("Invalid ECS schedule checkpoint".into()));
        }
        Ok(Self {
            fixed_run_index: u64::from_le_bytes(bytes[4..12].try_into().unwrap()),
            frame_run_index: u64::from_le_bytes(bytes[12..20].try_into().unwrap()),
        })
    }
}

/// Scheduling settings for both runtime schedules. Restore the world and
/// system-owned state separately at the same simulation boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EcsRuntimeCheckpoint {
    pub fixed: ScheduleState,
    pub frame: ScheduleState,
}

impl EcsRuntimeCheckpoint {
    /// Encode both schedule configurations for a world checkpoint.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let fixed = self.fixed.encode()?;
        let frame = self.frame.encode()?;
        let mut bytes = b"GVEC".to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&u32::try_from(fixed.len()).ok()?.to_le_bytes());
        bytes.extend_from_slice(&fixed);
        bytes.extend_from_slice(&frame);
        Some(bytes)
    }
}

pub struct EcsRuntime {
    world: WorldHandle,
    stats: EcsRunStats,
    profiling: bool,
    pub fixed: Schedule,
    pub frame: Schedule,
}

impl EcsRuntime {
    pub fn new(world: World) -> Self {
        Self {
            world: Arc::new(Mutex::new(world)),
            stats: EcsRunStats::default(),
            profiling: false,
            fixed: Schedule::default(),
            frame: Schedule::default(),
        }
    }

    pub fn checkpoint(&self) -> EcsRuntimeCheckpoint {
        EcsRuntimeCheckpoint { fixed: self.fixed.state(), frame: self.frame.state() }
    }

    /// Decode a checkpoint using this runtime's registered systems.
    pub fn decode_checkpoint(&self, bytes: &[u8]) -> Option<EcsRuntimeCheckpoint> {
        let (header, body) = bytes.split_at_checked(12)?;
        if &header[..4] != b"GVEC" || u32::from_le_bytes(header[4..8].try_into().ok()?) != 1 {
            return None;
        }
        let len = u32::from_le_bytes(header[8..12].try_into().ok()?) as usize;
        let (fixed, frame) = body.split_at_checked(len)?;
        Some(EcsRuntimeCheckpoint { fixed: self.fixed.decode_state(fixed)?, frame: self.frame.decode_state(frame)? })
    }

    /// Restore both schedules from a journal after validating both sections.
    pub fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        let checkpoint = self
            .decode_checkpoint(bytes)
            .ok_or_else(|| EngineError::Configuration("Invalid ECS runtime checkpoint".into()))?;
        self.restore_checkpoint(&checkpoint)
    }

    /// Restore both schedules atomically after checking their registrations.
    pub fn restore_checkpoint(&mut self, checkpoint: &EcsRuntimeCheckpoint) -> Result<(), EngineError> {
        if !self.fixed.accepts_state(&checkpoint.fixed) || !self.frame.accepts_state(&checkpoint.frame) {
            return Err(EngineError::Configuration("Incompatible ECS schedule checkpoint".into()));
        }
        self.fixed.restore_state(&checkpoint.fixed);
        self.frame.restore_state(&checkpoint.frame);
        Ok(())
    }

    pub fn schedule_state(&self) -> EcsScheduleState {
        EcsScheduleState { fixed_run_index: self.fixed.run_index(), frame_run_index: self.frame.run_index() }
    }

    /// Restore scheduling phase after restoring the corresponding world.
    pub fn restore_schedule_state(&mut self, state: EcsScheduleState) {
        self.fixed.restore_run_index(state.fixed_run_index);
        self.frame.restore_run_index(state.frame_run_index);
    }

    /// Access between engine ticks. Release the lock before calling EngineApp::tick.
    pub fn world_handle(&self) -> WorldHandle {
        self.world.clone()
    }

    /// Enable per-system CPU timings. Disabling removes the profile resource on the next run.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
    }

    fn run(&mut self, time: FrameTime, fixed: bool) -> Result<(), EngineError> {
        let mut world = match self.world.lock() {
            Ok(world) => world,
            Err(_) => {
                self.stats.failures = self.stats.failures.saturating_add(1);
                return Err(EngineError::Subsystem("ECS world lock poisoned".into()));
            }
        };
        world.insert_resource(time);
        let schedule = if fixed { &mut self.fixed } else { &mut self.frame };
        if fixed {
            self.stats.fixed_runs = self.stats.fixed_runs.saturating_add(1);
        } else {
            self.stats.frame_runs = self.stats.frame_runs.saturating_add(1);
        }
        let report = if self.profiling {
            if world.resource::<EcsProfiles>().is_none() {
                world.insert_resource(EcsProfiles::default());
            }
            let profiles = world.resource_mut::<EcsProfiles>().unwrap();
            let mut timings = if fixed {
                profiles.fixed_tick = Some(time.simulation_tick);
                std::mem::take(&mut profiles.fixed)
            } else {
                profiles.frame_tick = Some(time.simulation_tick);
                std::mem::take(&mut profiles.frame)
            };
            let report = schedule.run_profiled(&mut world, &mut timings);
            // Systems may have removed or replaced the resource during execution.
            if world.resource::<EcsProfiles>().is_none() {
                world.insert_resource(EcsProfiles::default());
            }
            let profiles = world.resource_mut::<EcsProfiles>().unwrap();
            if fixed {
                profiles.fixed = timings;
                profiles.fixed_tick = Some(time.simulation_tick);
            } else {
                profiles.frame = timings;
                profiles.frame_tick = Some(time.simulation_tick);
            }
            report
        } else {
            world.remove_resource::<EcsProfiles>();
            schedule.run(&mut world)
        };
        let result = match report {
            Ok(report) => {
                self.stats.commands_applied = self.stats.commands_applied.saturating_add(report.applied as u64);
                self.stats.commands_skipped = self.stats.commands_skipped.saturating_add(report.skipped as u64);
                Ok(())
            }
            Err(error) => {
                self.stats.failures = self.stats.failures.saturating_add(1);
                self.stats.commands_applied =
                    self.stats.commands_applied.saturating_add(error.completed.applied as u64);
                self.stats.commands_skipped =
                    self.stats.commands_skipped.saturating_add(error.completed.skipped as u64);
                Err(EngineError::Subsystem(format!("ECS system {} failed: {}", error.system, error.message)))
            }
        };
        world.insert_resource(self.stats);
        result
    }
}

impl Plugin for EcsRuntime {
    fn name(&self) -> &'static str {
        "ecs"
    }
    fn on_fixed_update(&mut self, time: FrameTime) -> Result<(), EngineError> {
        self.run(time, true)
    }
    fn on_frame(&mut self, time: FrameTime) -> Result<(), EngineError> {
        self.run(time, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngineApp;
    use std::time::Duration;

    #[test]
    fn runtime_checkpoint_restores_both_schedules_atomically() {
        let mut runtime = EcsRuntime::new(World::new());
        runtime.fixed.add("physics", |_, _| Ok(()));
        runtime.frame.add("render", |_, _| Ok(()));
        runtime.fixed.set_interval("physics", 3, 1);
        let checkpoint = runtime.checkpoint();
        runtime.fixed.set_enabled("physics", false);
        runtime.frame.set_enabled("render", false);
        let before = runtime.checkpoint();
        let mut invalid = checkpoint.clone();
        invalid.frame.systems[0].name = "other";
        assert!(runtime.restore_checkpoint(&invalid).is_err());
        assert_eq!(runtime.checkpoint(), before);
        runtime.restore_checkpoint(&checkpoint).unwrap();
        assert_eq!(runtime.checkpoint(), checkpoint);
    }

    #[test]
    fn serialized_checkpoint_restores_both_or_neither() {
        let mut runtime = EcsRuntime::new(World::new());
        runtime.fixed.add("physics", |_, _| Ok(()));
        runtime.frame.add("render", |_, _| Ok(()));
        let saved = runtime.checkpoint();
        let bytes = saved.encode().unwrap();
        runtime.fixed.set_enabled("physics", false);
        runtime.frame.set_enabled("render", false);
        let before = runtime.checkpoint();
        assert!(runtime.restore_checkpoint_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert_eq!(runtime.checkpoint(), before);
        runtime.restore_checkpoint_bytes(&bytes).unwrap();
        assert_eq!(runtime.checkpoint(), saved);
    }

    #[test]
    fn schedule_checkpoint_restores_fixed_and_frame_phases() {
        let mut ecs = EcsRuntime::new(World::new());
        let time = crate::FixedClock::new(Duration::from_millis(10), 1).advance(Duration::ZERO);
        ecs.run(time, true).unwrap();
        ecs.run(time, false).unwrap();
        let checkpoint = ecs.schedule_state();
        let bytes = checkpoint.to_bytes();
        assert_eq!(EcsScheduleState::from_bytes(&bytes).unwrap(), checkpoint);
        assert!(EcsScheduleState::from_bytes(&bytes[..19]).is_err());
        ecs.run(time, true).unwrap();
        assert_eq!(ecs.schedule_state().fixed_run_index, 2);
        ecs.restore_schedule_state(checkpoint);
        assert_eq!(ecs.schedule_state(), EcsScheduleState { fixed_run_index: 1, frame_run_index: 1 });
    }

    #[test]
    fn poisoned_world_is_reported_in_runtime_stats() {
        let mut ecs = EcsRuntime::new(World::new());
        let handle = ecs.world_handle();
        let _ = std::thread::spawn(move || {
            let _guard = handle.lock().unwrap();
            panic!("poison test");
        })
        .join();
        let time = crate::FixedClock::new(Duration::from_millis(10), 1).advance(Duration::ZERO);
        assert!(ecs.run(time, true).is_err());
        assert_eq!(ecs.stats.failures, 1);
        assert_eq!(ecs.stats.fixed_runs, 0);
    }

    #[test]
    fn engine_runs_ecs_schedules_with_tick_resources() {
        let mut ecs = EcsRuntime::new(World::new());
        ecs.fixed.add("fixed", |world, commands| {
            let time = *world.resource::<FrameTime>().unwrap();
            commands.insert_resource(time.simulation_tick);
            Ok(())
        });
        ecs.frame.add("frame", |world, _| {
            assert_eq!(world.resource::<u64>(), Some(&2));
            Ok(())
        });
        let world = ecs.world_handle();
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(ecs);
        app.start().unwrap();
        app.tick(Duration::from_millis(25)).unwrap();
        assert_eq!(world.lock().unwrap().resource::<u64>(), Some(&2));
        assert_eq!(
            world.lock().unwrap().resource::<EcsRunStats>(),
            Some(&EcsRunStats { fixed_runs: 2, frame_runs: 1, commands_applied: 2, ..Default::default() })
        );
        app.shutdown();
    }

    #[test]
    fn profiling_publishes_latest_fixed_and_frame_timings() {
        let mut ecs = EcsRuntime::new(World::new());
        ecs.set_profiling(true);
        ecs.fixed.add("simulate", |_, _| Ok(()));
        ecs.frame.add("render", |_, _| Ok(()));
        let world = ecs.world_handle();
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(ecs);
        app.start().unwrap();
        app.tick(Duration::from_millis(25)).unwrap();
        let world = world.lock().unwrap();
        let profile = world.resource::<EcsProfiles>().unwrap();
        assert_eq!(profile.fixed_tick, Some(2));
        assert_eq!(profile.frame_tick, Some(2));
        assert_eq!(profile.fixed[0].system, "simulate");
        assert_eq!(profile.frame[0].system, "render");
    }

    #[test]
    fn failed_schedule_publishes_diagnostics() {
        let mut ecs = EcsRuntime::new(World::new());
        ecs.frame.add("prepare", |_, commands| {
            commands.insert_resource(42u32);
            commands.remove_resource::<u64>();
            Ok(())
        });
        ecs.frame.add("broken", |_, _| Err("failure".into()));
        let world = ecs.world_handle();
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(ecs);
        app.start().unwrap();
        assert!(app.tick(Duration::ZERO).is_err());
        let world = world.lock().unwrap();
        let stats = world.resource::<EcsRunStats>().unwrap();
        assert_eq!((stats.frame_runs, stats.failures, stats.commands_applied, stats.commands_skipped), (1, 1, 1, 1));
        assert_eq!(world.resource::<u32>(), Some(&42));
    }
}
