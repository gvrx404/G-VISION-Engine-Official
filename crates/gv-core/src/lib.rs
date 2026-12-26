use std::time::Duration;

pub mod ecs_runtime;
pub mod rollback;
pub mod scene;
pub mod visual_script;
pub mod world_origin;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTime {
    pub frame_delta: Duration,
    pub fixed_delta: Duration,
    pub fixed_steps: u32,
    pub interpolation_alpha: f32,
    /// Simulation time discarded when the catch up limit is reached.
    pub dropped_time: Duration,
    /// EngineApp tick index, including the current fixed update. FixedClock alone leaves this zero.
    pub simulation_tick: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct FixedClock {
    fixed_delta: Duration,
    accumulator: Duration,
    max_steps: u32,
}

/// Timing checkpoint for a fixed-step simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedClockState {
    pub fixed_delta: Duration,
    pub accumulator: Duration,
    pub max_steps: u32,
}

impl FixedClock {
    pub fn state(&self) -> FixedClockState {
        FixedClockState { fixed_delta: self.fixed_delta, accumulator: self.accumulator, max_steps: self.max_steps }
    }

    /// Restore fractional time for a clock with the same configuration.
    pub fn restore(&mut self, state: FixedClockState) -> Result<(), EngineError> {
        if state.fixed_delta != self.fixed_delta
            || state.max_steps != self.max_steps
            || state.accumulator >= self.fixed_delta
        {
            return Err(EngineError::Configuration("Incompatible fixed clock checkpoint".into()));
        }
        self.accumulator = state.accumulator;
        Ok(())
    }

    pub fn new(fixed_delta: Duration, max_steps: u32) -> Self {
        assert!(fixed_delta > Duration::ZERO);
        assert!(max_steps > 0);
        Self { fixed_delta, accumulator: Duration::ZERO, max_steps }
    }

    /// Construct a clock from runtime configuration without panicking.
    pub fn try_new(fixed_delta: Duration, max_steps: u32) -> Result<Self, EngineError> {
        if fixed_delta.is_zero() || max_steps == 0 {
            return Err(EngineError::Configuration("Fixed delta and step limit must be positive".into()));
        }
        Ok(Self { fixed_delta, accumulator: Duration::ZERO, max_steps })
    }

    /// Update the catch-up limit without discarding fractional simulation time.
    pub fn set_max_steps(&mut self, max_steps: u32) -> Result<(), EngineError> {
        if max_steps == 0 {
            return Err(EngineError::Configuration("Fixed step limit must be positive".into()));
        }
        self.max_steps = max_steps;
        Ok(())
    }

    pub fn advance(&mut self, frame_delta: Duration) -> FrameTime {
        // Bound catch-up work after suspend and keep only the fractional tick beyond the cap.
        let tick_ns = self.fixed_delta.as_nanos();
        let elapsed_ns = self.accumulator.as_nanos() + frame_delta.as_nanos();
        let fixed_steps = (elapsed_ns / tick_ns).min(u128::from(self.max_steps)) as u32;
        let remainder = elapsed_ns % tick_ns;
        let dropped_ns = elapsed_ns - remainder - u128::from(fixed_steps) * tick_ns;
        self.accumulator = Duration::new((remainder / 1_000_000_000) as u64, (remainder % 1_000_000_000) as u32);
        FrameTime {
            frame_delta,
            fixed_delta: self.fixed_delta,
            fixed_steps,
            // Rounding to f32 can otherwise produce 1.0 just before the next tick.
            interpolation_alpha: ((remainder as f64 / tick_ns as f64) as f32).min(f32::from_bits(1.0f32.to_bits() - 1)),
            dropped_time: if dropped_ns > Duration::MAX.as_nanos() {
                Duration::MAX
            } else {
                Duration::new((dropped_ns / 1_000_000_000) as u64, (dropped_ns % 1_000_000_000) as u32)
            },
            simulation_tick: 0,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("configuration error: {0}")]
    Configuration(String),
    #[error("subsystem error: {0}")]
    Subsystem(String),
    #[error("plugin {name} failed during {stage}: {source}")]
    Plugin {
        name: &'static str,
        stage: &'static str,
        #[source]
        source: Box<EngineError>,
    },
}

fn plugin_error(name: &'static str, stage: &'static str, source: EngineError) -> EngineError {
    EngineError::Plugin { name, stage, source: Box::new(source) }
}

pub trait Plugin: Send {
    fn name(&self) -> &'static str;
    fn dependencies(&self) -> &'static [&'static str] {
        &[]
    }
    fn on_start(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    fn on_fixed_update(&mut self, _time: FrameTime) -> Result<(), EngineError> {
        Ok(())
    }
    fn on_frame(&mut self, _time: FrameTime) -> Result<(), EngineError> {
        Ok(())
    }
    fn on_shutdown(&mut self) {}
}

/// Timing and work completed by the most recent engine frame.
#[derive(Debug, Default, Clone, Copy)]
pub struct EngineFrameMetrics {
    pub fixed_completed: u32,
    pub dropped_time: Duration,
    pub fixed_cpu: Option<Duration>,
    pub frame_cpu: Option<Duration>,
    pub failed: bool,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct EngineMetrics {
    pub frames: u64,
    pub fixed_steps: u64,
    pub failures: u64,
    pub dropped_time: Duration,
    pub last_frame: Option<EngineFrameMetrics>,
}

/// Bounded recent frame diagnostics. CPU percentiles include only frames
/// with both fixed and frame profiling enabled and completed.
pub struct FrameMetricsWindow {
    frames: std::collections::VecDeque<EngineFrameMetrics>,
    scratch: Vec<Duration>,
    capacity: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FrameMetricsSummary {
    pub frames: usize,
    pub profiled_frames: usize,
    pub failed_frames: usize,
    pub dropped_time: Duration,
    pub cpu_median: Option<Duration>,
    pub cpu_p95: Option<Duration>,
}

impl FrameMetricsWindow {
    pub fn new(capacity: usize) -> Result<Self, EngineError> {
        if !(1..=4096).contains(&capacity) {
            return Err(EngineError::Configuration("Metrics window must contain 1 to 4096 frames".into()));
        }
        Ok(Self {
            frames: std::collections::VecDeque::with_capacity(capacity),
            scratch: Vec::with_capacity(capacity),
            capacity,
        })
    }

    pub fn record(&mut self, frame: EngineFrameMetrics) {
        if self.frames.len() == self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    pub fn summary(&mut self) -> FrameMetricsSummary {
        self.scratch.clear();
        let mut summary = FrameMetricsSummary { frames: self.frames.len(), ..Default::default() };
        for frame in &self.frames {
            summary.failed_frames += usize::from(frame.failed);
            summary.dropped_time = summary.dropped_time.saturating_add(frame.dropped_time);
            if !frame.failed {
                if let (Some(fixed), Some(frame)) = (frame.fixed_cpu, frame.frame_cpu) {
                    self.scratch.push(fixed.saturating_add(frame));
                }
            }
        }
        self.scratch.sort_unstable();
        let n = self.scratch.len();
        summary.profiled_frames = n;
        if n > 0 {
            summary.cpu_median = Some(self.scratch[n.div_ceil(2) - 1]);
            summary.cpu_p95 = Some(self.scratch[(n * 95).div_ceil(100) - 1]);
        }
        summary
    }
}

/// CPU time spent in one plugin during the latest profiled frame.
#[derive(Debug, Clone, Copy)]
pub struct PluginFrameProfile {
    pub plugin: &'static str,
    pub fixed_calls: u32,
    pub fixed_cpu: Duration,
    pub frame_cpu: Duration,
    pub frame_called: bool,
    pub failed: bool,
}

pub struct EngineApp {
    clock: FixedClock,
    plugins: Vec<Box<dyn Plugin>>,
    started: usize,
    running: bool,
    simulation_tick: u64,
    metrics: EngineMetrics,
    profiling: bool,
    plugin_profiles: Vec<PluginFrameProfile>,
    metrics_window: Option<FrameMetricsWindow>,
}

/// Engine timing only. Restore matching simulation and plugin state separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineTimingState {
    pub clock: FixedClockState,
    pub simulation_tick: u64,
}

impl EngineTimingState {
    fn valid(self) -> bool {
        self.clock.fixed_delta > Duration::ZERO
            && self.clock.max_steps > 0
            && self.clock.accumulator < self.clock.fixed_delta
    }

    /// Encode timing as a versioned little-endian replay checkpoint.
    pub fn to_bytes(self) -> Result<[u8; 40], EngineError> {
        if !self.valid() {
            return Err(EngineError::Configuration("Invalid engine timing checkpoint".into()));
        }
        let mut bytes = [0; 40];
        bytes[..4].copy_from_slice(b"GVT1");
        for (offset, duration) in [(4, self.clock.fixed_delta), (16, self.clock.accumulator)] {
            bytes[offset..offset + 8].copy_from_slice(&duration.as_secs().to_le_bytes());
            bytes[offset + 8..offset + 12].copy_from_slice(&duration.subsec_nanos().to_le_bytes());
        }
        bytes[28..32].copy_from_slice(&self.clock.max_steps.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.simulation_tick.to_le_bytes());
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, EngineError> {
        let invalid = || EngineError::Configuration("Invalid engine timing checkpoint".into());
        if bytes.len() != 40 || &bytes[..4] != b"GVT1" {
            return Err(invalid());
        }
        let duration = |offset: usize| -> Result<Duration, EngineError> {
            let secs = u64::from_le_bytes(bytes[offset..offset + 8].try_into().map_err(|_| invalid())?);
            let nanos = u32::from_le_bytes(bytes[offset + 8..offset + 12].try_into().map_err(|_| invalid())?);
            if nanos >= 1_000_000_000 {
                return Err(invalid());
            }
            Ok(Duration::new(secs, nanos))
        };
        let state = Self {
            clock: FixedClockState {
                fixed_delta: duration(4)?,
                accumulator: duration(16)?,
                max_steps: u32::from_le_bytes(bytes[28..32].try_into().map_err(|_| invalid())?),
            },
            simulation_tick: u64::from_le_bytes(bytes[32..40].try_into().map_err(|_| invalid())?),
        };
        if !state.valid() {
            return Err(invalid());
        }
        Ok(state)
    }
}

impl EngineApp {
    /// Enable CPU timing for fixed and frame callbacks.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
        if !enabled {
            self.plugin_profiles.clear();
        }
    }

    /// Configure recent frame history. None disables collection. Invalid
    /// capacities preserve the previous window.
    pub fn set_metrics_window(&mut self, capacity: Option<usize>) -> Result<(), EngineError> {
        self.metrics_window = capacity.map(FrameMetricsWindow::new).transpose()?;
        Ok(())
    }

    pub fn metrics_summary(&mut self) -> Option<FrameMetricsSummary> {
        self.metrics_window.as_mut().map(FrameMetricsWindow::summary)
    }

    fn record_frame_metrics(&mut self, frame: EngineFrameMetrics) {
        self.metrics.last_frame = Some(frame);
        if let Some(window) = &mut self.metrics_window {
            window.record(frame);
        }
    }

    /// Latest plugin timings. Empty when profiling is disabled.
    pub fn plugin_profiles(&self) -> &[PluginFrameProfile] {
        &self.plugin_profiles
    }

    pub fn metrics(&self) -> EngineMetrics {
        self.metrics
    }

    pub fn timing_state(&self) -> EngineTimingState {
        EngineTimingState { clock: self.clock.state(), simulation_tick: self.simulation_tick }
    }

    /// Restore timing after the caller has restored the corresponding world
    /// and plugin state. Incompatible checkpoints leave timing unchanged.
    pub fn restore_timing(&mut self, state: EngineTimingState) -> Result<(), EngineError> {
        self.clock.restore(state.clock)?;
        self.simulation_tick = state.simulation_tick;
        Ok(())
    }
    pub fn new(fixed_delta: Duration) -> Self {
        Self {
            clock: FixedClock::new(fixed_delta, 8),
            plugins: Vec::new(),
            started: 0,
            running: false,
            simulation_tick: 0,
            metrics: EngineMetrics::default(),
            profiling: false,
            plugin_profiles: Vec::new(),
            metrics_window: None,
        }
    }

    /// Configure the maximum fixed updates performed per rendered frame.
    pub fn with_max_steps(fixed_delta: Duration, max_steps: u32) -> Result<Self, EngineError> {
        Ok(Self {
            clock: FixedClock::try_new(fixed_delta, max_steps)?,
            plugins: Vec::new(),
            started: 0,
            running: false,
            simulation_tick: 0,
            metrics: EngineMetrics::default(),
            profiling: false,
            plugin_profiles: Vec::new(),
            metrics_window: None,
        })
    }

    /// Adjust the catch-up budget between frames. Existing timing checkpoints
    /// with a different limit will require the original configuration to restore.
    pub fn set_max_fixed_steps(&mut self, max_steps: u32) -> Result<(), EngineError> {
        self.clock.set_max_steps(max_steps)
    }

    pub fn add_plugin<P: Plugin + 'static>(&mut self, plugin: P) {
        self.plugins.push(Box::new(plugin));
    }

    pub fn start(&mut self) -> Result<(), EngineError> {
        use std::collections::HashSet;
        let mut names = HashSet::new();
        for plugin in &self.plugins {
            if !names.insert(plugin.name()) {
                return Err(EngineError::Configuration(format!("duplicate plugin {}", plugin.name())));
            }
        }
        for plugin in &self.plugins {
            for dependency in plugin.dependencies() {
                if !names.contains(dependency) {
                    return Err(EngineError::Configuration(format!(
                        "plugin {} requires missing plugin {}",
                        plugin.name(),
                        dependency
                    )));
                }
            }
        }
        let mut ready: HashSet<_> = self.plugins[..self.started].iter().map(|p| p.name()).collect();
        let mut remaining: Vec<_> = (self.started..self.plugins.len()).collect();
        let mut order = Vec::with_capacity(remaining.len());
        while !remaining.is_empty() {
            let Some(index) =
                remaining.iter().position(|&i| self.plugins[i].dependencies().iter().all(|d| ready.contains(d)))
            else {
                let blocked: Vec<_> = remaining.iter().map(|&i| self.plugins[i].name()).collect();
                return Err(EngineError::Configuration(format!(
                    "cyclic plugin dependencies block {}",
                    blocked.join(", ")
                )));
            };
            let plugin = remaining.remove(index);
            ready.insert(self.plugins[plugin].name());
            order.push(plugin - self.started);
        }
        let mut pending: Vec<_> = self.plugins.drain(self.started..).map(Some).collect();
        self.plugins.extend(order.into_iter().map(|i| pending[i].take().unwrap()));
        while self.started < self.plugins.len() {
            let plugin = &mut self.plugins[self.started];
            let name = plugin.name();
            if let Err(error) = plugin.on_start() {
                self.shutdown();
                return Err(plugin_error(name, "startup", error));
            }
            self.started += 1;
        }
        self.running = true;
        Ok(())
    }

    pub fn tick(&mut self, frame_delta: Duration) -> Result<FrameTime, EngineError> {
        self.tick_with_fixed(frame_delta, |_| Ok(()))
    }

    /// Run a caller-owned fixed update after fixed plugins and before frame
    /// plugins. This allows thread-local subsystems to share the engine clock.
    pub fn tick_with_fixed(
        &mut self,
        frame_delta: Duration,
        mut fixed: impl FnMut(FrameTime) -> Result<(), EngineError>,
    ) -> Result<FrameTime, EngineError> {
        if !self.running || self.started != self.plugins.len() {
            return Err(EngineError::Subsystem("engine plugins have not been started".into()));
        }
        let mut time = self.clock.advance(frame_delta);
        self.metrics.frames = self.metrics.frames.saturating_add(1);
        self.metrics.dropped_time = self.metrics.dropped_time.saturating_add(time.dropped_time);
        let mut frame_metrics = EngineFrameMetrics { dropped_time: time.dropped_time, ..Default::default() };
        let fixed_start = self.profiling.then(std::time::Instant::now);
        self.plugin_profiles.clear();
        if self.profiling {
            self.plugin_profiles.extend(self.plugins.iter().map(|plugin| PluginFrameProfile {
                plugin: plugin.name(),
                fixed_calls: 0,
                fixed_cpu: Duration::ZERO,
                frame_cpu: Duration::ZERO,
                frame_called: false,
                failed: false,
            }));
        }
        if self.simulation_tick.checked_add(u64::from(time.fixed_steps)).is_none() {
            frame_metrics.failed = true;
            self.metrics.failures = self.metrics.failures.saturating_add(1);
            self.record_frame_metrics(frame_metrics);
            self.shutdown();
            return Err(EngineError::Subsystem("Simulation tick counter exhausted".into()));
        }
        for _ in 0..time.fixed_steps {
            time.simulation_tick = self.simulation_tick + 1;
            let result = self
                .plugins
                .iter_mut()
                .enumerate()
                .try_for_each(|(index, plugin)| {
                    let name = plugin.name();
                    let start = self.profiling.then(std::time::Instant::now);
                    let result =
                        plugin.on_fixed_update(time).map_err(|error| plugin_error(name, "fixed update", error));
                    if let Some(start) = start {
                        let profile = &mut self.plugin_profiles[index];
                        profile.fixed_calls += 1;
                        profile.failed = result.is_err();
                        profile.fixed_cpu = profile.fixed_cpu.saturating_add(start.elapsed());
                    }
                    result
                })
                .and_then(|()| fixed(time));
            if let Err(error) = result {
                frame_metrics.fixed_cpu = fixed_start.map(|start| start.elapsed());
                frame_metrics.failed = true;
                self.metrics.failures = self.metrics.failures.saturating_add(1);
                self.record_frame_metrics(frame_metrics);
                self.shutdown();
                return Err(error);
            }
            self.simulation_tick = time.simulation_tick;
            frame_metrics.fixed_completed += 1;
            self.metrics.fixed_steps = self.metrics.fixed_steps.saturating_add(1);
        }
        frame_metrics.fixed_cpu = fixed_start.map(|start| start.elapsed());
        let frame_start = self.profiling.then(std::time::Instant::now);
        time.simulation_tick = self.simulation_tick;
        let result = self.plugins.iter_mut().enumerate().try_for_each(|(index, plugin)| {
            let name = plugin.name();
            let start = self.profiling.then(std::time::Instant::now);
            let result = plugin.on_frame(time).map_err(|error| plugin_error(name, "frame update", error));
            if let Some(start) = start {
                let profile = &mut self.plugin_profiles[index];
                profile.frame_called = true;
                profile.failed = result.is_err();
                profile.frame_cpu = start.elapsed();
            }
            result
        });
        frame_metrics.frame_cpu = frame_start.map(|start| start.elapsed());
        frame_metrics.failed = result.is_err();
        if frame_metrics.failed {
            self.metrics.failures = self.metrics.failures.saturating_add(1);
        }
        self.record_frame_metrics(frame_metrics);
        if let Err(error) = result {
            self.shutdown();
            return Err(error);
        }
        Ok(time)
    }

    pub fn shutdown(&mut self) {
        for plugin in self.plugins[..self.started].iter_mut().rev() {
            plugin.on_shutdown();
        }
        self.started = 0;
        self.running = false;
        self.clock.accumulator = Duration::ZERO;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn metrics_window_bounds_history_and_excludes_failed_cpu_samples() {
        let ms = Duration::from_millis;
        let mut window = FrameMetricsWindow::new(3).unwrap();
        window.record(EngineFrameMetrics { fixed_cpu: Some(ms(100)), frame_cpu: Some(ms(100)), ..Default::default() });
        window.record(EngineFrameMetrics {
            fixed_cpu: Some(ms(1)),
            frame_cpu: Some(ms(2)),
            dropped_time: ms(5),
            ..Default::default()
        });
        window.record(EngineFrameMetrics { failed: true, fixed_cpu: Some(ms(50)), ..Default::default() });
        window.record(EngineFrameMetrics { fixed_cpu: Some(ms(2)), frame_cpu: Some(ms(3)), ..Default::default() });
        assert_eq!(
            window.summary(),
            FrameMetricsSummary {
                frames: 3,
                profiled_frames: 2,
                failed_frames: 1,
                dropped_time: ms(5),
                cpu_median: Some(ms(3)),
                cpu_p95: Some(ms(5)),
            }
        );
        let mut app = EngineApp::new(ms(10));
        app.set_metrics_window(Some(2)).unwrap();
        assert!(app.set_metrics_window(Some(0)).is_err());
        app.start().unwrap();
        app.tick(ms(10)).unwrap();
        assert_eq!(app.metrics_summary().unwrap().frames, 1);
        app.set_metrics_window(None).unwrap();
        assert!(app.metrics_summary().is_none());
    }

    #[test]
    fn runtime_clock_configuration_rejects_zero_limits() {
        assert!(FixedClock::try_new(Duration::ZERO, 1).is_err());
        assert!(FixedClock::try_new(Duration::from_millis(10), 0).is_err());
        assert!(EngineApp::with_max_steps(Duration::ZERO, 1).is_err());
        let clock = FixedClock::try_new(Duration::from_millis(10), 3).unwrap();
        assert_eq!(clock.state().max_steps, 3);
    }

    #[test]
    fn changing_catchup_budget_preserves_fractional_time() {
        let mut clock = FixedClock::new(Duration::from_millis(10), 1);
        clock.advance(Duration::from_millis(7));
        let before = clock.state();
        assert!(clock.set_max_steps(0).is_err());
        assert_eq!(clock.state(), before);
        clock.set_max_steps(3).unwrap();
        let frame = clock.advance(Duration::from_millis(28));
        assert_eq!(frame.fixed_steps, 3);
        assert_eq!(frame.dropped_time, Duration::ZERO);
        assert_eq!(clock.state().accumulator, Duration::from_millis(5));
        clock.set_max_steps(1).unwrap();
        let frame = clock.advance(Duration::from_millis(30));
        assert_eq!(frame.fixed_steps, 1);
        assert_eq!(frame.dropped_time, Duration::from_millis(20));
    }

    #[test]
    fn extreme_frame_preserves_fraction_beyond_duration_max() {
        let mut clock = super::FixedClock::new(std::time::Duration::MAX, 1);
        let mut state = clock.state();
        state.accumulator = std::time::Duration::from_secs(1);
        clock.restore(state).unwrap();
        let frame = clock.advance(std::time::Duration::MAX);
        assert_eq!(frame.fixed_steps, 1);
        assert_eq!(clock.state().accumulator, std::time::Duration::from_secs(1));
        assert_eq!(frame.dropped_time, std::time::Duration::ZERO);
    }

    use super::*;

    #[test]
    fn plugin_profiles_identify_failed_and_skipped_callbacks() {
        struct Failing;
        impl Plugin for Failing {
            fn name(&self) -> &'static str {
                "failing"
            }
            fn on_fixed_update(&mut self, _: FrameTime) -> Result<(), EngineError> {
                Err(EngineError::Subsystem("failed".into()))
            }
        }
        struct Skipped;
        impl Plugin for Skipped {
            fn name(&self) -> &'static str {
                "skipped"
            }
        }
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(Failing);
        app.add_plugin(Skipped);
        app.set_profiling(true);
        app.start().unwrap();
        assert!(app.tick(Duration::from_millis(10)).is_err());
        let profiles = app.plugin_profiles();
        assert!(profiles[0].failed);
        assert_eq!(profiles[0].fixed_calls, 1);
        assert!(!profiles[0].frame_called);
        assert_eq!(profiles[1].fixed_calls, 0);
        assert!(!profiles[1].frame_called);
    }

    #[test]
    fn plugin_profiles_follow_fixed_steps_and_profiling_toggle() {
        struct TestPlugin;
        impl Plugin for TestPlugin {
            fn name(&self) -> &'static str {
                "test"
            }
        }
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(TestPlugin);
        app.set_profiling(true);
        app.start().unwrap();
        app.tick(Duration::from_millis(25)).unwrap();
        assert_eq!(app.plugin_profiles()[0].plugin, "test");
        assert_eq!(app.plugin_profiles()[0].fixed_calls, 2);
        assert!(app.plugin_profiles()[0].frame_called);
        assert!(!app.plugin_profiles()[0].failed);
        app.set_profiling(false);
        assert!(app.plugin_profiles().is_empty());
        app.tick(Duration::from_millis(5)).unwrap();
        assert!(app.plugin_profiles().is_empty());
    }

    #[test]
    fn metrics_track_completed_steps_and_failures() {
        let mut app = EngineApp::with_max_steps(Duration::from_millis(10), 2).unwrap();
        app.set_profiling(true);
        app.start().unwrap();
        app.tick(Duration::from_millis(55)).unwrap();
        let metrics = app.metrics();
        assert_eq!((metrics.frames, metrics.fixed_steps, metrics.failures), (1, 2, 0));
        assert_eq!(metrics.dropped_time, Duration::from_millis(30));
        assert!(metrics.last_frame.unwrap().fixed_cpu.is_some());
        assert!(app
            .tick_with_fixed(Duration::from_millis(20), |_| Err(EngineError::Subsystem("failed".into())))
            .is_err());
        let metrics = app.metrics();
        assert_eq!((metrics.frames, metrics.fixed_steps, metrics.failures), (2, 2, 1));
        assert!(metrics.last_frame.unwrap().failed);
    }

    #[test]
    fn configurable_catchup_limit_reports_dropped_time() {
        assert!(EngineApp::with_max_steps(Duration::ZERO, 1).is_err());
        assert!(EngineApp::with_max_steps(Duration::from_millis(10), 0).is_err());
        let mut app = EngineApp::with_max_steps(Duration::from_millis(10), 2).unwrap();
        app.start().unwrap();
        let frame = app.tick(Duration::from_millis(55)).unwrap();
        assert_eq!(frame.fixed_steps, 2);
        assert_eq!(frame.dropped_time, Duration::from_millis(30));
        assert_eq!(frame.interpolation_alpha, 0.5);
        assert_eq!(frame.simulation_tick, 2);
    }

    #[test]
    fn exhausted_tick_counter_stops_before_running_fixed_updates() {
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.start().unwrap();
        let mut state = app.timing_state();
        state.simulation_tick = u64::MAX - 1;
        app.restore_timing(state).unwrap();
        let mut calls = 0;
        let result = app.tick_with_fixed(Duration::from_millis(20), |_| {
            calls += 1;
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(calls, 0);
        assert!(!app.running);
        assert_eq!(app.timing_state().simulation_tick, u64::MAX - 1);
    }

    #[test]
    fn engine_timing_restore_repeats_tick_indices() {
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.start().unwrap();
        app.tick(Duration::from_millis(17)).unwrap();
        let checkpoint = app.timing_state();
        let bytes = checkpoint.to_bytes().unwrap();
        assert_eq!(EngineTimingState::from_bytes(&bytes).unwrap(), checkpoint);
        assert!(EngineTimingState::from_bytes(&bytes[..39]).is_err());
        let mut corrupt = bytes;
        corrupt[12..16].copy_from_slice(&1_000_000_000u32.to_le_bytes());
        assert!(EngineTimingState::from_bytes(&corrupt).is_err());
        let mut first = Vec::new();
        let frame = app
            .tick_with_fixed(Duration::from_millis(25), |time| {
                first.push(time.simulation_tick);
                Ok(())
            })
            .unwrap();
        app.restore_timing(checkpoint).unwrap();
        let mut replayed = Vec::new();
        let replay_frame = app
            .tick_with_fixed(Duration::from_millis(25), |time| {
                replayed.push(time.simulation_tick);
                Ok(())
            })
            .unwrap();
        assert_eq!(first, replayed);
        assert_eq!(frame, replay_frame);
        let previous = app.timing_state();
        assert!(app
            .restore_timing(EngineTimingState {
                clock: FixedClockState { max_steps: 0, ..checkpoint.clock },
                ..checkpoint
            })
            .is_err());
        assert_eq!(app.timing_state(), previous);
    }

    #[test]
    fn fixed_clock_checkpoint_replays_fractional_time() {
        let mut clock = FixedClock::new(Duration::from_millis(10), 3);
        clock.advance(Duration::from_millis(7));
        let checkpoint = clock.state();
        let frame = clock.advance(Duration::from_millis(46));
        clock.restore(checkpoint).unwrap();
        assert_eq!(clock.advance(Duration::from_millis(46)), frame);
        let previous = clock.state();
        assert!(clock.restore(FixedClockState { accumulator: Duration::from_millis(10), ..checkpoint }).is_err());
        assert!(clock.restore(FixedClockState { max_steps: 4, ..checkpoint }).is_err());
        assert_eq!(clock.state(), previous);
    }

    #[test]
    fn interpolation_stays_below_one_until_the_next_tick() {
        let mut clock = FixedClock::new(Duration::from_secs(1), 4);
        let frame = clock.advance(Duration::from_nanos(999_999_999));
        assert_eq!(frame.fixed_steps, 0);
        assert!((0. ..1.).contains(&frame.interpolation_alpha));
        let next = clock.advance(Duration::from_nanos(1));
        assert_eq!(next.fixed_steps, 1);
        assert_eq!(next.interpolation_alpha, 0.);
    }

    #[test]
    fn caller_fixed_updates_follow_clock_and_stop_on_error() {
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.start().unwrap();
        let mut ticks = Vec::new();
        let frame = app
            .tick_with_fixed(Duration::from_millis(25), |time| {
                ticks.push(time.simulation_tick);
                Ok(())
            })
            .unwrap();
        assert_eq!(ticks, [1, 2]);
        assert_eq!(frame.fixed_steps, 2);
        assert!(app
            .tick_with_fixed(Duration::from_millis(5), |_| { Err(EngineError::Subsystem("simulation failed".into())) })
            .is_err());
        assert!(app.tick(Duration::ZERO).is_err());
    }

    struct TickRecorder(std::sync::Arc<std::sync::Mutex<Vec<u64>>>);
    impl Plugin for TickRecorder {
        fn name(&self) -> &'static str {
            "ticks"
        }
        fn on_fixed_update(&mut self, time: FrameTime) -> Result<(), EngineError> {
            self.0.lock().unwrap().push(time.simulation_tick);
            Ok(())
        }
    }

    struct DependentPlugin {
        name: &'static str,
        dependencies: &'static [&'static str],
        log: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    }
    impl Plugin for DependentPlugin {
        fn name(&self) -> &'static str {
            self.name
        }
        fn dependencies(&self) -> &'static [&'static str] {
            self.dependencies
        }
        fn on_start(&mut self) -> Result<(), EngineError> {
            self.log.lock().unwrap().push(self.name);
            Ok(())
        }
    }

    #[test]
    fn plugins_start_in_dependency_order_and_reject_cycles() {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(DependentPlugin { name: "render", dependencies: &["world"], log: log.clone() });
        app.add_plugin(DependentPlugin { name: "world", dependencies: &[], log: log.clone() });
        app.start().unwrap();
        assert_eq!(*log.lock().unwrap(), ["world", "render"]);
        app.shutdown();
        let mut cyclic = EngineApp::new(Duration::from_millis(10));
        cyclic.add_plugin(DependentPlugin { name: "a", dependencies: &["b"], log: log.clone() });
        cyclic.add_plugin(DependentPlugin { name: "b", dependencies: &["a"], log });
        assert!(cyclic.start().is_err());
    }

    #[test]
    fn missing_plugin_error_names_both_plugins() {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(DependentPlugin { name: "render", dependencies: &["world"], log });
        let error = app.start().unwrap_err().to_string();
        assert!(error.contains("render") && error.contains("world"));
    }

    struct FailingUpdate;
    impl Plugin for FailingUpdate {
        fn name(&self) -> &'static str {
            "failure"
        }
        fn on_fixed_update(&mut self, _: FrameTime) -> Result<(), EngineError> {
            Err(EngineError::Subsystem("update failed".into()))
        }
    }

    #[test]
    fn failed_update_stops_engine_until_restart() {
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(FailingUpdate);
        app.start().unwrap();
        let error = app.tick(Duration::from_millis(15)).unwrap_err().to_string();
        assert!(error.contains("failure") && error.contains("fixed update") && error.contains("update failed"));
        assert!(app.tick(Duration::ZERO).is_err());
        app.start().unwrap();
        assert_eq!(app.tick(Duration::from_millis(5)).unwrap().fixed_steps, 0);
        app.shutdown();
    }

    #[test]
    fn fixed_updates_receive_distinct_tick_indices() {
        let ticks = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut app = EngineApp::new(Duration::from_millis(10));
        app.add_plugin(TickRecorder(ticks.clone()));
        app.start().unwrap();
        assert_eq!(app.tick(Duration::from_millis(25)).unwrap().simulation_tick, 2);
        assert_eq!(app.tick(Duration::from_millis(5)).unwrap().simulation_tick, 3);
        assert_eq!(*ticks.lock().unwrap(), [1, 2, 3]);
        app.shutdown();
    }

    struct LifecyclePlugin {
        name: &'static str,
        fail: bool,
        log: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl Plugin for LifecyclePlugin {
        fn name(&self) -> &'static str {
            self.name
        }
        fn on_start(&mut self) -> Result<(), EngineError> {
            self.log.lock().unwrap().push(self.name);
            if self.fail {
                Err(EngineError::Subsystem("startup failed".into()))
            } else {
                Ok(())
            }
        }
        fn on_shutdown(&mut self) {
            self.log.lock().unwrap().push(self.name);
        }
    }

    #[test]
    fn failed_start_unwinds_started_plugins_in_reverse() {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut app = EngineApp::new(Duration::from_millis(10));
        for (name, fail) in [("a", false), ("b", false), ("c", true)] {
            app.add_plugin(LifecyclePlugin { name, fail, log: log.clone() });
        }
        assert!(app.start().is_err());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "b", "a"]);
        assert!(app.tick(Duration::ZERO).is_err());
        app.shutdown();
        assert_eq!(log.lock().unwrap().len(), 5);
    }
    #[test]
    fn stall_does_not_spiral() {
        let mut clock = FixedClock::new(Duration::from_millis(10), 3);
        let t = clock.advance(Duration::from_millis(1005));
        assert_eq!((t.fixed_steps, t.interpolation_alpha), (3, 0.5));
        assert_eq!(t.dropped_time, Duration::from_millis(970));
        assert_eq!(clock.advance(Duration::from_millis(5)).fixed_steps, 1);
    }

    #[test]
    fn huge_stall_remains_bounded() {
        let mut clock = FixedClock::new(Duration::from_nanos(3), u32::MAX);
        let frame = clock.advance(Duration::MAX);
        assert_eq!(frame.fixed_steps, u32::MAX);
        assert!((0.0..=1.0).contains(&frame.interpolation_alpha));
    }
    #[test]
    fn accumulator_produces_fixed_steps_and_alpha() {
        let mut clock = FixedClock::new(Duration::from_millis(10), 8);
        let t = clock.advance(Duration::from_millis(25));
        assert_eq!(t.fixed_steps, 2);
        assert!((t.interpolation_alpha - 0.5).abs() < f32::EPSILON);
    }
}
