//! Coordinated sampling budgets for the forward renderer.
use crate::{OcclusionQuality, ReflectionQuality, VolumeQuality};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RenderQuality {
    Low,
    #[default]
    Balanced,
    High,
}

/// Current sampling settings, including individual overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderSampling {
    pub reflections: ReflectionQuality,
    pub occlusion: OcclusionQuality,
    pub fog: VolumeQuality,
    pub clouds: VolumeQuality,
}

impl Default for RenderSampling {
    fn default() -> Self {
        RenderQuality::default().into()
    }
}

impl From<RenderQuality> for RenderSampling {
    fn from(quality: RenderQuality) -> Self {
        let (reflections, occlusion, volume) = quality.budgets();
        Self { reflections, occlusion, fog: volume, clouds: volume }
    }
}

impl RenderQuality {
    /// Sampling budgets in reflection, occlusion, volume order.
    pub fn budgets(self) -> (ReflectionQuality, OcclusionQuality, VolumeQuality) {
        match self {
            Self::Low => (ReflectionQuality::Low, OcclusionQuality::Low, VolumeQuality::Low),
            Self::Balanced => (ReflectionQuality::High, OcclusionQuality::Medium, VolumeQuality::Medium),
            Self::High => (ReflectionQuality::High, OcclusionQuality::High, VolumeQuality::High),
        }
    }
}

/// Bounded rolling timing samples. Supply measurements for the same GPU
/// interval each time, such as opaque-through-tonemap.
pub struct TimingWindow {
    samples: std::collections::VecDeque<std::time::Duration>,
    scratch: Vec<std::time::Duration>,
    capacity: usize,
    minimum: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimingSummary {
    pub samples: usize,
    pub median: std::time::Duration,
    pub p95: std::time::Duration,
    pub maximum: std::time::Duration,
}

impl TimingWindow {
    pub fn new(capacity: usize, minimum: usize) -> Option<Self> {
        if !(1..=4096).contains(&capacity) || minimum == 0 || minimum > capacity {
            return None;
        }
        Some(Self {
            samples: std::collections::VecDeque::with_capacity(capacity),
            scratch: Vec::with_capacity(capacity),
            capacity,
            minimum,
        })
    }

    /// Missing and zero measurements are ignored.
    pub fn record(&mut self, sample: Option<std::time::Duration>) {
        let Some(sample) = sample.filter(|sample| !sample.is_zero()) else { return };
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    /// Nearest-rank percentiles, available after the configured minimum.
    pub fn summary(&mut self) -> Option<TimingSummary> {
        let count = self.samples.len();
        if count < self.minimum {
            return None;
        }
        self.scratch.clear();
        self.scratch.extend(self.samples.iter().copied());
        self.scratch.sort_unstable();
        Some(TimingSummary {
            samples: count,
            median: self.scratch[count.div_ceil(2) - 1],
            p95: self.scratch[(count * 95).div_ceil(100) - 1],
            maximum: self.scratch[count - 1],
        })
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.scratch.clear();
    }
}

/// Adjust sampling presets from measured frame times supplied by the caller.
/// Consecutive samples and a cooldown prevent frequent preset changes.
pub struct AdaptiveQuality {
    quality: RenderQuality,
    target: std::time::Duration,
    consecutive: u32,
    cooldown_frames: u32,
    cooldown: u32,
    slow: u32,
    fast: u32,
}

impl AdaptiveQuality {
    pub fn new(
        initial: RenderQuality,
        target: std::time::Duration,
        consecutive: u32,
        cooldown_frames: u32,
    ) -> Option<Self> {
        if target.is_zero() || consecutive == 0 {
            return None;
        }
        Some(Self { quality: initial, target, consecutive, cooldown_frames, cooldown: 0, slow: 0, fast: 0 })
    }

    pub fn quality(&self) -> RenderQuality {
        self.quality
    }

    /// Feed the p95 of a timing window to the controller. The caller should
    /// invoke this once per new measurement, after recording that sample.
    pub fn observe_window(&mut self, window: &mut TimingWindow) -> Option<RenderQuality> {
        self.observe(window.summary().map(|summary| summary.p95))
    }

    /// Return a new preset only when it changes. Missing measurements reset
    /// the sample streak. Feed one measurement per rendered frame.
    pub fn observe(&mut self, frame: Option<std::time::Duration>) -> Option<RenderQuality> {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            self.slow = 0;
            self.fast = 0;
            return None;
        }
        let Some(frame) = frame.filter(|t| !t.is_zero()) else {
            self.slow = 0;
            self.fast = 0;
            return None;
        };
        let ratio = frame.as_secs_f64() / self.target.as_secs_f64();
        self.slow = if ratio > 1.10 { self.slow.saturating_add(1) } else { 0 };
        self.fast = if ratio < 0.80 { self.fast.saturating_add(1) } else { 0 };
        let next = if self.slow >= self.consecutive {
            match self.quality {
                RenderQuality::High => RenderQuality::Balanced,
                _ => RenderQuality::Low,
            }
        } else if self.fast >= self.consecutive {
            match self.quality {
                RenderQuality::Low => RenderQuality::Balanced,
                _ => RenderQuality::High,
            }
        } else {
            return None;
        };
        self.slow = 0;
        self.fast = 0;
        if next == self.quality {
            return None;
        }
        self.quality = next;
        self.cooldown = self.cooldown_frames;
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_window_bounds_samples_and_feeds_quality() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        assert!(TimingWindow::new(2, 3).is_none());
        let mut window = TimingWindow::new(4, 2).unwrap();
        window.record(None);
        window.record(Some(Duration::ZERO));
        window.record(Some(ms(50)));
        assert!(window.summary().is_none());
        for value in [1, 2, 3, 4] {
            window.record(Some(ms(value)));
        }
        assert_eq!(window.summary(), Some(TimingSummary { samples: 4, median: ms(2), p95: ms(4), maximum: ms(4) }));
        let mut quality = AdaptiveQuality::new(RenderQuality::High, ms(2), 1, 0).unwrap();
        assert_eq!(quality.observe_window(&mut window), Some(RenderQuality::Balanced));
        window.clear();
        assert!(window.summary().is_none());
    }

    #[test]
    fn adaptive_quality_uses_streaks_and_cooldown() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        assert!(AdaptiveQuality::new(RenderQuality::High, Duration::ZERO, 2, 1).is_none());
        let mut quality = AdaptiveQuality::new(RenderQuality::High, ms(10), 2, 2).unwrap();
        assert_eq!(quality.observe(Some(ms(15))), None);
        assert_eq!(quality.observe(None), None);
        assert_eq!(quality.observe(Some(ms(15))), None);
        assert_eq!(quality.observe(Some(ms(15))), Some(RenderQuality::Balanced));
        assert_eq!(quality.quality(), RenderQuality::Balanced);
        assert_eq!(quality.observe(Some(ms(5))), None);
        assert_eq!(quality.observe(Some(ms(5))), None);
        assert_eq!(quality.observe(Some(ms(5))), None);
        assert_eq!(quality.observe(Some(ms(5))), Some(RenderQuality::High));
    }

    #[test]
    fn sampling_defaults_and_presets_match() {
        assert_eq!(RenderSampling::default(), RenderQuality::Balanced.into());
        for quality in [RenderQuality::Low, RenderQuality::Balanced, RenderQuality::High] {
            let sampling = RenderSampling::from(quality);
            let (reflections, occlusion, volume) = quality.budgets();
            assert_eq!(sampling.reflections, reflections);
            assert_eq!(sampling.occlusion, occlusion);
            assert_eq!(sampling.fog, volume);
            assert_eq!(sampling.clouds, volume);
        }
    }

    #[test]
    fn presets_match_renderer_defaults() {
        assert_eq!(
            RenderQuality::default().budgets(),
            (ReflectionQuality::High, OcclusionQuality::Medium, VolumeQuality::Medium)
        );
        assert_eq!(RenderQuality::Low.budgets(), (ReflectionQuality::Low, OcclusionQuality::Low, VolumeQuality::Low));
        assert_eq!(
            RenderQuality::High.budgets(),
            (ReflectionQuality::High, OcclusionQuality::High, VolumeQuality::High)
        );
    }
}
