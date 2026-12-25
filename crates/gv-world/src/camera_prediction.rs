//! Bounded camera motion prediction for partition prefetch.
use glam::DVec2;

fn length(v: DVec2) -> f64 {
    v.x.hypot(v.y)
}

#[derive(Debug, Clone, Copy)]
pub struct PredictionConfig {
    pub horizon_seconds: f64,
    pub max_distance: f64,
    pub teleport_distance: f64,
    pub smoothing_seconds: f64,
    pub max_sample_seconds: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionPrediction {
    Initial,
    Discontinuity,
    Tracking(DVec2),
}

#[derive(Debug, Clone, Copy)]
pub struct CameraSample {
    pub seconds: f64,
    pub position: DVec2,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PredictionError {
    pub evaluated: usize,
    pub skipped: usize,
    pub mean: f64,
    pub p95: f64,
    pub maximum: f64,
}

/// Replay timestamped camera samples and compare forecasts with interpolated
/// future positions. Forecasts crossing a discontinuity are excluded.
pub fn evaluate_prediction(config: PredictionConfig, samples: &[CameraSample]) -> Option<PredictionError> {
    let mut predictor = CameraPredictor::new(config)?;
    if samples.iter().any(|s| !s.seconds.is_finite() || !s.position.is_finite())
        || samples.windows(2).any(|w| w[1].seconds <= w[0].seconds)
    {
        return None;
    }
    let mut forecasts = Vec::new();
    forecasts.try_reserve_exact(samples.len()).ok()?;
    let mut segments = Vec::new();
    segments.try_reserve_exact(samples.len()).ok()?;
    let mut segment = 0usize;
    for (i, sample) in samples.iter().enumerate() {
        let dt = if i == 0 { 1. } else { sample.seconds - samples[i - 1].seconds };
        match predictor.sample(sample.position, dt)? {
            MotionPrediction::Tracking(position) => {
                forecasts.push((i, sample.seconds + config.horizon_seconds, position))
            }
            MotionPrediction::Discontinuity => segment += 1,
            MotionPrediction::Initial => (),
        }
        segments.push(segment);
    }
    let mut errors = Vec::new();
    errors.try_reserve_exact(forecasts.len()).ok()?;
    let mut skipped = 0;
    for (i, target, predicted) in forecasts {
        let next = samples.partition_point(|s| s.seconds < target);
        if !target.is_finite() || next == 0 || next >= samples.len() || segments[next] != segments[i] {
            skipped += 1;
            continue;
        }
        let a = samples[next - 1];
        let b = samples[next];
        let actual = a.position.lerp(b.position, (target - a.seconds) / (b.seconds - a.seconds));
        let error = length(actual - predicted);
        if !error.is_finite() {
            return None;
        }
        errors.push(error);
    }
    errors.sort_by(f64::total_cmp);
    let evaluated = errors.len();
    let mean = errors.iter().enumerate().fold(0., |mean, (i, &error)| mean + (error - mean) / (i + 1) as f64);
    Some(PredictionError {
        evaluated,
        skipped,
        mean,
        p95: if evaluated == 0 { 0. } else { errors[(evaluated as f64 * 0.95).ceil() as usize - 1] },
        maximum: errors.last().copied().unwrap_or(0.),
    })
}

/// Motion history for replaying a camera prediction stream.
#[derive(Debug, Clone, Copy)]
pub struct CameraPredictionState {
    pub previous: Option<DVec2>,
    pub velocity: DVec2,
}

#[derive(Clone)]
pub struct CameraPredictor {
    config: PredictionConfig,
    previous: Option<DVec2>,
    velocity: DVec2,
}

impl CameraPredictor {
    pub fn new(config: PredictionConfig) -> Option<Self> {
        let positive =
            [config.horizon_seconds, config.max_distance, config.teleport_distance, config.max_sample_seconds];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !config.smoothing_seconds.is_finite()
            || config.smoothing_seconds < 0.
        {
            return None;
        }
        Some(Self { config, previous: None, velocity: DVec2::ZERO })
    }

    pub fn state(&self) -> CameraPredictionState {
        CameraPredictionState { previous: self.previous, velocity: self.velocity }
    }

    /// Restore motion history with the current configuration. Invalid state
    /// leaves the predictor unchanged.
    pub fn restore(&mut self, state: CameraPredictionState) -> bool {
        if state.previous.is_some_and(|p| !p.is_finite())
            || !state.velocity.is_finite()
            || (state.previous.is_none() && state.velocity != DVec2::ZERO)
        {
            return false;
        }
        self.previous = state.previous;
        self.velocity = state.velocity;
        true
    }

    pub fn reset(&mut self) {
        self.previous = None;
        self.velocity = DVec2::ZERO;
    }

    /// Forecast from the latest sample at a requested horizon. The distance
    /// limit applies to every horizon. No history is changed by a forecast.
    pub fn forecast(&self, horizon_seconds: f64) -> Option<DVec2> {
        let position = self.previous?;
        self.project(position, self.velocity, horizon_seconds)
    }

    fn project(&self, position: DVec2, velocity: DVec2, horizon_seconds: f64) -> Option<DVec2> {
        if !horizon_seconds.is_finite() || horizon_seconds < 0. {
            return None;
        }
        // Scale before multiplying by time so a large finite forecast can
        // still be bounded without overflowing its intermediate offset.
        let scale = velocity.abs().max_element();
        let bounded = if scale == 0. || horizon_seconds == 0. {
            DVec2::ZERO
        } else {
            let direction = velocity / scale;
            let norm = length(direction);
            if scale > (self.config.max_distance / horizon_seconds) / norm {
                direction * (self.config.max_distance / norm)
            } else {
                velocity * horizon_seconds
            }
        };
        let predicted = position + bounded;
        predicted.is_finite().then_some(predicted)
    }

    /// Invalid samples leave state unchanged. Teleports and long gaps reset velocity.
    pub fn sample(&mut self, position: DVec2, seconds: f64) -> Option<MotionPrediction> {
        if !position.is_finite() || !seconds.is_finite() || seconds <= 0. {
            return None;
        }
        let Some(previous) = self.previous else {
            self.previous = Some(position);
            return Some(MotionPrediction::Initial);
        };
        let delta = position - previous;
        if !delta.is_finite()
            || length(delta) > self.config.teleport_distance
            || seconds > self.config.max_sample_seconds
        {
            self.previous = Some(position);
            self.velocity = DVec2::ZERO;
            return Some(MotionPrediction::Discontinuity);
        }
        let measured = delta / seconds;
        let alpha =
            if self.config.smoothing_seconds == 0. { 1. } else { -(-seconds / self.config.smoothing_seconds).exp_m1() };
        let velocity = self.velocity.lerp(measured, alpha);
        if !velocity.is_finite() {
            return None;
        }
        let predicted = self.project(position, velocity, self.config.horizon_seconds)?;
        self.previous = Some(position);
        self.velocity = velocity;
        Some(MotionPrediction::Tracking(predicted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> PredictionConfig {
        PredictionConfig {
            horizon_seconds: 1.,
            max_distance: 10.,
            teleport_distance: 20.,
            smoothing_seconds: 0.,
            max_sample_seconds: 1.,
        }
    }

    #[test]
    fn forecast_bounds_offsets_even_when_unbounded_product_overflows() {
        let mut predictor = CameraPredictor::new(config()).unwrap();
        assert!(predictor
            .restore(CameraPredictionState { previous: Some(DVec2::ZERO), velocity: DVec2::new(1e300, 1e300) }));
        let point = predictor.forecast(1e100).unwrap();
        assert!((length(point) - 10.).abs() < 1e-10);
        assert!((point.x - point.y).abs() < 1e-10);
    }

    #[test]
    fn forecasts_multiple_horizons_without_mutating_history() {
        let mut predictor = CameraPredictor::new(config()).unwrap();
        assert_eq!(predictor.forecast(1.), None);
        predictor.sample(DVec2::ZERO, 1.).unwrap();
        predictor.sample(DVec2::X * 4., 1.).unwrap();
        assert_eq!(predictor.forecast(0.), Some(DVec2::X * 4.));
        assert_eq!(predictor.forecast(0.5), Some(DVec2::X * 6.));
        assert_eq!(predictor.forecast(10.), Some(DVec2::X * 14.));
        assert_eq!(predictor.forecast(-1.), None);
        assert_eq!(predictor.forecast(f64::NAN), None);
        assert_eq!(predictor.state().previous, Some(DVec2::X * 4.));
        assert_eq!(predictor.state().velocity, DVec2::X * 4.);
    }

    #[test]
    fn smoothing_preserves_small_time_ratios() {
        let mut settings = config();
        settings.smoothing_seconds = 1e20;
        let mut predictor = CameraPredictor::new(settings).unwrap();
        predictor.sample(DVec2::ZERO, 1.).unwrap();
        predictor.sample(DVec2::X, 1.).unwrap();
        let velocity = predictor.state().velocity.x;
        assert!(velocity > 0.);
        assert!((velocity / 1e-20 - 1.).abs() < 1e-12);
    }

    #[test]
    fn predictor_checkpoint_replays_and_rejects_invalid_state() {
        let mut predictor = CameraPredictor::new(config()).unwrap();
        predictor.sample(DVec2::ZERO, 0.5).unwrap();
        predictor.sample(DVec2::X, 0.5).unwrap();
        let checkpoint = predictor.state();
        let expected = predictor.sample(DVec2::X * 2., 0.5);
        assert!(predictor.restore(checkpoint));
        assert!(!predictor.restore(CameraPredictionState { previous: None, velocity: DVec2::X }));
        assert_eq!(predictor.sample(DVec2::X * 2., 0.5), expected);
    }

    #[test]
    fn evaluates_interpolated_targets_and_skips_teleports() {
        let samples: Vec<_> = (0..=8)
            .map(|i| CameraSample {
                seconds: i as f64 * 0.5,
                position: DVec2::new(i as f64 + if i >= 5 { 100. } else { 0. }, 0.),
            })
            .collect();
        let report = evaluate_prediction(config(), &samples).unwrap();
        assert!(report.evaluated > 0 && report.skipped > 0);
        assert!(report.maximum < 1e-9);
        assert!(evaluate_prediction(config(), &[samples[0], samples[0]]).is_none());
    }

    #[test]
    fn large_finite_motion_is_bounded_without_squared_distance_overflow() {
        let mut predictor =
            CameraPredictor::new(PredictionConfig { max_distance: 1e199, teleport_distance: 1e201, ..config() })
                .unwrap();
        assert_eq!(predictor.sample(DVec2::ZERO, 1.), Some(MotionPrediction::Initial));
        let Some(MotionPrediction::Tracking(predicted)) = predictor.sample(DVec2::new(1e200, 0.), 1.) else {
            panic!("finite motion should be tracked");
        };
        assert!((predicted.x / 1e200 - 1.1).abs() < 1e-12);
        assert_eq!(predicted.y, 0.);
    }

    #[test]
    fn bounds_prediction_and_resets_on_teleports_and_gaps() {
        let mut p = CameraPredictor::new(config()).unwrap();
        assert_eq!(p.sample(DVec2::ZERO, 0.1), Some(MotionPrediction::Initial));
        assert_eq!(p.sample(DVec2::new(5., 0.), 0.1), Some(MotionPrediction::Tracking(DVec2::new(15., 0.))));
        assert_eq!(p.sample(DVec2::new(100., 0.), 0.1), Some(MotionPrediction::Discontinuity));
        assert_eq!(p.sample(DVec2::new(101., 0.), 2.), Some(MotionPrediction::Discontinuity));
        assert_eq!(p.sample(DVec2::new(102., 0.), 1.), Some(MotionPrediction::Tracking(DVec2::new(103., 0.))));
        p.reset();
        assert_eq!(p.sample(DVec2::ZERO, 1.), Some(MotionPrediction::Initial));
    }

    #[test]
    fn rejects_invalid_samples_without_mutating_history() {
        let mut p = CameraPredictor::new(config()).unwrap();
        p.sample(DVec2::ZERO, 1.).unwrap();
        assert!(p.sample(DVec2::splat(f64::NAN), 1.).is_none());
        assert!(p.sample(DVec2::ONE, 0.).is_none());
        assert_eq!(p.sample(DVec2::ONE, 1.), Some(MotionPrediction::Tracking(DVec2::splat(2.))));
        assert!(CameraPredictor::new(PredictionConfig { max_distance: f64::NAN, ..config() }).is_none());
    }

    #[test]
    fn smoothing_reduces_initial_velocity_spike() {
        let mut p = CameraPredictor::new(PredictionConfig { smoothing_seconds: 1., ..config() }).unwrap();
        p.sample(DVec2::ZERO, 0.1).unwrap();
        let Some(MotionPrediction::Tracking(predicted)) = p.sample(DVec2::X, 0.1) else { panic!() };
        assert!(predicted.x > 1. && predicted.x < 3.);
    }
}
