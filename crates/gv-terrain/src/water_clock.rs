//! A shared, double-precision water animation clock.
#[derive(Debug, Clone, Copy)]
pub struct WaterClock {
    seconds: f64,
    speed: f64,
    paused: bool,
}

impl Default for WaterClock {
    fn default() -> Self {
        Self { seconds: 0., speed: 1., paused: false }
    }
}

impl WaterClock {
    pub fn seconds(self) -> f64 {
        self.seconds
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn set_speed(&mut self, speed: f64) -> Option<()> {
        if !speed.is_finite() || speed < 0. {
            return None;
        }
        self.speed = speed;
        Some(())
    }

    pub fn seek(&mut self, seconds: f64) -> Option<()> {
        if !seconds.is_finite() {
            return None;
        }
        self.seconds = seconds;
        Some(())
    }

    /// Advance by elapsed real seconds. Invalid advances leave the clock unchanged.
    pub fn advance(&mut self, elapsed: f64) -> Option<f64> {
        if !elapsed.is_finite() || elapsed < 0. {
            return None;
        }
        let next = if self.paused { self.seconds } else { self.seconds + elapsed * self.speed };
        if !next.is_finite() {
            return None;
        }
        self.seconds = next;
        Some(next)
    }

    /// The water shader's temporal frequencies are multiples of 0.1 radians/s.
    /// Wrapping at their common period preserves phase and float precision.
    pub fn shader_seconds(self) -> f32 {
        self.seconds.rem_euclid(20. * std::f64::consts::PI) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_pause_speed_seek_and_rejects_invalid_time() {
        let mut clock = WaterClock::default();
        clock.set_speed(2.).unwrap();
        assert_eq!(clock.advance(0.5), Some(1.));
        clock.set_paused(true);
        assert_eq!(clock.advance(4.), Some(1.));
        assert!(clock.advance(f64::NAN).is_none());
        assert!(clock.set_speed(-1.).is_none());
        clock.seek(20. * std::f64::consts::PI + 0.5).unwrap();
        assert!((clock.shader_seconds() - 0.5).abs() < 1e-5);
        assert!(clock.seek(f64::INFINITY).is_none());
    }
}
