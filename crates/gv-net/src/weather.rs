//! Deterministic global weather transitions for authoritative replication.
use crate::Tick;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeatherSample {
    /// Normalized quantities use the full 0..=65535 range.
    pub cloud: u16,
    pub fog: u16,
    pub precipitation: u16,
    pub snow_fraction: u16,
    pub wetness: u16,
    /// Horizontal wind in centimeters per second.
    pub wind_east: i16,
    pub wind_north: i16,
    /// Air temperature in hundredths of a degree Celsius.
    pub temperature: i16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeatherTransition {
    pub start: Tick,
    pub duration_ticks: u32,
    pub seed: u32,
    pub from: WeatherSample,
    pub to: WeatherSample,
}

impl WeatherTransition {
    /// Evaluate using integer smoothstep. Late joiners obtain the same result
    /// from the transition and server tick without replaying earlier frames.
    pub fn sample(&self, tick: Tick) -> WeatherSample {
        if tick < self.start || (tick == self.start && self.duration_ticks != 0) {
            return self.from;
        }
        let elapsed = tick.0.saturating_sub(self.start.0);
        if elapsed >= u64::from(self.duration_ticks) {
            return self.to;
        }
        const ONE: i64 = 65535;
        let t = (elapsed * ONE as u64 / u64::from(self.duration_ticks)) as i64;
        let weight = t * t * (3 * ONE - 2 * t) / (ONE * ONE);
        let blend = |a: i64, b: i64| a + (b - a) * weight / ONE;
        let u = |a: u16, b: u16| blend(i64::from(a), i64::from(b)) as u16;
        let i = |a: i16, b: i16| blend(i64::from(a), i64::from(b)) as i16;
        WeatherSample {
            cloud: u(self.from.cloud, self.to.cloud),
            fog: u(self.from.fog, self.to.fog),
            precipitation: u(self.from.precipitation, self.to.precipitation),
            snow_fraction: u(self.from.snow_fraction, self.to.snow_fraction),
            wetness: u(self.from.wetness, self.to.wetness),
            wind_east: i(self.from.wind_east, self.to.wind_east),
            wind_north: i(self.from.wind_north, self.to.wind_north),
            temperature: i(self.from.temperature, self.to.temperature),
        }
    }

    /// Start a new transition from the weather visible at the supplied tick.
    /// This preserves continuity when an authoritative transition is interrupted.
    pub fn retarget(&self, tick: Tick, duration_ticks: u32, seed: u32, to: WeatherSample) -> Self {
        Self { start: tick, duration_ticks, seed, from: self.sample(tick), to }
    }

    /// Whether the target has been reached at this tick.
    pub fn is_complete(&self, tick: Tick) -> bool {
        tick >= self.start && tick.0 - self.start.0 >= u64::from(self.duration_ticks)
    }

    pub const WIRE_SIZE: usize = 49;

    /// Versioned little-endian payload for a weather snapshot.
    pub fn encode(&self) -> [u8; Self::WIRE_SIZE] {
        let mut bytes = [0; Self::WIRE_SIZE];
        bytes[0] = 1;
        bytes[1..9].copy_from_slice(&self.start.0.to_le_bytes());
        bytes[9..13].copy_from_slice(&self.duration_ticks.to_le_bytes());
        bytes[13..17].copy_from_slice(&self.seed.to_le_bytes());
        for (sample, chunk) in [self.from, self.to].iter().zip(bytes[17..].as_chunks_mut::<16>().0) {
            let values = [
                sample.cloud,
                sample.fog,
                sample.precipitation,
                sample.snow_fraction,
                sample.wetness,
                sample.wind_east as u16,
                sample.wind_north as u16,
                sample.temperature as u16,
            ];
            for (value, out) in values.iter().zip(chunk.as_chunks_mut::<2>().0) {
                out.copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::WIRE_SIZE || bytes[0] != 1 {
            return None;
        }
        let sample = |chunk: &[u8]| {
            let mut v = [0u16; 8];
            for (out, pair) in v.iter_mut().zip(chunk.as_chunks::<2>().0) {
                *out = u16::from_le_bytes(*pair);
            }
            WeatherSample {
                cloud: v[0],
                fog: v[1],
                precipitation: v[2],
                snow_fraction: v[3],
                wetness: v[4],
                wind_east: v[5] as i16,
                wind_north: v[6] as i16,
                temperature: v[7] as i16,
            }
        };
        Some(Self {
            start: Tick(u64::from_le_bytes(bytes[1..9].try_into().ok()?)),
            duration_ticks: u32::from_le_bytes(bytes[9..13].try_into().ok()?),
            seed: u32::from_le_bytes(bytes[13..17].try_into().ok()?),
            from: sample(&bytes[17..33]),
            to: sample(&bytes[33..49]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interrupted_transition_starts_from_current_sample() {
        let initial = WeatherTransition {
            start: Tick(10),
            duration_ticks: 100,
            seed: 1,
            from: WeatherSample::default(),
            to: WeatherSample { cloud: u16::MAX, ..Default::default() },
        };
        let at = Tick(60);
        let target = WeatherSample { fog: 1234, ..Default::default() };
        let next = initial.retarget(at, 20, 2, target);
        assert_eq!(next.sample(at), initial.sample(at));
        assert!(!next.is_complete(Tick(79)));
        assert!(next.is_complete(Tick(80)));
        assert_eq!(next.sample(Tick(80)), target);
        let instant = initial.retarget(at, 0, 3, target);
        assert!(instant.is_complete(at));
        assert_eq!(instant.sample(at), target);
    }

    #[test]
    fn snapshots_round_trip_and_interpolate_deterministically() {
        let transition = WeatherTransition {
            start: Tick(100),
            duration_ticks: 120,
            seed: 123,
            from: WeatherSample { wind_east: -100, ..Default::default() },
            to: WeatherSample { cloud: 65535, wind_east: 100, temperature: -1200, ..Default::default() },
        };
        let bytes = transition.encode();
        let decoded = WeatherTransition::decode(&bytes).unwrap();
        assert_eq!(decoded, transition);
        assert_eq!(decoded.sample(Tick(99)), transition.from);
        assert_eq!(decoded.sample(Tick(220)), transition.to);
        let middle = decoded.sample(Tick(160));
        assert!((i32::from(middle.cloud) - 32768).abs() <= 2);
        assert!(middle.wind_east.abs() <= 1);
        assert!(WeatherTransition::decode(&bytes[..48]).is_none());
        let mut invalid = bytes;
        invalid[0] = 2;
        assert!(WeatherTransition::decode(&invalid).is_none());
    }
    #[test]
    fn zero_duration_and_tick_limits_are_safe() {
        let transition = WeatherTransition {
            start: Tick(u64::MAX - 1),
            duration_ticks: 0,
            seed: 0,
            from: WeatherSample::default(),
            to: WeatherSample { fog: 42, ..Default::default() },
        };
        assert_eq!(transition.sample(Tick(u64::MAX - 2)), transition.from);
        assert_eq!(transition.sample(Tick(u64::MAX)), transition.to);
    }
}
