use glam::Vec2;
use serde::{Deserialize, Serialize};

const DEFAULT_SETTINGS: &str = include_str!("../data/water_interaction.json");

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaterInteractionSettings {
    pub rain_grip_floor: f32,
    pub current_response_per_second: f32,
    pub max_current_acceleration_mps2: f32,
    pub full_immersion_depth_m: f32,
}

impl WaterInteractionSettings {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.rain_grip_floor.is_finite() || !(0.05..=1.0).contains(&self.rain_grip_floor) {
            return Err("rain_grip_floor must be finite and between 0.05 and 1");
        }
        if !self.current_response_per_second.is_finite() || !(0.0..=20.0).contains(&self.current_response_per_second) {
            return Err("current_response_per_second must be finite and between 0 and 20");
        }
        if !self.max_current_acceleration_mps2.is_finite()
            || !(0.0..=50.0).contains(&self.max_current_acceleration_mps2)
        {
            return Err("max_current_acceleration_mps2 must be finite and between 0 and 50");
        }
        if !self.full_immersion_depth_m.is_finite() || !(0.05..=10.0).contains(&self.full_immersion_depth_m) {
            return Err("full_immersion_depth_m must be finite and between 0.05 and 10");
        }
        Ok(self)
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let settings: Self =
            serde_json::from_str(json).map_err(|error| format!("Invalid water interaction settings: {error}"))?;
        settings.validate().map_err(str::to_owned)
    }

    pub fn defaults() -> Result<Self, String> {
        Self::from_json(DEFAULT_SETTINGS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterEffect {
    pub grip_scale: f32,
    pub immersion: f32,
    pub current_acceleration: Vec2,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterInteraction {
    settings: WaterInteractionSettings,
}

impl WaterInteraction {
    pub fn new(settings: WaterInteractionSettings) -> Result<Self, &'static str> {
        Ok(Self { settings: settings.validate()? })
    }

    pub fn with_defaults() -> Result<Self, String> {
        Self::new(WaterInteractionSettings::defaults()?).map_err(str::to_owned)
    }

    /// Compute deterministic rain grip and current acceleration for one fixed tick.
    pub fn effect(&self, depth_m: f32, current_velocity: Vec2, body_velocity: Vec2, rain: f32) -> Option<WaterEffect> {
        if !depth_m.is_finite()
            || depth_m < 0.0
            || !current_velocity.is_finite()
            || !body_velocity.is_finite()
            || !rain.is_finite()
            || !(0.0..=1.0).contains(&rain)
        {
            return None;
        }
        let immersion = (depth_m / self.settings.full_immersion_depth_m).clamp(0.0, 1.0);
        let acceleration = (current_velocity - body_velocity) * (self.settings.current_response_per_second * immersion);
        let max = self.settings.max_current_acceleration_mps2;
        let current_acceleration = if acceleration.length_squared() > max * max && max > 0.0 {
            acceleration.normalize_or_zero() * max
        } else {
            acceleration
        };
        Some(WaterEffect {
            grip_scale: 1.0 - rain * (1.0 - self.settings.rain_grip_floor),
            immersion,
            current_acceleration,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rain_reduces_grip_and_depth_scales_current_push() {
        let water = WaterInteraction::with_defaults().unwrap();
        let dry = water.effect(0.45, Vec2::X, Vec2::ZERO, 0.0).unwrap();
        let rainy = water.effect(0.45, Vec2::X, Vec2::ZERO, 1.0).unwrap();
        assert_eq!(dry.grip_scale, 1.0);
        assert_eq!(rainy.grip_scale, 0.62);
        assert!((dry.immersion - 0.5).abs() < 1e-6);
        assert!(dry.current_acceleration.x > 0.0);
        assert_eq!(water.effect(0.0, Vec2::X, Vec2::ZERO, 0.0).unwrap().current_acceleration, Vec2::ZERO);
    }

    #[test]
    fn current_acceleration_is_bounded_and_follows_relative_flow() {
        let water = WaterInteraction::with_defaults().unwrap();
        let effect = water.effect(2.0, Vec2::splat(100.0), Vec2::ZERO, 0.0).unwrap();
        assert!((effect.current_acceleration.length() - 4.0).abs() < 1e-5);
        let aligned = water.effect(1.0, Vec2::X, Vec2::X, 0.0).unwrap();
        assert_eq!(aligned.current_acceleration, Vec2::ZERO);
    }

    #[test]
    fn invalid_water_samples_and_settings_are_rejected() {
        let water = WaterInteraction::with_defaults().unwrap();
        assert!(water.effect(f32::NAN, Vec2::ZERO, Vec2::ZERO, 0.0).is_none());
        assert!(water.effect(0.0, Vec2::ZERO, Vec2::ZERO, 1.1).is_none());
        assert!(WaterInteractionSettings::from_json("{}").is_err());
        assert!(WaterInteractionSettings::from_json(
            r#"{"rain_grip_floor":0,"current_response_per_second":1,"max_current_acceleration_mps2":2,"full_immersion_depth_m":1}"#
        )
        .is_err());
    }
}
