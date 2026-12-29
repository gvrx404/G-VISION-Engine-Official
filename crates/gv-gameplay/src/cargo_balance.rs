use glam::Vec3;
use serde::{Deserialize, Serialize};

const DEFAULT_SETTINGS: &str = include_str!("../data/cargo_balance.json");

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CargoBalanceSettings {
    pub max_cargo_mass_kg: f32,
    pub stamina_max: f32,
    pub run_stamina_per_second: f32,
    pub stamina_mass_scale_per_kg: f32,
    pub brace_stamina_per_second: f32,
    pub stamina_recovery_per_second: f32,
    pub speed_penalty_per_kg: f32,
    pub balance_moment_per_kg_meter_per_second: f32,
    pub brace_recovery_per_second: f32,
    pub stumble_threshold: f32,
    pub stumble_recovery_threshold: f32,
    pub stumble_speed_scale: f32,
    pub fall_damage_threshold_mps: f32,
    pub fall_damage_per_mps: f32,
}

impl CargoBalanceSettings {
    pub fn validate(self) -> Result<Self, &'static str> {
        let nonnegative = [
            self.max_cargo_mass_kg,
            self.run_stamina_per_second,
            self.stamina_mass_scale_per_kg,
            self.brace_stamina_per_second,
            self.stamina_recovery_per_second,
            self.speed_penalty_per_kg,
            self.balance_moment_per_kg_meter_per_second,
            self.brace_recovery_per_second,
            self.fall_damage_threshold_mps,
            self.fall_damage_per_mps,
        ];
        if nonnegative.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err("cargo balance rates and limits must be finite and nonnegative");
        }
        if !self.stamina_max.is_finite() || self.stamina_max <= 0.0 {
            return Err("stamina_max must be finite and positive");
        }
        if !self.stumble_threshold.is_finite() || self.stumble_threshold <= 0.0 {
            return Err("stumble_threshold must be finite and positive");
        }
        if !self.stumble_recovery_threshold.is_finite()
            || !(0.0..self.stumble_threshold).contains(&self.stumble_recovery_threshold)
        {
            return Err("stumble_recovery_threshold must be below stumble_threshold");
        }
        if !self.stumble_speed_scale.is_finite() || !(0.0..=1.0).contains(&self.stumble_speed_scale) {
            return Err("stumble_speed_scale must be between 0 and 1");
        }
        Ok(self)
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let settings: Self =
            serde_json::from_str(json).map_err(|error| format!("Invalid cargo balance settings: {error}"))?;
        settings.validate().map_err(str::to_owned)
    }

    pub fn defaults() -> Result<Self, String> {
        Self::from_json(DEFAULT_SETTINGS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CargoLoad {
    pub mass_kg: f32,
    /// Position relative to the character's mounting point, in meters.
    pub mount_position: Vec3,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CargoBalanceInput {
    pub running: bool,
    pub brace_left: bool,
    pub brace_right: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CargoBalanceStep {
    pub speed_scale: f32,
    pub can_run: bool,
    pub stamina: f32,
    pub balance: f32,
    pub stumbling: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CargoBalance {
    settings: CargoBalanceSettings,
    load: CargoLoad,
    stamina: f32,
    balance: f32,
    cargo_integrity: f32,
    stumbling: bool,
}

impl CargoBalance {
    pub fn new(settings: CargoBalanceSettings, load: CargoLoad) -> Result<Self, &'static str> {
        let settings = settings.validate()?;
        if !load.mass_kg.is_finite() || !(0.0..=settings.max_cargo_mass_kg).contains(&load.mass_kg) {
            return Err("cargo mass must be finite and within the configured limit");
        }
        if !load.mount_position.is_finite() || load.mount_position.abs().max_element() > 5.0 {
            return Err("cargo mount position must be finite and within 5 meters");
        }
        Ok(Self {
            settings,
            load,
            stamina: settings.stamina_max,
            balance: 0.0,
            cargo_integrity: 100.0,
            stumbling: false,
        })
    }

    pub fn with_defaults(load: CargoLoad) -> Result<Self, String> {
        Self::new(CargoBalanceSettings::defaults()?, load).map_err(str::to_owned)
    }

    pub fn load(&self) -> CargoLoad {
        self.load
    }

    pub fn stamina(&self) -> f32 {
        self.stamina
    }

    pub fn balance(&self) -> f32 {
        self.balance
    }

    pub fn cargo_integrity(&self) -> f32 {
        self.cargo_integrity
    }

    pub fn stumbling(&self) -> bool {
        self.stumbling
    }

    /// Restore saved cargo condition without changing its configured load.
    pub fn restore_integrity_percent(&mut self, percent: u8) {
        self.cargo_integrity = f32::from(percent.min(100));
    }

    pub fn step(&mut self, input: CargoBalanceInput, dt: f32) -> Option<CargoBalanceStep> {
        if !dt.is_finite() || dt <= 0.0 || dt > 1.0 {
            return None;
        }
        let brace = f32::from(input.brace_left) - f32::from(input.brace_right);
        let load_moment = self.load.mass_kg * self.load.mount_position.x;
        let balance_rate = load_moment * self.settings.balance_moment_per_kg_meter_per_second
            - brace * self.settings.brace_recovery_per_second;
        self.balance = (self.balance + balance_rate * dt).clamp(-2.0, 2.0);
        if input.running && self.stamina > 0.0 {
            let drain = self.settings.run_stamina_per_second
                * (1.0 + self.load.mass_kg * self.settings.stamina_mass_scale_per_kg)
                + if input.brace_left || input.brace_right { self.settings.brace_stamina_per_second } else { 0.0 };
            self.stamina = (self.stamina - drain * dt).max(0.0);
        } else {
            self.stamina =
                (self.stamina + self.settings.stamina_recovery_per_second * dt).min(self.settings.stamina_max);
        }
        if self.stumbling {
            self.stumbling = self.balance.abs() > self.settings.stumble_recovery_threshold;
        } else {
            self.stumbling = self.balance.abs() >= self.settings.stumble_threshold;
        }
        let speed_scale = (1.0 - self.load.mass_kg * self.settings.speed_penalty_per_kg).clamp(0.25, 1.0)
            * if self.stumbling { self.settings.stumble_speed_scale } else { 1.0 };
        Some(CargoBalanceStep {
            speed_scale,
            can_run: self.stamina > 0.0,
            stamina: self.stamina,
            balance: self.balance,
            stumbling: self.stumbling,
        })
    }

    /// Apply a fall impact in meters per second and return the cargo integrity loss.
    pub fn apply_fall_impact(&mut self, impact_speed_mps: f32) -> Option<f32> {
        if !impact_speed_mps.is_finite() || impact_speed_mps < 0.0 {
            return None;
        }
        let damage = ((impact_speed_mps - self.settings.fall_damage_threshold_mps).max(0.0)
            * self.settings.fall_damage_per_mps)
            .min(self.cargo_integrity);
        self.cargo_integrity -= damage;
        Some(damage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(mass_kg: f32, x: f32) -> CargoLoad {
        CargoLoad { mass_kg, mount_position: Vec3::new(x, 0.0, 0.0) }
    }

    #[test]
    fn load_mass_reduces_speed_and_increases_run_stamina_cost() {
        let mut light = CargoBalance::with_defaults(load(5.0, 0.0)).unwrap();
        let mut heavy = CargoBalance::with_defaults(load(50.0, 0.0)).unwrap();
        let light_step = light.step(CargoBalanceInput { running: true, ..Default::default() }, 0.5).unwrap();
        let heavy_step = heavy.step(CargoBalanceInput { running: true, ..Default::default() }, 0.5).unwrap();
        assert!(heavy_step.speed_scale < light_step.speed_scale);
        assert!(heavy_step.stamina < light_step.stamina);
    }

    #[test]
    fn bracing_recovers_load_offset_and_stumble_state() {
        let mut cargo = CargoBalance::with_defaults(load(50.0, 0.4)).unwrap();
        let unbraced = cargo.step(CargoBalanceInput::default(), 1.0).unwrap();
        assert!(unbraced.balance > 0.0);
        assert!(unbraced.stumbling);
        let braced = cargo.step(CargoBalanceInput { brace_left: true, ..Default::default() }, 1.0).unwrap();
        assert!(braced.balance < unbraced.balance);
        let recovered = cargo.step(CargoBalanceInput { brace_left: true, ..Default::default() }, 1.0).unwrap();
        assert!(!recovered.stumbling);
    }

    #[test]
    fn hard_fall_damages_cargo_and_light_landing_does_not() {
        let mut cargo = CargoBalance::with_defaults(load(25.0, 0.0)).unwrap();
        assert_eq!(cargo.apply_fall_impact(1.0), Some(0.0));
        assert_eq!(cargo.apply_fall_impact(5.0), Some(12.0));
        assert_eq!(cargo.cargo_integrity(), 88.0);
    }

    #[test]
    fn rejects_invalid_loads_and_settings() {
        assert!(CargoBalance::with_defaults(load(f32::NAN, 0.0)).is_err());
        assert!(CargoBalance::with_defaults(load(10.0, f32::INFINITY)).is_err());
        assert!(CargoBalanceSettings::from_json("{} extra").is_err());
    }
}
