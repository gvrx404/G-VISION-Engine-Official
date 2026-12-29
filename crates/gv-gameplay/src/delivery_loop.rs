use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;

const DEFAULT_SETTINGS: &str = include_str!("../data/delivery_loop.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryPhase {
    WaitingForPickup,
    Carrying,
    Delivered,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliverySettings {
    pub pickup_position: [f32; 3],
    pub delivery_position: [f32; 3],
    pub pickup_radius_m: f32,
    pub delivery_radius_m: f32,
    pub cargo_mass_kg: f32,
    pub cargo_mount_position: [f32; 3],
    #[serde(default)]
    pub cargo_object_name: Option<String>,
    pub time_limit_ticks: u64,
    pub time_score_per_tick: u32,
    pub integrity_score_per_percent: u32,
}

impl DeliverySettings {
    pub fn validate(self) -> Result<Self, &'static str> {
        if self.pickup_position.iter().chain(self.delivery_position.iter()).any(|v| !v.is_finite()) {
            return Err("delivery route points must be finite");
        }
        if !self.pickup_radius_m.is_finite()
            || self.pickup_radius_m <= 0.0
            || !self.delivery_radius_m.is_finite()
            || self.delivery_radius_m <= 0.0
        {
            return Err("delivery interaction radii must be finite and positive");
        }
        if !self.cargo_mass_kg.is_finite() || self.cargo_mass_kg <= 0.0 {
            return Err("delivery cargo mass must be finite and positive");
        }
        if self.cargo_mount_position.iter().any(|v| !v.is_finite() || v.abs() > 5.0) {
            return Err("delivery cargo mount position must be finite and within 5 meters");
        }
        if self
            .cargo_object_name
            .as_ref()
            .is_some_and(|name| name.trim().is_empty() || name.len() > 128 || name.chars().any(char::is_control))
        {
            return Err("delivery cargo object name must be nonempty, control-free, and at most 128 bytes");
        }
        if self.time_limit_ticks == 0 {
            return Err("delivery time limit must be at least one tick");
        }
        Ok(self)
    }

    pub fn from_json(source: &str) -> Result<Self, String> {
        let settings: Self = serde_json::from_str(source).map_err(|error| error.to_string())?;
        settings.validate().map_err(str::to_owned)
    }

    pub fn to_json_pretty(self) -> Result<String, String> {
        serde_json::to_string_pretty(&self).map_err(|error| error.to_string())
    }

    pub fn defaults() -> Result<Self, String> {
        Self::from_json(DEFAULT_SETTINGS)
    }

    pub fn read_file(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| file.take(4097).read_to_end(&mut bytes))
            .map_err(|error| format!("Could not read delivery route: {error}"))?;
        if bytes.len() > 4096 {
            return Err("Delivery route exceeds 4 KiB".into());
        }
        let source = std::str::from_utf8(&bytes).map_err(|error| format!("Delivery route is not UTF-8: {error}"))?;
        Self::from_json(source)
    }

    pub fn cargo_load(&self) -> crate::cargo_balance::CargoLoad {
        crate::cargo_balance::CargoLoad {
            mass_kg: self.cargo_mass_kg,
            mount_position: Vec3::from_array(self.cargo_mount_position),
        }
    }

    pub fn cargo_object_name(&self) -> Option<&str> {
        self.cargo_object_name.as_deref()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliverySave {
    pub version: u32,
    pub phase: DeliveryPhase,
    pub elapsed_ticks: u64,
    pub cargo_integrity_percent: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeliveryResult {
    pub elapsed_ticks: u64,
    pub cargo_integrity_percent: u8,
    pub score: u64,
    pub on_time: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeliveryLoop {
    settings: DeliverySettings,
    phase: DeliveryPhase,
    elapsed_ticks: u64,
    cargo_integrity_percent: u8,
}

impl DeliveryLoop {
    pub fn new(settings: DeliverySettings) -> Result<Self, String> {
        Ok(Self {
            settings: settings.validate().map_err(str::to_owned)?,
            phase: DeliveryPhase::WaitingForPickup,
            elapsed_ticks: 0,
            cargo_integrity_percent: 100,
        })
    }

    pub fn phase(&self) -> DeliveryPhase {
        self.phase
    }

    pub fn elapsed_ticks(&self) -> u64 {
        self.elapsed_ticks
    }

    pub fn cargo_integrity_percent(&self) -> u8 {
        self.cargo_integrity_percent
    }

    pub fn cargo_load(&self) -> crate::cargo_balance::CargoLoad {
        self.settings.cargo_load()
    }

    pub fn cargo_object_name(&self) -> Option<&str> {
        self.settings.cargo_object_name()
    }

    pub fn delivery_position(&self) -> Vec3 {
        Vec3::from_array(self.settings.delivery_position)
    }

    pub fn tick(&mut self) {
        if self.phase == DeliveryPhase::Carrying {
            self.elapsed_ticks = self.elapsed_ticks.saturating_add(1);
        }
    }

    pub fn interact(&mut self, player_position: Vec3) -> bool {
        if !player_position.is_finite() {
            return false;
        }
        match self.phase {
            DeliveryPhase::WaitingForPickup
                if player_position.distance_squared(Vec3::from_array(self.settings.pickup_position))
                    <= self.settings.pickup_radius_m.powi(2) =>
            {
                self.phase = DeliveryPhase::Carrying;
                true
            }
            DeliveryPhase::Carrying
                if player_position.distance_squared(Vec3::from_array(self.settings.delivery_position))
                    <= self.settings.delivery_radius_m.powi(2) =>
            {
                self.phase = DeliveryPhase::Delivered;
                true
            }
            _ => false,
        }
    }

    pub fn damage_cargo(&mut self, integrity_loss_percent: u8) {
        self.cargo_integrity_percent = self.cargo_integrity_percent.saturating_sub(integrity_loss_percent);
    }

    pub fn result(&self) -> Option<DeliveryResult> {
        if self.phase != DeliveryPhase::Delivered {
            return None;
        }
        let on_time = self.elapsed_ticks <= self.settings.time_limit_ticks;
        let remaining = self.settings.time_limit_ticks.saturating_sub(self.elapsed_ticks);
        let time_score =
            if on_time { remaining.saturating_mul(u64::from(self.settings.time_score_per_tick)) } else { 0 };
        let integrity_score = u64::from(self.cargo_integrity_percent)
            .saturating_mul(u64::from(self.settings.integrity_score_per_percent));
        Some(DeliveryResult {
            elapsed_ticks: self.elapsed_ticks,
            cargo_integrity_percent: self.cargo_integrity_percent,
            score: time_score.saturating_add(integrity_score),
            on_time,
        })
    }

    pub fn save_json(&self) -> Result<String, String> {
        serde_json::to_string(&DeliverySave {
            version: 1,
            phase: self.phase,
            elapsed_ticks: self.elapsed_ticks,
            cargo_integrity_percent: self.cargo_integrity_percent,
        })
        .map_err(|error| error.to_string())
    }

    pub fn load_json(settings: DeliverySettings, source: &str) -> Result<Self, String> {
        if source.len() > 4096 {
            return Err("Delivery save exceeds 4 KiB".into());
        }
        let saved: DeliverySave = serde_json::from_str(source).map_err(|error| error.to_string())?;
        if saved.version != 1 || saved.elapsed_ticks > 10_000_000_000 || saved.cargo_integrity_percent > 100 {
            return Err("Delivery save version or elapsed tick count is invalid".into());
        }
        let loop_state = Self {
            settings: settings.validate().map_err(str::to_owned)?,
            phase: saved.phase,
            elapsed_ticks: saved.elapsed_ticks,
            cargo_integrity_percent: saved.cargo_integrity_percent,
        };
        if loop_state.phase == DeliveryPhase::WaitingForPickup && loop_state.elapsed_ticks != 0 {
            return Err("Waiting delivery save cannot have elapsed ticks".into());
        }
        Ok(loop_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> DeliverySettings {
        DeliverySettings {
            pickup_position: [0.0, 0.0, 0.0],
            delivery_position: [10.0, 0.0, 0.0],
            pickup_radius_m: 1.0,
            delivery_radius_m: 1.0,
            cargo_mass_kg: 20.0,
            cargo_mount_position: [0.0, 0.0, 0.0],
            cargo_object_name: None,
            time_limit_ticks: 10,
            time_score_per_tick: 2,
            integrity_score_per_percent: 3,
        }
    }

    #[test]
    fn pickup_delivery_and_score_are_fixed_tick_deterministic() {
        let mut delivery = DeliveryLoop::new(settings()).unwrap();
        assert!(!delivery.interact(Vec3::new(5.0, 0.0, 0.0)));
        assert!(delivery.interact(Vec3::ZERO));
        delivery.tick();
        delivery.tick();
        delivery.damage_cargo(10);
        assert!(delivery.interact(Vec3::new(10.0, 0.0, 0.0)));
        let result = delivery.result().unwrap();
        assert_eq!(result.elapsed_ticks, 2);
        assert_eq!(result.cargo_integrity_percent, 90);
        assert_eq!(result.score, 286);
        assert!(result.on_time);
    }

    #[test]
    fn delivery_save_round_trips_and_rejects_invalid_data() {
        let mut delivery = DeliveryLoop::new(settings()).unwrap();
        assert!(delivery.interact(Vec3::ZERO));
        delivery.tick();
        delivery.damage_cargo(5);
        let restored = DeliveryLoop::load_json(settings(), &delivery.save_json().unwrap()).unwrap();
        assert_eq!(restored, delivery);
        assert!(DeliveryLoop::load_json(
            settings(),
            r#"{"version":2,"phase":"carrying","elapsed_ticks":2,"cargo_integrity_percent":100}"#
        )
        .is_err());
    }

    #[test]
    fn optional_cargo_object_reference_keeps_legacy_routes_compatible() {
        let source = r#"{"pickup_position":[0.0,0.0,0.0],"delivery_position":[10.0,0.0,0.0],"pickup_radius_m":1.0,"delivery_radius_m":1.0,"cargo_mass_kg":20.0,"cargo_mount_position":[0.0,0.0,0.0],"time_limit_ticks":10,"time_score_per_tick":2,"integrity_score_per_percent":3}"#;
        let legacy = DeliverySettings::from_json(source).unwrap();
        assert_eq!(legacy.cargo_object_name(), None);
        let invalid = DeliverySettings { cargo_object_name: Some("\n".into()), ..legacy };
        assert!(invalid.validate().is_err());
    }
}
