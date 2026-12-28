use crate::{CharacterMotor, MovementInput};
use glam::Vec3;
use serde::{Deserialize, Serialize};

const DEFAULT_SETTINGS: &str = include_str!("../data/character_controller.json");

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterControllerSettings {
    pub walk_speed: f32,
    pub run_speed: f32,
    pub crouch_speed: f32,
    pub jump_speed: f32,
    pub slope_limit_degrees: f32,
    pub step_height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterControllerInput {
    /// World-space horizontal direction supplied by the camera/input layer.
    pub wish_direction: Vec3,
    pub run: bool,
    pub crouch: bool,
    pub jump: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterController {
    settings: CharacterControllerSettings,
}

impl CharacterControllerSettings {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.walk_speed.is_finite() || !(0.0..=100.0).contains(&self.walk_speed) {
            return Err("walk_speed must be finite and between 0 and 100");
        }
        if !self.run_speed.is_finite() || self.run_speed < self.walk_speed || self.run_speed > 100.0 {
            return Err("run_speed must be finite, at least walk_speed, and at most 100");
        }
        if !self.crouch_speed.is_finite() || !(0.0..=self.walk_speed).contains(&self.crouch_speed) {
            return Err("crouch_speed must be finite and no faster than walk_speed");
        }
        if !self.jump_speed.is_finite() || !(0.0..=100.0).contains(&self.jump_speed) {
            return Err("jump_speed must be finite and between 0 and 100");
        }
        if !self.slope_limit_degrees.is_finite() || !(0.0..=89.0).contains(&self.slope_limit_degrees) {
            return Err("slope_limit_degrees must be finite and between 0 and 89");
        }
        if !self.step_height.is_finite() || !(0.0..=2.0).contains(&self.step_height) {
            return Err("step_height must be finite and between 0 and 2");
        }
        Ok(self)
    }

    pub fn minimum_ground_normal_y(self) -> f32 {
        self.slope_limit_degrees.to_radians().cos()
    }
}

impl CharacterController {
    pub fn from_settings(settings: CharacterControllerSettings) -> Result<Self, &'static str> {
        Ok(Self { settings: settings.validate()? })
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let settings: CharacterControllerSettings =
            serde_json::from_str(json).map_err(|error| format!("Invalid character controller settings: {error}"))?;
        Self::from_settings(settings).map_err(str::to_owned)
    }

    pub fn defaults() -> Result<Self, String> {
        Self::from_json(DEFAULT_SETTINGS)
    }

    pub fn settings(self) -> CharacterControllerSettings {
        self.settings
    }

    pub fn movement(self, input: CharacterControllerInput) -> Option<MovementInput> {
        if !input.wish_direction.is_finite() {
            return None;
        }
        Some(MovementInput {
            wish_direction: Vec3::new(input.wish_direction.x, 0.0, input.wish_direction.z).clamp_length_max(1.0),
            jump: input.jump && !input.crouch,
        })
    }

    pub fn speed(self, input: CharacterControllerInput) -> f32 {
        if input.crouch {
            self.settings.crouch_speed
        } else if input.run {
            self.settings.run_speed
        } else {
            self.settings.walk_speed
        }
    }

    /// Build the deterministic motor proposal for one fixed-timestep update.
    pub fn proposed_step(
        self,
        motor: &CharacterMotor,
        input: CharacterControllerInput,
        dt: f32,
    ) -> Option<CharacterMotor> {
        let movement = self.movement(input)?;
        let mut configured = *motor;
        configured.speed = self.speed(input);
        configured.jump_speed = self.settings.jump_speed;
        configured.proposed_step(movement, dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(run: bool, crouch: bool) -> CharacterControllerInput {
        CharacterControllerInput { wish_direction: Vec3::X, run, crouch, jump: false }
    }

    #[test]
    fn data_settings_load_and_select_walk_run_and_crouch_speeds() {
        let controller = CharacterController::from_json(DEFAULT_SETTINGS).unwrap();
        assert_eq!(controller.speed(input(false, false)), 3.5);
        assert_eq!(controller.speed(input(true, false)), 6.0);
        assert_eq!(controller.speed(input(true, true)), 1.8);
        assert!((controller.settings().minimum_ground_normal_y() - 48f32.to_radians().cos()).abs() < 1e-6);
    }

    #[test]
    fn fixed_step_proposals_are_repeatable_and_crouch_disables_jump() {
        let controller = CharacterController::defaults().unwrap();
        let motor =
            CharacterMotor { position: Vec3::ZERO, velocity: Vec3::ZERO, speed: 0.0, jump_speed: 0.0, grounded: true };
        let run = input(true, false);
        let first = controller.proposed_step(&motor, run, 1.0 / 60.0).unwrap();
        let second = controller.proposed_step(&motor, run, 1.0 / 60.0).unwrap();
        assert_eq!(first.position, second.position);
        assert_eq!(first.velocity, second.velocity);
        assert!((first.position.x - 0.1).abs() < 1e-6);
        let crouching_jump = CharacterControllerInput { jump: true, ..input(false, true) };
        assert!(!controller.movement(crouching_jump).unwrap().jump);
    }

    #[test]
    fn invalid_tuning_or_direction_is_rejected() {
        let mut settings = CharacterController::defaults().unwrap().settings();
        settings.run_speed = f32::NAN;
        assert!(CharacterController::from_settings(settings).is_err());
        let controller = CharacterController::defaults().unwrap();
        let bad = CharacterControllerInput { wish_direction: Vec3::splat(f32::NAN), ..input(false, false) };
        assert!(controller.movement(bad).is_none());
    }
}
