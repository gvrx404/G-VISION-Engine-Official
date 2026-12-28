use serde::{Deserialize, Serialize};

const DEFAULT_SETTINGS: &str = include_str!("../data/surface_interaction.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceKind {
    Soil,
    Rock,
    Mud,
    Water,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FootstepSoundId {
    SoftStep,
    StoneStep,
    WetStep,
    Splash,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceLayerSettings {
    pub surface: SurfaceKind,
    pub grip: f32,
    pub sound: FootstepSoundId,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceInteractionSettings {
    pub stride_length_m: f32,
    pub layers: [SurfaceLayerSettings; 4],
}

impl SurfaceInteractionSettings {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.stride_length_m.is_finite() || !(0.1..=2.0).contains(&self.stride_length_m) {
            return Err("stride_length_m must be finite and between 0.1 and 2 meters");
        }
        if self.layers.iter().any(|layer| !layer.grip.is_finite() || !(0.05..=1.5).contains(&layer.grip)) {
            return Err("surface grip must be finite and between 0.05 and 1.5");
        }
        Ok(self)
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let settings: Self =
            serde_json::from_str(json).map_err(|error| format!("Invalid surface interaction settings: {error}"))?;
        settings.validate().map_err(str::to_owned)
    }

    pub fn defaults() -> Result<Self, String> {
        Self::from_json(DEFAULT_SETTINGS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceBlend {
    pub grip: f32,
    pub surface: SurfaceKind,
    pub sound: FootstepSoundId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Foot {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootstepEvent {
    pub foot: Foot,
    pub surface: SurfaceKind,
    pub sound: FootstepSoundId,
    pub grip: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceInteraction {
    settings: SurfaceInteractionSettings,
    distance_since_step: f32,
    next_foot: Foot,
}

impl SurfaceInteraction {
    pub fn new(settings: SurfaceInteractionSettings) -> Result<Self, &'static str> {
        Ok(Self { settings: settings.validate()?, distance_since_step: 0.0, next_foot: Foot::Left })
    }

    pub fn with_defaults() -> Result<Self, String> {
        Self::new(SurfaceInteractionSettings::defaults()?).map_err(str::to_owned)
    }

    /// Blend grip weights and choose the loudest material layer for the next footstep.
    /// Equal weights choose the lower channel index for repeatable results.
    pub fn sample(&self, weights: [f32; 4]) -> Option<SurfaceBlend> {
        if weights.iter().any(|weight| !weight.is_finite() || *weight < 0.0) {
            return None;
        }
        let total = weights.iter().sum::<f32>();
        if !total.is_finite() || total <= f32::EPSILON {
            return None;
        }
        let mut dominant = 0;
        let mut grip = 0.0;
        for (index, (weight, layer)) in weights.iter().zip(self.settings.layers).enumerate() {
            let normalized = *weight / total;
            grip += normalized * layer.grip;
            if normalized > weights[dominant] / total {
                dominant = index;
            }
        }
        let layer = self.settings.layers[dominant];
        Some(SurfaceBlend { grip, surface: layer.surface, sound: layer.sound })
    }

    /// Advance cadence from grounded horizontal travel and emit at most one deterministic step.
    pub fn advance(&mut self, blend: SurfaceBlend, travel_m: f32, grounded: bool) -> Option<FootstepEvent> {
        if !travel_m.is_finite() || travel_m < 0.0 || !blend.grip.is_finite() {
            return None;
        }
        if !grounded {
            return None;
        }
        let distance = self.distance_since_step + travel_m;
        if !distance.is_finite() {
            return None;
        }
        self.distance_since_step = distance;
        if self.distance_since_step < self.settings.stride_length_m {
            return None;
        }
        self.distance_since_step %= self.settings.stride_length_m;
        let foot = self.next_foot;
        self.next_foot = match self.next_foot {
            Foot::Left => Foot::Right,
            Foot::Right => Foot::Left,
        };
        Some(FootstepEvent { foot, surface: blend.surface, sound: blend.sound, grip: blend.grip })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_materials_blend_grip_and_select_dominant_sound_stably() {
        let interaction = SurfaceInteraction::with_defaults().unwrap();
        let blend = interaction.sample([0.25, 0.0, 0.75, 0.0]).unwrap();
        assert_eq!(blend.surface, SurfaceKind::Mud);
        assert_eq!(blend.sound, FootstepSoundId::WetStep);
        assert!((blend.grip - (0.25 * 1.0 + 0.75 * 0.48)).abs() < 1e-6);
        let tied = interaction.sample([0.5, 0.5, 0.0, 0.0]).unwrap();
        assert_eq!(tied.surface, SurfaceKind::Soil);
    }

    #[test]
    fn footsteps_follow_grounded_distance_and_alternate_feet() {
        let mut interaction = SurfaceInteraction::with_defaults().unwrap();
        let blend = interaction.sample([1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(interaction.advance(blend, 0.4, true).is_none());
        assert!(interaction.advance(blend, 0.5, false).is_none());
        let first = interaction.advance(blend, 0.4, true).unwrap();
        let second = interaction.advance(blend, 0.8, true).unwrap();
        assert_eq!((first.foot, second.foot), (Foot::Left, Foot::Right));
        assert_eq!(first.sound, FootstepSoundId::SoftStep);
    }

    #[test]
    fn invalid_weights_and_tuning_are_rejected() {
        let interaction = SurfaceInteraction::with_defaults().unwrap();
        assert!(interaction.sample([0.0; 4]).is_none());
        assert!(interaction.sample([f32::NAN, 0.0, 0.0, 0.0]).is_none());
        assert!(SurfaceInteractionSettings::from_json("{} malformed").is_err());
    }
}
