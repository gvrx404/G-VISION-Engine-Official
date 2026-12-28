use glam::Vec3;
use gv_core::scene::{PointSettings, SceneToneMapper, SpotSettings};
use gv_render_wgpu::{PointLight, SpotLight, ToneMapper};

pub(super) fn renderer_tone_mapper(mapper: SceneToneMapper) -> ToneMapper {
    match mapper {
        SceneToneMapper::Filmic => ToneMapper::Filmic,
        SceneToneMapper::Reinhard => ToneMapper::Reinhard,
        SceneToneMapper::Linear => ToneMapper::Linear,
    }
}

pub(super) fn point_light(settings: PointSettings) -> Option<PointLight> {
    settings.enabled.then_some(PointLight {
        position: settings.position,
        radiance: settings.color * settings.intensity,
        radius: settings.radius,
    })
}

pub(super) fn spot_light(settings: SpotSettings) -> Option<SpotLight> {
    let azimuth = settings.azimuth.to_radians();
    let elevation = settings.elevation.to_radians();
    settings.enabled.then_some(SpotLight {
        position: settings.position,
        direction: Vec3::new(elevation.cos() * azimuth.cos(), elevation.sin(), elevation.cos() * azimuth.sin()),
        radiance: settings.color * settings.intensity,
        range: settings.range,
        inner_angle: settings.inner_angle.to_radians(),
        outer_angle: settings.outer_angle.to_radians(),
    })
}
