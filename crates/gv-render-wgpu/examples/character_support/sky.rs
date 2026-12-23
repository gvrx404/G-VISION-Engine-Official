//! Procedural atmosphere and environment lighting.
use glam::{DVec3, Vec3};
use gv_render::{
    atmosphere::Atmosphere,
    environment::{EnvironmentBake, EnvironmentConfig},
};
use gv_render_wgpu::ForwardRenderer;

pub fn configure(renderer: &mut ForwardRenderer) -> Result<(), Box<dyn std::error::Error>> {
    let sun = Vec3::new(0.45, 0.78, 0.42).normalize();
    let atmosphere = Atmosphere { solar_irradiance: DVec3::splat(15.), ..Default::default() };
    renderer.set_atmosphere(Some((atmosphere, 0.01, sun.as_dvec3())))?;
    let bake = EnvironmentBake::from_fn(EnvironmentConfig { face_size: 32, brdf_size: 32, samples: 64 }, |d| {
        let sky = Vec3::new(0.18, 0.32, 0.56) * d.y.max(0.);
        let ground = Vec3::new(0.10, 0.08, 0.05) * (-d.y).max(0.);
        Vec3::splat(0.12) + sky + ground + Vec3::splat(8.) * d.dot(sun).max(0.).powf(256.)
    })
    .map_err(|e| format!("Environment bake failed: {e:?}"))?;
    renderer.set_environment(Some(&bake), 1.)?;
    renderer.set_sun_light(sun, Vec3::new(3.2, 3.0, 2.7))?;
    Ok(())
}
