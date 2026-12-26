//! Verify environment cube, BRDF and reflection-probe GPU memory accounting.
use glam::Vec3;
use gv_render::environment::{EnvironmentBake, EnvironmentConfig};
use gv_render::reflection_probes::ReflectionVolume;
use gv_render_wgpu::{ForwardRenderer, GpuContext, ReflectionProbe};
use wgpu::TextureFormat;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless_profiled()?;
    let adapter = gpu.adapter_name();
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 32, 32)?;
    let default_bytes = renderer.environment_memory_bytes();
    let bake =
        EnvironmentBake::from_fn(EnvironmentConfig { face_size: 8, brdf_size: 16, samples: 16 }, |_| Vec3::splat(0.4))
            .expect("valid deterministic environment config");
    renderer.set_environment(Some(&bake), 1.)?;
    let baked_bytes = renderer.environment_memory_bytes();
    let volume =
        ReflectionVolume { min: Vec3::splat(-2.), max: Vec3::splat(2.), capture: Vec3::ZERO, blend_distance: 0.25 };
    renderer.set_reflection_probes(&[ReflectionProbe { volume, bake: &bake, intensity: 1. }])?;
    let probe_bytes = renderer.environment_memory_bytes();
    renderer.set_reflection_probes(&[])?;
    let after_probe_bytes = renderer.environment_memory_bytes();
    let passed =
        default_bytes == 9232 && baked_bytes == 7120 && probe_bytes == 11152 && after_probe_bytes == baked_bytes;
    println!(
        "{{\"adapter\":\"{adapter}\",\"default_bytes\":{default_bytes},\"baked_environment_bytes\":{baked_bytes},\"one_probe_bytes\":{probe_bytes},\"after_probe_removal_bytes\":{after_probe_bytes},\"passed\":{passed}}}"
    );
    if !passed {
        return Err("environment lighting byte accounting mismatch".into());
    }
    Ok(())
}
