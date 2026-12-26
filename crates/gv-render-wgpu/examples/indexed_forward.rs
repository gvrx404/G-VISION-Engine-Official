//! Measure the forward path with indexed mesh materials.
use glam::{Mat4, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    material_table::{GpuMaterial, MaterialTable, PbrMap},
    ForwardRenderer, GpuContext, MeshDraw, MeshVertex,
};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    let device = gpu.device.clone();
    eprintln!("Adapter: {}", gpu.adapter_name());
    let output = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let pbr_maps = std::env::var_os("GV_INDEXED_PBR").is_some();
    let mut table = MaterialTable::new(&gpu.device, 2, 2, 2, 2)?;
    if pbr_maps {
        table.enable_pbr_maps(&gpu.device);
    }
    table.upload_records(
        &gpu.queue,
        &[
            GpuMaterial::new([1., 0.2, 0.1, 1.], [1., 1., 1., 0.], 0)
                .with_map_enabled(PbrMap::MetallicRoughness, pbr_maps)
                .with_map_enabled(PbrMap::Normal, pbr_maps)
                .with_map_enabled(PbrMap::Emissive, pbr_maps)
                .with_map_enabled(PbrMap::Occlusion, pbr_maps),
            GpuMaterial::new([0.1, 1., 0.2, 1.], [1., 1., 1., 0.], 1)
                .with_map_enabled(PbrMap::MetallicRoughness, pbr_maps)
                .with_map_enabled(PbrMap::Normal, pbr_maps)
                .with_map_enabled(PbrMap::Emissive, pbr_maps)
                .with_map_enabled(PbrMap::Occlusion, pbr_maps),
        ],
    )?;
    for layer in 0..2 {
        table.upload_layer(&gpu.queue, layer, &[255; 16])?;
    }
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 256, 256)?;
    renderer.set_indexed_materials(Some(table))?;
    let material_gpu_payload_bytes = renderer.indexed_material_storage_bytes();
    for layer in 0..2 {
        renderer.upload_indexed_layer(layer, &[255; 16])?;
        if pbr_maps {
            for (map, pixel) in [
                (PbrMap::MetallicRoughness, [255, 255, 255, 255]),
                (PbrMap::Normal, [127, 127, 255, 255]),
                (PbrMap::Emissive, [255, 255, 255, 255]),
                (PbrMap::Occlusion, [255, 255, 255, 255]),
            ] {
                renderer.upload_indexed_map(map, layer, &pixel.repeat(4))?;
            }
        }
    }
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            let px = x as f32 / 8. - 1.;
            let py = y as f32 / 8. - 1.;
            let start = vertices.len() as u32;
            for position in [[px, py, 0.5], [px + 0.11, py, 0.5], [px, py + 0.11, 0.5]] {
                vertices.push(MeshVertex {
                    position,
                    normal: [0., 0., -1.],
                    material: [1., 1., 1., 0.],
                    alpha: [1., 0.],
                    pbr: [0., 1.],
                    map_factors: [1., 1.],
                    ..bytemuck::Zeroable::zeroed()
                });
            }
            indices.extend([start, start + 1, start + 2]);
        }
    }
    let draw = |indices| MeshDraw {
        indices,
        alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
        base_color: None,
        metallic_roughness: None,
        emissive: None,
        normal_map: None,
        ambient_occlusion: None,
    };
    renderer.upload_indexed_mesh_draws(&vertices, &indices, vec![(draw(0..384), 0), (draw(384..768), 1)])?;
    let mut samples = Vec::new();
    for frame_index in 0..23 {
        let start = Instant::now();
        {
            let mut frame = renderer.frame(&view);
            frame.begin_frame(Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::ZERO })?;
            frame.execute(&RenderGraph::forward())?;
            frame.end_frame()?;
        }
        device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame_index >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    println!(
        "{{\"workload\":\"indexed-forward-256-triangles-v1\",\"pbr_maps\":{pbr_maps},\"material_gpu_payload_bytes\":{material_gpu_payload_bytes},\"wall_ms\":[{}]}}",
        samples.join(",")
    );
    Ok(())
}
