//! Verify indexed materials and measure synchronous submission.
use gv_render_wgpu::{
    material_table::{GpuMaterial, MaterialMipGenerator, MaterialTable},
    GpuContext,
};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let table = MaterialTable::new(&gpu.device, 2, 2, 2, 2)?;
    let material = |layer| GpuMaterial { base_color: [1.; 4], factors: [0.; 4], texture_layer: layer, padding: [0; 3] };
    table.upload_records(&gpu.queue, &[material(0), material(1)])?;
    table.upload_layer(&gpu.queue, 0, &[255, 0, 0, 255].repeat(4))?;
    table.upload_layer(&gpu.queue, 1, &[0, 255, 0, 255].repeat(4))?;
    let mips = MaterialMipGenerator::new(&gpu)?;
    table.generate_mips(&gpu, &mips, 0)?;
    table.generate_mips(&gpu, &mips, 1)?;
    assert!(table.upload_records(&gpu.queue, &[material(2)]).is_err());
    assert!(table.upload_layer(&gpu.queue, 0, &[0]).is_err());
    let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: Some("material table"),
        source: ShaderSource::Wgsl(include_str!("material_table.wgsl").into()),
    });
    let targets =
        [Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: ColorWrites::ALL })];
    let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });
    let bindings = table.bind(&gpu.device, &pipeline.get_bind_group_layout(0));
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d { width: 64, height: 32, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let mut samples = Vec::new();
    for frame in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let attachments = [Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
            })];
            let mut pass = encoder
                .begin_render_pass(&RenderPassDescriptor { color_attachments: &attachments, ..Default::default() });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.draw(0..6, 0..2);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 256 * 32,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &read,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        Extent3d { width: 64, height: 32, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let pixels = read.slice(..).get_mapped_range()?;
    assert_eq!(&pixels[16 * 256 + 16 * 4..16 * 256 + 16 * 4 + 4], &[255, 0, 0, 255]);
    assert_eq!(&pixels[16 * 256 + 48 * 4..16 * 256 + 48 * 4 + 4], &[0, 255, 0, 255]);
    drop(pixels);
    read.unmap();
    println!("{{\"workload\":\"material-table-two-layers-v1\",\"submit_wait_ms\":[{}]}}", samples.join(","));
    Ok(())
}
