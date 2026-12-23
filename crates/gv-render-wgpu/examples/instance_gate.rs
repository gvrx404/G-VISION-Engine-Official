//! Synthetic 1,001,000 visible triangle instances, GPU culled and drawn indirectly.
use glam::{Mat4, Vec3};
use gv_render_wgpu::{gpu_culling::GpuFrustumCuller, GpuContext};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const COUNT: u32 = 1_001_000;
    let gpu = GpuContext::headless_profiled()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let timed = gpu.device.features().contains(Features::TIMESTAMP_QUERY);
    let culler = GpuFrustumCuller::new(&gpu.device, COUNT)?;
    let bounds: Vec<_> = (0..COUNT)
        .map(|id| {
            let center = Vec3::new(
                ((id % 1001) as f32 + 0.5) / 1001. * 1.96 - 0.98,
                ((id / 1001) as f32 + 0.5) / 1000. * 1.96 - 0.98,
                0.5,
            );
            (center - Vec3::splat(0.0008), center + Vec3::splat(0.0008))
        })
        .collect();
    culler.upload_bounds(&gpu.queue, &bounds)?;
    drop(bounds);
    let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: Some("instance gate"),
        source: ShaderSource::Wgsl(include_str!("instance_gate.wgsl").into()),
    });
    let targets = [Some(ColorTargetState::from(TextureFormat::Rgba8Unorm))];
    let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("instance gate"),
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
    let layout = pipeline.get_bind_group_layout(0);
    let bind = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[BindGroupEntry { binding: 0, resource: culler.visible_indices().as_entire_binding() }],
    });
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("instance gate output"),
        size: Extent3d { width: 1024, height: 1024, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = image.create_view(&Default::default());
    let queries = timed
        .then(|| gpu.device.create_query_set(&QuerySetDescriptor { label: None, ty: QueryType::Timestamp, count: 2 }));
    let resolve = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 32,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut wall = Vec::new();
    let mut render = Vec::new();
    for frame in 0..15 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, COUNT, 3)?;
        {
            let attachments = [Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
            })];
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("instance gate"),
                color_attachments: &attachments,
                timestamp_writes: queries.as_ref().map(|query_set| RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw_indirect(culler.indirect_args(), 0);
        }
        if let Some(q) = &queries {
            encoder.resolve_query_set(q, 0..2, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, 16);
        }
        encoder.copy_buffer_to_buffer(culler.indirect_args(), 0, &read, 16, 16);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(60)) })?;
        rx.recv_timeout(Duration::from_secs(60))??;
        let bytes = read.slice(..).get_mapped_range()?;
        let args = bytemuck::cast_slice::<u8, u32>(&bytes[16..32]);
        if args[0] != 3 || args[1] != COUNT {
            return Err(format!("unexpected draw arguments {args:?}").into());
        }
        if queries.is_some() {
            let ticks = bytemuck::cast_slice::<u8, u64>(&bytes[..16]);
            let elapsed = ticks[1].checked_sub(ticks[0]).ok_or("invalid timestamp order")?;
            if frame >= 3 {
                render
                    .push(format!("{:.6}", elapsed as f64 * f64::from(gpu.queue.get_timestamp_period()) / 1_000_000.));
            }
        }
        drop(bytes);
        read.unmap();
        if frame >= 3 {
            wall.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    let gpu_times = if timed { format!("[{}]", render.join(",")) } else { "null".into() };
    println!("{{\"workload\":\"visible-triangles-1001000-v1\",\"visible\":{COUNT},\"wall_ms\":[{}],\"render_gpu_ms\":{gpu_times}}}", wall.join(","));
    Ok(())
}
