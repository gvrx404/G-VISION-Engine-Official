//! Verify isolated depth clears and measure two atlas tile passes.
use gv_render::shadow_atlas::{LocalShadowKind, ShadowAtlas, ShadowRequest};
use gv_render_wgpu::{
    shadow_atlas::{LocalShadowAtlas, LOCAL_SHADOW_SAMPLING},
    GpuContext,
};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let mut allocator = ShadowAtlas::new(256, 64, 2).map_err(|_| "invalid atlas")?;
    allocator
        .reconcile(&[
            ShadowRequest { light_id: 0, kind: LocalShadowKind::Spot, tile_size: 64 },
            ShadowRequest { light_id: 1, kind: LocalShadowKind::Spot, tile_size: 64 },
        ])
        .map_err(|_| "atlas full")?;
    let tiles = [allocator.tiles(0).unwrap()[0], allocator.tiles(1).unwrap()[0]];
    let atlas = LocalShadowAtlas::new(&gpu, allocator.size())?;
    let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: None, source: ShaderSource::Wgsl(r#"
            @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> @builtin(position) vec4f {
                let p = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
                return vec4f(p[i], 0.25 + f32(instance) * 0.25, 1.);
            }
        "#.into()),
    });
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
        multisample: Default::default(),
        fragment: None,
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    });
    let mut samples = Vec::new();
    for frame in 0..13 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for (i, tile) in tiles.iter().enumerate() {
            let mut pass = atlas.begin_tile(&mut encoder, *tile)?;
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, i as u32..i as u32 + 1);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    drop(atlas.begin_tile(&mut encoder, tiles[0])?);
    gpu.queue.submit([encoder.finish()]);
    let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            format!(
                r#"{}
            @group(0) @binding(0) var atlas: texture_depth_2d;
            @group(0) @binding(1) var<storage, read_write> result: array<f32>;
            @compute @workgroup_size(1) fn main() {{
                result[0] = textureLoad(atlas, vec2i(32,32), 0);
                result[1] = textureLoad(atlas, vec2i(96,32), 0);
                result[2] = textureLoad(atlas, vec2i(64,32), 0);
                let identity = mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.), vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.));
                result[3] = local_shadow_visibility(atlas, vec3f(0.,0.,0.6), identity, vec4u(66,2,60,60), 0., 3u);
                result[4] = local_shadow_visibility(atlas, vec3f(0.99,0.,0.4), identity, vec4u(66,2,60,60), 0., 3u);
            }}
        "#,
                LOCAL_SHADOW_SAMPLING
            )
            .into(),
        ),
    });
    let compute = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let result = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 20,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 20,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &compute.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(atlas.view()) },
            BindGroupEntry { binding: 1, resource: result.as_entire_binding() },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.set_bind_group(0, &binding, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&result, 0, &read, 0, 20);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = read.slice(..).get_mapped_range()?;
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&bytes), &[1., 0.5, 1., 0., 1.]);
    println!("{{\"workload\":\"local-atlas-two-tiles-v1\",\"wall_ms\":[{}]}}", samples.join(","));
    Ok(())
}
