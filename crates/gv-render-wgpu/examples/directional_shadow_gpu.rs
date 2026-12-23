//! Render and inspect a directional cascade depth array.
use glam::{Mat4, Vec3};
use gv_render::shadow_cascades::{build_cascades, CascadeConfig};
use gv_render_wgpu::{
    shadow_cascades::{CascadeReceiver, CascadeShadowMap, RECEIVER_SHADER},
    GpuContext,
};
use std::time::{Duration, Instant};
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let config = CascadeConfig { near: 0.1, far: 20., count: 2, resolution: 64, split_lambda: 0., caster_padding: 10. };
    let cascades =
        build_cascades(config, Mat4::IDENTITY, Mat4::perspective_rh(1., 1., config.near, config.far), Vec3::Z)
            .map_err(|_| "invalid cascade projection")?;
    let maps = CascadeShadowMap::new(&gpu, config.count, config.resolution)?;
    maps.update(&gpu.queue, &cascades)?;
    let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var<uniform> matrix: mat4x4f;
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let points = array(vec3f(-2., -2., -5.), vec3f(2., -2., -5.), vec3f(0., 2., -5.));
                return matrix * vec4f(points[i], 1.);
            }
        "#
            .into(),
        ),
    });
    let layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(maps.matrix_layout())],
        immediate_size: 0,
    });
    let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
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
        for layer in 0..config.count as usize {
            let mut pass = maps.begin_pass(&mut encoder, layer).ok_or("invalid layer")?;
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, maps.matrix_binding(layer), &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
        if frame >= 3 {
            samples.push(format!("{:.6}", start.elapsed().as_secs_f64() * 1000.));
        }
    }
    let check = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var depths: texture_depth_2d_array;
            @group(0) @binding(1) var<storage, read_write> result: array<f32>;
            @compute @workgroup_size(1) fn main() { result[0] = textureLoad(depths, vec2i(32, 32), 0, 0); }
        "#
            .into(),
        ),
    });
    let compute = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &check,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let result = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 8,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 8,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &compute.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(maps.array_view()) },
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
    encoder.copy_buffer_to_buffer(&result, 0, &read, 0, 4);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = read.slice(..).get_mapped_range()?;
    let depth = bytemuck::cast_slice::<u8, f32>(&bytes)[0];
    assert!((0.0..1.0).contains(&depth), "missing shadow depth");
    drop(bytes);
    read.unmap();
    let receiver = CascadeReceiver::new(&gpu, &maps);
    receiver.update(&gpu.queue, Mat4::IDENTITY, &cascades, 0.2, 0.001, 0)?;
    let source = format!(
        r#"{RECEIVER_SHADER}
        @group(1) @binding(0) var<storage, read_write> results: array<f32>;
        @compute @workgroup_size(1) fn main() {{
            results[0] = shadow_visibility(vec3f(0., 0., -6.));
            results[1] = shadow_visibility(vec3f(0., 0., -4.));
        }}
    "#
    );
    let shader = gpu
        .device
        .create_shader_module(ShaderModuleDescriptor { label: None, source: ShaderSource::Wgsl(source.into()) });
    let result_layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(receiver.layout()), Some(&result_layout)],
        immediate_size: 0,
    });
    let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let result_binding = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &result_layout,
        entries: &[BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, receiver.binding(), &[]);
        pass.set_bind_group(1, &result_binding, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&result, 0, &read, 0, 8);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = read.slice(..).get_mapped_range()?;
    let visibility = bytemuck::cast_slice::<u8, f32>(&bytes);
    assert_eq!(visibility, &[0., 1.], "shadow receiver must distinguish occluded and lit points");
    drop(bytes);
    read.unmap();
    println!(
        "{{\"workload\":\"cascade-depth-two-64-v1\",\"center_depth\":{depth},\"wall_ms\":[{}]}}",
        samples.join(",")
    );
    Ok(())
}
