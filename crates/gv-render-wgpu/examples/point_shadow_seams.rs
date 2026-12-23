//! Verify point-shadow filtering across a cube-face boundary.
use glam::Vec3;
use gv_render::shadow_atlas::{point_shadow_matrices, LocalShadowKind, ShadowAtlas, ShadowRequest};
use gv_render_wgpu::{shadow_atlas::LocalShadowAtlas, GpuContext};
use std::time::Duration;
use wgpu::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    eprintln!("Adapter: {}", gpu.adapter_name());
    let mut allocator = ShadowAtlas::new(256, 64, 2).map_err(|_| "invalid atlas")?;
    allocator
        .reconcile(&[ShadowRequest { light_id: 0, kind: LocalShadowKind::Point, tile_size: 64 }])
        .map_err(|_| "atlas full")?;
    let tiles = allocator.tiles(0).ok_or("missing tiles")?;
    let matrices = point_shadow_matrices(Vec3::ZERO, 0.1, 10.).map_err(|_| "invalid projection")?;
    let atlas = LocalShadowAtlas::new(&gpu, 256)?;
    let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            r#"
            struct Vertex { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) face: u32 }
            @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) face: u32) -> Vertex {
                let p = array(vec2f(-1.,-1.), vec2f(3.,-1.), vec2f(-1.,3.));
                return Vertex(vec4f(p[i], 0., 1.), face);
            }
            @fragment fn fs(v: Vertex) -> @builtin(frag_depth) f32 {
                return select(0.2, 1., v.face == 5u);
            }
        "#
            .into(),
        ),
    });
    let render = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: Default::default(),
        multisample: Default::default(),
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for (face, tile) in tiles.iter().enumerate() {
        let mut pass = atlas.begin_tile(&mut encoder, *tile)?;
        pass.set_pipeline(&render);
        pass.draw(0..3, face as u32..face as u32 + 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let mut records = [0u32; 124];
    for (face, (matrix, tile)) in matrices.iter().zip(tiles).enumerate() {
        let offset = face * 20;
        records[offset..offset + 16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
        records[offset + 16..offset + 20].copy_from_slice(&tile.interior());
    }
    records[120..124].copy_from_slice(&[0f32.to_bits(), 3f32.to_bits(), 0f32.to_bits(), 1f32.to_bits()]);
    let table = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 496,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&table, 0, bytemuck::cast_slice(&records));
    let source = format!(
        r#"
        struct Surface {{ world: vec3f, normal: vec3f }}
        {}
        @group(0) @binding(0) var<storage, read_write> result: array<f32>;
        @compute @workgroup_size(1) fn main() {{
            result[0] = point_shadow_visibility(Surface(vec3f(1.,0.,-0.8), vec3f(0.)), 1., vec3f(0.));
            result[1] = point_shadow_visibility(Surface(vec3f(1.,0.,-0.999), vec3f(0.)), 1., vec3f(0.));
            result[2] = point_shadow_visibility(Surface(vec3f(0.999,0.,-1.), vec3f(0.)), 1., vec3f(0.));
            result[3] = point_shadow_visibility(Surface(vec3f(0.8,0.,-1.), vec3f(0.)), 1., vec3f(0.));
        }}
    "#,
        include_str!("../src/cluster_shadow.wgsl")
    );
    let shader = gpu
        .device
        .create_shader_module(ShaderModuleDescriptor { label: None, source: ShaderSource::Wgsl(source.into()) });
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
        size: 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let output = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &compute.get_bind_group_layout(0),
        entries: &[BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
    });
    let shadows = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &compute.get_bind_group_layout(1),
        entries: &[
            BindGroupEntry { binding: 9, resource: BindingResource::TextureView(atlas.view()) },
            BindGroupEntry { binding: 10, resource: table.as_entire_binding() },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.set_bind_group(0, &output, &[]);
        pass.set_bind_group(1, &shadows, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&result, 0, &read, 0, 16);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })?;
    rx.recv_timeout(Duration::from_secs(20))??;
    let bytes = read.slice(..).get_mapped_range()?;
    let values = bytemuck::cast_slice::<u8, f32>(&bytes);
    assert_eq!(values[0], 0.);
    assert!(values[1] > 0. && values[1] < 1., "positive face seam: {values:?}");
    assert!(values[2] > 0. && values[2] < 1., "negative face seam: {values:?}");
    assert_eq!(values[3], 1.);
    println!("Seam visibility: {values:?}");
    Ok(())
}
