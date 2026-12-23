use crate::{GpuContext, GpuError};
use wgpu::*;

const SHADER: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let points = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
    return vec4f(points[index], 0., 1.);
}

@fragment fn fs(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let input_size = textureDimensions(source);
    let output_size = max(input_size / 2u, vec2u(1u));
    let destination = vec2u(pixel.xy);
    let start = destination * input_size / output_size;
    let end = (destination + vec2u(1u)) * input_size / output_size;
    var sum = vec4f(0.);
    for (var y = start.y; y < end.y; y++) {
        for (var x = start.x; x < end.x; x++) {
            sum += textureLoad(source, vec2u(x, y), 0);
        }
    }
    let count = (end.x - start.x) * (end.y - start.y);
    return sum / f32(count);
}
"#;

pub(super) struct MipmapGenerator {
    srgb: RenderPipeline,
    linear: RenderPipeline,
}

impl MipmapGenerator {
    pub(super) fn new(gpu: &GpuContext) -> Result<Self, GpuError> {
        Ok(Self {
            srgb: Self::pipeline(gpu, TextureFormat::Rgba8UnormSrgb)?,
            linear: Self::pipeline(gpu, TextureFormat::Rgba8Unorm)?,
        })
    }

    fn pipeline(gpu: &GpuContext, format: TextureFormat) -> Result<RenderPipeline, GpuError> {
        let shader = gpu.shader("base color mipmaps", SHADER)?;
        let validation = gpu.device.push_error_scope(ErrorFilter::Validation);
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("base color mipmaps"),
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
                targets: &[Some(ColorTargetState::from(format))],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }
        Ok(pipeline)
    }

    pub(super) fn generate(&self, gpu: &GpuContext, texture: &Texture, levels: u32, srgb: bool) {
        self.generate_layer(gpu, texture, levels, srgb, 0);
    }

    pub(super) fn generate_layer(&self, gpu: &GpuContext, texture: &Texture, levels: u32, srgb: bool, layer: u32) {
        if levels <= 1 {
            return;
        }
        let pipeline = if srgb { &self.srgb } else { &self.linear };
        let layout = pipeline.get_bind_group_layout(0);
        let view = |level| {
            texture.create_view(&TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let mut encoder =
            gpu.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("base color mipmaps") });
        for level in 1..levels {
            let source = view(level - 1);
            let target = view(level);
            let input = gpu.device.create_bind_group(&BindGroupDescriptor {
                label: Some("previous base color mip"),
                layout: &layout,
                entries: &[BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&source) }],
            });
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("downsample base color"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &input, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
    }
}
