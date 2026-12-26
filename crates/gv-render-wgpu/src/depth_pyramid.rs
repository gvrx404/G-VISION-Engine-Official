//! Conservative max-depth pyramid for conventional depth buffers (near 0, far 1).
use wgpu::*;

struct Level {
    texture: Texture,
    view: TextureView,
    bind: BindGroup,
    size: [u32; 2],
}

pub struct DepthPyramid {
    source_size: [u32; 2],
    levels: Vec<Level>,
    first: ComputePipeline,
    reduce: ComputePipeline,
}

impl DepthPyramid {
    /// Source must be a single-sample depth texture view of the supplied dimensions.
    pub fn new(device: &Device, source: &TextureView, width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 || width.max(height) > device.limits().max_texture_dimension_2d {
            return None;
        }
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("depth pyramid"),
            source: ShaderSource::Wgsl(include_str!("depth_pyramid.wgsl").into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("depth pyramid"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let first = pipeline("from_depth");
        let reduce = pipeline("reduce");
        let mut levels: Vec<Level> = Vec::new();
        let (mut w, mut h) = (width, height);
        loop {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("depth pyramid level"),
                size: Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R32Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let (pipe, input, binding) = match levels.last() {
                Some(level) => (&reduce, &level.view, 2),
                None => (&first, source, 0),
            };
            let bind = device.create_bind_group(&BindGroupDescriptor {
                label: Some("depth pyramid level"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry { binding, resource: BindingResource::TextureView(input) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&view) },
                ],
            });
            levels.push(Level { texture, view, bind, size: [w, h] });
            if w == 1 && h == 1 {
                break;
            }
        }
        Some(Self { source_size: [width, height], levels, first, reduce })
    }

    pub fn encode(&self, encoder: &mut CommandEncoder) {
        for (index, level) in self.levels.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("depth pyramid level"),
                ..Default::default()
            });
            pass.set_pipeline(if index == 0 { &self.first } else { &self.reduce });
            pass.set_bind_group(0, &level.bind, &[]);
            pass.dispatch_workgroups(level.size[0].div_ceil(8), level.size[1].div_ceil(8), 1);
        }
    }

    pub fn level(&self, index: usize) -> Option<(&Texture, &TextureView, [u32; 2])> {
        self.levels.get(index).map(|l| (&l.texture, &l.view, l.size))
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub fn source_size(&self) -> [u32; 2] {
        self.source_size
    }

    pub fn memory_bytes(&self) -> u64 {
        self.levels.iter().fold(0u64, |total, level| {
            total.saturating_add(u64::from(level.size[0]).saturating_mul(u64::from(level.size[1])).saturating_mul(4))
        })
    }

    /// CPU capacity retained for level texture and bind-group handles.
    pub(crate) fn cpu_memory_bytes(&self) -> usize {
        self.levels.capacity().saturating_mul(std::mem::size_of::<Level>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use std::time::Duration;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn odd_dimensions_preserve_farthest_depth() {
        let gpu = GpuContext::headless().unwrap();
        let depth = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 5, height: 3, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = depth.create_view(&Default::default());
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(
                r#"
                @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                    let p = array<vec2<f32>, 3>(vec2<f32>(-1., -1.), vec2<f32>(3., -1.), vec2<f32>(-1., 3.));
                    return vec4<f32>(p[i], 0., 1.);
                }
                @fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
                    return (floor(p.x) + floor(p.y) * 5.) / 14.;
                }
            "#
                .into(),
            ),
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
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let pyramid = DepthPyramid::new(&gpu.device, &view, 5, 3).unwrap();
        assert_eq!(pyramid.level_count(), 3);
        assert_eq!(pyramid.level(0).unwrap().2, [3, 2]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        pyramid.encode(&mut encoder);
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 256,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            pyramid.level(2).unwrap().0.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
            },
            Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        assert!((f32::from_le_bytes(bytes[..4].try_into().unwrap()) - 1.).abs() < 0.0001);
    }
}
