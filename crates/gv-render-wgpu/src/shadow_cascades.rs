//! Directional depth-array resources for the cascade projection builder.
use crate::{GpuContext, GpuError};
use glam::Mat4;
use gv_render::shadow_cascades::ShadowCascade;
use wgpu::*;

/// WGSL receiver functions with bindings at group 0, bindings 0 and 1.
pub const RECEIVER_SHADER: &str =
    concat!(include_str!("cascade_receiver.wgsl"), "\n", include_str!("cascade_sampling.wgsl"));

pub struct CascadeReceiver {
    params: Buffer,
    layout: BindGroupLayout,
    binding: BindGroup,
    count: usize,
    depth: TextureView,
}

impl CascadeReceiver {
    pub fn memory_bytes(&self) -> u64 {
        self.params.size()
    }

    pub fn new(gpu: &GpuContext, maps: &CascadeShadowMap) -> Self {
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("cascade receiver parameters"),
            size: 352,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("cascade receiver layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("cascade receiver"),
            layout: &layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(maps.array_view()) },
                BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
            ],
        });
        Self { params, layout, binding, count: maps.layers.len(), depth: maps.array_view().clone() }
    }

    pub fn layout(&self) -> &BindGroupLayout {
        &self.layout
    }
    pub fn binding(&self) -> &BindGroup {
        &self.binding
    }

    pub(crate) fn scene_entries(&self) -> [BindGroupEntry<'_>; 2] {
        [
            BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&self.depth) },
            BindGroupEntry { binding: 6, resource: self.params.as_entire_binding() },
        ]
    }

    /// Upload receiver matrices and PCF settings before submitting a sampling pass.
    pub fn update(
        &self,
        queue: &Queue,
        view: Mat4,
        cascades: &[ShadowCascade],
        blend: f32,
        bias: f32,
        radius: u32,
    ) -> Result<(), GpuError> {
        if cascades.len() != self.count
            || !view.is_finite()
            || !blend.is_finite()
            || !(0. ..=1.).contains(&blend)
            || !bias.is_finite()
            || bias < 0.
            || radius > 3
            || cascades.iter().any(|c| !c.light_view_projection.is_finite() || !c.far.is_finite() || c.far <= 0.)
            || cascades.windows(2).any(|c| c[0].far >= c[1].far)
        {
            return Err(GpuError::Frame("invalid cascade receiver parameters"));
        }
        let mut data = [0f32; 88];
        data[..16].copy_from_slice(&view.to_cols_array());
        for i in 0..4 {
            data[16 + i * 16..32 + i * 16].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
        }
        for (i, cascade) in cascades.iter().enumerate() {
            data[16 + i * 16..32 + i * 16].copy_from_slice(&cascade.light_view_projection.to_cols_array());
            data[80 + i] = cascade.far;
        }
        data[84..88].copy_from_slice(&[self.count as f32, blend, bias, radius as f32]);
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        Ok(())
    }
}

pub struct CascadeShadowMap {
    _texture: Texture,
    allocated_bytes: u64,
    array: TextureView,
    layers: Vec<TextureView>,
    matrices: Vec<Buffer>,
    bindings: Vec<BindGroup>,
    layout: BindGroupLayout,
}

impl CascadeShadowMap {
    pub(crate) fn cpu_memory_bytes(&self) -> usize {
        self.layers
            .capacity()
            .saturating_mul(std::mem::size_of::<TextureView>())
            .saturating_add(self.matrices.capacity().saturating_mul(std::mem::size_of::<Buffer>()))
            .saturating_add(self.bindings.capacity().saturating_mul(std::mem::size_of::<BindGroup>()))
    }

    pub fn matrix_buffer_bytes(&self) -> u64 {
        self.matrices.iter().fold(0u64, |total, buffer| total.saturating_add(buffer.size()))
    }

    /// Create a depth array and a vertex-visible matrix layout for each cascade.
    pub fn new(gpu: &GpuContext, count: u32, resolution: u32) -> Result<Self, GpuError> {
        let limits = gpu.device.limits();
        if !(1..=4).contains(&count)
            || resolution < 2
            || resolution > limits.max_texture_dimension_2d
            || count > limits.max_texture_array_layers
        {
            return Err(GpuError::Frame("invalid shadow cascade dimensions"));
        }
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("directional shadow cascades"),
            size: Extent3d { width: resolution, height: resolution, depth_or_array_layers: count },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let array = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        let layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("cascade matrix layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let mut layers = Vec::new();
        let mut matrices = Vec::new();
        let mut bindings = Vec::new();
        for layer in 0..count {
            layers.push(texture.create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            }));
            let matrix = gpu.device.create_buffer(&BufferDescriptor {
                label: Some("cascade matrix"),
                size: 64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            bindings.push(gpu.device.create_bind_group(&BindGroupDescriptor {
                label: Some("cascade matrix"),
                layout: &layout,
                entries: &[BindGroupEntry { binding: 0, resource: matrix.as_entire_binding() }],
            }));
            matrices.push(matrix);
        }
        let allocated_bytes = u64::from(resolution) * u64::from(resolution) * u64::from(count) * 4;
        Ok(Self { _texture: texture, allocated_bytes, array, layers, matrices, bindings, layout })
    }

    /// Logical Depth32Float texel storage for all cascade layers.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Layout shared by all cascade depth passes.
    pub fn matrix_layout(&self) -> &BindGroupLayout {
        &self.layout
    }

    pub fn array_view(&self) -> &TextureView {
        &self.array
    }

    pub fn update(&self, queue: &Queue, cascades: &[ShadowCascade]) -> Result<(), GpuError> {
        if cascades.len() != self.matrices.len() || cascades.iter().any(|c| !c.light_view_projection.is_finite()) {
            return Err(GpuError::Frame("invalid shadow cascade matrices"));
        }
        for (buffer, cascade) in self.matrices.iter().zip(cascades) {
            let matrix: [f32; 16] = Mat4::to_cols_array(&cascade.light_view_projection);
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&matrix));
        }
        Ok(())
    }

    /// Begin a cleared depth pass. Bind `matrix_binding(layer)` at group 0 for the depth shader.
    pub fn begin_pass<'a>(&'a self, encoder: &'a mut CommandEncoder, layer: usize) -> Option<RenderPass<'a>> {
        let view = self.layers.get(layer)?;
        Some(encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("directional cascade depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        }))
    }

    pub fn matrix_binding(&self, layer: usize) -> Option<&BindGroup> {
        self.bindings.get(layer)
    }
}
