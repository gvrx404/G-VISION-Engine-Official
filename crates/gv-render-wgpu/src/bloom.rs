//! Half-resolution HDR bloom with a soft threshold and separable Gaussian blur.
use crate::GpuError;
use wgpu::*;

#[derive(Clone, Copy, Debug)]
pub struct BloomConfig {
    pub threshold: f32,
    pub knee: f32,
    pub intensity: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self { threshold: 1., knee: 0.5, intensity: 0.15 }
    }
}

impl BloomConfig {
    pub fn is_valid(self) -> bool {
        (0. ..=10000.).contains(&self.threshold)
            && (0. ..=10000.).contains(&self.knee)
            && (0. ..=10.).contains(&self.intensity)
    }
}

pub(crate) struct BloomTargets {
    _a: Texture,
    _b: Texture,
    pub(crate) a: TextureView,
    b: TextureView,
    pub(crate) sampler: Sampler,
}

impl BloomTargets {
    pub(crate) fn new(device: &Device, width: u32, height: u32, enabled: bool) -> Self {
        let size = if enabled { [width.div_ceil(2), height.div_ceil(2)] } else { [1, 1] };
        let texture = || {
            device.create_texture(&TextureDescriptor {
                label: Some("bloom target"),
                size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let a = texture();
        let b = texture();
        let av = a.create_view(&Default::default());
        let bv = b.create_view(&Default::default());
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("bloom sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        Self { _a: a, _b: b, a: av, b: bv, sampler }
    }
}

pub(crate) struct Bloom {
    layout: BindGroupLayout,
    params: Buffer,
    extract: ComputePipeline,
    horizontal: ComputePipeline,
    vertical: ComputePipeline,
    bindings: Vec<BindGroup>,
    config: Option<BloomConfig>,
}

impl Bloom {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn cpu_memory_bytes(&self) -> usize {
        self.bindings.capacity().saturating_mul(std::mem::size_of::<BindGroup>())
    }

    pub(crate) fn new(device: &Device) -> Self {
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("bloom layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba16Float,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("bloom pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("bloom"),
            source: ShaderSource::Wgsl(include_str!("bloom.wgsl").into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let extract = pipeline("extract");
        let horizontal = pipeline("horizontal");
        let vertical = pipeline("vertical");
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("bloom parameters"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { layout, params, extract, horizontal, vertical, bindings: Vec::new(), config: None }
    }

    pub(crate) fn bind(&mut self, device: &Device, hdr: &TextureView, targets: &BloomTargets) {
        self.bindings = [(hdr, &targets.a), (&targets.a, &targets.b), (&targets.b, &targets.a)]
            .into_iter()
            .map(|(source, destination)| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some("bloom inputs"),
                    layout: &self.layout,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: BindingResource::TextureView(source) },
                        BindGroupEntry { binding: 1, resource: BindingResource::TextureView(destination) },
                        BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                    ],
                })
            })
            .collect();
    }

    pub(crate) fn configure(&mut self, queue: &Queue, config: Option<BloomConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !c.is_valid()) {
            return Err(GpuError::Frame("invalid bloom settings"));
        }
        self.config = config;
        if let Some(c) = config {
            queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&[c.threshold, c.knee, 0., 0.]));
        }
        Ok(())
    }

    pub(crate) fn intensity(&self) -> f32 {
        self.config.map_or(0., |c| c.intensity)
    }

    pub(crate) fn config(&self) -> Option<BloomConfig> {
        self.config
    }

    pub(crate) fn encode(&self, encoder: &mut CommandEncoder, size: [u32; 2]) {
        if self.intensity() == 0. {
            return;
        }
        for (pipeline, binding) in [&self.extract, &self.horizontal, &self.vertical].into_iter().zip(&self.bindings) {
            let mut pass =
                encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("bloom"), ..Default::default() });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(2).div_ceil(8), size[1].div_ceil(2).div_ceil(8), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_settings_validate_boundaries() {
        let config = BloomConfig::default();
        assert!(config.is_valid());
        assert!(BloomConfig { threshold: 0., knee: 10000., intensity: 10. }.is_valid());
        assert!(!BloomConfig { threshold: f32::NAN, ..config }.is_valid());
        assert!(!BloomConfig { intensity: -1., ..config }.is_valid());
    }
}
