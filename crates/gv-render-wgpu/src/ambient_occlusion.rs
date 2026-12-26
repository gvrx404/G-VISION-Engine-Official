//! Depth-based screen-space horizon ambient occlusion.
use crate::GpuError;
use gv_render::Camera;
use wgpu::*;

/// Number of horizon samples per direction and side.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum OcclusionQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl OcclusionQuality {
    fn steps(self) -> u32 {
        match self {
            Self::Low => 2,
            Self::Medium => 4,
            Self::High => 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AmbientOcclusionConfig {
    pub radius: f32,
    pub strength: f32,
    pub bias: f32,
}

impl Default for AmbientOcclusionConfig {
    fn default() -> Self {
        Self { radius: 1., strength: 1.5, bias: 0.05 }
    }
}

impl AmbientOcclusionConfig {
    pub fn is_valid(self) -> bool {
        (0.01..=100.).contains(&self.radius) && (0. ..=3.).contains(&self.strength) && (0. ..=1.).contains(&self.bias)
    }
}

pub(crate) struct AoTarget {
    _texture: Texture,
    pub(crate) view: TextureView,
}

impl AoTarget {
    pub(crate) fn new(device: &Device, size: [u32; 2], enabled: bool) -> Self {
        let size = if enabled { size } else { [1, 1] };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("ambient occlusion"),
            size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self { _texture: texture, view }
    }
}

pub(crate) struct AmbientOcclusion {
    pipeline: ComputePipeline,
    params: Buffer,
    binding: Option<BindGroup>,
    config: Option<AmbientOcclusionConfig>,
    quality: OcclusionQuality,
}

impl AmbientOcclusion {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn new(device: &Device) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("horizon occlusion"),
            source: ShaderSource::Wgsl(include_str!("ambient_occlusion.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("horizon occlusion"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("occlusion parameters"),
            size: 208,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, params, binding: None, config: None, quality: OcclusionQuality::default() }
    }

    pub(crate) fn bind(&mut self, device: &Device, depth: &TextureView, surface: &TextureView, target: &AoTarget) {
        self.binding = Some(device.create_bind_group(&BindGroupDescriptor {
            label: Some("occlusion inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(depth) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&target.view) },
                BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(surface) },
            ],
        }));
    }

    pub(crate) fn quality(&self) -> OcclusionQuality {
        self.quality
    }

    pub(crate) fn set_quality(&mut self, quality: OcclusionQuality) {
        self.quality = quality;
    }

    pub(crate) fn configure(&mut self, config: Option<AmbientOcclusionConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !c.is_valid()) {
            return Err(GpuError::Frame("invalid ambient occlusion settings"));
        }
        self.config = config;
        Ok(())
    }

    pub(crate) fn enabled(&self) -> bool {
        self.config.is_some_and(|c| c.strength > 0.)
    }

    pub(crate) fn config(&self) -> Option<AmbientOcclusionConfig> {
        self.config
    }

    pub(crate) fn prepare(&self, queue: &Queue, camera: Camera) -> Result<(), GpuError> {
        let Some(c) = self.config else {
            return Ok(());
        };
        let inverse = camera.projection.inverse();
        if !camera.projection.is_finite() || !inverse.is_finite() || !camera.view.is_finite() {
            return Err(GpuError::Frame("invalid occlusion projection"));
        }
        let mut data = [0f32; 52];
        data[..16].copy_from_slice(&camera.projection.to_cols_array());
        data[16..32].copy_from_slice(&inverse.to_cols_array());
        data[32..36].copy_from_slice(&[c.radius, c.strength, c.bias, self.quality.steps() as f32]);
        data[36..52].copy_from_slice(&camera.view.to_cols_array());
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        Ok(())
    }

    pub(crate) fn encode(&self, encoder: &mut CommandEncoder, size: [u32; 2]) {
        if !self.enabled() {
            return;
        }
        if let Some(binding) = &self.binding {
            let mut pass = encoder
                .begin_compute_pass(&ComputePassDescriptor { label: Some("horizon occlusion"), ..Default::default() });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occlusion_quality_bounds_sampling_cost() {
        assert_eq!(OcclusionQuality::Low.steps(), 2);
        assert_eq!(OcclusionQuality::default().steps(), 4);
        assert_eq!(OcclusionQuality::High.steps(), 8);
    }

    #[test]
    fn occlusion_settings_reject_invalid_values() {
        let config = AmbientOcclusionConfig::default();
        assert!(config.is_valid());
        assert!(!AmbientOcclusionConfig { radius: 0., ..config }.is_valid());
        assert!(!AmbientOcclusionConfig { strength: f32::NAN, ..config }.is_valid());
        assert!(!AmbientOcclusionConfig { bias: 2., ..config }.is_valid());
    }
}
