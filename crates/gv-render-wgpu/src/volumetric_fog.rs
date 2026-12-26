//! Depth-limited single-scattering height fog.
use crate::{GpuContext, GpuError, VolumeQuality};
use glam::{Mat4, Vec3};
use gv_render::Camera;
use wgpu::*;

#[derive(Debug, Clone, Copy)]
pub struct FogConfig {
    /// Extinction per meter at base height.
    pub density: f32,
    pub base_height: f32,
    /// Inverse meters.
    pub height_falloff: f32,
    pub max_distance: f32,
    pub anisotropy: f32,
    pub ambient: Vec3,
    /// Sample the single directional shadow map for light shafts.
    pub shadows: bool,
}

impl Default for FogConfig {
    fn default() -> Self {
        Self {
            density: 0.02,
            base_height: 0.,
            height_falloff: 0.1,
            max_distance: 100.,
            anisotropy: 0.6,
            ambient: Vec3::splat(0.08),
            shadows: true,
        }
    }
}

pub(crate) struct VolumetricFog {
    pipeline: RenderPipeline,
    params: Buffer,
    binding: BindGroup,
    config: Option<FogConfig>,
    quality: VolumeQuality,
}

impl VolumetricFog {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn new(
        gpu: &GpuContext,
        color: TextureFormat,
        depth: &TextureView,
        shadow: &TextureView,
    ) -> Result<Self, GpuError> {
        let shader = gpu.shader("volumetric fog", include_str!("volumetric_fog.wgsl"))?;
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("volumetric fog"),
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
                targets: &[Some(ColorTargetState {
                    format: color,
                    write_mask: ColorWrites::ALL,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::Zero,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    }),
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("fog parameters"),
            size: 224,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let binding = Self::binding(&gpu.device, &pipeline, &params, depth, shadow);
        Ok(Self { pipeline, params, binding, config: None, quality: VolumeQuality::default() })
    }

    fn binding(
        device: &Device,
        pipeline: &RenderPipeline,
        params: &Buffer,
        depth: &TextureView,
        shadow: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("fog inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(depth) },
                BindGroupEntry { binding: 2, resource: BindingResource::TextureView(shadow) },
            ],
        })
    }

    pub(crate) fn bind(&mut self, device: &Device, depth: &TextureView, shadow: &TextureView) {
        self.binding = Self::binding(device, &self.pipeline, &self.params, depth, shadow);
    }

    pub(crate) fn quality(&self) -> VolumeQuality {
        self.quality
    }

    pub(crate) fn set_quality(&mut self, quality: VolumeQuality) {
        self.quality = quality;
    }

    pub(crate) fn configure(&mut self, config: Option<FogConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| {
            !c.density.is_finite()
                || c.density < 0.
                || c.density > 10.
                || !c.base_height.is_finite()
                || !c.height_falloff.is_finite()
                || c.height_falloff < 0.
                || !c.max_distance.is_finite()
                || c.max_distance <= 0.
                || !c.anisotropy.is_finite()
                || c.anisotropy.abs() >= 0.95
                || !c.ambient.is_finite()
                || c.ambient.min_element() < 0.
        }) {
            return Err(GpuError::Frame("invalid volumetric fog"));
        }
        self.config = config;
        Ok(())
    }

    pub(crate) fn prepare(
        &self,
        queue: &Queue,
        camera: Camera,
        light: Mat4,
        sunlight: (Vec3, Vec3),
        single_shadow: bool,
        bias: f32,
    ) -> Result<(), GpuError> {
        let Some(c) = self.config else {
            return Ok(());
        };
        let (sun, radiance) = sunlight;
        let inverse = (camera.projection * camera.view).inverse();
        if !inverse.is_finite() {
            return Err(GpuError::Frame("invalid fog camera"));
        }
        let mut data = [0f32; 56];
        data[..16].copy_from_slice(&inverse.to_cols_array());
        data[16..32].copy_from_slice(&light.to_cols_array());
        data[32..36].copy_from_slice(&[camera.position.x, camera.position.y, camera.position.z, bias]);
        data[36..40].copy_from_slice(&[sun.x, sun.y, sun.z, if c.shadows && single_shadow { 1. } else { 0. }]);
        data[40..43].copy_from_slice(&radiance.to_array());
        data[44..48].copy_from_slice(&[c.density, c.base_height, c.height_falloff, c.max_distance]);
        data[48..52].copy_from_slice(&[c.ambient.x, c.ambient.y, c.ambient.z, c.anisotropy]);
        data[52] = self.quality.fog_steps() as f32;
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        Ok(())
    }

    pub(crate) fn draw(&self, encoder: &mut CommandEncoder, hdr: &TextureView) {
        if self.config.is_none() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("volumetric fog composite"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: hdr,
                resolve_target: None,
                depth_slice: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.binding, &[]);
        pass.draw(0..3, 0..1);
    }
}
