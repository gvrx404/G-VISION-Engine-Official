//! Procedural world-space cloud layer raymarch.
use crate::{GpuContext, GpuError, VolumeQuality};
use glam::Vec3;
use gv_render::Camera;
use wgpu::*;

#[derive(Debug, Clone, Copy)]
pub struct CloudConfig {
    pub base_height: f32,
    pub thickness: f32,
    /// Noise frequency in inverse meters.
    pub frequency: f32,
    /// Peak extinction per meter.
    pub extinction: f32,
    pub coverage: f32,
    pub max_distance: f32,
    pub wind: Vec3,
    pub seed: u32,
}
impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            base_height: 1000.,
            thickness: 600.,
            frequency: 0.0015,
            extinction: 0.008,
            coverage: 0.55,
            max_distance: 15000.,
            wind: Vec3::new(10., 0., 2.),
            seed: 1,
        }
    }
}

fn initial_advection(config: Option<CloudConfig>, time: f32) -> Result<Vec3, GpuError> {
    let advection = config.map_or(Vec3::ZERO, |c| c.wind * time);
    if !advection.is_finite() {
        return Err(GpuError::Frame("cloud advection overflow"));
    }
    Ok(advection)
}

pub(crate) struct VolumetricClouds {
    pipeline: RenderPipeline,
    params: Buffer,
    bindings: [BindGroup; 2],
    views: [TextureView; 2],
    composite: RenderPipeline,
    composites: [BindGroup; 2],
    frame: usize,
    previous: Option<(glam::Mat4, f32, Vec3)>,
    pending: Option<(glam::Mat4, f32, Vec3)>,
    config: Option<CloudConfig>,
    cirrus_strength: f32,
    time: f32,
    advection: Vec3,
    quality: VolumeQuality,
}
impl VolumetricClouds {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn new(
        gpu: &GpuContext,
        color: TextureFormat,
        depth: &TextureView,
        size: [u32; 2],
    ) -> Result<Self, GpuError> {
        let shader = gpu.shader("volumetric clouds", include_str!("volumetric_clouds.wgsl"))?;
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("volumetric clouds"),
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
                targets: &[Some(ColorTargetState::from(color))],
            }),
            multiview_mask: None,
            cache: None,
        });
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("cloud parameters"),
            size: 256,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let views = Self::targets(&gpu.device, color, size, false);
        let bindings = Self::bindings(&gpu.device, &pipeline, &params, depth, &views);
        let shader = gpu.shader("cloud composite", include_str!("cloud_composite.wgsl"))?;
        let composite = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("cloud composite"),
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
        let composites = Self::composites(&gpu.device, &composite, &views);
        Ok(Self {
            pipeline,
            params,
            bindings,
            views,
            composite,
            composites,
            frame: 0,
            previous: None,
            pending: None,
            config: None,
            cirrus_strength: 0.,
            time: 0.,
            advection: Vec3::ZERO,
            quality: VolumeQuality::default(),
        })
    }
    fn targets(device: &Device, color: TextureFormat, size: [u32; 2], enabled: bool) -> [TextureView; 2] {
        let size = if enabled { size } else { [1, 1] };
        std::array::from_fn(|_| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some("cloud history"),
                    size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: color,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        })
    }
    fn composites(device: &Device, pipeline: &RenderPipeline, views: &[TextureView; 2]) -> [BindGroup; 2] {
        std::array::from_fn(|i| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("cloud composite input"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&views[i]) }],
            })
        })
    }
    fn bindings(
        device: &Device,
        pipeline: &RenderPipeline,
        params: &Buffer,
        depth: &TextureView,
        views: &[TextureView; 2],
    ) -> [BindGroup; 2] {
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        std::array::from_fn(|i| Self::binding(device, pipeline, params, depth, &views[1 - i], &sampler))
    }
    fn binding(
        device: &Device,
        pipeline: &RenderPipeline,
        params: &Buffer,
        depth: &TextureView,
        history: &TextureView,
        sampler: &Sampler,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("cloud inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(depth) },
                BindGroupEntry { binding: 2, resource: BindingResource::TextureView(history) },
                BindGroupEntry { binding: 3, resource: BindingResource::Sampler(sampler) },
            ],
        })
    }
    pub(crate) fn bind(&mut self, device: &Device, depth: &TextureView, size: [u32; 2]) {
        self.views = Self::targets(device, TextureFormat::Rgba16Float, size, self.config.is_some());
        self.bindings = Self::bindings(device, &self.pipeline, &self.params, depth, &self.views);
        self.composites = Self::composites(device, &self.composite, &self.views);
        self.previous = None;
        self.pending = None;
    }
    pub(crate) fn enabled(&self) -> bool {
        self.config.is_some()
    }
    pub(crate) fn quality(&self) -> VolumeQuality {
        self.quality
    }

    pub(crate) fn set_quality(&mut self, quality: VolumeQuality) {
        if self.quality != quality {
            self.quality = quality;
            self.previous = None;
            self.pending = None;
        }
    }

    pub(crate) fn configure(&mut self, config: Option<CloudConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| {
            !c.base_height.is_finite()
                || !c.thickness.is_finite()
                || c.thickness <= 0.
                || !c.frequency.is_finite()
                || c.frequency <= 0.
                || !c.extinction.is_finite()
                || c.extinction < 0.
                || !c.coverage.is_finite()
                || !(0. ..=1.).contains(&c.coverage)
                || !c.max_distance.is_finite()
                || c.max_distance <= 0.
                || !c.wind.is_finite()
        }) {
            return Err(GpuError::Frame("invalid cloud configuration"));
        }
        let advection = initial_advection(config, self.time)?;
        self.config = config;
        self.advection = advection;
        self.previous = None;
        self.pending = None;
        Ok(())
    }
    pub(crate) fn set_cirrus_strength(&mut self, strength: f32) -> Result<(), GpuError> {
        if !strength.is_finite() || !(0. ..=1.).contains(&strength) {
            return Err(GpuError::Frame("invalid cirrus strength"));
        }
        self.cirrus_strength = strength;
        self.previous = None;
        self.pending = None;
        Ok(())
    }

    pub(crate) fn set_time(&mut self, time: f32) -> Result<(), GpuError> {
        if !time.is_finite() || time.abs() > 1_000_000. {
            return Err(GpuError::Frame("invalid cloud time"));
        }
        if let Some(config) = self.config {
            let next = self.advection + config.wind * (time - self.time);
            if !next.is_finite() {
                return Err(GpuError::Frame("cloud advection overflow"));
            }
            self.advection = next;
        }
        self.time = time;
        Ok(())
    }

    pub(crate) fn update_weather(&mut self, coverage: f32, wind: Vec3) -> Result<(), GpuError> {
        if !coverage.is_finite() || !(0. ..=1.).contains(&coverage) || !wind.is_finite() {
            return Err(GpuError::Frame("invalid cloud weather"));
        }
        let config = self.config.as_mut().ok_or(GpuError::Frame("cloud layer unavailable"))?;
        if (config.coverage - coverage).abs() > 0.1 || (config.wind - wind).length() > 1. {
            self.previous = None;
        }
        config.coverage = coverage;
        config.wind = wind;
        Ok(())
    }
    pub(crate) fn prepare(&mut self, queue: &Queue, camera: Camera, sunlight: (Vec3, Vec3)) -> Result<(), GpuError> {
        let Some(c) = self.config else {
            return Ok(());
        };
        let vp = camera.projection * camera.view;
        let inverse = vp.inverse();
        if !inverse.is_finite() {
            return Err(GpuError::Frame("invalid cloud camera"));
        }
        let (sun, radiance) = sunlight;
        let mut data = [0f32; 64];
        data[..16].copy_from_slice(&inverse.to_cols_array());
        data[16..19].copy_from_slice(&camera.position.to_array());
        if let Some((previous, time, advection)) = self.previous {
            let delta = self.time - time;
            if delta.abs() <= 1. {
                data[19] = delta;
                data[36..39].copy_from_slice(&(self.advection - advection).to_array());
                data[35] = 0.85;
                data[40..56].copy_from_slice(&previous.to_cols_array());
            }
        }
        data[20..23].copy_from_slice(&sun.to_array());
        data[24..27].copy_from_slice(&radiance.to_array());
        data[28..32].copy_from_slice(&[c.base_height, c.thickness, c.frequency, c.extinction]);
        data[32..35].copy_from_slice(&[c.coverage, self.time, c.max_distance]);
        data[39] = (c.seed % 65521) as f32;
        data[56..59].copy_from_slice(&self.advection.to_array());
        data[59] = self.cirrus_strength;
        data[60..63].copy_from_slice(&self.quality.cloud_steps());
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        self.pending = Some((vp, self.time, self.advection));
        Ok(())
    }
    pub(crate) fn draw(&mut self, encoder: &mut CommandEncoder, hdr: &TextureView) {
        if self.config.is_none() {
            return;
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("cloud history resolve"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.views[self.frame],
                    resolve_target: None,
                    depth_slice: None,
                    ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bindings[self.frame], &[]);
            pass.draw(0..3, 0..1);
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("cloud composite"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: hdr,
                resolve_target: None,
                depth_slice: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.composites[self.frame], &[]);
        pass.draw(0..3, 0..1);
        self.previous = self.pending.take();
        self.frame = 1 - self.frame;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advection_rejects_overflow() {
        let clouds = CloudConfig { wind: Vec3::splat(f32::MAX), ..Default::default() };
        assert!(initial_advection(Some(clouds), 2.).is_err());
        assert_eq!(initial_advection(None, 2.).unwrap(), Vec3::ZERO);
        assert_eq!(initial_advection(Some(CloudConfig::default()), 2.).unwrap(), Vec3::new(20., 0., 4.));
    }
}
