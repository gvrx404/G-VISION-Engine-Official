//! HDR atmosphere panorama rendering behind opaque geometry.
use crate::{GpuContext, GpuError};
use glam::Mat4;
use gv_render::atmosphere::Atmosphere;
use wgpu::*;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 64;
const MAX_CYCLE_SAMPLES: u32 = 48;

pub(crate) struct Sky {
    pipeline: RenderPipeline,
    binding: BindGroup,
    sampler: Sampler,
    panorama: Option<(Texture, BindGroup)>,
    inverse_vp: Buffer,
    texture: Texture,
    texture_size: [u32; 2],
    texture_layers: u32,
    panorama_size: Option<[u32; 2]>,
    enabled: bool,
    cycle_samples: u32,
    solar_hour: f64,
    cycle_angles: Option<(f64, f64)>,
}

impl Sky {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.inverse_vp.size()
    }

    /// Inputs shared by water reflections and the visible sky.
    pub(crate) fn reflection_inputs(&self) -> Option<(TextureView, Buffer)> {
        if !self.enabled {
            return None;
        }
        let texture = self.panorama.as_ref().map_or(&self.texture, |(texture, _)| texture);
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        Some((view, self.inverse_vp.clone()))
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }
    pub(crate) fn new(gpu: &GpuContext, color: TextureFormat, depth: TextureFormat) -> Result<Self, GpuError> {
        let shader = gpu.shader("atmosphere sky", include_str!("sky.wgsl"))?;
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("atmosphere sky"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::Equal),
                stencil: Default::default(),
                bias: Default::default(),
            }),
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
        let inverse_vp = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("sky inverse view projection"),
            size: 80,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("atmosphere panorama"),
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = gpu.device.create_sampler(&SamplerDescriptor {
            label: Some("atmosphere panorama sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("atmosphere sky inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: inverse_vp.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&sampler) },
            ],
        });
        Ok(Self {
            pipeline,
            binding,
            sampler,
            panorama: None,
            inverse_vp,
            texture,
            texture_size: [1, 1],
            texture_layers: 1,
            panorama_size: None,
            enabled: false,
            cycle_samples: 1,
            solar_hour: 0.,
            cycle_angles: None,
        })
    }

    fn ensure_texture_storage(&mut self, gpu: &GpuContext, size: [u32; 2], layers: u32) {
        if self.texture_size == size && self.texture_layers == layers {
            return;
        }
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("atmosphere panorama"),
            size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        self.binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("atmosphere sky inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: self.inverse_vp.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.texture = texture;
        self.texture_size = size;
        self.texture_layers = layers;
    }

    pub(crate) fn texture_bytes(&self) -> u64 {
        let layers = u64::from(self.texture_layers);
        let internal = u64::from(self.texture_size[0])
            .saturating_mul(u64::from(self.texture_size[1]))
            .saturating_mul(layers)
            .saturating_mul(8);
        let panorama = self
            .panorama_size
            .map_or(0, |[width, height]| u64::from(width).saturating_mul(u64::from(height)).saturating_mul(8));
        internal.saturating_add(panorama)
    }

    /// Install a linear HDR equirectangular panorama. Longitude zero points along +Z.
    pub(crate) fn set_panorama(
        &mut self,
        gpu: &GpuContext,
        size: [u32; 2],
        pixels: &[[f32; 4]],
    ) -> Result<(), GpuError> {
        let [width, height] = size;
        let limit = gpu.device.limits().max_texture_dimension_2d;
        if width < 2
            || height < 2
            || width > limit
            || height > limit
            || u64::from(width) * u64::from(height) != pixels.len() as u64
            || pixels.iter().flatten().any(|v| !v.is_finite() || !(0. ..=65504.).contains(v))
        {
            return Err(GpuError::Frame("invalid HDR sky panorama"));
        }
        self.ensure_texture_storage(gpu, [1, 1], 1);
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("HDR sky panorama"),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let packed: Vec<u16> = pixels.iter().flatten().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&packed),
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 8), rows_per_image: Some(height) },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("HDR sky inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: self.inverse_vp.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.panorama = Some((texture, binding));
        self.panorama_size = Some(size);
        self.enabled = true;
        self.cycle_samples = 1;
        self.solar_hour = 0.;
        self.cycle_angles = None;
        Ok(())
    }

    pub(crate) fn configure(
        &mut self,
        gpu: &GpuContext,
        config: Option<(Atmosphere, f64, glam::DVec3)>,
    ) -> Result<(), GpuError> {
        let Some((atmosphere, altitude, sun)) = config else {
            self.ensure_texture_storage(gpu, [1, 1], 1);
            self.enabled = false;
            self.panorama = None;
            self.panorama_size = None;
            self.cycle_angles = None;
            return Ok(());
        };
        let pixels = atmosphere
            .sky_panorama(WIDTH, HEIGHT, altitude, sun)
            .ok_or(GpuError::Frame("invalid atmosphere configuration"))?;
        self.ensure_texture_storage(gpu, [WIDTH, HEIGHT], 1);
        let packed: Vec<u16> = pixels.iter().flatten().map(|&v| half::f16::from_f32(v.min(65504.)).to_bits()).collect();
        gpu.queue.write_texture(
            self.texture.as_image_copy(),
            bytemuck::cast_slice(&packed),
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(WIDTH * 8), rows_per_image: Some(HEIGHT) },
            Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        );
        self.panorama = None;
        self.panorama_size = None;
        self.enabled = true;
        self.cycle_samples = 1;
        self.solar_hour = 0.;
        self.cycle_angles = None;
        Ok(())
    }

    pub(crate) fn configure_cycle(
        &mut self,
        gpu: &GpuContext,
        atmosphere: Atmosphere,
        altitude: f64,
        latitude: f64,
        declination: f64,
        samples: u32,
    ) -> Result<(), GpuError> {
        if !(2..=MAX_CYCLE_SAMPLES).contains(&samples) {
            return Err(GpuError::Frame("invalid atmosphere cycle sample count"));
        }
        // Bake all layers before changing the active cycle.
        let mut layers = Vec::with_capacity(samples as usize);
        for i in 0..samples {
            let sun = gv_render::atmosphere::sun_direction(latitude, declination, i as f64 * 24. / samples as f64)
                .ok_or(GpuError::Frame("invalid solar cycle"))?;
            let pixels = atmosphere
                .sky_panorama(WIDTH, HEIGHT, altitude, sun)
                .ok_or(GpuError::Frame("invalid atmosphere configuration"))?;
            layers.push(
                pixels.into_iter().flatten().map(|v| half::f16::from_f32(v.min(65504.)).to_bits()).collect::<Vec<_>>(),
            );
        }
        self.ensure_texture_storage(gpu, [WIDTH, HEIGHT], samples);
        for (i, packed) in layers.iter().enumerate() {
            gpu.queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: Origin3d { x: 0, y: 0, z: i as u32 },
                    aspect: TextureAspect::All,
                },
                bytemuck::cast_slice(packed),
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(WIDTH * 8), rows_per_image: Some(HEIGHT) },
                Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            );
        }
        self.panorama = None;
        self.panorama_size = None;
        self.enabled = true;
        self.cycle_samples = samples;
        self.solar_hour = 12.;
        self.cycle_angles = Some((latitude, declination));
        Ok(())
    }

    pub(crate) fn set_hour(&mut self, hour: f64) -> Result<(), GpuError> {
        if !self.enabled || self.cycle_samples <= 1 || !hour.is_finite() {
            return Err(GpuError::Frame("solar cycle unavailable or invalid hour"));
        }
        self.solar_hour = hour.rem_euclid(24.);
        Ok(())
    }

    pub(crate) fn solar_lighting(&self, hour: f64, noon: glam::Vec3) -> Result<(glam::Vec3, glam::Vec3), GpuError> {
        let (latitude, declination) = self.cycle_angles.ok_or(GpuError::Frame("solar cycle unavailable"))?;
        let (direction, radiance) = gv_render::atmosphere::solar_lighting(latitude, declination, hour, noon.as_dvec3())
            .ok_or(GpuError::Frame("invalid solar lighting"))?;
        Ok((direction.as_vec3(), radiance.as_vec3()))
    }

    pub(crate) fn prepare(&self, queue: &Queue, vp: Mat4) -> Result<(), GpuError> {
        if self.enabled {
            let inverse = vp.inverse();
            if !inverse.is_finite() {
                return Err(GpuError::Frame("invalid sky camera"));
            }
            let mut data = [0f32; 20];
            data[..16].copy_from_slice(&inverse.to_cols_array());
            let phase = self.solar_hour * self.cycle_samples as f64 / 24.;
            let first = (phase.floor() as u32) % self.cycle_samples;
            let second = (first + 1) % self.cycle_samples;
            data[16..20].copy_from_slice(&[first as f32, second as f32, phase.fract() as f32, 1.]);
            queue.write_buffer(&self.inverse_vp, 0, bytemuck::cast_slice(&data));
        }
        Ok(())
    }

    pub(crate) fn draw(&self, encoder: &mut CommandEncoder, hdr: &TextureView, depth: &TextureView) {
        if !self.enabled {
            return;
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("atmosphere background"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: hdr,
                resolve_target: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.panorama.as_ref().map_or(&self.binding, |(_, binding)| binding), &[]);
        pass.draw(0..3, 0..1);
    }
}
