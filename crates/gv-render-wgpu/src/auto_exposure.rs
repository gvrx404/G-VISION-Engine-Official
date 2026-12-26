//! GPU histogram metering and temporal exposure adaptation.
use crate::GpuError;
use wgpu::*;

#[derive(Clone, Copy, Debug)]
pub struct AutoExposureConfig {
    /// Bounds on the exposure offset in stops.
    pub min_ev: f32,
    pub max_ev: f32,
    /// Exponential adaptation rates in inverse seconds.
    pub brighten_speed: f32,
    pub darken_speed: f32,
    pub key: f32,
    /// Percentiles retained by the luminance histogram.
    pub low_percentile: f32,
    pub high_percentile: f32,
}

impl Default for AutoExposureConfig {
    fn default() -> Self {
        Self {
            min_ev: -8.,
            max_ev: 8.,
            brighten_speed: 3.,
            darken_speed: 1.,
            key: 0.18,
            low_percentile: 0.02,
            high_percentile: 0.98,
        }
    }
}

impl AutoExposureConfig {
    pub fn is_valid(self) -> bool {
        self.min_ev.is_finite()
            && self.max_ev.is_finite()
            && self.min_ev >= -16.
            && self.max_ev <= 16.
            && self.min_ev <= self.max_ev
            && (0. ..=100.).contains(&self.brighten_speed)
            && (0. ..=100.).contains(&self.darken_speed)
            && (0.0001..=10.).contains(&self.key)
            && self.low_percentile >= 0.
            && self.high_percentile <= 1.
            && self.low_percentile < self.high_percentile
    }
}

pub(crate) struct AutoExposure {
    pub(crate) state: Buffer,
    histogram: Buffer,
    params: Buffer,
    layout: BindGroupLayout,
    binding: Option<BindGroup>,
    histogram_pipeline: ComputePipeline,
    adapt_pipeline: ComputePipeline,
    config: Option<AutoExposureConfig>,
    delta: f32,
}

impl AutoExposure {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.state.size().saturating_add(self.histogram.size()).saturating_add(self.params.size())
    }

    pub(crate) fn new(device: &Device, queue: &Queue) -> Self {
        let buffer = |label, size, usage| {
            device.create_buffer(&BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let state =
            buffer("adapted exposure", 16, BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC);
        queue.write_buffer(&state, 0, bytemuck::cast_slice(&[1f32, 0., 0., 0.]));
        let histogram = buffer("luminance histogram", 256 * 4, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let params = buffer("exposure parameters", 32, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("exposure layout"),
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
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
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
            label: Some("exposure pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("automatic exposure"),
            source: ShaderSource::Wgsl(include_str!("auto_exposure.wgsl").into()),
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
        let histogram_pipeline = pipeline("build_histogram");
        let adapt_pipeline = pipeline("adapt");
        Self {
            state,
            histogram,
            params,
            layout,
            binding: None,
            histogram_pipeline,
            adapt_pipeline,
            config: None,
            delta: 1. / 60.,
        }
    }

    pub(crate) fn bind_hdr(&mut self, device: &Device, hdr: &TextureView) {
        self.binding = Some(device.create_bind_group(&BindGroupDescriptor {
            label: Some("exposure inputs"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(hdr) },
                BindGroupEntry { binding: 1, resource: self.histogram.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: self.state.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: self.params.as_entire_binding() },
            ],
        }));
    }

    /// Reset adaptation to a chosen exposure in stops, retaining the configuration.
    pub(crate) fn reset(&self, queue: &Queue, ev: f32) -> Result<(), GpuError> {
        if !ev.is_finite() || !(-16. ..=16.).contains(&ev) {
            return Err(GpuError::Frame("invalid exposure reset value"));
        }
        queue.write_buffer(&self.state, 0, bytemuck::cast_slice(&[ev.exp2(), ev, 0., ev]));
        Ok(())
    }

    pub(crate) fn configure(&mut self, queue: &Queue, config: Option<AutoExposureConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !c.is_valid()) {
            return Err(GpuError::Frame("invalid automatic exposure settings"));
        }
        self.config = config;
        if config.is_none() {
            self.reset(queue, 0.)?;
        }
        Ok(())
    }

    pub(crate) fn set_delta(&mut self, seconds: f32) -> Result<(), GpuError> {
        if !seconds.is_finite() || !(0. ..=1.).contains(&seconds) {
            return Err(GpuError::Frame("invalid exposure frame delta"));
        }
        self.delta = seconds;
        Ok(())
    }

    pub(crate) fn encode(&self, queue: &Queue, encoder: &mut CommandEncoder, size: [u32; 2]) {
        let (Some(c), Some(binding)) = (self.config, &self.binding) else {
            return;
        };
        let data = [
            c.min_ev,
            c.max_ev,
            c.brighten_speed,
            c.darken_speed,
            c.key,
            c.low_percentile,
            c.high_percentile,
            self.delta,
        ];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        encoder.clear_buffer(&self.histogram, 0, None);
        {
            let mut pass = encoder
                .begin_compute_pass(&ComputePassDescriptor { label: Some("exposure histogram"), ..Default::default() });
            pass.set_pipeline(&self.histogram_pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(16), size[1].div_ceil(16), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("exposure adaptation"),
                ..Default::default()
            });
            pass.set_pipeline(&self.adapt_pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use std::time::Duration;

    #[test]
    fn exposure_settings_validate_ranges_and_percentiles() {
        let config = AutoExposureConfig::default();
        assert!(config.is_valid());
        assert!(AutoExposureConfig { min_ev: 0., max_ev: 0., ..config }.is_valid());
        for invalid in [
            AutoExposureConfig { min_ev: 9., ..config },
            AutoExposureConfig { key: f32::NAN, ..config },
            AutoExposureConfig { low_percentile: 0.99, ..config },
            AutoExposureConfig { darken_speed: f32::INFINITY, ..config },
        ] {
            assert!(!invalid.is_valid());
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn histogram_adapts_and_preserves_empty_frames() {
        let gpu = GpuContext::headless().unwrap();
        let image = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 17, height: 19, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let upload = |alpha: f32| {
            let pixel = [1., 1., 1., alpha].map(|v| half::f16::from_f32(v).to_bits());
            let pixels = pixel.repeat(17 * 19);
            gpu.queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &image,
                    mip_level: 0,
                    origin: Origin3d::ZERO,
                    aspect: TextureAspect::All,
                },
                bytemuck::cast_slice(&pixels),
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(17 * 8), rows_per_image: Some(19) },
                Extent3d { width: 17, height: 19, depth_or_array_layers: 1 },
            );
        };
        let mut exposure = AutoExposure::new(&gpu.device, &gpu.queue);
        exposure.bind_hdr(&gpu.device, &image.create_view(&Default::default()));
        exposure.configure(&gpu.queue, Some(AutoExposureConfig::default())).unwrap();
        exposure.set_delta(0.5).unwrap();
        let step = |exposure: &AutoExposure| {
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 16,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            exposure.encode(&gpu.queue, &mut encoder, [17, 19]);
            encoder.copy_buffer_to_buffer(&exposure.state, 0, &read, 0, 16);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
        };
        upload(1.);
        let first = step(&exposure);
        let log_luminance = -12. + (109. + 0.5) * 28. / 256.;
        let target = 0.18f32.log2() - log_luminance;
        let expected = target * (1. - (-0.5f32).exp());
        assert!((first[1] - expected).abs() < 0.0001);
        assert!((first[0] - first[1].exp2()).abs() < 0.0001);
        assert_eq!(first[2], 323.);
        let second = step(&exposure);
        assert!(second[1] < first[1]);
        upload(0.);
        assert_eq!(step(&exposure), second);
        assert!(exposure.reset(&gpu.queue, f32::NAN).is_err());
        assert_eq!(step(&exposure), second);
        exposure.reset(&gpu.queue, 0.).unwrap();
        upload(1.);
        assert_eq!(step(&exposure), first);
        assert!(exposure.set_delta(f32::NAN).is_err());
        assert!(exposure.configure(&gpu.queue, Some(AutoExposureConfig { key: -1., ..Default::default() })).is_err());
        exposure.configure(&gpu.queue, None).unwrap();
        assert_eq!(step(&exposure)[0], 1.);
    }
}
