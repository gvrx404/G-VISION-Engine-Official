//! Homogeneous underwater extinction and scattering.
use crate::{GpuContext, GpuError};
use glam::Vec3;
use gv_render::Camera;
use wgpu::*;

/// Approximate animated light focusing on submerged opaque surfaces.
#[derive(Debug, Clone, Copy)]
pub struct CausticsConfig {
    pub strength: f32,
    /// Pattern frequency in inverse meters.
    pub scale: f32,
    pub speed: f32,
}

impl Default for CausticsConfig {
    fn default() -> Self {
        Self { strength: 0.4, scale: 2., speed: 1. }
    }
}

impl CausticsConfig {
    fn valid(self) -> bool {
        self.strength.is_finite()
            && (0. ..=4.).contains(&self.strength)
            && self.scale.is_finite()
            && self.scale > 0.
            && self.scale <= 10.
            && self.speed.is_finite()
            && self.speed.abs() <= 10.
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UnderwaterConfig {
    /// Water surface height in renderer coordinates, meters.
    pub surface_y: f32,
    /// Extinction per meter.
    pub density: f32,
    /// Relative extinction per RGB channel.
    pub absorption: Vec3,
    /// Linear HDR color approached as transmission falls.
    pub scatter: Vec3,
    pub max_distance: f32,
    pub caustics: Option<CausticsConfig>,
}

impl Default for UnderwaterConfig {
    fn default() -> Self {
        Self {
            surface_y: 0.,
            density: 0.12,
            absorption: Vec3::ONE,
            scatter: Vec3::new(0.025, 0.18, 0.22),
            max_distance: 100.,
            caustics: None,
        }
    }
}

impl UnderwaterConfig {
    fn valid(self) -> bool {
        self.surface_y.is_finite()
            && self.density.is_finite()
            && (0. ..=10.).contains(&self.density)
            && self.absorption.is_finite()
            && self.absorption.min_element() >= 0.
            && self.absorption.max_element() <= 100.
            && self.scatter.is_finite()
            && self.scatter.min_element() >= 0.
            && self.max_distance.is_finite()
            && self.max_distance > 0.
            && self.caustics.is_none_or(CausticsConfig::valid)
    }
}

pub(crate) struct Underwater {
    transmission: RenderPipeline,
    scattering: RenderPipeline,
    params: Buffer,
    binding: BindGroup,
    config: Option<UnderwaterConfig>,
    time: f32,
}

impl Underwater {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn new(gpu: &GpuContext, format: TextureFormat, depth: &TextureView) -> Result<Self, GpuError> {
        let shader = gpu.shader("underwater", include_str!("underwater.wgsl"))?;
        let layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("underwater layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("underwater pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let alpha = BlendComponent {
            src_factor: BlendFactor::Zero,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        };
        let make_pipeline = |entry: &str, color: BlendComponent| {
            gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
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
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format,
                        write_mask: ColorWrites::ALL,
                        blend: Some(BlendState { color, alpha }),
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let transmission = make_pipeline(
            "transmit",
            BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::Src,
                operation: BlendOperation::Add,
            },
        );
        let scattering = make_pipeline(
            "scatter",
            BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
        );
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("underwater parameters"),
            size: 144,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let binding = Self::binding(&gpu.device, &layout, &params, depth);
        Ok(Self { transmission, scattering, params, binding, config: None, time: 0. })
    }

    fn binding(device: &Device, layout: &BindGroupLayout, params: &Buffer, depth: &TextureView) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("underwater inputs"),
            layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(depth) },
            ],
        })
    }

    pub(crate) fn bind(&mut self, device: &Device, depth: &TextureView) {
        self.binding = Self::binding(device, &self.transmission.get_bind_group_layout(0), &self.params, depth);
    }

    pub(crate) fn configure(&mut self, config: Option<UnderwaterConfig>) -> Result<bool, GpuError> {
        if config.is_some_and(|c| !c.valid()) {
            return Err(GpuError::Frame("invalid underwater medium"));
        }
        let enabled_changed = self.config.is_some() != config.is_some();
        self.config = config;
        Ok(enabled_changed)
    }

    pub(crate) fn set_time(&mut self, seconds: f32) {
        self.time = seconds;
    }

    pub(crate) fn prepare(&self, queue: &Queue, camera: Camera) -> Result<(), GpuError> {
        let Some(c) = self.config else {
            return Ok(());
        };
        let inverse = (camera.projection * camera.view).inverse();
        if !inverse.is_finite() || !camera.position.is_finite() {
            return Err(GpuError::Frame("invalid underwater camera"));
        }
        let mut data = [0f32; 24];
        data[..16].copy_from_slice(&inverse.to_cols_array());
        data[16..20].copy_from_slice(&[camera.position.x, camera.position.y, camera.position.z, c.surface_y]);
        data[20..24].copy_from_slice(&[c.scatter.x, c.scatter.y, c.scatter.z, c.density]);
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        queue.write_buffer(
            &self.params,
            96,
            bytemuck::cast_slice(&[c.max_distance, 0., 0., 0., c.absorption.x, c.absorption.y, c.absorption.z, 0.]),
        );
        let caustics = c.caustics.map_or([0.; 4], |v| [v.strength, v.scale, v.speed, self.time]);
        queue.write_buffer(&self.params, 128, bytemuck::cast_slice(&caustics));
        Ok(())
    }

    pub(crate) fn draw(&self, encoder: &mut CommandEncoder, hdr: &TextureView) {
        if self.config.is_none() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("underwater composite"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: hdr,
                resolve_target: None,
                depth_slice: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.transmission);
        pass.set_bind_group(0, &self.binding, &[]);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.scattering);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_medium() {
        assert!(UnderwaterConfig::default().valid());
        assert!(!UnderwaterConfig { density: f32::NAN, ..Default::default() }.valid());
        assert!(!UnderwaterConfig { absorption: Vec3::NEG_ONE, ..Default::default() }.valid());
        assert!(!UnderwaterConfig { max_distance: 0., ..Default::default() }.valid());
        assert!(!UnderwaterConfig { scatter: Vec3::NEG_ONE, ..Default::default() }.valid());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn transmission_attenuates_only_configured_channels() {
        use glam::Mat4;
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let size = Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
        let texture = |format, usage| {
            gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let color = texture(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let depth =
            texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let color_view = color.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let mut medium = Underwater::new(&gpu, TextureFormat::Rgba8Unorm, &depth_view).unwrap();
        medium
            .configure(Some(UnderwaterConfig {
                surface_y: 0.,
                density: 1.,
                absorption: Vec3::X,
                scatter: Vec3::ZERO,
                max_distance: 10.,
                caustics: None,
            }))
            .unwrap();
        let position = Vec3::new(0., -1., 0.);
        medium
            .prepare(
                &gpu.queue,
                Camera { position, view: Mat4::from_translation(-position), projection: Mat4::IDENTITY },
            )
            .unwrap();
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 256,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let _clear = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Operations { load: LoadOp::Clear(Color::WHITE), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        medium.draw(&mut encoder, &color_view);
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
            },
            size,
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        assert!((90..=100).contains(&bytes[0]), "red {}", bytes[0]);
        assert_eq!(&bytes[1..4], &[255, 255, 255]);
        drop(bytes);
        read.unmap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn animated_caustics_change_submerged_pixels() {
        use glam::Mat4;
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let size = Extent3d { width: 16, height: 16, depth_or_array_layers: 1 };
        let texture = |format, usage| {
            gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let color = texture(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let depth =
            texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let color_view = color.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let mut medium = Underwater::new(&gpu, TextureFormat::Rgba8Unorm, &depth_view).unwrap();
        medium
            .configure(Some(UnderwaterConfig {
                surface_y: 0.,
                density: 0.,
                scatter: Vec3::ZERO,
                caustics: Some(CausticsConfig { strength: 2., ..Default::default() }),
                ..Default::default()
            }))
            .unwrap();
        let position = Vec3::new(0., -1., 0.);
        let camera = Camera { position, view: Mat4::from_translation(-position), projection: Mat4::IDENTITY };
        let mut capture = |time| {
            medium.set_time(time);
            medium.prepare(&gpu.queue, camera).unwrap();
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 4096,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let _clear = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &color_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations { load: LoadOp::Clear(0.5), store: StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            medium.draw(&mut encoder, &color_view);
            encoder.copy_texture_to_buffer(
                color.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(16) },
                },
                size,
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let pixel: Vec<u8> = bytes.as_chunks::<256>().0.iter().flat_map(|row| row[..64].iter().copied()).collect();
            drop(bytes);
            read.unmap();
            pixel
        };
        let first = capture(0.);
        let second = capture(1.);
        assert_ne!(first, second);
        assert!(first.iter().any(|&v| v > 0) || second.iter().any(|&v| v > 0));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn underwater_pass_survives_resize() {
        use crate::ForwardRenderer;
        use glam::Mat4;
        use gv_render::{RenderBackend, RenderGraph};
        let gpu = GpuContext::headless().unwrap();
        let output = gpu
            .device
            .create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        renderer
            .set_underwater(Some(UnderwaterConfig { caustics: Some(CausticsConfig::default()), ..Default::default() }))
            .unwrap();
        renderer.set_environment_time(1.25).unwrap();
        assert!(renderer.set_underwater(Some(UnderwaterConfig { density: -1., ..Default::default() })).is_err());
        renderer.resize(64, 64).unwrap();
        let position = Vec3::new(0., -1., 0.);
        let camera = Camera {
            position,
            view: Mat4::look_at_rh(position, position + Vec3::Z, Vec3::Y),
            projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
        };
        let mut frame = renderer.frame(&output);
        frame.begin_frame(camera).unwrap();
        frame.execute(&RenderGraph::forward()).unwrap();
        frame.end_frame().unwrap();
    }
}
