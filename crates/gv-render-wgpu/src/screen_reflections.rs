//! Screen-space reflections from the opaque surface buffer and depth.
use crate::GpuError;
use gv_render::Camera;
use wgpu::*;

/// Ray-march cost for screen-space reflections.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ReflectionQuality {
    Low,
    Medium,
    #[default]
    High,
}

impl ReflectionQuality {
    fn steps(self) -> [f32; 2] {
        match self {
            Self::Low => [32., 3.],
            Self::Medium => [64., 4.],
            Self::High => [128., 6.],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReflectionConfig {
    pub max_distance: f32,
    pub thickness: f32,
    pub strength: f32,
    pub max_roughness: f32,
}

impl Default for ReflectionConfig {
    fn default() -> Self {
        Self { max_distance: 20., thickness: 0.15, strength: 0.7, max_roughness: 0.65 }
    }
}

impl ReflectionConfig {
    fn valid(self) -> bool {
        self.max_distance.is_finite()
            && (0.1..=1000.).contains(&self.max_distance)
            && self.thickness.is_finite()
            && (0.001..=10.).contains(&self.thickness)
            && self.strength.is_finite()
            && (0. ..=1.).contains(&self.strength)
            && self.max_roughness.is_finite()
            && (0.045..=1.).contains(&self.max_roughness)
    }
}

pub(crate) struct ReflectionTarget {
    _texture: Texture,
    pub(crate) view: TextureView,
}

impl ReflectionTarget {
    pub(crate) fn new(device: &Device, size: [u32; 2], enabled: bool) -> Self {
        let size = if enabled { size } else { [1, 1] };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("screen-space reflections"),
            size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self { _texture: texture, view }
    }
}

pub(crate) struct ScreenReflections {
    pipeline: ComputePipeline,
    pub(crate) params: Buffer,
    binding: Option<BindGroup>,
    config: Option<ReflectionConfig>,
    quality: ReflectionQuality,
}

impl ScreenReflections {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn enabled(&self) -> bool {
        self.config.is_some_and(|c| c.strength > 0.)
    }

    pub(crate) fn config(&self) -> Option<ReflectionConfig> {
        self.config
    }
    pub(crate) fn new(device: &Device) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("screen-space reflections"),
            source: ShaderSource::Wgsl(include_str!("screen_reflections.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("screen-space reflections"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("reflection parameters"),
            size: 224,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, params, binding: None, config: None, quality: ReflectionQuality::default() }
    }

    pub(crate) fn bind(
        &mut self,
        device: &Device,
        depth: &TextureView,
        surface: &TextureView,
        hdr: &TextureView,
        output: &ReflectionTarget,
    ) {
        self.binding = Some(device.create_bind_group(&BindGroupDescriptor {
            label: Some("reflection inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(depth) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(surface) },
                BindGroupEntry { binding: 2, resource: BindingResource::TextureView(hdr) },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&output.view) },
                BindGroupEntry { binding: 4, resource: self.params.as_entire_binding() },
            ],
        }));
    }

    pub(crate) fn quality(&self) -> ReflectionQuality {
        self.quality
    }

    pub(crate) fn set_quality(&mut self, quality: ReflectionQuality) {
        self.quality = quality;
    }

    pub(crate) fn configure(&mut self, config: Option<ReflectionConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !c.valid()) {
            return Err(GpuError::Frame("invalid screen-space reflection settings"));
        }
        self.config = config;
        Ok(())
    }

    pub(crate) fn prepare(&self, queue: &Queue, camera: Camera) -> Result<(), GpuError> {
        let inverse = camera.projection.inverse();
        if !camera.view.is_finite() || !camera.projection.is_finite() || !inverse.is_finite() {
            return Err(GpuError::Frame("invalid reflection camera"));
        }
        let mut data = [0f32; 56];
        data[..16].copy_from_slice(&camera.projection.to_cols_array());
        data[16..32].copy_from_slice(&inverse.to_cols_array());
        data[32..48].copy_from_slice(&camera.view.to_cols_array());
        if let Some(c) = self.config {
            data[48..52].copy_from_slice(&[c.max_distance, c.thickness, c.strength, c.max_roughness]);
        }
        data[52..54].copy_from_slice(&self.quality.steps());
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        Ok(())
    }

    pub(crate) fn encode(&self, encoder: &mut CommandEncoder, size: [u32; 2]) {
        if self.config.is_none_or(|c| c.strength == 0.) {
            return;
        }
        if let Some(binding) = &self.binding {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("screen-space reflections"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use glam::{Mat4, Vec3};
    use std::time::Duration;

    #[test]
    fn quality_presets_bound_ray_march_work() {
        assert_eq!(ReflectionQuality::default().steps(), [128., 6.]);
        assert_eq!(ReflectionQuality::Low.steps(), [32., 3.]);
        assert_eq!(ReflectionQuality::Medium.steps(), [64., 4.]);
    }

    #[test]
    fn rejects_invalid_settings() {
        assert!(ReflectionConfig::default().valid());
        assert!(!ReflectionConfig { thickness: f32::NAN, ..Default::default() }.valid());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn floor_reflects_visible_wall() {
        let gpu = GpuContext::headless().unwrap();
        let size = Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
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
        let color =
            texture(TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let surface =
            texture(TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let depth =
            texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let cv = color.create_view(&Default::default());
        let sv = surface.create_view(&Default::default());
        let dv = depth.create_view(&Default::default());
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(
                r#"
                @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    return vec4f(array(vec2f(-1.,-1.), vec2f(3.,-1.), vec2f(-1.,3.))[i], 0., 1.);
                }
                struct Out { @location(0) color: vec4f, @location(1) surface: vec4f, @builtin(frag_depth) depth: f32 }
                @fragment fn fs(@builtin(position) p: vec4f) -> Out {
                    let ndc = vec2f(p.x / 32. - 1., 1. - p.y / 32.);
                    let ray = normalize(vec3f(ndc * 0.57735027, -1.));
                    var pos = ray * (-4. / ray.z);
                    var c = vec4f(3., 0.2, 0.1, 1.);
                    var s = vec4f(0., 0., 1., 0.);
                    if ray.y < 0. {
                        let floor_pos = ray * (-1. / ray.y);
                        if floor_pos.z > -4. {
                            pos = floor_pos;
                            c = vec4f(0.02, 0.02, 0.02, 1.);
                            s = vec4f(0., 1., 0.05, 1.);
                        }
                    }
                    let z = (20. / (0.1 - 20.) * pos.z + (20. * 0.1) / (0.1 - 20.)) / -pos.z;
                    return Out(c, s, z);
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
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[
                    Some(ColorTargetState::from(TextureFormat::Rgba16Float)),
                    Some(ColorTargetState::from(TextureFormat::Rgba16Float)),
                ],
            }),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let target = ReflectionTarget::new(&gpu.device, [64, 64], true);
        let mut reflections = ScreenReflections::new(&gpu.device);
        reflections.bind(&gpu.device, &dv, &sv, &cv, &target);
        reflections.configure(Some(ReflectionConfig { strength: 1., thickness: 0.3, ..Default::default() })).unwrap();
        for quality in [ReflectionQuality::Low, ReflectionQuality::Medium, ReflectionQuality::High] {
            reflections.set_quality(quality);
            reflections
                .prepare(
                    &gpu.queue,
                    Camera {
                        view: Mat4::IDENTITY,
                        projection: Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1., 0.1, 20.),
                        position: Vec3::ZERO,
                    },
                )
                .unwrap();
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 64 * 8,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let attachment = |view| {
                    Some(RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                    })
                };
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[attachment(&cv), attachment(&sv)],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &dv,
                        depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipeline);
                pass.draw(0..3, 0..1);
            }
            reflections.encode(&mut encoder, [64, 64]);
            encoder.copy_texture_to_buffer(
                target._texture.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
                },
                size,
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let pixels: &[u16] = bytemuck::cast_slice(&bytes);
            let hits = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| half::f16::from_bits(p[0]).to_f32() > 1. && half::f16::from_bits(p[3]).to_f32() > 0.01)
                .count();
            assert!(hits > 10, "expected reflected wall pixels, got {hits}");
            drop(bytes);
            read.unmap();
        }
    }
}
