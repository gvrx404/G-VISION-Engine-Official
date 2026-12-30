//! Indexed instanced meshes for vegetation and other repeated assets.
use crate::{GpuContext, GpuError};
use glam::Mat4;
use std::{collections::HashMap, sync::Mutex};
use wgpu::{util::DeviceExt, *};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshInstance {
    pub position: [f32; 3],
    pub scale: f32,
    /// Unit quaternion in XYZW order.
    pub rotation: [f32; 4],
}

fn valid_instance(i: &MeshInstance) -> bool {
    let q = glam::Quat::from_array(i.rotation);
    glam::Vec3::from_array(i.position).is_finite()
        && i.scale.is_finite()
        && i.scale > 0.
        && q.is_finite()
        && (q.length_squared() - 1.).abs() <= 0.001
}

#[derive(Debug, Clone, Copy)]
pub struct FoliageWind {
    pub direction_xz: [f32; 2],
    /// Displacement per meter above the mesh's local ground plane.
    pub strength: f32,
    pub time_seconds: f32,
}

pub struct InstancedMesh {
    vertices: Buffer,
    indices: Buffer,
    instances: Buffer,
    previous_instances: Buffer,
    camera: Buffer,
    bind: BindGroup,
    shadow_bind: BindGroup,
    shadow_bindings: Mutex<HashMap<ShadowBindingSlot, CachedShadowBinding>>,
    texture_view: TextureView,
    material_views: [TextureView; 2],
    color_texture_bytes: u64,
    material_texture_bytes: u64,
    shadow_camera: Buffer,
    history: Buffer,
    layout: BindGroupLayout,
    sampler: Sampler,
    cutoff: Buffer,
    pipeline: RenderPipeline,
    geometry_pipeline: RenderPipeline,
    geometry_formats: (TextureFormat, TextureFormat),
    shadow_pipeline: RenderPipeline,
    motion_pipeline: RenderPipeline,
    index_count: u32,
    count: u32,
    capacity: u32,
    #[cfg(feature = "world-vegetation")]
    upload_current: Vec<MeshInstance>,
    upload_previous: Vec<MeshInstance>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShadowBindingSlot {
    Sun,
    Spot,
    Cascade(usize),
    Point(usize),
}

struct CachedShadowBinding {
    matrix: Mat4,
    camera: Buffer,
    binding: BindGroup,
}

pub(crate) fn foliage_lighting_layout(device: &Device) -> BindGroupLayout {
    let depth = |binding, view_dimension| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension, multisampled: false },
        count: None,
    };
    let uniform = |binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let storage = |binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let cube = |binding, view_dimension| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("foliage scene lighting layout"),
        entries: &[
            depth(0, TextureViewDimension::D2),
            uniform(1),
            depth(5, TextureViewDimension::D2Array),
            uniform(6),
            depth(7, TextureViewDimension::D2),
            uniform(8),
            storage(2),
            storage(3),
            storage(4),
            depth(9, TextureViewDimension::D2),
            storage(10),
            cube(11, TextureViewDimension::Cube),
            BindGroupLayoutEntry {
                binding: 12,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            storage(13),
            uniform(14),
            cube(15, TextureViewDimension::CubeArray),
            uniform(16),
            uniform(17),
        ],
    })
}

fn make_bind(
    device: &Device,
    layout: &BindGroupLayout,
    camera: &Buffer,
    textures: (&TextureView, &Sampler, &[TextureView; 2]),
    cutoff: &Buffer,
    history: &Buffer,
) -> BindGroup {
    let (view, sampler, maps) = textures;
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("foliage bindings"),
        layout,
        entries: &[
            BindGroupEntry { binding: 0, resource: camera.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: BindingResource::TextureView(view) },
            BindGroupEntry { binding: 2, resource: BindingResource::Sampler(sampler) },
            BindGroupEntry { binding: 3, resource: cutoff.as_entire_binding() },
            BindGroupEntry { binding: 4, resource: history.as_entire_binding() },
            BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&maps[0]) },
            BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&maps[1]) },
        ],
    })
}

fn srgb_to_linear(v: u8) -> f32 {
    let v = f32::from(v) / 255.;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> u8 {
    let v = v.clamp(0., 1.);
    let s = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1. / 2.4) - 0.055 };
    (s * 255.).round() as u8
}

/// Estimated RGBA8 payload across the complete mip chain.
fn mip_payload_bytes(width: u32, height: u32) -> u64 {
    let (mut w, mut h) = (width, height);
    let mut bytes = 0;
    loop {
        bytes += u64::from(w) * u64::from(h) * 4;
        if w == 1 && h == 1 {
            return bytes;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

/// Upload a linear data texture with box-filtered mip levels.
fn linear_map(gpu: &GpuContext, width: u32, height: u32, rgba: &[u8]) -> Result<TextureView, GpuError> {
    let levels = 32 - width.max(height).leading_zeros();
    let texture = gpu.device.create_texture(&TextureDescriptor {
        label: Some("foliage linear material map"),
        size: Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(rgba.len()).map_err(|_| GpuError::Frame("foliage texture allocation failed"))?;
    pixels.extend_from_slice(rgba);
    let (mut w, mut h) = (width, height);
    for level in 0..levels {
        gpu.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &pixels,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
            Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        if level + 1 == levels {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let byte_count = usize::try_from(u64::from(nw) * u64::from(nh) * 4)
            .map_err(|_| GpuError::Frame("foliage mip size overflow"))?;
        let mut next = Vec::new();
        next.try_reserve_exact(byte_count).map_err(|_| GpuError::Frame("foliage mip allocation failed"))?;
        for y in 0..nh {
            for x in 0..nw {
                let mut sum = [0u32; 4];
                let mut count = 0;
                for sy in y * h / nh..(y + 1) * h / nh {
                    for sx in x * w / nw..(x + 1) * w / nw {
                        let i = ((sy * w + sx) * 4) as usize;
                        for c in 0..4 {
                            sum[c] += u32::from(pixels[i + c]);
                        }
                        count += 1;
                    }
                }
                next.extend(sum.map(|v| ((v + count / 2) / count) as u8));
            }
        }
        pixels = next;
        (w, h) = (nw, nh);
    }
    Ok(texture.create_view(&Default::default()))
}

/// Build sRGB mip levels with alpha-weighted color and approximate cutout coverage.
fn foliage_mips(width: u32, height: u32, rgba: &[u8], cutoff: f32) -> Result<Vec<(u32, u32, Vec<u8>)>, GpuError> {
    let threshold = (cutoff * 255.).ceil() as u8;
    let coverage =
        rgba.as_chunks::<4>().0.iter().filter(|p| p[3] >= threshold).count() as f64 / (rgba.len() / 4) as f64;
    let (mut w, mut h) = (width, height);
    let mut raw = Vec::new();
    raw.try_reserve_exact(rgba.len()).map_err(|_| GpuError::Frame("foliage mip allocation failed"))?;
    raw.extend_from_slice(rgba);
    let level_count = 32 - width.max(height).leading_zeros();
    let mut levels = Vec::new();
    levels.try_reserve_exact(level_count as usize).map_err(|_| GpuError::Frame("foliage mip allocation failed"))?;
    let mut first = Vec::new();
    first.try_reserve_exact(raw.len()).map_err(|_| GpuError::Frame("foliage mip allocation failed"))?;
    first.extend_from_slice(&raw);
    levels.push((w, h, first));
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let byte_count = usize::try_from(u64::from(nw) * u64::from(nh) * 4)
            .map_err(|_| GpuError::Frame("foliage mip size overflow"))?;
        let mut next = Vec::new();
        next.try_reserve_exact(byte_count).map_err(|_| GpuError::Frame("foliage mip allocation failed"))?;
        for y in 0..nh {
            for x in 0..nw {
                let mut rgb = [0f32; 3];
                let mut alpha = 0.;
                let mut count = 0.;
                for sy in y * h / nh..(y + 1) * h / nh {
                    for sx in x * w / nw..(x + 1) * w / nw {
                        let i = ((sy as usize * w as usize) + sx as usize) * 4;
                        let a = f32::from(raw[i + 3]) / 255.;
                        for c in 0..3 {
                            rgb[c] += srgb_to_linear(raw[i + c]) * a;
                        }
                        alpha += a;
                        count += 1.;
                    }
                }
                for channel in rgb {
                    next.push(linear_to_srgb(if alpha > 0. { channel / alpha } else { 0. }));
                }
                next.push((alpha / count * 255.).round() as u8);
            }
        }
        let mut output = Vec::new();
        output.try_reserve_exact(next.len()).map_err(|_| GpuError::Frame("foliage mip allocation failed"))?;
        output.extend_from_slice(&next);
        if threshold > 0 {
            let mut histogram = [0usize; 256];
            for p in next.as_chunks::<4>().0 {
                histogram[p[3] as usize] += 1;
            }
            let total = (next.len() / 4) as f64;
            let mut best_scale = 1.0f32;
            let mut best_error =
                ((next.as_chunks::<4>().0.iter().filter(|p| p[3] >= threshold).count() as f64 / total) - coverage)
                    .abs();
            let mut count = 0usize;
            for a in (1..=255).rev() {
                count += histogram[a];
                let error = (count as f64 / total - coverage).abs();
                let scale = (f32::from(threshold) - 0.499) / a as f32;
                if error < best_error || (error == best_error && (scale - 1.).abs() < (best_scale - 1.).abs()) {
                    best_error = error;
                    best_scale = scale;
                }
            }
            for p in output.as_chunks_mut::<4>().0 {
                p[3] = (f32::from(p[3]) * best_scale).round().clamp(0., 255.) as u8;
            }
        }
        levels.push((nw, nh, output));
        raw = next;
        (w, h) = (nw, nh);
    }
    Ok(levels)
}

impl InstancedMesh {
    /// Estimated GPU payload retained by this externally owned foliage asset.
    /// Texture sizes count RGBA8 mip payload; driver allocation overhead is not exposed by wgpu.
    pub fn gpu_memory_bytes(&self) -> u64 {
        let buffers = crate::saturating_payload_sum(
            [
                &self.vertices,
                &self.indices,
                &self.instances,
                &self.previous_instances,
                &self.camera,
                &self.shadow_camera,
                &self.history,
                &self.cutoff,
            ]
            .into_iter()
            .map(Buffer::size),
        );
        let cached_shadow_cameras = self
            .shadow_bindings
            .lock()
            .map_or(0, |bindings| crate::saturating_payload_sum(bindings.values().map(|cached| cached.camera.size())));
        crate::saturating_payload_sum([
            buffers,
            cached_shadow_cameras,
            self.color_texture_bytes,
            self.material_texture_bytes,
        ])
    }

    /// CPU upload scratch capacity retained by this asset.
    pub fn cpu_memory_bytes(&self) -> u64 {
        #[cfg(feature = "world-vegetation")]
        {
            ((self.upload_current.capacity() + self.upload_previous.capacity()) * std::mem::size_of::<MeshInstance>())
                as u64
        }
        #[cfg(not(feature = "world-vegetation"))]
        {
            0
        }
    }

    pub(crate) fn has_instances(&self) -> bool {
        self.count != 0
    }
    /// Set linear RGBA normal and occlusion/roughness/metallic maps of equal size.
    /// Normal maps use tangent-space XYZ in RGB. ORM uses R, G and B respectively.
    pub fn set_pbr_maps(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        normal: &[u8],
        orm: &[u8],
    ) -> Result<(), GpuError> {
        let limit = gpu.device.limits().max_texture_dimension_2d.min(8192);
        let pixels = u64::from(width) * u64::from(height);
        if width == 0
            || height == 0
            || width > limit
            || height > limit
            || pixels > 16_777_216
            || normal.len() as u64 != pixels * 4
            || orm.len() as u64 != pixels * 4
        {
            return Err(GpuError::Frame("invalid foliage PBR maps"));
        }
        self.material_views = [linear_map(gpu, width, height, normal)?, linear_map(gpu, width, height, orm)?];
        self.material_texture_bytes = mip_payload_bytes(width, height) * 2;
        self.rebind_material(gpu);
        gpu.queue.write_buffer(&self.cutoff, 12, bytemuck::cast_slice(&[1f32]));
        Ok(())
    }

    /// Restore the default bent normals and rough dielectric material.
    pub fn clear_pbr_maps(&self, queue: &Queue) {
        queue.write_buffer(&self.cutoff, 12, bytemuck::cast_slice(&[0f32]));
    }

    fn rebind_material(&mut self, gpu: &GpuContext) {
        self.shadow_bindings.get_mut().unwrap().clear();
        let textures = (&self.texture_view, &self.sampler, &self.material_views);
        self.bind = make_bind(&gpu.device, &self.layout, &self.camera, textures, &self.cutoff, &self.history);
        self.shadow_bind =
            make_bind(&gpu.device, &self.layout, &self.shadow_camera, textures, &self.cutoff, &self.history);
    }
    /// Create one reusable mesh for one asset variant and LOD.
    pub fn new(
        gpu: &GpuContext,
        vertices: &[InstanceVertex],
        indices: &[u32],
        capacity: u32,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Self, GpuError> {
        let limits = gpu.device.limits();
        let size = u64::from(capacity) * std::mem::size_of::<MeshInstance>() as u64;
        if vertices.is_empty()
            || indices.is_empty()
            || !indices.len().is_multiple_of(3)
            || indices.len() > u32::MAX as usize
            || indices.iter().any(|&i| i as usize >= vertices.len())
            || vertices
                .iter()
                .any(|v| !v.position.iter().chain(&v.normal).chain(&v.color).chain(&v.uv).all(|x| x.is_finite()))
            || capacity == 0
            || size > limits.max_buffer_size
            || std::mem::size_of_val(vertices) as u64 > limits.max_buffer_size
            || std::mem::size_of_val(indices) as u64 > limits.max_buffer_size
        {
            return Err(GpuError::Frame("invalid instanced mesh"));
        }
        let init = |label, contents: &[u8], usage| {
            gpu.device.create_buffer_init(&util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let vertices = init("instance mesh vertices", bytemuck::cast_slice(vertices), BufferUsages::VERTEX);
        let index_count = indices.len() as u32;
        let indices = init("instance mesh indices", bytemuck::cast_slice(indices), BufferUsages::INDEX);
        let instances = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("mesh instances"),
            size,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let previous_instances = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("previous mesh instances"),
            size,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("instance camera"),
            size: 64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_camera = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("instance shadow camera"),
            size: 64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let history = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("foliage history matrices"),
            size: 128,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cutoff = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("foliage cutoff"),
            contents: bytemuck::cast_slice(&[0.5f32, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let sampler = gpu.device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("instance layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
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
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("instance pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = gpu.shader(
            "instanced mesh",
            concat!(
                include_str!("instanced_mesh.wgsl"),
                "\n",
                include_str!("cascade_scene_bindings.wgsl"),
                "\n",
                include_str!("cascade_sampling.wgsl"),
                "\n",
                include_str!("local_shadow_sampling.wgsl"),
                "\n",
                include_str!("cluster_shadow.wgsl"),
                "\n",
                include_str!("environment.wgsl")
            ),
        )?;
        let lighting_layout = foliage_lighting_layout(&gpu.device);
        let geometry_layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("foliage scene pipeline layout"),
            bind_group_layouts: &[Some(&layout), Some(&lighting_layout)],
            immediate_size: 0,
        });
        let vertex_attrs = vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 5 => Float32x2];
        let instance_attrs = vertex_attr_array![3 => Float32x4, 4 => Float32x4];
        let previous_attrs = vertex_attr_array![6 => Float32x4, 7 => Float32x4];
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("instanced mesh"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceVertex>() as u64,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &instance_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &previous_attrs,
                    }),
                ],
            },
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState::from(color_format))],
            }),
            multiview_mask: None,
            cache: None,
        });
        let geometry_pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("foliage forward geometry"),
            layout: Some(&geometry_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceVertex>() as u64,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &instance_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &previous_attrs,
                    }),
                ],
            },
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_geometry"),
                compilation_options: Default::default(),
                targets: &[
                    Some(ColorTargetState::from(color_format)),
                    Some(ColorTargetState::from(TextureFormat::Rgba16Float)),
                    Some(ColorTargetState::from(TextureFormat::Rgba16Float)),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("instance shadow"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceVertex>() as u64,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &instance_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &previous_attrs,
                    }),
                ],
            },
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: DepthBiasState { constant: 1, slope_scale: 1., clamp: 0. },
            }),
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_shadow"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let motion_pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("foliage motion"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceVertex>() as u64,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &instance_attrs,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshInstance>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &previous_attrs,
                    }),
                ],
            },
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_motion"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState::from(TextureFormat::Rgba16Float))],
            }),
            multiview_mask: None,
            cache: None,
        });
        let white = gpu.device.create_texture(&TextureDescriptor {
            label: Some("white foliage"),
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            white.as_image_copy(),
            &[255; 4],
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: None },
            Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let view = white.create_view(&Default::default());
        let material_views =
            [linear_map(gpu, 1, 1, &[128, 128, 255, 255])?, linear_map(gpu, 1, 1, &[255, 230, 0, 255])?];
        let bind = make_bind(&gpu.device, &layout, &camera, (&view, &sampler, &material_views), &cutoff, &history);
        let shadow_bind =
            make_bind(&gpu.device, &layout, &shadow_camera, (&view, &sampler, &material_views), &cutoff, &history);
        Ok(Self {
            vertices,
            indices,
            instances,
            previous_instances,
            camera,
            bind,
            shadow_bind,
            shadow_bindings: Mutex::new(HashMap::new()),
            texture_view: view,
            material_views,
            color_texture_bytes: 4,
            material_texture_bytes: 8,
            shadow_camera,
            history,
            layout,
            sampler,
            cutoff,
            pipeline,
            geometry_pipeline,
            geometry_formats: (color_format, depth_format),
            shadow_pipeline,
            motion_pipeline,
            index_count,
            count: 0,
            capacity,
            #[cfg(feature = "world-vegetation")]
            upload_current: Vec::new(),
            upload_previous: Vec::new(),
        })
    }

    pub fn upload(&mut self, queue: &Queue, instances: &[MeshInstance]) -> Result<(), GpuError> {
        self.upload_with_history(queue, instances, instances)
    }

    /// Upload sorted, disjoint instance ranges without touching the rest of the buffers.
    pub fn upload_ranges(
        &mut self,
        queue: &Queue,
        instances: &[MeshInstance],
        ranges: &[std::ops::Range<usize>],
    ) -> Result<(), GpuError> {
        if instances.len() != self.count as usize
            || instances.len() > self.capacity as usize
            || !instances.iter().all(valid_instance)
        {
            return Err(GpuError::Frame("invalid mesh instance range upload"));
        }
        let mut previous_end = 0;
        for range in ranges {
            if range.start < previous_end || range.start >= range.end || range.end > instances.len() {
                return Err(GpuError::Frame("invalid mesh instance upload ranges"));
            }
            let offset = (range.start * std::mem::size_of::<MeshInstance>()) as u64;
            let changed = bytemuck::cast_slice(&instances[range.clone()]);
            queue.write_buffer(&self.instances, offset, changed);
            queue.write_buffer(&self.previous_instances, offset, changed);
            previous_end = range.end;
        }
        Ok(())
    }

    /// Previous transforms must correspond to the same instances in the same order.
    pub fn upload_with_history(
        &mut self,
        queue: &Queue,
        instances: &[MeshInstance],
        previous: &[MeshInstance],
    ) -> Result<(), GpuError> {
        if instances.len() > self.capacity as usize
            || previous.len() != instances.len()
            || !instances.iter().chain(previous).all(valid_instance)
        {
            return Err(GpuError::Frame("invalid mesh instances"));
        }
        if !instances.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(instances));
            queue.write_buffer(&self.previous_instances, 0, bytemuck::cast_slice(previous));
        }
        self.count = instances.len() as u32;
        Ok(())
    }

    /// Mark instances without matching previous geometry as invalid for temporal
    /// reprojection, such as newly spawned instances or changed LODs.
    pub fn upload_with_validity(
        &mut self,
        queue: &Queue,
        instances: &[MeshInstance],
        previous: &[MeshInstance],
        history_valid: &[bool],
    ) -> Result<(), GpuError> {
        if history_valid.len() != instances.len()
            || previous.len() != instances.len()
            || instances.len() > self.capacity as usize
            || !instances.iter().all(valid_instance)
            || !previous.iter().zip(history_valid).all(|(p, &valid)| !valid || valid_instance(p))
        {
            return Err(GpuError::Frame("invalid instance history flags"));
        }
        self.upload_previous.clear();
        self.upload_previous
            .try_reserve(previous.len())
            .map_err(|_| GpuError::Frame("instance upload allocation failed"))?;
        self.upload_previous.extend(previous.iter().zip(instances).zip(history_valid).map(
            |((&p, &current), &valid)| {
                if valid {
                    p
                } else {
                    MeshInstance { scale: 0., ..current }
                }
            },
        ));
        if !self.upload_previous.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(instances));
            queue.write_buffer(&self.previous_instances, 0, bytemuck::cast_slice(&self.upload_previous));
        }
        self.count = instances.len() as u32;
        Ok(())
    }

    /// Upload one world vegetation batch for this mesh's variant and LOD.
    #[cfg(feature = "world-vegetation")]
    pub fn upload_vegetation(
        &mut self,
        queue: &Queue,
        batch: &[gv_world::vegetation::DrawHistory],
    ) -> Result<(), GpuError> {
        let convert = |p: gv_world::vegetation::DrawInstance| MeshInstance {
            position: p.position,
            rotation: p.rotation,
            scale: p.scale,
        };
        if batch.len() > self.capacity as usize {
            return Err(GpuError::Frame("invalid vegetation instance count"));
        }
        self.upload_current.clear();
        self.upload_previous.clear();
        self.upload_current
            .try_reserve(batch.len())
            .map_err(|_| GpuError::Frame("vegetation upload allocation failed"))?;
        self.upload_previous
            .try_reserve(batch.len())
            .map_err(|_| GpuError::Frame("vegetation upload allocation failed"))?;
        for item in batch {
            let now = convert(item.current);
            let before = if item.valid { convert(item.previous) } else { MeshInstance { scale: 0., ..now } };
            if !valid_instance(&now) || (item.valid && !valid_instance(&before)) {
                self.upload_current.clear();
                self.upload_previous.clear();
                return Err(GpuError::Frame("invalid vegetation instance history"));
            }
            self.upload_current.push(now);
            self.upload_previous.push(before);
        }
        // Validate the entire batch before changing GPU buffers or the draw count.
        if !self.upload_current.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.upload_current));
            queue.write_buffer(&self.previous_instances, 0, bytemuck::cast_slice(&self.upload_previous));
        }
        self.count = self.upload_current.len() as u32;
        Ok(())
    }

    /// Replace the sRGB foliage texture and alpha cutoff used by both passes.
    pub fn set_texture(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        rgba: &[u8],
        cutoff: f32,
    ) -> Result<(), GpuError> {
        let limit = gpu.device.limits().max_texture_dimension_2d;
        if width == 0
            || height == 0
            || width > limit
            || height > limit
            || width > 8192
            || height > 8192
            || u64::from(width) * u64::from(height) > 16_777_216
            || !cutoff.is_finite()
            || !(0. ..=1.).contains(&cutoff)
            || u64::from(width) * u64::from(height) * 4 != rgba.len() as u64
        {
            return Err(GpuError::Frame("invalid foliage texture"));
        }
        let levels = foliage_mips(width, height, rgba, cutoff)?;
        let size = Extent3d { width, height, depth_or_array_layers: 1 };
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("foliage color"),
            size,
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, (w, h, bytes)) in levels.iter().enumerate() {
            gpu.queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: Origin3d::ZERO,
                    aspect: TextureAspect::All,
                },
                bytes,
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
                Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
            );
        }
        let view = texture.create_view(&Default::default());
        self.texture_view = view;
        self.color_texture_bytes = mip_payload_bytes(width, height);
        self.rebind_material(gpu);
        gpu.queue.write_buffer(&self.cutoff, 0, bytemuck::cast_slice(&[cutoff]));
        Ok(())
    }

    pub fn set_shadow_camera(&self, queue: &Queue, matrix: Mat4) -> Result<(), GpuError> {
        if !matrix.is_finite() {
            return Err(GpuError::Frame("invalid shadow camera"));
        }
        queue.write_buffer(&self.shadow_camera, 0, bytemuck::cast_slice(&matrix.to_cols_array()));
        Ok(())
    }

    /// Supply previous-frame camera transforms and wind.
    /// Matrices must use the same origin-relative coordinate system as `set_camera`.
    pub fn set_motion_history(
        &self,
        queue: &Queue,
        previous_vp: Mat4,
        previous_view: Mat4,
        wind: FoliageWind,
    ) -> Result<(), GpuError> {
        if !previous_vp.is_finite() || !previous_view.is_finite() {
            return Err(GpuError::Frame("invalid foliage history"));
        }
        let direction = glam::Vec2::from_array(wind.direction_xz);
        if !direction.is_finite()
            || !direction.length_squared().is_finite()
            || !wind.strength.is_finite()
            || !(0. ..=2.).contains(&wind.strength)
            || !wind.time_seconds.is_finite()
            || (wind.strength > 0. && direction.length_squared() < 1e-8)
        {
            return Err(GpuError::Frame("invalid previous foliage wind"));
        }
        let direction = direction.normalize_or_zero();
        let time = f64::from(wind.time_seconds).rem_euclid(20. * std::f64::consts::PI / 1.7) as f32;
        queue.write_buffer(&self.history, 0, bytemuck::cast_slice(&previous_vp.to_cols_array()));
        queue.write_buffer(&self.history, 64, bytemuck::cast_slice(&previous_view.to_cols_array()));
        queue.write_buffer(&self.cutoff, 32, bytemuck::cast_slice(&[direction.x, direction.y, wind.strength, time]));
        Ok(())
    }

    /// Draw motion and previous view depth into an RGBA16Float attachment.
    pub fn draw_motion<'a>(&'a self, pass: &mut RenderPass<'a>) {
        self.draw_with(pass, &self.motion_pipeline, &self.bind);
    }

    /// Set a camera-relative XZ distance fade for color and shadow geometry.
    /// Pass None to disable the fade. Coordinates share the instance origin.
    pub fn set_distance_fade(&self, queue: &Queue, fade: Option<([f32; 2], f32, f32)>) -> Result<(), GpuError> {
        let values = match fade {
            Some((eye, start, end))
                if eye.iter().all(|v| v.is_finite())
                    && start.is_finite()
                    && end.is_finite()
                    && start >= 0.
                    && end > start =>
            {
                [eye[0], eye[1], start, end]
            }
            Some(_) => return Err(GpuError::Frame("invalid foliage distance fade")),
            None => [0.; 4],
        };
        queue.write_buffer(&self.cutoff, 48, bytemuck::cast_slice(&values));
        Ok(())
    }

    /// Set shared wind for the color and shadow passes. Mesh vertices above
    /// local Y=0 bend proportionally to their height.
    pub fn set_wind(&self, queue: &Queue, wind: FoliageWind) -> Result<(), GpuError> {
        let direction = glam::Vec2::from_array(wind.direction_xz);
        if !direction.is_finite()
            || !direction.length_squared().is_finite()
            || !wind.strength.is_finite()
            || wind.strength < 0.
            || wind.strength > 2.
            || !wind.time_seconds.is_finite()
            || (wind.strength > 0. && direction.length_squared() < 1e-8)
        {
            return Err(GpuError::Frame("invalid foliage wind"));
        }
        let direction = direction.normalize_or_zero();
        let time = f64::from(wind.time_seconds).rem_euclid(20. * std::f64::consts::PI / 1.7) as f32;
        queue.write_buffer(&self.cutoff, 16, bytemuck::cast_slice(&[direction.x, direction.y, wind.strength, time]));
        Ok(())
    }

    /// Create an independent camera binding for a shadow pass.
    pub(crate) fn shadow_binding_for(&self, gpu: &GpuContext, slot: ShadowBindingSlot, matrix: Mat4) -> BindGroup {
        use wgpu::util::DeviceExt;
        let mut cache = self.shadow_bindings.lock().unwrap();
        let entry = cache.entry(slot).or_insert_with(|| {
            let camera = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("foliage shadow camera"),
                contents: bytemuck::cast_slice(&matrix.to_cols_array()),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            });
            let binding = make_bind(
                &gpu.device,
                &self.layout,
                &camera,
                (&self.texture_view, &self.sampler, &self.material_views),
                &self.cutoff,
                &self.history,
            );
            CachedShadowBinding { matrix, camera, binding }
        });
        if entry.matrix != matrix {
            gpu.queue.write_buffer(&entry.camera, 0, bytemuck::cast_slice(&matrix.to_cols_array()));
            entry.matrix = matrix;
        }
        entry.binding.clone()
    }

    pub(crate) fn draw_shadow_with_binding<'a>(&'a self, pass: &mut RenderPass<'a>, binding: &'a BindGroup) {
        self.draw_with(pass, &self.shadow_pipeline, binding);
    }

    /// Draw into a depth-only pass using the shadow camera and the same alpha mask.
    pub fn draw_shadow<'a>(&'a self, pass: &mut RenderPass<'a>) {
        self.draw_with(pass, &self.shadow_pipeline, &self.shadow_bind);
    }

    /// Update before submitting the render pass. The matrix uses origin-relative coordinates.
    pub fn set_camera(&self, queue: &Queue, matrix: Mat4) -> Result<(), GpuError> {
        if !matrix.is_finite() {
            return Err(GpuError::Frame("invalid instance camera"));
        }
        queue.write_buffer(&self.camera, 0, bytemuck::cast_slice(&matrix.to_cols_array()));
        Ok(())
    }

    pub(crate) fn geometry_formats(&self) -> (TextureFormat, TextureFormat) {
        self.geometry_formats
    }

    /// Draw into the forward renderer's HDR, surface and motion attachments.
    pub fn draw_geometry<'a>(&'a self, pass: &mut RenderPass<'a>, lighting: &'a BindGroup) {
        pass.set_bind_group(1, lighting, &[]);
        self.draw_with(pass, &self.geometry_pipeline, &self.bind);
    }

    /// Set the camera and history for the forward geometry pass.
    pub fn set_geometry_camera(
        &self,
        queue: &Queue,
        vp: Mat4,
        previous_vp: Mat4,
        previous_view: Mat4,
        jitter: glam::Vec2,
    ) -> Result<(), GpuError> {
        if !previous_vp.is_finite() || !previous_view.is_finite() || !jitter.is_finite() {
            return Err(GpuError::Frame("invalid foliage camera history"));
        }
        self.set_camera(queue, vp)?;
        let mut history = [0.; 32];
        history[..16].copy_from_slice(&previous_vp.to_cols_array());
        history[16..].copy_from_slice(&previous_view.to_cols_array());
        queue.write_buffer(&self.history, 0, bytemuck::cast_slice(&history));
        queue.write_buffer(&self.cutoff, 4, bytemuck::cast_slice(&jitter.to_array()));
        Ok(())
    }

    pub fn draw<'a>(&'a self, pass: &mut RenderPass<'a>) {
        self.draw_with(pass, &self.pipeline, &self.bind);
    }

    fn draw_with<'a>(&'a self, pass: &mut RenderPass<'a>, pipeline: &'a RenderPipeline, bind: &'a BindGroup) {
        if self.count == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_vertex_buffer(2, self.previous_instances.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn shadow_bindings_reuse_slots_and_invalidate_on_material_change() {
        let gpu = GpuContext::headless().unwrap();
        let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].map(|position| InstanceVertex {
            position,
            normal: [0., 0., 1.],
            color: [1.; 4],
            uv: [0.; 2],
        });
        let mut mesh =
            InstancedMesh::new(&gpu, &vertices, &[0, 1, 2], 1, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float)
                .unwrap();
        mesh.shadow_binding_for(&gpu, ShadowBindingSlot::Cascade(0), Mat4::IDENTITY);
        let moved = Mat4::from_translation(glam::Vec3::X);
        mesh.shadow_binding_for(&gpu, ShadowBindingSlot::Cascade(0), moved);
        mesh.shadow_binding_for(&gpu, ShadowBindingSlot::Cascade(1), Mat4::IDENTITY);
        {
            let cache = mesh.shadow_bindings.lock().unwrap();
            assert_eq!(cache.len(), 2);
            assert_eq!(cache[&ShadowBindingSlot::Cascade(0)].matrix, moved);
            assert_eq!(cache[&ShadowBindingSlot::Cascade(1)].matrix, Mat4::IDENTITY);
        }
        mesh.rebind_material(&gpu);
        assert!(mesh.shadow_bindings.lock().unwrap().is_empty());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn foliage_lighting_distinguishes_front_and_back_faces() {
        let gpu = GpuContext::headless().unwrap();
        let vertices: Vec<_> = [-0.5, 0.5]
            .into_iter()
            .flat_map(|x| {
                [[x - 0.35, -0.6, 0.5], [x + 0.35, -0.6, 0.5], [x, 0.6, 0.5]].map(|position| InstanceVertex {
                    position,
                    normal: [0., 1., 0.],
                    color: [1.; 4],
                    uv: [0.5; 2],
                })
            })
            .collect();
        let mut mesh = InstancedMesh::new(
            &gpu,
            &vertices,
            &[0, 1, 2, 3, 5, 4],
            1,
            TextureFormat::Rgba8Unorm,
            TextureFormat::Depth32Float,
        )
        .unwrap();
        mesh.upload(&gpu.queue, &[MeshInstance { position: [0.; 3], scale: 1., rotation: [0., 0., 0., 1.] }]).unwrap();
        mesh.set_camera(&gpu.queue, Mat4::IDENTITY).unwrap();
        let texture = |format, usage| {
            gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let color = texture(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let depth = texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT);
        let cv = color.create_view(&Default::default());
        let dv = depth.create_view(&Default::default());
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 256,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            mesh.draw(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
            },
            Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let front = bytes[32 * 256 + 16 * 4];
        let back = bytes[32 * 256 + 48 * 4];
        assert!(front > back.saturating_add(30), "front={front} back={back}");
        drop(bytes);
        read.unmap();
    }

    #[cfg(feature = "world-vegetation")]
    #[test]
    fn streamed_vegetation_reaches_gpu_motion_pass() {
        use glam::{DVec3, UVec2};
        use gv_terrain::{
            region_codec,
            scatter::{ScatterConfig, ScatterRules},
            IVec2Compat, RegionId, TerrainRegion,
        };
        use gv_world::vegetation::{VegetationCache, VegetationHistory};
        use std::{
            collections::BTreeMap,
            time::{SystemTime, UNIX_EPOCH},
        };
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gv-vegetation-gpu-{stamp}.gvs"));
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let region = TerrainRegion::new(id, UVec2::splat(3));
        let pack = BTreeMap::from([(gv_world::region_entry(id), region_codec::encode(&region).unwrap())]);
        std::fs::write(&path, gv_assets::stream_pack::encode(&pack).unwrap()).unwrap();
        let mut world = gv_world::WorldStream::new(path.clone(), 3, 0, 0, 1, 1).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let changes = loop {
            assert!(std::time::Instant::now() < deadline);
            let changes = world.update(DVec3::ZERO, 1, 1).unwrap();
            if !changes.loaded.is_empty() {
                break changes;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        let config = ScatterConfig {
            cell_size: 0.25,
            minimum_spacing: 0.2,
            minimum_scale: 1.,
            maximum_scale: 1.,
            max_candidates: 1000,
            seed: 42,
        };
        let mut cache = VegetationCache::new(config, ScatterRules::default(), 1);
        assert_eq!(cache.update(&world, &changes, &[], 1, |_, _| 1.).rebuilt, 1);
        let mut history = VegetationHistory::default();
        let origin = DVec3::new(1., 0., 1.);
        let first = history.update(&cache, origin, origin, &[], 10.).unwrap();
        assert!(first[&(0, 0)].iter().all(|p| !p.valid));
        let planes = [
            [1., 0., 0., 10.],
            [-1., 0., 0., 10.],
            [0., 1., 0., 10.],
            [0., -1., 0., 10.],
            [0., 0., 1., 10.],
            [0., 0., -1., 10.],
        ];
        let second = history.update_in_frustum(&cache, origin, origin, &[], 10., &planes, 0.1).unwrap();
        assert!(second[&(0, 0)].iter().all(|p| p.valid));
        let batch = &second[&(0, 0)];
        assert!(!batch.is_empty());
        let gpu = GpuContext::headless().unwrap();
        let vertices = [[-0.04, 0., -0.04], [0.04, 0., -0.04], [0., 0., 0.04]].map(|position| InstanceVertex {
            position,
            normal: [0., 1., 0.],
            color: [1.; 4],
            uv: [0.5, 0.5],
        });
        let mut mesh = InstancedMesh::new(
            &gpu,
            &vertices,
            &[0, 1, 2],
            batch.len() as u32,
            TextureFormat::Rgba8Unorm,
            TextureFormat::Depth32Float,
        )
        .unwrap();
        mesh.upload_vegetation(&gpu.queue, batch).unwrap();
        let projection = Mat4::from_cols_array(&[0.8, 0., 0., 0., 0., 0., 0., 0., 0., 0.8, 0., 0., 0., 0., 0.5, 1.]);
        mesh.set_camera(&gpu.queue, projection).unwrap();
        mesh.set_motion_history(
            &gpu.queue,
            projection,
            Mat4::IDENTITY,
            FoliageWind { direction_xz: [1., 0.], strength: 0., time_seconds: 0. },
        )
        .unwrap();
        let texture = |format, usage| {
            gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let motion = texture(TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let depth = texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT);
        let mv = motion.create_view(&Default::default());
        let dv = depth.create_view(&Default::default());
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 512,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &mv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            mesh.draw_motion(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            motion.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
            },
            Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let values = bytemuck::cast_slice::<u8, u16>(&bytes);
        assert!(values.as_chunks::<4>().0.iter().any(|p| half::f16::from_bits(p[3]).to_f32() > 0.9));
        drop(bytes);
        read.unmap();
        drop(world);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn foliage_mips_keep_odd_edges_and_ignore_transparent_color() {
        let pixels = [255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 0];
        let levels = foliage_mips(3, 1, &pixels, 0.5).unwrap();
        assert_eq!(levels.len(), 2);
        assert_eq!((levels[1].0, levels[1].1), (1, 1));
        assert_eq!(&levels[1].2[..3], &[255, 0, 0]);
        assert!(levels[1].2[3] > 0);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn indexed_instances_render_at_separate_positions() {
        let gpu = GpuContext::headless().expect("GPU adapter required for instancing test");
        let vertices = [
            InstanceVertex {
                position: [-0.25, -0.5, 0.5],
                normal: [0., 1., 0.],
                color: [1., 0., 0., 1.],
                uv: [0.5, 0.5],
            },
            InstanceVertex {
                position: [0.25, -0.5, 0.5],
                normal: [0., 1., 0.],
                color: [1., 0., 0., 1.],
                uv: [0.5, 0.5],
            },
            InstanceVertex { position: [0., 0.5, 0.5], normal: [0., 1., 0.], color: [1., 0., 0., 1.], uv: [0.5, 0.5] },
        ];
        let mut mesh =
            InstancedMesh::new(&gpu, &vertices, &[0, 1, 2], 2, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float)
                .unwrap();
        assert!(mesh.set_distance_fade(&gpu.queue, Some(([0., 0.], 5., 4.))).is_err());
        assert!(mesh.set_distance_fade(&gpu.queue, Some(([f32::NAN, 0.], 1., 4.))).is_err());
        mesh.set_distance_fade(&gpu.queue, Some(([0., 0.], 1., 4.))).unwrap();
        mesh.set_distance_fade(&gpu.queue, None).unwrap();
        let placements = [-0.5, 0.5].map(|x| gv_world::vegetation::DrawInstance {
            position: [x, 0., 0.],
            scale: 1.,
            rotation: [0., 0., 0., 1.],
        });
        let instances = placements.map(|p| MeshInstance { position: p.position, scale: p.scale, rotation: p.rotation });
        mesh.upload(&gpu.queue, &instances).unwrap();
        assert!(mesh.upload(&gpu.queue, &[instances[0]; 3]).is_err());
        mesh.set_camera(&gpu.queue, Mat4::IDENTITY).unwrap();
        let texture = |format, usage| {
            gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let color = texture(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let depth = texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let color_view = color.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 256,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            mesh.draw(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
            },
            Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        for x in [16, 48] {
            assert!(bytes[32 * 256 + x * 4] > 100);
        }
        assert_eq!(bytes[32 * 256 + 32 * 4], 0);
        drop(bytes);
        read.unmap();
        let previous_instances = instances.map(|mut p| {
            p.position[1] += 0.3;
            p
        });
        assert!(mesh.upload_with_history(&gpu.queue, &instances, &previous_instances[..1]).is_err());
        mesh.upload_with_history(&gpu.queue, &instances, &previous_instances).unwrap();
        assert!(mesh.upload_with_validity(&gpu.queue, &instances, &previous_instances, &[true]).is_err());
        #[cfg(feature = "world-vegetation")]
        {
            let convert = |p: MeshInstance| gv_world::vegetation::DrawInstance {
                position: p.position,
                rotation: p.rotation,
                scale: p.scale,
            };
            let batch = [0, 1].map(|i| gv_world::vegetation::DrawHistory {
                current: convert(instances[i]),
                previous: convert(previous_instances[i]),
                valid: i == 0,
            });
            mesh.upload_vegetation(&gpu.queue, &batch).unwrap();
        }
        #[cfg(not(feature = "world-vegetation"))]
        mesh.upload_with_validity(&gpu.queue, &instances, &previous_instances, &[true, false]).unwrap();
        let previous_wind = FoliageWind { direction_xz: [1., 0.], strength: 1., time_seconds: 0. };
        mesh.set_motion_history(
            &gpu.queue,
            Mat4::from_translation(glam::Vec3::new(0.2, 0., 0.)),
            Mat4::IDENTITY,
            previous_wind,
        )
        .unwrap();
        let motion = texture(TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let motion_view = motion.create_view(&Default::default());
        let motion_read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 512,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &motion_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            mesh.draw_motion(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            motion.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &motion_read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
            },
            Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        motion_read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = motion_read.slice(..).get_mapped_range().unwrap();
        let values = bytemuck::cast_slice::<u8, u16>(&bytes);
        let offset = 32 * 256 + 16 * 4;
        let velocity = half::f16::from_bits(values[offset]).to_f32();
        let vertical_velocity = half::f16::from_bits(values[offset + 1]).to_f32();
        let previous_depth = half::f16::from_bits(values[offset + 2]).to_f32();
        let gust = (-0.075f32).sin() + 0.35 * (0.6425f32).sin();
        let center_y = 1. - 2. * 32.5 / 64.;
        assert!((velocity - (0.1 + (center_y + 0.5) * 0.25 * gust)).abs() < 0.002);
        assert!((vertical_velocity + 0.15).abs() < 0.002);
        assert_eq!(half::f16::from_bits(values[32 * 256 + 48 * 4 + 3]).to_f32(), 0., "new instances reject history");
        assert!((previous_depth - 0.5).abs() < 0.002);
        let upper = 24 * 256 + 16 * 4;
        let wind_velocity = half::f16::from_bits(values[upper]).to_f32();
        let y = 1. - 2. * 24.5 / 64.;
        let expected = 0.1 + (y + 0.5) * 0.25 * gust;
        assert!((wind_velocity - expected).abs() < 0.002);
        drop(bytes);
        motion_read.unmap();
        mesh.set_shadow_camera(&gpu.queue, Mat4::IDENTITY).unwrap();
        let shadow_depth = |mesh: &InstancedMesh| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                mesh.draw_shadow(&mut pass);
            }
            encoder.copy_texture_to_buffer(
                depth.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
                },
                Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let value = f32::from_ne_bytes(bytes[32 * 256 + 16 * 4..32 * 256 + 16 * 4 + 4].try_into().unwrap());
            drop(bytes);
            read.unmap();
            value
        };
        assert!(shadow_depth(&mesh) < 0.9);
        assert!(mesh
            .set_wind(&gpu.queue, FoliageWind { direction_xz: [0., 0.], strength: 1., time_seconds: 0. })
            .is_err());
        mesh.set_wind(&gpu.queue, FoliageWind { direction_xz: [1., 0.], strength: 2., time_seconds: 0.9 }).unwrap();
        assert_eq!(shadow_depth(&mesh), 1., "wind must move shadow geometry");
        mesh.set_wind(&gpu.queue, FoliageWind { direction_xz: [1., 0.], strength: 0., time_seconds: 0. }).unwrap();
        mesh.set_texture(&gpu, 1, 1, &[255, 255, 255, 0], 0.5).unwrap();
        assert_eq!(shadow_depth(&mesh), 1.);
        assert!(mesh.set_texture(&gpu, 1, 1, &[0], 0.5).is_err());
    }
}
