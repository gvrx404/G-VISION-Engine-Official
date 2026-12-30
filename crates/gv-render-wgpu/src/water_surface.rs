//! Transparent, depth-tested water surfaces in floating-origin coordinates.
use crate::{GpuContext, GpuError};
use gv_terrain::water::WaterMesh;
use wgpu::{util::DeviceExt, *};

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct View {
    matrix: [f32; 16],
    eye: [f32; 4],
    tint: [f32; 4],
    previous_vp: [f32; 16],
    previous_view: [f32; 16],
    current_view: [f32; 16],
    jitter: [f32; 4],
    clip_to_view: [f32; 16],
}

/// Camera transforms used to reproject water into the previous frame.
#[derive(Clone, Copy)]
pub struct WaterMotionCamera {
    pub current_view: glam::Mat4,
    pub previous_vp: glam::Mat4,
    pub previous_view: glam::Mat4,
    pub jitter: glam::Vec2,
}

/// Environment and screen-space reflection settings for the water surface.
#[derive(Clone, Copy, Debug)]
pub struct WaterReflectionConfig {
    pub strength: f32,
    pub max_distance: f32,
    pub thickness: f32,
}

impl Default for WaterReflectionConfig {
    fn default() -> Self {
        Self { strength: 0.8, max_distance: 30., thickness: 0.2 }
    }
}

/// Optical settings for a water material. Tint remains part of the view settings.
#[derive(Debug, Default, Clone, Copy)]
pub struct WaterOptics {
    pub refraction_pixels: f32,
    pub absorption: Option<[f32; 3]>,
    pub reflection: Option<WaterReflectionConfig>,
}

impl WaterOptics {
    fn valid(self) -> bool {
        self.refraction_pixels.is_finite()
            && (0. ..=64.).contains(&self.refraction_pixels)
            && self.absorption.is_none_or(|a| a.iter().all(|v| v.is_finite() && (0. ..=100.).contains(v)))
            && self.reflection.is_none_or(|r| {
                r.strength.is_finite()
                    && (0. ..=1.).contains(&r.strength)
                    && r.max_distance.is_finite()
                    && (0.1..=100.).contains(&r.max_distance)
                    && r.thickness.is_finite()
                    && (0.001..=10.).contains(&r.thickness)
            })
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WaterUploadStats {
    pub vertex_bytes: usize,
    pub vertex_writes: usize,
    pub index_bytes: usize,
    pub index_writes: usize,
    pub index_buffer_recreated: bool,
}

#[cfg(feature = "world-partition")]
impl WaterUploadStats {
    /// Logical geometry bytes initialized for a new mesh. Auxiliary buffers
    /// such as shoreline and previous-frame vertices are excluded.
    pub(crate) fn initial_mesh(mesh: &WaterMesh) -> Self {
        Self {
            vertex_bytes: mesh.positions.len() * std::mem::size_of::<Vertex>(),
            vertex_writes: usize::from(!mesh.positions.is_empty()),
            index_bytes: std::mem::size_of_val(mesh.indices.as_slice()),
            index_writes: usize::from(!mesh.indices.is_empty()),
            index_buffer_recreated: true,
        }
    }
}

fn changed_vertex_ranges_into(
    old: &[Vertex],
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    ranges: &mut Vec<std::ops::Range<usize>>,
) {
    ranges.clear();
    for (i, (&position, &normal)) in positions.iter().zip(normals).enumerate() {
        if old.get(i) == Some(&Vertex { position, normal }) {
            continue;
        }
        if let Some(last) = ranges.last_mut().filter(|r| r.end == i) {
            last.end += 1;
        } else {
            ranges.push(i..i + 1);
            if ranges.len() > 32 {
                ranges.clear();
                ranges.push(0..positions.len());
                return;
            }
        }
    }
}

/// Update changed runs while bounding the number of GPU writes.
fn update_water_opacity(
    values: &mut [[f32; 2]],
    mut update: impl FnMut(usize, [f32; 2]) -> [f32; 2],
    ranges: &mut Vec<std::ops::Range<usize>>,
) {
    ranges.clear();
    let mut full_upload = false;
    for (i, value) in values.iter_mut().enumerate() {
        let next = update(i, *value);
        if *value == next {
            continue;
        }
        *value = next;
        if full_upload {
            continue;
        }
        if let Some(last) = ranges.last_mut().filter(|r| r.end == i) {
            last.end += 1;
        } else {
            ranges.push(i..i + 1);
            if ranges.len() > 32 {
                full_upload = true;
            }
        }
    }
    if full_upload {
        ranges.clear();
        ranges.push(0..values.len());
    }
}

fn upload_water_opacity(queue: &Queue, buffer: &Buffer, values: &[[f32; 2]], ranges: &[std::ops::Range<usize>]) {
    for range in ranges {
        let offset = (range.start * std::mem::size_of::<[f32; 2]>()) as u64;
        queue.write_buffer(buffer, offset, bytemuck::cast_slice(&values[range.clone()]));
    }
}

/// Group changed index runs, limiting the number of GPU writes.
fn changed_index_ranges_into(old: &[u32], new: &[u32], ranges: &mut Vec<std::ops::Range<usize>>) {
    ranges.clear();
    for (i, &index) in new.iter().enumerate() {
        if old.get(i) == Some(&index) {
            continue;
        }
        if let Some(last) = ranges.last_mut().filter(|r| r.end == i) {
            last.end += 1;
        } else {
            ranges.push(i..i + 1);
            if ranges.len() > 32 {
                ranges.clear();
                ranges.push(0..new.len());
                return;
            }
        }
    }
}

pub struct WaterRenderer {
    vertices: Buffer,
    previous_vertices: Buffer,
    shoreline: Buffer,
    indices: Buffer,
    view: Buffer,
    bind: BindGroup,
    refraction_bind: BindGroup,
    refraction_layout: BindGroupLayout,
    refraction_params: Buffer,
    refraction_sampler: Sampler,
    scene_view: TextureView,
    depth_view: TextureView,
    reflection_params: Buffer,
    sky_view: TextureView,
    sky_params: Buffer,
    fallback_sky_view: TextureView,
    fallback_sky_params: Buffer,
    has_refraction_scene: bool,
    has_scene_depth: bool,
    pipeline: RenderPipeline,
    motion_pipeline: RenderPipeline,
    upload_vertices: std::sync::Mutex<Vec<Vertex>>,
    upload_vertex_ranges: std::sync::Mutex<Vec<std::ops::Range<usize>>>,
    motion_dirty: std::sync::atomic::AtomicBool,
    upload_opacity: std::sync::Mutex<Vec<[f32; 2]>>,
    upload_opacity_ranges: std::sync::Mutex<Vec<std::ops::Range<usize>>>,
    shore_foam_scratch: std::sync::Mutex<Vec<f32>>,
    vertex_count: usize,
    index_count: u32,
    index_capacity: usize,
    index_shadow: Vec<u32>,
    index_range_scratch: Vec<std::ops::Range<usize>>,
}

fn vertices(positions: &[[f32; 3]], normals: &[[f32; 3]]) -> Result<Vec<Vertex>, GpuError> {
    let mut result = Vec::new();
    vertices_into(positions, normals, &mut result)?;
    Ok(result)
}

fn vertices_into(positions: &[[f32; 3]], normals: &[[f32; 3]], output: &mut Vec<Vertex>) -> Result<(), GpuError> {
    if positions.is_empty()
        || positions.len() != normals.len()
        || positions.iter().flatten().any(|v| !v.is_finite())
        || normals.iter().any(|n| !glam::Vec3::from_array(*n).is_normalized())
    {
        return Err(GpuError::Frame("invalid water vertices or normals"));
    }
    output.clear();
    output.extend(positions.iter().zip(normals).map(|(&position, &normal)| Vertex { position, normal }));
    Ok(())
}

struct WaterInputs<'a> {
    scene: &'a TextureView,
    sampler: &'a Sampler,
    params: &'a Buffer,
    depth: &'a TextureView,
    reflection: &'a Buffer,
    sky_view: &'a TextureView,
    sky_params: &'a Buffer,
}

fn refraction_binding(device: &Device, layout: &BindGroupLayout, inputs: WaterInputs<'_>) -> BindGroup {
    let WaterInputs { scene, sampler, params, depth, reflection, sky_view, sky_params } = inputs;
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("water refraction inputs"),
        layout,
        entries: &[
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(scene) },
            BindGroupEntry { binding: 1, resource: BindingResource::Sampler(sampler) },
            BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            BindGroupEntry { binding: 3, resource: BindingResource::TextureView(depth) },
            BindGroupEntry { binding: 4, resource: reflection.as_entire_binding() },
            BindGroupEntry { binding: 5, resource: BindingResource::TextureView(sky_view) },
            BindGroupEntry { binding: 6, resource: sky_params.as_entire_binding() },
        ],
    })
}

impl WaterRenderer {
    /// Estimate a new water surface's retained logical GPU payload before allocation.
    pub fn estimated_initial_gpu_payload_bytes(mesh: &WaterMesh) -> Result<u64, GpuError> {
        if mesh.positions.is_empty()
            || mesh.positions.len() != mesh.normals.len()
            || mesh.positions.iter().flatten().any(|value| !value.is_finite())
            || mesh.normals.iter().any(|normal| !glam::Vec3::from_array(*normal).is_normalized())
            || !mesh.indices.len().is_multiple_of(3)
            || mesh.indices.iter().any(|&index| index as usize >= mesh.positions.len())
        {
            return Err(GpuError::Frame("invalid water geometry"));
        }
        let vertices =
            u64::try_from(mesh.positions.len()).map_err(|_| GpuError::Frame("water vertex count overflow"))?;
        let indices =
            u64::try_from(mesh.indices.len().max(1)).map_err(|_| GpuError::Frame("water index count overflow"))?;
        let geometry = vertices
            .checked_mul(std::mem::size_of::<Vertex>() as u64)
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_add(vertices.checked_mul(std::mem::size_of::<[f32; 2]>() as u64)?))
            .and_then(|bytes| bytes.checked_add(indices.checked_mul(std::mem::size_of::<u32>() as u64)?))
            .ok_or(GpuError::Frame("water GPU payload size overflow"))?;
        let parameters = std::mem::size_of::<View>() as u64 + 16 + 16 + 80 + 8;
        geometry.checked_add(parameters).ok_or(GpuError::Frame("water GPU payload size overflow"))
    }

    pub fn new(
        gpu: &GpuContext,
        mesh: &WaterMesh,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Self, GpuError> {
        let verts = vertices(&mesh.positions, &mesh.normals)?;
        let index_count =
            u32::try_from(mesh.indices.len()).map_err(|_| GpuError::Frame("water index count overflow"))?;
        if index_count % 3 != 0 || mesh.indices.iter().any(|&i| i as usize >= verts.len()) {
            return Err(GpuError::Frame("invalid water indices"));
        }
        let mut upload_vertex_ranges = Vec::new();
        upload_vertex_ranges
            .try_reserve_exact(33)
            .map_err(|_| GpuError::Frame("water update scratch allocation failed"))?;
        let mut index_range_scratch = Vec::new();
        index_range_scratch
            .try_reserve_exact(33)
            .map_err(|_| GpuError::Frame("water update scratch allocation failed"))?;
        let mut upload_opacity_ranges = Vec::new();
        upload_opacity_ranges
            .try_reserve_exact(33)
            .map_err(|_| GpuError::Frame("water update scratch allocation failed"))?;
        let mut shore_foam_scratch = Vec::new();
        shore_foam_scratch
            .try_reserve_exact(mesh.positions.len())
            .map_err(|_| GpuError::Frame("water update scratch allocation failed"))?;
        let limits = gpu.device.limits();
        if std::mem::size_of_val(verts.as_slice()) as u64 > limits.max_buffer_size
            || std::mem::size_of_val(mesh.indices.as_slice()) as u64 > limits.max_buffer_size
        {
            return Err(GpuError::Frame("water buffers exceed device limits"));
        }
        let device = &gpu.device;
        let vertices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });
        let previous_vertices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("previous water vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });
        let shoreline = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water shoreline opacity"),
            contents: bytemuck::cast_slice(&vec![[1.0f32, 0.0]; verts.len()]),
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });
        let initial_indices = if mesh.indices.is_empty() { &[0u32][..] } else { &mesh.indices };
        let indices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water indices"),
            contents: bytemuck::cast_slice(initial_indices),
            usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
        });
        let view = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water view"),
            contents: bytemuck::bytes_of(&View {
                matrix: glam::Mat4::IDENTITY.to_cols_array(),
                eye: [0., 0., 0., 0.],
                tint: [0.03, 0.2, 0.25, 0.6],
                previous_vp: glam::Mat4::IDENTITY.to_cols_array(),
                previous_view: glam::Mat4::IDENTITY.to_cols_array(),
                current_view: glam::Mat4::IDENTITY.to_cols_array(),
                jitter: [0.; 4],
                clip_to_view: glam::Mat4::IDENTITY.to_cols_array(),
            }),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("water layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("water bindings"),
            layout: &layout,
            entries: &[BindGroupEntry { binding: 0, resource: view.as_entire_binding() }],
        });
        let refraction_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("water refraction layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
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
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let refraction_params = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water refraction strength"),
            contents: bytemuck::cast_slice(&[0.0f32; 4]),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let refraction_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("water refraction sampler"),
            address_mode_u: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        // A valid binding is required even when refraction is disabled.
        let fallback = device.create_texture(&TextureDescriptor {
            label: Some("water refraction fallback"),
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scene_view = fallback.create_view(&Default::default());
        let depth_fallback = device.create_texture(&TextureDescriptor {
            label: Some("water depth fallback"),
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_fallback.create_view(&Default::default());
        let reflection_params = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water reflection settings"),
            contents: bytemuck::cast_slice(&[0.0f32; 4]),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let fallback_sky_view = fallback.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        let fallback_sky_params = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("water sky fallback settings"),
            contents: bytemuck::cast_slice(&[0.0f32; 20]),
            usage: BufferUsages::UNIFORM,
        });
        let sky_view = fallback_sky_view.clone();
        let sky_params = fallback_sky_params.clone();
        let refraction_bind = refraction_binding(
            device,
            &refraction_layout,
            WaterInputs {
                scene: &scene_view,
                sampler: &refraction_sampler,
                params: &refraction_params,
                depth: &depth_view,
                reflection: &reflection_params,
                sky_view: &sky_view,
                sky_params: &sky_params,
            },
        );
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("water pipeline layout"),
            bind_group_layouts: &[Some(&layout), Some(&refraction_layout)],
            immediate_size: 0,
        });
        let shader = gpu.shader("water", include_str!("water_surface.wgsl"))?;
        let attrs = vertex_attr_array![0 => Float32x3, 1 => Float32x3];
        let shore_attrs = vertex_attr_array![2 => Float32x2];
        let previous_attrs = vertex_attr_array![3 => Float32x3];
        let make_pipeline = |motion: bool| {
            let targets = [
                Some(ColorTargetState {
                    format: color_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                }),
                Some(ColorTargetState {
                    format: TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                }),
            ];
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("transparent water"),
                layout: Some(&pipeline_layout),
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(VertexBufferLayout {
                            array_stride: std::mem::size_of::<Vertex>() as u64,
                            step_mode: VertexStepMode::Vertex,
                            attributes: &attrs,
                        }),
                        Some(VertexBufferLayout {
                            array_stride: 8,
                            step_mode: VertexStepMode::Vertex,
                            attributes: &shore_attrs,
                        }),
                        Some(VertexBufferLayout {
                            array_stride: std::mem::size_of::<Vertex>() as u64,
                            step_mode: VertexStepMode::Vertex,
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
                    entry_point: Some(if motion { "fs_motion" } else { "fs" }),
                    compilation_options: Default::default(),
                    targets: if motion { &targets[..] } else { &targets[..1] },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make_pipeline(false);
        let motion_pipeline = make_pipeline(true);
        Ok(Self {
            vertices,
            previous_vertices,
            shoreline,
            indices,
            view,
            bind,
            refraction_bind,
            refraction_layout,
            refraction_params,
            refraction_sampler,
            scene_view,
            depth_view,
            reflection_params,
            sky_view,
            sky_params,
            fallback_sky_view,
            fallback_sky_params,
            has_refraction_scene: false,
            has_scene_depth: false,
            pipeline,
            motion_pipeline,
            upload_vertices: std::sync::Mutex::new(verts),
            upload_vertex_ranges: std::sync::Mutex::new(upload_vertex_ranges),
            motion_dirty: std::sync::atomic::AtomicBool::new(false),
            upload_opacity: std::sync::Mutex::new(vec![[1., 0.]; mesh.positions.len()]),
            upload_opacity_ranges: std::sync::Mutex::new(upload_opacity_ranges),
            shore_foam_scratch: std::sync::Mutex::new(shore_foam_scratch),
            vertex_count: mesh.positions.len(),
            index_count,
            index_capacity: initial_indices.len(),
            index_shadow: mesh.indices.clone(),
            index_range_scratch,
        })
    }

    /// Retained CPU capacity used by water geometry, opacity and update scratch.
    /// GPU buffers, allocator overhead and renderer metadata are excluded.
    pub fn retained_cpu_update_capacity_bytes(&self) -> Result<usize, GpuError> {
        let upload_vertices =
            self.upload_vertices.lock().map_err(|_| GpuError::Frame("water upload buffer poisoned"))?.capacity();
        let upload_vertex_ranges =
            self.upload_vertex_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?.capacity();
        let upload_opacity =
            self.upload_opacity.lock().map_err(|_| GpuError::Frame("water opacity buffer poisoned"))?.capacity();
        let upload_opacity_ranges =
            self.upload_opacity_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?.capacity();
        let shore_foam_scratch =
            self.shore_foam_scratch.lock().map_err(|_| GpuError::Frame("water foam scratch poisoned"))?.capacity();
        Ok(upload_vertices
            .saturating_mul(std::mem::size_of::<Vertex>())
            .saturating_add(upload_vertex_ranges.saturating_mul(std::mem::size_of::<std::ops::Range<usize>>()))
            .saturating_add(upload_opacity.saturating_mul(std::mem::size_of::<[f32; 2]>()))
            .saturating_add(upload_opacity_ranges.saturating_mul(std::mem::size_of::<std::ops::Range<usize>>()))
            .saturating_add(shore_foam_scratch.saturating_mul(std::mem::size_of::<f32>()))
            .saturating_add(self.index_shadow.capacity().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(
                self.index_range_scratch.capacity().saturating_mul(std::mem::size_of::<std::ops::Range<usize>>()),
            ))
    }

    /// Allocated GPU bytes for water vertex, history, shoreline and index buffers.
    /// Small parameter buffers and driver allocation overhead are excluded.
    pub fn geometry_buffer_bytes(&self) -> u64 {
        self.vertices
            .size()
            .saturating_add(self.previous_vertices.size())
            .saturating_add(self.shoreline.size())
            .saturating_add(self.indices.size())
    }

    /// Project retained geometry bytes after an index-footprint update.
    /// Water vertex count is fixed for updates; the index buffer only grows.
    pub fn projected_geometry_buffer_bytes_for_update(&self, mesh: &WaterMesh) -> Result<u64, GpuError> {
        if mesh.positions.len() != self.vertex_count || mesh.normals.len() != self.vertex_count {
            return Err(GpuError::Frame("water topology changed"));
        }
        let index_bytes = u64::try_from(std::mem::size_of_val(mesh.indices.as_slice()))
            .map_err(|_| GpuError::Frame("water index buffer size overflow"))?;
        let retained_index_bytes = self.indices.size().max(index_bytes);
        Ok(self
            .vertices
            .size()
            .saturating_add(self.previous_vertices.size())
            .saturating_add(self.shoreline.size())
            .saturating_add(retained_index_bytes))
    }

    /// Persistent uniform buffers and the 1x1 color/depth fallback texels per surface.
    pub fn parameter_buffer_bytes(&self) -> u64 {
        self.view
            .size()
            .saturating_add(self.refraction_params.size())
            .saturating_add(self.reflection_params.size())
            .saturating_add(self.fallback_sky_params.size())
            .saturating_add(8)
    }

    /// Release excess index-buffer and CPU diff-scratch capacity after a footprint shrinks.
    /// Returns the logical GPU and CPU bytes released. Call explicitly after editing or streaming changes.
    pub fn trim_geometry_capacity(&mut self, gpu: &GpuContext) -> Result<(u64, usize), GpuError> {
        let gpu_before = self.geometry_buffer_bytes();
        let cpu_before = self.retained_cpu_update_capacity_bytes()?;
        let required_indices = self.index_shadow.len().max(1);
        if required_indices < self.index_capacity {
            let initial_indices = if self.index_shadow.is_empty() { &[0u32][..] } else { &self.index_shadow };
            self.indices = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("trimmed water indices"),
                contents: bytemuck::cast_slice(initial_indices),
                usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
            });
            self.index_capacity = required_indices;
        }
        self.upload_vertices.lock().map_err(|_| GpuError::Frame("water upload buffer poisoned"))?.shrink_to_fit();
        self.upload_vertex_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?.shrink_to_fit();
        self.upload_opacity.lock().map_err(|_| GpuError::Frame("water opacity buffer poisoned"))?.shrink_to_fit();
        self.upload_opacity_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?.shrink_to_fit();
        self.shore_foam_scratch.lock().map_err(|_| GpuError::Frame("water foam scratch poisoned"))?.shrink_to_fit();
        self.index_shadow.shrink_to_fit();
        self.index_range_scratch.shrink_to_fit();
        let gpu_released = gpu_before.saturating_sub(self.geometry_buffer_bytes());
        let cpu_released = cpu_before.saturating_sub(self.retained_cpu_update_capacity_bytes()?);
        Ok((gpu_released, cpu_released))
    }

    /// Bind a single-sampled, filterable opaque scene snapshot matching the output size.
    /// The snapshot must be distinct from the active color attachment.
    pub fn set_refraction_scene(&mut self, device: &Device, scene: &TextureView) {
        self.scene_view = scene.clone();
        self.has_refraction_scene = true;
        self.rebind_scene(device);
    }

    /// Bind the opaque depth used for screen-space reflection rays.
    /// It must match the scene snapshot dimensions.
    pub fn set_reflection_depth(&mut self, device: &Device, depth: &TextureView) {
        self.depth_view = depth.clone();
        self.has_scene_depth = true;
        self.rebind_scene(device);
    }

    fn rebind_scene(&mut self, device: &Device) {
        self.refraction_bind = refraction_binding(
            device,
            &self.refraction_layout,
            WaterInputs {
                scene: &self.scene_view,
                sampler: &self.refraction_sampler,
                params: &self.refraction_params,
                depth: &self.depth_view,
                reflection: &self.reflection_params,
                sky_view: &self.sky_view,
                sky_params: &self.sky_params,
            },
        );
    }

    pub(crate) fn set_sky_inputs(&mut self, device: &Device, inputs: Option<(TextureView, Buffer)>) {
        let (view, params) =
            inputs.unwrap_or_else(|| (self.fallback_sky_view.clone(), self.fallback_sky_params.clone()));
        self.sky_view = view;
        self.sky_params = params;
        self.rebind_scene(device);
    }

    /// Enable or disable screen-space reflections. The scene color and depth must be bound.
    pub fn set_reflections(&self, queue: &Queue, config: Option<WaterReflectionConfig>) -> Result<(), GpuError> {
        if let Some(c) = config {
            if !self.has_refraction_scene
                || !self.has_scene_depth
                || !c.strength.is_finite()
                || !(0. ..=1.).contains(&c.strength)
                || !c.max_distance.is_finite()
                || !(0.1..=100.).contains(&c.max_distance)
                || !c.thickness.is_finite()
                || !(0.001..=10.).contains(&c.thickness)
            {
                return Err(GpuError::Frame("invalid water reflection settings or missing scene inputs"));
            }
            queue.write_buffer(
                &self.reflection_params,
                0,
                bytemuck::cast_slice(&[c.strength, c.max_distance, c.thickness]),
            );
        } else {
            queue.write_buffer(&self.reflection_params, 0, bytemuck::cast_slice(&[0.0f32; 3]));
        }
        Ok(())
    }

    /// Set the time used for world-space surface ripples, in seconds.
    pub fn set_surface_time(&self, queue: &Queue, seconds: f32) -> Result<(), GpuError> {
        if !seconds.is_finite() {
            return Err(GpuError::Frame("invalid water surface time"));
        }
        queue.write_buffer(&self.reflection_params, 12, bytemuck::bytes_of(&seconds));
        Ok(())
    }

    /// Synchronize shader ripples with the simulation clock.
    pub fn set_water_clock(&self, queue: &Queue, clock: gv_terrain::water_clock::WaterClock) -> Result<(), GpuError> {
        self.set_surface_time(queue, clock.shader_seconds())
    }

    /// Apply validated optical settings together. Missing scene inputs leave
    /// the current settings unchanged.
    pub fn set_optics(&self, queue: &Queue, optics: WaterOptics) -> Result<(), GpuError> {
        if !optics.valid()
            || (optics.refraction_pixels > 0. && !self.has_refraction_scene)
            || ((optics.absorption.is_some() || optics.reflection.is_some())
                && (!self.has_refraction_scene || !self.has_scene_depth))
        {
            return Err(GpuError::Frame("invalid water optics or missing scene inputs"));
        }
        self.set_refraction_strength(queue, optics.refraction_pixels)?;
        self.set_absorption(queue, optics.absorption)?;
        self.set_reflections(queue, optics.reflection)
    }

    /// Set screen-space distortion in pixels. Zero disables refraction.
    pub fn set_refraction_strength(&self, queue: &Queue, pixels: f32) -> Result<(), GpuError> {
        if pixels > 0. && !self.has_refraction_scene {
            return Err(GpuError::Frame("water refraction requires an opaque scene snapshot"));
        }
        if !pixels.is_finite() || !(0. ..=64.).contains(&pixels) {
            return Err(GpuError::Frame("invalid water refraction strength"));
        }
        queue.write_buffer(&self.refraction_params, 0, bytemuck::cast_slice(&[pixels]));
        Ok(())
    }

    /// Set per-channel absorption coefficients in inverse world units.
    /// None restores the original water shading. Scene color and depth are required.
    pub fn set_absorption(&self, queue: &Queue, coefficients: Option<[f32; 3]>) -> Result<(), GpuError> {
        let values = coefficients.unwrap_or([0.; 3]);
        if values.iter().any(|v| !v.is_finite() || *v < 0. || *v > 100.)
            || (coefficients.is_some() && (!self.has_refraction_scene || !self.has_scene_depth))
        {
            return Err(GpuError::Frame("invalid water absorption settings or missing scene inputs"));
        }
        queue.write_buffer(&self.refraction_params, 4, bytemuck::cast_slice(&values));
        Ok(())
    }

    /// Update animated positions and normals while retaining the index topology.
    pub fn update_vertices(&self, queue: &Queue, positions: &[[f32; 3]], normals: &[[f32; 3]]) -> Result<(), GpuError> {
        self.update_vertices_with_stats(queue, positions, normals).map(|_| ())
    }

    /// Upload changed vertex spans and return the byte and write counts.
    pub fn update_vertices_with_stats(
        &self,
        queue: &Queue,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(usize, usize), GpuError> {
        if positions.len() != self.vertex_count {
            return Err(GpuError::Frame("water topology changed"));
        }
        let mut verts = self.upload_vertices.lock().map_err(|_| GpuError::Frame("water upload buffer poisoned"))?;
        let mut ranges =
            self.upload_vertex_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?;
        changed_vertex_ranges_into(&verts, positions, normals, &mut ranges);
        vertices_into(positions, normals, &mut verts)?;
        let mut bytes_written = 0;
        let mut writes = 0;
        for range in ranges.iter() {
            let bytes = bytemuck::cast_slice(&verts[range.clone()]);
            queue.write_buffer(&self.vertices, (range.start * std::mem::size_of::<Vertex>()) as u64, bytes);
            bytes_written += bytes.len();
            writes += 1;
        }
        if writes != 0 {
            self.motion_dirty.store(true, std::sync::atomic::Ordering::Release);
        }
        Ok((bytes_written, writes))
    }

    /// Replace the wet footprint while keeping the vertex grid fixed.
    /// The index buffer grows on demand and is reused when the footprint shrinks.
    pub fn update_mesh(&mut self, gpu: &GpuContext, mesh: &WaterMesh) -> Result<(), GpuError> {
        self.update_mesh_with_stats(gpu, mesh).map(|_| ())
    }

    /// Upload changed vertex and index spans only.
    pub fn update_mesh_with_stats(&mut self, gpu: &GpuContext, mesh: &WaterMesh) -> Result<WaterUploadStats, GpuError> {
        let count = u32::try_from(mesh.indices.len()).map_err(|_| GpuError::Frame("water index count overflow"))?;
        if count % 3 != 0
            || mesh.indices.iter().any(|&i| i as usize >= self.vertex_count)
            || std::mem::size_of_val(mesh.indices.as_slice()) as u64 > gpu.device.limits().max_buffer_size
        {
            return Err(GpuError::Frame("invalid water indices"));
        }
        let (vertex_bytes, vertex_writes) =
            self.update_vertices_with_stats(&gpu.queue, &mesh.positions, &mesh.normals)?;
        let mut stats = WaterUploadStats { vertex_bytes, vertex_writes, ..Default::default() };
        if mesh.indices.len() > self.index_capacity {
            self.indices = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("water indices"),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
            });
            self.index_capacity = mesh.indices.len();
            stats.index_buffer_recreated = true;
            stats.index_bytes = std::mem::size_of_val(mesh.indices.as_slice());
        } else {
            changed_index_ranges_into(&self.index_shadow, &mesh.indices, &mut self.index_range_scratch);
            for range in &self.index_range_scratch {
                let bytes = bytemuck::cast_slice(&mesh.indices[range.clone()]);
                gpu.queue.write_buffer(&self.indices, (range.start * std::mem::size_of::<u32>()) as u64, bytes);
                stats.index_bytes += bytes.len();
                stats.index_writes += 1;
            }
        }
        if self.index_shadow != mesh.indices {
            self.index_shadow.clone_from(&mesh.indices);
        }
        self.index_count = count;
        Ok(stats)
    }

    /// Fade opacity from zero at dry vertices to full at `fade_distance` meters.
    /// Recompute depths after terrain or water geometry changes.
    pub fn set_shoreline_depths(&self, queue: &Queue, depths: &[f32], fade_distance: f32) -> Result<(), GpuError> {
        if depths.len() != self.vertex_count
            || !fade_distance.is_finite()
            || fade_distance <= 0.
            || depths.iter().any(|d| !d.is_finite() || *d < 0.)
        {
            return Err(GpuError::Frame("invalid water shoreline depths"));
        }
        let mut opacity = self.upload_opacity.lock().map_err(|_| GpuError::Frame("water opacity buffer poisoned"))?;
        let mut ranges =
            self.upload_opacity_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?;
        update_water_opacity(
            &mut opacity,
            |i, mut value| {
                let t = (depths[i] / fade_distance).clamp(0., 1.);
                value[0] = t * t * (3. - 2. * t);
                value
            },
            &mut ranges,
        );
        upload_water_opacity(queue, &self.shoreline, &opacity, &ranges);
        Ok(())
    }

    /// Restore uniform opacity across the surface.
    pub fn clear_shoreline(&self, queue: &Queue) {
        if let Ok(mut values) = self.upload_opacity.lock() {
            let Ok(mut ranges) = self.upload_opacity_ranges.lock() else { return };
            update_water_opacity(
                &mut values,
                |_, mut value| {
                    value[0] = 1.;
                    value
                },
                &mut ranges,
            );
            upload_water_opacity(queue, &self.shoreline, &values, &ranges);
        }
    }

    /// Sample a terrain shoreline field onto the current water mesh.
    /// Reapply after changing the mesh or floating origin.
    pub fn set_shore_field(
        &self,
        queue: &Queue,
        field: &gv_terrain::shore_field::ShoreField,
        mesh: &WaterMesh,
        mapping: gv_terrain::shore_field::ShoreMapping,
    ) -> Result<(), GpuError> {
        if mesh.positions.len() != self.vertex_count {
            return Err(GpuError::Frame("water topology changed"));
        }
        {
            let mut foam =
                self.shore_foam_scratch.lock().map_err(|_| GpuError::Frame("water foam scratch poisoned"))?;
            field
                .mesh_foam_into(
                    mesh,
                    mapping.mesh_origin,
                    mapping.field_origin,
                    mapping.spacing,
                    mapping.foam_width,
                    &mut foam,
                )
                .ok_or(GpuError::Frame("invalid water shoreline field"))?;
            self.set_foam_mask(queue, &foam)?;
        }
        Ok(())
    }

    /// Set per-vertex foam coverage in [0,1], preserving shoreline opacity.
    pub fn set_foam_mask(&self, queue: &Queue, foam: &[f32]) -> Result<(), GpuError> {
        if foam.len() != self.vertex_count || foam.iter().any(|v| !(0. ..=1.).contains(v)) {
            return Err(GpuError::Frame("invalid water foam mask"));
        }
        let mut values = self.upload_opacity.lock().map_err(|_| GpuError::Frame("water opacity buffer poisoned"))?;
        let mut ranges =
            self.upload_opacity_ranges.lock().map_err(|_| GpuError::Frame("water range scratch poisoned"))?;
        update_water_opacity(
            &mut values,
            |i, mut value| {
                value[1] = foam[i];
                value
            },
            &mut ranges,
        );
        upload_water_opacity(queue, &self.shoreline, &values, &ranges);
        Ok(())
    }

    /// Matrix and eye must use the same floating origin as the mesh.
    pub fn set_view(&self, queue: &Queue, matrix: glam::Mat4, eye: [f32; 3], tint: [f32; 4]) -> Result<(), GpuError> {
        if !matrix.is_finite()
            || !matrix.inverse().is_finite()
            || eye.iter().chain(tint.iter()).any(|v| !v.is_finite())
            || tint[..3].iter().any(|v| *v < 0.)
            || !(0. ..=1.).contains(&tint[3])
        {
            return Err(GpuError::Frame("invalid water view"));
        }
        let view = View {
            matrix: matrix.to_cols_array(),
            eye: [eye[0], eye[1], eye[2], 0.],
            tint,
            previous_vp: matrix.to_cols_array(),
            previous_view: glam::Mat4::IDENTITY.to_cols_array(),
            current_view: glam::Mat4::IDENTITY.to_cols_array(),
            jitter: [0.; 4],
            clip_to_view: matrix.inverse().to_cols_array(),
        };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        Ok(())
    }

    /// Set camera history for temporal reprojection. Previous VP is unjittered.
    pub fn set_motion_view(
        &self,
        queue: &Queue,
        matrix: glam::Mat4,
        eye: [f32; 3],
        tint: [f32; 4],
        history: WaterMotionCamera,
    ) -> Result<(), GpuError> {
        let WaterMotionCamera { current_view, previous_vp, previous_view, jitter } = history;
        if !matrix.is_finite()
            || !matrix.inverse().is_finite()
            || eye.iter().chain(tint.iter()).any(|v| !v.is_finite())
            || tint[..3].iter().any(|v| *v < 0.)
            || !(0. ..=1.).contains(&tint[3])
            || !current_view.is_finite()
            || !previous_vp.is_finite()
            || !previous_view.is_finite()
            || !jitter.is_finite()
        {
            return Err(GpuError::Frame("invalid water motion camera"));
        }
        let view = View {
            matrix: matrix.to_cols_array(),
            eye: [eye[0], eye[1], eye[2], 0.],
            tint,
            previous_vp: previous_vp.to_cols_array(),
            previous_view: previous_view.to_cols_array(),
            current_view: current_view.to_cols_array(),
            jitter: [jitter.x, jitter.y, 0., 0.],
            clip_to_view: (current_view * matrix.inverse()).to_cols_array(),
        };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        Ok(())
    }

    /// Copy changed vertices after rendering and before submitting the frame.
    /// Submit the encoder before the next frame or any subsequent vertex upload.
    pub fn commit_motion(&self, encoder: &mut CommandEncoder) {
        if !self.motion_dirty.swap(false, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        encoder.copy_buffer_to_buffer(
            &self.vertices,
            0,
            &self.previous_vertices,
            0,
            (self.vertex_count * std::mem::size_of::<Vertex>()) as u64,
        );
    }

    /// Draw into HDR and the motion attachment together.
    pub fn draw_with_motion<'a>(&'a self, pass: &mut RenderPass<'a>) {
        self.bind_draw(pass, &self.motion_pipeline);
    }

    /// Draw after opaque geometry with the existing depth attachment loaded.
    pub fn draw<'a>(&'a self, pass: &mut RenderPass<'a>) {
        self.bind_draw(pass, &self.pipeline);
    }

    fn bind_draw<'a>(&'a self, pass: &mut RenderPass<'a>, pipeline: &'a RenderPipeline) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_bind_group(1, &self.refraction_bind, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_vertex_buffer(1, self.shoreline.slice(..));
        pass.set_vertex_buffer(2, self.previous_vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optics_validate_all_channels() {
        assert!(WaterOptics::default().valid());
        assert!(!WaterOptics { refraction_pixels: f32::NAN, ..Default::default() }.valid());
        assert!(!WaterOptics { absorption: Some([1., -1., 0.]), ..Default::default() }.valid());
        assert!(!WaterOptics {
            reflection: Some(WaterReflectionConfig { thickness: 0., ..Default::default() }),
            ..Default::default()
        }
        .valid());
    }

    #[test]
    fn reject_invalid_vertices() {
        assert!(vertices(&[[0., 0., 0.]], &[[0., 1., 0.]]).is_ok());
        assert!(vertices(&[[0., 0., 0.]], &[]).is_err());
        assert!(vertices(&[[f32::NAN, 0., 0.]], &[[0., 1., 0.]]).is_err());
        assert!(vertices(&[[0., 0., 0.]], &[[0., 0., 0.]]).is_err());
    }

    #[test]
    fn changed_water_vertex_ranges_reuse_bounded_scratch() {
        let old = vec![Vertex { position: [0.; 3], normal: [0., 1., 0.] }; 70];
        let mut positions = vec![[0.; 3]; old.len()];
        let normals = vec![[0., 1., 0.]; old.len()];
        let mut ranges = Vec::with_capacity(33);
        positions[1][0] = 1.;
        positions[3][0] = 1.;
        changed_vertex_ranges_into(&old, &positions, &normals, &mut ranges);
        assert_eq!(ranges, [1..2, 3..4]);
        let capacity = ranges.capacity();
        for (index, position) in positions.iter_mut().enumerate() {
            if index % 2 == 0 {
                position[0] = 2.;
            }
        }
        changed_vertex_ranges_into(&old, &positions, &normals, &mut ranges);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 0..old.len());
        assert_eq!(ranges.capacity(), capacity);
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn water_reflects_changed_sky_and_restores_fallback() {
        let gpu = GpuContext::headless().unwrap();
        let mesh = WaterMesh {
            positions: vec![[-0.8, -0.8, 0.5], [0.8, -0.8, 0.5], [0.8, 0.8, 0.5], [-0.8, 0.8, 0.5]],
            normals: vec![[0., 0., 1.]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let mut water =
            WaterRenderer::new(&gpu, &mesh, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float).unwrap();
        water.set_view(&gpu.queue, glam::Mat4::IDENTITY, [5., 0., 1.], [0., 0., 0., 1.]).unwrap();
        let mut sky = crate::sky::Sky::new(&gpu, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float).unwrap();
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
        let mut samples = Vec::new();
        for tint in [Some([1., 0., 0., 1.]), Some([0., 0., 1., 1.]), None] {
            if let Some(tint) = tint {
                sky.set_panorama(&gpu, [2, 2], &[tint; 4]).unwrap();
                sky.prepare(&gpu.queue, glam::Mat4::IDENTITY).unwrap();
            } else {
                sky.configure(&gpu, None).unwrap();
            }
            water.set_sky_inputs(&gpu.device, sky.reflection_inputs());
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
                water.draw(&mut pass);
            }
            encoder.copy_texture_to_buffer(
                color.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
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
            samples.push([bytes[32 * 256 + 32 * 4], bytes[32 * 256 + 32 * 4 + 2]]);
            drop(bytes);
            read.unmap();
        }
        assert!(samples[0][0] > samples[1][0] + 20, "{samples:?}");
        assert!(samples[1][1] > samples[0][1] + 20, "{samples:?}");
        assert!(samples[2] != samples[1], "{samples:?}");
    }

    #[test]
    fn opacity_updates_only_upload_changed_runs() {
        let mut values = vec![[1., 0.]; 6];
        let mut ranges = Vec::with_capacity(33);
        update_water_opacity(
            &mut values,
            |i, mut value| {
                if (1..3).contains(&i) || i == 5 {
                    value[1] = 0.5;
                }
                value
            },
            &mut ranges,
        );
        assert_eq!(ranges, vec![1..3, 5..6]);
        let capacity = ranges.capacity();
        update_water_opacity(&mut values, |_, value| value, &mut ranges);
        assert!(ranges.is_empty());
        assert_eq!(ranges.capacity(), capacity);
        let mut scattered = vec![[1., 0.]; 70];
        update_water_opacity(
            &mut scattered,
            |i, mut value| {
                if i % 2 == 0 {
                    value[0] = 0.;
                }
                value
            },
            &mut ranges,
        );
        assert_eq!(ranges.capacity(), capacity);
        assert_eq!(ranges, vec![0..70]);
        assert_eq!(scattered[68][0], 0.);
    }

    #[test]
    fn index_changes_are_coalesced_and_shrinks_need_no_upload() {
        let mut ranges = Vec::with_capacity(33);
        changed_index_ranges_into(&[0, 1, 2, 3], &[0, 4, 5, 3], &mut ranges);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 1..3);
        changed_index_ranges_into(&[0, 1, 2], &[0, 1], &mut ranges);
        assert!(ranges.is_empty());
        let old = vec![0; 100];
        let new: Vec<_> = (0..100).map(|i| i % 2).collect();
        changed_index_ranges_into(&old, &new, &mut ranges);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 0..100);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn water_mesh_updates_grow_and_shrink_indices() {
        let gpu = GpuContext::headless().unwrap();
        let mut mesh = WaterMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 0., 1.], [1., 0., 1.]],
            normals: vec![[0., 1., 0.]; 4],
            indices: vec![0, 2, 1],
        };
        let mut renderer =
            WaterRenderer::new(&gpu, &mesh, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float).unwrap();
        let mut dry =
            WaterMesh { positions: mesh.positions.clone(), normals: mesh.normals.clone(), indices: Vec::new() };
        let mut dry_renderer =
            WaterRenderer::new(&gpu, &dry, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float).unwrap();
        assert_eq!(dry_renderer.index_count, 0);
        dry.indices.extend([0, 2, 1, 1, 2, 3]);
        assert!(dry_renderer.update_mesh_with_stats(&gpu, &dry).unwrap().index_buffer_recreated);
        assert_eq!(dry_renderer.index_count, 6);
        mesh.indices.extend([1, 2, 3]);
        let grown = renderer.update_mesh_with_stats(&gpu, &mesh).unwrap();
        assert!(grown.index_buffer_recreated);
        let unchanged = renderer.update_mesh_with_stats(&gpu, &mesh).unwrap();
        assert_eq!((unchanged.index_bytes, unchanged.vertex_bytes), (0, 0));
        mesh.positions[0][1] = 0.25;
        let moved = renderer.update_mesh_with_stats(&gpu, &mesh).unwrap();
        assert_eq!(moved.vertex_bytes, std::mem::size_of::<Vertex>());
        assert_eq!(moved.vertex_writes, 1);
        assert!(renderer.motion_dirty.load(std::sync::atomic::Ordering::Acquire));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.commit_motion(&mut encoder);
        assert!(!renderer.motion_dirty.load(std::sync::atomic::Ordering::Acquire));
        renderer.commit_motion(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        assert_eq!(renderer.index_count, 6);
        assert_eq!(renderer.index_capacity, 6);
        mesh.indices.clear();
        renderer.update_mesh(&gpu, &mesh).unwrap();
        assert_eq!(renderer.index_count, 0);
        assert_eq!(renderer.index_capacity, 6);
        mesh.indices.extend([0, 1, 4]);
        assert!(renderer.update_mesh(&gpu, &mesh).is_err());
        assert_eq!(renderer.index_count, 0);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn water_blends_and_respects_opaque_depth() {
        let gpu = GpuContext::headless().unwrap();
        let mesh = WaterMesh {
            positions: vec![[-0.8, -0.8, 0.5], [0.8, -0.8, 0.5], [0.8, 0.8, 0.5], [-0.8, 0.8, 0.5]],
            normals: vec![[0., 0., 1.]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let mut renderer =
            WaterRenderer::new(&gpu, &mesh, TextureFormat::Rgba8Unorm, TextureFormat::Depth32Float).unwrap();
        renderer.set_view(&gpu.queue, glam::Mat4::IDENTITY, [0., 0., 2.], [1., 0., 0., 0.5]).unwrap();
        assert!(renderer.update_vertices(&gpu.queue, &mesh.positions[..2], &mesh.normals[..2]).is_err());
        assert!(renderer.set_view(&gpu.queue, glam::Mat4::IDENTITY, [0.; 3], [0., 0., 0., 2.]).is_err());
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
        let color = texture(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let depth =
            texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let cv = color.create_view(&Default::default());
        let dv = depth.create_view(&Default::default());
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 256,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        assert!(renderer.set_shoreline_depths(&gpu.queue, &[0.; 3], 1.).is_err());
        assert!(renderer.set_shoreline_depths(&gpu.queue, &[0.; 4], 0.).is_err());
        assert!(renderer.set_foam_mask(&gpu.queue, &[0.; 3]).is_err());
        assert!(renderer.set_foam_mask(&gpu.queue, &[f32::NAN; 4]).is_err());
        renderer.set_foam_mask(&gpu.queue, &[0.75; 4]).unwrap();
        renderer.set_shoreline_depths(&gpu.queue, &[0.5; 4], 1.).unwrap();
        assert_eq!(renderer.upload_opacity.lock().unwrap()[0], [0.5, 0.75]);
        renderer.clear_shoreline(&gpu.queue);
        assert_eq!(renderer.upload_opacity.lock().unwrap()[0], [1., 0.75]);
        renderer.set_foam_mask(&gpu.queue, &[0.; 4]).unwrap();
        let scene = texture(TextureFormat::Rgba8Unorm, TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST);
        let pixels: Vec<u8> = (0..64 * 64).flat_map(|i| [(i % 64 * 4) as u8, 0, 255, 255]).collect();
        gpu.queue.write_texture(
            scene.as_image_copy(),
            &pixels,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
            size,
        );
        renderer.set_refraction_scene(&gpu.device, &scene.create_view(&Default::default()));
        assert!(renderer.set_refraction_strength(&gpu.queue, f32::NAN).is_err());
        renderer.update_vertices(&gpu.queue, &mesh.positions, &[[0.6, 0., 0.8]; 4]).unwrap();
        let mut refracted_red = Vec::new();
        let mut animated_frames = Vec::new();
        for (iteration, (clear_depth, shore_depth, expected, strength)) in [
            (1., 1., Some(128u8), 0.),
            (0.25, 1., Some(0), 0.),
            (1., 0., Some(0), 0.),
            (1., 0.5, Some(64), 0.),
            (1., 1., None, 1.),
            (1., 1., None, 16.),
            (1., 1., None, 64.),
            (1., 1., None, 64.),
        ]
        .into_iter()
        .enumerate()
        {
            renderer
                .set_surface_time(&gpu.queue, if clear_depth == 1. { iteration as f32 * 0.37 } else { 0. })
                .unwrap();
            renderer.set_shoreline_depths(&gpu.queue, &[shore_depth; 4], 1.).unwrap();
            renderer.set_refraction_strength(&gpu.queue, strength).unwrap();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &cv,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &dv,
                        depth_ops: Some(Operations { load: LoadOp::Clear(clear_depth), store: StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                renderer.draw(&mut pass);
            }
            encoder.copy_texture_to_buffer(
                color.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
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
            if iteration >= 6 {
                animated_frames.push(bytes.to_vec());
            }
            let red = bytes[32 * 256 + 32 * 4];
            if let Some(expected) = expected {
                assert!(red.abs_diff(expected) <= 4, "red={red}, expected={expected}");
            } else {
                assert!(bytes[32 * 256 + 32 * 4 + 2] > 40, "scene blue must transmit");
                refracted_red.push(red);
            }
            assert_eq!(bytes[0], 0);
            drop(bytes);
            read.unmap();
        }
        assert!(refracted_red[1] > refracted_red[0], "distortion must shift the scene sample");
        assert!(animated_frames[0] != animated_frames[1], "surface time must animate refraction");
        assert!(renderer.set_surface_time(&gpu.queue, f32::NAN).is_err());
        // Verify absorption against a separate opaque depth snapshot.
        let sampled_depth =
            texture(TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
        let sampled_view = sampled_depth.create_view(&Default::default());
        renderer.set_reflection_depth(&gpu.device, &sampled_view);
        assert!(renderer.set_absorption(&gpu.queue, Some([f32::NAN, 0., 0.])).is_err());
        renderer.set_refraction_strength(&gpu.queue, 0.).unwrap();
        renderer.update_vertices(&gpu.queue, &mesh.positions, &mesh.normals).unwrap();
        renderer.set_view(&gpu.queue, glam::Mat4::IDENTITY, [0., 0., 2.], [1., 0., 0., 1.]).unwrap();
        renderer.set_shoreline_depths(&gpu.queue, &[1.; 4], 1.).unwrap();
        renderer.set_absorption(&gpu.queue, Some([2.; 3])).unwrap();
        let mut absorption_red = Vec::new();
        let mut foam_green = Vec::new();
        for (background_depth, foam) in [(0.51, 0.), (0.99, 0.), (0.99, 1.)] {
            renderer.set_foam_mask(&gpu.queue, &[foam; 4]).unwrap();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for (depth_view, clear) in [(&sampled_view, background_depth), (&dv, 1.)] {
                let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(Operations { load: LoadOp::Clear(clear), store: StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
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
                        depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                renderer.draw(&mut pass);
            }
            encoder.copy_texture_to_buffer(
                color.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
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
            absorption_red.push(bytes[32 * 256 + 32 * 4]);
            foam_green.push(bytes[32 * 256 + 32 * 4 + 1]);
            drop(bytes);
            read.unmap();
        }
        assert!(absorption_red[1] > absorption_red[0] + 60, "depth must increase scattering: {absorption_red:?}");
        assert!(foam_green[2] > foam_green[1], "foam must brighten the surface: {foam_green:?}");
        renderer.set_foam_mask(&gpu.queue, &[0.; 4]).unwrap();
        renderer.set_absorption(&gpu.queue, None).unwrap();
        renderer.set_refraction_strength(&gpu.queue, 0.).unwrap();
        renderer.update_vertices(&gpu.queue, &mesh.positions, &mesh.normals).unwrap();
        renderer.set_shoreline_depths(&gpu.queue, &[1.; 4], 1.).unwrap();
        renderer.set_reflection_depth(&gpu.device, &dv);
        assert!(renderer
            .set_reflections(&gpu.queue, Some(WaterReflectionConfig { thickness: f32::NAN, ..Default::default() }))
            .is_err());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(Operations { load: LoadOp::Clear(0.75), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        gpu.queue.submit([encoder.finish()]);
        let mut blue = Vec::new();
        for enabled in [false, true] {
            renderer
                .set_reflections(
                    &gpu.queue,
                    enabled.then_some(WaterReflectionConfig { max_distance: 2., ..Default::default() }),
                )
                .unwrap();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &cv,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &dv,
                        depth_ops: None,
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                renderer.draw(&mut pass);
            }
            encoder.copy_texture_to_buffer(
                color.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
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
            blue.push(bytes[32 * 256 + 32 * 4 + 2]);
            drop(bytes);
            read.unmap();
        }
        assert!(blue[1] > blue[0], "reflection must sample the blue scene: {blue:?}");
    }
}
