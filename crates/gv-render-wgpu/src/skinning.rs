//! Compute skinning into a reusable vertex buffer.
use crate::{GpuContext, GpuError};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};
use wgpu::{util::DeviceExt, *};

/// Storage layout shared with the compute shader. Position and normal use xyz.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkinVertex {
    pub position: [f32; 4],
    pub normal: [f32; 4],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

/// Output layout suitable for a vertex buffer with two Float32x4 attributes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 4],
    pub normal: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Joint {
    position: [f32; 16],
    normal: [f32; 16],
}

fn pack_palette_into(matrices: &[Mat4], packed: &mut Vec<Joint>) -> Result<(), GpuError> {
    if packed.try_reserve(matrices.len().saturating_sub(packed.len())).is_err() {
        return Err(GpuError::Frame("skin palette allocation failed"));
    }
    packed.clear();
    let result = (|| {
        if matrices.is_empty() {
            return Err(GpuError::Frame("empty skin palette"));
        }
        for &matrix in matrices {
            let linear = Mat3::from_mat4(matrix);
            let determinant = linear.determinant();
            if !matrix.is_finite()
                || !determinant.is_finite()
                || determinant == 0.
                || matrix.x_axis.w.abs() > 1e-5
                || matrix.y_axis.w.abs() > 1e-5
                || matrix.z_axis.w.abs() > 1e-5
                || (matrix.w_axis.w - 1.).abs() > 1e-5
            {
                return Err(GpuError::Frame("invalid skin matrix"));
            }
            let normal = linear.inverse().transpose();
            if !normal.is_finite() {
                return Err(GpuError::Frame("invalid skin normal matrix"));
            }
            packed.push(Joint { position: matrix.to_cols_array(), normal: Mat4::from_mat3(normal).to_cols_array() });
        }
        Ok(())
    })();
    if result.is_err() {
        packed.clear();
    }
    result
}

pub struct GpuSkinning {
    source: Buffer,
    palette: Buffer,
    output: Buffer,
    bind: BindGroup,
    pipeline: ComputePipeline,
    vertex_count: u32,
    joint_count: usize,
    packed: Mutex<Vec<Joint>>,
    joint_map_buffer: Buffer,
    joint_map: Mutex<Vec<u32>>,
    generation: AtomicU64,
}

impl GpuSkinning {
    /// Exact logical buffer payload for the requested vertex and joint counts.
    pub fn estimated_gpu_memory_bytes(vertex_count: usize, joint_count: usize) -> Option<u64> {
        let source = vertex_count.checked_mul(std::mem::size_of::<SkinVertex>())?;
        let palette = joint_count.checked_mul(std::mem::size_of::<Joint>())?;
        let joint_map = joint_count.checked_mul(std::mem::size_of::<u32>())?;
        let output = vertex_count.checked_mul(std::mem::size_of::<SkinnedVertex>())?;
        [source, palette, joint_map, output]
            .into_iter()
            .try_fold(0u64, |total, bytes| total.checked_add(u64::try_from(bytes).ok()?))
    }

    /// Upload immutable source vertices and the initial pose palette.
    pub fn new(gpu: &GpuContext, vertices: &[SkinVertex], matrices: &[Mat4]) -> Result<Self, GpuError> {
        let limits = gpu.device.limits();
        let count = u32::try_from(vertices.len()).map_err(|_| GpuError::Frame("skin vertex count overflow"))?;
        let fits = |bytes: usize| {
            bytes as u64 <= limits.max_storage_buffer_binding_size && bytes as u64 <= limits.max_buffer_size
        };
        if matrices.len() > u32::MAX as usize
            || count == 0
            || count.div_ceil(64) > limits.max_compute_workgroups_per_dimension
            || !fits(std::mem::size_of_val(vertices))
            || !fits(
                matrices
                    .len()
                    .checked_mul(std::mem::size_of::<Joint>())
                    .ok_or(GpuError::Frame("skin palette overflow"))?,
            )
            || !fits(
                vertices
                    .len()
                    .checked_mul(std::mem::size_of::<SkinnedVertex>())
                    .ok_or(GpuError::Frame("skin output overflow"))?,
            )
        {
            return Err(GpuError::Frame("skin buffers exceed device limits"));
        }
        let mut source = Vec::new();
        source.try_reserve_exact(vertices.len()).map_err(|_| GpuError::Frame("skin source allocation failed"))?;
        for &vertex in vertices {
            let normal = Vec3::from_slice(&vertex.normal[..3]);
            let sum: f32 = vertex.weights.iter().sum();
            if vertex.position[..3].iter().chain(&vertex.normal[..3]).any(|v| !v.is_finite())
                || normal.try_normalize().is_none()
                || !sum.is_finite()
                || sum <= 0.
                || vertex.weights.iter().any(|w| !w.is_finite() || *w < 0.)
                || vertex.joints.iter().any(|&j| j as usize >= matrices.len())
            {
                return Err(GpuError::Frame("invalid skin vertex"));
            }
            source.push(SkinVertex { weights: vertex.weights.map(|w| w / sum), ..vertex });
        }
        let mut packed = Vec::new();
        pack_palette_into(matrices, &mut packed)?;
        let device = &gpu.device;
        let source = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("skin source"),
            contents: bytemuck::cast_slice(&source),
            usage: BufferUsages::STORAGE,
        });
        let palette = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("skin palette"),
            contents: bytemuck::cast_slice(&packed),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        let mut joint_map = Vec::new();
        joint_map.try_reserve_exact(matrices.len()).map_err(|_| GpuError::Frame("skin joint map allocation failed"))?;
        joint_map.extend((0..matrices.len()).map(|i| i as u32));
        let joint_map_buffer = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("skin joint map"),
            contents: bytemuck::cast_slice(&joint_map),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        let output = device.create_buffer(&BufferDescriptor {
            label: Some("skinned vertices"),
            size: u64::from(count) * std::mem::size_of::<SkinnedVertex>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::VERTEX | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("linear skinning"),
            source: ShaderSource::Wgsl(include_str!("skinning.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("linear skinning"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("linear skinning"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: output.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: joint_map_buffer.as_entire_binding() },
            ],
        });
        Ok(Self {
            source,
            palette,
            output,
            bind,
            pipeline,
            vertex_count: count,
            joint_count: matrices.len(),
            packed: Mutex::new(packed),
            joint_map_buffer,
            joint_map: Mutex::new(joint_map),
            generation: AtomicU64::new(0),
        })
    }

    /// Changes after each successful palette upload.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Persistent GPU buffer payload owned by this skinning instance.
    pub fn gpu_memory_bytes(&self) -> u64 {
        self.source
            .size()
            .saturating_add(self.palette.size())
            .saturating_add(self.output.size())
            .saturating_add(self.joint_map_buffer.size())
    }

    /// Upload a new pose with the same joint count before submitting the dispatch.
    pub fn update_palette(&self, queue: &Queue, matrices: &[Mat4]) -> Result<(), GpuError> {
        if matrices.len() != self.joint_count {
            return Err(GpuError::Frame("skin joint count changed"));
        }
        let mut packed = self.packed.lock().map_err(|_| GpuError::Frame("skin packing buffer poisoned"))?;
        pack_palette_into(matrices, &mut packed)?;
        let mut map = self.joint_map.lock().map_err(|_| GpuError::Frame("skin joint map poisoned"))?;
        if map.iter().enumerate().any(|(i, &j)| i != j as usize) {
            for (i, joint) in map.iter_mut().enumerate() {
                *joint = i as u32;
            }
            queue.write_buffer(&self.joint_map_buffer, 0, bytemuck::cast_slice(&map));
        }
        queue.write_buffer(&self.palette, 0, bytemuck::cast_slice(&packed));
        self.generation.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Upload a reduced palette through the original vertex joint indices.
    /// Normal matrices are computed once per reduced joint.
    pub fn update_remapped_palette(
        &self,
        queue: &Queue,
        matrices: &[Mat4],
        source_to_reduced: &[usize],
    ) -> Result<(), GpuError> {
        if matrices.len() > self.joint_count
            || source_to_reduced.len() != self.joint_count
            || source_to_reduced.iter().any(|&i| i >= matrices.len())
        {
            return Err(GpuError::Frame("invalid skin palette remap"));
        }
        let mut packed = self.packed.lock().map_err(|_| GpuError::Frame("skin packing buffer poisoned"))?;
        let mut map = self.joint_map.lock().map_err(|_| GpuError::Frame("skin joint map poisoned"))?;
        pack_palette_into(matrices, &mut packed)?;
        if map.iter().zip(source_to_reduced).any(|(&a, &b)| a as usize != b) {
            for (dst, &src) in map.iter_mut().zip(source_to_reduced) {
                *dst = u32::try_from(src).map_err(|_| GpuError::Frame("skin joint map overflow"))?;
            }
            queue.write_buffer(&self.joint_map_buffer, 0, bytemuck::cast_slice(&map));
        }
        queue.write_buffer(&self.palette, 0, bytemuck::cast_slice(&packed));
        self.generation.fetch_add(1, Ordering::Release);
        Ok(())
    }

    pub fn dispatch(&self, encoder: &mut CommandEncoder) {
        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("linear skinning"), ..Default::default() });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.vertex_count.div_ceil(64), 1, 1);
    }

    pub fn output(&self) -> &Buffer {
        &self.output
    }
}

/// Connect compute output to the forward mesh's interleaved vertex buffer.
pub(crate) struct SkinMeshTarget {
    source: Buffer,
    pipeline: ComputePipeline,
    bind: BindGroup,
    count: u32,
    _offset: Buffer,
    first_vertex: usize,
}

impl SkinMeshTarget {
    pub(crate) fn gpu_memory_bytes(&self) -> u64 {
        self._offset.size()
    }

    pub(crate) fn new(
        gpu: &GpuContext,
        skin: &GpuSkinning,
        mesh: &Buffer,
        previous: &Buffer,
        total_count: usize,
        first_vertex: usize,
    ) -> Result<Self, GpuError> {
        let count = skin.vertex_count as usize;
        let stride = std::mem::size_of::<crate::MeshVertex>();
        if first_vertex.checked_add(count).is_none_or(|end| end > total_count)
            || std::mem::offset_of!(crate::MeshVertex, position) != 0
            || std::mem::offset_of!(crate::MeshVertex, normal) != 12
            || !stride.is_multiple_of(4)
        {
            return Err(GpuError::Frame("incompatible skinned mesh layout"));
        }
        let mesh_size = total_count.checked_mul(stride).ok_or(GpuError::Frame("skin mesh size overflow"))? as u64;
        let previous_size = total_count.checked_mul(12).ok_or(GpuError::Frame("skin history size overflow"))? as u64;
        let limit = gpu.device.limits().max_storage_buffer_binding_size;
        if mesh_size > limit || previous_size > limit {
            return Err(GpuError::Frame("skin mesh exceeds storage binding limits"));
        }
        let source = include_str!("skinning_mesh.wgsl").replace("MESH_STRIDE", &format!("{}u", stride / 4));
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("skin mesh transfer"),
            source: ShaderSource::Wgsl(source.into()),
        });
        let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("skin mesh transfer"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let offset = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("skin mesh vertex offset"),
            contents: bytemuck::cast_slice(&[first_vertex as u32]),
            usage: BufferUsages::UNIFORM,
        });
        let bind = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("skin mesh transfer"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: skin.output.as_entire_binding() },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: mesh,
                        offset: 0,
                        size: std::num::NonZeroU64::new(mesh_size),
                    }),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: previous,
                        offset: 0,
                        size: std::num::NonZeroU64::new(previous_size),
                    }),
                },
                BindGroupEntry { binding: 3, resource: offset.as_entire_binding() },
            ],
        });
        Ok(Self {
            source: skin.output.clone(),
            pipeline,
            bind,
            count: skin.vertex_count,
            _offset: offset,
            first_vertex,
        })
    }

    pub(crate) fn matches(&self, skin: &GpuSkinning, first_vertex: usize) -> bool {
        self.source == skin.output && self.first_vertex == first_vertex
    }

    pub(crate) fn encode(&self, encoder: &mut CommandEncoder) {
        let mut pass = encoder
            .begin_compute_pass(&ComputePassDescriptor { label: Some("skin mesh transfer"), ..Default::default() });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(64), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_shader_and_palette() {
        crate::validate_wgsl(include_str!("skinning.wgsl")).unwrap();
        let stride = std::mem::size_of::<crate::MeshVertex>() / 4;
        crate::validate_wgsl(&include_str!("skinning_mesh.wgsl").replace("MESH_STRIDE", &format!("{stride}u")))
            .unwrap();
        let mut packed = Vec::with_capacity(4);
        let pointer = packed.as_ptr();
        pack_palette_into(&[Mat4::IDENTITY], &mut packed).unwrap();
        assert_eq!(packed.as_ptr(), pointer);
        assert_eq!(packed[0].position, Mat4::IDENTITY.to_cols_array());
        assert!(pack_palette_into(&[Mat4::IDENTITY, Mat4::ZERO], &mut packed).is_err());
        assert!(packed.is_empty());
        assert!(pack_palette_into(&[], &mut packed).is_err());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn transfer_preserves_material_and_settles_motion() {
        let gpu = GpuContext::headless().unwrap();
        let vertex = SkinVertex {
            position: [1., 0., 0., 1.],
            normal: [0., 1., 0., 0.],
            joints: [0; 4],
            weights: [1., 0., 0., 0.],
        };
        let skin = GpuSkinning::new(&gpu, &[vertex], &[Mat4::from_translation(Vec3::X * 2.)]).unwrap();
        let expected_skin_bytes = std::mem::size_of::<SkinVertex>() as u64
            + std::mem::size_of::<Joint>() as u64
            + std::mem::size_of::<u32>() as u64
            + std::mem::size_of::<SkinnedVertex>() as u64;
        assert_eq!(skin.gpu_memory_bytes(), expected_skin_bytes);
        let mut original = crate::MeshVertex::zeroed();
        original.position = [5., 0., 0.];
        original.normal = [0., 1., 0.];
        original.material = [0.1, 0.2, 0.3, 1.];
        let mesh = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&original),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });
        let previous = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 12,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let target = SkinMeshTarget::new(&gpu, &skin, &mesh, &previous, 1, 0).unwrap();
        assert_eq!(target.gpu_memory_bytes(), std::mem::size_of::<u32>() as u64);
        let stride = std::mem::size_of::<crate::MeshVertex>() as u64;
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: stride + 24,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        skin.dispatch(&mut encoder);
        target.encode(&mut encoder);
        encoder.copy_buffer_to_buffer(&mesh, 0, &read, 0, stride);
        encoder.copy_buffer_to_buffer(&previous, 0, &read, stride, 12);
        target.encode(&mut encoder);
        encoder.copy_buffer_to_buffer(&previous, 0, &read, stride + 12, 12);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let timeout = std::time::Duration::from_secs(20);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(timeout) }).unwrap();
        rx.recv_timeout(timeout).unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range().unwrap();
        let result: &crate::MeshVertex = bytemuck::from_bytes(&mapped[..stride as usize]);
        assert_eq!(result.position, [3., 0., 0.]);
        assert_eq!(result.material, original.material);
        let history: &[f32] = bytemuck::cast_slice(&mapped[stride as usize..]);
        assert_eq!(history, &[5., 0., 0., 3., 0., 0.]);
        drop(mapped);
        read.unmap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn gpu_matches_cpu_reference() {
        let gpu = GpuContext::headless().unwrap();
        let matrices = [
            Mat4::IDENTITY,
            Mat4::from_scale_rotation_translation(Vec3::new(2., 1., 1.), glam::Quat::IDENTITY, Vec3::X * 2.),
        ];
        let vertices = [SkinVertex {
            position: [1., 0., 0., 1.],
            normal: [1., 1., 0., 0.],
            joints: [0, 1, 0, 0],
            weights: [1., 1., 0., 0.],
        }; 65];
        let skin = GpuSkinning::new(&gpu, &vertices, &matrices).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        skin.dispatch(&mut encoder);
        let size = std::mem::size_of_val(&vertices) as u64 / 2;
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(skin.output(), 0, &read, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let timeout = std::time::Duration::from_secs(20);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(timeout) }).unwrap();
        rx.recv_timeout(timeout).unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range().unwrap();
        let output: &[SkinnedVertex] = bytemuck::cast_slice(&mapped);
        let cpu = gv_animation::SkinPalette::new(matrices.to_vec()).unwrap();
        let (p, n) = cpu.vertex(Vec3::X, Vec3::new(1., 1., 0.), [0, 1, 0, 0], vertices[0].weights).unwrap();
        for vertex in output {
            assert!(Vec3::from_slice(&vertex.position[..3]).abs_diff_eq(p, 1e-5));
            assert!(Vec3::from_slice(&vertex.normal[..3]).abs_diff_eq(n, 1e-5));
        }
        drop(mapped);
        read.unmap();
    }
}
