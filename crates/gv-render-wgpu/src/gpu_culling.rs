//! Compute frustum culling. Visible indices are unordered across workgroups.

/// Extract inward facing planes from a WebGPU view projection matrix.
/// The planes use the same coordinates as the matrix input and need no normalization.
pub fn frustum_planes(view_projection: glam::Mat4) -> Option<[[f64; 4]; 6]> {
    Some(gv_render::frustum::clip_planes(view_projection)?.map(|p| p.to_array().map(f64::from)))
}
use glam::{Mat4, Vec3};
use wgpu::*;

pub(crate) struct BoxCompaction {
    culler: GpuFrustumCuller,
    source: Buffer,
    bind: BindGroup,
    pipeline: ComputePipeline,
}

impl BoxCompaction {
    pub(crate) fn source(&self) -> &Buffer {
        &self.source
    }
    pub(crate) fn culler(&self) -> &GpuFrustumCuller {
        &self.culler
    }

    pub(crate) fn gather_binding(
        &self,
        device: &Device,
        indices: &Buffer,
        args: &Buffer,
        destination: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("filtered box gather"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: self.source.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: indices.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: args.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: destination.as_entire_binding() },
            ],
        })
    }

    pub(crate) fn gather(&self, encoder: &mut CommandEncoder, count: u32, bind: &BindGroup) {
        if count == 0 {
            return;
        }
        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gather boxes"), ..Default::default() });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
    pub(crate) fn new(device: &Device, capacity: u32, destination: &Buffer) -> Result<Self, CullingError> {
        let culler = GpuFrustumCuller::new(device, capacity)?;
        let source = device.create_buffer(&BufferDescriptor {
            label: Some("source boxes"),
            size: u64::from(capacity) * std::mem::size_of::<crate::BoxInstance>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("gather boxes"),
            source: ShaderSource::Wgsl(include_str!("gather_boxes.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("gather boxes"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("gather boxes"),
            layout: &layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: culler.visible_indices().as_entire_binding() },
                BindGroupEntry { binding: 2, resource: culler.indirect_args().as_entire_binding() },
                BindGroupEntry { binding: 3, resource: destination.as_entire_binding() },
            ],
        });
        Ok(Self { culler, source, bind, pipeline })
    }

    pub(crate) fn upload_with_scratch(
        &self,
        queue: &Queue,
        boxes: &[crate::BoxInstance],
        bounds: &[(Vec3, Vec3)],
        packed: &mut Vec<[f32; 8]>,
    ) -> Result<(), CullingError> {
        if boxes.len() != bounds.len() {
            return Err(CullingError::MismatchedBounds);
        }
        self.culler.upload_bounds_with_scratch(queue, bounds, packed)?;
        if !boxes.is_empty() {
            queue.write_buffer(&self.source, 0, bytemuck::cast_slice(boxes));
        }
        Ok(())
    }

    pub(crate) fn encode(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        matrix: Mat4,
        count: u32,
    ) -> Result<(), CullingError> {
        self.culler.dispatch(queue, encoder, matrix, count, 36)?;
        self.gather(encoder, count, &self.bind);
        Ok(())
    }

    pub(crate) fn indirect(&self) -> &Buffer {
        self.culler.indirect_args()
    }

    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.source.size().saturating_add(self.culler.buffer_bytes())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CullingError {
    #[error("capacity exceeds device limits or is zero")]
    InvalidCapacity,
    #[error("bounds exceed culler capacity")]
    TooManyBounds,
    #[error("each box must have exactly one bound")]
    MismatchedBounds,
    #[error("unable to allocate culling upload scratch")]
    AllocationFailed,
}

pub struct GpuFrustumCuller {
    capacity: u32,
    bounds: Buffer,
    params: Buffer,
    visible: Buffer,
    indirect: Buffer,
    bind: BindGroup,
    pipeline: ComputePipeline,
}

impl GpuFrustumCuller {
    pub fn new(device: &Device, capacity: u32) -> Result<Self, CullingError> {
        let limits = device.limits();
        if capacity == 0
            || u64::from(capacity) * 32 > limits.max_storage_buffer_binding_size
            || u64::from(capacity) * 32 > limits.max_buffer_size
            || capacity.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(CullingError::InvalidCapacity);
        }
        let buffer = |label, size, usage| {
            device.create_buffer(&BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let bounds = buffer("culling bounds", u64::from(capacity) * 32, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let params = buffer("culling parameters", 80, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let visible =
            buffer("visible indices", u64::from(capacity) * 4, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let indirect = buffer(
            "draw arguments",
            16,
            BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("frustum culling"),
            source: ShaderSource::Wgsl(include_str!("gpu_culling.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("frustum culling"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("frustum culling"),
            layout: &layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: bounds.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: visible.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: indirect.as_entire_binding() },
            ],
        });
        Ok(Self { capacity, bounds, params, visible, indirect, bind, pipeline })
    }

    /// Upload world-space AABBs. Invalid bounds remain visible conservatively.
    pub fn upload_bounds(&self, queue: &Queue, bounds: &[(Vec3, Vec3)]) -> Result<(), CullingError> {
        self.upload_bounds_with_scratch(queue, bounds, &mut Vec::new())
    }

    /// Reuse caller-owned packing storage across frames.
    pub fn upload_bounds_with_scratch(
        &self,
        queue: &Queue,
        bounds: &[(Vec3, Vec3)],
        packed: &mut Vec<[f32; 8]>,
    ) -> Result<(), CullingError> {
        self.update_bounds_with_scratch(queue, 0, bounds, packed)
    }

    /// Update a contiguous range without uploading unchanged bounds.
    /// The caller must initialize every index used by a subsequent dispatch.
    pub fn update_bounds_with_scratch(
        &self,
        queue: &Queue,
        first: u32,
        bounds: &[(Vec3, Vec3)],
        packed: &mut Vec<[f32; 8]>,
    ) -> Result<(), CullingError> {
        if first > self.capacity || bounds.len() > (self.capacity - first) as usize {
            return Err(CullingError::TooManyBounds);
        }
        packed.try_reserve(bounds.len().saturating_sub(packed.len())).map_err(|_| CullingError::AllocationFailed)?;
        packed.clear();
        packed.extend(bounds.iter().map(|&(lo, hi)| {
            let valid = lo.is_finite() && hi.is_finite() && lo.cmple(hi).all();
            if valid {
                [lo.x, lo.y, lo.z, 1., hi.x, hi.y, hi.z, 0.]
            } else {
                [0.; 8]
            }
        }));
        if !packed.is_empty() {
            queue.write_buffer(&self.bounds, u64::from(first) * 32, bytemuck::cast_slice(packed));
        }
        Ok(())
    }

    /// Encode after uploading bounds for this count and before consuming the output.
    /// Submit each dispatch before changing parameters on this culler.
    pub fn dispatch(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        matrix: Mat4,
        count: u32,
        vertices: u32,
    ) -> Result<(), CullingError> {
        if count > self.capacity {
            return Err(CullingError::TooManyBounds);
        }
        let mut params = [0u32; 20];
        let matrix = if matrix.is_finite() { matrix } else { Mat4::ZERO };
        params[..16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
        params[16] = count;
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        queue.write_buffer(&self.indirect, 0, bytemuck::cast_slice(&[vertices, 0, 0, 0]));
        if count != 0 {
            let mut pass = encoder
                .begin_compute_pass(&ComputePassDescriptor { label: Some("frustum culling"), ..Default::default() });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        Ok(())
    }

    pub fn visible_indices(&self) -> &Buffer {
        &self.visible
    }

    pub(crate) fn bounds_buffer(&self) -> &Buffer {
        &self.bounds
    }

    pub(crate) fn capacity(&self) -> u32 {
        self.capacity
    }

    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.bounds
            .size()
            .saturating_add(self.params.size())
            .saturating_add(self.visible.size())
            .saturating_add(self.indirect.size())
    }
    pub fn indirect_args(&self) -> &Buffer {
        &self.indirect
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{forward::intersects_frustum, GpuContext};
    use std::time::Duration;

    #[test]
    fn extracted_planes_follow_webgpu_clip_depth() {
        let planes = frustum_planes(glam::Mat4::IDENTITY).unwrap();
        let contains = |p: [f64; 3]| planes.iter().all(|v| v[0] * p[0] + v[1] * p[1] + v[2] * p[2] + v[3] >= 0.);
        assert!(contains([0., 0., 0.5]));
        assert!(!contains([0., 0., -0.1]));
        assert!(!contains([0., 0., 1.1]));
        assert!(!contains([1.1, 0., 0.5]));
        assert!(frustum_planes(glam::Mat4::NAN).is_none());
    }

    fn read_buffer(gpu: &GpuContext, source: &Buffer, size: u64) -> Vec<u8> {
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &read, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
        read.unmap();
        bytes
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn million_bounds_match_cpu_reference() {
        const COUNT: u32 = 1_001_000;
        let gpu = GpuContext::headless().unwrap();
        let bounds: Vec<_> = (0..COUNT)
            .map(|i| {
                let center = Vec3::new(
                    (i % 1001) as f32 * 0.003 - 1.5,
                    (i / 1001) as f32 * 0.003 - 1.5,
                    if i % 3 == 0 { 1.5 } else { 0.5 },
                );
                (center - Vec3::splat(0.0004), center + Vec3::splat(0.0004))
            })
            .collect();
        let culler = GpuFrustumCuller::new(&gpu.device, COUNT).unwrap();
        culler.upload_bounds(&gpu.queue, &bounds).unwrap();
        let matrix = Mat4::IDENTITY;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        culler.dispatch(&gpu.queue, &mut encoder, matrix, COUNT, 3).unwrap();
        gpu.queue.submit([encoder.finish()]);
        let args = read_buffer(&gpu, culler.indirect_args(), 16);
        let args = bytemuck::cast_slice::<u8, u32>(&args);
        let bytes = read_buffer(&gpu, culler.visible_indices(), u64::from(args[1]) * 4);
        let mut actual = bytemuck::cast_slice::<u8, u32>(&bytes).to_vec();
        actual.sort_unstable();
        let expected: Vec<_> =
            bounds.iter().enumerate().filter(|(_, b)| intersects_frustum(**b, matrix)).map(|(i, _)| i as u32).collect();
        assert_eq!(args[0], 3);
        assert_eq!(actual, expected);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn partial_bounds_updates_preserve_other_indices() {
        let gpu = GpuContext::headless().unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 3).unwrap();
        let inside = (Vec3::new(0., 0., 0.5), Vec3::new(0.1, 0.1, 0.6));
        let outside = (Vec3::new(3., 0., 0.5), Vec3::new(3.1, 0.1, 0.6));
        let mut scratch = Vec::new();
        culler.upload_bounds(&gpu.queue, &[inside, outside, inside]).unwrap();
        culler.update_bounds_with_scratch(&gpu.queue, 1, &[inside], &mut scratch).unwrap();
        culler.update_bounds_with_scratch(&gpu.queue, 2, &[outside], &mut scratch).unwrap();
        assert!(matches!(
            culler.update_bounds_with_scratch(&gpu.queue, u32::MAX, &[inside], &mut scratch),
            Err(CullingError::TooManyBounds)
        ));
        culler.update_bounds_with_scratch(&gpu.queue, 3, &[], &mut scratch).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, 3, 3).unwrap();
        gpu.queue.submit([encoder.finish()]);
        let args = read_buffer(&gpu, culler.indirect_args(), 16);
        assert_eq!(bytemuck::cast_slice::<u8, u32>(&args), &[3, 2, 0, 0]);
        let bytes = read_buffer(&gpu, culler.visible_indices(), 8);
        let mut indices = bytemuck::cast_slice::<u8, u32>(&bytes).to_vec();
        indices.sort_unstable();
        assert_eq!(indices, [0, 1]);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn matches_cpu_reference_and_resets_indirect_count() {
        let gpu = GpuContext::headless().unwrap();
        let bounds: Vec<_> = (0..4097)
            .map(|i| {
                if i == 4096 {
                    return (Vec3::splat(f32::NAN), Vec3::ZERO);
                }
                let center = Vec3::new(
                    (i % 16) as f32 * 0.3 - 2.,
                    ((i / 16) % 16) as f32 * 0.3 - 2.,
                    (i / 256) as f32 * 0.15 - 0.5,
                );
                (center - Vec3::splat(0.07), center + Vec3::splat(0.07))
            })
            .collect();
        let culler = GpuFrustumCuller::new(&gpu.device, bounds.len() as u32).unwrap();
        culler.upload_bounds(&gpu.queue, &bounds).unwrap();
        for matrix in [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.7, 0.2, 0.1))] {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, matrix, bounds.len() as u32, 36).unwrap();
            gpu.queue.submit([encoder.finish()]);
            let args = read_buffer(&gpu, culler.indirect_args(), 16);
            let args = bytemuck::cast_slice::<u8, u32>(&args);
            let mut actual = if args[1] == 0 {
                Vec::new()
            } else {
                let bytes = read_buffer(&gpu, culler.visible_indices(), u64::from(args[1]) * 4);
                bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
            };
            actual.sort_unstable();
            let expected: Vec<_> = bounds
                .iter()
                .enumerate()
                .filter(|(_, b)| intersects_frustum(**b, matrix))
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(args[0], 36);
            assert_eq!(actual, expected);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, 0, 36).unwrap();
        gpu.queue.submit([encoder.finish()]);
        let args = read_buffer(&gpu, culler.indirect_args(), 16);
        assert_eq!(bytemuck::cast_slice::<u8, u32>(&args), &[36, 0, 0, 0]);
    }
}
