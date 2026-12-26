//! Conservative occlusion filtering of frustum candidates against a depth pyramid level.
use crate::depth_pyramid::DepthPyramid;
use crate::gpu_culling::GpuFrustumCuller;
use glam::Mat4;
use wgpu::*;

pub struct OcclusionFilter {
    capacity: u32,
    params: Buffer,
    visible: Buffer,
    args: Buffer,
    bind: BindGroup,
    pipeline: ComputePipeline,
    source_size: [u32; 2],
    scale: u32,
}

impl OcclusionFilter {
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.params.size().saturating_add(self.visible.size()).saturating_add(self.args.size())
    }

    /// The level must correspond to the same view and frame as the projection used in dispatch.
    pub fn new(
        device: &Device,
        candidates: &GpuFrustumCuller,
        pyramid: &DepthPyramid,
        level_index: usize,
    ) -> Option<Self> {
        let level = pyramid.level(level_index)?.1;
        let scale = 1u32.checked_shl(u32::try_from(level_index).ok()?.checked_add(1)?)?;
        let capacity = candidates.capacity();
        let buffer = |label, size, usage| {
            device.create_buffer(&BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let params = buffer("occlusion parameters", 80, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let visible = buffer(
            "occlusion visible indices",
            u64::from(capacity) * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let args = buffer(
            "occlusion indirect arguments",
            16,
            BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("occlusion filter"),
            source: ShaderSource::Wgsl(include_str!("occlusion.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("occlusion filter"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("occlusion filter"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: candidates.bounds_buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: candidates.visible_indices().as_entire_binding() },
                BindGroupEntry { binding: 2, resource: candidates.indirect_args().as_entire_binding() },
                BindGroupEntry { binding: 3, resource: visible.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: args.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: params.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: BindingResource::TextureView(level) },
            ],
        });
        Some(Self { capacity, params, visible, args, bind, pipeline, source_size: pyramid.source_size(), scale })
    }

    /// Encode after frustum dispatch and pyramid generation, then submit before reusing the filter.
    pub fn encode(&self, queue: &Queue, encoder: &mut CommandEncoder, matrix: Mat4, vertices: u32) {
        let matrix = if matrix.is_finite() { matrix } else { Mat4::ZERO };
        let mut params = [0u32; 20];
        params[..16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
        params[16] = 0.0001f32.to_bits();
        params[17] = self.source_size[0];
        params[18] = self.source_size[1];
        params[19] = self.scale;
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[vertices, 0, 0, 0]));
        let mut pass = encoder
            .begin_compute_pass(&ComputePassDescriptor { label: Some("occlusion filter"), ..Default::default() });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.capacity.div_ceil(64), 1, 1);
    }

    pub fn visible_indices(&self) -> &Buffer {
        &self.visible
    }
    pub fn indirect_args(&self) -> &Buffer {
        &self.args
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use glam::Vec3;
    use std::time::Duration;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn filters_only_fully_occluded_bounds() {
        let gpu = GpuContext::headless().unwrap();
        let depth = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 9, height: 7, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = depth.create_view(&Default::default());
        let pyramid = DepthPyramid::new(&gpu.device, &view, 9, 7).unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 3).unwrap();
        culler
            .upload_bounds(
                &gpu.queue,
                &[
                    (Vec3::new(-0.1, -0.1, 0.1), Vec3::new(0.1, 0.1, 0.2)),
                    (Vec3::new(-0.1, -0.1, 0.8), Vec3::new(0.1, 0.1, 0.9)),
                    (Vec3::splat(f32::NAN), Vec3::ZERO),
                ],
            )
            .unwrap();
        let filter = OcclusionFilter::new(&gpu.device, &culler, &pyramid, 0).unwrap();
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 24,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(0.3), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, 3, 3).unwrap();
        pyramid.encode(&mut encoder);
        filter.encode(&gpu.queue, &mut encoder, Mat4::IDENTITY, 3);
        encoder.copy_buffer_to_buffer(filter.indirect_args(), 0, &read, 0, 16);
        encoder.copy_buffer_to_buffer(filter.visible_indices(), 0, &read, 16, 8);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let words = bytemuck::cast_slice::<u8, u32>(&bytes);
        assert_eq!(&words[..4], &[3, 2, 0, 0]);
        let mut indices = words[4..6].to_vec();
        indices.sort_unstable();
        assert_eq!(indices, [0, 2]);
    }
}
