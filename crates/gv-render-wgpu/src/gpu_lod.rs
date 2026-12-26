//! Two-level distance LOD selection with persistent hysteresis.
use crate::gpu_culling::GpuFrustumCuller;
use glam::Vec3;
use wgpu::*;

/// Projection parameters for estimating the vertical pixel radius.
#[derive(Clone, Copy)]
pub struct LodScreenProjection {
    pub view_projection: glam::Mat4,
    /// Half the viewport height in pixels.
    pub pixel_scale: f32,
}

pub struct GpuLodSelector {
    capacity: u32,
    params: Buffer,
    indices: Buffer,
    args: Buffer,
    _previous: Buffer,
    bind: BindGroup,
    pipeline: ComputePipeline,
}

impl GpuLodSelector {
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.params
            .size()
            .saturating_add(self.indices.size())
            .saturating_add(self.args.size())
            .saturating_add(self._previous.size())
    }

    pub fn new(device: &Device, candidates: &GpuFrustumCuller) -> Self {
        let capacity = candidates.capacity();
        let buffer = |label, size, usage| {
            device.create_buffer(&BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let params = buffer("LOD parameters", 112, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let indices = buffer("LOD indices", u64::from(capacity) * 8, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let args = buffer(
            "LOD indirect arguments",
            32,
            BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        let previous = buffer("LOD history", u64::from(capacity) * 4, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("LOD selection"),
            source: ShaderSource::Wgsl(include_str!("gpu_lod.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("LOD selection"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("LOD selection"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: candidates.bounds_buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: candidates.visible_indices().as_entire_binding() },
                BindGroupEntry { binding: 2, resource: candidates.indirect_args().as_entire_binding() },
                BindGroupEntry { binding: 3, resource: indices.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: args.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: previous.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: params.as_entire_binding() },
            ],
        });
        Self { capacity, params, indices, args, _previous: previous, bind, pipeline }
    }

    /// Distances below near enter LOD 0 and distances above far enter LOD 1.
    /// Submit before changing parameters or dispatching again on this selector.
    pub fn encode(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        camera: Vec3,
        near: f32,
        far: f32,
        vertices: [u32; 2],
    ) -> bool {
        self.encode_mode(queue, encoder, camera, (near, far), vertices, (false, None))
    }

    /// Emit both levels inside the transition band for complementary pixel masks.
    pub fn encode_crossfade(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        camera: Vec3,
        near: f32,
        far: f32,
        vertices: [u32; 2],
    ) -> bool {
        self.encode_mode(queue, encoder, camera, (near, far), vertices, (true, None))
    }

    /// Select by projected sphere radius in pixels. Bounds must be the conservative
    /// billboard bounds used by the forward renderer.
    pub fn encode_screen_space(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        projection: LodScreenProjection,
        thresholds: (f32, f32),
        vertices: [u32; 2],
        crossfade: bool,
    ) -> bool {
        self.encode_mode(
            queue,
            encoder,
            Vec3::ZERO,
            thresholds,
            vertices,
            (crossfade, Some((projection.view_projection, projection.pixel_scale))),
        )
    }

    fn encode_mode(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        camera: Vec3,
        thresholds: (f32, f32),
        vertices: [u32; 2],
        mode: (bool, Option<(glam::Mat4, f32)>),
    ) -> bool {
        let (crossfade, projection) = mode;
        let (near, far) = thresholds;
        if !camera.is_finite()
            || !near.is_finite()
            || !far.is_finite()
            || near < 0.
            || far <= near
            || !(far * far).is_finite()
            || projection.is_some_and(|(vp, scale)| !vp.is_finite() || !scale.is_finite() || scale <= 0.)
        {
            return false;
        }
        let mut params = [0u32; 28];
        params[..8].copy_from_slice(&[
            camera.x.to_bits(),
            camera.y.to_bits(),
            camera.z.to_bits(),
            (near * near).to_bits(),
            (far * far).to_bits(),
            self.capacity,
            u32::from(crossfade) | (u32::from(projection.is_some()) << 1),
            0,
        ]);
        if let Some((vp, scale)) = projection {
            params[8..24].copy_from_slice(&vp.to_cols_array().map(f32::to_bits));
            params[24] = scale.to_bits();
        }
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[vertices[0], 0, 0, 0, vertices[1], 0, 0, 0]));
        let mut pass =
            encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("LOD selection"), ..Default::default() });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.capacity.div_ceil(64), 1, 1);
        true
    }

    /// Near indices begin at 0, far indices begin at capacity.
    pub fn indices(&self) -> &Buffer {
        &self.indices
    }
    /// Draw arguments for LOD 0 and 1 are at byte offsets 0 and 16.
    pub fn indirect_args(&self) -> &Buffer {
        &self.args
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Clear history when instance indices are reassigned.
    pub fn reset_history(&self, encoder: &mut CommandEncoder) {
        encoder.clear_buffer(&self._previous, 0, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use std::time::Duration;

    fn read(gpu: &GpuContext, source: &Buffer, size: u64) -> Vec<u32> {
        let buffer = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &buffer, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let words = bytemuck::cast_slice::<u8, u32>(&buffer.slice(..).get_mapped_range().unwrap()).to_vec();
        buffer.unmap();
        words
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn projected_radius_accounts_for_off_axis_perspective_and_resolution() {
        let gpu = GpuContext::headless().unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 1).unwrap();
        let lod = GpuLodSelector::new(&gpu.device, &culler);
        let vp = glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1., 0.1, 100.);
        let ortho = glam::Mat4::orthographic_rh(-5., 5., -5., 5., 0.1, 100.);
        for (projection, center, half_height, expected) in [
            (vp, Vec3::new(0., 0., -5.), 100., (0, 1)),
            (vp, Vec3::new(0., 3., -5.), 100., (1, 0)),
            (vp, Vec3::new(0., 3., -5.), 50., (0, 1)),
            (ortho, Vec3::new(0., 0., -5.), 100., (0, 1)),
            (ortho, Vec3::new(0., 3., -5.), 120., (1, 0)),
        ] {
            let extent = Vec3::splat(0.5 * std::f32::consts::SQRT_2);
            culler.upload_bounds(&gpu.queue, &[(center - extent, center + extent)]).unwrap();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, projection, 1, 1).unwrap();
            assert!(lod.encode_screen_space(
                &gpu.queue,
                &mut encoder,
                LodScreenProjection { view_projection: projection, pixel_scale: half_height },
                (10.5, 11.2),
                [36, 6],
                false
            ));
            gpu.queue.submit([encoder.finish()]);
            let args = read(&gpu, lod.indirect_args(), 32);
            assert_eq!((args[1], args[5]), expected, "center {center:?}, half height {half_height}");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn screen_space_uses_pixel_radius_and_keeps_near_plane_bounds() {
        let gpu = GpuContext::headless().unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 1).unwrap();
        let lod = GpuLodSelector::new(&gpu.device, &culler);
        let select = |center: Vec3, scale: f32| {
            // The forward renderer supplies billboard bounds with sqrt(2) radius.
            let extent = Vec3::splat(0.1 * std::f32::consts::SQRT_2);
            culler.upload_bounds(&gpu.queue, &[(center - extent, center + extent)]).unwrap();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, glam::Mat4::IDENTITY, 1, 1).unwrap();
            assert!(lod.encode_screen_space(
                &gpu.queue,
                &mut encoder,
                LodScreenProjection { view_projection: glam::Mat4::IDENTITY, pixel_scale: scale },
                (0.5, 2.),
                [36, 6],
                true
            ));
            gpu.queue.submit([encoder.finish()]);
            let args = read(&gpu, lod.indirect_args(), 32);
            (args[1], args[5])
        };
        let center = Vec3::new(0., 0., 0.5);
        assert_eq!(select(center, 2.), (0, 1));
        assert_eq!(select(center, 10.), (1, 1));
        assert_eq!(select(center, 30.), (1, 0));
        assert_eq!(select(Vec3::new(0., 0., 0.05), 2.), (1, 0));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn crossfade_emits_both_levels_only_inside_band() {
        let gpu = GpuContext::headless().unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 1).unwrap();
        let center = Vec3::new(0., 0., 0.5);
        culler.upload_bounds(&gpu.queue, &[(center - Vec3::splat(0.01), center + Vec3::splat(0.01))]).unwrap();
        let lod = GpuLodSelector::new(&gpu.device, &culler);
        for (distance, expected) in [(0.1, (1, 0)), (0.4, (1, 1)), (0.6, (0, 1)), (0.4, (1, 1)), (0.2, (1, 0))] {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, glam::Mat4::IDENTITY, 1, 1).unwrap();
            assert!(lod.encode_crossfade(&gpu.queue, &mut encoder, center + Vec3::X * distance, 0.2, 0.6, [36, 6]));
            gpu.queue.submit([encoder.finish()]);
            let args = read(&gpu, lod.indirect_args(), 32);
            assert_eq!((args[1], args[5]), expected, "distance {distance}");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn camera_sweep_retains_each_lod_inside_hysteresis_band() {
        let gpu = GpuContext::headless().unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 1).unwrap();
        let center = Vec3::new(0., 0., 0.5);
        culler.upload_bounds(&gpu.queue, &[(center - Vec3::splat(0.01), center + Vec3::splat(0.01))]).unwrap();
        let lod = GpuLodSelector::new(&gpu.device, &culler);
        for (distance, expected) in [(0., 0), (0.4, 0), (0.8, 1), (0.4, 1), (0.1, 0)] {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, glam::Mat4::IDENTITY, 1, 1).unwrap();
            assert!(lod.encode(&gpu.queue, &mut encoder, center + Vec3::X * distance, 0.2, 0.6, [36, 6]));
            gpu.queue.submit([encoder.finish()]);
            let args = read(&gpu, lod.indirect_args(), 32);
            assert_eq!((args[1], args[5]), if expected == 0 { (1, 0) } else { (0, 1) }, "distance {distance}");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn lod_hysteresis_and_indirect_counts() {
        let gpu = GpuContext::headless().unwrap();
        let culler = GpuFrustumCuller::new(&gpu.device, 3).unwrap();
        let bounds: Vec<_> = [0., 0.5, 0.9]
            .into_iter()
            .map(|x| {
                let center = Vec3::new(x, 0., 0.5);
                (center - Vec3::splat(0.01), center + Vec3::splat(0.01))
            })
            .collect();
        culler.upload_bounds(&gpu.queue, &bounds).unwrap();
        let lod = GpuLodSelector::new(&gpu.device, &culler);
        for (camera_x, near_count, far_count) in [(0., 2, 1), (1., 2, 1), (0.5, 2, 1)] {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, glam::Mat4::IDENTITY, 3, 3).unwrap();
            assert!(lod.encode(&gpu.queue, &mut encoder, Vec3::new(camera_x, 0., 0.5), 0.2, 0.6, [36, 6]));
            gpu.queue.submit([encoder.finish()]);
            let args = read(&gpu, lod.indirect_args(), 32);
            assert_eq!(args, [36, near_count, 0, 0, 6, far_count, 0, 0]);
        }
        let indices = read(&gpu, lod.indices(), 24);
        assert_eq!(indices[3], 0);
        let mut near = indices[..2].to_vec();
        near.sort_unstable();
        assert_eq!(near, [1, 2]);
        assert!(!lod.encode(
            &gpu.queue,
            &mut gpu.device.create_command_encoder(&Default::default()),
            Vec3::ZERO,
            1.,
            0.5,
            [3, 3]
        ));
    }
}
