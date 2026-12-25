//! GPU storage and uploads for the CPU light-cluster reference.
use crate::{GpuContext, GpuError, PointLight};
use gv_render::{
    light_clusters::{ClusterConfig, ClusterLight, ClusterWorkspace, LightClusters},
    Camera,
};
use wgpu::*;

/// Smallest contiguous light-record range requiring a GPU upload.
fn changed_light_range<T: PartialEq>(previous: &[T], next: &[T]) -> Option<std::ops::Range<usize>> {
    debug_assert_eq!(previous.len(), next.len());
    let first = previous.iter().zip(next).position(|(a, b)| a != b)?;
    let last = previous.iter().zip(next).rposition(|(a, b)| a != b)?;
    Some(first..last + 1)
}

fn pack_lights(lights: &[PointLight], shadow_indices: &[usize], records: &mut Vec<[f32; 8]>) -> Result<(), GpuError> {
    records
        .try_reserve(lights.len().saturating_sub(records.len()))
        .map_err(|_| GpuError::Frame("cluster light record allocation failed"))?;
    records.clear();
    records.extend(
        lights.iter().map(|l| {
            [l.position.x, l.position.y, l.position.z, l.radius, l.radiance.x, l.radiance.y, l.radiance.z, 0.]
        }),
    );
    for (slot, &index) in shadow_indices.iter().enumerate() {
        if let Some(record) = records.get_mut(index) {
            record[7] = (slot + 1) as f32;
        }
    }
    Ok(())
}

pub(crate) struct ClusteredLights {
    config: Option<ClusterConfig>,
    lights: Vec<PointLight>,
    records: Vec<[f32; 8]>,
    record_scratch: Vec<[f32; 8]>,
    bounds: Vec<ClusterLight>,
    params: Buffer,
    light_buffer: Buffer,
    offsets: Buffer,
    indices: Buffer,
    camera_key: Option<(glam::Mat4, glam::Mat4)>,
    grid: LightClusters,
    workspace: ClusterWorkspace,
}

impl ClusteredLights {
    pub(crate) fn foliage_entries(&self) -> [BindGroupEntry<'_>; 4] {
        [
            BindGroupEntry { binding: 17, resource: self.params.as_entire_binding() },
            BindGroupEntry { binding: 2, resource: self.light_buffer.as_entire_binding() },
            BindGroupEntry { binding: 3, resource: self.offsets.as_entire_binding() },
            BindGroupEntry { binding: 4, resource: self.indices.as_entire_binding() },
        ]
    }
    pub(crate) fn new(
        gpu: &GpuContext,
        config: Option<ClusterConfig>,
        lights: Vec<PointLight>,
    ) -> Result<Self, GpuError> {
        let (clusters, links, light_count) = if let Some(c) = config {
            let grid = LightClusters::build(c, glam::Mat4::IDENTITY, glam::Mat4::IDENTITY, &[])
                .map_err(|_| GpuError::Frame("invalid cluster configuration"))?;
            (grid.offsets.len(), c.max_links.max(1), lights.len().max(1))
        } else {
            (2, 1, 1)
        };
        let limits = gpu.device.limits();
        let sizes = [clusters.checked_mul(4), links.checked_mul(4), light_count.checked_mul(32)];
        if sizes.iter().any(|s| {
            s.is_none_or(|v| v as u64 > limits.max_storage_buffer_binding_size || v as u64 > limits.max_buffer_size)
        }) {
            return Err(GpuError::Frame("cluster buffers exceed device limits"));
        }
        let buffer = |label, size| {
            gpu.device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("cluster parameters"),
            size: 96,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_buffer = buffer("cluster lights", light_count as u64 * 32);
        let mut records = Vec::new();
        pack_lights(&lights, &[], &mut records)?;
        if !records.is_empty() {
            gpu.queue.write_buffer(&light_buffer, 0, bytemuck::cast_slice(&records));
        }
        let mut bounds = Vec::new();
        bounds.try_reserve_exact(lights.len()).map_err(|_| GpuError::Frame("cluster bounds allocation failed"))?;
        bounds.extend(lights.iter().map(|l| ClusterLight { position: l.position, radius: l.radius }));
        let mut record_scratch = Vec::new();
        record_scratch
            .try_reserve_exact(lights.len())
            .map_err(|_| GpuError::Frame("cluster light record allocation failed"))?;
        Ok(Self {
            config,
            lights,
            records,
            record_scratch,
            bounds,
            params,
            light_buffer,
            offsets: buffer("cluster offsets", clusters as u64 * 4),
            indices: buffer("cluster indices", links as u64 * 4),
            camera_key: None,
            grid: LightClusters::default(),
            workspace: ClusterWorkspace::default(),
        })
    }

    pub(crate) fn bind(
        &self,
        gpu: &GpuContext,
        pipeline: &RenderPipeline,
        sun: &TextureView,
        receiver: &crate::shadow_cascades::CascadeReceiver,
        local: (
            &crate::forward::ForwardSpotShadow,
            &crate::forward::PointShadows,
            &crate::environment::EnvironmentLighting,
        ),
    ) -> BindGroup {
        let (spot, points, environment) = local;
        let [depth, params] = receiver.scene_entries();
        let [spot_depth, spot_params] = spot.scene_entries();
        let [point_depth, point_params] = points.scene_entries();
        let [cube, sampler, brdf, env_params, local_cubes, local_params] = environment.scene_entries();
        gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("mesh lighting"),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(sun) },
                BindGroupEntry { binding: 1, resource: self.params.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: self.light_buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: self.offsets.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: self.indices.as_entire_binding() },
                depth,
                params,
                spot_depth,
                spot_params,
                point_depth,
                point_params,
                cube,
                sampler,
                brdf,
                env_params,
                local_cubes,
                local_params,
            ],
        })
    }

    pub(crate) fn config(&self) -> Option<ClusterConfig> {
        self.config
    }
    pub(crate) fn lights(&self) -> &[PointLight] {
        &self.lights
    }

    pub(crate) fn memory_usage_bytes(&self) -> (u64, u64) {
        let gpu = self
            .params
            .size()
            .saturating_add(self.light_buffer.size())
            .saturating_add(self.offsets.size())
            .saturating_add(self.indices.size());
        let cpu = (self.lights.capacity() as u64)
            .saturating_mul(std::mem::size_of::<PointLight>() as u64)
            .saturating_add((self.records.capacity() as u64).saturating_mul(std::mem::size_of::<[f32; 8]>() as u64))
            .saturating_add(
                (self.record_scratch.capacity() as u64).saturating_mul(std::mem::size_of::<[f32; 8]>() as u64),
            )
            .saturating_add((self.bounds.capacity() as u64).saturating_mul(std::mem::size_of::<ClusterLight>() as u64))
            .saturating_add(self.grid.capacity_bytes())
            .saturating_add(self.workspace.capacity_bytes());
        (gpu, cpu)
    }

    pub(crate) fn update_lights(
        &mut self,
        gpu: &GpuContext,
        lights: &[PointLight],
        slots: &[usize],
    ) -> Result<(), GpuError> {
        if lights.len() != self.lights.len() {
            return Err(GpuError::Frame("cluster light count changed"));
        }
        let bounds_changed = self
            .bounds
            .iter()
            .zip(lights)
            .any(|(bound, light)| bound.position != light.position || bound.radius != light.radius);
        self.upload_records(gpu, Some(lights), slots)?;
        for (bound, light) in self.bounds.iter_mut().zip(lights) {
            *bound = ClusterLight { position: light.position, radius: light.radius };
        }
        self.lights.copy_from_slice(lights);
        // Radiance and shadow slot changes do not alter cluster membership.
        if bounds_changed {
            self.camera_key = None;
        }
        Ok(())
    }

    fn upload_records(
        &mut self,
        gpu: &GpuContext,
        lights: Option<&[PointLight]>,
        slots: &[usize],
    ) -> Result<(), GpuError> {
        pack_lights(lights.unwrap_or(&self.lights), slots, &mut self.record_scratch)?;
        if let Some(range) = changed_light_range(&self.records, &self.record_scratch) {
            gpu.queue.write_buffer(
                &self.light_buffer,
                range.start as u64 * 32,
                bytemuck::cast_slice(&self.record_scratch[range]),
            );
        }
        std::mem::swap(&mut self.records, &mut self.record_scratch);
        Ok(())
    }

    pub(crate) fn set_shadow_slots(&mut self, gpu: &GpuContext, indices: &[usize]) -> Result<(), GpuError> {
        self.upload_records(gpu, None, indices)
    }

    pub(crate) fn update(&mut self, gpu: &GpuContext, camera: Camera) -> Result<(), GpuError> {
        if self.config.is_none() || self.camera_key == Some((camera.view, camera.projection)) {
            return Ok(());
        }
        let mut params = [0u32; 24];
        if let Some(config) = self.config {
            self.grid
                .rebuild(config, camera.view, camera.projection, &self.bounds, &mut self.workspace)
                .map_err(|_| GpuError::Frame("cluster assignment failed or link budget exceeded"))?;
            let grid = &self.grid;
            params[..16].copy_from_slice(&camera.view.to_cols_array().map(f32::to_bits));
            params[16..20].copy_from_slice(&[
                grid.dimensions[0],
                grid.dimensions[1],
                grid.dimensions[2],
                config.tile_size,
            ]);
            params[20..24].copy_from_slice(&[
                config.near.to_bits(),
                config.far.to_bits(),
                (config.far / config.near).ln().recip().to_bits(),
                1f32.to_bits(),
            ]);
            gpu.queue.write_buffer(&self.offsets, 0, bytemuck::cast_slice(&grid.offsets));
            if !grid.light_indices.is_empty() {
                gpu.queue.write_buffer(&self.indices, 0, bytemuck::cast_slice(&grid.light_indices));
            }
        }
        gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        self.camera_key = Some((camera.view, camera.projection));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_slot_changes_only_touch_affected_records() {
        let light = PointLight { position: glam::Vec3::ZERO, radiance: glam::Vec3::ONE, radius: 3. };
        let lights = [light; 5];
        let mut old = Vec::new();
        let mut new = Vec::new();
        pack_lights(&lights, &[1, 3], &mut old).unwrap();
        pack_lights(&lights, &[1, 4], &mut new).unwrap();
        assert_eq!(old[1][7], 1.);
        assert_eq!(new[4][7], 2.);
        assert_eq!(changed_light_range(&old, &new), Some(3..5));
        let pointer = old.as_ptr();
        pack_lights(&lights, &[1, 4], &mut old).unwrap();
        assert_eq!(old.as_ptr(), pointer);
        assert_eq!(changed_light_range(&new, &old), None);
    }

    #[test]
    fn uploads_only_the_changed_record_span() {
        let light = PointLight { position: glam::Vec3::ZERO, radiance: glam::Vec3::ONE, radius: 3. };
        let previous = [light; 5];
        let mut next = previous;
        assert_eq!(changed_light_range(&previous, &next), None);
        next[1].radiance *= 2.;
        next[3].position = glam::Vec3::X;
        assert_eq!(changed_light_range(&previous, &next), Some(1..4));
    }
}
