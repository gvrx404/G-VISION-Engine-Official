//! GPU-driven unlit meshlet rendering using compacted cluster indices.
use crate::{gpu_culling::GpuFrustumCuller, GpuContext};
use glam::{Mat4, Vec3};
use gv_render::meshlets::Meshlet;
use wgpu::{util::DeviceExt, *};

pub struct MeshletDraw {
    culler: GpuFrustumCuller,
    camera: Buffer,
    pipeline: RenderPipeline,
    bind: BindGroup,
    max_triangles: u32,
    vertices: Buffer,
    vertex_count: usize,
    cluster_indices: Vec<u32>,
    cluster_ranges: Vec<[u32; 2]>,
    position_scratch: Vec<[f32; 4]>,
    bounds_scratch: Vec<(Vec3, Vec3)>,
    packed_scratch: Vec<[f32; 8]>,
}

impl MeshletDraw {
    /// Prepare geometry for a render pass without a depth attachment.
    pub fn new(gpu: &GpuContext, positions: &[Vec3], clusters: &[Meshlet], format: TextureFormat) -> Option<Self> {
        Self::with_depth(gpu, positions, clusters, format, None)
    }

    /// Prepare geometry for a render pass with an optional depth attachment.
    /// When present, the format must match the render pass depth attachment.
    pub fn with_depth(
        gpu: &GpuContext,
        positions: &[Vec3],
        clusters: &[Meshlet],
        format: TextureFormat,
        depth_format: Option<TextureFormat>,
    ) -> Option<Self> {
        if depth_format.is_some_and(|format| !format.has_depth_aspect()) {
            return None;
        }
        if positions.is_empty()
            || positions.iter().any(|p| !p.is_finite())
            || clusters.is_empty()
            || clusters.len() > u32::MAX as usize
        {
            return None;
        }
        let index_count = clusters
            .iter()
            .try_fold(0usize, |count, cluster| count.checked_add(cluster.triangles.len().checked_mul(3)?))?;
        if index_count > u32::MAX as usize || positions.len() > u32::MAX as usize {
            return None;
        }
        let limits = gpu.device.limits();
        for bytes in [positions.len().checked_mul(16)?, clusters.len().checked_mul(8)?, index_count.checked_mul(4)?] {
            if bytes as u64 > limits.max_storage_buffer_binding_size || bytes as u64 > limits.max_buffer_size {
                return None;
            }
        }
        let mut metadata = Vec::<[u32; 2]>::new();
        let mut indices = Vec::<u32>::new();
        let mut bounds = Vec::new();
        metadata.try_reserve_exact(clusters.len()).ok()?;
        indices.try_reserve_exact(index_count).ok()?;
        bounds.try_reserve_exact(clusters.len()).ok()?;
        let mut max_triangles = 0;
        for cluster in clusters {
            if cluster.triangles.is_empty() || !cluster.bounds.0.is_finite() || !cluster.bounds.1.is_finite() {
                return None;
            }
            metadata.push([u32::try_from(indices.len()).ok()?, u32::try_from(cluster.triangles.len()).ok()?]);
            max_triangles = max_triangles.max(u32::try_from(cluster.triangles.len()).ok()?);
            let mut actual = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for triangle in &cluster.triangles {
                for &local in triangle {
                    let index = *cluster.vertices.get(local as usize)?;
                    let position = *positions.get(index as usize)?;
                    if !position.is_finite() {
                        return None;
                    }
                    actual.0 = actual.0.min(position);
                    actual.1 = actual.1.max(position);
                    indices.push(index);
                }
            }
            bounds.push(actual);
        }
        let vertices_per_draw = max_triangles.checked_mul(3)?;
        let culler = GpuFrustumCuller::new(&gpu.device, clusters.len() as u32).ok()?;
        culler.upload_bounds(&gpu.queue, &bounds).ok()?;
        let mut packed_positions = Vec::new();
        packed_positions.try_reserve_exact(positions.len()).ok()?;
        packed_positions.extend(positions.iter().map(|p| [p.x, p.y, p.z, 1.]));
        let upload = |label, bytes: &[u8]| {
            gpu.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            })
        };
        let vertices = upload("meshlet positions", bytemuck::cast_slice(&packed_positions));
        let cluster_buffer = upload("meshlet metadata", bytemuck::cast_slice(&metadata));
        let triangles = upload("meshlet triangles", bytemuck::cast_slice(&indices));
        let camera = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("meshlet camera"),
            size: 80,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("meshlet draw"),
            source: ShaderSource::Wgsl(include_str!("meshlet_draw.wgsl").into()),
        });
        let targets = [Some(ColorTargetState::from(format))];
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("meshlet draw"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: depth_format.map(|format| DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        let bind = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("meshlet draw"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: vertices.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: cluster_buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: triangles.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: culler.visible_indices().as_entire_binding() },
                BindGroupEntry { binding: 4, resource: camera.as_entire_binding() },
            ],
        });
        Some(Self {
            culler,
            camera,
            pipeline,
            bind,
            max_triangles: vertices_per_draw / 3,
            vertices,
            vertex_count: positions.len(),
            cluster_indices: indices,
            cluster_ranges: metadata,
            position_scratch: Vec::new(),
            bounds_scratch: Vec::new(),
            packed_scratch: Vec::new(),
        })
    }

    /// Update deformed vertex positions and conservative cluster bounds.
    /// Topology and vertex count must remain unchanged. Submit earlier draws
    /// before updating this geometry, since queue writes affect later submissions.
    pub fn update_positions(&mut self, queue: &Queue, positions: &[Vec3]) -> Option<()> {
        if positions.len() != self.vertex_count || positions.iter().any(|p| !p.is_finite()) {
            return None;
        }
        update_cluster_bounds(positions, &self.cluster_indices, &self.cluster_ranges, &mut self.bounds_scratch)?;
        self.position_scratch.try_reserve(positions.len().saturating_sub(self.position_scratch.len())).ok()?;
        self.position_scratch.clear();
        self.position_scratch.extend(positions.iter().map(|p| [p.x, p.y, p.z, 1.]));
        self.culler.upload_bounds_with_scratch(queue, &self.bounds_scratch, &mut self.packed_scratch).ok()?;
        queue.write_buffer(&self.vertices, 0, bytemuck::cast_slice(&self.position_scratch));
        Some(())
    }

    /// Submit before changing the matrix for another frame.
    pub fn prepare(&self, queue: &Queue, encoder: &mut CommandEncoder, matrix: Mat4) {
        let mut params = [0u32; 20];
        let matrix = if matrix.is_finite() { matrix } else { Mat4::ZERO };
        params[..16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
        params[16] = self.max_triangles;
        queue.write_buffer(&self.camera, 0, bytemuck::cast_slice(&params));
        self.culler
            .dispatch(queue, encoder, matrix, self.culler.capacity(), self.max_triangles * 3)
            .expect("capacity matches culler");
    }

    pub fn draw<'a>(&'a self, pass: &mut RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw_indirect(self.culler.indirect_args(), 0);
    }
}

fn update_cluster_bounds(
    positions: &[Vec3],
    indices: &[u32],
    ranges: &[[u32; 2]],
    output: &mut Vec<(Vec3, Vec3)>,
) -> Option<()> {
    output.clear();
    output.try_reserve_exact(ranges.len()).ok()?;
    // Validate the complete topology before changing the output.
    for &[start, triangles] in ranges {
        let end = (start as usize).checked_add((triangles as usize).checked_mul(3)?)?;
        let slice = indices.get(start as usize..end)?;
        if slice.is_empty() || slice.iter().any(|&i| positions.get(i as usize).is_none_or(|p| !p.is_finite())) {
            return None;
        }
    }
    for &[start, triangles] in ranges {
        let mut bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for &index in &indices[start as usize..start as usize + triangles as usize * 3] {
            let p = positions[index as usize];
            bounds.0 = bounds.0.min(p);
            bounds.1 = bounds.1.max(p);
        }
        output.push(bounds);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn depth_pipeline_accepts_deformation_and_rejects_color_depth() {
        let gpu = GpuContext::headless().unwrap();
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let clusters = gv_render::meshlets::build_meshlets(&positions, &[0, 1, 2], 3, 1).unwrap();
        assert!(MeshletDraw::with_depth(
            &gpu,
            &positions,
            &clusters,
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Rgba8Unorm)
        )
        .is_none());
        let mut draw = MeshletDraw::with_depth(
            &gpu,
            &positions,
            &clusters,
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        )
        .unwrap();
        assert!(draw.update_positions(&gpu.queue, &[Vec3::Z, Vec3::X, Vec3::Y]).is_some());
        assert!(draw.update_positions(&gpu.queue, &[]).is_none());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        draw.prepare(&gpu.queue, &mut encoder, Mat4::IDENTITY);
        gpu.queue.submit([encoder.finish()]);
    }

    #[test]
    fn deformed_bounds_follow_topology_and_reject_invalid_vertices() {
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z * 4.];
        let mut bounds = Vec::new();
        update_cluster_bounds(&positions, &[0, 1, 2, 1, 2, 3], &[[0, 1], [3, 1]], &mut bounds).unwrap();
        assert_eq!(bounds[0], (Vec3::ZERO, Vec3::new(1., 1., 0.)));
        assert_eq!(bounds[1].1, Vec3::new(1., 1., 4.));
        assert!(update_cluster_bounds(&positions, &[0, 1, 8], &[[0, 1]], &mut bounds).is_none());
        assert!(bounds.is_empty());
    }
}
