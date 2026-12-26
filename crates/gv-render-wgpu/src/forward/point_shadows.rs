//! Forward point-light shadow atlas and per-face caster preparation.
use super::{bind, frustum_test, BoxInstance, MeshBatch, PointLight};
use crate::{shadow_atlas::LocalShadowAtlas, GpuContext, GpuError};
use gv_render::shadow_atlas::{point_shadow_matrices, LocalShadowKind, ShadowAtlas, ShadowRequest, ShadowTile};
use wgpu::*;

/// Atlas dimensions and filtering for selected clustered point lights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointShadowConfig {
    pub atlas_size: u32,
    pub tile_size: u32,
    pub depth_bias: f32,
    pub normal_bias: f32,
    pub filter_radius: u32,
}

impl Default for PointShadowConfig {
    fn default() -> Self {
        Self { atlas_size: 1024, tile_size: 128, depth_bias: 0.001, normal_bias: 0.01, filter_radius: 1 }
    }
}

struct Face {
    tile: ShadowTile,
    matrix: glam::Mat4,
    frame: Buffer,
    box_binding: BindGroup,
    mesh_binding: BindGroup,
    start: u64,
    count: u32,
    visible: Vec<bool>,
    boxes: Vec<BoxInstance>,
    dirty: bool,
    pending: bool,
}

pub(crate) struct PointShadows {
    pub(crate) config: Option<PointShadowConfig>,
    pub(crate) indices: Vec<usize>,
    atlas: LocalShadowAtlas,
    records: Buffer,
    data: Vec<u32>,
    faces: Vec<Face>,
    boxes: Buffer,
    capacity: u64,
    scratch: Vec<BoxInstance>,
    foliage_bindings: Vec<BindGroup>,
    pub(crate) dirty: bool,
}

impl PointShadows {
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.records
            .size()
            .saturating_add(self.boxes.size())
            .saturating_add(self.faces.iter().fold(0u64, |total, face| total.saturating_add(face.frame.size())))
    }

    pub(crate) fn cpu_memory_bytes(&self) -> usize {
        let bytes = |capacity: usize, stride: usize| capacity.saturating_mul(stride);
        bytes(self.indices.capacity(), std::mem::size_of::<usize>())
            .saturating_add(bytes(self.data.capacity(), std::mem::size_of::<u32>()))
            .saturating_add(bytes(self.faces.capacity(), std::mem::size_of::<Face>()))
            .saturating_add(bytes(self.scratch.capacity(), std::mem::size_of::<BoxInstance>()))
            .saturating_add(bytes(self.foliage_bindings.capacity(), std::mem::size_of::<BindGroup>()))
            .saturating_add(self.faces.iter().fold(0usize, |total, face| {
                total
                    .saturating_add(bytes(face.visible.capacity(), std::mem::size_of::<bool>()))
                    .saturating_add(bytes(face.boxes.capacity(), std::mem::size_of::<BoxInstance>()))
            }))
    }

    pub(crate) fn shadow_texture_bytes(&self) -> u64 {
        self.atlas.allocated_bytes()
    }

    pub(crate) fn new(
        gpu: &GpuContext,
        config: Option<PointShadowConfig>,
        indices: &[usize],
        lights: &[PointLight],
        shadow: &RenderPipeline,
        mesh: &RenderPipeline,
    ) -> Result<Self, GpuError> {
        if indices.len() > 8
            || indices.iter().any(|&i| i >= lights.len())
            || indices.iter().enumerate().any(|(index, light)| indices[..index].contains(light))
            || (config.is_none() && !indices.is_empty())
        {
            return Err(GpuError::Frame("invalid point shadow light selection"));
        }
        let buffer = |label, size, usage| {
            gpu.device.create_buffer(&BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let size = config.map_or(2, |c| c.atlas_size);
        if let Some(c) = config {
            if c.atlas_size > gpu.device.limits().max_texture_dimension_2d
                || !c.depth_bias.is_finite()
                || !(0. ..=0.1).contains(&c.depth_bias)
                || !c.normal_bias.is_finite()
                || !(0. ..=1.).contains(&c.normal_bias)
                || c.filter_radius > 3
            {
                return Err(GpuError::Frame("invalid point shadow settings"));
            }
        }
        let mut faces = Vec::new();
        let face_capacity = indices.len().checked_mul(6).ok_or(GpuError::Frame("too many point shadow faces"))?;
        faces.try_reserve_exact(face_capacity).map_err(|_| GpuError::Frame("point shadow face allocation failed"))?;
        let record_words =
            indices.len().max(1).checked_mul(124).ok_or(GpuError::Frame("point shadow record size overflow"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(record_words).map_err(|_| GpuError::Frame("point shadow record allocation failed"))?;
        data.resize(record_words, 0u32);
        if let Some(c) = config {
            let mut allocator = ShadowAtlas::new(c.atlas_size, c.tile_size, 2)
                .map_err(|_| GpuError::Frame("invalid point shadow atlas"))?;
            let request = ShadowRequest { light_id: 0, kind: LocalShadowKind::Point, tile_size: c.tile_size };
            let mut requests = [request; 8];
            for (slot, &index) in indices.iter().enumerate() {
                requests[slot].light_id = index as u64;
            }
            allocator
                .reconcile(&requests[..indices.len()])
                .map_err(|_| GpuError::Frame("point shadow atlas is full"))?;
            for (slot, &index) in indices.iter().enumerate() {
                let light = lights[index];
                let matrices = point_shadow_matrices(light.position, (light.radius * 0.01).max(0.0001), light.radius)
                    .map_err(|_| GpuError::Frame("invalid point shadow projection"))?;
                let tiles = allocator.tiles(index as u64).ok_or(GpuError::Frame("missing point shadow tile"))?;
                let base = slot * 124;
                for (face_index, (&matrix, &tile)) in matrices.iter().zip(tiles).enumerate() {
                    let offset = base + face_index * 20;
                    data[offset..offset + 16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
                    data[offset + 16..offset + 20].copy_from_slice(&tile.interior());
                    let frame = buffer("point shadow frame", 448, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                    gpu.queue.write_buffer(&frame, 128, bytemuck::cast_slice(&matrix.to_cols_array()));
                    let box_binding = bind(&gpu.device, 0, shadow, frame.as_entire_binding())?;
                    let mesh_binding = bind(&gpu.device, 0, mesh, frame.as_entire_binding())?;
                    faces.push(Face {
                        tile,
                        matrix,
                        frame,
                        box_binding,
                        mesh_binding,
                        start: 0,
                        count: 0,
                        visible: Vec::new(),
                        boxes: Vec::new(),
                        dirty: false,
                        pending: false,
                    });
                }
                data[base + 120..base + 124].copy_from_slice(&[
                    c.depth_bias.to_bits(),
                    (c.filter_radius as f32).to_bits(),
                    c.normal_bias.to_bits(),
                    1f32.to_bits(),
                ]);
            }
        }
        let atlas = LocalShadowAtlas::new(gpu, size)?;
        let records =
            buffer("point shadow records", (data.len() * 4) as u64, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&records, 0, bytemuck::cast_slice(&data));
        let capacity = std::mem::size_of::<BoxInstance>() as u64;
        let boxes = buffer("point shadow boxes", capacity, BufferUsages::VERTEX | BufferUsages::COPY_DST);
        Ok(Self {
            config,
            indices: indices.to_vec(),
            atlas,
            records,
            data,
            faces,
            boxes,
            capacity,
            scratch: Vec::new(),
            foliage_bindings: Vec::new(),
            dirty: true,
        })
    }

    pub(crate) fn scene_entries(&self) -> [BindGroupEntry<'_>; 2] {
        [
            BindGroupEntry { binding: 9, resource: BindingResource::TextureView(self.atlas.view()) },
            BindGroupEntry { binding: 10, resource: self.records.as_entire_binding() },
        ]
    }

    pub(crate) fn rebind(
        &mut self,
        gpu: &GpuContext,
        shadow: &RenderPipeline,
        mesh: &RenderPipeline,
    ) -> Result<(), GpuError> {
        for face in &mut self.faces {
            face.box_binding = bind(&gpu.device, 0, shadow, face.frame.as_entire_binding())?;
            face.mesh_binding = bind(&gpu.device, 0, mesh, face.frame.as_entire_binding())?;
        }
        Ok(())
    }

    pub(super) fn update_lights(
        &mut self,
        gpu: &GpuContext,
        previous: &[PointLight],
        lights: &[PointLight],
    ) -> Result<(), GpuError> {
        if self.config.is_none() {
            return Ok(());
        }
        // Point shadow selection is capped at eight lights. Keep the validated
        // matrix updates on the stack so moving lights do not allocate per frame.
        let mut matrices = [(0usize, [glam::Mat4::IDENTITY; 6]); 8];
        let mut matrix_count = 0;
        for (slot, &index) in self.indices.iter().enumerate() {
            let light = lights[index];
            if light.position != previous[index].position || light.radius != previous[index].radius {
                let projections =
                    point_shadow_matrices(light.position, (light.radius * 0.01).max(0.0001), light.radius)
                        .map_err(|_| GpuError::Frame("invalid point shadow projection"))?;
                matrices[matrix_count] = (slot, projections);
                matrix_count += 1;
            }
        }
        let mut first_changed_slot = usize::MAX;
        let mut last_changed_slot = 0;
        for &(slot, projections) in &matrices[..matrix_count] {
            for (side, matrix) in projections.into_iter().enumerate() {
                let face = &mut self.faces[slot * 6 + side];
                face.matrix = matrix;
                face.dirty = true;
                gpu.queue.write_buffer(&face.frame, 128, bytemuck::cast_slice(&matrix.to_cols_array()));
                let offset = slot * 124 + side * 20;
                self.data[offset..offset + 16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
            }
            first_changed_slot = first_changed_slot.min(slot);
            last_changed_slot = last_changed_slot.max(slot);
        }
        if matrix_count != 0 {
            let start = first_changed_slot * 124;
            let end = (last_changed_slot + 1) * 124;
            gpu.queue.write_buffer(&self.records, (start * 4) as u64, bytemuck::cast_slice(&self.data[start..end]));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn dirty_face_count(&self) -> usize {
        self.faces.iter().filter(|f| self.dirty || f.dirty).count()
    }

    pub(super) fn prepare(
        &mut self,
        gpu: &GpuContext,
        instances: &[BoxInstance],
        bounds: &[(glam::Vec3, glam::Vec3)],
        mesh: Option<&MeshBatch>,
    ) -> Result<(), GpuError> {
        if self.faces.is_empty() || (!self.dirty && !self.faces.iter().any(|f| f.dirty)) {
            return Ok(());
        }
        self.scratch.clear();
        let stride = std::mem::size_of::<BoxInstance>() as u64;
        for face in &mut self.faces {
            if self.dirty || face.dirty {
                let visible = frustum_test(face.matrix);
                face.boxes.clear();
                for (instance, bound) in instances.iter().zip(bounds) {
                    if visible(*bound) {
                        if face.boxes.len() == face.boxes.capacity() {
                            face.boxes
                                .try_reserve(64)
                                .map_err(|_| GpuError::Frame("point shadow caster allocation failed"))?;
                        }
                        face.boxes.push(*instance);
                    }
                }
                face.visible.clear();
                if let Some(batch) = mesh {
                    face.visible
                        .try_reserve(batch.draws.len())
                        .map_err(|_| GpuError::Frame("point shadow visibility allocation failed"))?;
                    face.visible.extend(batch.draws.iter().map(|d| visible(d.bounds)));
                }
            }
            face.start = u64::try_from(self.scratch.len())
                .ok()
                .and_then(|count| count.checked_mul(stride))
                .ok_or(GpuError::Frame("point shadow caster offset overflow"))?;
            self.scratch
                .try_reserve(face.boxes.len())
                .map_err(|_| GpuError::Frame("point shadow caster allocation failed"))?;
            self.scratch.extend_from_slice(&face.boxes);
            face.count =
                u32::try_from(face.boxes.len()).map_err(|_| GpuError::Frame("too many point shadow casters"))?;
        }
        let bytes = u64::try_from(self.scratch.len())
            .ok()
            .and_then(|count| count.checked_mul(stride))
            .ok_or(GpuError::Frame("point shadow caster buffer size overflow"))?;
        if bytes > self.capacity {
            let max_buffer_size = gpu.device.limits().max_buffer_size;
            let capacity = bytes
                .checked_next_power_of_two()
                .filter(|capacity| *capacity <= max_buffer_size)
                .ok_or(GpuError::Frame("point shadow caster buffer exceeds device limit"))?;
            self.boxes = gpu.device.create_buffer(&BufferDescriptor {
                label: Some("point shadow boxes"),
                size: capacity,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = capacity;
        }
        if bytes > 0 {
            gpu.queue.write_buffer(&self.boxes, 0, bytemuck::cast_slice(&self.scratch));
        }
        for face in &mut self.faces {
            if self.dirty || face.dirty {
                face.dirty = false;
                face.pending = true;
            }
        }
        self.dirty = false;
        Ok(())
    }

    pub(super) fn encode(
        &mut self,
        encoder: &mut CommandEncoder,
        shadow: &RenderPipeline,
        mesh: &RenderPipeline,
        batch: Option<&MeshBatch>,
        indexed: Option<&BindGroup>,
        foliage: (&GpuContext, &[&crate::instanced_mesh::InstancedMesh]),
    ) -> Result<(), GpuError> {
        let (gpu, foliage) = foliage;
        for (face_index, face) in self.faces.iter().enumerate() {
            if !face.pending {
                continue;
            }
            self.foliage_bindings.clear();
            self.foliage_bindings.extend(foliage.iter().map(|mesh| {
                mesh.shadow_binding_for(gpu, crate::instanced_mesh::ShadowBindingSlot::Point(face_index), face.matrix)
            }));
            let mut pass = self.atlas.begin_tile(encoder, face.tile)?;
            pass.set_pipeline(shadow);
            pass.set_bind_group(0, &face.box_binding, &[]);
            if face.count > 0 {
                let end = face.start + u64::from(face.count) * std::mem::size_of::<BoxInstance>() as u64;
                pass.set_vertex_buffer(0, self.boxes.slice(face.start..end));
                pass.draw(0..36, 0..face.count);
            }
            if let Some(batch) = batch {
                pass.set_pipeline(mesh);
                pass.set_bind_group(0, &face.mesh_binding, &[]);
                if let Some(depth) = indexed {
                    pass.set_bind_group(3, depth, &[]);
                }
                pass.set_vertex_buffer(0, batch.vertices.slice(..));
                pass.set_index_buffer(batch.indices.slice(..), IndexFormat::Uint32);
                for (draw, visible) in batch.draws.iter().zip(&face.visible) {
                    if *visible && !draw.transparent {
                        pass.set_bind_group(2, &draw.shadow, &[]);
                        pass.draw_indexed(draw.indices.clone(), 0, draw.material_id..draw.material_id + 1);
                    }
                }
            }
            for (mesh, binding) in foliage.iter().zip(&self.foliage_bindings) {
                mesh.draw_shadow_with_binding(&mut pass, binding);
            }
        }
        self.foliage_bindings.clear();
        Ok(())
    }

    pub(crate) fn submitted(&mut self) {
        for face in &mut self.faces {
            face.pending = false;
        }
    }
}
