//! Build forward-renderer terrain draws from balanced LOD tiles.
use crate::{ForwardRenderer, GpuError, MeshDraw, MeshTexture, MeshVertex};
use glam::DVec3;
use gv_terrain::quadtree::{self, LodConfig, Tile};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

#[derive(Clone, Copy)]
pub struct TerrainMaterial {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

#[derive(Clone, Copy)]
pub struct TerrainBuildOptions {
    pub config: LodConfig,
    pub resolution: u32,
    pub skirt_depth: f64,
    pub origin: DVec3,
    pub normal_step: f64,
    /// World meters covered by one repetition of the base-color texture.
    pub uv_meters: f64,
}

impl TerrainBuildOptions {
    fn valid(self) -> bool {
        (2..=257).contains(&self.resolution)
            && self.origin.is_finite()
            && self.skirt_depth.is_finite()
            && self.skirt_depth >= 0.
            && self.normal_step.is_finite()
            && self.normal_step > 0.
            && self.uv_meters.is_finite()
            && self.uv_meters > 0.
    }
}

#[derive(Clone, Default)]
pub struct TerrainBatch {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub tiles: Vec<(Tile, Range<u32>)>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TerrainCacheStats {
    pub hits: usize,
    pub generated: usize,
    pub evicted: usize,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TerrainUploadStats {
    pub spans: usize,
    pub vertices: usize,
    pub bytes: usize,
}

/// Cache sampled tile meshes across camera movement. Invalidate after world edits.
pub struct TerrainMeshCache {
    options: TerrainBuildOptions,
    capacity: usize,
    frame: u64,
    tiles: HashMap<Tile, (TerrainBatch, u64, u8)>,
    generated_scratch: HashMap<Tile, TerrainBatch>,
    edge_index_scratch: HashSet<Tile>,
    edge_masks_scratch: HashMap<Tile, u8>,
    active_scratch: HashSet<Tile>,
    eviction_scratch: Vec<(u64, Tile)>,
}

impl TerrainMeshCache {
    pub fn new(options: TerrainBuildOptions, capacity: usize) -> Option<Self> {
        if !options.valid() {
            return None;
        }
        let n = u64::from(options.resolution);
        let vertices = n * n + 4 * n;
        let indices = 6 * (n - 1) * (n - 1) + 24 * (n - 1);
        (capacity > 0
            && capacity <= options.config.max_leaves
            && (capacity as u64).checked_mul(vertices)? <= 2_000_000
            && (capacity as u64).checked_mul(indices)? <= 6_000_000)
            .then_some(Self {
                options,
                capacity,
                frame: 0,
                tiles: HashMap::new(),
                generated_scratch: HashMap::new(),
                edge_index_scratch: HashSet::new(),
                edge_masks_scratch: HashMap::new(),
                active_scratch: HashSet::new(),
                eviction_scratch: Vec::new(),
            })
    }

    /// Remove tiles whose height or normal samples may overlap an edit.
    pub fn invalidate(&mut self, min_xz: [f64; 2], max_xz: [f64; 2]) -> bool {
        if (0..2).any(|i| !min_xz[i].is_finite() || !max_xz[i].is_finite() || min_xz[i] > max_xz[i]) {
            return false;
        }
        let config = self.options.config;
        let padding = self.options.normal_step;
        self.tiles.retain(|tile, _| {
            let size = config.size / f64::from(1u32 << tile.level);
            let lo = [config.origin_xz[0] + f64::from(tile.x) * size, config.origin_xz[1] + f64::from(tile.z) * size];
            !(0..2).all(|i| lo[i] <= max_xz[i] + padding && lo[i] + size >= min_xz[i] - padding)
        });
        true
    }

    pub fn clear(&mut self) {
        self.tiles.clear();
    }

    /// Change the local frame and discard meshes built in the previous frame.
    /// Returns false for a non-finite origin. The caller must replace the GPU batch.
    pub fn set_origin(&mut self, origin: DVec3) -> bool {
        if !origin.is_finite() {
            return false;
        }
        if self.options.origin != origin {
            self.options.origin = origin;
            self.clear();
        }
        true
    }

    /// Heap capacity of cached vertex, index and draw-range arrays.
    /// Hash map storage, allocator overhead and GPU buffers are excluded.
    pub fn array_capacity_bytes(&self) -> usize {
        self.tiles.values().fold(0usize, |total, (batch, _, _)| total.saturating_add(Self::batch_bytes(batch)))
    }

    /// Estimate retained capacity for generated-tile lookup and cache eviction
    /// scratch. Hash-table control bytes and allocator overhead are excluded.
    pub fn scratch_capacity_bytes(&self) -> usize {
        self.generated_scratch
            .capacity()
            .saturating_mul(std::mem::size_of::<(Tile, TerrainBatch)>())
            .saturating_add(self.edge_index_scratch.capacity().saturating_mul(std::mem::size_of::<Tile>()))
            .saturating_add(self.edge_masks_scratch.capacity().saturating_mul(std::mem::size_of::<(Tile, u8)>()))
            .saturating_add(self.active_scratch.capacity().saturating_mul(std::mem::size_of::<Tile>()))
            .saturating_add(self.eviction_scratch.capacity().saturating_mul(std::mem::size_of::<(u64, Tile)>()))
    }

    fn batch_bytes(batch: &TerrainBatch) -> usize {
        batch.capacity_bytes()
    }

    /// Evict least recently used inactive tiles until the array budget is met.
    /// Active tiles remain cached even if they alone exceed the budget.
    pub fn trim_inactive_to_bytes(&mut self, active: &[Tile], budget: usize) -> usize {
        let mut bytes = self.array_capacity_bytes();
        if bytes <= budget {
            return 0;
        }
        self.active_scratch.clear();
        if self.active_scratch.try_reserve(active.len()).is_err() {
            return 0;
        }
        self.active_scratch.extend(active.iter().copied());
        let inactive_count = self.tiles.keys().filter(|tile| !self.active_scratch.contains(tile)).count();
        let mut candidates = std::mem::take(&mut self.eviction_scratch);
        candidates.clear();
        if candidates.try_reserve_exact(inactive_count).is_err() {
            self.eviction_scratch = candidates;
            return 0;
        }
        candidates.extend(
            self.tiles
                .iter()
                .filter(|(tile, _)| !self.active_scratch.contains(tile))
                .map(|(&tile, (_, frame, _))| (*frame, tile)),
        );
        candidates.sort_unstable_by_key(|(frame, tile)| (*frame, tile.level, tile.z, tile.x));
        let mut evicted = 0;
        for &(_, tile) in &candidates {
            if bytes <= budget {
                break;
            }
            if let Some((batch, _, _)) = self.tiles.remove(&tile) {
                bytes = bytes.saturating_sub(Self::batch_bytes(&batch));
                evicted += 1;
            }
        }
        self.eviction_scratch = candidates;
        evicted
    }

    /// Reuse cached samples and assemble the currently selected draw ranges.
    /// The caller must invalidate when height or material callbacks change.
    pub fn update(
        &mut self,
        selected: &[Tile],
        height: impl Fn(f64, f64) -> f64,
        material: impl Fn(DVec3, DVec3) -> TerrainMaterial,
    ) -> Option<(TerrainBatch, TerrainCacheStats)> {
        let mut output = TerrainBatch { vertices: Vec::new(), indices: Vec::new(), tiles: Vec::new() };
        let stats = self.update_into(&mut output, selected, height, material)?;
        Some((output, stats))
    }

    /// Rebuild the selected draw batch in caller-owned storage, retaining its
    /// vertex, index and tile-range capacities across camera updates. On failure,
    /// the output is cleared but keeps its allocated capacity.
    pub fn update_into(
        &mut self,
        output: &mut TerrainBatch,
        selected: &[Tile],
        height: impl Fn(f64, f64) -> f64,
        material: impl Fn(DVec3, DVec3) -> TerrainMaterial,
    ) -> Option<TerrainCacheStats> {
        output.vertices.clear();
        output.indices.clear();
        output.tiles.clear();
        self.generated_scratch.clear();
        let result = self.update_inner(output, selected, height, material);
        self.generated_scratch.clear();
        if result.is_none() {
            output.vertices.clear();
            output.indices.clear();
            output.tiles.clear();
        }
        result
    }

    fn update_inner(
        &mut self,
        result: &mut TerrainBatch,
        selected: &[Tile],
        height: impl Fn(f64, f64) -> f64,
        material: impl Fn(DVec3, DVec3) -> TerrainMaterial,
    ) -> Option<TerrainCacheStats> {
        if selected.len() > self.capacity {
            return None;
        }
        self.active_scratch.clear();
        self.active_scratch.try_reserve(selected.len()).ok()?;
        self.active_scratch.extend(selected.iter().copied());
        if self.active_scratch.len() != selected.len() || self.active_scratch.len() > self.capacity {
            return None;
        }
        quadtree::coarse_edges_into(
            selected,
            self.options.config.max_level,
            &mut self.edge_index_scratch,
            &mut self.edge_masks_scratch,
        )?;
        let frame = self.frame.saturating_add(1);
        let mut stats = TerrainCacheStats::default();
        self.generated_scratch.try_reserve(selected.len()).ok()?;
        let samples = usize::try_from(self.options.resolution).ok()?;
        let quads = samples.checked_sub(1)?;
        let vertices_per_tile = samples.checked_mul(samples)?.checked_add(4usize.checked_mul(samples)?)?;
        let indices_per_tile =
            6usize.checked_mul(quads.checked_mul(quads)?)?.checked_add(24usize.checked_mul(quads)?)?;
        let vertex_capacity = selected.len().checked_mul(vertices_per_tile)?;
        let index_capacity = selected.len().checked_mul(indices_per_tile)?;
        if vertex_capacity > 2_000_000 || index_capacity > 6_000_000 {
            return None;
        }
        result.vertices.try_reserve(vertex_capacity).ok()?;
        result.indices.try_reserve(index_capacity).ok()?;
        result.tiles.try_reserve(selected.len()).ok()?;
        for &tile in selected {
            let mask = *self.edge_masks_scratch.get(&tile)?;
            let batch = if let Some((batch, _, _)) = self.tiles.get(&tile).filter(|(_, _, m)| *m == mask) {
                stats.hits += 1;
                batch
            } else {
                let batch = TerrainBatch::build_masked(self.options, &[(tile, mask)], &height, &material)?;
                self.generated_scratch.insert(tile, batch);
                stats.generated += 1;
                self.generated_scratch.get(&tile)?
            };
            if result.vertices.len().checked_add(batch.vertices.len())? > 2_000_000
                || result.indices.len().checked_add(batch.indices.len())? > 6_000_000
            {
                return None;
            }
            let base = result.vertices.len() as u32;
            let start = result.indices.len() as u32;
            result.vertices.extend_from_slice(&batch.vertices);
            result.indices.extend(batch.indices.iter().map(|i| i + base));
            result.tiles.push((tile, start..result.indices.len() as u32));
        }
        let total = self
            .tiles
            .len()
            .checked_add(self.generated_scratch.keys().filter(|tile| !self.tiles.contains_key(tile)).count())?;
        self.tiles.try_reserve(self.generated_scratch.len()).ok()?;
        if total > self.capacity {
            self.eviction_scratch.clear();
            let inactive_count = self.tiles.keys().filter(|tile| !self.active_scratch.contains(tile)).count();
            self.eviction_scratch.try_reserve_exact(inactive_count).ok()?;
            self.eviction_scratch.extend(
                self.tiles
                    .iter()
                    .filter(|(tile, _)| !self.active_scratch.contains(tile))
                    .map(|(&tile, (_, last, _))| (*last, tile)),
            );
            self.eviction_scratch.sort_unstable_by_key(|(last, tile)| (*last, tile.level, tile.z, tile.x));
            for &(_, tile) in self.eviction_scratch.iter().take(total - self.capacity) {
                self.tiles.remove(&tile);
                stats.evicted += 1;
            }
        }
        self.frame = frame;
        self.tiles.extend(self.generated_scratch.drain().map(|(tile, batch)| {
            let mask = self.edge_masks_scratch[&tile];
            (tile, (batch, frame, mask))
        }));
        for tile in selected {
            if let Some((_, last, _)) = self.tiles.get_mut(tile) {
                *last = frame;
            }
        }
        Some(stats)
    }
}

impl TerrainBatch {
    /// Heap capacity of the batch's vertex, index and per-tile draw-range arrays.
    /// Allocator overhead is excluded.
    pub fn capacity_bytes(&self) -> usize {
        self.vertices
            .capacity()
            .saturating_mul(std::mem::size_of::<MeshVertex>())
            .saturating_add(self.indices.capacity().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(self.tiles.capacity().saturating_mul(std::mem::size_of::<(Tile, Range<u32>)>()))
    }

    /// Map world XZ into normalized virtual-texture coordinates.
    /// `origin` is the floating origin used when building this batch.
    pub fn set_virtual_uv(&mut self, origin: DVec3, min: glam::DVec2, max: glam::DVec2) -> Result<(), GpuError> {
        let extent = max - min;
        if !origin.is_finite()
            || !min.is_finite()
            || !max.is_finite()
            || !extent.is_finite()
            || extent.min_element() <= 0.
        {
            return Err(GpuError::Frame("invalid virtual terrain bounds"));
        }
        let offset = glam::DVec2::new(origin.x, origin.z) - min;
        for vertex in &self.vertices {
            let uv = (offset + glam::DVec2::new(f64::from(vertex.position[0]), f64::from(vertex.position[2]))) / extent;
            if !uv.is_finite() || !uv.as_vec2().is_finite() {
                return Err(GpuError::Frame("invalid virtual terrain coordinates"));
            }
        }
        for vertex in &mut self.vertices {
            let uv = (offset + glam::DVec2::new(f64::from(vertex.position[0]), f64::from(vertex.position[2]))) / extent;
            vertex.uv = uv.as_vec2().to_array();
        }
        Ok(())
    }
    /// Return changed vertex spans, or None when a full topology upload is needed.
    pub fn changed_vertex_spans(&self, previous: &Self) -> Option<Vec<Range<usize>>> {
        self.changed_vertex_spans_with_gap(previous, 32)
    }

    /// Merge changed ranges separated by at most `max_gap` unchanged vertices.
    pub fn changed_vertex_spans_with_gap(&self, previous: &Self, max_gap: usize) -> Option<Vec<Range<usize>>> {
        if self.vertices.len() != previous.vertices.len()
            || self.indices != previous.indices
            || self.tiles != previous.tiles
        {
            return None;
        }
        let mut spans: Vec<Range<usize>> = Vec::new();
        for (index, (new, old)) in self.vertices.iter().zip(&previous.vertices).enumerate() {
            if bytemuck::bytes_of(new) == bytemuck::bytes_of(old) {
                continue;
            }
            // Include short gaps to avoid a separate GPU submission per vertex.
            if let Some(last) = spans.last_mut().filter(|r| index <= r.end.saturating_add(max_gap)) {
                last.end = index + 1;
            } else {
                spans.try_reserve(1).ok()?;
                spans.push(index..index + 1);
            }
        }
        Some(spans)
    }

    /// Update changed vertex spans when the index and draw topology is unchanged.
    /// The previous batch must be the one currently uploaded to the renderer.
    pub fn update_vertices_from(&self, previous: &Self, renderer: &mut ForwardRenderer) -> Result<bool, GpuError> {
        Ok(self.update_vertices_with_stats(previous, renderer)?.is_some())
    }

    /// Return upload volume, or None when the caller must replace the topology.
    pub fn update_vertices_with_stats(
        &self,
        previous: &Self,
        renderer: &mut ForwardRenderer,
    ) -> Result<Option<TerrainUploadStats>, GpuError> {
        self.update_vertices_with_gap(previous, renderer, 32)
    }

    /// Upload changed vertices with a configurable maximum gap between spans.
    pub fn update_vertices_with_gap(
        &self,
        previous: &Self,
        renderer: &mut ForwardRenderer,
        max_gap: usize,
    ) -> Result<Option<TerrainUploadStats>, GpuError> {
        let Some(spans) = self.changed_vertex_spans_with_gap(previous, max_gap) else { return Ok(None) };
        let vertices = spans
            .iter()
            .try_fold(0usize, |total, range| total.checked_add(range.len()))
            .ok_or(GpuError::Frame("terrain upload size overflow"))?;
        let bytes = vertices
            .checked_mul(std::mem::size_of::<MeshVertex>())
            .ok_or(GpuError::Frame("terrain upload size overflow"))?;
        let stats = TerrainUploadStats { spans: spans.len(), vertices, bytes };
        let mut updates = Vec::new();
        updates.try_reserve_exact(spans.len()).map_err(|_| GpuError::Frame("terrain upload allocation failed"))?;
        updates.extend(spans.into_iter().map(|span| (span.start, &self.vertices[span])));
        renderer.update_mesh_vertex_ranges(&updates)?;
        Ok(Some(stats))
    }

    /// Sample all selected tiles in a common floating origin. The normal step
    /// is shared across LODs so neighboring tiles shade consistently.
    pub fn build(
        options: TerrainBuildOptions,
        tiles: &[Tile],
        height: impl Fn(f64, f64) -> f64,
        material: impl Fn(DVec3, DVec3) -> TerrainMaterial,
    ) -> Option<Self> {
        let masks = quadtree::coarse_edges(tiles, options.config.max_level)?;
        let mut selected = Vec::new();
        selected.try_reserve_exact(tiles.len()).ok()?;
        selected.extend(tiles.iter().map(|&tile| (tile, masks[&tile])));
        Self::build_masked(options, &selected, height, material)
    }

    fn build_masked(
        options: TerrainBuildOptions,
        tiles: &[(Tile, u8)],
        height: impl Fn(f64, f64) -> f64,
        material: impl Fn(DVec3, DVec3) -> TerrainMaterial,
    ) -> Option<Self> {
        let TerrainBuildOptions { config, resolution, skirt_depth, origin, normal_step, uv_meters } = options;
        if !options.valid() || tiles.len() > config.max_leaves {
            return None;
        }
        let mut batch = Self { vertices: Vec::new(), indices: Vec::new(), tiles: Vec::new() };
        for &(tile, mask) in tiles {
            let mesh = quadtree::tile_mesh_stitched(config, tile, resolution, skirt_depth, origin, mask, &height)?;
            if batch.vertices.len().checked_add(mesh.positions.len())? > 2_000_000
                || batch.indices.len().checked_add(mesh.indices.len())? > 6_000_000
            {
                return None;
            }
            batch.vertices.try_reserve_exact(mesh.positions.len()).ok()?;
            batch.indices.try_reserve_exact(mesh.indices.len()).ok()?;
            batch.tiles.try_reserve(1).ok()?;
            let base = batch.vertices.len() as u32;
            for position in mesh.positions {
                let world = DVec3::from_array(position.map(f64::from)) + origin;
                let x = world.x;
                let z = world.z;
                let dx = (height(x + normal_step, z) - height(x - normal_step, z)) / (2. * normal_step);
                let dz = (height(x, z + normal_step) - height(x, z - normal_step)) / (2. * normal_step);
                let normal = DVec3::new(-dx, 1., -dz).try_normalize()?;
                let m = material(world, normal);
                if m.color.iter().any(|v| !v.is_finite() || *v < 0.)
                    || !m.metallic.is_finite()
                    || !m.roughness.is_finite()
                    || !(0. ..=1.).contains(&m.metallic)
                    || !(0. ..=1.).contains(&m.roughness)
                {
                    return None;
                }
                let uv = [
                    ((f64::from(position[0]) + origin.x.rem_euclid(uv_meters)) / uv_meters) as f32,
                    ((f64::from(position[2]) + origin.z.rem_euclid(uv_meters)) / uv_meters) as f32,
                ];
                if uv.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                batch.vertices.push(MeshVertex {
                    position,
                    normal: normal.as_vec3().to_array(),
                    material: [m.color[0], m.color[1], m.color[2], 0.],
                    uv,
                    alpha: [1., 0.],
                    pbr: [m.metallic, m.roughness],
                    ..bytemuck::Zeroable::zeroed()
                });
            }
            let start = batch.indices.len() as u32;
            batch.indices.extend(mesh.indices.into_iter().map(|i| i + base));
            batch.tiles.push((tile, start..batch.indices.len() as u32));
        }
        Some(batch)
    }

    /// Replace the renderer's mesh batch with individually culled terrain draws.
    pub fn upload(&self, renderer: &mut ForwardRenderer) -> Result<(), GpuError> {
        self.upload_with_texture(renderer, None)
    }

    pub fn upload_with_texture(
        &self,
        renderer: &mut ForwardRenderer,
        texture: Option<&MeshTexture>,
    ) -> Result<(), GpuError> {
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(self.tiles.len())
            .map_err(|_| GpuError::Frame("unable to allocate terrain draw list"))?;
        draws.extend(self.tiles.iter().map(|(_, indices)| MeshDraw {
            indices: indices.clone(),
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: texture.cloned(),
            metallic_roughness: None,
            emissive: None,
            normal_map: None,
            ambient_occlusion: None,
        }));
        renderer.upload_mesh_draws(&self.vertices, &self.indices, draws)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn virtual_material_forward_and_shadow_bindings() {
        use crate::{virtual_texture::VirtualTexture, GpuContext};
        use glam::{Mat4, Vec3};
        use gv_render::{Camera, RenderBackend, RenderGraph};
        use wgpu::*;
        let gpu = GpuContext::headless().unwrap();
        let image = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = image.create_view(&Default::default());
        let texture = VirtualTexture::new(&gpu, 2, 2, 1, &[255, 0, 0, 255]).unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        renderer.set_virtual_material(Some(texture)).unwrap();
        let vertices = [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0., 0.5, 0.5]].map(|position| MeshVertex {
            position,
            normal: [0., 0., 1.],
            material: [1., 1., 1., 0.],
            alpha: [1., 0.],
            pbr: [0., 0.9],
            ..bytemuck::Zeroable::zeroed()
        });
        renderer.upload_mesh(&vertices, &[0, 1, 2]).unwrap();
        let capture = |renderer: &mut ForwardRenderer| {
            let mut frame = renderer.frame(&view);
            frame
                .begin_frame(Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::Z * 3. })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let read = renderer.gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 256,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = renderer.gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                image.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
                },
                Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            );
            renderer.gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            renderer
                .gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(30)) })
                .unwrap();
            rx.recv_timeout(std::time::Duration::from_secs(30)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let pixel: [u8; 4] = bytes[32 * 256 + 32 * 4..][..4].try_into().unwrap();
            drop(bytes);
            read.unmap();
            pixel
        };
        let pixel = capture(&mut renderer);
        assert!(pixel[0] > pixel[2].saturating_add(10), "virtual red must reach the forward output: {pixel:?}");
        let page = gv_terrain::virtual_texture::Page { mip: 0, x: 0, y: 0 };
        let cache = renderer.virtual_material_mut().unwrap();
        cache.begin_frame();
        cache.feedback(page, 1);
        assert_eq!(cache.reserve(1), vec![page]);
        assert!(renderer.finish_virtual_page(page, Some(&[0, 0, 255, 255])).unwrap());
        assert_eq!(renderer.virtual_material_mut().unwrap().stats().resident, 2);
        let pixel = capture(&mut renderer);
        assert!(pixel[2] > pixel[0].saturating_add(10), "resident blue must reach the forward output: {pixel:?}");
        assert!(renderer.virtual_material_mut().unwrap().stats().requested > 0, "forward feedback must be read back");
        let next = gv_terrain::virtual_texture::Page { mip: 0, x: 1, y: 1 };
        renderer.virtual_material_mut().unwrap().begin_frame();
        renderer.virtual_material_mut().unwrap().feedback(next, 1000);
        assert!(renderer.stream_virtual_pages(1, |_| Some(vec![1])).is_err());
        assert_eq!(renderer.virtual_material_mut().unwrap().stats().pending, 0);
        assert_eq!(renderer.stream_virtual_pages(1, |_| Some(vec![0, 255, 0, 255])).unwrap(), 1);
    }
    #[test]
    fn virtual_uv_uses_floating_origin_and_rejects_invalid_bounds() {
        let mut batch = TerrainBatch {
            vertices: vec![MeshVertex { position: [2., 0., 4.], ..bytemuck::Zeroable::zeroed() }],
            indices: vec![],
            tiles: vec![],
        };
        let origin = DVec3::new(1_000_000_000., 0., -1_000_000_000.);
        let min = glam::DVec2::new(origin.x, origin.z);
        batch.set_virtual_uv(origin, min, min + glam::DVec2::splat(8.)).unwrap();
        assert_eq!(batch.vertices[0].uv, [0.25, 0.5]);
        assert!(batch.set_virtual_uv(origin, min, min).is_err());
        assert_eq!(batch.vertices[0].uv, [0.25, 0.5]);
        batch.vertices.push(MeshVertex {
            position: [f32::MAX, 0., 0.],
            uv: [0.75, 0.25],
            ..bytemuck::Zeroable::zeroed()
        });
        assert!(batch.set_virtual_uv(DVec3::ZERO, glam::DVec2::ZERO, glam::DVec2::splat(0.01)).is_err());
        assert_eq!(batch.vertices[0].uv, [0.25, 0.5]);
        assert_eq!(batch.vertices[1].uv, [0.75, 0.25]);
    }

    #[test]
    fn changed_spans_merge_nearby_vertices_and_reject_topology_changes() {
        let vertex: MeshVertex = bytemuck::Zeroable::zeroed();
        let previous = TerrainBatch { vertices: vec![vertex; 100], indices: vec![0, 1, 2], tiles: vec![] };
        let mut next =
            TerrainBatch { vertices: previous.vertices.clone(), indices: previous.indices.clone(), tiles: vec![] };
        assert_eq!(next.changed_vertex_spans(&previous), Some(vec![]));
        for i in [0, 4, 90] {
            next.vertices[i].position[0] = 1.;
        }
        assert_eq!(next.changed_vertex_spans(&previous), Some(vec![0..5, 90..91]));
        assert_eq!(next.changed_vertex_spans_with_gap(&previous, 0), Some(vec![0..1, 4..5, 90..91]));
        let merged = next.changed_vertex_spans_with_gap(&previous, usize::MAX).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0], 0..91);
        next.indices[0] = 3;
        assert!(next.changed_vertex_spans(&previous).is_none());
    }
    use glam::Vec3;
    use gv_terrain::quadtree::LodConfig;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn terrain_upload_changes_forward_pixels() {
        use crate::GpuContext;
        use glam::Mat4;
        use gv_render::{Camera, RenderBackend, RenderGraph};
        use wgpu::*;
        let gpu = GpuContext::headless().unwrap();
        let size = Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
        let image = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = image.create_view(&Default::default());
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
        let config = LodConfig { origin_xz: [0., 0.], ..config() };
        let tiles = quadtree::select(config, DVec3::new(32., 45., 65.)).unwrap();
        let mut previous: Option<TerrainBatch> = None;
        let mut capture = |renderer: &mut ForwardRenderer, color| {
            let batch = TerrainBatch::build(
                TerrainBuildOptions {
                    config,
                    resolution: 9,
                    skirt_depth: 2.,
                    origin: DVec3::ZERO,
                    normal_step: 0.5,
                    uv_meters: 8.,
                },
                &tiles,
                |x, z| (x * 0.1).sin() + (z * 0.1).cos(),
                |_, _| TerrainMaterial { color, metallic: 0., roughness: 0.9 },
            )
            .unwrap();
            if let Some(old) = &previous {
                assert!(batch.update_vertices_from(old, renderer).unwrap());
            } else {
                batch.upload(renderer).unwrap();
            }
            previous = Some(batch);
            let eye = glam::Vec3::new(32., 45., 65.);
            let mut frame = renderer.frame(&view);
            frame
                .begin_frame(Camera {
                    view: Mat4::look_at_rh(eye, glam::Vec3::new(32., 0., 32.), glam::Vec3::Y),
                    projection: Mat4::perspective_rh(0.9, 1., 0.1, 200.),
                    position: eye,
                })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let gpu = &renderer.gpu;
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 256,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                image.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
                },
                size,
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                tx.send(r).unwrap();
            });
            gpu.device
                .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(30)) })
                .unwrap();
            rx.recv().unwrap().unwrap();
            let data = read.slice(..).get_mapped_range().unwrap();
            let pixel: [u8; 3] = data[32 * 256 + 32 * 4..][..3].try_into().unwrap();
            drop(data);
            read.unmap();
            pixel
        };
        let green = capture(&mut renderer, [0.05, 0.8, 0.05]);
        let red = capture(&mut renderer, [0.8, 0.05, 0.05]);
        assert!(
            green[1].saturating_sub(red[1]) > 10 && red[0].saturating_sub(green[0]) > 10,
            "green {green:?}, red {red:?}"
        );
    }

    fn config() -> LodConfig {
        LodConfig {
            origin_xz: [1_000_000., -1_000_000.],
            size: 64.,
            min_height: -10.,
            max_height: 10.,
            max_level: 2,
            error_ratio: 0.01,
            viewport_height: 1080,
            vertical_fov: 1.,
            pixel_error: 4.,
            max_leaves: 16,
        }
    }

    #[test]
    fn invalid_build_options_and_unrepresentable_uvs_are_rejected() {
        let options = TerrainBuildOptions {
            config: LodConfig { origin_xz: [0., 0.], ..config() },
            resolution: 5,
            skirt_depth: 1.,
            origin: DVec3::ZERO,
            normal_step: 0.5,
            uv_meters: 8.,
        };
        assert!(TerrainMeshCache::new(TerrainBuildOptions { origin: DVec3::splat(f64::NAN), ..options }, 1).is_none());
        assert!(TerrainMeshCache::new(TerrainBuildOptions { skirt_depth: -1., ..options }, 1).is_none());
        assert!(TerrainMeshCache::new(TerrainBuildOptions { uv_meters: 0., ..options }, 1).is_none());
        let tiny = TerrainBuildOptions { uv_meters: 1e-300, ..options };
        let tiles = [Tile { level: 0, x: 0, z: 0 }];
        assert!(TerrainBatch::build(
            tiny,
            &tiles,
            |_, _| 0.,
            |_, _| TerrainMaterial { color: [1.; 3], metallic: 0., roughness: 1. }
        )
        .is_none());
    }

    #[test]
    fn cache_rebuilds_in_new_origin_without_losing_texture_phase() {
        let options = TerrainBuildOptions {
            config: LodConfig { origin_xz: [0., 0.], ..config() },
            resolution: 5,
            skirt_depth: 1.,
            origin: DVec3::ZERO,
            normal_step: 0.5,
            uv_meters: 8.,
        };
        let mut cache = TerrainMeshCache::new(options, 1).unwrap();
        let tiles = [Tile { level: 0, x: 0, z: 0 }];
        let material = |_, _| TerrainMaterial { color: [0.2, 0.3, 0.1], metallic: 0., roughness: 1. };
        let (before, _) = cache.update(&tiles, |_, _| 2., material).unwrap();
        assert!(!cache.set_origin(DVec3::splat(f64::NAN)));
        assert!(cache.set_origin(DVec3::ZERO));
        assert_eq!(cache.update(&tiles, |_, _| 2., material).unwrap().1.hits, 1);
        assert!(cache.set_origin(DVec3::new(8., 1., 0.)));
        let (after, stats) = cache.update(&tiles, |_, _| 2., material).unwrap();
        assert_eq!(stats.generated, 1);
        let a = before.vertices[0];
        let b = after.vertices[0];
        assert_eq!(Vec3::from_array(a.position) - Vec3::from_array(b.position), Vec3::new(8., 1., 0.));
        assert!((a.uv[0] - b.uv[0] - 1.).abs() < 1e-5);
    }

    #[test]
    fn cache_reuses_tiles_and_invalidates_shared_edges() {
        let config = LodConfig { origin_xz: [0., 0.], ..config() };
        let options = TerrainBuildOptions {
            config,
            resolution: 5,
            skirt_depth: 1.,
            origin: DVec3::ZERO,
            normal_step: 0.5,
            uv_meters: 8.,
        };
        let mut cache = TerrainMeshCache::new(options, 2).unwrap();
        let tiles = [Tile { level: 1, x: 0, z: 0 }, Tile { level: 1, x: 1, z: 0 }];
        let material = |_, _| TerrainMaterial { color: [0.2, 0.3, 0.1], metallic: 0., roughness: 1. };
        assert_eq!(cache.array_capacity_bytes(), 0);
        assert_eq!(cache.update(&tiles, |_, _| 0., material).unwrap().1.generated, 2);
        let generated_capacity = cache.generated_scratch.capacity();
        assert!(cache.scratch_capacity_bytes() > 0);
        let bytes = cache.array_capacity_bytes();
        assert!(bytes > 0);
        assert_eq!(cache.update(&tiles, |_, _| panic!("unexpected sample"), material).unwrap().1.hits, 2);
        assert_eq!(cache.generated_scratch.capacity(), generated_capacity);
        assert!(cache.generated_scratch.is_empty());
        assert_eq!(cache.array_capacity_bytes(), bytes);
        assert!(cache.invalidate([32., 5.], [32., 6.]));
        assert_eq!(cache.array_capacity_bytes(), 0);
        assert_eq!(cache.update(&tiles, |_, _| 1., material).unwrap().1.generated, 2);
        assert!(cache.update(&[tiles[0], tiles[0]], |_, _| 0., material).is_none());
        assert!(cache.generated_scratch.is_empty());
        assert!(!cache.invalidate([f64::NAN, 0.], [1., 1.]));
        let third = Tile { level: 1, x: 0, z: 1 };
        let (_, stats) = cache.update(&[tiles[1], third], |_, _| 1., material).unwrap();
        assert_eq!((stats.hits, stats.generated, stats.evicted), (1, 1, 1));
        let active_capacity = cache.active_scratch.capacity();
        let eviction_capacity = cache.eviction_scratch.capacity();
        assert_eq!(cache.update(&[tiles[1], third], |_, _| panic!("unexpected sample"), material).unwrap().1.hits, 2);
        assert_eq!(cache.active_scratch.capacity(), active_capacity);
        assert_eq!(cache.eviction_scratch.capacity(), eviction_capacity);
        assert!(cache.update(&[tiles[0], tiles[1], third], |_, _| 0., material).is_none());
        assert_eq!(cache.active_scratch.capacity(), active_capacity);
    }

    #[test]
    fn update_into_reuses_output_capacity_and_clears_failed_batches() {
        let options = TerrainBuildOptions {
            config: LodConfig { origin_xz: [0., 0.], ..config() },
            resolution: 5,
            skirt_depth: 1.,
            origin: DVec3::ZERO,
            normal_step: 0.5,
            uv_meters: 8.,
        };
        let mut cache = TerrainMeshCache::new(options, 2).unwrap();
        let tiles = [Tile { level: 1, x: 0, z: 0 }, Tile { level: 1, x: 1, z: 0 }];
        let material = |_, _| TerrainMaterial { color: [0.2, 0.3, 0.1], metallic: 0., roughness: 1. };
        let mut output = TerrainBatch { vertices: Vec::new(), indices: Vec::new(), tiles: Vec::new() };
        assert_eq!(cache.update_into(&mut output, &tiles, |_, _| 0., material).unwrap().generated, 2);
        let capacities = (output.vertices.capacity(), output.indices.capacity(), output.tiles.capacity());
        let capacity_bytes = output.capacity_bytes();
        assert!(capacity_bytes > 0);
        assert_eq!(cache.update_into(&mut output, &tiles, |_, _| 0., material).unwrap().hits, 2);
        assert_eq!((output.vertices.capacity(), output.indices.capacity(), output.tiles.capacity()), capacities);
        assert_eq!(output.capacity_bytes(), capacity_bytes);
        assert!(cache.update_into(&mut output, &[tiles[0], tiles[0]], |_, _| 0., material).is_none());
        assert!(output.vertices.is_empty());
        assert!(output.indices.is_empty());
        assert!(output.tiles.is_empty());
        assert_eq!((output.vertices.capacity(), output.indices.capacity(), output.tiles.capacity()), capacities);
    }

    #[test]
    fn cache_rebuilds_when_neighbor_lod_changes() {
        let options = TerrainBuildOptions {
            config: LodConfig { origin_xz: [0., 0.], ..config() },
            resolution: 5,
            skirt_depth: 1.,
            origin: DVec3::ZERO,
            normal_step: 0.5,
            uv_meters: 8.,
        };
        let mut cache = TerrainMeshCache::new(options, 2).unwrap();
        let fine = Tile { level: 2, x: 2, z: 0 };
        let coarse = Tile { level: 1, x: 0, z: 0 };
        let material = |_, _| TerrainMaterial { color: [0.2, 0.3, 0.1], metallic: 0., roughness: 1. };
        let height = |_: f64, z: f64| z * z * 0.01;
        assert_eq!(cache.update(&[fine], height, material).unwrap().1.generated, 1);
        assert_eq!(cache.update(&[fine, coarse], height, material).unwrap().1.generated, 2);
        assert_eq!(cache.update(&[fine, coarse], height, material).unwrap().1.hits, 2);
    }

    #[test]
    fn byte_trim_preserves_active_tiles_and_evicts_oldest_inactive() {
        let options = TerrainBuildOptions {
            config: LodConfig { origin_xz: [0., 0.], ..config() },
            resolution: 5,
            skirt_depth: 1.,
            origin: DVec3::ZERO,
            normal_step: 0.5,
            uv_meters: 8.,
        };
        let mut cache = TerrainMeshCache::new(options, 3).unwrap();
        let tiles = [Tile { level: 1, x: 0, z: 0 }, Tile { level: 1, x: 1, z: 0 }, Tile { level: 1, x: 0, z: 1 }];
        let material = |_, _| TerrainMaterial { color: [0.2, 0.3, 0.1], metallic: 0., roughness: 1. };
        cache.update(&tiles, |_, _| 0., material).unwrap();
        cache.update(&tiles[1..], |_, _| 0., material).unwrap();
        let keep_bytes = TerrainMeshCache::batch_bytes(&cache.tiles[&tiles[1]].0)
            + TerrainMeshCache::batch_bytes(&cache.tiles[&tiles[2]].0);
        assert_eq!(cache.trim_inactive_to_bytes(&tiles[1..2], keep_bytes), 1);
        let eviction_capacity = cache.eviction_scratch.capacity();
        assert!(!cache.tiles.contains_key(&tiles[0]));
        assert_eq!(cache.trim_inactive_to_bytes(&tiles[1..2], 0), 1);
        assert_eq!(cache.eviction_scratch.capacity(), eviction_capacity);
        assert!(cache.tiles.contains_key(&tiles[1]));
        assert_eq!(cache.array_capacity_bytes(), TerrainMeshCache::batch_bytes(&cache.tiles[&tiles[1]].0));
        assert_eq!(cache.trim_inactive_to_bytes(&tiles[1..2], 0), 0);
    }

    #[test]
    fn terrain_draws_share_normals_and_local_coordinates() {
        let tiles = [Tile { level: 1, x: 0, z: 0 }, Tile { level: 1, x: 1, z: 0 }];
        let origin = DVec3::new(1_000_000., 0., -1_000_000.);
        let batch = TerrainBatch::build(
            TerrainBuildOptions {
                config: config(),
                resolution: 5,
                skirt_depth: 2.,
                origin,
                normal_step: 0.5,
                uv_meters: 8.,
            },
            &tiles,
            |x, _| (x - 1_000_000.) * 0.25,
            |_, _| TerrainMaterial { color: [0.2, 0.3, 0.1], metallic: 0., roughness: 0.8 },
        )
        .unwrap();
        assert_eq!(batch.tiles.len(), 2);
        assert_eq!(batch.vertices[4].position, batch.vertices[45].position);
        assert_eq!(batch.vertices[4].normal, batch.vertices[45].normal);
        assert!(Vec3::from_array(batch.vertices[4].normal).dot(Vec3::new(-0.25, 1., 0.).normalize()) > 0.999);
        assert_eq!(batch.tiles[0].1.end, batch.tiles[1].1.start);
    }
}
