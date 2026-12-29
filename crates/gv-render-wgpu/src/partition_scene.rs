//! Upload streamed ECS mesh instances to the forward renderer's mesh batch.
use crate::{ForwardRenderer, GpuError, MeshDraw, MeshTexture, MeshVertex};
use gv_assets::mesh::{MaterialTexture, Mesh, Wrap};
use gv_ecs::{Entity, Transform, World};
use gv_jobs::{
    task::{Task, TaskError},
    JobPool,
};
use gv_world::{partition_entities::MeshAsset, partition_stream::PartitionStream, partition_terrain::PartitionTerrain};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::Arc,
};

type TerrainSource<'a> = (&'a PartitionTerrain, glam::DVec3, Option<(glam::DVec3, PartitionTerrainLod, f64)>);
type SceneInstance = (Entity, Transform, Arc<str>, bool);
const DEFAULT_INSTANCE_SCRATCH_BUDGET_BYTES: usize = 1024 * 1024;
const MAX_CACHE_EVICTION_SCRATCH_BYTES: usize = 1024 * 1024;

fn prepare_eviction_scratch<T>(scratch: &mut Vec<T>, required: usize) -> bool {
    if scratch.capacity().saturating_mul(std::mem::size_of::<T>()) > MAX_CACHE_EVICTION_SCRATCH_BYTES {
        *scratch = Vec::new();
    }
    scratch.clear();
    scratch.try_reserve_exact(required).is_ok()
}

fn bound_eviction_scratch<T>(scratch: &mut Vec<T>) {
    if scratch.capacity().saturating_mul(std::mem::size_of::<T>()) > MAX_CACHE_EVICTION_SCRATCH_BYTES {
        *scratch = Vec::new();
    }
}

fn try_copy_asset_name(name: &str) -> Result<String, GpuError> {
    let mut copy = String::new();
    copy.try_reserve_exact(name.len()).map_err(|_| GpuError::Frame("unable to allocate streamed asset name"))?;
    copy.push_str(name);
    Ok(copy)
}

#[derive(Clone, Copy)]
struct MeshRange {
    origin: glam::DVec3,
    camera: glam::DVec3,
    radius: f64,
    hysteresis: f64,
}

#[derive(Clone)]
struct SceneGeometry<'a> {
    vertices: &'a [MeshVertex],
    indices: &'a [u32],
    ranges: SceneRanges<'a>,
    cached_fingerprint: Option<u64>,
    cached_index_fingerprint: Option<u64>,
}

#[derive(Clone)]
enum SceneRanges<'a> {
    Contiguous(Cow<'a, [std::ops::Range<u32>]>),
    #[cfg(feature = "voxel-surfaces")]
    VoxelChunks(&'a [(gv_voxel::surface::LodChunk, std::ops::Range<u32>)]),
}

enum SceneRangeIter<'a> {
    Contiguous(std::slice::Iter<'a, std::ops::Range<u32>>),
    #[cfg(feature = "voxel-surfaces")]
    VoxelChunks(std::slice::Iter<'a, (gv_voxel::surface::LodChunk, std::ops::Range<u32>)>),
}

impl<'a> Iterator for SceneRangeIter<'a> {
    type Item = &'a std::ops::Range<u32>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Contiguous(ranges) => ranges.next(),
            #[cfg(feature = "voxel-surfaces")]
            Self::VoxelChunks(chunks) => chunks.next().map(|(_, range)| range),
        }
    }
}

impl SceneRanges<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Contiguous(ranges) => ranges.len(),
            #[cfg(feature = "voxel-surfaces")]
            Self::VoxelChunks(chunks) => chunks.len(),
        }
    }

    fn iter(&self) -> SceneRangeIter<'_> {
        match self {
            Self::Contiguous(ranges) => SceneRangeIter::Contiguous(ranges.iter()),
            #[cfg(feature = "voxel-surfaces")]
            Self::VoxelChunks(chunks) => SceneRangeIter::VoxelChunks(chunks.iter()),
        }
    }

    fn try_to_vec(&self) -> Result<Vec<std::ops::Range<u32>>, GpuError> {
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(self.len()).map_err(|_| GpuError::Frame("unable to allocate scene draw ranges"))?;
        ranges.extend(self.iter().cloned());
        Ok(ranges)
    }
}

impl SceneGeometry<'_> {
    fn index_fingerprint(&self) -> u64 {
        if let Some(hash) = self.cached_index_fingerprint {
            return hash;
        }
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        self.indices.hash(&mut hash);
        hash.finish()
    }

    fn fingerprint(&self) -> u64 {
        if let Some(hash) = self.cached_fingerprint {
            return hash;
        }
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        bytemuck::cast_slice::<_, u8>(self.vertices).hash(&mut hash);
        self.indices.hash(&mut hash);
        self.ranges.len().hash(&mut hash);
        for range in self.ranges.iter() {
            range.hash(&mut hash);
        }
        hash.finish()
    }
}

/// Borrowed immutable geometry with a fingerprint computed once. Recreate
/// after changing the underlying batch. The borrow prevents mutation while
/// the prepared geometry is in use.
#[derive(Clone)]
pub struct PreparedSceneGeometry<'a>(SceneGeometry<'a>);

impl<'a> PreparedSceneGeometry<'a> {
    /// Return the cached content fingerprint without scanning the geometry.
    pub fn fingerprint(&self) -> u64 {
        self.0.fingerprint()
    }

    fn borrowed_view(&self) -> SceneGeometry<'_> {
        let ranges = match &self.0.ranges {
            SceneRanges::Contiguous(ranges) => SceneRanges::Contiguous(Cow::Borrowed(ranges.as_ref())),
            #[cfg(feature = "voxel-surfaces")]
            SceneRanges::VoxelChunks(chunks) => SceneRanges::VoxelChunks(chunks),
        };
        SceneGeometry {
            vertices: self.0.vertices,
            indices: self.0.indices,
            ranges,
            cached_fingerprint: self.0.cached_fingerprint,
            cached_index_fingerprint: self.0.cached_index_fingerprint,
        }
    }

    pub fn new(vertices: &'a [MeshVertex], indices: &'a [u32], ranges: Vec<std::ops::Range<u32>>) -> Option<Self> {
        if vertices.len() > 2_000_000
            || indices.len() > 6_000_000
            || indices.iter().any(|&i| i as usize >= vertices.len())
            || vertices.iter().flat_map(|v| v.position).any(|v| !v.is_finite())
        {
            return None;
        }
        let mut cursor = 0;
        for range in &ranges {
            if range.start != cursor
                || range.end <= cursor
                || range.end as usize > indices.len()
                || !range.end.is_multiple_of(3)
            {
                return None;
            }
            cursor = range.end;
        }
        if cursor as usize != indices.len() {
            return None;
        }
        let mut geometry = SceneGeometry {
            vertices,
            indices,
            ranges: SceneRanges::Contiguous(Cow::Owned(ranges)),
            cached_fingerprint: None,
            cached_index_fingerprint: None,
        };
        geometry.cached_fingerprint = Some(geometry.fingerprint());
        geometry.cached_index_fingerprint = Some(geometry.index_fingerprint());
        Some(Self(geometry))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TerrainMeshKey {
    fingerprint: u64,
    origin: [u64; 3],
    stride: u32,
    skirt: u32,
}

struct CachedTerrainMesh {
    key: TerrainMeshKey,
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    last_used: u64,
}

fn snapshot_bytes(vertices: usize, indices: usize, draws: usize) -> Option<usize> {
    vertices
        .checked_mul(std::mem::size_of::<MeshVertex>())?
        .checked_add(indices.checked_mul(std::mem::size_of::<u32>())?)?
        .checked_add(draws.checked_mul(std::mem::size_of::<std::ops::Range<u32>>())?)
}

struct SceneBatchSnapshot {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    draws: Vec<std::ops::Range<u32>>,
}

struct GeometrySpan {
    vertices: std::ops::Range<usize>,
    indices: std::ops::Range<usize>,
    ranges: Vec<std::ops::Range<u32>>,
    fingerprint: u64,
    index_fingerprint: u64,
}

fn geometry_span_bytes(spans: &[GeometrySpan], capacity: usize) -> Option<usize> {
    spans.iter().try_fold(capacity.checked_mul(std::mem::size_of::<GeometrySpan>())?, |bytes, span| {
        bytes.checked_add(span.ranges.capacity().checked_mul(std::mem::size_of::<std::ops::Range<u32>>())?)
    })
}

fn changed_ranges(current: &[MeshVertex], previous: &[MeshVertex]) -> Option<Vec<std::ops::Range<usize>>> {
    if current.len() != previous.len() {
        return None;
    }
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    const CHUNK: usize = 64;
    for (chunk, (new, old)) in current.chunks(CHUNK).zip(previous.chunks(CHUNK)).enumerate() {
        if bytemuck::cast_slice::<_, u8>(new) == bytemuck::cast_slice::<_, u8>(old) {
            continue;
        }
        for (offset, (new, old)) in new.iter().zip(old).enumerate() {
            if bytemuck::bytes_of(new) == bytemuck::bytes_of(old) {
                continue;
            }
            let i = chunk * CHUNK + offset;
            if let Some(last) = ranges.last_mut().filter(|r| i <= r.end.saturating_add(32)) {
                last.end = i + 1;
            } else {
                ranges.try_reserve(1).ok()?;
                ranges.push(i..i + 1);
            }
        }
    }
    Some(ranges)
}

fn changed_index_ranges(current: &[u32], previous: &[u32]) -> Option<Vec<std::ops::Range<usize>>> {
    if current.len() != previous.len() || !current.len().is_multiple_of(3) {
        return None;
    }
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for (triangle, (new, old)) in current.as_chunks::<3>().0.iter().zip(previous.as_chunks::<3>().0).enumerate() {
        if new == old {
            continue;
        }
        let start = triangle * 3;
        if let Some(last) = ranges.last_mut().filter(|r| start <= r.end.saturating_add(24)) {
            last.end = start + 3;
        } else {
            ranges.try_reserve(1).ok()?;
            ranges.push(start..start + 3);
        }
    }
    Some(ranges)
}

struct CachedInstance {
    name: Arc<str>,
    transform: Transform,
    vertices: Vec<MeshVertex>,
    last_used: u64,
}

struct CachedMesh {
    mesh: Mesh,
    textures: HashMap<usize, MeshTexture>,
    gpu_texture_bytes: usize,
    last_used: u64,
}

impl CachedMesh {
    fn cpu_bytes(&self) -> usize {
        mesh_cpu_bytes(&self.mesh)
    }
}

fn mesh_cpu_bytes(mesh: &Mesh) -> usize {
    let mut bytes = mesh
        .vertices
        .capacity()
        .saturating_mul(std::mem::size_of::<gv_assets::mesh::Vertex>())
        .saturating_add(mesh.indices.capacity().saturating_mul(std::mem::size_of::<u32>()))
        .saturating_add(mesh.sections.capacity().saturating_mul(std::mem::size_of::<gv_assets::mesh::MeshSection>()));
    let mut seen = HashSet::new();
    for section in &mesh.sections {
        for source in [
            &section.base_color,
            &section.metallic_roughness,
            &section.emissive,
            &section.normal_map,
            &section.ambient_occlusion,
        ]
        .into_iter()
        .flatten()
        {
            if seen.insert(Arc::as_ptr(source) as usize) {
                bytes = bytes.saturating_add(source.rgba.capacity());
            }
        }
    }
    bytes
}

fn region_in_range(region: &gv_terrain::TerrainRegion, camera: glam::DVec3, radius: f64) -> bool {
    let span = f64::from(region.resolution.x - 1);
    let x = f64::from(region.id.0.x) * span;
    let z = f64::from(region.id.0.y) * span;
    let dx = (x - camera.x).max(0.).max(camera.x - x - span);
    let dz = (z - camera.z).max(0.).max(camera.z - z - span);
    dx.hypot(dz) <= radius
}

fn region_in_range_with_hysteresis(
    region: &gv_terrain::TerrainRegion,
    camera: glam::DVec3,
    radius: f64,
    margin: f64,
    previously_visible: bool,
) -> bool {
    let keep_radius = if previously_visible { radius * (1. + margin) } else { radius };
    region_in_range(region, camera, keep_radius)
}

// `PartitionScene::set_terrain_frustum` validates planes before storing them.
fn terrain_in_frustum_validated(
    surface: Option<gv_terrain::TerrainBounds>,
    planes: &[glam::DVec4; 6],
    skirt: f64,
) -> bool {
    let Some(mut surface) = surface else { return false };
    surface.min.y -= skirt.max(0.);
    if !surface.min.is_finite() || !surface.max.is_finite() || surface.min.cmpgt(surface.max).any() {
        return true;
    }
    debug_assert!(planes.iter().all(|plane| plane.is_finite() && plane.truncate().length_squared() > 0.));
    surface.intersects_validated_frustum(planes)
}

fn camera_requires_lod_refresh(previous: Option<glam::DVec3>, camera: glam::DVec3, distance: f64) -> bool {
    previous.is_none_or(|previous| {
        let delta = camera - previous;
        delta.length() > distance
    })
}

/// Distance-based sampling for streamed terrain regions.
#[derive(Debug, Clone, Copy)]
pub struct PartitionTerrainLod {
    /// Distance at which sampling changes from stride 1 to stride 2.
    pub first_distance: f64,
    /// Maximum power-of-two sample stride, up to 64.
    pub max_stride: u32,
    /// Vertical skirts conceal cracks between regions of different strides.
    pub skirt_depth: f32,
}

/// Terrain detail and visibility settings for a scene containing voxel draws.
#[derive(Debug, Clone, Copy)]
pub struct SceneTerrainDetail {
    pub camera: glam::DVec3,
    pub lod: PartitionTerrainLod,
    pub hysteresis: f64,
    pub radius: Option<f64>,
}

impl PartitionTerrainLod {
    fn valid(self) -> bool {
        self.first_distance.is_finite()
            && self.first_distance > 0.
            && self.max_stride.is_power_of_two()
            && self.max_stride <= 64
            && self.skirt_depth.is_finite()
            && self.skirt_depth > 0.
    }

    fn stride(
        self,
        region: &gv_terrain::TerrainRegion,
        camera: glam::DVec3,
        previous: Option<u32>,
        hysteresis: f64,
    ) -> u32 {
        let span = f64::from(region.resolution.x - 1);
        let x = f64::from(region.id.0.x) * span;
        let z = f64::from(region.id.0.y) * span;
        let dx = (x - camera.x).max(0.).max(camera.x - x - span);
        let dz = (z - camera.z).max(0.).max(camera.z - z - span);
        let distance = dx.hypot(dz);
        let span_samples = region.resolution.x - 1;
        let mut stride = previous
            .filter(|&s| s.is_power_of_two() && s <= self.max_stride && span_samples.is_multiple_of(s))
            .unwrap_or(1);
        while stride > 1 {
            let boundary = self.first_distance * f64::from(stride / 2);
            if distance >= boundary * (1. - hysteresis) {
                break;
            }
            stride /= 2;
        }
        while stride < self.max_stride && span_samples.is_multiple_of(stride * 2) {
            let boundary = self.first_distance * f64::from(stride);
            if distance < boundary * (1. + hysteresis) {
                break;
            }
            stride *= 2;
        }
        stride
    }
}

#[derive(Debug, Default)]
pub struct SceneUpdate {
    pub rebuilt: bool,
    /// The scene submitted a full batch instead of updating existing ranges.
    /// The renderer may still reuse buffer allocations and index data.
    pub full_upload: bool,
    /// Bytes submitted for a full batch, including previous positions.
    pub full_upload_bytes: usize,
    /// Vertex and index payload bytes submitted through in-place updates.
    /// Deferred previous-position writes after rendering are excluded.
    pub partial_upload_bytes: usize,
    /// Vertex ranges were written into the existing batch allocation.
    pub vertex_update: bool,
    /// Triangle indices were updated in place.
    pub index_update: bool,
    /// Streamed mesh entities omitted by an opt-in camera range.
    pub culled_instances: usize,
    /// Streamed mesh assets still waiting for background CPU decoding.
    pub pending_mesh_decodes: usize,
    /// Visible resident assets not admitted to the bounded decode pool yet.
    pub deferred_mesh_decodes: usize,
    /// Decoded mesh assets uploaded to the GPU during this sync call.
    pub mesh_uploads: usize,
    /// Estimated GPU geometry and unique material texture residency admitted per sync.
    pub mesh_upload_payload_bytes: usize,
    /// CPU payload capacity retained by decoded mesh and material caches.
    pub mesh_cache_cpu_bytes: usize,
    /// Completed decode payload bytes staged before renderer-thread uploads.
    pub decoded_mesh_staging_bytes: usize,
    pub instances: usize,
    pub rejected: Vec<String>,
}

/// Retained CPU payload capacities and selected GPU texture estimates.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PartitionSceneMemory {
    /// Optional limit for decoded mesh and material CPU payload.
    pub mesh_cache_budget_bytes: Option<usize>,
    /// Optional estimate limit for retained streamed material texture residency.
    pub mesh_cache_gpu_texture_budget_bytes: Option<usize>,
    /// Optional limit for completed decodes waiting for renderer-thread upload.
    pub decoded_mesh_staging_budget_bytes: Option<usize>,
    /// Optional estimated GPU geometry and texture residency admission limit per sync.
    pub mesh_upload_payload_budget_bytes: Option<usize>,
    /// Estimated GPU texel bytes held by the decoded mesh cache, including mip chains.
    pub cached_mesh_gpu_texture_bytes: usize,
    /// Cumulative decoded mesh entries removed by budget trimming.
    pub mesh_cache_evictions: u64,
    /// Effective transformed-instance cache limit, including its default.
    pub instance_cache_budget_bytes: usize,
    /// Cumulative transformed-instance entries removed by budget trimming.
    pub instance_cache_evictions: u64,
    /// Effective terrain geometry cache limit, including its default.
    pub terrain_cache_budget_bytes: usize,
    /// Cumulative terrain-region entries removed by budget trimming.
    pub terrain_cache_evictions: u64,
    /// Effective scene upload snapshot limit, including its default.
    pub scene_snapshot_budget_bytes: usize,
    /// Retained decoded vertices, indices, section records and material pixels.
    pub decoded_mesh_assets: usize,
    /// Completed CPU decodes waiting for renderer-thread upload.
    pub decoded_meshes_waiting_upload: usize,
    /// Retained transformed mesh vertex payload.
    pub transformed_instances: usize,
    /// Retained terrain vertex and index payload.
    pub terrain_meshes: usize,
    /// Retained scene vertex, index and draw-range snapshot payload.
    pub scene_snapshot: usize,
    /// Capacity of the retained previous scene instance list.
    pub previous_scene_instances: usize,
    /// Capacity of the reusable scene instance scratch list.
    pub scene_instance_scratch: usize,
    /// Capacity of the reusable active asset lookup set.
    pub active_asset_scratch: usize,
    /// Retained asset-name map slots and owned string storage.
    pub asset_name_cache: usize,
    /// Capacity of reusable mesh-name lists for stale, decoding and ready assets.
    pub mesh_name_scratch: usize,
    /// Retained capacity for CPU-cache LRU victim scratch records.
    pub cache_eviction_scratch: usize,
    /// Estimated retained capacity for reusable streamed-terrain LOD strides.
    pub terrain_lod_scratch: usize,
    /// Maximum capacity retained by the reusable scene instance scratch list.
    pub scene_instance_scratch_budget_bytes: usize,
    /// Saturating sum of the tracked CPU payload categories above.
    pub total_tracked_cpu_payload: usize,
}

/// Owns the forward renderer's mesh batch. Use one instance per renderer.
#[derive(Default)]
pub struct PartitionScene {
    stream_id: Option<u64>,
    hierarchy: gv_ecs::hierarchy::HierarchyCache,
    asset_names: HashMap<String, Arc<str>>,
    active_asset_scratch: HashSet<Arc<str>>,
    cache: HashMap<String, CachedMesh>,
    mesh_cache_cpu_bytes: usize,
    cached_mesh_gpu_texture_bytes: usize,
    mesh_cache_budget: Option<usize>,
    mesh_cache_gpu_texture_budget: Option<usize>,
    mesh_cache_evictions: u64,
    mesh_cache_clock: u64,
    mesh_eviction_scratch: Vec<(u64, String)>,
    decode_pool: Option<JobPool>,
    decode_tasks: HashMap<String, Task<Result<Mesh, &'static str>>>,
    decoded_meshes: HashMap<String, Mesh>,
    stale_mesh_names: Vec<String>,
    task_names_scratch: Vec<String>,
    ready_names_scratch: Vec<String>,
    decoded_mesh_staging_budget: Option<usize>,
    mesh_upload_payload_budget: Option<usize>,
    decode_task_limit: usize,
    decode_upload_budget: usize,
    synced_world_id: Option<u64>,
    synced_transform_revision: Option<u64>,
    synced_parent_revision: Option<u64>,
    synced_mesh_asset_revision: Option<u64>,
    synced_stream_residency_revision: Option<u64>,
    synced_terrain_revision: Option<u64>,
    synced_terrain_origin: Option<glam::DVec3>,
    last_sync_was_simple_unfiltered: bool,
    instance_vertices: HashMap<Entity, CachedInstance>,
    instance_bytes: usize,
    instance_budget: Option<usize>,
    instance_evictions: u64,
    instance_clock: u64,
    instance_eviction_scratch: Vec<(u64, u64, Entity)>,
    rejected: HashSet<String>,
    previous: Option<Vec<SceneInstance>>,
    terrain_key: Option<u64>,
    geometry_key: Option<u64>,
    terrain_strides: HashMap<gv_terrain::RegionId, u32>,
    terrain_strides_scratch: HashMap<gv_terrain::RegionId, u32>,
    terrain_meshes: HashMap<gv_terrain::RegionId, CachedTerrainMesh>,
    terrain_bounds: HashMap<gv_terrain::RegionId, (u64, Option<gv_terrain::TerrainBounds>)>,
    terrain_frustum: Option<[glam::DVec4; 6]>,
    terrain_bytes: usize,
    terrain_budget: Option<usize>,
    terrain_evictions: u64,
    terrain_clock: u64,
    terrain_eviction_scratch: Vec<(u64, i32, i32, gv_terrain::RegionId)>,
    lod_update_interval: Option<u32>,
    lod_tick: u64,
    last_lod_camera: Option<glam::DVec3>,
    batch_snapshot: Option<SceneBatchSnapshot>,
    instance_scratch: Vec<SceneInstance>,
    instance_scratch_budget: Option<usize>,
    geometry_spans: Vec<GeometrySpan>,
    snapshot_budget: Option<usize>,
}

fn upload_texture(renderer: &ForwardRenderer, source: &MaterialTexture) -> Result<MeshTexture, GpuError> {
    let [address_mode_u, address_mode_v] = source.wrap.map(|mode| match mode {
        Wrap::Repeat => wgpu::AddressMode::Repeat,
        Wrap::Mirror => wgpu::AddressMode::MirrorRepeat,
        Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
    });
    let filter = |linear| if linear { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
    let sampler = wgpu::SamplerDescriptor {
        address_mode_u,
        address_mode_v,
        min_filter: filter(source.linear_min),
        mag_filter: filter(source.linear_mag),
        mipmap_filter: if source.linear_mip == Some(true) {
            wgpu::MipmapFilterMode::Linear
        } else {
            wgpu::MipmapFilterMode::Nearest
        },
        lod_max_clamp: if source.linear_mip.is_some() { 32. } else { 0. },
        ..Default::default()
    };
    if source.srgb {
        renderer.create_mesh_texture(source.size, &source.rgba, &sampler)
    } else {
        renderer.create_material_data_texture(source.size, &source.rgba, &sampler)
    }
}

fn reserve_scene_instance_slot(instances: &mut Vec<SceneInstance>) -> Result<(), GpuError> {
    if instances.len() == instances.capacity() {
        instances.try_reserve(128).map_err(|_| GpuError::Frame("unable to allocate scene instance list"))?;
    }
    Ok(())
}

fn trim_name_scratch(names: &mut Vec<String>, live_entries: usize) {
    let capacity = names.capacity();
    if capacity > 256 && capacity > live_entries.saturating_mul(4) {
        names.shrink_to(live_entries);
    }
}

fn trim_sparse_map<K: Eq + Hash, V>(map: &mut HashMap<K, V>) {
    let capacity = map.capacity();
    if capacity > 256 && map.len().saturating_mul(4) < capacity {
        map.shrink_to_fit();
    }
}

impl CachedMesh {
    fn decode(name: &str, bytes: &[u8], mut is_cancelled: impl FnMut() -> bool) -> Result<Mesh, &'static str> {
        let mesh = if name.ends_with(".obj") {
            let source = std::str::from_utf8(bytes).map_err(|_| "invalid OBJ encoding")?;
            gv_assets::mesh::import_obj_with_cancellation(source, &mut is_cancelled).map_err(|_| "invalid OBJ mesh")?
        } else if name.ends_with(".glb") || name.ends_with(".gltf") {
            gv_assets::gltf_mesh::import_gltf_with_cancellation(bytes, &mut is_cancelled)
                .map_err(|_| "invalid embedded glTF mesh")?
        } else if name.ends_with(".gvm") {
            gv_assets::mesh_asset::decode_with_cancellation(bytes, &mut is_cancelled)
                .map_err(|_| "invalid or cancelled cooked mesh")?
        } else {
            return Err("unsupported streamed mesh format");
        };
        Ok(mesh)
    }

    fn upload(renderer: &ForwardRenderer, mesh: Mesh) -> Result<Self, GpuError> {
        let mut textures = HashMap::new();
        let mut gpu_texture_bytes = 0usize;
        for section in &mesh.sections {
            for source in [
                &section.base_color,
                &section.metallic_roughness,
                &section.emissive,
                &section.normal_map,
                &section.ambient_occlusion,
            ]
            .into_iter()
            .flatten()
            {
                let key = Arc::as_ptr(source) as usize;
                if let std::collections::hash_map::Entry::Vacant(entry) = textures.entry(key) {
                    entry.insert(upload_texture(renderer, source)?);
                    gpu_texture_bytes = gpu_texture_bytes.saturating_add(estimate_texture_resident_bytes(source));
                }
            }
        }
        Ok(Self { mesh, textures, gpu_texture_bytes, last_used: 0 })
    }

    fn texture(&self, source: &Option<Arc<MaterialTexture>>) -> Option<MeshTexture> {
        source.as_ref().and_then(|s| self.textures.get(&(Arc::as_ptr(s) as usize))).cloned()
    }
}

fn estimate_mesh_upload_payload_bytes(mesh: &Mesh) -> usize {
    let bytes_per_vertex = std::mem::size_of::<MeshVertex>().saturating_add(std::mem::size_of::<[f32; 3]>());
    let geometry_bytes = mesh
        .vertices
        .len()
        .saturating_mul(bytes_per_vertex)
        .saturating_add(mesh.indices.len().saturating_mul(std::mem::size_of::<u32>()));
    geometry_bytes.saturating_add(estimate_mesh_gpu_texture_payload_bytes(mesh))
}

fn estimate_mesh_gpu_texture_payload_bytes(mesh: &Mesh) -> usize {
    let mut textures = HashSet::new();
    mesh.sections
        .iter()
        .flat_map(|section| {
            [
                &section.base_color,
                &section.metallic_roughness,
                &section.emissive,
                &section.normal_map,
                &section.ambient_occlusion,
            ]
        })
        .flatten()
        .filter(|texture| textures.insert(Arc::as_ptr(texture) as usize))
        .map(|texture| estimate_texture_resident_bytes(texture))
        .fold(0usize, usize::saturating_add)
}

fn projected_cached_texture_bytes(current: usize, replaced: usize, incoming: usize) -> Result<usize, GpuError> {
    current
        .checked_sub(replaced)
        .and_then(|retained| retained.checked_add(incoming))
        .ok_or(GpuError::Frame("streamed mesh texture payload size overflow"))
}

fn estimate_texture_resident_bytes(texture: &MaterialTexture) -> usize {
    let [mut width, mut height] = texture.size;
    if width == 0 || height == 0 {
        return 0;
    }
    let levels = if texture.linear_mip.is_some() { width.max(height).ilog2() + 1 } else { 1 };
    let mut bytes = 0usize;
    for _ in 0..levels {
        bytes = bytes.saturating_add(
            u64::from(width).saturating_mul(u64::from(height)).saturating_mul(4).min(usize::MAX as u64) as usize,
        );
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    bytes
}

/// Build forward vertices and indices for a sampled terrain region.
/// Coarse quads containing holes are omitted. Positive skirt depth adds
/// boundary skirts. Positions are relative to the supplied world origin.
pub fn build_partition_terrain_mesh(
    region: &gv_terrain::TerrainRegion,
    origin: glam::DVec3,
    stride: u32,
    skirt: f32,
) -> Result<(Vec<MeshVertex>, Vec<u32>), GpuError> {
    let [w, h] = region.resolution.to_array();
    let count = u64::from(w) * u64::from(h);
    if !origin.is_finite()
        || !skirt.is_finite()
        || skirt < 0.
        || w < 2
        || h < 2
        || w != h
        || count > 2_000_000
        || stride == 0
        || (w - 1) % stride != 0
        || region.heights.len() != count as usize
        || region.holes.len() != count as usize
        || region.heights.iter().any(|v| !v.is_finite())
    {
        return Err(GpuError::Frame("invalid streamed terrain"));
    }
    let span = f64::from(w - 1);
    let anchor = glam::DVec3::new(f64::from(region.id.0.x) * span, 0., f64::from(region.id.0.y) * span);
    let relative = (anchor - origin).as_vec3();
    if !relative.is_finite() {
        return Err(GpuError::Frame("invalid terrain position"));
    }
    let n = (w - 1) / stride + 1;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let height = |x: u32, z: u32| region.heights[(z * w + x) as usize];
    for z in 0..n {
        for x in 0..n {
            let sx = x * stride;
            let sz = z * stride;
            let x0 = sx.saturating_sub(1);
            let x1 = (sx + 1).min(w - 1);
            let z0 = sz.saturating_sub(1);
            let z1 = (sz + 1).min(h - 1);
            let dx = (height(x1, sz) - height(x0, sz)) / (x1 - x0) as f32;
            let dz = (height(sx, z1) - height(sx, z0)) / (z1 - z0) as f32;
            let position = relative + glam::Vec3::new(sx as f32, height(sx, sz), sz as f32);
            let normal = glam::Vec3::new(-dx, 1., -dz).normalize_or_zero();
            if !position.is_finite() || !normal.is_finite() {
                return Err(GpuError::Frame("invalid terrain vertex"));
            }
            vertices.push(MeshVertex {
                position: position.to_array(),
                normal: normal.to_array(),
                material: [0.25, 0.38, 0.18, 0.],
                alpha: [1., 0.],
                pbr: [0., 0.9],
                ..bytemuck::Zeroable::zeroed()
            });
        }
    }
    let mut edges = Vec::new();
    for z in 0..n - 1 {
        for x in 0..n - 1 {
            let sx = x * stride;
            let sz = z * stride;
            if (sz..sz + stride).any(|iz| (sx..sx + stride).any(|ix| region.holes[(iz * w + ix) as usize])) {
                continue;
            }
            let a = z * n + x;
            let b = a + n;
            indices.extend([a, b, b + 1, a, b + 1, a + 1]);
            if skirt > 0. {
                if x == 0 {
                    edges.push((a, b));
                }
                if x == n - 2 {
                    edges.push((b + 1, a + 1));
                }
                if z == 0 {
                    edges.push((a + 1, a));
                }
                if z == n - 2 {
                    edges.push((b, b + 1));
                }
            }
        }
    }
    for (a, b) in edges {
        let start = vertices.len() as u32;
        let va = vertices[a as usize];
        let vb = vertices[b as usize];
        let mut low_a = va;
        let mut low_b = vb;
        low_a.position[1] -= skirt;
        low_b.position[1] -= skirt;
        if !low_a.position[1].is_finite() || !low_b.position[1].is_finite() {
            return Err(GpuError::Frame("invalid terrain skirt"));
        }
        vertices.extend([va, vb, low_a, low_b]);
        let side = (glam::Vec3::from_array(low_a.position) - glam::Vec3::from_array(va.position))
            .cross(glam::Vec3::from_array(vb.position) - glam::Vec3::from_array(va.position))
            .normalize_or_zero()
            .to_array();
        for vertex in &mut vertices[start as usize..] {
            vertex.normal = side;
        }
        indices.extend([start, start + 2, start + 1, start + 1, start + 2, start + 3]);
    }
    Ok((vertices, indices))
}

impl PartitionScene {
    fn admit_mesh_texture_upload(
        &self,
        renderer: &mut ForwardRenderer,
        name: &str,
        mesh: &Mesh,
    ) -> Result<usize, GpuError> {
        let replaced = self.cache.get(name).map_or(0, |cached| cached.gpu_texture_bytes);
        let incoming = estimate_mesh_gpu_texture_payload_bytes(mesh);
        let projected = projected_cached_texture_bytes(self.cached_mesh_gpu_texture_bytes, replaced, incoming)?;
        renderer.set_external_gpu_payload_bytes(u64::try_from(projected).unwrap_or(u64::MAX))?;
        Ok(self.cached_mesh_gpu_texture_bytes)
    }

    fn retain_instance_scratch(&mut self, mut candidate: Vec<SceneInstance>) {
        let bytes = candidate.capacity().saturating_mul(std::mem::size_of::<SceneInstance>());
        let budget = self.instance_scratch_budget.unwrap_or(DEFAULT_INSTANCE_SCRATCH_BUDGET_BYTES);
        if bytes <= budget && candidate.capacity() > self.instance_scratch.capacity() {
            candidate.clear();
            self.instance_scratch = candidate;
        }
    }

    fn invalidate_previous(&mut self) {
        let Some(previous) = self.previous.take() else { return };
        self.retain_instance_scratch(previous);
    }

    fn insert_cached_mesh(&mut self, name: String, mut mesh: CachedMesh) -> Result<(), GpuError> {
        if !self.cache.contains_key(name.as_str()) {
            self.cache.try_reserve(1).map_err(|_| GpuError::Frame("unable to grow streamed mesh cache"))?;
        }
        self.mesh_cache_clock = self.mesh_cache_clock.saturating_add(1);
        mesh.last_used = self.mesh_cache_clock;
        let bytes = mesh.cpu_bytes();
        let gpu_texture_bytes = mesh.gpu_texture_bytes;
        if let Some(previous) = self.cache.insert(name, mesh) {
            self.mesh_cache_cpu_bytes = self.mesh_cache_cpu_bytes.saturating_sub(previous.cpu_bytes());
            self.cached_mesh_gpu_texture_bytes =
                self.cached_mesh_gpu_texture_bytes.saturating_sub(previous.gpu_texture_bytes);
        }
        self.mesh_cache_cpu_bytes = self.mesh_cache_cpu_bytes.saturating_add(bytes);
        self.cached_mesh_gpu_texture_bytes = self.cached_mesh_gpu_texture_bytes.saturating_add(gpu_texture_bytes);
        Ok(())
    }

    fn remove_cached_mesh(&mut self, name: &str) -> bool {
        if let Some(mesh) = self.cache.remove(name) {
            self.mesh_cache_cpu_bytes = self.mesh_cache_cpu_bytes.saturating_sub(mesh.cpu_bytes());
            self.cached_mesh_gpu_texture_bytes =
                self.cached_mesh_gpu_texture_bytes.saturating_sub(mesh.gpu_texture_bytes);
            true
        } else {
            false
        }
    }

    fn touch_cached_mesh(&mut self, name: &str) {
        self.mesh_cache_clock = self.mesh_cache_clock.saturating_add(1);
        if let Some(mesh) = self.cache.get_mut(name) {
            mesh.last_used = self.mesh_cache_clock;
        }
    }

    fn trim_mesh_cache(&mut self, target: usize) {
        let texture_target = self.mesh_cache_gpu_texture_budget.unwrap_or(usize::MAX);
        if self.mesh_cache_cpu_bytes <= target && self.cached_mesh_gpu_texture_bytes <= texture_target {
            return;
        }
        let mut victims = std::mem::take(&mut self.mesh_eviction_scratch);
        if !prepare_eviction_scratch(&mut victims, self.cache.len()) {
            self.mesh_eviction_scratch = victims;
            return;
        }
        for (name, mesh) in &self.cache {
            let Ok(name) = try_copy_asset_name(name) else {
                victims.clear();
                bound_eviction_scratch(&mut victims);
                self.mesh_eviction_scratch = victims;
                return;
            };
            victims.push((mesh.last_used, name));
        }
        victims
            .sort_unstable_by(|(a_used, a_name), (b_used, b_name)| a_used.cmp(b_used).then_with(|| a_name.cmp(b_name)));
        let mut evicted = false;
        for (_, name) in &victims {
            if self.mesh_cache_cpu_bytes <= target && self.cached_mesh_gpu_texture_bytes <= texture_target {
                break;
            }
            if self.remove_cached_mesh(name) {
                evicted = true;
                self.mesh_cache_evictions = self.mesh_cache_evictions.saturating_add(1);
            }
        }
        if evicted {
            trim_sparse_map(&mut self.cache);
        }
        victims.clear();
        bound_eviction_scratch(&mut victims);
        self.mesh_eviction_scratch = victims;
    }

    /// Enable bounded background CPU decoding for streamed OBJ, glTF and GVM meshes.
    /// GPU texture creation and batch submission remain on the renderer thread.
    /// Calling this again replaces the decoder and requests cooperative
    /// cancellation. Individual bounded glTF decode steps may finish first.
    pub fn enable_background_mesh_decoding(&mut self, workers: usize, queued_jobs: usize) {
        let _ = self.try_enable_background_mesh_decoding(workers, queued_jobs);
    }

    /// Try to enable the bounded mesh decoder. Existing settings remain active
    /// if the operating system cannot create the requested worker threads.
    pub fn try_enable_background_mesh_decoding(&mut self, workers: usize, queued_jobs: usize) -> bool {
        let workers = workers.clamp(1, gv_jobs::MAX_JOB_WORKERS);
        let queued_jobs = queued_jobs.clamp(1, gv_jobs::MAX_JOB_QUEUE_CAPACITY);
        let Ok(pool) = JobPool::try_with_capacity(workers, queued_jobs) else { return false };
        self.decode_tasks = HashMap::new();
        self.decoded_meshes = HashMap::new();
        self.decode_task_limit = workers.saturating_add(queued_jobs);
        self.decode_upload_budget = 2;
        self.decode_pool = Some(pool);
        self.invalidate_previous();
        true
    }

    /// Limit completed background decodes uploaded during each scene sync.
    /// At least one mesh is uploaded per call to ensure forward progress.
    pub fn set_background_mesh_upload_budget(&mut self, max_uploads: usize) {
        self.decode_upload_budget = max_uploads.max(1);
    }

    /// Bound completed decoded mesh payload waiting for renderer-thread upload.
    /// One mesh may push the staging total over the limit because payloads
    /// cannot be split.
    /// The budget excludes worker allocations and running decode tasks.
    pub fn set_background_mesh_staging_budget(&mut self, bytes: usize) {
        self.decoded_mesh_staging_budget = Some(bytes);
    }

    /// Remove the completed decode staging limit.
    pub fn clear_background_mesh_staging_budget(&mut self) {
        self.decoded_mesh_staging_budget = None;
    }

    /// Limit estimated geometry and mipmapped material texture residency
    /// admitted per background-decoding sync. One mesh may exceed it.
    pub fn set_background_mesh_upload_byte_budget(&mut self, bytes: usize) {
        self.mesh_upload_payload_budget = Some(bytes);
    }

    /// Remove the background mesh upload payload limit.
    pub fn clear_background_mesh_upload_byte_budget(&mut self) {
        self.mesh_upload_payload_budget = None;
    }

    /// Limit retained capacity for the reusable scene instance scratch vector.
    /// The default is 1 MiB; zero disables scratch capacity retention.
    pub fn set_scene_instance_scratch_budget(&mut self, bytes: usize) {
        self.instance_scratch_budget = Some(bytes);
        if self.instance_scratch.capacity().saturating_mul(std::mem::size_of::<SceneInstance>()) > bytes {
            self.instance_scratch = Vec::new();
        }
    }

    /// Disable background decoding and return to synchronous mesh loading.
    pub fn disable_background_mesh_decoding(&mut self) {
        self.decode_tasks = HashMap::new();
        self.decoded_meshes = HashMap::new();
        self.decode_pool = None;
        self.decode_task_limit = 0;
        self.decode_upload_budget = 0;
        self.invalidate_previous();
    }

    /// Set terrain culling from an origin-relative view-projection matrix.
    /// The origin must be the same world-space origin used for rendering.
    pub fn set_terrain_view_projection(&mut self, matrix: glam::Mat4, origin: glam::DVec3) -> Result<(), GpuError> {
        let planes = gv_render::frustum::Frustum::from_matrix(matrix)
            .and_then(|frustum| frustum.world_planes(origin))
            .ok_or(GpuError::Frame("invalid terrain view projection"))?;
        self.set_terrain_frustum(Some(planes))
    }

    /// Set inward-facing world-space planes for optional terrain culling.
    /// A point is inside a plane when dot(normal, point) + d is nonnegative.
    pub fn set_terrain_frustum(&mut self, planes: Option<[glam::DVec4; 6]>) -> Result<(), GpuError> {
        if planes
            .as_ref()
            .is_some_and(|planes| planes.iter().any(|p| !p.is_finite() || p.truncate().length_squared() == 0.))
        {
            return Err(GpuError::Frame("invalid terrain frustum"));
        }
        if self.terrain_frustum != planes {
            self.invalidate_previous();
        }
        self.terrain_frustum = planes;
        if planes.is_none() {
            self.terrain_bounds = HashMap::new();
        }
        Ok(())
    }

    /// Rebuild the forward mesh batch when instances or residency change.
    /// Mesh references whose bytes are not resident are skipped until loaded.
    pub fn sync(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
    ) -> Result<SceneUpdate, GpuError> {
        self.sync_excluding(renderer, stream, world, &HashSet::new())
    }

    /// Synchronize the forward batch while omitting entities drawn by another pass.
    /// The exclusion set is reflected in the cached scene signature.
    pub fn sync_excluding(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
    ) -> Result<SceneUpdate, GpuError> {
        self.sync_internal(renderer, stream, world, excluded, None, None, None, None)
    }

    /// Cull streamed mesh entity origins outside a horizontal camera range.
    /// Previously included entities remain through `radius * (1 + hysteresis)`.
    /// The camera and entity transforms use the supplied floating origin.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_camera_range(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        origin: glam::DVec3,
        camera: glam::DVec3,
        radius: f64,
        hysteresis: f64,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !camera.is_finite()
            || !(camera - origin).is_finite()
            || !radius.is_finite()
            || radius <= 0.
            || !hysteresis.is_finite()
            || !(0. ..1.).contains(&hysteresis)
        {
            return Err(GpuError::Frame("invalid streamed mesh range settings"));
        }
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            None,
            None,
            None,
            Some(MeshRange { origin, camera, radius, hysteresis }),
        )
    }

    /// Draw partition terrain and ECS meshes in the same forward batch.
    /// The origin must match the one used when synchronizing ECS transforms.
    pub fn sync_with_terrain(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite() {
            return Err(GpuError::Frame("invalid terrain origin"));
        }
        self.sync_internal(renderer, stream, world, excluded, Some((terrain, origin, None)), None, None, None)
    }

    /// Select a sample stride per region using the camera's world position.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_terrain_lod(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        camera: glam::DVec3,
        lod: PartitionTerrainLod,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite() || !camera.is_finite() || !lod.valid() {
            return Err(GpuError::Frame("invalid terrain LOD settings"));
        }
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((camera, lod, 0.)))),
            None,
            None,
            None,
        )
    }

    /// Use a fractional distance margin around each LOD threshold.
    /// A margin of 0.1 delays transitions by ten percent in either direction.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_terrain_lod_hysteresis(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        camera: glam::DVec3,
        lod: PartitionTerrainLod,
        hysteresis: f64,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !camera.is_finite()
            || !lod.valid()
            || !hysteresis.is_finite()
            || !(0. ..1.).contains(&hysteresis)
        {
            return Err(GpuError::Frame("invalid terrain LOD settings"));
        }
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((camera, lod, hysteresis)))),
            None,
            None,
            None,
        )
    }

    /// Restrict rendered terrain to regions within a horizontal camera radius.
    /// Previously visible regions are retained through radius * (1 + hysteresis).
    /// Streaming and collision residency remain controlled independently.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_terrain_lod_range(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        camera: glam::DVec3,
        lod: PartitionTerrainLod,
        hysteresis: f64,
        radius: f64,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !camera.is_finite()
            || !lod.valid()
            || !hysteresis.is_finite()
            || !(0. ..1.).contains(&hysteresis)
            || !radius.is_finite()
            || radius <= 0.
        {
            return Err(GpuError::Frame("invalid terrain range settings"));
        }
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((camera, lod, hysteresis)))),
            Some(radius),
            None,
            None,
        )
    }

    /// Synchronize terrain and streamed ECS meshes with separate render ranges.
    /// Terrain uses its region bounds; mesh entities use their world origins.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_terrain_and_mesh_range(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        camera: glam::DVec3,
        lod: PartitionTerrainLod,
        terrain_radius: f64,
        mesh_radius: f64,
        hysteresis: f64,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !camera.is_finite()
            || !(camera - origin).is_finite()
            || !lod.valid()
            || !terrain_radius.is_finite()
            || terrain_radius <= 0.
            || !mesh_radius.is_finite()
            || mesh_radius <= 0.
            || !hysteresis.is_finite()
            || !(0. ..1.).contains(&hysteresis)
        {
            return Err(GpuError::Frame("invalid terrain and mesh range settings"));
        }
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((camera, lod, hysteresis)))),
            Some(terrain_radius),
            None,
            Some(MeshRange { origin, camera, radius: mesh_radius, hysteresis }),
        )
    }

    /// Synchronize immutable prepared batches with terrain detail. Fingerprints
    /// are reused across frames while the borrowed geometry remains unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_prepared_geometry(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        detail: SceneTerrainDetail,
        batches: &[PreparedSceneGeometry<'_>],
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !detail.camera.is_finite()
            || !detail.lod.valid()
            || !(0. ..1.).contains(&detail.hysteresis)
            || detail.radius.is_some_and(|r| !r.is_finite() || r <= 0.)
        {
            return Err(GpuError::Frame("invalid terrain detail settings"));
        }
        let mut geometry = Vec::new();
        geometry
            .try_reserve_exact(batches.len())
            .map_err(|_| GpuError::Frame("unable to allocate prepared geometry views"))?;
        geometry.extend(batches.iter().map(PreparedSceneGeometry::borrowed_view));
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((detail.camera, detail.lod, detail.hysteresis)))),
            detail.radius,
            Some(&geometry),
            None,
        )
    }

    /// Combine spline ribbon draws with streamed ECS meshes and optional terrain.
    pub fn sync_with_paths(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: Option<(&PartitionTerrain, glam::DVec3)>,
        paths: &crate::path_mesh::PathBatch,
    ) -> Result<SceneUpdate, GpuError> {
        if terrain.is_some_and(|(_, origin)| !origin.is_finite()) {
            return Err(GpuError::Frame("invalid terrain origin"));
        }
        let geometry = SceneGeometry {
            vertices: &paths.vertices,
            indices: &paths.indices,
            ranges: SceneRanges::Contiguous(Cow::Borrowed(&paths.paths)),
            cached_fingerprint: None,
            cached_index_fingerprint: None,
        };
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            terrain.map(|(t, o)| (t, o, None)),
            None,
            Some(std::slice::from_ref(&geometry)),
            None,
        )
    }

    /// Combine voxel draws with streamed ECS meshes and optional partition terrain.
    /// The voxel batch must use the same floating origin as the scene.
    #[cfg(feature = "voxel-surfaces")]
    pub fn sync_with_voxels(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: Option<(&PartitionTerrain, glam::DVec3)>,
        voxels: &crate::voxel_surface::VoxelBatch,
    ) -> Result<SceneUpdate, GpuError> {
        if terrain.is_some_and(|(_, origin)| !origin.is_finite()) {
            return Err(GpuError::Frame("invalid terrain origin"));
        }
        let voxels = SceneGeometry {
            vertices: &voxels.vertices,
            indices: &voxels.indices,
            ranges: SceneRanges::VoxelChunks(&voxels.chunks),
            cached_fingerprint: None,
            cached_index_fingerprint: None,
        };
        let terrain = terrain.map(|(terrain, origin)| (terrain, origin, None));
        self.sync_internal(renderer, stream, world, excluded, terrain, None, Some(std::slice::from_ref(&voxels)), None)
    }

    /// Combine voxel draws with distance-selected terrain and optional range culling.
    #[cfg(feature = "voxel-surfaces")]
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_voxels_and_terrain_detail(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        detail: SceneTerrainDetail,
        voxels: &crate::voxel_surface::VoxelBatch,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !detail.camera.is_finite()
            || !detail.lod.valid()
            || !(0. ..1.).contains(&detail.hysteresis)
            || detail.radius.is_some_and(|r| !r.is_finite() || r <= 0.)
        {
            return Err(GpuError::Frame("invalid terrain detail settings"));
        }
        let voxels = SceneGeometry {
            vertices: &voxels.vertices,
            indices: &voxels.indices,
            ranges: SceneRanges::VoxelChunks(&voxels.chunks),
            cached_fingerprint: None,
            cached_index_fingerprint: None,
        };
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((detail.camera, detail.lod, detail.hysteresis)))),
            detail.radius,
            Some(std::slice::from_ref(&voxels)),
            None,
        )
    }

    /// Combine path ribbons, voxel surfaces, ECS meshes and distance-selected
    /// terrain. Both supplied batches must share the scene's floating origin.
    #[cfg(feature = "voxel-surfaces")]
    #[allow(clippy::too_many_arguments)]
    pub fn sync_with_paths_voxels_and_terrain_detail(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: &PartitionTerrain,
        origin: glam::DVec3,
        detail: SceneTerrainDetail,
        paths: &crate::path_mesh::PathBatch,
        voxels: &crate::voxel_surface::VoxelBatch,
    ) -> Result<SceneUpdate, GpuError> {
        if !origin.is_finite()
            || !detail.camera.is_finite()
            || !detail.lod.valid()
            || !(0. ..1.).contains(&detail.hysteresis)
            || detail.radius.is_some_and(|r| !r.is_finite() || r <= 0.)
        {
            return Err(GpuError::Frame("invalid terrain detail settings"));
        }
        let geometry = [
            SceneGeometry {
                vertices: &paths.vertices,
                indices: &paths.indices,
                ranges: SceneRanges::Contiguous(Cow::Borrowed(&paths.paths)),
                cached_fingerprint: None,
                cached_index_fingerprint: None,
            },
            SceneGeometry {
                vertices: &voxels.vertices,
                indices: &voxels.indices,
                ranges: SceneRanges::VoxelChunks(&voxels.chunks),
                cached_fingerprint: None,
                cached_index_fingerprint: None,
            },
        ];
        self.sync_internal(
            renderer,
            stream,
            world,
            excluded,
            Some((terrain, origin, Some((detail.camera, detail.lod, detail.hysteresis)))),
            detail.radius,
            Some(&geometry),
            None,
        )
    }

    fn update_geometry_only(
        &mut self,
        renderer: &mut ForwardRenderer,
        geometry: &[SceneGeometry<'_>],
        key: Option<u64>,
        instances: usize,
    ) -> Result<Option<SceneUpdate>, GpuError> {
        let Some(snapshot) = self.batch_snapshot.as_ref() else { return Ok(None) };
        if self.geometry_spans.len() != geometry.len() {
            return Ok(None);
        }
        for (span, batch) in self.geometry_spans.iter().zip(geometry) {
            if span.vertices.len() != batch.vertices.len()
                || span.indices.len() != batch.indices.len()
                || !span.ranges.iter().eq(batch.ranges.iter())
            {
                return Ok(None);
            }
            if (span.index_fingerprint != batch.index_fingerprint()
                && batch.indices.iter().any(|&i| i as usize >= batch.vertices.len()))
                || (span.fingerprint != batch.fingerprint()
                    && batch.cached_fingerprint.is_none()
                    && batch.vertices.iter().flat_map(|v| v.position).any(|v| !v.is_finite()))
            {
                return Err(GpuError::Frame("invalid scene geometry index"));
            }
        }
        let mut vertex_updates = Vec::new();
        let mut index_updates = Vec::new();
        let mut changed = Vec::new();
        for (batch_index, (span, batch)) in self.geometry_spans.iter().zip(geometry).enumerate() {
            let fingerprint = batch.fingerprint();
            if span.fingerprint == fingerprint {
                continue;
            }
            let old_vertices = &snapshot.vertices[span.vertices.clone()];
            let Some(ranges) = changed_ranges(batch.vertices, old_vertices) else { return Ok(None) };
            vertex_updates.try_reserve(ranges.len()).map_err(|_| GpuError::Frame("scene update allocation failed"))?;
            for range in ranges {
                vertex_updates.push((span.vertices.start + range.start, &batch.vertices[range]));
            }
            let index_fingerprint = batch.index_fingerprint();
            if index_fingerprint != span.index_fingerprint {
                let mut indices = Vec::new();
                indices
                    .try_reserve_exact(batch.indices.len())
                    .map_err(|_| GpuError::Frame("scene update allocation failed"))?;
                indices.extend(batch.indices.iter().map(|i| i + span.vertices.start as u32));
                let Some(ranges) = changed_index_ranges(&indices, &snapshot.indices[span.indices.clone()]) else {
                    return Ok(None);
                };
                index_updates
                    .try_reserve(ranges.len())
                    .map_err(|_| GpuError::Frame("scene update allocation failed"))?;
                for range in ranges {
                    let mut update = Vec::new();
                    update
                        .try_reserve_exact(range.len())
                        .map_err(|_| GpuError::Frame("scene update allocation failed"))?;
                    update.extend_from_slice(&indices[range.clone()]);
                    index_updates.push((span.indices.start + range.start, update));
                }
            }
            changed.try_reserve(1).map_err(|_| GpuError::Frame("scene update allocation failed"))?;
            changed.push((batch_index, fingerprint, index_fingerprint));
        }
        let vertex_update = !vertex_updates.is_empty();
        let index_update = !index_updates.is_empty();
        let partial_upload_bytes =
            vertex_updates.iter().map(|(_, vertices)| std::mem::size_of_val(*vertices)).sum::<usize>()
                + index_updates.iter().map(|(_, indices)| std::mem::size_of_val(indices.as_slice())).sum::<usize>();
        let mut updates = Vec::new();
        updates
            .try_reserve_exact(index_updates.len())
            .map_err(|_| GpuError::Frame("scene update allocation failed"))?;
        updates.extend(index_updates.iter().map(|(start, indices)| (*start, indices.as_slice())));
        renderer.update_mesh_index_ranges(&updates)?;
        renderer.update_mesh_vertex_ranges(&vertex_updates)?;
        let snapshot = self.batch_snapshot.as_mut().unwrap();
        for &(start, vertices) in &vertex_updates {
            snapshot.vertices[start..start + vertices.len()].copy_from_slice(vertices);
        }
        for (start, indices) in &index_updates {
            snapshot.indices[*start..*start + indices.len()].copy_from_slice(indices);
        }
        for (batch_index, fingerprint, index_fingerprint) in changed {
            let span = &mut self.geometry_spans[batch_index];
            span.fingerprint = fingerprint;
            span.index_fingerprint = index_fingerprint;
        }
        self.geometry_key = key;
        Ok(Some(SceneUpdate {
            rebuilt: true,
            vertex_update,
            index_update,
            partial_upload_bytes,
            mesh_cache_cpu_bytes: self.mesh_cache_cpu_bytes,
            instances,
            rejected: Vec::new(),
            ..Default::default()
        }))
    }

    fn prune_asset_names(&mut self) {
        self.asset_names.retain(|_, name| Arc::strong_count(name) > 1);
    }

    fn clear_active_asset_scratch(&mut self) {
        if self.active_asset_scratch.capacity() > 256
            && self.active_asset_scratch.len().saturating_mul(4) < self.active_asset_scratch.capacity()
        {
            self.active_asset_scratch.shrink_to_fit();
        }
        self.active_asset_scratch.clear();
    }

    fn bind_stream(&mut self, id: u64) {
        if self.stream_id == Some(id) {
            return;
        }
        self.stream_id = Some(id);
        self.asset_names = HashMap::new();
        self.cache = HashMap::new();
        self.mesh_cache_cpu_bytes = 0;
        self.cached_mesh_gpu_texture_bytes = 0;
        self.mesh_cache_clock = 0;
        self.decode_tasks = HashMap::new();
        self.decoded_meshes = HashMap::new();
        self.rejected = HashSet::new();
        self.instance_vertices = HashMap::new();
        self.instance_bytes = 0;
        self.terrain_strides = HashMap::new();
        self.terrain_strides_scratch.clear();
        self.terrain_meshes = HashMap::new();
        self.terrain_bounds = HashMap::new();
        self.terrain_bytes = 0;
        self.terrain_key = None;
        self.geometry_key = None;
        self.last_sync_was_simple_unfiltered = false;
        self.invalidate_previous();
        self.batch_snapshot = None;
        self.geometry_spans = Vec::new();
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_internal(
        &mut self,
        renderer: &mut ForwardRenderer,
        stream: &PartitionStream,
        world: &World,
        excluded: &HashSet<Entity>,
        terrain: Option<TerrainSource<'_>>,
        radius: Option<f64>,
        voxels: Option<&[SceneGeometry<'_>]>,
        mesh_range: Option<MeshRange>,
    ) -> Result<SceneUpdate, GpuError> {
        self.bind_stream(stream.id());
        let simple_terrain_sync = terrain.is_none_or(|(_, _, lod)| lod.is_none());
        let simple_unfiltered_sync = simple_terrain_sync
            && self.terrain_frustum.is_none()
            && radius.is_none()
            && voxels.is_none()
            && mesh_range.is_none()
            && excluded.is_empty();
        if simple_unfiltered_sync
            && self.last_sync_was_simple_unfiltered
            && self.previous.is_some()
            && self.decode_tasks.is_empty()
            && self.decoded_meshes.is_empty()
            && self.synced_world_id == Some(world.id())
            && self.synced_transform_revision == Some(world.component_revision::<Transform>())
            && self.synced_parent_revision == Some(world.component_revision::<gv_ecs::hierarchy::Parent>())
            && self.synced_mesh_asset_revision == Some(world.component_revision::<MeshAsset>())
            && self.synced_stream_residency_revision == Some(stream.residency_revision())
            && self.synced_terrain_revision == terrain.map(|(source, _, _)| source.content_revision())
            && self.synced_terrain_origin == terrain.map(|(_, origin, _)| origin)
        {
            return Ok(SceneUpdate {
                instances: self.previous.as_ref().map_or(0, Vec::len),
                mesh_cache_cpu_bytes: self.mesh_cache_cpu_bytes,
                ..Default::default()
            });
        }
        let geometry_key = voxels.map(|batches| {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            for batch in batches {
                batch.fingerprint().hash(&mut hash);
            }
            hash.finish()
        });
        let interval = u64::from(self.lod_update_interval.unwrap_or(1));
        let camera = terrain.and_then(|(_, _, lod)| lod.map(|(camera, settings, _)| (camera, settings)));
        let camera_jump = camera.is_some_and(|(camera, settings)| {
            camera_requires_lod_refresh(self.last_lod_camera, camera, settings.first_distance)
        });
        self.last_lod_camera = camera.map(|(camera, _)| camera);
        let update_lod = camera_jump || self.lod_tick.is_multiple_of(interval);
        self.lod_tick = self.lod_tick.wrapping_add(1);
        if self.terrain_frustum.is_some() {
            if let Some((terrain, _, _)) = terrain {
                self.terrain_bounds.retain(|id, _| terrain.region(*id).is_some());
            } else {
                self.terrain_bounds.clear();
            }
            if let Some((terrain, _, _)) = terrain {
                for (region, fingerprint) in terrain.regions_with_fingerprints() {
                    let entry =
                        self.terrain_bounds.entry(region.id).or_insert_with(|| (fingerprint, region.surface_bounds()));
                    if entry.0 != fingerprint {
                        *entry = (fingerprint, region.surface_bounds());
                    }
                }
            }
        }
        let bounds = &self.terrain_bounds;
        let frustum = self.terrain_frustum;
        let previous_strides = &self.terrain_strides;
        let mut strides = std::mem::take(&mut self.terrain_strides_scratch);
        strides.clear();
        if let Some((terrain_source, _, lod)) = terrain {
            let (lower, upper) = terrain_source.regions().size_hint();
            if strides.try_reserve(upper.unwrap_or(lower)).is_err() {
                self.terrain_strides_scratch = strides;
                return Err(GpuError::Frame("unable to allocate terrain LOD strides"));
            }
            for region in terrain_source.regions() {
                if let Some(planes) = frustum {
                    if let Some((_, surface)) = bounds.get(&region.id) {
                        let skirt = lod.map_or(0., |(_, settings, _)| f64::from(settings.skirt_depth));
                        if !terrain_in_frustum_validated(*surface, &planes, skirt) {
                            continue;
                        }
                    }
                }
                if radius.is_some_and(|radius| {
                    !lod.is_some_and(|(camera, _, margin)| {
                        region_in_range_with_hysteresis(
                            region,
                            camera,
                            radius,
                            margin,
                            previous_strides.contains_key(&region.id),
                        )
                    })
                }) {
                    continue;
                }
                let stride = lod.map_or(1, |(camera, settings, margin)| {
                    let previous = previous_strides.get(&region.id).copied();
                    if !update_lod {
                        if let Some(stride) = previous
                            .filter(|&s| s <= settings.max_stride && (region.resolution.x - 1).is_multiple_of(s))
                        {
                            return stride;
                        }
                    }
                    settings.stride(region, camera, previous, margin)
                });
                strides.insert(region.id, stride);
            }
        }
        let terrain_key = terrain.map(|(terrain, origin, lod)| {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            for v in origin.to_array() {
                v.to_bits().hash(&mut hash);
            }
            if let Some((_, settings, _)) = lod {
                settings.skirt_depth.to_bits().hash(&mut hash);
            }
            for (region, fingerprint) in
                terrain.regions_with_fingerprints().filter(|(r, _)| strides.contains_key(&r.id))
            {
                fingerprint.hash(&mut hash);
                region.id.hash(&mut hash);
                strides.get(&region.id).hash(&mut hash);
            }
            hash.finish()
        });
        self.stale_mesh_names.clear();
        for name in self.cache.keys().filter(|name| stream.asset(name).is_none()) {
            if self.stale_mesh_names.len() == self.stale_mesh_names.capacity() {
                self.stale_mesh_names
                    .try_reserve(16)
                    .map_err(|_| GpuError::Frame("unable to allocate stale mesh list"))?;
            }
            self.stale_mesh_names.push(name.clone());
        }
        let mut stale_names = std::mem::take(&mut self.stale_mesh_names);
        for name in stale_names.drain(..) {
            self.remove_cached_mesh(&name);
        }
        self.stale_mesh_names = stale_names;
        trim_name_scratch(&mut self.stale_mesh_names, self.cache.len());
        self.rejected.retain(|name| stream.asset(name).is_some());
        let matrices = self.hierarchy.update(world).ok_or(GpuError::Frame("invalid ECS hierarchy"))?;
        let previous_visible = mesh_range.and(self.previous.as_ref());
        let mesh_range = mesh_range.map(|range| {
            let keep_radius = range.radius * (1. + range.hysteresis);
            (range.camera - range.origin, range.radius * range.radius, keep_radius * keep_radius)
        });
        let mut instances = std::mem::take(&mut self.instance_scratch);
        instances.clear();
        let mut culled_instances = 0;
        for (entity, _, asset) in world.pairs::<Transform, MeshAsset>() {
            if excluded.contains(&entity) {
                continue;
            }
            let transform = matrices
                .get(&entity)
                .copied()
                .and_then(gv_ecs::hierarchy::positive_trs)
                .ok_or(GpuError::Frame("unsupported streamed mesh world transform"))?;
            if let Some((camera, radius_squared, keep_radius_squared)) = mesh_range {
                let previously_visible = previous_visible.is_some_and(|visible| {
                    visible.binary_search_by_key(&entity.0, |(candidate, _, _, _)| candidate.0).is_ok()
                });
                let limit_squared = if previously_visible { keep_radius_squared } else { radius_squared };
                let position = transform.translation.as_dvec3();
                let dx = position.x - camera.x;
                let dz = position.z - camera.z;
                if dx.mul_add(dx, dz * dz) > limit_squared {
                    culled_instances += 1;
                    continue;
                }
            }
            let name = if let Some(name) = self.asset_names.get(asset.0.as_str()) {
                Arc::clone(name)
            } else {
                self.asset_names
                    .try_reserve(1)
                    .map_err(|_| GpuError::Frame("unable to allocate scene asset name cache"))?;
                let name: Arc<str> = Arc::from(asset.0.as_str());
                self.asset_names.insert(asset.0.clone(), Arc::clone(&name));
                name
            };
            reserve_scene_instance_slot(&mut instances)?;
            instances.push((entity, transform, name, stream.asset(&asset.0).is_some()));
        }
        instances.sort_unstable_by_key(|(entity, _, _, _)| entity.0);
        self.clear_active_asset_scratch();
        for (_, _, name, resident) in &instances {
            if *resident && !self.active_asset_scratch.contains(name.as_ref()) {
                self.active_asset_scratch
                    .try_reserve(1)
                    .map_err(|_| GpuError::Frame("unable to allocate active scene asset set"))?;
                self.active_asset_scratch.insert(Arc::clone(name));
            }
        }
        self.decode_tasks.retain(|name, _| self.active_asset_scratch.contains(name.as_str()));
        self.decoded_meshes.retain(|name, _| self.active_asset_scratch.contains(name.as_str()));
        self.task_names_scratch.clear();
        self.task_names_scratch
            .try_reserve(self.decode_tasks.len())
            .map_err(|_| GpuError::Frame("unable to allocate mesh decode task list"))?;
        self.task_names_scratch.extend(self.decode_tasks.keys().cloned());
        self.task_names_scratch.sort_unstable();
        let mut decoded_staging_bytes =
            self.decoded_meshes.values().map(mesh_cpu_bytes).fold(0usize, usize::saturating_add);
        let mut decode_rejected = Vec::new();
        for name in self.task_names_scratch.drain(..) {
            if self.decoded_mesh_staging_budget.is_some_and(|budget| decoded_staging_bytes >= budget)
                && decoded_staging_bytes > 0
            {
                break;
            }
            let result = self.decode_tasks.get_mut(&name).and_then(|task| match task.try_take() {
                Ok(Some(result)) => Some(Ok(result)),
                Err(error) => Some(Err(error)),
                Ok(None) => None,
            });
            let Some(result) = result else { continue };
            self.decode_tasks.remove(&name);
            match result {
                Ok(Ok(mesh)) if stream.asset(&name).is_some() && self.active_asset_scratch.contains(name.as_str()) => {
                    decoded_staging_bytes = decoded_staging_bytes.saturating_add(mesh_cpu_bytes(&mesh));
                    if !self.decoded_meshes.contains_key(name.as_str()) {
                        self.decoded_meshes
                            .try_reserve(1)
                            .map_err(|_| GpuError::Frame("unable to grow decoded mesh cache"))?;
                    }
                    self.decoded_meshes.insert(name, mesh);
                }
                Ok(Err(_)) | Err(TaskError::Panicked | TaskError::Disconnected) => {
                    self.rejected
                        .try_reserve(1)
                        .map_err(|_| GpuError::Frame("unable to allocate rejected mesh set"))?;
                    decode_rejected
                        .try_reserve(1)
                        .map_err(|_| GpuError::Frame("unable to allocate rejected mesh report"))?;
                    self.rejected.insert(name.clone());
                    decode_rejected.push(name);
                }
                Err(TaskError::Cancelled) | Ok(Ok(_)) => {}
            }
        }
        trim_name_scratch(&mut self.task_names_scratch, self.decode_tasks.len());
        let mut mesh_uploads = 0;
        let mut mesh_upload_payload_bytes = 0usize;
        self.ready_names_scratch.clear();
        self.ready_names_scratch
            .try_reserve(self.decoded_meshes.len())
            .map_err(|_| GpuError::Frame("unable to allocate decoded mesh list"))?;
        self.ready_names_scratch.extend(self.decoded_meshes.keys().cloned());
        self.ready_names_scratch.sort_unstable();
        let mut ready_names = std::mem::take(&mut self.ready_names_scratch);
        let upload_result = (|| {
            for name in ready_names.drain(..).take(self.decode_upload_budget) {
                if self.mesh_upload_payload_budget.is_some_and(|budget| mesh_upload_payload_bytes >= budget)
                    && mesh_upload_payload_bytes > 0
                {
                    break;
                }
                if let Some(mesh) = self.decoded_meshes.remove(&name) {
                    let previous_external = self.admit_mesh_texture_upload(renderer, &name, &mesh)?;
                    mesh_upload_payload_bytes =
                        mesh_upload_payload_bytes.saturating_add(estimate_mesh_upload_payload_bytes(&mesh));
                    match CachedMesh::upload(renderer, mesh) {
                        Ok(cached) => {
                            if let Err(error) = self.insert_cached_mesh(name, cached) {
                                renderer.set_external_gpu_payload_bytes(previous_external as u64)?;
                                return Err(error);
                            }
                        }
                        Err(error) => {
                            renderer.set_external_gpu_payload_bytes(previous_external as u64)?;
                            return Err(error);
                        }
                    }
                    mesh_uploads += 1;
                }
            }
            Ok::<(), GpuError>(())
        })();
        self.ready_names_scratch = ready_names;
        trim_name_scratch(&mut self.ready_names_scratch, self.decoded_meshes.len());
        upload_result?;
        if mesh_uploads > 0 {
            self.invalidate_previous();
        }
        let mut pending_mesh_decodes = self
            .active_asset_scratch
            .iter()
            .filter(|name| {
                !self.cache.contains_key(name.as_ref())
                    && !self.rejected.contains(name.as_ref())
                    && (self.decode_pool.is_some() || self.decode_tasks.contains_key(name.as_ref()))
            })
            .count();
        let mut deferred_mesh_decodes = self
            .active_asset_scratch
            .iter()
            .filter(|name| {
                !self.cache.contains_key(name.as_ref())
                    && !self.rejected.contains(name.as_ref())
                    && !self.decode_tasks.contains_key(name.as_ref())
                    && !self.decoded_meshes.contains_key(name.as_ref())
            })
            .count();
        if self.decode_pool.is_none() {
            deferred_mesh_decodes = 0;
        }
        if self.previous.as_ref() == Some(&instances)
            && self.terrain_key == terrain_key
            && self.geometry_key == geometry_key
        {
            let count = instances.len();
            self.prune_asset_names();
            self.retain_instance_scratch(instances);
            strides.clear();
            self.terrain_strides_scratch = strides;
            self.last_sync_was_simple_unfiltered = simple_unfiltered_sync;
            return Ok(SceneUpdate {
                instances: count,
                culled_instances,
                pending_mesh_decodes,
                deferred_mesh_decodes,
                mesh_uploads,
                mesh_upload_payload_bytes,
                decoded_mesh_staging_bytes: decoded_staging_bytes,
                mesh_cache_cpu_bytes: self.mesh_cache_cpu_bytes,
                rejected: decode_rejected,
                ..Default::default()
            });
        }
        if self.previous.as_ref() == Some(&instances) && self.terrain_key == terrain_key {
            if let Some(geometry) = voxels {
                if let Some(update) = self.update_geometry_only(renderer, geometry, geometry_key, instances.len())? {
                    self.prune_asset_names();
                    self.retain_instance_scratch(instances);
                    strides.clear();
                    self.terrain_strides_scratch = strides;
                    self.last_sync_was_simple_unfiltered = simple_unfiltered_sync;
                    return Ok(SceneUpdate {
                        culled_instances,
                        pending_mesh_decodes,
                        deferred_mesh_decodes,
                        mesh_uploads,
                        mesh_upload_payload_bytes,
                        decoded_mesh_staging_bytes: decoded_staging_bytes,
                        mesh_cache_cpu_bytes: self.mesh_cache_cpu_bytes,
                        rejected: decode_rejected,
                        ..update
                    });
                }
            }
        }
        let mut released_terrain_bytes = 0usize;
        self.terrain_meshes.retain(|id, entry| {
            let keep = strides.contains_key(id);
            if !keep {
                released_terrain_bytes = released_terrain_bytes
                    .saturating_add(entry.vertices.capacity().saturating_mul(std::mem::size_of::<MeshVertex>()))
                    .saturating_add(entry.indices.capacity().saturating_mul(std::mem::size_of::<u32>()));
            }
            keep
        });
        self.terrain_bytes = self.terrain_bytes.saturating_sub(released_terrain_bytes);
        if released_terrain_bytes > 0 {
            trim_sparse_map(&mut self.terrain_meshes);
        }
        let mut released_instance_bytes = 0usize;
        self.instance_vertices.retain(|entity, entry| {
            let keep = instances.binary_search_by_key(&entity.0, |(candidate, _, _, _)| candidate.0).is_ok();
            if !keep {
                released_instance_bytes = released_instance_bytes
                    .saturating_add(entry.vertices.capacity().saturating_mul(std::mem::size_of::<MeshVertex>()));
            }
            keep
        });
        self.instance_bytes = self.instance_bytes.saturating_sub(released_instance_bytes);
        if released_instance_bytes > 0 {
            trim_sparse_map(&mut self.instance_vertices);
        }
        let mut rejected = decode_rejected;
        // Resolve resident asset state first so the batch buffers can reserve
        // their exact payload sizes instead of repeatedly growing per instance.
        for (_, _, name, _) in &instances {
            let key = name.as_ref();
            let Some(bytes) = stream.asset(key) else { continue };
            if self.rejected.contains(key) {
                continue;
            }
            if self.cache.contains_key(key) {
                self.touch_cached_mesh(key);
                continue;
            }
            if let Some(pool) = &self.decode_pool {
                if !self.decode_tasks.contains_key(key)
                    && !self.decoded_meshes.contains_key(key)
                    && self.decode_tasks.len() + self.decoded_meshes.len() < self.decode_task_limit
                {
                    if let Some(bytes) = stream.shared_asset(key) {
                        self.decode_tasks
                            .try_reserve(1)
                            .map_err(|_| GpuError::Frame("unable to grow mesh decode task cache"))?;
                        let asset_name = try_copy_asset_name(key)?;
                        let task_name = try_copy_asset_name(key)?;
                        if let Ok(task) = pool
                            .try_task(move |cancel| CachedMesh::decode(&asset_name, &bytes, || cancel.is_cancelled()))
                        {
                            self.decode_tasks.insert(task_name, task);
                        }
                    }
                }
                continue;
            }
            let decoded = match CachedMesh::decode(key, bytes, || false) {
                Ok(mesh) => mesh,
                Err(_) => {
                    self.rejected
                        .try_reserve(1)
                        .map_err(|_| GpuError::Frame("unable to allocate rejected mesh set"))?;
                    rejected.try_reserve(1).map_err(|_| GpuError::Frame("unable to allocate rejected mesh report"))?;
                    self.rejected.insert(key.to_owned());
                    rejected.push(key.to_owned());
                    continue;
                }
            };
            let previous_external = self.admit_mesh_texture_upload(renderer, key, &decoded)?;
            match CachedMesh::upload(renderer, decoded) {
                Ok(mesh) => {
                    if let Err(error) = self.insert_cached_mesh(key.to_owned(), mesh) {
                        renderer.set_external_gpu_payload_bytes(previous_external as u64)?;
                        return Err(error);
                    }
                    mesh_uploads += 1;
                }
                Err(_) => {
                    renderer.set_external_gpu_payload_bytes(previous_external as u64)?;
                    self.rejected
                        .try_reserve(1)
                        .map_err(|_| GpuError::Frame("unable to allocate rejected mesh set"))?;
                    rejected.try_reserve(1).map_err(|_| GpuError::Frame("unable to allocate rejected mesh report"))?;
                    self.rejected.insert(key.to_owned());
                    rejected.push(key.to_owned());
                }
            }
        }
        let (mut vertex_capacity, mut index_capacity, mut draw_capacity) = (0usize, 0usize, 0usize);
        for (_, transform, name, _) in &instances {
            let Some(cached) = self.cache.get(name.as_ref()) else { continue };
            if !transform.translation.is_finite()
                || !transform.rotation.is_finite()
                || (transform.rotation.length_squared() - 1.).abs() > 0.001
                || !transform.scale.is_finite()
                || transform.scale.min_element() <= 0.
            {
                return Err(GpuError::Frame("invalid streamed mesh transform"));
            }
            vertex_capacity = vertex_capacity
                .checked_add(cached.mesh.vertices.len())
                .filter(|&count| count <= 2_000_000)
                .ok_or(GpuError::Frame("streamed mesh batch exceeds renderer limits"))?;
            index_capacity = index_capacity
                .checked_add(cached.mesh.indices.len())
                .filter(|&count| count <= 6_000_000)
                .ok_or(GpuError::Frame("streamed mesh batch exceeds renderer limits"))?;
            draw_capacity = draw_capacity
                .checked_add(cached.mesh.sections.len().max(1))
                .filter(|&count| count <= gv_assets::mesh::MAX_MESH_SECTIONS)
                .ok_or(GpuError::Frame("streamed mesh draw batch exceeds renderer limits"))?;
        }
        renderer.validate_mesh_buffer_sizes(vertex_capacity, index_capacity)?;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut draws: Vec<MeshDraw> = Vec::new();
        vertices.try_reserve_exact(vertex_capacity).map_err(|_| GpuError::Frame("streamed mesh allocation failed"))?;
        indices.try_reserve_exact(index_capacity).map_err(|_| GpuError::Frame("streamed mesh allocation failed"))?;
        draws.try_reserve_exact(draw_capacity).map_err(|_| GpuError::Frame("streamed mesh allocation failed"))?;
        for (entity, transform, name, _) in &instances {
            let key = name.as_ref();
            if stream.asset(key).is_none() {
                continue;
            }
            if self.rejected.contains(key) {
                continue;
            }
            if !self.cache.contains_key(key) && self.decode_pool.is_some() {
                continue;
            }
            if !transform.translation.is_finite()
                || !transform.rotation.is_finite()
                || (transform.rotation.length_squared() - 1.).abs() > 0.001
                || !transform.scale.is_finite()
                || transform.scale.min_element() <= 0.
            {
                return Err(GpuError::Frame("invalid streamed mesh transform"));
            }
            let mesh = &self.cache[key].mesh;
            if vertices.len() + mesh.vertices.len() > 2_000_000 || indices.len() + mesh.indices.len() > 6_000_000 {
                return Err(GpuError::Frame("streamed mesh batch exceeds renderer limits"));
            }
            let offset = vertices.len() as u32;
            let first = indices.len() as u32;
            self.instance_clock = self.instance_clock.saturating_add(1);
            let hit = self
                .instance_vertices
                .get(entity)
                .is_some_and(|entry| entry.name.as_ref() == key && entry.transform == *transform);
            if hit {
                let entry = self.instance_vertices.get_mut(entity).unwrap();
                entry.last_used = self.instance_clock;
                vertices.extend_from_slice(&entry.vertices);
            } else {
                let mut transformed = Vec::new();
                transformed
                    .try_reserve_exact(mesh.vertices.len())
                    .map_err(|_| GpuError::Frame("streamed mesh allocation failed"))?;
                for v in &mesh.vertices {
                    let position = transform.translation + transform.rotation * (v.position * transform.scale);
                    let normal = (transform.rotation * (v.normal / transform.scale)).normalize_or_zero();
                    if !position.is_finite() || !normal.is_finite() {
                        return Err(GpuError::Frame("invalid streamed vertex"));
                    }
                    transformed.push(MeshVertex {
                        position: position.to_array(),
                        normal: normal.to_array(),
                        material: [v.color.x, v.color.y, v.color.z, 0.],
                        uv: v.uv.to_array(),
                        uv_mr: v.uv_mr.to_array(),
                        uv_emissive: v.uv_emissive.to_array(),
                        uv_normal: v.uv_normal.to_array(),
                        uv_occlusion: v.uv_occlusion.to_array(),
                        map_factors: v.map_factors,
                        alpha: v.alpha,
                        double_sided: u32::from(v.double_sided),
                        emissive: v.emissive.to_array(),
                        pbr: v.pbr,
                    });
                }
                vertices.extend_from_slice(&transformed);
                self.remove_instance(*entity);
                let bytes = transformed.capacity().saturating_mul(std::mem::size_of::<MeshVertex>());
                let budget = self.instance_budget.unwrap_or(64 * 1024 * 1024);
                if budget > 0 && bytes <= budget {
                    self.trim_instances(budget - bytes);
                    self.instance_vertices
                        .try_reserve(1)
                        .map_err(|_| GpuError::Frame("unable to grow streamed instance cache"))?;
                    self.instance_bytes += bytes;
                    self.instance_vertices.insert(
                        *entity,
                        CachedInstance {
                            name: Arc::clone(name),
                            transform: *transform,
                            vertices: transformed,
                            last_used: self.instance_clock,
                        },
                    );
                }
            }
            let cached = &self.cache[key];
            let mesh = &cached.mesh;
            indices.extend(mesh.indices.iter().map(|i| i + offset));
            if mesh.sections.is_empty() {
                draws.push(MeshDraw {
                    indices: first..indices.len() as u32,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                });
            } else {
                for section in &mesh.sections {
                    draws.push(MeshDraw {
                        indices: first + section.indices.start..first + section.indices.end,
                        alpha_mode: section.alpha_mode,
                        base_color: cached.texture(&section.base_color),
                        metallic_roughness: cached.texture(&section.metallic_roughness),
                        emissive: cached.texture(&section.emissive),
                        normal_map: cached.texture(&section.normal_map),
                        ambient_occlusion: cached.texture(&section.ambient_occlusion),
                    });
                }
            }
        }
        if self.decode_pool.is_some() {
            pending_mesh_decodes = self
                .active_asset_scratch
                .iter()
                .filter(|name| !self.cache.contains_key(name.as_ref()) && !self.rejected.contains(name.as_ref()))
                .count();
            deferred_mesh_decodes = self
                .active_asset_scratch
                .iter()
                .filter(|name| {
                    !self.cache.contains_key(name.as_ref())
                        && !self.rejected.contains(name.as_ref())
                        && !self.decode_tasks.contains_key(name.as_ref())
                        && !self.decoded_meshes.contains_key(name.as_ref())
                })
                .count();
        }
        if let Some((terrain, origin, lod)) = terrain {
            for region in terrain.regions().filter(|r| strides.contains_key(&r.id)) {
                let stride = strides[&region.id];
                let skirt = lod.map_or(0., |(_, settings, _)| settings.skirt_depth);
                let key = TerrainMeshKey {
                    fingerprint: terrain
                        .region_fingerprint(region.id)
                        .ok_or(GpuError::Frame("missing terrain signature"))?,
                    origin: origin.to_array().map(f64::to_bits),
                    stride,
                    skirt: skirt.to_bits(),
                };
                self.terrain_clock = self.terrain_clock.saturating_add(1);
                let hit = self.terrain_meshes.get(&region.id).is_some_and(|cached| cached.key == key);
                let uncached;
                let cached = if hit {
                    let cached = self.terrain_meshes.get_mut(&region.id).unwrap();
                    cached.last_used = self.terrain_clock;
                    &*cached
                } else {
                    let (vertices, indices) = build_partition_terrain_mesh(region, origin, stride, skirt)?;
                    self.remove_terrain_mesh(region.id);
                    let bytes = vertices
                        .capacity()
                        .saturating_mul(std::mem::size_of::<MeshVertex>())
                        .saturating_add(indices.capacity().saturating_mul(std::mem::size_of::<u32>()));
                    let budget = self.terrain_budget.unwrap_or(128 * 1024 * 1024);
                    let entry = CachedTerrainMesh { key, vertices, indices, last_used: self.terrain_clock };
                    if budget > 0 && bytes <= budget {
                        self.trim_terrain_meshes(budget - bytes);
                        self.terrain_meshes
                            .try_reserve(1)
                            .map_err(|_| GpuError::Frame("unable to grow streamed terrain cache"))?;
                        self.terrain_bytes += bytes;
                        self.terrain_meshes.insert(region.id, entry);
                        &self.terrain_meshes[&region.id]
                    } else {
                        uncached = entry;
                        &uncached
                    }
                };
                if cached.indices.is_empty() {
                    continue;
                }
                if vertices.len() + cached.vertices.len() > 2_000_000
                    || indices.len() + cached.indices.len() > 6_000_000
                    || draws.len() >= gv_assets::mesh::MAX_MESH_SECTIONS
                {
                    return Err(GpuError::Frame("streamed terrain exceeds renderer geometry or draw limits"));
                }
                let offset = vertices.len() as u32;
                let first = indices.len() as u32;
                vertices.extend_from_slice(&cached.vertices);
                indices.extend(cached.indices.iter().map(|i| i + offset));
                draws.push(MeshDraw {
                    indices: first..indices.len() as u32,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                });
            }
        }
        let mut geometry_spans = Vec::new();
        for voxels in voxels.into_iter().flatten() {
            if vertices.len().checked_add(voxels.vertices.len()).is_none_or(|n| n > 2_000_000)
                || indices.len().checked_add(voxels.indices.len()).is_none_or(|n| n > 6_000_000)
                || draws.len().checked_add(voxels.ranges.len()).is_none_or(|n| n > gv_assets::mesh::MAX_MESH_SECTIONS)
                || voxels.indices.iter().any(|&i| i as usize >= voxels.vertices.len())
            {
                return Err(GpuError::Frame("invalid scene geometry batch"));
            }
            let mut cursor = 0;
            for range in voxels.ranges.iter() {
                if range.start != cursor
                    || range.end <= cursor
                    || range.end as usize > voxels.indices.len()
                    || !range.end.is_multiple_of(3)
                {
                    return Err(GpuError::Frame("invalid scene geometry draw range"));
                }
                cursor = range.end;
            }
            if cursor as usize != voxels.indices.len() {
                return Err(GpuError::Frame("incomplete scene geometry draw ranges"));
            }
            let base = vertices.len() as u32;
            let first = indices.len() as u32;
            vertices.extend_from_slice(voxels.vertices);
            indices.extend(voxels.indices.iter().map(|i| i + base));
            for range in voxels.ranges.iter() {
                draws.push(MeshDraw {
                    indices: first + range.start..first + range.end,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                });
            }
            geometry_spans.push(GeometrySpan {
                vertices: base as usize..vertices.len(),
                indices: first as usize..indices.len(),
                ranges: voxels.ranges.try_to_vec()?,
                fingerprint: voxels.fingerprint(),
                index_fingerprint: voxels.index_fingerprint(),
            });
        }
        // Transforms may change while the ordered mesh identities and material
        // bindings remain stable. Verify topology separately before updating.
        let budget = self.snapshot_budget.unwrap_or(128 * 1024 * 1024);
        let track_batch = !indices.is_empty()
            && budget > 0
            && snapshot_bytes(vertices.capacity(), indices.capacity(), draws.len())
                .and_then(|bytes| bytes.checked_add(geometry_span_bytes(&geometry_spans, geometry_spans.capacity())?))
                .is_some_and(|bytes| bytes <= budget);
        let same_bindings = self.previous.as_ref().is_some_and(|previous| {
            previous.len() == instances.len()
                && previous.iter().zip(&instances).all(|((a, _, name_a, resident_a), (b, _, name_b, resident_b))| {
                    a == b && name_a == name_b && resident_a == resident_b
                })
        });
        let ranges = self
            .batch_snapshot
            .as_ref()
            .filter(|old| track_batch && same_bindings && old.draws.iter().eq(draws.iter().map(|draw| &draw.indices)))
            .and_then(|old| {
                Some((changed_ranges(&vertices, &old.vertices)?, changed_index_ranges(&indices, &old.indices)?))
            });
        let vertex_update = ranges.as_ref().is_some_and(|(vertices, _)| !vertices.is_empty());
        let index_update = ranges.as_ref().is_some_and(|(_, indices)| !indices.is_empty());
        let full_upload = ranges.is_none();
        let mut full_upload_bytes = 0;
        let mut partial_upload_bytes = 0;
        if let Some((ranges, index_ranges)) = ranges {
            partial_upload_bytes =
                ranges.iter().map(|range| range.len() * std::mem::size_of::<MeshVertex>()).sum::<usize>()
                    + index_ranges.iter().map(|range| range.len() * std::mem::size_of::<u32>()).sum::<usize>();
            let mut updates = Vec::new();
            updates
                .try_reserve_exact(index_ranges.len())
                .map_err(|_| GpuError::Frame("scene update allocation failed"))?;
            updates.extend(index_ranges.iter().map(|r| (r.start, &indices[r.clone()])));
            let mut vertex_ranges = Vec::new();
            vertex_ranges
                .try_reserve_exact(ranges.len())
                .map_err(|_| GpuError::Frame("scene update allocation failed"))?;
            vertex_ranges.extend(ranges.iter().map(|r| (r.start, &vertices[r.clone()])));
            renderer.update_mesh_index_ranges(&updates)?;
            renderer.update_mesh_vertex_ranges(&vertex_ranges)?;
            let snapshot = self.batch_snapshot.as_mut().unwrap();
            snapshot.vertices = vertices;
            snapshot.indices = indices;
        } else {
            let mut draw_ranges = Vec::new();
            if track_batch {
                draw_ranges
                    .try_reserve_exact(draws.len())
                    .map_err(|_| GpuError::Frame("scene snapshot allocation failed"))?;
                draw_ranges.extend(draws.iter().map(|draw| draw.indices.clone()));
            }
            let prefix = self.batch_snapshot.as_ref().map_or(0, |old| {
                old.vertices
                    .iter()
                    .zip(&vertices)
                    .take_while(|(a, b)| bytemuck::bytes_of(*a) == bytemuck::bytes_of(*b))
                    .count()
            });
            full_upload_bytes = renderer.upload_mesh_draws_with_prefix(&vertices, &indices, draws, prefix)?;
            self.batch_snapshot = track_batch.then_some(SceneBatchSnapshot { vertices, indices, draws: draw_ranges });
        }
        let count = instances.len();
        if let Some(previous) = self.previous.replace(instances) {
            self.retain_instance_scratch(previous);
        }
        self.synced_world_id = Some(world.id());
        self.synced_transform_revision = Some(world.component_revision::<Transform>());
        self.synced_parent_revision = Some(world.component_revision::<gv_ecs::hierarchy::Parent>());
        self.synced_mesh_asset_revision = Some(world.component_revision::<MeshAsset>());
        self.synced_stream_residency_revision = Some(stream.residency_revision());
        self.synced_terrain_revision = terrain.map(|(source, _, _)| source.content_revision());
        self.synced_terrain_origin = terrain.map(|(_, origin, _)| origin);
        self.last_sync_was_simple_unfiltered = simple_unfiltered_sync;
        self.prune_asset_names();
        self.terrain_key = terrain_key;
        self.geometry_key = geometry_key;
        self.geometry_spans = if self.batch_snapshot.is_some() { geometry_spans } else { Vec::new() };
        if self.scene_snapshot_bytes() > budget {
            self.batch_snapshot = None;
            self.geometry_spans = Vec::new();
        }
        std::mem::swap(&mut self.terrain_strides, &mut strides);
        strides.clear();
        self.terrain_strides_scratch = strides;
        if self.mesh_cache_budget.is_some() || self.mesh_cache_gpu_texture_budget.is_some() {
            self.trim_mesh_cache(self.mesh_cache_budget.unwrap_or(usize::MAX));
        }
        renderer.set_external_gpu_payload_bytes(self.cached_mesh_gpu_texture_bytes as u64)?;
        Ok(SceneUpdate {
            rebuilt: true,
            full_upload,
            full_upload_bytes,
            partial_upload_bytes,
            vertex_update,
            index_update,
            culled_instances,
            pending_mesh_decodes,
            deferred_mesh_decodes,
            mesh_uploads,
            mesh_upload_payload_bytes,
            decoded_mesh_staging_bytes: decoded_staging_bytes,
            mesh_cache_cpu_bytes: self.mesh_cache_cpu_bytes,
            instances: count,
            rejected,
        })
    }

    /// Limit retained CPU scene snapshots used for vertex-range updates.
    /// Zero disables snapshots and forces full uploads on scene changes.
    pub fn set_scene_snapshot_budget(&mut self, bytes: usize) {
        self.snapshot_budget = Some(bytes);
        if self.scene_snapshot_bytes() > bytes || bytes == 0 {
            self.batch_snapshot = None;
            self.geometry_spans = Vec::new();
        }
    }

    /// Retained vertex, index, draw-range and geometry-span capacity in bytes.
    pub fn scene_snapshot_bytes(&self) -> usize {
        let Some(snapshot) = self.batch_snapshot.as_ref() else { return 0 };
        snapshot_bytes(snapshot.vertices.capacity(), snapshot.indices.capacity(), snapshot.draws.capacity())
            .and_then(|bytes| {
                bytes.checked_add(geometry_span_bytes(&self.geometry_spans, self.geometry_spans.capacity())?)
            })
            .unwrap_or(usize::MAX)
    }

    /// Retained CPU payload capacity for cached mesh vertices, indices, section
    /// records and unique decoded material pixels. GPU allocations are excluded.
    pub fn mesh_cache_cpu_bytes(&self) -> usize {
        self.mesh_cache_cpu_bytes
    }

    /// Estimated GPU texel bytes retained by cached streamed mesh materials.
    /// Includes mip chains and excludes driver allocation alignment.
    pub fn cached_mesh_gpu_texture_bytes(&self) -> usize {
        self.cached_mesh_gpu_texture_bytes
    }

    /// Number of decoded mesh entries removed by CPU cache budget trimming.
    pub fn mesh_cache_evictions(&self) -> u64 {
        self.mesh_cache_evictions
    }

    /// Configured limit for retained decoded mesh and material CPU payload.
    pub fn mesh_cache_budget_bytes(&self) -> Option<usize> {
        self.mesh_cache_budget
    }

    /// Snapshot retained CPU payload and cached streamed material GPU texture
    /// estimates. In-flight worker allocations, GPU buffers and allocator
    /// overhead are excluded. Query on demand; pending decoded payloads are summed here.
    pub fn memory_usage(&self) -> PartitionSceneMemory {
        let decoded_meshes_waiting_upload =
            self.decoded_meshes.values().map(mesh_cpu_bytes).fold(0usize, usize::saturating_add);
        let decoded_mesh_assets = self.mesh_cache_cpu_bytes;
        let transformed_instances = self.instance_cache_bytes();
        let terrain_meshes = self.terrain_cache_bytes();
        let scene_snapshot = self.scene_snapshot_bytes();
        let previous_scene_instances = self
            .previous
            .as_ref()
            .map_or(0, |instances| instances.capacity().saturating_mul(std::mem::size_of::<SceneInstance>()));
        let scene_instance_scratch =
            self.instance_scratch.capacity().saturating_mul(std::mem::size_of::<SceneInstance>());
        let active_asset_scratch = self.active_asset_scratch.capacity().saturating_mul(std::mem::size_of::<Arc<str>>());
        let asset_name_cache =
            self.asset_names.capacity().saturating_mul(std::mem::size_of::<(String, Arc<str>)>()).saturating_add(
                self.asset_names
                    .iter()
                    .map(|(key, value)| key.capacity().saturating_add(value.len()))
                    .fold(0usize, usize::saturating_add),
            );
        let mesh_name_scratch = self
            .stale_mesh_names
            .capacity()
            .saturating_add(self.task_names_scratch.capacity())
            .saturating_add(self.ready_names_scratch.capacity())
            .saturating_mul(std::mem::size_of::<String>());
        let cache_eviction_scratch = self
            .mesh_eviction_scratch
            .capacity()
            .saturating_mul(std::mem::size_of::<(u64, String)>())
            .saturating_add(self.instance_eviction_scratch.capacity().saturating_mul(std::mem::size_of::<(
                u64,
                u64,
                Entity,
            )>()))
            .saturating_add(self.terrain_eviction_scratch.capacity().saturating_mul(std::mem::size_of::<(
                u64,
                i32,
                i32,
                gv_terrain::RegionId,
            )>()));
        let terrain_lod_scratch =
            self.terrain_strides_scratch.capacity().saturating_mul(std::mem::size_of::<(gv_terrain::RegionId, u32)>());
        let total_tracked_cpu_payload = decoded_mesh_assets
            .saturating_add(decoded_meshes_waiting_upload)
            .saturating_add(transformed_instances)
            .saturating_add(terrain_meshes)
            .saturating_add(scene_snapshot)
            .saturating_add(previous_scene_instances)
            .saturating_add(scene_instance_scratch)
            .saturating_add(active_asset_scratch)
            .saturating_add(asset_name_cache)
            .saturating_add(mesh_name_scratch)
            .saturating_add(cache_eviction_scratch)
            .saturating_add(terrain_lod_scratch);
        PartitionSceneMemory {
            mesh_cache_budget_bytes: self.mesh_cache_budget,
            mesh_cache_gpu_texture_budget_bytes: self.mesh_cache_gpu_texture_budget,
            decoded_mesh_staging_budget_bytes: self.decoded_mesh_staging_budget,
            mesh_upload_payload_budget_bytes: self.mesh_upload_payload_budget,
            cached_mesh_gpu_texture_bytes: self.cached_mesh_gpu_texture_bytes,
            mesh_cache_evictions: self.mesh_cache_evictions,
            instance_cache_budget_bytes: self.instance_budget.unwrap_or(64 * 1024 * 1024),
            instance_cache_evictions: self.instance_evictions,
            terrain_cache_budget_bytes: self.terrain_budget.unwrap_or(128 * 1024 * 1024),
            terrain_cache_evictions: self.terrain_evictions,
            scene_snapshot_budget_bytes: self.snapshot_budget.unwrap_or(128 * 1024 * 1024),
            decoded_mesh_assets,
            decoded_meshes_waiting_upload,
            transformed_instances,
            terrain_meshes,
            scene_snapshot,
            previous_scene_instances,
            scene_instance_scratch,
            active_asset_scratch,
            asset_name_cache,
            mesh_name_scratch,
            cache_eviction_scratch,
            terrain_lod_scratch,
            scene_instance_scratch_budget_bytes: self
                .instance_scratch_budget
                .unwrap_or(DEFAULT_INSTANCE_SCRATCH_BUDGET_BYTES),
            total_tracked_cpu_payload,
        }
    }

    /// Bound retained decoded mesh and material CPU payload capacity. The
    /// current GPU batch remains valid after eviction and is rebuilt as needed.
    /// Zero immediately evicts all decoded CPU mesh data.
    pub fn set_mesh_cache_budget(&mut self, bytes: usize) {
        self.mesh_cache_budget = Some(bytes);
        self.trim_mesh_cache(bytes);
        if bytes == 0 {
            self.cache = HashMap::new();
            self.mesh_cache_cpu_bytes = 0;
            self.cached_mesh_gpu_texture_bytes = 0;
        }
    }

    /// Remove the CPU cache limit. Existing evicted meshes are not reloaded
    /// until a later scene sync needs them.
    pub fn clear_mesh_cache_budget(&mut self) {
        self.mesh_cache_budget = None;
    }

    /// Bound GPU texture estimates held by the streamed mesh cache.
    /// Mip chains are included; one mesh may exceed the budget before LRU trim.
    /// Active renderer bind groups may keep textures alive until the next batch upload.
    pub fn set_mesh_cache_gpu_texture_budget(&mut self, bytes: usize) {
        self.mesh_cache_gpu_texture_budget = Some(bytes);
        self.trim_mesh_cache(self.mesh_cache_budget.unwrap_or(usize::MAX));
    }

    /// Remove the retained GPU texture budget without restoring evicted meshes.
    pub fn clear_mesh_cache_gpu_texture_budget(&mut self) {
        self.mesh_cache_gpu_texture_budget = None;
    }

    fn remove_terrain_mesh(&mut self, id: gv_terrain::RegionId) -> bool {
        if let Some(entry) = self.terrain_meshes.remove(&id) {
            self.terrain_bytes -= entry
                .vertices
                .capacity()
                .saturating_mul(std::mem::size_of::<MeshVertex>())
                .saturating_add(entry.indices.capacity().saturating_mul(std::mem::size_of::<u32>()));
            true
        } else {
            false
        }
    }

    fn trim_terrain_meshes(&mut self, target: usize) {
        if self.terrain_bytes <= target {
            return;
        }
        let mut victims = std::mem::take(&mut self.terrain_eviction_scratch);
        if !prepare_eviction_scratch(&mut victims, self.terrain_meshes.len()) {
            self.terrain_eviction_scratch = victims;
            return;
        }
        victims.extend(self.terrain_meshes.iter().map(|(&id, entry)| (entry.last_used, id.0.x, id.0.y, id)));
        victims.sort_unstable_by_key(|&(last_used, x, y, _)| (last_used, x, y));
        let mut evicted = false;
        for &(_, _, _, id) in &victims {
            if self.terrain_bytes <= target {
                break;
            }
            if self.remove_terrain_mesh(id) {
                evicted = true;
                self.terrain_evictions = self.terrain_evictions.saturating_add(1);
            }
        }
        if evicted {
            trim_sparse_map(&mut self.terrain_meshes);
        }
        victims.clear();
        bound_eviction_scratch(&mut victims);
        self.terrain_eviction_scratch = victims;
    }

    /// Reevaluate existing terrain LODs every `frames` sync calls. New regions
    /// are evaluated immediately. Camera jumps beyond the first LOD distance
    /// also force reevaluation. Values are clamped to 1..=60.
    pub fn set_terrain_lod_update_interval(&mut self, frames: u32) {
        self.lod_update_interval = Some(frames.clamp(1, 60));
        self.lod_tick = 0;
    }

    /// Set the CPU terrain geometry cache budget in bytes. Zero disables caching.
    pub fn set_terrain_cache_budget(&mut self, bytes: usize) {
        self.terrain_budget = Some(bytes);
        self.trim_terrain_meshes(bytes);
        if bytes == 0 {
            self.terrain_meshes = HashMap::new();
            self.terrain_bytes = 0;
        }
    }

    /// Retained terrain vertex and index allocation capacity in bytes.
    pub fn terrain_cache_bytes(&self) -> usize {
        self.terrain_bytes
    }

    fn remove_instance(&mut self, entity: Entity) -> bool {
        if let Some(entry) = self.instance_vertices.remove(&entity) {
            self.instance_bytes -= entry.vertices.capacity().saturating_mul(std::mem::size_of::<MeshVertex>());
            true
        } else {
            false
        }
    }

    fn trim_instances(&mut self, target: usize) {
        if self.instance_bytes <= target {
            return;
        }
        let mut victims = std::mem::take(&mut self.instance_eviction_scratch);
        if !prepare_eviction_scratch(&mut victims, self.instance_vertices.len()) {
            self.instance_eviction_scratch = victims;
            return;
        }
        victims.extend(self.instance_vertices.iter().map(|(&entity, entry)| (entry.last_used, entity.0, entity)));
        victims.sort_unstable_by_key(|&(last_used, id, _)| (last_used, id));
        let mut evicted = false;
        for &(_, _, entity) in &victims {
            if self.instance_bytes <= target {
                break;
            }
            if self.remove_instance(entity) {
                evicted = true;
                self.instance_evictions = self.instance_evictions.saturating_add(1);
            }
        }
        if evicted {
            trim_sparse_map(&mut self.instance_vertices);
        }
        victims.clear();
        bound_eviction_scratch(&mut victims);
        self.instance_eviction_scratch = victims;
    }

    /// Set the CPU transformed-vertex cache budget. Zero disables caching.
    pub fn set_instance_cache_budget(&mut self, bytes: usize) {
        self.instance_budget = Some(bytes);
        self.trim_instances(bytes);
        if bytes == 0 {
            self.instance_vertices = HashMap::new();
            self.instance_bytes = 0;
        }
    }

    /// Retained transformed vertex allocation capacity in bytes.
    pub fn instance_cache_bytes(&self) -> usize {
        self.instance_bytes
    }

    /// Release the batch and cached GPU textures before changing renderers.
    pub fn clear(&mut self, renderer: &mut ForwardRenderer) -> Result<(), GpuError> {
        renderer.upload_mesh(&[], &[])?;
        renderer.set_external_gpu_payload_bytes(0)?;
        *self = Self::default();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use gv_world::{
        partition::{Cell, CellManifest, WorldPartition},
        partition_entities::{encode, EntityRecord, PartitionEntities},
    };
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn projected_streamed_texture_cache_bytes_replace_without_overflow() {
        assert_eq!(projected_cached_texture_bytes(100, 30, 50).unwrap(), 120);
        assert!(projected_cached_texture_bytes(20, 30, 1).is_err());
        assert!(projected_cached_texture_bytes(usize::MAX, 0, 1).is_err());
    }

    #[test]
    fn switching_streams_invalidates_asset_dependent_scene_state() {
        let mut scene = PartitionScene::default();
        scene.bind_stream(1);
        scene.previous = Some(Vec::new());
        scene.instance_vertices.insert(
            Entity(1),
            CachedInstance {
                name: "mesh.obj".into(),
                transform: Transform::default(),
                vertices: Vec::new(),
                last_used: 0,
            },
        );
        scene.rejected.insert("broken.obj".into());
        scene.bind_stream(1);
        assert!(scene.previous.is_some());
        assert!(scene.instance_vertices.contains_key(&Entity(1)));
        scene.bind_stream(2);
        assert!(scene.previous.is_none());
        assert!(scene.instance_vertices.is_empty());
        assert!(scene.rejected.is_empty());
        assert_eq!(scene.instance_cache_bytes(), 0);
    }

    #[test]
    fn terrain_render_radius_uses_region_bounds() {
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        let region = TerrainRegion::new(RegionId(IVec2Compat { x: -1, y: 2 }), glam::UVec2::splat(65));
        assert!(region_in_range(&region, glam::DVec3::new(0., 1000., 160.), 0.));
        assert!(region_in_range(&region, glam::DVec3::new(3., 0., 124.), 5.));
        assert!(!region_in_range(&region, glam::DVec3::new(4., 0., 124.), 5.));
    }

    #[test]
    fn prepared_geometry_distinguishes_vertex_and_index_changes() {
        let vertices = vec![<MeshVertex as bytemuck::Zeroable>::zeroed(); 3];
        let mut moved = vertices.clone();
        moved[0].position[0] = 1.;
        let indices = [0, 1, 2];
        let reversed = [2, 1, 0];
        let make = |v, i| PreparedSceneGeometry::new(v, i, std::iter::once(0..3).collect()).unwrap();
        let a = make(&vertices, &indices);
        let b = make(&moved, &indices);
        let c = make(&vertices, &reversed);
        let borrowed = a.borrowed_view();
        let (SceneRanges::Contiguous(Cow::Borrowed(borrowed_ranges)), SceneRanges::Contiguous(original_ranges)) =
            (&borrowed.ranges, &a.0.ranges)
        else {
            panic!("prepared draw ranges should be borrowed")
        };
        assert_eq!(borrowed_ranges.as_ptr(), original_ranges.as_ptr());
        assert_ne!(a.fingerprint(), b.fingerprint());
        assert_eq!(a.0.index_fingerprint(), b.0.index_fingerprint());
        assert_ne!(a.0.index_fingerprint(), c.0.index_fingerprint());
    }

    #[cfg(feature = "voxel-surfaces")]
    #[test]
    fn voxel_draw_ranges_iterate_without_a_contiguous_copy() {
        let chunk = gv_voxel::surface::LodChunk { origin: glam::I64Vec3::ZERO, level: 0 };
        let chunks = [(chunk, 0..3), (chunk, 3..9)];
        let ranges = SceneRanges::VoxelChunks(&chunks);
        let contiguous_ranges = [0..3, 3..9];
        let vertices = [<MeshVertex as bytemuck::Zeroable>::zeroed(); 9];
        let indices = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let voxel_geometry = SceneGeometry {
            vertices: &vertices,
            indices: &indices,
            ranges: ranges.clone(),
            cached_fingerprint: None,
            cached_index_fingerprint: None,
        };
        let contiguous_geometry = SceneGeometry {
            vertices: &vertices,
            indices: &indices,
            ranges: SceneRanges::Contiguous(Cow::Borrowed(&contiguous_ranges)),
            cached_fingerprint: None,
            cached_index_fingerprint: None,
        };
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges.iter().cloned().collect::<Vec<_>>(), [0..3, 3..9]);
        assert_eq!(voxel_geometry.fingerprint(), contiguous_geometry.fingerprint());
    }

    #[test]
    fn index_ranges_are_triangle_aligned() {
        let old = vec![0; 90];
        let mut new = old.clone();
        new[1] = 1;
        new[9] = 2;
        new[84] = 3;
        assert_eq!(changed_index_ranges(&new, &old).unwrap(), vec![0..12, 84..87]);
        assert!(changed_index_ranges(&new[..87], &old).is_none());
    }

    #[test]
    fn snapshot_budget_calculation_is_checked() {
        assert_eq!(
            snapshot_bytes(2, 3, 1),
            Some(
                2 * std::mem::size_of::<MeshVertex>()
                    + 3 * std::mem::size_of::<u32>()
                    + std::mem::size_of::<std::ops::Range<u32>>()
            )
        );
        assert!(snapshot_bytes(usize::MAX, 1, 1).is_none());
    }

    #[test]
    fn terrain_cache_budget_accounts_for_vertices_and_indices() {
        use gv_terrain::{IVec2Compat, RegionId};
        let mut scene = PartitionScene::default();
        let vertex: MeshVertex = bytemuck::Zeroable::zeroed();
        let size = std::mem::size_of::<MeshVertex>() + 3 * std::mem::size_of::<u32>();
        let key = TerrainMeshKey { fingerprint: 1, origin: [0; 3], stride: 1, skirt: 0 };
        let a = RegionId(IVec2Compat { x: 0, y: 0 });
        let b = RegionId(IVec2Compat { x: 1, y: 0 });
        for (id, last_used) in [(a, 1), (b, 2)] {
            scene
                .terrain_meshes
                .insert(id, CachedTerrainMesh { key, vertices: vec![vertex], indices: vec![0; 3], last_used });
            scene.terrain_bytes += size;
        }
        scene.set_terrain_cache_budget(size);
        assert!(!scene.terrain_meshes.contains_key(&a));
        assert!(scene.terrain_meshes.contains_key(&b));
        assert_eq!(scene.terrain_cache_bytes(), size);
        scene.terrain_strides_scratch.try_reserve(2).unwrap();
        let scratch_capacity = scene.terrain_eviction_scratch.capacity();
        let memory = scene.memory_usage();
        assert!(memory.cache_eviction_scratch > 0);
        assert!(memory.terrain_lod_scratch > 0);
        assert!(memory.total_tracked_cpu_payload >= memory.cache_eviction_scratch + memory.terrain_lod_scratch);
        scene.set_terrain_cache_budget(0);
        assert_eq!(scene.terrain_eviction_scratch.capacity(), scratch_capacity);
        assert!(scene.terrain_meshes.is_empty());
        assert_eq!(scene.terrain_cache_bytes(), 0);
    }

    #[test]
    fn instance_cache_budget_evicts_least_recently_used() {
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        let mut scene = PartitionScene::default();
        let size = std::mem::size_of::<MeshVertex>();
        scene.set_instance_cache_budget(size * 2);
        let transform = Transform::default();
        let vertex: MeshVertex = bytemuck::Zeroable::zeroed();
        for entity in [a, b] {
            scene.instance_clock += 1;
            scene.instance_vertices.insert(
                entity,
                CachedInstance {
                    name: "mesh".into(),
                    transform,
                    vertices: vec![vertex],
                    last_used: scene.instance_clock,
                },
            );
            scene.instance_bytes += size;
        }
        scene.set_instance_cache_budget(size);
        assert!(scene.instance_vertices.contains_key(&b));
        assert!(!scene.instance_vertices.contains_key(&a));
        assert_eq!(scene.instance_cache_bytes(), size);
        let scratch_capacity = scene.instance_eviction_scratch.capacity();
        scene.set_instance_cache_budget(0);
        assert_eq!(scene.instance_eviction_scratch.capacity(), scratch_capacity);
        assert!(scene.instance_vertices.is_empty());
        assert_eq!(scene.instance_cache_bytes(), 0);
    }

    #[test]
    fn changed_vertex_ranges_coalesce_and_validate_lengths() {
        let vertex: MeshVertex = bytemuck::Zeroable::zeroed();
        let old = vec![vertex; 100];
        let mut new = old.clone();
        assert!(changed_ranges(&new, &old).unwrap().is_empty());
        new[1].position[0] = 1.;
        new[20].position[0] = 2.;
        new[80].position[0] = 3.;
        assert_eq!(changed_ranges(&new, &old).unwrap(), vec![1..21, 80..81]);
        assert!(changed_ranges(&new[..99], &old).is_none());
        let mut boundary = old.clone();
        boundary[63].position[0] = 1.;
        boundary[64].position[0] = 1.;
        boundary[99].position[0] = 1.;
        assert_eq!(changed_ranges(&boundary, &old).unwrap(), vec![63..65, 99..100]);
    }

    #[test]
    fn camera_jump_forces_lod_refresh() {
        let previous = Some(glam::DVec3::ZERO);
        assert!(camera_requires_lod_refresh(None, glam::DVec3::ZERO, 10.));
        assert!(!camera_requires_lod_refresh(previous, glam::DVec3::new(10., 0., 0.), 10.));
        assert!(camera_requires_lod_refresh(previous, glam::DVec3::new(0., 11., 0.), 10.));
    }

    #[test]
    fn terrain_frustum_keeps_skirts_and_rejects_invalid_settings() {
        let bounds = gv_terrain::TerrainBounds { min: glam::DVec3::ZERO, max: glam::DVec3::ONE };
        let mut planes = [glam::DVec4::new(0., -1., 0., -0.5); 6];
        assert!(!terrain_in_frustum_validated(Some(bounds), &planes, 0.));
        assert!(terrain_in_frustum_validated(Some(bounds), &planes, 1.));
        assert!(!terrain_in_frustum_validated(None, &planes, 1.));
        let invalid = gv_terrain::TerrainBounds { min: glam::DVec3::NAN, max: glam::DVec3::ONE };
        assert!(terrain_in_frustum_validated(Some(invalid), &planes, 1.));
        let varied = [
            glam::DVec4::new(1., 0.25, 0., 2.),
            glam::DVec4::new(-1., 0.5, 0.25, 1.),
            glam::DVec4::new(0.25, 1., -0.5, 0.75),
            glam::DVec4::new(0., -1., 0.25, 3.),
            glam::DVec4::new(0.5, 0.25, 1., 1.),
            glam::DVec4::new(-0.25, 0., -1., 2.),
        ];
        for i in -12i32..=12 {
            let center = glam::DVec3::new(f64::from(i) * 0.3, f64::from(i % 5) * 0.4, f64::from(i % 7) * -0.2);
            let extent = glam::DVec3::splat(0.2 + f64::from(i.abs() % 4) * 0.1);
            let bounds = gv_terrain::TerrainBounds { min: center - extent, max: center + extent };
            for skirt in [0., 0.5, 2.] {
                let mut expanded = bounds;
                expanded.min.y -= skirt;
                let expected = expanded.intersects_frustum(&varied).unwrap_or(true);
                assert_eq!(terrain_in_frustum_validated(Some(bounds), &varied, skirt), expected);
            }
        }
        let mut scene = PartitionScene::default();
        scene.set_terrain_frustum(Some(planes)).unwrap();
        planes[0] = glam::DVec4::ZERO;
        assert!(scene.set_terrain_frustum(Some(planes)).is_err());
        let origin = glam::DVec3::new(1000., 10., -2000.);
        scene.set_terrain_view_projection(glam::Mat4::IDENTITY, origin).unwrap();
        let translated = scene.terrain_frustum.unwrap();
        let point = origin + glam::DVec3::new(0., 0., 0.5);
        assert!(translated.iter().all(|p| p.truncate().dot(point) + p.w >= 0.));
        assert!(scene.set_terrain_view_projection(glam::Mat4::ZERO, origin).is_err());
        assert_eq!(scene.terrain_frustum, Some(translated));
        scene.set_terrain_frustum(None).unwrap();
    }

    #[test]
    fn terrain_range_retains_visible_regions_near_boundary() {
        let region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 0, y: 0 }),
            glam::UVec2::splat(65),
        );
        let camera = glam::DVec3::new(130., 0., 32.);
        assert!(!region_in_range_with_hysteresis(&region, camera, 64., 0.1, false));
        assert!(region_in_range_with_hysteresis(&region, camera, 64., 0.1, true));
        assert!(!region_in_range_with_hysteresis(&region, camera, 64., 0., true));
        assert!(!region_in_range_with_hysteresis(&region, glam::DVec3::new(140., 0., 32.), 64., 0.1, true));
    }

    #[test]
    fn terrain_lod_hysteresis_avoids_threshold_churn() {
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        let region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), glam::UVec2::splat(5));
        let lod = PartitionTerrainLod { first_distance: 10., max_stride: 4, skirt_depth: 2. };
        let at = |distance| glam::DVec3::new(4. + distance, 0., 0.);
        assert_eq!(lod.stride(&region, at(10.5), Some(1), 0.1), 1);
        assert_eq!(lod.stride(&region, at(11.1), Some(1), 0.1), 2);
        assert_eq!(lod.stride(&region, at(9.5), Some(2), 0.1), 2);
        assert_eq!(lod.stride(&region, at(8.9), Some(2), 0.1), 1);
        assert_eq!(lod.stride(&region, at(50.), Some(1), 0.1), 4);
        assert_eq!(lod.stride(&region, at(0.), Some(4), 0.1), 1);
        assert_eq!(lod.stride(&region, at(10.), None, 0.), 2);
    }

    #[test]
    fn terrain_lod_selects_strides_and_preserves_holes() {
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), glam::UVec2::splat(5));
        let lod = PartitionTerrainLod { first_distance: 10., max_stride: 4, skirt_depth: 2. };
        assert!(lod.valid());
        assert_eq!(lod.stride(&region, glam::DVec3::ZERO, None, 0.), 1);
        assert_eq!(lod.stride(&region, glam::DVec3::new(16., 0., 0.), None, 0.), 2);
        assert_eq!(lod.stride(&region, glam::DVec3::new(30., 0., 0.), None, 0.), 4);
        let (fine, fine_indices) = build_partition_terrain_mesh(&region, glam::DVec3::ZERO, 1, 0.).unwrap();
        assert_eq!((fine.len(), fine_indices.len()), (25, 96));
        let (coarse, coarse_indices) = build_partition_terrain_mesh(&region, glam::DVec3::ZERO, 2, 2.).unwrap();
        assert_eq!((coarse.len(), coarse_indices.len()), (41, 72));
        region.holes[1] = true;
        let (_, indices) = build_partition_terrain_mesh(&region, glam::DVec3::ZERO, 2, 0.).unwrap();
        assert_eq!(indices.len(), 18);
        assert!(build_partition_terrain_mesh(&region, glam::DVec3::ZERO, 3, 0.).is_err());
        assert!(!PartitionTerrainLod { max_stride: 3, ..lod }.valid());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn streamed_terrain_shares_scene_batch_and_rebuilds_on_origin_change() {
        use gv_terrain::{region_codec, IVec2Compat, RegionId, TerrainRegion};
        use gv_world::partition_terrain::PartitionTerrain;
        let path = std::env::temp_dir().join(format!(
            "gv-terrain-scene-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let region = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), glam::UVec2::splat(3));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([(
            "terrain".into(),
            region_codec::encode(&region).unwrap(),
        )]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            glam::DVec2::ZERO,
            2.,
            vec![(cell, CellManifest { assets: vec!["terrain".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 1, 1024, 512).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.asset("terrain").is_none() {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 1, 1).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut terrain = PartitionTerrain::new(3).unwrap();
        assert_eq!(terrain.sync(&stream, 1).activated.len(), 1);
        let gpu = crate::GpuContext::headless().unwrap();
        let mut renderer = ForwardRenderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let mut scene = PartitionScene::default();
        let mut world = World::new();
        let excluded = HashSet::new();
        let origin = glam::DVec3::ZERO;
        let initial = scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap();
        assert!(initial.rebuilt && initial.full_upload);
        {
            use crate::path_mesh::PathBatch;
            use crate::terrain_mesh::TerrainMaterial;
            use glam::DVec2;
            use gv_terrain::spline::{ribbon, Bezier};
            let path = Bezier { points: [DVec2::ZERO, DVec2::X, DVec2::X * 2., DVec2::X * 3.], width: [2., 2.] };
            let ribbon = ribbon(path, 1., origin, |_, _| 0.).unwrap();
            let material = TerrainMaterial { color: [0.3; 3], metallic: 0., roughness: 0.9 };
            let batch = PathBatch::build(&[ribbon], material, 2.).unwrap();
            let sync = |scene: &mut PartitionScene, renderer: &mut ForwardRenderer| {
                scene.sync_with_paths(renderer, &stream, &world, &excluded, Some((&terrain, origin)), &batch).unwrap()
            };
            assert!(sync(&mut scene, &mut renderer).rebuilt);
            assert!(!sync(&mut scene, &mut renderer).rebuilt);
            assert!(
                scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap().rebuilt
            );
        }
        assert!(!scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap().rebuilt);
        let shifted =
            scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, glam::DVec3::X).unwrap();
        assert!(shifted.rebuilt && shifted.vertex_update);
        let restored = scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap();
        assert!(restored.rebuilt && restored.vertex_update);
        let region_id = terrain.regions().next().unwrap().id;
        let cached_ptr = scene.terrain_meshes[&region_id].vertices.as_ptr();
        let entity = world.spawn();
        world.insert(entity, Transform::default());
        world.insert(entity, MeshAsset("missing.obj".into()));
        assert!(scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap().rebuilt);
        assert_eq!(scene.terrain_meshes[&region_id].vertices.as_ptr(), cached_ptr);
        world.despawn(entity);

        assert!(
            scene
                .sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, glam::DVec3::X)
                .unwrap()
                .rebuilt
        );
        let lod = PartitionTerrainLod { first_distance: 10., max_stride: 2, skirt_depth: 1. };
        let sync_lod = |scene: &mut PartitionScene, renderer: &mut ForwardRenderer, x: f64| {
            scene
                .sync_with_terrain_lod_hysteresis(
                    renderer,
                    &stream,
                    &world,
                    &excluded,
                    &terrain,
                    origin,
                    glam::DVec3::new(x, 0., 0.),
                    lod,
                    0.1,
                )
                .unwrap()
                .rebuilt
        };
        assert!(sync_lod(&mut scene, &mut renderer, 0.));
        assert!(!sync_lod(&mut scene, &mut renderer, 12.5));
        assert!(sync_lod(&mut scene, &mut renderer, 13.1));
        assert!(!sync_lod(&mut scene, &mut renderer, 11.5));
        assert!(sync_lod(&mut scene, &mut renderer, 10.9));
        scene.set_terrain_lod_update_interval(3);
        sync_lod(&mut scene, &mut renderer, 9.9);
        let initial_stride = scene.terrain_strides[&region_id];
        sync_lod(&mut scene, &mut renderer, 13.1);
        sync_lod(&mut scene, &mut renderer, 13.1);
        assert_eq!(scene.terrain_strides[&region_id], initial_stride);
        sync_lod(&mut scene, &mut renderer, 13.1);
        assert!(scene.terrain_strides[&region_id] > initial_stride);
        sync_lod(&mut scene, &mut renderer, 0.);
        assert_eq!(scene.terrain_strides[&region_id], initial_stride);
        scene.set_terrain_lod_update_interval(1);
        assert!(scene.scene_snapshot_bytes() > 0);
        scene.set_scene_snapshot_budget(0);
        assert_eq!(scene.scene_snapshot_bytes(), 0);
        let full =
            scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, glam::DVec3::X).unwrap();
        assert!(full.rebuilt && !full.vertex_update);
        scene.set_scene_snapshot_budget(128 * 1024 * 1024);
        let restored = scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap();
        assert!(restored.rebuilt && !restored.vertex_update);
        assert!(scene.scene_snapshot_bytes() > 0);
        scene.set_terrain_cache_budget(0);
        assert_eq!(scene.terrain_cache_bytes(), 0);
        assert!(
            scene
                .sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, glam::DVec3::X)
                .unwrap()
                .rebuilt
        );
        assert_eq!(scene.terrain_cache_bytes(), 0);
        scene.clear(&mut renderer).unwrap();
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn streamed_mesh_reaches_forward_renderer() {
        use gv_render::{Camera, RenderBackend, RenderGraph};
        use wgpu::*;
        let path = std::env::temp_dir().join(format!(
            "gv-scene-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let record = EntityRecord {
            id: 1,
            position: glam::DVec3::ZERO,
            rotation: glam::Quat::IDENTITY,
            scale: Vec3::ONE,
            mesh: Some("triangle.obj".into()),
        };
        let region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 10, y: 10 }),
            glam::UVec2::splat(3),
        );
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([
            ("terrain".into(), gv_terrain::region_codec::encode(&region).unwrap()),
            ("entities".into(), encode(&[record]).unwrap()),
            ("triangle.obj".into(), b"v -0.8 -0.8 0.5\nv 0.8 -0.8 0.5\nv 0 0.8 0.5\nf 1 2 3\n".to_vec()),
        ]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            glam::DVec2::ZERO,
            64.,
            vec![(
                cell,
                CellManifest {
                    assets: vec!["entities".into(), "triangle.obj".into(), "terrain".into()],
                    ..Default::default()
                },
            )],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 3, 4096, 2048).unwrap();
        let mut world = World::new();
        let mut entities = PartitionEntities::default();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.asset("triangle.obj").is_none()
            || stream.asset("entities").is_none()
            || stream.asset("terrain").is_none()
        {
            assert!(Instant::now() < deadline);
            stream.update(&[cell], 3, 3).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(entities.sync(&stream, &mut world, glam::DVec3::ZERO, 1).unwrap().spawned, 1);
        let gpu = crate::GpuContext::headless().unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let mut scene = PartitionScene::default();
        assert!(scene.sync(&mut renderer, &stream, &world).unwrap().rebuilt);
        assert!(!scene.sync(&mut renderer, &stream, &world).unwrap().rebuilt);
        let entity = entities.entity(1).unwrap();
        let cached_ptr = scene.instance_vertices[&entity].vertices.as_ptr();
        let mut terrain = gv_world::partition_terrain::PartitionTerrain::new(3).unwrap();
        assert_eq!(terrain.sync(&stream, 1).activated.len(), 1);
        let excluded = HashSet::new();
        let origin = glam::DVec3::ZERO;
        assert!(scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap().rebuilt);
        #[cfg(feature = "voxel-surfaces")]
        {
            use crate::voxel_surface::{VoxelBatch, VoxelMaterial};
            use gv_voxel::surface::{LodChunk, SurfaceMesh};
            let chunk = LodChunk { origin: glam::I64Vec3::ZERO, level: 0 };
            let mesh =
                SurfaceMesh { positions: vec![[0., 0., 0.], [0., 0., 1.], [1., 0., 0.]], indices: vec![0, 1, 2] };
            let material = VoxelMaterial { color: [0.5; 3], metallic: 0., roughness: 0.8, uv_meters: 4. };
            let mut batch = VoxelBatch::build(&[(chunk, mesh)], origin, material).unwrap();
            let sync = |scene: &mut PartitionScene,
                        renderer: &mut ForwardRenderer,
                        batch: &crate::voxel_surface::VoxelBatch| {
                scene.sync_with_voxels(renderer, &stream, &world, &excluded, Some((&terrain, origin)), batch).unwrap()
            };
            assert!(sync(&mut scene, &mut renderer, &batch).rebuilt);
            assert!(!sync(&mut scene, &mut renderer, &batch).rebuilt);
            batch.vertices[0].position[1] += 0.1;
            let changed = sync(&mut scene, &mut renderer, &batch);
            assert!(changed.rebuilt && changed.vertex_update && !changed.full_upload);
            assert!(changed.partial_upload_bytes >= std::mem::size_of::<MeshVertex>());
            assert_eq!(changed.full_upload_bytes, 0);
            batch.indices.swap(0, 1);
            let topology = sync(&mut scene, &mut renderer, &batch);
            assert!(topology.rebuilt && !topology.vertex_update && topology.index_update);
            assert_eq!(topology.partial_upload_bytes, 3 * std::mem::size_of::<u32>());
            let detail = SceneTerrainDetail {
                camera: origin,
                lod: PartitionTerrainLod { first_distance: 16., max_stride: 2, skirt_depth: 1. },
                hysteresis: 0.1,
                radius: Some(1000.),
            };
            let path = gv_terrain::spline::Bezier {
                points: [glam::DVec2::ZERO, glam::DVec2::X, glam::DVec2::X * 2., glam::DVec2::X * 3.],
                width: [2., 2.],
            };
            let ribbon = gv_terrain::spline::ribbon(path, 1., origin, |_, _| 0.).unwrap();
            let paths = crate::path_mesh::PathBatch::build(
                &[ribbon],
                crate::terrain_mesh::TerrainMaterial { color: [0.3; 3], metallic: 0., roughness: 0.9 },
                2.,
            )
            .unwrap();
            let combined = |scene: &mut PartitionScene, renderer: &mut ForwardRenderer| {
                scene
                    .sync_with_paths_voxels_and_terrain_detail(
                        renderer, &stream, &world, &excluded, &terrain, origin, detail, &paths, &batch,
                    )
                    .unwrap()
            };
            assert!(combined(&mut scene, &mut renderer).rebuilt);
            assert!(!combined(&mut scene, &mut renderer).rebuilt);
            let prepared = [
                PreparedSceneGeometry::new(&paths.vertices, &paths.indices, paths.paths.clone()).unwrap(),
                PreparedSceneGeometry::new(
                    &batch.vertices,
                    &batch.indices,
                    batch.chunks.iter().map(|(_, r)| r.clone()).collect(),
                )
                .unwrap(),
            ];
            let reused = scene
                .sync_with_prepared_geometry(
                    &mut renderer,
                    &stream,
                    &world,
                    &excluded,
                    &terrain,
                    origin,
                    detail,
                    &prepared,
                )
                .unwrap();
            assert!(!reused.rebuilt);
            let detailed = |scene: &mut PartitionScene, renderer: &mut ForwardRenderer, detail| {
                scene.sync_with_voxels_and_terrain_detail(
                    renderer, &stream, &world, &excluded, &terrain, origin, detail, &batch,
                )
            };
            assert!(detailed(&mut scene, &mut renderer, detail).unwrap().rebuilt);
            assert!(!detailed(&mut scene, &mut renderer, detail).unwrap().rebuilt);
            assert!(detailed(&mut scene, &mut renderer, SceneTerrainDetail { radius: Some(-1.), ..detail }).is_err());
            assert!(
                scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap().rebuilt
            );
        }
        let shifted =
            scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, glam::DVec3::X).unwrap();
        assert!(shifted.vertex_update);
        assert!(
            scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap().vertex_update
        );
        assert_eq!(scene.instance_vertices[&entity].vertices.as_ptr(), cached_ptr);
        world.get_mut::<Transform>(entity).unwrap().translation.x += 0.1;
        let moved = scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap();
        assert!(moved.rebuilt && moved.vertex_update);
        world.get_mut::<MeshAsset>(entity).unwrap().0 = "missing.obj".into();
        let changed = scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap();
        assert!(changed.rebuilt && !changed.vertex_update);
        world.get_mut::<MeshAsset>(entity).unwrap().0 = "triangle.obj".into();
        world.get_mut::<Transform>(entity).unwrap().translation.x -= 0.1;
        scene.sync_with_terrain(&mut renderer, &stream, &world, &excluded, &terrain, origin).unwrap();
        let output = renderer.gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let capture = |renderer: &mut ForwardRenderer| {
            let mut frame = renderer.frame(&view);
            frame
                .begin_frame(Camera { view: glam::Mat4::IDENTITY, projection: glam::Mat4::IDENTITY, position: Vec3::Z })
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
                output.as_image_copy(),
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
            let pixel = bytes[32 * 256 + 32 * 4..][..4].to_vec();
            drop(bytes);
            read.unmap();
            pixel
        };
        let drawn = capture(&mut renderer);
        scene.clear(&mut renderer).unwrap();
        let empty = capture(&mut renderer);
        assert_ne!(drawn, empty);
        entities.clear(&mut world);
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }
}
