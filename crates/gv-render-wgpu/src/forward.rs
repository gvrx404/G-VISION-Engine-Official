use crate::ambient_occlusion::{AmbientOcclusion, AmbientOcclusionConfig, AoTarget};
use crate::auto_exposure::{AutoExposure, AutoExposureConfig};
use crate::bloom::{Bloom, BloomConfig, BloomTargets};
use crate::clustered_lights::ClusteredLights;
use crate::color_grading::{ColorGrade, ColorGrading};
use crate::environment::EnvironmentLighting;
use crate::gpu_culling::BoxCompaction;
use crate::gpu_lod::GpuLodSelector;
use crate::material_table::{MaterialTable, PbrMap};
use crate::mips::MipmapGenerator;
use crate::screen_reflections::{ReflectionConfig, ReflectionTarget, ScreenReflections};
use crate::shadow_atlas::LocalShadowAtlas;
use crate::shadow_cascades::{CascadeReceiver, CascadeShadowMap};
use crate::sky::Sky;
use crate::temporal_aa::{TemporalAA, TemporalConfig, TemporalTargets};
use crate::transient_textures::{texture_bytes, texture_class_bytes, TextureClass, TransientTextures};
use crate::underwater::{Underwater, UnderwaterConfig};
use crate::volumetric_clouds::{CloudConfig, VolumetricClouds};
use crate::volumetric_fog::{FogConfig, VolumetricFog};
use crate::{depth_pyramid::DepthPyramid, occlusion::OcclusionFilter};
use crate::{GpuContext, GpuError};
use gv_assets::mesh::AlphaMode;
use gv_render::forward_plan::{forward_schedule, ForwardPass};
use gv_render::frame_graph::{FrameGraph, ResourceDesc};
use gv_render::shadow_cascades::{build_cascades_with_overlap, CascadeConfig};
use gv_render::{Camera, RenderBackend, RenderGraph};
use wgpu::*;

mod point_shadows;
pub use point_shadows::PointShadowConfig;
pub(crate) use point_shadows::PointShadows;

pub const SCENE: &str = concat!(
    include_str!("scene.wgsl"),
    "\n",
    include_str!("cascade_scene_bindings.wgsl"),
    "\n",
    include_str!("cascade_sampling.wgsl"),
    "\n",
    include_str!("local_shadow_sampling.wgsl"),
    "\n",
    include_str!("spot_scene.wgsl"),
    "\n",
    include_str!("cluster_shadow.wgsl"),
    "\n",
    include_str!("environment.wgsl")
);
pub const POST: &str = include_str!("post.wgsl");
pub const SPRITES: &str = include_str!("sprites.wgsl");
const INDEXED_MATERIALS: &str = r#"
struct IndexedMaterial {
    base: vec4f,
    factors: vec4f,
    layer: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(3) @binding(0) var<storage, read> material_records: array<IndexedMaterial>;
@group(3) @binding(1) var material_colors: texture_2d_array<f32>;
@group(3) @binding(2) var material_sampler: sampler;
fn indexed_color(uv: vec2f, id: u32) -> vec4f {
    let m = material_records[id];
    return textureSample(material_colors, material_sampler, uv, i32(m.layer)) * m.base;
}
"#;
const INDEXED_PBR_MAPS: &str = r#"
@group(3) @binding(3) var indexed_mr: texture_2d_array<f32>;
@group(3) @binding(4) var indexed_normal: texture_2d_array<f32>;
@group(3) @binding(5) var indexed_emissive: texture_2d_array<f32>;
@group(3) @binding(6) var indexed_ao: texture_2d_array<f32>;
fn map_mr(uv: vec2f, id: u32) -> vec4f {
    let m = material_records[id];
    return select(vec4f(1.), textureSample(indexed_mr, material_sampler, uv, i32(m.layer)), (m.pad0 & 1u) != 0u);
}
fn map_normal(uv: vec2f, id: u32, fallback: vec4f) -> vec4f {
    let m = material_records[id];
    return select(fallback, textureSample(indexed_normal, material_sampler, uv, i32(m.layer)), (m.pad0 & 2u) != 0u);
}
fn map_emissive(uv: vec2f, id: u32) -> vec4f {
    let m = material_records[id];
    return select(vec4f(1.), textureSample(indexed_emissive, material_sampler, uv, i32(m.layer)), (m.pad0 & 4u) != 0u);
}
fn map_ao(uv: vec2f, id: u32) -> vec4f {
    let m = material_records[id];
    return select(vec4f(1.), textureSample(indexed_ao, material_sampler, uv, i32(m.layer)), (m.pad0 & 8u) != 0u);
}
"#;
const HDR: TextureFormat = TextureFormat::Rgba16Float;
const DEPTH: TextureFormat = TextureFormat::Depth32Float;
const SUN_SHADOW_RESOLUTION: u32 = 2048;
const LIMIT: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoxInstance {
    pub center: [f32; 3],
    pub half_size: [f32; 3],
    /// Linear RGB and emission multiplier.
    pub material: [f32; 4],
    /// Unit quaternion in XYZW order.
    pub rotation: [f32; 4],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoxVisibilityStats {
    pub total: u32,
    pub opaque: u32,
    pub shadow: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshVisibilityStats {
    pub total: usize,
    pub opaque: usize,
    pub shadow: usize,
}

/// GPU allocation sizes for the active forward mesh batch's geometry buffers.
/// Material textures, transient attachments and driver allocations are excluded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshBufferMemory {
    pub vertex_bytes: u64,
    pub previous_position_bytes: u64,
    pub index_bytes: u64,
}

impl MeshBufferMemory {
    pub fn total_bytes(self) -> u64 {
        self.vertex_bytes.saturating_add(self.previous_position_bytes).saturating_add(self.index_bytes)
    }
}

fn reusable_mesh_buffer(buffer: &Buffer, required_bytes: u64) -> bool {
    let retained_limit = required_bytes.saturating_mul(2).max(4);
    buffer.size() >= required_bytes && buffer.size() <= retained_limit
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToneMapper {
    #[default]
    Filmic,
    Reinhard,
    Linear,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub material: [f32; 4],
    pub uv: [f32; 2],
    /// Opacity and alpha cutoff for glTF MASK materials.
    pub alpha: [f32; 2],
    pub double_sided: u32,
    pub emissive: [f32; 3],
    pub pbr: [f32; 2],
    pub uv_mr: [f32; 2],
    pub uv_emissive: [f32; 2],
    pub uv_normal: [f32; 2],
    pub uv_occlusion: [f32; 2],
    pub map_factors: [f32; 2],
}

impl MeshVertex {
    /// Reject non-finite attributes before uploading to GPU buffers.
    fn is_finite(&self) -> bool {
        self.position
            .iter()
            .chain(&self.normal)
            .chain(&self.material)
            .chain(&self.uv)
            .chain(&self.alpha)
            .chain(&self.emissive)
            .chain(&self.pbr)
            .chain(&self.uv_mr)
            .chain(&self.uv_emissive)
            .chain(&self.uv_normal)
            .chain(&self.uv_occlusion)
            .chain(&self.map_factors)
            .all(|v| v.is_finite())
    }

    /// Enable camera-distance taper toward a shared root in the mesh vertex shader.
    /// Reserves the metallic/roughness, emissive and occlusion UV channels.
    pub fn set_distance_taper(&mut self, root: [f32; 3], start: f32, end: f32) -> bool {
        if root.iter().any(|v| !v.is_finite()) || !start.is_finite() || !end.is_finite() || start < 0. || end <= start {
            return false;
        }
        self.double_sided |= 1 << 31;
        self.uv_mr = [root[0], root[2]];
        self.uv_emissive = [root[1], start];
        self.uv_occlusion[0] = end;
        true
    }
}

pub struct MeshDraw {
    pub indices: std::ops::Range<u32>,
    pub alpha_mode: AlphaMode,
    pub base_color: Option<MeshTexture>,
    pub metallic_roughness: Option<MeshTexture>,
    pub emissive: Option<MeshTexture>,
    pub normal_map: Option<MeshTexture>,
    pub ambient_occlusion: Option<MeshTexture>,
}

#[cfg(test)]
mod vertex_validation_tests {
    use super::MeshVertex;
    use bytemuck::Zeroable;

    #[test]
    fn rejects_nonfinite_vertex_attributes() {
        let vertex = MeshVertex::zeroed();
        assert!(vertex.is_finite());
        let invalid = [
            MeshVertex { position: [f32::NAN, 0., 0.], ..vertex },
            MeshVertex { normal: [0., f32::INFINITY, 0.], ..vertex },
            MeshVertex { uv_normal: [f32::NAN, 0.], ..vertex },
            MeshVertex { emissive: [0., 0., f32::NEG_INFINITY], ..vertex },
            MeshVertex { map_factors: [0., f32::NAN], ..vertex },
        ];
        assert!(invalid.iter().all(|vertex| !vertex.is_finite()));
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub position: glam::Vec3,
    pub radiance: glam::Vec3,
    pub radius: f32,
}

const MAX_RADIANT_MAGNITUDE: f32 = 1000.;

impl PointLight {
    /// Create an isotropic light from luminous flux in lumens.
    pub fn from_lumens(position: glam::Vec3, color: glam::Vec3, lumens: f32, radius: f32) -> Result<Self, GpuError> {
        let radiance = gv_render::photometry::point_lumens(lumens, color)
            .map_err(|_| GpuError::Frame("invalid point light photometry"))?;
        let light = Self { position, radiance, radius };
        if !valid_point_light(&light) {
            return Err(GpuError::Frame("point light exceeds renderer limits"));
        }
        Ok(light)
    }
}

fn valid_point_light(light: &PointLight) -> bool {
    light.position.is_finite()
        && light.position.abs().max_element() <= 1_000_000.
        && light.radiance.is_finite()
        && light.radiance.min_element() >= 0.
        && light.radiance.max_element() <= MAX_RADIANT_MAGNITUDE
        && light.radius.is_finite()
        && (0.01..=1_000.).contains(&light.radius)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    pub position: glam::Vec3,
    /// Unit vector pointing out from the light toward the lit region.
    pub direction: glam::Vec3,
    pub radiance: glam::Vec3,
    pub range: f32,
    pub inner_angle: f32,
    pub outer_angle: f32,
}

impl SpotLight {
    /// Create a smooth-cone light from luminous flux in lumens. Angles are radians.
    pub fn from_lumens(
        position: glam::Vec3,
        direction: glam::Vec3,
        color: glam::Vec3,
        lumens: f32,
        range: f32,
        inner_angle: f32,
        outer_angle: f32,
    ) -> Result<Self, GpuError> {
        let radiance = gv_render::photometry::spot_lumens(lumens, color, inner_angle, outer_angle)
            .map_err(|_| GpuError::Frame("invalid spot light photometry"))?;
        let light = Self { position, direction, radiance, range, inner_angle, outer_angle };
        if !valid_spot_light(&light) {
            return Err(GpuError::Frame("spot light exceeds renderer limits"));
        }
        Ok(Self { direction: direction.normalize(), ..light })
    }
}

fn spot_shadow_geometry(light: Option<SpotLight>) -> Option<(glam::Vec3, glam::Vec3, f32, f32)> {
    light.map(|l| (l.position, l.direction, l.range, l.outer_angle))
}

fn valid_spot_light(light: &SpotLight) -> bool {
    light.position.is_finite()
        && light.position.abs().max_element() <= 1_000_000.
        && light.direction.is_finite()
        && light.direction.length_squared().is_finite()
        && light.direction.length_squared() >= 0.000001
        && light.radiance.is_finite()
        && light.radiance.min_element() >= 0.
        && light.radiance.max_element() <= MAX_RADIANT_MAGNITUDE
        && light.range.is_finite()
        && (0.01..=1_000.).contains(&light.range)
        && light.inner_angle.is_finite()
        && (0.01..=1.5).contains(&light.inner_angle)
        && light.outer_angle.is_finite()
        && light.outer_angle >= light.inner_angle + 0.01
        && light.outer_angle <= 1.55
}

#[derive(Clone)]
pub struct MeshTexture {
    identity: std::sync::Arc<()>,
    _image: Texture,
    view: TextureView,
    sampler: Sampler,
    payload_bytes: u64,
}

impl MeshTexture {
    /// Estimated RGBA8 texel payload across the allocated mip chain.
    pub fn estimated_gpu_payload_bytes(&self) -> u64 {
        self.payload_bytes
    }
}

#[derive(Clone)]
struct MeshBatchDraw {
    material_id: u32,
    indices: std::ops::Range<u32>,
    bounds: (glam::Vec3, glam::Vec3),
    transparent: bool,
    vertex_range: std::ops::Range<usize>,
    color: Option<BindGroup>,
    transparent_color: Option<BindGroup>,
    shadow: Option<BindGroup>,
}

fn common_index_prefix(indices: &[u32], previous: &[u32]) -> usize {
    const BLOCK: usize = 256;
    let mut prefix = 0;
    for (new, old) in indices.as_chunks::<BLOCK>().0.iter().zip(previous.as_chunks::<BLOCK>().0.iter()) {
        if new != old {
            break;
        }
        prefix += BLOCK;
    }
    prefix + indices[prefix..].iter().zip(&previous[prefix..]).take_while(|(a, b)| a == b).count()
}

fn sort_indices_far_to_near(indices: &mut [usize], view: glam::Mat4, center: impl Fn(usize) -> glam::Vec3) {
    indices.sort_by(|&a, &b| {
        view.transform_point3(center(a)).z.total_cmp(&view.transform_point3(center(b)).z).then(a.cmp(&b))
    });
}

// Previously validated indices remain valid when the vertex count does not shrink.
fn valid_mesh_indices(indices: &[u32], vertex_count: usize, old: Option<(&[u32], usize)>) -> bool {
    let checked = old
        .filter(|(_, count)| *count <= vertex_count)
        .map_or(0, |(previous, _)| common_index_prefix(indices, previous));
    indices[checked..].iter().all(|&i| (i as usize) < vertex_count)
}

struct MeshBatch {
    vertices: Buffer,
    previous_positions: Buffer,
    vertex_count: usize,
    current_positions: Vec<[f32; 3]>,
    motion_pending: bool,
    motion_ranges: Vec<std::ops::Range<usize>>,
    index_data: Vec<u32>,
    indices: Buffer,
    draws: Vec<MeshBatchDraw>,
    bounds_tree: Option<gv_render::bounds_tree::BoundsTree>,
    bounds_scratch: Vec<(glam::Vec3, glam::Vec3)>,
    bounds_updates: Vec<(usize, glam::Vec3, glam::Vec3)>,
    bounds_query: gv_render::bounds_tree::BoundsQueryScratch,
    camera_key: Option<glam::Mat4>,
    shadow_key: Option<glam::Mat4>,
    camera_visible: Vec<bool>,
    shadow_visible: Vec<bool>,
    transparent_order: Vec<usize>,
    skin_target: Option<crate::skinning::SkinMeshTarget>,
    skin_pending: bool,
}

impl MeshBatch {
    fn refit_bounds(&mut self) {
        self.camera_key = None;
        self.shadow_key = None;
        if let Some(tree) = &mut self.bounds_tree {
            self.bounds_scratch.clear();
            self.bounds_scratch.extend(self.draws.iter().map(|draw| draw.bounds));
            if !tree.refit(&self.bounds_scratch) {
                self.bounds_tree = None;
            }
        }
    }

    fn refit_changed_bounds(&mut self) {
        self.camera_key = None;
        self.shadow_key = None;
        if let Some(tree) = &mut self.bounds_tree {
            if !tree.refit_changed(&self.bounds_updates, &mut self.bounds_query) {
                self.bounds_tree = None;
            }
        }
        self.bounds_updates.clear();
    }

    fn visibility_into(&self, matrix: glam::Mat4, output: &mut Vec<bool>) -> Result<(), GpuError> {
        let frustum = gv_render::frustum::Frustum::from_matrix(matrix);
        if let (Some(tree), Some(frustum)) = (&self.bounds_tree, frustum) {
            if !tree.try_visibility_into(&frustum, output) {
                return Err(GpuError::Frame("mesh visibility allocation failed"));
            }
        } else {
            output.clear();
            output.try_reserve(self.draws.len()).map_err(|_| GpuError::Frame("mesh visibility allocation failed"))?;
            output.extend(
                self.draws.iter().map(|draw| frustum.is_none_or(|f| f.intersects_aabb(draw.bounds.0, draw.bounds.1))),
            );
        }
        Ok(())
    }

    fn update_visibility(&mut self, camera: glam::Mat4, shadow: glam::Mat4) -> Result<(), GpuError> {
        if self.camera_key != Some(camera) {
            let mut visible = std::mem::take(&mut self.camera_visible);
            let result = self.visibility_into(camera, &mut visible);
            self.camera_visible = visible;
            result?;
            self.camera_key = Some(camera);
        }
        if self.shadow_key != Some(shadow) {
            let mut visible = std::mem::take(&mut self.shadow_visible);
            let result = self.visibility_into(shadow, &mut visible);
            self.shadow_visible = visible;
            result?;
            self.shadow_key = Some(shadow);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Shadow,
    Opaque,
    Sprites,
    Tonemap,
    Mesh,
    TransparentMesh,
    MeshShadow,
    Billboard,
}

fn pipeline(gpu: &GpuContext, source: &str, format: TextureFormat, stage: Stage) -> Result<RenderPipeline, GpuError> {
    let sprites = stage == Stage::Sprites;
    let mesh = matches!(stage, Stage::Mesh | Stage::TransparentMesh | Stage::MeshShadow);
    let transparent_mesh = stage == Stage::TransparentMesh;
    let geometry = matches!(stage, Stage::Opaque | Stage::Shadow | Stage::Mesh | Stage::MeshShadow | Stage::Billboard);
    let label = match stage {
        Stage::Shadow => "shadow",
        Stage::Opaque => "opaque",
        Stage::Sprites => "sprites",
        Stage::Tonemap => "tonemap",
        Stage::Mesh => "mesh",
        Stage::TransparentMesh => "transparent mesh",
        Stage::MeshShadow => "mesh shadow",
        Stage::Billboard => "box billboard",
    };
    let module = gpu.shader(label, source)?;
    let internal = gpu.device.push_error_scope(ErrorFilter::Internal);
    let validation = gpu.device.push_error_scope(ErrorFilter::Validation);
    let layouts = [Some(VertexBufferLayout {
        array_stride: std::mem::size_of::<BoxInstance>() as u64,
        step_mode: VertexStepMode::Instance,
        attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x4,3=>Float32x4],
    })];
    let mesh_layout = [
        Some(VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x4,3=>Float32x2,4=>Float32x2,5=>Uint32,6=>Float32x3,7=>Float32x2,8=>Float32x2,9=>Float32x2,10=>Float32x2,11=>Float32x2,12=>Float32x2],
        }),
        Some(VertexBufferLayout {
            array_stride: 12,
            step_mode: VertexStepMode::Vertex,
            attributes: &vertex_attr_array![13=>Float32x3],
        }),
    ];
    let sprite_layout = [Some(VertexBufferLayout {
        array_stride: 32,
        step_mode: VertexStepMode::Instance,
        attributes: &vertex_attr_array![0=>Float32x4,1=>Float32x4],
    })];
    let mut target = ColorTargetState::from(format);
    if sprites {
        target.blend = Some(BlendState::ALPHA_BLENDING)
    }
    if transparent_mesh {
        target.blend = Some(BlendState::ALPHA_BLENDING)
    }
    let color_targets = [Some(target), Some(ColorTargetState::from(HDR)), Some(ColorTargetState::from(HDR))];
    let result = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some(match stage {
                Stage::Shadow => "shadow",
                Stage::Mesh | Stage::TransparentMesh => "mesh_vs",
                Stage::MeshShadow => "mesh_shadow",
                Stage::Billboard => "billboard",
                _ => "vs",
            }),
            compilation_options: Default::default(),
            buffers: if matches!(stage, Stage::Mesh | Stage::TransparentMesh) {
                &mesh_layout
            } else if stage == Stage::MeshShadow {
                &mesh_layout[..1]
            } else if geometry {
                &layouts
            } else if sprites {
                &sprite_layout
            } else {
                &[]
            },
        },
        primitive: PrimitiveState { cull_mode: (!mesh).then_some(Face::Back), ..Default::default() },
        depth_stencil: (geometry || transparent_mesh).then_some(DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(!transparent_mesh),
            depth_compare: Some(if transparent_mesh { CompareFunction::LessEqual } else { CompareFunction::Less }),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: (stage != Stage::Shadow).then_some(FragmentState {
            module: &module,
            entry_point: Some(match stage {
                Stage::Opaque | Stage::Billboard => "box_fs",
                Stage::Mesh => "mesh_fs",
                Stage::TransparentMesh => "mesh_transparent_fs",
                Stage::MeshShadow => "mesh_shadow_fs",
                _ => "fs",
            }),
            compilation_options: Default::default(),
            targets: if stage == Stage::MeshShadow {
                &[]
            } else if transparent_mesh {
                &color_targets[..1]
            } else if matches!(stage, Stage::Opaque | Stage::Mesh | Stage::Billboard) {
                &color_targets
            } else {
                &color_targets[..1]
            },
        }),
        multiview_mask: None,
        cache: None,
    });
    if let Some(e) = pollster::block_on(validation.pop()) {
        return Err(GpuError::Validation(e.to_string()));
    }
    if let Some(e) = pollster::block_on(internal.pop()) {
        return Err(GpuError::Validation(e.to_string()));
    }
    Ok(result)
}

fn bind(
    device: &Device,
    index: u32,
    pipeline: &RenderPipeline,
    resource: BindingResource<'_>,
) -> Result<BindGroup, GpuError> {
    let validation = device.push_error_scope(ErrorFilter::Validation);
    let group = device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(index),
        entries: &[BindGroupEntry { binding: 0, resource }],
    });
    if let Some(e) = pollster::block_on(validation.pop()) {
        return Err(GpuError::Validation(e.to_string()));
    }
    Ok(group)
}

fn foliage_lighting_binding(
    device: &Device,
    layout: &BindGroupLayout,
    sun: &TextureView,
    camera: &Buffer,
    receiver: &crate::shadow_cascades::CascadeReceiver,
    local: (&ForwardSpotShadow, &ClusteredLights, &PointShadows, &EnvironmentLighting),
) -> BindGroup {
    let (spot, clusters, points, environment) = local;
    let [depth, params] = receiver.scene_entries();
    let [spot_depth, spot_params] = spot.scene_entries();
    let [point_depth, point_params] = points.scene_entries();
    let [cluster_params, lights, offsets, indices] = clusters.foliage_entries();
    let [cube, sampler, brdf, env_params, local_cubes, local_params] = environment.scene_entries();
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("foliage scene lighting"),
        layout,
        entries: &[
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(sun) },
            BindGroupEntry { binding: 1, resource: camera.as_entire_binding() },
            depth,
            params,
            spot_depth,
            spot_params,
            point_depth,
            point_params,
            cluster_params,
            lights,
            offsets,
            indices,
            cube,
            sampler,
            brdf,
            env_params,
            local_cubes,
            local_params,
        ],
    })
}

fn view(device: &Device, size: Extent3d, format: TextureFormat) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: Some("forward attachment"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

struct Attachments {
    size: [u32; 2],
    effects: AttachmentEffects,
    _textures: TransientTextures,
    hdr: TextureView,
    hdr_texture: Texture,
    depth: TextureView,
    resolve: BindGroup,
    depth_read: BindGroup,
    bloom: BloomTargets,
    ao: AoTarget,
    surface: TextureView,
    reflections: ReflectionTarget,
    temporal: TemporalTargets,
    motion: TextureView,
    #[cfg(test)]
    motion_texture: Texture,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Estimated logical allocation of persistent viewport targets.
pub struct ScreenAttachmentMemory {
    pub hdr: u64,
    pub depth: u64,
    pub surface: u64,
    pub motion: u64,
    pub clouds: u64,
    pub bloom: u64,
    pub ambient_occlusion: u64,
    pub reflections: u64,
    pub temporal: u64,
    pub water_refraction: u64,
    pub total: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct AttachmentEffects {
    bloom: bool,
    clouds: bool,
    ambient_occlusion: bool,
    reflections: bool,
    temporal: bool,
    water_refraction: bool,
}

fn attachment_memory(width: u32, height: u32, effects: AttachmentEffects) -> Option<ScreenAttachmentMemory> {
    let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    let storage = TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    let hdr = TextureClass { width, height, format: HDR, usage };
    let depth_class = TextureClass { width, height, format: DEPTH, usage };
    let hdr_storage = TextureClass { width, height, format: HDR, usage: storage };
    let cloud_size = if effects.clouds { [width, height] } else { [1, 1] };
    let cloud = TextureClass { width: cloud_size[0], height: cloud_size[1], format: HDR, usage };
    let bloom_size = if effects.bloom { [width, height] } else { [2, 2] };
    let half_hdr = TextureClass {
        width: bloom_size[0].div_ceil(2),
        height: bloom_size[1].div_ceil(2),
        format: HDR,
        usage: storage,
    };
    let ao_size = if effects.ambient_occlusion { [width, height] } else { [1, 1] };
    let ao = TextureClass { width: ao_size[0], height: ao_size[1], format: TextureFormat::R32Float, usage: storage };
    let reflection_size = if effects.reflections { [width, height] } else { [1, 1] };
    let reflections_class = TextureClass {
        width: reflection_size[0],
        height: reflection_size[1],
        format: TextureFormat::Rgba16Float,
        usage: storage | TextureUsages::COPY_SRC,
    };
    let temporal_size = if effects.temporal { [width, height] } else { [1, 1] };
    let temporal_class =
        TextureClass { width: temporal_size[0], height: temporal_size[1], format: HDR, usage: storage };
    let water_size = if effects.water_refraction { [width, height] } else { [1, 1] };
    let water = TextureClass {
        width: water_size[0],
        height: water_size[1],
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
    };
    let hdr = texture_bytes(&[hdr]).ok()?;
    let depth = texture_bytes(&[depth_class]).ok()?;
    let surface = texture_bytes(&[hdr_storage]).ok()?;
    let motion = surface;
    let clouds = texture_bytes(&[cloud, cloud]).ok()?;
    let bloom = texture_bytes(&[half_hdr, half_hdr]).ok()?;
    let ambient_occlusion = texture_bytes(&[ao]).ok()?;
    let reflections = texture_bytes(&[reflections_class]).ok()?;
    let temporal = texture_bytes(&[temporal_class, temporal_class]).ok()?;
    let water_refraction = texture_bytes(&[water]).ok()?;
    let total =
        [hdr, depth, surface, motion, clouds, bloom, ambient_occlusion, reflections, temporal, water_refraction]
            .into_iter()
            .try_fold(0_u64, u64::checked_add)?;
    Some(ScreenAttachmentMemory {
        hdr,
        depth,
        surface,
        motion,
        clouds,
        bloom,
        ambient_occlusion,
        reflections,
        temporal,
        water_refraction,
        total,
    })
}

fn attachment_bytes(width: u32, height: u32, effects: AttachmentEffects) -> Option<u64> {
    attachment_memory(width, height, effects).map(|memory| memory.total)
}

fn replace_payload_total(current: u64, replaced: u64, incoming: u64) -> Option<u64> {
    current.checked_sub(replaced)?.checked_add(incoming)
}

fn check_payload_replacement_budget(
    budget: Option<u64>,
    current_total: u64,
    replaced_bytes: u64,
    next_bytes: u64,
) -> Result<(), GpuError> {
    let Some(budget) = budget else { return Ok(()) };
    let next_total = replace_payload_total(current_total, replaced_bytes, next_bytes)
        .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
    if next_total > budget {
        return Err(GpuError::Frame("renderer GPU payload budget exceeded by resource growth"));
    }
    Ok(())
}

fn check_external_payload_budget(
    budget: Option<u64>,
    renderer_bytes: u64,
    external_bytes: u64,
) -> Result<(), GpuError> {
    let Some(budget) = budget else { return Ok(()) };
    let combined =
        renderer_bytes.checked_add(external_bytes).ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
    if combined > budget {
        return Err(GpuError::Frame("renderer GPU payload budget exceeded by external resource growth"));
    }
    Ok(())
}

fn check_foliage_payload_budget(
    budget: Option<u64>,
    renderer_bytes: u64,
    registered_external_bytes: u64,
    foliage_bytes: u64,
) -> Result<(), GpuError> {
    if budget.is_none() {
        return Ok(());
    }
    let external = registered_external_bytes
        .checked_add(foliage_bytes)
        .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
    check_external_payload_budget(budget, renderer_bytes, external)
}

fn point_shadow_payload_bytes(config: Option<PointShadowConfig>, light_count: usize) -> Result<u64, GpuError> {
    let size = u64::from(config.map_or(2, |value| value.atlas_size));
    let texture = size
        .checked_mul(size)
        .and_then(|value| value.checked_mul(4))
        .ok_or(GpuError::Frame("point shadow payload size overflow"))?;
    let records =
        (light_count.max(1) as u64).checked_mul(124 * 4).ok_or(GpuError::Frame("point shadow record size overflow"))?;
    let face_buffers = if config.is_some() {
        (light_count as u64).checked_mul(6 * 448).ok_or(GpuError::Frame("point shadow face size overflow"))?
    } else {
        0
    };
    texture
        .checked_add(records)
        .and_then(|value| value.checked_add(face_buffers))
        .and_then(|value| value.checked_add(std::mem::size_of::<BoxInstance>() as u64))
        .ok_or(GpuError::Frame("point shadow payload size overflow"))
}

fn cascade_payload_bytes(config: Option<CascadeConfig>) -> Result<u64, GpuError> {
    let (count, resolution) = config.map_or((1, 2), |value| (value.count, value.resolution));
    let count = u64::from(count);
    let resolution = u64::from(resolution);
    let texture = resolution
        .checked_mul(resolution)
        .and_then(|value| value.checked_mul(count))
        .and_then(|value| value.checked_mul(4))
        .ok_or(GpuError::Frame("cascade texture size overflow"))?;
    let caster_buffers = count
        .checked_mul(LIMIT as u64)
        .and_then(|value| value.checked_mul(std::mem::size_of::<BoxInstance>() as u64))
        .ok_or(GpuError::Frame("cascade caster size overflow"))?;
    // The fallback retains one matrix and no per-cascade draw uniforms.
    let uniforms = if config.is_some() { 64 + 448 } else { 64 };
    let receiver_and_frames = 352u64
        .checked_add(count.checked_mul(uniforms).ok_or(GpuError::Frame("cascade frame size overflow"))?)
        .ok_or(GpuError::Frame("cascade buffer size overflow"))?;
    texture
        .checked_add(caster_buffers)
        .and_then(|value| value.checked_add(receiver_and_frames))
        .ok_or(GpuError::Frame("cascade payload size overflow"))
}

fn sky_panorama_payload_bytes(size: [u32; 2]) -> Result<u64, GpuError> {
    u64::from(size[0])
        .checked_mul(u64::from(size[1]))
        .and_then(|value| value.checked_mul(8))
        .and_then(|value| value.checked_add(8))
        .ok_or(GpuError::Frame("sky panorama payload size overflow"))
}

fn sky_atmosphere_payload_bytes(samples: u32) -> Result<u64, GpuError> {
    if !(1..=48).contains(&samples) {
        return Err(GpuError::Frame("invalid atmosphere sky sample count"));
    }
    128u64
        .checked_mul(64)
        .and_then(|value| value.checked_mul(u64::from(samples)))
        .and_then(|value| value.checked_mul(8))
        .ok_or(GpuError::Frame("atmosphere sky payload size overflow"))
}

fn clustered_light_payload_bytes(
    config: Option<gv_render::light_clusters::ClusterConfig>,
    light_count: usize,
) -> Result<u64, GpuError> {
    let (clusters, links, lights) = if let Some(config) = config {
        let (_, cells) = config.layout().map_err(|_| GpuError::Frame("invalid cluster configuration"))?;
        let links =
            u64::try_from(config.max_links.max(1)).map_err(|_| GpuError::Frame("cluster payload size overflow"))?;
        (cells as u64 + 1, links, light_count.max(1) as u64)
    } else {
        (2, 1, 1)
    };
    96u64
        .checked_add(clusters.checked_mul(4).ok_or(GpuError::Frame("cluster payload size overflow"))?)
        .and_then(|value| value.checked_add(links.checked_mul(4)?))
        .and_then(|value| value.checked_add(lights.checked_mul(32)?))
        .ok_or(GpuError::Frame("cluster payload size overflow"))
}

fn gpu_culling_payload_bytes(capacity: usize) -> Result<u64, GpuError> {
    let capacity = u64::try_from(capacity).map_err(|_| GpuError::Frame("culling payload size overflow"))?;
    capacity
        .checked_mul(std::mem::size_of::<BoxInstance>() as u64 + 32 + 4)
        .and_then(|value| value.checked_add(96))
        .ok_or(GpuError::Frame("culling payload size overflow"))
}

impl Attachments {
    fn new(
        device: &Device,
        post: &RenderPipeline,
        sprites: &RenderPipeline,
        post_buffers: [&Buffer; 5],
        size: [u32; 2],
        budget: Option<u64>,
        effects: AttachmentEffects,
    ) -> Result<Self, GpuError> {
        let [exposure, adapted_exposure, grade, reflection_params, temporal_params] = post_buffers;
        let [width, height] = size;
        if width.min(height) == 0 || width.max(height) > device.limits().max_texture_dimension_2d {
            return Err(GpuError::Frame("unsupported surface size"));
        }
        let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC;
        let classes =
            [TextureClass { width, height, format: HDR, usage }, TextureClass { width, height, format: DEPTH, usage }];
        let hdr_bytes = texture_class_bytes(classes[0]).map_err(|_| GpuError::Frame("HDR attachment size overflow"))?;
        let depth_bytes =
            texture_class_bytes(classes[1]).map_err(|_| GpuError::Frame("depth attachment size overflow"))?;
        let mut graph = FrameGraph::default();
        let shadow = graph.resource(ResourceDesc { bytes: 0, class: 0 }, true);
        let hdr_id = graph.resource(ResourceDesc { bytes: hdr_bytes, class: 0 }, false);
        let depth_id = graph.resource(ResourceDesc { bytes: depth_bytes, class: 1 }, false);
        let output = graph.resource(ResourceDesc { bytes: 0, class: 0 }, true);
        graph.pass(&[shadow], &[hdr_id, depth_id]);
        // The sprite pass loads the existing HDR attachment and samples depth.
        let sprites_pass = graph.pass(&[hdr_id, depth_id], &[]);
        graph.pass(&[hdr_id], &[output]);
        let compiled = graph
            .compile_for_outputs_and_passes(&[output], &[sprites_pass])
            .map_err(|_| GpuError::Frame("invalid attachment graph"))?;
        let mut textures = TransientTextures::default();
        match budget {
            Some(limit) => textures.prepare_with_budget(device, &compiled, &classes, limit),
            None => textures.prepare(device, &compiled, &classes),
        }
        .map_err(|_| GpuError::Frame("invalid or over-budget attachment pool"))?;
        let hdr_texture = textures.texture(hdr_id).ok_or(GpuError::Frame("missing HDR attachment"))?.clone();
        let hdr = hdr_texture.create_view(&Default::default());
        let depth = textures
            .texture(depth_id)
            .ok_or(GpuError::Frame("missing depth attachment"))?
            .create_view(&Default::default());
        let bloom = BloomTargets::new(device, width, height, effects.bloom);
        let ao = AoTarget::new(device, [width, height], effects.ambient_occlusion);
        let reflections = ReflectionTarget::new(device, [width, height], effects.reflections);
        let temporal = TemporalTargets::new(device, [width, height], effects.temporal);
        let geometry_target = |label| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: HDR,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let surface = geometry_target("encoded surface normal and material").create_view(&Default::default());
        let motion_texture = geometry_target("surface motion and previous depth");
        let motion = motion_texture.create_view(&Default::default());
        let validation = device.push_error_scope(ErrorFilter::Validation);
        let resolve = device.create_bind_group(&BindGroupDescriptor {
            label: Some("tone mapping"),
            layout: &post.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&hdr) },
                BindGroupEntry { binding: 1, resource: exposure.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: adapted_exposure.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&bloom.a) },
                BindGroupEntry { binding: 4, resource: BindingResource::Sampler(&bloom.sampler) },
                BindGroupEntry { binding: 5, resource: grade.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&ao.view) },
                BindGroupEntry { binding: 7, resource: BindingResource::TextureView(&reflections.view) },
                BindGroupEntry { binding: 8, resource: reflection_params.as_entire_binding() },
                BindGroupEntry { binding: 9, resource: BindingResource::TextureView(&temporal.output_view) },
                BindGroupEntry { binding: 10, resource: temporal_params.as_entire_binding() },
            ],
        });
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }
        let depth_read = bind(device, 1, sprites, BindingResource::TextureView(&depth))?;
        Ok(Self {
            size: [width, height],
            effects,
            _textures: textures,
            hdr,
            hdr_texture,
            depth,
            resolve,
            depth_read,
            bloom,
            ao,
            surface,
            reflections,
            temporal,
            motion,
            #[cfg(test)]
            motion_texture,
        })
    }

    fn set_effects(&mut self, device: &Device, effects: AttachmentEffects) {
        let [width, height] = self.size;
        if self.effects.bloom != effects.bloom {
            self.bloom = BloomTargets::new(device, width, height, effects.bloom);
        }
        if self.effects.ambient_occlusion != effects.ambient_occlusion {
            self.ao = AoTarget::new(device, [width, height], effects.ambient_occlusion);
        }
        if self.effects.reflections != effects.reflections {
            self.reflections = ReflectionTarget::new(device, [width, height], effects.reflections);
        }
        if self.effects.temporal != effects.temporal {
            self.temporal = TemporalTargets::new(device, [width, height], effects.temporal);
        }
        self.effects = effects;
    }

    fn rebind_resolve(
        &mut self,
        device: &Device,
        post: &RenderPipeline,
        post_buffers: [&Buffer; 5],
    ) -> Result<(), GpuError> {
        let [exposure, adapted_exposure, grade, reflection_params, temporal_params] = post_buffers;
        let validation = device.push_error_scope(ErrorFilter::Validation);
        let resolve = device.create_bind_group(&BindGroupDescriptor {
            label: Some("tone mapping"),
            layout: &post.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&self.hdr) },
                BindGroupEntry { binding: 1, resource: exposure.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: adapted_exposure.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&self.bloom.a) },
                BindGroupEntry { binding: 4, resource: BindingResource::Sampler(&self.bloom.sampler) },
                BindGroupEntry { binding: 5, resource: grade.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&self.ao.view) },
                BindGroupEntry { binding: 7, resource: BindingResource::TextureView(&self.reflections.view) },
                BindGroupEntry { binding: 8, resource: reflection_params.as_entire_binding() },
                BindGroupEntry { binding: 9, resource: BindingResource::TextureView(&self.temporal.output_view) },
                BindGroupEntry { binding: 10, resource: temporal_params.as_entire_binding() },
            ],
        });
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }
        self.resolve = resolve;
        Ok(())
    }
}

struct BoxOcclusion {
    pyramid: DepthPyramid,
    filter: OcclusionFilter,
    gather: BindGroup,
}

impl BoxOcclusion {
    fn new(device: &Device, targets: &Attachments, boxes: &BoxCompaction, destination: &Buffer) -> Option<Self> {
        let [width, height] = targets.size;
        let pyramid = DepthPyramid::new(device, &targets.depth, width, height)?;
        let level = 3.min(pyramid.level_count() - 1);
        let filter = OcclusionFilter::new(device, boxes.culler(), &pyramid, level)?;
        let gather = boxes.gather_binding(device, filter.visible_indices(), filter.indirect_args(), destination);
        Some(Self { pyramid, filter, gather })
    }

    fn buffer_bytes(&self) -> u64 {
        self.pyramid.memory_bytes().saturating_add(self.filter.buffer_bytes())
    }
}

struct BoxLod {
    selector: GpuLodSelector,
    near: f32,
    far: f32,
    far_instances: Buffer,
    gather: ComputePipeline,
    bind: BindGroup,
    billboard: RenderPipeline,
    scene: BindGroup,
    sun: BindGroup,
    crossfade: bool,
    screen_space: bool,
}

impl BoxLod {
    fn buffer_bytes(&self) -> u64 {
        self.selector.buffer_bytes().saturating_add(self.far_instances.size())
    }
}

struct ForwardCascades {
    config: Option<CascadeConfig>,
    blend: f32,
    maps: CascadeShadowMap,
    receiver: CascadeReceiver,
    frames: Vec<Buffer>,
    shadow_bindings: Vec<BindGroup>,
    mesh_bindings: Vec<BindGroup>,
    boxes: Buffer,
    box_counts: Vec<u32>,
    mesh_visible: Vec<Vec<bool>>,
    scratch: Vec<BoxInstance>,
    culling: bool,
    key: Vec<glam::Mat4>,
}

impl ForwardCascades {
    fn buffer_bytes(&self) -> u64 {
        self.boxes
            .size()
            .saturating_add(self.receiver.memory_bytes())
            .saturating_add(self.maps.matrix_buffer_bytes())
            .saturating_add(self.frames.iter().fold(0u64, |total, buffer| total.saturating_add(buffer.size())))
    }

    fn cpu_memory_bytes(&self) -> usize {
        let bytes = |capacity: usize, stride: usize| capacity.saturating_mul(stride);
        bytes(self.box_counts.capacity(), std::mem::size_of::<u32>())
            .saturating_add(self.maps.cpu_memory_bytes())
            .saturating_add(bytes(self.frames.capacity(), std::mem::size_of::<Buffer>()))
            .saturating_add(bytes(self.shadow_bindings.capacity(), std::mem::size_of::<BindGroup>()))
            .saturating_add(bytes(self.mesh_bindings.capacity(), std::mem::size_of::<BindGroup>()))
            .saturating_add(bytes(self.scratch.capacity(), std::mem::size_of::<BoxInstance>()))
            .saturating_add(bytes(self.key.capacity(), std::mem::size_of::<glam::Mat4>()))
            .saturating_add(bytes(self.mesh_visible.capacity(), std::mem::size_of::<Vec<bool>>()))
            .saturating_add(self.mesh_visible.iter().fold(0usize, |total, visible| {
                total.saturating_add(bytes(visible.capacity(), std::mem::size_of::<bool>()))
            }))
    }

    fn new(
        gpu: &GpuContext,
        config: Option<CascadeConfig>,
        blend: f32,
        shadow: &RenderPipeline,
        mesh: &RenderPipeline,
    ) -> Result<Self, GpuError> {
        let (count, resolution) = config.map_or((1, 2), |c| (c.count, c.resolution));
        let maps = CascadeShadowMap::new(gpu, count, resolution)?;
        let receiver = CascadeReceiver::new(gpu, &maps);
        let mut frames = Vec::new();
        let mut shadow_bindings = Vec::new();
        let mut mesh_bindings = Vec::new();
        if config.is_some() {
            for _ in 0..count {
                let frame = gpu.device.create_buffer(&BufferDescriptor {
                    label: Some("cascade frame"),
                    size: 448,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                shadow_bindings.push(bind(&gpu.device, 0, shadow, frame.as_entire_binding())?);
                mesh_bindings.push(bind(&gpu.device, 0, mesh, frame.as_entire_binding())?);
                frames.push(frame);
            }
        }
        let boxes = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("cascade box casters"),
            size: (count as usize * LIMIT * std::mem::size_of::<BoxInstance>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            config,
            blend,
            maps,
            receiver,
            frames,
            shadow_bindings,
            mesh_bindings,
            boxes,
            box_counts: vec![0; count as usize],
            mesh_visible: vec![Vec::new(); count as usize],
            scratch: Vec::new(),
            culling: true,
            key: Vec::new(),
        })
    }

    fn rebind(&mut self, gpu: &GpuContext, shadow: &RenderPipeline, mesh: &RenderPipeline) -> Result<(), GpuError> {
        let shadows = self
            .frames
            .iter()
            .map(|frame| bind(&gpu.device, 0, shadow, frame.as_entire_binding()))
            .collect::<Result<Vec<_>, _>>()?;
        let meshes = self
            .frames
            .iter()
            .map(|frame| bind(&gpu.device, 0, mesh, frame.as_entire_binding()))
            .collect::<Result<Vec<_>, _>>()?;
        self.shadow_bindings = shadows;
        self.mesh_bindings = meshes;
        Ok(())
    }
}

/// Filtering and bias settings for the single forward spot light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotShadowConfig {
    pub depth_bias: f32,
    pub normal_bias: f32,
    pub filter_radius: u32,
}

fn valid_spot_shadow_config(config: SpotShadowConfig) -> bool {
    config.depth_bias.is_finite()
        && (0. ..=0.1).contains(&config.depth_bias)
        && config.normal_bias.is_finite()
        && (0. ..=1.).contains(&config.normal_bias)
        && config.filter_radius <= 3
}

impl Default for SpotShadowConfig {
    fn default() -> Self {
        Self { depth_bias: 0.001, normal_bias: 0.01, filter_radius: 1 }
    }
}

pub(crate) struct ForwardSpotShadow {
    atlas: LocalShadowAtlas,
    params: Buffer,
    frame: Buffer,
    box_binding: BindGroup,
    mesh_binding: BindGroup,
    matrix: glam::Mat4,
    boxes: Buffer,
    config: Option<SpotShadowConfig>,
    count: u32,
    visible: Vec<bool>,
    scratch: Vec<BoxInstance>,
    active: bool,
    dirty: bool,
    pending: bool,
}

impl ForwardSpotShadow {
    fn buffer_bytes(&self) -> u64 {
        self.params.size().saturating_add(self.frame.size()).saturating_add(self.boxes.size())
    }

    fn cpu_memory_bytes(&self) -> usize {
        self.visible
            .capacity()
            .saturating_mul(std::mem::size_of::<bool>())
            .saturating_add(self.scratch.capacity().saturating_mul(std::mem::size_of::<BoxInstance>()))
    }

    const TILE: gv_render::shadow_atlas::ShadowTile =
        gv_render::shadow_atlas::ShadowTile { x: 0, y: 0, size: 256, guard: 2 };

    fn new(gpu: &GpuContext, shadow: &RenderPipeline, mesh: &RenderPipeline) -> Result<Self, GpuError> {
        let buffer = |label, size, usage| {
            gpu.device.create_buffer(&BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let atlas = LocalShadowAtlas::new(gpu, Self::TILE.size)?;
        let params = buffer("spot shadow receiver", 96, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let frame = buffer("spot shadow frame", 448, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let box_binding = bind(&gpu.device, 0, shadow, frame.as_entire_binding())?;
        let mesh_binding = bind(&gpu.device, 0, mesh, frame.as_entire_binding())?;
        let boxes = buffer(
            "spot shadow boxes",
            (LIMIT * std::mem::size_of::<BoxInstance>()) as u64,
            BufferUsages::VERTEX | BufferUsages::COPY_DST,
        );
        Ok(Self {
            atlas,
            params,
            frame,
            box_binding,
            mesh_binding,
            matrix: glam::Mat4::IDENTITY,
            boxes,
            config: None,
            count: 0,
            visible: Vec::new(),
            scratch: Vec::new(),
            active: false,
            dirty: true,
            pending: false,
        })
    }

    pub(crate) fn scene_entries(&self) -> [BindGroupEntry<'_>; 2] {
        [
            BindGroupEntry { binding: 7, resource: BindingResource::TextureView(self.atlas.view()) },
            BindGroupEntry { binding: 8, resource: self.params.as_entire_binding() },
        ]
    }

    fn rebind(&mut self, gpu: &GpuContext, shadow: &RenderPipeline, mesh: &RenderPipeline) -> Result<(), GpuError> {
        let boxes = bind(&gpu.device, 0, shadow, self.frame.as_entire_binding())?;
        let meshes = bind(&gpu.device, 0, mesh, self.frame.as_entire_binding())?;
        self.box_binding = boxes;
        self.mesh_binding = meshes;
        Ok(())
    }

    fn prepare(
        &mut self,
        gpu: &GpuContext,
        light: Option<SpotLight>,
        frame: &[f32; 112],
        instances: &[BoxInstance],
        bounds: &[(glam::Vec3, glam::Vec3)],
        mesh: Option<&MeshBatch>,
    ) -> Result<(), GpuError> {
        let (Some(config), Some(light)) = (self.config, light) else {
            if self.active {
                gpu.queue.write_buffer(&self.params, 80, bytemuck::cast_slice(&[0u32; 4]));
            }
            self.active = false;
            self.pending = false;
            self.dirty = false;
            return Ok(());
        };
        if self.active && !self.dirty {
            return Ok(());
        }
        let matrix = gv_render::shadow_atlas::spot_shadow_matrix(
            light.position,
            light.direction,
            light.outer_angle,
            (light.range * 0.01).max(0.0001),
            light.range,
        )
        .map_err(|_| GpuError::Frame("invalid spot shadow projection"))?;
        self.matrix = matrix;
        let mut data = *frame;
        data[32..48].copy_from_slice(&matrix.to_cols_array());
        gpu.queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&data));
        let mut params = [0u32; 24];
        params[..16].copy_from_slice(&matrix.to_cols_array().map(f32::to_bits));
        params[16..20].copy_from_slice(&Self::TILE.interior());
        params[20..24].copy_from_slice(&[
            config.depth_bias.to_bits(),
            (config.filter_radius as f32).to_bits(),
            config.normal_bias.to_bits(),
            1f32.to_bits(),
        ]);
        gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        self.scratch.clear();
        let visible = frustum_test(matrix);
        for (instance, bound) in instances.iter().zip(bounds) {
            if visible(*bound) {
                if self.scratch.len() == self.scratch.capacity() {
                    self.scratch
                        .try_reserve(64)
                        .map_err(|_| GpuError::Frame("spot shadow caster allocation failed"))?;
                }
                self.scratch.push(*instance);
            }
        }
        self.count = self.scratch.len() as u32;
        if self.count > 0 {
            gpu.queue.write_buffer(&self.boxes, 0, bytemuck::cast_slice(&self.scratch));
        }
        self.visible.clear();
        if let Some(batch) = mesh {
            self.visible
                .try_reserve(batch.draws.len())
                .map_err(|_| GpuError::Frame("spot shadow visibility allocation failed"))?;
            self.visible.extend(batch.draws.iter().map(|d| visible(d.bounds)));
        }
        self.active = true;
        self.pending = true;
        self.dirty = false;
        Ok(())
    }
}

struct BoxLighting<'a> {
    sun: &'a TextureView,
    cascades: &'a CascadeReceiver,
    spot: &'a ForwardSpotShadow,
    points: &'a PointShadows,
    environment: &'a EnvironmentLighting,
    clusters: &'a ClusteredLights,
}

impl BoxLod {
    fn new(
        gpu: &GpuContext,
        boxes: &BoxCompaction,
        destination: &Buffer,
        camera: &Buffer,
        lighting: BoxLighting<'_>,
        source: &str,
        thresholds: (f32, f32),
    ) -> Result<Self, GpuError> {
        let (near, far) = thresholds;
        let selector = GpuLodSelector::new(&gpu.device, boxes.culler());
        let far_instances = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("far box instances"),
            size: (LIMIT * std::mem::size_of::<BoxInstance>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("LOD box gather"),
            source: ShaderSource::Wgsl(include_str!("gather_lod.wgsl").into()),
        });
        let gather = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("LOD box gather"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let gather_bind = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("LOD box gather"),
            layout: &gather.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: boxes.source().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: selector.indices().as_entire_binding() },
                BindGroupEntry { binding: 2, resource: selector.indirect_args().as_entire_binding() },
                BindGroupEntry { binding: 3, resource: destination.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: far_instances.as_entire_binding() },
            ],
        });
        let billboard = pipeline(gpu, source, HDR, Stage::Billboard)?;
        let scene = bind(&gpu.device, 0, &billboard, camera.as_entire_binding())?;
        let sun = lighting.clusters.bind(
            gpu,
            &billboard,
            lighting.sun,
            lighting.cascades,
            (lighting.spot, lighting.points, lighting.environment),
        );
        Ok(Self {
            selector,
            near,
            far,
            far_instances,
            gather,
            bind: gather_bind,
            billboard,
            scene,
            sun,
            crossfade: false,
            screen_space: false,
        })
    }

    fn encode(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        camera: Camera,
        viewport_height: u32,
        count: u32,
    ) -> Result<(), GpuError> {
        let valid = if self.screen_space {
            let scale = viewport_height as f32 * 0.5;
            self.selector.encode_screen_space(
                queue,
                encoder,
                crate::gpu_lod::LodScreenProjection {
                    view_projection: camera.projection * camera.view,
                    pixel_scale: scale,
                },
                (self.near, self.far),
                [36, 6],
                self.crossfade,
            )
        } else if self.crossfade {
            self.selector.encode_crossfade(queue, encoder, camera.position, self.near, self.far, [36, 6])
        } else {
            self.selector.encode(queue, encoder, camera.position, self.near, self.far, [36, 6])
        };
        if !valid {
            return Err(GpuError::Frame("invalid LOD thresholds"));
        }
        if count > 0 {
            let mut pass = encoder
                .begin_compute_pass(&ComputePassDescriptor { label: Some("LOD box gather"), ..Default::default() });
            pass.set_pipeline(&self.gather);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        Ok(())
    }
}

/// Inputs for sampling a water scene surface for GPU upload.
pub struct SceneWaterFrame<'a> {
    pub scene: &'a gv_terrain::water_scene::WaterScene,
    pub surface: u32,
    pub origin: glam::DVec3,
    pub seconds: f64,
    pub detail: gv_terrain::water_scene::MeshDetail,
    pub ripples: &'a gv_terrain::ripples::Ripples,
}

/// GPU destination and sampling parameters for a resident water tile.
#[cfg(feature = "world-partition")]
#[derive(Debug, Clone, Copy)]
pub struct PartitionWaterTarget {
    pub surface: usize,
    pub origin: glam::DVec3,
    pub min_depth: f64,
}

#[cfg(feature = "world-partition")]
fn push_partition_water_candidate(
    candidates: &mut Vec<(String, PartitionWaterTarget)>,
    targets: &std::collections::BTreeMap<String, PartitionWaterTarget>,
    name: &str,
) -> bool {
    let Some(target) = targets.get(name) else { return true };
    let mut owned = String::new();
    if owned.try_reserve_exact(name.len()).is_err() {
        return false;
    }
    owned.push_str(name);
    candidates.push((owned, *target));
    true
}

#[cfg(feature = "world-partition")]
#[derive(Debug, Default)]
pub struct PartitionWaterUploads {
    pub updated: Vec<String>,
    pub failed: Vec<(String, GpuError)>,
    /// Bytes submitted for vertex and index data, including buffer creation.
    pub vertex_bytes: usize,
    pub index_bytes: usize,
    pub buffer_recreations: usize,
}

impl SceneWaterFrame<'_> {
    fn mesh(&self) -> Result<gv_terrain::water::WaterMesh, GpuError> {
        self.scene
            .mesh_with_ripples(self.surface, self.origin, self.seconds, self.detail, self.ripples)
            .ok_or(GpuError::Frame("invalid water scene surface"))
    }
}

struct WaterGrid {
    body: gv_terrain::water::WaterBody,
    cells: [u32; 2],
    origin: glam::DVec3,
    seconds: f64,
    shoreline: Option<WaterShoreline>,
    vertices: gv_terrain::water::WaterVertices,
    depths: Vec<f32>,
}

struct WaterShoreline {
    ground: Vec<Option<f32>>,
    fade_distance: f32,
}

impl WaterShoreline {
    fn depths(&self, positions: &[[f32; 3]], output: &mut Vec<f32>) -> Result<(), GpuError> {
        if positions.len() != self.ground.len() {
            return Err(GpuError::Frame("water shoreline topology changed"));
        }
        output
            .try_reserve(positions.len().saturating_sub(output.len()))
            .map_err(|_| GpuError::Frame("water shoreline allocation failed"))?;
        output.clear();
        for (p, ground) in positions.iter().zip(&self.ground) {
            let depth = ground.map_or(0., |g| (p[1] - g).max(0.));
            if !depth.is_finite() {
                return Err(GpuError::Frame("invalid water shoreline depth"));
            }
            output.push(depth);
        }
        Ok(())
    }
}

struct SceneWaterGrid {
    surface: u32,
    cells: [u32; 2],
    origin: glam::DVec3,
    vertices: gv_terrain::water::WaterVertices,
}

struct WaterDraw {
    renderer: crate::water_surface::WaterRenderer,
    tint: [f32; 4],
    grid: Option<WaterGrid>,
    scene_grid: Option<SceneWaterGrid>,
    #[cfg(feature = "world-partition")]
    partition_mesh: gv_terrain::water::WaterMesh,
}

impl WaterDraw {
    fn retained_grid_cpu_bytes(&self) -> usize {
        let vertices_bytes = |vertices: &gv_terrain::water::WaterVertices| {
            vertices
                .positions
                .capacity()
                .saturating_mul(std::mem::size_of::<[f32; 3]>())
                .saturating_add(vertices.normals.capacity().saturating_mul(std::mem::size_of::<[f32; 3]>()))
        };
        let grid_bytes = self.grid.as_ref().map_or(0, |grid| {
            grid.body
                .surface
                .retained_cpu_bytes()
                .saturating_add(vertices_bytes(&grid.vertices))
                .saturating_add(grid.depths.capacity().saturating_mul(std::mem::size_of::<f32>()))
                .saturating_add(
                    grid.shoreline
                        .as_ref()
                        .map_or(0, |shore| shore.ground.capacity().saturating_mul(std::mem::size_of::<Option<f32>>())),
                )
        });
        let scene_grid_bytes = self.scene_grid.as_ref().map_or(0, |grid| vertices_bytes(&grid.vertices));
        #[cfg(feature = "world-partition")]
        let partition_bytes = self
            .partition_mesh
            .positions
            .capacity()
            .saturating_mul(std::mem::size_of::<[f32; 3]>())
            .saturating_add(self.partition_mesh.normals.capacity().saturating_mul(std::mem::size_of::<[f32; 3]>()))
            .saturating_add(self.partition_mesh.indices.capacity().saturating_mul(std::mem::size_of::<u32>()));
        #[cfg(not(feature = "world-partition"))]
        let partition_bytes = 0;
        grid_bytes.saturating_add(scene_grid_bytes).saturating_add(partition_bytes)
    }
}

fn water_snapshot(device: &Device, [width, height]: [u32; 2]) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("opaque scene snapshot for water"),
        size: Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: HDR,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

pub struct ForwardRenderer {
    foliage_shadow_bindings: Vec<BindGroup>,
    scene_source: String,
    pub gpu: GpuContext,
    shadow: RenderPipeline,
    shadow_camera: BindGroup,
    sun_depth: TextureView,
    foliage_lighting_layout: BindGroupLayout,
    foliage_lighting: BindGroup,
    cascades: ForwardCascades,
    spot_shadow: ForwardSpotShadow,
    point_shadows: PointShadows,
    environment: EnvironmentLighting,
    sun_read: BindGroup,
    box_lighting_dirty: bool,
    opaque: RenderPipeline,
    sprites: RenderPipeline,
    sprite_camera: BindGroup,
    batch: Buffer,
    particle_count: u32,
    post: RenderPipeline,
    exposure: Buffer,
    auto_exposure: AutoExposure,
    bloom: Bloom,
    color_grading: ColorGrading,
    ambient_occlusion: AmbientOcclusion,
    screen_reflections: ScreenReflections,
    temporal_aa: TemporalAA,
    sky: Sky,
    fog: VolumetricFog,
    underwater: Underwater,
    clouds: VolumetricClouds,
    exposure_ev: f32,
    tone_mapper: ToneMapper,
    camera: Buffer,
    scene: BindGroup,
    visible_instances: Buffer,
    shadow_instances: Buffer,
    gpu_boxes: Option<BoxCompaction>,
    box_occlusion: Option<BoxOcclusion>,
    box_lod: Option<BoxLod>,
    box_instances: Vec<BoxInstance>,
    box_bounds: Vec<(glam::Vec3, glam::Vec3)>,
    upload_bounds: Vec<(glam::Vec3, glam::Vec3)>,
    packed_bounds: Vec<[f32; 8]>,
    visible_boxes: Vec<BoxInstance>,
    shadow_boxes: Vec<BoxInstance>,
    camera_cull_key: Option<glam::Mat4>,
    shadow_cull_key: Option<glam::Mat4>,
    shadow_map_key: Option<glam::Mat4>,
    visible_count: u32,
    shadow_count: u32,
    mesh: RenderPipeline,
    transparent_mesh: RenderPipeline,
    mesh_shadow: RenderPipeline,
    mesh_scene: BindGroup,
    mesh_sun: BindGroup,
    transparent_mesh_scene: BindGroup,
    transparent_mesh_sun: BindGroup,
    mesh_shadow_camera: BindGroup,
    mesh_buffers: Option<MeshBatch>,
    indexed_materials: Option<(MaterialTable, BindGroup, BindGroup, BindGroup)>,
    virtual_material: Option<(crate::virtual_texture::VirtualTexture, BindGroup, BindGroup, BindGroup)>,
    virtual_feedback: Option<crate::virtual_feedback::VirtualFeedback>,
    white_texture: MeshTexture,
    neutral_mr_texture: MeshTexture,
    emissive_texture: MeshTexture,
    normal_texture: MeshTexture,
    ao_texture: MeshTexture,
    sun_direction: glam::Vec3,
    sun_radiance: glam::Vec3,
    ambient_intensity: f32,
    distance_fog_density: f32,
    surface_wetness: f32,
    shadow_bias: f32,
    shadow_filter_radius: u32,
    point_light: Option<PointLight>,
    clustered_lights: ClusteredLights,
    spot_light: Option<SpotLight>,
    mipmaps: MipmapGenerator,
    targets: Attachments,
    attachment_budget: Option<u64>,
    tracked_gpu_payload_budget: Option<u64>,
    tracked_external_gpu_payload_bytes: u64,
    water: std::collections::BTreeMap<usize, WaterDraw>,
    next_water_id: usize,
    water_scene: Option<Texture>,
}

impl ForwardRenderer {
    /// Adapter and active-device capability snapshot used by this renderer.
    pub fn gpu_capabilities(&self) -> crate::GpuCapabilities {
        self.gpu.capabilities()
    }

    fn refresh_foliage_lighting(&mut self) {
        self.foliage_lighting = foliage_lighting_binding(
            &self.gpu.device,
            &self.foliage_lighting_layout,
            &self.sun_depth,
            &self.camera,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.clustered_lights, &self.point_shadows, &self.environment),
        );
    }
    /// Enable compute culling and indirect opaque box draws. CPU counts remain available for Studio.
    pub fn set_gpu_culling(&mut self, enabled: bool) -> Result<(), GpuError> {
        if enabled == self.gpu_boxes.is_some() {
            return Ok(());
        }
        if enabled {
            self.check_tracked_gpu_payload_replacement(0, gpu_culling_payload_bytes(LIMIT)?)?;
            let boxes = BoxCompaction::new(&self.gpu.device, LIMIT as u32, &self.visible_instances)
                .map_err(|_| GpuError::Frame("GPU culling capacity unsupported"))?;
            boxes
                .upload_with_scratch(&self.gpu.queue, &self.box_instances, &self.box_bounds, &mut self.packed_bounds)
                .map_err(|_| GpuError::Frame("GPU culling upload failed"))?;
            self.gpu_boxes = Some(boxes);
        } else {
            self.box_occlusion = None;
            self.box_lod = None;
            self.gpu_boxes = None;
        }
        self.camera_cull_key = None;
        Ok(())
    }

    /// Enable a current-frame box prepass and conservative Hi-Z filtering.
    /// Requires GPU culling. The prepass currently uses the opaque shader.
    pub fn set_gpu_occlusion(&mut self, enabled: bool) -> Result<(), GpuError> {
        if !enabled {
            self.box_occlusion = None;
            return Ok(());
        }
        if self.box_occlusion.is_some() {
            return Ok(());
        }
        if self.box_lod.is_some() {
            return Err(GpuError::Frame("disable box LOD before enabling occlusion"));
        }
        let boxes = self.gpu_boxes.as_ref().ok_or(GpuError::Frame("GPU culling must be enabled first"))?;
        self.box_occlusion = Some(
            BoxOcclusion::new(&self.gpu.device, &self.targets, boxes, &self.visible_instances)
                .ok_or(GpuError::Frame("unsupported occlusion dimensions"))?,
        );
        Ok(())
    }

    /// Select between full boxes and camera-facing billboards using world-distance hysteresis.
    pub fn set_gpu_lod(&mut self, thresholds: Option<(f32, f32)>) -> Result<(), GpuError> {
        self.set_gpu_lod_mode(thresholds, false)
    }

    /// Select box LOD by projected sphere radius in pixels. Below the first
    /// threshold use the billboard, above the second use full geometry.
    pub fn set_gpu_lod_screen_space(&mut self, thresholds: Option<(f32, f32)>) -> Result<(), GpuError> {
        self.set_gpu_lod_mode(thresholds, true)
    }

    fn set_gpu_lod_mode(&mut self, thresholds: Option<(f32, f32)>, screen_space: bool) -> Result<(), GpuError> {
        let Some((near, far)) = thresholds else {
            if self.box_lod.is_some() {
                self.update_gpu_box_bounds(false)?;
                self.box_lod = None;
                self.temporal_aa.scene_changed();
            }
            return Ok(());
        };
        if !near.is_finite() || !far.is_finite() || near < 0. || far <= near || !(far * far).is_finite() {
            return Err(GpuError::Frame("invalid LOD thresholds"));
        }
        if self.box_occlusion.is_some() {
            return Err(GpuError::Frame("disable box occlusion before enabling LOD"));
        }
        if let Some(lod) = &mut self.box_lod {
            if lod.near == near && lod.far == far && lod.screen_space == screen_space {
                return Ok(());
            }
            if lod.screen_space != screen_space {
                let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
                lod.selector.reset_history(&mut encoder);
                self.gpu.queue.submit([encoder.finish()]);
            }
            lod.near = near;
            lod.far = far;
            lod.screen_space = screen_space;
            self.temporal_aa.scene_changed();
            return Ok(());
        }
        let boxes = self.gpu_boxes.as_ref().ok_or(GpuError::Frame("GPU culling must be enabled first"))?;
        let mut lod = BoxLod::new(
            &self.gpu,
            boxes,
            &self.visible_instances,
            &self.camera,
            BoxLighting {
                sun: &self.sun_depth,
                cascades: &self.cascades.receiver,
                spot: &self.spot_shadow,
                points: &self.point_shadows,
                environment: &self.environment,
                clusters: &self.clustered_lights,
            },
            &self.scene_source,
            (near, far),
        )?;
        lod.screen_space = screen_space;
        self.update_gpu_box_bounds(true)?;
        self.box_lod = Some(lod);
        self.camera_cull_key = None;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    fn update_gpu_box_bounds(&mut self, billboard: bool) -> Result<(), GpuError> {
        if let Some(boxes) = &self.gpu_boxes {
            self.upload_bounds
                .try_reserve(self.box_instances.len().saturating_sub(self.upload_bounds.len()))
                .map_err(|_| GpuError::Frame("GPU culling bounds allocation failed"))?;
            self.upload_bounds.clear();
            self.upload_bounds.extend(self.box_instances.iter().map(|b| {
                if billboard {
                    billboard_bounds(b)
                } else {
                    box_bounds(b)
                }
            }));
            boxes
                .culler()
                .upload_bounds_with_scratch(&self.gpu.queue, &self.upload_bounds, &mut self.packed_bounds)
                .map_err(|_| GpuError::Frame("GPU culling bounds upload failed"))?;
        }
        Ok(())
    }

    /// Enable complementary screen-door coverage between the two box LODs.
    /// The near and far distances become the start and end of the fade band.
    pub fn set_gpu_lod_crossfade(&mut self, enabled: bool) -> Result<(), GpuError> {
        let lod = self.box_lod.as_mut().ok_or(GpuError::Frame("enable box LOD before crossfade"))?;
        if lod.crossfade != enabled {
            lod.crossfade = enabled;
            self.temporal_aa.scene_changed();
        }
        Ok(())
    }

    pub fn mesh_visibility_stats(&self) -> MeshVisibilityStats {
        self.mesh_buffers.as_ref().map_or_else(MeshVisibilityStats::default, |batch| MeshVisibilityStats {
            total: batch.draws.len(),
            opaque: batch.camera_visible.iter().filter(|&&visible| visible).count(),
            shadow: batch.shadow_visible.iter().filter(|&&visible| visible).count(),
        })
    }

    /// GPU allocation sizes for active forward mesh geometry buffers.
    pub fn mesh_buffer_memory(&self) -> MeshBufferMemory {
        self.mesh_buffers.as_ref().map_or_else(MeshBufferMemory::default, |batch| MeshBufferMemory {
            vertex_bytes: batch.vertices.size(),
            previous_position_bytes: batch.previous_positions.size(),
            index_bytes: batch.indices.size(),
        })
    }

    /// Counts from the most recently begun frame.
    pub fn box_visibility_stats(&self) -> BoxVisibilityStats {
        BoxVisibilityStats {
            total: self.box_instances.len() as u32,
            opaque: self.visible_count,
            shadow: self.shadow_count,
        }
    }

    pub fn new(gpu: GpuContext, format: TextureFormat, width: u32, height: u32) -> Result<Self, GpuError> {
        Self::with_reticle(gpu, format, width, height, false)
    }

    pub fn with_reticle(
        gpu: GpuContext,
        format: TextureFormat,
        width: u32,
        height: u32,
        reticle: bool,
    ) -> Result<Self, GpuError> {
        let opaque = pipeline(&gpu, SCENE, HDR, Stage::Opaque)?;
        let src = POST.replace("const RETICLE = false;", &format!("const RETICLE = {reticle};"));
        let post = pipeline(&gpu, &src, format, Stage::Tonemap)?;
        let sprites = pipeline(&gpu, SPRITES, HDR, Stage::Sprites)?;
        let exposure = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("exposure EV"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut auto_exposure = AutoExposure::new(&gpu.device, &gpu.queue);
        let color_grading = ColorGrading::new(&gpu.device, &gpu.queue);
        let mut ambient_occlusion = AmbientOcclusion::new(&gpu.device);
        let mut screen_reflections = ScreenReflections::new(&gpu.device);
        let mut temporal_aa = TemporalAA::new(&gpu.device);
        let sky = Sky::new(&gpu, HDR, DEPTH)?;
        let targets = Attachments::new(
            &gpu.device,
            &post,
            &sprites,
            [&exposure, &auto_exposure.state, &color_grading.params, &screen_reflections.params, &temporal_aa.params],
            [width, height],
            None,
            AttachmentEffects::default(),
        )?;
        auto_exposure.bind_hdr(&gpu.device, &targets.hdr);
        ambient_occlusion.bind(&gpu.device, &targets.depth, &targets.surface, &targets.ao);
        temporal_aa.bind(
            &gpu.device,
            &targets.hdr,
            &targets.depth,
            &targets.motion,
            (&targets.reflections.view, &targets.ao.view),
            &targets.temporal,
        );
        screen_reflections.bind(&gpu.device, &targets.depth, &targets.surface, &targets.hdr, &targets.reflections);
        let mut bloom = Bloom::new(&gpu.device);
        bloom.bind(&gpu.device, &targets.hdr, &targets.bloom);
        let camera = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("frame"),
            size: 448,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow = pipeline(&gpu, SCENE, HDR, Stage::Shadow)?;
        let shadow_camera = bind(&gpu.device, 0, &shadow, camera.as_entire_binding())?;
        let sun_depth = view(
            &gpu.device,
            Extent3d { width: SUN_SHADOW_RESOLUTION, height: SUN_SHADOW_RESOLUTION, depth_or_array_layers: 1 },
            DEPTH,
        );
        let foliage_lighting_layout = crate::instanced_mesh::foliage_lighting_layout(&gpu.device);
        let fog = VolumetricFog::new(&gpu, HDR, &targets.depth, &sun_depth)?;
        let underwater = Underwater::new(&gpu, HDR, &targets.depth)?;
        let clouds = VolumetricClouds::new(&gpu, HDR, &targets.depth, targets.size)?;
        let scene = bind(&gpu.device, 0, &opaque, camera.as_entire_binding())?;
        let mesh = pipeline(&gpu, SCENE, HDR, Stage::Mesh)?;
        let transparent_mesh = pipeline(&gpu, SCENE, HDR, Stage::TransparentMesh)?;
        let mesh_shadow = pipeline(&gpu, SCENE, HDR, Stage::MeshShadow)?;
        let cascades = ForwardCascades::new(&gpu, None, 0., &shadow, &mesh_shadow)?;
        let spot_shadow = ForwardSpotShadow::new(&gpu, &shadow, &mesh_shadow)?;
        let point_shadows = PointShadows::new(&gpu, None, &[], &[], &shadow, &mesh_shadow)?;
        let environment = EnvironmentLighting::new(&gpu, None, 1.)?;
        let mesh_scene = bind(&gpu.device, 0, &mesh, camera.as_entire_binding())?;
        let transparent_mesh_scene = bind(&gpu.device, 0, &transparent_mesh, camera.as_entire_binding())?;
        let clustered_lights = ClusteredLights::new(&gpu, None, Vec::new())?;
        let foliage_lighting = foliage_lighting_binding(
            &gpu.device,
            &foliage_lighting_layout,
            &sun_depth,
            &camera,
            &cascades.receiver,
            (&spot_shadow, &clustered_lights, &point_shadows, &environment),
        );
        let sun_read = clustered_lights.bind(
            &gpu,
            &opaque,
            &sun_depth,
            &cascades.receiver,
            (&spot_shadow, &point_shadows, &environment),
        );
        let mesh_sun = clustered_lights.bind(
            &gpu,
            &mesh,
            &sun_depth,
            &cascades.receiver,
            (&spot_shadow, &point_shadows, &environment),
        );
        let transparent_mesh_sun = clustered_lights.bind(
            &gpu,
            &transparent_mesh,
            &sun_depth,
            &cascades.receiver,
            (&spot_shadow, &point_shadows, &environment),
        );
        let mesh_shadow_camera = bind(&gpu.device, 0, &mesh_shadow, camera.as_entire_binding())?;
        let mipmaps = MipmapGenerator::new(&gpu)?;
        let white_texture = image_texture(&gpu, &mipmaps, [1, 1], &[255; 4], &SamplerDescriptor::default(), true)?;
        let neutral_mr_texture =
            image_texture(&gpu, &mipmaps, [1, 1], &[255; 4], &SamplerDescriptor::default(), false)?;
        let emissive_texture = image_texture(&gpu, &mipmaps, [1, 1], &[255; 4], &SamplerDescriptor::default(), true)?;
        let normal_texture =
            image_texture(&gpu, &mipmaps, [1, 1], &[127, 127, 255, 255], &SamplerDescriptor::default(), false)?;
        let ao_texture =
            image_texture(&gpu, &mipmaps, [1, 1], &[255, 255, 255, 255], &SamplerDescriptor::default(), false)?;
        let visible_instances = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("visible boxes"),
            size: (LIMIT * std::mem::size_of::<BoxInstance>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST | BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shadow_instances = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("sun shadow boxes"),
            size: (LIMIT * std::mem::size_of::<BoxInstance>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sprite_camera = bind(&gpu.device, 0, &sprites, camera.as_entire_binding())?;
        let batch = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("sprite instances"),
            size: 4096 * 32,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            scene_source: SCENE.to_owned(),
            gpu,
            sprites,
            sprite_camera,
            shadow,
            shadow_camera,
            sun_depth,
            foliage_lighting_layout,
            foliage_lighting,
            foliage_shadow_bindings: Vec::new(),
            cascades,
            spot_shadow,
            point_shadows,
            environment,
            sun_read,
            box_lighting_dirty: false,
            batch,
            particle_count: 0,
            opaque,
            post,
            exposure,
            auto_exposure,
            bloom,
            color_grading,
            ambient_occlusion,
            screen_reflections,
            temporal_aa,
            sky,
            fog,
            underwater,
            clouds,
            exposure_ev: 0.,
            tone_mapper: ToneMapper::Filmic,
            camera,
            scene,
            visible_instances,
            shadow_instances,
            gpu_boxes: None,
            box_occlusion: None,
            box_lod: None,
            box_instances: Vec::new(),
            box_bounds: Vec::new(),
            upload_bounds: Vec::new(),
            packed_bounds: Vec::new(),
            visible_boxes: Vec::new(),
            shadow_boxes: Vec::new(),
            camera_cull_key: None,
            shadow_cull_key: None,
            shadow_map_key: None,
            visible_count: 0,
            shadow_count: 0,
            mesh,
            transparent_mesh,
            mesh_shadow,
            mesh_scene,
            mesh_sun,
            transparent_mesh_scene,
            transparent_mesh_sun,
            mesh_shadow_camera,
            mesh_buffers: None,
            indexed_materials: None,
            virtual_material: None,
            virtual_feedback: None,
            white_texture,
            neutral_mr_texture,
            emissive_texture,
            normal_texture,
            ao_texture,
            sun_direction: glam::Vec3::new(-0.55, 0.83, 0.42).normalize(),
            sun_radiance: glam::Vec3::new(1.85, 1.52, 1.18),
            ambient_intensity: 1.,
            distance_fog_density: 0.00017,
            surface_wetness: 0.,
            shadow_bias: 0.00065,
            shadow_filter_radius: 1,
            point_light: None,
            clustered_lights,
            spot_light: None,
            mipmaps,
            targets,
            attachment_budget: None,
            tracked_gpu_payload_budget: None,
            tracked_external_gpu_payload_bytes: 0,
            water: Default::default(),
            next_water_id: 0,
            water_scene: None,
        })
    }

    /// Add a transparent water surface. Submit overlapping surfaces far to near.
    pub fn add_water(
        &mut self,
        mesh: &gv_terrain::water::WaterMesh,
        tint: [f32; 4],
        refraction_pixels: f32,
    ) -> Result<usize, GpuError> {
        if tint.iter().any(|v| !v.is_finite())
            || tint[..3].iter().any(|v| *v < 0.)
            || !(0. ..=1.).contains(&tint[3])
            || !refraction_pixels.is_finite()
            || !(0. ..=64.).contains(&refraction_pixels)
        {
            return Err(GpuError::Frame("invalid water settings"));
        }
        let [width, height] = self.targets.size;
        let mut effects = self.attachment_effects();
        if self.water_scene.is_none() {
            effects.water_refraction = true;
            Self::check_attachment_budget(width, height, self.attachment_budget, effects)?;
        }
        if self.tracked_gpu_payload_budget.is_some() {
            let water_payload = crate::water_surface::WaterRenderer::estimated_initial_gpu_payload_bytes(mesh)?;
            self.check_tracked_gpu_payload_budget_for_attachments_with_extra(width, height, effects, water_payload)?;
        }
        let mut renderer = crate::water_surface::WaterRenderer::new(&self.gpu, mesh, HDR, DEPTH)?;
        let scene = self.water_scene.get_or_insert_with(|| water_snapshot(&self.gpu.device, self.targets.size));
        renderer.set_refraction_scene(&self.gpu.device, &scene.create_view(&Default::default()));
        renderer.set_reflection_depth(&self.gpu.device, &self.targets.depth);
        renderer.set_refraction_strength(&self.gpu.queue, refraction_pixels)?;
        renderer.set_sky_inputs(&self.gpu.device, self.sky.reflection_inputs());
        let id = self.next_water_id;
        self.next_water_id = id.checked_add(1).ok_or(GpuError::Frame("water surface ID exhausted"))?;
        self.water.insert(
            id,
            WaterDraw {
                renderer,
                tint,
                grid: None,
                scene_grid: None,
                #[cfg(feature = "world-partition")]
                partition_mesh: Default::default(),
            },
        );
        self.temporal_aa.scene_changed();
        Ok(id)
    }

    /// Set water absorption per color channel in inverse world units.
    pub fn set_water_absorption(&mut self, id: usize, coefficients: Option<[f32; 3]>) -> Result<(), GpuError> {
        let water = self.water.get(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        water.renderer.set_absorption(&self.gpu.queue, coefficients)?;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Advance cloud advection, water ripples and registered water-body waves.
    /// Call once per frame with elapsed seconds. Manual water meshes retain their vertices.
    pub fn set_environment_time(&mut self, seconds: f32) -> Result<(), GpuError> {
        if !seconds.is_finite() {
            return Err(GpuError::Frame("invalid environment time"));
        }
        self.clouds.set_time(seconds)?;
        self.underwater.set_time(seconds);
        let mut grids = Vec::new();
        for (&id, water) in &self.water {
            water.renderer.set_surface_time(&self.gpu.queue, seconds)?;
            if water.grid.is_some() {
                grids.push(id);
            }
        }
        for id in grids {
            self.update_water_body(id, f64::from(seconds))?;
        }
        Ok(())
    }

    /// Update a manually submitted water mesh with a fixed vertex count.
    /// Its triangle footprint may grow or shrink as cells become wet or dry.
    pub fn update_water_mesh(&mut self, id: usize, mesh: &gv_terrain::water::WaterMesh) -> Result<(), GpuError> {
        self.check_water_mesh_payload(id, mesh)?;
        let water = self.water.get_mut(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        water.renderer.update_mesh(&self.gpu, mesh)?;
        water.scene_grid = None;
        Ok(())
    }

    fn check_water_mesh_payload(&self, id: usize, mesh: &gv_terrain::water::WaterMesh) -> Result<(), GpuError> {
        let water = self.water.get(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        if water.grid.is_some() {
            return Err(GpuError::Frame("water body requires grid updates"));
        }
        if self.tracked_gpu_payload_budget.is_some() {
            let current_total = self
                .tracked_gpu_memory_bytes()?
                .checked_add(self.tracked_external_gpu_payload_bytes)
                .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
            let previous_bytes = water.renderer.geometry_buffer_bytes();
            let projected_bytes = water.renderer.projected_geometry_buffer_bytes_for_update(mesh)?;
            check_payload_replacement_budget(
                self.tracked_gpu_payload_budget,
                current_total,
                previous_bytes,
                projected_bytes,
            )?;
        }
        Ok(())
    }

    /// Register a scene surface using the same ripple events as water queries.
    /// The returned surface uses explicit mesh updates.
    pub fn add_scene_water(
        &mut self,
        frame: &SceneWaterFrame<'_>,
        tint: [f32; 4],
        refraction_pixels: f32,
    ) -> Result<usize, GpuError> {
        let id = self.add_water(&frame.mesh()?, tint, refraction_pixels)?;
        if let gv_terrain::water_scene::MeshDetail::Body(cells) = frame.detail {
            self.water.get_mut(&id).expect("new water surface").scene_grid = Some(SceneWaterGrid {
                surface: frame.surface,
                cells,
                origin: frame.origin,
                vertices: Default::default(),
            });
        }
        Ok(id)
    }

    /// Update a registered scene surface with its current ripple events.
    /// Keep the origin and detail consistent with registration.
    pub fn update_scene_water(&mut self, id: usize, frame: &SceneWaterFrame<'_>) -> Result<(), GpuError> {
        if let gv_terrain::water_scene::MeshDetail::Body(cells) = frame.detail {
            let water = self.water.get_mut(&id).ok_or(GpuError::Frame("unknown water surface"))?;
            if let Some(grid) = &mut water.scene_grid {
                if grid.surface == frame.surface && grid.cells == cells && grid.origin == frame.origin {
                    frame
                        .scene
                        .body_vertices_with_ripples_into(
                            frame.surface,
                            cells,
                            frame.origin,
                            frame.seconds,
                            frame.ripples,
                            &mut grid.vertices,
                        )
                        .ok_or(GpuError::Frame("invalid water scene surface"))?;
                    return water.renderer.update_vertices(
                        &self.gpu.queue,
                        &grid.vertices.positions,
                        &grid.vertices.normals,
                    );
                }
            }
        }
        self.update_water_mesh(id, &frame.mesh()?)
    }

    /// Register a resident partition tile, including tiles that are currently dry.
    /// Keep the returned ID and origin for subsequent updates.
    #[cfg(feature = "world-partition")]
    pub fn add_partition_water(
        &mut self,
        water: &mut gv_world::partition_water::PartitionWater,
        name: &str,
        origin: glam::DVec3,
        min_depth: f64,
        tint: [f32; 4],
        refraction_pixels: f32,
    ) -> Result<usize, GpuError> {
        self.add_partition_water_with_stats(water, name, origin, min_depth, tint, refraction_pixels).map(|(id, _)| id)
    }

    /// Register a tile and report its initial logical geometry upload.
    #[cfg(feature = "world-partition")]
    pub fn add_partition_water_with_stats(
        &mut self,
        water: &mut gv_world::partition_water::PartitionWater,
        name: &str,
        origin: glam::DVec3,
        min_depth: f64,
        tint: [f32; 4],
        refraction_pixels: f32,
    ) -> Result<(usize, crate::water_surface::WaterUploadStats), GpuError> {
        let revision = water.pending_mesh_revision(name);
        let mesh = water.mesh(name, origin, min_depth).ok_or(GpuError::Frame("invalid partition water tile"))?;
        let id = self.add_water(&mesh, tint, refraction_pixels)?;
        if let Some(revision) = revision {
            water.acknowledge_mesh_revision(name, revision);
        }
        Ok((id, crate::water_surface::WaterUploadStats::initial_mesh(&mesh)))
    }

    /// Upload a resident tile using the same origin and depth threshold as registration.
    /// A failed upload leaves the tile pending for retry.
    #[cfg(feature = "world-partition")]
    pub fn update_partition_water(
        &mut self,
        water: &mut gv_world::partition_water::PartitionWater,
        name: &str,
        id: usize,
        origin: glam::DVec3,
        min_depth: f64,
    ) -> Result<(), GpuError> {
        self.update_partition_water_with_stats(water, name, id, origin, min_depth).map(|_| ())
    }

    /// Update a tile and report the actual GPU upload size.
    #[cfg(feature = "world-partition")]
    pub fn update_partition_water_with_stats(
        &mut self,
        water: &mut gv_world::partition_water::PartitionWater,
        name: &str,
        id: usize,
        origin: glam::DVec3,
        min_depth: f64,
    ) -> Result<crate::water_surface::WaterUploadStats, GpuError> {
        let revision = water.pending_mesh_revision(name);
        let budget = self.tracked_gpu_payload_budget;
        let current_total = if budget.is_some() {
            Some(
                self.tracked_gpu_memory_bytes()?
                    .checked_add(self.tracked_external_gpu_payload_bytes)
                    .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?,
            )
        } else {
            None
        };
        let draw = self.water.get_mut(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        if draw.grid.is_some() {
            return Err(GpuError::Frame("water body requires grid updates"));
        }
        water
            .mesh_into(name, origin, min_depth, &mut draw.partition_mesh)
            .ok_or(GpuError::Frame("invalid partition water tile"))?;
        if let Some(current_total) = current_total {
            let previous_bytes = draw.renderer.geometry_buffer_bytes();
            let projected_bytes = draw.renderer.projected_geometry_buffer_bytes_for_update(&draw.partition_mesh)?;
            check_payload_replacement_budget(budget, current_total, previous_bytes, projected_bytes)?;
        }
        let stats = draw.renderer.update_mesh_with_stats(&self.gpu, &draw.partition_mesh)?;
        draw.scene_grid = None;
        if let Some(revision) = revision {
            water.acknowledge_mesh_revision(name, revision);
        }
        Ok(stats)
    }

    /// Upload at most budget pending tiles with registered GPU destinations.
    /// Candidate storage is bounded by the batch budget. Failed or unregistered
    /// tiles remain pending. Keep the cursor between calls to ensure a failing
    /// tile does not starve later tiles.
    #[cfg(feature = "world-partition")]
    pub fn update_pending_partition_water(
        &mut self,
        water: &mut gv_world::partition_water::PartitionWater,
        targets: &std::collections::BTreeMap<String, PartitionWaterTarget>,
        budget: usize,
        cursor: &mut Option<String>,
    ) -> PartitionWaterUploads {
        if budget == 0 {
            return PartitionWaterUploads::default();
        }
        let candidate_limit =
            budget.min(water.pending_mesh_updates().filter(|name| targets.contains_key(*name)).count());
        let mut candidates = Vec::new();
        if candidates.try_reserve_exact(candidate_limit).is_err() {
            return PartitionWaterUploads::default();
        }
        if let Some(last) = cursor.as_deref() {
            for name in water.pending_mesh_updates().filter(|name| *name > last) {
                if candidates.len() == budget {
                    break;
                }
                if !push_partition_water_candidate(&mut candidates, targets, name) {
                    return PartitionWaterUploads::default();
                }
            }
        }
        let remaining = budget.saturating_sub(candidates.len());
        if remaining > 0 {
            for name in water.pending_mesh_updates().filter(|name| cursor.as_deref().is_none_or(|last| *name <= last)) {
                if candidates.len() == budget {
                    break;
                }
                if !push_partition_water_candidate(&mut candidates, targets, name) {
                    return PartitionWaterUploads::default();
                }
            }
        }
        let mut report = PartitionWaterUploads::default();
        if report.updated.try_reserve_exact(candidates.len()).is_err()
            || report.failed.try_reserve_exact(candidates.len()).is_err()
        {
            return report;
        }
        for (name, target) in candidates {
            let mut cursor_value = String::new();
            if cursor_value.try_reserve_exact(name.len()).is_err() {
                report.failed.push((name, GpuError::Frame("water cursor allocation failed")));
                continue;
            }
            cursor_value.push_str(&name);
            *cursor = Some(cursor_value);
            match self.update_partition_water_with_stats(water, &name, target.surface, target.origin, target.min_depth)
            {
                Ok(stats) => {
                    report.vertex_bytes = report.vertex_bytes.saturating_add(stats.vertex_bytes);
                    report.index_bytes = report.index_bytes.saturating_add(stats.index_bytes);
                    report.buffer_recreations =
                        report.buffer_recreations.saturating_add(usize::from(stats.index_buffer_recreated));
                    report.updated.push(name);
                }
                Err(error) => report.failed.push((name, error)),
            }
        }
        report
    }

    /// Add a bounded water body with a fixed grid and floating origin.
    pub fn add_water_body(
        &mut self,
        body: &gv_terrain::water::WaterBody,
        cells: [u32; 2],
        origin: glam::DVec3,
        seconds: f64,
        tint: [f32; 4],
        refraction_pixels: f32,
    ) -> Result<usize, GpuError> {
        let mesh = body.grid(cells, origin, seconds).ok_or(GpuError::Frame("invalid water grid"))?;
        let id = self.add_water(&mesh, tint, refraction_pixels)?;
        self.water.get_mut(&id).expect("new water surface").grid = Some(WaterGrid {
            body: body.clone(),
            cells,
            origin,
            seconds,
            shoreline: None,
            vertices: Default::default(),
            depths: Vec::new(),
        });
        Ok(id)
    }

    /// Resample a registered water body without rebuilding its index buffer.
    /// The grid origin and resolution remain fixed for the surface lifetime.
    pub fn update_water_body(&mut self, id: usize, seconds: f64) -> Result<(), GpuError> {
        let water = self.water.get_mut(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        let grid = water.grid.as_mut().ok_or(GpuError::Frame("water surface has no grid"))?;
        if !seconds.is_finite() {
            return Err(GpuError::Frame("invalid water time"));
        }
        if seconds == grid.seconds || !grid.body.surface.is_animated() {
            grid.seconds = seconds;
            return Ok(());
        }
        let [min, max] = grid.body.bounds();
        grid.body
            .surface
            .grid_vertices_into(min, max, grid.cells, grid.origin, seconds, &mut grid.vertices)
            .ok_or(GpuError::Frame("invalid water grid sample"))?;
        let positions = &grid.vertices.positions;
        if let Some(shore) = &grid.shoreline {
            shore.depths(positions, &mut grid.depths)?;
        }
        water.renderer.update_vertices(&self.gpu.queue, positions, &grid.vertices.normals)?;
        if let Some(shore) = &grid.shoreline {
            water.renderer.set_shoreline_depths(&self.gpu.queue, &grid.depths, shore.fade_distance)?;
        }
        grid.seconds = seconds;
        Ok(())
    }

    /// Cache terrain heights for a bounded water body. Missing ground is treated as dry.
    /// Resample after terrain edits or changes in terrain residency.
    pub fn set_water_body_shoreline(
        &mut self,
        id: usize,
        fade_distance: f32,
        ground: impl Fn(f64, f64) -> Option<f64>,
    ) -> Result<(), GpuError> {
        if !fade_distance.is_finite() || fade_distance <= 0. {
            return Err(GpuError::Frame("invalid water shoreline fade distance"));
        }
        let water = self.water.get_mut(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        let grid = water.grid.as_mut().ok_or(GpuError::Frame("water surface has no grid"))?;
        let [min, max] = grid.body.bounds();
        let vertices = grid
            .body
            .surface
            .grid_vertices(min, max, grid.cells, grid.origin, grid.seconds)
            .ok_or(GpuError::Frame("invalid water grid sample"))?;
        let mut heights = Vec::new();
        heights
            .try_reserve_exact(vertices.positions.len())
            .map_err(|_| GpuError::Frame("water shoreline allocation failed"))?;
        for p in &vertices.positions {
            let world = grid.origin + glam::Vec3::from_array(*p).as_dvec3();
            let height = match ground(world.x, world.z) {
                Some(h) => {
                    let local = (h - grid.origin.y) as f32;
                    if !local.is_finite() {
                        return Err(GpuError::Frame("invalid shoreline ground height"));
                    }
                    Some(local)
                }
                None => None,
            };
            heights.push(height);
        }
        let shoreline = WaterShoreline { ground: heights, fade_distance };
        let mut depths = Vec::new();
        shoreline.depths(&vertices.positions, &mut depths)?;
        water.renderer.set_shoreline_depths(&self.gpu.queue, &depths, fade_distance)?;
        grid.depths = depths;
        grid.shoreline = Some(shoreline);
        Ok(())
    }

    pub fn clear_water_body_shoreline(&mut self, id: usize) -> Result<(), GpuError> {
        let water = self.water.get_mut(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        let grid = water.grid.as_mut().ok_or(GpuError::Frame("water surface has no grid"))?;
        water.renderer.clear_shoreline(&self.gpu.queue);
        grid.shoreline = None;
        Ok(())
    }

    /// Access a surface to update waves or shoreline depths without rebuilding its topology.
    pub fn water_surface(&self, id: usize) -> Option<&crate::water_surface::WaterRenderer> {
        self.water.get(&id).map(|w| &w.renderer)
    }

    /// Number of registered water surfaces, including manually submitted meshes.
    pub fn water_surface_count(&self) -> usize {
        self.water.len()
    }

    /// Release one surface without changing the IDs of other surfaces.
    /// IDs remain invalid after removal and are never reused by this renderer.
    pub fn remove_water(&mut self, id: usize) -> Result<(), GpuError> {
        self.water.remove(&id).ok_or(GpuError::Frame("unknown water surface"))?;
        if self.water.is_empty() {
            self.water_scene = None;
        }
        self.temporal_aa.scene_changed();
        Ok(())
    }

    pub fn clear_water(&mut self) {
        self.water.clear();
        self.water_scene = None;
        self.temporal_aa.scene_changed();
    }

    /// Estimated logical bytes for persistent viewport targets. Disabled post effects use 1x1 fallbacks.
    /// Driver allocation overhead is excluded.
    pub fn attachment_pool_bytes(&self) -> Result<u64, GpuError> {
        let [width, height] = self.targets.size;
        attachment_bytes(width, height, self.attachment_effects()).ok_or(GpuError::Frame("attachment size overflow"))
    }

    /// Return a per-group estimate for the current viewport resolution.
    pub fn screen_attachment_memory(&self) -> Result<ScreenAttachmentMemory, GpuError> {
        let [width, height] = self.targets.size;
        self.screen_attachment_memory_for_resolution(width, height)
    }

    /// Estimate persistent screen-target storage with current effects at another resolution without allocating it.
    pub fn screen_attachment_memory_for_resolution(
        &self,
        width: u32,
        height: u32,
    ) -> Result<ScreenAttachmentMemory, GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::Frame("screen attachment dimensions must be nonzero"));
        }
        attachment_memory(width, height, self.attachment_effects()).ok_or(GpuError::Frame("attachment size overflow"))
    }

    fn attachment_effects(&self) -> AttachmentEffects {
        AttachmentEffects {
            bloom: self.bloom.intensity() > 0.,
            clouds: self.clouds.enabled(),
            ambient_occlusion: self.ambient_occlusion.enabled(),
            reflections: self.screen_reflections.enabled(),
            temporal: self.temporal_aa.enabled(),
            water_refraction: self.water_scene.is_some(),
        }
    }

    fn rebuild_effect_targets(&mut self) -> Result<(), GpuError> {
        let [width, height] = self.targets.size;
        let effects = self.attachment_effects();
        Self::check_attachment_budget(width, height, self.attachment_budget, effects)?;
        self.check_tracked_gpu_payload_budget_for_attachments(width, height, effects)?;
        let previous_effects = self.targets.effects;
        self.targets.set_effects(&self.gpu.device, effects);
        if let Err(error) = self.rebind_effect_bindings() {
            self.targets.set_effects(&self.gpu.device, previous_effects);
            let _ = self.rebind_effect_bindings();
            return Err(error);
        }
        Ok(())
    }

    fn rebind_effect_bindings(&mut self) -> Result<(), GpuError> {
        self.bloom.bind(&self.gpu.device, &self.targets.hdr, &self.targets.bloom);
        self.ambient_occlusion.bind(&self.gpu.device, &self.targets.depth, &self.targets.surface, &self.targets.ao);
        self.temporal_aa.bind(
            &self.gpu.device,
            &self.targets.hdr,
            &self.targets.depth,
            &self.targets.motion,
            (&self.targets.reflections.view, &self.targets.ao.view),
            &self.targets.temporal,
        );
        self.screen_reflections.bind(
            &self.gpu.device,
            &self.targets.depth,
            &self.targets.surface,
            &self.targets.hdr,
            &self.targets.reflections,
        );
        self.targets.rebind_resolve(
            &self.gpu.device,
            &self.post,
            [
                &self.exposure,
                &self.auto_exposure.state,
                &self.color_grading.params,
                &self.screen_reflections.params,
                &self.temporal_aa.params,
            ],
        )?;
        Ok(())
    }

    /// Allocated GPU buffer sizes for the current mesh batch, including its
    /// current-position, previous-position, and index buffers.
    pub fn mesh_buffer_bytes(&self) -> u64 {
        self.mesh_buffers.as_ref().map_or(0, |batch| {
            batch
                .vertices
                .size()
                .saturating_add(batch.previous_positions.size())
                .saturating_add(batch.indices.size())
                .saturating_add(batch.skin_target.as_ref().map_or(0, crate::skinning::SkinMeshTarget::gpu_memory_bytes))
        })
    }

    /// Logical GPU capacity of persistent box, sprite, culling, LOD and occlusion buffers.
    /// Pipeline objects and backend allocation overhead are excluded.
    pub fn visibility_buffer_bytes(&self) -> u64 {
        let base = self
            .visible_instances
            .size()
            .saturating_add(self.shadow_instances.size())
            .saturating_add(self.batch.size());
        base.saturating_add(self.gpu_boxes.as_ref().map_or(0, BoxCompaction::buffer_bytes))
            .saturating_add(self.box_lod.as_ref().map_or(0, BoxLod::buffer_bytes))
            .saturating_add(self.box_occlusion.as_ref().map_or(0, BoxOcclusion::buffer_bytes))
    }

    /// Retained CPU capacities for box instances, bounds, culling and draw scratch vectors.
    pub fn visibility_cpu_buffer_bytes(&self) -> usize {
        let bytes = |capacity: usize, stride: usize| capacity.saturating_mul(stride);
        [
            bytes(self.box_instances.capacity(), std::mem::size_of::<BoxInstance>()),
            bytes(self.box_bounds.capacity(), std::mem::size_of::<(glam::Vec3, glam::Vec3)>()),
            bytes(self.upload_bounds.capacity(), std::mem::size_of::<(glam::Vec3, glam::Vec3)>()),
            bytes(self.packed_bounds.capacity(), std::mem::size_of::<[f32; 8]>()),
            bytes(self.visible_boxes.capacity(), std::mem::size_of::<BoxInstance>()),
            bytes(self.shadow_boxes.capacity(), std::mem::size_of::<BoxInstance>()),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add)
        .saturating_add(self.foliage_shadow_bindings.capacity().saturating_mul(std::mem::size_of::<BindGroup>()))
        .saturating_add(self.box_occlusion.as_ref().map_or(0, |occlusion| occlusion.pyramid.cpu_memory_bytes()))
    }

    /// Retained CPU capacities for mesh positions, indices, draw visibility and bounds scratch vectors.
    /// Bounds-tree storage, allocator metadata, and GPU resources are excluded.
    pub fn mesh_cpu_buffer_bytes(&self) -> usize {
        self.mesh_buffers.as_ref().map_or(0, |batch| {
            let bytes = |capacity: usize, stride: usize| capacity.saturating_mul(stride);
            [
                bytes(batch.current_positions.capacity(), std::mem::size_of::<[f32; 3]>()),
                bytes(batch.index_data.capacity(), std::mem::size_of::<u32>()),
                bytes(batch.motion_ranges.capacity(), std::mem::size_of::<std::ops::Range<usize>>()),
                bytes(batch.draws.capacity(), std::mem::size_of::<MeshBatchDraw>()),
                bytes(batch.bounds_scratch.capacity(), std::mem::size_of::<(glam::Vec3, glam::Vec3)>()),
                bytes(batch.bounds_updates.capacity(), std::mem::size_of::<(usize, glam::Vec3, glam::Vec3)>()),
                bytes(batch.camera_visible.capacity(), std::mem::size_of::<bool>()),
                bytes(batch.shadow_visible.capacity(), std::mem::size_of::<bool>()),
                bytes(batch.transparent_order.capacity(), std::mem::size_of::<usize>()),
            ]
            .into_iter()
            .fold(0usize, usize::saturating_add)
        })
    }

    /// Retained CPU capacity for water geometry mirrors and update scratch.
    /// GPU buffers and allocator overhead are excluded.
    pub fn water_cpu_update_capacity_bytes(&self) -> Result<usize, GpuError> {
        self.water.values().try_fold(0usize, |total, surface| {
            surface
                .renderer
                .retained_cpu_update_capacity_bytes()
                .map(|bytes| total.saturating_add(bytes).saturating_add(surface.retained_grid_cpu_bytes()))
        })
    }

    /// Allocated GPU bytes for all water geometry buffers, excluding parameters
    /// and driver allocation overhead.
    pub fn water_geometry_buffer_bytes(&self) -> u64 {
        self.water.values().fold(0u64, |total, surface| total.saturating_add(surface.renderer.geometry_buffer_bytes()))
    }

    /// Persistent per-surface uniforms and fallback texels, excluding geometry buffers.
    pub fn water_parameter_buffer_bytes(&self) -> u64 {
        self.water.values().fold(0u64, |total, surface| total.saturating_add(surface.renderer.parameter_buffer_bytes()))
    }

    /// Release excess retained water index buffers and CPU diff scratch after a scene or footprint shrinks.
    /// Returns logical GPU and CPU bytes released across all water surfaces.
    pub fn trim_water_geometry_capacity(&mut self) -> Result<(u64, usize), GpuError> {
        let mut gpu_released = 0u64;
        let mut cpu_released = 0usize;
        for surface in self.water.values_mut() {
            let (gpu, cpu) = surface.renderer.trim_geometry_capacity(&self.gpu)?;
            gpu_released = gpu_released.saturating_add(gpu);
            cpu_released = cpu_released.saturating_add(cpu);
        }
        Ok((gpu_released, cpu_released))
    }

    /// Allocated GPU buffers and retained CPU arrays for clustered point lighting.
    /// Driver overhead and allocator metadata are excluded.
    pub fn clustered_light_memory_bytes(&self) -> (u64, u64) {
        self.clustered_lights.memory_usage_bytes()
    }

    /// Logical storage for the retained sky panorama and optional imported HDR panorama.
    pub fn sky_texture_bytes(&self) -> u64 {
        self.sky.texture_bytes()
    }

    /// Logical storage for environment cubes, BRDF data and local reflection probes.
    pub fn environment_memory_bytes(&self) -> u64 {
        self.environment.memory_bytes()
    }

    /// GPU storage for the virtual physical page array, page table, config and feedback readback.
    pub fn virtual_material_memory_bytes(&self) -> u64 {
        self.virtual_material.as_ref().map_or(0, |(texture, _, _, _)| texture.memory_bytes()).saturating_add(
            self.virtual_feedback.as_ref().map_or(0, crate::virtual_feedback::VirtualFeedback::memory_bytes),
        )
    }

    /// Retained CPU page-table mirror for the active virtual material.
    pub fn virtual_material_cpu_memory_bytes(&self) -> usize {
        self.virtual_material.as_ref().map_or(0, |(texture, _, _, _)| texture.cpu_memory_bytes())
    }

    /// Logical Depth32Float bytes across the dedicated sun, cascade, spot and point shadow textures.
    pub fn shadow_texture_bytes(&self) -> u64 {
        let sun = u64::from(SUN_SHADOW_RESOLUTION).saturating_mul(u64::from(SUN_SHADOW_RESOLUTION)).saturating_mul(4);
        sun.saturating_add(
            self.cascades
                .maps
                .allocated_bytes()
                .saturating_add(self.spot_shadow.atlas.allocated_bytes())
                .saturating_add(self.point_shadows.shadow_texture_bytes()),
        )
    }

    /// Persistent cascade, spot and point shadow caster and matrix buffer capacity.
    pub fn shadow_buffer_bytes(&self) -> u64 {
        self.cascades
            .buffer_bytes()
            .saturating_add(self.spot_shadow.buffer_bytes())
            .saturating_add(self.point_shadows.buffer_bytes())
    }

    /// Retained CPU vectors used by cascade, spot and point shadow caster preparation.
    pub fn shadow_cpu_buffer_bytes(&self) -> usize {
        self.cascades
            .cpu_memory_bytes()
            .saturating_add(self.spot_shadow.cpu_memory_bytes())
            .saturating_add(self.point_shadows.cpu_memory_bytes())
    }

    /// Consolidated logical GPU payload owned by the forward renderer.
    /// Excludes viewport presentation storage and externally cached scene textures.
    pub fn tracked_gpu_memory_bytes(&self) -> Result<u64, GpuError> {
        let (clustered, _) = self.clustered_light_memory_bytes();
        Ok([
            self.mesh_buffer_bytes(),
            self.visibility_buffer_bytes(),
            self.water_geometry_buffer_bytes(),
            self.water_parameter_buffer_bytes(),
            self.indexed_material_storage_bytes(),
            self.fallback_mesh_texture_bytes(),
            self.shadow_texture_bytes(),
            self.shadow_buffer_bytes(),
            clustered,
            self.sky_texture_bytes(),
            self.environment_memory_bytes(),
            self.virtual_material_memory_bytes(),
            self.attachment_pool_bytes()?,
            self.renderer_parameter_buffer_bytes(),
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add))
    }

    /// Persistent frame, exposure, and rendering-effect parameter buffers.
    pub fn renderer_parameter_buffer_bytes(&self) -> u64 {
        [
            self.camera.size(),
            self.exposure.size(),
            self.auto_exposure.gpu_buffer_bytes(),
            self.bloom.gpu_buffer_bytes(),
            self.color_grading.gpu_buffer_bytes(),
            self.ambient_occlusion.gpu_buffer_bytes(),
            self.screen_reflections.gpu_buffer_bytes(),
            self.temporal_aa.gpu_buffer_bytes(),
            self.sky.gpu_buffer_bytes(),
            self.fog.gpu_buffer_bytes(),
            self.underwater.gpu_buffer_bytes(),
            self.clouds.gpu_buffer_bytes(),
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add)
    }

    /// Consolidated retained CPU payload owned by the forward renderer.
    /// Excludes allocator metadata, bounds-tree internals, and external scene caches.
    pub fn tracked_cpu_memory_bytes(&self) -> Result<usize, GpuError> {
        let (_, clustered) = self.clustered_light_memory_bytes();
        Ok([
            self.mesh_cpu_buffer_bytes(),
            self.visibility_cpu_buffer_bytes(),
            self.shadow_cpu_buffer_bytes(),
            self.virtual_material_cpu_memory_bytes(),
            self.water_cpu_update_capacity_bytes()?,
            self.scene_source.capacity(),
            self.bloom.cpu_memory_bytes(),
            usize::try_from(clustered).unwrap_or(usize::MAX),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add))
    }

    /// Retained CPU bytes for the renderer's source used to rebuild mesh pipelines.
    pub fn renderer_shader_source_bytes(&self) -> usize {
        self.scene_source.capacity()
    }

    /// Retained bind-group handle capacity used by bloom.
    pub fn bloom_cpu_memory_bytes(&self) -> usize {
        self.bloom.cpu_memory_bytes()
    }

    /// Configured limit for screen-sized renderer attachment storage.
    pub fn attachment_budget(&self) -> Option<u64> {
        self.attachment_budget
    }

    /// Remaining attachment budget, when a limit is configured.
    pub fn attachment_budget_remaining(&self) -> Result<Option<u64>, GpuError> {
        let used = self.attachment_pool_bytes()?;
        Ok(self.attachment_budget.and_then(|limit| limit.checked_sub(used)))
    }

    pub fn set_attachment_budget(&mut self, budget: Option<u64>) -> Result<(), GpuError> {
        let [width, height] = self.targets.size;
        Self::check_attachment_budget(width, height, budget, self.attachment_effects())?;
        self.check_tracked_gpu_payload_budget_for_attachments(width, height, self.attachment_effects())?;
        self.attachment_budget = budget;
        Ok(())
    }

    /// Configured cap for the tracked renderer-owned GPU payload estimate.
    /// Admission checks cover screen targets, mesh buffers, water-surface registration and retained water-index growth.
    pub fn tracked_gpu_payload_budget(&self) -> Option<u64> {
        self.tracked_gpu_payload_budget
    }

    /// Remaining tracked renderer-owned GPU payload headroom under the configured cap.
    pub fn tracked_gpu_payload_budget_remaining(&self) -> Result<Option<u64>, GpuError> {
        let Some(budget) = self.tracked_gpu_payload_budget else { return Ok(None) };
        let used = self.tracked_gpu_memory_bytes()?.saturating_add(self.tracked_external_gpu_payload_bytes);
        Ok(Some(budget.saturating_sub(used)))
    }

    /// Admit an external renderer-associated payload such as streamed scene textures.
    /// The caller owns and reports the external bytes; this check only combines
    /// them with this renderer's tracked subtotal under the configured cap.
    pub fn check_external_gpu_payload_bytes(&self, external_bytes: u64) -> Result<(), GpuError> {
        if self.tracked_gpu_payload_budget.is_none() {
            return Ok(());
        }
        let renderer_bytes = self.tracked_gpu_memory_bytes()?;
        check_external_payload_budget(self.tracked_gpu_payload_budget, renderer_bytes, external_bytes)
    }

    /// Publish the current external payload that must participate in later renderer admission checks.
    pub fn set_external_gpu_payload_bytes(&mut self, external_bytes: u64) -> Result<(), GpuError> {
        check_external_payload_budget(
            self.tracked_gpu_payload_budget,
            self.tracked_gpu_memory_bytes()?,
            external_bytes,
        )?;
        self.tracked_external_gpu_payload_bytes = external_bytes;
        Ok(())
    }

    fn check_tracked_gpu_payload_replacement(&self, replaced_bytes: u64, next_bytes: u64) -> Result<(), GpuError> {
        let total = self
            .tracked_gpu_memory_bytes()?
            .checked_add(self.tracked_external_gpu_payload_bytes)
            .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
        check_payload_replacement_budget(self.tracked_gpu_payload_budget, total, replaced_bytes, next_bytes)
    }

    /// Configure a renderer-wide logical GPU payload cap.
    /// Screen-target, mesh-buffer, and water-surface growth are admitted against this total; unrelated cache growth still uses its own budgets.
    pub fn set_tracked_gpu_payload_budget(&mut self, budget: Option<u64>) -> Result<(), GpuError> {
        if let Some(limit) = budget {
            let used = self
                .tracked_gpu_memory_bytes()?
                .checked_add(self.tracked_external_gpu_payload_bytes)
                .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
            if used > limit {
                return Err(GpuError::Frame("current renderer GPU payload exceeds requested budget"));
            }
        }
        self.tracked_gpu_payload_budget = budget;
        Ok(())
    }

    fn check_tracked_gpu_payload_budget_for_attachments(
        &self,
        width: u32,
        height: u32,
        effects: AttachmentEffects,
    ) -> Result<(), GpuError> {
        self.check_tracked_gpu_payload_budget_for_attachments_with_extra(width, height, effects, 0)
    }

    fn check_tracked_gpu_payload_budget_for_attachments_with_extra(
        &self,
        width: u32,
        height: u32,
        effects: AttachmentEffects,
        extra_bytes: u64,
    ) -> Result<(), GpuError> {
        let Some(budget) = self.tracked_gpu_payload_budget else { return Ok(()) };
        let total = self
            .tracked_gpu_memory_bytes()?
            .checked_add(self.tracked_external_gpu_payload_bytes)
            .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
        let current_attachments = self.attachment_pool_bytes()?;
        let next_attachments =
            attachment_bytes(width, height, effects).ok_or(GpuError::Frame("attachment size overflow"))?;
        let next_total = replace_payload_total(total, current_attachments, next_attachments)
            .and_then(|total| total.checked_add(extra_bytes))
            .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
        if next_total > budget {
            return Err(GpuError::Frame("renderer GPU payload budget exceeded by screen-target or water growth"));
        }
        Ok(())
    }

    fn check_attachment_budget(
        width: u32,
        height: u32,
        budget: Option<u64>,
        effects: AttachmentEffects,
    ) -> Result<(), GpuError> {
        let bytes = attachment_bytes(width, height, effects).ok_or(GpuError::Frame("attachment size overflow"))?;
        if budget.is_some_and(|limit| bytes > limit) {
            return Err(GpuError::Frame("screen-space attachment budget exceeded"));
        }
        Ok(())
    }

    /// Resize targets when dimensions change. Repeating the current size
    /// preserves GPU allocations and temporal history.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), GpuError> {
        Self::check_attachment_budget(width, height, self.attachment_budget, self.attachment_effects())?;
        self.check_tracked_gpu_payload_budget_for_attachments(width, height, self.attachment_effects())?;
        if self.targets.size == [width, height] {
            return Ok(());
        }
        self.rebuild_attachments(width, height)
    }

    fn rebuild_attachments(&mut self, width: u32, height: u32) -> Result<(), GpuError> {
        let dimensions_changed = self.targets.size != [width, height];
        let effects = self.attachment_effects();
        let targets = Attachments::new(
            &self.gpu.device,
            &self.post,
            &self.sprites,
            [
                &self.exposure,
                &self.auto_exposure.state,
                &self.color_grading.params,
                &self.screen_reflections.params,
                &self.temporal_aa.params,
            ],
            [width, height],
            self.attachment_budget,
            effects,
        )?;
        let occlusion = if self.box_occlusion.is_some() {
            let boxes = self.gpu_boxes.as_ref().ok_or(GpuError::Frame("GPU culling unavailable"))?;
            Some(
                BoxOcclusion::new(&self.gpu.device, &targets, boxes, &self.visible_instances)
                    .ok_or(GpuError::Frame("unsupported occlusion dimensions"))?,
            )
        } else {
            None
        };
        let clusters = if dimensions_changed {
            self.clustered_lights.config().map(|mut config| {
                config.width = width;
                config.height = height;
                config
            })
        } else {
            None
        };
        let clusters = if let Some(config) = clusters {
            Some(ClusteredLights::new(&self.gpu, Some(config), self.clustered_lights.lights().to_vec())?)
        } else {
            None
        };
        if let Some(mut clusters) = clusters {
            clusters.set_shadow_slots(&self.gpu, &self.point_shadows.indices)?;
            self.mesh_sun = clusters.bind(
                &self.gpu,
                &self.mesh,
                &self.sun_depth,
                &self.cascades.receiver,
                (&self.spot_shadow, &self.point_shadows, &self.environment),
            );
            self.transparent_mesh_sun = clusters.bind(
                &self.gpu,
                &self.transparent_mesh,
                &self.sun_depth,
                &self.cascades.receiver,
                (&self.spot_shadow, &self.point_shadows, &self.environment),
            );
            self.box_lighting_dirty = true;
            self.clustered_lights = clusters;
            self.refresh_foliage_lighting();
        }
        self.targets = targets;
        if dimensions_changed && self.water_scene.is_some() {
            let scene = water_snapshot(&self.gpu.device, self.targets.size);
            let view = scene.create_view(&Default::default());
            for water in self.water.values_mut() {
                water.renderer.set_refraction_scene(&self.gpu.device, &view);
                water.renderer.set_reflection_depth(&self.gpu.device, &self.targets.depth);
            }
            self.water_scene = Some(scene);
        } else {
            for water in self.water.values_mut() {
                water.renderer.set_reflection_depth(&self.gpu.device, &self.targets.depth);
            }
        }
        self.fog.bind(&self.gpu.device, &self.targets.depth, &self.sun_depth);
        self.underwater.bind(&self.gpu.device, &self.targets.depth);
        self.clouds.bind(&self.gpu.device, &self.targets.depth, self.targets.size);
        self.auto_exposure.bind_hdr(&self.gpu.device, &self.targets.hdr);
        self.bloom.bind(&self.gpu.device, &self.targets.hdr, &self.targets.bloom);
        self.ambient_occlusion.bind(&self.gpu.device, &self.targets.depth, &self.targets.surface, &self.targets.ao);
        self.temporal_aa.bind(
            &self.gpu.device,
            &self.targets.hdr,
            &self.targets.depth,
            &self.targets.motion,
            (&self.targets.reflections.view, &self.targets.ao.view),
            &self.targets.temporal,
        );
        self.screen_reflections.bind(
            &self.gpu.device,
            &self.targets.depth,
            &self.targets.surface,
            &self.targets.hdr,
            &self.targets.reflections,
        );
        self.box_occlusion = occlusion;
        Ok(())
    }

    fn sync_water_sky(&mut self) {
        let inputs = self.sky.reflection_inputs();
        for water in self.water.values_mut() {
            water.renderer.set_sky_inputs(&self.gpu.device, inputs.clone());
        }
    }

    /// Set a linear HDR equirectangular sky. Pixels are row-major, north pole first,
    /// with longitude zero at +Z and increasing toward +X. Environment lighting is configured separately.
    pub fn set_sky_panorama(&mut self, size: [u32; 2], pixels: &[[f32; 4]]) -> Result<(), GpuError> {
        if u64::from(size[0]).checked_mul(u64::from(size[1])) != Some(pixels.len() as u64) {
            return Err(GpuError::Frame("invalid HDR sky panorama"));
        }
        self.check_tracked_gpu_payload_replacement(self.sky_texture_bytes(), sky_panorama_payload_bytes(size)?)?;
        self.sky.set_panorama(&self.gpu, size, pixels)?;
        self.sync_water_sky();
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Configure a baked spherical atmosphere background. Rebuilds the panorama on the CPU.
    /// The scene sun light is configured separately.
    pub fn set_atmosphere(
        &mut self,
        config: Option<(gv_render::atmosphere::Atmosphere, f64, glam::DVec3)>,
    ) -> Result<(), GpuError> {
        if config.is_some() {
            self.check_tracked_gpu_payload_replacement(self.sky_texture_bytes(), sky_atmosphere_payload_bytes(1)?)?;
        }
        self.sky.configure(&self.gpu, config)?;
        self.sync_water_sky();
        if config.is_none() && self.clouds.enabled() {
            self.clouds.configure(None)?;
            self.clouds.bind(&self.gpu.device, &self.targets.depth, self.targets.size);
        }
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Bake a periodic sky cycle. Samples are evenly spaced in local solar time.
    pub fn set_atmosphere_cycle(
        &mut self,
        atmosphere: gv_render::atmosphere::Atmosphere,
        altitude: f64,
        latitude: f64,
        declination: f64,
        samples: u32,
    ) -> Result<(), GpuError> {
        if (2..=48).contains(&samples) {
            self.check_tracked_gpu_payload_replacement(
                self.sky_texture_bytes(),
                sky_atmosphere_payload_bytes(samples)?,
            )?;
        }
        self.sky.configure_cycle(&self.gpu, atmosphere, altitude, latitude, declination, samples)?;
        self.sync_water_sky();
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Interpolate the baked sky at a local solar hour, wrapping at midnight.
    pub fn set_solar_hour(&mut self, hour: f64) -> Result<(), GpuError> {
        self.sky.set_hour(hour)?;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Advance the configured sky cycle and its approximate direct sunlight together.
    pub fn set_solar_time(&mut self, hour: f64, noon_radiance: glam::Vec3) -> Result<(), GpuError> {
        if !noon_radiance.is_finite()
            || noon_radiance.min_element() < 0.
            || noon_radiance.max_element() > MAX_RADIANT_MAGNITUDE
        {
            return Err(GpuError::Frame("invalid noon radiance"));
        }
        let (direction, radiance) = self.sky.solar_lighting(hour, noon_radiance)?;
        self.sky.set_hour(hour)?;
        self.set_sun_light(direction, radiance)
    }

    /// Configure depth-limited volumetric height fog.
    /// Configure underwater scattering in renderer coordinates. Disable with None.
    pub fn set_underwater(&mut self, config: Option<UnderwaterConfig>) -> Result<(), GpuError> {
        if self.underwater.configure(config)? {
            self.temporal_aa.scene_changed();
        }
        Ok(())
    }

    pub fn set_volumetric_fog(&mut self, config: Option<FogConfig>) -> Result<(), GpuError> {
        self.fog.configure(config)?;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Apply global wetness to opaque materials. Values range from dry to wet.
    pub fn set_surface_wetness(&mut self, wetness: f32) -> Result<(), GpuError> {
        if !wetness.is_finite() || !(0. ..=1.).contains(&wetness) {
            return Err(GpuError::Frame("invalid surface wetness"));
        }
        self.surface_wetness = wetness;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Configure a world-space cloud layer over the atmosphere background.
    pub fn set_volumetric_clouds(&mut self, config: Option<CloudConfig>) -> Result<(), GpuError> {
        if config.is_some() && !self.sky.enabled() {
            return Err(GpuError::Frame("clouds require an atmosphere background"));
        }
        let was_enabled = self.clouds.enabled();
        let enabled = config.is_some();
        if was_enabled != enabled {
            let mut effects = self.attachment_effects();
            effects.clouds = enabled;
            let [width, height] = self.targets.size;
            Self::check_attachment_budget(width, height, self.attachment_budget, effects)?;
            self.check_tracked_gpu_payload_budget_for_attachments(width, height, effects)?;
        }
        self.clouds.configure(config)?;
        if was_enabled != enabled {
            self.clouds.bind(&self.gpu.device, &self.targets.depth, self.targets.size);
        }
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Set the opacity scale of the high, wind-stretched ice cloud layer.
    /// Zero disables cirrus. A volumetric cloud layer must be configured to display it.
    pub fn set_cirrus_strength(&mut self, strength: f32) -> Result<(), GpuError> {
        self.clouds.set_cirrus_strength(strength)?;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Set the cloud advection time in seconds.
    pub fn set_cloud_time(&mut self, seconds: f32) -> Result<(), GpuError> {
        self.clouds.set_time(seconds)?;
        self.underwater.set_time(seconds);
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Update a configured cloud layer while retaining history for small changes.
    pub fn update_cloud_weather(&mut self, coverage: f32, wind: glam::Vec3) -> Result<(), GpuError> {
        self.clouds.update_weather(coverage, wind)?;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Exposure compensation in stops, applied before tone mapping.
    pub fn set_exposure_ev(&mut self, ev: f32) -> Result<(), GpuError> {
        if !ev.is_finite() || !(-20. ..=20.).contains(&ev) {
            return Err(GpuError::Frame("invalid exposure EV"));
        }
        self.exposure_ev = ev;
        self.update_post_settings();
        Ok(())
    }

    /// Set photographic exposure using EV100 and the photometric calibration.
    pub fn set_camera_ev100(&mut self, ev: f32) -> Result<(), GpuError> {
        let exposure = gv_render::photometry::camera_ev100(ev).map_err(|_| GpuError::Frame("invalid camera EV100"))?;
        self.set_exposure_ev(exposure)
    }

    /// Enable histogram-based exposure adaptation. Manual exposure remains an offset.
    pub fn set_auto_exposure(&mut self, config: Option<AutoExposureConfig>) -> Result<(), GpuError> {
        self.auto_exposure.configure(&self.gpu.queue, config)
    }

    /// Enable soft-threshold HDR bloom before tone mapping.
    pub fn set_bloom(&mut self, config: Option<BloomConfig>) -> Result<(), GpuError> {
        let previous = self.bloom.config();
        let was_enabled = self.bloom.intensity() > 0.;
        self.bloom.configure(&self.gpu.queue, config)?;
        if was_enabled != (self.bloom.intensity() > 0.) {
            if let Err(error) = self.rebuild_effect_targets() {
                self.bloom.configure(&self.gpu.queue, previous)?;
                self.update_post_settings();
                return Err(error);
            }
        }
        self.update_post_settings();
        Ok(())
    }

    /// Grade linear HDR colors before the selected tone mapper.
    pub fn set_color_grade(&mut self, config: Option<ColorGrade>) -> Result<(), GpuError> {
        self.color_grading.configure(&self.gpu.queue, config)
    }

    /// Enable depth-based screen-space ambient occlusion.
    pub fn set_ambient_occlusion(&mut self, config: Option<AmbientOcclusionConfig>) -> Result<(), GpuError> {
        let previous = self.ambient_occlusion.config();
        let was_enabled = self.ambient_occlusion.enabled();
        self.ambient_occlusion.configure(config)?;
        if was_enabled != self.ambient_occlusion.enabled() {
            if let Err(error) = self.rebuild_effect_targets() {
                self.ambient_occlusion.configure(previous)?;
                self.update_post_settings();
                return Err(error);
            }
        }
        self.temporal_aa.scene_changed();
        self.update_post_settings();
        Ok(())
    }

    /// Enable screen-space reflections for visible opaque surfaces.
    pub fn set_screen_reflections(&mut self, config: Option<ReflectionConfig>) -> Result<(), GpuError> {
        let previous = self.screen_reflections.config();
        let was_enabled = self.screen_reflections.enabled();
        self.screen_reflections.configure(config)?;
        if was_enabled != self.screen_reflections.enabled() {
            if let Err(error) = self.rebuild_effect_targets() {
                self.screen_reflections.configure(previous)?;
                return Err(error);
            }
        }
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Release excess CPU staging capacity after a large scene is unloaded.
    /// Current contents remain available for subsequent uploads.
    pub fn trim_culling_staging(&mut self) {
        self.upload_bounds.shrink_to_fit();
        self.packed_bounds.shrink_to_fit();
    }

    /// Inspect the effective sampling settings for the editor or diagnostics.
    pub fn render_sampling(&self) -> crate::RenderSampling {
        crate::RenderSampling {
            reflections: self.screen_reflections.quality(),
            occlusion: self.ambient_occlusion.quality(),
            fog: self.fog.quality(),
            clouds: self.clouds.quality(),
        }
    }

    /// Apply coordinated sampling budgets. Individual quality setters can override them.
    pub fn set_render_quality(&mut self, quality: crate::RenderQuality) {
        self.set_render_sampling(quality.into());
    }

    /// Feed one measured frame time to an opt-in quality controller.
    /// Initialize the renderer with the controller's quality before observing.
    pub fn update_adaptive_quality(
        &mut self,
        controller: &mut crate::AdaptiveQuality,
        frame: Option<std::time::Duration>,
    ) -> Option<crate::RenderQuality> {
        let quality = controller.observe(frame)?;
        self.set_render_quality(quality);
        Some(quality)
    }

    /// Apply independent sampling settings and invalidate temporal history
    /// only when the effective settings change.
    pub fn set_render_sampling(&mut self, sampling: crate::RenderSampling) {
        if self.render_sampling() == sampling {
            return;
        }
        self.screen_reflections.set_quality(sampling.reflections);
        self.ambient_occlusion.set_quality(sampling.occlusion);
        self.fog.set_quality(sampling.fog);
        self.clouds.set_quality(sampling.clouds);
        self.temporal_aa.scene_changed();
    }

    /// Set cloud and fog sampling budgets. Changing quality invalidates cloud history.
    pub fn set_volume_quality(&mut self, quality: crate::VolumeQuality) {
        if self.fog.quality() == quality && self.clouds.quality() == quality {
            return;
        }
        self.fog.set_quality(quality);
        self.clouds.set_quality(quality);
        self.temporal_aa.scene_changed();
    }

    /// Set the horizon sampling budget for ambient occlusion.
    pub fn set_occlusion_quality(&mut self, quality: crate::OcclusionQuality) {
        if self.ambient_occlusion.quality() == quality {
            return;
        }
        self.ambient_occlusion.set_quality(quality);
        self.temporal_aa.scene_changed();
    }

    /// Set the screen-space reflection ray-march budget.
    pub fn set_reflection_quality(&mut self, quality: crate::ReflectionQuality) {
        if self.screen_reflections.quality() == quality {
            return;
        }
        self.screen_reflections.set_quality(quality);
        self.temporal_aa.scene_changed();
    }

    /// Enable camera-reprojected temporal antialiasing.
    pub fn set_temporal_aa(&mut self, config: Option<TemporalConfig>) -> Result<(), GpuError> {
        let previous = self.temporal_aa.config();
        let was_enabled = self.temporal_aa.enabled();
        self.temporal_aa.configure(config)?;
        if was_enabled != self.temporal_aa.enabled() {
            if let Err(error) = self.rebuild_effect_targets() {
                self.temporal_aa.configure(previous)?;
                return Err(error);
            }
        }
        Ok(())
    }

    /// Discard history after a camera cut or a scene change.
    pub fn reset_temporal_history(&mut self) {
        self.temporal_aa.reset();
    }

    /// Reset exposure adaptation after a camera cut or scene change.
    pub fn reset_auto_exposure(&mut self, ev: f32) -> Result<(), GpuError> {
        self.auto_exposure.reset(&self.gpu.queue, ev)
    }

    /// Reset temporal antialiasing and exposure after a camera cut.
    /// Invalid exposure values leave both histories unchanged.
    pub fn reset_view_history(&mut self, exposure_ev: f32) -> Result<(), GpuError> {
        self.auto_exposure.reset(&self.gpu.queue, exposure_ev)?;
        self.temporal_aa.reset();
        Ok(())
    }

    /// Set the elapsed frame time used by exposure adaptation.
    pub fn set_exposure_delta_seconds(&mut self, seconds: f32) -> Result<(), GpuError> {
        self.auto_exposure.set_delta(seconds)
    }

    pub fn set_tone_mapper(&mut self, mapper: ToneMapper) {
        self.tone_mapper = mapper;
        self.update_post_settings();
    }

    fn update_post_settings(&self) {
        let mode = match self.tone_mapper {
            ToneMapper::Filmic => 0.,
            ToneMapper::Reinhard => 1.,
            ToneMapper::Linear => 2.,
        };
        self.gpu.queue.write_buffer(
            &self.exposure,
            0,
            bytemuck::cast_slice(&[
                self.exposure_ev,
                mode,
                self.bloom.intensity(),
                if self.ambient_occlusion.enabled() { 1. } else { 0. },
            ]),
        );
    }

    pub fn set_sun_light(&mut self, direction: glam::Vec3, radiance: glam::Vec3) -> Result<(), GpuError> {
        let length_squared = direction.length_squared();
        if !direction.is_finite()
            || !length_squared.is_finite()
            || length_squared < 0.000001
            || !radiance.is_finite()
            || radiance.min_element() < 0.
            || radiance.max_element() > MAX_RADIANT_MAGNITUDE
        {
            return Err(GpuError::Frame("invalid sun direction or radiance"));
        }
        let direction = direction.normalize();
        if self.sun_direction == direction && self.sun_radiance == radiance {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.sun_direction = direction;
        self.sun_radiance = radiance;
        Ok(())
    }

    /// Set directional illuminance in lux with a linear RGB chromaticity.
    pub fn set_sun_light_lux(&mut self, direction: glam::Vec3, color: glam::Vec3, lux: f32) -> Result<(), GpuError> {
        let radiance = gv_render::photometry::directional_lux(lux, color)
            .map_err(|_| GpuError::Frame("invalid directional photometry"))?;
        self.set_sun_light(direction, radiance)
    }

    pub fn set_ambient_intensity(&mut self, intensity: f32) -> Result<(), GpuError> {
        if !intensity.is_finite() || !(0.0..=10.0).contains(&intensity) {
            return Err(GpuError::Frame("invalid ambient intensity"));
        }
        if self.ambient_intensity == intensity {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.ambient_intensity = intensity;
        Ok(())
    }

    /// Set the exponential squared distance fog coefficient in inverse meters squared.
    pub fn set_distance_fog_density(&mut self, density: f32) -> Result<(), GpuError> {
        if !density.is_finite() || !(0. ..=1.).contains(&density) {
            return Err(GpuError::Frame("invalid distance fog density"));
        }
        if self.distance_fog_density == density {
            return Ok(());
        }
        self.distance_fog_density = density;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Set a baked HDR environment for mesh lighting. Passing None restores the default ambient light.
    pub fn set_environment(
        &mut self,
        bake: Option<&gv_render::environment::EnvironmentBake>,
        intensity: f32,
    ) -> Result<(), GpuError> {
        if self.tracked_gpu_payload_budget.is_some() {
            let current = self
                .tracked_gpu_memory_bytes()?
                .checked_add(self.tracked_external_gpu_payload_bytes)
                .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
            let next = self.environment.estimated_replacement_memory_bytes(bake);
            check_payload_replacement_budget(
                self.tracked_gpu_payload_budget,
                current,
                self.environment.memory_bytes(),
                next,
            )?;
        }
        self.temporal_aa.scene_changed();
        let mut environment = EnvironmentLighting::new(&self.gpu, bake, intensity)?;
        environment.preserve_probes_from(&self.environment);
        let binding = self.clustered_lights.bind(
            &self.gpu,
            &self.mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &environment),
        );
        let transparent_binding = self.clustered_lights.bind(
            &self.gpu,
            &self.transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &environment),
        );
        self.environment = environment;
        self.refresh_foliage_lighting();
        self.mesh_sun = binding;
        self.transparent_mesh_sun = transparent_binding;
        self.box_lighting_dirty = true;
        Ok(())
    }

    /// Replace the local box-projected reflection probes. All bakes must have the same face size.
    pub fn set_reflection_probes(&mut self, probes: &[crate::ReflectionProbe<'_>]) -> Result<(), GpuError> {
        if self.tracked_gpu_payload_budget.is_some() {
            let current = self
                .tracked_gpu_memory_bytes()?
                .checked_add(self.tracked_external_gpu_payload_bytes)
                .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
            let next = self.environment.estimated_probe_replacement_bytes(probes)?;
            check_payload_replacement_budget(
                self.tracked_gpu_payload_budget,
                current,
                self.environment.local_probe_memory_bytes(),
                next,
            )?;
        }
        self.temporal_aa.scene_changed();
        self.environment.set_probes(&self.gpu, probes)?;
        self.refresh_foliage_lighting();
        self.mesh_sun = self.clustered_lights.bind(
            &self.gpu,
            &self.mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        self.transparent_mesh_sun = self.clustered_lights.bind(
            &self.gpu,
            &self.transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        self.box_lighting_dirty = true;
        Ok(())
    }

    /// Depth offset applied when sampling the sun shadow map.
    pub fn set_shadow_bias(&mut self, bias: f32) -> Result<(), GpuError> {
        if !bias.is_finite() || !(0.0..=0.02).contains(&bias) {
            return Err(GpuError::Frame("invalid shadow bias"));
        }
        if self.shadow_bias == bias {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.shadow_bias = bias;
        Ok(())
    }

    /// Sun shadow PCF radius in texels. Zero uses a single depth sample.
    pub fn set_shadow_filter_radius(&mut self, radius: u32) -> Result<(), GpuError> {
        if radius > 3 {
            return Err(GpuError::Frame("invalid shadow filter radius"));
        }
        if self.shadow_filter_radius == radius {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.shadow_filter_radius = radius;
        Ok(())
    }

    pub fn set_point_light(&mut self, light: Option<PointLight>) -> Result<(), GpuError> {
        if light.as_ref().is_some_and(|l| !valid_point_light(l)) {
            return Err(GpuError::Frame("invalid point light"));
        }
        if self.point_light == light {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.point_light = light;
        Ok(())
    }

    pub fn set_spot_light(&mut self, light: Option<SpotLight>) -> Result<(), GpuError> {
        if light.as_ref().is_some_and(|l| !valid_spot_light(l)) {
            return Err(GpuError::Frame("invalid spot light"));
        }
        let light = light.map(|mut light| {
            light.direction = light.direction.normalize();
            light
        });
        if self.spot_light == light {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.spot_shadow.dirty |= spot_shadow_geometry(self.spot_light) != spot_shadow_geometry(light);
        self.spot_light = light;
        Ok(())
    }

    /// Enable a 256-pixel shadow tile for the single forward spot light.
    pub fn set_spot_shadows(&mut self, config: Option<SpotShadowConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !valid_spot_shadow_config(c)) {
            return Err(GpuError::Frame("invalid spot shadow settings"));
        }
        if self.spot_shadow.config == config {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        self.spot_shadow.config = config;
        self.spot_shadow.dirty = true;
        Ok(())
    }

    /// Enable clustered point lighting for meshes. The configuration must match the viewport.
    pub fn set_clustered_lights(
        &mut self,
        config: Option<gv_render::light_clusters::ClusterConfig>,
        lights: Vec<PointLight>,
    ) -> Result<(), GpuError> {
        if let Some(c) = config {
            if [c.width, c.height] != self.targets.size {
                return Err(GpuError::Frame("cluster viewport does not match renderer"));
            }
        } else if !lights.is_empty() {
            return Err(GpuError::Frame("cluster configuration required"));
        }
        if lights.iter().any(|l| !valid_point_light(l)) {
            return Err(GpuError::Frame("invalid clustered point light"));
        }
        if self.clustered_lights.config() == config && self.clustered_lights.lights().len() == lights.len() {
            return self.update_clustered_lights(&lights);
        }
        let current_clustered = self.clustered_lights.memory_usage_bytes().0;
        let current_points =
            self.point_shadows.shadow_texture_bytes().saturating_add(self.point_shadows.buffer_bytes());
        let next_points = if config.is_none() {
            point_shadow_payload_bytes(None, 0)?
        } else {
            point_shadow_payload_bytes(self.point_shadows.config, self.point_shadows.indices.len())?
        };
        let next_total = clustered_light_payload_bytes(config, lights.len())?
            .checked_add(next_points)
            .ok_or(GpuError::Frame("clustered light payload size overflow"))?;
        self.check_tracked_gpu_payload_replacement(current_clustered.saturating_add(current_points), next_total)?;
        let points = if config.is_none() {
            PointShadows::new(&self.gpu, None, &[], &lights, &self.shadow, &self.mesh_shadow)?
        } else {
            PointShadows::new(
                &self.gpu,
                self.point_shadows.config,
                &self.point_shadows.indices,
                &lights,
                &self.shadow,
                &self.mesh_shadow,
            )?
        };
        let mut clusters = ClusteredLights::new(&self.gpu, config, lights)?;
        clusters.set_shadow_slots(&self.gpu, &points.indices)?;
        let binding = clusters.bind(
            &self.gpu,
            &self.mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &points, &self.environment),
        );
        let transparent_binding = clusters.bind(
            &self.gpu,
            &self.transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &points, &self.environment),
        );
        self.temporal_aa.scene_changed();
        self.point_shadows = points;
        self.clustered_lights = clusters;
        self.refresh_foliage_lighting();
        self.mesh_sun = binding;
        self.transparent_mesh_sun = transparent_binding;
        self.box_lighting_dirty = true;
        Ok(())
    }

    /// Update the existing light list without reallocating shadow tiles or cluster buffers.
    pub fn update_clustered_lights(&mut self, lights: &[PointLight]) -> Result<(), GpuError> {
        let previous = self.clustered_lights.lights();
        if lights.len() != previous.len() || lights.iter().any(|l| !valid_point_light(l)) {
            return Err(GpuError::Frame("invalid clustered light update"));
        }
        if lights == previous {
            return Ok(());
        }
        let shadow_changed = self
            .point_shadows
            .indices
            .iter()
            .any(|&i| lights[i].position != previous[i].position || lights[i].radius != previous[i].radius);
        if shadow_changed {
            self.point_shadows.update_lights(&self.gpu, previous, lights)?;
        }
        self.temporal_aa.scene_changed();
        self.clustered_lights.update_lights(&self.gpu, lights, &self.point_shadows.indices)?;
        Ok(())
    }

    /// Select up to eight clustered point lights by their index in the current light list.
    pub fn set_point_shadows(
        &mut self,
        config: Option<PointShadowConfig>,
        light_indices: &[usize],
    ) -> Result<(), GpuError> {
        if self.point_shadows.config == config && self.point_shadows.indices == light_indices {
            return Ok(());
        }
        self.check_tracked_gpu_payload_replacement(
            self.point_shadows.shadow_texture_bytes().saturating_add(self.point_shadows.buffer_bytes()),
            point_shadow_payload_bytes(config, light_indices.len())?,
        )?;
        let points = PointShadows::new(
            &self.gpu,
            config,
            light_indices,
            self.clustered_lights.lights(),
            &self.shadow,
            &self.mesh_shadow,
        )?;
        self.temporal_aa.scene_changed();
        self.clustered_lights.set_shadow_slots(&self.gpu, &points.indices)?;
        let binding = self.clustered_lights.bind(
            &self.gpu,
            &self.mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &points, &self.environment),
        );
        let transparent_binding = self.clustered_lights.bind(
            &self.gpu,
            &self.transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &points, &self.environment),
        );
        self.point_shadows = points;
        self.refresh_foliage_lighting();
        self.mesh_sun = binding;
        self.transparent_mesh_sun = transparent_binding;
        self.box_lighting_dirty = true;
        Ok(())
    }

    /// Enable directional cascades for boxes and meshes. Blend is the fraction of each split used for blending.
    pub fn set_cascaded_shadows(&mut self, config: Option<CascadeConfig>, blend: f32) -> Result<(), GpuError> {
        if !blend.is_finite() || !(0. ..=1.).contains(&blend) {
            return Err(GpuError::Frame("invalid cascade blend"));
        }
        if let Some(c) = config {
            if !c.near.is_finite()
                || !c.far.is_finite()
                || c.near <= 0.
                || c.far <= c.near
                || c.resolution > 8192
                || build_cascades_with_overlap(
                    c,
                    glam::Mat4::IDENTITY,
                    glam::Mat4::perspective_rh(1., 1., c.near, c.far),
                    self.sun_direction,
                    blend,
                )
                .is_err()
            {
                return Err(GpuError::Frame("invalid cascade configuration"));
            }
        }
        if self.cascades.config == config && self.cascades.blend == blend {
            return Ok(());
        }
        self.check_tracked_gpu_payload_replacement(
            self.cascades.maps.allocated_bytes().saturating_add(self.cascades.buffer_bytes()),
            cascade_payload_bytes(config)?,
        )?;
        let mut cascades = ForwardCascades::new(&self.gpu, config, blend, &self.shadow, &self.mesh_shadow)?;
        cascades.culling = self.cascades.culling;
        let sun_read = self.clustered_lights.bind(
            &self.gpu,
            &self.opaque,
            &self.sun_depth,
            &cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let mesh_sun = self.clustered_lights.bind(
            &self.gpu,
            &self.mesh,
            &self.sun_depth,
            &cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let transparent_mesh_sun = self.clustered_lights.bind(
            &self.gpu,
            &self.transparent_mesh,
            &self.sun_depth,
            &cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        if let Some(lod) = &mut self.box_lod {
            lod.sun = self.clustered_lights.bind(
                &self.gpu,
                &lod.billboard,
                &self.sun_depth,
                &cascades.receiver,
                (&self.spot_shadow, &self.point_shadows, &self.environment),
            );
        }
        self.foliage_lighting = foliage_lighting_binding(
            &self.gpu.device,
            &self.foliage_lighting_layout,
            &self.sun_depth,
            &self.camera,
            &cascades.receiver,
            (&self.spot_shadow, &self.clustered_lights, &self.point_shadows, &self.environment),
        );
        self.temporal_aa.scene_changed();
        self.cascades = cascades;
        self.sun_read = sun_read;
        self.mesh_sun = mesh_sun;
        self.transparent_mesh_sun = transparent_mesh_sun;
        self.box_lighting_dirty = true;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        Ok(())
    }

    /// Toggle conservative caster culling for comparison and debugging.
    pub fn set_cascade_culling(&mut self, enabled: bool) {
        if self.cascades.culling != enabled {
            self.cascades.culling = enabled;
            self.shadow_map_key = None;
            self.spot_shadow.dirty = true;
        }
    }

    /// Box and mesh draw counts from the last cascade update.
    pub fn cascade_visibility_counts(&self) -> Vec<(u32, usize)> {
        if self.cascades.config.is_none() {
            return Vec::new();
        }
        self.cascades
            .box_counts
            .iter()
            .zip(&self.cascades.mesh_visible)
            .map(|(&boxes, meshes)| (boxes, meshes.iter().filter(|&&v| v).count()))
            .collect()
    }

    /// Rebuild scene, mesh, and shadow pipelines. Clear mesh batches and disable indexed or virtual
    /// materials first so every recreated pipeline starts without stale layout-bound resources.
    pub fn reload_scene(&mut self, source: &str) -> Result<(), GpuError> {
        let mut assembled = source.to_owned();
        if !source.contains("struct CascadeReceiverParams") {
            assembled.push_str(include_str!("cascade_scene_bindings.wgsl"));
            assembled.push('\n');
            assembled.push_str(include_str!("cascade_sampling.wgsl"));
        }
        if !source.contains("struct SpotShadowParams") {
            assembled.push('\n');
            assembled.push_str(include_str!("local_shadow_sampling.wgsl"));
            assembled.push('\n');
            assembled.push_str(include_str!("spot_scene.wgsl"));
        }
        if !source.contains("struct PointShadowRecord") {
            assembled.push('\n');
            assembled.push_str(include_str!("cluster_shadow.wgsl"));
        }
        if !source.contains("struct EnvironmentParams") {
            assembled.push('\n');
            assembled.push_str(include_str!("environment.wgsl"));
        }
        let source = assembled.as_str();
        if self.indexed_materials.is_some() || self.virtual_material.is_some() {
            return Err(GpuError::Frame("disable indexed and virtual materials before reloading the scene shader"));
        }
        if self.mesh_buffers.is_some() {
            return Err(GpuError::Frame("clear mesh batches before reloading the scene shader"));
        }
        let opaque = pipeline(&self.gpu, source, HDR, Stage::Opaque)?;
        let scene = bind(&self.gpu.device, 0, &opaque, self.camera.as_entire_binding())?;
        let sun_read = self.clustered_lights.bind(
            &self.gpu,
            &opaque,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let shadow = pipeline(&self.gpu, source, HDR, Stage::Shadow)?;
        let shadow_camera = bind(&self.gpu.device, 0, &shadow, self.camera.as_entire_binding())?;
        let mesh = pipeline(&self.gpu, source, HDR, Stage::Mesh)?;
        let transparent_mesh = pipeline(&self.gpu, source, HDR, Stage::TransparentMesh)?;
        let mesh_shadow = pipeline(&self.gpu, source, HDR, Stage::MeshShadow)?;
        let mesh_scene = bind(&self.gpu.device, 0, &mesh, self.camera.as_entire_binding())?;
        let transparent_mesh_scene = bind(&self.gpu.device, 0, &transparent_mesh, self.camera.as_entire_binding())?;
        let mesh_sun = self.clustered_lights.bind(
            &self.gpu,
            &mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let transparent_mesh_sun = self.clustered_lights.bind(
            &self.gpu,
            &transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let lod = if let Some(lod) = &self.box_lod {
            let boxes = self.gpu_boxes.as_ref().ok_or(GpuError::Frame("GPU culling unavailable"))?;
            let mut reloaded = BoxLod::new(
                &self.gpu,
                boxes,
                &self.visible_instances,
                &self.camera,
                BoxLighting {
                    sun: &self.sun_depth,
                    cascades: &self.cascades.receiver,
                    spot: &self.spot_shadow,
                    points: &self.point_shadows,
                    environment: &self.environment,
                    clusters: &self.clustered_lights,
                },
                source,
                (lod.near, lod.far),
            )?;
            reloaded.crossfade = lod.crossfade;
            reloaded.screen_space = lod.screen_space;
            Some(reloaded)
        } else {
            None
        };
        self.temporal_aa.scene_changed();
        self.shadow = shadow;
        self.mesh = mesh;
        self.transparent_mesh = transparent_mesh;
        self.mesh_shadow = mesh_shadow;
        self.cascades.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.spot_shadow.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.point_shadows.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.shadow_camera = shadow_camera;
        self.sun_read = sun_read;
        self.opaque = opaque;
        self.scene = scene;
        self.mesh_scene = mesh_scene;
        self.mesh_sun = mesh_sun;
        self.transparent_mesh_scene = transparent_mesh_scene;
        self.transparent_mesh_sun = transparent_mesh_sun;
        self.scene_source = source.to_owned();
        self.box_lod = lod;
        Ok(())
    }

    /// Generate camera-local rain and snow sprites from a deterministic volume.
    pub fn update_precipitation(
        &mut self,
        config: gv_render::precipitation::Precipitation,
        center: glam::Vec3,
        seconds: f64,
    ) -> Result<(), GpuError> {
        let particles = gv_render::precipitation::particles(config, center, seconds)
            .ok_or(GpuError::Frame("invalid precipitation"))?;
        self.upload_sprites(&particles)?;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    pub fn upload_sprites(&mut self, particles: &[[f32; 8]]) -> Result<(), GpuError> {
        self.temporal_aa.scene_changed();
        if particles.len() > 4096 {
            return Err(GpuError::Frame("sprite capacity exceeded"));
        }
        if !particles.is_empty() {
            self.gpu.queue.write_buffer(&self.batch, 0, bytemuck::cast_slice(particles));
        }
        self.particle_count = particles.len() as u32;
        Ok(())
    }

    pub fn upload(&mut self, instances: &[BoxInstance]) -> Result<(), GpuError> {
        self.upload_boxes(instances, false)
    }

    /// Update boxes whose indices retain the same identities, preserving LOD hysteresis.
    /// The caller must keep the instance count and ordering unchanged.
    pub fn update_boxes_preserving_lod(&mut self, instances: &[BoxInstance]) -> Result<(), GpuError> {
        if instances.len() != self.box_instances.len() {
            return Err(GpuError::Frame("LOD-preserving updates require the same instance count"));
        }
        self.upload_boxes(instances, true)
    }

    fn upload_boxes(&mut self, instances: &[BoxInstance], preserve_lod: bool) -> Result<(), GpuError> {
        if instances.len() > LIMIT {
            return Err(GpuError::Frame("instance capacity exceeded"));
        }
        if self.box_instances == instances {
            return Ok(());
        }
        self.box_instances
            .try_reserve(instances.len().saturating_sub(self.box_instances.len()))
            .map_err(|_| GpuError::Frame("instance upload allocation failed"))?;
        self.box_bounds
            .try_reserve(instances.len().saturating_sub(self.box_bounds.len()))
            .map_err(|_| GpuError::Frame("instance bounds allocation failed"))?;
        if self.gpu_boxes.is_some() && self.box_lod.is_some() {
            self.upload_bounds
                .try_reserve(instances.len().saturating_sub(self.upload_bounds.len()))
                .map_err(|_| GpuError::Frame("GPU culling bounds allocation failed"))?;
        }
        self.temporal_aa.scene_changed();
        self.box_instances.clear();
        self.box_instances.extend_from_slice(instances);
        self.box_bounds.clear();
        self.box_bounds.extend(instances.iter().map(box_bounds));
        if let Some(boxes) = &self.gpu_boxes {
            let bounds = if self.box_lod.is_some() {
                self.upload_bounds.clear();
                self.upload_bounds.extend(self.box_instances.iter().map(billboard_bounds));
                &self.upload_bounds
            } else {
                &self.box_bounds
            };
            boxes
                .upload_with_scratch(&self.gpu.queue, &self.box_instances, bounds, &mut self.packed_bounds)
                .map_err(|_| GpuError::Frame("GPU culling upload failed"))?;
        }
        if !preserve_lod {
            if let Some(lod) = &self.box_lod {
                let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
                lod.selector.reset_history(&mut encoder);
                self.gpu.queue.submit([encoder.finish()]);
            }
        }
        self.camera_cull_key = None;
        self.shadow_cull_key = None;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    /// Modulate mesh base color with a virtual texture. Clear the mesh batch first.
    /// All mesh draws share the same virtual texture and normalized UV space.
    pub fn set_virtual_material(
        &mut self,
        texture: Option<crate::virtual_texture::VirtualTexture>,
    ) -> Result<(), GpuError> {
        if self.tracked_gpu_payload_budget.is_some() {
            let current = self
                .tracked_gpu_memory_bytes()?
                .checked_add(self.tracked_external_gpu_payload_bytes)
                .ok_or(GpuError::Frame("renderer GPU payload size overflow"))?;
            let next = texture.as_ref().map_or(0, crate::virtual_texture::VirtualTexture::memory_bytes);
            check_payload_replacement_budget(
                self.tracked_gpu_payload_budget,
                current,
                self.virtual_material_memory_bytes(),
                next,
            )?;
        }
        if self.mesh_buffers.is_some() || self.indexed_materials.is_some() {
            return Err(GpuError::Frame("clear mesh and indexed materials before switching virtual texture"));
        }
        let sample = "textureSample(mesh_base_color, mesh_sampler, s.uv)";
        if self.scene_source.matches(sample).count() != 2 {
            return Err(GpuError::Frame("scene shader lacks virtual material hooks"));
        }
        if texture.is_some() {
            if !self.gpu.adapter.get_downlevel_capabilities().flags.contains(DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
            {
                return Err(GpuError::Frame("virtual feedback requires fragment writable storage"));
            }
            if self.scene_source.matches(&format!("let texel = {sample}")).count() != 1 {
                return Err(GpuError::Frame("scene shader lacks virtual feedback hook"));
            }
        }
        let feedback =
            texture.as_ref().map(|t| crate::virtual_feedback::VirtualFeedback::new(&self.gpu, t)).transpose()?;
        let source = if texture.is_some() {
            let helper = crate::virtual_texture::VIRTUAL_TEXTURE_WGSL.replace("@group(0)", "@group(3)");
            let feedback_helper = crate::virtual_feedback::VIRTUAL_FEEDBACK_WGSL
                .replace("@group(1) @binding(0)", "@group(3) @binding(4)");
            format!(
                "{}\n{}\n{}",
                self.scene_source
                    .replace(sample, &format!("({sample} * sample_virtual_grad(s.uv, dpdx(s.uv), dpdy(s.uv)))"))
                    .replace(
                        &format!("let texel = ({sample} *"),
                        &format!("record_virtual_grad(s.uv, dpdx(s.uv), dpdy(s.uv));\n    let texel = ({sample} *")
                    ),
                helper,
                feedback_helper
            )
        } else {
            self.scene_source.clone()
        };
        let mesh = pipeline(&self.gpu, &source, HDR, Stage::Mesh)?;
        let transparent_mesh = pipeline(&self.gpu, &source, HDR, Stage::TransparentMesh)?;
        let shadow = pipeline(&self.gpu, &source, HDR, Stage::MeshShadow)?;
        let scene = bind(&self.gpu.device, 0, &mesh, self.camera.as_entire_binding())?;
        let transparent_scene = bind(&self.gpu.device, 0, &transparent_mesh, self.camera.as_entire_binding())?;
        let shadow_camera = bind(&self.gpu.device, 0, &shadow, self.camera.as_entire_binding())?;
        let sun = self.clustered_lights.bind(
            &self.gpu,
            &mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let transparent_sun = self.clustered_lights.bind(
            &self.gpu,
            &transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let virtual_material = texture.map(|texture| {
            let color = texture.bind_at(&self.gpu.device, &mesh.get_bind_group_layout(3), feedback.as_ref());
            let transparent_color =
                texture.bind_at(&self.gpu.device, &transparent_mesh.get_bind_group_layout(3), feedback.as_ref());
            let depth = texture.bind_at(&self.gpu.device, &shadow.get_bind_group_layout(3), None);
            (texture, color, depth, transparent_color)
        });
        self.mesh = mesh;
        self.transparent_mesh = transparent_mesh;
        self.mesh_shadow = shadow;
        self.cascades.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.spot_shadow.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.point_shadows.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.mesh_scene = scene;
        self.mesh_sun = sun;
        self.transparent_mesh_scene = transparent_scene;
        self.transparent_mesh_sun = transparent_sun;
        self.mesh_shadow_camera = shadow_camera;
        self.virtual_material = virtual_material;
        self.virtual_feedback = feedback;
        self.box_lighting_dirty = true;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        self.temporal_aa.scene_changed();
        Ok(())
    }

    /// Access the active page cache for feedback, reservations and uploads.
    pub fn virtual_material_mut(&mut self) -> Option<&mut crate::virtual_texture::VirtualTexture> {
        self.virtual_material.as_mut().map(|(texture, _, _, _)| texture)
    }

    /// Upload a reserved virtual page through the renderer's GPU context.
    /// Passing `None` releases a failed request.
    pub fn finish_virtual_page(
        &mut self,
        page: gv_terrain::virtual_texture::Page,
        data: Option<&[u8]>,
    ) -> Result<bool, GpuError> {
        let (texture, _, _, _) = self.virtual_material.as_mut().ok_or(GpuError::Frame("virtual material disabled"))?;
        let changed = texture.finish(&self.gpu, page, data)?;
        if changed {
            self.invalidate_virtual_material_history();
        }
        Ok(changed)
    }

    fn invalidate_virtual_material_history(&mut self) {
        self.temporal_aa.scene_changed();
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
    }

    /// Load up to `budget` requested pages using a caller-supplied data source.
    /// The loader runs synchronously. Return None to release a missing page.
    pub fn stream_virtual_pages(
        &mut self,
        budget: usize,
        mut load: impl FnMut(gv_terrain::virtual_texture::Page) -> Option<Vec<u8>>,
    ) -> Result<usize, GpuError> {
        let (texture, _, _, _) = self.virtual_material.as_mut().ok_or(GpuError::Frame("virtual material disabled"))?;
        let pages = texture.reserve(budget);
        let mut uploaded = 0;
        for (index, &page) in pages.iter().enumerate() {
            let data = load(page);
            match texture.finish(&self.gpu, page, data.as_deref()) {
                Ok(true) => uploaded += 1,
                Ok(false) => {}
                Err(error) => {
                    // Release this request and any remaining reservations on invalid data.
                    for &pending in &pages[index..] {
                        let _ = texture.finish(&self.gpu, pending, None);
                    }
                    if uploaded > 0 {
                        self.invalidate_virtual_material_history();
                    }
                    return Err(error);
                }
            }
        }
        if uploaded > 0 {
            self.invalidate_virtual_material_history();
        }
        Ok(uploaded)
    }

    /// Switch mesh shading to a shared indexed color table. Clear the mesh batch before switching.
    pub fn set_indexed_materials(&mut self, table: Option<MaterialTable>) -> Result<(), GpuError> {
        if self.mesh_buffers.is_some() || self.virtual_material.is_some() {
            return Err(GpuError::Frame("clear mesh batch before changing material tables"));
        }
        self.check_tracked_gpu_payload_replacement(
            self.indexed_material_storage_bytes(),
            table.as_ref().map_or(0, MaterialTable::estimated_gpu_storage_bytes),
        )?;
        self.temporal_aa.scene_changed();
        let source = if table.is_some() {
            let sample = "textureSample(mesh_base_color, mesh_sampler, s.uv)";
            if self.scene_source.matches(sample).count() != 2 {
                return Err(GpuError::Frame("scene shader lacks indexed material hooks"));
            }
            let pbr = "face.pbr *= vec2f(mr.b, mr.g);";
            let emissive = "face.emissive *= emissive_tex.rgb;";
            if !self.scene_source.contains(pbr) || !self.scene_source.contains(emissive) {
                return Err(GpuError::Frame("scene shader lacks indexed PBR hooks"));
            }
            let source = self
                .scene_source
                .replace(sample, &format!("({sample} * indexed_color(s.uv, s.material_id))"))
                .replace(pbr, "face.pbr *= vec2f(mr.b, mr.g) * material_records[s.material_id].factors.xy;")
                .replace(emissive, "face.emissive *= emissive_tex.rgb * material_records[s.material_id].factors.z;");
            let maps = table.as_ref().is_some_and(MaterialTable::has_pbr_maps);
            let source = if maps {
                let hooks = [
                    ("textureSample(mesh_mr, mesh_mr_sampler, s.uv_mr)", "(textureSample(mesh_mr, mesh_mr_sampler, s.uv_mr) * map_mr(s.uv_mr, s.material_id))"),
                    ("textureSample(mesh_normal, mesh_normal_sampler, s.uv_normal)", "map_normal(s.uv_normal, s.material_id, textureSample(mesh_normal, mesh_normal_sampler, s.uv_normal))"),
                    ("textureSample(mesh_emissive, mesh_emissive_sampler, s.uv_emissive)", "(textureSample(mesh_emissive, mesh_emissive_sampler, s.uv_emissive) * map_emissive(s.uv_emissive, s.material_id))"),
                    ("textureSample(mesh_ao, mesh_ao_sampler, s.uv_occlusion)", "(textureSample(mesh_ao, mesh_ao_sampler, s.uv_occlusion) * map_ao(s.uv_occlusion, s.material_id))"),
                ];
                let mut source = source;
                for (hook, replacement) in hooks {
                    if !source.contains(hook) {
                        return Err(GpuError::Frame("scene shader lacks indexed map hooks"));
                    }
                    source = source.replace(hook, replacement);
                }
                source
            } else {
                source
            };
            format!("{}\n{}\n{}", source, INDEXED_MATERIALS, if maps { INDEXED_PBR_MAPS } else { "" })
        } else {
            self.scene_source.clone()
        };
        let mesh = pipeline(&self.gpu, &source, HDR, Stage::Mesh)?;
        let transparent_mesh = pipeline(&self.gpu, &source, HDR, Stage::TransparentMesh)?;
        let shadow = pipeline(&self.gpu, &source, HDR, Stage::MeshShadow)?;
        let scene = bind(&self.gpu.device, 0, &mesh, self.camera.as_entire_binding())?;
        let transparent_scene = bind(&self.gpu.device, 0, &transparent_mesh, self.camera.as_entire_binding())?;
        let sun = self.clustered_lights.bind(
            &self.gpu,
            &mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let transparent_sun = self.clustered_lights.bind(
            &self.gpu,
            &transparent_mesh,
            &self.sun_depth,
            &self.cascades.receiver,
            (&self.spot_shadow, &self.point_shadows, &self.environment),
        );
        let shadow_camera = bind(&self.gpu.device, 0, &shadow, self.camera.as_entire_binding())?;
        let indexed = table.map(|table| {
            let color = table.bind_with_maps(&self.gpu.device, &mesh.get_bind_group_layout(3), table.has_pbr_maps());
            let transparent_color = table.bind_with_maps(
                &self.gpu.device,
                &transparent_mesh.get_bind_group_layout(3),
                table.has_pbr_maps(),
            );
            let depth = table.bind(&self.gpu.device, &shadow.get_bind_group_layout(3));
            (table, color, depth, transparent_color)
        });
        self.mesh = mesh;
        self.transparent_mesh = transparent_mesh;
        self.mesh_shadow = shadow;
        self.cascades.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.spot_shadow.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.point_shadows.rebind(&self.gpu, &self.shadow, &self.mesh_shadow)?;
        self.mesh_scene = scene;
        self.mesh_sun = sun;
        self.transparent_mesh_scene = transparent_scene;
        self.transparent_mesh_sun = transparent_sun;
        self.box_lighting_dirty = true;
        self.mesh_shadow_camera = shadow_camera;
        self.indexed_materials = indexed;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    /// Upload contiguous draws with a material record index for each draw.
    pub fn upload_indexed_mesh_draws(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        draws: Vec<(MeshDraw, u32)>,
    ) -> Result<(), GpuError> {
        let capacity =
            self.indexed_materials.as_ref().ok_or(GpuError::Frame("indexed materials disabled"))?.0.capacity();
        if draws.is_empty() || draws.iter().any(|(_, id)| *id >= capacity) {
            return Err(GpuError::Frame("invalid indexed material ID"));
        }
        let (draws, ids): (Vec<_>, Vec<_>) = draws.into_iter().unzip();
        self.upload_mesh_draws(vertices, indices, draws)?;
        if let Some(batch) = &mut self.mesh_buffers {
            for (draw, id) in batch.draws.iter_mut().zip(ids) {
                draw.material_id = id;
            }
        }
        Ok(())
    }

    /// Estimated GPU payload bytes retained by the indexed material table.
    pub fn indexed_material_storage_bytes(&self) -> u64 {
        self.indexed_materials.as_ref().map_or(0, |(table, _, _, _)| table.estimated_gpu_storage_bytes())
    }

    /// Five renderer-owned fallback material texture payloads.
    pub fn fallback_mesh_texture_bytes(&self) -> u64 {
        [&self.white_texture, &self.neutral_mr_texture, &self.emissive_texture, &self.normal_texture, &self.ao_texture]
            .into_iter()
            .fold(0u64, |total, texture| total.saturating_add(texture.estimated_gpu_payload_bytes()))
    }

    /// Update records and invalidate cached alpha-tested shadows.
    pub fn upload_indexed_records(&mut self, records: &[crate::material_table::GpuMaterial]) -> Result<(), GpuError> {
        self.temporal_aa.scene_changed();
        let table = &self.indexed_materials.as_ref().ok_or(GpuError::Frame("indexed materials disabled"))?.0;
        table.upload_records(&self.gpu.queue, records).map_err(|_| GpuError::Frame("invalid material records"))?;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    /// Update a color layer, regenerate its mip chain and invalidate alpha-tested shadows.
    pub fn upload_indexed_layer(&mut self, layer: u32, rgba: &[u8]) -> Result<(), GpuError> {
        self.temporal_aa.scene_changed();
        let table = &self.indexed_materials.as_ref().ok_or(GpuError::Frame("indexed materials disabled"))?.0;
        table.upload_layer(&self.gpu.queue, layer, rgba).map_err(|_| GpuError::Frame("invalid material layer"))?;
        table.generate_mips_with(&self.gpu, &self.mipmaps, layer)?;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    /// Upload one PBR map layer and regenerate its mip chain.
    pub fn upload_indexed_map(&mut self, map: PbrMap, layer: u32, rgba: &[u8]) -> Result<(), GpuError> {
        self.temporal_aa.scene_changed();
        let table = &self.indexed_materials.as_ref().ok_or(GpuError::Frame("indexed materials disabled"))?.0;
        table.upload_pbr_map(&self.gpu.queue, map, layer, rgba).map_err(|_| GpuError::Frame("invalid PBR map"))?;
        table.generate_map_mips(&self.gpu, &self.mipmaps, map, layer)?;
        Ok(())
    }

    pub fn upload_mesh(&mut self, vertices: &[MeshVertex], indices: &[u32]) -> Result<(), GpuError> {
        self.upload_mesh_draws(vertices, indices, Vec::new())
    }

    pub fn create_mesh_texture(
        &self,
        size: [u32; 2],
        rgba_srgb: &[u8],
        sampler: &SamplerDescriptor<'_>,
    ) -> Result<MeshTexture, GpuError> {
        image_texture(&self.gpu, &self.mipmaps, size, rgba_srgb, sampler, true)
    }

    pub fn create_material_data_texture(
        &self,
        size: [u32; 2],
        rgba_linear: &[u8],
        sampler: &SamplerDescriptor<'_>,
    ) -> Result<MeshTexture, GpuError> {
        image_texture(&self.gpu, &self.mipmaps, size, rgba_linear, sampler, false)
    }

    /// Draw contiguous, triangle-aligned index ranges with optional base-color textures.
    /// An empty draw list renders the entire mesh with a white texture.
    pub fn upload_mesh_draws(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        draws: Vec<MeshDraw>,
    ) -> Result<(), GpuError> {
        self.upload_mesh_draws_with_prefix(vertices, indices, draws, 0).map(|_| ())
    }

    /// The scene snapshot supplies the unchanged prefix of the current batch.
    pub(crate) fn upload_mesh_draws_with_prefix(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        mut draws: Vec<MeshDraw>,
        unchanged_vertices: usize,
    ) -> Result<usize, GpuError> {
        if indices.is_empty() {
            self.temporal_aa.scene_changed();
            self.mesh_buffers = None;
            self.shadow_map_key = None;
            self.spot_shadow.dirty = true;
            self.point_shadows.dirty = true;
            return Ok(0);
        }
        let old_indices = self.mesh_buffers.as_ref().map(|batch| (batch.index_data.as_slice(), batch.vertex_count));
        if vertices.is_empty()
            || vertices.len() > 2_000_000
            || vertices.iter().any(|vertex| !vertex.is_finite())
            || indices.len() > 6_000_000
            || !indices.len().is_multiple_of(3)
            || !valid_mesh_indices(indices, vertices.len(), old_indices)
        {
            return Err(GpuError::Frame("invalid mesh batch"));
        }
        self.validate_mesh_buffer_sizes(vertices.len(), indices.len())?;
        if self.tracked_gpu_payload_budget.is_some() {
            self.check_tracked_gpu_payload_replacement(
                self.mesh_buffer_bytes(),
                self.mesh_buffer_payload_for_counts(vertices.len(), indices.len())?,
            )?;
        }
        let count = indices.len() as u32;
        if draws.is_empty() {
            draws.push(MeshDraw {
                indices: 0..count,
                alpha_mode: AlphaMode::Opaque,
                base_color: None,
                metallic_roughness: None,
                emissive: None,
                normal_map: None,
                ambient_occlusion: None,
            });
        }
        if draws.len() > gv_assets::mesh::MAX_MESH_SECTIONS {
            return Err(GpuError::Frame("mesh batch exceeds material section limit"));
        }
        let mut cursor = 0;
        for draw in &draws {
            if draw.indices.start != cursor
                || draw.indices.end <= cursor
                || draw.indices.end > count
                || !draw.indices.end.is_multiple_of(3)
            {
                return Err(GpuError::Frame("invalid mesh draw range"));
            }
            cursor = draw.indices.end;
        }
        if cursor != count {
            return Err(GpuError::Frame("mesh draw ranges do not cover all indices"));
        }
        let mut material_bindings: std::collections::HashMap<[usize; 6], MeshBatchDraw> =
            std::collections::HashMap::new();
        let mut prepared_draws = Vec::new();
        prepared_draws.try_reserve_exact(draws.len()).map_err(|_| GpuError::Frame("mesh draw allocation failed"))?;
        for (draw_index, draw) in draws.into_iter().enumerate() {
            let mut bounds = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
            let mut vertex_range = std::ops::Range { start: usize::MAX, end: 0 };
            let index_range = draw.indices.start as usize..draw.indices.end as usize;
            let transparent = draw.alpha_mode == AlphaMode::Blend;
            let cached = self.mesh_buffers.as_ref().and_then(|batch| {
                let old_draw = batch.draws.get(draw_index)?;
                if batch.skin_target.is_some()
                    || old_draw.indices != draw.indices
                    || old_draw.vertex_range.end > unchanged_vertices
                    || batch.index_data.get(index_range.clone())? != &indices[index_range.clone()]
                {
                    return None;
                }
                Some((old_draw.bounds, old_draw.vertex_range.clone()))
            });
            if let Some((old_bounds, old_range)) = cached {
                bounds = old_bounds;
                vertex_range = old_range;
            } else {
                for &index in &indices[index_range] {
                    vertex_range.start = vertex_range.start.min(index as usize);
                    vertex_range.end = vertex_range.end.max(index as usize + 1);
                    let point = glam::Vec3::from_array(vertices[index as usize].position);
                    bounds.0 = bounds.0.min(point);
                    bounds.1 = bounds.1.max(point);
                }
            }
            let key =
                [&draw.base_color, &draw.metallic_roughness, &draw.emissive, &draw.normal_map, &draw.ambient_occlusion]
                    .map(|texture| texture.as_ref().map_or(0, |t| std::sync::Arc::as_ptr(&t.identity) as usize));
            let key = [key[0], key[1], key[2], key[3], key[4], usize::from(transparent)];
            let mut batch = if let Some(template) = material_bindings.get(&key) {
                let mut batch = template.clone();
                batch.indices = draw.indices;
                batch
            } else {
                material_bindings
                    .try_reserve(1)
                    .map_err(|_| GpuError::Frame("mesh material binding allocation failed"))?;
                let batch = self.material_draw(draw)?;
                material_bindings.insert(key, batch.clone());
                batch
            };
            batch.bounds = bounds;
            batch.vertex_range = vertex_range;
            batch.transparent = transparent;
            prepared_draws.push(batch);
        }
        let draws = prepared_draws;
        let mut bounds = Vec::new();
        bounds.try_reserve_exact(draws.len()).map_err(|_| GpuError::Frame("mesh bounds allocation failed"))?;
        bounds.extend(draws.iter().map(|draw| draw.bounds));
        let bounds_tree = gv_render::bounds_tree::BoundsTree::from_owned(bounds);
        let mut bounds_scratch = Vec::new();
        let mut bounds_updates = Vec::new();
        let mut camera_visible = Vec::new();
        let mut shadow_visible = Vec::new();
        let mut transparent_order = Vec::new();
        bounds_scratch
            .try_reserve_exact(draws.len())
            .map_err(|_| GpuError::Frame("mesh visibility scratch allocation failed"))?;
        bounds_updates
            .try_reserve_exact(draws.len())
            .map_err(|_| GpuError::Frame("mesh visibility scratch allocation failed"))?;
        for visible in [&mut camera_visible, &mut shadow_visible] {
            visible
                .try_reserve_exact(draws.len())
                .map_err(|_| GpuError::Frame("mesh visibility scratch allocation failed"))?;
        }
        transparent_order
            .try_reserve_exact(draws.len())
            .map_err(|_| GpuError::Frame("mesh visibility scratch allocation failed"))?;
        self.temporal_aa.scene_changed();
        // GPU skinning may have modified any vertex in the buffer. The CPU
        // snapshot's unchanged prefix no longer describes its contents.
        let unchanged_vertices = if self.mesh_buffers.as_ref().is_some_and(|batch| batch.skin_target.is_some()) {
            0
        } else {
            unchanged_vertices
        };
        // Retain allocations across topology changes when the buffers still fit.
        // Previous positions match current positions after submission. Preserve
        // only the verified prefix when no motion or GPU skinning is pending.
        let previous_prefix = self.mesh_buffers.as_ref().map_or(0, |batch| {
            if batch.motion_pending || batch.skin_target.is_some() {
                return 0;
            }
            batch
                .current_positions
                .iter()
                .zip(vertices.iter().map(|vertex| &vertex.position))
                .take(unchanged_vertices)
                .take_while(|(a, b)| bytemuck::bytes_of(*a) == bytemuck::bytes_of(*b))
                .count()
        });
        let mut new_index_data = Vec::new();
        if let Some(batch) = self.mesh_buffers.as_mut() {
            batch
                .index_data
                .try_reserve(indices.len().saturating_sub(batch.index_data.len()))
                .map_err(|_| GpuError::Frame("mesh index snapshot allocation failed"))?;
        } else {
            new_index_data
                .try_reserve_exact(indices.len())
                .map_err(|_| GpuError::Frame("mesh index snapshot allocation failed"))?;
        }
        let old = self.mesh_buffers.take();
        let (old_vertex, old_previous, old_index, mut old_indices, old_vertex_count, mut current_positions) = match old
        {
            Some(batch) => (
                Some(batch.vertices),
                Some(batch.previous_positions),
                Some(batch.indices),
                batch.index_data,
                batch.vertex_count,
                batch.current_positions,
            ),
            None => (None, None, None, new_index_data, 0, Vec::new()),
        };
        current_positions.clear();
        current_positions.extend(vertices.iter().map(|vertex| vertex.position));
        let retained_position_floor = 256;
        let position_target = current_positions.len().max(retained_position_floor);
        if current_positions.capacity() > position_target.saturating_mul(2) {
            current_positions.shrink_to(position_target);
        }
        let upload = |old: Option<Buffer>, label: &str, usage: BufferUsages, data: &[u8]| {
            let size = data.len() as u64;
            let buffer = old.filter(|buffer| reusable_mesh_buffer(buffer, size)).unwrap_or_else(|| {
                let capacity = size.next_power_of_two().min(self.gpu.device.limits().max_buffer_size);
                self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: capacity.max(4),
                    usage: usage | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            self.gpu.queue.write_buffer(&buffer, 0, data);
            buffer
        };
        let (vertex, vertex_bytes) = if let Some(buffer) = old_vertex.filter(|buffer| {
            reusable_mesh_buffer(buffer, std::mem::size_of_val(vertices) as u64)
                && unchanged_vertices <= old_vertex_count
                && unchanged_vertices <= vertices.len()
        }) {
            if unchanged_vertices < vertices.len() {
                self.gpu.queue.write_buffer(
                    &buffer,
                    (unchanged_vertices * std::mem::size_of::<MeshVertex>()) as u64,
                    bytemuck::cast_slice(&vertices[unchanged_vertices..]),
                );
            }
            (buffer, (vertices.len() - unchanged_vertices) * std::mem::size_of::<MeshVertex>())
        } else {
            (
                upload(
                    None,
                    "mesh vertices",
                    BufferUsages::VERTEX | BufferUsages::STORAGE,
                    bytemuck::cast_slice(vertices),
                ),
                std::mem::size_of_val(vertices),
            )
        };
        let (previous_positions, previous_bytes) = if let Some(buffer) = old_previous
            .filter(|buffer| reusable_mesh_buffer(buffer, std::mem::size_of_val(current_positions.as_slice()) as u64))
        {
            if previous_prefix < current_positions.len() {
                self.gpu.queue.write_buffer(
                    &buffer,
                    (previous_prefix * std::mem::size_of::<[f32; 3]>()) as u64,
                    bytemuck::cast_slice(&current_positions[previous_prefix..]),
                );
            }
            (buffer, std::mem::size_of_val(&current_positions[previous_prefix..]))
        } else {
            (
                upload(
                    None,
                    "mesh previous positions",
                    BufferUsages::VERTEX | BufferUsages::STORAGE,
                    bytemuck::cast_slice(&current_positions),
                ),
                std::mem::size_of_val(current_positions.as_slice()),
            )
        };
        // A streamed batch can retain a large index prefix while its draw
        // ranges change. Reuse the allocation and write only the changed tail.
        let (index, index_bytes) = if let Some(buffer) =
            old_index.filter(|buffer| reusable_mesh_buffer(buffer, std::mem::size_of_val(indices) as u64))
        {
            let prefix = common_index_prefix(indices, &old_indices);
            if prefix < indices.len() {
                self.gpu.queue.write_buffer(
                    &buffer,
                    (prefix * std::mem::size_of::<u32>()) as u64,
                    bytemuck::cast_slice(&indices[prefix..]),
                );
            }
            (buffer, (indices.len() - prefix) * std::mem::size_of::<u32>())
        } else {
            (
                upload(None, "mesh indices", BufferUsages::INDEX, bytemuck::cast_slice(indices)),
                std::mem::size_of_val(indices),
            )
        };
        old_indices.clear();
        old_indices.extend_from_slice(indices);
        let index_snapshot_floor = indices.len().max(256);
        if old_indices.capacity() > index_snapshot_floor.saturating_mul(2) {
            old_indices.shrink_to(index_snapshot_floor);
        }
        self.mesh_buffers = Some(MeshBatch {
            vertices: vertex,
            previous_positions,
            vertex_count: vertices.len(),
            current_positions,
            motion_pending: false,
            motion_ranges: Vec::new(),
            index_data: old_indices,
            indices: index,
            draws,
            bounds_tree,
            bounds_scratch,
            bounds_updates,
            bounds_query: Default::default(),
            camera_key: None,
            shadow_key: None,
            camera_visible,
            shadow_visible,
            transparent_order,
            skin_target: None,
            skin_pending: false,
        });
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(vertex_bytes + previous_bytes + index_bytes)
    }

    pub(crate) fn validate_mesh_buffer_sizes(&self, vertex_count: usize, index_count: usize) -> Result<(), GpuError> {
        let vertex_bytes = vertex_count
            .checked_mul(std::mem::size_of::<MeshVertex>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(GpuError::Frame("mesh vertex buffer size overflow"))?;
        let previous_position_bytes = vertex_count
            .checked_mul(std::mem::size_of::<[f32; 3]>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(GpuError::Frame("mesh previous-position buffer size overflow"))?;
        let index_bytes = index_count
            .checked_mul(std::mem::size_of::<u32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(GpuError::Frame("mesh index buffer size overflow"))?;
        let limits = self.gpu.device.limits();
        let max_buffer_size = limits.max_buffer_size;
        let max_storage_binding_size = limits.max_storage_buffer_binding_size;
        if vertex_bytes > max_buffer_size
            || previous_position_bytes > max_buffer_size
            || index_bytes > max_buffer_size
            || vertex_bytes > max_storage_binding_size
            || previous_position_bytes > max_storage_binding_size
        {
            return Err(GpuError::Frame("mesh batch exceeds GPU buffer limits"));
        }
        Ok(())
    }

    fn mesh_buffer_payload_for_counts(&self, vertex_count: usize, index_count: usize) -> Result<u64, GpuError> {
        let sizes = [
            vertex_count.checked_mul(std::mem::size_of::<MeshVertex>()),
            vertex_count.checked_mul(std::mem::size_of::<[f32; 3]>()),
            index_count.checked_mul(std::mem::size_of::<u32>()),
        ];
        let max_buffer_size = self.gpu.device.limits().max_buffer_size;
        let current = self
            .mesh_buffers
            .as_ref()
            .map(|batch| [batch.vertices.size(), batch.previous_positions.size(), batch.indices.size()]);
        sizes.into_iter().enumerate().try_fold(0u64, |total, (index, size)| {
            let required = u64::try_from(size.ok_or(GpuError::Frame("mesh buffer size overflow"))?)
                .map_err(|_| GpuError::Frame("mesh buffer size overflow"))?;
            let retained_limit = required.saturating_mul(2).max(4);
            let capacity = current
                .and_then(|sizes| sizes.get(index).copied())
                .filter(|&size| size >= required && size <= retained_limit)
                .unwrap_or(
                    required
                        .max(4)
                        .checked_next_power_of_two()
                        .ok_or(GpuError::Frame("mesh buffer capacity overflow"))?
                        .min(max_buffer_size),
                );
            total.checked_add(capacity).ok_or(GpuError::Frame("mesh buffer size overflow"))
        })
    }

    /// Supply world-space positions from the previous rendered frame for a deforming mesh.
    /// The positions must match the current vertex order. They are consumed for one frame.
    pub fn set_mesh_previous_positions(&mut self, positions: &[[f32; 3]]) -> Result<(), GpuError> {
        self.temporal_aa.scene_changed();
        let batch = self.mesh_buffers.as_mut().ok_or(GpuError::Frame("no mesh batch"))?;
        if batch.skin_target.is_some() {
            return Err(GpuError::Frame("GPU skinning owns mesh motion history"));
        }
        if positions.len() != batch.vertex_count || positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(GpuError::Frame("invalid previous mesh positions"));
        }
        self.gpu.queue.write_buffer(&batch.previous_positions, 0, bytemuck::cast_slice(positions));
        batch.motion_pending = true;
        batch.motion_ranges.clear();
        batch.motion_ranges.push(0..batch.vertex_count);
        Ok(())
    }

    /// Update an existing mesh with unchanged topology. Previous positions are retained
    /// until the next submitted frame for temporal reprojection.
    pub fn update_mesh_vertices(&mut self, vertices: &[MeshVertex]) -> Result<(), GpuError> {
        if self.mesh_buffers.as_ref().is_none_or(|batch| batch.vertex_count != vertices.len()) {
            return Err(GpuError::Frame("invalid mesh vertex update"));
        }
        self.update_mesh_vertex_range(0, vertices)
    }

    /// Dispatch an imported skin using the bounds of its latest uploaded pose.
    #[cfg(feature = "asset-skinning")]
    pub fn update_imported_skin(&mut self, skin: &crate::asset_skinning::ImportedSkinning) -> Result<(), GpuError> {
        let batch = self.mesh_buffers.as_ref().ok_or(GpuError::Frame("no mesh batch"))?;
        // Validate the rest geometry once when binding the skin source.
        if batch.skin_target.is_none()
            && (batch.index_data != skin.mesh.indices
                || batch.current_positions.len() != skin.mesh.vertices.len()
                || batch
                    .current_positions
                    .iter()
                    .zip(&skin.mesh.vertices)
                    .any(|(position, vertex)| *position != vertex.position.to_array()))
        {
            return Err(GpuError::Frame("imported skin does not match uploaded mesh"));
        }
        self.update_imported_skin_range(skin, 0)
    }

    /// Bind one imported skin to its contiguous vertex range in a mixed static and skinned mesh batch.
    /// `first_vertex` is the start of the skin's vertices in the uploaded batch.
    #[cfg(feature = "asset-skinning")]
    pub fn update_imported_skin_range(
        &mut self,
        skin: &crate::asset_skinning::ImportedSkinning,
        first_vertex: usize,
    ) -> Result<(), GpuError> {
        let batch = self.mesh_buffers.as_ref().ok_or(GpuError::Frame("no mesh batch"))?;
        let end = first_vertex.checked_add(skin.mesh.vertices.len()).ok_or(GpuError::Frame("skin range overflow"))?;
        if end > batch.vertex_count
            || batch.current_positions[first_vertex..end]
                .iter()
                .zip(&skin.mesh.vertices)
                .any(|(position, vertex)| *position != vertex.position.to_array())
        {
            return Err(GpuError::Frame("imported skin does not match uploaded vertex range"));
        }
        self.update_skinned_mesh_range(&skin.gpu, skin.current_bounds()?, first_vertex)
    }

    /// Dispatch skinning and transfer positions and normals into the current
    /// forward mesh. Bounds must conservatively cover the whole animated mesh.
    /// Call once per rendered frame after updating the skin palette.
    pub fn update_skinned_mesh(
        &mut self,
        skin: &crate::skinning::GpuSkinning,
        bounds: (glam::Vec3, glam::Vec3),
    ) -> Result<(), GpuError> {
        self.update_skinned_mesh_range(skin, bounds, 0)
    }

    pub fn update_skinned_mesh_range(
        &mut self,
        skin: &crate::skinning::GpuSkinning,
        bounds: (glam::Vec3, glam::Vec3),
        first_vertex: usize,
    ) -> Result<(), GpuError> {
        if !bounds.0.is_finite() || !bounds.1.is_finite() || !bounds.0.cmple(bounds.1).all() {
            return Err(GpuError::Frame("invalid skinned mesh bounds"));
        }
        let end =
            first_vertex.checked_add(skin.vertex_count() as usize).ok_or(GpuError::Frame("skin range overflow"))?;
        let needs_target = {
            let batch = self.mesh_buffers.as_ref().ok_or(GpuError::Frame("no mesh batch"))?;
            if batch.skin_pending {
                return Err(GpuError::Frame("skinned mesh already updated for this frame"));
            }
            if end > batch.vertex_count {
                return Err(GpuError::Frame("skin range exceeds mesh batch"));
            }
            if batch.skin_target.as_ref().is_some_and(|target| !target.matches(skin, first_vertex)) {
                return Err(GpuError::Frame("upload a new mesh before changing skin sources"));
            }
            batch.skin_target.is_none()
        };
        if needs_target {
            self.check_tracked_gpu_payload_replacement(0, std::mem::size_of::<u32>() as u64)?;
        }
        let batch = self.mesh_buffers.as_mut().ok_or(GpuError::Frame("no mesh batch"))?;
        if batch.skin_target.is_none() {
            batch.skin_target = Some(crate::skinning::SkinMeshTarget::new(
                &self.gpu,
                skin,
                &batch.vertices,
                &batch.previous_positions,
                batch.vertex_count,
                first_vertex,
            )?);
        }
        let target = batch.skin_target.as_ref().unwrap();
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        skin.dispatch(&mut encoder);
        target.encode(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        for draw in &mut batch.draws {
            if draw.vertex_range.start < end && first_vertex < draw.vertex_range.end {
                draw.bounds = bounds;
            }
        }
        batch.refit_bounds();
        batch.skin_pending = true;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    /// Find the nearest draw AABB along a world-space ray.
    /// Returns the current batch's draw index and distance in world units.
    /// This is a bounds query and can hit empty space inside a draw.
    pub fn pick_mesh_bounds(
        &self,
        origin: glam::Vec3,
        direction: glam::Vec3,
        max_distance: f32,
    ) -> Option<(usize, f32)> {
        self.mesh_buffers.as_ref()?.bounds_tree.as_ref()?.ray_hit(origin, direction, max_distance)
    }

    /// Update a contiguous vertex range without replacing the mesh buffers.
    /// Indices and draw ranges must remain unchanged.
    pub fn update_mesh_vertex_range(&mut self, start: usize, vertices: &[MeshVertex]) -> Result<(), GpuError> {
        self.update_mesh_vertex_ranges(&[(start, vertices)])
    }

    /// Update triangle indices in place when buffer sizes and draw ranges stay
    /// unchanged. Ranges must be sorted, disjoint and triangle aligned.
    pub fn update_mesh_index_ranges(&mut self, ranges: &[(usize, &[u32])]) -> Result<(), GpuError> {
        let batch = self.mesh_buffers.as_mut().ok_or(GpuError::Frame("no mesh batch"))?;
        if batch.skin_target.is_some() {
            return Err(GpuError::Frame("upload a new mesh before index updates"));
        }
        let mut end = 0;
        for &(start, indices) in ranges {
            let next = start.checked_add(indices.len()).ok_or(GpuError::Frame("invalid mesh index range"))?;
            if start < end
                || !start.is_multiple_of(3)
                || !indices.len().is_multiple_of(3)
                || next > batch.index_data.len()
                || indices.iter().any(|&i| i as usize >= batch.vertex_count)
            {
                return Err(GpuError::Frame("invalid mesh index range"));
            }
            end = next;
        }
        if ranges.iter().all(|(_, indices)| indices.is_empty()) {
            return Ok(());
        }
        self.temporal_aa.scene_changed();
        for &(start, indices) in ranges.iter().filter(|(_, indices)| !indices.is_empty()) {
            self.gpu.queue.write_buffer(
                &batch.indices,
                (start * std::mem::size_of::<u32>()) as u64,
                bytemuck::cast_slice(indices),
            );
            batch.index_data[start..start + indices.len()].copy_from_slice(indices);
        }
        batch.bounds_updates.clear();
        for (draw_index, draw) in batch.draws.iter_mut().enumerate() {
            let first = ranges
                .partition_point(|(start, indices)| start.saturating_add(indices.len()) <= draw.indices.start as usize);
            if first == ranges.len() || ranges[first].0 >= draw.indices.end as usize {
                continue;
            }
            let indices = &batch.index_data[draw.indices.start as usize..draw.indices.end as usize];
            let mut bounds = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
            let mut vertex_range = std::ops::Range { start: usize::MAX, end: 0 };
            for &index in indices {
                let index = index as usize;
                vertex_range.start = vertex_range.start.min(index);
                vertex_range.end = vertex_range.end.max(index + 1);
                let point = glam::Vec3::from_array(batch.current_positions[index]);
                bounds.0 = bounds.0.min(point);
                bounds.1 = bounds.1.max(point);
            }
            draw.bounds = bounds;
            batch.bounds_updates.push((draw_index, bounds.0, bounds.1));
            draw.vertex_range = vertex_range;
        }
        batch.refit_changed_bounds();
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    /// Apply sorted, non-overlapping updates and refresh draw bounds once.
    pub fn update_mesh_vertex_ranges(&mut self, ranges: &[(usize, &[MeshVertex])]) -> Result<(), GpuError> {
        let batch = self.mesh_buffers.as_mut().ok_or(GpuError::Frame("no mesh batch"))?;
        if batch.skin_target.is_some() {
            return Err(GpuError::Frame("upload a new mesh before CPU vertex updates"));
        }
        let mut end = 0;
        for &(start, vertices) in ranges {
            let next = start.checked_add(vertices.len()).ok_or(GpuError::Frame("invalid mesh vertex range"))?;
            if start < end || next > batch.vertex_count || vertices.iter().any(|vertex| !vertex.is_finite()) {
                return Err(GpuError::Frame("invalid mesh vertex range"));
            }
            end = next;
        }
        if ranges.iter().all(|(_, vertices)| vertices.is_empty()) {
            return Ok(());
        }
        batch
            .motion_ranges
            .try_reserve(ranges.len())
            .map_err(|_| GpuError::Frame("mesh motion history allocation failed"))?;
        self.temporal_aa.scene_changed();
        for &(start, vertices) in ranges.iter().filter(|(_, v)| !v.is_empty()) {
            self.gpu.queue.write_buffer(
                &batch.vertices,
                (start * std::mem::size_of::<MeshVertex>()) as u64,
                bytemuck::cast_slice(vertices),
            );
            for (position, vertex) in batch.current_positions[start..start + vertices.len()].iter_mut().zip(vertices) {
                *position = vertex.position;
            }
            let range = start..start + vertices.len();
            if let Some(last) =
                batch.motion_ranges.last_mut().filter(|last| range.start >= last.start && range.start <= last.end)
            {
                last.end = last.end.max(range.end);
            } else {
                batch.motion_ranges.push(range);
            }
        }
        batch.bounds_updates.clear();
        for (draw_index, draw) in batch.draws.iter_mut().enumerate() {
            let first = ranges
                .partition_point(|(start, vertices)| start.saturating_add(vertices.len()) <= draw.vertex_range.start);
            if first == ranges.len() || ranges[first].0 >= draw.vertex_range.end {
                continue;
            }
            let mut bounds = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
            for &index in &batch.index_data[draw.indices.start as usize..draw.indices.end as usize] {
                let point = glam::Vec3::from_array(batch.current_positions[index as usize]);
                bounds.0 = bounds.0.min(point);
                bounds.1 = bounds.1.max(point);
            }
            draw.bounds = bounds;
            batch.bounds_updates.push((draw_index, bounds.0, bounds.1));
        }
        batch.refit_changed_bounds();
        batch.motion_pending = true;
        self.shadow_map_key = None;
        self.spot_shadow.dirty = true;
        self.point_shadows.dirty = true;
        Ok(())
    }

    fn material_draw(&self, draw: MeshDraw) -> Result<MeshBatchDraw, GpuError> {
        let base = draw.base_color.as_ref().unwrap_or(&self.white_texture);
        let mr = draw.metallic_roughness.as_ref().unwrap_or(&self.neutral_mr_texture);
        let emissive = draw.emissive.as_ref().unwrap_or(&self.emissive_texture);
        let normal = draw.normal_map.as_ref().unwrap_or(&self.normal_texture);
        let ao = draw.ambient_occlusion.as_ref().unwrap_or(&self.ao_texture);
        let device = &self.gpu.device;
        let validation = device.push_error_scope(ErrorFilter::Validation);
        let is_transparent = draw.alpha_mode == AlphaMode::Blend;
        let color = if is_transparent {
            None
        } else {
            Some(device.create_bind_group(&BindGroupDescriptor {
                label: Some("mesh material"),
                layout: &self.mesh.get_bind_group_layout(2),
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&base.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&base.sampler) },
                    BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&mr.view) },
                    BindGroupEntry { binding: 3, resource: BindingResource::Sampler(&mr.sampler) },
                    BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&emissive.view) },
                    BindGroupEntry { binding: 5, resource: BindingResource::Sampler(&emissive.sampler) },
                    BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&normal.view) },
                    BindGroupEntry { binding: 7, resource: BindingResource::Sampler(&normal.sampler) },
                    BindGroupEntry { binding: 8, resource: BindingResource::TextureView(&ao.view) },
                    BindGroupEntry { binding: 9, resource: BindingResource::Sampler(&ao.sampler) },
                ],
            }))
        };
        let transparent_color = if draw.alpha_mode == AlphaMode::Blend {
            Some(device.create_bind_group(&BindGroupDescriptor {
                label: Some("transparent mesh material"),
                layout: &self.transparent_mesh.get_bind_group_layout(2),
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&base.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&base.sampler) },
                    BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&mr.view) },
                    BindGroupEntry { binding: 3, resource: BindingResource::Sampler(&mr.sampler) },
                    BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&emissive.view) },
                    BindGroupEntry { binding: 5, resource: BindingResource::Sampler(&emissive.sampler) },
                    BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&normal.view) },
                    BindGroupEntry { binding: 7, resource: BindingResource::Sampler(&normal.sampler) },
                    BindGroupEntry { binding: 8, resource: BindingResource::TextureView(&ao.view) },
                    BindGroupEntry { binding: 9, resource: BindingResource::Sampler(&ao.sampler) },
                ],
            }))
        } else {
            None
        };
        let shadow = if is_transparent {
            None
        } else {
            Some(device.create_bind_group(&BindGroupDescriptor {
                label: Some("mesh alpha shadow"),
                layout: &self.mesh_shadow.get_bind_group_layout(2),
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&base.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&base.sampler) },
                ],
            }))
        };
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }
        Ok(MeshBatchDraw {
            material_id: 0,
            indices: draw.indices,
            bounds: (glam::Vec3::ZERO, glam::Vec3::ZERO),
            transparent: false,
            vertex_range: 0..0,
            color,
            transparent_color,
            shadow,
        })
    }

    pub fn frame<'a>(&'a mut self, output: &'a TextureView) -> Frame<'a> {
        Frame {
            renderer: self,
            output,
            timestamps: None,
            water_timestamps: None,
            encoder: None,
            encoded: false,
            view_projection: glam::Mat4::IDENTITY,
            shadow_projection: glam::Mat4::IDENTITY,
            foliage: Vec::new(),
        }
    }
}

fn image_texture(
    gpu: &GpuContext,
    mipmaps: &MipmapGenerator,
    [width, height]: [u32; 2],
    rgba: &[u8],
    sampler: &SamplerDescriptor<'_>,
    srgb: bool,
) -> Result<MeshTexture, GpuError> {
    if width.min(height) == 0
        || width.max(height) > gpu.device.limits().max_texture_dimension_2d
        || u64::from(width) * u64::from(height) * 4 != rgba.len() as u64
    {
        return Err(GpuError::Frame("invalid material texture"));
    }
    let size = Extent3d { width, height, depth_or_array_layers: 1 };
    let levels = if sampler.lod_max_clamp > 0. { width.max(height).ilog2() + 1 } else { 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: Some("mesh material texture"),
        size,
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm },
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        image.as_image_copy(),
        rgba,
        TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
        size,
    );
    mipmaps.generate(gpu, &image, levels, srgb);
    let view = image.create_view(&Default::default());
    let sampler = gpu.device.create_sampler(sampler);
    let payload_bytes = (0..levels).fold(0u64, |total, level| {
        let mip_width = u64::from((width >> level).max(1));
        let mip_height = u64::from((height >> level).max(1));
        total.saturating_add(mip_width.saturating_mul(mip_height).saturating_mul(4))
    });
    Ok(MeshTexture { identity: std::sync::Arc::new(()), _image: image, view, sampler, payload_bytes })
}

pub struct Frame<'a> {
    renderer: &'a mut ForwardRenderer,
    output: &'a TextureView,
    timestamps: Option<&'a QuerySet>,
    water_timestamps: Option<&'a QuerySet>,
    encoder: Option<CommandEncoder>,
    encoded: bool,
    view_projection: glam::Mat4,
    shadow_projection: glam::Mat4,
    foliage: Vec<&'a crate::instanced_mesh::InstancedMesh>,
}

impl<'a> Frame<'a> {
    /// Renderer-owned plus scheduled foliage GPU payload for this frame.
    pub fn tracked_gpu_memory_bytes(&self) -> Result<u64, GpuError> {
        Ok(self.renderer.tracked_gpu_memory_bytes()?.saturating_add(self.foliage_gpu_memory_bytes()))
    }

    /// Renderer-owned plus scheduled foliage retained CPU payload for this frame.
    pub fn tracked_cpu_memory_bytes(&self) -> Result<usize, GpuError> {
        let foliage = self.foliage_cpu_memory_bytes().try_into().unwrap_or(usize::MAX);
        Ok(self.renderer.tracked_cpu_memory_bytes()?.saturating_add(foliage))
    }

    /// Estimated GPU payload for foliage assets scheduled on this frame.
    pub fn foliage_gpu_memory_bytes(&self) -> u64 {
        crate::saturating_payload_sum(self.foliage.iter().map(|mesh| mesh.gpu_memory_bytes()))
    }

    /// CPU upload scratch capacity retained by foliage assets scheduled on this frame.
    pub fn foliage_cpu_memory_bytes(&self) -> u64 {
        crate::saturating_payload_sum(self.foliage.iter().map(|mesh| mesh.cpu_memory_bytes()))
    }

    /// Schedule compatible foliage in the opaque geometry pass before begin_frame.
    /// These instances cast directional, spot and point light shadows.
    pub fn set_foliage(
        &mut self,
        meshes: impl IntoIterator<Item = &'a crate::instanced_mesh::InstancedMesh>,
    ) -> Result<(), GpuError> {
        if self.encoder.is_some() {
            return Err(GpuError::Frame("frame already started"));
        }
        let meshes = meshes.into_iter();
        let mut prepared = Vec::new();
        prepared
            .try_reserve(meshes.size_hint().0)
            .map_err(|_| GpuError::Frame("unable to allocate foliage draw list"))?;
        for mesh in meshes {
            if prepared.len() == prepared.capacity() {
                prepared.try_reserve(1).map_err(|_| GpuError::Frame("unable to grow foliage draw list"))?;
            }
            prepared.push(mesh);
        }
        let mut meshes = prepared;
        if meshes.iter().any(|mesh| mesh.geometry_formats() != (HDR, DEPTH)) {
            return Err(GpuError::Frame("incompatible foliage attachment formats"));
        }
        // Empty meshes cannot contribute to geometry or any shadow pass.
        meshes.retain(|mesh| mesh.has_instances());
        let foliage_bytes = crate::saturating_payload_sum(meshes.iter().map(|mesh| mesh.gpu_memory_bytes()));
        check_foliage_payload_budget(
            self.renderer.tracked_gpu_payload_budget,
            self.renderer.tracked_gpu_memory_bytes()?,
            self.renderer.tracked_external_gpu_payload_bytes,
            foliage_bytes,
        )?;
        self.foliage = meshes;
        Ok(())
    }

    /// Time the opaque-through-tonemap passes using a timestamp query set with two entries.
    pub fn set_timestamps(&mut self, queries: &'a QuerySet) -> Result<(), GpuError> {
        if self.encoder.is_some() || !self.renderer.gpu.device.features().contains(Features::TIMESTAMP_QUERY) {
            return Err(GpuError::Frame("timestamp queries unavailable or frame already started"));
        }
        if queries.count() < 2 {
            return Err(GpuError::Frame("two timestamp queries required"));
        }
        self.timestamps = Some(queries);
        Ok(())
    }
    /// Measure the water draw pass using entries 2 and 3 of a timestamp query set.
    /// The scene snapshot copy is outside this interval.
    pub fn set_water_timestamps(&mut self, queries: &'a QuerySet) -> Result<(), GpuError> {
        if self.encoder.is_some()
            || !self.renderer.gpu.device.features().contains(Features::TIMESTAMP_QUERY)
            || queries.count() < 4
            || self.renderer.water.is_empty()
        {
            return Err(GpuError::Frame("water timestamps unavailable or frame already started"));
        }
        self.water_timestamps = Some(queries);
        Ok(())
    }
}

fn frustum_test(matrix: glam::Mat4) -> impl Fn((glam::Vec3, glam::Vec3)) -> bool {
    let frustum = gv_render::frustum::Frustum::from_matrix(matrix);
    move |bounds| frustum.is_none_or(|f| f.intersects_aabb(bounds.0, bounds.1))
}

#[cfg(test)]
pub(crate) fn intersects_frustum(bounds: (glam::Vec3, glam::Vec3), matrix: glam::Mat4) -> bool {
    frustum_test(matrix)(bounds)
}

fn box_bounds(instance: &BoxInstance) -> (glam::Vec3, glam::Vec3) {
    let center = glam::Vec3::from_array(instance.center);
    let half = glam::Vec3::from_array(instance.half_size).abs();
    let rotation = glam::Quat::from_array(instance.rotation);
    if !rotation.is_finite() || (rotation.length_squared() - 1.).abs() > 0.001 {
        return (glam::Vec3::splat(f32::NAN), glam::Vec3::splat(f32::NAN));
    }
    let axes = glam::Mat3::from_quat(rotation);
    let extent = axes.x_axis.abs() * half.x + axes.y_axis.abs() * half.y + axes.z_axis.abs() * half.z;
    (center - extent, center + extent)
}

// The camera-facing quad has half-size equal to the box's bounding sphere
// radius. Its corners can extend farther along a world axis than the box.
fn billboard_bounds(instance: &BoxInstance) -> (glam::Vec3, glam::Vec3) {
    let (lo, hi) = box_bounds(instance);
    if !lo.is_finite() || !hi.is_finite() {
        return (lo, hi);
    }
    let center = glam::Vec3::from_array(instance.center);
    let radius = glam::Vec3::from_array(instance.half_size).length() * std::f32::consts::SQRT_2;
    (center - glam::Vec3::splat(radius), center + glam::Vec3::splat(radius))
}

fn color(view: &TextureView) -> RenderPassColorAttachment<'_> {
    RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: Operations { load: LoadOp::Clear(Color { r: 0.68, g: 1.08, b: 1.52, a: 0. }), store: StoreOp::Store },
    }
}

impl RenderBackend for Frame<'_> {
    type Error = GpuError;
    fn begin_frame(&mut self, camera: Camera) -> Result<(), GpuError> {
        if self.encoder.is_some() {
            return Err(GpuError::Frame("already recording"));
        }
        let r = &mut self.renderer;
        if let (Some((texture, _, _, _)), Some(feedback)) = (&mut r.virtual_material, &mut r.virtual_feedback) {
            texture.begin_frame();
            feedback.poll(&r.gpu, texture)?;
        }
        if r.box_lighting_dirty {
            r.sun_read = r.clustered_lights.bind(
                &r.gpu,
                &r.opaque,
                &r.sun_depth,
                &r.cascades.receiver,
                (&r.spot_shadow, &r.point_shadows, &r.environment),
            );
            if let Some(lod) = &mut r.box_lod {
                lod.sun = r.clustered_lights.bind(
                    &r.gpu,
                    &lod.billboard,
                    &r.sun_depth,
                    &r.cascades.receiver,
                    (&r.spot_shadow, &r.point_shadows, &r.environment),
                );
            }
            r.box_lighting_dirty = false;
        }
        // Water may animate while the camera is stationary.
        if !r.water.is_empty() {
            r.temporal_aa.scene_changed();
        }
        let render_camera = r.temporal_aa.prepare(
            &r.gpu.queue,
            camera,
            r.targets.size,
            [r.screen_reflections.enabled(), r.ambient_occlusion.enabled()],
        )?;
        let (previous_vp, previous_view) = r.temporal_aa.previous_camera(camera);
        let jitter = r.temporal_aa.jitter();
        let foliage_vp = render_camera.projection * render_camera.view;
        for mesh in &self.foliage {
            mesh.set_geometry_camera(&r.gpu.queue, foliage_vp, previous_vp, previous_view, jitter.truncate())?;
        }
        for water in r.water.values() {
            water.renderer.set_motion_view(
                &r.gpu.queue,
                render_camera.projection * render_camera.view,
                camera.position.to_array(),
                water.tint,
                crate::water_surface::WaterMotionCamera {
                    current_view: camera.view,
                    previous_vp,
                    previous_view,
                    jitter: jitter.truncate(),
                },
            )?;
        }
        r.sky.prepare(&r.gpu.queue, render_camera.projection * render_camera.view)?;
        r.clouds.prepare(&r.gpu.queue, render_camera, (r.sun_direction, r.sun_radiance))?;
        r.ambient_occlusion.prepare(&r.gpu.queue, render_camera)?;
        r.screen_reflections.prepare(&r.gpu.queue, render_camera)?;
        r.clustered_lights.update(&r.gpu, camera)?;
        self.view_projection = camera.projection * camera.view;
        if r.camera_cull_key != Some(self.view_projection) {
            r.visible_boxes
                .try_reserve(r.box_instances.len().saturating_sub(r.visible_boxes.len()))
                .map_err(|_| GpuError::Frame("visible instance allocation failed"))?;
            r.visible_boxes.clear();
            let visible = frustum_test(self.view_projection);
            r.visible_boxes.extend(
                r.box_instances
                    .iter()
                    .zip(&r.box_bounds)
                    .filter(|(_, bounds)| visible(**bounds))
                    .map(|(instance, _)| *instance),
            );
            r.visible_count = r.visible_boxes.len() as u32;
            if r.gpu_boxes.is_none() && !r.visible_boxes.is_empty() {
                r.gpu.queue.write_buffer(&r.visible_instances, 0, bytemuck::cast_slice(&r.visible_boxes));
            }
            r.camera_cull_key = Some(self.view_projection);
        }
        let mut data = [0f32; 112];
        data[108] = r.distance_fog_density;
        if let Some(lod) = &r.box_lod {
            if lod.crossfade {
                data[109] = lod.near;
                data[110] = lod.far;
                if lod.screen_space {
                    data[111] = r.targets.size[1] as f32 * 0.5;
                }
            }
        }
        let (previous_vp, previous_view) = r.temporal_aa.previous_camera(camera);
        data[76..92].copy_from_slice(&previous_vp.to_cols_array());
        data[92..108].copy_from_slice(&previous_view.to_cols_array());
        data[..16].copy_from_slice(&(render_camera.projection * render_camera.view).to_cols_array());
        data[16..19].copy_from_slice(&camera.position.to_array());
        data[19] = r.surface_wetness;
        data[20..24].copy_from_slice(&camera.view.row(0).to_array());
        data[24..28].copy_from_slice(&camera.view.row(1).to_array());
        let jitter = r.temporal_aa.jitter();
        data[23] = jitter.x;
        data[27] = jitter.y;
        let p = camera.projection;
        data[28..32].copy_from_slice(&[p.z_axis.z, p.w_axis.z, p.z_axis.w, p.w_axis.w]);
        let sun = r.sun_direction * 65.;
        let up = if r.sun_direction.y.abs() > 0.98 { glam::Vec3::Z } else { glam::Vec3::Y };
        let light = glam::Mat4::orthographic_rh(-45., 45., -45., 45., 1., 140.)
            * glam::Mat4::look_at_rh(sun, glam::Vec3::ZERO, up);
        self.shadow_projection = light;
        // Foliage can move independently of the cached forward mesh batch.
        if !self.foliage.is_empty() {
            r.shadow_map_key = None;
            r.spot_shadow.dirty = true;
            r.point_shadows.dirty = true;
        }
        r.underwater.prepare(&r.gpu.queue, render_camera)?;
        r.fog.prepare(
            &r.gpu.queue,
            render_camera,
            light,
            (r.sun_direction, r.sun_radiance),
            r.cascades.config.is_none(),
            r.shadow_bias,
        )?;
        if let Some(batch) = &mut r.mesh_buffers {
            batch.update_visibility(self.view_projection, light)?;
            batch.transparent_order.clear();
            batch.transparent_order.extend(
                batch
                    .draws
                    .iter()
                    .zip(&batch.camera_visible)
                    .enumerate()
                    .filter_map(|(index, (draw, visible))| (draw.transparent && *visible).then_some(index)),
            );
            sort_indices_far_to_near(&mut batch.transparent_order, camera.view, |index| {
                (batch.draws[index].bounds.0 + batch.draws[index].bounds.1) * 0.5
            });
        }
        if r.shadow_cull_key != Some(light) {
            r.shadow_boxes
                .try_reserve(r.box_instances.len().saturating_sub(r.shadow_boxes.len()))
                .map_err(|_| GpuError::Frame("shadow instance allocation failed"))?;
            r.shadow_boxes.clear();
            let visible = frustum_test(light);
            r.shadow_boxes.extend(
                r.box_instances
                    .iter()
                    .zip(&r.box_bounds)
                    .filter(|(_, bounds)| visible(**bounds))
                    .map(|(instance, _)| *instance),
            );
            r.shadow_count = r.shadow_boxes.len() as u32;
            if !r.shadow_boxes.is_empty() {
                r.gpu.queue.write_buffer(&r.shadow_instances, 0, bytemuck::cast_slice(&r.shadow_boxes));
            }
            r.shadow_cull_key = Some(light);
        }
        data[32..48].copy_from_slice(&light.to_cols_array());
        data[48..51].copy_from_slice(&r.sun_direction.to_array());
        data[51] = r.shadow_bias;
        data[63] = r.shadow_filter_radius as f32;
        data[52..55].copy_from_slice(&r.sun_radiance.to_array());
        data[55] = r.ambient_intensity;
        if let Some(point) = r.point_light {
            data[56..59].copy_from_slice(&point.position.to_array());
            data[59] = point.radius;
            data[60..63].copy_from_slice(&point.radiance.to_array());
        }
        if let Some(spot) = r.spot_light {
            data[64..67].copy_from_slice(&spot.position.to_array());
            data[67] = spot.range;
            data[68..71].copy_from_slice(&spot.direction.to_array());
            data[71] = spot.inner_angle.cos();
            data[72..75].copy_from_slice(&spot.radiance.to_array());
            data[75] = spot.outer_angle.cos();
        }
        if let Some(config) = r.cascades.config {
            let cascades =
                build_cascades_with_overlap(config, camera.view, camera.projection, r.sun_direction, r.cascades.blend)
                    .map_err(|_| GpuError::Frame("invalid cascade camera"))?;
            r.cascades.receiver.update(
                &r.gpu.queue,
                camera.view,
                &cascades,
                r.cascades.blend,
                r.shadow_bias,
                r.shadow_filter_radius,
            )?;
            let key_changed = !r.cascades.key.iter().copied().eq(cascades.iter().map(|c| c.light_view_projection));
            if key_changed {
                r.shadow_map_key = None;
                for (frame, cascade) in r.cascades.frames.iter().zip(&cascades) {
                    data[32..48].copy_from_slice(&cascade.light_view_projection.to_cols_array());
                    r.gpu.queue.write_buffer(frame, 0, bytemuck::cast_slice(&data));
                }
                r.cascades.key.clear();
                r.cascades.key.extend(cascades.iter().map(|c| c.light_view_projection));
            }
            if r.shadow_map_key.is_none() {
                for (layer, cascade) in cascades.iter().enumerate() {
                    let matrix = cascade.light_view_projection;
                    let is_visible = frustum_test(matrix);
                    r.cascades.scratch.clear();
                    r.cascades.scratch.extend(
                        r.box_instances
                            .iter()
                            .zip(&r.box_bounds)
                            .filter(|(_, bounds)| !r.cascades.culling || is_visible(**bounds))
                            .map(|(instance, _)| *instance),
                    );
                    r.cascades.box_counts[layer] = r.cascades.scratch.len() as u32;
                    if !r.cascades.scratch.is_empty() {
                        let offset = (layer * LIMIT * std::mem::size_of::<BoxInstance>()) as u64;
                        r.gpu.queue.write_buffer(&r.cascades.boxes, offset, bytemuck::cast_slice(&r.cascades.scratch));
                    }
                    let visible = &mut r.cascades.mesh_visible[layer];
                    visible.clear();
                    if let Some(batch) = &r.mesh_buffers {
                        visible.extend(batch.draws.iter().map(|draw| !r.cascades.culling || is_visible(draw.bounds)));
                    }
                }
            }
            data[32..48].copy_from_slice(&light.to_cols_array());
        }
        r.spot_shadow.prepare(&r.gpu, r.spot_light, &data, &r.box_instances, &r.box_bounds, r.mesh_buffers.as_ref())?;
        r.point_shadows.prepare(&r.gpu, &r.box_instances, &r.box_bounds, r.mesh_buffers.as_ref())?;
        r.gpu.queue.write_buffer(&r.camera, 0, bytemuck::cast_slice(&data));
        let mut encoder = r.gpu.device.create_command_encoder(&Default::default());
        if let Some(boxes) = &r.gpu_boxes {
            boxes
                .encode(&r.gpu.queue, &mut encoder, self.view_projection, r.box_instances.len() as u32)
                .map_err(|_| GpuError::Frame("GPU culling dispatch failed"))?;
        }
        if let Some(lod) = &r.box_lod {
            lod.encode(&r.gpu.queue, &mut encoder, camera, r.targets.size[1], r.box_instances.len() as u32)?;
        }
        self.encoder = Some(encoder);
        Ok(())
    }
    fn execute(&mut self, graph: &RenderGraph) -> Result<(), GpuError> {
        if self.encoded || !graph.is_forward() {
            return Err(GpuError::Frame("expected shadow, opaque, sprites, tonemap"));
        }
        let e = self.encoder.as_mut().ok_or(GpuError::Frame("frame not started"))?;
        let r = &mut self.renderer;
        if let Some(feedback) = &r.virtual_feedback {
            feedback.clear(e);
        }
        for stage in forward_schedule() {
            match stage {
                ForwardPass::Shadow => {
                    r.point_shadows.encode(
                        e,
                        &r.shadow,
                        &r.mesh_shadow,
                        r.mesh_buffers.as_ref(),
                        r.indexed_materials
                            .as_ref()
                            .map(|(_, _, depth, _)| depth)
                            .or_else(|| r.virtual_material.as_ref().map(|(_, _, depth, _)| depth)),
                        (&r.gpu, &self.foliage),
                    )?;
                    if r.spot_shadow.active && r.spot_shadow.pending {
                        r.foliage_shadow_bindings.clear();
                        r.foliage_shadow_bindings.extend(self.foliage.iter().map(|mesh| {
                            mesh.shadow_binding_for(
                                &r.gpu,
                                crate::instanced_mesh::ShadowBindingSlot::Spot,
                                r.spot_shadow.matrix,
                            )
                        }));
                        let mut pass = r.spot_shadow.atlas.begin_tile(e, ForwardSpotShadow::TILE)?;
                        pass.set_pipeline(&r.shadow);
                        pass.set_bind_group(0, &r.spot_shadow.box_binding, &[]);
                        if r.spot_shadow.count > 0 {
                            pass.set_vertex_buffer(0, r.spot_shadow.boxes.slice(..));
                            pass.draw(0..36, 0..r.spot_shadow.count);
                        }
                        if let Some(batch) = &r.mesh_buffers {
                            pass.set_pipeline(&r.mesh_shadow);
                            pass.set_bind_group(0, &r.spot_shadow.mesh_binding, &[]);
                            if let Some((_, _, depth, _)) = &r.indexed_materials {
                                pass.set_bind_group(3, depth, &[]);
                            }
                            if let Some((_, _, depth, _)) = &r.virtual_material {
                                pass.set_bind_group(3, depth, &[]);
                            }
                            pass.set_vertex_buffer(0, batch.vertices.slice(..));
                            pass.set_index_buffer(batch.indices.slice(..), IndexFormat::Uint32);
                            for (draw, visible) in batch.draws.iter().zip(&r.spot_shadow.visible) {
                                if *visible && !draw.transparent {
                                    let shadow = draw
                                        .shadow
                                        .as_ref()
                                        .ok_or(GpuError::Frame("opaque mesh draw has no shadow binding"))?;
                                    pass.set_bind_group(2, shadow, &[]);
                                    pass.draw_indexed(draw.indices.clone(), 0, draw.material_id..draw.material_id + 1);
                                }
                            }
                        }
                        for (mesh, binding) in self.foliage.iter().zip(&r.foliage_shadow_bindings) {
                            mesh.draw_shadow_with_binding(&mut pass, binding);
                        }
                    }
                    if r.shadow_map_key != Some(self.shadow_projection) {
                        if r.cascades.config.is_some() {
                            for layer in 0..r.cascades.frames.len() {
                                r.foliage_shadow_bindings.clear();
                                r.foliage_shadow_bindings.extend(self.foliage.iter().map(|mesh| {
                                    mesh.shadow_binding_for(
                                        &r.gpu,
                                        crate::instanced_mesh::ShadowBindingSlot::Cascade(layer),
                                        r.cascades.key[layer],
                                    )
                                }));
                                let mut pass = r
                                    .cascades
                                    .maps
                                    .begin_pass(e, layer)
                                    .ok_or(GpuError::Frame("invalid cascade layer"))?;
                                pass.set_pipeline(&r.shadow);
                                pass.set_bind_group(0, &r.cascades.shadow_bindings[layer], &[]);
                                let count = r.cascades.box_counts[layer];
                                if count > 0 {
                                    let stride = std::mem::size_of::<BoxInstance>() as u64;
                                    let start = layer as u64 * LIMIT as u64 * stride;
                                    pass.set_vertex_buffer(
                                        0,
                                        r.cascades.boxes.slice(start..start + u64::from(count) * stride),
                                    );
                                    pass.draw(0..36, 0..count);
                                }
                                if let Some(batch) = &r.mesh_buffers {
                                    pass.set_pipeline(&r.mesh_shadow);
                                    pass.set_bind_group(0, &r.cascades.mesh_bindings[layer], &[]);
                                    if let Some((_, _, depth, _)) = &r.indexed_materials {
                                        pass.set_bind_group(3, depth, &[]);
                                    }
                                    if let Some((_, _, depth, _)) = &r.virtual_material {
                                        pass.set_bind_group(3, depth, &[]);
                                    }
                                    pass.set_vertex_buffer(0, batch.vertices.slice(..));
                                    pass.set_index_buffer(batch.indices.slice(..), IndexFormat::Uint32);
                                    for (draw, visible) in batch.draws.iter().zip(&r.cascades.mesh_visible[layer]) {
                                        if !visible || draw.transparent {
                                            continue;
                                        }
                                        let shadow = draw
                                            .shadow
                                            .as_ref()
                                            .ok_or(GpuError::Frame("opaque mesh draw has no shadow binding"))?;
                                        pass.set_bind_group(2, shadow, &[]);
                                        pass.draw_indexed(
                                            draw.indices.clone(),
                                            0,
                                            draw.material_id..draw.material_id + 1,
                                        );
                                    }
                                }
                                for (mesh, binding) in self.foliage.iter().zip(&r.foliage_shadow_bindings) {
                                    mesh.draw_shadow_with_binding(&mut pass, binding);
                                }
                            }
                        } else {
                            r.foliage_shadow_bindings.clear();
                            r.foliage_shadow_bindings.extend(self.foliage.iter().map(|mesh| {
                                mesh.shadow_binding_for(
                                    &r.gpu,
                                    crate::instanced_mesh::ShadowBindingSlot::Sun,
                                    self.shadow_projection,
                                )
                            }));
                            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                                label: Some("shadow"),
                                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                                    view: &r.sun_depth,
                                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                                    stencil_ops: None,
                                }),
                                ..Default::default()
                            });
                            pass.set_pipeline(&r.shadow);
                            pass.set_bind_group(0, &r.shadow_camera, &[]);
                            pass.set_vertex_buffer(0, r.shadow_instances.slice(..));
                            pass.draw(0..36, 0..r.shadow_count);
                            if let Some(batch) = &r.mesh_buffers {
                                pass.set_pipeline(&r.mesh_shadow);
                                pass.set_bind_group(0, &r.mesh_shadow_camera, &[]);
                                if let Some((_, _, depth, _)) = &r.indexed_materials {
                                    pass.set_bind_group(3, depth, &[]);
                                }
                                if let Some((_, _, depth, _)) = &r.virtual_material {
                                    pass.set_bind_group(3, depth, &[]);
                                }
                                pass.set_vertex_buffer(0, batch.vertices.slice(..));
                                pass.set_index_buffer(batch.indices.slice(..), IndexFormat::Uint32);
                                for (draw, visible) in batch.draws.iter().zip(&batch.shadow_visible) {
                                    if !visible || draw.transparent {
                                        continue;
                                    }
                                    let shadow = draw
                                        .shadow
                                        .as_ref()
                                        .ok_or(GpuError::Frame("opaque mesh draw has no shadow binding"))?;
                                    pass.set_bind_group(2, shadow, &[]);
                                    pass.draw_indexed(draw.indices.clone(), 0, draw.material_id..draw.material_id + 1);
                                }
                            }
                            for (mesh, binding) in self.foliage.iter().zip(&r.foliage_shadow_bindings) {
                                mesh.draw_shadow_with_binding(&mut pass, binding);
                            }
                        }
                    }
                }
                ForwardPass::Opaque => {
                    r.foliage_shadow_bindings.clear();
                    if let (Some(occlusion), Some(boxes)) = (&r.box_occlusion, &r.gpu_boxes) {
                        // Build current-frame depth from boxes. Meshes remain unfiltered.
                        {
                            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                                label: Some("box occluder prepass"),
                                color_attachments: &[
                                    Some(color(&r.targets.hdr)),
                                    Some(color(&r.targets.surface)),
                                    Some(color(&r.targets.motion)),
                                ],
                                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                                    view: &r.targets.depth,
                                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                                    stencil_ops: None,
                                }),
                                ..Default::default()
                            });
                            pass.set_pipeline(&r.opaque);
                            pass.set_bind_group(0, &r.scene, &[]);
                            pass.set_bind_group(1, &r.sun_read, &[]);
                            pass.set_vertex_buffer(0, r.visible_instances.slice(..));
                            pass.draw_indirect(boxes.indirect(), 0);
                        }
                        occlusion.pyramid.encode(e);
                        occlusion.filter.encode(&r.gpu.queue, e, self.view_projection, 36);
                        boxes.gather(e, r.box_instances.len() as u32, &occlusion.gather);
                    }
                    let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                        label: Some("opaque"),
                        timestamp_writes: self.timestamps.map(|query_set| RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(0),
                            end_of_pass_write_index: None,
                        }),
                        color_attachments: &[
                            Some(color(&r.targets.hdr)),
                            Some(color(&r.targets.surface)),
                            Some(color(&r.targets.motion)),
                        ],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: &r.targets.depth,
                            depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(&r.opaque);
                    pass.set_bind_group(0, &r.scene, &[]);
                    pass.set_bind_group(1, &r.sun_read, &[]);
                    pass.set_vertex_buffer(0, r.visible_instances.slice(..));
                    if let Some(lod) = &r.box_lod {
                        pass.draw_indirect(lod.selector.indirect_args(), 0);
                        pass.set_pipeline(&lod.billboard);
                        pass.set_bind_group(0, &lod.scene, &[]);
                        pass.set_bind_group(1, &lod.sun, &[]);
                        pass.set_vertex_buffer(0, lod.far_instances.slice(..));
                        pass.draw_indirect(lod.selector.indirect_args(), 16);
                    } else if let Some(boxes) = &r.gpu_boxes {
                        let args =
                            r.box_occlusion.as_ref().map_or_else(|| boxes.indirect(), |o| o.filter.indirect_args());
                        pass.draw_indirect(args, 0);
                    } else {
                        pass.draw(0..36, 0..r.visible_count);
                    }
                    if let Some(batch) = &r.mesh_buffers {
                        pass.set_pipeline(&r.mesh);
                        pass.set_bind_group(0, &r.mesh_scene, &[]);
                        pass.set_bind_group(1, &r.mesh_sun, &[]);
                        if let Some((_, color, _, _)) = &r.indexed_materials {
                            pass.set_bind_group(3, color, &[]);
                        }
                        if let Some((_, color, _, _)) = &r.virtual_material {
                            pass.set_bind_group(3, color, &[]);
                        }
                        pass.set_vertex_buffer(0, batch.vertices.slice(..));
                        pass.set_vertex_buffer(1, batch.previous_positions.slice(..));
                        pass.set_index_buffer(batch.indices.slice(..), IndexFormat::Uint32);
                        for (draw, visible) in batch.draws.iter().zip(&batch.camera_visible) {
                            if !visible || draw.transparent {
                                continue;
                            }
                            let color =
                                draw.color.as_ref().ok_or(GpuError::Frame("opaque mesh draw has no color binding"))?;
                            pass.set_bind_group(2, color, &[]);
                            pass.draw_indexed(draw.indices.clone(), 0, draw.material_id..draw.material_id + 1);
                        }
                    }
                    for mesh in &self.foliage {
                        mesh.draw_geometry(&mut pass, &r.foliage_lighting);
                    }
                }
                ForwardPass::Sprites => {
                    r.sky.draw(e, &r.targets.hdr, &r.targets.depth);
                    r.clouds.draw(e, &r.targets.hdr);
                    if r.particle_count > 0 {
                        let mut attachment = color(&r.targets.hdr);
                        attachment.ops.load = LoadOp::Load;
                        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                            label: Some("sprites"),
                            color_attachments: &[Some(attachment)],
                            ..Default::default()
                        });
                        pass.set_pipeline(&r.sprites);
                        pass.set_bind_group(0, &r.sprite_camera, &[]);
                        pass.set_bind_group(1, &r.targets.depth_read, &[]);
                        pass.set_vertex_buffer(0, r.batch.slice(..));
                        pass.draw(0..6, 0..r.particle_count);
                    }
                }
                ForwardPass::Water => {
                    if let Some(batch) = &r.mesh_buffers {
                        if !batch.transparent_order.is_empty() {
                            let mut hdr = color(&r.targets.hdr);
                            hdr.ops.load = LoadOp::Load;
                            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                                label: Some("transparent mesh"),
                                color_attachments: &[Some(hdr)],
                                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                                    view: &r.targets.depth,
                                    depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }),
                                    stencil_ops: None,
                                }),
                                ..Default::default()
                            });
                            pass.set_pipeline(&r.transparent_mesh);
                            pass.set_bind_group(0, &r.transparent_mesh_scene, &[]);
                            pass.set_bind_group(1, &r.transparent_mesh_sun, &[]);
                            if let Some((_, _, _, color)) = &r.indexed_materials {
                                pass.set_bind_group(3, color, &[]);
                            }
                            if let Some((_, _, _, color)) = &r.virtual_material {
                                pass.set_bind_group(3, color, &[]);
                            }
                            pass.set_vertex_buffer(0, batch.vertices.slice(..));
                            pass.set_vertex_buffer(1, batch.previous_positions.slice(..));
                            pass.set_index_buffer(batch.indices.slice(..), IndexFormat::Uint32);
                            for &index in &batch.transparent_order {
                                let draw = &batch.draws[index];
                                let transparent_color = draw
                                    .transparent_color
                                    .as_ref()
                                    .ok_or(GpuError::Frame("transparent draw has no material binding"))?;
                                pass.set_bind_group(2, transparent_color, &[]);
                                pass.draw_indexed(draw.indices.clone(), 0, draw.material_id..draw.material_id + 1);
                            }
                        }
                    }
                    r.fog.draw(e, &r.targets.hdr);
                    if let Some(scene) = &r.water_scene {
                        e.copy_texture_to_texture(
                            r.targets.hdr_texture.as_image_copy(),
                            scene.as_image_copy(),
                            Extent3d { width: r.targets.size[0], height: r.targets.size[1], depth_or_array_layers: 1 },
                        );
                        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                            label: Some("transparent water"),
                            timestamp_writes: self.water_timestamps.map(|query_set| RenderPassTimestampWrites {
                                query_set,
                                beginning_of_pass_write_index: Some(2),
                                end_of_pass_write_index: Some(3),
                            }),
                            color_attachments: &[
                                Some(RenderPassColorAttachment {
                                    view: &r.targets.hdr,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                                }),
                                Some(RenderPassColorAttachment {
                                    view: &r.targets.motion,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                                }),
                            ],
                            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                                view: &r.targets.depth,
                                depth_ops: None,
                                stencil_ops: None,
                            }),
                            ..Default::default()
                        });
                        for water in r.water.values() {
                            water.renderer.draw_with_motion(&mut pass);
                        }
                        drop(pass);
                        for water in r.water.values() {
                            water.renderer.commit_motion(e);
                        }
                    }
                    r.underwater.draw(e, &r.targets.hdr);
                }
                ForwardPass::Tonemap => {
                    r.screen_reflections.encode(e, r.targets.size);
                    r.ambient_occlusion.encode(e, r.targets.size);
                    r.temporal_aa.encode(e, &r.targets.temporal, r.targets.size);
                    r.auto_exposure.encode(&r.gpu.queue, e, r.targets.size);
                    r.bloom.encode(e, r.targets.size);
                    let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                        label: Some("tonemap"),
                        timestamp_writes: self.timestamps.map(|query_set| RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(1),
                        }),
                        color_attachments: &[Some(color(self.output))],
                        ..Default::default()
                    });
                    pass.set_pipeline(&r.post);
                    pass.set_bind_group(0, &r.targets.resolve, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        if let Some(feedback) = &mut r.virtual_feedback {
            feedback.capture(e);
        }
        self.encoded = true;
        Ok(())
    }
    fn end_frame(&mut self) -> Result<(), GpuError> {
        if !self.encoded {
            return Err(GpuError::Frame("empty command list"));
        }
        let mut encoder = self.encoder.take().ok_or(GpuError::Frame("missing encoder"))?;
        // Advance GPU motion history only after the frame has consumed it.
        if let Some(batch) = &mut self.renderer.mesh_buffers {
            if batch.skin_pending {
                if let Some(target) = &batch.skin_target {
                    target.encode(&mut encoder);
                }
                batch.skin_pending = false;
            }
        }
        self.renderer.gpu.queue.submit([encoder.finish()]);
        if let Some(feedback) = &mut self.renderer.virtual_feedback {
            feedback.map();
        }
        self.renderer.temporal_aa.commit();
        if let Some(batch) = &mut self.renderer.mesh_buffers {
            if batch.motion_pending {
                batch.motion_ranges.sort_unstable_by_key(|r| r.start);
                let mut count = 0;
                for i in 0..batch.motion_ranges.len() {
                    let range = batch.motion_ranges[i].clone();
                    if count > 0 && range.start <= batch.motion_ranges[count - 1].end {
                        batch.motion_ranges[count - 1].end = batch.motion_ranges[count - 1].end.max(range.end);
                    } else {
                        batch.motion_ranges[count] = range;
                        count += 1;
                    }
                }
                batch.motion_ranges.truncate(count);
                for range in batch.motion_ranges.drain(..) {
                    self.renderer.gpu.queue.write_buffer(
                        &batch.previous_positions,
                        (range.start * std::mem::size_of::<[f32; 3]>()) as u64,
                        bytemuck::cast_slice(&batch.current_positions[range]),
                    );
                }
                batch.motion_pending = false;
            }
        }
        self.renderer.spot_shadow.pending = false;
        self.renderer.point_shadows.submitted();
        // Refresh local atlases once more if foliage disappears next frame.
        if !self.foliage.is_empty() {
            self.renderer.spot_shadow.dirty = true;
            self.renderer.point_shadows.dirty = true;
        }
        self.renderer.shadow_map_key = if self.foliage.is_empty() { Some(self.shadow_projection) } else { None };
        self.encoded = false;
        Ok(())
    }
}

#[cfg(test)]
mod frustum_tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn skin_transfer_buffer_is_admitted_before_linking() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let vertices = [
            MeshVertex { position: [0., 0., 0.], normal: [0., 1., 0.], ..MeshVertex::zeroed() },
            MeshVertex { position: [1., 0., 0.], normal: [0., 1., 0.], ..MeshVertex::zeroed() },
            MeshVertex { position: [0., 0., 1.], normal: [0., 1., 0.], ..MeshVertex::zeroed() },
        ];
        renderer.upload_mesh(&vertices, &[0, 1, 2]).unwrap();
        let skin_vertex = crate::skinning::SkinVertex {
            position: [0., 0., 0., 1.],
            normal: [0., 1., 0., 0.],
            joints: [0; 4],
            weights: [1., 0., 0., 0.],
        };
        let skin = crate::skinning::GpuSkinning::new(&renderer.gpu, &[skin_vertex], &[glam::Mat4::IDENTITY]).unwrap();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 3)).unwrap();
        assert!(renderer.update_skinned_mesh(&skin, (glam::Vec3::ZERO, glam::Vec3::ONE)).is_err());
        assert!(renderer.mesh_buffers.as_ref().unwrap().skin_target.is_none());
        assert_eq!(renderer.tracked_gpu_memory_bytes().unwrap(), current);
    }

    #[test]
    fn screen_attachment_budget_checks_resize_dimensions() {
        let full = AttachmentEffects {
            bloom: true,
            clouds: false,
            ambient_occlusion: true,
            reflections: true,
            temporal: true,
            water_refraction: false,
        };
        assert_eq!(attachment_bytes(1920, 1080, full), Some(124_416_024));
        assert!(ForwardRenderer::check_attachment_budget(1920, 1080, Some(124_416_024), full).is_ok());
        assert!(ForwardRenderer::check_attachment_budget(1920, 1080, Some(124_416_023), full).is_err());
        assert!(ForwardRenderer::check_attachment_budget(u32::MAX, u32::MAX, None, full).is_err());
        let water = AttachmentEffects { water_refraction: true, ..AttachmentEffects::default() };
        assert_eq!(attachment_memory(128, 128, water).unwrap().water_refraction, 131_072);
    }

    #[test]
    fn renderer_payload_budget_replacement_math_is_checked() {
        assert_eq!(replace_payload_total(1_000, 200, 400), Some(1_200));
        assert_eq!(replace_payload_total(1_000, 1_000, 0), Some(0));
        assert_eq!(replace_payload_total(100, 101, 1), None);
        assert_eq!(replace_payload_total(u64::MAX - 8, 0, 9), None);
    }

    #[test]
    fn external_payload_budget_combines_renderer_and_cache_bytes() {
        assert!(check_external_payload_budget(Some(100), 70, 30).is_ok());
        assert!(check_external_payload_budget(Some(100), 70, 31).is_err());
        assert!(check_external_payload_budget(Some(u64::MAX), u64::MAX, 1).is_err());
        assert!(check_external_payload_budget(None, u64::MAX, u64::MAX).is_ok());
    }

    #[test]
    fn foliage_admission_combines_renderer_stream_cache_and_frame_assets() {
        assert!(check_foliage_payload_budget(Some(100), 60, 25, 15).is_ok());
        assert!(check_foliage_payload_budget(Some(100), 60, 25, 16).is_err());
        assert!(check_foliage_payload_budget(Some(u64::MAX), 0, u64::MAX, 1).is_err());
        assert!(check_foliage_payload_budget(None, u64::MAX, u64::MAX, u64::MAX).is_ok());
    }

    #[test]
    fn shadow_payload_estimates_match_resource_layouts() {
        let box_bytes = std::mem::size_of::<BoxInstance>() as u64;
        assert_eq!(point_shadow_payload_bytes(None, 0).unwrap(), 16 + 124 * 4 + box_bytes);
        let point = PointShadowConfig::default();
        assert_eq!(
            point_shadow_payload_bytes(Some(point), 2).unwrap(),
            u64::from(point.atlas_size).pow(2) * 4 + 2 * 124 * 4 + 12 * 448 + box_bytes
        );
        assert_eq!(cascade_payload_bytes(None).unwrap(), 16 + LIMIT as u64 * box_bytes + 352 + 64);
        let cascades =
            CascadeConfig { near: 0.1, far: 100., count: 3, resolution: 512, split_lambda: 0.5, caster_padding: 5. };
        assert_eq!(
            cascade_payload_bytes(Some(cascades)).unwrap(),
            3 * 512 * 512 * 4 + 3 * LIMIT as u64 * box_bytes + 352 + 3 * (64 + 448)
        );
    }

    #[test]
    fn sky_panorama_payload_estimate_checks_dimensions() {
        assert_eq!(sky_panorama_payload_bytes([2, 2]).unwrap(), 40);
        assert!(sky_panorama_payload_bytes([u32::MAX, u32::MAX]).is_err());
        assert_eq!(sky_atmosphere_payload_bytes(1).unwrap(), 65_536);
        assert_eq!(sky_atmosphere_payload_bytes(48).unwrap(), 3_145_728);
        assert!(sky_atmosphere_payload_bytes(u32::MAX).is_err());
    }

    #[test]
    fn clustered_light_payload_estimate_matches_buffer_layout() {
        let config = gv_render::light_clusters::ClusterConfig {
            width: 32,
            height: 32,
            tile_size: 16,
            depth_slices: 8,
            near: 0.1,
            far: 100.,
            max_links: 256,
        };
        let grid =
            gv_render::light_clusters::LightClusters::build(config, glam::Mat4::IDENTITY, glam::Mat4::IDENTITY, &[])
                .unwrap();
        assert_eq!(
            clustered_light_payload_bytes(Some(config), 3).unwrap(),
            96 + grid.offsets.len() as u64 * 4 + 256 * 4 + 3 * 32
        );
        assert_eq!(clustered_light_payload_bytes(None, 0).unwrap(), 96 + 2 * 4 + 4 + 32);
    }

    #[test]
    fn gpu_culling_payload_estimate_matches_buffer_layout() {
        assert_eq!(
            gpu_culling_payload_bytes(2).unwrap(),
            2 * (std::mem::size_of::<BoxInstance>() as u64 + 32 + 4) + 96
        );
        assert!(gpu_culling_payload_bytes(usize::MAX).is_err());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_cascade_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        assert_eq!(
            cascade_payload_bytes(None).unwrap(),
            renderer.cascades.maps.allocated_bytes() + renderer.cascades.buffer_bytes()
        );
        let previous = renderer.shadow_texture_bytes().saturating_add(renderer.shadow_buffer_bytes());
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        let config =
            CascadeConfig { near: 0.1, far: 100., count: 4, resolution: 1024, split_lambda: 0.5, caster_padding: 5. };
        assert!(renderer.set_cascaded_shadows(Some(config), 0.1).is_err());
        assert_eq!(renderer.cascades.config, None);
        assert_eq!(renderer.shadow_texture_bytes().saturating_add(renderer.shadow_buffer_bytes()), previous);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_point_shadow_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let config = gv_render::light_clusters::ClusterConfig {
            width: 32,
            height: 32,
            tile_size: 16,
            depth_slices: 8,
            near: 0.1,
            far: 100.,
            max_links: 256,
        };
        let light = PointLight { position: Vec3::new(0., 2., 0.), radius: 8., radiance: Vec3::ONE };
        renderer.set_clustered_lights(Some(config), vec![light]).unwrap();
        let previous = renderer.shadow_texture_bytes().saturating_add(renderer.shadow_buffer_bytes());
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        assert!(renderer.set_point_shadows(Some(PointShadowConfig::default()), &[0]).is_err());
        assert_eq!(renderer.point_shadows.config, None);
        assert!(renderer.point_shadows.indices.is_empty());
        assert_eq!(renderer.shadow_texture_bytes().saturating_add(renderer.shadow_buffer_bytes()), previous);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_sky_panorama_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let previous = renderer.sky_texture_bytes();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        let pixels = vec![[0.25; 4]; 16 * 8];
        assert!(renderer.set_sky_panorama([16, 8], &pixels).is_err());
        assert_eq!(renderer.sky_texture_bytes(), previous);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_atmosphere_growth_before_bake_or_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let previous = renderer.sky_texture_bytes();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        let atmosphere = gv_render::atmosphere::Atmosphere::default();
        assert!(renderer.set_atmosphere(Some((atmosphere, 100., Vec3::Y.as_dvec3()))).is_err());
        assert!(renderer.set_atmosphere_cycle(atmosphere, 100., 0., 0., 48).is_err());
        assert_eq!(renderer.sky_texture_bytes(), previous);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_indexed_material_replacement_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let previous = renderer.indexed_material_storage_bytes();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        let table = MaterialTable::new(&renderer.gpu.device, 128, 128, 128, 4).unwrap();
        assert!(renderer.set_indexed_materials(Some(table)).is_err());
        assert_eq!(renderer.indexed_material_storage_bytes(), previous);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_scheduled_foliage_growth() {
        use crate::instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance};
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let vertices = [[-0.5, -0.5, 0.], [0.5, -0.5, 0.], [0., 0.5, 0.]].map(|position| InstanceVertex {
            position,
            normal: [0., 0., 1.],
            color: [1.; 4],
            uv: [0.5, 0.5],
        });
        let mut mesh = InstancedMesh::new(&renderer.gpu, &vertices, &[0, 1, 2], 1, HDR, DEPTH).unwrap();
        mesh.upload(&renderer.gpu.queue, &[MeshInstance { position: [0.; 3], scale: 1., rotation: [0., 0., 0., 1.] }])
            .unwrap();
        let output = renderer.gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 32, height: 32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        let mut frame = renderer.frame(&view);
        assert!(frame.set_foliage([&mesh]).is_err());
        assert!(frame.foliage.is_empty());
        assert_eq!(frame.tracked_gpu_memory_bytes().unwrap(), current);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_clustered_light_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let previous = renderer.clustered_light_memory_bytes().0;
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        let config = gv_render::light_clusters::ClusterConfig {
            width: 32,
            height: 32,
            tile_size: 16,
            depth_slices: 8,
            near: 0.1,
            far: 100.,
            max_links: 256,
        };
        let light = PointLight { position: Vec3::new(0., 2., 0.), radius: 8., radiance: Vec3::ONE };
        assert!(renderer.set_clustered_lights(Some(config), vec![light]).is_err());
        assert_eq!(renderer.clustered_lights.config(), None);
        assert_eq!(renderer.clustered_lights.lights().len(), 0);
        assert_eq!(renderer.clustered_light_memory_bytes().0, previous);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_gpu_culling_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 1)).unwrap();
        assert!(renderer.set_gpu_culling(true).is_err());
        assert!(renderer.gpu_boxes.is_none());
        assert_eq!(renderer.tracked_gpu_memory_bytes().unwrap(), current);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn resize_preserves_targets_on_same_size_or_budget_failure() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let original = renderer.targets.hdr_texture.clone();
        renderer.set_attachment_budget(Some(attachment_bytes(64, 64, AttachmentEffects::default()).unwrap())).unwrap();
        renderer.resize(64, 64).unwrap();
        assert_eq!(renderer.targets.hdr_texture, original);
        assert!(renderer.resize(128, 128).is_err());
        assert_eq!(renderer.targets.hdr_texture, original);
        assert_eq!(renderer.targets.size, [64, 64]);
        renderer.set_attachment_budget(None).unwrap();
        renderer.resize(128, 128).unwrap();
        assert_ne!(renderer.targets.hdr_texture, original);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_screen_growth_and_preserves_targets() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        let original = renderer.targets.hdr_texture.clone();
        assert!(renderer.set_tracked_gpu_payload_budget(Some(current - 1)).is_err());
        assert_eq!(renderer.tracked_gpu_payload_budget(), None);
        renderer.set_tracked_gpu_payload_budget(Some(current + 16)).unwrap();
        renderer.set_external_gpu_payload_bytes(16).unwrap();
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(0));
        assert!(renderer.set_external_gpu_payload_bytes(17).is_err());
        assert!(renderer.resize(128, 128).is_err());
        assert!(renderer.set_bloom(Some(BloomConfig::default())).is_err());
        assert_eq!(renderer.targets.hdr_texture, original);
        assert_eq!(renderer.targets.size, [64, 64]);
        renderer.set_external_gpu_payload_bytes(0).unwrap();
        renderer.set_tracked_gpu_payload_budget(None).unwrap();
        renderer.resize(128, 128).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_environment_replacement_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let previous_environment = renderer.environment_memory_bytes();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 128)).unwrap();
        let bake = gv_render::environment::EnvironmentBake::from_fn(
            gv_render::environment::EnvironmentConfig { face_size: 32, brdf_size: 16, samples: 32 },
            |_| Vec3::ONE,
        )
        .unwrap();
        assert!(renderer.set_environment(Some(&bake), 1.).is_err());
        assert_eq!(renderer.environment_memory_bytes(), previous_environment);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(128));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_reflection_probe_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let bake = gv_render::environment::EnvironmentBake::from_fn(
            gv_render::environment::EnvironmentConfig { face_size: 32, brdf_size: 16, samples: 32 },
            |_| Vec3::ONE,
        )
        .unwrap();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 128)).unwrap();
        let previous_environment = renderer.environment_memory_bytes();
        let probe = crate::ReflectionProbe {
            volume: gv_render::reflection_probes::ReflectionVolume {
                min: Vec3::splat(-1.),
                max: Vec3::splat(1.),
                capture: Vec3::ZERO,
                blend_distance: 0.1,
            },
            bake: &bake,
            intensity: 1.,
        };
        assert!(renderer.set_reflection_probes(&[probe]).is_err());
        assert_eq!(renderer.environment_memory_bytes(), previous_environment);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(128));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tracked_renderer_budget_rejects_virtual_material_growth_before_publish() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let current = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(current + 128)).unwrap();
        let root = vec![255; 32 * 32 * 4];
        let virtual_texture = crate::virtual_texture::VirtualTexture::new(&renderer.gpu, 4, 8, 32, &root).unwrap();
        assert!(renderer.set_virtual_material(Some(virtual_texture)).is_err());
        assert_eq!(renderer.virtual_material_memory_bytes(), 0);
        assert_eq!(renderer.tracked_gpu_payload_budget_remaining().unwrap(), Some(128));
    }

    #[test]
    fn mesh_index_validation_handles_reuse_and_shrinking() {
        let old = vec![3; 600];
        assert!(valid_mesh_indices(&old, 4, Some((&old, 4))));
        assert!(!valid_mesh_indices(&old, 3, Some((&old, 4))));
        let mut changed = old.clone();
        changed[513] = 4;
        assert!(!valid_mesh_indices(&changed, 4, Some((&old, 4))));
        assert!(valid_mesh_indices(&changed, 5, Some((&old, 4))));
        changed.push(5);
        assert!(!valid_mesh_indices(&changed, 5, Some((&old, 4))));
        assert!(valid_mesh_indices(&old[..300], 4, Some((&old, 4))));
    }

    #[test]
    fn transparent_mesh_sort_is_far_to_near_with_stable_ties() {
        let centers = [Vec3::new(8., 0., -3.), Vec3::new(1., 0., -8.), Vec3::new(-9., 0., -8.)];
        let mut order = vec![0, 1, 2];
        sort_indices_far_to_near(&mut order, Mat4::IDENTITY, |index| centers[index]);
        assert_eq!(order, [1, 2, 0]);
    }

    #[test]
    fn common_index_prefix_matches_scalar_at_block_boundaries() {
        let original: Vec<u32> = (0..1025).collect();
        for length in [0, 1, 255, 256, 257, 512, 1025] {
            for change in [0, 254, 255, 256, 511, 512, 1024] {
                let mut changed = original[..length].to_vec();
                if let Some(index) = changed.get_mut(change) {
                    *index += 1;
                }
                let expected = original.iter().zip(&changed).take_while(|(a, b)| a == b).count();
                assert_eq!(common_index_prefix(&changed, &original), expected);
                assert_eq!(common_index_prefix(&original, &changed), expected);
            }
        }
    }
    use glam::{Mat4, Vec3};

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn screen_lod_tracks_resize_and_preserves_configuration() {
        use std::time::Duration;
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., -5.],
                half_size: [0.1; 3],
                material: [1.; 4],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        renderer.set_gpu_culling(true).unwrap();
        renderer.set_gpu_lod_screen_space(Some((3., 7.))).unwrap();
        renderer.set_gpu_lod_crossfade(true).unwrap();
        renderer.set_gpu_lod_screen_space(Some((3.1, 7.1))).unwrap();
        assert!(renderer.box_lod.as_ref().unwrap().crossfade);
        renderer.set_gpu_lod_crossfade(false).unwrap();
        for (size, expected_near) in [(64, 0), (256, 1), (128, 1), (64, 0), (128, 0)] {
            renderer.resize(size, size).unwrap();
            let output = renderer.gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = output.create_view(&Default::default());
            let mut frame = renderer.frame(&view);
            frame
                .begin_frame(Camera {
                    view: Mat4::IDENTITY,
                    projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
                    position: Vec3::ZERO,
                })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let gpu = &renderer.gpu;
            let args = renderer.box_lod.as_ref().unwrap().selector.indirect_args();
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 32,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(args, 0, &read, 0, 32);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let near_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            drop(bytes);
            read.unmap();
            assert_eq!(near_count, expected_near, "viewport height {size}");
        }
    }

    #[test]
    fn billboard_bounds_enclose_rotated_quad_corners() {
        let box_instance = BoxInstance {
            center: [1., 2., 3.],
            half_size: [0.1, 0.5, 0.8],
            material: [1.; 4],
            rotation: glam::Quat::from_rotation_y(0.7).to_array(),
        };
        let (lo, hi) = billboard_bounds(&box_instance);
        let center = Vec3::from_array(box_instance.center);
        let radius = Vec3::from_array(box_instance.half_size).length();
        for angle in [0., 0.3, 0.8, 1.57, 2.4] {
            let rotation = glam::Quat::from_euler(glam::EulerRot::YXZ, angle, angle * 0.7, angle * 1.3);
            for x in [-1., 1.] {
                for y in [-1., 1.] {
                    let corner = center + (rotation * Vec3::X * x + rotation * Vec3::Y * y) * radius;
                    assert!(corner.cmpge(lo - Vec3::splat(1e-5)).all());
                    assert!(corner.cmple(hi + Vec3::splat(1e-5)).all());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn billboard_survives_frustum_edge_and_bounds_restore() {
        use std::time::Duration;
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let mut instance = BoxInstance {
            center: [1.5, 0., 0.5],
            half_size: [0.1, 0.5, 0.5],
            material: [0.5, 0.7, 0.9, 0.],
            rotation: [0., 0., 0., 1.],
        };
        renderer.upload(&[instance]).unwrap();
        renderer.set_gpu_culling(true).unwrap();
        let output = renderer.gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let pixel = |renderer: &mut ForwardRenderer| {
            let mut frame = renderer.frame(&view);
            frame
                .begin_frame(Camera {
                    view: Mat4::IDENTITY,
                    projection: Mat4::IDENTITY,
                    position: Vec3::new(0., 0., 3.),
                })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let gpu = &renderer.gpu;
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 512,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                renderer.targets.motion_texture.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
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
            let alpha = 32 * 512 + 60 * 8 + 6;
            let value = u16::from_le_bytes(bytes[alpha..alpha + 2].try_into().unwrap());
            drop(bytes);
            read.unmap();
            value
        };
        assert_eq!(pixel(&mut renderer), 0, "full box is outside the frustum");
        renderer.set_gpu_lod(Some((0., 0.1))).unwrap();
        assert_eq!(pixel(&mut renderer), 0x3c00, "billboard corner must remain visible");
        instance.center[0] = 1.6;
        renderer.update_boxes_preserving_lod(&[instance]).unwrap();
        assert_eq!(pixel(&mut renderer), 0x3c00, "updated bounds must include the billboard");
        renderer.set_gpu_lod(None).unwrap();
        assert_eq!(pixel(&mut renderer), 0, "disabling LOD restores full box bounds");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn box_crossfade_covers_pixels_from_both_levels() {
        use std::time::Duration;
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., 0.5],
                half_size: [0.4, 0.4, 0.1],
                material: [0.7, 0.3, 0.1, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        renderer.set_gpu_culling(true).unwrap();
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
        let capture = |renderer: &mut ForwardRenderer, camera_z: f32| {
            let mut frame = renderer.frame(&view);
            frame
                .begin_frame(Camera {
                    view: Mat4::IDENTITY,
                    projection: Mat4::IDENTITY,
                    position: Vec3::new(0., 0., camera_z),
                })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let gpu = &renderer.gpu;
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 256,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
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
            let pixels = read.slice(..).get_mapped_range().unwrap().to_vec();
            read.unmap();
            pixels
        };
        let mut previous_fraction = 0.;
        for (step, distance) in [1.9, 2.4, 2.8, 3.2, 3.7].into_iter().enumerate() {
            let camera_z = 0.5 + distance;
            renderer.set_gpu_lod(Some((10., 20.))).unwrap();
            let near = capture(&mut renderer, camera_z);
            renderer.set_gpu_lod(Some((0., 0.1))).unwrap();
            let far = capture(&mut renderer, camera_z);
            renderer.set_gpu_lod(Some((2., 3.6))).unwrap();
            renderer.set_gpu_lod_crossfade(true).unwrap();
            renderer.set_gpu_lod(Some((2., 3.6))).unwrap();
            assert!(renderer.box_lod.as_ref().unwrap().crossfade, "unchanged thresholds must retain crossfade");
            let fade = capture(&mut renderer, camera_z);
            let mut from_near = 0;
            let mut from_far = 0;
            for y in 26..38 {
                for x in 26..38 {
                    let i = y * 256 + x * 4;
                    let close =
                        |a: &[u8], b: &[u8]| a[i..i + 3].iter().zip(&b[i..i + 3]).all(|(a, b)| a.abs_diff(*b) <= 1);
                    if close(&near, &far) {
                        assert!(close(&fade, &near), "crossfade left a hole at {x},{y}");
                        continue;
                    }
                    if close(&fade, &near) {
                        from_near += 1;
                    } else if close(&fade, &far) {
                        from_far += 1;
                    } else {
                        panic!("crossfade pixel {x},{y} matches neither level");
                    }
                }
            }
            assert!(from_near + from_far > 20, "reference levels must be distinguishable");
            let fraction = from_far as f32 / (from_near + from_far) as f32;
            if step == 0 {
                assert_eq!(from_far, 0);
            }
            if step == 4 {
                assert_eq!(from_near, 0);
            }
            assert!(fraction >= previous_fraction, "far coverage decreased at distance {distance}");
            previous_fraction = fraction;
        }
        // Projected-size mode uses the same complementary pixel masks.
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., 0.8],
                half_size: [0.4, 0.4, 0.1],
                material: [0.7, 0.3, 0.1, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        renderer.set_gpu_lod(Some((10., 20.))).unwrap();
        let near = capture(&mut renderer, 3.3);
        renderer.set_gpu_lod(Some((0., 0.1))).unwrap();
        let far = capture(&mut renderer, 3.3);
        renderer.set_gpu_lod_screen_space(Some((10., 30.))).unwrap();
        renderer.set_gpu_lod_crossfade(true).unwrap();
        let fade = capture(&mut renderer, 3.3);
        let mut counts = [0; 2];
        for y in 26..38 {
            for x in 26..38 {
                let i = y * 256 + x * 4;
                let close = |a: &[u8], b: &[u8]| a[i..i + 3].iter().zip(&b[i..i + 3]).all(|(a, b)| a.abs_diff(*b) <= 1);
                if close(&near, &far) {
                    continue;
                }
                if close(&fade, &near) {
                    counts[0] += 1;
                } else if close(&fade, &far) {
                    counts[1] += 1;
                } else {
                    panic!("screen-space fade pixel matches neither level");
                }
            }
        }
        assert!(counts.iter().all(|&count| count > 10), "screen-space fade must use both levels");
        renderer.reload_scene(include_str!("scene.wgsl")).unwrap();
        assert!(renderer.box_lod.as_ref().unwrap().screen_space);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn moving_boxes_can_preserve_lod_history() {
        use std::time::Duration;
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let mut instance =
            BoxInstance { center: [0., 0., 0.5], half_size: [0.01; 3], material: [1.; 4], rotation: [0., 0., 0., 1.] };
        renderer.upload(&[instance]).unwrap();
        renderer.set_gpu_culling(true).unwrap();
        renderer.set_gpu_lod(Some((0.2, 0.6))).unwrap();
        let select = |renderer: &ForwardRenderer, camera: Vec3| {
            let gpu = &renderer.gpu;
            let lod = &renderer.box_lod.as_ref().unwrap().selector;
            let culler = renderer.gpu_boxes.as_ref().unwrap().culler();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            culler.dispatch(&gpu.queue, &mut encoder, Mat4::IDENTITY, 1, 1).unwrap();
            assert!(lod.encode(&gpu.queue, &mut encoder, camera, 0.2, 0.6, [36, 6]));
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 32,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(lod.indirect_args(), 0, &read, 0, 32);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let near = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            drop(bytes);
            read.unmap();
            near
        };
        assert_eq!(select(&renderer, Vec3::new(0.8, 0., 0.5)), 0);
        instance.center[0] = 0.01;
        renderer.update_boxes_preserving_lod(&[instance]).unwrap();
        assert_eq!(select(&renderer, Vec3::new(0.4, 0., 0.5)), 0);
        assert!(renderer.update_boxes_preserving_lod(&[]).is_err());
        instance.center[0] = 0.02;
        renderer.upload(&[instance]).unwrap();
        assert_eq!(select(&renderer, Vec3::new(0.4, 0., 0.5)), 1);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn foliage_receives_directional_shadows() {
        use crate::instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance};
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let vertices = [[-0.7, -0.7, 0.5], [0.7, -0.7, 0.5], [0., 0.7, 0.5]].map(|position| InstanceVertex {
            position,
            normal: [0., 0., 1.],
            color: [1.; 4],
            uv: [position[0] * 0.5 + 0.5, position[1] * 0.5 + 0.5],
        });
        let mut mesh = InstancedMesh::new(&gpu, &vertices, &[0, 1, 2], 1, HDR, DEPTH).unwrap();
        mesh.upload(&gpu.queue, &[MeshInstance { position: [0.; 3], scale: 1., rotation: [0., 0., 0., 1.] }]).unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        renderer.set_sun_light(Vec3::Z, Vec3::splat(3.)).unwrap();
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
        let capture = |mesh: &InstancedMesh, renderer: &mut ForwardRenderer, camera: Camera| {
            let mut frame = renderer.frame(&view);
            frame.set_foliage([mesh]).unwrap();
            frame.begin_frame(camera).unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let gpu = &renderer.gpu;
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 256,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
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
            let value = read.slice(..).get_mapped_range().unwrap()[32 * 256 + 32 * 4];
            read.unmap();
            value
        };
        let camera = Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::Z * 3. };
        let lit = capture(&mesh, &mut renderer, camera);
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., 2.],
                half_size: [0.4, 0.4, 0.1],
                material: [1.; 4],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let shadow = capture(&mesh, &mut renderer, camera);
        assert!(shadow.saturating_add(10) < lit, "foliage shadow={shadow} lit={lit}");
        renderer.upload(&[]).unwrap();
        assert_eq!(capture(&mesh, &mut renderer, camera), lit);
        renderer.set_sun_light(Vec3::Z, Vec3::ZERO).unwrap();
        let unlit = capture(&mesh, &mut renderer, camera);
        renderer
            .set_point_light(Some(PointLight { position: Vec3::Z * 2., radius: 4., radiance: Vec3::splat(5.) }))
            .unwrap();
        let point_lit = capture(&mesh, &mut renderer, camera);
        assert!(point_lit > unlit.saturating_add(10), "point-lit foliage={point_lit} unlit={unlit}");
        renderer.set_point_light(None).unwrap();
        renderer
            .set_spot_light(Some(SpotLight {
                position: Vec3::Z * 2.,
                direction: -Vec3::Z,
                radiance: Vec3::splat(5.),
                range: 4.,
                inner_angle: 0.3,
                outer_angle: 0.6,
            }))
            .unwrap();
        let spot_lit = capture(&mesh, &mut renderer, camera);
        assert!(spot_lit > unlit.saturating_add(10), "spot-lit foliage={spot_lit} unlit={unlit}");
        renderer.set_spot_shadows(Some(SpotShadowConfig::default())).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., 1.35],
                half_size: [0.4, 0.4, 0.1],
                material: [1.; 4],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let spot_shadow = capture(&mesh, &mut renderer, camera);
        assert!(spot_shadow.saturating_add(10) < spot_lit, "spot shadow={spot_shadow} lit={spot_lit}");
        renderer.upload(&[]).unwrap();
        assert_eq!(capture(&mesh, &mut renderer, camera), spot_lit);
        renderer.set_spot_shadows(None).unwrap();
        renderer.set_spot_light(None).unwrap();
        let cluster_camera = Camera {
            view: Mat4::look_at_rh(Vec3::Z * 3., Vec3::ZERO, Vec3::Y),
            projection: Mat4::orthographic_rh(-1., 1., -1., 1., 0.1, 10.),
            position: Vec3::Z * 3.,
        };
        let cluster_unlit = capture(&mesh, &mut renderer, cluster_camera);
        let config = gv_render::light_clusters::ClusterConfig {
            width: 64,
            height: 64,
            tile_size: 16,
            depth_slices: 8,
            near: 0.1,
            far: 10.,
            max_links: 1024,
        };
        renderer
            .set_clustered_lights(
                Some(config),
                vec![PointLight { position: Vec3::Z * 4., radius: 8., radiance: Vec3::splat(20.) }],
            )
            .unwrap();
        let cluster_lit = capture(&mesh, &mut renderer, cluster_camera);
        assert!(cluster_lit > cluster_unlit.saturating_add(10), "cluster lit={cluster_lit} unlit={cluster_unlit}");
        renderer.set_point_shadows(Some(PointShadowConfig::default()), &[0]).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., 3.5],
                half_size: [0.4, 0.4, 0.1],
                material: [1.; 4],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let cluster_shadow = capture(&mesh, &mut renderer, cluster_camera);
        assert!(cluster_shadow.saturating_add(10) < cluster_lit, "cluster shadow={cluster_shadow} lit={cluster_lit}");
        renderer.upload(&[]).unwrap();
        assert_eq!(capture(&mesh, &mut renderer, cluster_camera), cluster_lit);
        renderer.set_clustered_lights(None, vec![]).unwrap();
        renderer.set_ambient_intensity(1.).unwrap();
        let bake = gv_render::environment::EnvironmentBake::from_fn(
            gv_render::environment::EnvironmentConfig { face_size: 8, brdf_size: 16, samples: 128 },
            |_| Vec3::splat(0.4),
        )
        .unwrap();
        renderer.set_environment(Some(&bake), 0.).unwrap();
        let env_dark = capture(&mesh, &mut renderer, camera);
        renderer.set_environment(Some(&bake), 1.).unwrap();
        let env_lit = capture(&mesh, &mut renderer, camera);
        assert!(env_lit > env_dark.saturating_add(10), "environment={env_lit} dark={env_dark}");
        renderer.set_environment(Some(&bake), 0.).unwrap();
        let volume = gv_render::reflection_probes::ReflectionVolume {
            min: Vec3::splat(-2.),
            max: Vec3::splat(2.),
            capture: Vec3::ZERO,
            blend_distance: 0.25,
        };
        renderer.set_reflection_probes(&[crate::ReflectionProbe { volume, bake: &bake, intensity: 1. }]).unwrap();
        let probe_lit = capture(&mesh, &mut renderer, camera);
        assert!(probe_lit > env_dark.saturating_add(10), "probe={probe_lit} dark={env_dark}");
        renderer.set_reflection_probes(&[]).unwrap();
        assert_eq!(capture(&mesh, &mut renderer, camera), env_dark);
        renderer.set_environment(None, 1.).unwrap();
        renderer.set_sun_light(Vec3::Z, Vec3::splat(3.)).unwrap();
        let default_material = capture(&mesh, &mut renderer, camera);
        mesh.set_pbr_maps(&renderer.gpu, 1, 1, &[255, 128, 128, 255], &[255, 230, 0, 255]).unwrap();
        let mapped_normal = capture(&mesh, &mut renderer, camera);
        assert!(
            mapped_normal.saturating_add(10) < default_material,
            "normal map must redirect lighting mapped={mapped_normal} default={default_material}"
        );
        assert!(mesh.set_pbr_maps(&renderer.gpu, 1, 1, &[0], &[0]).is_err());
        mesh.clear_pbr_maps(&renderer.gpu.queue);
        assert_eq!(capture(&mesh, &mut renderer, camera), default_material);
        mesh.set_pbr_maps(&renderer.gpu, 1, 1, &[128, 128, 255, 255], &[0, 100, 255, 255]).unwrap();
        let metallic = capture(&mesh, &mut renderer, camera);
        assert_ne!(metallic, default_material, "metallic and roughness maps must affect shading");
        mesh.clear_pbr_maps(&renderer.gpu.queue);
        renderer.set_sun_light(Vec3::new(0.5, 0., 1.), Vec3::splat(3.)).unwrap();
        renderer
            .set_cascaded_shadows(
                Some(CascadeConfig {
                    near: 0.1,
                    far: 10.,
                    count: 2,
                    resolution: 256,
                    split_lambda: 0.5,
                    caster_padding: 10.,
                }),
                0.2,
            )
            .unwrap();
        let camera = Camera {
            view: Mat4::look_at_rh(Vec3::Z * 3., Vec3::ZERO, Vec3::Y),
            projection: Mat4::orthographic_rh(-1., 1., -1., 1., 0.1, 10.),
            position: Vec3::Z * 3.,
        };
        let lit = capture(&mesh, &mut renderer, camera);
        renderer
            .upload(&[BoxInstance {
                center: [0.75, 0., 2.],
                half_size: [0.3, 0.4, 0.1],
                material: [1.; 4],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let shadow = capture(&mesh, &mut renderer, camera);
        assert!(shadow.saturating_add(10) < lit, "cascaded foliage shadow={shadow} lit={lit}");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn foliage_local_shadows_refresh_when_removed() {
        use crate::instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance};
        use gv_render::light_clusters::ClusterConfig;
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let vertices = [[-0.12, -0.2, 0.], [0.12, -0.2, 0.], [0., 0.2, 0.]].map(|position| InstanceVertex {
            position,
            normal: [0., 0., 1.],
            color: [1.; 4],
            uv: [0., 0.],
        });
        let mut mesh = InstancedMesh::new(&gpu, &vertices, &[0, 1, 2], 1, HDR, DEPTH).unwrap();
        mesh.upload(&gpu.queue, &[MeshInstance { position: [-0.3, 0., -0.2], scale: 1., rotation: [0., 0., 0., 1.] }])
            .unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        renderer.set_sun_light(Vec3::Z, Vec3::ZERO).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., -0.8],
                half_size: [0.85, 0.85, 0.04],
                material: [0.8, 0.8, 0.8, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        renderer
            .set_spot_light(Some(SpotLight {
                position: Vec3::new(-1., 0., 2.),
                direction: Vec3::new(0.3, 0., -1.),
                radiance: Vec3::splat(20.),
                range: 8.,
                inner_angle: 0.4,
                outer_angle: 0.7,
            }))
            .unwrap();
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
        let capture = |renderer: &mut ForwardRenderer, foliage: bool| {
            let mut frame = renderer.frame(&view);
            if foliage {
                frame.set_foliage([&mesh]).unwrap();
            }
            frame
                .begin_frame(Camera {
                    view: Mat4::IDENTITY,
                    projection: Mat4::from_scale(Vec3::new(1., 1., -1.)),
                    position: Vec3::new(0., 0., 2.),
                })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            let gpu = &renderer.gpu;
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 256,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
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
            let pixels = read.slice(..).get_mapped_range().unwrap().to_vec();
            read.unmap();
            pixels
        };
        let darkens = |shadow: &[u8], clear: &[u8]| {
            shadow
                .as_chunks::<4>()
                .0
                .iter()
                .zip(clear.as_chunks::<4>().0.iter())
                .any(|(a, b)| u16::from(a[0]) + 3 < u16::from(b[0]))
        };
        let spot_clear = capture(&mut renderer, true);
        renderer.set_spot_shadows(Some(SpotShadowConfig::default())).unwrap();
        let spot = capture(&mut renderer, true);
        assert!(darkens(&spot, &spot_clear), "foliage must shadow the spot receiver");
        let spot_removed = capture(&mut renderer, false);
        assert_eq!(spot_removed, capture(&mut renderer, false), "spot atlas must clear removed foliage");
        renderer.set_spot_shadows(None).unwrap();
        renderer.set_spot_light(None).unwrap();
        // Clustered lighting is evaluated by the mesh material shader.
        use bytemuck::Zeroable;
        renderer.upload(&[]).unwrap();
        let plane = [(-0.85, -0.85), (0.85, -0.85), (0.85, 0.85), (-0.85, 0.85)].map(|(x, y)| MeshVertex {
            position: [x, y, -0.8],
            normal: [0., 0., 1.],
            material: [0.8, 0.8, 0.8, 0.],
            alpha: [1., 0.],
            pbr: [0., 0.8],
            map_factors: [1., 1.],
            ..MeshVertex::zeroed()
        });
        renderer.upload_mesh(&plane, &[0, 1, 2, 0, 2, 3]).unwrap();
        let config = ClusterConfig {
            width: 64,
            height: 64,
            tile_size: 16,
            depth_slices: 8,
            near: 0.1,
            far: 10.,
            max_links: 1024,
        };
        renderer
            .set_clustered_lights(
                Some(config),
                vec![PointLight { position: Vec3::new(-1., 0., 2.), radius: 8., radiance: Vec3::splat(20.) }],
            )
            .unwrap();
        let point_clear = capture(&mut renderer, true);
        renderer.set_point_shadows(Some(PointShadowConfig::default()), &[0]).unwrap();
        let point = capture(&mut renderer, true);
        assert!(darkens(&point, &point_clear), "foliage must shadow the point-lit mesh");
        let point_removed = capture(&mut renderer, false);
        assert_eq!(point_removed, capture(&mut renderer, false), "point atlas must clear removed foliage");
        // Box geometry uses the same clustered shadow receiver as mesh materials.
        renderer.upload_mesh(&[], &[]).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., -0.8],
                half_size: [0.85, 0.85, 0.04],
                material: [0.8, 0.8, 0.8, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        renderer.set_point_shadows(None, &[]).unwrap();
        let box_clear = capture(&mut renderer, true);
        renderer.set_point_shadows(Some(PointShadowConfig::default()), &[0]).unwrap();
        let box_shadow = capture(&mut renderer, true);
        assert!(darkens(&box_shadow, &box_clear), "foliage must shadow the point-lit box");
        // Force the far billboard LOD and verify its point shadow receiver.
        renderer.set_gpu_culling(true).unwrap();
        renderer.set_gpu_lod(Some((0., 0.01))).unwrap();
        renderer.set_point_shadows(None, &[]).unwrap();
        let billboard_clear = capture(&mut renderer, true);
        renderer.set_point_shadows(Some(PointShadowConfig::default()), &[0]).unwrap();
        let billboard_shadow = capture(&mut renderer, true);
        assert!(darkens(&billboard_shadow, &billboard_clear), "far billboard must receive point shadows");
        renderer.set_gpu_lod(Some((2., 3.6))).unwrap();
        let hard = capture(&mut renderer, true);
        renderer.set_gpu_lod_crossfade(true).unwrap();
        let faded = capture(&mut renderer, true);
        assert_ne!(hard, faded, "crossfade must change coverage inside the band");
        renderer.reload_scene(include_str!("scene.wgsl")).unwrap();
        assert!(renderer.box_lod.as_ref().unwrap().crossfade);
        renderer.set_gpu_lod(None).unwrap();
        renderer.set_gpu_culling(false).unwrap();
        // With no other casters, inspect the point atlas directly.
        renderer.upload(&[]).unwrap();
        let count_depth = |renderer: &ForwardRenderer| {
            let gpu = &renderer.gpu;
            let entries = renderer.point_shadows.scene_entries();
            let BindingResource::TextureView(atlas) = entries[0].resource else { panic!("missing point atlas") };
            let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(
                    r#"
                    @group(0) @binding(0) var atlas: texture_depth_2d;
                    @group(0) @binding(1) var<storage, read_write> count: atomic<u32>;
                    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
                        if textureLoad(atlas, vec2i(id.xy), 0) < 1. {
                            atomicAdd(&count, 1u);
                        }
                    }
                "#
                    .into(),
                ),
            });
            let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let counter = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 4,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 4,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(atlas) },
                    BindGroupEntry { binding: 1, resource: counter.as_entire_binding() },
                ],
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &binding, &[]);
                pass.dispatch_workgroups(128, 128, 1);
            }
            encoder.copy_buffer_to_buffer(&counter, 0, &read, 0, 4);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let count = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            drop(bytes);
            read.unmap();
            count
        };
        capture(&mut renderer, true);
        let with_foliage = count_depth(&renderer);
        capture(&mut renderer, false);
        let without_foliage = count_depth(&renderer);
        // Unallocated atlas regions may contain zero depth. Compare the same atlas.
        assert!(with_foliage > without_foliage, "removed foliage must clear point atlas");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn foliage_writes_forward_motion_and_depth() {
        use crate::instanced_mesh::{InstanceVertex, InstancedMesh, MeshInstance};
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let vertices = [[-0.7, -0.7, 0.5], [0.7, -0.7, 0.5], [0., 0.7, 0.5]].map(|position| InstanceVertex {
            position,
            normal: [0., 0., -1.],
            color: [1., 0.5, 0.2, 1.],
            uv: [0., 0.],
        });
        let mut mesh = InstancedMesh::new(&gpu, &vertices, &[0, 1, 2], 1, HDR, DEPTH).unwrap();
        mesh.upload(&gpu.queue, &[MeshInstance { position: [0.; 3], scale: 1., rotation: [0., 0., 0., 1.] }]).unwrap();
        let shadow = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: DEPTH,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let shadow_view = shadow.create_view(&Default::default());
        let binding = mesh.shadow_binding_for(&gpu, crate::instanced_mesh::ShadowBindingSlot::Sun, Mat4::IDENTITY);
        let depth_read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 256,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.), store: StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            mesh.draw_shadow_with_binding(&mut pass, &binding);
        }
        encoder.copy_texture_to_buffer(
            shadow.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &depth_read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
            },
            Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        depth_read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let depth_bytes = depth_read.slice(..).get_mapped_range().unwrap();
        let center = 32 * 256 + 32 * 4;
        let depth = f32::from_le_bytes(depth_bytes[center..center + 4].try_into().unwrap());
        assert!((depth - 0.5).abs() < 0.01, "foliage must write shadow depth: {depth}");
        drop(depth_bytes);
        depth_read.unmap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let output = renderer.gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        {
            let empty = InstancedMesh::new(&renderer.gpu, &vertices, &[0, 1, 2], 1, HDR, DEPTH).unwrap();
            let mut frame = renderer.frame(&view);
            frame.set_foliage([&mesh, &empty]).unwrap();
            assert_eq!(frame.foliage.len(), 1);
            frame
                .begin_frame(Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::ZERO })
                .unwrap();
            assert!(frame.set_foliage([&mesh]).is_err());
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
        }
        let gpu = &renderer.gpu;
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 512,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            renderer.targets.motion_texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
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
        let alpha = 32 * 512 + 32 * 8 + 6;
        assert_eq!(&bytes[alpha..alpha + 2], &[0, 0x3c], "foliage must write valid motion");
        drop(bytes);
        read.unmap();
        renderer
            .set_cascaded_shadows(
                Some(CascadeConfig {
                    near: 0.1,
                    far: 10.,
                    count: 2,
                    resolution: 128,
                    split_lambda: 0.5,
                    caster_padding: 10.,
                }),
                0.2,
            )
            .unwrap();
        for enabled in [true, false] {
            let mut frame = renderer.frame(&view);
            if enabled {
                frame.set_foliage([&mesh]).unwrap();
            }
            frame
                .begin_frame(Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::ZERO })
                .unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            assert_eq!(renderer.shadow_map_key.is_none(), enabled);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn occlusion_preserves_render_and_rebuilds_on_resize() {
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
        assert!(renderer.set_gpu_occlusion(true).is_err());
        renderer
            .upload(&[
                BoxInstance {
                    center: [0., 0., 0.25],
                    half_size: [0.8, 0.8, 0.05],
                    material: [0.6, 0.2, 0.1, 0.],
                    rotation: [0., 0., 0., 1.],
                },
                BoxInstance {
                    center: [0., 0., 0.75],
                    half_size: [0.1, 0.1, 0.05],
                    material: [0.1, 0.6, 0.2, 0.],
                    rotation: [0., 0., 0., 1.],
                },
            ])
            .unwrap();
        renderer.set_gpu_culling(true).unwrap();
        let capture = |renderer: &mut ForwardRenderer, size: u32| {
            let gpu = &renderer.gpu;
            let image = gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = image.create_view(&Default::default());
            {
                let mut frame = renderer.frame(&view);
                frame
                    .begin_frame(Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::ZERO })
                    .unwrap();
                frame.execute(&RenderGraph::forward()).unwrap();
                frame.end_frame().unwrap();
            }
            let gpu = &renderer.gpu;
            let read = gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: u64::from(size) * 256,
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
                Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            let result = read.slice(..).get_mapped_range().unwrap().to_vec();
            read.unmap();
            result
        };
        let baseline = capture(&mut renderer, 64);
        renderer.set_gpu_occlusion(true).unwrap();
        assert_eq!(capture(&mut renderer, 64), baseline);
        let gpu = &renderer.gpu;
        let args = renderer.box_occlusion.as_ref().unwrap().filter.indirect_args();
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 16,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(args, 0, &read, 0, 16);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes)[1], 1);
        drop(bytes);
        read.unmap();
        renderer.resize(32, 32).unwrap();
        let resized = capture(&mut renderer, 32);
        renderer.set_gpu_occlusion(false).unwrap();
        assert_eq!(capture(&mut renderer, 32), resized);
        renderer.set_gpu_lod(Some((100., 200.))).unwrap();
        assert_eq!(capture(&mut renderer, 32), resized);
        assert!(renderer.set_gpu_occlusion(true).is_err());
        renderer.set_gpu_lod(Some((0., 0.01))).unwrap();
        assert_ne!(capture(&mut renderer, 32), resized);
        renderer.set_gpu_culling(false).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn water_composites_and_rebinds_after_resize() {
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let capture = |r: &mut ForwardRenderer, size: u32| {
            let extent = Extent3d { width: size, height: size, depth_or_array_layers: 1 };
            let output = r.gpu.device.create_texture(&TextureDescriptor {
                label: None,
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = output.create_view(&Default::default());
            let validation = r.gpu.device.push_error_scope(ErrorFilter::Validation);
            {
                let mut frame = r.frame(&view);
                frame
                    .begin_frame(Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::Z })
                    .unwrap();
                frame.execute(&RenderGraph::forward()).unwrap();
                frame.end_frame().unwrap();
            }
            let read = r.gpu.device.create_buffer(&BufferDescriptor {
                label: None,
                size: u64::from(size) * 256,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = r.gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                output.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
                },
                extent,
            );
            r.gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..).map_async(MapMode::Read, move |v| {
                let _ = tx.send(v);
            });
            r.gpu
                .device
                .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })
                .unwrap();
            rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            assert!(pollster::block_on(validation.pop()).is_none());
            let bytes = read.slice(..).get_mapped_range().unwrap();
            let pixel = bytes[(size as usize / 2) * 256 + (size as usize / 2) * 4..][..4].to_vec();
            drop(bytes);
            read.unmap();
            pixel
        };
        let baseline = capture(&mut renderer, 64);
        let mesh = gv_terrain::water::WaterMesh {
            positions: vec![[-0.8, -0.8, 0.5], [0.8, -0.8, 0.5], [0.8, 0.8, 0.5], [-0.8, 0.8, 0.5]],
            normals: vec![[0., 0., 1.]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        renderer.set_temporal_aa(Some(crate::TemporalConfig::default())).unwrap();
        let id = renderer.add_water(&mesh, [1., 0., 0., 0.9], 4.).unwrap();
        assert!(renderer.water_surface(id).is_some());
        renderer
            .water_surface(id)
            .unwrap()
            .set_reflections(&renderer.gpu.queue, Some(crate::water_surface::WaterReflectionConfig::default()))
            .unwrap();
        let unabsorbed = capture(&mut renderer, 64);
        assert_ne!(unabsorbed, baseline);
        assert!(renderer.set_water_absorption(id, Some([f32::NAN, 0., 0.])).is_err());
        assert!(renderer.set_water_absorption(usize::MAX, None).is_err());
        renderer.set_water_absorption(id, Some([0.45, 0.19, 0.12])).unwrap();
        let absorbed = capture(&mut renderer, 64);
        assert_ne!(absorbed, unabsorbed, "absorption must affect the forward water composite");
        renderer.set_water_absorption(id, None).unwrap();
        let moved: Vec<_> = mesh.positions.iter().map(|p| [p[0] + 0.2, p[1], p[2]]).collect();
        renderer.water_surface(id).unwrap().update_vertices(&renderer.gpu.queue, &moved, &mesh.normals).unwrap();
        capture(&mut renderer, 64);
        let gpu = &renderer.gpu;
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 512,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            renderer.targets.motion_texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
            },
            Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |v| {
            let _ = tx.send(v);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let values = bytemuck::cast_slice::<u8, u16>(&bytes);
        let center = (32 * 512 + 32 * 8) / 2;
        let motion_x = half::f16::from_bits(values[center]).to_f32();
        let water_depth = half::f16::from_bits(values[center + 3]).to_f32();
        assert!((motion_x + 0.1).abs() < 0.002, "motion_x={motion_x}");
        assert!((water_depth + 0.5).abs() < 0.002, "water_depth={water_depth}");
        drop(bytes);
        read.unmap();
        renderer.resize(32, 32).unwrap();
        let resized = capture(&mut renderer, 32);
        renderer.clear_water();
        assert_ne!(capture(&mut renderer, 32), resized);
        assert!(renderer.water_surface(id).is_none());
        let body = gv_terrain::water::WaterBody::new(
            glam::DVec2::ZERO,
            glam::DVec2::splat(2.),
            gv_terrain::water::WaterSurface::new(
                0.,
                vec![gv_terrain::water::Wave {
                    direction: glam::DVec2::X,
                    amplitude: 0.2,
                    wavelength: 8.,
                    speed: 1.,
                    phase: 0.,
                }],
            )
            .unwrap(),
        )
        .unwrap();
        let grid = renderer.add_water_body(&body, [4, 4], glam::DVec3::ZERO, 0., [0.1, 0.2, 0.3, 0.6], 0.).unwrap();
        let samples = std::cell::Cell::new(0);
        renderer
            .set_water_body_shoreline(grid, 2., |x, _| {
                samples.set(samples.get() + 1);
                (x < 1.).then_some(-0.5)
            })
            .unwrap();
        assert_eq!(samples.get(), 25);
        assert!(renderer.set_water_body_shoreline(grid, 0., |_, _| None).is_err());
        assert!(renderer.set_water_body_shoreline(grid, 1., |_, _| Some(f64::NAN)).is_err());
        assert!(renderer.update_water_body(grid, 0.5).is_ok());
        assert!(renderer.set_environment_time(f32::NAN).is_err());
        assert!(renderer.set_environment_time(0.75).is_ok());
        assert_eq!(samples.get(), 25);
        assert!(renderer.water[&grid].grid.as_ref().unwrap().shoreline.is_some());
        renderer.clear_water_body_shoreline(grid).unwrap();
        assert!(renderer.water[&grid].grid.as_ref().unwrap().shoreline.is_none());
        assert!(renderer.update_water_body(grid, f64::NAN).is_err());
        assert!(renderer.update_water_body(usize::MAX, 0.).is_err());
        capture(&mut renderer, 32);
    }

    #[test]
    #[cfg(feature = "world-partition")]
    #[ignore = "requires a GPU adapter"]
    fn partition_upload_budget_retries_without_starvation() {
        use gv_world::{
            partition::{Cell, CellManifest, WorldPartition},
            partition_stream::PartitionStream,
            partition_water::{encode, PartitionWater, WaterTile},
        };
        use std::collections::BTreeMap;
        use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
        let tile = WaterTile {
            corner: glam::DVec2::ZERO,
            flow: gv_terrain::water_flow::WaterFlow::new(glam::UVec2::splat(2), 1., vec![0.; 4], vec![1.; 4]).unwrap(),
        };
        let bytes = encode(&tile).unwrap();
        let pack =
            gv_assets::stream_pack::encode(&BTreeMap::from([("a".to_owned(), bytes.clone()), ("b".to_owned(), bytes)]))
                .unwrap();
        let path = std::env::temp_dir().join(format!(
            "gv-gpu-water-{}-{}.pack",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            glam::DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["a".into(), "b".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 1024, 512).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() < 2 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut water = PartitionWater::default();
        assert_eq!(water.sync(&stream, 2).activated.len(), 2);
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let id = renderer.add_partition_water(&mut water, "b", glam::DVec3::ZERO, 0., [1.; 4], 0.).unwrap();
        water.request_mesh_update("b");
        let mut targets = BTreeMap::from([
            ("a".to_owned(), PartitionWaterTarget { surface: usize::MAX, origin: glam::DVec3::ZERO, min_depth: 0. }),
            ("b".to_owned(), PartitionWaterTarget { surface: id, origin: glam::DVec3::ZERO, min_depth: 0. }),
        ]);
        let mut cursor = None;
        let first = renderer.update_pending_partition_water(&mut water, &targets, 1, &mut cursor);
        assert_eq!(first.failed.len(), 1);
        let second = renderer.update_pending_partition_water(&mut water, &targets, 1, &mut cursor);
        assert_eq!(second.updated, ["b"]);
        assert_eq!((second.vertex_bytes, second.index_bytes), (0, 0));
        assert_eq!(water.pending_mesh_updates().collect::<Vec<_>>(), ["a"]);
        targets.remove("a");
        assert!(renderer.update_pending_partition_water(&mut water, &targets, 1, &mut cursor).failed.is_empty());
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn scene_water_reuses_grid_and_rejects_invalid_updates() {
        use gv_terrain::{
            ripples::Ripples,
            water::{WaterBody, WaterSurface},
            water_scene::{MeshDetail, Surface, WaterScene},
        };
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let mut scene = WaterScene::default();
        scene.insert(
            4,
            Surface::Body(
                WaterBody::new(glam::DVec2::ZERO, glam::DVec2::splat(4.), WaterSurface::new(2., vec![]).unwrap())
                    .unwrap(),
            ),
        );
        let ripples = Ripples::default();
        let frame = SceneWaterFrame {
            scene: &scene,
            surface: 4,
            origin: glam::DVec3::ZERO,
            seconds: 0.,
            detail: MeshDetail::Body([4, 4]),
            ripples: &ripples,
        };
        let id = renderer.add_scene_water(&frame, [1.; 4], 0.).unwrap();
        renderer.update_scene_water(id, &frame).unwrap();
        let capacity = renderer.water[&id].scene_grid.as_ref().unwrap().vertices.positions.capacity();
        renderer.update_scene_water(id, &frame).unwrap();
        assert_eq!(renderer.water[&id].scene_grid.as_ref().unwrap().vertices.positions.capacity(), capacity);
        let invalid = SceneWaterFrame { seconds: f64::NAN, ..frame };
        assert!(renderer.update_scene_water(id, &invalid).is_err());
        renderer.remove_water(id).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn water_removal_preserves_other_surface_ids() {
        let mut renderer =
            ForwardRenderer::new(GpuContext::headless().unwrap(), TextureFormat::Rgba8Unorm, 32, 32).unwrap();
        let mesh = gv_terrain::water::WaterMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]],
            normals: vec![[0., 1., 0.]; 3],
            indices: vec![0, 2, 1],
        };
        let first = renderer.add_water(&mesh, [1.; 4], 0.).unwrap();
        assert_eq!(renderer.water_surface_count(), 1);
        assert_eq!(
            crate::water_surface::WaterRenderer::estimated_initial_gpu_payload_bytes(&mesh).unwrap(),
            renderer.water[&first].renderer.geometry_buffer_bytes()
                + renderer.water[&first].renderer.parameter_buffer_bytes()
        );
        let exact_budget = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(exact_budget)).unwrap();
        assert!(renderer.add_water(&mesh, [1.; 4], 0.).is_err());
        assert_eq!(renderer.water_surface_count(), 1);
        renderer.set_tracked_gpu_payload_budget(None).unwrap();
        let second = renderer.add_water(&mesh, [1.; 4], 0.).unwrap();
        assert_eq!(renderer.water_surface_count(), 2);
        renderer.remove_water(first).unwrap();
        assert_eq!(renderer.water_surface_count(), 1);
        assert!(renderer.water_surface(first).is_none());
        assert!(renderer.water_surface(second).is_some());
        assert!(renderer.remove_water(first).is_err());
        renderer.set_environment_time(1.).unwrap();
        renderer.clear_water();
        assert_eq!(renderer.water_surface_count(), 0);
        let third = renderer.add_water(&mesh, [1.; 4], 0.).unwrap();
        assert_eq!(renderer.water_surface_count(), 1);
        assert!(third > second);
        assert!(renderer.water_surface(second).is_none());
        let water_bytes = renderer.water_geometry_buffer_bytes();
        let exact_budget = renderer.tracked_gpu_memory_bytes().unwrap();
        renderer.set_tracked_gpu_payload_budget(Some(exact_budget)).unwrap();
        let expanded = gv_terrain::water::WaterMesh {
            positions: mesh.positions.clone(),
            normals: mesh.normals.clone(),
            indices: (0..300).map(|index| [0, 2, 1][index % 3]).collect(),
        };
        assert!(renderer.update_water_mesh(third, &expanded).is_err());
        assert_eq!(renderer.water_geometry_buffer_bytes(), water_bytes);
        renderer.set_tracked_gpu_payload_budget(None).unwrap();
        renderer.update_water_mesh(third, &expanded).unwrap();
        assert!(renderer.water_geometry_buffer_bytes() > water_bytes);
        renderer.remove_water(third).unwrap();
        assert!(renderer.water_scene.is_none());
    }

    #[test]
    fn shoreline_depths_follow_waves_over_cached_ground() {
        let shoreline = WaterShoreline { ground: vec![Some(1.), None, Some(4.)], fade_distance: 1. };
        let positions = [[0., 2., 0.], [1., 2., 0.], [2., 2., 0.]];
        let mut depths = Vec::new();
        shoreline.depths(&positions, &mut depths).unwrap();
        assert_eq!(depths, vec![1., 0., 0.]);
        let mut moved = positions;
        moved[0][1] = 3.;
        shoreline.depths(&moved, &mut depths).unwrap();
        assert_eq!(depths, vec![2., 0., 0.]);
        assert!(shoreline.depths(&moved[..2], &mut depths).is_err());
    }

    #[test]
    fn clips_only_bounds_completely_outside_a_plane() {
        let inside = (Vec3::new(-0.5, -0.5, 0.1), Vec3::new(0.5, 0.5, 0.9));
        assert!(intersects_frustum(inside, Mat4::IDENTITY));
        assert!(!intersects_frustum((Vec3::new(2., 0., 0.1), Vec3::new(3., 1., 0.9)), Mat4::IDENTITY));
        assert!(!intersects_frustum((Vec3::new(0., 0., -2.), Vec3::new(1., 1., -1.)), Mat4::IDENTITY));
        assert!(intersects_frustum((Vec3::new(-2., -2., -1.), Vec3::new(2., 2., 2.)), Mat4::IDENTITY));
    }

    #[test]
    fn rotated_boxes_use_conservative_world_bounds() {
        let instance = BoxInstance {
            center: [2., 0., 0.5],
            half_size: [2., 0.5, 0.25],
            material: [1.; 4],
            rotation: glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array(),
        };
        let (min, max) = box_bounds(&instance);
        assert!((min - Vec3::new(1.5, -2., 0.25)).length() < 0.001);
        assert!((max - Vec3::new(2.5, 2., 0.75)).length() < 0.001);
        let invalid = BoxInstance { rotation: [0.; 4], ..instance };
        assert!(intersects_frustum(box_bounds(&invalid), Mat4::IDENTITY));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn indexed_mesh_materials_render_and_update() {
        use crate::material_table::{
            GpuMaterial, PbrMap, MAP_EMISSIVE, MAP_METALLIC_ROUGHNESS, MAP_NORMAL, MAP_OCCLUSION,
        };
        use bytemuck::Zeroable;
        use std::time::Duration;
        let gpu = GpuContext::headless().unwrap();
        let output = gpu.device.create_texture(&TextureDescriptor {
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
        let mut table = MaterialTable::new(&gpu.device, 2, 1, 1, 2).unwrap();
        table.enable_pbr_maps(&gpu.device);
        let records = [
            GpuMaterial { base_color: [1., 0., 0., 1.], factors: [1., 1., 1., 0.], texture_layer: 0, padding: [0; 3] },
            GpuMaterial { base_color: [0., 1., 0., 1.], factors: [1., 1., 1., 0.], texture_layer: 1, padding: [0; 3] },
        ];
        table.upload_records(&gpu.queue, &records).unwrap();
        table.upload_layer(&gpu.queue, 0, &[255; 4]).unwrap();
        table.upload_layer(&gpu.queue, 1, &[255; 4]).unwrap();
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        renderer.set_indexed_materials(Some(table)).unwrap();
        let mut vertices: Vec<_> = [-0.5, 0.5]
            .into_iter()
            .flat_map(|x| {
                [(x - 0.4, -0.6), (x + 0.4, -0.6), (x, 0.6)].map(|(px, py)| MeshVertex {
                    position: [px, py, 0.5],
                    normal: [0., 0., -1.],
                    material: [1., 1., 1., 0.],
                    alpha: [1., 0.],
                    pbr: [0.8, 0.8],
                    map_factors: [1., 1.],
                    emissive: [0.1; 3],
                    ..MeshVertex::zeroed()
                })
            })
            .collect();
        vertices.extend([(-0.3, -0.5), (0.3, -0.5), (0., 0.5)].map(|(px, py)| MeshVertex {
            position: [px, py, 0.4],
            normal: [0., 0., -1.],
            material: [1., 1., 1., 0.],
            alpha: [0.5, 0.],
            emissive: [0.1; 3],
            ..MeshVertex::zeroed()
        }));
        let draw = |indices, alpha_mode| MeshDraw {
            indices,
            alpha_mode,
            base_color: None,
            metallic_roughness: None,
            emissive: None,
            normal_map: None,
            ambient_occlusion: None,
        };
        assert!(renderer
            .upload_indexed_mesh_draws(&vertices, &[0, 1, 2], vec![(draw(0..3, AlphaMode::Opaque), 2)])
            .is_err());
        let indices = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let draws = vec![
            (draw(0..3, AlphaMode::Opaque), 0),
            (draw(3..6, AlphaMode::Opaque), 1),
            (draw(6..9, AlphaMode::Blend), 0),
        ];
        renderer.upload_indexed_mesh_draws(&vertices, &indices, draws).unwrap();
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[0].color.is_some());
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[0].shadow.is_some());
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[2].color.is_none());
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[2].shadow.is_none());
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[0].transparent_color.is_none());
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[2].transparent_color.is_some());
        let old_vertex = renderer.mesh_buffers.as_ref().unwrap().vertices.clone();
        let old_index = renderer.mesh_buffers.as_ref().unwrap().indices.clone();
        renderer
            .upload_indexed_mesh_draws(
                &vertices,
                &indices,
                vec![
                    (draw(0..3, AlphaMode::Opaque), 0),
                    (draw(3..6, AlphaMode::Opaque), 1),
                    (draw(6..9, AlphaMode::Blend), 0),
                ],
            )
            .unwrap();
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().vertices, old_vertex);
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().indices, old_index);
        let capture_with_camera = |renderer: &mut ForwardRenderer, camera: Camera| {
            let mut frame = renderer.frame(&view);
            frame.begin_frame(camera).unwrap();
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
            let pixels = read.slice(..).get_mapped_range().unwrap().to_vec();
            read.unmap();
            pixels
        };
        let capture = |renderer: &mut ForwardRenderer| {
            capture_with_camera(
                renderer,
                Camera {
                    view: Mat4::from_translation(Vec3::new(0., 0., -1.)),
                    projection: Mat4::from_translation(Vec3::Z),
                    position: Vec3::ZERO,
                },
            )
        };
        let pixels = capture(&mut renderer);
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().transparent_order, [2]);
        assert!(renderer.shadow_map_key.is_some());
        let mixed_alpha = [MeshVertex { alpha: [0.5, 0.], ..vertices[6] }];
        renderer.update_mesh_vertex_ranges(&[(6, &mixed_alpha)]).unwrap();
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[2].transparent);
        renderer.update_mesh_index_ranges(&[(6, &[0, 1, 6])]).unwrap();
        assert!(renderer.mesh_buffers.as_ref().unwrap().draws[2].transparent);
        renderer.update_mesh_index_ranges(&[(6, &[6, 7, 8])]).unwrap();
        assert_eq!(&renderer.mesh_buffers.as_ref().unwrap().index_data[6..9], &[6, 7, 8]);
        let transparent_off: Vec<_> =
            vertices[6..9].iter().map(|vertex| MeshVertex { alpha: [0., 0.], ..*vertex }).collect();
        renderer.update_mesh_vertex_ranges(&[(6, &transparent_off)]).unwrap();
        let without_blend = capture(&mut renderer);
        let center = 32 * 256 + 32 * 4;
        assert_ne!(&pixels[center..center + 3], &without_blend[center..center + 3]);
        renderer.update_mesh_vertex_ranges(&[(6, &vertices[6..9])]).unwrap();
        let left = 32 * 256 + 16 * 4;
        let right = 32 * 256 + 48 * 4;
        assert!(pixels[left] > pixels[left + 1], "left material is red");
        assert!(pixels[right + 1] > pixels[right], "right material is green");
        renderer.upload_indexed_records(&[records[1], records[0]]).unwrap();
        assert!(renderer.shadow_map_key.is_none());
        let updated = capture(&mut renderer);
        assert!(updated[left + 1] > updated[left], "updated left material is green");
        assert!(updated[right] > updated[right + 1], "updated right material is red");
        renderer.upload_indexed_layer(1, &[0, 0, 0, 255]).unwrap();
        assert!(renderer.shadow_map_key.is_none());
        let layer_updated = capture(&mut renderer);
        assert_ne!(&layer_updated[left..left + 3], &updated[left..left + 3]);
        assert_eq!(&layer_updated[right..right + 3], &updated[right..right + 3]);
        let mut no_emission = records[0];
        no_emission.factors[2] = 0.;
        renderer.upload_indexed_records(&[records[1], no_emission]).unwrap();
        let factor_updated = capture(&mut renderer);
        assert_ne!(&factor_updated[right..right + 3], &layer_updated[right..right + 3]);
        let mut mapped = records[0];
        mapped.padding[0] = MAP_EMISSIVE;
        renderer.upload_indexed_map(PbrMap::Emissive, 0, &[0, 0, 0, 255]).unwrap();
        renderer.upload_indexed_records(&[records[1], mapped]).unwrap();
        let mapped_pixels = capture(&mut renderer);
        assert_ne!(&mapped_pixels[right..right + 3], &layer_updated[right..right + 3]);
        for (map, flag, pixel) in [
            (PbrMap::MetallicRoughness, MAP_METALLIC_ROUGHNESS, [0, 0, 0, 255]),
            (PbrMap::Normal, MAP_NORMAL, [127, 255, 127, 255]),
            (PbrMap::Occlusion, MAP_OCCLUSION, [0, 0, 0, 255]),
        ] {
            renderer.upload_indexed_map(map, 0, &pixel).unwrap();
            mapped.padding[0] = flag;
            renderer.upload_indexed_records(&[records[1], mapped]).unwrap();
            let result = capture(&mut renderer);
            assert_ne!(&result[right..right + 3], &layer_updated[right..right + 3], "{map:?} has no effect");
        }
        use gv_render::light_clusters::ClusterConfig;
        let point = PointLight { position: Vec3::new(0.5, 0., -0.5), radius: 4., radiance: Vec3::splat(2.) };
        renderer.set_point_light(Some(point)).unwrap();
        let reference = capture(&mut renderer);
        renderer.set_point_light(None).unwrap();
        let config = ClusterConfig {
            width: 64,
            height: 64,
            tile_size: 16,
            depth_slices: 8,
            near: 0.1,
            far: 10.,
            max_links: 1024,
        };
        renderer.set_clustered_lights(Some(config), vec![point]).unwrap();
        let clustered = capture(&mut renderer);
        assert!(
            reference.iter().zip(&clustered).all(|(&a, &b)| a.abs_diff(b) <= 2),
            "clustered light differs from single-light reference"
        );
        renderer.set_clustered_lights(Some(config), vec![point, point]).unwrap();
        let multiple = capture(&mut renderer);
        assert!(multiple[right] > clustered[right], "second light must contribute");
        renderer.resize(32, 32).unwrap();
        renderer.set_clustered_lights(None, Vec::new()).unwrap();
        renderer.resize(64, 64).unwrap();
        let cascades =
            CascadeConfig { near: 0.1, far: 10., count: 2, resolution: 128, split_lambda: 0.5, caster_padding: 10. };
        renderer.set_cascaded_shadows(Some(cascades), 0.2).unwrap();
        let _ = capture(&mut renderer);
        assert_eq!(renderer.cascades.key.len(), 2);
        assert!(renderer.shadow_map_key.is_some());
        let gpu = &renderer.gpu;
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(
                r#"
                @group(0) @binding(0) var depths: texture_depth_2d_array;
                @group(0) @binding(1) var<storage, read_write> count: u32;
                @compute @workgroup_size(1) fn main() {
                    var n = 0u;
                    for (var y = 0; y < 128; y++) {
                        for (var x = 0; x < 128; x++) {
                            if textureLoad(depths, vec2i(x,y), 0, 0) < 1. { n++; }
                        }
                    }
                    count = n;
                }
            "#
                .into(),
            ),
        });
        let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let result = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(renderer.cascades.maps.array_view()),
                },
                BindGroupEntry { binding: 1, resource: result.as_entire_binding() },
            ],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &read, 0, 4);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        assert!(bytemuck::cast_slice::<u8, u32>(&bytes)[0] > 0, "cascade depth must contain mesh casters");
        drop(bytes);
        read.unmap();
        let mut extended = vertices.clone();
        extended.extend(
            vertices[..3]
                .iter()
                .map(|v| MeshVertex { position: [v.position[0] + 100., v.position[1], v.position[2]], ..*v }),
        );
        renderer
            .upload_indexed_mesh_draws(
                &extended,
                &[0, 1, 2, 3, 4, 5, 6, 7, 8],
                vec![
                    (draw(0..3, AlphaMode::Opaque), 0),
                    (draw(3..6, AlphaMode::Opaque), 1),
                    (draw(6..9, AlphaMode::Blend), 0),
                ],
            )
            .unwrap();
        renderer
            .upload(&[
                BoxInstance {
                    center: [0., 0., 0.5],
                    half_size: [0.1; 3],
                    material: [1.; 4],
                    rotation: [0., 0., 0., 1.],
                },
                BoxInstance {
                    center: [100., 0., 0.5],
                    half_size: [0.1; 3],
                    material: [1.; 4],
                    rotation: [0., 0., 0., 1.],
                },
            ])
            .unwrap();
        let culled = capture(&mut renderer);
        let counts = renderer.cascade_visibility_counts();
        assert!(counts.iter().all(|&(boxes, meshes)| boxes < 2 && meshes < 4));
        renderer.set_cascade_culling(false);
        let unculled = capture(&mut renderer);
        assert_eq!(culled, unculled, "caster culling changed the rendered image");
        assert!(renderer.cascade_visibility_counts().iter().all(|&(boxes, meshes)| boxes == 2 && meshes == 3));
        renderer.set_cascade_culling(true);
        let key = renderer.cascades.key.clone();
        renderer.set_sun_light(Vec3::Z, Vec3::ONE).unwrap();
        let _ = capture(&mut renderer);
        assert_ne!(renderer.cascades.key, key);
        renderer.set_cascaded_shadows(None, 0.).unwrap();
        renderer.upload_mesh(&[], &[]).unwrap();
        renderer.set_indexed_materials(None).unwrap();
        renderer.upload_mesh(&vertices[..3], &[0, 1, 2]).unwrap();
        assert!(renderer.reload_scene(include_str!("scene.wgsl")).is_err());
        renderer.upload_mesh(&[], &[]).unwrap();
        renderer.set_cascaded_shadows(Some(cascades), 0.2).unwrap();
        renderer.reload_scene(include_str!("scene.wgsl")).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [0., 0., 0.5],
                half_size: [0.2; 3],
                material: [0.8, 0.5, 0.2, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        renderer.set_gpu_culling(true).unwrap();
        renderer.set_gpu_lod(Some((0.1, 0.2))).unwrap();
        let _ = capture(&mut renderer);
        assert!(renderer.shadow_map_key.is_some());
        renderer.set_gpu_culling(false).unwrap();
        renderer
            .upload(&[
                BoxInstance {
                    center: [0., 0., -0.8],
                    half_size: [0.85, 0.85, 0.04],
                    material: [0.8, 0.8, 0.8, 0.],
                    rotation: [0., 0., 0., 1.],
                },
                BoxInstance {
                    center: [-0.3, 0., -0.2],
                    half_size: [0.12, 0.2, 0.08],
                    material: [0.8, 0.8, 0.8, 0.],
                    rotation: [0., 0., 0., 1.],
                },
            ])
            .unwrap();
        renderer
            .set_spot_light(Some(SpotLight {
                position: Vec3::new(-1., 0., 2.),
                direction: Vec3::new(0.3, 0., -1.),
                radiance: Vec3::splat(20.),
                range: 8.,
                inner_angle: 0.4,
                outer_angle: 0.7,
            }))
            .unwrap();
        let spot_capture = |renderer: &mut ForwardRenderer| {
            capture_with_camera(
                renderer,
                Camera {
                    view: Mat4::IDENTITY,
                    projection: Mat4::from_scale(Vec3::new(1., 1., -1.)),
                    position: Vec3::new(0., 0., 2.),
                },
            )
        };
        let unshadowed = spot_capture(&mut renderer);
        assert!(renderer.set_spot_shadows(Some(SpotShadowConfig { filter_radius: 4, ..Default::default() })).is_err());
        renderer.set_spot_shadows(Some(SpotShadowConfig::default())).unwrap();
        let shadowed = spot_capture(&mut renderer);
        assert!(renderer.spot_shadow.active);
        assert!(
            shadowed
                .as_chunks::<4>()
                .0
                .iter()
                .zip(unshadowed.as_chunks::<4>().0.iter())
                .any(|(a, b)| u16::from(a[0]) + 3 < u16::from(b[0])),
            "spot caster must darken the receiver"
        );
        renderer.reload_scene(include_str!("scene.wgsl")).unwrap();
        assert_eq!(spot_capture(&mut renderer), shadowed, "reloaded spot shadow bindings changed output");
        renderer.set_spot_shadows(None).unwrap();
        assert_eq!(spot_capture(&mut renderer), unshadowed);
        renderer
            .upload(&[BoxInstance {
                center: [-0.3, 0., -0.2],
                half_size: [0.12, 0.2, 0.08],
                material: [0.8, 0.8, 0.8, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let plane = [(-0.85, -0.85), (0.85, -0.85), (0.85, 0.85), (-0.85, 0.85)].map(|(x, y)| MeshVertex {
            position: [x, y, -0.8],
            normal: [0., 0., 1.],
            material: [0.8, 0.8, 0.8, 0.],
            alpha: [1., 0.],
            pbr: [0., 0.8],
            map_factors: [1., 1.],
            ..MeshVertex::zeroed()
        });
        renderer.upload_mesh(&plane, &[0, 1, 2, 0, 2, 3]).unwrap();
        let mesh_unshadowed = spot_capture(&mut renderer);
        renderer.set_spot_shadows(Some(SpotShadowConfig::default())).unwrap();
        let mesh_shadowed = spot_capture(&mut renderer);
        assert!(
            mesh_shadowed
                .as_chunks::<4>()
                .0
                .iter()
                .zip(mesh_unshadowed.as_chunks::<4>().0.iter())
                .any(|(a, b)| u16::from(a[0]) + 3 < u16::from(b[0])),
            "spot caster must darken the mesh"
        );
        assert!(!renderer.spot_shadow.pending);
        assert_eq!(spot_capture(&mut renderer), mesh_shadowed, "cached spot shadow changed");
        let original = renderer.spot_light.unwrap();
        renderer.set_spot_light(Some(SpotLight { position: original.position + Vec3::X, ..original })).unwrap();
        assert!(renderer.spot_shadow.dirty);
        let moved = spot_capture(&mut renderer);
        assert_ne!(moved, mesh_shadowed, "moving the light must refresh its shadow");
        renderer.set_spot_light(Some(original)).unwrap();
        assert_eq!(spot_capture(&mut renderer), mesh_shadowed);
        renderer.upload(&[]).unwrap();
        assert!(renderer.spot_shadow.dirty);
        assert_ne!(spot_capture(&mut renderer), mesh_shadowed, "removing a caster must refresh its shadow");
        renderer.set_spot_light(None).unwrap();
        renderer.set_spot_shadows(None).unwrap();
        renderer
            .upload(&[BoxInstance {
                center: [-0.3, 0., -0.2],
                half_size: [0.12, 0.2, 0.08],
                material: [0.8, 0.8, 0.8, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let point = PointLight { position: Vec3::new(-1., 0., 2.), radius: 8., radiance: Vec3::splat(20.) };
        renderer.set_clustered_lights(Some(config), vec![point, point]).unwrap();
        let points_unshadowed = spot_capture(&mut renderer);
        let point_config = PointShadowConfig::default();
        assert!(renderer.set_point_shadows(Some(point_config), &[0, 0]).is_err());
        assert!(renderer.set_point_shadows(Some(PointShadowConfig { atlas_size: 128, ..point_config }), &[0]).is_err());
        renderer.set_point_shadows(Some(point_config), &[1]).unwrap();
        let points_shadowed = spot_capture(&mut renderer);
        assert!(
            points_shadowed
                .as_chunks::<4>()
                .0
                .iter()
                .zip(points_unshadowed.as_chunks::<4>().0.iter())
                .any(|(a, b)| u16::from(a[0]) + 3 < u16::from(b[0])),
            "point caster must darken the mesh"
        );
        assert_eq!(spot_capture(&mut renderer), points_shadowed, "cached point shadows changed");
        renderer.update_clustered_lights(&[point, PointLight { radiance: Vec3::splat(10.), ..point }]).unwrap();
        assert!(!renderer.point_shadows.dirty, "radiance should preserve shadow tiles");
        assert_ne!(spot_capture(&mut renderer), points_shadowed);
        renderer.update_clustered_lights(&[point, PointLight { position: point.position + Vec3::X, ..point }]).unwrap();
        assert_eq!(renderer.point_shadows.dirty_face_count(), 6);
        assert_ne!(spot_capture(&mut renderer), points_shadowed, "moving a point light must refresh shadows");
        renderer.update_clustered_lights(&[point, point]).unwrap();
        assert_eq!(spot_capture(&mut renderer), points_shadowed);
        assert!(renderer.update_clustered_lights(&[PointLight { radius: f32::NAN, ..point }, point]).is_err());
        renderer.resize(32, 32).unwrap();
        renderer.resize(64, 64).unwrap();
        assert_eq!(spot_capture(&mut renderer), points_shadowed, "resize lost point shadow slots");
        renderer.set_point_shadows(None, &[]).unwrap();
        assert_eq!(spot_capture(&mut renderer), points_unshadowed);
        renderer.set_point_shadows(Some(point_config), &[0, 1]).unwrap();
        let both = spot_capture(&mut renderer);
        renderer.update_clustered_lights(&[point, PointLight { position: point.position + Vec3::X, ..point }]).unwrap();
        let incremental = spot_capture(&mut renderer);
        assert_ne!(incremental, both);
        renderer.set_point_shadows(Some(point_config), &[0, 1]).unwrap();
        assert_eq!(spot_capture(&mut renderer), incremental, "incremental atlas differs from a full rebuild");
        renderer.set_point_shadows(None, &[]).unwrap();
        for axis in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let rotation = glam::Quat::from_rotation_arc(-Vec3::Z, axis);
            let rotated = plane.map(|mut v| {
                v.position = (rotation * Vec3::from_array(v.position)).to_array();
                v.normal = (rotation * Vec3::from_array(v.normal)).to_array();
                v
            });
            renderer.upload_mesh(&rotated, &[0, 1, 2, 0, 2, 3]).unwrap();
            renderer
                .upload(&[BoxInstance {
                    center: (rotation * Vec3::new(-0.3, 0., -0.2)).to_array(),
                    half_size: [0.12, 0.2, 0.08],
                    material: [0.8, 0.8, 0.8, 0.],
                    rotation: rotation.to_array(),
                }])
                .unwrap();
            renderer
                .set_clustered_lights(Some(config), vec![PointLight { position: rotation * point.position, ..point }])
                .unwrap();
            let camera = Camera {
                view: Mat4::from_quat(rotation.conjugate()),
                projection: Mat4::from_scale(Vec3::new(1., 1., -1.)),
                position: rotation * Vec3::Z * 2.,
            };
            let lit = capture_with_camera(&mut renderer, camera);
            renderer.set_point_shadows(Some(point_config), &[0]).unwrap();
            let shadow = capture_with_camera(&mut renderer, camera);
            assert!(
                shadow
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(lit.as_chunks::<4>().0.iter())
                    .any(|(a, b)| u16::from(a[0]) + 3 < u16::from(b[0])),
                "point face {axis:?} did not shadow"
            );
            renderer.set_point_shadows(None, &[]).unwrap();
        }
        renderer.upload(&[]).unwrap();
        renderer.upload_mesh(&plane, &[0, 1, 2, 0, 2, 3]).unwrap();
        renderer.set_clustered_lights(None, Vec::new()).unwrap();
        renderer.set_sun_light(Vec3::Z, Vec3::ZERO).unwrap();
        renderer.set_ambient_intensity(1.).unwrap();
        let bake = gv_render::environment::EnvironmentBake::from_fn(
            gv_render::environment::EnvironmentConfig { face_size: 8, brdf_size: 16, samples: 128 },
            |_| Vec3::ONE,
        )
        .unwrap();
        renderer.set_environment(Some(&bake), 0.).unwrap();
        let dark = spot_capture(&mut renderer);
        renderer.set_environment(Some(&bake), 1.).unwrap();
        let white = spot_capture(&mut renderer);
        assert!(white[32 * 256 + 32 * 4] > dark[32 * 256 + 32 * 4], "environment must light the mesh");
        let volume = gv_render::reflection_probes::ReflectionVolume {
            min: Vec3::splat(-2.),
            max: Vec3::splat(2.),
            capture: Vec3::ZERO,
            blend_distance: 0.25,
        };
        let probe = crate::ReflectionProbe { volume, bake: &bake, intensity: 1. };
        renderer.set_environment(Some(&bake), 0.).unwrap();
        renderer.set_reflection_probes(&[probe]).unwrap();
        let local = spot_capture(&mut renderer);
        assert!(local[32 * 256 + 32 * 4] > dark[32 * 256 + 32 * 4], "local probe must light the mesh");
        assert!(renderer.set_reflection_probes(&[crate::ReflectionProbe { intensity: f32::NAN, ..probe }]).is_err());
        assert_eq!(spot_capture(&mut renderer), local, "invalid probes must leave lighting unchanged");
        renderer.set_environment(None, 1.).unwrap();
        renderer.set_environment(Some(&bake), 0.).unwrap();
        assert_eq!(spot_capture(&mut renderer), local, "changing global lighting must preserve probes");
        renderer
            .set_reflection_probes(&[crate::ReflectionProbe {
                volume: gv_render::reflection_probes::ReflectionVolume {
                    min: Vec3::splat(10.),
                    max: Vec3::splat(12.),
                    capture: Vec3::splat(11.),
                    ..volume
                },
                ..probe
            }])
            .unwrap();
        assert_eq!(spot_capture(&mut renderer), dark, "probes outside the volume must not contribute");
        renderer.set_reflection_probes(&[]).unwrap();
        renderer.set_environment(Some(&bake), 1.).unwrap();
        assert_eq!(spot_capture(&mut renderer), white);
        renderer.set_temporal_aa(Some(crate::TemporalConfig::default())).unwrap();
        let first_temporal = spot_capture(&mut renderer);
        let _ = spot_capture(&mut renderer);
        assert!(renderer.reset_view_history(f32::NAN).is_err());
        renderer.reset_view_history(0.).unwrap();
        assert_eq!(spot_capture(&mut renderer), first_temporal, "reset must restore the first jitter sample");
        let previous: Vec<_> = plane.iter().map(|v| [v.position[0] + 0.2, v.position[1], v.position[2]]).collect();
        assert!(renderer.set_mesh_previous_positions(&previous[..3]).is_err());
        renderer.set_mesh_previous_positions(&previous).unwrap();
        let _ = spot_capture(&mut renderer);
        assert!(!renderer.mesh_buffers.as_ref().unwrap().motion_pending);
        let read = renderer.gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 512,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = renderer.gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            renderer.targets.motion_texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: None },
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
            .poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let values = bytemuck::cast_slice::<u8, u16>(&bytes);
        let center = (32 * 64 + 32) * 4;
        assert!(half::f16::from_bits(values[center]).to_f32() > 0.05, "mesh motion must reproject previous positions");
        drop(bytes);
        read.unmap();
        let mut moved_plane = plane;
        for vertex in &mut moved_plane {
            vertex.position[0] += 0.1;
        }
        assert!(renderer.update_mesh_vertices(&moved_plane[..3]).is_err());
        assert!(renderer.update_mesh_vertex_range(usize::MAX, &moved_plane[..1]).is_err());
        assert!(renderer.update_mesh_vertex_ranges(&[(2, &moved_plane[2..3]), (0, &moved_plane[..1])]).is_err());
        let invalid = MeshVertex { normal: [f32::NAN, 0., 0.], ..moved_plane[2] };
        let mut invalid_plane = plane;
        invalid_plane[2] = invalid;
        assert!(renderer.upload_mesh(&invalid_plane, &[0, 1, 2, 0, 2, 3]).is_err());
        assert!(renderer.update_mesh_vertex_ranges(&[(0, &moved_plane[..1]), (2, &[invalid])]).is_err());
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().current_positions[0], plane[0].position);
        renderer.update_mesh_vertex_ranges(&[(0, &moved_plane[..1]), (2, &moved_plane[2..3])]).unwrap();
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().current_positions[0], moved_plane[0].position);
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().current_positions[1], plane[1].position);
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().current_positions[2], moved_plane[2].position);
        let pending_ranges = renderer.mesh_buffers.as_ref().unwrap().motion_ranges.len();
        for _ in 0..100 {
            renderer.update_mesh_vertex_range(2, &moved_plane[2..3]).unwrap();
        }
        assert_eq!(renderer.mesh_buffers.as_ref().unwrap().motion_ranges.len(), pending_ranges);
        renderer.update_mesh_vertices(&moved_plane).unwrap();
        assert!(renderer.mesh_buffers.as_ref().unwrap().motion_pending);
        let _ = spot_capture(&mut renderer);
        renderer.update_mesh_vertices(&plane).unwrap();
        let _ = spot_capture(&mut renderer);
        renderer.set_temporal_aa(None).unwrap();
        assert_eq!(spot_capture(&mut renderer), white, "disabling temporal AA restores the original frame");
        let indices = [0, 1, 2, 0, 2, 3];
        assert_eq!(renderer.upload_mesh_draws_with_prefix(&plane, &indices, Vec::new(), plane.len()).unwrap(), 0);
        renderer.set_mesh_previous_positions(&previous).unwrap();
        assert_eq!(
            renderer.upload_mesh_draws_with_prefix(&plane, &indices, Vec::new(), plane.len()).unwrap(),
            std::mem::size_of_val(previous.as_slice())
        );
        let mut extended = plane;
        extended[3].position[0] += 2.;
        renderer.upload_mesh_draws_with_prefix(&extended, &indices, Vec::new(), 3).unwrap();
        let bounds = renderer.mesh_buffers.as_ref().unwrap().draws[0].bounds;
        assert_eq!(bounds.1.x, extended[3].position[0]);
        renderer.upload_mesh_draws_with_prefix(&plane, &indices, Vec::new(), 0).unwrap();
        renderer.set_environment(None, 1.).unwrap();
        renderer.set_ambient_intensity(0.).unwrap();
        renderer.set_tone_mapper(ToneMapper::Linear);
        let point = PointLight::from_lumens(Vec3::new(0., 0., 1.2), Vec3::ONE, 4. * std::f32::consts::PI * 1000., 100.)
            .unwrap();
        renderer.set_point_light(Some(point)).unwrap();
        let near = spot_capture(&mut renderer)[32 * 256 + 32 * 4];
        renderer.set_point_light(Some(PointLight { position: Vec3::new(0., 0., 3.2), ..point })).unwrap();
        let far = spot_capture(&mut renderer)[32 * 256 + 32 * 4];
        assert!(
            u16::from(near) > u16::from(far) * 3 && u16::from(near) < u16::from(far) * 5,
            "point illumination should follow inverse-square falloff, got {near} and {far}"
        );
        renderer.set_point_light(None).unwrap();
        renderer.set_tone_mapper(ToneMapper::Filmic);
        renderer.set_ambient_intensity(1.).unwrap();
        renderer.set_environment(Some(&bake), 1.).unwrap();
        renderer
            .set_auto_exposure(Some(AutoExposureConfig {
                brighten_speed: 100.,
                darken_speed: 100.,
                ..Default::default()
            }))
            .unwrap();
        renderer.set_exposure_delta_seconds(1.).unwrap();
        let adapted = spot_capture(&mut renderer);
        assert!(adapted[32 * 256 + 32 * 4] < white[32 * 256 + 32 * 4], "automatic exposure must affect tonemapping");
        renderer.set_auto_exposure(None).unwrap();
        assert_eq!(spot_capture(&mut renderer), white, "disabling adaptation must reset exposure");
        renderer.set_bloom(Some(BloomConfig { threshold: 0.1, knee: 0.05, intensity: 1. })).unwrap();
        let bloom = spot_capture(&mut renderer);
        assert!(bloom[32 * 256 + 3 * 4] > white[32 * 256 + 3 * 4], "bloom must spill onto the background");
        assert!(renderer.set_bloom(Some(BloomConfig { intensity: f32::NAN, ..Default::default() })).is_err());
        renderer.resize(32, 32).unwrap();
        renderer.resize(64, 64).unwrap();
        assert_eq!(spot_capture(&mut renderer), bloom, "bloom resize changed output");
        renderer.set_bloom(None).unwrap();
        assert_eq!(spot_capture(&mut renderer), white, "disabling bloom must restore output");
        renderer.set_color_grade(Some(ColorGrade { saturation: 0., ..Default::default() })).unwrap();
        let gray = spot_capture(&mut renderer);
        let center = 32 * 256 + 32 * 4;
        assert!(
            gray[center].abs_diff(gray[center + 1]) <= 1 && gray[center + 1].abs_diff(gray[center + 2]) <= 1,
            "zero saturation must produce grayscale"
        );
        assert!(renderer.set_color_grade(Some(ColorGrade { power: Vec3::ZERO, ..Default::default() })).is_err());
        assert_eq!(spot_capture(&mut renderer), gray);
        renderer.set_color_grade(None).unwrap();
        assert_eq!(spot_capture(&mut renderer), white, "disabling color grading must restore output");
        renderer
            .upload(&[BoxInstance {
                center: [-0.3, 0., -0.5],
                half_size: [0.12, 0.2, 0.08],
                material: [0.8, 0.8, 0.8, 0.],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        let no_ao = spot_capture(&mut renderer);
        renderer.set_ambient_occlusion(Some(AmbientOcclusionConfig { radius: 0.8, strength: 3., bias: 0. })).unwrap();
        let ao = spot_capture(&mut renderer);
        assert!(
            ao.as_chunks::<4>()
                .0
                .iter()
                .zip(no_ao.as_chunks::<4>().0.iter())
                .any(|(a, b)| u16::from(a[0]) + 2 < u16::from(b[0])),
            "occlusion must darken nearby surfaces"
        );
        assert!(renderer
            .set_ambient_occlusion(Some(AmbientOcclusionConfig { radius: f32::NAN, ..Default::default() }))
            .is_err());
        renderer.set_ambient_occlusion(None).unwrap();
        assert_eq!(spot_capture(&mut renderer), no_ao);
        renderer.upload(&[]).unwrap();
        assert!(renderer.set_environment(Some(&bake), f32::NAN).is_err());
        let after_invalid = spot_capture(&mut renderer);
        assert!(
            after_invalid == white,
            "invalid environment changed {} bytes, max delta {}, first {:?}",
            after_invalid.iter().zip(&white).filter(|(a, b)| a != b).count(),
            after_invalid.iter().zip(&white).map(|(a, b)| a.abs_diff(*b)).max().unwrap(),
            after_invalid.iter().zip(&white).enumerate().find(|(_, (a, b))| a != b)
        );
        renderer.set_environment(Some(&bake), 2.).unwrap();
        assert!(spot_capture(&mut renderer)[32 * 256 + 32 * 4] > white[32 * 256 + 32 * 4]);
        renderer.set_environment(None, 1.).unwrap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn shadow_cache_tracks_geometry_and_sun() {
        let gpu = GpuContext::headless().unwrap();
        let output = gpu
            .device
            .create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8Unorm, 64, 64).unwrap();
        let camera = Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::ZERO };
        let render = |renderer: &mut ForwardRenderer| {
            let mut frame = renderer.frame(&output);
            frame.begin_frame(camera).unwrap();
            frame.execute(&RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
        };
        assert!(renderer.shadow_map_key.is_none());
        render(&mut renderer);
        let key = renderer.shadow_map_key.unwrap();
        render(&mut renderer);
        assert_eq!(renderer.shadow_map_key, Some(key));
        renderer
            .upload(&[BoxInstance {
                center: [0.; 3],
                half_size: [1.; 3],
                material: [1.; 4],
                rotation: [0., 0., 0., 1.],
            }])
            .unwrap();
        assert!(renderer.shadow_map_key.is_none());
        render(&mut renderer);
        renderer.set_sun_light(Vec3::Y, Vec3::ONE).unwrap();
        render(&mut renderer);
        assert_ne!(renderer.shadow_map_key, Some(key));
        renderer.upload_mesh(&[], &[]).unwrap();
        assert!(renderer.shadow_map_key.is_none());
    }
}

#[cfg(test)]
mod spot_shadow_geometry_tests {
    use super::*;

    #[test]
    fn shadow_config_rejects_nonfinite_and_out_of_range_bias() {
        let config = SpotShadowConfig::default();
        assert!(valid_spot_shadow_config(config));
        assert!(!valid_spot_shadow_config(SpotShadowConfig { depth_bias: f32::NAN, ..config }));
        assert!(!valid_spot_shadow_config(SpotShadowConfig { normal_bias: 2., ..config }));
        assert!(!valid_spot_shadow_config(SpotShadowConfig { filter_radius: 4, ..config }));
    }

    #[test]
    fn only_projection_changes_invalidate_spot_shadow_geometry() {
        let light = SpotLight {
            position: glam::Vec3::ZERO,
            direction: glam::Vec3::Z,
            radiance: glam::Vec3::ONE,
            range: 10.,
            inner_angle: 0.3,
            outer_angle: 0.6,
        };
        let shading = SpotLight { radiance: glam::Vec3::splat(2.), inner_angle: 0.4, ..light };
        assert_eq!(spot_shadow_geometry(Some(light)), spot_shadow_geometry(Some(shading)));
        for changed in [
            SpotLight { position: glam::Vec3::X, ..light },
            SpotLight { direction: glam::Vec3::Y, ..light },
            SpotLight { range: 11., ..light },
            SpotLight { outer_angle: 0.7, ..light },
        ] {
            assert_ne!(spot_shadow_geometry(Some(light)), spot_shadow_geometry(Some(changed)));
        }
        assert_ne!(spot_shadow_geometry(Some(light)), spot_shadow_geometry(None));
    }
}
