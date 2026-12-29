//! Bridge imported glTF skin data to the GPU skinning pipeline.
use crate::{
    skinning::{GpuSkinning, SkinVertex},
    GpuContext, GpuError, MeshVertex,
};
use glam::{Mat4, Vec3};
use gv_animation::{
    blend_space::{BlendSpace1D, BlendSpace2D, BlendSpaceScratch},
    ik::{Constraint, ConstraintScratch},
    skeleton_lod::{AnimationLodSet, SkeletonLod},
    state_machine::{AnimationMachine, PoseScratch},
    AnimationClip, Playback, Skeleton, SkinBinding, Transform,
};
use gv_assets::{gltf_skeleton::ImportedSkinnedGeometry, mesh::Mesh};
use std::sync::{Arc, Mutex};

pub struct ImportedSkinning {
    /// Rest geometry and material sections for the forward renderer.
    pub mesh: Mesh,
    pub gpu: GpuSkinning,
    skeleton: Skeleton,
    binding: SkinBinding,
    joint_bounds: Vec<Option<(Vec3, Vec3)>>,
    current_bounds: Mutex<(Vec3, Vec3)>,
    scratch: Mutex<SkinScratch>,
    identity: Arc<()>,
}

/// Reduced CPU evaluation for a skin with an existing GPU vertex buffer.
/// The palette is expanded to the original joint slots for GPU dispatch.
pub struct PreparedSkinLod<'a> {
    skin: &'a ImportedSkinning,
    layout: &'a SkeletonLod,
    binding: SkinBinding,
    source_to_reduced: Vec<usize>,
    pose: Vec<Transform>,
    palette: Vec<Mat4>,
    bounds: Vec<Option<(Vec3, Vec3)>>,
}

/// Owned evaluation state for tools that store the skin and LOD separately.
pub struct SkinLodEvaluator {
    identity: Arc<()>,
    layout: SkeletonLod,
    binding: SkinBinding,
    source_to_reduced: Vec<usize>,
    bounds: Vec<Option<(Vec3, Vec3)>>,
    pose: Vec<Transform>,
    palette: Vec<Mat4>,
}

impl SkinLodEvaluator {
    pub fn layout(&self) -> &SkeletonLod {
        &self.layout
    }

    /// Evaluate a reduced clip on the skin used to prepare this evaluator.
    pub fn update(
        &mut self,
        skin: &ImportedSkinning,
        queue: &wgpu::Queue,
        clip: &AnimationClip,
        time: f32,
        playback: Playback,
    ) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.identity, &skin.identity) {
            return Err(GpuError::Frame("skin LOD belongs to another skin"));
        }
        clip.sample_into(self.layout.skeleton(), time, playback, &mut self.pose)
            .map_err(|_| GpuError::Frame("invalid reduced skin clip"))?;
        let pose = std::mem::take(&mut self.pose);
        let result = self.upload_pose(skin, queue, &pose);
        self.pose = pose;
        result
    }

    /// Upload a reduced local pose produced by a gameplay animation system.
    pub fn update_pose(
        &mut self,
        skin: &ImportedSkinning,
        queue: &wgpu::Queue,
        pose: &[Transform],
    ) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.identity, &skin.identity) {
            return Err(GpuError::Frame("skin LOD belongs to another skin"));
        }
        self.upload_pose(skin, queue, pose)
    }

    fn upload_pose(
        &mut self,
        skin: &ImportedSkinning,
        queue: &wgpu::Queue,
        pose: &[Transform],
    ) -> Result<(), GpuError> {
        let palette = &mut self.palette;
        self.binding
            .palette_into(self.layout.skeleton(), pose, palette)
            .map_err(|_| GpuError::Frame("invalid reduced skin palette"))?;
        self.upload_palette(skin, queue, &self.palette)
    }

    fn upload_palette(&self, skin: &ImportedSkinning, queue: &wgpu::Queue, palette: &[Mat4]) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.identity, &skin.identity) || palette.len() != self.layout.source_indices().len() {
            return Err(GpuError::Frame("incompatible reduced skin palette"));
        }
        let bounds = animated_bounds(&self.bounds, palette)?;
        let mut current = skin.current_bounds.lock().map_err(|_| GpuError::Frame("skin bounds poisoned"))?;
        skin.gpu.update_remapped_palette(queue, palette, &self.source_to_reduced)?;
        *current = bounds;
        Ok(())
    }
}

/// GPU bridge for a gameplay animator. Prepare once per skin and animation
/// set, then upload the selected pose after each gameplay evaluation.
#[cfg(feature = "gameplay-lod")]
pub struct GameplaySkinLods {
    source: Arc<AnimationLodSet>,
    levels: Vec<SkinLodEvaluator>,
    skin_identity: Arc<()>,
    matching_bindings: Vec<bool>,
    interpolation: Vec<Transform>,
    uploaded: Option<(Arc<()>, u64, u64)>,
}

#[cfg(feature = "gameplay-lod")]
impl GameplaySkinLods {
    pub fn new(skin: &ImportedSkinning, animator: &gv_gameplay::animation_lod::LodAnimator) -> Result<Self, GpuError> {
        let source = Arc::clone(animator.source());
        let mut levels = Vec::new();
        let mut matching_bindings = Vec::new();
        while let Some(level) = source.level(levels.len()) {
            let evaluator = skin.create_lod_evaluator(&level.layout)?;
            matching_bindings.push(evaluator.binding.inverse_bind() == level.binding.inverse_bind());
            levels.push(evaluator);
        }
        Ok(Self {
            source,
            levels,
            matching_bindings,
            skin_identity: Arc::clone(&skin.identity),
            uploaded: None,
            interpolation: Vec::new(),
        })
    }

    /// Upload an interpolated visual pose between published evaluations.
    /// Alpha is supplied by the render loop and must be in [0, 1].
    pub fn update_interpolated(
        &mut self,
        skin: &ImportedSkinning,
        queue: &wgpu::Queue,
        animator: &gv_gameplay::animation_lod::LodAnimator,
        alpha: f32,
    ) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.source, animator.source()) {
            return Err(GpuError::Frame("animation LOD set changed"));
        }
        animator
            .interpolated_pose(alpha, &mut self.interpolation)
            .map_err(|_| GpuError::Frame("invalid interpolated animation pose"))?;
        self.levels.get_mut(animator.level()).ok_or(GpuError::Frame("invalid skin LOD level"))?.update_pose(
            skin,
            queue,
            &self.interpolation,
        )?;
        self.uploaded = None;
        Ok(())
    }

    /// Upload the interpolated pose for a scheduled ECS character.
    pub fn update_scheduled(
        &mut self,
        skin: &ImportedSkinning,
        queue: &wgpu::Queue,
        world: &gv_ecs::World,
        system: &gv_gameplay::animation_lod::AnimationLodSystem,
        entity: gv_ecs::Entity,
    ) -> Result<(), GpuError> {
        let animator = world
            .get::<gv_gameplay::animation_lod::LodAnimator>(entity)
            .ok_or(GpuError::Frame("missing animation LOD character"))?;
        let alpha = system.interpolation_alpha(entity).ok_or(GpuError::Frame("character not scheduled"))?;
        self.update_interpolated(skin, queue, animator, alpha)
    }

    /// The animator must have evaluated at least once and use the same set.
    pub fn update(
        &mut self,
        skin: &ImportedSkinning,
        queue: &wgpu::Queue,
        animator: &gv_gameplay::animation_lod::LodAnimator,
    ) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.source, animator.source()) {
            return Err(GpuError::Frame("animation LOD set changed"));
        }
        if !Arc::ptr_eq(&self.skin_identity, &skin.identity) {
            return Err(GpuError::Frame("skin LOD belongs to another skin"));
        }
        let (identity, revision) = animator.publication();
        let generation = skin.gpu.generation();
        if self
            .uploaded
            .as_ref()
            .is_some_and(|(id, rev, gpu_rev)| Arc::ptr_eq(id, identity) && *rev == revision && *gpu_rev == generation)
        {
            return Ok(());
        }
        let level = animator.level();
        let evaluator = self.levels.get_mut(level).ok_or(GpuError::Frame("invalid skin LOD level"))?;
        if self.matching_bindings[level] {
            evaluator.upload_palette(skin, queue, animator.palette())?;
        } else {
            evaluator.update_pose(skin, queue, animator.pose())?;
        }
        self.uploaded = Some((Arc::clone(identity), revision, skin.gpu.generation()));
        Ok(())
    }
}

/// Distance-selected GPU skin evaluation. Each level shares the original mesh
/// and retains its own reduced CPU binding and scratch buffers.
pub struct PreparedSkinLods<'a> {
    levels: Vec<PreparedSkinLod<'a>>,
    source: &'a AnimationLodSet,
    current: usize,
}

impl PreparedSkinLods<'_> {
    pub fn current_level(&self) -> usize {
        self.current
    }

    /// Select a level using hysteresis, evaluate its clip and upload the pose.
    /// Failed updates leave the selected level unchanged.
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        distance: f32,
        time: f32,
        playback: Playback,
    ) -> Result<usize, GpuError> {
        let next =
            self.source.select(self.current, distance).map_err(|_| GpuError::Frame("invalid skin LOD distance"))?;
        let clip = &self.source.level(next).ok_or(GpuError::Frame("missing skin LOD"))?.clip;
        self.levels[next].update(queue, clip, time, playback)?;
        self.current = next;
        Ok(next)
    }
}

impl PreparedSkinLod<'_> {
    /// Sample a clip already reduced using this layout and upload its palette.
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        clip: &AnimationClip,
        time: f32,
        playback: Playback,
    ) -> Result<(), GpuError> {
        clip.sample_into(self.layout.skeleton(), time, playback, &mut self.pose)
            .map_err(|_| GpuError::Frame("invalid reduced skin clip"))?;
        self.binding
            .palette_into(self.layout.skeleton(), &self.pose, &mut self.palette)
            .map_err(|_| GpuError::Frame("invalid reduced skin palette"))?;
        let bounds = animated_bounds(&self.bounds, &self.palette)?;
        let mut current = self.skin.current_bounds.lock().map_err(|_| GpuError::Frame("skin bounds poisoned"))?;
        self.skin.gpu.update_remapped_palette(queue, &self.palette, &self.source_to_reduced)?;
        *current = bounds;
        Ok(())
    }
}

#[derive(Default)]
struct SkinScratch {
    pose: Vec<Transform>,
    blended: Vec<Transform>,
    models: Vec<Mat4>,
    machine: PoseScratch,
    blend_space: BlendSpaceScratch,
    constraints: ConstraintScratch,
    palette: Vec<Mat4>,
}

impl ImportedSkinning {
    /// Estimate the exact persistent GPU buffer payload before importing a skin.
    pub fn estimated_gpu_memory_bytes(geometry: &ImportedSkinnedGeometry) -> Result<u64, GpuError> {
        GpuSkinning::estimated_gpu_memory_bytes(
            geometry.mesh.vertices.len(),
            geometry.skin.skeleton.skeleton.joints().len(),
        )
        .ok_or(GpuError::Frame("skin GPU payload size overflow"))
    }

    /// Persistent GPU buffer payload owned by this imported skin.
    pub fn gpu_memory_bytes(&self) -> u64 {
        self.gpu.gpu_memory_bytes()
    }

    /// Consume imported geometry and upload its joint influences and rest palette.
    pub fn new(context: &GpuContext, geometry: ImportedSkinnedGeometry) -> Result<Self, GpuError> {
        let ImportedSkinnedGeometry { mesh, skin } = geometry;
        let vertices = skin_vertices(&mesh, &skin.influences)?;
        let skeleton = skin.skeleton.skeleton;
        let binding = skin.skeleton.binding;
        let palette = binding
            .palette(&skeleton, &skeleton.rest_pose())
            .map_err(|_| GpuError::Frame("invalid imported rest palette"))?;
        let joint_bounds = joint_bounds(&vertices, palette.len())?;
        let current_bounds = Mutex::new(animated_bounds(&joint_bounds, &palette)?);
        let gpu = GpuSkinning::new(context, &vertices, &palette)?;
        Ok(Self {
            mesh,
            gpu,
            skeleton,
            binding,
            joint_bounds,
            current_bounds,
            scratch: Mutex::default(),
            identity: Arc::new(()),
        })
    }

    /// Create owned LOD state that can be stored alongside this skin.
    pub fn create_lod_evaluator(&self, layout: &SkeletonLod) -> Result<SkinLodEvaluator, GpuError> {
        let prepared = self.prepare_lod(layout)?;
        Ok(SkinLodEvaluator {
            identity: Arc::clone(&self.identity),
            layout: layout.clone(),
            binding: prepared.binding,
            source_to_reduced: prepared.source_to_reduced,
            bounds: prepared.bounds,
            pose: prepared.pose,
            palette: prepared.palette,
        })
    }

    /// Prepare all levels against this skin's inverse binds.
    pub fn prepare_lods<'a>(&'a self, source: &'a AnimationLodSet) -> Result<PreparedSkinLods<'a>, GpuError> {
        let mut levels = Vec::new();
        while let Some(level) = source.level(levels.len()) {
            levels.push(self.prepare_lod(&level.layout)?);
        }
        if levels.is_empty() {
            return Err(GpuError::Frame("empty skin LOD set"));
        }
        Ok(PreparedSkinLods { levels, source, current: 0 })
    }

    /// Prepare a reduced layout once for this skin. All original joints must
    /// have a retained ancestor so the existing GPU vertex indices remain valid.
    pub fn prepare_lod<'a>(&'a self, layout: &'a SkeletonLod) -> Result<PreparedSkinLod<'a>, GpuError> {
        let binding = layout
            .reduce_binding(&self.skeleton, &self.binding)
            .map_err(|_| GpuError::Frame("incompatible skin LOD"))?;
        let mut source_to_reduced = Vec::new();
        source_to_reduced
            .try_reserve_exact(self.skeleton.joints().len())
            .map_err(|_| GpuError::Frame("skin LOD remap allocation failed"))?;
        for i in 0..self.skeleton.joints().len() {
            source_to_reduced.push(layout.skin_index(i).ok_or(GpuError::Frame("unmapped skin LOD joint"))?);
        }
        let mut bounds = Vec::new();
        bounds
            .try_reserve_exact(layout.source_indices().len())
            .map_err(|_| GpuError::Frame("skin LOD bounds allocation failed"))?;
        bounds.resize(layout.source_indices().len(), None::<(Vec3, Vec3)>);
        for (source, &target) in source_to_reduced.iter().enumerate() {
            if let Some((min, max)) = self.joint_bounds[source] {
                bounds[target] = Some(bounds[target].map_or((min, max), |(lo, hi)| (lo.min(min), hi.max(max))));
            }
        }
        Ok(PreparedSkinLod {
            skin: self,
            layout,
            binding,
            source_to_reduced,
            bounds,
            pose: Vec::new(),
            palette: Vec::new(),
        })
    }

    pub fn skeleton(&self) -> &Skeleton {
        &self.skeleton
    }

    /// Conservative bounds for the most recently uploaded palette.
    pub fn current_bounds(&self) -> Result<(Vec3, Vec3), GpuError> {
        self.current_bounds.lock().map(|bounds| *bounds).map_err(|_| GpuError::Frame("skin bounds poisoned"))
    }

    fn upload_palette(&self, queue: &wgpu::Queue, palette: &[Mat4]) -> Result<(Vec3, Vec3), GpuError> {
        let bounds = animated_bounds(&self.joint_bounds, palette)?;
        let mut current = self.current_bounds.lock().map_err(|_| GpuError::Frame("skin bounds poisoned"))?;
        self.gpu.update_palette(queue, palette)?;
        *current = bounds;
        Ok(bounds)
    }

    /// Build the forward renderer's rest vertices, preserving material attributes.
    pub fn render_vertices(&self) -> Vec<MeshVertex> {
        self.mesh
            .vertices
            .iter()
            .map(|v| MeshVertex {
                position: v.position.to_array(),
                normal: v.normal.to_array(),
                material: [v.color.x, v.color.y, v.color.z, 0.],
                uv: v.uv.to_array(),
                alpha: v.alpha,
                double_sided: u32::from(v.double_sided),
                emissive: v.emissive.to_array(),
                pbr: v.pbr,
                uv_mr: v.uv_mr.to_array(),
                uv_emissive: v.uv_emissive.to_array(),
                uv_normal: v.uv_normal.to_array(),
                uv_occlusion: v.uv_occlusion.to_array(),
                map_factors: v.map_factors,
            })
            .collect()
    }

    /// Upload a model-space palette for a pose in this skeleton's joint order.
    pub fn update_pose(&self, queue: &wgpu::Queue, pose: &[Transform]) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        self.upload_pose(queue, pose, &mut scratch.palette)
    }

    /// Upload cached model-space joints in the supplied skeleton's order.
    /// The mesh's own inverse binds are applied before GPU upload.
    pub fn update_model_matrices(
        &self,
        queue: &wgpu::Queue,
        skeleton: &Skeleton,
        models: &[Mat4],
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        self.binding
            .palette_from_models_into(skeleton, models, &mut scratch.palette)
            .map_err(|_| GpuError::Frame("invalid imported model matrices"))?;
        self.upload_palette(queue, &scratch.palette).map(|_| ())
    }

    /// Upload cached joints and return conservative bounds for forward culling.
    pub fn update_model_matrices_with_bounds(
        &self,
        queue: &wgpu::Queue,
        skeleton: &Skeleton,
        models: &[Mat4],
    ) -> Result<(Vec3, Vec3), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        self.binding
            .palette_from_models_into(skeleton, models, &mut scratch.palette)
            .map_err(|_| GpuError::Frame("invalid imported model matrices"))?;
        self.upload_palette(queue, &scratch.palette)
    }

    /// Apply ordered model-space IK constraints to a local pose before uploading it.
    pub fn update_constrained_pose(
        &self,
        queue: &wgpu::Queue,
        pose: &[Transform],
        constraints: &[Constraint],
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { blended, palette, constraints: evaluation, .. } = &mut *scratch;
        gv_animation::ik::apply_constraints_into(&self.skeleton, pose, constraints, blended, evaluation)
            .map_err(|_| GpuError::Frame("invalid skin constraints"))?;
        self.upload_pose(queue, blended, palette)
    }

    /// Blend two local poses in skeleton order and upload the result.
    /// An optional joint mask scales the blend weight per joint.
    pub fn update_blended_poses(
        &self,
        queue: &wgpu::Queue,
        a: &[Transform],
        b: &[Transform],
        weight: f32,
        mask: Option<&[f32]>,
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { blended, palette, .. } = &mut *scratch;
        gv_animation::blend_poses_into(a, b, weight, mask, blended)
            .map_err(|_| GpuError::Frame("invalid blended skin poses"))?;
        self.upload_pose(queue, blended, palette)
    }

    /// Advance a runtime state machine and upload its pose using reusable storage.
    /// A GPU upload error can occur after the machine has advanced.
    pub fn advance_machine(
        &self,
        queue: &wgpu::Queue,
        machine: &mut AnimationMachine,
        seconds: f32,
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { pose, palette, machine: evaluation, .. } = &mut *scratch;
        machine
            .advance_into(seconds, &self.skeleton, pose, evaluation)
            .map_err(|_| GpuError::Frame("invalid animation machine advance"))?;
        self.upload_pose(queue, pose, palette)
    }

    /// Sample a locomotion blend space at a normalized phase and upload its pose.
    pub fn update_blend_space_1d(
        &self,
        queue: &wgpu::Queue,
        space: &BlendSpace1D,
        position: f32,
        phase: f32,
        playback: Playback,
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { pose, palette, blend_space, .. } = &mut *scratch;
        space
            .sample_into(&self.skeleton, position, phase, playback, pose, blend_space)
            .map_err(|_| GpuError::Frame("invalid 1D blend space sample"))?;
        self.upload_pose(queue, pose, palette)
    }

    /// Sample a directional blend space at a normalized phase and upload its pose.
    pub fn update_blend_space_2d(
        &self,
        queue: &wgpu::Queue,
        space: &BlendSpace2D,
        position: glam::Vec2,
        phase: f32,
        playback: Playback,
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { pose, palette, blend_space, .. } = &mut *scratch;
        space
            .sample_into(&self.skeleton, position, phase, playback, pose, blend_space)
            .map_err(|_| GpuError::Frame("invalid 2D blend space sample"))?;
        self.upload_pose(queue, pose, palette)
    }

    /// Sample a clip for this skeleton and upload the resulting palette.
    pub fn update_clip(
        &self,
        queue: &wgpu::Queue,
        clip: &AnimationClip,
        time: f32,
        playback: Playback,
    ) -> Result<(), GpuError> {
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { pose, palette, .. } = &mut *scratch;
        clip.sample_into(&self.skeleton, time, playback, pose)
            .map_err(|_| GpuError::Frame("invalid imported clip sample"))?;
        self.upload_pose(queue, pose, palette)
    }

    /// Sample a clip, apply one world root transform, and upload its palette and bounds.
    pub fn update_clip_with_root_transform(
        &self,
        queue: &wgpu::Queue,
        clip: &AnimationClip,
        time: f32,
        playback: Playback,
        root: Transform,
    ) -> Result<(), GpuError> {
        let matrix = root.matrix();
        if !matrix.is_finite() || root.scale.min_element() <= 0. || !root.rotation.is_normalized() {
            return Err(GpuError::Frame("invalid imported skin root transform"));
        }
        let mut scratch = self.scratch.lock().map_err(|_| GpuError::Frame("skin scratch poisoned"))?;
        let SkinScratch { pose, models, palette, .. } = &mut *scratch;
        clip.sample_into(&self.skeleton, time, playback, pose)
            .map_err(|_| GpuError::Frame("invalid imported clip sample"))?;
        self.skeleton.model_matrices_into(pose, models).map_err(|_| GpuError::Frame("invalid imported clip pose"))?;
        for model in models.iter_mut() {
            *model = matrix * *model;
        }
        self.binding
            .palette_from_models_into(&self.skeleton, models, palette)
            .map_err(|_| GpuError::Frame("invalid transformed imported palette"))?;
        self.upload_palette(queue, palette).map(|_| ())
    }

    fn upload_pose(&self, queue: &wgpu::Queue, pose: &[Transform], palette: &mut Vec<Mat4>) -> Result<(), GpuError> {
        self.binding
            .palette_into(&self.skeleton, pose, palette)
            .map_err(|_| GpuError::Frame("invalid imported pose"))?;
        self.upload_palette(queue, palette).map(|_| ())
    }
}

// Each influenced vertex lies inside its joint's rest-space box. A weighted
// skinning result lies inside the AABB enclosing the transformed boxes.
fn joint_bounds(vertices: &[SkinVertex], count: usize) -> Result<Vec<Option<(Vec3, Vec3)>>, GpuError> {
    let mut bounds = Vec::new();
    bounds.try_reserve_exact(count).map_err(|_| GpuError::Frame("skin bounds allocation failed"))?;
    bounds.resize(count, None::<(Vec3, Vec3)>);
    for vertex in vertices {
        let point = Vec3::from_slice(&vertex.position[..3]);
        if !point.is_finite() || vertex.weights.iter().any(|w| !w.is_finite() || *w < 0.) {
            return Err(GpuError::Frame("invalid skin bounds vertex"));
        }
        for (&joint, &weight) in vertex.joints.iter().zip(&vertex.weights) {
            let slot = bounds.get_mut(joint as usize).ok_or(GpuError::Frame("invalid skin bounds joint"))?;
            if weight > 0. {
                *slot = Some(slot.map_or((point, point), |(min, max)| (min.min(point), max.max(point))));
            }
        }
    }
    Ok(bounds)
}

fn animated_bounds(bounds: &[Option<(Vec3, Vec3)>], palette: &[Mat4]) -> Result<(Vec3, Vec3), GpuError> {
    if bounds.len() != palette.len() {
        return Err(GpuError::Frame("invalid skin bounds palette"));
    }
    let mut result = None::<(Vec3, Vec3)>;
    for (bound, matrix) in bounds.iter().zip(palette) {
        if let Some((min, max)) = *bound {
            for corner in 0..8 {
                let point = matrix.transform_point3(Vec3::new(
                    if corner & 1 == 0 { min.x } else { max.x },
                    if corner & 2 == 0 { min.y } else { max.y },
                    if corner & 4 == 0 { min.z } else { max.z },
                ));
                if !point.is_finite() {
                    return Err(GpuError::Frame("invalid animated bounds"));
                }
                result = Some(result.map_or((point, point), |(lo, hi)| (lo.min(point), hi.max(point))));
            }
        }
    }
    let (min, max) = result.ok_or(GpuError::Frame("empty animated bounds"))?;
    // Allow for rounding in GPU matrix multiplication and weighted sums.
    let padding = min.abs().max(max.abs()).max(Vec3::ONE) * (8. * f32::EPSILON);
    let bounds = (min - padding, max + padding);
    if !bounds.0.is_finite() || !bounds.1.is_finite() {
        return Err(GpuError::Frame("animated bounds overflow"));
    }
    Ok(bounds)
}

fn skin_vertices(
    mesh: &Mesh,
    influences: &[gv_assets::gltf_skeleton::SkinInfluence],
) -> Result<Vec<SkinVertex>, GpuError> {
    if mesh.vertices.len() != influences.len() {
        return Err(GpuError::Frame("skin influence count differs from vertex count"));
    }
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(mesh.vertices.len()).map_err(|_| GpuError::Frame("skin source allocation failed"))?;
    for (v, skin) in mesh.vertices.iter().zip(influences) {
        vertices.push(SkinVertex {
            position: v.position.extend(1.).to_array(),
            normal: v.normal.extend(0.).to_array(),
            joints: skin.joints.map(u32::from),
            weights: skin.weights,
        });
    }
    Ok(vertices)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r#"{
      "asset":{"version":"2.0"},
      "nodes":[{},{"mesh":0,"skin":0}],"skins":[{"joints":[0]}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}}]}],
      "buffers":[{"byteLength":60,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAA/wAAAP8AAAD/AAAA"}],
      "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12},{"buffer":0,"byteOffset":48,"byteLength":12}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
        {"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},
        {"bufferView":2,"componentType":5121,"normalized":true,"count":3,"type":"VEC4"}
      ]
    }"#;

    #[test]
    fn animated_bounds_cover_transformed_influences() {
        let vertices = [SkinVertex {
            position: [1., 2., 3., 1.],
            normal: [0., 1., 0., 0.],
            joints: [0, 1, 0, 0],
            weights: [0.5, 0.5, 0., 0.],
        }];
        let bounds = joint_bounds(&vertices, 2).unwrap();
        let palette = [Mat4::from_translation(Vec3::X * 4.), Mat4::from_translation(-Vec3::X * 4.)];
        let (min, max) = animated_bounds(&bounds, &palette).unwrap();
        assert!(min.cmple(Vec3::new(-3., 2., 3.)).all());
        assert!(max.cmpge(Vec3::new(5., 2., 3.)).all());
        assert!(animated_bounds(&bounds, &palette[..1]).is_err());
        assert!(animated_bounds(&bounds, &[Mat4::NAN, Mat4::IDENTITY]).is_err());
    }

    #[test]
    fn bounds_enclose_blended_rotated_and_scaled_vertices() {
        let vertices = [
            SkinVertex {
                position: [2., -1., 3., 1.],
                normal: [0., 1., 0., 0.],
                joints: [0, 1, 0, 0],
                weights: [0.25, 0.75, 0., 0.],
            },
            SkinVertex {
                position: [-4., 2., 1., 1.],
                normal: [0., 1., 0., 0.],
                joints: [0, 1, 0, 0],
                weights: [0.8, 0.2, 0., 0.],
            },
        ];
        let palette = [
            Mat4::from_scale_rotation_translation(Vec3::new(2., 1., 0.5), glam::Quat::from_rotation_y(0.7), Vec3::X),
            Mat4::from_rotation_z(1.2) * Mat4::from_translation(Vec3::Y * 5.),
        ];
        let (min, max) = animated_bounds(&joint_bounds(&vertices, 2).unwrap(), &palette).unwrap();
        for vertex in vertices {
            let point = Vec3::from_slice(&vertex.position[..3]);
            let blended = palette[0].transform_point3(point) * vertex.weights[0]
                + palette[1].transform_point3(point) * vertex.weights[1];
            assert!(blended.cmpge(min).all() && blended.cmple(max).all());
        }
    }

    #[test]
    fn imported_influences_match_vertex_order() {
        let geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let vertices = skin_vertices(&geometry.mesh, &geometry.skin.influences).unwrap();
        assert_eq!(vertices.len(), 3);
        assert_eq!(vertices[1].position, [1., 0., 0., 1.]);
        assert_eq!(vertices[1].weights, [1., 0., 0., 0.]);
        assert!(skin_vertices(&geometry.mesh, &geometry.skin.influences[..2]).is_err());
    }

    #[cfg(feature = "gameplay-lod")]
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn gameplay_lod_bridge_uploads_selected_pose() {
        use gv_animation::skeleton_lod::LodDistances;
        use gv_gameplay::animation_lod::LodAnimator;
        let gpu = GpuContext::headless().unwrap();
        let geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let skin = ImportedSkinning::new(&gpu, geometry).unwrap();
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let source = Arc::new(
            AnimationLodSet::new(
                skin.skeleton(),
                &clip,
                &skin.binding,
                &[vec![0], vec![0]],
                LodDistances::new(vec![(20., 15.)]).unwrap(),
            )
            .unwrap(),
        );
        let mut animator = LodAnimator::new(source, 0.).unwrap();
        let mut bridge = GameplaySkinLods::new(&skin, &animator).unwrap();
        assert!(bridge.update(&skin, &gpu.queue, &animator).is_err());
        animator.evaluate(25., 0.1).unwrap();
        bridge.update(&skin, &gpu.queue, &animator).unwrap();
        assert_eq!(animator.level(), 1);
        bridge.update(&skin, &gpu.queue, &animator).unwrap();
        assert!(bridge.update_interpolated(&skin, &gpu.queue, &animator, f32::NAN).is_err());
        bridge.update_interpolated(&skin, &gpu.queue, &animator, 0.5).unwrap();
        bridge.update(&skin, &gpu.queue, &animator).unwrap();
        let generation = skin.gpu.generation();
        bridge.update(&skin, &gpu.queue, &animator).unwrap();
        assert_eq!(skin.gpu.generation(), generation);
        skin.update_pose(&gpu.queue, &skin.skeleton().rest_pose()).unwrap();
        bridge.update(&skin, &gpu.queue, &animator).unwrap();
        assert_eq!(skin.gpu.generation(), generation + 2);
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        world.insert(entity, gv_gameplay::animation_lod::LodAnimator::new(Arc::clone(animator.source()), 0.5).unwrap());
        let mut system = gv_gameplay::animation_lod::AnimationLodSystem::default();
        assert!(bridge.update_scheduled(&skin, &gpu.queue, &world, &system, entity).is_err());
        system.step(&mut world, Vec3::ZERO, 0., 1).unwrap();
        system.step(&mut world, Vec3::ZERO, 0.25, 1).unwrap();
        assert_eq!(system.interpolation_alpha(entity), Some(0.5));
        bridge.update_scheduled(&skin, &gpu.queue, &world, &system, entity).unwrap();
        let different = SkinBinding::from_inverse_bind(skin.skeleton(), vec![Mat4::from_translation(Vec3::X)]).unwrap();
        let source = Arc::new(
            AnimationLodSet::new(skin.skeleton(), &clip, &different, &[vec![0]], LodDistances::new(vec![]).unwrap())
                .unwrap(),
        );
        let mut different_animator = LodAnimator::new(source, 0.).unwrap();
        different_animator.evaluate(0., 0.).unwrap();
        let mut bridge = GameplaySkinLods::new(&skin, &different_animator).unwrap();
        assert_eq!(bridge.matching_bindings, vec![false]);
        bridge.update(&skin, &gpu.queue, &different_animator).unwrap();
        assert_eq!(bridge.levels[0].palette, skin.binding.palette(skin.skeleton(), different_animator.pose()).unwrap());
        let other = gv_gameplay::animation_lod::LodAnimator::new(Arc::clone(animator.source()), 0.).unwrap();
        assert!(bridge.update(&skin, &gpu.queue, &other).is_err());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn reduced_skin_dispatch_matches_retained_ancestor() {
        use gv_animation::{Joint, Keyframe};
        let gpu = GpuContext::headless().unwrap();
        let mut geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let skeleton = Skeleton::new(
            (0..3)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: if i == 0 { None } else { Some(0) },
                    rest: Transform::IDENTITY,
                })
                .collect(),
        )
        .unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        geometry.skin.skeleton.skeleton = skeleton;
        geometry.skin.skeleton.binding = binding;
        for influence in &mut geometry.skin.influences {
            influence.joints = [2, 0, 0, 0];
            influence.weights = [1., 0., 0., 0.];
        }
        let skin = ImportedSkinning::new(&gpu, geometry).unwrap();
        let layout = SkeletonLod::new(skin.skeleton(), &[1]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![
                vec![Keyframe { time: 0., local: Transform { translation: Vec3::X * 3., ..Transform::IDENTITY } }],
                vec![],
                vec![],
            ],
        )
        .unwrap();
        let reduced = layout.reduce_clip(&clip).unwrap();
        skin.prepare_lod(&layout).unwrap().update(&gpu.queue, &reduced, 0., Playback::Clamp).unwrap();
        assert!(skin.gpu.update_remapped_palette(&gpu.queue, &[Mat4::IDENTITY; 4], &[0, 0, 0]).is_err());
        assert!(skin.gpu.update_remapped_palette(&gpu.queue, &[Mat4::IDENTITY], &[0, 1, 0]).is_err());
        assert!(skin.gpu.update_remapped_palette(&gpu.queue, &[Mat4::IDENTITY], &[0]).is_err());
        let (min, max) = skin.current_bounds().unwrap();
        for vertex in &skin.mesh.vertices {
            let point = vertex.position + Vec3::X * 3.;
            assert!(point.cmpge(min).all() && point.cmple(max).all());
        }
        let size = (skin.mesh.vertices.len() * std::mem::size_of::<crate::skinning::SkinnedVertex>()) as u64;
        let read = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reduced skin readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        skin.gpu.dispatch(&mut encoder);
        encoder.copy_buffer_to_buffer(skin.gpu.output(), 0, &read, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let timeout = std::time::Duration::from_secs(20);
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(timeout) }).unwrap();
        rx.recv_timeout(timeout).unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range().unwrap();
        let vertices: &[crate::skinning::SkinnedVertex] = bytemuck::cast_slice(&mapped);
        for (vertex, original) in vertices.iter().zip(&skin.mesh.vertices) {
            assert!(Vec3::from_slice(&vertex.position[..3]).abs_diff_eq(original.position + Vec3::X * 3., 1e-5));
        }
        drop(mapped);
        read.unmap();
        // Switching back to the full palette must restore the identity joint map.
        let mut pose = skin.skeleton().rest_pose();
        pose[2].translation = Vec3::Y * 2.;
        skin.update_pose(&gpu.queue, &pose).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        skin.gpu.dispatch(&mut encoder);
        encoder.copy_buffer_to_buffer(skin.gpu.output(), 0, &read, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(timeout) }).unwrap();
        rx.recv_timeout(timeout).unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range().unwrap();
        let vertices: &[crate::skinning::SkinnedVertex] = bytemuck::cast_slice(&mapped);
        for (vertex, original) in vertices.iter().zip(&skin.mesh.vertices) {
            assert!(Vec3::from_slice(&vertex.position[..3]).abs_diff_eq(original.position + Vec3::Y * 2., 1e-5));
        }
        drop(mapped);
        read.unmap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn prepared_lod_uploads_existing_skin_palette() {
        let gpu = GpuContext::headless().unwrap();
        let geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let skin = ImportedSkinning::new(&gpu, geometry).unwrap();
        let layout = SkeletonLod::new(skin.skeleton(), &[0]).unwrap();
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let reduced = layout.reduce_clip(&clip).unwrap();
        let mut owned = skin.create_lod_evaluator(&layout).unwrap();
        owned.update(&skin, &gpu.queue, &reduced, 0., Playback::Loop).unwrap();
        owned.update_pose(&skin, &gpu.queue, &[Transform::IDENTITY]).unwrap();
        assert!(owned.update_pose(&skin, &gpu.queue, &[]).is_err());
        let other_geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let other = ImportedSkinning::new(&gpu, other_geometry).unwrap();
        assert!(owned.update(&other, &gpu.queue, &reduced, 0., Playback::Loop).is_err());
        let mut prepared = skin.prepare_lod(&layout).unwrap();
        prepared.update(&gpu.queue, &reduced, 0., Playback::Loop).unwrap();
        assert!(prepared.update(&gpu.queue, &reduced, f32::NAN, Playback::Loop).is_err());
        let set = AnimationLodSet::new(
            skin.skeleton(),
            &clip,
            &skin.binding,
            &[vec![0], vec![0]],
            gv_animation::skeleton_lod::LodDistances::new(vec![(20., 15.)]).unwrap(),
        )
        .unwrap();
        let mut levels = skin.prepare_lods(&set).unwrap();
        assert_eq!(levels.update(&gpu.queue, 25., 0., Playback::Loop).unwrap(), 1);
        assert_eq!(levels.update(&gpu.queue, 17., 0., Playback::Loop).unwrap(), 1);
        assert!(levels.update(&gpu.queue, 0., f32::NAN, Playback::Loop).is_err());
        assert_eq!(levels.current_level(), 1);
        assert_eq!(levels.update(&gpu.queue, 10., 0., Playback::Loop).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn cached_joint_models_reach_gpu_vertices() {
        let gpu = GpuContext::headless().unwrap();
        let geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let skin = ImportedSkinning::new(&gpu, geometry).unwrap();
        let mut pose = skin.skeleton().rest_pose();
        pose[0].translation += glam::Vec3::X * 2.;
        let models = skin.skeleton().model_matrices(&pose).unwrap();
        skin.update_model_matrices(&gpu.queue, skin.skeleton(), &models).unwrap();
        let (min, max) = skin.current_bounds().unwrap();
        assert!(min.x <= 2. && max.x >= 3.);
        let size = (skin.mesh.vertices.len() * std::mem::size_of::<crate::skinning::SkinnedVertex>()) as u64;
        let read = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imported skin readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        skin.gpu.dispatch(&mut encoder);
        encoder.copy_buffer_to_buffer(skin.gpu.output(), 0, &read, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let timeout = std::time::Duration::from_secs(20);
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(timeout) }).unwrap();
        rx.recv_timeout(timeout).unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range().unwrap();
        let vertices: &[crate::skinning::SkinnedVertex] = bytemuck::cast_slice(&mapped);
        for (vertex, original) in vertices.iter().zip(&skin.mesh.vertices) {
            assert!(
                glam::Vec3::from_slice(&vertex.position[..3]).abs_diff_eq(original.position + glam::Vec3::X * 2., 1e-5)
            );
        }
        drop(mapped);
        read.unmap();
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn imported_geometry_updates_forward_mesh() {
        use gv_render::RenderBackend;
        let gpu = GpuContext::headless().unwrap();
        let geometry = gv_assets::gltf_skeleton::import_skinned_primitive(SOURCE.as_bytes(), 0, 0, 0).unwrap();
        let skin = ImportedSkinning::new(&gpu, geometry).unwrap();
        skin.update_pose(&gpu.queue, &skin.skeleton().rest_pose()).unwrap();
        let models = skin.skeleton().model_matrices(&skin.skeleton().rest_pose()).unwrap();
        skin.update_model_matrices(&gpu.queue, skin.skeleton(), &models).unwrap();
        assert!(skin.update_model_matrices(&gpu.queue, skin.skeleton(), &[]).is_err());
        let a = skin.skeleton().rest_pose();
        let aim = Constraint::LookAt { joint: 0, local_axis: glam::Vec3::X, target: glam::Vec3::Y, weight: 1. };
        skin.update_constrained_pose(&gpu.queue, &a, &[aim]).unwrap();
        let invalid = Constraint::LookAt { joint: 99, local_axis: glam::Vec3::X, target: glam::Vec3::Y, weight: 1. };
        assert!(skin.update_constrained_pose(&gpu.queue, &a, &[invalid]).is_err());
        let mut b = a.clone();
        b[0].translation += glam::Vec3::X;
        skin.update_blended_poses(&gpu.queue, &a, &b, 0.5, Some(&[1.])).unwrap();
        assert!(skin.update_blended_poses(&gpu.queue, &a, &b, 2., None).is_err());
        let clip = AnimationClip::new(1., vec![vec![]]).unwrap();
        let state = gv_animation::state_machine::AnimationState { clip, playback: Playback::Loop, speed: 1. };
        let mut machine = AnimationMachine::new(vec![state], 0, skin.skeleton()).unwrap();
        skin.advance_machine(&gpu.queue, &mut machine, 0.1).unwrap();
        assert!(skin.advance_machine(&gpu.queue, &mut machine, f32::NAN).is_err());
        use gv_animation::blend_space::{BlendSample, BlendSample2D};
        let clip = || AnimationClip::new(1., vec![vec![]]).unwrap();
        let line = BlendSpace1D::new(
            vec![BlendSample { position: 0., clip: clip() }, BlendSample { position: 1., clip: clip() }],
            skin.skeleton(),
        )
        .unwrap();
        let plane = BlendSpace2D::new(
            vec![
                BlendSample2D { position: glam::Vec2::ZERO, clip: clip() },
                BlendSample2D { position: glam::Vec2::X, clip: clip() },
                BlendSample2D { position: glam::Vec2::Y, clip: clip() },
            ],
            vec![[0, 1, 2]],
            skin.skeleton(),
        )
        .unwrap();
        skin.update_blend_space_1d(&gpu.queue, &line, 0.5, 0.2, Playback::Loop).unwrap();
        skin.update_blend_space_2d(&gpu.queue, &plane, glam::Vec2::splat(0.25), 0.2, Playback::Loop).unwrap();
        assert!(skin.update_blend_space_1d(&gpu.queue, &line, f32::NAN, 0., Playback::Loop).is_err());
        let mut renderer = crate::ForwardRenderer::new(gpu, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
        let mut wrong = skin.render_vertices();
        wrong[0].position[0] += 1.;
        renderer.upload_mesh(&wrong, &skin.mesh.indices).unwrap();
        assert!(renderer.update_imported_skin(&skin).is_err());
        let mut combined_vertices = vec![skin.render_vertices()[0]];
        combined_vertices.extend(skin.render_vertices());
        let combined_indices = skin.mesh.indices.iter().map(|index| index + 1).collect::<Vec<_>>();
        renderer.upload_mesh(&combined_vertices, &combined_indices).unwrap();
        renderer.update_imported_skin_range(&skin, 1).unwrap();
        renderer.upload_mesh(&skin.render_vertices(), &skin.mesh.indices).unwrap();
        renderer.update_imported_skin(&skin).unwrap();
        let vertices = skin.render_vertices();
        let uploaded =
            renderer.upload_mesh_draws_with_prefix(&vertices, &skin.mesh.indices, Vec::new(), vertices.len()).unwrap();
        assert!(
            uploaded >= std::mem::size_of_val(vertices.as_slice()),
            "skinned vertices must be restored on static upload"
        );
        renderer.update_imported_skin(&skin).unwrap();
        let output = renderer.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("animated skin frame"),
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let camera = gv_render::Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::Z * 3. };
        assert!(renderer.update_imported_skin(&skin).is_err(), "pending skin cannot be dispatched twice");
        for _ in 0..2 {
            let mut frame = renderer.frame(&view);
            frame.begin_frame(camera).unwrap();
            frame.execute(&gv_render::RenderGraph::forward()).unwrap();
            frame.end_frame().unwrap();
            skin.update_model_matrices(&renderer.gpu.queue, skin.skeleton(), &models).unwrap();
            renderer.update_imported_skin(&skin).unwrap();
        }
    }
}
