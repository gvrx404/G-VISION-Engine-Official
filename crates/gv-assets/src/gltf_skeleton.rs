//! Import a glTF skin's joint hierarchy and inverse bind matrices.
use crate::gltf_mesh::validate_accessor;
use glam::{Mat4, Vec3};
use gv_animation::{Joint, Skeleton, SkinBinding, Transform};
use std::collections::HashMap;

#[derive(Clone)]
pub struct ImportedSkeleton {
    pub skeleton: Skeleton,
    pub binding: SkinBinding,
    /// Maps each glTF skin joint slot to the engine's topologically sorted joint index.
    pub joint_remap: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct SkinInfluence {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

#[derive(Clone)]
pub struct ImportedPrimitiveSkin {
    pub skeleton: ImportedSkeleton,
    /// One influence record per primitive vertex, in source vertex order.
    pub influences: Vec<SkinInfluence>,
}

pub struct ImportedSkinnedGeometry {
    /// Mesh-local geometry and materials in source vertex order.
    pub mesh: crate::mesh::Mesh,
    pub skin: ImportedPrimitiveSkin,
}

/// Position error between full and reduced skinning at one sampled pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodDeformationError {
    pub vertices: usize,
    pub max_distance: f32,
    pub rms_distance: f64,
}

/// Aggregated position error across sampled animation times.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipLodError {
    pub samples: usize,
    pub vertices: usize,
    pub max_distance: f32,
    pub worst_time: f32,
    pub rms_distance: f64,
}

/// Compact influence summary for selecting skeleton LODs.
pub struct JointImportance {
    scores: Vec<f64>,
    parents: Vec<Option<usize>>,
}

impl JointImportance {
    /// Fraction of total vertex weight attached to retained source joints.
    /// This measures weight coverage, with no estimate of deformation error.
    pub fn retained_fraction(&self, retained: &[usize]) -> Result<f64, gv_animation::AnimationError> {
        let mut seen = Vec::new();
        seen.try_reserve_exact(self.scores.len()).map_err(|_| gv_animation::AnimationError::JointCount)?;
        seen.resize(self.scores.len(), false);
        let mut kept = 0.;
        for &index in retained {
            let score = *self.scores.get(index).ok_or(gv_animation::AnimationError::JointCount)?;
            if !seen[index] {
                seen[index] = true;
                kept += score;
            }
        }
        let total: f64 = self.scores.iter().sum();
        Ok(if total == 0. { 1. } else { (kept / total).clamp(0., 1.) })
    }

    /// Retain roots and required joints with their ancestors, then add
    /// influential joints while the ancestor-inclusive budget permits.
    pub fn select(&self, budget: usize, required: &[usize]) -> Result<Vec<usize>, gv_animation::AnimationError> {
        use gv_animation::AnimationError;
        let joints = &self.parents;
        if budget == 0 || budget > joints.len() || required.iter().any(|&i| i >= joints.len()) {
            return Err(AnimationError::JointCount);
        }
        let mut kept = Vec::new();
        kept.try_reserve_exact(joints.len()).map_err(|_| AnimationError::JointCount)?;
        kept.resize(joints.len(), false);
        let mut count = 0;
        let mut chain = Vec::new();
        chain.try_reserve_exact(joints.len()).map_err(|_| AnimationError::JointCount)?;
        let mut retain = |index: usize, required: bool| -> Result<(), AnimationError> {
            chain.clear();
            let mut cursor = Some(index);
            while let Some(i) = cursor {
                if kept[i] {
                    break;
                }
                chain.push(i);
                cursor = self.parents[i];
            }
            if count + chain.len() > budget {
                return if required { Err(AnimationError::JointCount) } else { Ok(()) };
            }
            for &i in &chain {
                kept[i] = true;
                count += 1;
            }
            Ok(())
        };
        for (i, parent) in self.parents.iter().enumerate() {
            if parent.is_none() {
                retain(i, true)?;
            }
        }
        for &i in required {
            retain(i, true)?;
        }
        let mut candidates = Vec::new();
        candidates.try_reserve_exact(joints.len()).map_err(|_| AnimationError::JointCount)?;
        candidates.extend((0..joints.len()).filter(|&i| self.scores[i] > 0.));
        candidates.sort_by(|&a, &b| self.scores[b].total_cmp(&self.scores[a]).then(a.cmp(&b)));
        for i in candidates {
            retain(i, false)?;
        }
        let mut selected = Vec::new();
        selected.try_reserve_exact(count).map_err(|_| AnimationError::JointCount)?;
        selected.extend(kept.into_iter().enumerate().filter_map(|(i, keep)| keep.then_some(i)));
        Ok(selected)
    }
}

impl ImportedPrimitiveSkin {
    /// Summarize vertex influences for repeated LOD selection.
    pub fn joint_importance(&self) -> Result<JointImportance, gv_animation::AnimationError> {
        use gv_animation::AnimationError;
        let joints = self.skeleton.skeleton.joints();
        let mut importance = Vec::new();
        importance.try_reserve_exact(joints.len()).map_err(|_| gv_animation::AnimationError::JointCount)?;
        importance.resize(joints.len(), 0f64);
        for influence in &self.influences {
            for (&joint, &weight) in influence.joints.iter().zip(&influence.weights) {
                if !weight.is_finite() || weight < 0. {
                    return Err(AnimationError::Influence);
                }
                if weight > 0. {
                    let score = importance.get_mut(usize::from(joint)).ok_or(AnimationError::Influence)?;
                    *score += f64::from(weight);
                }
            }
        }
        let mut parents = Vec::new();
        parents.try_reserve_exact(joints.len()).map_err(|_| gv_animation::AnimationError::JointCount)?;
        parents.extend(joints.iter().map(|joint| joint.parent));
        Ok(JointImportance { scores: importance, parents })
    }

    /// Suggest a joint selection using total vertex influence.
    pub fn suggest_lod_joints(
        &self,
        budget: usize,
        required: &[usize],
    ) -> Result<Vec<usize>, gv_animation::AnimationError> {
        self.joint_importance()?.select(budget, required)
    }

    /// Compare full and reduced linear skinning at a local pose.
    /// Positions must be in the same bind space as the imported influences.
    pub fn measure_lod_error(
        &self,
        layout: &gv_animation::skeleton_lod::SkeletonLod,
        pose: &[Transform],
        positions: &[Vec3],
    ) -> Result<LodDeformationError, gv_animation::AnimationError> {
        self.measure_lod_error_until(layout, pose, positions, &mut || false)?.ok_or(gv_animation::AnimationError::Clip)
    }

    fn measure_lod_error_until(
        &self,
        layout: &gv_animation::skeleton_lod::SkeletonLod,
        pose: &[Transform],
        positions: &[Vec3],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<LodDeformationError>, gv_animation::AnimationError> {
        use gv_animation::AnimationError;
        if positions.len() != self.influences.len() || positions.is_empty() {
            return Err(AnimationError::JointCount);
        }
        let full = self.skeleton.binding.palette(&self.skeleton.skeleton, pose)?;
        let binding = layout.reduce_binding(&self.skeleton.skeleton, &self.skeleton.binding)?;
        let mut reduced_pose = Vec::new();
        layout.gather_pose(pose, &mut reduced_pose)?;
        let reduced = binding.palette(layout.skeleton(), &reduced_pose)?;
        let mut max_distance = 0f32;
        let mut squared_sum = 0f64;
        for (vertex, (&position, influence)) in positions.iter().zip(&self.influences).enumerate() {
            if vertex % 1024 == 0 && cancelled() {
                return Ok(None);
            }
            let sum: f32 = influence.weights.iter().sum();
            if !position.is_finite()
                || !sum.is_finite()
                || sum <= 0.
                || influence.weights.iter().any(|&w| !w.is_finite() || w < 0.)
            {
                return Err(AnimationError::Influence);
            }
            let (joints, weights) = layout.remap_skin(influence.joints, influence.weights)?;
            let skin = |indices: [u16; 4], weights: [f32; 4], matrices: &[Mat4]| -> Result<Vec3, AnimationError> {
                let mut result = Vec3::ZERO;
                let sum: f32 = weights.iter().sum();
                for (index, weight) in indices.into_iter().zip(weights) {
                    if weight > 0. {
                        let matrix = matrices.get(usize::from(index)).ok_or(AnimationError::Influence)?;
                        result += matrix.transform_point3(position) * (weight / sum);
                    }
                }
                result.is_finite().then_some(result).ok_or(AnimationError::Influence)
            };
            let a = skin(influence.joints, influence.weights, &full)?;
            let b = skin(joints, weights, &reduced)?;
            let distance = a.distance(b);
            if !distance.is_finite() {
                return Err(AnimationError::Influence);
            }
            max_distance = max_distance.max(distance);
            squared_sum += f64::from(distance).powi(2);
        }
        Ok(Some(LodDeformationError {
            vertices: positions.len(),
            max_distance,
            rms_distance: (squared_sum / positions.len() as f64).sqrt(),
        }))
    }

    /// Measure a clip at caller-selected times in seconds. Sampling is
    /// clamped to the clip duration. Intended for offline asset validation.
    pub fn measure_clip_lod_error(
        &self,
        layout: &gv_animation::skeleton_lod::SkeletonLod,
        clip: &gv_animation::AnimationClip,
        times: &[f32],
        positions: &[Vec3],
    ) -> Result<ClipLodError, gv_animation::AnimationError> {
        self.measure_clip_lod_error_until(layout, clip, times, positions, || false)?
            .ok_or(gv_animation::AnimationError::Clip)
    }

    /// Return None when cancellation is requested between samples or
    /// while processing vertices.
    pub fn measure_clip_lod_error_until(
        &self,
        layout: &gv_animation::skeleton_lod::SkeletonLod,
        clip: &gv_animation::AnimationClip,
        times: &[f32],
        positions: &[Vec3],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<ClipLodError>, gv_animation::AnimationError> {
        use gv_animation::AnimationError;
        if times.is_empty() || times.iter().any(|time| !time.is_finite()) {
            return Err(AnimationError::Clip);
        }
        let mut pose = Vec::new();
        let mut max_distance = 0.;
        let mut worst_time = times[0];
        let mut squared_sum = 0.;
        for &time in times {
            if cancelled() {
                return Ok(None);
            }
            clip.sample_into(&self.skeleton.skeleton, time, gv_animation::Playback::Clamp, &mut pose)?;
            let Some(error) = self.measure_lod_error_until(layout, &pose, positions, &mut cancelled)? else {
                return Ok(None);
            };
            if error.max_distance > max_distance {
                max_distance = error.max_distance;
                worst_time = time;
            }
            squared_sum += error.rms_distance.powi(2);
        }
        Ok(Some(ClipLodError {
            samples: times.len(),
            vertices: positions.len(),
            max_distance,
            worst_time,
            rms_distance: (squared_sum / times.len() as f64).sqrt(),
        }))
    }

    /// Reduce joint data and remap vertex weights for a cooked LOD.
    /// The returned layout can also reduce animation clips.
    pub fn reduce(
        self,
        selected: &[usize],
    ) -> Result<(Self, gv_animation::skeleton_lod::SkeletonLod), gv_animation::AnimationError> {
        let layout = gv_animation::skeleton_lod::SkeletonLod::new(&self.skeleton.skeleton, selected)?;
        let binding = layout.reduce_binding(&self.skeleton.skeleton, &self.skeleton.binding)?;
        let skeleton = Skeleton::new(layout.skeleton().joints().to_vec())?;
        let joint_remap = self
            .skeleton
            .joint_remap
            .iter()
            .map(|&i| layout.skin_index(i).ok_or(gv_animation::AnimationError::Influence))
            .collect::<Result<Vec<_>, _>>()?;
        let influences = self
            .influences
            .iter()
            .map(|influence| {
                let (joints, weights) = layout.remap_skin(influence.joints, influence.weights)?;
                Ok(SkinInfluence { joints, weights })
            })
            .collect::<Result<Vec<_>, gv_animation::AnimationError>>()?;
        Ok((Self { skeleton: ImportedSkeleton { skeleton, binding, joint_remap }, influences }, layout))
    }
}

impl ImportedSkinnedGeometry {
    /// Measure a clip at caller-selected times in seconds.
    pub fn measure_clip_lod_error(
        &self,
        layout: &gv_animation::skeleton_lod::SkeletonLod,
        clip: &gv_animation::AnimationClip,
        times: &[f32],
    ) -> Result<ClipLodError, gv_animation::AnimationError> {
        let mut positions = Vec::new();
        positions.try_reserve_exact(self.mesh.vertices.len()).map_err(|_| gv_animation::AnimationError::Clip)?;
        positions.extend(self.mesh.vertices.iter().map(|vertex| vertex.position));
        self.skin.measure_clip_lod_error(layout, clip, times, &positions)
    }

    /// Keep mesh topology unchanged while reducing its skin and skeleton.
    pub fn reduce_skin(
        self,
        selected: &[usize],
    ) -> Result<(Self, gv_animation::skeleton_lod::SkeletonLod), gv_animation::AnimationError> {
        let (skin, layout) = self.skin.reduce(selected)?;
        Ok((Self { mesh: self.mesh, skin }, layout))
    }
}

/// Import one skinned triangle primitive with its material and vertex influences.
/// The caller supplies the mesh node transform when placing it in the scene.
pub fn import_skinned_primitive(
    source: &[u8],
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
) -> Result<ImportedSkinnedGeometry, String> {
    let skin = import_primitive_skin(source, mesh_index, primitive_index, skin_index)?;
    let (document, buffers) = crate::gltf_file::load_document(source)?;
    let primitive = document
        .meshes()
        .nth(mesh_index)
        .ok_or("Unknown glTF mesh")?
        .primitives()
        .nth(primitive_index)
        .ok_or("Unknown glTF primitive")?;
    let mesh = crate::gltf_mesh::import_local_primitive(primitive, &buffers)?;
    if mesh.vertices.len() != skin.influences.len() {
        return Err("glTF geometry and skin vertex counts differ".into());
    }
    Ok(ImportedSkinnedGeometry { mesh, skin })
}

/// Import the first four skin influences per vertex. Additional joint sets
/// are rejected to avoid silently dropping weights.
pub fn import_primitive_skin(
    source: &[u8],
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
) -> Result<ImportedPrimitiveSkin, String> {
    use gltf::accessor::{DataType, Dimensions};
    use gltf::Semantic;
    let (document, buffers) = crate::gltf_file::load_document(source)?;
    if !document.nodes().any(|node| {
        node.mesh().is_some_and(|mesh| mesh.index() == mesh_index)
            && node.skin().is_some_and(|skin| skin.index() == skin_index)
    }) {
        return Err("glTF mesh is not bound to the selected skin".into());
    }
    let primitive = document
        .meshes()
        .nth(mesh_index)
        .ok_or("Unknown glTF mesh")?
        .primitives()
        .nth(primitive_index)
        .ok_or("Unknown glTF primitive")?;
    if primitive
        .attributes()
        .any(|(semantic, _)| matches!(semantic, Semantic::Joints(n) | Semantic::Weights(n) if n != 0))
    {
        return Err("Additional glTF skin influence sets are unsupported".into());
    }
    let count = primitive.get(&Semantic::Positions).ok_or("Missing glTF positions")?.count();
    if count == 0 || count > 2_000_000 {
        return Err("Invalid glTF skin vertex count".into());
    }
    for semantic in [Semantic::Joints(0), Semantic::Weights(0)] {
        let accessor = primitive.get(&semantic).ok_or("Missing glTF skin attributes")?;
        if accessor.count() != count || accessor.dimensions() != Dimensions::Vec4 {
            return Err("Invalid glTF skin attribute shape".into());
        }
        let width = match (&semantic, accessor.data_type(), accessor.normalized()) {
            (Semantic::Joints(_), DataType::U8, false) | (Semantic::Weights(_), DataType::U8, true) => 4,
            (Semantic::Joints(_), DataType::U16, false) | (Semantic::Weights(_), DataType::U16, true) => 8,
            (Semantic::Weights(_), DataType::F32, false) => 16,
            _ => return Err("Unsupported glTF skin attribute type".into()),
        };
        validate_accessor(accessor, width, &buffers)?;
    }
    let skeleton = import_skin(source, skin_index)?;
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let joints = reader.read_joints(0).ok_or("Unreadable glTF joints")?.into_u16();
    let weights = reader.read_weights(0).ok_or("Unreadable glTF weights")?.into_f32();
    let mut influences = Vec::new();
    influences.try_reserve_exact(count).map_err(|_| "Unable to allocate glTF skin influences")?;
    for (joints, weights) in joints.zip(weights) {
        let mut mapped = [0; 4];
        for (dst, slot) in mapped.iter_mut().zip(joints) {
            let index = *skeleton.joint_remap.get(usize::from(slot)).ok_or("glTF joint index out of range")?;
            *dst = u16::try_from(index).map_err(|_| "glTF joint index overflow")?;
        }
        let sum: f32 = weights.iter().sum();
        if weights.iter().any(|w| !w.is_finite() || *w < 0.) || !sum.is_finite() || sum <= 0. {
            return Err("Invalid glTF skin weights".into());
        }
        influences.push(SkinInfluence { joints: mapped, weights: weights.map(|w| w / sum) });
    }
    if influences.len() != count {
        return Err("Incomplete glTF skin attributes".into());
    }
    Ok(ImportedPrimitiveSkin { skeleton, influences })
}

/// Import one skin from a GLB or glTF with embedded buffers. Joint transforms
/// include non-joint ancestors. Vertex joint indices must use `joint_remap`.
pub fn import_skin(source: &[u8], skin_index: usize) -> Result<ImportedSkeleton, String> {
    let (document, buffers) = crate::gltf_file::load_document(source)?;
    let skin = document.skins().nth(skin_index).ok_or("Unknown glTF skin")?;
    let joint_nodes = skin.joints();
    let mut nodes = Vec::new();
    nodes.try_reserve_exact(joint_nodes.size_hint().0.min(4096)).map_err(|_| "Unable to allocate glTF joints")?;
    for joint in joint_nodes {
        if nodes.len() == 4096 {
            return Err("Invalid glTF joint count".into());
        }
        nodes.push(joint.index());
    }
    if nodes.is_empty() {
        return Err("Invalid glTF joint count".into());
    }
    let mut slots = HashMap::new();
    slots.try_reserve(nodes.len()).map_err(|_| "Unable to allocate glTF joint lookup")?;
    for (slot, &node) in nodes.iter().enumerate() {
        slots.insert(node, slot);
    }
    if slots.len() != nodes.len() {
        return Err("Duplicate glTF skin joint".into());
    }
    let source_nodes = document.nodes();
    let mut all_nodes = Vec::new();
    all_nodes.try_reserve(source_nodes.size_hint().0).map_err(|_| "Unable to allocate glTF node table")?;
    for node in source_nodes {
        if all_nodes.len() == all_nodes.capacity() {
            all_nodes.try_reserve(1).map_err(|_| "Unable to grow glTF node table")?;
        }
        all_nodes.push(node);
    }
    let mut parents = Vec::new();
    parents.try_reserve_exact(all_nodes.len()).map_err(|_| "Unable to allocate glTF parent table")?;
    parents.resize(all_nodes.len(), None);
    for node in &all_nodes {
        for child in node.children() {
            if parents[child.index()].replace(node.index()).is_some() {
                return Err("glTF node has multiple parents".into());
            }
        }
    }
    let mut locals = Vec::new();
    locals.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate glTF joint transforms")?;
    for &node in &nodes {
        let mut matrix = Mat4::from_cols_array_2d(&all_nodes[node].transform().matrix());
        let mut parent = parents[node];
        let mut joint_parent = None;
        let mut steps = 0;
        while let Some(index) = parent {
            steps += 1;
            if steps > all_nodes.len() {
                return Err("glTF node cycle".into());
            }
            if let Some(&slot) = slots.get(&index) {
                joint_parent = Some(slot);
                break;
            }
            matrix = Mat4::from_cols_array_2d(&all_nodes[index].transform().matrix()) * matrix;
            parent = parents[index];
        }
        let determinant = matrix.determinant();
        if !matrix.is_finite() || !determinant.is_finite() || determinant <= 0. {
            return Err("Invalid or reflected glTF joint transform".into());
        }
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        let local = Transform { translation, rotation, scale };
        if !local.matrix().abs_diff_eq(matrix, 1e-4) {
            return Err("glTF joint transform contains unsupported shear".into());
        }
        locals.push((joint_parent, local));
    }
    let inverse = if let Some(accessor) = skin.inverse_bind_matrices() {
        if accessor.data_type() != gltf::accessor::DataType::F32
            || accessor.dimensions() != gltf::accessor::Dimensions::Mat4
            || accessor.count() != nodes.len()
        {
            return Err("Invalid glTF inverse bind accessor".into());
        }
        validate_accessor(accessor, 64, &buffers)?;
        let matrices = skin
            .reader(|buffer| Some(buffers[buffer.index()].as_slice()))
            .read_inverse_bind_matrices()
            .ok_or("Missing inverse bind data")?;
        let mut inverse = Vec::new();
        inverse.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate inverse bind matrices")?;
        inverse.extend(matrices.map(|matrix| Mat4::from_cols_array_2d(&matrix)));
        inverse
    } else {
        let mut inverse = Vec::new();
        inverse.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate inverse bind matrices")?;
        inverse.resize(nodes.len(), Mat4::IDENTITY);
        inverse
    };
    let mut remap = Vec::new();
    remap.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate glTF joint remap")?;
    remap.resize(nodes.len(), usize::MAX);
    let mut joints = Vec::new();
    joints.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate imported skeleton")?;
    let mut ordered_inverse = Vec::new();
    ordered_inverse.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate inverse bind matrices")?;
    while joints.len() < nodes.len() {
        let before = joints.len();
        for (slot, &(parent, rest)) in locals.iter().enumerate() {
            if remap[slot] != usize::MAX || parent.is_some_and(|p| remap[p] == usize::MAX) {
                continue;
            }
            remap[slot] = joints.len();
            let node = &all_nodes[nodes[slot]];
            joints.push(Joint {
                name: format!("{}#{}", node.name().unwrap_or("joint"), node.index()),
                parent: parent.map(|p| remap[p]),
                rest,
            });
            ordered_inverse.push(inverse[slot]);
        }
        if joints.len() == before {
            return Err("glTF joint hierarchy contains a cycle".into());
        }
    }
    let skeleton = Skeleton::new(joints).map_err(|e| e.to_string())?;
    let binding = SkinBinding::from_inverse_bind(&skeleton, ordered_inverse).map_err(|e| e.to_string())?;
    Ok(ImportedSkeleton { skeleton, binding, joint_remap: remap })
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use glam::Vec3;

    #[test]
    fn imports_and_normalizes_remapped_vertex_influences() {
        let source = |weight: u8| {
            let mut bytes = Vec::new();
            for value in [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for _ in 0..3 {
                bytes.extend_from_slice(&[0, 1, 0, 0]);
            }
            for _ in 0..3 {
                bytes.extend_from_slice(&[weight, 0, 0, 0]);
            }
            let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
            format!(
                r#"{{
                "asset":{{"version":"2.0"}},
                "nodes":[{{"children":[1]}},{{}},{{"mesh":0,"skin":0}}],
                "skins":[{{"joints":[1,0]}}],
                "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}}}}]}}],
                "buffers":[{{"byteLength":60,"uri":"data:application/octet-stream;base64,{payload}"}}],
                "bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":12}},{{"buffer":0,"byteOffset":48,"byteLength":12}}],
                "accessors":[
                  {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
                  {{"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"}},
                  {{"bufferView":2,"componentType":5121,"normalized":true,"count":3,"type":"VEC4"}}
                ]
            }}"#
            )
        };
        let imported = import_primitive_skin(source(128).as_bytes(), 0, 0, 0).unwrap();
        assert_eq!(imported.influences.len(), 3);
        assert_eq!(imported.influences[0].joints, [1, 0, 1, 1]);
        assert_eq!(imported.influences[0].weights, [1., 0., 0., 0.]);
        let geometry = import_skinned_primitive(source(128).as_bytes(), 0, 0, 0).unwrap();
        assert_eq!(geometry.mesh.indices, vec![0, 1, 2]);
        assert_eq!(geometry.mesh.vertices[1].position, Vec3::X);
        assert_eq!(geometry.mesh.vertices[0].normal, Vec3::Z);
        assert_eq!(geometry.mesh.sections.len(), 1);
        assert_eq!(geometry.skin.influences[0].joints, [1, 0, 1, 1]);
        assert!(import_primitive_skin(source(0).as_bytes(), 0, 0, 0).is_err());
        assert!(import_primitive_skin(source(128).as_bytes(), 0, 0, 1).is_err());
    }

    #[test]
    fn imports_reordered_joints_and_non_joint_ancestors() {
        let source = br#"{
          "asset":{"version":"2.0"},
          "scene":0,"scenes":[{"nodes":[0]}],
          "nodes":[
            {"translation":[1,0,0],"children":[1]},
            {"name":"root","children":[2]},
            {"translation":[0,2,0],"children":[3]},
            {"name":"child","translation":[0,0,3]}
          ],
          "skins":[{"joints":[3,1]}]
        }"#;
        let imported = import_skin(source, 0).unwrap();
        assert_eq!(imported.joint_remap, vec![1, 0]);
        let matrices = imported.skeleton.model_matrices(&imported.skeleton.rest_pose()).unwrap();
        assert_eq!(matrices[1].transform_point3(Vec3::ZERO), Vec3::new(1., 2., 3.));
        assert_eq!(imported.binding.inverse_bind(), &[Mat4::IDENTITY; 2]);
        assert!(import_skin(source, 1).is_err());
    }

    #[test]
    fn imports_inverse_binds_in_remapped_order() {
        let mut bytes = Vec::new();
        for matrix in [Mat4::from_translation(glam::Vec3::X), Mat4::from_translation(glam::Vec3::Y)] {
            for value in matrix.to_cols_array() {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
        let source = format!(
            r#"{{
            "asset":{{"version":"2.0"}},
            "nodes":[{{"children":[1]}},{{}}],
            "skins":[{{"joints":[1,0],"inverseBindMatrices":0}}],
            "buffers":[{{"byteLength":128,"uri":"data:application/octet-stream;base64,{payload}"}}],
            "bufferViews":[{{"buffer":0,"byteLength":128}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":2,"type":"MAT4"}}]
        }}"#
        );
        let imported = import_skin(source.as_bytes(), 0).unwrap();
        assert_eq!(imported.joint_remap, vec![1, 0]);
        assert_eq!(imported.binding.inverse_bind()[0].transform_point3(glam::Vec3::ZERO), glam::Vec3::Y);
        assert_eq!(imported.binding.inverse_bind()[1].transform_point3(glam::Vec3::ZERO), glam::Vec3::X);
    }
}

#[cfg(test)]
mod lod_tests {
    use super::*;
    #[test]
    fn clip_error_reports_worst_sample() {
        use gv_animation::{AnimationClip, Keyframe};
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "tip".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let layout = gv_animation::skeleton_lod::SkeletonLod::new(&skeleton, &[0]).unwrap();
        let skin = ImportedPrimitiveSkin {
            skeleton: ImportedSkeleton { skeleton, binding, joint_remap: vec![0, 1] },
            influences: vec![SkinInfluence { joints: [1, 0, 0, 0], weights: [1., 0., 0., 0.] }],
        };
        let vertex = crate::mesh::Vertex {
            position: Vec3::ZERO,
            normal: Vec3::Y,
            uv: Default::default(),
            uv_mr: Default::default(),
            uv_emissive: Default::default(),
            uv_normal: Default::default(),
            uv_occlusion: Default::default(),
            map_factors: [1., 1.],
            color: Vec3::ONE,
            alpha: [1., 0.],
            double_sided: false,
            emissive: Vec3::ZERO,
            pbr: [0., 1.],
        };
        let geometry = ImportedSkinnedGeometry {
            skin,
            mesh: crate::mesh::Mesh {
                vertices: vec![vertex],
                indices: vec![],
                sections: vec![],
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ZERO,
            },
        };
        let clip = AnimationClip::new(
            1.,
            vec![
                vec![],
                vec![
                    Keyframe { time: 0., local: Transform::IDENTITY },
                    Keyframe { time: 1., local: Transform { translation: Vec3::X * 2., ..Transform::IDENTITY } },
                ],
            ],
        )
        .unwrap();
        let error = geometry.measure_clip_lod_error(&layout, &clip, &[0., 1.]).unwrap();
        assert_eq!(error.max_distance, 2.);
        assert_eq!(error.worst_time, 1.);
        assert!((error.rms_distance - 2f64.sqrt()).abs() < 1e-6);
        assert!(geometry.measure_clip_lod_error(&layout, &clip, &[]).is_err());
        let mut checks = 0;
        let cancelled = geometry
            .skin
            .measure_clip_lod_error_until(&layout, &clip, &[0., 1.], &[Vec3::ZERO], || {
                checks += 1;
                checks >= 3
            })
            .unwrap();
        assert!(cancelled.is_none());
    }

    #[test]
    fn measures_pose_deformation_after_joint_remap() {
        let skeleton = Skeleton::new(vec![
            Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY },
            Joint { name: "tip".into(), parent: Some(0), rest: Transform::IDENTITY },
        ])
        .unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let skin = ImportedPrimitiveSkin {
            skeleton: ImportedSkeleton { skeleton, binding, joint_remap: vec![0, 1] },
            influences: vec![SkinInfluence { joints: [1, 0, 0, 0], weights: [1., 0., 0., 0.] }],
        };
        let layout = gv_animation::skeleton_lod::SkeletonLod::new(&skin.skeleton.skeleton, &[0]).unwrap();
        let mut pose = skin.skeleton.skeleton.rest_pose();
        pose[1].translation = Vec3::X * 2.;
        let error = skin.measure_lod_error(&layout, &pose, &[Vec3::ZERO]).unwrap();
        assert_eq!(error.max_distance, 2.);
        assert_eq!(error.rms_distance, 2.);
        assert!(skin.measure_lod_error(&layout, &pose, &[]).is_err());
    }

    #[test]
    fn suggests_weighted_joints_with_ancestors_and_budget() {
        let skeleton = Skeleton::new(
            (0..4)
                .map(|i| Joint {
                    name: format!("joint{i}"),
                    parent: match i {
                        0 => None,
                        1 | 2 => Some(0),
                        _ => Some(2),
                    },
                    rest: Transform::IDENTITY,
                })
                .collect(),
        )
        .unwrap();
        let binding = SkinBinding::from_rest(&skeleton).unwrap();
        let skin = ImportedPrimitiveSkin {
            skeleton: ImportedSkeleton { skeleton, binding, joint_remap: vec![0, 1, 2, 3] },
            influences: vec![SkinInfluence { joints: [3, 1, 0, 0], weights: [0.8, 0.2, 0., 0.] }],
        };
        assert_eq!(skin.suggest_lod_joints(3, &[]).unwrap(), vec![0, 2, 3]);
        let importance = skin.joint_importance().unwrap();
        assert!((importance.retained_fraction(&[0, 2, 3, 3]).unwrap() - 0.8).abs() < 1e-6);
        assert!(importance.retained_fraction(&[9]).is_err());
        assert_eq!(skin.suggest_lod_joints(2, &[1]).unwrap(), vec![0, 1]);
        assert!(skin.suggest_lod_joints(2, &[3]).is_err());
        assert!(skin.suggest_lod_joints(3, &[9]).is_err());
    }

    #[test]
    fn reduces_imported_skin_and_joint_remap() {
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
        let skin = ImportedPrimitiveSkin {
            skeleton: ImportedSkeleton { skeleton, binding, joint_remap: vec![0, 1, 2] },
            influences: vec![SkinInfluence { joints: [1, 2, 0, 0], weights: [0.5, 0.5, 0., 0.] }],
        };
        let (reduced, layout) = skin.reduce(&[1]).unwrap();
        assert_eq!(layout.source_indices(), &[0, 1]);
        assert_eq!(reduced.skeleton.joint_remap, vec![0, 1, 0]);
        assert_eq!(reduced.influences[0].weights, [0.5, 0.5, 0., 0.]);
        assert_eq!(reduced.skeleton.binding.inverse_bind().len(), 2);
    }
}
