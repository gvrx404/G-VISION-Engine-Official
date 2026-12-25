//! Import glTF animation channels for a selected skin.
use crate::{gltf_file::load_document, gltf_mesh::validate_accessor, gltf_skeleton::import_skin};
use glam::{Mat4, Quat, Vec3, Vec4};
use gltf::animation::{util::ReadOutputs, Interpolation};
use gv_animation::{AnimationClip, CubicComponents, CubicKey, Keyframe, Transform};
use std::collections::{HashMap, HashSet};

pub struct NamedClip {
    pub source_index: usize,
    pub name: Option<String>,
    pub clip: AnimationClip,
}

/// Animation metadata for selecting clips in an import dialog.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SkinAnimationInfo {
    pub source_index: usize,
    pub name: Option<String>,
    pub relevant_channels: usize,
}

/// List animations that target the selected skin or its ancestors.
pub fn list_skin_animations(source: &[u8], skin_index: usize) -> Result<Vec<SkinAnimationInfo>, String> {
    let document = inspection_document(source)?;
    skin_animations(&document, skin_index)
}

fn inspection_document(source: &[u8]) -> Result<gltf::Document, String> {
    if source.len() > crate::gltf_mesh::MAX_SOURCE {
        return Err("glTF source exceeds inspection size limit".into());
    }
    Ok(gltf::Gltf::from_slice(source).map_err(|e| e.to_string())?.document)
}

/// List skin animations from a local glTF or GLB and its sidecar resources.
pub fn list_skin_animations_file(path: &std::path::Path, skin_index: usize) -> Result<Vec<SkinAnimationInfo>, String> {
    list_skin_animations(&crate::gltf_file::read_mesh_source(path)?, skin_index)
}

fn skin_animations(document: &gltf::Document, skin_index: usize) -> Result<Vec<SkinAnimationInfo>, String> {
    let skin = document.skins().nth(skin_index).ok_or("Unknown glTF skin")?;
    let node_count = document.nodes().len();
    let mut parents = Vec::new();
    parents.try_reserve_exact(node_count).map_err(|_| "Unable to allocate glTF animation parent table")?;
    parents.resize(node_count, None);
    for node in document.nodes() {
        for child in node.children() {
            if parents[child.index()].replace(node.index()).is_some() {
                return Err("glTF node has multiple parents".into());
            }
        }
    }
    let mut relevant = Vec::new();
    relevant.try_reserve_exact(node_count).map_err(|_| "Unable to allocate glTF animation relevance table")?;
    relevant.resize(node_count, false);
    for joint in skin.joints() {
        let mut parent = Some(joint.index());
        let mut steps = 0;
        while let Some(node) = parent {
            steps += 1;
            if steps > node_count {
                return Err("glTF node cycle".into());
            }
            relevant[node] = true;
            parent = parents[node];
        }
    }
    let source_animations = document.animations();
    let mut animations = Vec::new();
    animations
        .try_reserve(source_animations.size_hint().0.min(4096))
        .map_err(|_| "Unable to allocate glTF animation metadata")?;
    for animation in source_animations {
        let relevant_channels =
            animation.channels().filter(|channel| relevant[channel.target().node().index()]).count();
        if relevant_channels > 0 {
            if animations.len() >= 4096 {
                return Err("Skin exceeds the 4096 animation metadata limit".into());
            }
            if animations.len() == animations.capacity() {
                animations.try_reserve(1).map_err(|_| "Unable to grow glTF animation metadata")?;
            }
            animations.push(SkinAnimationInfo {
                source_index: animation.index(),
                name: animation.name().map(str::to_owned),
                relevant_channels,
            });
        }
    }
    Ok(animations)
}

pub struct ImportedAnimatedPrimitive {
    pub geometry: crate::gltf_skeleton::ImportedSkinnedGeometry,
    pub clips: Vec<NamedClip>,
}

/// A selectable skinned triangle primitive in a local glTF scene.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkinnedPrimitiveInfo {
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub skin_index: usize,
    pub mesh_name: Option<String>,
    pub skin_name: Option<String>,
}

/// List skinned triangle primitives without decoding geometry or animation.
pub fn list_skinned_primitives(source: &[u8]) -> Result<Vec<SkinnedPrimitiveInfo>, String> {
    let document = inspection_document(source)?;
    let mut bindings = Vec::new();
    for node in document.nodes() {
        if let (Some(mesh), Some(skin)) = (node.mesh(), node.skin()) {
            bindings.try_reserve(1).map_err(|_| "Unable to allocate skinned glTF bindings")?;
            bindings.push((mesh.index(), skin.index()));
        }
    }
    bindings.sort_unstable();
    bindings.dedup();
    let mut entries = Vec::new();
    for (mesh_index, skin_index) in bindings {
        let mesh = document.meshes().nth(mesh_index).ok_or("Unknown glTF mesh")?;
        let skin = document.skins().nth(skin_index).ok_or("Unknown glTF skin")?;
        for primitive in mesh.primitives() {
            if !crate::gltf_mesh::is_triangle_mode(primitive.mode())
                || primitive.get(&gltf::Semantic::Joints(0)).is_none()
                || primitive.get(&gltf::Semantic::Weights(0)).is_none()
            {
                continue;
            }
            if entries.len() >= 4096 {
                return Err("Too many skinned primitives".into());
            }
            entries.try_reserve(1).map_err(|_| "Unable to allocate skinned glTF primitive list")?;
            entries.push(SkinnedPrimitiveInfo {
                mesh_index,
                primitive_index: primitive.index(),
                skin_index,
                mesh_name: mesh.name().map(str::to_owned),
                skin_name: skin.name().map(str::to_owned),
            });
        }
    }
    Ok(entries)
}

pub fn list_skinned_primitives_file(path: &std::path::Path) -> Result<Vec<SkinnedPrimitiveInfo>, String> {
    list_skinned_primitives(&crate::gltf_file::read_mesh_source(path)?)
}

/// Load an animated primitive from a local glTF or GLB, including external resources.
pub fn import_animated_primitive_file(
    path: &std::path::Path,
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
) -> Result<ImportedAnimatedPrimitive, String> {
    let source = crate::gltf_file::read_gltf_file(path)?;
    import_animated_primitive(&source, mesh_index, primitive_index, skin_index)
}

/// Import one skinned primitive and the animations that affect its skin.
/// Animations targeting other objects are skipped. Unsupported relevant channels
/// return an error through the same validation used by `import_clip`.
pub fn import_animated_primitive(
    source: &[u8],
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
) -> Result<ImportedAnimatedPrimitive, String> {
    import_primitive_clips(source, mesh_index, primitive_index, skin_index, None)
}

/// Import only the requested animation indices. Duplicate or unrelated indices
/// are rejected. Clips are returned in source order.
pub fn import_selected_primitive_clips(
    source: &[u8],
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
    animation_indices: &[usize],
) -> Result<ImportedAnimatedPrimitive, String> {
    import_primitive_clips(source, mesh_index, primitive_index, skin_index, Some(animation_indices))
}

/// Import selected clips from a local glTF or GLB and its sidecar resources.
pub fn import_selected_primitive_clips_file(
    path: &std::path::Path,
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
    animation_indices: &[usize],
) -> Result<ImportedAnimatedPrimitive, String> {
    import_selected_primitive_clips(
        &crate::gltf_file::read_gltf_file(path)?,
        mesh_index,
        primitive_index,
        skin_index,
        animation_indices,
    )
}

fn import_primitive_clips(
    source: &[u8],
    mesh_index: usize,
    primitive_index: usize,
    skin_index: usize,
    selection: Option<&[usize]>,
) -> Result<ImportedAnimatedPrimitive, String> {
    let (document, buffers) = load_document(source)?;
    let mut animations = skin_animations(&document, skin_index)?;
    if let Some(indices) = selection {
        if indices.len() > 128 {
            return Err("Skin exceeds the 128 clip import limit".into());
        }
        let mut selected = HashSet::new();
        selected.try_reserve(indices.len()).map_err(|_| "Unable to allocate glTF animation selection")?;
        selected.extend(indices.iter().copied());
        if selected.len() != indices.len()
            || selected.iter().any(|index| !animations.iter().any(|info| info.source_index == *index))
        {
            return Err("Duplicate or unrelated glTF animation index".into());
        }
        animations.retain(|info| selected.contains(&info.source_index));
    }
    if animations.len() > 128 {
        return Err("Skin exceeds the 128 clip import limit".into());
    }
    let geometry = crate::gltf_skeleton::import_skinned_primitive(source, mesh_index, primitive_index, skin_index)?;
    let mut clips = Vec::new();
    clips.try_reserve_exact(animations.len()).map_err(|_| "Unable to allocate imported animation clips")?;
    for info in animations {
        let source_index = info.source_index;
        let name = info.name;
        let clip = import_clip_loaded(&document, &buffers, &geometry.skin.skeleton, skin_index, source_index)
            .map_err(|e| format!("Animation {source_index}: {e}"))?;
        clips.push(NamedClip { source_index, name, clip });
    }
    Ok(ImportedAnimatedPrimitive { geometry, clips })
}

#[derive(Default)]
struct Channels {
    translation: Option<Vec<(f32, Vec3)>>,
    rotation: Option<Vec<(f32, Quat)>>,
    scale: Option<Vec<(f32, Vec3)>>,
    steps: [bool; 3],
    cubic: CubicComponents,
}

type AnimationValues = (Option<Vec<(f32, Vec4)>>, Option<Vec<CubicKey>>);

fn collect_animation_values<T>(
    values: impl IntoIterator<Item = T>,
    expected: usize,
    label: &'static str,
) -> Result<Vec<T>, String> {
    let mut values = values.into_iter();
    let mut collected = Vec::new();
    collected.try_reserve_exact(expected).map_err(|_| label)?;
    for value in values.by_ref() {
        if collected.len() == collected.capacity() {
            collected.try_reserve(1).map_err(|_| label)?;
        }
        collected.push(value);
    }
    if collected.len() != expected {
        return Err("glTF animation accessor count mismatch".into());
    }
    Ok(collected)
}

fn unpack_values(times: &[f32], values: Vec<Vec4>, cubic: bool) -> Result<AnimationValues, String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite animation values".into());
    }
    if cubic {
        if values.len() != times.len().checked_mul(3).ok_or("Animation count overflow")? {
            return Err("Invalid cubic animation values".into());
        }
        let mut keys = Vec::new();
        keys.try_reserve_exact(times.len()).map_err(|_| "Unable to allocate cubic animation keys")?;
        keys.extend(times.iter().zip(values.as_chunks::<3>().0).map(|(&time, v)| CubicKey {
            time,
            incoming: v[0],
            value: v[1],
            outgoing: v[2],
        }));
        Ok((None, Some(keys)))
    } else {
        if values.len() != times.len() {
            return Err("Invalid animation values".into());
        }
        let keys = collect_animation_values(
            times.iter().copied().zip(values),
            times.len(),
            "Unable to allocate linear animation keys",
        )?;
        Ok((Some(keys), None))
    }
}

fn sample<T: Copy>(keys: &[(f32, T)], time: f32, step: bool, interpolate: impl Fn(T, T, f32) -> T) -> T {
    let next = keys.partition_point(|(t, _)| *t <= time);
    if next == 0 {
        return keys[0].1;
    }
    if next == keys.len() || step {
        return keys[next - 1].1;
    }
    let (a, x) = keys[next - 1];
    let (b, y) = keys[next];
    interpolate(x, y, (time - a) / (b - a))
}

/// Import linear and step TRS channels for one skin. Animated non-joint ancestors and
/// folded joint transforms are rejected until their animation can be preserved.
pub fn import_clip(source: &[u8], skin_index: usize, animation_index: usize) -> Result<AnimationClip, String> {
    let (document, buffers) = load_document(source)?;
    let imported = import_skin(source, skin_index)?;
    import_clip_loaded(&document, &buffers, &imported, skin_index, animation_index)
}

/// Import one skin animation and encode it for the runtime clip loader.
pub fn cook_clip(source: &[u8], skin_index: usize, animation_index: usize) -> Result<Vec<u8>, String> {
    import_clip(source, skin_index, animation_index)?.to_cooked_bytes().map_err(|e| e.to_string())
}

/// Cook a clip from a local glTF or GLB, resolving its sidecar resources.
pub fn cook_clip_file(path: &std::path::Path, skin_index: usize, animation_index: usize) -> Result<Vec<u8>, String> {
    let source = crate::gltf_file::read_gltf_file(path)?;
    cook_clip(&source, skin_index, animation_index)
}

/// Cook a clip with the exact imported skeleton layout for runtime validation.
pub fn cook_bound_clip(source: &[u8], skin_index: usize, animation_index: usize) -> Result<Vec<u8>, String> {
    let (document, buffers) = load_document(source)?;
    let imported = import_skin(source, skin_index)?;
    let clip = import_clip_loaded(&document, &buffers, &imported, skin_index, animation_index)?;
    gv_animation::bound_clip::encode(&clip, &imported.skeleton).map_err(|e| e.to_string())
}

/// A cooked clip and its original glTF animation identity.
pub struct CookedBoundClip {
    pub source_index: usize,
    pub name: Option<String>,
    pub bytes: Vec<u8>,
}

/// Cook selected clips against one imported skeleton. Results follow selection
/// order. Duplicate, unrelated and missing indices are rejected.
pub fn cook_bound_clips(
    source: &[u8],
    skin_index: usize,
    animation_indices: &[usize],
) -> Result<Vec<CookedBoundClip>, String> {
    if animation_indices.is_empty() || animation_indices.len() > 128 {
        return Err("Select between 1 and 128 animations".into());
    }
    let mut unique = HashSet::new();
    unique.try_reserve(animation_indices.len()).map_err(|_| "Unable to allocate animation selection")?;
    unique.extend(animation_indices.iter().copied());
    if unique.len() != animation_indices.len() {
        return Err("Duplicate animation selection".into());
    }
    let (document, buffers) = load_document(source)?;
    let skin_animations = skin_animations(&document, skin_index)?;
    let mut available = HashMap::new();
    available.try_reserve(skin_animations.len()).map_err(|_| "Unable to allocate animation lookup")?;
    available.extend(skin_animations.into_iter().map(|info| (info.source_index, info.name)));
    if animation_indices.iter().any(|index| !available.contains_key(index)) {
        return Err("Unknown or unrelated animation selection".into());
    }
    let imported = import_skin(source, skin_index)?;
    let mut result = Vec::new();
    result.try_reserve_exact(animation_indices.len()).map_err(|_| "Unable to allocate cooked animation clips")?;
    for &source_index in animation_indices {
        let clip = import_clip_loaded(&document, &buffers, &imported, skin_index, source_index)
            .map_err(|e| format!("Animation {source_index}: {e}"))?;
        let bytes = gv_animation::bound_clip::encode(&clip, &imported.skeleton).map_err(|e| e.to_string())?;
        result.push(CookedBoundClip { source_index, name: available[&source_index].clone(), bytes });
    }
    Ok(result)
}

/// Cook a bound clip from a local glTF or GLB with sidecars resolved.
pub fn cook_bound_clip_file(
    path: &std::path::Path,
    skin_index: usize,
    animation_index: usize,
) -> Result<Vec<u8>, String> {
    let source = crate::gltf_file::read_gltf_file(path)?;
    cook_bound_clip(&source, skin_index, animation_index)
}

/// Cook selected glTF animations into a motion-matching database.
/// Joint indices in `settings` use the imported skeleton's joint order.
/// Clip IDs in the database are the original glTF animation indices.
pub fn cook_motion_database(
    source: &[u8],
    skin_index: usize,
    animation_indices: &[usize],
    settings: gv_animation::motion_matching::MotionBakeSettings,
) -> Result<Vec<u8>, String> {
    use gv_animation::motion_matching::{bake_clip, MotionDatabase};
    if animation_indices.is_empty() || animation_indices.len() > 4096 {
        return Err("Invalid animation selection".into());
    }
    let mut unique = HashSet::new();
    unique.try_reserve(animation_indices.len()).map_err(|_| "Unable to allocate animation selection")?;
    unique.extend(animation_indices.iter().copied());
    if unique.len() != animation_indices.len() {
        return Err("Duplicate animation selection".into());
    }
    let (document, buffers) = load_document(source)?;
    let imported = import_skin(source, skin_index)?;
    let mut frames = Vec::new();
    for &index in animation_indices {
        let id = u32::try_from(index).map_err(|_| "Animation index exceeds limit")?;
        let clip = import_clip_loaded(&document, &buffers, &imported, skin_index, index)?;
        let baked = bake_clip(id, &clip, &imported.skeleton, settings).map_err(|e| e.to_string())?;
        if baked.len() > 1_000_000 - frames.len() {
            return Err("Motion database exceeds frame limit".into());
        }
        frames.try_reserve(baked.len()).map_err(|_| "Unable to grow motion database frame table")?;
        frames.extend(baked);
    }
    MotionDatabase::new(frames).and_then(|db| db.to_bytes()).map_err(|e| e.to_string())
}

/// Cook animations from a local glTF or GLB with external resources resolved.
pub fn cook_motion_database_file(
    path: &std::path::Path,
    skin_index: usize,
    animation_indices: &[usize],
    settings: gv_animation::motion_matching::MotionBakeSettings,
) -> Result<Vec<u8>, String> {
    let source = crate::gltf_file::read_gltf_file(path)?;
    cook_motion_database(&source, skin_index, animation_indices, settings)
}

fn import_clip_loaded(
    document: &gltf::Document,
    buffers: &[Vec<u8>],
    imported: &crate::gltf_skeleton::ImportedSkeleton,
    skin_index: usize,
    animation_index: usize,
) -> Result<AnimationClip, String> {
    let skin = document.skins().nth(skin_index).ok_or("Unknown glTF skin")?;
    let joint_nodes = skin.joints();
    let mut slots = HashMap::new();
    slots.try_reserve(joint_nodes.size_hint().0).map_err(|_| "Unable to allocate glTF animation joint lookup")?;
    for (slot, node) in joint_nodes.enumerate() {
        if slots.len() == slots.capacity() {
            slots.try_reserve(1).map_err(|_| "Unable to grow glTF animation joint lookup")?;
        }
        slots.insert(node.index(), imported.joint_remap[slot]);
    }
    let source_nodes = document.nodes();
    let mut nodes = Vec::new();
    nodes.try_reserve(source_nodes.size_hint().0).map_err(|_| "Unable to allocate glTF animation node table")?;
    for node in source_nodes {
        if nodes.len() == nodes.capacity() {
            nodes.try_reserve(1).map_err(|_| "Unable to grow glTF animation node table")?;
        }
        nodes.push(node);
    }
    let mut parents = Vec::new();
    parents.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate glTF animation parent table")?;
    parents.resize(nodes.len(), None);
    for node in &nodes {
        for child in node.children() {
            if parents[child.index()].replace(node.index()).is_some() {
                return Err("glTF node has multiple parents".into());
            }
        }
    }
    let mut ancestors = Vec::new();
    ancestors.try_reserve_exact(nodes.len()).map_err(|_| "Unable to allocate glTF animation ancestor table")?;
    ancestors.resize(nodes.len(), false);
    for &node in slots.keys() {
        let mut parent = parents[node];
        let mut steps = 0;
        while let Some(index) = parent {
            steps += 1;
            if steps > nodes.len() {
                return Err("glTF node cycle".into());
            }
            ancestors[index] = true;
            parent = parents[index];
        }
    }
    let animation = document.animations().nth(animation_index).ok_or("Unknown glTF animation")?;
    let mut channels = Vec::new();
    channels.try_reserve_exact(slots.len()).map_err(|_| "Unable to allocate glTF animation channels")?;
    channels.extend((0..slots.len()).map(|_| Channels::default()));
    let mut total_keys = 0usize;
    let mut duration = 0f32;
    for channel in animation.channels() {
        let node = channel.target().node().index();
        let Some(&joint) = slots.get(&node) else {
            if ancestors[node] {
                return Err("Animated non-joint ancestors are unsupported".into());
            }
            continue;
        };
        let local = Mat4::from_cols_array_2d(&nodes[node].transform().matrix());
        if !local.abs_diff_eq(imported.skeleton.joints()[joint].rest.matrix(), 1e-4) {
            return Err("Animated joints with folded ancestor transforms are unsupported".into());
        }
        let sampler = channel.sampler();
        let cubic = sampler.interpolation() == Interpolation::CubicSpline;
        let input = sampler.input();
        let output = sampler.output();
        let input_count = input.count();
        let output_count = output.count();
        use gltf::accessor::{DataType, Dimensions};
        if input.data_type() != DataType::F32
            || input.dimensions() != Dimensions::Scalar
            || input.normalized()
            || input_count == 0
            || input_count.checked_mul(if cubic { 3 } else { 1 }) != Some(output_count)
            || output.data_type() != DataType::F32
            || output.normalized()
        {
            return Err("Invalid glTF animation accessor".into());
        }
        total_keys = total_keys.checked_add(input_count).ok_or("Animation key count overflow")?;
        if total_keys > 1_000_000 {
            return Err("Animation exceeds key limit".into());
        }
        let width = match (channel.target().property(), output.dimensions()) {
            (gltf::animation::Property::Translation | gltf::animation::Property::Scale, Dimensions::Vec3) => 12,
            (gltf::animation::Property::Rotation, Dimensions::Vec4) => 16,
            _ => return Err("Unsupported glTF animation output".into()),
        };
        validate_accessor(input, 4, buffers)?;
        validate_accessor(output, width, buffers)?;
        let reader = channel.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
        let times = collect_animation_values(
            reader.read_inputs().ok_or("Unreadable animation times")?,
            input_count,
            "Unable to allocate glTF animation times",
        )?;
        if times.is_empty() || times.iter().any(|t| !t.is_finite() || *t < 0.) || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("Invalid animation times".into());
        }
        duration = duration.max(*times.last().unwrap());
        let track = &mut channels[joint];
        let component = match channel.target().property() {
            gltf::animation::Property::Translation => 0,
            gltf::animation::Property::Rotation => 1,
            gltf::animation::Property::Scale => 2,
            gltf::animation::Property::MorphTargetWeights => return Err("Morph animation is unsupported".into()),
        };
        track.steps[component] = sampler.interpolation() == Interpolation::Step;
        match reader.read_outputs().ok_or("Unreadable animation output")? {
            ReadOutputs::Translations(values) | ReadOutputs::Scales(values) => {
                let is_translation = matches!(channel.target().property(), gltf::animation::Property::Translation);
                let duplicate = if is_translation {
                    track.translation.is_some() || track.cubic.translation.is_some()
                } else {
                    track.scale.is_some() || track.cubic.scale.is_some()
                };
                if duplicate {
                    return Err("Duplicate animation channel".into());
                }
                let values = collect_animation_values(
                    values.map(|v| Vec3::from_array(v).extend(0.)),
                    output_count,
                    "Unable to allocate glTF animation vector values",
                )?;
                let (values, curve) = unpack_values(&times, values, cubic)?;
                if values.as_ref().is_some_and(|values| {
                    values.iter().any(|(_, value)| !is_translation && value.truncate().min_element() <= 0.)
                }) || curve.as_ref().is_some_and(|keys| {
                    !is_translation && keys.iter().any(|key| key.value.truncate().min_element() <= 0.)
                }) {
                    return Err("Invalid animation vector values".into());
                }
                let dest = if is_translation { &mut track.translation } else { &mut track.scale };
                *dest = if let Some(values) = values {
                    Some(collect_animation_values(
                        values.into_iter().map(|(t, v)| (t, v.truncate())),
                        times.len(),
                        "Unable to allocate glTF animation vector keys",
                    )?)
                } else {
                    None
                };
                if is_translation {
                    track.cubic.translation = curve;
                } else {
                    track.cubic.scale = curve;
                }
            }
            ReadOutputs::Rotations(values) => {
                if track.rotation.is_some() || track.cubic.rotation.is_some() {
                    return Err("Duplicate animation rotation".into());
                }
                let values = collect_animation_values(
                    values.into_f32().map(Vec4::from_array),
                    output_count,
                    "Unable to allocate glTF animation rotation values",
                )?;
                let (values, curve) = unpack_values(&times, values, cubic)?;
                if values.as_ref().is_some_and(|values| {
                    values.iter().any(|(_, value)| !Quat::from_array(value.to_array()).is_normalized())
                }) || curve
                    .as_ref()
                    .is_some_and(|keys| keys.iter().any(|key| !Quat::from_array(key.value.to_array()).is_normalized()))
                {
                    return Err("Invalid animation rotations".into());
                }
                track.rotation = if let Some(values) = values {
                    Some(collect_animation_values(
                        values.into_iter().map(|(t, v)| (t, Quat::from_array(v.to_array()))),
                        times.len(),
                        "Unable to allocate glTF animation rotation keys",
                    )?)
                } else {
                    None
                };
                track.cubic.rotation = curve;
            }
            ReadOutputs::MorphTargetWeights(_) => return Err("Morph animation is unsupported".into()),
        }
    }
    if duration <= 0. {
        return Err("Animation has no positive duration for this skin".into());
    }
    let mut tracks = Vec::new();
    tracks.try_reserve_exact(channels.len()).map_err(|_| "Unable to allocate animation tracks")?;
    let mut steps = Vec::new();
    steps.try_reserve_exact(channels.len()).map_err(|_| "Unable to allocate animation step flags")?;
    let mut cubic = Vec::new();
    cubic.try_reserve_exact(channels.len()).map_err(|_| "Unable to allocate cubic animation tracks")?;
    for (joint, channel) in imported.skeleton.joints().iter().zip(channels) {
        let time_count = [
            channel.translation.as_ref().map_or(0, Vec::len),
            channel.cubic.translation.as_ref().map_or(0, Vec::len),
            channel.rotation.as_ref().map_or(0, Vec::len),
            channel.cubic.rotation.as_ref().map_or(0, Vec::len),
            channel.scale.as_ref().map_or(0, Vec::len),
            channel.cubic.scale.as_ref().map_or(0, Vec::len),
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or("Animation time count overflow")?;
        let mut times = Vec::new();
        times.try_reserve_exact(time_count).map_err(|_| "Unable to allocate animation sample times")?;
        if let Some(keys) = &channel.translation {
            times.extend(keys.iter().map(|k| k.0));
        }
        if let Some(keys) = &channel.cubic.translation {
            times.extend(keys.iter().map(|key| key.time));
        }
        if let Some(keys) = &channel.rotation {
            times.extend(keys.iter().map(|k| k.0));
        }
        if let Some(keys) = &channel.cubic.rotation {
            times.extend(keys.iter().map(|key| key.time));
        }
        if let Some(keys) = &channel.scale {
            times.extend(keys.iter().map(|k| k.0));
        }
        if let Some(keys) = &channel.cubic.scale {
            times.extend(keys.iter().map(|key| key.time));
        }
        times.sort_by(f32::total_cmp);
        times.dedup();
        let key_count = times.len();
        let keys = collect_animation_values(
            times.into_iter().map(|time| {
                let mut local: Transform = joint.rest;
                if let Some(keys) = &channel.translation {
                    local.translation = sample(keys, time, channel.steps[0], |a, b, t| a.lerp(b, t));
                }
                if let Some(keys) = &channel.scale {
                    local.scale = sample(keys, time, channel.steps[2], |a, b, t| a.lerp(b, t));
                }
                if let Some(keys) = &channel.rotation {
                    local.rotation = sample(keys, time, channel.steps[1], |a, b, t| {
                        a.slerp(if a.dot(b) < 0. { -b } else { b }, t).normalize()
                    });
                }
                Keyframe { time, local }
            }),
            key_count,
            "Unable to allocate sampled animation keys",
        )?;
        tracks.push(keys);
        steps.push(channel.steps);
        cubic.push(channel.cubic);
    }
    AnimationClip::with_step_components(duration, tracks, steps)
        .and_then(|clip| clip.with_cubic_components(cubic))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;

    #[test]
    fn cooks_gltf_motion_database_with_imported_joint_order() {
        use gv_animation::motion_matching::{MotionBakeSettings, MotionDatabase};
        let mut bytes = Vec::new();
        for value in [0.0f32, 1., 0., 0., 0., 1., 0., 0.] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
        let source = format!(
            r#"{{
            "asset":{{"version":"2.0"}},
            "nodes":[{{"name":"root","children":[1,2]}},{{"name":"left"}},{{"name":"right"}}],
            "skins":[{{"joints":[0,1,2],"skeleton":0}}],
            "buffers":[{{"byteLength":32,"uri":"data:application/octet-stream;base64,{payload}"}}],
            "bufferViews":[{{"buffer":0,"byteLength":8}},{{"buffer":0,"byteOffset":8,"byteLength":24}}],
            "accessors":[
                {{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
                {{"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}}
            ],
            "animations":[{{"samplers":[{{"input":0,"output":1}}],
                "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}]
        }}"#
        );
        let settings = MotionBakeSettings {
            root: 0,
            feet: [1, 2],
            sample_hz: 2.,
            horizons: [0.1, 0.2, 0.3],
            playback: gv_animation::Playback::Loop,
        };
        let bound = cook_bound_clip(source.as_bytes(), 0, 0).unwrap();
        let skeleton = import_skin(source.as_bytes(), 0).unwrap().skeleton;
        let bound_decoded = gv_animation::bound_clip::decode(&bound, &skeleton).unwrap();
        assert_eq!(bound_decoded.joint_count(), skeleton.joints().len());
        assert!(cook_bound_clip(source.as_bytes(), 0, 1).is_err());
        let clip_bytes = cook_clip(source.as_bytes(), 0, 0).unwrap();
        let decoded = AnimationClip::from_cooked_bytes(&clip_bytes).unwrap();
        let skeleton = import_skin(source.as_bytes(), 0).unwrap().skeleton;
        let original = import_clip(source.as_bytes(), 0, 0).unwrap();
        let a = original.sample(&skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        let b = decoded.sample(&skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        assert_eq!(a[0].translation, b[0].translation);
        assert!(cook_clip(source.as_bytes(), 0, 1).is_err());
        let cooked = cook_motion_database(source.as_bytes(), 0, &[0], settings).unwrap();
        let database = MotionDatabase::from_bytes(&cooked).unwrap();
        assert_eq!(database.to_bytes().unwrap(), cooked);
        assert!(cook_motion_database(source.as_bytes(), 0, &[0, 0], settings).is_err());
        assert!(cook_motion_database(source.as_bytes(), 0, &[1], settings).is_err());
    }

    #[test]
    fn imports_geometry_and_only_clips_for_the_selected_skin() {
        let mut bytes = Vec::new();
        for v in [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..3 {
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        }
        for _ in 0..3 {
            bytes.extend_from_slice(&[255, 0, 0, 0]);
        }
        for v in [0.0f32, 1., 0., 0., 0., 2., 0., 0.] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
        let source = format!(
            r#"{{
          "asset":{{"version":"2.0"}},
          "nodes":[{{"name":"joint"}},{{"mesh":0,"skin":0}},{{"name":"other"}},{{"mesh":0,"skin":0}}],
          "skins":[{{"joints":[0]}}],
          "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}}}}]}}],
          "buffers":[{{"byteLength":92,"uri":"data:application/octet-stream;base64,{payload}"}}],
          "bufferViews":[
            {{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":12}},
            {{"buffer":0,"byteOffset":48,"byteLength":12}},{{"buffer":0,"byteOffset":60,"byteLength":8}},
            {{"buffer":0,"byteOffset":68,"byteLength":24}}
          ],
          "accessors":[
            {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
            {{"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"}},
            {{"bufferView":2,"componentType":5121,"normalized":true,"count":3,"type":"VEC4"}},
            {{"bufferView":3,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
            {{"bufferView":4,"componentType":5126,"count":2,"type":"VEC3"}}
          ],
          "animations":[
            {{"name":"move","samplers":[{{"input":3,"output":4}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}},
            {{"name":"other","samplers":[{{"input":3,"output":4}}],"channels":[{{"sampler":0,"target":{{"node":2,"path":"translation"}}}}]}},
            {{"name":"move-step","samplers":[{{"input":3,"output":4,"interpolation":"STEP"}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}
          ]
        }}"#
        );
        for mode in [5, 6] {
            let strip_or_fan = source.replace(r#""attributes":{"#, &format!(r#""mode":{mode},"attributes":{{"#));
            assert_ne!(strip_or_fan, source);
            assert_eq!(list_skinned_primitives(strip_or_fan.as_bytes()).unwrap().len(), 1);
            let imported = import_animated_primitive(strip_or_fan.as_bytes(), 0, 0, 0).unwrap();
            assert_eq!(imported.geometry.mesh.indices, [0, 1, 2]);
        }
        let entries = list_skinned_primitives(source.as_bytes()).unwrap();
        let clips = list_skin_animations(source.as_bytes(), 0).unwrap();
        assert_eq!(clips.iter().map(|clip| clip.source_index).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(clips[0].name.as_deref(), Some("move"));
        assert!(clips.iter().all(|clip| clip.relevant_channels == 1));
        assert!(list_skin_animations(source.as_bytes(), 1).is_err());
        let selected = import_selected_primitive_clips(source.as_bytes(), 0, 0, 0, &[2]).unwrap();
        assert_eq!(selected.clips.len(), 1);
        assert_eq!(selected.clips[0].source_index, 2);
        assert!(import_selected_primitive_clips(source.as_bytes(), 0, 0, 0, &[]).unwrap().clips.is_empty());
        assert!(import_selected_primitive_clips(source.as_bytes(), 0, 0, 0, &[0, 0]).is_err());
        assert!(import_selected_primitive_clips(source.as_bytes(), 0, 0, 0, &[1]).is_err());
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].mesh_index, entries[0].primitive_index, entries[0].skin_index), (0, 0, 0));
        let asset = import_animated_primitive(source.as_bytes(), 0, 0, 0).unwrap();
        assert_eq!(asset.geometry.mesh.indices, [0, 1, 2]);
        assert_eq!(asset.clips.len(), 2);
        assert_eq!(asset.clips[1].source_index, 2);
        let standalone = import_clip(source.as_bytes(), 0, 2).unwrap();
        let skeleton = &asset.geometry.skin.skeleton.skeleton;
        let shared_pose = asset.clips[1].clip.sample(skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        let standalone_pose = standalone.sample(skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        assert_eq!(shared_pose[0].translation, standalone_pose[0].translation);
        assert_eq!(shared_pose[0].translation, Vec3::ZERO);
        assert_eq!(asset.clips[0].source_index, 0);
        assert_eq!(asset.clips[0].name.as_deref(), Some("move"));
        let pose = asset.clips[0]
            .clip
            .sample(&asset.geometry.skin.skeleton.skeleton, 0.5, gv_animation::Playback::Clamp)
            .unwrap();
        assert!(pose[0].translation.abs_diff_eq(Vec3::X, 1e-5));
        assert!(import_animated_primitive(source.as_bytes(), 0, 0, 1).is_err());
        let path = std::env::temp_dir().join(format!("gv-animated-{}.gltf", uuid::Uuid::new_v4()));
        std::fs::write(&path, &source).unwrap();
        let loaded = import_animated_primitive_file(&path, 0, 0, 0);
        let listed = list_skin_animations_file(&path, 0).unwrap();
        assert_eq!(listed.len(), 2);
        let cooked = cook_bound_clips(source.as_bytes(), 0, &[2, 0]).unwrap();
        assert_eq!(cooked.iter().map(|c| c.source_index).collect::<Vec<_>>(), [2, 0]);
        let skeleton = import_skin(source.as_bytes(), 0).unwrap().skeleton;
        for clip in &cooked {
            gv_animation::bound_clip::decode(&clip.bytes, &skeleton).unwrap();
        }
        assert!(cook_bound_clips(source.as_bytes(), 0, &[0, 0]).is_err());
        assert!(cook_bound_clips(source.as_bytes(), 0, &[usize::MAX]).is_err());
        assert!(cook_bound_clips(source.as_bytes(), 0, &[]).is_err());
        let selected = import_selected_primitive_clips_file(&path, 0, 0, 0, &[2]).unwrap();
        assert_eq!(selected.clips[0].source_index, 2);
        let settings = crate::gltf_settings::SkinImportSettings::new(
            0,
            0,
            0,
            crate::gltf_settings::ClipSelection::Selected(vec![2]),
        )
        .unwrap();
        let restored = crate::gltf_settings::SkinImportSettings::from_json(&settings.to_json().unwrap()).unwrap();
        let reimported = restored.import_file(&path).unwrap();
        assert_eq!(reimported.clips[0].source_index, 2);
        let prepared = restored.prepare_file(&path).unwrap();
        let fingerprint = prepared.fingerprint();
        let asset_id = crate::AssetId(uuid::Uuid::new_v4());
        let mut ledger = crate::gltf_settings::ImportLedger::default();
        assert!(prepared.import_if_changed(&ledger, asset_id, true).unwrap().is_some());
        assert!(prepared.publish_if_changed(&mut ledger, asset_id, true, |_| Err("write failed".into())).is_err());
        assert!(!ledger.matches(asset_id, fingerprint));
        assert_eq!(
            prepared
                .publish_if_changed(&mut ledger, asset_id, true, |asset| {
                    assert_eq!(asset.clips[0].source_index, 2);
                    Ok(())
                })
                .unwrap(),
            crate::gltf_settings::ImportOutcome::Published
        );
        assert_eq!(
            prepared.publish_if_changed(&mut ledger, asset_id, true, |_| panic!("unexpected publish")).unwrap(),
            crate::gltf_settings::ImportOutcome::Reused
        );
        assert!(prepared.import_if_changed(&ledger, asset_id, true).unwrap().is_none());
        assert!(prepared.import_if_changed(&ledger, asset_id, false).unwrap().is_some());
        std::fs::write(&path, b"invalid source").unwrap();
        assert!(restored.prepare_file(&path).is_err());
        assert_eq!(prepared.fingerprint(), fingerprint);
        assert_eq!(prepared.import().unwrap().clips[0].source_index, 2);
        let external = source.replace(&format!("data:application/octet-stream;base64,{payload}"), "missing.bin");
        std::fs::write(&path, external).unwrap();
        assert_eq!(list_skin_animations_file(&path, 0).unwrap().len(), 2);
        assert_eq!(list_skinned_primitives_file(&path).unwrap().len(), 1);
        assert!(restored.prepare_file(&path).is_err());
        std::fs::remove_file(path).unwrap();
        assert_eq!(loaded.unwrap().clips.len(), 2);
    }

    #[test]
    fn imports_cubic_translation_tangents() {
        let mut bytes = Vec::new();
        for value in [
            0.0f32, 1., // times
            0., 0., 0., 0., 0., 0., 4., 0., 0., // incoming, value, outgoing
            0., 0., 0., 2., 0., 0., 0., 0., 0.,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
        let source = format!(
            r#"{{
            "asset":{{"version":"2.0"}},
            "nodes":[{{}}],"skins":[{{"joints":[0]}}],
            "buffers":[{{"byteLength":80,"uri":"data:application/octet-stream;base64,{payload}"}}],
            "bufferViews":[{{"buffer":0,"byteLength":8}},{{"buffer":0,"byteOffset":8,"byteLength":72}}],
            "accessors":[
                {{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
                {{"bufferView":1,"componentType":5126,"count":6,"type":"VEC3"}}
            ],
            "animations":[{{"samplers":[{{"input":0,"output":1,"interpolation":"CUBICSPLINE"}}],
                "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}]
        }}"#
        );
        let skeleton = import_skin(source.as_bytes(), 0).unwrap().skeleton;
        let clip = import_clip(source.as_bytes(), 0, 0).unwrap();
        let pose = clip.sample(&skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        assert!(pose[0].translation.abs_diff_eq(Vec3::X * 1.5, 1e-5));
    }

    #[test]
    fn imports_mixed_linear_and_step_channels() {
        let mut bytes = Vec::new();
        for value in [
            0.0f32, 1., // times
            0., 0., 0., 2., 0., 0., // translations
            0., 0., 0., 1., 0., 0., 0., 1., // rotations
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
        let source = format!(
            r#"{{
          "asset":{{"version":"2.0"}},
          "nodes":[{{"name":"root"}}],"skins":[{{"joints":[0]}}],
          "buffers":[{{"byteLength":64,"uri":"data:application/octet-stream;base64,{payload}"}}],
          "bufferViews":[{{"buffer":0,"byteLength":8}},{{"buffer":0,"byteOffset":8,"byteLength":24}},{{"buffer":0,"byteOffset":32,"byteLength":32}}],
          "accessors":[
            {{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
            {{"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}},
            {{"bufferView":2,"componentType":5126,"count":2,"type":"VEC4"}}
          ],
          "animations":[{{
            "samplers":[{{"input":0,"output":1,"interpolation":"LINEAR"}},{{"input":0,"output":2,"interpolation":"LINEAR"}}],
            "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}},{{"sampler":1,"target":{{"node":0,"path":"rotation"}}}}]
          }}]
        }}"#
        );
        let imported = import_skin(source.as_bytes(), 0).unwrap();
        let clip = import_clip(source.as_bytes(), 0, 0).unwrap();
        let pose = clip.sample(&imported.skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        assert!(pose[0].translation.abs_diff_eq(Vec3::X, 1e-5));
        let stepped = import_clip(source.replacen("LINEAR", "STEP", 1).as_bytes(), 0, 0).unwrap();
        let halfway = stepped.sample(&imported.skeleton, 0.5, gv_animation::Playback::Clamp).unwrap();
        assert_eq!(halfway[0].translation, Vec3::ZERO);
        let endpoint = stepped.sample(&imported.skeleton, 1., gv_animation::Playback::Clamp).unwrap();
        assert_eq!(endpoint[0].translation, Vec3::X * 2.);
        assert!(import_clip(source.replace("LINEAR", "CUBICSPLINE").as_bytes(), 0, 0).is_err());
    }
}
