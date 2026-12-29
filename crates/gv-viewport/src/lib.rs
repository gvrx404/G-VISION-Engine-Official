//! Shared offscreen GPU viewport for Studio and future runtime hosts.
//! Rendering is performed by `gv-render-wgpu`; this crate owns egui texture
//! presentation, resize policy, viewport timing and renderer diagnostics.
use glam::{Mat4, Vec3};
use gv_assets::mesh::{MaterialTexture, MeshSection, Wrap};
use gv_core::scene::{scene_world_transforms, SceneDocument, SceneObject, SceneTransform};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    BoxInstance, ForwardRenderer, GpuContext, MeshDraw, MeshTexture, MeshVertex, PointLight, SpotLight,
};
use std::collections::HashMap;
use std::sync::{mpsc, Arc, Weak};
use std::time::{Duration, Instant};

const FRAME_INTERVAL: Duration = Duration::from_millis(16);
const PROJECT_PREPARATION_MESH_CACHE_ENTRIES: usize = 256;
const PROJECT_PREPARATION_MESH_CACHE_BUDGET: usize = 128 * 1024 * 1024;
const GROUNDED_FOOTING: &str = include_str!("../data/grounded_footing.txt");
pub const DEFAULT_LIGHTS: ViewportLights = ViewportLights {
    sun: [-0.55, 0.83, 0.42, 1.],
    ambient: 1.,
    shadow_bias: 0.00065,
    shadow_radius: 1,
    exposure_ev: 0.,
    tone_mapper: gv_render_wgpu::ToneMapper::Filmic,
    point: None,
    spot: None,
};

/// Build the renderer's primitive instances from an editor-authored scene.
/// Mesh objects are skipped because their geometry is submitted through the mesh batch.
/// Invalid hierarchy, transform, or material data rejects the whole snapshot.
pub fn scene_box_instances(objects: &[SceneObject]) -> Option<Vec<BoxInstance>> {
    let transforms = scene_world_transforms(objects)?;
    let mut boxes = Vec::new();
    boxes.try_reserve(objects.len()).ok()?;
    for (object, transform) in objects.iter().zip(transforms) {
        if object.mesh.is_some() {
            continue;
        }
        if object.material.iter().any(|value| !value.is_finite()) {
            return None;
        }
        boxes.push(BoxInstance {
            center: transform.position.to_array(),
            half_size: (transform.scale * 0.5).to_array(),
            material: object.material,
            rotation: transform.rotation.to_array(),
        });
    }
    Some(boxes)
}

/// Build primitive instances from a complete scene document.
pub fn document_box_instances(document: &SceneDocument) -> Option<Vec<BoxInstance>> {
    scene_box_instances(&document.objects)
}

/// CPU-side render data prepared from one validated authored scene and its project assets.
#[derive(Default)]
pub struct SceneRenderData {
    pub boxes: Vec<BoxInstance>,
    pub mesh_vertices: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub mesh_sections: Vec<MeshSection>,
    /// Local half extents aligned with the source scene's objects for physics setup.
    pub mesh_local_half_extents: Vec<Option<Vec3>>,
    /// Terrain control maps aligned with source scene object indices.
    pub terrain_surfaces: Vec<(usize, gv_terrain::TerrainRegion)>,
    /// Imported glTF skins and their clips, aligned with source scene objects.
    pub skinned_primitives: Vec<(usize, SceneTransform, gv_assets::gltf_animation::ImportedAnimatedPrimitive)>,
}

pub fn terrain_surface_instances(
    data: &SceneRenderData,
    objects: &[SceneObject],
) -> Result<Vec<(gv_terrain::TerrainRegion, SceneTransform)>, String> {
    let transforms =
        scene_world_transforms(objects).ok_or_else(|| "Scene hierarchy or transforms are invalid".to_owned())?;
    let mut surfaces = Vec::new();
    surfaces.try_reserve_exact(data.terrain_surfaces.len()).map_err(|error| error.to_string())?;
    for (index, region) in &data.terrain_surfaces {
        let transform = transforms.get(*index).copied().ok_or("Terrain region object index is invalid")?;
        surfaces.push((region.clone(), transform));
    }
    Ok(surfaces)
}

/// One prepared project skin with its clips and scene-object attachment.
pub struct SceneSkin {
    skin: gv_render_wgpu::asset_skinning::ImportedSkinning,
    clips: Vec<gv_assets::gltf_animation::NamedClip>,
    animation: Option<gv_animation::state_machine::AnimationMachine>,
    pose_scratch: gv_animation::state_machine::PoseScratch,
    pub object_index: usize,
    grounding: Option<gv_animation::grounded_ik::GroundedLegs>,
    grounding_scratch: gv_animation::grounded_ik::GroundedScratch,
    surfaces: Vec<Option<gv_animation::grounded_ik::GroundSample>>,
    pose: Vec<gv_animation::Transform>,
    grounded_pose: Vec<gv_animation::Transform>,
    last_tick: Option<u64>,
    terrain_surfaces: Vec<(gv_terrain::TerrainRegion, SceneTransform)>,
}

impl SceneSkin {
    pub fn skin(&self) -> &gv_render_wgpu::asset_skinning::ImportedSkinning {
        &self.skin
    }

    pub fn has_grounded_ik(&self) -> bool {
        self.grounding.is_some()
    }

    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    pub fn clip_name(&self, index: usize) -> Option<&str> {
        self.clips.get(index).map(|clip| clip.name.as_deref().unwrap_or("Animation"))
    }

    pub fn clip_label(&self, index: usize) -> Option<String> {
        self.clips.get(index).map(|clip| {
            clip.name
                .clone()
                .filter(|name| !name.trim().is_empty())
                .unwrap_or_else(|| format!("Animation {}", index + 1))
        })
    }

    pub fn current_clip(&self) -> Option<usize> {
        self.animation.as_ref().map(gv_animation::state_machine::AnimationMachine::current)
    }

    /// Start a fixed-step crossfade to an imported clip, keeping loop phase aligned.
    pub fn transition_to_clip(&mut self, index: usize) -> Result<(), String> {
        let animation = self.animation.as_mut().ok_or("Skinned project has no animation clips")?;
        let blend_seconds = animation_transition_seconds()?;
        animation.transition_synced_to(index, blend_seconds, self.skin.skeleton()).map_err(|error| error.to_string())
    }
}

fn animation_transition_seconds() -> Result<f32, String> {
    let seconds = include_str!("../data/animation_transition.txt").trim().parse::<f32>().map_err(|e| e.to_string())?;
    if seconds.is_finite() && (0.0..=2.0).contains(&seconds) {
        Ok(seconds)
    } else {
        Err("Animation transition duration must be between zero and two seconds".into())
    }
}

fn build_project_animation(
    clips: &[gv_assets::gltf_animation::NamedClip],
    skeleton: &gv_animation::Skeleton,
) -> Result<Option<gv_animation::state_machine::AnimationMachine>, String> {
    if clips.is_empty() {
        return Ok(None);
    }
    let states = clips
        .iter()
        .map(|clip| gv_animation::state_machine::AnimationState {
            clip: clip.clip.clone(),
            playback: gv_animation::Playback::Loop,
            speed: 1.0,
        })
        .collect();
    gv_animation::state_machine::AnimationMachine::new(states, 0, skeleton).map(Some).map_err(|error| error.to_string())
}

fn sample_project_ground(
    position: Vec3,
    terrain_surfaces: &[(gv_terrain::TerrainRegion, SceneTransform)],
) -> Option<gv_animation::grounded_ik::GroundSample> {
    for (region, transform) in terrain_surfaces {
        let local = transform.rotation.conjugate() * (position - transform.position) / transform.scale;
        let Some(sample) = gv_terrain::surface::sample(region, f64::from(local.x), f64::from(local.z)) else {
            continue;
        };
        let local_normal = Vec3::new(-(sample.dx as f32), 1.0, -(sample.dz as f32)).normalize_or_zero();
        let normal = (transform.rotation * (local_normal / transform.scale)).normalize_or_zero();
        let world_height = (transform.position
            + transform.rotation * (Vec3::new(local.x, sample.height as f32, local.z) * transform.scale))
            .y;
        if world_height.is_finite() && normal.is_finite() && normal.length_squared() > 0.5 {
            return Some(gv_animation::grounded_ik::GroundSample {
                height: world_height,
                normal,
                velocity: Vec3::ZERO,
            });
        }
    }
    None
}

fn named_leg_chains(skeleton: &gv_animation::Skeleton) -> Vec<gv_animation::grounded_ik::Leg> {
    let joints = skeleton.joints();
    let find = |side: &str, roles: &[&str], excluded: Option<usize>| {
        joints.iter().enumerate().position(|(index, joint)| {
            if excluded == Some(index) {
                return false;
            }
            let name = joint.name.to_ascii_lowercase();
            let side_matches = name.contains(side)
                || (side == "left" && (name.starts_with("l_") || name.starts_with("l ")))
                || (side == "right" && (name.starts_with("r_") || name.starts_with("r ")));
            side_matches && roles.iter().any(|role| name.contains(role))
        })
    };
    let mut legs = Vec::new();
    for (side, pole) in [("left", Vec3::Z), ("right", -Vec3::Z)] {
        let Some(root) = find(side, &["upleg", "upperleg", "thigh"], None) else { continue };
        let Some(middle) = find(side, &["leg", "knee", "calf", "lowerleg", "leglower"], Some(root)) else {
            continue;
        };
        let Some(tip) = find(side, &["foot", "ankle"], Some(middle)) else { continue };
        if joints.get(middle).and_then(|joint| joint.parent) == Some(root)
            && joints.get(tip).and_then(|joint| joint.parent) == Some(middle)
        {
            legs.push(gv_animation::grounded_ik::Leg {
                chain: [root, middle, tip],
                pole_model: pole,
                local_up: Vec3::Y,
            });
        }
    }
    legs
}

fn grounded_contact_settings() -> Result<(gv_animation::foot_plant::ContactSettings, f32, f32), String> {
    let values = GROUNDED_FOOTING
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .flat_map(str::split_whitespace)
        .map(str::parse::<f32>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Invalid grounded footing settings: {error}"))?;
    if values.len() != 6 || values.iter().any(|value| !value.is_finite()) {
        return Err("Grounded footing settings need six finite values".into());
    }
    Ok((
        gv_animation::foot_plant::ContactSettings {
            enter_height: values[0],
            exit_height: values[1],
            enter_speed: values[2],
            exit_speed: values[3],
            enter_seconds: values[4],
            exit_seconds: values[5],
        },
        values[4],
        values[5],
    ))
}

/// Resolve project-root mesh references, decode them through `gv-assets`, and assemble one
/// world-space primitive and mesh batch for a runtime or editor viewport.
pub fn prepare_project_scene(root: &std::path::Path, document: &SceneDocument) -> Result<SceneRenderData, String> {
    let transforms = scene_world_transforms(&document.objects)
        .ok_or_else(|| "Scene hierarchy or transforms are invalid".to_owned())?;
    let mesh_paths = validate_project_mesh_references(root, &document.objects)?;
    let mut result = SceneRenderData::default();
    result.boxes.try_reserve(document.objects.len()).map_err(|error| error.to_string())?;
    result.mesh_local_half_extents.try_reserve(document.objects.len()).map_err(|error| error.to_string())?;
    let mut mesh_cache = HashMap::new();
    mesh_cache.try_reserve(document.objects.len().min(256)).map_err(|error| error.to_string())?;
    let mut cached_mesh_bytes = 0usize;
    for (object, transform) in document.objects.iter().zip(transforms) {
        let Some(name) = object.mesh.as_deref() else {
            result.mesh_local_half_extents.push(None);
            if object.material.iter().any(|value| !value.is_finite()) {
                return Err(format!("{}: primitive material is non-finite", object.name));
            }
            result.boxes.push(BoxInstance {
                center: transform.position.to_array(),
                half_size: (transform.scale * 0.5).to_array(),
                material: object.material,
                rotation: transform.rotation.to_array(),
            });
            continue;
        };
        if !gv_core::scene::valid_mesh_name(name) {
            return Err(format!("{}: invalid project mesh reference {name:?}", object.name));
        }
        if name.ends_with(".glb") || name.ends_with(".gltf") {
            let path = mesh_paths.get(name).ok_or_else(|| format!("Validated project mesh path is missing: {name}"))?;
            let primitives = gv_assets::gltf_animation::list_skinned_primitives_file(path)
                .map_err(|error| format!("{name}: could not inspect project skin: {error}"))?;
            if !primitives.is_empty() {
                if !result.skinned_primitives.is_empty() {
                    return Err("Play currently supports one skinned character primitive per scene".into());
                }
                let primitive = primitives.first().ok_or_else(|| format!("{name}: skinned primitive is missing"))?;
                let animated = gv_assets::gltf_animation::import_animated_primitive_file(
                    path,
                    primitive.mesh_index,
                    primitive.primitive_index,
                    primitive.skin_index,
                )
                .map_err(|error| format!("{name}: could not import skinned character: {error}"))?;
                let object_index = result.mesh_local_half_extents.len();
                result.mesh_local_half_extents.push(Some(mesh_local_half_extents(&animated.geometry.mesh)));
                result.skinned_primitives.push((object_index, transform, animated));
                continue;
            }
        }
        if let Some(mesh) = mesh_cache.get(name) {
            if name.ends_with(".gvc") {
                let path =
                    mesh_paths.get(name).ok_or_else(|| format!("Validated project mesh path is missing: {name}"))?;
                let bytes = gv_assets::gltf_file::read_mesh_source(path)
                    .map_err(|error| format!("{name}: could not read project terrain cell: {error}"))?;
                let (region, _) = gv_terrain::cell::decode(&bytes).ok_or_else(|| {
                    format!("{name}: project terrain cell is invalid or contains no visible geometry")
                })?;
                result.terrain_surfaces.push((result.mesh_local_half_extents.len(), region));
            }
            result.mesh_local_half_extents.push(Some(mesh_local_half_extents(mesh)));
            append_project_mesh(&mut result, mesh, object, transform, name)?;
        } else {
            let path = mesh_paths.get(name).ok_or_else(|| format!("Validated project mesh path is missing: {name}"))?;
            let terrain_region = if name.ends_with(".gvc") {
                let bytes = gv_assets::gltf_file::read_mesh_source(path)
                    .map_err(|error| format!("{name}: could not read project terrain cell: {error}"))?;
                let (region, blocks) = gv_terrain::cell::decode(&bytes).ok_or_else(|| {
                    format!("{name}: project terrain cell is invalid or contains no visible geometry")
                })?;
                let mesh = gv_terrain::cell::build_mesh(&region, &blocks).ok_or_else(|| {
                    format!("{name}: project terrain cell is invalid or contains no visible geometry")
                })?;
                result.terrain_surfaces.push((result.mesh_local_half_extents.len(), region));
                Some(mesh)
            } else {
                None
            };
            let mesh = match terrain_region {
                Some(mesh) => mesh,
                None => gv_assets::mesh_loader::load_mesh_file(path)
                    .map_err(|error| format!("{name}: could not decode project mesh: {error}"))?,
            };
            result.mesh_local_half_extents.push(Some(mesh_local_half_extents(&mesh)));
            append_project_mesh(&mut result, &mesh, object, transform, name)?;
            let mesh_bytes = decoded_mesh_bytes(&mesh);
            if mesh_cache.len() < PROJECT_PREPARATION_MESH_CACHE_ENTRIES
                && mesh_bytes <= PROJECT_PREPARATION_MESH_CACHE_BUDGET.saturating_sub(cached_mesh_bytes)
            {
                cached_mesh_bytes = cached_mesh_bytes.saturating_add(mesh_bytes);
                mesh_cache.insert(name.to_owned(), mesh);
            }
        }
    }
    Ok(result)
}

fn validate_project_mesh_references(
    root: &std::path::Path,
    objects: &[SceneObject],
) -> Result<HashMap<String, std::path::PathBuf>, String> {
    let mut paths = HashMap::new();
    paths.try_reserve(objects.len()).map_err(|error| format!("Could not allocate project mesh path map: {error}"))?;
    let mut errors = Vec::new();
    errors
        .try_reserve(objects.len())
        .map_err(|error| format!("Could not allocate project mesh diagnostics: {error}"))?;
    for object in objects {
        let Some(name) = object.mesh.as_deref() else { continue };
        if paths.contains_key(name) {
            continue;
        }
        if !gv_core::scene::valid_mesh_name(name) {
            errors.push(format!("{}: invalid project mesh reference {name:?}", object.name));
            continue;
        }
        let relative = std::path::Path::new("assets/meshes").join(name);
        match gv_project::resolve_asset(root, &relative) {
            Ok(path) => {
                paths.insert(name.to_owned(), path);
            }
            Err(error) => errors.push(format!("{}: {name}: could not resolve project mesh: {error}", object.name)),
        }
    }
    if errors.is_empty() {
        Ok(paths)
    } else {
        Err(format!("Project mesh reference validation failed:\n{}", errors.join("\n")))
    }
}

fn mesh_local_half_extents(mesh: &gv_assets::mesh::Mesh) -> Vec3 {
    (mesh.bounds_max - mesh.bounds_min).max(Vec3::splat(0.0001)) * 0.5
}

fn append_project_mesh(
    result: &mut SceneRenderData,
    mesh: &gv_assets::mesh::Mesh,
    object: &SceneObject,
    transform: SceneTransform,
    name: &str,
) -> Result<(), String> {
    append_mesh_instance(
        mesh,
        transform,
        object.material,
        object.pbr_override,
        &mut result.mesh_vertices,
        &mut result.mesh_indices,
        &mut result.mesh_sections,
    )
    .map_err(|error| format!("{name}: {error}"))
}

fn decoded_mesh_bytes(mesh: &gv_assets::mesh::Mesh) -> usize {
    let geometry = mesh
        .vertices
        .capacity()
        .saturating_mul(std::mem::size_of::<gv_assets::mesh::Vertex>())
        .saturating_add(mesh.indices.capacity().saturating_mul(std::mem::size_of::<u32>()))
        .saturating_add(mesh.sections.capacity().saturating_mul(std::mem::size_of::<MeshSection>()));
    mesh.sections.iter().fold(geometry, |total, section| {
        [
            &section.base_color,
            &section.metallic_roughness,
            &section.emissive,
            &section.normal_map,
            &section.ambient_occlusion,
        ]
        .into_iter()
        .flatten()
        .fold(total, |bytes, texture| {
            bytes
                .saturating_add(std::mem::size_of::<gv_assets::mesh::MaterialTexture>())
                .saturating_add(texture.rgba.capacity())
        })
    })
}

/// Append one decoded mesh instance to the shared world-space render batch.
/// Texture references and source indices are preserved through section-local offsetting.
pub fn append_mesh_instance(
    mesh: &gv_assets::mesh::Mesh,
    transform: SceneTransform,
    material: [f32; 4],
    pbr_override: Option<[f32; 2]>,
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    sections: &mut Vec<MeshSection>,
) -> Result<(), String> {
    if mesh.vertices.is_empty()
        || mesh.indices.is_empty()
        || !mesh.indices.len().is_multiple_of(3)
        || mesh.sections.len() > gv_assets::mesh::MAX_MESH_SECTIONS
        || mesh.indices.iter().any(|index| *index as usize >= mesh.vertices.len())
        || !mesh.bounds_min.is_finite()
        || !mesh.bounds_max.is_finite()
        || mesh.bounds_min.cmpgt(mesh.bounds_max).any()
        || mesh.sections.iter().any(|section| {
            section.indices.start > section.indices.end || section.indices.end as usize > mesh.indices.len()
        })
    {
        return Err("Mesh geometry or material section indices are invalid".into());
    }
    let mut section_end = 0;
    for section in &mesh.sections {
        if section.indices.start != section_end
            || section.indices.end <= section.indices.start
            || !section.indices.start.is_multiple_of(3)
            || !section.indices.end.is_multiple_of(3)
        {
            return Err("Mesh material sections must cover contiguous triangle ranges".into());
        }
        if [
            &section.base_color,
            &section.metallic_roughness,
            &section.emissive,
            &section.normal_map,
            &section.ambient_occlusion,
        ]
        .into_iter()
        .flatten()
        .any(|texture| {
            let [width, height] = texture.size;
            width == 0
                || height == 0
                || u64::from(width)
                    .checked_mul(u64::from(height))
                    .and_then(|pixels| pixels.checked_mul(4))
                    .is_none_or(|expected| expected != texture.rgba.len() as u64)
        }) {
            return Err("Mesh material section contains an invalid texture payload".into());
        }
        section_end = section.indices.end;
    }
    if !mesh.sections.is_empty() && section_end as usize != mesh.indices.len() {
        return Err("Mesh material sections do not cover all indices".into());
    }
    if !transform.position.is_finite()
        || !transform.rotation.is_finite()
        || (transform.rotation.length_squared() - 1.).abs() > 0.001
        || !transform.scale.is_finite()
        || transform.position.abs().max_element() > 1_000_000.
        || transform.scale.min_element() < 0.000001
        || transform.scale.max_element() > 1_000_000.
        || material.iter().any(|value| !value.is_finite())
        || pbr_override.is_some_and(|pbr| pbr.iter().any(|value| !value.is_finite() || !(0. ..=1.).contains(value)))
    {
        return Err("Mesh instance transform or material values are invalid".into());
    }
    let section_count = if mesh.sections.is_empty() {
        usize::from(!sections.last().is_some_and(is_default_opaque_section))
    } else {
        mesh.sections.len()
    };
    if vertices.len().saturating_add(mesh.vertices.len()) > 2_000_000
        || indices.len().saturating_add(mesh.indices.len()) > 6_000_000
        || sections.len().saturating_add(section_count) > gv_assets::mesh::MAX_MESH_SECTIONS
    {
        return Err("Scene mesh batch exceeds GPU geometry or draw limits".into());
    }
    vertices.try_reserve(mesh.vertices.len()).map_err(|error| error.to_string())?;
    indices.try_reserve(mesh.indices.len()).map_err(|error| error.to_string())?;
    sections.try_reserve(section_count).map_err(|error| error.to_string())?;
    let vertex_offset = u32::try_from(vertices.len()).map_err(|_| "Scene mesh vertex offset overflow")?;
    let first_index = u32::try_from(indices.len()).map_err(|_| "Scene mesh index offset overflow")?;
    let tint = Vec3::new(material[0], material[1], material[2]);
    for vertex in &mesh.vertices {
        if !vertex.position.is_finite()
            || !vertex.normal.is_finite()
            || !vertex.color.is_finite()
            || !vertex.uv.is_finite()
            || !vertex.uv_mr.is_finite()
            || !vertex.uv_emissive.is_finite()
            || !vertex.uv_normal.is_finite()
            || !vertex.uv_occlusion.is_finite()
            || vertex.map_factors.iter().any(|value| !value.is_finite())
            || vertex.alpha.iter().any(|value| !value.is_finite())
            || !vertex.emissive.is_finite()
            || vertex.pbr.iter().any(|value| !value.is_finite())
            || vertex.position.cmplt(mesh.bounds_min).any()
            || vertex.position.cmpgt(mesh.bounds_max).any()
        {
            return Err("Mesh contains non-finite vertex attributes".into());
        }
        let position = transform.position + transform.rotation * (vertex.position * transform.scale);
        if !position.is_finite() || position.abs().max_element() > 1_000_000. {
            return Err("Transformed mesh vertex exceeds the supported world bounds".into());
        }
    }
    for vertex in &mesh.vertices {
        let position = transform.position + transform.rotation * (vertex.position * transform.scale);
        let normal = (transform.rotation * (vertex.normal / transform.scale)).normalize_or_zero();
        let [red, green, blue] = (vertex.color * tint).to_array();
        vertices.push(MeshVertex {
            position: position.to_array(),
            normal: normal.to_array(),
            material: [red, green, blue, material[3]],
            uv: vertex.uv.to_array(),
            uv_mr: vertex.uv_mr.to_array(),
            uv_emissive: vertex.uv_emissive.to_array(),
            uv_normal: vertex.uv_normal.to_array(),
            uv_occlusion: vertex.uv_occlusion.to_array(),
            map_factors: vertex.map_factors,
            alpha: vertex.alpha,
            double_sided: u32::from(vertex.double_sided),
            emissive: vertex.emissive.to_array(),
            pbr: pbr_override.unwrap_or(vertex.pbr),
        });
    }
    indices.extend(mesh.indices.iter().map(|index| index + vertex_offset));
    if mesh.sections.is_empty() {
        let end = u32::try_from(indices.len()).map_err(|_| "Scene mesh index end overflow")?;
        if let Some(last) = sections.last_mut().filter(|section| is_default_opaque_section(section)) {
            last.indices.end = end;
        } else {
            sections.push(MeshSection {
                indices: first_index..end,
                alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                base_color: None,
                metallic_roughness: None,
                emissive: None,
                normal_map: None,
                ambient_occlusion: None,
            });
        }
    } else {
        sections.extend(mesh.sections.iter().map(|section| MeshSection {
            indices: first_index + section.indices.start..first_index + section.indices.end,
            alpha_mode: section.alpha_mode,
            base_color: section.base_color.clone(),
            metallic_roughness: section.metallic_roughness.clone(),
            emissive: section.emissive.clone(),
            normal_map: section.normal_map.clone(),
            ambient_occlusion: section.ambient_occlusion.clone(),
        }));
    }
    Ok(())
}

fn is_default_opaque_section(section: &MeshSection) -> bool {
    section.alpha_mode == gv_assets::mesh::AlphaMode::Opaque
        && section.base_color.is_none()
        && section.metallic_roughness.is_none()
        && section.emissive.is_none()
        && section.normal_map.is_none()
        && section.ambient_occlusion.is_none()
}

#[derive(Clone, Copy, PartialEq)]
pub struct ViewportLights {
    pub sun: [f32; 4],
    pub ambient: f32,
    pub shadow_bias: f32,
    pub shadow_radius: u32,
    pub exposure_ev: f32,
    pub tone_mapper: gv_render_wgpu::ToneMapper,
    pub point: Option<PointLight>,
    pub spot: Option<SpotLight>,
}

/// Viewport measurements. Submission time is CPU wall time, not GPU execution time.
#[derive(Debug, Clone)]
pub struct ViewportStats {
    pub size: [u32; 2],
    /// Adapter and active device capabilities used by the renderer.
    pub gpu_capabilities: Arc<gv_render_wgpu::GpuCapabilities>,
    /// Device loss, when reported by wgpu for the viewport's active device.
    pub device_loss: Option<gv_render_wgpu::DeviceLossInfo>,
    /// Last non-blocking GPU render interval, separate from CPU submission time.
    pub gpu_render_time: Option<Duration>,
    pub gpu_water_time: Option<Duration>,
    pub gpu_water_pass_present: bool,
    pub gpu_timing_enabled: bool,
    pub gpu_timing_error: Option<String>,
    /// RGBA8 offscreen color target size, excluding backend allocation overhead.
    pub viewport_color_bytes: u64,
    /// Logical RGBA8 texel bytes for retained scene textures, including mips.
    pub mesh_texture_bytes: usize,
    /// Persistent GPU buffers owned by the active imported scene skin.
    pub skin_gpu_payload_bytes: u64,
    /// Allocated mesh vertex, previous-position, and index GPU buffers.
    pub mesh_buffer_bytes: u64,
    /// Persistent box, sprite, culling, LOD and occlusion GPU buffer capacity.
    pub visibility_buffer_bytes: u64,
    /// Retained CPU capacities for box, bounds and culling scratch vectors.
    pub visibility_cpu_buffer_bytes: usize,
    /// Retained CPU capacities for mesh buffers and visibility scratch vectors.
    pub mesh_cpu_buffer_bytes: usize,
    /// Allocated water vertex, history, shoreline and index GPU buffers.
    pub water_geometry_buffer_bytes: u64,
    /// Persistent per-water-surface uniform buffers and fallback texels.
    pub water_parameter_buffer_bytes: u64,
    /// Estimated record and texture-array payload for indexed materials.
    pub indexed_material_bytes: u64,
    /// Renderer-owned fallback material texture payload.
    pub fallback_mesh_texture_bytes: u64,
    /// Logical depth texture bytes across the dedicated sun, cascade, spot, and point shadows.
    pub shadow_texture_bytes: u64,
    /// Persistent box caster and matrix buffers for directional and local shadows.
    pub shadow_buffer_bytes: u64,
    /// Retained CPU caster and visibility scratch capacities for directional and local shadows.
    pub shadow_cpu_buffer_bytes: usize,
    /// Allocated clustered-light GPU buffers.
    pub clustered_light_gpu_bytes: u64,
    /// Retained clustered-light CPU tables and workspaces.
    pub clustered_light_cpu_bytes: u64,
    /// Logical bytes in the internal sky panorama and any imported HDR panorama.
    pub sky_texture_bytes: u64,
    /// Logical bytes for environment cubes, BRDF data and local reflection probes.
    pub environment_memory_bytes: u64,
    /// Virtual physical pages, page table, config, and feedback readback storage.
    pub virtual_material_memory_bytes: u64,
    /// CPU mirror of the active virtual material's dense page table.
    pub virtual_material_cpu_memory_bytes: usize,
    /// Consolidated renderer owned GPU payload, excluding viewport and external scene textures.
    pub renderer_gpu_memory_bytes: Option<u64>,
    /// Configured logical renderer payload cap; admission guards screen targets, renderer meshes, and water growth.
    pub renderer_gpu_payload_budget_bytes: Option<u64>,
    /// Remaining logical renderer payload headroom under the configured cap.
    pub renderer_gpu_payload_budget_remaining_bytes: Option<u64>,
    /// Persistent frame and rendering-effect parameter buffers.
    pub renderer_parameter_buffer_bytes: u64,
    /// Consolidated retained renderer-owned CPU payload estimate.
    pub renderer_cpu_memory_bytes: Option<usize>,
    /// Retained CPU bind-group handle capacity used by bloom.
    pub bloom_cpu_memory_bytes: usize,
    /// Retained renderer mesh-shader source capacity.
    pub renderer_shader_source_bytes: usize,
    /// Retained CPU water geometry mirrors and update scratch capacity.
    pub water_cpu_update_bytes: Option<usize>,
    /// Estimated logical bytes across persistent screen-sized renderer targets.
    pub screen_attachment_memory: Option<gv_render_wgpu::ScreenAttachmentMemory>,
    pub screen_attachment_budget_bytes: Option<u64>,
    pub screen_attachment_budget_remaining_bytes: Option<u64>,
    pub last_submit_time: Option<Duration>,
}

pub struct GpuViewport {
    renderer: ForwardRenderer,
    gpu_capabilities: Arc<gv_render_wgpu::GpuCapabilities>,
    timestamp_queries: Option<wgpu::QuerySet>,
    timestamp_resolve: Option<wgpu::Buffer>,
    timestamp_readback: Option<wgpu::Buffer>,
    timestamp_receiver: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    timestamp_water_expected: bool,
    gpu_timing_enabled: bool,
    gpu_render_time: Option<Duration>,
    gpu_water_time: Option<Duration>,
    gpu_water_pass_present: bool,
    gpu_timing_error: Option<String>,
    ui_renderer: egui_wgpu::RenderState,
    target: wgpu::Texture,
    size: [u32; 2],
    requested_size: Option<[u32; 2]>,
    pub play_fov: Option<f32>,
    rejected_size: Option<[u32; 2]>,
    last_resolution_error: Option<String>,
    texture: Option<egui::TextureId>,
    previous_boxes: Vec<BoxInstance>,
    previous_camera: [f32; 16],
    previous_lights: Option<ViewportLights>,
    mesh_dirty: bool,
    skin_first_vertex: usize,
    project_water_ids: Vec<usize>,
    project_water_seconds: Option<f64>,
    mesh_textures: HashMap<usize, (Weak<MaterialTexture>, MeshTexture)>,
    mesh_texture_bytes: usize,
    skin_gpu_payload_bytes: u64,
    last_frame: Instant,
    last_submit_time: Option<Duration>,
}

fn attachments(renderer: &ForwardRenderer, size: [u32; 2]) -> wgpu::Texture {
    let [width, height] = size;
    renderer.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("G-VISION offscreen viewport"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn decode_timestamp_pairs(bytes: &[u8]) -> Option<[(u64, u64); 2]> {
    let timestamp = |offset| Some(u64::from_ne_bytes(bytes.get(offset..offset + 8)?.try_into().ok()?));
    Some([(timestamp(0)?, timestamp(8)?), (timestamp(16)?, timestamp(24)?)])
}

impl GpuViewport {
    fn poll_gpu_timing(&mut self) {
        if self.timestamp_receiver.is_none() {
            return;
        }
        if let Err(error) = self.renderer.gpu.device.poll(wgpu::PollType::Poll) {
            self.gpu_timing_error = Some(error.to_string());
            self.timestamp_water_expected = false;
            self.timestamp_receiver = None;
            return;
        }
        let result = self.timestamp_receiver.as_ref().map(mpsc::Receiver::try_recv);
        match result {
            Some(Ok(Ok(()))) => {
                let Some(readback) = self.timestamp_readback.as_ref() else {
                    self.gpu_timing_error = Some("timestamp readback buffer is missing".into());
                    self.timestamp_receiver = None;
                    return;
                };
                let ticks = match readback.slice(..).get_mapped_range() {
                    Ok(bytes) => {
                        let pairs = decode_timestamp_pairs(&bytes);
                        drop(bytes);
                        readback.unmap();
                        pairs
                    }
                    Err(error) => {
                        self.gpu_timing_error = Some(error.to_string());
                        self.timestamp_receiver = None;
                        return;
                    }
                };
                self.gpu_render_time =
                    ticks.and_then(|pairs| self.renderer.gpu.timestamp_duration(pairs[0].0, pairs[0].1));
                self.gpu_water_time =
                    ticks.and_then(|pairs| self.renderer.gpu.timestamp_duration(pairs[1].0, pairs[1].1));
                self.gpu_water_pass_present = self.timestamp_water_expected;
                if !self.gpu_water_pass_present || self.gpu_water_time.is_none() {
                    self.gpu_water_time = None;
                }
                self.timestamp_water_expected = false;
                if self.gpu_render_time.is_none() {
                    self.gpu_timing_error = Some("GPU timestamp readback was truncated or invalid".into());
                }
                self.timestamp_receiver = None;
            }
            Some(Ok(Err(error))) => {
                self.gpu_timing_error = Some(error.to_string());
                self.timestamp_water_expected = false;
                self.timestamp_receiver = None;
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.gpu_timing_error = Some("timestamp readback callback disconnected".into());
                self.timestamp_water_expected = false;
                self.timestamp_receiver = None;
            }
            Some(Err(mpsc::TryRecvError::Empty)) | None => {}
        }
    }

    /// Set the offscreen viewport resolution up to the supported 1920 × 1080 maximum.
    pub fn set_render_resolution(&mut self, size: [u32; 2]) {
        if size[0] > 0 && size[0] <= 1920 && size[1] > 0 && size[1] <= 1080 {
            if self.rejected_size == Some(size) {
                return;
            }
            self.rejected_size = None;
            self.requested_size = Some(size);
            self.last_resolution_error = None;
        }
    }

    /// Enable non-blocking render-pass timestamp capture when the device supports it.
    pub fn set_gpu_timing_enabled(&mut self, enabled: bool) -> Result<(), String> {
        if enabled && self.timestamp_queries.is_none() {
            return Err("GPU timestamp queries are not enabled on this device".into());
        }
        if self.gpu_timing_enabled != enabled {
            self.gpu_timing_enabled = enabled;
            self.mesh_dirty = true;
            self.gpu_render_time = None;
            self.gpu_water_time = None;
            self.gpu_water_pass_present = false;
        }
        self.gpu_timing_error = None;
        Ok(())
    }

    /// Take a non-fatal resolution-change error while keeping the old viewport active.
    pub fn take_resolution_error(&mut self) -> Option<String> {
        self.last_resolution_error.take()
    }

    /// Apply a renderer preset and invalidate the cached viewport when it changes.
    pub fn set_render_quality(&mut self, quality: gv_render_wgpu::RenderQuality) {
        if self.renderer.render_sampling() != quality.into() {
            self.renderer.set_render_quality(quality);
            self.mesh_dirty = true;
        }
    }

    /// Cap persistent screen target storage, excluding driver overhead and other GPU resources.
    pub fn set_screen_attachment_budget(&mut self, budget: Option<u64>) -> Result<(), String> {
        self.renderer.set_attachment_budget(budget).map_err(|error| error.to_string())?;
        self.rejected_size = None;
        Ok(())
    }

    /// Configure the renderer logical payload cap. Admission covers screen targets, renderer meshes, and water growth.
    pub fn set_renderer_gpu_payload_budget(&mut self, budget: Option<u64>) -> Result<(), String> {
        self.renderer.set_tracked_gpu_payload_budget(budget).map_err(|error| error.to_string())
    }

    /// Estimate persistent screen targets for a preset without resizing the viewport.
    pub fn screen_attachment_memory_for_resolution(
        &self,
        size: [u32; 2],
    ) -> Result<gv_render_wgpu::ScreenAttachmentMemory, String> {
        self.renderer.screen_attachment_memory_for_resolution(size[0], size[1]).map_err(|error| error.to_string())
    }

    /// Release retained water buffer and diff-scratch capacity after a large edit.
    pub fn trim_water_geometry_capacity(&mut self) -> Result<(u64, usize), String> {
        self.renderer.trim_water_geometry_capacity().map_err(|error| error.to_string())
    }

    /// Set the first vertex occupied by an uploaded skin in the shared mesh batch.
    pub fn set_skin_first_vertex(&mut self, first_vertex: usize) {
        if self.skin_first_vertex != first_vertex {
            self.skin_first_vertex = first_vertex;
            self.mesh_dirty = true;
        }
    }

    pub fn upload_skin(
        &mut self,
        geometry: gv_assets::gltf_skeleton::ImportedSkinnedGeometry,
    ) -> Result<gv_render_wgpu::asset_skinning::ImportedSkinning, String> {
        let skin = self.prepare_skin(geometry)?;
        let previous_skin_bytes = self.skin_gpu_payload_bytes;
        self.set_skin_gpu_payload_bytes(skin.gpu_memory_bytes())?;
        if let Err(error) = self.upload_mesh(&skin.render_vertices(), &skin.mesh.indices, &skin.mesh.sections) {
            let _ = self.set_skin_gpu_payload_bytes(previous_skin_bytes);
            return Err(error);
        }
        self.skin_first_vertex = 0;
        Ok(skin)
    }

    /// Prepare a GPU skin without replacing the viewport's current static mesh batch.
    pub fn prepare_skin(
        &self,
        geometry: gv_assets::gltf_skeleton::ImportedSkinnedGeometry,
    ) -> Result<gv_render_wgpu::asset_skinning::ImportedSkinning, String> {
        let estimated = gv_render_wgpu::asset_skinning::ImportedSkinning::estimated_gpu_memory_bytes(&geometry)
            .map_err(|error| error.to_string())?;
        let external = u64::try_from(self.mesh_texture_bytes).unwrap_or(u64::MAX).saturating_add(estimated);
        self.renderer.check_external_gpu_payload_bytes(external).map_err(|error| error.to_string())?;
        gv_render_wgpu::asset_skinning::ImportedSkinning::new(&self.renderer.gpu, geometry)
            .map_err(|error| error.to_string())
    }

    fn set_skin_gpu_payload_bytes(&mut self, bytes: u64) -> Result<(), String> {
        self.set_external_payload_bytes(self.mesh_texture_bytes, bytes)?;
        self.skin_gpu_payload_bytes = bytes;
        Ok(())
    }

    fn set_external_payload_bytes(&mut self, texture_bytes: usize, skin_bytes: u64) -> Result<(), String> {
        let external = u64::try_from(texture_bytes)
            .map_err(|_| "Viewport texture payload size overflow")?
            .checked_add(skin_bytes)
            .ok_or("Viewport external GPU payload size overflow")?;
        self.renderer.set_external_gpu_payload_bytes(external).map_err(|error| error.to_string())?;
        Ok(())
    }

    /// Append a project skin after the static scene batch and retain its clips.
    pub fn upload_project_skin(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        sections: &[MeshSection],
        object_index: usize,
        animated: gv_assets::gltf_animation::ImportedAnimatedPrimitive,
        terrain_surfaces: Vec<(gv_terrain::TerrainRegion, SceneTransform)>,
    ) -> Result<SceneSkin, String> {
        let skin = self.prepare_skin(animated.geometry)?;
        let skeleton = skin.skeleton();
        let legs = named_leg_chains(skeleton);
        let grounding = if legs.is_empty() {
            None
        } else {
            let (settings, enter_seconds, exit_seconds) = grounded_contact_settings()?;
            Some(
                gv_animation::grounded_ik::GroundedLegs::new(skeleton, legs, settings, enter_seconds, exit_seconds)
                    .map_err(|error| format!("Could not configure grounded leg IK: {error}"))?,
            )
        };
        let pose = skeleton.rest_pose();
        let clips = animated.clips;
        let animation = build_project_animation(&clips, skin.skeleton())?;
        let previous_skin_bytes = self.skin_gpu_payload_bytes;
        self.set_skin_gpu_payload_bytes(skin.gpu_memory_bytes())?;
        if let Err(error) = self.upload_mesh_with_skin(vertices, indices, sections, &skin) {
            let _ = self.set_skin_gpu_payload_bytes(previous_skin_bytes);
            return Err(error);
        }
        Ok(SceneSkin {
            skin,
            clips,
            animation,
            pose_scratch: gv_animation::state_machine::PoseScratch::default(),
            object_index,
            grounding,
            grounding_scratch: gv_animation::grounded_ik::GroundedScratch::default(),
            surfaces: Vec::new(),
            grounded_pose: Vec::new(),
            pose,
            last_tick: None,
            terrain_surfaces,
        })
    }

    /// Upload a fixed-step animation pose and the authored object transform.
    pub fn update_project_skin(
        &mut self,
        scene_skin: &mut SceneSkin,
        tick: u64,
        transform: SceneTransform,
    ) -> Result<(), String> {
        if scene_skin.last_tick == Some(tick) {
            return Ok(());
        }
        const FIXED_SECONDS: f32 = 0.0078125;
        let elapsed_ticks = scene_skin.last_tick.map_or(1, |previous| tick.saturating_sub(previous).max(1));
        let seconds = elapsed_ticks as f32 * FIXED_SECONDS;
        let root = gv_animation::Transform {
            translation: transform.position,
            rotation: transform.rotation,
            scale: transform.scale,
        };
        let skeleton = scene_skin.skin.skeleton();
        if let Some(animation) = &mut scene_skin.animation {
            if scene_skin.last_tick.is_some() {
                animation
                    .advance_into(seconds, skeleton, &mut scene_skin.pose, &mut scene_skin.pose_scratch)
                    .map_err(|error| error.to_string())?;
            } else {
                animation
                    .pose_into(skeleton, &mut scene_skin.pose, &mut scene_skin.pose_scratch)
                    .map_err(|error| error.to_string())?;
            }
        } else {
            scene_skin.pose.clone_from(&skeleton.rest_pose());
        }
        if let Some(grounding) = &mut scene_skin.grounding {
            grounding
                .sample_surfaces_into(
                    skeleton,
                    &scene_skin.pose,
                    root.matrix(),
                    &mut scene_skin.surfaces,
                    &mut scene_skin.grounding_scratch,
                    |_, position| sample_project_ground(position, &scene_skin.terrain_surfaces),
                )
                .map_err(|error| error.to_string())?;
            grounding
                .solve_into(
                    gv_animation::grounded_ik::GroundedFrame {
                        skeleton,
                        pose: &scene_skin.pose,
                        model_to_world: root.matrix(),
                        surfaces: &scene_skin.surfaces,
                        seconds,
                        weight: 1.0,
                    },
                    &mut scene_skin.grounded_pose,
                    &mut scene_skin.grounding_scratch,
                )
                .map_err(|error| error.to_string())?;
            scene_skin.pose.clone_from(&scene_skin.grounded_pose);
        }
        let mut models = skeleton.model_matrices(&scene_skin.pose).map_err(|error| error.to_string())?;
        for model in &mut models {
            *model = root.matrix() * *model;
        }
        scene_skin
            .skin
            .update_model_matrices(&self.renderer.gpu.queue, skeleton, &models)
            .map_err(|error| error.to_string())?;
        self.mesh_dirty = true;
        scene_skin.last_tick = Some(tick);
        Ok(())
    }

    pub fn update_skin_clip(
        &mut self,
        skin: &gv_render_wgpu::asset_skinning::ImportedSkinning,
        clip: &gv_animation::AnimationClip,
        time: f32,
    ) -> Result<(), String> {
        skin.update_clip(&self.renderer.gpu.queue, clip, time, gv_animation::Playback::Clamp)
            .map_err(|e| e.to_string())?;
        self.mesh_dirty = true;
        Ok(())
    }
    pub fn update_skin_lod(
        &mut self,
        skin: &gv_render_wgpu::asset_skinning::ImportedSkinning,
        evaluator: &mut gv_render_wgpu::asset_skinning::SkinLodEvaluator,
        clip: &gv_animation::AnimationClip,
        time: f32,
    ) -> Result<(), String> {
        evaluator
            .update(skin, &self.renderer.gpu.queue, clip, time, gv_animation::Playback::Clamp)
            .map_err(|e| e.to_string())?;
        self.mesh_dirty = true;
        Ok(())
    }

    pub fn viewport_stats(&self) -> ViewportStats {
        let (clustered_light_gpu_bytes, clustered_light_cpu_bytes) = self.renderer.clustered_light_memory_bytes();
        ViewportStats {
            size: self.size,
            gpu_capabilities: Arc::clone(&self.gpu_capabilities),
            device_loss: self.renderer.gpu.status.device_loss(),
            gpu_render_time: self.gpu_render_time,
            gpu_water_time: self.gpu_water_time,
            gpu_water_pass_present: self.gpu_water_pass_present,
            gpu_timing_enabled: self.gpu_timing_enabled,
            gpu_timing_error: self.gpu_timing_error.clone(),
            viewport_color_bytes: u64::from(self.size[0]) * u64::from(self.size[1]) * 4,
            mesh_texture_bytes: self.mesh_texture_bytes,
            skin_gpu_payload_bytes: self.skin_gpu_payload_bytes,
            mesh_buffer_bytes: self.renderer.mesh_buffer_bytes(),
            visibility_buffer_bytes: self.renderer.visibility_buffer_bytes(),
            visibility_cpu_buffer_bytes: self.renderer.visibility_cpu_buffer_bytes(),
            mesh_cpu_buffer_bytes: self.renderer.mesh_cpu_buffer_bytes(),
            water_geometry_buffer_bytes: self.renderer.water_geometry_buffer_bytes(),
            water_parameter_buffer_bytes: self.renderer.water_parameter_buffer_bytes(),
            indexed_material_bytes: self.renderer.indexed_material_storage_bytes(),
            fallback_mesh_texture_bytes: self.renderer.fallback_mesh_texture_bytes(),
            shadow_texture_bytes: self.renderer.shadow_texture_bytes(),
            shadow_buffer_bytes: self.renderer.shadow_buffer_bytes(),
            shadow_cpu_buffer_bytes: self.renderer.shadow_cpu_buffer_bytes(),
            clustered_light_gpu_bytes,
            clustered_light_cpu_bytes,
            sky_texture_bytes: self.renderer.sky_texture_bytes(),
            environment_memory_bytes: self.renderer.environment_memory_bytes(),
            virtual_material_memory_bytes: self.renderer.virtual_material_memory_bytes(),
            virtual_material_cpu_memory_bytes: self.renderer.virtual_material_cpu_memory_bytes(),
            renderer_gpu_memory_bytes: self.renderer.tracked_gpu_memory_bytes().ok(),
            renderer_gpu_payload_budget_bytes: self.renderer.tracked_gpu_payload_budget(),
            renderer_gpu_payload_budget_remaining_bytes: self
                .renderer
                .tracked_gpu_payload_budget_remaining()
                .ok()
                .flatten(),
            renderer_parameter_buffer_bytes: self.renderer.renderer_parameter_buffer_bytes(),
            renderer_cpu_memory_bytes: self.renderer.tracked_cpu_memory_bytes().ok(),
            bloom_cpu_memory_bytes: self.renderer.bloom_cpu_memory_bytes(),
            renderer_shader_source_bytes: self.renderer.renderer_shader_source_bytes(),
            water_cpu_update_bytes: self.renderer.water_cpu_update_capacity_bytes().ok(),
            screen_attachment_memory: self.renderer.screen_attachment_memory().ok(),
            screen_attachment_budget_bytes: self.renderer.attachment_budget(),
            screen_attachment_budget_remaining_bytes: self.renderer.attachment_budget_remaining().ok().flatten(),
            last_submit_time: self.last_submit_time,
        }
    }

    pub fn mesh_visibility_stats(&self) -> gv_render_wgpu::MeshVisibilityStats {
        self.renderer.mesh_visibility_stats()
    }

    pub fn box_visibility_stats(&self) -> gv_render_wgpu::BoxVisibilityStats {
        self.renderer.box_visibility_stats()
    }

    pub fn new(ui_renderer: &egui_wgpu::RenderState) -> Result<Self, String> {
        let gpu = GpuContext::from_parts(
            ui_renderer.instance.clone(),
            ui_renderer.adapter.clone(),
            ui_renderer.device.clone(),
            ui_renderer.queue.clone(),
        );
        let size = [640, 400];
        let renderer =
            ForwardRenderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, size[0], size[1]).map_err(|e| e.to_string())?;
        let gpu_capabilities = Arc::new(renderer.gpu_capabilities());
        let (timestamp_queries, timestamp_resolve, timestamp_readback) =
            if gpu_capabilities.enabled_features.contains(wgpu::Features::TIMESTAMP_QUERY) {
                let queries = renderer.gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("Viewport render timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 4,
                });
                let resolve = renderer.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Viewport timestamp resolve"),
                    size: 32,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback = renderer.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Viewport timestamp readback"),
                    size: 32,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (Some(queries), Some(resolve), Some(readback))
            } else {
                (None, None, None)
            };
        let target = attachments(&renderer, size);
        Ok(Self {
            renderer,
            gpu_capabilities,
            timestamp_queries,
            timestamp_resolve,
            timestamp_readback,
            timestamp_receiver: None,
            timestamp_water_expected: false,
            gpu_timing_enabled: false,
            gpu_render_time: None,
            gpu_water_time: None,
            gpu_water_pass_present: false,
            gpu_timing_error: None,
            ui_renderer: ui_renderer.clone(),
            target,
            size,
            requested_size: None,
            play_fov: None,
            rejected_size: None,
            last_resolution_error: None,
            texture: None,
            previous_boxes: Vec::new(),
            previous_camera: [f32::NAN; 16],
            previous_lights: None,
            mesh_dirty: false,
            skin_first_vertex: 0,
            project_water_ids: Vec::new(),
            project_water_seconds: None,
            mesh_textures: HashMap::new(),
            mesh_texture_bytes: 0,
            skin_gpu_payload_bytes: 0,
            last_frame: Instant::now() - Duration::from_secs(1),
            last_submit_time: None,
        })
    }

    pub fn upload_mesh(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        sections: &[MeshSection],
    ) -> Result<(), String> {
        let mut textures = HashMap::new();
        let mut draws = Vec::with_capacity(sections.len());
        let mut texture_bytes = 0;
        for section in sections {
            let base_color = lookup_material_texture(
                section.base_color.as_ref(),
                &self.renderer,
                &self.mesh_textures,
                &mut textures,
                &mut texture_bytes,
            )?;
            let metallic_roughness = lookup_material_texture(
                section.metallic_roughness.as_ref(),
                &self.renderer,
                &self.mesh_textures,
                &mut textures,
                &mut texture_bytes,
            )?;
            let emissive = lookup_material_texture(
                section.emissive.as_ref(),
                &self.renderer,
                &self.mesh_textures,
                &mut textures,
                &mut texture_bytes,
            )?;
            let normal_map = lookup_material_texture(
                section.normal_map.as_ref(),
                &self.renderer,
                &self.mesh_textures,
                &mut textures,
                &mut texture_bytes,
            )?;
            let ambient_occlusion = lookup_material_texture(
                section.ambient_occlusion.as_ref(),
                &self.renderer,
                &self.mesh_textures,
                &mut textures,
                &mut texture_bytes,
            )?;
            draws.push(MeshDraw {
                indices: section.indices.clone(),
                alpha_mode: section.alpha_mode,
                base_color,
                metallic_roughness,
                emissive,
                normal_map,
                ambient_occlusion,
            });
        }
        let previous_texture_bytes = self.mesh_texture_bytes;
        self.set_external_payload_bytes(texture_bytes, self.skin_gpu_payload_bytes)?;
        if let Err(error) = self.renderer.upload_mesh_draws(vertices, indices, draws) {
            let _ = self.set_external_payload_bytes(previous_texture_bytes, self.skin_gpu_payload_bytes);
            return Err(error.to_string());
        }
        self.mesh_textures = textures;
        self.mesh_texture_bytes = texture_bytes;
        self.mesh_dirty = true;
        Ok(())
    }

    /// Replace project water surfaces with bounded analytic bodies for this viewport.
    pub fn upload_project_water(
        &mut self,
        bodies: &[gv_terrain::water::WaterBody],
        seconds: f64,
    ) -> Result<(), String> {
        if !seconds.is_finite() || bodies.len() > 256 {
            return Err("Project water needs finite time and at most 256 bodies".into());
        }
        self.renderer.clear_water();
        self.project_water_ids.clear();
        self.project_water_ids.try_reserve_exact(bodies.len()).map_err(|error| error.to_string())?;
        for body in bodies {
            let id = self
                .renderer
                .add_water_body(body, [24, 24], glam::DVec3::ZERO, seconds, [0.035, 0.19, 0.24, 0.68], 3.0)
                .map_err(|error| error.to_string())?;
            self.project_water_ids.push(id);
        }
        self.project_water_seconds = Some(seconds);
        self.mesh_dirty = true;
        Ok(())
    }

    /// Advance uploaded project water geometry to a fixed simulation time.
    pub fn update_project_water(&mut self, seconds: f64) -> Result<(), String> {
        if !seconds.is_finite() {
            return Err("Project water time must be finite".into());
        }
        if self.project_water_seconds == Some(seconds) {
            return Ok(());
        }
        for id in &self.project_water_ids {
            self.renderer.update_water_body(*id, seconds).map_err(|error| error.to_string())?;
        }
        self.project_water_seconds = Some(seconds);
        self.mesh_dirty = true;
        Ok(())
    }

    pub fn clear_project_water(&mut self) {
        if self.project_water_ids.is_empty() {
            return;
        }
        self.renderer.clear_water();
        self.project_water_ids.clear();
        self.project_water_seconds = None;
        self.mesh_dirty = true;
    }

    /// Upload static scene geometry followed by one identity-root skinned primitive.
    /// The returned vertex offset is used automatically by `render_with_skin`.
    pub fn upload_mesh_with_skin(
        &mut self,
        vertices: &[MeshVertex],
        indices: &[u32],
        sections: &[MeshSection],
        skin: &gv_render_wgpu::asset_skinning::ImportedSkinning,
    ) -> Result<usize, String> {
        let first_vertex = vertices.len();
        let first_index = indices.len();
        let skin_vertices = skin.render_vertices();
        let vertex_offset = u32::try_from(first_vertex).map_err(|_| "Scene skin vertex offset overflow")?;
        let index_offset = u32::try_from(first_index).map_err(|_| "Scene skin index offset overflow")?;
        let mut combined_vertices = Vec::new();
        combined_vertices
            .try_reserve_exact(vertices.len().saturating_add(skin_vertices.len()))
            .map_err(|error| error.to_string())?;
        combined_vertices.extend_from_slice(vertices);
        combined_vertices.extend_from_slice(&skin_vertices);
        let mut combined_indices = Vec::new();
        combined_indices
            .try_reserve_exact(indices.len().saturating_add(skin.mesh.indices.len()))
            .map_err(|error| error.to_string())?;
        combined_indices.extend_from_slice(indices);
        for index in &skin.mesh.indices {
            combined_indices.push(index.checked_add(vertex_offset).ok_or("Scene skin index overflow")?);
        }
        let mut combined_sections = sections.to_vec();
        combined_sections.try_reserve(skin.mesh.sections.len()).map_err(|error| error.to_string())?;
        for section in &skin.mesh.sections {
            let mut section = section.clone();
            section.indices.start =
                section.indices.start.checked_add(index_offset).ok_or("Scene skin draw offset overflow")?;
            section.indices.end =
                section.indices.end.checked_add(index_offset).ok_or("Scene skin draw offset overflow")?;
            combined_sections.push(section);
        }
        self.upload_mesh(&combined_vertices, &combined_indices, &combined_sections)?;
        self.skin_first_vertex = first_vertex;
        Ok(first_vertex)
    }

    pub fn render(
        &mut self,
        ctx: &egui::Context,
        boxes: &[BoxInstance],
        view: Mat4,
        eye: Vec3,
        viewport: [f32; 2],
        lights: ViewportLights,
    ) -> Result<Option<egui::TextureId>, String> {
        self.render_with_skin(ctx, boxes, view, eye, viewport, lights, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_with_skin(
        &mut self,
        ctx: &egui::Context,
        boxes: &[BoxInstance],
        view: Mat4,
        eye: Vec3,
        viewport: [f32; 2],
        lights: ViewportLights,
        skin: Option<&gv_render_wgpu::asset_skinning::ImportedSkinning>,
    ) -> Result<Option<egui::TextureId>, String> {
        let _ = self.renderer.gpu.device.poll(wgpu::PollType::Poll);
        if let Some(loss) = self.renderer.gpu.status.device_loss() {
            return Err(format!(
                "GPU device lost ({:?}): {}. Restart this application to continue.",
                loss.reason, loss.message
            ));
        }
        self.poll_gpu_timing();
        let [distance, aspect] = viewport;
        if !distance.is_finite() || distance <= 0. || !aspect.is_finite() || aspect <= 0. {
            return Err("Viewport distance and aspect must be finite and positive".into());
        }
        let height = 400;
        let width = ((height as f32 * aspect.clamp(0.5, 2.5) / 64.).round() as u32 * 64).clamp(256, 1024);
        let size = self.requested_size.unwrap_or([width, height]);
        let [width, height] = size;
        let resized = size != self.size;
        let half_height = distance / 1.7;
        let projection = if let Some(fov) = self.play_fov {
            Mat4::perspective_rh(fov.to_radians(), aspect, 0.01, 10000.)
        } else {
            Mat4::orthographic_rh(-half_height * aspect, half_height * aspect, -half_height, half_height, 0.01, 10000.)
        };
        let camera_key = (projection * view).to_cols_array();
        let changed = resized
            || self.mesh_dirty
            || self.texture.is_none()
            || self.previous_boxes != boxes
            || self.previous_camera != camera_key;
        let changed = changed || self.previous_lights != Some(lights);
        if !changed {
            if self.timestamp_receiver.is_some() {
                ctx.request_repaint_after(Duration::from_millis(8));
            }
            return Ok(self.texture);
        }
        if let Some(remaining) = FRAME_INTERVAL.checked_sub(self.last_frame.elapsed()) {
            ctx.request_repaint_after(remaining);
            return Ok(self.texture);
        }
        let submit_started = Instant::now();
        if resized {
            if let Err(error) = self.renderer.resize(width, height) {
                self.requested_size = None;
                self.rejected_size = Some(size);
                self.last_resolution_error = Some(format!(
                    "Render resolution {}x{} was rejected; keeping {}x{}: {error}",
                    size[0], size[1], self.size[0], self.size[1]
                ));
                return Ok(self.texture);
            }
            self.target = attachments(&self.renderer, size);
            self.size = size;
        }
        self.renderer.upload(boxes).map_err(|e| e.to_string())?;
        let sun = lights.sun;
        self.renderer
            .set_sun_light(Vec3::from_array([sun[0], sun[1], sun[2]]), Vec3::new(1.85, 1.52, 1.18) * sun[3])
            .map_err(|e| e.to_string())?;
        self.renderer.set_point_light(lights.point).map_err(|e| e.to_string())?;
        self.renderer.set_ambient_intensity(lights.ambient).map_err(|e| e.to_string())?;
        self.renderer.set_shadow_bias(lights.shadow_bias).map_err(|e| e.to_string())?;
        self.renderer.set_shadow_filter_radius(lights.shadow_radius).map_err(|e| e.to_string())?;
        self.renderer.set_exposure_ev(lights.exposure_ev).map_err(|e| e.to_string())?;
        self.renderer.set_tone_mapper(lights.tone_mapper);
        self.renderer.set_spot_light(lights.spot).map_err(|e| e.to_string())?;
        if let Some(skin) = skin {
            if self.skin_first_vertex == 0 {
                self.renderer.update_imported_skin(skin).map_err(|e| e.to_string())?;
            } else {
                self.renderer.update_imported_skin_range(skin, self.skin_first_vertex).map_err(|e| e.to_string())?;
            }
        }
        let output = self.target.create_view(&Default::default());
        let capture_gpu_timing = self.gpu_timing_enabled && self.timestamp_receiver.is_none();
        let capture_water_timing = capture_gpu_timing && self.renderer.water_surface_count() > 0;
        {
            let mut frame = self.renderer.frame(&output);
            if capture_gpu_timing {
                let queries = self.timestamp_queries.as_ref().ok_or("GPU timestamp query set is missing")?;
                frame.set_timestamps(queries).map_err(|error| error.to_string())?;
                if capture_water_timing {
                    frame.set_water_timestamps(queries).map_err(|error| error.to_string())?;
                }
            }
            frame.begin_frame(Camera { view, projection, position: eye }).map_err(|e| e.to_string())?;
            frame.execute(&RenderGraph::forward()).map_err(|e| e.to_string())?;
            frame.end_frame().map_err(|e| e.to_string())?;
        }
        if capture_gpu_timing {
            let queries = self.timestamp_queries.as_ref().ok_or("GPU timestamp query set is missing")?;
            let resolve = self.timestamp_resolve.as_ref().ok_or("GPU timestamp resolve buffer is missing")?;
            let readback = self.timestamp_readback.as_ref().ok_or("GPU timestamp readback buffer is missing")?;
            let mut encoder =
                self.renderer.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Viewport timestamp resolve"),
                });
            encoder.resolve_query_set(queries, 0..4, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 32);
            self.renderer.gpu.queue.submit([encoder.finish()]);
            let (sender, receiver) = mpsc::channel();
            readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            self.timestamp_receiver = Some(receiver);
            self.timestamp_water_expected = capture_water_timing;
            ctx.request_repaint_after(Duration::from_millis(8));
        }
        if resized || self.texture.is_none() {
            let view = self.target.create_view(&Default::default());
            let mut ui_renderer = self.ui_renderer.renderer.write();
            if let Some(texture) = self.texture {
                ui_renderer.update_egui_texture_from_wgpu_texture(
                    &self.renderer.gpu.device,
                    &view,
                    wgpu::FilterMode::Linear,
                    texture,
                );
            } else {
                self.texture = Some(ui_renderer.register_native_texture(
                    &self.renderer.gpu.device,
                    &view,
                    wgpu::FilterMode::Linear,
                ));
            }
        }
        self.previous_boxes = boxes.to_vec();
        self.previous_camera = camera_key;
        self.previous_lights = Some(lights);
        self.mesh_dirty = false;
        self.last_submit_time = Some(submit_started.elapsed());
        self.last_frame = Instant::now();
        ctx.request_repaint();
        Ok(self.texture)
    }
}

impl Drop for GpuViewport {
    fn drop(&mut self) {
        if let Some(texture) = self.texture {
            self.ui_renderer.renderer.write().free_texture(&texture);
        }
    }
}

fn lookup_material_texture(
    source: Option<&Arc<MaterialTexture>>,
    renderer: &ForwardRenderer,
    old: &HashMap<usize, (Weak<MaterialTexture>, MeshTexture)>,
    current: &mut HashMap<usize, (Weak<MaterialTexture>, MeshTexture)>,
    texture_bytes: &mut usize,
) -> Result<Option<MeshTexture>, String> {
    let Some(source) = source else { return Ok(None) };
    let key = Arc::as_ptr(source) as usize;
    if let Some((_, texture)) = current.get(&key) {
        return Ok(Some(texture.clone()));
    }
    let [width, height] = source.size;
    if width == 0 || height == 0 {
        return Err("invalid material texture dimensions".into());
    }
    let payload_bytes = gv_render_wgpu::rgba8_texture_payload_bytes(source.size, source.linear_mip.is_some())
        .ok_or("Scene material texture payload size overflow")?;
    *texture_bytes = texture_bytes
        .checked_add(
            usize::try_from(payload_bytes).map_err(|_| "Scene material texture payload exceeds address space")?,
        )
        .ok_or("Scene material texture payload size overflow")?;
    if *texture_bytes > 256 * 1024 * 1024 {
        return Err("Scene material textures exceed 256 MiB".into());
    }
    let texture = match old.get(&key) {
        Some((weak, cached)) if weak.upgrade().as_ref().is_some_and(|existing| Arc::ptr_eq(existing, source)) => {
            cached.clone()
        }
        _ => upload_material_texture(renderer, source)?,
    };
    current.insert(key, (Arc::downgrade(source), texture.clone()));
    Ok(Some(texture))
}

fn upload_material_texture(renderer: &ForwardRenderer, texture: &MaterialTexture) -> Result<MeshTexture, String> {
    let [address_mode_u, address_mode_v] = texture.wrap.map(|mode| match mode {
        Wrap::Repeat => wgpu::AddressMode::Repeat,
        Wrap::Mirror => wgpu::AddressMode::MirrorRepeat,
        Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
    });
    let filter = |linear| if linear { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
    let sampler = wgpu::SamplerDescriptor {
        address_mode_u,
        address_mode_v,
        min_filter: filter(texture.linear_min),
        mag_filter: filter(texture.linear_mag),
        mipmap_filter: if texture.linear_mip == Some(true) {
            wgpu::MipmapFilterMode::Linear
        } else {
            wgpu::MipmapFilterMode::Nearest
        },
        lod_max_clamp: if texture.linear_mip.is_some() { 32. } else { 0. },
        ..Default::default()
    };
    let result = if texture.srgb {
        renderer.create_mesh_texture(texture.size, &texture.rgba, &sampler)
    } else {
        renderer.create_material_data_texture(texture.size, &texture.rgba, &sampler)
    };
    result.map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_animation_clip_switch_crossfades_phase_synchronized_poses() {
        use gv_animation::{AnimationClip, Joint, Keyframe, Transform};
        use gv_assets::gltf_animation::NamedClip;
        let skeleton =
            gv_animation::Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }])
                .unwrap();
        let clip = |name: &str, x: f32| NamedClip {
            source_index: 0,
            name: Some(name.into()),
            clip: AnimationClip::new(
                1.0,
                vec![vec![Keyframe {
                    time: 0.0,
                    local: Transform { translation: Vec3::new(x, 0.0, 0.0), ..Transform::IDENTITY },
                }]],
            )
            .unwrap(),
        };
        let clips = vec![clip("Idle", 0.0), clip("Walk", 10.0)];
        let mut machine = build_project_animation(&clips, &skeleton).unwrap().unwrap();
        let duration = animation_transition_seconds().unwrap();
        assert_eq!(duration, 0.2);
        machine.transition_synced_to(1, duration, &skeleton).unwrap();
        let mut pose = Vec::new();
        let mut scratch = gv_animation::state_machine::PoseScratch::default();
        machine.advance_into(0.1, &skeleton, &mut pose, &mut scratch).unwrap();
        assert!((pose[0].translation.x - 5.0).abs() < 0.01);
        machine.advance_into(0.1, &skeleton, &mut pose, &mut scratch).unwrap();
        assert!((pose[0].translation.x - 10.0).abs() < 0.01);
    }

    fn scene_object(id: u128, parent: Option<uuid::Uuid>, mesh: Option<&str>) -> SceneObject {
        SceneObject {
            id: uuid::Uuid::from_u128(id),
            parent,
            name: format!("object-{id}"),
            position: Vec3::ZERO,
            size: Vec3::ONE,
            rotation: glam::Quat::IDENTITY,
            mesh: mesh.map(str::to_owned),
            material: [0.2, 0.4, 0.6, 0.1],
            pbr_override: None,
            dynamic_body: false,
            script: gv_core::scene::SceneProgram::default(),
            camera: None,
        }
    }

    #[test]
    fn scene_box_instances_compose_hierarchy_and_skip_meshes() {
        let parent = scene_object(1, None, None);
        let mut parent = parent;
        parent.position = Vec3::new(2., 0., 0.);
        parent.size = Vec3::splat(2.);
        let mut child = scene_object(2, Some(parent.id), None);
        child.position = Vec3::X;
        let mesh = scene_object(3, None, Some("mesh.glb"));

        let boxes = scene_box_instances(&[parent, child, mesh]).unwrap();
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0].center, [2., 0., 0.]);
        assert_eq!(boxes[0].half_size, [1., 1., 1.]);
        assert_eq!(boxes[1].center, [4., 0., 0.]);
        assert_eq!(boxes[1].half_size, [1., 1., 1.]);
        assert_eq!(boxes[1].material, [0.2, 0.4, 0.6, 0.1]);
    }

    #[test]
    fn scene_box_instances_reject_invalid_hierarchy_or_material() {
        let object = scene_object(1, Some(uuid::Uuid::from_u128(2)), None);
        assert!(scene_box_instances(&[object]).is_none());

        let mut object = scene_object(3, None, None);
        object.material[0] = f32::NAN;
        assert!(scene_box_instances(&[object]).is_none());
    }

    #[test]
    fn scene_document_boxes_share_scene_conversion() {
        let document = SceneDocument {
            objects: vec![scene_object(4, None, None)],
            sun: Default::default(),
            point: Default::default(),
            spot: Default::default(),
        };
        assert_eq!(document_box_instances(&document).unwrap().len(), 1);
    }

    #[test]
    fn project_scene_preparation_reports_all_invalid_mesh_references() {
        let root = std::env::temp_dir().join(format!("gv-viewport-missing-meshes-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("assets/meshes")).unwrap();
        let objects = vec![
            scene_object(61, None, Some("missing-a.obj")),
            scene_object(62, None, Some("missing-b.gltf")),
            scene_object(63, None, Some("../outside.obj")),
        ];
        let document =
            SceneDocument { objects, sun: Default::default(), point: Default::default(), spot: Default::default() };

        let error = prepare_project_scene(&root, &document).err().unwrap();

        assert!(error.contains("object-61"));
        assert!(error.contains("missing-a.obj"));
        assert!(error.contains("object-62"));
        assert!(error.contains("missing-b.gltf"));
        assert!(error.contains("object-63"));
        assert!(error.contains("../outside.obj"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_scene_preparation_keeps_terrain_control_maps_for_play() {
        let root = std::env::temp_dir().join(format!("gv-viewport-terrain-{}", uuid::Uuid::new_v4()));
        let mesh_dir = root.join("assets/meshes");
        std::fs::create_dir_all(&mesh_dir).unwrap();
        let mut encoded = b"GVC1".to_vec();
        for _ in 0..32 * 32 {
            encoded.extend(0.0f32.to_le_bytes());
            encoded.extend([0, 0, 255, 0, 0, 0]);
        }
        std::fs::write(mesh_dir.join("ground.gvc"), encoded).unwrap();
        let document = SceneDocument {
            objects: vec![scene_object(50, None, Some("ground.gvc"))],
            sun: Default::default(),
            point: Default::default(),
            spot: Default::default(),
        };
        let prepared = prepare_project_scene(&root, &document).unwrap();
        assert_eq!(prepared.terrain_surfaces.len(), 1);
        assert_eq!(prepared.terrain_surfaces[0].0, 0);
        assert_eq!(prepared.terrain_surfaces[0].1.control[0], [0, 0, 255, 0]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn project_scene_preparation_retains_one_skinned_primitive_and_clips() {
        let root = std::env::temp_dir().join(format!("gv-viewport-skin-{}", uuid::Uuid::new_v4()));
        let mesh_dir = root.join("assets/meshes");
        std::fs::create_dir_all(&mesh_dir).unwrap();
        let fixture = include_bytes!("../../gv-assets/tests/fixtures/lod_check.gltf");
        std::fs::write(mesh_dir.join("rig.gltf"), fixture).unwrap();
        let document = SceneDocument {
            objects: vec![scene_object(51, None, Some("rig.gltf"))],
            sun: Default::default(),
            point: Default::default(),
            spot: Default::default(),
        };
        let prepared = prepare_project_scene(&root, &document).unwrap();
        assert_eq!(prepared.skinned_primitives.len(), 1);
        assert_eq!(prepared.skinned_primitives[0].0, 0);
        assert_eq!(prepared.skinned_primitives[0].2.clips.len(), 1);
        assert!(prepared.mesh_vertices.is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn grounded_skin_detects_conventional_left_and_right_leg_chains() {
        let joint = |name: &str, parent| gv_animation::Joint {
            name: name.into(),
            parent,
            rest: gv_animation::Transform::IDENTITY,
        };
        let skeleton = gv_animation::Skeleton::new(vec![
            joint("Hips", None),
            joint("LeftUpLeg", Some(0)),
            joint("LeftLeg", Some(1)),
            joint("LeftFoot", Some(2)),
            joint("RightUpLeg", Some(0)),
            joint("RightLeg", Some(4)),
            joint("RightFoot", Some(5)),
        ])
        .unwrap();
        assert_eq!(named_leg_chains(&skeleton).len(), 2);
    }

    #[test]
    fn grounded_foot_contact_tuning_loads_from_data() {
        let (settings, enter, exit) = grounded_contact_settings().unwrap();
        assert_eq!((settings.enter_height, settings.exit_height), (0.06, 0.12));
        assert_eq!((enter, exit), (0.04, 0.08));
    }

    #[test]
    fn project_ground_sampling_returns_height_and_slope_normal() {
        let mut region = gv_terrain::TerrainRegion::new(
            gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 0, y: 0 }),
            glam::UVec2::splat(2),
        );
        region.heights = vec![0.0, 0.0, 1.0, 1.0];
        let transform = SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE };
        let sample = sample_project_ground(Vec3::new(0.5, 2.0, 0.5), &[(region, transform)]).unwrap();
        assert!((sample.height - 0.5).abs() < 1e-6);
        assert!(sample.normal.y > 0.7 && sample.normal.z < -0.3);
    }

    #[test]
    fn mesh_instances_share_world_transform_material_and_index_offsets() {
        let mesh = gv_assets::mesh::import_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let transform =
            SceneTransform { position: Vec3::new(3., 2., 1.), rotation: glam::Quat::IDENTITY, scale: Vec3::splat(2.) };
        let (mut vertices, mut indices, mut sections) = (Vec::new(), Vec::new(), Vec::new());
        append_mesh_instance(
            &mesh,
            transform,
            [0.5, 0.6, 0.7, 0.2],
            Some([0.8, 0.3]),
            &mut vertices,
            &mut indices,
            &mut sections,
        )
        .unwrap();
        append_mesh_instance(&mesh, transform, [1.; 4], None, &mut vertices, &mut indices, &mut sections).unwrap();

        assert_eq!(vertices.len(), 6);
        assert_eq!(vertices[1].position, [5., 2., 1.]);
        assert_eq!(vertices[0].material, [0.5, 0.6, 0.7, 0.2]);
        assert_eq!(vertices[0].pbr, [0.8, 0.3]);
        assert_eq!(indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].indices, 0..6);
    }

    #[test]
    fn invalid_mesh_instance_does_not_partially_mutate_the_batch() {
        let mut mesh = gv_assets::mesh::import_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        mesh.vertices[1].position.x = f32::NAN;
        let (mut vertices, mut indices, mut sections) = (Vec::new(), Vec::new(), Vec::new());
        assert!(append_mesh_instance(
            &mesh,
            SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE },
            [1.; 4],
            None,
            &mut vertices,
            &mut indices,
            &mut sections,
        )
        .is_err());
        assert!(vertices.is_empty() && indices.is_empty() && sections.is_empty());

        mesh.vertices[1].position.x = 1.;
        mesh.sections.push(MeshSection {
            indices: 0..2,
            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
            base_color: None,
            metallic_roughness: None,
            emissive: None,
            normal_map: None,
            ambient_occlusion: None,
        });
        assert!(append_mesh_instance(
            &mesh,
            SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE },
            [1.; 4],
            None,
            &mut vertices,
            &mut indices,
            &mut sections,
        )
        .is_err());
        assert!(vertices.is_empty() && indices.is_empty() && sections.is_empty());

        mesh.sections[0].indices = 0..3;
        mesh.sections[0].base_color = Some(std::sync::Arc::new(gv_assets::mesh::MaterialTexture {
            size: [2, 1],
            rgba: vec![255; 4],
            srgb: true,
            wrap: [Wrap::Repeat; 2],
            linear_min: true,
            linear_mag: true,
            linear_mip: None,
        }));
        assert!(append_mesh_instance(
            &mesh,
            SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE },
            [1.; 4],
            None,
            &mut vertices,
            &mut indices,
            &mut sections,
        )
        .is_err());
        assert!(vertices.is_empty() && indices.is_empty() && sections.is_empty());
    }

    #[test]
    fn mesh_section_textures_and_alpha_modes_survive_instance_batching() {
        let mut mesh = gv_assets::mesh::import_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let texture = std::sync::Arc::new(gv_assets::mesh::MaterialTexture {
            size: [1, 1],
            rgba: vec![255, 128, 64, 255],
            srgb: true,
            wrap: [Wrap::Repeat; 2],
            linear_min: true,
            linear_mag: true,
            linear_mip: None,
        });
        mesh.sections.push(MeshSection {
            indices: 0..3,
            alpha_mode: gv_assets::mesh::AlphaMode::Mask,
            base_color: Some(texture.clone()),
            metallic_roughness: None,
            emissive: None,
            normal_map: None,
            ambient_occlusion: None,
        });
        let (mut vertices, mut indices, mut sections) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..2 {
            append_mesh_instance(
                &mesh,
                SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE },
                [1.; 4],
                None,
                &mut vertices,
                &mut indices,
                &mut sections,
            )
            .unwrap();
        }

        assert_eq!(sections.iter().map(|section| section.indices.clone()).collect::<Vec<_>>(), [0..3, 3..6]);
        assert!(sections.iter().all(|section| section.alpha_mode == gv_assets::mesh::AlphaMode::Mask));
        assert!(sections.iter().all(|section| {
            section.base_color.as_ref().is_some_and(|copied| std::sync::Arc::ptr_eq(copied, &texture))
        }));
    }

    #[test]
    fn timestamp_readback_requires_complete_render_and_water_pairs() {
        let mut bytes = [0; 32];
        for (offset, value) in [(0, 123u64), (8, 456), (16, 789), (24, 987)] {
            bytes[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
        }
        assert_eq!(decode_timestamp_pairs(&bytes), Some([(123, 456), (789, 987)]));
        assert_eq!(decode_timestamp_pairs(&bytes[..31]), None);
        assert_eq!(decode_timestamp_pairs(&bytes[..16]), None);
        assert_eq!(decode_timestamp_pairs(&bytes[..8]), None);
        assert_eq!(decode_timestamp_pairs(&[]), None);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn imported_skin_renders_in_preview() {
        let source = r#"{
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
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            egui_wgpu::RendererOptions::default(),
        ))
        .unwrap();
        let mut viewport = GpuViewport::new(&state).unwrap();
        let animated = gv_assets::gltf_animation::import_animated_primitive(source.as_bytes(), 0, 0, 0).unwrap();
        let static_mesh = gv_assets::mesh::import_obj("v 2 0 0\nv 3 0 0\nv 2 1 0\nf 1 2 3\n").unwrap();
        let (mut vertices, mut indices, mut sections) = (Vec::new(), Vec::new(), Vec::new());
        append_mesh_instance(
            &static_mesh,
            SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE },
            [1.; 4],
            None,
            &mut vertices,
            &mut indices,
            &mut sections,
        )
        .unwrap();
        let material_texture = Arc::new(MaterialTexture {
            size: [2, 2],
            rgba: vec![180; 16],
            srgb: true,
            wrap: [Wrap::Repeat; 2],
            linear_min: true,
            linear_mag: true,
            linear_mip: Some(true),
        });
        if sections.is_empty() {
            sections.push(MeshSection {
                indices: 0..indices.len() as u32,
                alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                base_color: None,
                metallic_roughness: None,
                emissive: None,
                normal_map: None,
                ambient_occlusion: None,
            });
        }
        sections[0].base_color = Some(material_texture);
        let mut scene_skin =
            viewport.upload_project_skin(&vertices, &indices, &sections, 0, animated, Vec::new()).unwrap();
        let water = gv_terrain::water::WaterBody::new(
            glam::DVec2::splat(-3.0),
            glam::DVec2::splat(3.0),
            gv_terrain::water::WaterSurface::new(0.0, Vec::new()).unwrap(),
        )
        .unwrap();
        viewport.upload_project_water(&[water], 0.0).unwrap();
        viewport.update_project_water(0.25).unwrap();
        viewport
            .update_project_skin(
                &mut scene_skin,
                0,
                SceneTransform { position: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE },
            )
            .unwrap();
        let skin_bytes = scene_skin.skin().gpu_memory_bytes();
        let stats = viewport.viewport_stats();
        assert_eq!(stats.skin_gpu_payload_bytes, skin_bytes);
        assert_eq!(stats.mesh_texture_bytes, 20);
        let renderer_bytes = stats.renderer_gpu_memory_bytes.unwrap();
        let exact_payload = renderer_bytes + stats.skin_gpu_payload_bytes + stats.mesh_texture_bytes as u64;
        viewport.set_renderer_gpu_payload_budget(Some(exact_payload)).unwrap();
        assert_eq!(viewport.viewport_stats().renderer_gpu_payload_budget_remaining_bytes, Some(0));
        assert!(viewport.set_renderer_gpu_payload_budget(Some(exact_payload - 1)).is_err());
        let mesh_bytes_before_rejected_upload = viewport.viewport_stats().mesh_buffer_bytes;
        assert!(viewport.upload_mesh(&vertices, &[u32::MAX, 0, 0], &[]).is_err());
        let after_rejected_upload = viewport.viewport_stats();
        assert_eq!(after_rejected_upload.mesh_buffer_bytes, mesh_bytes_before_rejected_upload);
        assert_eq!(after_rejected_upload.skin_gpu_payload_bytes, skin_bytes);
        assert_eq!(after_rejected_upload.renderer_gpu_payload_budget_remaining_bytes, Some(0));
        let eye = Vec3::new(2., 2., 4.);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let texture = viewport
            .render_with_skin(
                &egui::Context::default(),
                &[],
                view,
                eye,
                [3., 1.5],
                DEFAULT_LIGHTS,
                Some(scene_skin.skin()),
            )
            .unwrap();
        assert!(texture.is_some());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn renders_and_reuses_viewport_texture() {
        let ctx = egui::Context::default();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            egui_wgpu::RendererOptions::default(),
        ))
        .unwrap();
        let mut viewport = GpuViewport::new(&state).unwrap();
        let renderer_budget = 4 * 1024 * 1_048_576;
        viewport.set_renderer_gpu_payload_budget(Some(renderer_budget)).unwrap();
        let budget_stats = viewport.viewport_stats();
        assert_eq!(budget_stats.renderer_gpu_payload_budget_bytes, Some(renderer_budget));
        assert!(budget_stats.renderer_gpu_payload_budget_remaining_bytes.is_some());
        let vertex = MeshVertex {
            position: [0., 0., 0.],
            normal: [0., 1., 0.],
            material: [0.7, 0.7, 0.7, 0.],
            uv: [0., 0.],
            alpha: [1., 0.],
            double_sided: 0,
            emissive: [0.; 3],
            pbr: [0., 1.],
            uv_mr: [0.; 2],
            uv_emissive: [0.; 2],
            uv_normal: [0.; 2],
            uv_occlusion: [0.; 2],
            map_factors: [0.; 2],
        };
        viewport.upload_mesh(&[vertex; 3], &[0, 1, 2], &[]).unwrap();
        let mesh_bytes_before_rejection = viewport.viewport_stats().mesh_buffer_bytes;
        let exact_payload = viewport.viewport_stats().renderer_gpu_memory_bytes.unwrap();
        viewport.set_renderer_gpu_payload_budget(Some(exact_payload)).unwrap();
        let grown_vertices = vec![vertex; 300];
        let grown_indices = (0..300).collect::<Vec<_>>();
        assert!(viewport.upload_mesh(&grown_vertices, &grown_indices, &[]).is_err());
        assert_eq!(viewport.viewport_stats().mesh_buffer_bytes, mesh_bytes_before_rejection);
        viewport.set_renderer_gpu_payload_budget(None).unwrap();
        let eye = Vec3::new(4., 3., 6.);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let boxes = [BoxInstance {
            center: [0., 0., 0.],
            half_size: [0.5, 1., 0.5],
            material: [0.3, 0.6, 0.8, 0.],
            rotation: glam::Quat::from_rotation_y(0.5).to_array(),
        }];
        let first = viewport.render(&ctx, &boxes, view, eye, [10., 1.6], DEFAULT_LIGHTS).unwrap().unwrap();
        let stats = viewport.box_visibility_stats();
        assert_eq!(stats.total, 1);
        assert_eq!(stats.opaque, 1);
        assert_eq!(stats.shadow, 1);
        let second = viewport.render(&ctx, &boxes, view, eye, [10., 1.6], DEFAULT_LIGHTS).unwrap().unwrap();
        assert_eq!(first, second);
        std::thread::sleep(FRAME_INTERVAL);
        assert_eq!(viewport.render(&ctx, &boxes, view, eye, [10., 2.], DEFAULT_LIGHTS).unwrap(), Some(first));
        assert_eq!(viewport.size, [832, 400]);
        let lit = ViewportLights {
            sun: DEFAULT_LIGHTS.sun,
            ambient: 0.5,
            shadow_bias: 0.001,
            shadow_radius: 2,
            exposure_ev: 1.5,
            tone_mapper: gv_render_wgpu::ToneMapper::Reinhard,
            point: Some(PointLight { position: Vec3::new(1., 2., 1.), radiance: Vec3::splat(4.), radius: 8. }),
            spot: Some(SpotLight {
                position: Vec3::new(0., 3., 3.),
                direction: Vec3::new(0., -1., -1.),
                radiance: Vec3::splat(3.),
                range: 8.,
                inner_angle: 0.3,
                outer_angle: 0.6,
            }),
        };
        std::thread::sleep(FRAME_INTERVAL);
        assert_eq!(viewport.render(&ctx, &boxes, view, eye, [10., 2.], lit).unwrap(), Some(first));
        assert!(viewport.previous_lights == Some(lit));
        let orthographic = viewport.previous_camera;
        viewport.play_fov = Some(60.);
        for aspect in [2., 1.5] {
            std::thread::sleep(FRAME_INTERVAL);
            viewport.render(&ctx, &boxes, view, eye, [10., aspect], lit).unwrap().unwrap();
            let projection = Mat4::perspective_rh(60_f32.to_radians(), aspect, 0.01, 10000.);
            assert_eq!(viewport.previous_camera, (projection * view).to_cols_array());
        }
        std::thread::sleep(FRAME_INTERVAL);
        viewport.play_fov = None;
        viewport.render(&ctx, &boxes, view, eye, [10., 2.], lit).unwrap().unwrap();
        assert_eq!(viewport.previous_camera, orthographic);
        drop(viewport);
        assert!(state.renderer.read().texture(&first).is_none());
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn lost_device_stops_viewport_rendering_and_reports_restart_guidance() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            egui_wgpu::RendererOptions::default(),
        ))
        .unwrap();
        let mut viewport = GpuViewport::new(&state).unwrap();
        viewport.renderer.gpu.device.destroy();

        let error = viewport
            .render(&egui::Context::default(), &[], Mat4::IDENTITY, Vec3::ZERO, [640., 400.], DEFAULT_LIGHTS)
            .expect_err("a lost device must reject new viewport rendering");
        assert!(error.contains("Restart this application to continue"));
        assert_eq!(
            viewport.viewport_stats().device_loss.map(|loss| loss.reason),
            Some(wgpu::DeviceLostReason::Destroyed)
        );
    }
}

#[cfg(test)]
mod delivery_ik_tests;
