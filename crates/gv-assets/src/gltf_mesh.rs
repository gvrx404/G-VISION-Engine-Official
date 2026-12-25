//! Static geometry from GLB and glTF with embedded buffers.
use crate::mesh::{AlphaMode, MaterialTexture, Mesh, MeshSection, Vertex, Wrap, MAX_MESH_SECTIONS};
use base64::Engine;
use glam::{Mat3, Mat4, Vec2, Vec3};
use gltf::mesh::Mode;
use std::{collections::HashMap, io::Cursor, sync::Arc};

pub const MAX_SOURCE: usize = 32 * 1024 * 1024;
const MAX_VERTICES: usize = 2_000_000;
const MAX_INDICES: usize = 6_000_000;
const EMBEDDED_PREFIXES: [&str; 2] = ["data:application/octet-stream;base64,", "data:application/gltf-buffer;base64,"];

#[derive(Clone, Copy)]
struct UvTransform {
    offset: Vec2,
    scale: Vec2,
    rotation: f32,
}

impl Default for UvTransform {
    fn default() -> Self {
        Self { offset: Vec2::ZERO, scale: Vec2::ONE, rotation: 0. }
    }
}

impl UvTransform {
    fn apply(self, uv: Vec2) -> Vec2 {
        let scaled = uv * self.scale;
        let (sin, cos) = self.rotation.sin_cos();
        self.offset + Vec2::new(cos * scaled.x - sin * scaled.y, sin * scaled.x + cos * scaled.y)
    }

    fn valid(self) -> bool {
        self.offset.is_finite()
            && self.offset.abs().max_element() <= 1_000_000.
            && self.scale.is_finite()
            && self.scale.abs().max_element() <= 1_000_000.
            && self.rotation.is_finite()
    }
}

fn info_uv_transform(info: Option<&gltf::texture::Info>) -> Result<(u32, UvTransform), String> {
    let Some(info) = info else { return Ok((0, UvTransform::default())) };
    let Some(transform) = info.texture_transform() else { return Ok((info.tex_coord(), UvTransform::default())) };
    let value = UvTransform {
        offset: Vec2::from_array(transform.offset()),
        scale: Vec2::from_array(transform.scale()),
        rotation: transform.rotation(),
    };
    if !value.valid() {
        return Err("Invalid glTF texture transform".into());
    }
    Ok((transform.tex_coord().unwrap_or_else(|| info.tex_coord()), value))
}

fn extension_uv_transform(tex_coord: u32, extension: Option<&serde_json::Value>) -> Result<(u32, UvTransform), String> {
    let Some(extension) = extension else { return Ok((tex_coord, UvTransform::default())) };
    if !extension.is_object() {
        return Err("Invalid glTF texture transform object".into());
    }
    let vector = |name: &str, default: [f32; 2]| -> Result<[f32; 2], String> {
        let Some(value) = extension.get(name) else { return Ok(default) };
        let values = value.as_array().ok_or("Invalid glTF texture transform vector")?;
        if values.len() != 2 {
            return Err("Invalid glTF texture transform vector".into());
        }
        let mut result = default;
        for (index, value) in values.iter().enumerate() {
            result[index] = value
                .as_f64()
                .map(|value| value as f32)
                .filter(|value| value.is_finite())
                .ok_or("Invalid glTF texture transform vector")?;
        }
        Ok(result)
    };
    let offset = vector("offset", [0., 0.])?;
    let scale = vector("scale", [1., 1.])?;
    let rotation = match extension.get("rotation") {
        Some(value) => value
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| value.is_finite())
            .ok_or("Invalid glTF texture transform rotation")?,
        None => 0.,
    };
    let tex_coord = match extension.get("texCoord") {
        Some(value) => value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or("Invalid glTF texture transform texCoord")?,
        None => tex_coord,
    };
    let transform = UvTransform { offset: Vec2::from_array(offset), scale: Vec2::from_array(scale), rotation };
    if !transform.valid() {
        return Err("Invalid glTF texture transform".into());
    }
    Ok((tex_coord, transform))
}

pub(crate) fn embedded_payload(uri: &str) -> Option<&str> {
    EMBEDDED_PREFIXES.iter().find_map(|prefix| uri.strip_prefix(prefix))
}

/// Make a JSON glTF portable by embedding its external geometry buffers.
pub fn embed_gltf_buffers(
    source: Vec<u8>,
    read_buffer: impl FnMut(&str, usize) -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    embed_resources(source, read_buffer, false)
}

/// Package external geometry and material images into a portable JSON glTF.
pub fn embed_gltf_resources(
    source: Vec<u8>,
    read_resource: impl FnMut(&str, usize) -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    embed_resources(source, read_resource, true)
}

fn embed_resources(
    source: Vec<u8>,
    mut read_resource: impl FnMut(&str, usize) -> Result<Vec<u8>, String>,
    include_images: bool,
) -> Result<Vec<u8>, String> {
    if source.len() > MAX_SOURCE {
        return Err("glTF source exceeds 32 MiB".into());
    }
    let mut root = gltf::json::Root::from_slice(&source).map_err(|error| error.to_string())?;
    let mut changed = false;
    let mut remaining = MAX_SOURCE;
    for buffer in &mut root.buffers {
        let Some(uri) = &mut buffer.uri else { continue };
        if embedded_payload(uri).is_some() {
            continue;
        }
        let expected = usize::try_from(buffer.byte_length.0).map_err(|_| "Invalid glTF buffer length")?;
        if expected > remaining {
            return Err("glTF geometry buffers exceed 32 MiB".into());
        }
        let bytes = read_resource(uri, expected)?;
        if bytes.len() != expected {
            return Err(format!("Buffer {uri} does not match its declared length"));
        }
        remaining -= bytes.len();
        *uri = EMBEDDED_PREFIXES[0].to_owned() + &base64::engine::general_purpose::STANDARD.encode(bytes);
        changed = true;
    }
    if include_images {
        let mut image_indices = std::collections::BTreeSet::new();
        for material in &root.materials {
            for index in [
                material.normal_texture.as_ref().map(|info| info.index.value()),
                material.occlusion_texture.as_ref().map(|info| info.index.value()),
                material.emissive_texture.as_ref().map(|info| info.index.value()),
            ]
            .into_iter()
            .flatten()
            {
                let texture = root.textures.get(index).ok_or("Invalid glTF texture index")?;
                image_indices.insert(texture.source.value());
            }
            if let Some(info) = &material.pbr_metallic_roughness.base_color_texture {
                let texture = root.textures.get(info.index.value()).ok_or("Invalid glTF base-color texture index")?;
                image_indices.insert(texture.source.value());
            }
            if let Some(info) = &material.pbr_metallic_roughness.metallic_roughness_texture {
                let texture =
                    root.textures.get(info.index.value()).ok_or("Invalid glTF metallic-roughness texture index")?;
                image_indices.insert(texture.source.value());
            }
        }
        for index in image_indices {
            let image = root.images.get_mut(index).ok_or("Invalid glTF image index")?;
            let Some(uri) = image.uri.as_mut().filter(|uri| !uri.starts_with("data:")) else { continue };
            let bytes = read_resource(uri, remaining)?;
            if bytes.len() > remaining {
                return Err("glTF resources exceed 32 MiB".into());
            }
            let mime = match image::guess_format(&bytes).map_err(|e| format!("{uri}: {e}"))? {
                image::ImageFormat::Png => "image/png",
                image::ImageFormat::Jpeg => "image/jpeg",
                _ => return Err(format!("{uri}: material textures require PNG or JPEG")),
            };
            if image.mime_type.as_ref().is_some_and(|claimed| claimed.0 != mime) {
                return Err(format!("{uri}: image format differs from glTF MIME type"));
            }
            remaining -= bytes.len();
            *uri = format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes));
            changed = true;
        }
    }
    if !changed {
        return Ok(source);
    }
    let bytes = root.to_vec().map_err(|error| error.to_string())?;
    if bytes.len() > MAX_SOURCE {
        return Err("Embedded glTF exceeds 32 MiB. Export a GLB for a smaller file.".into());
    }
    Ok(bytes)
}

pub fn import_gltf(source: &[u8]) -> Result<Mesh, String> {
    import_gltf_with_cancellation(source, || false)
}

/// Imports embedded glTF geometry and periodically checks caller cancellation.
/// Data decoding APIs with no incremental interface are checked before and
/// after their bounded decode operation.
pub fn import_gltf_with_cancellation(source: &[u8], mut is_cancelled: impl FnMut() -> bool) -> Result<Mesh, String> {
    if is_cancelled() {
        return Err("glTF import cancelled".into());
    }
    let (document, buffers) = crate::gltf_file::load_document(source)?;
    if is_cancelled() {
        return Err("glTF import cancelled".into());
    }

    let scene = document.default_scene().or_else(|| document.scenes().next()).ok_or("glTF has no scene")?;
    let scene_nodes = scene.nodes();
    let mut pending = Vec::new();
    pending.try_reserve(scene_nodes.size_hint().0).map_err(|_| "Unable to allocate glTF scene traversal stack")?;
    for node in scene_nodes {
        if pending.len() == pending.capacity() {
            pending.try_reserve(1).map_err(|_| "Unable to grow glTF scene traversal stack")?;
        }
        pending.push((node, Mat4::IDENTITY));
    }
    let mut seen = std::collections::HashSet::new();
    seen.try_reserve(document.nodes().size_hint().0).map_err(|_| "Unable to allocate glTF scene node set")?;
    let mut mesh = Mesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        bounds_min: Vec3::splat(f32::INFINITY),
        bounds_max: Vec3::splat(f32::NEG_INFINITY),
        sections: Vec::new(),
    };
    let mut textures = TextureCache { buffers: &buffers, decoded: HashMap::new(), remaining: 128 * 1024 * 1024 };
    while let Some((node, parent)) = pending.pop() {
        if is_cancelled() {
            return Err("glTF import cancelled".into());
        }
        if !seen.insert(node.index()) {
            return Err("glTF scene has a cycle or a node with multiple parents".into());
        }
        let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if !transform.is_finite() {
            return Err("glTF scene has an invalid transform".into());
        }
        for child in node.children() {
            if pending.len() == pending.capacity() {
                pending.try_reserve(1).map_err(|_| "Unable to grow glTF scene traversal stack")?;
            }
            pending.push((child, transform));
        }
        if let Some(source_mesh) = node.mesh() {
            if node.skin().is_some() {
                return Err(format!(
                    "glTF node {} mesh {} is skinned; use animation import",
                    node.index(),
                    source_mesh.index()
                ));
            }
            for primitive in source_mesh.primitives() {
                let primitive_index = primitive.index();
                append_material_primitive(&mut mesh, primitive, &buffers, transform, &mut textures, &mut is_cancelled)
                    .map_err(|error| {
                        format!(
                            "glTF node {} mesh {} primitive {}: {error}",
                            node.index(),
                            source_mesh.index(),
                            primitive_index
                        )
                    })?;
            }
        }
    }
    if mesh.indices.is_empty() {
        return Err("glTF scene has no triangles".into());
    }
    Ok(mesh)
}

/// Import one primitive in mesh-local coordinates, preserving material data.
pub(crate) fn import_local_primitive(primitive: gltf::Primitive<'_>, buffers: &[Vec<u8>]) -> Result<Mesh, String> {
    let mut mesh = Mesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        bounds_min: Vec3::splat(f32::INFINITY),
        bounds_max: Vec3::splat(f32::NEG_INFINITY),
        sections: Vec::new(),
    };
    let mut textures = TextureCache { buffers, decoded: HashMap::new(), remaining: 128 * 1024 * 1024 };
    let mut never_cancelled = || false;
    append_material_primitive(&mut mesh, primitive, buffers, Mat4::IDENTITY, &mut textures, &mut never_cancelled)?;
    Ok(mesh)
}

fn append_material_primitive(
    mesh: &mut Mesh,
    primitive: gltf::Primitive<'_>,
    buffers: &[Vec<u8>],
    transform: Mat4,
    textures: &mut TextureCache<'_>,
    is_cancelled: &mut impl FnMut() -> bool,
) -> Result<(), String> {
    if is_cancelled() {
        return Err("glTF import cancelled".into());
    }
    let first = mesh.indices.len() as u32;
    let material = primitive.material();
    let alpha_mode = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => AlphaMode::Mask,
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };
    let pbr = material.pbr_metallic_roughness();
    let color_info = pbr.base_color_texture();
    let mr_info = pbr.metallic_roughness_texture();
    let emissive_info = material.emissive_texture();
    let normal_info = material.normal_texture();
    let occlusion_info = material.occlusion_texture();
    let (tex_coord, base_uv_transform) = info_uv_transform(color_info.as_ref())?;
    let (mr_tex_coord, mr_uv_transform) = match mr_info.as_ref() {
        Some(info) => info_uv_transform(Some(info))?,
        None => (tex_coord, UvTransform::default()),
    };
    let (emissive_tex_coord, emissive_uv_transform) = match emissive_info.as_ref() {
        Some(info) => info_uv_transform(Some(info))?,
        None => (tex_coord, UvTransform::default()),
    };
    let (normal_tex_coord, normal_uv_transform) = match normal_info.as_ref() {
        Some(info) => extension_uv_transform(info.tex_coord(), info.extension_value("KHR_texture_transform"))?,
        None => (tex_coord, UvTransform::default()),
    };
    let (occlusion_tex_coord, occlusion_uv_transform) = match occlusion_info.as_ref() {
        Some(info) => extension_uv_transform(info.tex_coord(), info.extension_value("KHR_texture_transform"))?,
        None => (tex_coord, UvTransform::default()),
    };
    let map_factors = [
        normal_info.as_ref().map_or(0., |texture| texture.scale()),
        occlusion_info.as_ref().map_or(0., |texture| texture.strength()),
    ];
    if !map_factors[0].is_finite()
        || map_factors[0].abs() > 100.
        || !map_factors[1].is_finite()
        || !(0. ..=1.).contains(&map_factors[1])
    {
        return Err("Invalid glTF normal or occlusion factor".into());
    }
    let base_color = match color_info {
        Some(texture) => textures.load(texture.texture(), true)?,
        None => None,
    };
    let metallic_roughness = match mr_info {
        Some(texture) => textures.load(texture.texture(), false)?,
        None => None,
    };
    let emissive = match emissive_info {
        Some(texture) => textures.load(texture.texture(), true)?,
        None => None,
    };
    let normal_map = match normal_info {
        Some(texture) => textures.load(texture.texture(), false)?,
        None => None,
    };
    let ambient_occlusion = match occlusion_info {
        Some(texture) => textures.load(texture.texture(), false)?,
        None => None,
    };
    if base_color.is_some() && primitive.get(&gltf::Semantic::TexCoords(tex_coord)).is_none() {
        return Err("glTF base-color texture has no matching UV set".into());
    }
    if metallic_roughness.is_some() && primitive.get(&gltf::Semantic::TexCoords(mr_tex_coord)).is_none() {
        return Err("glTF metallic-roughness texture has no matching UV set".into());
    }
    if emissive.is_some() && primitive.get(&gltf::Semantic::TexCoords(emissive_tex_coord)).is_none() {
        return Err("glTF emissive texture has no matching UV set".into());
    }
    if normal_map.is_some() && primitive.get(&gltf::Semantic::TexCoords(normal_tex_coord)).is_none() {
        return Err("glTF normal texture has no matching UV set".into());
    }
    if ambient_occlusion.is_some() && primitive.get(&gltf::Semantic::TexCoords(occlusion_tex_coord)).is_none() {
        return Err("glTF occlusion texture has no matching UV set".into());
    }
    append_primitive(
        mesh,
        primitive,
        buffers,
        transform,
        alpha_mode,
        [tex_coord, mr_tex_coord, emissive_tex_coord, normal_tex_coord, occlusion_tex_coord],
        [base_uv_transform, mr_uv_transform, emissive_uv_transform, normal_uv_transform, occlusion_uv_transform],
        map_factors,
        is_cancelled,
    )?;
    let end = mesh.indices.len() as u32;
    if let Some(last) = mesh.sections.last_mut().filter(|last| {
        same_texture(&last.base_color, &base_color)
            && same_texture(&last.metallic_roughness, &metallic_roughness)
            && same_texture(&last.emissive, &emissive)
            && same_texture(&last.normal_map, &normal_map)
            && same_texture(&last.ambient_occlusion, &ambient_occlusion)
            && last.alpha_mode == alpha_mode
    }) {
        last.indices.end = end;
    } else {
        if mesh.sections.len() >= MAX_MESH_SECTIONS {
            return Err("glTF mesh exceeds the material section limit".into());
        }
        mesh.sections.push(MeshSection {
            indices: first..end,
            alpha_mode,
            base_color,
            metallic_roughness,
            emissive,
            normal_map,
            ambient_occlusion,
        });
    }
    Ok(())
}

fn same_texture(a: &Option<Arc<MaterialTexture>>, b: &Option<Arc<MaterialTexture>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

struct TextureCache<'a> {
    buffers: &'a [Vec<u8>],
    decoded: HashMap<(usize, bool), Arc<MaterialTexture>>,
    remaining: usize,
}

impl TextureCache<'_> {
    fn load(&mut self, texture: gltf::Texture<'_>, srgb: bool) -> Result<Option<Arc<MaterialTexture>>, String> {
        if let Some(decoded) = self.decoded.get(&(texture.index(), srgb)) {
            return Ok(Some(decoded.clone()));
        }
        let owned;
        let (bytes, mime) = match texture.source().source() {
            gltf::image::Source::View { view, mime_type } => {
                (&self.buffers[view.buffer().index()][view.offset()..view.offset() + view.length()], mime_type)
            }
            gltf::image::Source::Uri { uri, .. } => {
                let Some((prefix, data)) = uri.split_once(',').filter(|_| uri.starts_with("data:")) else {
                    return Err(format!("External glTF image {uri:?} must be embedded before mesh import"));
                };
                let mime = prefix
                    .strip_prefix("data:")
                    .and_then(|p| p.strip_suffix(";base64"))
                    .ok_or("Invalid glTF image data URI")?;
                owned = base64::engine::general_purpose::STANDARD.decode(data).map_err(|e| e.to_string())?;
                (owned.as_slice(), mime)
            }
        };
        let format = match mime {
            "image/png" => image::ImageFormat::Png,
            "image/jpeg" => image::ImageFormat::Jpeg,
            _ => return Err("glTF material textures require PNG or JPEG".into()),
        };
        let make_reader = || image::ImageReader::with_format(Cursor::new(bytes), format);
        let (width, height) = make_reader().into_dimensions().map_err(|e| e.to_string())?;
        if width == 0 || height == 0 || width > 4096 || height > 4096 {
            return Err("glTF material texture dimensions exceed 4096 pixels".into());
        }
        let length = u64::from(width) * u64::from(height) * 4;
        if length > self.remaining as u64 {
            return Err("glTF decoded material texture exceeds import limits".into());
        }
        self.decoded.try_reserve(1).map_err(|_| "Unable to allocate glTF texture cache")?;
        let mut reader = make_reader();
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(width);
        limits.max_image_height = Some(height);
        limits.max_alloc = Some(128 * 1024 * 1024);
        reader.limits(limits);
        let rgba = reader.decode().map_err(|e| e.to_string())?.into_rgba8().into_raw();
        let sampler = texture.sampler();
        let wrap = [sampler.wrap_s(), sampler.wrap_t()].map(|mode| match mode {
            gltf::texture::WrappingMode::ClampToEdge => Wrap::Clamp,
            gltf::texture::WrappingMode::MirroredRepeat => Wrap::Mirror,
            gltf::texture::WrappingMode::Repeat => Wrap::Repeat,
        });
        use gltf::texture::{MagFilter, MinFilter};
        let decoded = Arc::new(MaterialTexture {
            size: [width, height],
            rgba,
            srgb,
            wrap,
            linear_min: !matches!(
                sampler.min_filter(),
                Some(MinFilter::Nearest | MinFilter::NearestMipmapNearest | MinFilter::NearestMipmapLinear)
            ),
            linear_mag: sampler.mag_filter() != Some(MagFilter::Nearest),
            linear_mip: match sampler.min_filter() {
                Some(MinFilter::NearestMipmapNearest | MinFilter::LinearMipmapNearest) => Some(false),
                Some(MinFilter::NearestMipmapLinear | MinFilter::LinearMipmapLinear) => Some(true),
                _ => None,
            },
        });
        self.remaining -= length as usize;
        self.decoded.insert((texture.index(), srgb), decoded.clone());
        Ok(Some(decoded))
    }
}

pub(crate) fn validate_accessor(accessor: gltf::Accessor<'_>, width: usize, buffers: &[Vec<u8>]) -> Result<(), String> {
    if accessor.size() != width || accessor.count() == 0 {
        return Err("Invalid glTF accessor size".into());
    }
    let range = |view: gltf::buffer::View<'_>, offset: usize, count: usize, width: usize, allow_stride: bool| {
        let stride = view.stride().unwrap_or(width);
        if count == 0 || stride < width || (!allow_stride && view.stride().is_some()) {
            return Err("Invalid glTF accessor stride".to_owned());
        }
        let end = (count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(offset))
            .and_then(|n| n.checked_add(width))
            .ok_or("Invalid glTF accessor range")?;
        if end > view.length() {
            return Err("glTF accessor extends beyond its buffer view".to_owned());
        }
        let start = view.offset().checked_add(offset).ok_or("Invalid glTF accessor offset")?;
        let end = view.offset().checked_add(end).ok_or("Invalid glTF accessor offset")?;
        let bytes = buffers
            .get(view.buffer().index())
            .and_then(|b| b.get(start..end))
            .ok_or("glTF accessor extends beyond its buffer")?;
        Ok(bytes)
    };
    if let Some(view) = accessor.view() {
        range(view, accessor.offset(), accessor.count(), width, true)?;
    } else if accessor.sparse().is_none() || accessor.offset() != 0 {
        return Err("Missing glTF accessor buffer view".into());
    }
    if let Some(sparse) = accessor.sparse() {
        if sparse.count() > accessor.count() {
            return Err("Invalid glTF sparse count".into());
        }
        let indices = sparse.indices();
        let index_width = indices.index_type().size();
        let bytes = range(indices.view(), indices.offset(), sparse.count(), index_width, false)?;
        let mut previous = None;
        for chunk in bytes.chunks_exact(index_width) {
            let index = match index_width {
                1 => u32::from(chunk[0]),
                2 => u32::from(u16::from_le_bytes(chunk.try_into().unwrap())),
                4 => u32::from_le_bytes(chunk.try_into().unwrap()),
                _ => unreachable!(),
            } as usize;
            if index >= accessor.count() || previous.is_some_and(|p| index <= p) {
                return Err("glTF sparse indices must be increasing and in range".into());
            }
            previous = Some(index);
        }
        let values = sparse.values();
        range(values.view(), values.offset(), sparse.count(), width, false)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_primitive(
    mesh: &mut Mesh,
    primitive: gltf::Primitive<'_>,
    buffers: &[Vec<u8>],
    transform: Mat4,
    alpha_mode: AlphaMode,
    uv_sets: [u32; 5],
    uv_transforms: [UvTransform; 5],
    map_factors: [f32; 2],
    is_cancelled: &mut impl FnMut() -> bool,
) -> Result<(), String> {
    if is_cancelled() {
        return Err("glTF import cancelled".into());
    }
    let [tex_coord, mr_tex_coord, emissive_tex_coord, normal_tex_coord, occlusion_tex_coord] = uv_sets;
    use gltf::accessor::{DataType, Dimensions};
    use gltf::Semantic;
    let mode = primitive.mode();
    if !is_triangle_mode(mode) || primitive.morph_targets().next().is_some() {
        return Err("glTF import supports static triangle primitives".into());
    }
    let linear = Mat3::from_mat4(transform);
    let determinant = linear.determinant();
    if !determinant.is_finite() || determinant == 0. {
        return Err("glTF mesh transform is singular".into());
    }
    let positions = primitive.get(&Semantic::Positions).ok_or("Missing glTF vertex positions")?;
    let count = positions.count();
    let index_count = primitive.indices().map_or(count, |accessor| accessor.count());
    let triangle_indices = match mode {
        Mode::Triangles if index_count.is_multiple_of(3) => Some(index_count),
        Mode::TriangleStrip | Mode::TriangleFan => index_count.checked_sub(2).and_then(|n| n.checked_mul(3)),
        _ => None,
    }
    .ok_or("Invalid glTF triangle count")?;
    if count < 3
        || count > MAX_VERTICES - mesh.vertices.len()
        || index_count < 3
        || triangle_indices > MAX_INDICES - mesh.indices.len()
    {
        return Err("Invalid glTF triangle or vertex count".into());
    }
    for semantic in [
        Semantic::Positions,
        Semantic::Normals,
        Semantic::TexCoords(tex_coord),
        Semantic::TexCoords(mr_tex_coord),
        Semantic::TexCoords(emissive_tex_coord),
        Semantic::TexCoords(normal_tex_coord),
        Semantic::TexCoords(occlusion_tex_coord),
        Semantic::Colors(0),
    ] {
        let Some(accessor) = primitive.get(&semantic) else { continue };
        if accessor.count() != count {
            return Err("glTF vertex attribute count differs from position count".into());
        }
        let width = match (&semantic, accessor.dimensions(), accessor.data_type(), accessor.normalized()) {
            (Semantic::Positions | Semantic::Normals, Dimensions::Vec3, DataType::F32, false) => 12,
            (Semantic::TexCoords(_), Dimensions::Vec2, DataType::F32, false) => 8,
            (Semantic::TexCoords(_), Dimensions::Vec2, DataType::U8, true) => 2,
            (Semantic::TexCoords(_), Dimensions::Vec2, DataType::U16, true) => 4,
            (Semantic::Colors(_), Dimensions::Vec3 | Dimensions::Vec4, DataType::F32, false)
            | (Semantic::Colors(_), Dimensions::Vec3 | Dimensions::Vec4, DataType::U8 | DataType::U16, true) => {
                accessor.size()
            }
            _ => return Err("Unsupported glTF vertex attribute type".into()),
        };
        validate_accessor(accessor, width, buffers)?;
    }
    if let Some(accessor) = primitive.indices() {
        let width = match (accessor.dimensions(), accessor.data_type(), accessor.normalized()) {
            (Dimensions::Scalar, DataType::U8, false) => 1,
            (Dimensions::Scalar, DataType::U16, false) => 2,
            (Dimensions::Scalar, DataType::U32, false) => 4,
            _ => return Err("Unsupported glTF index type".into()),
        };
        validate_accessor(accessor, width, buffers)?;
    }

    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let positions = reader.read_positions().ok_or("Unreadable glTF positions")?;
    let normals = match primitive.get(&Semantic::Normals) {
        Some(_) => Some(collect_checked(reader.read_normals().ok_or("Unreadable glTF normals")?, is_cancelled)?),
        None => None,
    };
    // Decode each distinct UV set once, even when several material maps share it.
    let mut uv_sets = HashMap::new();
    for set in [tex_coord, mr_tex_coord, emissive_tex_coord, normal_tex_coord, occlusion_tex_coord] {
        if uv_sets.contains_key(&set) || primitive.get(&Semantic::TexCoords(set)).is_none() {
            continue;
        }
        let values = collect_checked(
            reader.read_tex_coords(set).ok_or("Unreadable glTF UVs")?.into_f32().map(Vec2::from),
            is_cancelled,
        )?;
        if values.len() != count {
            return Err("glTF UV count differs from position count".into());
        }
        uv_sets.insert(set, values);
    }
    let colors = if primitive.get(&Semantic::Colors(0)).is_some() {
        Some(collect_checked(
            reader.read_colors(0).ok_or("Unreadable glTF vertex colors")?.into_rgba_f32(),
            is_cancelled,
        )?)
    } else {
        None
    };
    let material = primitive.material();
    let [r, g, b, factor_alpha] = material.pbr_metallic_roughness().base_color_factor();
    let base_color = Vec3::new(r, g, b);
    let emissive_strength = material.emissive_strength().unwrap_or(1.);
    if !emissive_strength.is_finite() || !(0. ..=1_000_000.).contains(&emissive_strength) {
        return Err("Invalid glTF emissive strength".into());
    }
    let emissive_factor = Vec3::from(material.emissive_factor());
    let emissive = emissive_factor * emissive_strength;
    let pbr = material.pbr_metallic_roughness();
    let factors = [pbr.metallic_factor(), pbr.roughness_factor()];
    let cutoff = if alpha_mode == AlphaMode::Mask { material.alpha_cutoff().unwrap_or(0.5) } else { 0. };
    if !valid_color(base_color)
        || !valid_color(emissive_factor)
        || !emissive.is_finite()
        || emissive.max_element() > 1_000_000.
        || factors.iter().any(|value| !value.is_finite() || !(0. ..=1.).contains(value))
        || !factor_alpha.is_finite()
        || !(0. ..=1.).contains(&factor_alpha)
        || !cutoff.is_finite()
        || !(0. ..=1.).contains(&cutoff)
    {
        return Err("Invalid glTF base color".into());
    }
    let mut local_indices: Vec<u32> = if primitive.indices().is_some() {
        collect_checked(reader.read_indices().ok_or("Unreadable glTF indices")?.into_u32(), is_cancelled)?
    } else {
        collect_checked(0..count as u32, is_cancelled)?
    };
    if positions.len() != count
        || normals.as_ref().is_some_and(|values| values.len() != count)
        || colors.as_ref().is_some_and(|values| values.len() != count)
        || local_indices.len() != index_count
    {
        return Err("glTF vertex or index data is out of bounds".into());
    }
    for (i, &index) in local_indices.iter().enumerate() {
        if i.is_multiple_of(1024) && is_cancelled() {
            return Err("glTF import cancelled".into());
        }
        if index as usize >= count {
            return Err("glTF vertex or index data is out of bounds".into());
        }
    }

    local_indices = triangulate_with_cancellation(local_indices, mode, triangle_indices, is_cancelled)?;
    let normal_matrix = linear.inverse().transpose();
    if !normal_matrix.is_finite() {
        return Err("glTF mesh normal transform is not representable".into());
    }
    let uv_values = [tex_coord, mr_tex_coord, emissive_tex_coord, normal_tex_coord, occlusion_tex_coord]
        .map(|set| uv_sets.get(&set));
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(count).map_err(|_| "Unable to allocate glTF vertex data")?;
    for (i, position) in positions.enumerate() {
        if i.is_multiple_of(1024) && is_cancelled() {
            return Err("glTF import cancelled".into());
        }
        let position = transform.transform_point3(Vec3::from(position));
        let normal =
            normals.as_ref().map_or(Vec3::ZERO, |values| (normal_matrix * Vec3::from(values[i])).normalize_or_zero());
        let uv_at = |slot: usize| uv_values[slot].map_or(Vec2::ZERO, |values| values[i]);
        let uv = uv_transforms[0].apply(uv_at(0));
        let uv_mr = uv_transforms[1].apply(uv_at(1));
        let uv_emissive = uv_transforms[2].apply(uv_at(2));
        let uv_normal = uv_transforms[3].apply(uv_at(3));
        let uv_occlusion = uv_transforms[4].apply(uv_at(4));
        let rgba = colors.as_ref().map_or([1.; 4], |values| values[i]);
        let color = Vec3::from_array([rgba[0], rgba[1], rgba[2]]);
        if !position.is_finite()
            || position.abs().max_element() > 1_000_000.
            || !uv.is_finite()
            || !uv_mr.is_finite()
            || !uv_emissive.is_finite()
            || !uv_normal.is_finite()
            || !uv_occlusion.is_finite()
            || (normals.is_some() && normal == Vec3::ZERO)
            || !valid_color(color)
            || !rgba[3].is_finite()
            || !(0. ..=1.).contains(&rgba[3])
        {
            return Err("Invalid glTF position, normal, color or UV".into());
        }
        mesh.bounds_min = mesh.bounds_min.min(position);
        mesh.bounds_max = mesh.bounds_max.max(position);
        vertices.push(Vertex {
            position,
            normal,
            uv,
            uv_mr,
            uv_emissive,
            uv_normal,
            uv_occlusion,
            map_factors,
            color: color * base_color,
            alpha: [rgba[3] * factor_alpha, cutoff],
            double_sided: material.double_sided(),
            emissive,
            pbr: factors,
        });
    }
    for (i, triangle) in local_indices.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        if i.is_multiple_of(1024) && is_cancelled() {
            return Err("glTF import cancelled".into());
        }
        if determinant.is_sign_negative() {
            triangle.swap(1, 2);
        }
        if normals.is_none() {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|i| vertices[i as usize].position);
            let normal = (b - a).cross(c - a);
            for &index in triangle.iter() {
                vertices[index as usize].normal += normal;
            }
        }
    }
    if normals.is_none() {
        for (i, vertex) in vertices.iter_mut().enumerate() {
            if i.is_multiple_of(1024) && is_cancelled() {
                return Err("glTF import cancelled".into());
            }
            vertex.normal = vertex.normal.try_normalize().unwrap_or(Vec3::Y);
        }
    }
    mesh.vertices.try_reserve(vertices.len()).map_err(|_| "Unable to grow glTF mesh vertices")?;
    mesh.indices.try_reserve(local_indices.len()).map_err(|_| "Unable to grow glTF mesh indices")?;
    let offset = mesh.vertices.len() as u32;
    mesh.vertices.extend(vertices);
    mesh.indices.extend(local_indices.into_iter().map(|index| index + offset));
    Ok(())
}

// Convert glTF strip and fan winding to the renderer's triangle-list format.
pub(crate) fn is_triangle_mode(mode: Mode) -> bool {
    matches!(mode, Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan)
}

#[cfg(test)]
fn triangulate(indices: Vec<u32>, mode: Mode, capacity: usize) -> Vec<u32> {
    triangulate_with_cancellation(indices, mode, capacity, &mut || false).expect("non-cancelled triangulation")
}

fn triangulate_with_cancellation(
    indices: Vec<u32>,
    mode: Mode,
    capacity: usize,
    is_cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<u32>, String> {
    if mode == Mode::Triangles {
        return if is_cancelled() { Err("glTF import cancelled".into()) } else { Ok(indices) };
    }
    let mut triangles = Vec::new();
    triangles.try_reserve_exact(capacity).map_err(|_| "Unable to allocate glTF triangle data")?;
    for i in 2..indices.len() {
        if i.is_multiple_of(1024) && is_cancelled() {
            return Err("glTF import cancelled".into());
        }
        let triangle = match mode {
            Mode::TriangleStrip if i % 2 == 1 => [indices[i - 1], indices[i - 2], indices[i]],
            Mode::TriangleStrip => [indices[i - 2], indices[i - 1], indices[i]],
            Mode::TriangleFan => [indices[0], indices[i - 1], indices[i]],
            _ => unreachable!("validated triangle mode"),
        };
        triangles.extend(triangle);
    }
    Ok(triangles)
}

fn collect_checked<T>(
    values: impl IntoIterator<Item = T>,
    is_cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<T>, String> {
    let values = values.into_iter();
    let mut collected = Vec::new();
    collected.try_reserve(values.size_hint().0).map_err(|_| "Unable to allocate glTF accessor data")?;
    for (index, value) in values.enumerate() {
        if index.is_multiple_of(1024) && is_cancelled() {
            return Err("glTF import cancelled".into());
        }
        if collected.len() == collected.capacity() {
            collected.try_reserve(1).map_err(|_| "Unable to grow glTF accessor data")?;
        }
        collected.push(value);
    }
    Ok(collected)
}

fn valid_color(color: Vec3) -> bool {
    color.is_finite() && color.min_element() >= 0. && color.max_element() <= 1.
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = include_str!("../../../assets/meshes/Tetrahedron.gltf");
    const CHECKER: &[u8] = include_bytes!("../../../assets/meshes/CheckerPanel.gltf");

    #[test]
    fn triangle_strips_and_fans_preserve_winding() {
        assert_eq!(triangulate(vec![0, 1, 2, 3, 4], Mode::TriangleStrip, 9), [0, 1, 2, 2, 1, 3, 2, 3, 4]);
        assert_eq!(triangulate(vec![0, 1, 2, 3, 4], Mode::TriangleFan, 9), [0, 1, 2, 0, 2, 3, 0, 3, 4]);
        let source = SAMPLE.replace(r#""indices": 1"#, r#""indices": 1, "mode": 5"#);
        assert!(import_gltf(source.as_bytes()).is_ok());
        let source = SAMPLE.replace(r#""indices": 1"#, r#""indices": 1, "mode": 6"#);
        assert!(import_gltf(source.as_bytes()).is_ok());
    }

    #[test]
    fn imports_sparse_positions_and_rejects_invalid_sparse_indices() {
        let source = |indices: [u8; 3]| {
            let mut bytes = vec![indices[0], indices[1], indices[2], 0];
            for value in [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
            format!(
                r#"{{
                "asset":{{"version":"2.0"}},
                "scenes":[{{"nodes":[0]}}],"scene":0,"nodes":[{{"mesh":0}}],
                "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
                "buffers":[{{"byteLength":40,"uri":"data:application/octet-stream;base64,{payload}"}}],
                "bufferViews":[{{"buffer":0,"byteLength":3}},{{"buffer":0,"byteOffset":4,"byteLength":36}}],
                "accessors":[{{"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0],
                    "sparse":{{"count":3,"indices":{{"bufferView":0,"componentType":5121}},"values":{{"bufferView":1}}}}}}]
            }}"#
            )
        };
        let mesh = import_gltf(source([0, 1, 2]).as_bytes()).unwrap();
        assert_eq!(mesh.indices, [0, 1, 2]);
        assert_eq!(mesh.vertices[2].position, Vec3::Y);
        for indices in [[0, 0, 2], [1, 0, 2], [0, 1, 3]] {
            assert!(import_gltf(source(indices).as_bytes()).is_err());
        }
    }

    #[test]
    fn embedded_base_color_texture_keeps_uv_orientation_and_sampler() {
        let mesh = import_gltf(CHECKER).unwrap();
        assert_eq!(mesh.vertices[0].uv, Vec2::new(0., 1.));
        assert_eq!(mesh.vertices[3].uv, Vec2::ZERO);
        assert_eq!(mesh.sections[0].indices, 0..6);
        let texture = mesh.sections[0].base_color.as_ref().unwrap();
        assert_eq!(texture.size, [4, 4]);
        assert_eq!(&texture.rgba[..4], &[220, 98, 46, 255]);
        assert!(texture.srgb);
        assert_eq!(texture.wrap, [Wrap::Clamp, Wrap::Repeat]);
        assert!(!texture.linear_mag && !texture.linear_min);
    }

    #[test]
    fn metallic_roughness_map_uses_linear_data_and_its_selected_uv_set() {
        let source = std::str::from_utf8(CHECKER)
            .unwrap()
            .replace("\r\n", "\n")
            .replace("\"TEXCOORD_0\": 1", "\"TEXCOORD_0\": 1, \"TEXCOORD_1\": 1")
            .replace(
                "\"baseColorTexture\": {\n          \"index\": 0\n        }",
                "\"baseColorTexture\": {\"index\": 0}, \"metallicRoughnessTexture\": {\"index\": 0, \"texCoord\": 1}",
            );
        let mesh = import_gltf(source.as_bytes()).unwrap();
        let color = mesh.sections[0].base_color.as_ref().unwrap();
        let mr = mesh.sections[0].metallic_roughness.as_ref().unwrap();
        assert!(color.srgb);
        assert!(!mr.srgb);
        assert!(!Arc::ptr_eq(color, mr));
        assert_eq!(&mr.rgba[..4], &[220, 98, 46, 255]);
        assert_eq!(mesh.vertices[0].uv_mr, mesh.vertices[0].uv);
        let missing_uv = source.replace(", \"TEXCOORD_1\": 1", "");
        assert!(import_gltf(missing_uv.as_bytes()).is_err());
    }

    #[test]
    fn normal_and_occlusion_maps_keep_uv_sets_and_factors() {
        let source = std::str::from_utf8(CHECKER)
            .unwrap()
            .replace("\"TEXCOORD_0\": 1", "\"TEXCOORD_0\": 1, \"TEXCOORD_1\": 1")
            .replace(
                "\"pbrMetallicRoughness\": {",
                "\"normalTexture\": {\"index\": 0, \"texCoord\": 1, \"scale\": 0.4}, \"occlusionTexture\": {\"index\": 0, \"texCoord\": 1, \"strength\": 0.35}, \"pbrMetallicRoughness\": {",
            );
        let mesh = import_gltf(source.as_bytes()).unwrap();
        let section = &mesh.sections[0];
        assert!(!section.normal_map.as_ref().unwrap().srgb);
        assert!(!section.ambient_occlusion.as_ref().unwrap().srgb);
        assert_eq!(mesh.vertices[0].uv_normal, mesh.vertices[0].uv);
        assert_eq!(mesh.vertices[0].uv_occlusion, mesh.vertices[0].uv);
        assert_eq!(mesh.vertices[0].map_factors, [0.4, 0.35]);
        assert!(import_gltf(source.replace(", \"TEXCOORD_1\": 1", "").as_bytes()).is_err());
    }

    #[test]
    fn external_base_color_image_is_packaged_into_the_library_asset() {
        let mut source = gltf::json::Root::from_slice(CHECKER).unwrap();
        let uri = source.images[0].uri.replace("textures/warm%20checker.png".into()).unwrap();
        let (_, payload) = uri.split_once(',').unwrap();
        let bytes = base64::engine::general_purpose::STANDARD.decode(payload).unwrap();
        let before = source.to_vec().unwrap();
        assert!(import_gltf(&before).unwrap_err().contains("must be embedded"));
        let embedded = embed_gltf_resources(before, |uri, limit| {
            assert_eq!(uri, "textures/warm%20checker.png");
            assert!(limit >= bytes.len());
            Ok(bytes.clone())
        })
        .unwrap();
        let mesh = import_gltf(&embedded).unwrap();
        let texture = mesh.sections[0].base_color.as_ref().unwrap();
        assert_eq!(texture.size, [4, 4]);
        assert_eq!(&texture.rgba[..4], &[220, 98, 46, 255]);
    }

    #[test]
    fn gltf_material_base_color_reaches_mesh_vertices() {
        let source = SAMPLE.replace("\"indices\": 1", "\"indices\": 1, \"material\": 0").replace(
            "\"buffers\":",
            "\"materials\": [{\"pbrMetallicRoughness\": {\"baseColorFactor\": [0.25, 0.5, 0.75, 1]}}], \"buffers\":",
        );
        let mesh = import_gltf(source.as_bytes()).unwrap();
        assert!(mesh.vertices.iter().all(|vertex| vertex.color == Vec3::new(0.25, 0.5, 0.75)));
    }

    #[test]
    fn gltf_mask_alpha_reaches_vertices() {
        let source = SAMPLE.replace("\"indices\": 1", "\"indices\": 1, \"material\": 0").replace(
            "\"buffers\":",
            "\"materials\": [{\"doubleSided\":true,\"alphaMode\":\"MASK\",\"alphaCutoff\":0.6,\"emissiveFactor\":[0.2,0.4,0.6],\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,0.7],\"metallicFactor\":0.65,\"roughnessFactor\":0.35}}], \"buffers\":",
        );
        let mesh = import_gltf(source.as_bytes()).unwrap();
        assert!(mesh.vertices.iter().all(|vertex| vertex.alpha == [0.7, 0.6]));
        assert!(mesh.vertices.iter().all(|vertex| vertex.double_sided));
        assert!(mesh.vertices.iter().all(|vertex| vertex.emissive == Vec3::new(0.2, 0.4, 0.6)));
        assert!(mesh.vertices.iter().all(|vertex| vertex.pbr == [0.65, 0.35]));
    }

    #[test]
    fn imports_blended_material_mode_for_renderer() {
        let source = SAMPLE
            .replace("\"indices\": 1", "\"indices\": 1, \"material\": 0")
            .replace(
                "\"buffers\":",
                "\"materials\": [{\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,0.4]}}], \"buffers\":",
            );
        let mesh = import_gltf(source.as_bytes()).unwrap();
        assert_eq!(mesh.sections[0].alpha_mode, AlphaMode::Blend);
        assert!(mesh.vertices.iter().all(|vertex| vertex.alpha == [0.4, 0.]));
    }

    #[test]
    fn gltf_normalized_vertex_color_modulates_the_material() {
        let mut bytes = Vec::new();
        for coordinate in [0_f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
            bytes.extend_from_slice(&coordinate.to_le_bytes());
        }
        bytes.extend_from_slice(&[255, 0, 0, 128, 0, 255, 0, 255, 0, 0, 255, 255]);
        let uri = EMBEDDED_PREFIXES[0].to_owned() + &base64::engine::general_purpose::STANDARD.encode(bytes);
        let scene = format!(
            r#"{{
            "asset": {{"version":"2.0"}},
            "scenes": [{{"nodes":[0]}}],
            "nodes": [{{"mesh":0}}],
            "meshes": [{{"primitives":[{{"attributes":{{"POSITION":0,"COLOR_0":1}},"material":0}}]}}],
            "materials": [{{"alphaMode":"MASK","alphaCutoff":0.6,"pbrMetallicRoughness":{{"baseColorFactor":[0.25,0.5,0.75,1]}}}}],
            "buffers": [{{"byteLength":48,"uri":"{uri}"}}],
            "bufferViews": [{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":12}}],
            "accessors": [
                {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
                {{"bufferView":1,"componentType":5121,"count":3,"type":"VEC4","normalized":true}}
            ]
        }}"#
        );
        let mesh = import_gltf(scene.as_bytes()).unwrap();
        let colors: Vec<_> = mesh.vertices.iter().map(|vertex| vertex.color).collect();
        assert_eq!(colors, [Vec3::X * 0.25, Vec3::Y * 0.5, Vec3::Z * 0.75]);
        assert_eq!(mesh.vertices[0].alpha, [128. / 255., 0.6]);
        assert_eq!(mesh.vertices[1].alpha, [1., 0.6]);
    }

    #[test]
    fn embedded_scene_applies_node_transforms_and_winding() {
        let source = SAMPLE.replace("\"mesh\": 0", "\"mesh\": 0, \"scale\": [-2,1,1], \"translation\": [2,0,0]");
        let mesh = import_gltf(source.as_bytes()).unwrap();
        assert_eq!(mesh.indices.len(), 12);
        assert_eq!(mesh.indices[..3], [0, 2, 1]);
        assert_eq!(mesh.bounds_min, Vec3::new(0., 0., -1.));
        assert_eq!(mesh.bounds_max, Vec3::new(4., 1.55, 0.));
        assert!(mesh.vertices.iter().all(|vertex| vertex.normal.is_normalized()));
    }

    #[test]
    fn small_invertible_node_scales_import() {
        let source = SAMPLE.replace("\"mesh\": 0", "\"mesh\": 0, \"scale\": [0.00001,0.00001,0.00001]");
        let mesh = import_gltf(source.as_bytes()).unwrap();
        assert!(mesh.bounds_max.abs().max_element() < 0.001);
        let singular = SAMPLE.replace("\"mesh\": 0", "\"mesh\": 0, \"scale\": [0,1,1]");
        assert!(import_gltf(singular.as_bytes()).unwrap_err().contains("singular"));
    }

    #[test]
    fn rejects_short_buffer_view_and_external_buffer() {
        let source = SAMPLE.replace("\"byteLength\": 48", "\"byteLength\": 44");
        assert!(import_gltf(source.as_bytes()).is_err());
        let source = SAMPLE.replace("data:application/octet-stream;base64,", "external/");
        assert!(import_gltf(source.as_bytes()).is_err());
    }

    #[test]
    fn external_buffer_can_be_embedded_without_changing_geometry() {
        let uri_line = SAMPLE.lines().find(|line| line.contains("data:")).unwrap();
        let payload = uri_line.split_once("base64,").unwrap().1.trim_end_matches('"');
        let bin = base64::engine::general_purpose::STANDARD.decode(payload).unwrap();
        let source = SAMPLE.replace(uri_line, "      \"uri\": \"geometry.bin\"");
        let embedded = embed_gltf_buffers(source.as_bytes().to_vec(), |uri, length| {
            assert_eq!(uri, "geometry.bin");
            assert_eq!(length, bin.len());
            Ok(bin.clone())
        })
        .unwrap();
        let expected = import_gltf(SAMPLE.as_bytes()).unwrap();
        let actual = import_gltf(&embedded).unwrap();
        assert_eq!(actual.vertices, expected.vertices);
        assert_eq!(actual.indices, expected.indices);
        assert!(embed_gltf_buffers(source.into_bytes(), |_, _| Ok(Vec::new())).is_err());
    }

    #[test]
    fn loads_binary_glb() {
        let uri_line = SAMPLE.lines().find(|line| line.contains("data:")).unwrap();
        let payload = uri_line.split_once("base64,").unwrap().1.trim_end_matches('"');
        let bin = base64::engine::general_purpose::STANDARD.decode(payload).unwrap();
        let mut json = SAMPLE.replace(&format!(",\n{uri_line}"), "").into_bytes();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut source = b"glTF".to_vec();
        source.extend(2u32.to_le_bytes());
        source.extend(((28 + json.len() + bin.len()) as u32).to_le_bytes());
        source.extend((json.len() as u32).to_le_bytes());
        source.extend(b"JSON");
        source.extend(json);
        source.extend((bin.len() as u32).to_le_bytes());
        source.extend(b"BIN\0");
        source.extend(bin);
        assert_eq!(import_gltf(&source).unwrap().indices.len(), 12);
    }
}
