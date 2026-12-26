//! Indexed material records and a texture array for bindless-style access.
use wgpu::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMaterial {
    pub base_color: [f32; 4],
    /// Metallic multiplier, roughness multiplier, emissive strength and reserved.
    pub factors: [f32; 4],
    pub texture_layer: u32,
    /// Word 0 contains PBR map flags. Words 1 and 2 are reserved.
    pub padding: [u32; 3],
}

#[derive(Debug, Clone, Copy)]
pub enum PbrMap {
    MetallicRoughness = 0,
    Normal = 1,
    Emissive = 2,
    Occlusion = 3,
}

impl PbrMap {
    /// Return the packed material-record bit assigned to this map.
    pub const fn flag(self) -> u32 {
        1u32 << self as u32
    }
}

pub const MAP_METALLIC_ROUGHNESS: u32 = PbrMap::MetallicRoughness.flag();
pub const MAP_NORMAL: u32 = PbrMap::Normal.flag();
pub const MAP_EMISSIVE: u32 = PbrMap::Emissive.flag();
pub const MAP_OCCLUSION: u32 = PbrMap::Occlusion.flag();
/// All recognized optional PBR map flags in [`GpuMaterial::padding`].
pub const PBR_MAP_FLAGS_MASK: u32 = MAP_METALLIC_ROUGHNESS | MAP_NORMAL | MAP_EMISSIVE | MAP_OCCLUSION;

impl GpuMaterial {
    /// Construct a material parameter record with no optional PBR maps enabled.
    pub const fn new(base_color: [f32; 4], factors: [f32; 4], texture_layer: u32) -> Self {
        Self { base_color, factors, texture_layer, padding: [0; 3] }
    }

    /// Enable or disable one optional PBR texture map for this record.
    pub fn set_map_enabled(&mut self, map: PbrMap, enabled: bool) {
        let flag = map.flag();
        if enabled {
            self.padding[0] |= flag;
        } else {
            self.padding[0] &= !flag;
        }
    }

    /// Return whether this material record requests the selected PBR map.
    pub const fn map_enabled(&self, map: PbrMap) -> bool {
        self.padding[0] & map.flag() != 0
    }

    /// Builder form of [`GpuMaterial::set_map_enabled`].
    pub fn with_map_enabled(mut self, map: PbrMap, enabled: bool) -> Self {
        self.set_map_enabled(map, enabled);
        self
    }
}

struct MapArray {
    texture: Texture,
    view: TextureView,
}

impl Default for GpuMaterial {
    fn default() -> Self {
        Self::new([1.; 4], [1., 1., 1., 0.], 0)
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MaterialTableError {
    #[error("invalid dimensions or capacity")]
    InvalidSize,
    #[error("invalid material or texture layer")]
    InvalidMaterial,
    #[error("invalid texture data length")]
    InvalidPixels,
}

pub struct MaterialTable {
    records: Buffer,
    texture: Texture,
    view: TextureView,
    sampler: Sampler,
    capacity: u32,
    size: [u32; 2],
    layers: u32,
    levels: u32,
    maps: Option<[MapArray; 4]>,
}

/// Reusable pipelines for generating color-array mip levels.
pub struct MaterialMipGenerator(crate::mips::MipmapGenerator);

impl MaterialMipGenerator {
    pub fn new(gpu: &crate::GpuContext) -> Result<Self, crate::GpuError> {
        Ok(Self(crate::mips::MipmapGenerator::new(gpu)?))
    }
}

impl MaterialTable {
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Estimated GPU payload bytes for the record buffer and material arrays.
    /// Driver metadata, row alignment and implementation-specific mip padding are excluded.
    pub fn estimated_gpu_storage_bytes(&self) -> u64 {
        let mip_texels = (0..self.levels).fold(0u64, |total, level| {
            let width = u64::from((self.size[0] >> level).max(1));
            let height = u64::from((self.size[1] >> level).max(1));
            total.saturating_add(width.saturating_mul(height).saturating_mul(u64::from(self.layers)))
        });
        let array_count = if self.maps.is_some() { 5 } else { 1 };
        self.records.size().saturating_add(mip_texels.saturating_mul(4).saturating_mul(array_count))
    }

    pub fn new(
        device: &Device,
        capacity: u32,
        width: u32,
        height: u32,
        layers: u32,
    ) -> Result<Self, MaterialTableError> {
        let limits = device.limits();
        let bytes = u64::from(capacity) * std::mem::size_of::<GpuMaterial>() as u64;
        if capacity == 0
            || width == 0
            || height == 0
            || layers == 0
            || width.max(height) > limits.max_texture_dimension_2d
            || layers > limits.max_texture_array_layers
            || bytes > limits.max_storage_buffer_binding_size
            || bytes > limits.max_buffer_size
            || width.checked_mul(4).is_none()
        {
            return Err(MaterialTableError::InvalidSize);
        }
        let records = device.create_buffer(&BufferDescriptor {
            label: Some("material records"),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let levels = u32::BITS - width.max(height).leading_zeros();
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("material color array"),
            size: Extent3d { width, height, depth_or_array_layers: layers },
            mip_level_count: levels,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("material sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        Ok(Self { records, texture, view, sampler, capacity, size: [width, height], layers, levels, maps: None })
    }

    /// Allocate optional PBR arrays with the same dimensions and layers as the color array.
    pub fn enable_pbr_maps(&mut self, device: &Device) {
        if self.maps.is_some() {
            return;
        }
        self.maps = Some(std::array::from_fn(|index| {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("indexed PBR map"),
                size: Extent3d { width: self.size[0], height: self.size[1], depth_or_array_layers: self.layers },
                mip_level_count: self.levels,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: if index == PbrMap::Emissive as usize {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                },
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = texture.create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2Array),
                ..Default::default()
            });
            MapArray { texture, view }
        }));
    }

    pub fn has_pbr_maps(&self) -> bool {
        self.maps.is_some()
    }

    /// Generate the mip chain for a map uploaded before attaching the table to a renderer.
    pub fn generate_pbr_mips(
        &self,
        gpu: &crate::GpuContext,
        generator: &MaterialMipGenerator,
        map: PbrMap,
        layer: u32,
    ) -> Result<(), crate::GpuError> {
        self.generate_map_mips(gpu, &generator.0, map, layer)
    }

    pub fn upload_pbr_map(
        &self,
        queue: &Queue,
        map: PbrMap,
        layer: u32,
        rgba: &[u8],
    ) -> Result<(), MaterialTableError> {
        let maps = self.maps.as_ref().ok_or(MaterialTableError::InvalidMaterial)?;
        if layer >= self.layers {
            return Err(MaterialTableError::InvalidMaterial);
        }
        let [width, height] = self.size;
        if rgba.len() as u64 != u64::from(width) * u64::from(height) * 4 {
            return Err(MaterialTableError::InvalidPixels);
        }
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &maps[map as usize].texture,
                mip_level: 0,
                origin: Origin3d { x: 0, y: 0, z: layer },
                aspect: TextureAspect::All,
            },
            rgba,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );
        Ok(())
    }

    pub(crate) fn generate_map_mips(
        &self,
        gpu: &crate::GpuContext,
        generator: &crate::mips::MipmapGenerator,
        map: PbrMap,
        layer: u32,
    ) -> Result<(), crate::GpuError> {
        let maps = self.maps.as_ref().ok_or(crate::GpuError::Frame("indexed PBR maps disabled"))?;
        if layer >= self.layers {
            return Err(crate::GpuError::Frame("invalid material layer"));
        }
        generator.generate_layer(gpu, &maps[map as usize].texture, self.levels, matches!(map, PbrMap::Emissive), layer);
        Ok(())
    }

    /// Generate the lower mip levels for one uploaded color layer.
    pub fn generate_mips(
        &self,
        gpu: &crate::GpuContext,
        generator: &MaterialMipGenerator,
        layer: u32,
    ) -> Result<(), crate::GpuError> {
        self.generate_mips_with(gpu, &generator.0, layer)
    }

    pub(crate) fn generate_mips_with(
        &self,
        gpu: &crate::GpuContext,
        generator: &crate::mips::MipmapGenerator,
        layer: u32,
    ) -> Result<(), crate::GpuError> {
        if layer >= self.layers {
            return Err(crate::GpuError::Frame("invalid material layer"));
        }
        if self.levels > 1 {
            generator.generate_layer(gpu, &self.texture, self.levels, true, layer);
        }
        Ok(())
    }

    pub fn upload_records(&self, queue: &Queue, records: &[GpuMaterial]) -> Result<(), MaterialTableError> {
        if records.len() > self.capacity as usize
            || records.iter().any(|m| {
                m.texture_layer >= self.layers
                    || m.padding[0] & !PBR_MAP_FLAGS_MASK != 0
                    || m.padding[1..] != [0, 0]
                    || (m.padding[0] != 0 && self.maps.is_none())
                    || !m.base_color.iter().chain(&m.factors).all(|v| v.is_finite())
                    || !(0.0..=1.0).contains(&m.factors[0])
                    || !(0.0..=1.0).contains(&m.factors[1])
                    || m.factors[2] < 0.
            })
        {
            return Err(MaterialTableError::InvalidMaterial);
        }
        if !records.is_empty() {
            queue.write_buffer(&self.records, 0, bytemuck::cast_slice(records));
        }
        Ok(())
    }

    pub fn upload_layer(&self, queue: &Queue, layer: u32, rgba: &[u8]) -> Result<(), MaterialTableError> {
        if layer >= self.layers {
            return Err(MaterialTableError::InvalidMaterial);
        }
        let [width, height] = self.size;
        let expected = u64::from(width) * u64::from(height) * 4;
        if rgba.len() as u64 != expected {
            return Err(MaterialTableError::InvalidPixels);
        }
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d { x: 0, y: 0, z: layer },
                aspect: TextureAspect::All,
            },
            rgba,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );
        Ok(())
    }

    /// Bindings 0, 1 and 2 are the record buffer, color array and sampler.
    pub fn bind(&self, device: &Device, layout: &BindGroupLayout) -> BindGroup {
        self.bind_with_maps(device, layout, false)
    }

    pub(crate) fn bind_with_maps(&self, device: &Device, layout: &BindGroupLayout, include_maps: bool) -> BindGroup {
        let mut entries = vec![
            BindGroupEntry { binding: 0, resource: self.records.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&self.view) },
            BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&self.sampler) },
        ];
        if include_maps {
            if let Some(maps) = &self.maps {
                for (index, map) in maps.iter().enumerate() {
                    entries.push(BindGroupEntry {
                        binding: 3 + index as u32,
                        resource: BindingResource::TextureView(&map.view),
                    });
                }
            }
        }
        device.create_bind_group(&BindGroupDescriptor { label: Some("material table"), layout, entries: &entries })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_layout_matches_shader() {
        assert_eq!(std::mem::size_of::<GpuMaterial>(), 48);
        assert_eq!(std::mem::offset_of!(GpuMaterial, factors), 16);
        assert_eq!(std::mem::offset_of!(GpuMaterial, texture_layer), 32);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn rejects_invalid_uploads() {
        let gpu = crate::GpuContext::headless().unwrap();
        assert!(MaterialTable::new(&gpu.device, 0, 1, 1, 1).is_err());
        let table = MaterialTable::new(&gpu.device, 1, 1, 1, 1).unwrap();
        let mut record = GpuMaterial { base_color: [1.; 4], factors: [0.; 4], texture_layer: 0, padding: [0; 3] };
        record.base_color[0] = f32::NAN;
        assert_eq!(table.upload_records(&gpu.queue, &[record]), Err(MaterialTableError::InvalidMaterial));
        record.base_color[0] = 1.;
        record.texture_layer = 1;
        assert_eq!(table.upload_records(&gpu.queue, &[record]), Err(MaterialTableError::InvalidMaterial));
        assert_eq!(table.upload_layer(&gpu.queue, 0, &[0]), Err(MaterialTableError::InvalidPixels));
    }
}
