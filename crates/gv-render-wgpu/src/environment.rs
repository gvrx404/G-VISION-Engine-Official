//! GPU resources for a baked image-based lighting environment.
use crate::{GpuContext, GpuError};
use gv_render::environment::EnvironmentBake;
use std::sync::OnceLock;
use wgpu::*;

/// Maximum number of cubemap rows converted in one upload operation.
pub const ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK: u32 = 64;

/// Upper bound for temporary half-float upload staging for a cube face chunk.
pub const fn environment_upload_staging_bound_bytes(face_width: u32, face_height: u32) -> u64 {
    let rows =
        if face_height < ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK { face_height } else { ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK };
    (face_width as u64) * (rows as u64) * 8
}

fn cube_texture_bytes(size: u32, levels: u32, layers: u32) -> u64 {
    (0..levels).fold(0u64, |total, level| {
        let side = u64::from((size >> level).max(1));
        total.saturating_add(side.saturating_mul(side).saturating_mul(u64::from(layers)).saturating_mul(8))
    })
}

fn estimated_environment_memory_bytes(bake: Option<&EnvironmentBake>, preserved_local_bytes: u64) -> u64 {
    let (size, levels, brdf_bytes) = bake.map_or((1, 1, 32 * 64 * 8), |bake| {
        (
            bake.config().face_size,
            bake.mips().len() as u32,
            (bake.brdf().len() as u64).saturating_mul(std::mem::size_of::<[f32; 2]>() as u64),
        )
    });
    cube_texture_bytes(size, levels, 6)
        .saturating_add(brdf_bytes)
        .saturating_add(160)
        .saturating_add(preserved_local_bytes)
}

fn write_environment_cube_mip(
    gpu: &GpuContext,
    texture: &Texture,
    mip_level: u32,
    first_layer: u32,
    side: u32,
    pixels: &[[f32; 4]],
) -> Result<(), GpuError> {
    // A fixed row window bounds half-float conversion staging independently of cube size.
    let expected_pixels = usize::try_from(side)
        .ok()
        .and_then(|side| side.checked_mul(side))
        .and_then(|face| face.checked_mul(6))
        .ok_or(GpuError::Frame("environment upload size overflow"))?;
    if pixels.len() != expected_pixels {
        return Err(GpuError::Frame("environment mip does not contain six complete faces"));
    }
    let rows = side.min(ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK) as usize;
    let count = usize::try_from(side)
        .ok()
        .and_then(|side| side.checked_mul(rows))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(GpuError::Frame("environment upload chunk size overflow"))?;
    let mut packed = Vec::new();
    packed.try_reserve_exact(count).map_err(|_| GpuError::Frame("unable to allocate environment upload data"))?;
    let face_pixels = usize::try_from(side)
        .ok()
        .and_then(|side| side.checked_mul(side))
        .ok_or(GpuError::Frame("environment face size overflow"))?;
    for face in 0..6usize {
        for first_row in (0..side).step_by(ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK as usize) {
            let row_count = (side - first_row).min(ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK);
            let first_pixel = face
                .checked_mul(face_pixels)
                .and_then(|offset| offset.checked_add(first_row as usize * side as usize))
                .ok_or(GpuError::Frame("environment upload offset overflow"))?;
            let end_pixel = first_pixel
                .checked_add(row_count as usize * side as usize)
                .ok_or(GpuError::Frame("environment upload range overflow"))?;
            let chunk_pixels = pixels
                .get(first_pixel..end_pixel)
                .ok_or(GpuError::Frame("environment upload chunk exceeds mip data"))?;
            packed.clear();
            packed.extend(chunk_pixels.iter().flatten().map(|&value| half::f16::from_f32(value).to_bits()));
            gpu.queue.write_texture(
                TexelCopyTextureInfo {
                    texture,
                    mip_level,
                    origin: Origin3d { x: 0, y: first_row, z: first_layer + face as u32 },
                    aspect: TextureAspect::All,
                },
                bytemuck::cast_slice(&packed),
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * 8), rows_per_image: Some(row_count) },
                Extent3d { width: side, height: row_count, depth_or_array_layers: 1 },
            );
        }
    }
    Ok(())
}

pub(crate) struct EnvironmentLighting {
    _cube: Texture,
    cube: TextureView,
    brdf: Buffer,
    sampler: Sampler,
    params: Buffer,
    local: LocalProbes,
    cube_bytes: u64,
}

impl EnvironmentLighting {
    pub(crate) fn new(gpu: &GpuContext, bake: Option<&EnvironmentBake>, intensity: f32) -> Result<Self, GpuError> {
        if !intensity.is_finite() || !(0. ..=1000.).contains(&intensity) {
            return Err(GpuError::Frame("invalid environment intensity"));
        }
        let (size, levels, lut_size) =
            bake.map_or((1, 1, 32), |b| (b.config().face_size, b.mips().len() as u32, b.config().brdf_size));
        if size > gpu.device.limits().max_texture_dimension_2d
            || lut_size > gpu.device.limits().max_texture_dimension_2d
        {
            return Err(GpuError::Frame("environment exceeds device limits"));
        }
        let cube = gpu.device.create_texture(&TextureDescriptor {
            label: Some("prefiltered environment"),
            size: Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if let Some(b) = bake {
            for (level, pixels) in b.mips().iter().enumerate() {
                let side = size >> level;
                write_environment_cube_mip(gpu, &cube, level as u32, 0, side, pixels)?;
            }
        }
        static DEFAULT_BRDF: OnceLock<Vec<[f32; 2]>> = OnceLock::new();
        let table = bake.map_or_else(
            || {
                DEFAULT_BRDF
                    .get_or_init(|| gv_render::environment::brdf_table(32, 64).expect("valid BRDF configuration"))
                    .as_slice()
            },
            EnvironmentBake::brdf,
        );
        use wgpu::util::DeviceExt;
        let brdf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GGX BRDF table"),
            contents: bytemuck::cast_slice(table),
            usage: BufferUsages::STORAGE,
        });
        let cube_view = cube
            .create_view(&TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), ..Default::default() });
        let sampler = gpu.device.create_sampler(&SamplerDescriptor {
            label: Some("environment sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("environment lighting parameters"),
            size: 160,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut data = [0f32; 40];
        data[38] = lut_size as f32;
        if let Some(b) = bake {
            for (i, c) in b.diffuse_sh().iter().enumerate() {
                data[i * 4..i * 4 + 3].copy_from_slice(&c.to_array());
            }
            data[36..40].copy_from_slice(&[intensity, (levels - 1) as f32, lut_size as f32, 1.]);
        }
        gpu.queue.write_buffer(&params, 0, bytemuck::cast_slice(&data));
        Ok(Self {
            _cube: cube,
            cube: cube_view,
            brdf,
            sampler,
            params,
            local: LocalProbes::new(gpu, &[])?,
            cube_bytes: cube_texture_bytes(size, levels, 6),
        })
    }

    pub(crate) fn scene_entries(&self) -> [BindGroupEntry<'_>; 6] {
        [
            BindGroupEntry { binding: 11, resource: BindingResource::TextureView(&self.cube) },
            BindGroupEntry { binding: 12, resource: BindingResource::Sampler(&self.sampler) },
            BindGroupEntry { binding: 13, resource: self.brdf.as_entire_binding() },
            BindGroupEntry { binding: 14, resource: self.params.as_entire_binding() },
            BindGroupEntry { binding: 15, resource: BindingResource::TextureView(&self.local.cube) },
            BindGroupEntry { binding: 16, resource: self.local.params.as_entire_binding() },
        ]
    }
}

/// Maximum number of local cubemaps sampled by the forward mesh shader.
pub const MAX_REFLECTION_PROBES: usize = 4;

#[derive(Clone, Copy)]
pub struct ReflectionProbe<'a> {
    pub volume: gv_render::reflection_probes::ReflectionVolume,
    pub bake: &'a EnvironmentBake,
    pub intensity: f32,
}

#[derive(Clone)]
struct LocalProbes {
    _cube: Texture,
    cube: TextureView,
    params: Buffer,
    cube_bytes: u64,
}

impl LocalProbes {
    fn memory_bytes(&self) -> u64 {
        self.cube_bytes.saturating_add(self.params.size())
    }

    fn estimated_memory_bytes(probes: &[ReflectionProbe<'_>]) -> Result<u64, GpuError> {
        let (size, levels) = Self::dimensions(probes)?;
        Ok(cube_texture_bytes(size, levels, 6 * probes.len().max(1) as u32)
            .saturating_add((MAX_REFLECTION_PROBES as u64 * 48 + 4) * std::mem::size_of::<f32>() as u64))
    }

    fn dimensions(probes: &[ReflectionProbe<'_>]) -> Result<(u32, u32), GpuError> {
        if probes.len() > MAX_REFLECTION_PROBES {
            return Err(GpuError::Frame("too many reflection probes"));
        }
        for probe in probes {
            if probe.volume.validate().is_err()
                || !probe.intensity.is_finite()
                || !(0. ..=1000.).contains(&probe.intensity)
            {
                return Err(GpuError::Frame("invalid reflection probe"));
            }
        }
        let size = probes.first().map_or(1, |probe| probe.bake.config().face_size);
        let levels = probes.first().map_or(1, |probe| probe.bake.mips().len() as u32);
        if probes.iter().any(|probe| probe.bake.config().face_size != size || probe.bake.mips().len() as u32 != levels)
        {
            return Err(GpuError::Frame("reflection probe cube sizes must match device limits and each other"));
        }
        Ok((size, levels))
    }

    fn new(gpu: &GpuContext, probes: &[ReflectionProbe<'_>]) -> Result<Self, GpuError> {
        let (size, levels) = Self::dimensions(probes)?;
        if size > gpu.device.limits().max_texture_dimension_2d
            || probes
                .iter()
                .any(|probe| probe.bake.config().face_size != size || probe.bake.mips().len() as u32 != levels)
        {
            return Err(GpuError::Frame("reflection probe cube sizes must match device limits and each other"));
        }
        let cube = gpu.device.create_texture(&TextureDescriptor {
            label: Some("local reflection probes"),
            size: Extent3d { width: size, height: size, depth_or_array_layers: 6 * probes.len().max(1) as u32 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut data = [0f32; MAX_REFLECTION_PROBES * 48 + 4];
        for (index, probe) in probes.iter().enumerate() {
            for (level, pixels) in probe.bake.mips().iter().enumerate() {
                let side = size >> level;
                write_environment_cube_mip(gpu, &cube, level as u32, index as u32 * 6, side, pixels)?;
            }
            let base = index * 48;
            for (i, c) in probe.bake.diffuse_sh().iter().enumerate() {
                data[base + i * 4..base + i * 4 + 3].copy_from_slice(&c.to_array());
            }
            data[base + 36..base + 40].copy_from_slice(&[
                probe.volume.min.x,
                probe.volume.min.y,
                probe.volume.min.z,
                probe.volume.blend_distance,
            ]);
            data[base + 40..base + 44].copy_from_slice(&[
                probe.volume.max.x,
                probe.volume.max.y,
                probe.volume.max.z,
                probe.intensity,
            ]);
            data[base + 44..base + 47].copy_from_slice(&probe.volume.capture.to_array());
        }
        data[MAX_REFLECTION_PROBES * 48..].copy_from_slice(&[probes.len() as f32, (levels - 1) as f32, 0., 0.]);
        let params = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("local reflection probe parameters"),
            size: std::mem::size_of_val(&data) as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&params, 0, bytemuck::cast_slice(&data));
        let view = cube.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::CubeArray),
            ..Default::default()
        });
        Ok(Self {
            _cube: cube,
            cube: view,
            params,
            cube_bytes: cube_texture_bytes(size, levels, 6 * probes.len().max(1) as u32),
        })
    }
}

impl EnvironmentLighting {
    pub(crate) fn estimated_replacement_memory_bytes(&self, bake: Option<&EnvironmentBake>) -> u64 {
        estimated_environment_memory_bytes(bake, self.local.memory_bytes())
    }

    pub(crate) fn memory_bytes(&self) -> u64 {
        self.cube_bytes
            .saturating_add(self.brdf.size())
            .saturating_add(self.params.size())
            .saturating_add(self.local.cube_bytes)
            .saturating_add(self.local.params.size())
    }

    pub(crate) fn local_probe_memory_bytes(&self) -> u64 {
        self.local.memory_bytes()
    }

    pub(crate) fn estimated_probe_replacement_bytes(&self, probes: &[ReflectionProbe<'_>]) -> Result<u64, GpuError> {
        LocalProbes::estimated_memory_bytes(probes)
    }

    pub(crate) fn preserve_probes_from(&mut self, other: &Self) {
        self.local = other.local.clone();
    }
    pub(crate) fn set_probes(&mut self, gpu: &GpuContext, probes: &[ReflectionProbe<'_>]) -> Result<(), GpuError> {
        self.local = LocalProbes::new(gpu, probes)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_environment_replacement_estimate_counts_global_and_local_payloads() {
        let local_bytes = 6 * 8 + 784;
        assert_eq!(estimated_environment_memory_bytes(None, local_bytes), 6 * 8 + 32 * 64 * 8 + 160 + local_bytes);
    }
}
