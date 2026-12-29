//! GPU physical page array and dense virtual page table.
use crate::{GpuContext, GpuError};
use gv_terrain::virtual_texture::{Page, PageCache};
use wgpu::*;

pub const VIRTUAL_TEXTURE_WGSL: &str = include_str!("virtual_texture.wgsl");

fn merge_ranges(mut ranges: Vec<std::ops::Range<usize>>) -> Vec<std::ops::Range<usize>> {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut merged: Vec<std::ops::Range<usize>> = Vec::new();
    for range in ranges {
        if let Some(last) = merged.last_mut().filter(|last| range.start <= last.end) {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }
    merged
}

pub struct VirtualTexture {
    cache: PageCache,
    texture: Texture,
    table: Buffer,
    entries: Vec<[u32; 4]>,
    pub layout: BindGroupLayout,
    pub binding: BindGroup,
    page_size: u32,
    view: TextureView,
    sampler: Sampler,
    config: Buffer,
}

impl VirtualTexture {
    pub fn stats(&self) -> gv_terrain::virtual_texture::PageCacheStats {
        self.cache.stats()
    }

    pub(crate) fn memory_bytes(&self) -> u64 {
        let capacity = u64::from(self.cache.stats().capacity);
        let pages = u64::from(self.page_size)
            .saturating_mul(u64::from(self.page_size))
            .saturating_mul(capacity)
            .saturating_mul(4);
        pages.saturating_add(self.table.size()).saturating_add(self.config.size())
    }

    /// Retained CPU mirror used to update the dense GPU page table.
    pub(crate) fn cpu_memory_bytes(&self) -> usize {
        self.entries
            .capacity()
            .saturating_mul(std::mem::size_of::<[u32; 4]>())
            .saturating_add(self.cache.retained_cpu_bytes())
    }
    pub(crate) fn page_cache(&self) -> &PageCache {
        &self.cache
    }

    pub(crate) fn feedback_identity(&self) -> &Buffer {
        &self.table
    }
}

impl VirtualTexture {
    /// RGBA8 pages. The root page must contain page_size squared texels.
    pub fn new(gpu: &GpuContext, max_mip: u8, capacity: u32, page_size: u32, root: &[u8]) -> Result<Self, GpuError> {
        Self::new_with_gutter(gpu, max_mip, capacity, page_size, 0, root)
    }

    /// Create pages with a border. Root and subsequent uploads include the gutter.
    pub fn new_with_gutter(
        gpu: &GpuContext,
        max_mip: u8,
        capacity: u32,
        page_size: u32,
        gutter: u32,
        root: &[u8],
    ) -> Result<Self, GpuError> {
        let physical_size = gutter
            .checked_mul(2)
            .and_then(|g| page_size.checked_add(g))
            .ok_or(GpuError::Frame("virtual page size overflow"))?;
        if max_mip > 8
            || capacity == 0
            || capacity > gpu.device.limits().max_texture_array_layers
            || page_size == 0
            || physical_size > gpu.device.limits().max_texture_dimension_2d
            || u64::from(physical_size).checked_mul(u64::from(physical_size)).and_then(|n| n.checked_mul(4))
                != Some(root.len() as u64)
        {
            return Err(GpuError::Frame("invalid virtual texture configuration"));
        }
        let cache = PageCache::new(max_mip, capacity).ok_or(GpuError::Frame("invalid page cache"))?;
        let entries = cache.table(100_000).ok_or(GpuError::Frame("page table too large"))?;
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("virtual texture physical pages"),
            size: Extent3d { width: physical_size, height: physical_size, depth_or_array_layers: capacity },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        use wgpu::util::DeviceExt;
        let table = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("virtual page table"),
            contents: bytemuck::cast_slice(&entries),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        let config = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("virtual texture config"),
            contents: bytemuck::cast_slice(&[u32::from(max_mip), page_size, gutter, 0]),
            usage: BufferUsages::UNIFORM,
        });
        let sampler = gpu.device.create_sampler(&SamplerDescriptor {
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let visibility = ShaderStages::FRAGMENT | ShaderStages::COMPUTE;
        let layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("virtual texture layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("virtual texture"),
            layout: &layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&sampler) },
                BindGroupEntry { binding: 2, resource: table.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: config.as_entire_binding() },
            ],
        });
        Self::upload(gpu, &texture, physical_size, 0, root);
        Ok(Self { cache, texture, table, entries, layout, binding, page_size: physical_size, view, sampler, config })
    }
    /// Bind this page table to a shader layout with the same four bindings.
    pub(crate) fn bind_at(
        &self,
        device: &Device,
        layout: &BindGroupLayout,
        feedback: Option<&crate::virtual_feedback::VirtualFeedback>,
    ) -> BindGroup {
        let mut entries = vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&self.view) },
            BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.sampler) },
            BindGroupEntry { binding: 2, resource: self.table.as_entire_binding() },
            BindGroupEntry { binding: 3, resource: self.config.as_entire_binding() },
        ];
        if let Some(feedback) = feedback {
            entries.push(feedback.counter_entry());
        }
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("forward virtual texture"),
            layout,
            entries: &entries,
        })
    }
    fn upload(gpu: &GpuContext, texture: &Texture, size: u32, slot: u32, data: &[u8]) {
        gpu.queue.write_texture(
            TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d { x: 0, y: 0, z: slot },
                aspect: TextureAspect::All,
            },
            data,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 4), rows_per_image: Some(size) },
            Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
    }
    pub fn begin_frame(&mut self) {
        self.cache.begin_frame();
    }
    pub fn feedback(&mut self, page: Page, count: u32) -> bool {
        self.cache.feedback(page, count)
    }
    pub fn reserve(&mut self, budget: usize) -> Vec<Page> {
        self.cache.reserve(budget)
    }
    pub fn finish(&mut self, gpu: &GpuContext, page: Page, data: Option<&[u8]>) -> Result<bool, GpuError> {
        if data.is_some_and(|d| d.len() as u64 != u64::from(self.page_size) * u64::from(self.page_size) * 4) {
            return Err(GpuError::Frame("invalid virtual page size"));
        }
        let Some((mapping, evicted)) = self.cache.complete(page, data.is_some()) else {
            return Ok(false);
        };
        Self::upload(gpu, &self.texture, self.page_size, mapping.slot, data.unwrap());
        let mut ranges = Vec::new();
        for changed in evicted.into_iter().chain(std::iter::once(page)) {
            ranges.extend(
                self.cache.refresh_table(changed, &mut self.entries).ok_or(GpuError::Frame("invalid page table"))?,
            );
        }
        for range in merge_ranges(ranges) {
            gpu.queue.write_buffer(&self.table, (range.start * 16) as u64, bytemuck::cast_slice(&self.entries[range]));
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn merges_overlapping_and_adjacent_uploads() {
        assert_eq!(merge_ranges(vec![8..10, 2..5, 4..8, 13..14]), vec![2..10, 13..14]);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn gpu_samples_resident_and_fallback_pages() {
        let gpu = GpuContext::headless().unwrap();
        let red = [255, 0, 0, 255].repeat(9);
        let green = [0, 255, 0, 255].repeat(9);
        let mut blue = red.clone();
        blue[16..20].copy_from_slice(&[0, 0, 255, 255]);
        let mut vt = VirtualTexture::new_with_gutter(&gpu, 2, 2, 1, 1, &red).unwrap();
        let page = Page { mip: 0, x: 0, y: 0 };
        vt.begin_frame();
        vt.feedback(page, 10);
        assert_eq!(vt.reserve(1), vec![page]);
        assert!(vt.finish(&gpu, page, Some(&[0, 255])).is_err());
        assert_eq!(vt.stats().pending, 1);
        assert!(vt.finish(&gpu, page, Some(&green)).unwrap());
        let replacement = Page { mip: 0, x: 1, y: 1 };
        vt.begin_frame();
        vt.feedback(replacement, 10);
        assert_eq!(vt.reserve(1), vec![replacement]);
        assert!(vt.finish(&gpu, replacement, Some(&blue)).unwrap());
        let source = format!(
            "{VIRTUAL_TEXTURE_WGSL}\n{}",
            r#"
            @group(1) @binding(0) var<storage, read_write> result: array<vec4f>;
            @compute @workgroup_size(1) fn main() {
                result[0] = sample_virtual_page(vec2f(0.1, 0.1), 0u);
                result[1] = sample_virtual_page(vec2f(0.375, 0.375), 0u);
                result[2] = sample_virtual_lod(vec2f(0.375, 0.375), 0.5);
                result[3] = sample_virtual_grad(vec2f(0.375, 0.375), vec2f(0.35355339, 0.), vec2f(0., 0.1));
            }
        "#
        );
        let shader = gpu.shader("virtual texture test", &source).unwrap();
        let out_layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&vt.layout), Some(&out_layout)],
            immediate_size: 0,
        });
        let pipeline = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &out_layout,
            entries: &[BindGroupEntry { binding: 0, resource: output.as_entire_binding() }],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &vt.binding, &[]);
            pass.set_bind_group(1, &binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, 64);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(30)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let values = bytemuck::cast_slice::<u8, f32>(&bytes);
        assert_eq!(&values[..4], &[1., 0., 0., 1.]);
        assert_eq!(&values[4..8], &[0., 0., 1., 1.]);
        assert_eq!(&values[8..12], &[0.5, 0., 0.5, 1.]);
        for (actual, expected) in values[12..].iter().zip([0.5, 0., 0.5, 1.]) {
            assert!((actual - expected).abs() < 0.0001);
        }
    }
}
