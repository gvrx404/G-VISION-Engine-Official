//! GPU page request counters with nonblocking CPU readback.
use crate::{virtual_texture::VirtualTexture, GpuContext, GpuError};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use wgpu::*;

pub const VIRTUAL_FEEDBACK_WGSL: &str = include_str!("virtual_feedback.wgsl");

pub struct VirtualFeedback {
    counters: Buffer,
    staging: Buffer,
    pub layout: BindGroupLayout,
    pub binding: BindGroup,
    entries: u64,
    texture_identity: Buffer,
    encoded: bool,
    receiver: Option<Receiver<Result<(), BufferAsyncError>>>,
}

impl VirtualFeedback {
    pub(crate) fn memory_bytes(&self) -> u64 {
        self.counters.size().saturating_add(self.staging.size())
    }

    pub(crate) fn counter_entry(&self) -> BindGroupEntry<'_> {
        BindGroupEntry { binding: 4, resource: self.counters.as_entire_binding() }
    }
    pub fn new(gpu: &GpuContext, texture: &VirtualTexture) -> Result<Self, GpuError> {
        let entries = texture.page_cache().entry_count();
        let size = entries.checked_mul(4).ok_or(GpuError::Frame("feedback size overflow"))?;
        if size > gpu.device.limits().max_storage_buffer_binding_size {
            return Err(GpuError::Frame("feedback buffer exceeds device limit"));
        }
        let counters = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("virtual page feedback"),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("virtual feedback readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = gpu.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("virtual feedback layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let binding = gpu.device.create_bind_group(&BindGroupDescriptor {
            label: Some("virtual feedback"),
            layout: &layout,
            entries: &[BindGroupEntry { binding: 0, resource: counters.as_entire_binding() }],
        });
        Ok(Self {
            counters,
            staging,
            layout,
            binding,
            entries,
            texture_identity: texture.feedback_identity().clone(),
            encoded: false,
            receiver: None,
        })
    }

    /// Encode before the pass that records requests.
    pub fn clear(&self, encoder: &mut CommandEncoder) {
        encoder.clear_buffer(&self.counters, 0, None);
    }

    /// Encode after the recording pass. Returns false while readback is busy.
    pub fn capture(&mut self, encoder: &mut CommandEncoder) -> bool {
        if self.encoded || self.receiver.is_some() {
            return false;
        }
        encoder.copy_buffer_to_buffer(&self.counters, 0, &self.staging, 0, self.entries * 4);
        self.encoded = true;
        true
    }

    /// Call after submitting the encoder containing `capture`.
    pub fn map(&mut self) -> bool {
        if !self.encoded {
            return false;
        }
        let (tx, rx) = mpsc::channel();
        self.staging.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.encoded = false;
        self.receiver = Some(rx);
        true
    }

    /// Apply completed counters to the texture's current frame. Polls without waiting.
    pub fn poll(&mut self, gpu: &GpuContext, texture: &mut VirtualTexture) -> Result<bool, GpuError> {
        if texture.feedback_identity() != &self.texture_identity {
            return Err(GpuError::Frame("feedback belongs to another virtual texture"));
        }
        let Some(rx) = &self.receiver else { return Ok(false) };
        let _ = gpu.device.poll(PollType::Poll);
        match rx.try_recv() {
            Err(TryRecvError::Empty) => return Ok(false),
            Err(TryRecvError::Disconnected) | Ok(Err(_)) => {
                self.receiver = None;
                self.staging.unmap();
                return Err(GpuError::Frame("feedback readback failed"));
            }
            Ok(Ok(())) => {}
        }
        self.receiver = None;
        {
            let bytes =
                self.staging.slice(..).get_mapped_range().map_err(|_| GpuError::Frame("feedback mapping failed"))?;
            for (i, &count) in bytemuck::cast_slice::<u8, u32>(&bytes).iter().enumerate() {
                if count != 0 {
                    if let Some(page) = texture.page_cache().page_at(i as u64) {
                        texture.feedback(page, count);
                    }
                }
            }
        }
        self.staging.unmap();
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_texture::VIRTUAL_TEXTURE_WGSL;
    use gv_terrain::virtual_texture::Page;
    use std::time::Duration;

    #[test]
    #[ignore = "requires a GPU adapter with fragment writable storage"]
    fn fragment_feedback_is_read_back() {
        let gpu = GpuContext::headless().unwrap();
        let mut texture = VirtualTexture::new(&gpu, 2, 2, 1, &[255, 0, 0, 255]).unwrap();
        let mut feedback = VirtualFeedback::new(&gpu, &texture).unwrap();
        let mut other = VirtualTexture::new(&gpu, 2, 2, 1, &[255, 0, 0, 255]).unwrap();
        assert!(feedback.poll(&gpu, &mut other).is_err());
        let source = format!(
            "{VIRTUAL_TEXTURE_WGSL}\n{VIRTUAL_FEEDBACK_WGSL}\n{}",
            r#"
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let p = array<vec2f, 3>(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
                return vec4f(p[i], 0., 1.);
            }
            @fragment fn fs() -> @location(0) vec4f {
                let uv = vec2f(0.3, 0.6);
                record_virtual_page(uv, 0u);
                return sample_virtual_page(uv, 0u);
            }
        "#
        );
        let shader = gpu.shader("fragment feedback test", &source).unwrap();
        let layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&texture.layout), Some(&feedback.layout)],
            immediate_size: 0,
        });
        let pipeline = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState::from(TextureFormat::Rgba8Unorm))],
            }),
            multiview_mask: None,
            cache: None,
        });
        let target = gpu.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        texture.begin_frame();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        feedback.clear(&mut encoder);
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &texture.binding, &[]);
            pass.set_bind_group(1, &feedback.binding, &[]);
            pass.draw(0..3, 0..1);
        }
        assert!(feedback.capture(&mut encoder));
        gpu.queue.submit([encoder.finish()]);
        assert!(feedback.map());
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) }).unwrap();
        assert!(feedback.poll(&gpu, &mut texture).unwrap());
        assert_eq!(texture.reserve(1), vec![Page { mip: 0, x: 1, y: 2 }]);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn gpu_feedback_requests_the_sampled_page() {
        let gpu = GpuContext::headless().unwrap();
        let mut texture = VirtualTexture::new(&gpu, 2, 2, 1, &[255, 0, 0, 255]).unwrap();
        let mut feedback = VirtualFeedback::new(&gpu, &texture).unwrap();
        let source = format!(
            "{VIRTUAL_TEXTURE_WGSL}\n{VIRTUAL_FEEDBACK_WGSL}\n{}",
            r#"
            @compute @workgroup_size(32) fn main() {
                record_virtual_grad(vec2f(0.3, 0.6), vec2f(0.35355339, 0.), vec2f(0., 0.1));
            }
        "#
        );
        let shader = gpu.shader("virtual feedback test", &source).unwrap();
        let layout = gpu.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&texture.layout), Some(&feedback.layout)],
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
        texture.begin_frame();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        feedback.clear(&mut encoder);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &texture.binding, &[]);
            pass.set_bind_group(1, &feedback.binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        assert!(feedback.capture(&mut encoder));
        assert!(!feedback.capture(&mut encoder));
        gpu.queue.submit([encoder.finish()]);
        assert!(feedback.map());
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) }).unwrap();
        assert!(feedback.poll(&gpu, &mut texture).unwrap());
        let pages = texture.reserve(2);
        assert_eq!(pages.len(), 2);
        assert!(pages.contains(&Page { mip: 0, x: 1, y: 2 }));
        assert!(pages.contains(&Page { mip: 1, x: 0, y: 1 }));
    }
}
