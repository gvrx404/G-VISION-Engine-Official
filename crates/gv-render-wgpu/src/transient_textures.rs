//! Single-sample 2D textures allocated from frame graph lifetime slots.
use gv_render::frame_graph::{CompiledGraph, ResourceDesc, ResourceId};
use wgpu::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureClass {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub usage: TextureUsages,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TexturePoolError {
    #[error("texture class is missing or invalid")]
    InvalidClass,
    #[error("compiled graph contains an invalid slot")]
    InvalidSlot,
    #[error("texture byte size cannot be estimated for this format or extent")]
    UnknownSize,
    #[error("transient textures require an estimated {required} bytes, exceeding budget {budget}")]
    BudgetExceeded { required: u64, budget: u64 },
    #[error("unable to allocate transient texture pool metadata")]
    AllocationFailed,
}

fn validate_class(class: TextureClass) -> Result<(), TexturePoolError> {
    if class.width == 0 || class.height == 0 || class.usage.is_empty() {
        return Err(TexturePoolError::InvalidClass);
    }
    if class.format.block_copy_size(None).is_none() {
        return Err(TexturePoolError::UnknownSize);
    }
    Ok(())
}

pub(crate) fn texture_class_bytes(class: TextureClass) -> Result<u64, TexturePoolError> {
    validate_class(class)?;
    let (bw, bh) = class.format.block_dimensions();
    let block = u64::from(class.format.block_copy_size(None).ok_or(TexturePoolError::UnknownSize)?);
    let width = u64::from(class.width).div_ceil(u64::from(bw));
    let height = u64::from(class.height).div_ceil(u64::from(bh));
    width.checked_mul(height).and_then(|n| n.checked_mul(block)).ok_or(TexturePoolError::UnknownSize)
}

pub(crate) fn texture_bytes(classes: &[TextureClass]) -> Result<u64, TexturePoolError> {
    classes.iter().try_fold(0_u64, |sum, class| {
        sum.checked_add(texture_class_bytes(*class)?).ok_or(TexturePoolError::UnknownSize)
    })
}

#[derive(Default, Clone)]
pub struct TransientTextures {
    device: Option<Device>,
    descriptors: Vec<(ResourceDesc, TextureClass)>,
    textures: Vec<Texture>,
    resource_slots: Vec<Option<usize>>,
}

impl TransientTextures {
    /// Estimate logical texel storage per slot, excluding driver padding and overhead.
    pub fn estimated_bytes(graph: &CompiledGraph, classes: &[TextureClass]) -> Result<u64, TexturePoolError> {
        graph.alias_handoffs().map_err(|_| TexturePoolError::InvalidSlot)?;
        graph.slots.iter().try_fold(0_u64, |sum, desc| {
            let class = *classes.get(desc.class as usize).ok_or(TexturePoolError::InvalidClass)?;
            sum.checked_add(texture_class_bytes(class)?).ok_or(TexturePoolError::UnknownSize)
        })
    }

    /// Reject an over-budget plan before changing the existing pool.
    pub fn prepare_with_budget(
        &mut self,
        device: &Device,
        graph: &CompiledGraph,
        classes: &[TextureClass],
        budget: u64,
    ) -> Result<(), TexturePoolError> {
        let required = Self::estimated_bytes(graph, classes)?;
        if required > budget {
            return Err(TexturePoolError::BudgetExceeded { required, budget });
        }
        self.prepare(device, graph, classes)
    }

    /// A class must describe a texture compatible with every resource using that class.
    pub fn prepare(
        &mut self,
        device: &Device,
        graph: &CompiledGraph,
        classes: &[TextureClass],
    ) -> Result<(), TexturePoolError> {
        // Reject overlapping slot ownership before allocating or changing the pool.
        graph.alias_handoffs().map_err(|_| TexturePoolError::InvalidSlot)?;
        let mut descriptors = Vec::new();
        descriptors.try_reserve_exact(graph.slots.len()).map_err(|_| TexturePoolError::AllocationFailed)?;
        for &desc in &graph.slots {
            let class = *classes.get(desc.class as usize).ok_or(TexturePoolError::InvalidClass)?;
            validate_class(class)?;
            if class.width.max(class.height) > device.limits().max_texture_dimension_2d {
                return Err(TexturePoolError::InvalidClass);
            }
            descriptors.push((desc, class));
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(graph.lifetimes.len()).map_err(|_| TexturePoolError::AllocationFailed)?;
        slots.extend(graph.lifetimes.iter().map(|l| l.as_ref().and_then(|l| l.slot)));
        if slots.iter().flatten().any(|&s| s >= descriptors.len()) {
            return Err(TexturePoolError::InvalidSlot);
        }
        if self.descriptors != descriptors || self.device.as_ref() != Some(device) {
            let same_device = self.device.as_ref() == Some(device);
            let mut textures = Vec::new();
            textures.try_reserve_exact(descriptors.len()).map_err(|_| TexturePoolError::AllocationFailed)?;
            for (slot, (desc, class)) in descriptors.iter().enumerate() {
                let texture = if same_device && self.descriptors.get(slot) == Some(&(*desc, *class)) {
                    if let Some(texture) = self.textures.get(slot) {
                        texture.clone()
                    } else {
                        device.create_texture(&TextureDescriptor {
                            label: Some("frame graph transient texture"),
                            size: Extent3d { width: class.width, height: class.height, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: TextureDimension::D2,
                            format: class.format,
                            usage: class.usage,
                            view_formats: &[],
                        })
                    }
                } else {
                    device.create_texture(&TextureDescriptor {
                        label: Some("frame graph transient texture"),
                        size: Extent3d { width: class.width, height: class.height, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: class.format,
                        usage: class.usage,
                        view_formats: &[],
                    })
                };
                textures.push(texture);
            }
            self.textures = textures;
            self.descriptors = descriptors;
            self.device = Some(device.clone());
        }
        self.resource_slots = slots;
        Ok(())
    }

    pub fn texture(&self, resource: ResourceId) -> Option<&Texture> {
        let slot = self.resource_slots.get(resource.0).copied().flatten()?;
        self.textures.get(slot)
    }

    /// Logical texel storage of currently owned slots, excluding driver overhead.
    pub fn allocated_bytes(&self) -> Result<u64, TexturePoolError> {
        self.descriptors.iter().try_fold(0_u64, |sum, (_, class)| {
            sum.checked_add(texture_class_bytes(*class)?).ok_or(TexturePoolError::UnknownSize)
        })
    }

    pub fn slot_count(&self) -> usize {
        self.textures.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use gv_render::frame_graph::FrameGraph;
    use std::time::Duration;

    #[test]
    fn invalid_texture_classes_are_rejected_during_estimation() {
        let class = TextureClass {
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
        };
        for invalid in [
            TextureClass { width: 0, ..class },
            TextureClass { height: 0, ..class },
            TextureClass { usage: TextureUsages::empty(), ..class },
        ] {
            assert_eq!(texture_bytes(&[invalid]), Err(TexturePoolError::InvalidClass));
        }
    }

    #[test]
    fn texture_estimates_count_blocks_and_aliased_slots() {
        let class = TextureClass {
            width: 5,
            height: 7,
            format: TextureFormat::Bc1RgbaUnorm,
            usage: TextureUsages::TEXTURE_BINDING,
        };
        assert_eq!(texture_bytes(&[class]), Ok(32));
        let mut graph = FrameGraph::default();
        let desc = ResourceDesc { bytes: 1, class: 0 };
        let a = graph.resource(desc, false);
        let b = graph.resource(desc, false);
        graph.pass(&[], &[a]);
        graph.pass(&[a], &[]);
        graph.pass(&[], &[b]);
        let compiled = graph.compile().unwrap();
        assert_eq!(TransientTextures::estimated_bytes(&compiled, &[class]), Ok(32));
        assert_eq!(TransientTextures::estimated_bytes(&compiled, &[]), Err(TexturePoolError::InvalidClass));
    }

    #[test]
    fn rejects_invalid_texture_classes_during_estimation() {
        let class = TextureClass {
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
        };
        for invalid in [
            TextureClass { width: 0, ..class },
            TextureClass { height: 0, ..class },
            TextureClass { usage: TextureUsages::empty(), ..class },
        ] {
            assert_eq!(texture_bytes(&[invalid]), Err(TexturePoolError::InvalidClass));
        }
    }

    #[test]
    fn rejects_overlapping_texture_slot_ownership() {
        let mut graph = FrameGraph::default();
        let desc = ResourceDesc { bytes: 64, class: 0 };
        let a = graph.resource(desc, false);
        let b = graph.resource(desc, false);
        graph.pass(&[], &[a, b]);
        let mut compiled = graph.compile().unwrap();
        let slot = compiled.lifetimes[a.0].as_ref().unwrap().slot;
        compiled.lifetimes[b.0].as_mut().unwrap().slot = slot;
        let class = TextureClass {
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
        };
        assert_eq!(TransientTextures::estimated_bytes(&compiled, &[class]), Err(TexturePoolError::InvalidSlot));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn aliases_disjoint_textures() {
        let gpu = GpuContext::headless().unwrap();
        let mut graph = FrameGraph::default();
        let desc = ResourceDesc { bytes: 64, class: 0 };
        let a = graph.resource(desc, false);
        let b = graph.resource(desc, false);
        graph.pass(&[], &[a]);
        graph.pass(&[a], &[]);
        graph.pass(&[], &[b]);
        graph.pass(&[b], &[]);
        let compiled = graph.compile().unwrap();
        let class = TextureClass {
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        };
        let mut pool = TransientTextures::default();
        pool.prepare(&gpu.device, &compiled, &[class]).unwrap();
        assert_eq!(pool.slot_count(), 1);
        assert!(std::ptr::eq(pool.texture(a).unwrap(), pool.texture(b).unwrap()));
        let read = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 2048,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for (id, color, offset) in
            [(a, Color { r: 1., g: 0., b: 0., a: 1. }, 0), (b, Color { r: 0., g: 0., b: 1., a: 1. }, 1024)]
        {
            let texture = pool.texture(id).unwrap();
            let view = texture.create_view(&Default::default());
            {
                let attachments = [Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(color), store: StoreOp::Store },
                })];
                let _pass = encoder
                    .begin_render_pass(&RenderPassDescriptor { color_attachments: &attachments, ..Default::default() });
            }
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout { offset, bytes_per_row: Some(256), rows_per_image: None },
                },
                Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            );
        }
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).unwrap();
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        assert_eq!(&bytes[..4], &[255, 0, 0, 255]);
        assert_eq!(&bytes[1024..1028], &[0, 0, 255, 255]);
        let retained = pool.texture(a).unwrap().clone();
        assert_eq!(
            pool.prepare_with_budget(&gpu.device, &compiled, &[class], 63),
            Err(TexturePoolError::BudgetExceeded { required: 64, budget: 63 })
        );
        assert_eq!(pool.texture(a).unwrap(), &retained);
        pool.prepare_with_budget(&gpu.device, &compiled, &[class], 64).unwrap();
        assert_eq!(pool.texture(a).unwrap(), &retained);
        let mut changed = FrameGraph::default();
        let first = changed.resource(desc, false);
        let second = changed.resource(ResourceDesc { bytes: 128, class: 1 }, false);
        changed.pass(&[], &[first, second]);
        let larger = TextureClass { width: 8, height: 8, ..class };
        pool.prepare(&gpu.device, &changed.compile().unwrap(), &[class, larger]).unwrap();
        assert_eq!(pool.slot_count(), 2);
        assert_eq!(pool.texture(first).unwrap(), &retained);
    }
}
