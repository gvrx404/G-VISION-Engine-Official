//! GPU depth atlas with isolated tile clears.
use crate::{GpuContext, GpuError};
use gv_render::shadow_atlas::ShadowTile;
use wgpu::*;

/// WGSL helpers for sampling a rendered local shadow tile.
pub const LOCAL_SHADOW_SAMPLING: &str = include_str!("local_shadow_sampling.wgsl");

pub struct LocalShadowAtlas {
    _texture: Texture,
    view: TextureView,
    clear: RenderPipeline,
    size: u32,
}

impl LocalShadowAtlas {
    pub fn new(gpu: &GpuContext, size: u32) -> Result<Self, GpuError> {
        if !size.is_power_of_two() || size > gpu.device.limits().max_texture_dimension_2d {
            return Err(GpuError::Frame("invalid shadow atlas size"));
        }
        let texture = gpu.device.create_texture(&TextureDescriptor {
            label: Some("local shadow atlas"),
            size: Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("shadow tile clear"),
            source: ShaderSource::Wgsl(
                r#"
                @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    let p = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
                    return vec4f(p[i], 1., 1.);
                }
            "#
                .into(),
            ),
        });
        let clear = gpu.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("shadow tile clear"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            multisample: Default::default(),
            fragment: None,
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self { _texture: texture, view, clear, size })
    }

    pub fn view(&self) -> &TextureView {
        &self.view
    }

    /// Logical Depth32Float texel storage, excluding backend allocation overhead.
    pub fn allocated_bytes(&self) -> u64 {
        u64::from(self.size) * u64::from(self.size) * 4
    }

    /// Clear the tile including its guard, then restrict drawing to its interior.
    pub fn begin_tile<'a>(
        &'a self,
        encoder: &'a mut CommandEncoder,
        tile: ShadowTile,
    ) -> Result<RenderPass<'a>, GpuError> {
        if tile.size == 0
            || tile.guard.checked_mul(2).is_none_or(|g| g >= tile.size)
            || tile.x.checked_add(tile.size).is_none_or(|x| x > self.size)
            || tile.y.checked_add(tile.size).is_none_or(|y| y > self.size)
        {
            return Err(GpuError::Frame("invalid shadow atlas tile"));
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("local shadow tile"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &self.view,
                depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_viewport(tile.x as f32, tile.y as f32, tile.size as f32, tile.size as f32, 0., 1.);
        pass.set_scissor_rect(tile.x, tile.y, tile.size, tile.size);
        pass.set_pipeline(&self.clear);
        pass.draw(0..3, 0..1);
        let [x, y, width, height] = tile.interior();
        pass.set_viewport(x as f32, y as f32, width as f32, height as f32, 0., 1.);
        pass.set_scissor_rect(x, y, width, height);
        Ok(pass)
    }
}
