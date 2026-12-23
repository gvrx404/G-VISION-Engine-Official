//! Cached screen-space geometry for the sample games. Uses only egui's font atlas.
use super::{Game, Mode};
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Vec2};
use wgpu::*;

const MINT: Color32 = Color32::from_rgb(92, 252, 209);
const INK: Color32 = Color32::from_rgb(9, 24, 30);
const MUTED: Color32 = Color32::from_rgb(190, 210, 219);
const WHITE: Color32 = Color32::WHITE;

#[derive(Clone, Copy, PartialEq, Default)]
pub struct Feedback {
    pub hit: bool,
    pub shot: bool,
    pub gate: Option<(i16, i16)>,
}
type CacheKey = (u32, u32, u32, u32, u32, bool, Mode, Feedback);
pub struct Hud {
    context: egui::Context,
    pipeline: RenderPipeline,
    atlas: Option<(Texture, BindGroup)>,
    vertices: Buffer,
    count: u32,
    key: Option<CacheKey>,
}

fn paint(ctx: &egui::Context, size: Vec2, mode: Mode, game: &Game, active: bool, flash: Feedback) {
    let painter = ctx.layer_painter(egui::LayerId::background());
    let w = size.x;
    let h = size.y;
    let rect = |x, y, width, height, color| {
        painter.rect_filled(Rect::from_min_size(pos2(x, y), vec2(width, height)), 0., color);
    };
    let text = |p: Pos2, align: Align2, label: &str, px: f32, color: Color32| {
        painter.text(p, align, label, FontId::proportional(px), color);
    };
    let mono = |p: Pos2, align: Align2, label: &str, px: f32, color: Color32| {
        painter.text(p, align, label, FontId::monospace(px), color);
    };
    let (name, goal, controls) = match mode {
        Mode::Range => ("SWITCHYARD", "Clear six targets in 45 seconds", "WASD  MOVE    SPACE  JUMP    LMB  FIRE"),
        Mode::Basin => ("BASIN", "Outlast the pack inside the cyan ring", "WASD  MOVE    SPACE  BUILD    LMB  FIRE"),
        Mode::Ridge => {
            ("NORTH RIDGE", "Reach all four gold gates before time runs out", "WASD  MOVE    HOLD LMB  SPRINT")
        }
    };
    let (elapsed, _, _) = game.status();
    let t = 45 - elapsed;
    let dark = Color32::from_black_alpha(185);
    let pad = 32.;
    if !active {
        let mut gradient = egui::Mesh::default();
        for (p, a) in [(pos2(0., 0.), 0), (pos2(w, 0.), 0), (pos2(w, h), 156), (pos2(0., h), 156)] {
            gradient.colored_vertex(p, Color32::from_rgba_unmultiplied(3, 12, 21, a));
        }
        gradient.add_triangle(0, 1, 2);
        gradient.add_triangle(0, 2, 3);
        painter.add(gradient);
        rect(0., h - 222., w, 222., Color32::from_rgba_unmultiplied(5, 15, 22, 195));
        rect(pad, h - 222., 55., 3., MINT);
        let headline = if game.finished() {
            if game.won() {
                "COMPLETE"
            } else {
                "ROUND OVER"
            }
        } else {
            name
        };
        text(pos2(pad, h - 204.), Align2::LEFT_TOP, headline, 48., WHITE);
        let subtitle = if game.finished() { game.stats() } else { goal.to_owned() };
        text(pos2(pad, h - 143.), Align2::LEFT_TOP, &subtitle, 19., MUTED);
        mono(pos2(pad, h - 98.), Align2::LEFT_TOP, controls, 14., MINT);
        let button = if game.finished() {
            "R   /   RESTART"
        } else if elapsed > 0 {
            "CLICK TO RESUME"
        } else {
            "CLICK TO START"
        };
        rect(w - 230., h - 174., 198., 52., MINT);
        mono(pos2(w - 131., h - 148.), Align2::CENTER_CENTER, button, 17., INK);
        rect(pad, h - 65., w - pad * 2., 1., Color32::from_white_alpha(44));
        for (i, (m, label)) in
            [(Mode::Range, "Switchyard"), (Mode::Basin, "Basin"), (Mode::Ridge, "North Ridge")].iter().enumerate()
        {
            let x = pad + 174. * i as f32;
            let selected = mode == *m;
            rect(x, h - 44., 24., 24., if selected { MINT } else { Color32::from_white_alpha(26) });
            mono(
                pos2(x + 12., h - 32.),
                Align2::CENTER_CENTER,
                &(i + 1).to_string(),
                14.,
                if selected { INK } else { WHITE },
            );
            text(pos2(x + 34., h - 32.), Align2::LEFT_CENTER, label, 16., if selected { MINT } else { MUTED });
        }
        mono(pos2(w - pad, h - 32.), Align2::RIGHT_CENTER, "ESC  EXIT", 14., MUTED);
    } else {
        rect(w / 2. - 58., 20., 116., 46., dark);
        mono(
            pos2(w / 2., 43.),
            Align2::CENTER_CENTER,
            &format!("00:{t:02}"),
            26.,
            if t < 10 { Color32::LIGHT_RED } else { WHITE },
        );
        rect(w / 2. - 58., 66., 116. * t as f32 / 45., 3., MINT);
        let info = game.stats();
        rect(pad, h - 64., info.len() as f32 * 10. + 32., 38., dark);
        mono(pos2(pad + 16., h - 45.), Align2::LEFT_CENTER, &info, 16., WHITE);
        mono(pos2(w - pad, h - 45.), Align2::RIGHT_CENTER, "ESC  PAUSE", 14., WHITE);
        if mode != Mode::Ridge {
            let p = pos2(w / 2., h / 2.);
            for d in [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y] {
                for (width, color) in [(3.5_f32, INK), (1.5, WHITE)] {
                    painter.line_segment([p + d * 3., p + d * 9.], egui::Stroke::new(width, color));
                }
            }
        }
        if let Some((angle, meters)) = flash.gate {
            let turn = match angle {
                -12..=12 => "AHEAD",
                a if a < 0 => "< LEFT",
                _ => "RIGHT >",
            };
            rect(w / 2. - 91., 80., 182., 29., dark);
            mono(pos2(w / 2., 94.), Align2::CENTER_CENTER, &format!("{meters} M   {turn}"), 15., Color32::GOLD);
        }
        if mode != Mode::Ridge {
            draw_blaster(&painter, w, h, flash.shot);
        }
        if flash.hit {
            for x in [-1., 1.] {
                for y in [-1., 1.] {
                    let dir = vec2(x, y);
                    let center = pos2(w / 2., h / 2.);
                    painter.line_segment([center + dir * 7., center + dir * 13.], egui::Stroke::new(2.0_f32, MINT));
                }
            }
        }
    }
    rect(pad, 24., 162., 40., dark);
    for i in 0..3 {
        let x = pad + 13. + 7. * i as f32;
        painter.line_segment([pos2(x, 51.), pos2(x + 6., 37.)], egui::Stroke::new(4.0_f32, MINT));
    }
    mono(pos2(pad + 49., 44.), Align2::LEFT_CENTER, "G-VISION", 19., WHITE);
    if !active {
        rect(w - 207., 24., 175., 40., dark);
        mono(pos2(w - 120., 44.), Align2::CENTER_CENTER, "LOCAL  /  128 HZ", 14., MINT);
    }
}

impl Hud {
    pub fn invalidate(&mut self) {
        self.key = None;
    }
    pub fn new(device: &Device, format: TextureFormat) -> Self {
        let shader = device.create_shader_module(include_wgsl!("hud.wgsl"));
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("HUD"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(VertexBufferLayout {
                    array_stride: 20,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &vertex_attr_array![0=>Float32x2,1=>Float32x2,2=>Unorm8x4],
                })],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let vertices = device.create_buffer(&BufferDescriptor {
            label: Some("HUD mesh"),
            size: 2 * 1024 * 1024,
            usage: BufferUsages::COPY_DST | BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        Self { context: egui::Context::default(), pipeline, vertices, atlas: None, count: 0, key: None }
    }
    pub fn update(
        &mut self,
        gpu: &gv_render_wgpu::GpuContext,
        viewport: [u32; 2],
        game: &Game,
        mode: Mode,
        active: bool,
        flash: Feedback,
    ) {
        let [w, h] = viewport;
        let (t, count, shots) = game.status();
        let key = (w, h, t, count, shots, active, mode, flash);
        if self.key == Some(key) {
            return;
        }
        self.key = Some(key);
        let scale = (w as f32 / 960.).min(h as f32 / 540.).clamp(0.1, 2.);
        let size = vec2(w as f32, h as f32) / scale;
        self.context.set_pixels_per_point(scale);
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), ..Default::default() };
        let mut result = self.context.run_pass(input, |ctx| paint(ctx, size, mode, game, active, flash));
        for (_, deltas) in std::mem::take(&mut result.textures_delta.set) {
            for delta in deltas {
                let egui::ImageData::Color(font) = delta.image;
                let extent =
                    Extent3d { width: font.width() as u32, height: font.height() as u32, depth_or_array_layers: 1 };
                if delta.pos.is_none() {
                    let tex = gpu.device.create_texture(&TextureDescriptor {
                        label: Some("glyph atlas"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::Rgba8Unorm,
                        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    });
                    let view = tex.create_view(&Default::default());
                    let sampler = gpu.device.create_sampler(&SamplerDescriptor {
                        mag_filter: FilterMode::Linear,
                        min_filter: FilterMode::Linear,
                        ..Default::default()
                    });
                    let bindings = gpu.device.create_bind_group(&BindGroupDescriptor {
                        label: None,
                        layout: &self.pipeline.get_bind_group_layout(0),
                        entries: &[
                            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&view) },
                            BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&sampler) },
                        ],
                    });
                    self.atlas = Some((tex, bindings));
                }
                let data: Vec<_> = font.pixels().iter().flat_map(|c| c.to_array()).collect();
                let [x, y] = delta.pos.unwrap_or_default();
                let tex = &self.atlas.as_ref().expect("initial font atlas").0;
                gpu.queue.write_texture(
                    TexelCopyTextureInfo { origin: Origin3d { x: x as u32, y: y as u32, z: 0 }, ..tex.as_image_copy() },
                    &data,
                    TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(extent.width * 4), rows_per_image: None },
                    extent,
                );
            }
        }
        let mut verts = Vec::<[f32; 5]>::new();
        for primitive in self.context.tessellate(result.shapes, result.pixels_per_point) {
            if let egui::epaint::Primitive::Mesh(mesh) = primitive.primitive {
                for i in mesh.indices {
                    let v = mesh.vertices[i as usize];
                    verts.push([
                        v.pos.x * 2. / size.x - 1.,
                        1. - v.pos.y * 2. / size.y,
                        v.uv.x,
                        v.uv.y,
                        f32::from_ne_bytes(v.color.to_array()),
                    ]);
                }
            }
        }
        self.count = verts.len() as u32;
        gpu.queue.write_buffer(&self.vertices, 0, bytemuck::cast_slice(&verts));
    }
    pub fn draw(&self, gpu: &gv_render_wgpu::GpuContext, output: &TextureView) {
        let Some((_, bind)) = &self.atlas else { return };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("HUD"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.draw(0..self.count, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
    }
}
fn draw_blaster(p: &egui::Painter, w: f32, h: f32, shot: bool) {
    let scale = h / 540.;
    let base = pos2(w * 0.5, h * 0.5) + if shot { vec2(8., -6.) * scale } else { Vec2::ZERO };
    let at = |x, y| base + vec2(x, y) * scale;
    let shape = |pts: &[(f32, f32)], color: Color32| {
        p.add(egui::Shape::convex_polygon(pts.iter().map(|&(x, y)| at(x, y)).collect(), color, egui::Stroke::NONE));
    };
    let blue = Color32::from_rgb(44, 68, 80);
    let grey = Color32::from_rgb(95, 123, 133);
    let gold = Color32::from_rgb(255, 166, 44);
    if shot {
        shape(&[(26., 16.), (92., 45.), (118., 96.), (59., 61.)], gold);
        shape(&[(52., 68.), (118., 21.), (92., 86.)], WHITE);
    }
    shape(&[(74., 64.), (106., 62.), (165., 108.), (126., 143.), (74., 91.)], INK);
    shape(&[(74., 64.), (106., 62.), (164., 106.), (121., 101.)], grey);
    shape(&[(102., 93.), (160., 89.), (382., 270.), (193., 270.), (102., 151.)], blue);
    shape(&[(102., 93.), (160., 89.), (306., 193.), (210., 198.)], grey);
    shape(&[(102., 93.), (210., 198.), (211., 270.), (102., 151.)], INK);
    shape(&[(117., 127.), (199., 207.), (199., 221.), (117., 138.)], gold);
    shape(&[(158., 160.), (235., 155.), (349., 234.), (342., 270.), (244., 270.)], blue);
    shape(&[(151., 152.), (241., 149.), (241., 219.), (151., 222.)], INK);
    for offset in [0., 33., 66.] {
        shape(&[(158. + offset, 162.), (173. + offset, 162.), (173. + offset, 166.), (158. + offset, 166.)], MINT);
    }
    for y in [180., 190., 200.] {
        shape(&[(161., y), (230., y - 2.), (230., y + 2.), (161., y + 4.)], blue);
    }
    for x in [135., 184.] {
        shape(&[(x, 121.), (x + 9., 121.), (x + 9., 80.), (x, 80.)], INK);
        shape(&[(x + 2., 88.), (x + 7., 88.), (x + 7., 83.), (x + 2., 83.)], MINT);
    }
    shape(&[(135., 80.), (193., 80.), (193., 71.), (135., 71.)], blue);
    shape(&[(135., 121.), (193., 121.), (193., 111.), (135., 111.)], blue);
    p.circle_filled(at(164., 96.), 2.2 * scale, MINT);
}
