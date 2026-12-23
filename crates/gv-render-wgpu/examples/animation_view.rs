//! Interactive GPU animation preview. Space pauses, +/- changes speed, arrows orbit.
mod animation_support;
use glam::{Mat4, Vec3};
use gv_animation::Playback;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{skinning::GpuSkinning, ForwardRenderer, GpuContext};
use std::{sync::Arc, time::Instant};
use wgpu::*;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

struct Display {
    window: Arc<Window>,
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    renderer: ForwardRenderer,
    rig: animation_support::Rig,
    skin: GpuSkinning,
    last: Instant,
    time: f32,
    uploaded_time: Option<f32>,
    speed: f32,
    paused: bool,
    yaw: f32,
    frames: u32,
}

impl Display {
    fn new(events: &ActiveEventLoop) -> Result<Self, Box<dyn std::error::Error>> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("G-VISION Animation | Space pause · +/- speed · arrows orbit · R reset")
                    .with_inner_size(winit::dpi::LogicalSize::new(960, 720)),
            )?,
        );
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(window.clone())?;
        let gpu = GpuContext::request(instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("surface unavailable")?;
        if let Some(format) = surface.get_capabilities(&gpu.adapter).formats.into_iter().find(|f| f.is_srgb()) {
            config.format = format;
        }
        surface.configure(&gpu.device, &config);
        let mut renderer = ForwardRenderer::new(gpu, config.format, config.width, config.height)?;
        let rig = animation_support::build()?;
        renderer.upload_mesh(&rig.vertices, &rig.indices)?;
        let palette = rig.binding.palette(&rig.skeleton, &rig.skeleton.rest_pose())?;
        let skin = GpuSkinning::new(&renderer.gpu, &rig.skin_vertices, &palette)?;
        Ok(Self {
            window,
            surface,
            config,
            renderer,
            rig,
            skin,
            last: Instant::now(),
            time: 0.,
            uploaded_time: None,
            speed: 1.,
            paused: false,
            yaw: 0.58,
            frames: 0,
        })
    }

    fn draw(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let size = self.window.inner_size();
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32().min(0.1);
        self.last = now;
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        if (size.width, size.height) != (self.config.width, self.config.height) {
            self.renderer.resize(size.width, size.height)?;
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.renderer.gpu.device, &self.config);
        }
        let image = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(i) | CurrentSurfaceTexture::Suboptimal(i) => i,
            CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.renderer.gpu.device, &self.config);
                return Ok(());
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return Ok(()),
            CurrentSurfaceTexture::Validation => return Err("surface validation".into()),
        };
        if !self.paused {
            self.time = (self.time + dt * self.speed).rem_euclid(self.rig.clip.duration());
        }
        if self.uploaded_time != Some(self.time) {
            let pose = self.rig.clip.sample(&self.rig.skeleton, self.time, Playback::Loop)?;
            self.skin
                .update_palette(&self.renderer.gpu.queue, &self.rig.binding.palette(&self.rig.skeleton, &pose)?)?;
            self.renderer.update_skinned_mesh(&self.skin, (Vec3::new(-4., -1., -4.), Vec3::new(4., 4., 4.)))?;
            self.uploaded_time = Some(self.time);
        }
        let eye = Vec3::new(self.yaw.sin() * 7., 3.2, self.yaw.cos() * 7.);
        let camera = Camera {
            view: Mat4::look_at_rh(eye, Vec3::new(0., 1.3, 0.), Vec3::Y),
            projection: Mat4::perspective_rh(0.72, size.width as f32 / size.height as f32, 0.1, 50.),
            position: eye,
        };
        let view = image.texture.create_view(&Default::default());
        let mut frame = self.renderer.frame(&view);
        frame.begin_frame(camera)?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
        self.renderer.gpu.queue.present(image);
        self.frames = self.frames.saturating_add(1);
        Ok(())
    }

    fn key(&mut self, key: KeyCode) {
        match key {
            KeyCode::Space => self.paused = !self.paused,
            KeyCode::Equal | KeyCode::NumpadAdd => self.speed = (self.speed + 0.25).min(3.),
            KeyCode::Minus | KeyCode::NumpadSubtract => self.speed = (self.speed - 0.25).max(0.25),
            KeyCode::ArrowLeft => self.yaw -= 0.15,
            KeyCode::ArrowRight => self.yaw += 0.15,
            KeyCode::KeyR => {
                self.time = 0.;
                self.speed = 1.;
                self.yaw = 0.58;
                self.paused = false;
            }
            _ => return,
        }
        self.window.set_title(&format!(
            "G-VISION Animation | {:.2}x | {} | Space pause · +/- speed · arrows orbit · R reset",
            self.speed,
            if self.paused { "Paused" } else { "Playing" }
        ));
    }
}

#[derive(Default)]
struct App {
    display: Option<Display>,
    error: Option<String>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.display.is_none() {
            match Display::new(events) {
                Ok(display) => {
                    display.window.request_redraw();
                    self.display = Some(display);
                }
                Err(error) => {
                    self.error = Some(error.to_string());
                    events.exit();
                }
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(display) = &mut self.display else { return };
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed && !event.repeat => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if key == KeyCode::Escape {
                        events.exit();
                    } else {
                        display.key(key);
                    }
                }
            }
            WindowEvent::Resized(_) => display.window.request_redraw(),
            WindowEvent::RedrawRequested => {
                if let Err(error) = display.draw() {
                    self.error = Some(error.to_string());
                    events.exit();
                } else if std::env::var_os("GV_ANIMATION_SMOKE").is_some() && display.frames >= 4 {
                    events.exit();
                } else {
                    display.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::new()?;
    let mut app = App::default();
    events.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error.into());
    }
    Ok(())
}
