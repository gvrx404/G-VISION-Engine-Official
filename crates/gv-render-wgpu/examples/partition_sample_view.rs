//! Interactive viewport for the generated partition sample.
use glam::{DVec2, DVec3, Mat4, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{partition_scene::build_partition_terrain_mesh, ForwardRenderer, GpuContext};
use gv_world::{partition::WorldPartition, partition_stream::PartitionStream, partition_terrain::PartitionTerrain};
use std::collections::HashSet;
use std::{path::PathBuf, sync::Arc, time::Instant};
use wgpu::*;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

struct Display {
    window: Arc<Window>,
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    renderer: ForwardRenderer,
}

impl Display {
    fn new(events: &ActiveEventLoop) -> Result<Self, Box<dyn std::error::Error>> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("G-VISION Partition View | WASD move · arrows turn · G ground follow · Space/Ctrl height · Esc exit")
                    .with_inner_size(winit::dpi::LogicalSize::new(960, 600)),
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
        renderer.set_sun_light(Vec3::new(-0.4, 0.8, 0.3).normalize(), Vec3::splat(2.))?;
        renderer.set_distance_fog_density(0.000003)?;
        renderer.set_shadow_bias(0.003)?;
        Ok(Self { window, surface, config, renderer })
    }
}

struct App {
    stream: PartitionStream,
    terrain: PartitionTerrain,
    display: Option<Display>,
    keys: HashSet<KeyCode>,
    eye: DVec3,
    yaw: f64,
    pitch: f64,
    ground_follow: bool,
    last: Instant,
    uploaded: Option<u64>,
    frames: u32,
    smoke: bool,
    started: Instant,
    error: Option<String>,
}

impl App {
    fn draw(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.smoke && self.frames >= 2 {
            self.eye.x = 40.;
            self.eye.z = 8.;
        }
        let dt = self.last.elapsed().as_secs_f64().min(0.05);
        self.last = Instant::now();
        let key = |k| if self.keys.contains(&k) { 1. } else { 0. };
        self.yaw += (key(KeyCode::ArrowRight) - key(KeyCode::ArrowLeft)) * dt * 1.8;
        self.pitch = (self.pitch + (key(KeyCode::ArrowUp) - key(KeyCode::ArrowDown)) * dt * 1.8).clamp(-1.5, 1.5);
        let forward = DVec3::new(self.yaw.sin(), 0., -self.yaw.cos());
        let right = DVec3::new(self.yaw.cos(), 0., self.yaw.sin());
        let movement =
            forward * (key(KeyCode::KeyW) - key(KeyCode::KeyS)) + right * (key(KeyCode::KeyD) - key(KeyCode::KeyA));
        let candidate = self.eye + movement.normalize_or_zero() * dt * 12.;
        // The sample covers [-32, 48) on both horizontal axes.
        self.eye.x = candidate.x.clamp(-31.9, 47.9);
        self.eye.z = candidate.z.clamp(-31.9, 47.9);
        if !self.ground_follow {
            self.eye.y = (self.eye.y + (key(KeyCode::Space) - key(KeyCode::ControlLeft)) * dt * 12.).clamp(-50., 200.);
        }
        let changes = self
            .stream
            .update_camera(DVec2::new(self.eye.x, self.eye.z), 1, 2, 32, 32)
            .ok_or("stream update failed")?;
        let terrain_changes = self.terrain.sync(&self.stream, 32);
        if !changes.failed.is_empty() || !terrain_changes.rejected.is_empty() {
            return Err("terrain streaming failed".into());
        }
        if self.ground_follow {
            if let Some(height) = self.terrain.height_at(self.eye.x, self.eye.z) {
                self.eye.y = height + 2.5;
            }
        }
        let display = self.display.as_mut().ok_or("display unavailable")?;
        let fingerprint = self.terrain.fingerprint();
        if self.uploaded != Some(fingerprint) && self.terrain.regions().next().is_some() {
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            for region in self.terrain.regions() {
                let (v, i) = build_partition_terrain_mesh(region, DVec3::ZERO, 1, 1.)?;
                let offset = u32::try_from(vertices.len())?;
                vertices.extend(v);
                indices.extend(i.into_iter().map(|n| n + offset));
            }
            display.renderer.upload_mesh(&vertices, &indices)?;
            self.uploaded = Some(fingerprint);
        }
        let size = display.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let image = match display.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(i) | CurrentSurfaceTexture::Suboptimal(i) => i,
            CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated => {
                display.config.width = size.width;
                display.config.height = size.height;
                display.renderer.resize(size.width, size.height)?;
                display.surface.configure(&display.renderer.gpu.device, &display.config);
                return Ok(());
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return Ok(()),
            CurrentSurfaceTexture::Validation => return Err("surface validation failed".into()),
        };
        let view = image.texture.create_view(&Default::default());
        let eye = self.eye.as_vec3();
        let dir = Vec3::new(
            (self.yaw.sin() * self.pitch.cos()) as f32,
            self.pitch.sin() as f32,
            (-self.yaw.cos() * self.pitch.cos()) as f32,
        );
        let mut frame = display.renderer.frame(&view);
        frame.begin_frame(Camera {
            view: Mat4::look_to_rh(eye, dir, Vec3::Y),
            projection: Mat4::perspective_rh(0.9, size.width as f32 / size.height as f32, 0.1, 500.),
            position: eye,
        })?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
        display.renderer.gpu.queue.present(image);
        if self.uploaded.is_some() {
            self.frames += 1;
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.display.is_none() {
            match Display::new(events) {
                Ok(display) => {
                    display.window.request_redraw();
                    self.display = Some(display);
                }
                Err(e) => {
                    self.error = Some(e.to_string());
                    events.exit();
                }
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some(display) = &mut self.display {
                    display.config.width = size.width;
                    display.config.height = size.height;
                    if let Err(error) = display.renderer.resize(size.width, size.height) {
                        self.error = Some(error.to_string());
                        events.exit();
                    } else {
                        display.surface.configure(&display.renderer.gpu.device, &display.config);
                    }
                }
            }
            WindowEvent::Focused(false) => self.keys.clear(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if key == KeyCode::Escape && event.state.is_pressed() {
                        events.exit();
                    }
                    if key == KeyCode::KeyG && event.state.is_pressed() && !event.repeat {
                        self.ground_follow = !self.ground_follow;
                        if let Some(display) = &self.display {
                            let mode = if self.ground_follow { "ground follow" } else { "free flight" };
                            display.window.set_title(&format!(
                                "G-VISION Partition View | {mode} | G toggle · WASD move · arrows turn"
                            ));
                        }
                    }
                    if event.state.is_pressed() {
                        self.keys.insert(key);
                    } else {
                        self.keys.remove(&key);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if self.smoke && self.started.elapsed().as_secs() > 20 {
                    self.error = Some("smoke streaming timed out".into());
                    events.exit();
                    return;
                }
                if let Err(e) = self.draw() {
                    self.error = Some(e.to_string());
                    events.exit();
                    return;
                }
                let target = gv_terrain::RegionId(gv_terrain::IVec2Compat { x: 2, y: 0 });
                if self.smoke && self.frames >= 4 && self.terrain.region(target).is_some() {
                    events.exit();
                } else if let Some(display) = &self.display {
                    display.window.request_redraw();
                }
            }
            _ => (),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let manifest = PathBuf::from(args.next().ok_or("usage: partition_sample_view MANIFEST PACK [--smoke]")?);
    let pack = PathBuf::from(args.next().ok_or("missing pack")?);
    let smoke = match args.next() {
        None => false,
        Some(arg) if arg == "--smoke" => true,
        _ => return Err("expected --smoke".into()),
    };
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let partition = WorldPartition::decode(&std::fs::read(manifest)?).ok_or("invalid manifest")?;
    let stream =
        PartitionStream::new(partition, pack, 2, 64, 64 * 1024 * 1024, 8 * 1024 * 1024).ok_or("invalid stream")?;
    let mut app = App {
        stream,
        terrain: PartitionTerrain::new(17).ok_or("invalid terrain")?,
        display: None,
        keys: HashSet::new(),
        eye: DVec3::new(8., 12., 24.),
        yaw: 0.,
        pitch: -0.35,
        ground_follow: false,
        last: Instant::now(),
        uploaded: None,
        frames: 0,
        smoke,
        started: Instant::now(),
        error: None,
    };
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error.into());
    }
    Ok(())
}
