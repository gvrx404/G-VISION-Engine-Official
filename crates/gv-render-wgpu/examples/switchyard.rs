#[path = "switchyard/hud.rs"]
mod hud;
#[path = "switchyard/modes.rs"]
mod modes;
use glam::{Mat4, Vec2, Vec3};
use gv_core::FixedClock;
use gv_gameplay::range::{Drill, COVER, HZ, LIMIT};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{BoxInstance, ForwardRenderer, GpuContext};
use modes::{Game, Mode};
use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STEEL: [f32; 4] = [0.06, 0.11, 0.16, 0.];
const STONE: [f32; 4] = [0.42, 0.39, 0.32, 0.];
const GOLD: [f32; 4] = [0.95, 0.35, 0.035, 0.2];
const CYAN: [f32; 4] = [0.01, 0.8, 0.95, 1.];

fn extract(drill: &Drill, boxes: &mut Vec<BoxInstance>) {
    boxes.clear();
    let mut add = |center, half_size, material| {
        boxes.push(BoxInstance { center, half_size, material, rotation: [0., 0., 0., 1.] })
    };
    add([0., -0.1, -5.5], [9., 0.1, 14.5], [0.13, 0.17, 0.19, 0.]);
    for i in -4..=4 {
        add([i as f32 * 2., 0.002, -5.5], [0.014, 0.002, 14.5], STEEL)
    }
    for i in -9..=4 {
        add([0., 0.002, i as f32 * 2.], [9., 0.002, 0.014], STEEL)
    }
    for side in [-1., 1.] {
        add([9.15 * side, 2., -5.5], [0.15, 2., 14.5], STONE);
        add([8.99 * side, 1., -5.5], [0.02, 0.09, 14.5], GOLD);
        add([5.9 * side, 0.006, -5.5], [0.04, 0.003, 14.5], GOLD);
        for i in 0..6 {
            let z = 8. - i as f32 * 5.5;
            add([9. * side, 2.5, z], [0.12, 2.5, 0.21], STEEL);
            add([8.86 * side, 3., z], [0.025, 0.81, 0.1], CYAN);
        }
    }
    for z in [-20.2, 9.2] {
        add([0., 2.5, z], [9., 2.5, 0.2], STEEL);
        for i in -4..=4 {
            add([i as f32 * 2., 2.6, z], [0.95, 2.2, 0.22], STONE);
        }
        add([0., 4., z], [9., 0.08, 0.24], CYAN);
    }
    for i in -10..=10 {
        let height = 3. + (i * i * 17 % 11) as f32;
        add([i as f32 * 4., height * 0.5, -34. - (i * i % 5) as f32], [1.95, height * 0.5, 2.], [0.16, 0.23, 0.36, 0.]);
    }
    for b in COVER {
        add(b.center.into(), b.half.into(), STEEL);
        add([b.center.x, b.half.y * 2. - 0.15, b.center.z], [b.half.x + 0.01, 0.08, b.half.z + 0.01], GOLD);
        for s in [-1., 1.] {
            add([b.center.x + s * (b.half.x - 0.13), b.center.y, b.center.z], [0.05, b.half.y, b.half.z + 0.02], STONE);
        }
    }
    for side in [-1., 1.] {
        for i in 0..4 {
            let z = 4. - i as f32 * 6.;
            add([9.5 * side, 5.4, z], [1.12, 0.18, 2.4], STEEL);
            add([8.35 * side, 5.36, z], [0.04, 0.09, 2.3], GOLD);
            for j in 0..8 {
                add([8.93 * side, 3.6, z - 1.8 + j as f32 * 0.5], [0.07, 0.3, 0.09], STEEL);
            }
        }
        for x in [2.45, 7.3] {
            add([side * x, 4.55, -18.95], [0.12, 4.55, 0.12], STEEL);
            add([side * x, 7., -18.88], [0.13, 0.52, 0.1], GOLD);
        }
        for i in 0..28 {
            add([side * 2.75, 0.012, 8. - i as f32], [0.052, 0.005, 0.26], GOLD);
        }
    }
    for y in [6., 8.65] {
        add([0., y, -19.], [9., 0.15, 0.18], STEEL)
    }
    for i in -8..=8 {
        add([i as f32, 7.35, -19.], [0.38, 1.1, 0.09], if i % 3 == 0 { GOLD } else { STEEL });
    }
    for t in drill.targets.iter().flatten() {
        add(t.center.into(), t.half.into(), [1., 0.012, 0.026, 0.85]);
        for s in [-1., 1.] {
            add((t.center + Vec3::Z * 0.121 * s).into(), [0.24, 0.24, 0.002], STEEL);
            add((t.center + Vec3::Z * 0.125 * s).into(), [0.105, 0.105, 0.002], [1., 1., 1., 2.]);
        }
    }
}

struct Display {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: ForwardRenderer,
    graph: RenderGraph,
    hud: hud::Hud,
    boxes: Vec<BoxInstance>,
    last_count: usize,
}

impl Display {
    fn new(events: &ActiveEventLoop) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("Switchyard")
                    .with_inner_size(winit::dpi::LogicalSize::new(1152, 648)),
            )?,
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(window.clone())?;
        let gpu = GpuContext::request(instance, Some(&surface))?;
        let info = gpu.adapter.get_info();
        println!("{} {:?}  max 2D {}", info.name, info.backend, gpu.device.limits().max_texture_dimension_2d);
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("no compatible surface")?;
        if let Some(format) = surface.get_capabilities(&gpu.adapter).formats.into_iter().find(|f| f.is_srgb()) {
            config.format = format;
        }
        surface.configure(&gpu.device, &config);
        let renderer = ForwardRenderer::new(gpu, config.format, config.width, config.height)?;
        let hud = hud::Hud::new(&renderer.gpu.device, config.format);
        Ok(Self {
            window,
            hud,
            surface,
            config,
            renderer,
            graph: RenderGraph::forward(),
            boxes: Vec::with_capacity(4096),
            last_count: usize::MAX,
        })
    }
    fn draw(&mut self, d: &Game, yaw: f32, pitch: f32) -> Result<bool> {
        use wgpu::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        let c = &mut self.config;
        if (size.width, size.height) != (c.width, c.height) {
            self.renderer.resize(size.width, size.height)?;
            c.width = size.width;
            c.height = size.height;
            self.surface.configure(&self.renderer.gpu.device, c);
        }
        let (image, suboptimal) = match self.surface.get_current_texture() {
            Success(frame) => (frame, false),
            Suboptimal(frame) => (frame, true),
            Timeout | Occluded => return Ok(false),
            Lost | Outdated => {
                self.surface = self.renderer.gpu.instance.create_surface(self.window.clone())?;
                self.surface.configure(&self.renderer.gpu.device, c);
                return Ok(false);
            }
            Validation => return Err("surface validation failed".into()),
        };
        if self.last_count != d.revision() {
            d.extract(&mut self.boxes);
            self.renderer.upload(&self.boxes)?;
            self.last_count = d.revision();
        }
        let position = d.eye();
        let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos());
        let camera = Camera {
            position,
            view: Mat4::look_to_rh(position, dir, Vec3::Y),
            projection: Mat4::perspective_rh(68f32.to_radians(), c.width as f32 / c.height as f32, 0.035, 120.),
        };
        let output = image.texture.create_view(&Default::default());
        let mut frame = self.renderer.frame(&output);
        frame.begin_frame(camera)?;
        frame.execute(&self.graph)?;
        frame.end_frame()?;
        self.hud.draw(&self.renderer.gpu, &output);
        self.window.pre_present_notify();
        self.renderer.gpu.queue.present(image);
        if suboptimal {
            self.surface.configure(&self.renderer.gpu.device, c)
        }
        Ok(true)
    }
}

struct App {
    display: Option<Display>,
    drill: Game,
    mode: Mode,
    clock: FixedClock,
    last: Instant,
    keys: HashSet<KeyCode>,
    yaw: f32,
    pitch: f32,
    fire: bool,
    click: bool,
    jump: bool,
    active: bool,
    cursor: Vec2,
    smoke: bool,
    frames: u64,
    started: Instant,
    error: Option<Box<dyn std::error::Error>>,
    title: String,
    hit: Option<Instant>,
    shot: Option<Instant>,
}

impl App {
    fn reset(&mut self, mode: Mode) {
        self.mode = mode;
        self.drill = Game::new(mode);
        self.last = Instant::now();
        self.hit = None;
        self.shot = None;
        self.yaw = 0.;
        self.pitch = 0.;
        self.title.clear();
        self.fire = false;
        self.jump = false;
        self.click = false;
        if let Some(display) = self.display.as_mut() {
            display.last_count = usize::MAX;
            display.hud.invalidate()
        }
    }
    fn menu_click(&mut self) {
        let Some(display) = &self.display else { return };
        let size = display.window.inner_size();
        let scale = (size.width as f32 / 960.).min(size.height as f32 / 540.).clamp(0.1, 2.);
        let x = self.cursor.x / scale;
        let bottom = (size.height as f32 - self.cursor.y) / scale;
        if bottom <= 65. {
            if (32.0..554.0).contains(&x) {
                self.reset([Mode::Range, Mode::Basin, Mode::Ridge][((x - 32.) / 174.) as usize]);
            }
            return;
        }
        if self.drill.finished() {
            self.reset(self.mode)
        }
        self.capture(true);
    }

    fn capture(&mut self, enabled: bool) {
        self.active = enabled;
        self.keys.clear();
        self.fire = false;
        self.jump = false;
        self.click = false;
        self.last = Instant::now();
        if let Some(display) = &self.display {
            let w = &display.window;
            if enabled {
                if let Err(e) =
                    w.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined))
                {
                    eprintln!("{e}");
                    self.active = false;
                }
            } else {
                let _ = w.set_cursor_grab(CursorGrabMode::None);
            }
            w.set_cursor_visible(!self.active);
        }
        self.title.clear();
    }
    fn update(&mut self, events: &ActiveEventLoop) -> Result<()> {
        if self.smoke && self.started.elapsed() > Duration::from_secs(30) {
            return Err("window timeout".into());
        }
        let now = Instant::now();
        let dt = now - self.last;
        self.last = now;
        let prev = self.drill.status();
        if self.active {
            let held = |k| u8::from(self.keys.contains(&k)) as f32;
            let axes = Vec2::new(held(KeyCode::KeyD) - held(KeyCode::KeyA), held(KeyCode::KeyW) - held(KeyCode::KeyS));
            for _ in 0..self.clock.advance(dt).fixed_steps {
                self.drill.step(axes, self.yaw, self.pitch, self.jump, self.fire || self.click);
                self.click = false;
                self.jump = false;
            }
            if self.drill.finished() {
                self.capture(false)
            }
        }
        let display = self.display.as_mut().unwrap();
        let d = &self.drill;
        if self.title.is_empty() || prev != d.status() {
            self.title = d.title(self.active);
            display.window.set_title(&self.title);
        }
        if prev.2 != d.status().2 {
            self.shot = Some(now)
        }
        if prev.1 != d.status().1 {
            self.hit = Some(now)
        }
        let size = display.window.inner_size();
        if size.width > 0 && size.height > 0 {
            display.hud.update(
                &display.renderer.gpu,
                [size.width, size.height],
                d,
                self.mode,
                self.active || (self.smoke && self.frames >= 2),
                hud::Feedback {
                    hit: self.hit.is_some_and(|t| t.elapsed() < Duration::from_millis(140)),
                    shot: self.shot.is_some_and(|t| t.elapsed() < Duration::from_millis(65)),
                    gate: d.bearing(self.yaw),
                },
            );
        }
        if display.draw(d, self.yaw, self.pitch)? {
            self.frames += 1;
            if self.smoke && self.frames == 1 {
                let _ = display.window.request_inner_size(winit::dpi::PhysicalSize::new(800, 450));
            }
            if self.smoke && self.frames == 4 {
                println!("Presented {} frames at {}x{}", self.frames, display.config.width, display.config.height);
                events.exit()
            }
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.display.is_some() {
            return;
        }
        match Display::new(events) {
            Ok(d) => {
                d.window.request_redraw();
                self.display = Some(d)
            }
            Err(e) => {
                self.error = Some(e);
                events.exit()
            }
        }
    }
    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (x, y) } = event {
            if self.active {
                self.yaw = (self.yaw + x as f32 * 0.002).rem_euclid(std::f32::consts::TAU);
                self.pitch = (self.pitch - y as f32 * 0.002).clamp(-1.54, 1.54);
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if !matches!(event, WindowEvent::RedrawRequested | WindowEvent::CursorMoved { .. }) {
            if let Some(display) = &self.display {
                display.window.request_redraw();
            }
        }
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Focused(false) => self.capture(false),
            WindowEvent::CursorMoved { position, .. } => self.cursor = Vec2::new(position.x as f32, position.y as f32),
            WindowEvent::MouseInput { button: MouseButton::Left, state, .. } => {
                if self.active {
                    self.fire = state.is_pressed();
                    self.click |= self.fire
                } else if state.is_pressed() && !self.smoke {
                    self.menu_click()
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if !event.state.is_pressed() {
                        self.keys.remove(&key);
                    } else if !event.repeat {
                        self.keys.insert(key);
                        match key {
                            KeyCode::Escape if self.active => self.capture(false),
                            KeyCode::Escape => events.exit(),
                            KeyCode::Space => self.jump = true,
                            KeyCode::KeyR => self.reset(self.mode),
                            KeyCode::Digit1 if !self.active => self.reset(Mode::Range),
                            KeyCode::Digit2 if !self.active => self.reset(Mode::Basin),
                            KeyCode::Digit3 if !self.active => self.reset(Mode::Ridge),
                            KeyCode::F5 => {
                                let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/scene.wgsl");
                                match std::fs::read_to_string(path) {
                                    Ok(s) => {
                                        if let Err(e) = self.display.as_mut().unwrap().renderer.reload_scene(&s) {
                                            eprintln!("{e}")
                                        }
                                    }
                                    Err(e) => eprintln!("{e}"),
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.update(events) {
                    self.error = Some(e);
                    events.exit();
                    return;
                }
                if self.smoke || self.active {
                    self.display.as_ref().unwrap().window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let mut mode = Mode::Range;
    let mut preview = false;
    let mut playing = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--basin" => mode = Mode::Basin,
            "--ridge" => mode = Mode::Ridge,
            "--smoke" => {}
            "--preview" => preview = true,
            "--preview-play" => {
                preview = true;
                playing = true
            }
            _ => return Err("use --basin, --ridge or --smoke".into()),
        }
    }
    if preview {
        return preview_frame(mode, playing);
    }
    let mut app = App {
        display: None,
        drill: Game::new(mode),
        mode,
        clock: FixedClock::new(Duration::from_secs_f64(1. / HZ as f64), 8),
        last: Instant::now(),
        keys: HashSet::new(),
        yaw: 0.,
        pitch: 0.,
        fire: false,
        click: false,
        jump: false,
        active: false,
        cursor: Vec2::ZERO,
        smoke: std::env::args().any(|s| s == "--smoke"),
        frames: 0,
        started: Instant::now(),
        error: None,
        title: String::new(),
        hit: None,
        shot: None,
    };
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(e) = app.error {
        return Err(e);
    }
    if app.smoke && app.frames < 4 {
        return Err("smoke test interrupted".into());
    }
    Ok(())
}
fn preview_frame(mode: Mode, playing: bool) -> Result<()> {
    use wgpu::*;
    let game = Game::new(mode);
    let gpu = GpuContext::headless()?;
    let format = TextureFormat::Rgba8UnormSrgb;
    let size = Extent3d { width: 1152, height: 648, depth_or_array_layers: 1 };
    let texture = gpu.device.create_texture(&TextureDescriptor {
        label: Some("preview"),
        size,
        format,
        usage: TextureUsages::COPY_SRC | TextureUsages::RENDER_ATTACHMENT,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        view_formats: &[],
    });
    let output = texture.create_view(&Default::default());
    let mut hud = hud::Hud::new(&gpu.device, format);
    hud.update(
        &gpu,
        [size.width, size.height],
        &game,
        mode,
        playing,
        hud::Feedback { gate: game.bearing(0.), ..Default::default() },
    );
    let mut renderer = ForwardRenderer::new(gpu, format, size.width, size.height)?;
    let mut boxes = Vec::new();
    game.extract(&mut boxes);
    renderer.upload(&boxes)?;
    let position = game.eye();
    let camera = Camera {
        position,
        view: Mat4::look_to_rh(position, -Vec3::Z, Vec3::Y),
        projection: Mat4::perspective_rh(68f32.to_radians(), 16. / 9., 0.035, 120.),
    };
    let mut frame = renderer.frame(&output);
    frame.begin_frame(camera)?;
    frame.execute(&RenderGraph::forward())?;
    frame.end_frame()?;
    let gpu = &renderer.gpu;
    hud.draw(gpu, &output);
    let buffer = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: u64::from(size.width * size.height * 4),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout { bytes_per_row: Some(size.width * 4), rows_per_image: None, offset: 0 },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(MapMode::Read, move |r| tx.send(r).unwrap());
    gpu.device.poll(PollType::wait_indefinitely())?;
    rx.recv()??;
    let data = buffer.slice(..).get_mapped_range()?;
    let name = match mode {
        Mode::Range => "switchyard",
        Mode::Ridge => "ridge",
        Mode::Basin => "basin",
    };
    let suffix = if playing { "-play" } else { "" };
    let output = std::fs::File::create(format!("target/{name}{suffix}.png"))?;
    let mut png = png::Encoder::new(output, size.width, size.height);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.write_header()?.write_image_data(&data)?;
    Ok(())
}
