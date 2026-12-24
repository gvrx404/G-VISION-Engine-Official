//! Interactive Jolt character preview. WASD moves, Space jumps, arrows orbit, P pauses.
#[path = "character_support/island.rs"]
mod island;
#[path = "character_support/sky.rs"]
mod sky;
#[path = "character_support/water.rs"]
mod water;
use glam::{Mat4, Quat, Vec3};
use gv_core::EngineApp;
use gv_ecs::{Transform, World};
use gv_gameplay::{
    character_physics::{step_characters_jolt_with_supports, CharacterSupports},
    CharacterMotor, MovementInput,
};
use gv_jolt::{character_motion::CapsuleMotion, Physics, RigidBody};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{BoxInstance, ForwardRenderer, GpuContext, MeshDraw};
use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

struct Simulation {
    app: EngineApp,
    physics: Physics,
    platform: RigidBody,
    world: World,
    player: gv_ecs::Entity,
    motion: CapsuleMotion,
    supports: CharacterSupports,
    island: island::Island,
    time: f32,
}

impl Simulation {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let mut physics = Physics::new().ok_or("Jolt world")?;
        let island = island::Island::build();
        physics.add_static_mesh(Vec3::ZERO, Quat::IDENTITY, &island.positions, &island.indices).ok_or("island")?;
        physics
            .add_box(Vec3::new(6., island::height(6., 0.) + 1.5, 0.), Vec3::new(0.5, 2., 5.), false)
            .ok_or("wall")?;
        physics
            .add_box(Vec3::new(-5., island::height(-5., 0.) + 0.05, 0.), Vec3::new(1., 0.25, 2.), false)
            .ok_or("step")?;
        let platform = physics
            .add_kinematic_box(Vec3::new(0., -0.5, 0.), Vec3::new(2., 0.5, 2.), Quat::IDENTITY)
            .ok_or("platform")?;
        let mut world = World::new();
        let player = world.spawn();
        world.insert(
            player,
            CharacterMotor {
                position: Vec3::new(0., 0.92, 0.),
                velocity: Vec3::ZERO,
                speed: 3.,
                jump_speed: 5.,
                grounded: true,
            },
        );
        world.insert(player, Transform::default());
        let mut app = EngineApp::new(Duration::from_secs_f64(1. / 60.));
        app.start()?;
        Ok(Self {
            app,
            physics,
            platform,
            world,
            player,
            motion: CapsuleMotion { radius: 0.3, half_height: 0.6, skin: 0.02, min_ground_normal_y: 0.7 },
            supports: CharacterSupports::default(),
            island,
            time: 0.,
        })
    }

    fn tick(&mut self, dt: Duration, input: MovementInput) -> Result<bool, Box<dyn std::error::Error>> {
        let Self { app, physics, platform, world, motion, supports, time: elapsed, .. } = self;
        let mut jump = input.jump;
        let frame = app.tick_with_fixed(dt, |time| {
            supports.capture(world, physics, motion, |_| None);
            let t = time.simulation_tick as f32 / 60.;
            let target = Vec3::new(t.sin() * 2., -0.5, 0.);
            if !physics.move_kinematic(*platform, target, Quat::IDENTITY, 1. / 60.) || !physics.step(60) {
                return Err(gv_core::EngineError::Subsystem("Jolt step failed".into()));
            }
            let frame_input = MovementInput { jump, ..input };
            jump = false;
            if !step_characters_jolt_with_supports(
                world,
                physics,
                motion,
                supports,
                time.fixed_delta.as_secs_f32(),
                0.4,
                1.,
                |_| frame_input,
                |_| None,
            ) {
                return Err(gv_core::EngineError::Subsystem("character step failed".into()));
            }
            *elapsed = time.simulation_tick as f32 / 60.;
            Ok(())
        })?;
        Ok(frame.fixed_steps > 0)
    }

    fn player_position(&self) -> Vec3 {
        self.world.get::<CharacterMotor>(self.player).unwrap().position
    }
}

struct Display {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: ForwardRenderer,
    water: water::IslandWater,
    water_offset: usize,
    water_time: f32,
    simulation: Simulation,
    keys: HashSet<KeyCode>,
    jump: bool,
    paused: bool,
    yaw: f32,
    last: Instant,
}

impl Display {
    fn new(events: &ActiveEventLoop) -> Result<Self, Box<dyn std::error::Error>> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("G-VISION Character | WASD move · Space jump · arrows orbit · P pause · R reset")
                    .with_inner_size(winit::dpi::LogicalSize::new(1000, 700)),
            )?,
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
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
        sky::configure(&mut renderer)?;
        let simulation = Simulation::new()?;
        let maps = gv_render::surface_materials::ground(Default::default()).ok_or("ground material")?;
        let (size, diffuse, normal) = (maps.size, maps.color, maps.normal);
        let sampler = wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        };
        let base = renderer.create_mesh_texture([size, size], &diffuse, &sampler)?;
        let normal = renderer.create_material_data_texture([size, size], &normal, &sampler)?;
        let water = water::IslandWater::new().ok_or("water surface")?;
        let water_offset = simulation.island.vertices.len();
        let mut vertices = simulation.island.vertices.clone();
        vertices.extend_from_slice(&water.vertices);
        let mut indices = simulation.island.indices.clone();
        let terrain_end = indices.len() as u32;
        indices.extend(water.indices.iter().map(|&i| i + water_offset as u32));
        renderer.upload_mesh_draws(
            &vertices,
            &indices,
            vec![
                MeshDraw {
                    indices: 0..terrain_end,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: Some(base),
                    normal_map: Some(normal),
                    metallic_roughness: None,
                    emissive: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: terrain_end..indices.len() as u32,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    normal_map: None,
                    metallic_roughness: None,
                    emissive: None,
                    ambient_occlusion: None,
                },
            ],
        )?;
        Ok(Self {
            window,
            surface,
            config,
            renderer,
            simulation,
            water,
            water_offset,
            water_time: 0.,
            keys: HashSet::new(),
            jump: false,
            paused: false,
            yaw: 0.7,
            last: Instant::now(),
        })
    }

    fn draw(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).min(Duration::from_millis(100));
        self.last = now;
        let pressed = |key| self.keys.contains(&key) as u8 as f32;
        self.yaw += (pressed(KeyCode::ArrowRight) - pressed(KeyCode::ArrowLeft)) * dt.as_secs_f32() * 2.;
        let forward = Vec3::new(-self.yaw.sin(), 0., -self.yaw.cos());
        let right = Vec3::new(self.yaw.cos(), 0., -self.yaw.sin());
        let direction = forward * (pressed(KeyCode::KeyW) - pressed(KeyCode::KeyS))
            + right * (pressed(KeyCode::KeyD) - pressed(KeyCode::KeyA));
        if !self.paused {
            if self.simulation.tick(dt, MovementInput { wish_direction: direction, jump: self.jump })? {
                self.jump = false;
            }
        }
        let size = self.window.inner_size();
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
            wgpu::CurrentSurfaceTexture::Success(i) | wgpu::CurrentSurfaceTexture::Suboptimal(i) => i,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.renderer.gpu.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
            wgpu::CurrentSurfaceTexture::Validation => return Err("surface validation".into()),
        };
        let mut boxes = Vec::new();
        let mut add = |center: Vec3, half: Vec3, material: [f32; 4]| {
            boxes.push(BoxInstance {
                center: center.to_array(),
                half_size: half.to_array(),
                material,
                rotation: [0., 0., 0., 1.],
            })
        };
        if self.water_time != self.simulation.time {
            self.water.update(f64::from(self.simulation.time)).ok_or("water sample")?;
            self.renderer.update_mesh_vertex_ranges(&[(self.water_offset, &self.water.vertices)])?;
            self.water_time = self.simulation.time;
        }
        add(Vec3::new(6., island::height(6., 0.) + 1.5, 0.), Vec3::new(0.5, 2., 5.), [0.55, 0.39, 0.20, 0.]);
        add(Vec3::new(-5., island::height(-5., 0.) + 0.05, 0.), Vec3::new(1., 0.25, 2.), [0.55, 0.39, 0.20, 0.]);
        let platform = self.simulation.physics.position(self.simulation.platform).ok_or("platform removed")?;
        add(platform, Vec3::new(2., 0.5, 2.), [0.05, 0.65, 0.78, 0.2]);
        let player = self.simulation.player_position();
        add(player, Vec3::new(0.3, 0.9, 0.3), [0.95, 0.28, 0.04, 0.]);
        self.renderer.upload(&boxes)?;
        let eye = player + Vec3::new(self.yaw.sin() * 7., 4., self.yaw.cos() * 7.);
        let camera = Camera {
            view: Mat4::look_at_rh(eye, player, Vec3::Y),
            projection: Mat4::perspective_rh(0.75, size.width as f32 / size.height as f32, 0.1, 100.),
            position: eye,
        };
        let view = image.texture.create_view(&Default::default());
        let mut frame = self.renderer.frame(&view);
        frame.begin_frame(camera)?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
        self.renderer.gpu.queue.present(image);
        Ok(())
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
                    eprintln!("Viewport startup failed: {error}");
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
            WindowEvent::Focused(false) => {
                display.keys.clear();
                display.jump = false;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        display.keys.insert(key);
                        if !event.repeat {
                            match key {
                                KeyCode::Escape => events.exit(),
                                KeyCode::Space => display.jump = true,
                                KeyCode::KeyP => {
                                    display.paused = !display.paused;
                                    display.jump = false;
                                }
                                KeyCode::KeyR => match Simulation::new() {
                                    Ok(sim) => {
                                        display.simulation = sim;
                                        display.jump = false;
                                    }
                                    Err(e) => {
                                        self.error = Some(e.to_string());
                                        events.exit();
                                    }
                                },
                                _ => {}
                            }
                        }
                    } else {
                        display.keys.remove(&key);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = display.draw() {
                    self.error = Some(e.to_string());
                    events.exit();
                } else {
                    display.window.request_redraw();
                }
            }
            WindowEvent::Resized(_) => display.window.request_redraw(),
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut app = App::default();
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error.into());
    }
    Ok(())
}
