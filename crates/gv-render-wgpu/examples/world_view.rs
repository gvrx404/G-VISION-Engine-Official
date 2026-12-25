//! Interactive streamed terrain viewport. WASD moves, arrows turn, Escape exits.
mod world_support;

// Periodic value noise keeps the detail texture continuous across UV repeats.
fn detail_noise(x: f64, z: f64, period: i64) -> f64 {
    let hash = |x: i64, z: i64| {
        let x = x.rem_euclid(period) as u64;
        let z = z.rem_euclid(period) as u64;
        let mut h = x.wrapping_mul(0x9e3779b185ebca87) ^ z.wrapping_mul(0xc2b2ae3d27d4eb4f);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((h ^ (h >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let ix = x.floor() as i64;
    let iz = z.floor() as i64;
    let smooth = |t: f64| t * t * (3. - 2. * t);
    let u = smooth(x - x.floor());
    let v = smooth(z - z.floor());
    let a = hash(ix, iz) * (1. - u) + hash(ix + 1, iz) * u;
    let b = hash(ix, iz + 1) * (1. - u) + hash(ix + 1, iz + 1) * u;
    a * (1. - v) + b * v
}

use glam::{DVec2, DVec3, Mat4, UVec2, Vec3};
use gv_assets::stream_pack;
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::{
    terrain_mesh::{
        TerrainBatch, TerrainBuildOptions, TerrainCacheStats, TerrainMaterial, TerrainMeshCache, TerrainUploadStats,
    },
    ForwardRenderer, GpuContext,
};
use gv_terrain::{
    quadtree::{self, LodConfig, Tile},
    region_codec, IVec2Compat, RegionId, TerrainRegion,
};
use gv_world::{
    camera_prediction::{CameraPredictor, MotionPrediction, PredictionConfig},
    region_entry, WorldStream,
};
use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use wgpu::*;
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

struct Display {
    window: Arc<Window>,
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    renderer: ForwardRenderer,
    texture: gv_render_wgpu::MeshTexture,
    ground_normal: gv_render_wgpu::MeshTexture,
    profiler: Option<WorldGpuProfiler>,
    tree_meshes: Vec<gv_render_wgpu::instanced_mesh::InstancedMesh>,
    tree_signature: Option<u64>,
    grass_meshes: Vec<gv_render_wgpu::instanced_mesh::InstancedMesh>,
}

fn gpu_timing_requested() -> bool {
    std::env::args().any(|a| a == "--gpu-timing" || a == "--gpu-json")
}

fn json_string(value: &str) -> String {
    let mut result = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            c if c <= '\u{1f}' => {
                use std::fmt::Write;
                let _ = write!(result, "\\u{:04x}", c as u32);
            }
            c => result.push(c),
        }
    }
    result.push('"');
    result
}

struct WorldGpuProfiler {
    queries: QuerySet,
    resolve: Buffer,
    readback: Buffer,
    samples: Vec<f64>,
}

impl WorldGpuProfiler {
    fn new(gpu: &GpuContext) -> Result<Self, Box<dyn std::error::Error>> {
        if !gpu.device.features().contains(Features::TIMESTAMP_QUERY) {
            return Err("GPU timestamp queries unavailable on this adapter".into());
        }
        let queries = gpu.device.create_query_set(&QuerySetDescriptor {
            label: Some("world timestamps"),
            ty: QueryType::Timestamp,
            count: 2,
        });
        let resolve = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("world timestamp resolve"),
            size: 16,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("world timestamp readback"),
            size: 16,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { queries, resolve, readback, samples: Vec::new() })
    }

    fn read(&mut self, gpu: &GpuContext) -> Result<f64, Box<dyn std::error::Error>> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, 16);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        self.readback.slice(..).map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let timeout = std::time::Duration::from_secs(20);
        gpu.device.poll(PollType::Wait { submission_index: None, timeout: Some(timeout) })?;
        rx.recv_timeout(timeout)??;
        let data = self.readback.slice(..).get_mapped_range()?;
        let ticks = bytemuck::cast_slice::<u8, u64>(&data);
        let timing = gpu.timestamp_duration(ticks[0], ticks[1]);
        drop(data);
        self.readback.unmap();
        let ms = timing.ok_or("invalid GPU timestamp measurement")?.as_secs_f64() * 1000.;
        Ok(ms)
    }
}

impl Display {
    fn new(events: &ActiveEventLoop) -> Result<Self, Box<dyn std::error::Error>> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("G-VISION World View | WASD move · X add zone · C remove zone · V/R undo/redo · F7/F8 save/load · Esc exit")
                    .with_inner_size(winit::dpi::LogicalSize::new(1152, 648)),
            )?,
        );
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(window.clone())?;
        let gpu_timing = gpu_timing_requested();
        let gpu = GpuContext::request_profiled(instance, Some(&surface), gpu_timing)?;
        let profiler = if gpu_timing { Some(WorldGpuProfiler::new(&gpu)?) } else { None };
        if gpu_timing {
            eprintln!("World View GPU adapter: {}", gpu.adapter_name());
        }
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("surface unavailable")?;
        if let Some(format) = surface.get_capabilities(&gpu.adapter).formats.into_iter().find(|f| f.is_srgb()) {
            config.format = format;
        }
        surface.configure(&gpu.device, &config);
        let mut renderer = ForwardRenderer::new(gpu, config.format, config.width, config.height)?;
        renderer.set_distance_fog_density(0.000003)?;
        renderer.set_shadow_bias(0.003)?;
        renderer.set_shadow_filter_radius(2)?;
        let maps = gv_render::surface_materials::ground(Default::default()).ok_or("ground material")?;
        let (size, ground, normal) = (maps.size, maps.color, maps.normal);
        let sampler = SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        };
        let texture = renderer.create_mesh_texture([size, size], &ground, &sampler)?;
        let mut needles = Vec::with_capacity(256 * 256 * 4);
        for z in 0..256 {
            for x in 0..256 {
                let u = f64::from(x) / 256.;
                let v = f64::from(z) / 256.;
                let clusters = detail_noise(u * 16., v * 16., 16);
                let grain = detail_noise(u * 96., v * 96., 96);
                let stripe = (std::f64::consts::TAU * (u * 48. + v * 24.)).sin().abs();
                let value = (95. + 75. * clusters + 45. * grain + 30. * stripe) as u8;
                needles.extend([value, value, value, 255]);
            }
        }
        let ground_normal = renderer.create_material_data_texture([size, size], &normal, &sampler)?;
        let prototypes = tree_prototypes();
        let mut tree_meshes = Vec::new();
        for variant in prototypes.iter().take(2) {
            for prototype in variant {
                let vertices: Vec<_> = prototype
                    .vertices
                    .iter()
                    .map(|v| gv_render_wgpu::instanced_mesh::InstanceVertex {
                        position: v.position,
                        normal: v.normal,
                        color: [v.material[0], v.material[1], v.material[2], 1.],
                        uv: v.uv,
                    })
                    .collect();
                let mut mesh = gv_render_wgpu::instanced_mesh::InstancedMesh::new(
                    &renderer.gpu,
                    &vertices,
                    &prototype.indices,
                    8192,
                    TextureFormat::Rgba16Float,
                    TextureFormat::Depth32Float,
                )?;
                mesh.set_texture(&renderer.gpu, 256, 256, &needles, 0.)?;
                tree_meshes.push(mesh);
            }
        }
        let mut grass_meshes = Vec::new();
        for variant in 0..2 {
            let (vertices, indices) = grass_prototype(variant);
            let mut mesh = gv_render_wgpu::instanced_mesh::InstancedMesh::new(
                &renderer.gpu,
                &vertices,
                &indices,
                65536,
                TextureFormat::Rgba16Float,
                TextureFormat::Depth32Float,
            )?;
            mesh.set_texture(&renderer.gpu, 256, 256, &needles, 0.)?;
            grass_meshes.push(mesh);
        }
        Ok(Self {
            window,
            surface,
            config,
            renderer,
            texture,
            ground_normal,
            profiler,
            tree_meshes,
            tree_signature: None,
            grass_meshes,
        })
    }
}

struct App {
    world: WorldStream,
    vegetation: gv_world::vegetation::VegetationCache,
    vegetation_history: gv_world::vegetation::VegetationHistory,
    tree_batches: gv_world::vegetation::HistoryBatches,
    tree_signature: u64,
    trees_dirty: bool,
    exclusions: Vec<gv_world::vegetation::Exclusion>,
    exclusion_undo: Vec<Vec<gv_world::vegetation::Exclusion>>,
    exclusion_redo: Vec<Vec<gv_world::vegetation::Exclusion>>,
    vegetation_edits: Vec<gv_terrain::RegionId>,
    terrain_ready: bool,
    grass_cells: BTreeMap<(i32, i32), Vec<gv_render_wgpu::instanced_mesh::MeshInstance>>,
    grass_upload_dirty: bool,
    grass_anchor: Option<(i32, i32)>,
    visible_vegetation: usize,
    last_visibility: Instant,
    frame_ms: f64,
    benchmark: Option<Vec<f64>>,
    traverse_benchmark: bool,
    traverse_work_ms: Vec<[f64; 8]>,
    benchmark_started: Option<Instant>,
    last_present: Option<Instant>,
    drawn_trees: usize,
    cache: TerrainMeshCache,
    cache_stats: TerrainCacheStats,
    uploaded: Option<TerrainBatch>,
    terrain_output: TerrainBatch,
    upload_stats: TerrainUploadStats,
    lod: LodConfig,
    lod_selector: quadtree::LodSelector,
    display: Option<Display>,
    keys: HashSet<KeyCode>,
    eye: DVec3,
    yaw: f64,
    pitch: f64,
    mouse_look: bool,
    flying: bool,
    flight_collision: bool,
    camera_speed: f64,
    bookmarks: gv_world::camera_bookmarks::CameraBookmarks,
    last: Instant,
    predictor: CameraPredictor,
    recording: Option<(std::io::BufWriter<std::fs::File>, Instant, std::path::PathBuf)>,
    last_stats: Instant,
    tiles: Vec<Tile>,
    frames: u32,
    smoke: bool,
    smoke_edited: bool,
    error: Option<String>,
    undo: Vec<(gv_terrain::deformation::EditTransaction, [f64; 2], [f64; 2])>,
    redo: Vec<(gv_terrain::deformation::EditTransaction, [f64; 2], [f64; 2])>,
    brush_radius: u32,
    brush_strength: f32,
}

const EDIT_FILE: &str = "target/world-view-edits.gvhe";
const EXCLUSION_FILE: &str = "target/world-view-exclusions.txt";
const BOOKMARK_FILE: &str = "target/world-view-camera-bookmarks.txt";
const REGION_SIDE: u32 = 65;

fn adjust_camera_speed(speed: f64, delta: MouseScrollDelta) -> f64 {
    let steps = match delta {
        MouseScrollDelta::LineDelta(_, y) => f64::from(y),
        MouseScrollDelta::PixelDelta(position) => position.y / 40.,
    };
    if !steps.is_finite() || !speed.is_finite() {
        return 12.;
    }
    (speed * 1.25_f64.powf(steps.clamp(-8., 8.))).clamp(1., 200.)
}

fn grass_cell_overlaps(cell: (i32, i32), min: [f64; 2], max: [f64; 2]) -> bool {
    let lo = [f64::from(cell.0) * 16., f64::from(cell.1) * 16.];
    (0..2).all(|i| lo[i] <= max[i] + 1. && lo[i] + 16. >= min[i] - 1.)
}

impl App {
    fn camera_bookmark(&mut self, slot: usize, save: bool) {
        use gv_world::camera_bookmarks::CameraBookmark;
        if save {
            self.bookmarks[slot] = Some(CameraBookmark {
                position: self.eye,
                yaw: self.yaw,
                pitch: self.pitch,
                speed: self.camera_speed,
                flying: self.flying,
                collision: self.flight_collision,
            });
            eprintln!("Saved camera bookmark {}", slot + 1);
        } else if let Some(b) = self.bookmarks[slot] {
            if !(-50. ..178.).contains(&b.position.x)
                || !(-50. ..178.).contains(&b.position.z)
                || !b.position.as_vec3().is_finite()
                || !(1. ..=200.).contains(&b.speed)
                || b.pitch.abs() > 1.4
            {
                eprintln!("Bookmark is outside the World View camera limits");
                return;
            }
            self.eye = b.position;
            if !b.flying {
                if let Some(height) = self.world.height(self.eye.x, self.eye.z) {
                    self.eye.y = height + 3.;
                }
            }
            self.yaw = b.yaw.rem_euclid(std::f64::consts::TAU);
            self.pitch = b.pitch;
            self.camera_speed = b.speed;
            self.flying = b.flying;
            self.flight_collision = b.collision;
            self.predictor.reset();
            self.vegetation_history.reset();
            self.trees_dirty = true;
            self.last = Instant::now();
            eprintln!("Restored camera bookmark {}", slot + 1);
        }
    }

    fn bookmark_file(&mut self, save: bool) {
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            if save {
                let text = gv_world::camera_bookmarks::encode(&self.bookmarks).ok_or("invalid bookmarks")?;
                std::fs::create_dir_all("target")?;
                let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
                let path = std::path::Path::new(BOOKMARK_FILE);
                let temp = path.with_extension(format!("{}.{}.tmp", std::process::id(), stamp));
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
                let result = (|| -> std::io::Result<()> {
                    file.write_all(text.as_bytes())?;
                    file.sync_all()?;
                    drop(file);
                    std::fs::rename(&temp, path)
                })();
                if result.is_err() {
                    let _ = std::fs::remove_file(&temp);
                }
                result?;
            } else {
                use std::io::Read;
                let mut text = String::new();
                std::fs::File::open(BOOKMARK_FILE)?.take(4097).read_to_string(&mut text)?;
                self.bookmarks = gv_world::camera_bookmarks::decode(&text).ok_or("invalid bookmark file")?;
            }
            eprintln!("Camera bookmarks {} {BOOKMARK_FILE}", if save { "saved to" } else { "loaded from" });
            Ok(())
        })();
        if let Err(error) = result {
            eprintln!("Camera bookmarks: {error}");
        }
    }
    fn flight_position(&self, next: DVec3) -> DVec3 {
        if !self.flight_collision {
            return next;
        }
        let delta = next - self.eye;
        let distance = delta.length();
        let mut position = next;
        if distance > 0. {
            if let Some(hit) = self.world.raycast_terrain(self.eye, delta, distance + 0.3) {
                position = self.eye + delta / distance * (hit.distance - 0.3).clamp(0., distance);
            }
        }
        if let Some(height) = self.world.height(position.x, position.z) {
            position.y = position.y.max(height + 0.3);
        }
        position
    }
    fn mouse_capture(&mut self, enabled: bool) {
        self.mouse_look = enabled;
        if let Some(display) = &self.display {
            let window = &display.window;
            if enabled {
                let captured = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                    .is_ok();
                window.set_cursor_visible(!captured);
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
            }
        }
    }
    /// Remove cached grass cells whose height samples may overlap changed terrain.
    fn invalidate_grass(&mut self, min: [f64; 2], max: [f64; 2]) {
        self.grass_cells.retain(|&cell, _| !grass_cell_overlaps(cell, min, max));
        self.grass_upload_dirty = true;
    }

    fn add_exclusion(&mut self) {
        let mut zones = self.exclusions.clone();
        zones.push(gv_world::vegetation::Exclusion {
            min: [self.eye.x - 4., self.eye.z - 4.],
            max: [self.eye.x + 4., self.eye.z + 4.],
        });
        self.set_exclusions(zones);
    }

    fn set_exclusions(&mut self, zones: Vec<gv_world::vegetation::Exclusion>) {
        if self.vegetation.set_exclusions(&self.world, zones.clone()) {
            if self.exclusion_undo.len() == 32 {
                self.exclusion_undo.remove(0);
            }
            self.exclusion_undo.push(std::mem::replace(&mut self.exclusions, zones));
            self.exclusion_redo.clear();
            self.trees_dirty = true;
            eprintln!("Vegetation exclusion zones: {}", self.exclusions.len());
        } else {
            eprintln!("Invalid vegetation exclusion zones");
        }
    }

    fn navigate_exclusions(&mut self, redo: bool) {
        let history = if redo { &mut self.exclusion_redo } else { &mut self.exclusion_undo };
        let Some(zones) = history.pop() else {
            return;
        };
        if self.vegetation.set_exclusions(&self.world, zones.clone()) {
            let previous = std::mem::replace(&mut self.exclusions, zones);
            let destination = if redo { &mut self.exclusion_undo } else { &mut self.exclusion_redo };
            destination.push(previous);
            self.trees_dirty = true;
            eprintln!("Vegetation exclusion zones: {}", self.exclusions.len());
        } else {
            history.push(zones);
        }
    }

    fn exclusion_file(&mut self, save: bool) {
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            if save {
                let text =
                    gv_world::vegetation::encode_exclusions(&self.exclusions).ok_or("invalid or oversized zones")?;
                std::fs::create_dir_all("target")?;
                let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
                let path = std::path::Path::new(EXCLUSION_FILE);
                let temp = path.with_extension(format!("{}.{}.tmp", std::process::id(), stamp));
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
                let saved = (|| -> std::io::Result<()> {
                    file.write_all(text.as_bytes())?;
                    file.sync_all()?;
                    drop(file);
                    std::fs::rename(&temp, path)
                })();
                if saved.is_err() {
                    let _ = std::fs::remove_file(&temp);
                }
                saved?;
                eprintln!("Saved vegetation zones to {EXCLUSION_FILE}");
            } else {
                use std::io::Read;
                let mut text = String::new();
                std::fs::File::open(EXCLUSION_FILE)?.take(1_048_577).read_to_string(&mut text)?;
                if text.len() > 1_048_576 {
                    return Err("exclusion file exceeds size limit".into());
                }
                let zones = gv_world::vegetation::decode_exclusions(&text).ok_or("invalid exclusion file")?;
                self.set_exclusions(zones);
                eprintln!("Loaded vegetation zones from {EXCLUSION_FILE}");
            }
            Ok(())
        })();
        if let Err(error) = result {
            eprintln!("Vegetation exclusions: {error}");
        }
    }
    fn toggle_recording(&mut self) {
        if let Some((mut writer, _, path)) = self.recording.take() {
            match writer.flush() {
                Ok(()) => eprintln!("Camera recording saved to {}", path.display()),
                Err(error) => eprintln!("Camera recording failed: {error}"),
            }
        } else {
            let result = (|| -> std::io::Result<_> {
                std::fs::create_dir_all("target")?;
                let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(std::io::Error::other)?.as_nanos();
                let path = std::path::PathBuf::from(format!("target/world-view-camera-{stamp}.csv"));
                let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
                let mut writer = std::io::BufWriter::new(file);
                writeln!(writer, "seconds,x,z")?;
                Ok((writer, Instant::now(), path))
            })();
            match result {
                Ok(recording) => {
                    eprintln!("Recording camera to {}", recording.2.display());
                    self.recording = Some(recording);
                }
                Err(error) => eprintln!("Could not start camera recording: {error}"),
            }
        }
    }
    fn save_or_load(&mut self, save: bool) {
        let result = if save {
            std::fs::create_dir_all("target").and_then(|_| self.world.save_edits(std::path::Path::new(EDIT_FILE)))
        } else {
            self.world.load_edits(std::path::Path::new(EDIT_FILE), 1_000_000).map(|_| {
                self.vegetation.invalidate_all(&self.world);
                self.cache.clear();
                self.terrain_ready = false;
                self.grass_cells.clear();
                self.grass_upload_dirty = true;
                self.undo.clear();
                self.redo.clear();
            })
        };
        let message = match result {
            Ok(()) => {
                if save {
                    "Edits saved".to_owned()
                } else {
                    "Edits loaded".to_owned()
                }
            }
            Err(e) => format!("Edit file error: {e}"),
        };
        if let Some(display) = &self.display {
            display.window.set_title(&format!("G-VISION World View | {message} | F6 save · F9 load"));
        }
        self.last_stats = Instant::now() + std::time::Duration::from_secs(5);
    }
    fn raise_terrain(&mut self) {
        if let Some((x, z)) = self.aimed_terrain() {
            self.raise_at(x, z);
        }
    }

    fn aimed_terrain(&self) -> Option<(i64, i64)> {
        let direction =
            DVec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), -self.yaw.cos() * self.pitch.cos());
        let hit = self.world.raycast_terrain(self.eye, direction, 40.)?;
        Some((hit.position.x.round() as i64, hit.position.z.round() as i64))
    }

    fn smooth_terrain(&mut self) {
        if let Some((x, z)) = self.aimed_terrain() {
            if let Some(edit) = self.world.smooth_brush((x, z), self.brush_radius, self.brush_strength * 0.75) {
                self.record_terrain_edit(x, z, edit);
            }
        }
    }

    fn flatten_terrain(&mut self) {
        if let Some((x, z)) = self.aimed_terrain() {
            if let Some(height) = self.world.height(x as f64, z as f64) {
                if let Some(edit) = self.world.flatten_brush((x, z), self.brush_radius, height, self.brush_strength) {
                    self.record_terrain_edit(x, z, edit);
                }
            }
        }
    }

    fn raise_at(&mut self, x: i64, z: i64) {
        self.lift_at(x, z, self.brush_strength);
    }

    fn lift_at(&mut self, x: i64, z: i64, lift: f32) {
        if let Some(edit) = self.world.brush((x, z), self.brush_radius, lift) {
            self.record_terrain_edit(x, z, edit);
        }
    }

    fn record_terrain_edit(
        &mut self,
        x: i64,
        z: i64,
        (transaction, changed): (gv_terrain::deformation::EditTransaction, Vec<gv_terrain::RegionId>),
    ) {
        if transaction.is_empty() {
            return;
        }
        self.vegetation_edits.extend(changed);
        let radius = f64::from(self.brush_radius);
        let min = [x as f64 - radius, z as f64 - radius];
        let max = [x as f64 + radius, z as f64 + radius];
        self.cache.invalidate(min, max);
        self.terrain_ready = false;
        self.invalidate_grass(min, max);
        if self.undo.len() == 32 {
            self.undo.remove(0);
        }
        self.undo.push((transaction, min, max));
        self.redo.clear();
    }

    fn navigate_terrain(&mut self, redo: bool) {
        let source = if redo { &mut self.redo } else { &mut self.undo };
        if let Some((transaction, min, max)) = source.pop() {
            if let Some((inverse, changed)) = self.world.apply_transaction(transaction) {
                self.vegetation_edits.extend(changed);
                self.cache.invalidate(min, max);
                self.terrain_ready = false;
                self.invalidate_grass(min, max);
                let destination = if redo { &mut self.undo } else { &mut self.redo };
                if destination.len() == 32 {
                    destination.remove(0);
                }
                destination.push((inverse, min, max));
            }
        }
    }
    fn draw(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let now = Instant::now();
        let sample_dt = (now - self.last).as_secs_f64();
        let dt = sample_dt.min(0.05);
        self.last = now;
        if self.traverse_benchmark {
            let phase = f64::from(self.frames.saturating_sub(30)) * std::f64::consts::TAU / 120.;
            let x = 32. + 64. * phase.sin();
            let z = 72. + 48. * (1. - phase.cos());
            if let Some(height) = self.world.height(x, z) {
                self.eye = DVec3::new(x, height + 3., z);
            }
        }
        let held = |k| f64::from(u8::from(self.keys.contains(&k)));
        self.yaw += (held(KeyCode::ArrowRight) - held(KeyCode::ArrowLeft)) * dt * 1.5;
        self.pitch = (self.pitch + (held(KeyCode::ArrowUp) - held(KeyCode::ArrowDown)) * dt).clamp(-1.4, 1.4);
        let forward = if self.flying {
            DVec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), -self.yaw.cos() * self.pitch.cos())
        } else {
            DVec3::new(self.yaw.sin(), 0., -self.yaw.cos())
        };
        let right = DVec3::new(self.yaw.cos(), 0., self.yaw.sin());
        let vertical = if self.flying { DVec3::Y * (held(KeyCode::KeyE) - held(KeyCode::KeyQ)) } else { DVec3::ZERO };
        let move_by = forward * (held(KeyCode::KeyW) - held(KeyCode::KeyS))
            + right * (held(KeyCode::KeyD) - held(KeyCode::KeyA))
            + vertical;
        if let Some(direction) = move_by.try_normalize() {
            let boost = if self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight) {
                4.
            } else {
                1.
            };
            let mut next = self.eye + direction * dt * self.camera_speed * boost;
            next.x = next.x.clamp(-50., 177.999);
            next.z = next.z.clamp(-50., 177.999);
            if self.flying {
                self.eye = self.flight_position(next);
            } else if let Some(h) = self.world.height(next.x, next.z) {
                self.eye = DVec3::new(next.x, h + 3., next.z);
            }
        }
        let predicted = match self.predictor.sample(DVec2::new(self.eye.x, self.eye.z), sample_dt) {
            Some(MotionPrediction::Tracking(p)) => Some(DVec3::new(p.x, self.eye.y, p.y)),
            _ => None,
        };
        if let Some((writer, started, _)) = self.recording.as_mut() {
            writeln!(writer, "{:.9},{},{}", started.elapsed().as_secs_f64(), self.eye.x, self.eye.z)?;
            if self.frames.is_multiple_of(60) {
                writer.flush()?;
            }
        }
        let changes = self
            .world
            .update_with_activation_budget(self.eye, predicted, 8, 8, Some(std::time::Duration::from_millis(2)))
            .ok_or("invalid camera")?;
        for (region, reason) in &changes.failure_details {
            eprintln!("World streaming: {region:?}: {reason:?}");
        }
        if !changes.loaded.is_empty() || !changes.unloaded.is_empty() {
            let span = f64::from(REGION_SIDE - 1);
            for id in changes.loaded.iter().chain(&changes.unloaded) {
                let min = [f64::from(id.0.x) * span, f64::from(id.0.y) * span];
                let max = [min[0] + span, min[1] + span];
                self.cache.invalidate(min, max);
                self.invalidate_grass(min, max);
            }
            self.terrain_ready = false;
        }
        self.vegetation_edits.sort_unstable_by_key(|id| (id.0.x, id.0.y));
        self.vegetation_edits.dedup();
        let vegetation_update =
            self.vegetation.update_near(&self.world, &changes, &self.vegetation_edits, 2, self.eye, |x, z| {
                world_support::noise(x * 0.025, z * 0.025).clamp(0., 1.)
            });
        self.vegetation_edits.clear();
        if self.trees_dirty
            || vegetation_update.rebuilt > 0
            || !changes.unloaded.is_empty()
            || now.duration_since(self.last_visibility) >= std::time::Duration::from_millis(500)
        {
            if let Some(batches) = self.vegetation_history.update_hysteretic(
                &self.vegetation,
                self.eye,
                DVec3::ZERO,
                &[30., 70.],
                200.,
                4.,
            ) {
                use std::hash::{Hash, Hasher};
                let mut hash = std::collections::hash_map::DefaultHasher::new();
                for (key, batch) in &batches {
                    key.hash(&mut hash);
                    for item in batch {
                        if !(-64. ..192.).contains(&item.current.position[0])
                            || !(-64. ..192.).contains(&item.current.position[2])
                        {
                            continue;
                        }
                        item.current.position.map(f32::to_bits).hash(&mut hash);
                        item.current.rotation.map(f32::to_bits).hash(&mut hash);
                        item.current.scale.to_bits().hash(&mut hash);
                        item.valid.hash(&mut hash);
                        if item.valid {
                            item.previous.position.map(f32::to_bits).hash(&mut hash);
                            item.previous.rotation.map(f32::to_bits).hash(&mut hash);
                            item.previous.scale.to_bits().hash(&mut hash);
                        }
                    }
                }
                let signature = hash.finish();
                if signature != self.tree_signature {
                    self.tree_signature = signature;
                    self.tree_batches = batches;
                }
                self.visible_vegetation = self.tree_batches.values().map(Vec::len).sum();
            }
            self.last_visibility = now;
            self.trees_dirty = false;
        }
        let d = self.display.as_mut().ok_or("no display")?;
        let grass_anchor = ((self.eye.x / 16.).floor() as i32, (self.eye.z / 16.).floor() as i32);
        if self.grass_anchor != Some(grass_anchor) {
            self.grass_anchor = Some(grass_anchor);
            self.grass_upload_dirty = true;
        }
        let grass_sync_start = Instant::now();
        let mut grass_sync_ms = 0.;
        if self.grass_upload_dirty && self.world.resident_count() >= 49 {
            let center = DVec2::new(f64::from(grass_anchor.0) * 16. + 8., f64::from(grass_anchor.1) * 16. + 8.);
            let mut groups = [Vec::new(), Vec::new()];
            self.grass_cells.retain(|&(x, z), _| (x - grass_anchor.0).abs() <= 7 && (z - grass_anchor.1).abs() <= 7);
            for z in grass_anchor.1 - 6..=grass_anchor.1 + 6 {
                for x in grass_anchor.0 - 6..=grass_anchor.0 + 6 {
                    self.grass_cells.entry((x, z)).or_insert_with(|| grass_placements(&self.world, (x, z)));
                }
            }
            for instance in self.grass_cells.values().flatten().copied() {
                if DVec2::new(f64::from(instance.position[0]), f64::from(instance.position[2])).distance(center) > 88. {
                    continue;
                }
                let variant = ((instance.position[0].to_bits() ^ instance.position[2].to_bits()) & 1) as usize;
                groups[variant].push(instance);
            }
            for (mesh, group) in d.grass_meshes.iter_mut().zip(groups) {
                mesh.upload(&d.renderer.gpu.queue, &group)?;
            }
            self.grass_upload_dirty = false;
            grass_sync_ms = grass_sync_start.elapsed().as_secs_f64() * 1000.;
        }
        for mesh in &d.grass_meshes {
            mesh.set_distance_fade(&d.renderer.gpu.queue, Some(([self.eye.x as f32, self.eye.z as f32], 52., 76.)))?;
        }
        let tree_sync_start = Instant::now();
        let mut tree_sync_ms = 0.;
        if d.tree_signature != Some(self.tree_signature) {
            let mut groups: Vec<Vec<gv_world::vegetation::DrawHistory>> = vec![Vec::new(); d.tree_meshes.len()];
            self.drawn_trees = 0;
            for ((_, lod), history) in &self.tree_batches {
                for item in history {
                    let p = item.current.position;
                    if !(-64. ..192.).contains(&p[0]) || !(-64. ..192.).contains(&p[2]) {
                        continue;
                    }
                    let variant = ((p[0].to_bits() ^ p[2].to_bits()) as usize) % 2;
                    groups[variant * 3 + (*lod).min(2)].push(*item);
                    self.drawn_trees += 1;
                }
            }
            for (mesh, group) in d.tree_meshes.iter_mut().zip(groups) {
                mesh.upload_vegetation(&d.renderer.gpu.queue, &group)?;
            }
            d.tree_signature = Some(self.tree_signature);
            tree_sync_ms = tree_sync_start.elapsed().as_secs_f64() * 1000.;
        }
        if now >= self.last_stats + std::time::Duration::from_secs(1) {
            let stats = self.world.stats();
            let terrain_batch_bytes = self
                .uploaded
                .as_ref()
                .map_or(0, TerrainBatch::capacity_bytes)
                .saturating_add(self.terrain_output.capacity_bytes());
            let stream_scratch_bytes = self.world.update_scratch_capacity_bytes();
            d.window.set_title(&format!(
                "G-VISION World View | {:.1} ms/frame | resident {} · pending {} · retrying {} | terrain {:.1} MiB · stream scratch {:.1} KiB · mesh cache {:.1} MiB · batches {:.1} MiB | tile cache {} hit / {} new | vegetation visible {} | upload {} KiB / {} spans | brush {} m · {:.1} strength | camera {:.1} m/s · {} | F10 capture {}",
                self.frame_ms, stats.resident, stats.pending, stats.retrying, self.world.resident_terrain_bytes() as f64 / 1_048_576., stream_scratch_bytes as f64 / 1024., self.cache.array_capacity_bytes() as f64 / 1_048_576., terrain_batch_bytes as f64 / 1_048_576., self.cache_stats.hits, self.cache_stats.generated, self.visible_vegetation, self.upload_stats.bytes / 1024, self.upload_stats.spans, self.brush_radius, self.brush_strength, self.camera_speed, if self.flying { if self.flight_collision { "flight collision on" } else { "flight collision off" } } else { "ground" }, if self.recording.is_some() { "ON" } else { "OFF" }
            ));
            self.last_stats = now;
        }
        let size = d.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        if (size.width, size.height) != (d.config.width, d.config.height) {
            d.renderer.resize(size.width, size.height)?;
            d.config.width = size.width;
            d.config.height = size.height;
            d.surface.configure(&d.renderer.gpu.device, &d.config);
            self.lod.viewport_height = size.height;
        }
        let lod_start = Instant::now();
        let tiles =
            self.lod_selector.select_stable(self.lod, self.eye, self.lod.size * 0.0025).ok_or("LOD budget")?.to_vec();
        let lod_ms = lod_start.elapsed().as_secs_f64() * 1000.;
        let mesh_start = Instant::now();
        let mut stages = [0.; 5];
        stages[3] = tree_sync_ms;
        stages[4] = grass_sync_ms;
        if (tiles != self.tiles || !self.terrain_ready) && self.world.resident_count() >= 49 {
            let base = self
                .cache
                .update_into(
                    &mut self.terrain_output,
                    &tiles,
                    |x, z| self.world.height(x, z).unwrap_or(f64::NAN),
                    material,
                )
                .map(|mut stats| {
                    stats.evicted += self.cache.trim_inactive_to_bytes(&tiles, 64 * 1024 * 1024);
                    self.cache_stats = stats;
                    for vertex in &mut self.terrain_output.vertices {
                        vertex.uv_normal = vertex.uv;
                        vertex.map_factors[0] = 0.75;
                    }
                });
            stages[0] = mesh_start.elapsed().as_secs_f64() * 1000.;
            if base.is_some() {
                let upload_start = Instant::now();
                let update = match &self.uploaded {
                    Some(previous) => self.terrain_output.update_vertices_with_stats(previous, &mut d.renderer)?,
                    None => None,
                };
                let updated = update.is_some();
                if self.smoke
                    && self.smoke_edited
                    && !updated
                    && self.uploaded.as_ref().is_some_and(|previous| previous.indices == self.terrain_output.indices)
                {
                    return Err("smoke terrain edit unexpectedly replaced GPU buffers".into());
                }
                if !updated {
                    let draws = self
                        .terrain_output
                        .tiles
                        .iter()
                        .map(|(_, range)| gv_render_wgpu::MeshDraw {
                            indices: range.clone(),
                            alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                            base_color: Some(d.texture.clone()),
                            metallic_roughness: None,
                            emissive: None,
                            normal_map: Some(d.ground_normal.clone()),
                            ambient_occlusion: None,
                        })
                        .collect();
                    d.renderer.upload_mesh_draws(&self.terrain_output.vertices, &self.terrain_output.indices, draws)?;
                }
                self.upload_stats = update.unwrap_or(TerrainUploadStats {
                    spans: 1,
                    vertices: self.terrain_output.vertices.len(),
                    bytes: self.terrain_output.vertices.len() * std::mem::size_of::<gv_render_wgpu::MeshVertex>(),
                });
                self.terrain_ready = true;
                self.tiles = tiles;
                if let Some(previous) = self.uploaded.as_mut() {
                    std::mem::swap(previous, &mut self.terrain_output);
                } else {
                    self.uploaded = Some(std::mem::take(&mut self.terrain_output));
                }
                stages[2] = upload_start.elapsed().as_secs_f64() * 1000.;
            }
        }
        if self.traverse_benchmark && self.frames >= 30 {
            self.traverse_work_ms.push([
                now.elapsed().as_secs_f64() * 1000.,
                lod_ms,
                stages[0],
                stages[1],
                stages[2],
                stages[3],
                stages[4],
                mesh_start.elapsed().as_secs_f64() * 1000.,
            ]);
        }
        let image = match d.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(i) | CurrentSurfaceTexture::Suboptimal(i) => i,
            CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated => {
                d.surface.configure(&d.renderer.gpu.device, &d.config);
                return Ok(());
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return Ok(()),
            CurrentSurfaceTexture::Validation => return Err("surface validation".into()),
        };
        let view = image.texture.create_view(&Default::default());
        let eye = self.eye.as_vec3();
        let dir = Vec3::new(
            (self.yaw.sin() * self.pitch.cos()) as f32,
            self.pitch.sin() as f32,
            (-self.yaw.cos() * self.pitch.cos()) as f32,
        );
        let camera_view = Mat4::look_to_rh(eye, dir, Vec3::Y);
        let projection = Mat4::perspective_rh(0.9, size.width as f32 / size.height as f32, 0.1, 500.);
        let mut frame = d.renderer.frame(&view);
        frame.set_foliage(d.tree_meshes.iter().chain(&d.grass_meshes))?;
        if let Some(profiler) = &d.profiler {
            frame.set_timestamps(&profiler.queries)?;
        }
        frame.begin_frame(Camera { view: camera_view, projection, position: eye })?;
        frame.execute(&RenderGraph::forward())?;
        frame.end_frame()?;
        if let Some(profiler) = &mut d.profiler {
            let ms = profiler.read(&d.renderer.gpu)?;
            if self.frames >= 30 {
                profiler.samples.push(ms);
            }
        }
        d.renderer.gpu.queue.present(image);
        let presented = Instant::now();
        if let Some(previous) = self.last_present.replace(presented) {
            let interval_ms = presented.duration_since(previous).as_secs_f64() * 1000.;
            self.frame_ms += (interval_ms - self.frame_ms) * 0.1;
            if self.frames >= 30 {
                if let Some(samples) = &mut self.benchmark {
                    samples.push(interval_ms);
                }
            }
        }
        self.frames += 1;
        Ok(())
    }
}

fn grass_prototype(variant: u32) -> (Vec<gv_render_wgpu::instanced_mesh::InstanceVertex>, Vec<u32>) {
    use gv_render_wgpu::instanced_mesh::InstanceVertex;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for blade in 0..5 {
        let angle = (blade as f32 * 2.39996 + variant as f32 * 0.8).sin_cos();
        let side = Vec3::new(angle.1, 0., angle.0) * 0.025;
        let root = Vec3::new(angle.0, 0., angle.1) * 0.085;
        let tip = root + Vec3::Y * (0.28 + blade as f32 * 0.027) + Vec3::new(-angle.0, 0., angle.1) * 0.12;
        let normal = (tip - root).cross(side).normalize_or_zero().to_array();
        let base = vertices.len() as u32;
        for (point, uv) in [(root - side, [0., 0.]), (root + side, [1., 0.]), (tip, [0.5, 1.])] {
            vertices.push(InstanceVertex {
                position: point.to_array(),
                normal,
                uv,
                color: [0.12, 0.26 + variant as f32 * 0.025, 0.045, 1.],
            });
        }
        indices.extend([base, base + 1, base + 2]);
    }
    (vertices, indices)
}

fn grass_placements(world: &WorldStream, cell: (i32, i32)) -> Vec<gv_render_wgpu::instanced_mesh::MeshInstance> {
    use gv_render_wgpu::instanced_mesh::MeshInstance;
    let random = |x: i32, z: i32, seed: u64| {
        let mut h = (x as u64).wrapping_mul(0x9e3779b185ebca87) ^ (z as u64).wrapping_mul(0xc2b2ae3d27d4eb4f) ^ seed;
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        ((h ^ (h >> 27)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut placements = Vec::new();
    for z in (cell.1 * 16).max(-64)..((cell.1 + 1) * 16).min(192) {
        for x in (cell.0 * 16).max(-64)..((cell.0 + 1) * 16).min(192) {
            let patch = world_support::noise(f64::from(x) * 0.06, f64::from(z) * 0.06);
            if random(x, z, 9) > patch * 0.65 {
                continue;
            }
            let px = f64::from(x) + random(x, z, 1);
            let pz = f64::from(z) + random(x, z, 2);
            let Some(height) = world.height(px, pz) else {
                continue;
            };
            placements.push(MeshInstance {
                position: [px as f32, height as f32 - 0.03, pz as f32],
                scale: 0.75 + random(x, z, 3) as f32 * 0.55,
                rotation: glam::Quat::from_rotation_y((random(x, z, 4) * std::f64::consts::TAU) as f32).to_array(),
            });
        }
    }
    placements
}

fn tree_prototypes() -> Vec<[TerrainBatch; 3]> {
    (0..2)
        .map(|variant| {
            std::array::from_fn(|lod| {
                let mut batch = TerrainBatch { vertices: Vec::new(), indices: Vec::new(), tiles: Vec::new() };
                let origin = [variant as f32, 0., 0.];
                append_tree(&mut batch, origin, glam::Quat::IDENTITY.to_array(), 1., lod);
                for vertex in &mut batch.vertices {
                    vertex.position[0] -= origin[0];
                }
                batch
            })
        })
        .collect()
}

fn append_tree(batch: &mut TerrainBatch, position: [f32; 3], rotation: [f32; 4], scale: f32, lod: usize) {
    let origin = Vec3::from_array(position);
    let seed = (position[0] * 12.9898 + position[2] * 78.233).sin() * 43758.547;
    let variation = seed - seed.floor();
    let rotation = glam::Quat::from_array(rotation);
    let mut triangle = |a: Vec3, b: Vec3, c: Vec3, color: [f32; 3]| {
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let base = batch.vertices.len() as u32;
        for p in [a, b, c] {
            batch.vertices.push(gv_render_wgpu::MeshVertex {
                position: (origin + rotation * (p * scale)).to_array(),
                normal: (rotation * normal).to_array(),
                material: [color[0], color[1], color[2], 0.],
                uv: [p.x * 1.8 + p.z * 0.9, p.y * 2.],
                alpha: [1., 0.],
                double_sided: 1,
                pbr: [0., 0.9],
                ..bytemuck::Zeroable::zeroed()
            });
        }
        batch.indices.extend([base, base + 1, base + 2]);
    };
    let ring = |i: usize, radius: f32, y: f32| {
        let angle = i as f32 * std::f32::consts::TAU / 8.;
        Vec3::new(angle.cos() * radius, y, angle.sin() * radius)
    };
    if lod > 0 {
        let sides = if lod == 1 { 6 } else { 4 };
        for i in 0..sides {
            let point = |n: usize, radius: f32, y: f32| {
                let angle = n as f32 * std::f32::consts::TAU / sides as f32;
                Vec3::new(angle.cos() * radius, y, angle.sin() * radius)
            };
            let j = (i + 1) % sides;
            triangle(point(i, 0.12, 0.), point(i, 0.07, 2.), point(j, 0.12, 0.), [0.19, 0.11, 0.055]);
            triangle(point(j, 0.12, 0.), point(i, 0.07, 2.), point(j, 0.07, 2.), [0.19, 0.11, 0.055]);
            for layer in 0..3 {
                let y = 1.4 + layer as f32 * 0.72;
                let radius = 1.0 - layer as f32 * 0.23;
                triangle(point(i, radius, y), Vec3::Y * (y + 0.95), point(j, radius, y), [0.06, 0.19, 0.045]);
            }
        }
        return;
    }
    for i in 0..8 {
        let j = (i + 1) % 8;
        let (a, b, c, d) = (ring(i, 0.12, 0.), ring(j, 0.12, 0.), ring(i, 0.07, 2.), ring(j, 0.07, 2.));
        triangle(a, c, b, [0.19, 0.11, 0.055]);
        triangle(b, c, d, [0.19, 0.11, 0.055]);
        for layer in 0..3 {
            let angle = i as f32 * std::f32::consts::TAU / 8. + layer as f32 * 0.47 + variation;
            let outward = Vec3::new(angle.cos(), 0., angle.sin());
            let side = Vec3::new(-angle.sin(), 0., angle.cos());
            let radius = 0.85 - layer as f32 * 0.23;
            let jitter = ((i as f32 * 13.7 + layer as f32 * 8.3 + variation * 17.).sin() * 4375.3).fract().abs();
            let center =
                outward * radius * (0.55 + jitter * 0.24) + Vec3::Y * (1.35 + layer as f32 * 0.73 + jitter * 0.18);
            let color =
                [0.045 + variation * 0.035, 0.15 + variation * 0.07 + layer as f32 * 0.02, 0.035 + variation * 0.025];
            let top = center + Vec3::Y * (0.58 + jitter * 0.18) - outward * radius * 0.18;
            let bottom = center - Vec3::Y * 0.18;
            let rim = |n: usize| {
                let a = n as f32 * std::f32::consts::TAU / 5.;
                center + outward * (a.cos() * radius * 0.59) + side * (a.sin() * radius * 0.48)
            };
            for n in 0..5 {
                let (a, b) = (rim(n), rim((n + 1) % 5));
                triangle(a, top, b, color);
                triangle(b, bottom, a, color);
            }
        }
    }
}

#[cfg(test)]
mod tree_tests {
    use super::*;

    #[test]
    fn camera_speed_is_bounded_for_wheel_input() {
        assert!(adjust_camera_speed(12., MouseScrollDelta::LineDelta(0., 1.)) > 12.);
        assert!(adjust_camera_speed(12., MouseScrollDelta::LineDelta(0., -1.)) < 12.);
        assert_eq!(adjust_camera_speed(1., MouseScrollDelta::LineDelta(0., -100.)), 1.);
        assert_eq!(adjust_camera_speed(200., MouseScrollDelta::LineDelta(0., 100.)), 200.);
        assert_eq!(adjust_camera_speed(12., MouseScrollDelta::LineDelta(0., f32::NAN)), 12.);
    }

    #[test]
    fn grass_invalidation_includes_cell_boundaries() {
        assert!(grass_cell_overlaps((-1, 0), [0., 4.], [0., 5.]));
        assert!(grass_cell_overlaps((0, 0), [0., 4.], [0., 5.]));
        assert!(!grass_cell_overlaps((2, 0), [0., 4.], [0., 5.]));
    }

    #[test]
    fn grass_prototypes_have_valid_indices() {
        for variant in 0..2 {
            let (vertices, indices) = grass_prototype(variant);
            assert_eq!(vertices.len(), 15);
            assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
        }
    }

    #[test]
    fn grass_taper_encodes_root_and_validates_distances() {
        let mut vertex: gv_render_wgpu::MeshVertex = bytemuck::Zeroable::zeroed();
        assert!(!vertex.set_distance_taper([0., 0., 0.], 76., 52.));
        assert!(vertex.set_distance_taper([1., 2., 3.], 52., 76.));
        assert_eq!(vertex.uv_mr, [1., 3.]);
        assert_eq!(vertex.uv_emissive, [2., 52.]);
        assert_eq!(vertex.uv_occlusion[0], 76.);
    }

    #[test]
    fn distant_tree_lods_reduce_geometry() {
        let counts: Vec<_> = (0..3)
            .map(|lod| {
                let mut batch = TerrainBatch { vertices: Vec::new(), indices: Vec::new(), tiles: Vec::new() };
                append_tree(&mut batch, [0.; 3], glam::Quat::IDENTITY.to_array(), 1., lod);
                assert_eq!(batch.vertices.len(), batch.indices.len());
                batch.indices.len()
            })
            .collect();
        assert!(counts[0] > counts[1] && counts[1] > counts[2] && counts[2] > 0);
    }
}

fn material(p: DVec3, n: DVec3) -> TerrainMaterial {
    let rock = ((1. - n.y) * 5. + (p.y - 4.) * 0.08).clamp(0., 1.) as f32;
    let variation = world_support::noise(p.x * 0.065 + 13., p.z * 0.065) as f32;
    let color = Vec3::new(0.62, 0.75, 0.48).lerp(Vec3::new(0.88, 0.95, 0.72), variation).lerp(Vec3::splat(0.95), rock);
    TerrainMaterial { color: color.to_array(), metallic: 0., roughness: 0.9 }
}

impl ApplicationHandler for App {
    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if self.mouse_look {
            if let DeviceEvent::MouseMotion { delta: (x, y) } = event {
                if x.is_finite() && y.is_finite() {
                    self.yaw = (self.yaw + x * 0.002).rem_euclid(std::f64::consts::TAU);
                    self.pitch = (self.pitch - y * 0.002).clamp(-1.4, 1.4);
                }
            }
        }
    }
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.display.is_none() {
            match Display::new(events) {
                Ok(d) => {
                    d.window.request_redraw();
                    self.display = Some(d);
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
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.mouse_capture(false);
            }
            WindowEvent::MouseInput { button: MouseButton::Right, state, .. } => {
                self.mouse_capture(state.is_pressed());
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.camera_speed = adjust_camera_speed(self.camera_speed, delta);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(k) = event.physical_key {
                    if k == KeyCode::Escape {
                        events.exit();
                    }
                    if event.state.is_pressed() {
                        if !event.repeat {
                            let slot = match k {
                                KeyCode::Digit1 => Some(0),
                                KeyCode::Digit2 => Some(1),
                                KeyCode::Digit3 => Some(2),
                                KeyCode::Digit4 => Some(3),
                                _ => None,
                            };
                            if let Some(slot) = slot {
                                let save =
                                    self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
                                self.camera_bookmark(slot, save);
                            }
                            if k == KeyCode::F11 {
                                self.bookmark_file(true);
                            }
                            if k == KeyCode::F12 {
                                self.bookmark_file(false);
                            }
                            if k == KeyCode::KeyG {
                                self.flight_collision = !self.flight_collision;
                            }
                            if k == KeyCode::KeyF {
                                if self.flying {
                                    if let Some(height) = self.world.height(self.eye.x, self.eye.z) {
                                        self.eye.y = height + 3.;
                                        self.flying = false;
                                    }
                                } else {
                                    self.flying = true;
                                }
                            }
                            if k == KeyCode::KeyB {
                                self.raise_terrain();
                            }
                            if k == KeyCode::KeyM {
                                self.smooth_terrain();
                            }
                            if k == KeyCode::KeyL {
                                self.flatten_terrain();
                            }
                            if k == KeyCode::KeyN {
                                if let Some((x, z)) = self.aimed_terrain() {
                                    self.lift_at(x, z, -self.brush_strength);
                                }
                            }
                            if k == KeyCode::BracketLeft {
                                self.brush_radius = self.brush_radius.saturating_sub(1).max(1);
                            }
                            if k == KeyCode::BracketRight {
                                self.brush_radius = (self.brush_radius + 1).min(32);
                            }
                            if k == KeyCode::Minus {
                                self.brush_strength = (self.brush_strength - 0.1).max(0.1);
                            }
                            if k == KeyCode::Equal {
                                self.brush_strength = (self.brush_strength + 0.1).min(1.);
                            }
                            if k == KeyCode::KeyZ {
                                self.navigate_terrain(false);
                            }
                            if k == KeyCode::KeyY {
                                self.navigate_terrain(true);
                            }
                            if k == KeyCode::KeyX {
                                self.add_exclusion();
                            }
                            if k == KeyCode::KeyV {
                                self.navigate_exclusions(false);
                            }
                            if k == KeyCode::KeyR {
                                self.navigate_exclusions(true);
                            }
                            if k == KeyCode::KeyC {
                                let mut zones = self.exclusions.clone();
                                zones.pop();
                                self.set_exclusions(zones);
                            }
                            if k == KeyCode::F7 {
                                self.exclusion_file(true);
                            }
                            if k == KeyCode::F8 {
                                self.exclusion_file(false);
                            }
                            if k == KeyCode::F6 {
                                self.save_or_load(true);
                            }
                            if k == KeyCode::F9 {
                                self.save_or_load(false);
                            }
                            if k == KeyCode::F10 {
                                self.toggle_recording();
                            }
                        }
                        self.keys.insert(k);
                    } else {
                        self.keys.remove(&k);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if self.benchmark_started.is_some_and(|start| start.elapsed() > std::time::Duration::from_secs(60)) {
                    self.error = Some("World View benchmark timed out waiting for presented frames".into());
                    events.exit();
                    return;
                }
                if let Err(e) = self.draw() {
                    self.error = Some(e.to_string());
                    events.exit();
                    return;
                }
                if let Some(samples) = &mut self.benchmark {
                    if samples.len() >= 120 {
                        samples.sort_by(f64::total_cmp);
                        let hitch_count = samples.iter().filter(|&&ms| ms > 33.333).count();
                        eprintln!("World View frame intervals: n={} median={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms hitches_over_33ms={hitch_count}",
                            samples.len(), (samples[59] + samples[60]) * 0.5, samples[113], samples[118], samples[119]);
                        if let Some(profiler) = self.display.as_mut().and_then(|d| d.profiler.as_mut()) {
                            profiler.samples.sort_by(f64::total_cmp);
                            if profiler.samples.len() >= 120 {
                                eprintln!("World View GPU opaque-through-tonemap: n={} median={:.2}ms p95={:.2}ms p99={:.2}ms",
                                    profiler.samples.len(), (profiler.samples[59] + profiler.samples[60]) * 0.5,
                                    profiler.samples[113], profiler.samples[118]);
                            }
                        }
                        if std::env::args().any(|a| a == "--gpu-json") {
                            if let Some(display) = &self.display {
                                if let Some(profiler) = &display.profiler {
                                    let workload = if self.traverse_benchmark {
                                        "world_view_traverse_opaque_tonemap_v1"
                                    } else {
                                        "world_view_opaque_tonemap_v1"
                                    };
                                    println!("{{\"workload\":{},\"adapter\":{},\"width\":{},\"height\":{},\"frame_ms\":{:?},\"gpu_pass_ms\":{:?}}}",
                                        json_string(workload), json_string(&display.renderer.gpu.adapter_name()), display.config.width, display.config.height, samples, profiler.samples);
                                }
                            }
                        }
                        if self.traverse_benchmark && !self.traverse_work_ms.is_empty() {
                            for (index, label) in [
                                "pre-present CPU",
                                "LOD selection",
                                "terrain cache",
                                "batch assembly",
                                "upload",
                                "tree instance sync",
                                "grass instance sync",
                                "mesh assembly",
                            ]
                            .iter()
                            .enumerate()
                            {
                                let mut times: Vec<_> =
                                    self.traverse_work_ms.iter().map(|sample| sample[index]).collect();
                                times.sort_by(f64::total_cmp);
                                eprintln!(
                                    "World View traverse {label} p95={:.2}ms",
                                    times[(times.len() as f64 * 0.95).ceil() as usize - 1]
                                );
                            }
                        }
                        events.exit();
                        return;
                    }
                }
                if self.smoke && !self.tiles.is_empty() && !self.smoke_edited {
                    self.raise_at(
                        (self.eye.x + self.yaw.sin() * 5.).round() as i64,
                        (self.eye.z - self.yaw.cos() * 5.).round() as i64,
                    );
                    self.smoke_edited = true;
                }
                if self.smoke && self.frames >= 300 && self.drawn_trees == 0 {
                    self.error = Some("World View smoke: no vegetation geometry uploaded".into());
                    events.exit();
                } else if self.smoke
                    && self.smoke_edited
                    && self.frames >= 4
                    && !self.tiles.is_empty()
                    && self.drawn_trees > 0
                {
                    events.exit();
                } else if let Some(d) = &self.display {
                    d.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = std::env::temp_dir().join(format!("gv-view-{stamp}.gvs"));
    let result = run(&path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut entries = BTreeMap::new();
    for z in -5..=5 {
        for x in -5..=5 {
            let id = RegionId(IVec2Compat { x, y: z });
            let mut region = TerrainRegion::new(id, UVec2::splat(REGION_SIDE));
            for (i, h) in region.heights.iter_mut().enumerate() {
                *h = world_support::terrain_height(
                    f64::from(x) * f64::from(REGION_SIDE - 1) + (i % REGION_SIDE as usize) as f64,
                    f64::from(z) * f64::from(REGION_SIDE - 1) + (i / REGION_SIDE as usize) as f64,
                ) as f32;
            }
            entries.insert(region_entry(id), region_codec::encode(&region).ok_or("region encode")?);
        }
    }
    std::fs::write(path, stream_pack::encode(&entries)?)?;
    drop(entries);
    let world = WorldStream::new(path.to_owned(), REGION_SIDE, 3, 3, 2, 49).ok_or("world")?;
    let lod = LodConfig {
        origin_xz: [-64., -64.],
        size: 256.,
        min_height: -14.,
        max_height: 14.,
        max_level: 4,
        error_ratio: 0.01,
        viewport_height: 648,
        vertical_fov: 0.9,
        pixel_error: 5.,
        max_leaves: 256,
    };
    let cache = TerrainMeshCache::new(
        TerrainBuildOptions {
            config: lod,
            resolution: 17,
            skirt_depth: 3.,
            origin: DVec3::ZERO,
            normal_step: 1.,
            uv_meters: 64.,
        },
        256,
    )
    .ok_or("cache")?;
    let mut app = App {
        world,
        vegetation: gv_world::vegetation::VegetationCache::new(
            gv_terrain::scatter::ScatterConfig {
                cell_size: 4.,
                minimum_spacing: 2.,
                minimum_scale: 0.7,
                maximum_scale: 1.3,
                max_candidates: 100_000,
                seed: 42,
            },
            gv_terrain::scatter::ScatterRules::default(),
            1,
        ),
        vegetation_history: Default::default(),
        tree_batches: Default::default(),
        tree_signature: 0,
        exclusions: Vec::new(),
        exclusion_undo: Vec::new(),
        exclusion_redo: Vec::new(),
        vegetation_edits: Vec::new(),
        trees_dirty: true,
        terrain_ready: false,
        grass_cells: BTreeMap::new(),
        grass_upload_dirty: true,
        grass_anchor: None,
        visible_vegetation: 0,
        last_visibility: Instant::now(),
        frame_ms: 16.,
        benchmark: (std::env::args().any(|a| a == "--benchmark" || a == "--traverse-benchmark")
            || gpu_timing_requested())
        .then(Vec::new),
        traverse_benchmark: std::env::args().any(|a| a == "--traverse-benchmark"),
        traverse_work_ms: Vec::new(),
        benchmark_started: (std::env::args().any(|a| a == "--benchmark" || a == "--traverse-benchmark")
            || gpu_timing_requested())
        .then(Instant::now),
        last_present: None,
        drawn_trees: 0,
        cache,
        cache_stats: TerrainCacheStats::default(),
        uploaded: None,
        terrain_output: TerrainBatch::default(),
        upload_stats: TerrainUploadStats::default(),
        lod,
        lod_selector: Default::default(),
        display: None,
        keys: HashSet::new(),
        eye: DVec3::new(32., 16., 72.),
        yaw: 0.,
        pitch: -0.22,
        mouse_look: false,
        flying: false,
        flight_collision: true,
        camera_speed: 12.,
        bookmarks: [None; gv_world::camera_bookmarks::BOOKMARK_SLOTS],
        last: Instant::now(),
        predictor: CameraPredictor::new(PredictionConfig {
            horizon_seconds: 0.5,
            max_distance: 64.,
            teleport_distance: 64.,
            smoothing_seconds: 0.15,
            max_sample_seconds: 0.25,
        })
        .ok_or("prediction config")?,
        recording: None,
        last_stats: Instant::now(),
        tiles: Vec::new(),
        frames: 0,
        smoke: std::env::args().any(|a| a == "--smoke"),
        smoke_edited: false,
        error: None,
        undo: Vec::new(),
        redo: Vec::new(),
        brush_radius: 3,
        brush_strength: 1.,
    };
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error.into());
    }
    Ok(())
}
