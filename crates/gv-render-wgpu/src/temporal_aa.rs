//! Temporal antialiasing with camera reprojection and neighborhood clipping.
use crate::GpuError;
use glam::{Mat4, Vec3};
use gv_render::Camera;
use wgpu::*;

#[derive(Clone, Copy, Debug)]
pub struct TemporalConfig {
    pub history_weight: f32,
    /// Relative view-depth tolerance for rejecting disocclusions.
    pub depth_tolerance: f32,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self { history_weight: 0.9, depth_tolerance: 0.01 }
    }
}

impl TemporalConfig {
    pub fn is_valid(self) -> bool {
        self.history_weight.is_finite()
            && (0. ..=0.98).contains(&self.history_weight)
            && self.depth_tolerance.is_finite()
            && (0.001..=0.2).contains(&self.depth_tolerance)
    }
}

pub(crate) struct TemporalTargets {
    history: Texture,
    history_view: TextureView,
    output: Texture,
    pub(crate) output_view: TextureView,
}

impl TemporalTargets {
    pub(crate) fn new(device: &Device, size: [u32; 2], enabled: bool) -> Self {
        let size = if enabled { size } else { [1, 1] };
        let make = |label, usage| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage,
                view_formats: &[],
            })
        };
        let history = make("temporal history", TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST);
        let output = make(
            "temporal resolve",
            TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        );
        let history_view = history.create_view(&Default::default());
        let output_view = output.create_view(&Default::default());
        Self { history, history_view, output, output_view }
    }
}

pub(crate) struct TemporalAA {
    pipeline: ComputePipeline,
    pub(crate) params: Buffer,
    binding: Option<BindGroup>,
    config: Option<TemporalConfig>,
    previous: Option<(Mat4, Mat4)>,
    pending: Option<(Mat4, Mat4)>,
    frame: u32,
    jitter: Vec3,
    static_frames: u32,
    scene_changed: bool,
}

fn radical_inverse(mut n: u32, base: u32) -> f32 {
    let mut fraction = 1.;
    let mut value = 0.;
    while n > 0 {
        fraction /= base as f32;
        value += fraction * (n % base) as f32;
        n /= base;
    }
    value
}

fn sample_jitter(frame: u32, size: [u32; 2]) -> Result<Vec3, GpuError> {
    if size.contains(&0) {
        return Err(GpuError::Frame("invalid temporal target size"));
    }
    let sample = frame % 8 + 1;
    Ok(Vec3::new(
        (radical_inverse(sample, 2) - 0.5) * 2. / size[0] as f32,
        (radical_inverse(sample, 3) - 0.5) * -2. / size[1] as f32,
        0.,
    ))
}

fn jitter_camera(mut camera: Camera, jitter: Vec3) -> Result<(Camera, Mat4), GpuError> {
    camera.projection = Mat4::from_translation(jitter) * camera.projection;
    let vp = camera.projection * camera.view;
    let inverse = vp.inverse();
    if !vp.is_finite() || !inverse.is_finite() {
        return Err(GpuError::Frame("invalid temporal camera"));
    }
    Ok((camera, inverse))
}

impl TemporalAA {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn enabled(&self) -> bool {
        self.config.is_some()
    }

    pub(crate) fn config(&self) -> Option<TemporalConfig> {
        self.config
    }

    pub(crate) fn previous_camera(&self, current: Camera) -> (Mat4, Mat4) {
        self.previous.unwrap_or((current.projection * current.view, current.view))
    }
    pub(crate) fn new(device: &Device) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("temporal antialiasing"),
            source: ShaderSource::Wgsl(include_str!("temporal_aa.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("temporal antialiasing"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("temporal parameters"),
            size: 288,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            params,
            binding: None,
            config: None,
            previous: None,
            pending: None,
            frame: 0,
            jitter: Vec3::ZERO,
            static_frames: 0,
            scene_changed: false,
        }
    }

    pub(crate) fn jitter(&self) -> Vec3 {
        self.jitter
    }

    pub(crate) fn bind(
        &mut self,
        device: &Device,
        hdr: &TextureView,
        depth: &TextureView,
        motion: &TextureView,
        effects: (&TextureView, &TextureView),
        targets: &TemporalTargets,
    ) {
        self.binding = Some(device.create_bind_group(&BindGroupDescriptor {
            label: Some("temporal inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(hdr) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(depth) },
                BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&targets.history_view) },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&targets.output_view) },
                BindGroupEntry { binding: 4, resource: self.params.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: BindingResource::TextureView(motion) },
                BindGroupEntry { binding: 6, resource: BindingResource::TextureView(effects.0) },
                BindGroupEntry { binding: 7, resource: BindingResource::TextureView(effects.1) },
            ],
        }));
        self.reset();
    }

    pub(crate) fn configure(&mut self, config: Option<TemporalConfig>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !c.is_valid()) {
            return Err(GpuError::Frame("invalid temporal antialiasing settings"));
        }
        self.config = config;
        self.reset();
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.previous = None;
        self.pending = None;
        self.frame = 0;
        self.jitter = Vec3::ZERO;
        self.static_frames = 0;
        self.scene_changed = false;
    }

    pub(crate) fn scene_changed(&mut self) {
        self.scene_changed = true;
        self.static_frames = 0;
    }

    pub(crate) fn prepare(
        &mut self,
        queue: &Queue,
        camera: Camera,
        size: [u32; 2],
        effects: [bool; 2],
    ) -> Result<Camera, GpuError> {
        let Some(config) = self.config else {
            self.jitter = Vec3::ZERO;
            queue.write_buffer(&self.params, 268, bytemuck::bytes_of(&0f32));
            return Ok(camera);
        };
        let unjittered_vp = camera.projection * camera.view;
        let jitter = sample_jitter(self.frame, size)?;
        let (camera, inverse) = jitter_camera(camera, jitter)?;
        self.jitter = jitter;
        let vp = camera.projection * camera.view;
        let (prev_vp, prev_view) = self.previous.unwrap_or((vp, camera.view));
        let mut data = [0f32; 72];
        data[..16].copy_from_slice(&inverse.to_cols_array());
        data[16..32].copy_from_slice(&prev_vp.to_cols_array());
        data[32..48].copy_from_slice(&camera.view.to_cols_array());
        data[48..64].copy_from_slice(&prev_view.to_cols_array());
        data[64..68].copy_from_slice(&[
            config.history_weight,
            config.depth_tolerance,
            if self.previous.is_some() { 1. } else { 0. },
            1.,
        ]);
        let count = if !self.scene_changed && self.previous.is_some_and(|p| p.0 == unjittered_vp) {
            self.static_frames
        } else {
            0
        };
        data[68..72].copy_from_slice(&[
            count as f32,
            if effects[0] { 1. } else { 0. },
            if effects[1] { 1. } else { 0. },
            0.,
        ]);
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        self.pending = Some((unjittered_vp, camera.view));
        Ok(camera)
    }

    pub(crate) fn encode(&self, encoder: &mut CommandEncoder, targets: &TemporalTargets, size: [u32; 2]) {
        if self.config.is_none() {
            return;
        }
        if let Some(binding) = &self.binding {
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("temporal resolve"),
                    ..Default::default()
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, binding, &[]);
                pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
            }
            encoder.copy_texture_to_texture(
                targets.output.as_image_copy(),
                targets.history.as_image_copy(),
                Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            );
        }
    }

    pub(crate) fn commit(&mut self) {
        if let Some(pending) = self.pending.take() {
            self.static_frames = if self.scene_changed {
                0
            } else if self.previous.is_some_and(|p| p.0 == pending.0) {
                (self.static_frames + 1).min(8)
            } else {
                1
            };
            self.scene_changed = false;
            self.previous = Some(pending);
            self.frame = self.frame.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_settings_validate_boundaries() {
        let config = TemporalConfig::default();
        assert!(config.is_valid());
        assert!(TemporalConfig { history_weight: 0., depth_tolerance: 0.001 }.is_valid());
        assert!(TemporalConfig { history_weight: 0.98, depth_tolerance: 0.2 }.is_valid());
        for invalid in [
            TemporalConfig { history_weight: f32::NAN, ..config },
            TemporalConfig { history_weight: 1., ..config },
            TemporalConfig { depth_tolerance: 0., ..config },
            TemporalConfig { depth_tolerance: f32::INFINITY, ..config },
        ] {
            assert!(!invalid.is_valid());
        }
    }

    #[test]
    fn jitter_rejects_singular_and_nonfinite_cameras() {
        let camera = Camera { view: Mat4::IDENTITY, projection: Mat4::IDENTITY, position: Vec3::ZERO };
        let jitter = Vec3::new(0.01, -0.02, 0.);
        let (shifted, inverse) = jitter_camera(camera, jitter).unwrap();
        let identity = shifted.projection * shifted.view * inverse;
        assert!(identity.abs_diff_eq(Mat4::IDENTITY, 1e-5));
        assert!(jitter_camera(Camera { projection: Mat4::ZERO, ..camera }, jitter).is_err());
        assert!(jitter_camera(Camera { view: Mat4::NAN, ..camera }, jitter).is_err());
    }

    #[test]
    fn jitter_cycles_and_scales_with_target_size() {
        for frame in 0..8 {
            let jitter = sample_jitter(frame, [1920, 1080]).unwrap();
            assert_eq!(jitter, sample_jitter(frame + 8, [1920, 1080]).unwrap());
            let larger = sample_jitter(frame, [3840, 2160]).unwrap();
            assert!((jitter - larger * 2.).length() < 1e-8);
            assert!(jitter.x.abs() <= 1. / 1920.);
            assert!(jitter.y.abs() <= 1. / 1080.);
        }
        assert!(sample_jitter(0, [0, 1080]).is_err());
        assert!(sample_jitter(0, [1920, 0]).is_err());
    }
}
