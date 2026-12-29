use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

pub(crate) fn saturating_payload_sum(bytes: impl IntoIterator<Item = u64>) -> u64 {
    bytes.into_iter().fold(0, u64::saturating_add)
}

mod ambient_occlusion;
mod auto_exposure;
mod bloom;
mod clustered_lights;
mod color_grading;
pub use ambient_occlusion::{AmbientOcclusionConfig, OcclusionQuality};
pub use auto_exposure::AutoExposureConfig;
pub use bloom::BloomConfig;
pub use color_grading::ColorGrade;
mod screen_reflections;
pub use screen_reflections::{ReflectionConfig, ReflectionQuality};
mod render_quality;
mod sky;
mod volume_quality;
pub use render_quality::{AdaptiveQuality, RenderQuality, RenderSampling, TimingSummary, TimingWindow};
mod volumetric_fog;
pub use volume_quality::VolumeQuality;
pub use volumetric_fog::FogConfig;
mod volumetric_clouds;
pub use volumetric_clouds::CloudConfig;
#[cfg(test)]
mod timestamp_tests {
    use super::{gpu_timestamp_duration, GpuContext, GpuDeviceStatus};
    use std::time::Duration;

    #[test]
    fn converts_gpu_ticks_and_rejects_invalid_measurements() {
        assert_eq!(gpu_timestamp_duration(100, 600, 2.), Some(Duration::from_nanos(1000)));
        assert_eq!(gpu_timestamp_duration(4, 4, 1.), Some(Duration::ZERO));
        assert_eq!(gpu_timestamp_duration(5, 4, 1.), None);
        assert_eq!(gpu_timestamp_duration(0, 4, f32::NAN), None);
        assert_eq!(gpu_timestamp_duration(0, 4, 0.), None);
        assert_eq!(gpu_timestamp_duration(0, u64::MAX, f32::MAX), None);
    }

    #[test]
    fn device_loss_status_is_shared_with_context_clones() {
        let status = GpuDeviceStatus::default();
        let observer = status.clone();
        assert_eq!(observer.device_loss(), None);

        status.record_loss(wgpu::DeviceLostReason::Unknown, "adapter reset".to_owned());

        assert_eq!(
            observer.device_loss(),
            Some(super::DeviceLossInfo {
                reason: wgpu::DeviceLostReason::Unknown,
                message: "adapter reset".to_owned(),
            })
        );
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn destroyed_device_reports_loss_reason() {
        let gpu = GpuContext::headless().expect("GPU adapter should be available when this test is run manually");
        let status = gpu.status.clone();
        gpu.device.destroy();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while status.device_loss().is_none() && std::time::Instant::now() < deadline {
            let _ = gpu.device.poll(wgpu::PollType::Poll);
            std::thread::yield_now();
        }
        let loss = status.device_loss().expect("device destruction should invoke the loss callback");
        assert_eq!(loss.reason, wgpu::DeviceLostReason::Destroyed);
    }
}

#[cfg(test)]
mod payload_accounting_tests {
    use super::saturating_payload_sum;

    #[test]
    fn payload_totals_saturate_instead_of_wrapping() {
        assert_eq!(saturating_payload_sum([12, 30, 58]), 100);
        assert_eq!(saturating_payload_sum([u64::MAX - 7, 8]), u64::MAX);
    }
}

#[cfg(test)]
mod sky_tests;
mod temporal_aa;
pub use temporal_aa::TemporalConfig;
mod texture_payload;
pub use texture_payload::rgba8_texture_payload_bytes;
pub mod depth_pyramid;
mod environment;
pub use environment::{
    environment_upload_staging_bound_bytes, ReflectionProbe, ENVIRONMENT_UPLOAD_ROWS_PER_CHUNK, MAX_REFLECTION_PROBES,
};
#[cfg(feature = "asset-skinning")]
pub mod asset_skinning;
pub mod authored_water_view;
pub mod gpu_culling;
pub mod gpu_lod;
pub mod instanced_mesh;
pub mod material_table;
pub mod meshlet_draw;
pub mod occlusion;
#[cfg(feature = "world-partition")]
pub mod partition_foliage;
#[cfg(feature = "world-partition")]
pub mod partition_scene;
#[cfg(feature = "world-partition")]
pub mod partition_water_view;
pub mod path_mesh;
pub mod shadow_atlas;
pub mod shadow_cascades;
pub mod skinning;
pub mod transient_budget;
pub mod transient_buffers;
pub mod transient_textures;
mod underwater;
#[cfg(feature = "voxel-surfaces")]
pub mod voxel_surface;
pub use underwater::{CausticsConfig, UnderwaterConfig};
pub mod water_surface;

#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter was found: {0}")]
    Adapter(String),
    #[error("GPU device creation failed: {0}")]
    Device(String),
    #[error("shader or pipeline failed validation: {0}")]
    Validation(String),
    #[error("invalid frame: {0}")]
    Frame(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(u32);

/// Convert resolved GPU timestamp values using the device's nanoseconds per
/// tick. Reversed, nonfinite and unrepresentable measurements are rejected.
pub fn gpu_timestamp_duration(start: u64, end: u64, nanoseconds_per_tick: f32) -> Option<std::time::Duration> {
    if !nanoseconds_per_tick.is_finite() || nanoseconds_per_tick <= 0. {
        return None;
    }
    let ticks = end.checked_sub(start)?;
    let seconds = (ticks as f64 * f64::from(nanoseconds_per_tick)) / 1_000_000_000.;
    std::time::Duration::try_from_secs_f64(seconds).ok()
}

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub status: GpuDeviceStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLossInfo {
    pub reason: wgpu::DeviceLostReason,
    pub message: String,
}

#[derive(Clone, Default)]
pub struct GpuDeviceStatus {
    loss: Arc<Mutex<Option<DeviceLossInfo>>>,
}

impl GpuDeviceStatus {
    pub fn device_loss(&self) -> Option<DeviceLossInfo> {
        self.loss.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    fn record_loss(&self, reason: wgpu::DeviceLostReason, message: String) {
        *self.loss.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(DeviceLossInfo { reason, message });
    }
}

/// Adapter support and limits negotiated for one active GPU device.
#[derive(Debug, Clone)]
pub struct GpuCapabilities {
    pub adapter: wgpu::AdapterInfo,
    pub supported_features: wgpu::Features,
    pub enabled_features: wgpu::Features,
    pub limits: wgpu::Limits,
}

impl GpuContext {
    pub fn from_parts(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let status = GpuDeviceStatus::default();
        let callback_status = status.clone();
        device.set_device_lost_callback(move |reason, message| callback_status.record_loss(reason, message));
        Self { instance, adapter, device, queue, status }
    }

    pub fn headless() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        Self::request(instance, None)
    }

    pub fn request(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self, GpuError> {
        Self::request_profiled(instance, surface, false)
    }

    /// Request timestamp support when available. Check device features before creating queries.
    pub fn headless_profiled() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        Self::request_profiled(instance, None, true)
    }

    /// Request a device with timestamp queries when the adapter supports them.
    pub fn request_profiled(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        timestamps: bool,
    ) -> Result<Self, GpuError> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|error| GpuError::Adapter(error.to_string()))?;
        let features =
            if timestamps { adapter.features() & wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() };
        let descriptor = wgpu::DeviceDescriptor { required_features: features, ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|error| GpuError::Device(error.to_string()))?;
        Ok(Self::from_parts(instance, adapter, device, queue))
    }

    /// Convert a resolved timestamp pair using this queue's timestamp period.
    /// Returns None when timestamp queries were not enabled on the device.
    pub fn timestamp_duration(&self, start: u64, end: u64) -> Option<std::time::Duration> {
        if !self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        gpu_timestamp_duration(start, end, self.queue.get_timestamp_period())
    }

    pub fn adapter_name(&self) -> String {
        self.adapter.get_info().name.to_string()
    }

    /// Snapshot adapter identity, supported features, enabled features, and negotiated limits.
    pub fn capabilities(&self) -> GpuCapabilities {
        GpuCapabilities {
            adapter: self.adapter.get_info(),
            supported_features: self.adapter.features(),
            enabled_features: self.device.features(),
            limits: self.device.limits(),
        }
    }

    fn shader(&self, label: &str, source: &str) -> Result<wgpu::ShaderModule, GpuError> {
        validate_wgsl(source)?;
        Ok(self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        }))
    }
}

pub struct GpuResources {
    next_buffer: u32,
    buffers: HashMap<BufferId, wgpu::Buffer>,
    buffer_bytes: u64,
}

impl Default for GpuResources {
    fn default() -> Self {
        Self { next_buffer: 1, buffers: HashMap::new(), buffer_bytes: 0 }
    }
}

impl GpuResources {
    pub fn create_buffer(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> BufferId {
        self.try_create_buffer(device, label, size, usage).expect("GPU buffer allocation request is invalid")
    }

    /// Validate the allocation request and reserve an ID before creating a buffer.
    pub fn try_create_buffer(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<BufferId, GpuError> {
        if size > device.limits().max_buffer_size || usage.is_empty() {
            return Err(GpuError::Frame("Invalid GPU buffer size or usage"));
        }
        let next = self.next_buffer.checked_add(1).ok_or(GpuError::Frame("GPU buffer IDs exhausted"))?;
        let total = self.buffer_bytes.checked_add(size).ok_or(GpuError::Frame("GPU buffer byte count overflow"))?;
        let id = BufferId(self.next_buffer);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        self.next_buffer = next;
        self.buffer_bytes = total;
        self.buffers.insert(id, buffer);
        Ok(id)
    }

    /// Allocate only when the registry's requested bytes remain within budget.
    pub fn try_create_buffer_with_budget(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
        budget: u64,
    ) -> Result<BufferId, GpuError> {
        if self.buffer_bytes.checked_add(size).is_none_or(|total| total > budget) {
            return Err(GpuError::Frame("GPU buffer budget exceeded"));
        }
        self.try_create_buffer(device, label, size, usage)
    }

    /// Requested bytes of buffers currently owned by this registry.
    pub fn buffer_bytes(&self) -> u64 {
        self.buffer_bytes
    }

    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn get(&self, id: BufferId) -> Option<&wgpu::Buffer> {
        self.buffers.get(&id)
    }
    pub fn destroy(&mut self, id: BufferId) -> bool {
        if let Some(buffer) = self.buffers.remove(&id) {
            self.buffer_bytes = self.buffer_bytes.saturating_sub(buffer.size());
            true
        } else {
            false
        }
    }
}

pub fn validate_wgsl(source: &str) -> Result<(), GpuError> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| GpuError::Validation(e.emit_to_string(source)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::CUBE_ARRAY_TEXTURES)
        .validate(&module)
        .map_err(|e| GpuError::Validation(e.emit_to_string(source)))?;
    Ok(())
}

mod forward;
mod mips;
pub use forward::*;

#[test]
fn validates_all_stages_and_rejects_type_errors() {
    validate_wgsl(SCENE).unwrap();
    validate_wgsl(POST).unwrap();
    validate_wgsl(SPRITES).unwrap();
    assert!(validate_wgsl("fn broken() -> f32 { return vec2f(1.0); }").is_err());
}
pub mod terrain_mesh;
pub mod virtual_feedback;
pub mod virtual_texture;
