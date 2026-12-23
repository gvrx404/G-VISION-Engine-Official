//! Windows audio output through the default CPAL device.
use crate::Mixer;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};

/// Cumulative output diagnostics since opening the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceDiagnostics {
    pub errors: u64,
    pub lock_misses: u64,
    pub stream_failures: u64,
    pub mix_failures: u64,
    pub callback_frames: u64,
}

#[derive(Default)]
struct DeviceMetrics {
    errors: AtomicU64,
    lock_misses: AtomicU64,
    stream_failures: AtomicU64,
    mix_failures: AtomicU64,
    callback_frames: AtomicU64,
}

/// Owns the output stream. Keep it alive while audio is playing.
pub struct DeviceOutput {
    _stream: cpal::Stream,
    mixer: Arc<Mutex<Mixer>>,
    metrics: Arc<DeviceMetrics>,
    stream_error: Arc<AtomicBool>,
    name: String,
    channels: u16,
}

impl DeviceOutput {
    /// Open the default output device using its preferred sample rate.
    pub fn open(voices: usize) -> Result<Self, String> {
        Self::open_named(voices, None)
    }

    /// List currently available output device names.
    pub fn available_devices() -> Result<Vec<String>, String> {
        cpal::default_host()
            .output_devices()
            .map_err(|e| e.to_string())?
            .map(|device| device.name().map_err(|e| e.to_string()))
            .collect()
    }

    /// Open an exact device name, or the system default when omitted.
    /// Duplicate names are rejected because they cannot identify a device reliably.
    pub fn open_named(voices: usize, name: Option<&str>) -> Result<Self, String> {
        let host = cpal::default_host();
        let device = if let Some(name) = name {
            let mut matches = host
                .output_devices()
                .map_err(|e| e.to_string())?
                .filter(|device| device.name().is_ok_and(|n| n == name));
            let device = matches.next().ok_or("output device not found")?;
            if matches.next().is_some() {
                return Err("output device name is ambiguous".into());
            }
            device
        } else {
            host.default_output_device().ok_or("no default output device")?
        };
        let name = device.name().map_err(|e| e.to_string())?;
        let rate = device.default_output_config().map_err(|e| e.to_string())?.sample_rate().0;
        let supported = output_config_at_rate(&device, rate)?;
        let format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        if config.channels == 0 {
            return Err("output has no channels".into());
        }
        let mixer = Arc::new(Mutex::new(Mixer::new(config.sample_rate.0, voices).map_err(|e| e.to_string())?));
        let metrics = Arc::<DeviceMetrics>::default();
        let stream_error = Arc::new(AtomicBool::new(false));
        let stream = make_stream(&device, &config, format, &mixer, &metrics, &stream_error)?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Self { _stream: stream, mixer, metrics, stream_error, name, channels: config.channels })
    }

    /// Number of channels in the active hardware output stream.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Switch output while retaining voices and mixer state. The new device
    /// must support the mixer's sample rate. Failure leaves the old stream in place.
    pub fn switch_device(&mut self, name: Option<&str>) -> Result<(), String> {
        let rate = self.mixer.lock().map_err(|_| "mixer lock poisoned")?.sample_rate();
        let host = cpal::default_host();
        let device = if let Some(name) = name {
            let mut matches = host
                .output_devices()
                .map_err(|e| e.to_string())?
                .filter(|device| device.name().is_ok_and(|n| n == name));
            let device = matches.next().ok_or("output device not found")?;
            if matches.next().is_some() {
                return Err("output device name is ambiguous".into());
            }
            device
        } else {
            host.default_output_device().ok_or("no default output device")?
        };
        let device_name = device.name().map_err(|e| e.to_string())?;
        let supported = output_config_at_rate(&device, rate)?;
        let format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        if config.channels == 0 {
            return Err("output has no channels".into());
        }
        let stream_error = Arc::new(AtomicBool::new(false));
        let stream = make_stream(&device, &config, format, &self.mixer, &self.metrics, &stream_error)?;
        let healthy = !self.has_stream_error();
        if healthy {
            self._stream.pause().map_err(|e| e.to_string())?;
        }
        if let Err(error) = stream.play() {
            if healthy {
                let _ = self._stream.play();
            }
            return Err(error.to_string());
        }
        self._stream = stream;
        self.stream_error = stream_error;
        self.name = device_name;
        self.channels = config.channels;
        Ok(())
    }

    /// Keep the lock short. Contention produces silence in the callback.
    pub fn mixer(&self) -> &Arc<Mutex<Mixer>> {
        &self.mixer
    }

    /// Stream errors and callback lock misses observed since opening.
    pub fn error_count(&self) -> u64 {
        self.metrics.errors.load(Ordering::Relaxed)
    }

    /// Counters are read independently and can change during the snapshot.
    pub fn diagnostics(&self) -> DeviceDiagnostics {
        DeviceDiagnostics {
            errors: self.metrics.errors.load(Ordering::Relaxed),
            lock_misses: self.metrics.lock_misses.load(Ordering::Relaxed),
            stream_failures: self.metrics.stream_failures.load(Ordering::Relaxed),
            mix_failures: self.metrics.mix_failures.load(Ordering::Relaxed),
            callback_frames: self.metrics.callback_frames.load(Ordering::Relaxed),
        }
    }

    /// A device stream error has occurred. Switching creates a fresh stream.
    pub fn has_stream_error(&self) -> bool {
        self.stream_error.load(Ordering::Acquire)
    }
}

fn supported_format(format: SampleFormat) -> bool {
    matches!(format, SampleFormat::F32 | SampleFormat::I16 | SampleFormat::U16)
}

/// Prefer the device default when usable. Otherwise choose a supported
/// format at the mixer's rate, favoring stereo and floating-point output.
fn output_config_at_rate(device: &cpal::Device, rate: u32) -> Result<cpal::SupportedStreamConfig, String> {
    let default = device.default_output_config().map_err(|e| e.to_string())?;
    if default.sample_rate().0 == rate && default.channels() > 0 && supported_format(default.sample_format()) {
        return Ok(default);
    }
    device
        .supported_output_configs()
        .map_err(|e| e.to_string())?
        .filter(|c| c.channels() > 0 && c.min_sample_rate().0 <= rate && rate <= c.max_sample_rate().0)
        .filter(|c| supported_format(c.sample_format()))
        .min_by_key(|c| (c.channels().abs_diff(2), c.sample_format() != SampleFormat::F32))
        .ok_or_else(|| "device does not support mixer sample rate and output format".into())
        .map(|c| c.with_sample_rate(cpal::SampleRate(rate)))
}

fn make_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    format: SampleFormat,
    mixer: &Arc<Mutex<Mixer>>,
    metrics: &Arc<DeviceMetrics>,
    stream_error: &Arc<AtomicBool>,
) -> Result<cpal::Stream, String> {
    match format {
        SampleFormat::F32 => build::<f32>(device, config, mixer, metrics, stream_error),
        SampleFormat::I16 => build::<i16>(device, config, mixer, metrics, stream_error),
        SampleFormat::U16 => build::<u16>(device, config, mixer, metrics, stream_error),
        _ => return Err(format!("unsupported output sample format {format:?}")),
    }
    .map_err(|e| e.to_string())
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mixer: &Arc<Mutex<Mixer>>,
    metrics: &Arc<DeviceMetrics>,
    stream_error: &Arc<AtomicBool>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: SizedSample + FromSample<f32>,
{
    let mixer = Arc::clone(mixer);
    let metrics = Arc::clone(metrics);
    let stream_metrics = Arc::clone(&metrics);
    let failed = Arc::clone(stream_error);
    let failure_callback = Arc::clone(stream_error);
    let channels = usize::from(config.channels);
    let mut scratch = [0f32; 1024];
    device.build_output_stream(
        config,
        move |output: &mut [T], _| {
            metrics.callback_frames.fetch_add((output.len() / channels) as u64, Ordering::Relaxed);
            if failed.load(Ordering::Acquire) {
                output.fill(T::from_sample(0.));
                return;
            }
            let Ok(mut mixer) = mixer.try_lock() else {
                output.fill(T::from_sample(0.));
                metrics.lock_misses.fetch_add(1, Ordering::Relaxed);
                metrics.errors.fetch_add(1, Ordering::Relaxed);
                return;
            };
            for block in output.chunks_mut(512 * channels) {
                let frames = block.len() / channels;
                let stereo = &mut scratch[..frames * 2];
                if mixer.mix_into(stereo).is_err() {
                    block.fill(T::from_sample(0.));
                    metrics.mix_failures.fetch_add(1, Ordering::Relaxed);
                    metrics.errors.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                write_channels(block, stereo, channels);
            }
        },
        move |_| {
            failure_callback.store(true, Ordering::Release);
            stream_metrics.stream_failures.fetch_add(1, Ordering::Relaxed);
            stream_metrics.errors.fetch_add(1, Ordering::Relaxed);
        },
        None,
    )
}

/// Map stereo mixer frames to the device's channel layout. Extra channels
/// and any incomplete trailing frame are silent.
fn write_channels<T: SizedSample + FromSample<f32>>(output: &mut [T], stereo: &[f32], channels: usize) {
    output.fill(T::from_sample(0.));
    if channels == 0 {
        return;
    }
    for (frame, pair) in output.chunks_exact_mut(channels).zip(stereo.as_chunks::<2>().0.iter()) {
        if channels == 1 {
            frame[0] = T::from_sample((pair[0] + pair[1]) * 0.5);
        } else {
            frame[0] = T::from_sample(pair[0]);
            frame[1] = T::from_sample(pair[1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_selects_formats_supported_by_the_callback() {
        assert!(supported_format(SampleFormat::F32));
        assert!(supported_format(SampleFormat::I16));
        assert!(supported_format(SampleFormat::U16));
        assert!(!supported_format(SampleFormat::I32));
    }

    #[test]
    fn maps_stereo_to_device_channels_without_leaving_stale_samples() {
        let stereo = [1., -0.5, 0.25, 0.75];
        let mut mono = [9.; 2];
        write_channels(&mut mono, &stereo, 1);
        assert_eq!(mono, [0.25, 0.5]);
        let mut surround = [9.; 9];
        write_channels(&mut surround, &stereo, 4);
        assert_eq!(surround, [1., -0.5, 0., 0., 0.25, 0.75, 0., 0., 0.]);
        let mut silent = [9.; 2];
        write_channels(&mut silent, &stereo, 0);
        assert_eq!(silent, [0., 0.]);
    }
}
