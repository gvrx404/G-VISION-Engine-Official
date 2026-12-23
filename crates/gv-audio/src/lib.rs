//! Device-independent PCM mixing for G-VISION.
use glam::Vec3;
use std::sync::Arc;
#[cfg(all(windows, feature = "device-output"))]
pub mod device;
pub mod wav;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum AudioError {
    #[error("invalid PCM clip")]
    Clip,
    #[error("invalid mixer or voice parameters")]
    Parameters,
    #[error("voice capacity exhausted")]
    Capacity,
}

/// Interleaved mono or stereo floating-point PCM.
#[derive(Clone)]
pub struct PcmClip {
    samples: Arc<[f32]>,
    rate: u32,
    channels: usize,
    start_frame: usize,
    frame_count: usize,
}

impl PcmClip {
    pub fn new(samples: Vec<f32>, rate: u32, channels: usize) -> Result<Self, AudioError> {
        if rate == 0
            || !matches!(channels, 1 | 2)
            || samples.is_empty()
            || !samples.len().is_multiple_of(channels)
            || samples.iter().any(|s| !s.is_finite() || s.abs() > 1.)
        {
            return Err(AudioError::Clip);
        }
        let frame_count = samples.len() / channels;
        Ok(Self { samples: samples.into(), rate, channels, start_frame: 0, frame_count })
    }

    pub fn frames(&self) -> usize {
        self.frame_count
    }

    /// Duration in seconds at the source sample rate.
    pub fn duration(&self) -> f64 {
        self.frame_count as f64 / f64::from(self.rate)
    }

    /// Create a nonempty frame range sharing the original PCM storage.
    /// Ranges are relative to this clip, including for nested slices.
    pub fn slice_frames(&self, range: std::ops::Range<usize>) -> Result<Self, AudioError> {
        if range.start >= range.end || range.end > self.frame_count {
            return Err(AudioError::Clip);
        }
        Ok(Self {
            samples: self.samples.clone(),
            rate: self.rate,
            channels: self.channels,
            start_frame: self.start_frame + range.start,
            frame_count: range.end - range.start,
        })
    }

    /// Read a frame relative to this clip.
    pub fn frame(&self, index: usize) -> Option<&[f32]> {
        if index >= self.frame_count {
            return None;
        }
        let start = (self.start_frame + index) * self.channels;
        Some(&self.samples[start..start + self.channels])
    }

    fn bin_samples(&self, bin: usize, bins: usize) -> &[f32] {
        // Match floor(frame * bins / frames) without integer overflow.
        let boundary = |i: usize| ((i as u128 * self.frames() as u128).div_ceil(bins as u128)) as usize;
        let start = (self.start_frame + boundary(bin)) * self.channels;
        let end = (self.start_frame + boundary(bin + 1)) * self.channels;
        &self.samples[start..end]
    }

    /// Peak absolute amplitude per time bin, across all channels.
    pub fn peak_envelope(&self, bins: usize) -> Vec<f32> {
        let mut output = Vec::new();
        self.peak_envelope_into(bins, &mut output);
        output
    }

    /// Write at most 4096 bins into reusable storage.
    pub fn peak_envelope_into(&self, bins: usize, output: &mut Vec<f32>) {
        let bins = bins.min(4096).min(self.frames());
        output.clear();
        output.reserve(bins);
        for bin in 0..bins {
            output.push(self.bin_samples(bin, bins).iter().fold(0f32, |peak, sample| peak.max(sample.abs())));
        }
    }

    /// Root mean square amplitude per time bin across all channels.
    pub fn rms_envelope(&self, bins: usize) -> Vec<f32> {
        let mut output = Vec::new();
        self.rms_envelope_into(bins, &mut output);
        output
    }

    /// Write RMS bins into reusable storage using the same boundaries as peaks.
    pub fn rms_envelope_into(&self, bins: usize, output: &mut Vec<f32>) {
        let bins = bins.min(4096).min(self.frames());
        output.clear();
        output.reserve(bins);
        for bin in 0..bins {
            let samples = self.bin_samples(bin, bins);
            let sum = samples.iter().map(|&sample| f64::from(sample).powi(2)).sum::<f64>();
            output.push((sum / samples.len() as f64).sqrt() as f32);
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }
}

/// Device-independent statistics for one mixed output block.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct MixStats {
    pub mixed_voices: usize,
    pub completed_voices: usize,
    pub clipped_samples: usize,
    /// Peak after master gain and before clipping.
    pub peak: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoiceId(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum AudioBus {
    Effects = 0,
    Music = 1,
    Dialogue = 2,
}

#[derive(Clone, Copy)]
struct GainRamp {
    current: f32,
    target: f32,
    remaining: u32,
}

impl Default for GainRamp {
    fn default() -> Self {
        Self { current: 1., target: 1., remaining: 0 }
    }
}

impl GainRamp {
    fn set(&mut self, target: f32, frames: u32) -> Result<(), AudioError> {
        if !target.is_finite() || !(0. ..=1.).contains(&target) {
            return Err(AudioError::Parameters);
        }
        self.target = target;
        self.remaining = frames;
        if frames == 0 {
            self.current = target;
        }
        Ok(())
    }

    fn next(&mut self) -> f32 {
        if self.remaining > 0 {
            self.current += (self.target - self.current) / self.remaining as f32;
            self.remaining -= 1;
            if self.remaining == 0 {
                self.current = self.target;
            }
        }
        self.current
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VoiceSettings {
    pub gain: f32,
    /// Linear stereo balance in [-1, 1].
    pub pan: f32,
    pub looping: bool,
    pub priority: i32,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self { gain: 1., pan: 0., looping: false, priority: 0 }
    }
}

/// Read-only playback information for an active voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceStatus {
    pub id: VoiceId,
    pub source_frame: f64,
    pub source_frames: usize,
    pub source_rate: u32,
    pub gain: f32,
    pub target_gain: f32,
    pub pitch: f64,
    pub target_pitch: f64,
    pub delay_frames: u64,
    pub paused: bool,
    pub stopping: bool,
    pub looping: bool,
    pub bus: AudioBus,
    pub priority: i32,
}

struct Voice {
    id: VoiceId,
    clip: PcmClip,
    cursor: f64,
    settings: VoiceSettings,
    emitter: Option<SpatialEmitter>,
    low_pass: Option<LowPass>,
    gain: f32,
    gain_target: f32,
    gain_frames: u32,
    pitch: f64,
    pitch_target: f64,
    pitch_frames: u32,
    bus: AudioBus,
    delay_frames: u64,
    paused: bool,
    stop_after_fade: bool,
}

/// One-pole low-pass filter with independent stereo history.
struct LowPass {
    coefficient: f32,
    history: [f32; 2],
}

impl LowPass {
    fn process(&mut self, channel: usize, sample: f32) -> f32 {
        self.history[channel] += self.coefficient * (sample - self.history[channel]);
        self.history[channel]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Listener {
    pub position: Vec3,
    pub right: Vec3,
}

impl Default for Listener {
    fn default() -> Self {
        Self { position: Vec3::ZERO, right: Vec3::X }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpatialEmitter {
    pub position: Vec3,
    pub near: f32,
    pub far: f32,
}

impl SpatialEmitter {
    fn valid(self) -> bool {
        self.position.is_finite()
            && self.near.is_finite()
            && self.far.is_finite()
            && self.near >= 0.
            && self.far > self.near
    }

    fn mix(self, listener: Listener) -> (f32, f32) {
        let offset = self.position.as_dvec3() - listener.position.as_dvec3();
        let distance = offset.length();
        if !distance.is_finite() {
            return (0., 0.);
        }
        let gain = ((f64::from(self.far) - distance) / (f64::from(self.far) - f64::from(self.near))).clamp(0., 1.);
        let pan = offset.try_normalize().map_or(0., |dir| dir.dot(listener.right.as_dvec3()).clamp(-1., 1.));
        (gain as f32, pan as f32)
    }
}

pub struct Mixer {
    rate: u32,
    capacity: usize,
    next_id: u64,
    voices: Vec<Voice>,
    listener: Listener,
    buses: [GainRamp; 3],
    master: GainRamp,
}

impl Mixer {
    pub fn new(rate: u32, capacity: usize) -> Result<Self, AudioError> {
        if rate == 0 || capacity == 0 {
            return Err(AudioError::Parameters);
        }
        let mut voices = Vec::new();
        voices.try_reserve_exact(capacity).map_err(|_| AudioError::Capacity)?;
        Ok(Self {
            rate,
            capacity,
            next_id: 1,
            voices,
            listener: Listener::default(),
            buses: [GainRamp::default(); 3],
            master: GainRamp::default(),
        })
    }

    /// At capacity, replace the oldest lowest-priority voice only if the new
    /// voice has strictly higher priority.
    pub fn play(&mut self, clip: PcmClip, settings: VoiceSettings) -> Result<VoiceId, AudioError> {
        if !settings.gain.is_finite()
            || !(0. ..=1.).contains(&settings.gain)
            || !settings.pan.is_finite()
            || !(-1. ..=1.).contains(&settings.pan)
        {
            return Err(AudioError::Parameters);
        }
        let next = self.next_id.checked_add(1).ok_or(AudioError::Capacity)?;
        if self.voices.len() == self.capacity {
            let (index, voice) = self
                .voices
                .iter()
                .enumerate()
                .min_by_key(|(_, v)| (v.settings.priority, v.id.0))
                .ok_or(AudioError::Capacity)?;
            if settings.priority <= voice.settings.priority {
                return Err(AudioError::Capacity);
            }
            self.voices.remove(index);
        }
        let id = VoiceId(self.next_id);
        self.next_id = next;
        self.voices.push(Voice {
            id,
            clip,
            cursor: 0.,
            gain: settings.gain,
            gain_target: settings.gain,
            gain_frames: 0,
            pitch: 1.,
            pitch_target: 1.,
            pitch_frames: 0,
            settings,
            emitter: None,
            low_pass: None,
            bus: AudioBus::Effects,
            delay_frames: 0,
            paused: false,
            stop_after_fade: false,
        });
        Ok(id)
    }

    /// Start a group on the same output frame. All voices must fit in the
    /// available slots; this operation never steals existing voices.
    /// Invalid settings or insufficient capacity leave the mixer unchanged.
    pub fn play_group(
        &mut self,
        clips: Vec<(PcmClip, VoiceSettings)>,
        delay_frames: u64,
    ) -> Result<Vec<VoiceId>, AudioError> {
        if clips.len() > self.capacity - self.voices.len()
            || u64::try_from(clips.len()).ok().and_then(|count| self.next_id.checked_add(count)).is_none()
        {
            return Err(AudioError::Capacity);
        }
        if clips.iter().any(|(_, settings)| {
            !settings.gain.is_finite()
                || !(0. ..=1.).contains(&settings.gain)
                || !settings.pan.is_finite()
                || !(-1. ..=1.).contains(&settings.pan)
        }) {
            return Err(AudioError::Parameters);
        }
        let mut ids = Vec::new();
        ids.try_reserve_exact(clips.len()).map_err(|_| AudioError::Capacity)?;
        for (clip, settings) in clips {
            ids.push(self.play_scheduled(clip, settings, delay_frames)?);
        }
        Ok(ids)
    }

    /// Start after `delay_frames` output frames, counting from the next mix call.
    /// Scheduled voices occupy capacity and can be stopped before they start.
    pub fn play_scheduled(
        &mut self,
        clip: PcmClip,
        settings: VoiceSettings,
        delay_frames: u64,
    ) -> Result<VoiceId, AudioError> {
        let id = self.play(clip, settings)?;
        self.voices.last_mut().unwrap().delay_frames = delay_frames;
        Ok(id)
    }

    /// Pause a voice's cursor, start delay and gain ramp. Bus automation continues.
    pub fn set_voice_paused(&mut self, id: VoiceId, paused: bool) -> bool {
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return false };
        voice.paused = paused;
        true
    }

    /// Seek to a source PCM frame. The scheduled start delay is unchanged.
    pub fn seek_voice(&mut self, id: VoiceId, source_frame: usize) -> Result<bool, AudioError> {
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return Ok(false) };
        if source_frame >= voice.clip.frames() {
            return Err(AudioError::Parameters);
        }
        voice.cursor = source_frame as f64;
        if let Some(filter) = &mut voice.low_pass {
            filter.history = [0.; 2];
        }
        Ok(true)
    }

    /// Change looping without restarting the voice. Disabling looping lets
    /// the current pass finish. Returns false for an unknown voice.
    pub fn set_voice_looping(&mut self, id: VoiceId, looping: bool) -> bool {
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return false };
        voice.settings.looping = looping;
        true
    }

    /// Route a voice to a mix bus. New voices default to Effects.
    pub fn set_voice_bus(&mut self, id: VoiceId, bus: AudioBus) -> bool {
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return false };
        voice.bus = bus;
        true
    }

    pub fn set_bus_gain(&mut self, bus: AudioBus, gain: f32, frames: u32) -> Result<(), AudioError> {
        self.buses[bus as usize].set(gain, frames)
    }

    pub fn set_master_gain(&mut self, gain: f32, frames: u32) -> Result<(), AudioError> {
        self.master.set(gain, frames)
    }

    /// Ramp a voice's gain over output frames. Zero frames applies it immediately.
    /// A new ramp starts from the current gain. Returns false for an unknown voice.
    pub fn set_voice_gain(&mut self, id: VoiceId, gain: f32, frames: u32) -> Result<bool, AudioError> {
        if !gain.is_finite() || !(0. ..=1.).contains(&gain) {
            return Err(AudioError::Parameters);
        }
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return Ok(false) };
        // A new gain command cancels a pending fade stop.
        voice.stop_after_fade = false;
        voice.gain_target = gain;
        voice.gain_frames = frames;
        if frames == 0 {
            voice.gain = gain;
        }
        Ok(true)
    }

    /// Ramp playback speed in output frames. A pitch of 1 preserves source speed.
    /// Paused and scheduled voices retain their ramp until playback resumes.
    pub fn set_voice_pitch(&mut self, id: VoiceId, pitch: f64, frames: u32) -> Result<bool, AudioError> {
        if !pitch.is_finite() || !(0.25..=4.).contains(&pitch) {
            return Err(AudioError::Parameters);
        }
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return Ok(false) };
        voice.pitch_target = pitch;
        voice.pitch_frames = frames;
        if frames == 0 {
            voice.pitch = pitch;
        }
        Ok(true)
    }

    /// Set a per-voice low-pass cutoff in Hz for occlusion or underwater effects.
    /// None bypasses the filter. Cutoffs must be positive and at most Nyquist.
    pub fn set_voice_low_pass(&mut self, id: VoiceId, cutoff: Option<f32>) -> Result<bool, AudioError> {
        if cutoff.is_some_and(|hz| !hz.is_finite() || hz <= 0. || hz > self.rate as f32 * 0.5) {
            return Err(AudioError::Parameters);
        }
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else { return Ok(false) };
        match cutoff {
            Some(hz) => {
                let coefficient = -(-std::f32::consts::TAU * hz / self.rate as f32).exp_m1();
                if let Some(filter) = &mut voice.low_pass {
                    filter.coefficient = coefficient;
                } else {
                    voice.low_pass = Some(LowPass { coefficient, history: [0.; 2] });
                }
            }
            None => voice.low_pass = None,
        }
        Ok(true)
    }

    pub fn set_listener(&mut self, listener: Listener) -> Result<(), AudioError> {
        if !listener.position.is_finite() {
            return Err(AudioError::Parameters);
        }
        if !listener.right.is_finite() {
            return Err(AudioError::Parameters);
        }
        let right = listener.right.as_dvec3().try_normalize().ok_or(AudioError::Parameters)?.as_vec3();
        self.listener = Listener { right, ..listener };
        Ok(())
    }

    /// Apply the same local-space shift used by a world origin rebase.
    /// Listener orientation and voice playback state are preserved.
    pub fn shift_spatial_origin(&mut self, local_shift: Vec3) -> Result<(), AudioError> {
        if !local_shift.is_finite()
            || !(self.listener.position + local_shift).is_finite()
            || self
                .voices
                .iter()
                .filter_map(|voice| voice.emitter)
                .any(|emitter| !(emitter.position + local_shift).is_finite())
        {
            return Err(AudioError::Parameters);
        }
        self.listener.position += local_shift;
        for voice in &mut self.voices {
            if let Some(emitter) = &mut voice.emitter {
                emitter.position += local_shift;
            }
        }
        Ok(())
    }

    pub fn play_spatial(
        &mut self,
        clip: PcmClip,
        settings: VoiceSettings,
        emitter: SpatialEmitter,
    ) -> Result<VoiceId, AudioError> {
        if !emitter.valid() {
            return Err(AudioError::Parameters);
        }
        let id = self.play(clip, settings)?;
        self.voices.last_mut().unwrap().emitter = Some(emitter);
        Ok(id)
    }

    /// Update a spatial voice between mix calls. Returns false for a missing voice.
    pub fn set_emitter(&mut self, id: VoiceId, emitter: SpatialEmitter) -> Result<bool, AudioError> {
        if !emitter.valid() {
            return Err(AudioError::Parameters);
        }
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id && v.emitter.is_some()) else { return Ok(false) };
        voice.emitter = Some(emitter);
        Ok(true)
    }

    /// Update multiple spatial voices atomically between mix calls.
    /// Duplicate, missing or nonspatial IDs and invalid emitters reject the batch.
    pub fn set_emitters(&mut self, updates: &[(VoiceId, SpatialEmitter)]) -> Result<(), AudioError> {
        let mut pending = std::collections::HashMap::with_capacity(updates.len());
        for &(id, emitter) in updates {
            if !emitter.valid() || pending.insert(id, emitter).is_some() {
                return Err(AudioError::Parameters);
            }
        }
        let count =
            self.voices.iter().filter(|voice| voice.emitter.is_some() && pending.contains_key(&voice.id)).count();
        if count != pending.len() {
            return Err(AudioError::Parameters);
        }
        for voice in &mut self.voices {
            if let Some(&emitter) = pending.get(&voice.id) {
                voice.emitter = Some(emitter);
            }
        }
        Ok(())
    }

    /// Fade a playing voice to silence over output frames, then remove it.
    /// Paused or not-yet-started voices stop immediately. Explicit fades do
    /// not produce natural-completion notifications.
    pub fn stop_with_fade(&mut self, id: VoiceId, frames: u32) -> bool {
        let Some(index) = self.voices.iter().position(|v| v.id == id) else { return false };
        if frames == 0 || self.voices[index].paused || self.voices[index].delay_frames > 0 {
            self.voices.remove(index);
            return true;
        }
        let voice = &mut self.voices[index];
        voice.gain_target = 0.;
        voice.gain_frames = frames;
        voice.stop_after_fade = true;
        true
    }

    pub fn stop(&mut self, id: VoiceId) -> bool {
        let Some(index) = self.voices.iter().position(|v| v.id == id) else { return false };
        self.voices.remove(index);
        true
    }

    pub fn voice_count(&self) -> usize {
        self.voices.len()
    }

    pub fn contains_voice(&self, id: VoiceId) -> bool {
        self.voices.iter().any(|voice| voice.id == id)
    }

    /// Inspect active voices in their stable mixer order without allocating.
    pub fn voice_statuses(&self) -> impl Iterator<Item = VoiceStatus> + '_ {
        self.voices.iter().map(|voice| VoiceStatus {
            id: voice.id,
            source_frame: voice.cursor,
            source_frames: voice.clip.frames(),
            source_rate: voice.clip.rate,
            gain: voice.gain,
            target_gain: voice.gain_target,
            pitch: voice.pitch,
            target_pitch: voice.pitch_target,
            delay_frames: voice.delay_frames,
            paused: voice.paused,
            stopping: voice.stop_after_fade,
            looping: voice.settings.looping,
            bus: voice.bus,
            priority: voice.settings.priority,
        })
    }

    /// Current position in source frames, including fractional resampling progress.
    pub fn voice_position(&self, id: VoiceId) -> Option<f64> {
        self.voices.iter().find(|voice| voice.id == id).map(|voice| voice.cursor)
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Fill an interleaved stereo output buffer. Linear resampling is used and
    /// mixed samples are clipped to [-1, 1]. No allocation occurs here.
    pub fn mix_into(&mut self, output: &mut [f32]) -> Result<(), AudioError> {
        self.mix_internal::<false>(output, None).map(|_| ())
    }

    /// Mix a block and report clipping and voice completion without allocating.
    pub fn mix_with_stats(&mut self, output: &mut [f32]) -> Result<MixStats, AudioError> {
        self.mix_internal::<true>(output, None)
    }

    /// Mix and report naturally completed voice IDs. The caller must reserve
    /// space for at least the current voice count before calling. No allocation
    /// occurs during mixing. Explicitly stopped or stolen voices are excluded.
    pub fn mix_with_finished(
        &mut self,
        output: &mut [f32],
        finished: &mut Vec<VoiceId>,
    ) -> Result<MixStats, AudioError> {
        if finished.capacity() < self.voices.len() || !output.len().is_multiple_of(2) {
            return Err(AudioError::Parameters);
        }
        finished.clear();
        self.mix_internal::<true>(output, Some(finished))
    }

    fn mix_internal<const STATS: bool>(
        &mut self,
        output: &mut [f32],
        mut finished: Option<&mut Vec<VoiceId>>,
    ) -> Result<MixStats, AudioError> {
        if !output.len().is_multiple_of(2) {
            return Err(AudioError::Parameters);
        }
        output.fill(0.);
        let mut stats = MixStats::default();
        for voice in &mut self.voices {
            if voice.paused {
                continue;
            }
            let mut bus = self.buses[voice.bus as usize];
            let frames = voice.clip.frames();
            let step = f64::from(voice.clip.rate) / f64::from(self.rate);
            let (attenuation, spatial_pan) = voice.emitter.map_or((1., 0.), |e| e.mix(self.listener));
            let pan = (voice.settings.pan + spatial_pan).clamp(-1., 1.);
            let left = attenuation * (1. - pan.max(0.));
            let right = attenuation * (1. + pan.min(0.));
            let mut mixed = false;
            for frame in output.as_chunks_mut::<2>().0 {
                if voice.delay_frames > 0 {
                    voice.delay_frames -= 1;
                    bus.next();
                    continue;
                }
                if voice.cursor >= frames as f64 {
                    if !voice.settings.looping {
                        break;
                    }
                    voice.cursor %= frames as f64;
                }
                if STATS && !mixed {
                    stats.mixed_voices += 1;
                    mixed = true;
                }
                let i = voice.cursor as usize;
                let j = if i + 1 < frames {
                    i + 1
                } else if voice.settings.looping {
                    0
                } else {
                    i
                };
                let t = (voice.cursor - i as f64) as f32;
                if voice.gain_frames > 0 {
                    voice.gain += (voice.gain_target - voice.gain) / voice.gain_frames as f32;
                    voice.gain_frames -= 1;
                    if voice.gain_frames == 0 {
                        voice.gain = voice.gain_target;
                    }
                }
                let bus_gain = bus.next();
                for (channel, gain) in [left, right].into_iter().enumerate() {
                    let c = channel.min(voice.clip.channels - 1);
                    let a = voice.clip.samples[(voice.clip.start_frame + i) * voice.clip.channels + c];
                    let b = voice.clip.samples[(voice.clip.start_frame + j) * voice.clip.channels + c];
                    let sample = a + (b - a) * t;
                    let sample = match &mut voice.low_pass {
                        Some(filter) => filter.process(channel, sample),
                        None => sample,
                    };
                    frame[channel] += sample * gain * voice.gain * bus_gain;
                }
                if voice.pitch_frames > 0 {
                    voice.pitch += (voice.pitch_target - voice.pitch) / f64::from(voice.pitch_frames);
                    voice.pitch_frames -= 1;
                    if voice.pitch_frames == 0 {
                        voice.pitch = voice.pitch_target;
                    }
                }
                voice.cursor += step * voice.pitch;
                if voice.settings.looping && voice.cursor >= frames as f64 {
                    voice.cursor %= frames as f64;
                }
                if voice.stop_after_fade && voice.gain_frames == 0 {
                    break;
                }
            }
        }
        self.voices.retain(|v| {
            let stopped = v.stop_after_fade && v.gain_frames == 0;
            let active = !stopped && (v.settings.looping || v.cursor < v.clip.frames() as f64);
            if !active && !v.stop_after_fade {
                stats.completed_voices += 1;
                if let Some(ids) = finished.as_deref_mut() {
                    ids.push(v.id);
                }
            }
            active
        });
        for frame in output.as_chunks_mut::<2>().0 {
            let master = self.master.next();
            for bus in &mut self.buses {
                bus.next();
            }
            for sample in frame {
                let scaled = *sample * master;
                if STATS {
                    stats.peak = stats.peak.max(scaled.abs());
                    stats.clipped_samples += usize::from(scaled.abs() > 1.);
                }
                *sample = scaled.clamp(-1., 1.);
            }
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn grouped_voices_start_together_and_reject_invalid_batches() {
        let mut mixer = Mixer::new(4, 2).unwrap();
        let clip = PcmClip::new(vec![0.25], 4, 1).unwrap();
        let invalid = VoiceSettings { gain: f32::NAN, ..Default::default() };
        assert!(mixer.play_group(vec![(clip.clone(), invalid)], 0).is_err());
        assert_eq!(mixer.voice_count(), 0);
        let ids = mixer.play_group(vec![(clip.clone(), VoiceSettings::default()); 2], 1).unwrap();
        assert!(mixer.play_group(vec![(clip, VoiceSettings::default())], 0).is_err());
        let mut output = [0.; 4];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0., 0., 0.5, 0.5]);
        assert_eq!(ids.len(), 2);
        assert_eq!(mixer.voice_count(), 0);
    }

    #[test]
    fn finished_voice_ids_are_reported_without_allocation() {
        let mut mixer = Mixer::new(4, 2).unwrap();
        let clip = PcmClip::new(vec![0.5], 4, 1).unwrap();
        let first = mixer.play(clip.clone(), VoiceSettings::default()).unwrap();
        let looping = mixer.play(clip, VoiceSettings { looping: true, ..Default::default() }).unwrap();
        let mut output = [0.; 2];
        let mut finished = Vec::new();
        assert!(mixer.mix_with_finished(&mut output, &mut finished).is_err());
        assert!(mixer.contains_voice(first));
        finished.reserve(2);
        let capacity = finished.capacity();
        let stats = mixer.mix_with_finished(&mut output, &mut finished).unwrap();
        assert_eq!(stats.completed_voices, 1);
        assert_eq!(finished, [first]);
        assert!(mixer.contains_voice(looping));
        assert_eq!(finished.capacity(), capacity);
        mixer.stop(looping);
        mixer.mix_with_finished(&mut output, &mut finished).unwrap();
        assert!(finished.is_empty());
    }

    #[test]
    fn sliced_clips_share_storage_and_play_relative_frames() {
        let source = PcmClip::new(vec![0., 0.1, 0.2, 0.3, 0.4, 0.5], 4, 2).unwrap();
        let slice = source.slice_frames(1..3).unwrap();
        let nested = slice.slice_frames(1..2).unwrap();
        assert!(Arc::ptr_eq(&source.samples, &nested.samples));
        assert_eq!(nested.frame(0), Some(&[0.4, 0.5][..]));
        assert_eq!(slice.duration(), 0.5);
        assert_eq!(slice.peak_envelope(2), [0.3, 0.5]);
        assert!(source.slice_frames(2..2).is_err());
        assert!(source.slice_frames(0..4).is_err());
        let mut mixer = Mixer::new(4, 1).unwrap();
        mixer.play(nested, VoiceSettings::default()).unwrap();
        let mut output = [0.; 2];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0.4, 0.5]);
    }

    #[test]
    fn envelope_buffers_reuse_capacity_and_cover_uneven_bins() {
        let clip = PcmClip::new(vec![1., 0., 0.5, 0., 0.25], 48_000, 1).unwrap();
        let mut output = Vec::with_capacity(8);
        clip.peak_envelope_into(3, &mut output);
        assert_eq!(output, [1., 0.5, 0.25]);
        clip.rms_envelope_into(3, &mut output);
        assert_eq!(output, clip.rms_envelope(3));
        assert_eq!(output.capacity(), 8);
        clip.peak_envelope_into(0, &mut output);
        assert!(output.is_empty());
    }

    #[test]
    fn mix_stats_report_clipping_and_completion() {
        let mut mixer = Mixer::new(48_000, 2).unwrap();
        let clip = PcmClip::new(vec![0.75, 0.25], 48_000, 1).unwrap();
        mixer.play(clip.clone(), VoiceSettings::default()).unwrap();
        mixer.play(clip, VoiceSettings::default()).unwrap();
        let mut output = [0.; 4];
        let stats = mixer.mix_with_stats(&mut output).unwrap();
        assert_eq!(stats.mixed_voices, 2);
        assert_eq!(stats.completed_voices, 2);
        assert_eq!(stats.clipped_samples, 2);
        assert_eq!(stats.peak, 1.5);
        assert_eq!(output, [1., 1., 0.5, 0.5]);
        assert_eq!(mixer.mix_with_stats(&mut output).unwrap(), MixStats::default());
    }

    #[test]
    fn rms_envelope_uses_all_channels_and_bounded_bins() {
        let clip = super::PcmClip::new(vec![1., 0., 0., 1., 0., 0., 0., 0.], 48_000, 2).unwrap();
        let rms = clip.rms_envelope(2);
        assert!((rms[0] - 0.5f32.sqrt()).abs() < 1e-6);
        assert_eq!(rms[1], 0.);
        assert_eq!(clip.rms_envelope(100).len(), 4);
        assert!(clip.rms_envelope(0).is_empty());
    }

    #[test]
    fn impossible_voice_capacity_is_rejected() {
        assert!(matches!(super::Mixer::new(48_000, usize::MAX), Err(super::AudioError::Capacity)));
    }

    use super::*;

    #[test]
    fn spatial_batch_updates_are_atomic() {
        let clip = PcmClip::new(vec![0.5; 16], 48000, 1).unwrap();
        let mut mixer = Mixer::new(48000, 4).unwrap();
        let emitter = SpatialEmitter { position: Vec3::X, near: 0., far: 10. };
        let a = mixer.play_spatial(clip.clone(), VoiceSettings::default(), emitter).unwrap();
        let b = mixer.play_spatial(clip.clone(), VoiceSettings::default(), emitter).unwrap();
        let nonspatial = mixer.play(clip, VoiceSettings::default()).unwrap();
        let moved = SpatialEmitter { position: Vec3::Z * 4., ..emitter };
        assert!(mixer.set_emitters(&[(a, moved), (nonspatial, moved)]).is_err());
        assert!(mixer.set_emitters(&[(a, moved), (a, emitter)]).is_err());
        assert!(mixer.set_emitters(&[(a, moved), (b, SpatialEmitter { far: 0., ..emitter })]).is_err());
        assert_eq!(mixer.voices.iter().find(|v| v.id == a).unwrap().emitter.unwrap().position, Vec3::X);
        mixer.set_emitters(&[(a, moved), (b, moved)]).unwrap();
        assert_eq!(mixer.voices.iter().find(|v| v.id == b).unwrap().emitter.unwrap().position, moved.position);
    }

    #[test]
    fn spatial_origin_shift_preserves_mix_and_rejects_invalid_values() {
        let clip = PcmClip::new(vec![0.5; 8], 48_000, 1).unwrap();
        let emitter = SpatialEmitter { position: Vec3::new(4., 0., 2.), near: 1., far: 10. };
        let mut original = Mixer::new(48_000, 2).unwrap();
        let mut shifted = Mixer::new(48_000, 2).unwrap();
        original.play_spatial(clip.clone(), VoiceSettings::default(), emitter).unwrap();
        shifted.play_spatial(clip, VoiceSettings::default(), emitter).unwrap();
        assert!(shifted.shift_spatial_origin(Vec3::splat(f32::NAN)).is_err());
        shifted.shift_spatial_origin(Vec3::new(-32., 0., 16.)).unwrap();
        let mut a = [0.; 4];
        let mut b = [0.; 4];
        original.mix_into(&mut a).unwrap();
        shifted.mix_into(&mut b).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn low_pass_preserves_stereo_history_across_blocks_and_resets_on_seek() {
        let clip = PcmClip::new(vec![1., 0., 0., 1., 0., 0., 0., 0.], 48_000, 2).unwrap();
        let mut whole = Mixer::new(48_000, 1).unwrap();
        let mut split = Mixer::new(48_000, 1).unwrap();
        let a = whole.play(clip.clone(), VoiceSettings::default()).unwrap();
        let b = split.play(clip, VoiceSettings::default()).unwrap();
        assert!(whole.set_voice_low_pass(a, Some(f32::NAN)).is_err());
        assert!(whole.set_voice_low_pass(a, Some(24_001.)).is_err());
        whole.set_voice_low_pass(a, Some(1_000.)).unwrap();
        split.set_voice_low_pass(b, Some(1_000.)).unwrap();
        let mut expected = [0.; 8];
        let mut actual = [0.; 8];
        whole.mix_into(&mut expected).unwrap();
        split.mix_into(&mut actual[..4]).unwrap();
        split.mix_into(&mut actual[4..]).unwrap();
        assert_eq!(actual, expected);
        assert!(actual[0] > 0. && actual[0] < 1.);
        assert_eq!(actual[1], 0.);
        assert!(actual[2] > 0. && actual[3] > 0.);
    }

    #[test]
    fn low_pass_seek_and_bypass_reset_history() {
        let mut mixer = Mixer::new(48_000, 1).unwrap();
        let clip = PcmClip::new(vec![1., 0., 0., 0.], 48_000, 1).unwrap();
        let id = mixer.play(clip, VoiceSettings { looping: true, ..Default::default() }).unwrap();
        mixer.set_voice_low_pass(id, Some(1_000.)).unwrap();
        let mut frame = [0.; 2];
        mixer.mix_into(&mut frame).unwrap();
        mixer.seek_voice(id, 1).unwrap();
        mixer.mix_into(&mut frame).unwrap();
        assert_eq!(frame, [0.; 2]);
        mixer.set_voice_low_pass(id, None).unwrap();
        mixer.seek_voice(id, 0).unwrap();
        mixer.mix_into(&mut frame).unwrap();
        assert_eq!(frame, [1.; 2]);
    }

    #[test]
    fn paused_voice_preserves_delay_and_seek_position() {
        let mut mixer = Mixer::new(4, 1).unwrap();
        let clip = PcmClip::new(vec![0.25, 0.5, 0.75], 4, 1).unwrap();
        let id = mixer.play_scheduled(clip, VoiceSettings::default(), 1).unwrap();
        assert!(mixer.set_voice_paused(id, true));
        let mut frame = [0.; 2];
        mixer.mix_into(&mut frame).unwrap();
        assert_eq!(frame, [0.; 2]);
        assert!(mixer.seek_voice(id, 2).unwrap());
        assert!(mixer.seek_voice(id, 3).is_err());
        mixer.set_voice_paused(id, false);
        mixer.mix_into(&mut frame).unwrap();
        assert_eq!(frame, [0.; 2]);
        assert_eq!(mixer.voice_position(id), Some(2.));
        mixer.mix_into(&mut frame).unwrap();
        assert_eq!(frame, [0.75; 2]);
        assert!(!mixer.set_voice_paused(id, true));
    }

    #[test]
    fn scheduled_voice_starts_on_exact_output_frame_across_blocks() {
        let mut mixer = Mixer::new(4, 1).unwrap();
        let clip = PcmClip::new(vec![0.5, 1.], 4, 1).unwrap();
        let id = mixer.play_scheduled(clip, VoiceSettings::default(), 3).unwrap();
        let mut block = [0.; 4];
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(block, [0.; 4]);
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(block, [0., 0., 0.5, 0.5]);
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(block, [1., 1., 0., 0.]);
        assert!(!mixer.stop(id));
    }

    #[test]
    fn bus_and_master_automation_share_the_output_clock() {
        let mut mixer = Mixer::new(4, 3).unwrap();
        let clip = PcmClip::new(vec![0.25], 4, 1).unwrap();
        let settings = VoiceSettings { looping: true, ..Default::default() };
        let music = mixer.play(clip.clone(), settings).unwrap();
        let second = mixer.play(clip.clone(), settings).unwrap();
        mixer.set_voice_bus(music, AudioBus::Music);
        mixer.set_voice_bus(second, AudioBus::Music);
        mixer.play(clip, settings).unwrap();
        mixer.set_bus_gain(AudioBus::Music, 0., 2).unwrap();
        mixer.set_master_gain(0.5, 0).unwrap();
        let mut output = [0.; 4];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0.25, 0.25, 0.125, 0.125]);
        mixer.set_master_gain(1., 2).unwrap();
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0.1875, 0.1875, 0.25, 0.25]);
        assert!(mixer.set_bus_gain(AudioBus::Music, f32::NAN, 0).is_err());
    }

    #[test]
    fn gain_ramps_across_blocks_and_can_be_retargeted() {
        let mut mixer = Mixer::new(4, 1).unwrap();
        let voice = mixer
            .play(PcmClip::new(vec![1.], 4, 1).unwrap(), VoiceSettings { looping: true, ..Default::default() })
            .unwrap();
        assert!(mixer.set_voice_gain(voice, 0., 4).unwrap());
        let mut first = [0.; 4];
        mixer.mix_into(&mut first).unwrap();
        assert_eq!(first, [0.75, 0.75, 0.5, 0.5]);
        mixer.set_voice_gain(voice, 1., 2).unwrap();
        let mut second = [0.; 4];
        mixer.mix_into(&mut second).unwrap();
        assert_eq!(second, [0.75, 0.75, 1., 1.]);
        assert!(mixer.set_voice_gain(voice, f32::NAN, 0).is_err());
        mixer.set_voice_gain(voice, 0., 0).unwrap();
        mixer.mix_into(&mut second).unwrap();
        assert_eq!(second, [0.; 4]);
    }

    #[test]
    fn spatial_voice_tracks_listener_and_distance() {
        let mut mixer = Mixer::new(1, 1).unwrap();
        let emitter = SpatialEmitter { position: Vec3::X * 6., near: 2., far: 10. };
        let id = mixer
            .play_spatial(
                PcmClip::new(vec![1.], 1, 1).unwrap(),
                VoiceSettings { looping: true, ..Default::default() },
                emitter,
            )
            .unwrap();
        let mut output = [0.; 2];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0., 0.5]);
        mixer.set_listener(Listener { position: Vec3::X * 6., right: Vec3::Z }).unwrap();
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [1., 1.]);
        assert!(mixer.set_emitter(id, SpatialEmitter { position: Vec3::X * 20., ..emitter }).unwrap());
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0., 0.]);
        assert!(mixer.set_listener(Listener { right: Vec3::ZERO, ..Default::default() }).is_err());
    }

    #[test]
    fn spatial_audio_handles_extreme_finite_coordinates() {
        let mut mixer = Mixer::new(48_000, 1).unwrap();
        mixer.set_listener(Listener { position: Vec3::ZERO, right: Vec3::X * f32::MAX }).unwrap();
        let emitter = SpatialEmitter { position: Vec3::X * (f32::MAX / 2.), near: 0., far: f32::MAX };
        let (gain, pan) = emitter.mix(mixer.listener);
        assert!((gain - 0.5).abs() < 1e-6);
        assert_eq!(pan, 1.);
        let (gain, _) = emitter.mix(Listener { position: -Vec3::X * f32::MAX, right: Vec3::X });
        assert_eq!(gain, 0.);
    }

    #[test]
    fn looping_can_be_toggled_during_playback() {
        let mut mixer = Mixer::new(2, 1).unwrap();
        let id = mixer.play(PcmClip::new(vec![0.25, 0.5], 2, 1).unwrap(), VoiceSettings::default()).unwrap();
        assert!(mixer.set_voice_looping(id, true));
        let mut output = [0.; 6];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0.25, 0.25, 0.5, 0.5, 0.25, 0.25]);
        assert!(mixer.set_voice_looping(id, false));
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0.5, 0.5, 0., 0., 0., 0.]);
        assert!(!mixer.set_voice_looping(id, true));
    }

    #[test]
    fn peak_envelope_covers_stereo_frames_and_bounds_bins() {
        let clip = PcmClip::new(vec![0., -0.5, 0.25, 0., 1., 0., 0., 0.75], 4, 2).unwrap();
        assert_eq!(clip.peak_envelope(2), [0.5, 1.]);
        assert_eq!(clip.peak_envelope(100), [0.5, 0.25, 1., 0.75]);
        assert!(clip.peak_envelope(0).is_empty());
    }

    #[test]
    fn pitch_ramps_across_blocks_and_respects_pause() {
        let clip = PcmClip::new(vec![0., 0.25, 0.5, 0.75], 4, 1).unwrap();
        let mut mixer = Mixer::new(4, 1).unwrap();
        let id = mixer.play(clip, VoiceSettings { looping: true, ..Default::default() }).unwrap();
        assert!(mixer.set_voice_pitch(id, 2., 2).unwrap());
        let mut block = [0.; 2];
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(mixer.voice_position(id), Some(1.5));
        assert!(mixer.set_voice_paused(id, true));
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(mixer.voice_position(id), Some(1.5));
        assert!(mixer.set_voice_paused(id, false));
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(block, [0.375, 0.375]);
        assert_eq!(mixer.voice_position(id), Some(3.5));
        mixer.mix_into(&mut block).unwrap();
        assert_eq!(mixer.voice_position(id), Some(1.5));
        assert_eq!(mixer.set_voice_pitch(id, f64::NAN, 0), Err(AudioError::Parameters));
    }

    #[test]
    fn resamples_mono_and_releases_finished_voice() {
        let clip = PcmClip::new(vec![0., 1.], 2, 1).unwrap();
        let mut mixer = Mixer::new(4, 2).unwrap();
        mixer.play(clip, VoiceSettings::default()).unwrap();
        let mut output = [0.; 8];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0., 0., 0.5, 0.5, 1., 1., 1., 1.]);
        assert_eq!(mixer.voice_count(), 0);
    }

    #[test]
    fn loops_pan_and_priority_are_bounded() {
        let clip = PcmClip::new(vec![0.5, -0.5], 1, 2).unwrap();
        let mut mixer = Mixer::new(1, 1).unwrap();
        let old = mixer.play(clip.clone(), VoiceSettings::default()).unwrap();
        assert_eq!(mixer.play(clip.clone(), VoiceSettings::default()), Err(AudioError::Capacity));
        let id = mixer.play(clip, VoiceSettings { looping: true, pan: 1., priority: 1, ..Default::default() }).unwrap();
        assert!(!mixer.stop(old));
        let mut output = [0.; 6];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0., -0.5, 0., -0.5, 0., -0.5]);
        assert!(mixer.stop(id));
    }

    #[test]
    fn rejects_invalid_inputs_without_advancing() {
        assert!(PcmClip::new(vec![f32::NAN], 1, 1).is_err());
        assert!(PcmClip::new(vec![0.], 1, 0).is_err());
        let mut mixer = Mixer::new(1, 1).unwrap();
        mixer.play(PcmClip::new(vec![0.5], 1, 1).unwrap(), VoiceSettings::default()).unwrap();
        assert!(mixer.mix_into(&mut [0.]).is_err());
        let mut output = [0.; 2];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [0.5, 0.5]);
    }
}

#[cfg(test)]
mod voice_status_tests {
    use super::*;

    #[test]
    fn fade_stop_spans_blocks_and_does_not_report_natural_completion() {
        let mut mixer = Mixer::new(48_000, 2).unwrap();
        let clip = PcmClip::new(vec![1.; 16], 48_000, 1).unwrap();
        let id = mixer.play(clip.clone(), VoiceSettings::default()).unwrap();
        assert!(mixer.stop_with_fade(id, 4));
        let mut finished = Vec::with_capacity(2);
        let mut first = [0.; 4];
        mixer.mix_with_finished(&mut first, &mut finished).unwrap();
        assert_eq!(first, [0.75, 0.75, 0.5, 0.5]);
        assert!(mixer.contains_voice(id));
        let mut second = [0.; 8];
        let stats = mixer.mix_with_finished(&mut second, &mut finished).unwrap();
        assert_eq!(second, [0.25, 0.25, 0., 0., 0., 0., 0., 0.]);
        assert!(!mixer.contains_voice(id));
        assert!(finished.is_empty());
        assert_eq!(stats.completed_voices, 0);
        let resumed = mixer.play(clip.clone(), VoiceSettings::default()).unwrap();
        mixer.stop_with_fade(resumed, 4);
        mixer.set_voice_gain(resumed, 1., 0).unwrap();
        mixer.mix_into(&mut [0.; 12]).unwrap();
        assert!(mixer.contains_voice(resumed));
        mixer.stop(resumed);
        let scheduled = mixer.play_scheduled(clip, VoiceSettings::default(), 3).unwrap();
        assert!(mixer.stop_with_fade(scheduled, 4));
        assert!(!mixer.contains_voice(scheduled));
    }

    #[test]
    fn statuses_follow_scheduling_controls_and_completion() {
        let mut mixer = Mixer::new(48_000, 2).unwrap();
        let clip = PcmClip::new(vec![0.5; 8], 48_000, 1).unwrap();
        let id = mixer.play_scheduled(clip, VoiceSettings::default(), 2).unwrap();
        mixer.set_voice_bus(id, AudioBus::Music);
        mixer.set_voice_paused(id, true);
        let status = mixer.voice_statuses().next().unwrap();
        assert_eq!(status.id, id);
        assert_eq!(status.bus, AudioBus::Music);
        assert_eq!(status.delay_frames, 2);
        assert!(status.paused);
        mixer.set_voice_paused(id, false);
        mixer.set_voice_gain(id, 0.5, 2).unwrap();
        mixer.mix_into(&mut [0.; 8]).unwrap();
        let status = mixer.voice_statuses().next().unwrap();
        assert_eq!(status.source_frame, 2.);
        assert_eq!(status.gain, 0.5);
        assert_eq!(status.delay_frames, 0);
        mixer.mix_into(&mut [0.; 16]).unwrap();
        assert_eq!(mixer.voice_statuses().count(), 0);
    }
}
