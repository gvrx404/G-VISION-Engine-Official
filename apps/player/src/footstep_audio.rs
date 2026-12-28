use glam::Vec3;
use gv_audio::{device::DeviceOutput, wav, Listener, PcmClip, SpatialEmitter, VoiceSettings};
use gv_runtime::FootstepSoundId;
use std::path::{Path, PathBuf};

const MAP_FILE: &str = "assets/footsteps.gvsteps";
const MAX_CLIP_BYTES: usize = 32 * 1024 * 1024;

pub struct FootstepAudio {
    clips: [Option<PcmClip>; 4],
    output: Option<DeviceOutput>,
}

impl FootstepAudio {
    pub fn load_project(root: &Path) -> Result<Self, String> {
        let mut clips = std::array::from_fn(|_| None);
        let map_path = root.join(MAP_FILE);
        if map_path.exists() {
            let bytes = gv_project::read_asset(root, Path::new(MAP_FILE), 4096)?;
            let source = std::str::from_utf8(&bytes).map_err(|error| format!("Footstep map is not UTF-8: {error}"))?;
            for (sound, relative) in parse_map(source)? {
                let bytes = gv_project::read_asset(root, &relative, MAX_CLIP_BYTES)?;
                let clip = wav::decode(&bytes, 2_000_000).map_err(|error| format!("Invalid footstep WAVE: {error}"))?;
                clips[slot(sound)] = Some(clip);
            }
        }
        Ok(Self { clips, output: None })
    }

    pub fn play(&mut self, sound: FootstepSoundId, position: Vec3, listener: Listener) -> Result<(), String> {
        let Some(clip) = self.clips[slot(sound)].clone() else { return Ok(()) };
        if self.output.is_none() {
            self.output = Some(DeviceOutput::open_named(16, None)?);
        }
        let output = self.output.as_ref().ok_or("Audio output did not initialize")?;
        let mut mixer = output.mixer().lock().map_err(|_| "Audio mixer lock poisoned")?;
        mixer.set_listener(listener).map_err(|error| error.to_string())?;
        mixer
            .play_spatial(clip, VoiceSettings::default(), SpatialEmitter { position, near: 0.5, far: 16.0 })
            .map_err(|error| error.to_string())?;
        Ok(())
    }
}

fn parse_map(source: &str) -> Result<Vec<(FootstepSoundId, PathBuf)>, String> {
    if source.len() > 4096 {
        return Err("Footstep map exceeds 4 KiB".into());
    }
    let mut entries = Vec::new();
    let mut seen = [false; 4];
    for (line_index, line) in source.lines().map(str::trim).enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() != 2 {
            return Err(format!("Footstep map row {} needs a sound ID and project asset path", line_index + 1));
        }
        let sound = match fields[0] {
            "soft_step" => FootstepSoundId::SoftStep,
            "stone_step" => FootstepSoundId::StoneStep,
            "wet_step" => FootstepSoundId::WetStep,
            "splash" => FootstepSoundId::Splash,
            _ => return Err(format!("Footstep map row {} has an unknown sound ID", line_index + 1)),
        };
        let index = slot(sound);
        if std::mem::replace(&mut seen[index], true) {
            return Err(format!("Footstep map row {} duplicates a sound ID", line_index + 1));
        }
        let path = PathBuf::from(fields[1]);
        if path.as_os_str().is_empty()
            || path.components().any(|component| !matches!(component, std::path::Component::Normal(_)))
        {
            return Err(format!("Footstep map row {} has an unsafe project asset path", line_index + 1));
        }
        entries.push((sound, path));
    }
    Ok(entries)
}

fn slot(sound: FootstepSoundId) -> usize {
    match sound {
        FootstepSoundId::SoftStep => 0,
        FootstepSoundId::StoneStep => 1,
        FootstepSoundId::WetStep => 2,
        FootstepSoundId::Splash => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_parser_accepts_all_ids_and_rejects_duplicate_or_unsafe_paths() {
        let entries = parse_map(
            "soft_step assets/audio/soil.wav\nstone_step assets/audio/rock.wav\nwet_step assets/audio/mud.wav\nsplash assets/audio/water.wav\n",
        )
        .unwrap();
        assert_eq!(entries.len(), 4);
        assert!(parse_map("soft_step assets/one.wav\nsoft_step assets/two.wav\n").is_err());
        assert!(parse_map("splash ../outside.wav\n").is_err());
        assert!(parse_map("unknown assets/a.wav\n").is_err());
        assert!(parse_map(&"#".repeat(4097)).is_err());
    }
}
