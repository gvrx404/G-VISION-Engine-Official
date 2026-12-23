//! Cook authored animation markers into runtime event tracks.
use gv_animation::events::{AnimationEvent, EventTrack};
use std::{
    fs::OpenOptions,
    io::{self, Read, Write},
    path::Path,
};

const MAX_SOURCE_BYTES: u64 = 8 * 1024 * 1024;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    duration: f64,
    events: Vec<Marker>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Marker {
    time: f64,
    name: String,
}

/// Convert a JSON marker document into a validated runtime track.
pub fn cook_json(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err(invalid("Animation event source exceeds size limit".into()));
    }
    let source: Source = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
    let events = source.events.into_iter().map(|event| AnimationEvent { time: event.time, name: event.name }).collect();
    let track = EventTrack::new(source.duration, events).map_err(|e| invalid(e.to_string()))?;
    track.to_bytes().map_err(|e| invalid(e.to_string()))
}

/// Cook a new file without overwriting an existing destination.
pub fn cook_file(source: &Path, output: &Path) -> io::Result<()> {
    let mut bytes = Vec::new();
    std::fs::File::open(source)?.take(MAX_SOURCE_BYTES + 1).read_to_end(&mut bytes)?;
    let cooked = cook_json(&bytes)?;
    let mut file = OpenOptions::new().write(true).create_new(true).open(output)?;
    if let Err(error) = file.write_all(&cooked).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(output);
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_events_cook_and_validate() {
        let bytes = cook_json(br#"{"duration":2,"events":[{"time":0.5,"name":"step"}]}"#).unwrap();
        let track = EventTrack::from_bytes(&bytes).unwrap();
        assert_eq!(track.duration(), 2.);
        assert!(cook_json(br#"{"duration":2,"events":[{"time":2,"name":"end"}]}"#).is_err());
        assert!(cook_json(br#"{"duration":2,"events":[],"typo":1}"#).is_err());
    }

    #[test]
    fn cooking_preserves_existing_output() {
        let dir = std::env::temp_dir().join(format!("gv-events-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let source = dir.join("source.json");
        let output = dir.join("events.bin");
        std::fs::write(&source, br#"{"duration":1,"events":[]}"#).unwrap();
        cook_file(&source, &output).unwrap();
        let original = std::fs::read(&output).unwrap();
        assert!(cook_file(&source, &output).is_err());
        assert_eq!(std::fs::read(&output).unwrap(), original);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
