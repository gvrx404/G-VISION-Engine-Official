//! Time markers for animation playback.
use crate::{AnimationError, Playback};

const MAX_COOKED_EVENTS: usize = 65_536;
const MAX_COOKED_NAME: usize = 1024;

#[derive(Debug, Clone)]
pub struct AnimationEvent {
    pub time: f64,
    pub name: String,
}

#[derive(Debug)]
pub struct EventOccurrence<'a> {
    pub event: &'a AnimationEvent,
    /// Unwrapped playback time, including the cycle offset.
    pub time: f64,
}

/// Playback cursor for dispatching markers across successive updates.
/// Time is unwrapped so loop crossings and reverse playback remain explicit.
pub struct EventCursor<'a> {
    track: &'a EventTrack,
    playback: Playback,
    time: f64,
}

impl<'a> EventCursor<'a> {
    pub fn new(track: &'a EventTrack, playback: Playback, time: f64) -> Result<Self, AnimationError> {
        if !time.is_finite() {
            return Err(AnimationError::Clip);
        }
        Ok(Self { track, playback, time })
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// Move without dispatching markers, for example when scrubbing a timeline.
    pub fn seek(&mut self, time: f64) -> Result<(), AnimationError> {
        if !time.is_finite() {
            return Err(AnimationError::Clip);
        }
        self.time = time;
        Ok(())
    }

    /// Advance only if all crossed markers fit the limit. Errors clear output
    /// and preserve the cursor so the caller can retry with a larger limit.
    pub fn advance_into(
        &mut self,
        seconds: f64,
        limit: usize,
        output: &mut Vec<EventOccurrence<'a>>,
    ) -> Result<(), AnimationError> {
        let next = self.time + seconds;
        if !seconds.is_finite() || !next.is_finite() {
            output.clear();
            return Err(AnimationError::Clip);
        }
        self.track.between_into(self.time, next, self.playback, limit, output)?;
        self.time = next;
        Ok(())
    }
}

pub struct EventTrack {
    duration: f64,
    events: Vec<AnimationEvent>,
}

impl EventTrack {
    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Event times lie in [0, duration). Equal-time markers retain author order.
    pub fn new(duration: f64, mut events: Vec<AnimationEvent>) -> Result<Self, AnimationError> {
        if !duration.is_finite()
            || duration <= 0.
            || events.iter().any(|event| {
                !event.time.is_finite() || event.time < 0. || event.time >= duration || event.name.is_empty()
            })
        {
            return Err(AnimationError::Clip);
        }
        events.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok(Self { duration, events })
    }

    /// Create a track at a new duration while preserving normalized marker times.
    /// Markers remain inside the exclusive end of the new duration.
    pub fn retimed(&self, duration: f64) -> Result<Self, AnimationError> {
        if !duration.is_finite() || duration <= 0. {
            return Err(AnimationError::Clip);
        }
        let events = self
            .events
            .iter()
            .map(|event| AnimationEvent {
                time: ((event.time / self.duration) * duration).min(duration.next_down()),
                name: event.name.clone(),
            })
            .collect();
        Self::new(duration, events)
    }

    /// Encode a bounded, versioned event track for cooked animation assets.
    pub fn to_bytes(&self) -> Result<Vec<u8>, AnimationError> {
        if self.events.len() > MAX_COOKED_EVENTS || self.events.iter().any(|event| event.name.len() > MAX_COOKED_NAME) {
            return Err(AnimationError::Clip);
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GEV1");
        bytes.extend_from_slice(&self.duration.to_le_bytes());
        bytes.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        for event in &self.events {
            bytes.extend_from_slice(&event.time.to_le_bytes());
            bytes.extend_from_slice(&(event.name.len() as u16).to_le_bytes());
            bytes.extend_from_slice(event.name.as_bytes());
        }
        Ok(bytes)
    }

    /// Decode a complete cooked track. Invalid or trailing data is rejected.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Result<&'a [u8], AnimationError> {
            let (head, tail) = bytes.split_at_checked(count).ok_or(AnimationError::Clip)?;
            *bytes = tail;
            Ok(head)
        }
        let mut bytes = bytes;
        if take(&mut bytes, 4)? != b"GEV1" {
            return Err(AnimationError::Clip);
        }
        let duration = f64::from_le_bytes(take(&mut bytes, 8)?.try_into().map_err(|_| AnimationError::Clip)?);
        let count = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().map_err(|_| AnimationError::Clip)?) as usize;
        if count > MAX_COOKED_EVENTS || count > bytes.len() / 11 {
            return Err(AnimationError::Clip);
        }
        let mut events = Vec::with_capacity(count);
        for _ in 0..count {
            let time = f64::from_le_bytes(take(&mut bytes, 8)?.try_into().map_err(|_| AnimationError::Clip)?);
            let len = u16::from_le_bytes(take(&mut bytes, 2)?.try_into().map_err(|_| AnimationError::Clip)?) as usize;
            if len == 0 || len > MAX_COOKED_NAME {
                return Err(AnimationError::Clip);
            }
            let name = std::str::from_utf8(take(&mut bytes, len)?).map_err(|_| AnimationError::Clip)?.to_owned();
            events.push(AnimationEvent { time, name });
        }
        if !bytes.is_empty() {
            return Err(AnimationError::Clip);
        }
        Self::new(duration, events)
    }

    /// Return markers crossed in playback order. Forward uses (from, to],
    /// reverse uses [to, from). Exceeding the limit returns an error.
    pub fn between(
        &self,
        from: f64,
        to: f64,
        playback: Playback,
        limit: usize,
    ) -> Result<Vec<EventOccurrence<'_>>, AnimationError> {
        let mut output = Vec::new();
        self.between_into(from, to, playback, limit, &mut output)?;
        Ok(output)
    }

    /// Collect markers into reusable storage. Errors clear the output.
    pub fn between_into<'a>(
        &'a self,
        from: f64,
        to: f64,
        playback: Playback,
        limit: usize,
        output: &mut Vec<EventOccurrence<'a>>,
    ) -> Result<(), AnimationError> {
        output.clear();
        let result = self.between_inner(from, to, playback, limit, limit as f64 + 2., output, |_| true);
        if result.is_err() {
            output.clear();
        }
        result
    }

    /// Collect selected markers in playback order. The occurrence and cycle
    /// limits bound output and traversal independently. Errors clear output.
    #[allow(clippy::too_many_arguments)]
    pub fn between_filtered_into<'a>(
        &'a self,
        from: f64,
        to: f64,
        playback: Playback,
        limit: usize,
        max_cycle_span: u32,
        output: &mut Vec<EventOccurrence<'a>>,
        include: impl FnMut(&AnimationEvent) -> bool,
    ) -> Result<(), AnimationError> {
        output.clear();
        if max_cycle_span > 1_000_000 {
            return Err(AnimationError::Clip);
        }
        let result = self.between_inner(from, to, playback, limit, f64::from(max_cycle_span), output, include);
        if result.is_err() {
            output.clear();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn between_inner<'a>(
        &'a self,
        from: f64,
        to: f64,
        playback: Playback,
        limit: usize,
        max_cycle_span: f64,
        output: &mut Vec<EventOccurrence<'a>>,
        mut include: impl FnMut(&AnimationEvent) -> bool,
    ) -> Result<(), AnimationError> {
        if !from.is_finite() || !to.is_finite() || limit > 1_000_000 {
            return Err(AnimationError::Clip);
        }
        if from == to || self.events.is_empty() {
            return Ok(());
        }
        let forward = to > from;
        let (low, high) = if forward { (from, to) } else { (to, from) };
        let (first, last) = match playback {
            Playback::Clamp => (0, 0),
            Playback::Loop => {
                let a = (low / self.duration).floor();
                let b = (high / self.duration).floor();
                if !a.is_finite()
                    || !b.is_finite()
                    || a.abs() > 1_000_000_000.
                    || b.abs() > 1_000_000_000.
                    || b - a > max_cycle_span
                {
                    return Err(AnimationError::Clip);
                }
                (a as i64, b as i64)
            }
        };
        // Traverse cycles and markers in playback order.
        for n in 0..=last - first {
            let cycle = if forward { first + n } else { last - n };
            let offset = cycle as f64 * self.duration;
            let (begin, end) = if forward {
                (
                    self.events.partition_point(|event| offset + event.time <= from),
                    self.events.partition_point(|event| offset + event.time <= to),
                )
            } else {
                (
                    self.events.partition_point(|event| offset + event.time < to),
                    self.events.partition_point(|event| offset + event.time < from),
                )
            };
            for i in 0..end - begin {
                let index = if forward { begin + i } else { end - 1 - i };
                let event = &self.events[index];
                if !include(event) {
                    continue;
                }
                let time = offset + event.time;
                if output.len() >= limit {
                    return Err(AnimationError::Clip);
                }
                output.push(EventOccurrence { event, time });
            }
        }
        if !forward {
            // Preserve author order for simultaneous markers in either direction.
            for group in output.chunk_by_mut(|a, b| a.time == b.time) {
                group.reverse();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_retries_failed_dispatch_and_seeks_without_events() {
        let track = EventTrack::new(1., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let mut cursor = EventCursor::new(&track, Playback::Loop, 0.).unwrap();
        let mut events = Vec::new();
        assert!(cursor.advance_into(2., 1, &mut events).is_err());
        assert_eq!(cursor.time(), 0.);
        assert!(events.is_empty());
        cursor.advance_into(2., 2, &mut events).unwrap();
        assert_eq!(events.iter().map(|e| e.time).collect::<Vec<_>>(), [0.5, 1.5]);
        cursor.seek(1.).unwrap();
        cursor.advance_into(-0.75, 2, &mut events).unwrap();
        assert_eq!(events[0].time, 0.5);
        assert!(cursor.seek(f64::NAN).is_err());
        assert_eq!(cursor.time(), 0.25);
    }

    #[test]
    fn filtered_markers_respect_independent_limits_and_reverse_order() {
        let track = EventTrack::new(
            2.,
            vec![
                AnimationEvent { time: 0.5, name: "step".into() },
                AnimationEvent { time: 1., name: "sound".into() },
                AnimationEvent { time: 1., name: "step".into() },
            ],
        )
        .unwrap();
        let mut output = Vec::new();
        track.between_filtered_into(4., 0., Playback::Loop, 4, 2, &mut output, |e| e.name == "step").unwrap();
        assert_eq!(output.iter().map(|e| e.time).collect::<Vec<_>>(), [3., 2.5, 1., 0.5]);
        assert!(track.between_filtered_into(0., 4., Playback::Loop, 1, 2, &mut output, |e| e.name == "step").is_err());
        assert!(output.is_empty());
        assert!(track.between_filtered_into(0., 4., Playback::Loop, 10, 1, &mut output, |_| false).is_err());
    }

    #[test]
    fn retiming_preserves_order_and_exclusive_end() {
        let track = EventTrack::new(
            4.,
            vec![
                AnimationEvent { time: 0., name: "start".into() },
                AnimationEvent { time: 2., name: "middle".into() },
                AnimationEvent { time: 4_f64.next_down(), name: "end".into() },
            ],
        )
        .unwrap();
        let retimed = track.retimed(2.).unwrap();
        let markers = retimed.between(0., 2., Playback::Clamp, 3).unwrap();
        assert_eq!(markers.len(), 2);
        assert_eq!(markers[0].time, 1.);
        assert!(markers[1].time < 2.);
        assert!(track.retimed(f64::NAN).is_err());
        assert!(track.retimed(0.).is_err());
    }

    #[test]
    fn cooked_tracks_round_trip_and_reject_corruption() {
        let track = EventTrack::new(
            2.,
            vec![
                AnimationEvent { time: 1., name: "left foot".into() },
                AnimationEvent { time: 0., name: "start".into() },
            ],
        )
        .unwrap();
        let bytes = track.to_bytes().unwrap();
        let decoded = EventTrack::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.to_bytes().unwrap(), bytes);
        assert_eq!(decoded.between(-0.5, 1.5, Playback::Loop, 4).unwrap().len(), 2);
        for end in 0..bytes.len() {
            assert!(EventTrack::from_bytes(&bytes[..end]).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(EventTrack::from_bytes(&trailing).is_err());
        let mut invalid = bytes;
        invalid[26] = 0xff;
        assert!(EventTrack::from_bytes(&invalid).is_err());
        let huge = EventTrack::new(1., vec![AnimationEvent { time: 0., name: "x".repeat(1025) }]).unwrap();
        assert!(huge.to_bytes().is_err());
    }

    #[test]
    fn reusable_marker_buffer_clears_on_failure() {
        let track = EventTrack::new(1., vec![AnimationEvent { time: 0.5, name: "step".into() }]).unwrap();
        let mut output = Vec::with_capacity(8);
        let pointer = output.as_ptr();
        track.between_into(0., 2., Playback::Loop, 2, &mut output).unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output.as_ptr(), pointer);
        assert!(track.between_into(0., 3., Playback::Loop, 1, &mut output).is_err());
        assert!(output.is_empty());
    }

    #[test]
    fn indexed_marker_ranges_match_reference_across_cycles() {
        let track = EventTrack::new(
            1.,
            (0..32).map(|i| AnimationEvent { time: (i / 2) as f64 / 16., name: i.to_string() }).collect(),
        )
        .unwrap();
        for a in -24..=24 {
            for b in -24..=24 {
                let (from, to) = (a as f64 / 8., b as f64 / 8.);
                let mut expected = Vec::new();
                for cycle in -3..=3 {
                    for event in &track.events {
                        let time = cycle as f64 + event.time;
                        if (to > from && time > from && time <= to) || (to < from && time >= to && time < from) {
                            expected.push((time, event.name.as_str()));
                        }
                    }
                }
                expected.sort_by(|a, b| if to > from { a.0.total_cmp(&b.0) } else { b.0.total_cmp(&a.0) });
                let actual: Vec<_> = track
                    .between(from, to, Playback::Loop, 1000)
                    .unwrap()
                    .into_iter()
                    .map(|e| (e.time, e.event.name.as_str()))
                    .collect();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn simultaneous_markers_keep_author_order_in_reverse() {
        let track = EventTrack::new(
            1.,
            vec![
                AnimationEvent { time: 0.25, name: "left".into() },
                AnimationEvent { time: 0.25, name: "sound".into() },
                AnimationEvent { time: 0.75, name: "right".into() },
            ],
        )
        .unwrap();
        let names = |from, to| {
            track
                .between(from, to, Playback::Clamp, 3)
                .unwrap()
                .into_iter()
                .map(|e| e.event.name.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(0., 1.), ["left", "sound", "right"]);
        assert_eq!(names(1., 0.), ["right", "left", "sound"]);
    }

    #[test]
    fn markers_cross_loops_in_both_directions() {
        let track = EventTrack::new(
            1.,
            vec![AnimationEvent { time: 0., name: "start".into() }, AnimationEvent { time: 0.5, name: "step".into() }],
        )
        .unwrap();
        let forward = track.between(0.5, 2., Playback::Loop, 4).unwrap();
        assert_eq!(forward.iter().map(|e| e.time).collect::<Vec<_>>(), vec![1., 1.5, 2.]);
        let reverse = track.between(2., 0.5, Playback::Loop, 4).unwrap();
        assert_eq!(reverse.iter().map(|e| e.time).collect::<Vec<_>>(), vec![1.5, 1., 0.5]);
        assert!(track.between(0., 10., Playback::Loop, 2).is_err());
        assert!(track.between(0., f64::NAN, Playback::Clamp, 2).is_err());
    }
}
