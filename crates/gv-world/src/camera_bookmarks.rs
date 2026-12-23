//! Portable camera bookmarks for world inspection tools.
use glam::DVec3;

pub const BOOKMARK_SLOTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraBookmark {
    pub position: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub speed: f64,
    pub flying: bool,
    pub collision: bool,
}

impl CameraBookmark {
    fn valid(self) -> bool {
        self.position.is_finite()
            && self.yaw.is_finite()
            && self.pitch.is_finite()
            && self.pitch.abs() <= std::f64::consts::FRAC_PI_2
            && self.speed.is_finite()
            && self.speed > 0.
    }
}

pub type CameraBookmarks = [Option<CameraBookmark>; BOOKMARK_SLOTS];

pub fn encode(bookmarks: &CameraBookmarks) -> Option<String> {
    use std::fmt::Write;
    let mut text = String::from("GVBOOK1\n");
    for (slot, bookmark) in bookmarks.iter().enumerate() {
        if let Some(b) = bookmark {
            if !b.valid() {
                return None;
            }
            writeln!(
                &mut text,
                "{slot} {} {} {} {} {} {} {} {}",
                b.position.x,
                b.position.y,
                b.position.z,
                b.yaw,
                b.pitch,
                b.speed,
                u8::from(b.flying),
                u8::from(b.collision)
            )
            .ok()?;
        }
    }
    (text.len() <= 4096).then_some(text)
}

pub fn decode(text: &str) -> Option<CameraBookmarks> {
    if text.len() > 4096 {
        return None;
    }
    let mut lines = text.lines();
    if lines.next()? != "GVBOOK1" {
        return None;
    }
    let mut result = [None; BOOKMARK_SLOTS];
    for line in lines {
        let mut fields = line.split_whitespace();
        let slot = fields.next()?.parse::<usize>().ok()?;
        if slot >= BOOKMARK_SLOTS || result[slot].is_some() {
            return None;
        }
        let mut number = || fields.next()?.parse::<f64>().ok();
        let position = DVec3::new(number()?, number()?, number()?);
        let yaw = number()?;
        let pitch = number()?;
        let speed = number()?;
        let flag = |s: &str| match s {
            "0" => Some(false),
            "1" => Some(true),
            _ => None,
        };
        let bookmark = CameraBookmark {
            position,
            yaw,
            pitch,
            speed,
            flying: flag(fields.next()?)?,
            collision: flag(fields.next()?)?,
        };
        if fields.next().is_some() || !bookmark.valid() {
            return None;
        }
        result[slot] = Some(bookmark);
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_reject_invalid_data() {
        let bookmark = CameraBookmark {
            position: DVec3::new(-2., 10., 4.),
            yaw: 1.,
            pitch: -0.5,
            speed: 12.,
            flying: true,
            collision: false,
        };
        let slots = [None, Some(bookmark), None, None];
        let text = encode(&slots).unwrap();
        assert_eq!(decode(&text), Some(slots));
        assert!(decode(&(text.clone() + text.lines().nth(1).unwrap())).is_none());
        assert!(decode("GVBOOK1\n0 NaN 1 2 0 0 1 0 1").is_none());
        assert!(decode("GVBOOK1\n4 0 1 2 0 0 1 0 1").is_none());
        assert!(encode(&[Some(CameraBookmark { speed: 0., ..bookmark }), None, None, None]).is_none());
    }
}
