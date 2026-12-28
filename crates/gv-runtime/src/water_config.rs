use glam::{DVec2, Vec2};
use std::io::Read;
use std::path::Path;

const MAX_CONFIG_BYTES: u64 = 64 * 1024;
const MAX_WATER_BODIES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterRegionSettings {
    pub min: DVec2,
    pub max: DVec2,
    pub level: f64,
    pub current: Vec2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaterProjectSettings {
    pub rain_intensity: f32,
    pub bodies: Vec<WaterRegionSettings>,
}

impl WaterProjectSettings {
    /// Format settings in the editable `GWW1` project file format.
    pub fn to_text(&self) -> String {
        let mut text = format!("GWW1 {:.6}\n", self.rain_intensity);
        for body in &self.bodies {
            text.push_str(&format!(
                "body {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
                body.min.x, body.min.y, body.max.x, body.max.y, body.level, body.current.x, body.current.y
            ));
        }
        text
    }

    pub fn water_bodies(&self) -> Result<Vec<gv_terrain::water::WaterBody>, String> {
        let mut bodies = Vec::new();
        bodies.try_reserve_exact(self.bodies.len()).map_err(|error| error.to_string())?;
        for region in &self.bodies {
            let surface = gv_terrain::water::WaterSurface::new(region.level, Vec::new())
                .ok_or("Water region has an invalid surface level")?;
            let body = gv_terrain::water::WaterBody::new(region.min, region.max, surface)
                .ok_or("Water region has invalid bounds")?;
            bodies.push(body);
        }
        Ok(bodies)
    }
}

impl WaterProjectSettings {
    /// Parse `GWW1 <rain>` followed by bounded `body` rows containing seven numbers.
    pub fn parse(source: &str) -> Result<Self, String> {
        if source.len() as u64 > MAX_CONFIG_BYTES {
            return Err("Water configuration exceeds 64 KiB".into());
        }
        let mut lines = source.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#'));
        let header = lines.next().ok_or("Water configuration is empty")?;
        let header = header.split_whitespace().collect::<Vec<_>>();
        if header.len() != 2 || header[0] != "GWW1" {
            return Err("Water configuration must begin with `GWW1 <rain intensity>`".into());
        }
        let rain_intensity = header[1].parse::<f32>().map_err(|error| error.to_string())?;
        if !rain_intensity.is_finite() || !(0.0..=1.0).contains(&rain_intensity) {
            return Err("Rain intensity must be finite and between zero and one".into());
        }
        let mut bodies = Vec::new();
        for (line_index, line) in lines.enumerate() {
            if bodies.len() >= MAX_WATER_BODIES {
                return Err("Water configuration exceeds 256 bodies".into());
            }
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() != 8 || fields[0] != "body" {
                return Err(format!("Water body row {} needs seven numeric values", line_index + 2));
            }
            let numbers = fields[1..]
                .iter()
                .map(|field| field.parse::<f64>().map_err(|error| error.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            if numbers.iter().any(|value| !value.is_finite()) {
                return Err(format!("Water body row {} contains a non-finite value", line_index + 2));
            }
            let current = Vec2::new(numbers[5] as f32, numbers[6] as f32);
            if !current.is_finite() || current.abs().max_element() > 50.0 {
                return Err(format!("Water body row {} current must be at most 50 m/s per axis", line_index + 2));
            }
            if numbers[0] >= numbers[2] || numbers[1] >= numbers[3] {
                return Err(format!("Water body row {} has invalid bounds", line_index + 2));
            }
            bodies.push(WaterRegionSettings {
                min: DVec2::new(numbers[0], numbers[1]),
                max: DVec2::new(numbers[2], numbers[3]),
                level: numbers[4],
                current,
            });
        }
        Ok(Self { rain_intensity, bodies })
    }

    pub fn read_file(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| file.take(MAX_CONFIG_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|error| format!("Could not read water configuration: {error}"))?;
        if bytes.len() as u64 > MAX_CONFIG_BYTES {
            return Err("Water configuration exceeds 64 KiB".into());
        }
        let source =
            std::str::from_utf8(&bytes).map_err(|error| format!("Water configuration is not UTF-8: {error}"))?;
        Self::parse(source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rain_and_multiple_finite_water_regions() {
        let settings = WaterProjectSettings::parse(
            "# project water\nGWW1 0.4\nbody -2 -3 5 7 1.5 0.2 -0.4\nbody 10 0 20 4 2 0 1\n",
        )
        .unwrap();
        assert_eq!(settings.rain_intensity, 0.4);
        assert_eq!(settings.bodies.len(), 2);
        assert_eq!(settings.bodies[0].current, Vec2::new(0.2, -0.4));
        assert_eq!(settings.bodies[1].level, 2.0);
    }

    #[test]
    fn rejects_malformed_or_unbounded_water_projects() {
        assert!(WaterProjectSettings::parse("GWW1 1.1").is_err());
        assert!(WaterProjectSettings::parse("GWW1 0\nbody 0 0 0 2 1 0 0").is_err());
        assert!(WaterProjectSettings::parse("GWW1 0\nbody 0 0 2 2 NaN 0 0").is_err());
        assert!(WaterProjectSettings::parse(&format!("GWW1 0\n{}", "x".repeat(65 * 1024))).is_err());
    }
}
