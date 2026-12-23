//! Ray queries against resident terrain triangles.
use super::WorldStream;
use glam::DVec3;
use gv_terrain::region_at;

#[derive(Debug, Clone, Copy)]
pub struct TerrainHit {
    pub position: DVec3,
    /// Upward-facing triangle normal.
    pub normal: DVec3,
    /// Distance in world units along the normalized ray.
    pub distance: f64,
}

fn unit_direction(direction: DVec3) -> Option<DVec3> {
    if !direction.is_finite() {
        return None;
    }
    let scale = direction.abs().max_element();
    if scale == 0. {
        return None;
    }
    // Divide components directly to also support subnormal input magnitudes.
    let scaled = DVec3::new(direction.x / scale, direction.y / scale, direction.z / scale);
    Some(scaled / scaled.length())
}

fn triangle_hit(origin: DVec3, direction: DVec3, a: DVec3, b: DVec3, c: DVec3) -> Option<(f64, DVec3)> {
    let ab = b - a;
    let ac = c - a;
    let p = direction.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = det.recip();
    let t = origin - a;
    let u = t.dot(p) * inv;
    let q = t.cross(ab);
    let v = direction.dot(q) * inv;
    let distance = ac.dot(q) * inv;
    if u < -1e-9 || v < -1e-9 || u + v > 1. + 1e-9 || distance < -1e-9 {
        return None;
    }
    Some((distance.max(0.), ab.cross(ac).normalize()))
}

impl WorldStream {
    /// Check every traversed horizontal terrain cell for a resident, non-hole surface.
    /// Returns false for invalid coordinates or when the traversal budget is exceeded.
    pub fn terrain_segment_resident(&self, from: DVec3, to: DVec3) -> bool {
        terrain_segment_resident(from, to, |x, z| self.height(x, z))
    }

    /// Find the nearest intersection with resident, non-hole terrain.
    /// Direction is normalized internally. Unloaded cells are skipped.
    /// Queries visit at most one million horizontal cells.
    pub fn raycast_terrain(&self, origin: DVec3, direction: DVec3, max_distance: f64) -> Option<TerrainHit> {
        raycast_resident_terrain(self.side, origin, direction, max_distance, |id| self.region(id))
    }
}

/// Check horizontal cells, including both neighbors at a crossed corner.
pub(crate) fn terrain_segment_resident(from: DVec3, to: DVec3, height: impl Fn(f64, f64) -> Option<f64>) -> bool {
    if !from.is_finite() || !to.is_finite() || height(from.x, from.z).is_none() || height(to.x, to.z).is_none() {
        return false;
    }
    let delta = to - from;
    if !delta.is_finite() {
        return false;
    }
    let mut x = from.x.floor() as i64;
    let mut z = from.z.floor() as i64;
    let end_x = to.x.floor() as i64;
    let end_z = to.z.floor() as i64;
    let sx = if delta.x > 0. {
        1
    } else if delta.x < 0. {
        -1
    } else {
        0
    };
    let sz = if delta.z > 0. {
        1
    } else if delta.z < 0. {
        -1
    } else {
        0
    };
    let boundary = |cell: i64, step: i64, start: f64, d: f64| {
        if step == 0 {
            f64::INFINITY
        } else {
            ((cell + i64::from(step > 0)) as f64 - start) / d
        }
    };
    let mut tx = boundary(x, sx, from.x, delta.x);
    let mut tz = boundary(z, sz, from.z, delta.z);
    let dx = if sx == 0 { f64::INFINITY } else { delta.x.abs().recip() };
    let dz = if sz == 0 { f64::INFINITY } else { delta.z.abs().recip() };
    for _ in 0..1_000_000 {
        if height(x as f64 + 0.5, z as f64 + 0.5).is_none() {
            return false;
        }
        if x == end_x && z == end_z {
            return true;
        }
        // The endpoint was checked above. Avoid visiting cells beyond it.
        if tx.min(tz) >= 1. {
            return true;
        }
        if tx <= tz {
            let corner = tx == tz;
            let Some(next) = x.checked_add(sx) else { return false };
            if corner {
                let Some(next_z) = z.checked_add(sz) else { return false };
                if height(next as f64 + 0.5, z as f64 + 0.5).is_none()
                    || height(x as f64 + 0.5, next_z as f64 + 0.5).is_none()
                {
                    return false;
                }
            }
            x = next;
            tx += dx;
            if corner {
                let Some(next) = z.checked_add(sz) else { return false };
                z = next;
                tz += dz;
            }
        } else {
            let Some(next) = z.checked_add(sz) else { return false };
            z = next;
            tz += dz;
        }
    }
    false
}

/// Shared traversal for resident terrain stores.
pub(crate) fn raycast_resident_terrain<'a>(
    side: u32,
    origin: DVec3,
    direction: DVec3,
    max_distance: f64,
    region: impl Fn(gv_terrain::RegionId) -> Option<&'a gv_terrain::TerrainRegion>,
) -> Option<TerrainHit> {
    if !origin.is_finite() || !direction.is_finite() || !max_distance.is_finite() || max_distance < 0. {
        return None;
    }
    let direction = unit_direction(direction)?;
    region_at(origin.x, origin.z, side)?;
    let mut x = origin.x.floor() as i64;
    let mut z = origin.z.floor() as i64;
    let step_x = if direction.x > 0. {
        1
    } else if direction.x < 0. {
        -1
    } else {
        0
    };
    let step_z = if direction.z > 0. {
        1
    } else if direction.z < 0. {
        -1
    } else {
        0
    };
    let boundary = |cell: i64, step: i64, start: f64, d: f64| {
        if step == 0 {
            f64::INFINITY
        } else {
            ((cell + i64::from(step > 0)) as f64 - start) / d
        }
    };
    let mut tx = boundary(x, step_x, origin.x, direction.x);
    let mut tz = boundary(z, step_z, origin.z, direction.z);
    let dx = if step_x == 0 { f64::INFINITY } else { direction.x.abs().recip() };
    let dz = if step_z == 0 { f64::INFINITY } else { direction.z.abs().recip() };
    let mut entered: f64 = 0.;
    for _ in 0..1_000_000 {
        let exit = tx.min(tz).min(max_distance);
        let cx = x as f64;
        let cz = z as f64;
        let id = region_at(cx + 0.5, cz + 0.5, side)?;
        if let Some(region) = region(id) {
            let span = i64::from(side - 1);
            let ix = x - i64::from(id.0.x) * span;
            let iz = z - i64::from(id.0.y) * span;
            if (0..span).contains(&ix) && (0..span).contains(&iz) {
                let i = (iz * i64::from(side) + ix) as usize;
                if !region.holes[i] {
                    let h = |offset: usize| f64::from(region.heights[i + offset]);
                    let a = DVec3::new(cx, h(0), cz);
                    let b = DVec3::new(cx, h(side as usize), cz + 1.);
                    let c = DVec3::new(cx + 1., h(side as usize + 1), cz + 1.);
                    let d = DVec3::new(cx + 1., h(1), cz);
                    let hit = [triangle_hit(origin, direction, a, b, c), triangle_hit(origin, direction, a, c, d)]
                        .into_iter()
                        .flatten()
                        .filter(|(t, _)| *t >= entered - 1e-9 && *t <= exit + 1e-9 && *t <= max_distance)
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some((distance, normal)) = hit {
                        return Some(TerrainHit { position: origin + direction * distance, normal, distance });
                    }
                }
            }
        }
        if exit >= max_distance || (!tx.is_finite() && !tz.is_finite()) {
            return None;
        }
        entered = tx.min(tz);
        if tx <= tz {
            x = x.checked_add(step_x)?;
            tx += dx;
            if entered == tz {
                z = z.checked_add(step_z)?;
                tz += dz;
            }
        } else {
            z = z.checked_add(step_z)?;
            tz += dz;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_extreme_ray_directions() {
        let expected = DVec3::new(1., -1., 0.) / 2_f64.sqrt();
        for scale in [f64::MAX, 1., f64::MIN_POSITIVE, f64::from_bits(1)] {
            let actual = unit_direction(DVec3::new(scale, -scale, 0.)).unwrap();
            assert!((actual - expected).length() < 1e-15);
        }
        assert!(unit_direction(DVec3::ZERO).is_none());
        assert!(unit_direction(DVec3::splat(f64::NAN)).is_none());
    }
}
