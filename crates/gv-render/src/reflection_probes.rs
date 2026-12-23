//! Axis-aligned local reflection volumes and box-projected sampling.
use glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionVolume {
    pub min: Vec3,
    pub max: Vec3,
    pub capture: Vec3,
    /// Distance from the boundary at which this volume reaches full weight.
    pub blend_distance: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeError {
    InvalidVolume,
    InvalidDirection,
}

impl ReflectionVolume {
    pub fn validate(self) -> Result<Self, ProbeError> {
        let extent = self.max.as_dvec3() - self.min.as_dvec3();
        if !self.min.is_finite()
            || !self.max.is_finite()
            || !self.capture.is_finite()
            || !self.blend_distance.is_finite()
            || self.blend_distance < 0.
            || extent.min_element() <= 0.
            || !self.capture.cmpgt(self.min).all()
            || !self.capture.cmplt(self.max).all()
        {
            return Err(ProbeError::InvalidVolume);
        }
        Ok(self)
    }

    /// Smooth fade inside the box. Zero blend distance gives a hard boundary.
    pub fn weight(self, position: Vec3) -> f32 {
        if self.validate().is_err()
            || !position.is_finite()
            || !position.cmpge(self.min).all()
            || !position.cmple(self.max).all()
        {
            return 0.;
        }
        if self.blend_distance == 0. {
            return 1.;
        }
        let distance =
            (position.as_dvec3() - self.min.as_dvec3()).min(self.max.as_dvec3() - position.as_dvec3()).min_element();
        let t = (distance / f64::from(self.blend_distance)).clamp(0., 1.) as f32;
        t * t * (3. - 2. * t)
    }

    /// Intersect a ray from the shading point with the box and return the direction
    /// from the capture position to the hit. Outside points use the original ray.
    pub fn projected_direction(self, position: Vec3, direction: Vec3) -> Result<Vec3, ProbeError> {
        self.validate()?;
        if !position.is_finite() || !direction.is_finite() {
            return Err(ProbeError::InvalidDirection);
        }
        let ray = direction.as_dvec3().try_normalize().ok_or(ProbeError::InvalidDirection)?;
        if !position.cmpge(self.min).all() || !position.cmple(self.max).all() {
            return Ok(ray.as_vec3());
        }
        let origin = position.as_dvec3();
        let mut distance = f64::INFINITY;
        for axis in 0..3 {
            if ray[axis] != 0. {
                let boundary = if ray[axis] > 0. { self.max[axis] } else { self.min[axis] };
                distance = distance.min((f64::from(boundary) - origin[axis]) / ray[axis]);
            }
        }
        let corrected = origin + ray * distance - self.capture.as_dvec3();
        Ok(corrected.try_normalize().unwrap_or(ray).as_vec3())
    }
}

/// Normalize overlapping volume weights, retaining the global environment for
/// uncovered weight. The output order matches the input order.
pub fn blend_weights(volumes: &[ReflectionVolume], position: Vec3) -> (Vec<f32>, f32) {
    let mut weights = Vec::new();
    let global = blend_weights_into(volumes, position, &mut weights);
    (weights, global)
}

/// Reuse output storage for per-frame reflection weights.
pub fn blend_weights_into(volumes: &[ReflectionVolume], position: Vec3, weights: &mut Vec<f32>) -> f32 {
    weights.clear();
    weights.extend(volumes.iter().map(|v| v.weight(position)));
    let sum: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    if sum > 1. {
        for w in weights {
            *w = (f64::from(*w) / sum) as f32;
        }
    }
    (1. - sum).max(0.) as f32
}

/// Select the strongest local probes for a bounded shader input. Omitted
/// weight is assigned to the global environment. Ties follow input order.
pub fn select_probes_into(
    volumes: &[ReflectionVolume],
    position: Vec3,
    limit: usize,
    output: &mut Vec<(usize, f32)>,
) -> f32 {
    output.clear();
    if limit == 0 {
        return 1.;
    }
    for (index, volume) in volumes.iter().enumerate() {
        let weight = volume.weight(position);
        if weight <= 0. {
            continue;
        }
        let at = output.partition_point(|&(i, w)| w > weight || (w == weight && i < index));
        if at < limit {
            output.insert(at, (index, weight));
            if output.len() > limit {
                output.pop();
            }
        }
    }
    let sum: f64 = output.iter().map(|&(_, w)| f64::from(w)).sum();
    if sum > 1. {
        for (_, weight) in output {
            *weight = (f64::from(*weight) / sum) as f32;
        }
    }
    (1. - sum).max(0.) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    fn volume() -> ReflectionVolume {
        ReflectionVolume { min: -Vec3::ONE, max: Vec3::ONE, capture: Vec3::ZERO, blend_distance: 0.5 }
    }
    #[test]
    fn weights_fade_and_normalize() {
        let v = volume();
        assert_eq!(v.weight(Vec3::ZERO), 1.);
        assert!((v.weight(Vec3::new(0.75, 0., 0.)) - 0.5).abs() < 1e-6);
        assert_eq!(v.weight(Vec3::X * 2.), 0.);
        let (weights, global) = blend_weights(&[v, v], Vec3::ZERO);
        assert_eq!(weights, vec![0.5, 0.5]);
        assert_eq!(global, 0.);
        let (weights, global) = blend_weights(&[v], Vec3::new(0.75, 0., 0.));
        assert_eq!(weights, vec![0.5]);
        assert_eq!(global, 0.5);
    }
    #[test]
    fn bounded_probe_selection_and_extreme_directions() {
        let v = volume();
        let mut selected = Vec::new();
        assert_eq!(select_probes_into(&[v, v, v], Vec3::ZERO, 2, &mut selected), 0.);
        assert_eq!(selected, [(0, 0.5), (1, 0.5)]);
        assert_eq!(select_probes_into(&[v], Vec3::ZERO, 0, &mut selected), 1.);
        assert!(selected.is_empty());
        let direction = v.projected_direction(Vec3::ZERO, Vec3::splat(f32::MAX)).unwrap();
        assert!(direction.is_finite() && direction.is_normalized());
        let mut weights = Vec::new();
        assert_eq!(blend_weights_into(&[v], Vec3::new(0.75, 0., 0.), &mut weights), 0.5);
        assert_eq!(weights, [0.5]);
    }

    #[test]
    fn projection_handles_parallel_axes_and_offset_captures() {
        let v = ReflectionVolume { capture: Vec3::new(0.25, 0., 0.), ..volume() };
        let d = v.projected_direction(Vec3::ZERO, Vec3::Y).unwrap();
        assert!((d - Vec3::new(-0.25, 1., 0.).normalize()).length() < 1e-6);
        assert_eq!(v.projected_direction(Vec3::X * 2., Vec3::Z).unwrap(), Vec3::Z);
        assert!(v.projected_direction(Vec3::ZERO, Vec3::ZERO).is_err());
        assert!(ReflectionVolume { capture: Vec3::ONE, ..v }.validate().is_err());
    }
}
