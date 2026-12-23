//! Stable directional-shadow projections for a finite right-handed camera frustum.
use glam::{Mat4, Vec3, Vec4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeConfig {
    pub near: f32,
    pub far: f32,
    pub count: u32,
    pub resolution: u32,
    /// Blend between uniform (0) and logarithmic (1) split distances.
    pub split_lambda: f32,
    /// Extra caster distance on either side of the fitted light-space depth range.
    pub caster_padding: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ShadowCascade {
    pub near: f32,
    pub far: f32,
    pub light_view_projection: Mat4,
    pub world_units_per_texel: f32,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CascadeError {
    InvalidConfig,
    InvalidCamera,
    InvalidLight,
}

pub fn build_cascades(
    config: CascadeConfig,
    view: Mat4,
    projection: Mat4,
    to_sun: Vec3,
) -> Result<Vec<ShadowCascade>, CascadeError> {
    build_cascades_with_overlap(config, view, projection, to_sun, 0.)
}

/// Expand each projection toward the previous split for shadow blending.
/// Reported near/far values remain the logical selection boundaries.
pub fn build_cascades_with_overlap(
    config: CascadeConfig,
    view: Mat4,
    projection: Mat4,
    to_sun: Vec3,
    blend: f32,
) -> Result<Vec<ShadowCascade>, CascadeError> {
    if !blend.is_finite() || !(0. ..=1.).contains(&blend) {
        return Err(CascadeError::InvalidConfig);
    }
    if !config.near.is_finite()
        || !config.far.is_finite()
        || config.near <= 0.
        || config.far <= config.near
        || !(config.far / config.near).is_finite()
        || !(1..=4).contains(&config.count)
        || config.resolution < 2
        || config.resolution > 16384
        || !config.split_lambda.is_finite()
        || !(0. ..=1.).contains(&config.split_lambda)
        || !config.caster_padding.is_finite()
        || config.caster_padding < 0.
    {
        return Err(CascadeError::InvalidConfig);
    }
    let axes = [view.x_axis.truncate(), view.y_axis.truncate(), view.z_axis.truncate()];
    if !view.is_finite()
        || !projection.is_finite()
        || view.x_axis.w != 0.
        || view.y_axis.w != 0.
        || view.z_axis.w != 0.
        || view.w_axis.w != 1.
        || axes.iter().any(|v| (v.length_squared() - 1.).abs() > 0.0001)
        || axes[0].dot(axes[1]).abs() > 0.0001
        || axes[0].dot(axes[2]).abs() > 0.0001
        || axes[1].dot(axes[2]).abs() > 0.0001
    {
        return Err(CascadeError::InvalidCamera);
    }
    if !to_sun.is_finite() || to_sun.length_squared() < 0.000001 || !to_sun.length_squared().is_finite() {
        return Err(CascadeError::InvalidLight);
    }
    let inverse_projection = projection.inverse();
    let inverse_view = view.inverse();
    if !inverse_projection.is_finite() || !inverse_view.is_finite() {
        return Err(CascadeError::InvalidCamera);
    }
    let mut rays = [(Vec3::ZERO, Vec3::ZERO); 4];
    for (i, (x, y)) in [(-1., -1.), (1., -1.), (-1., 1.), (1., 1.)].into_iter().enumerate() {
        let unproject = |z| {
            let p = inverse_projection * Vec4::new(x, y, z, 1.);
            p.truncate() / p.w
        };
        let a = unproject(0.);
        let b = unproject(1.);
        if !a.is_finite() || !b.is_finite() || (b.z - a.z).abs() < 0.000001 {
            return Err(CascadeError::InvalidCamera);
        }
        rays[i] = (a, b);
    }
    let sun = to_sun.normalize();
    let up = if sun.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
    let right = (-sun).cross(up).normalize();
    let light_up = right.cross(-sun).normalize();
    let mut cascades: Vec<ShadowCascade> = Vec::with_capacity(config.count as usize);
    let mut near = config.near;
    for i in 1..=config.count {
        let t = i as f32 / config.count as f32;
        let log = config.near * (config.far / config.near).powf(t);
        let uniform = config.near + (config.far - config.near) * t;
        let far = if i == config.count {
            config.far
        } else {
            uniform * (1. - config.split_lambda) + log * config.split_lambda
        };
        let fit_near = if i > 1 {
            // Match the receiver's blend interval, whose first split starts at zero.
            let previous_start = if i == 2 { 0. } else { cascades[cascades.len() - 2].far };
            (near - (near - previous_start) * blend).max(config.near)
        } else {
            near
        };
        let mut corners = [Vec3::ZERO; 8];
        for (j, (a, b)) in rays.iter().enumerate() {
            for (k, depth) in [fit_near, far].into_iter().enumerate() {
                let p = *a + (*b - *a) * ((-depth - a.z) / (b.z - a.z));
                corners[k * 4 + j] = inverse_view.transform_point3(p);
            }
        }
        let center = corners.iter().copied().sum::<Vec3>() / 8.;
        let radius = corners.iter().map(|p| p.distance(center)).fold(0f32, f32::max);
        // Quantize the extent and leave room for the texel-grid snap.
        let extent = ((radius / (1. - 1. / config.resolution as f32)) * 16.).ceil() / 16.;
        let texel = 2. * extent / config.resolution as f32;
        if !center.is_finite() || !texel.is_finite() || texel <= 0. {
            return Err(CascadeError::InvalidCamera);
        }
        let x = center.dot(right);
        let y = center.dot(light_up);
        let snapped = center + right * ((x / texel).round() * texel - x) + light_up * ((y / texel).round() * texel - y);
        let depth_extent = extent + config.caster_padding + 0.01;
        let light_view = Mat4::look_at_rh(snapped + sun * depth_extent, snapped, up);
        let light_projection = Mat4::orthographic_rh(-extent, extent, -extent, extent, 0., depth_extent * 2.);
        let matrix = light_projection * light_view;
        if !matrix.is_finite() {
            return Err(CascadeError::InvalidCamera);
        }
        cascades.push(ShadowCascade { near, far, light_view_projection: matrix, world_units_per_texel: texel });
        near = far;
    }
    Ok(cascades)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> CascadeConfig {
        CascadeConfig { near: 0.1, far: 150., count: 4, resolution: 2048, split_lambda: 0.7, caster_padding: 30. }
    }

    #[test]
    fn covers_splits_and_keeps_depth_order() {
        let config = config();
        let projection = Mat4::perspective_rh(1.1, 16. / 9., config.near, config.far);
        let view = Mat4::look_at_rh(Vec3::new(3., 4., 7.), Vec3::ZERO, Vec3::Y);
        let cascades = build_cascades(config, view, projection, Vec3::new(-0.5, 0.8, 0.4)).unwrap();
        assert_eq!(cascades.len(), 4);
        assert_eq!(cascades[0].near, config.near);
        assert_eq!(cascades[3].far, config.far);
        for (i, cascade) in cascades.iter().enumerate() {
            assert!(cascade.far > cascade.near);
            if i > 0 {
                assert_eq!(cascade.near, cascades[i - 1].far);
            }
            for depth in [cascade.near, cascade.far] {
                for x in [-1., 1.] {
                    for y in [-1., 1.] {
                        let ray = projection.inverse() * Vec4::new(x, y, 1., 1.);
                        let ray = ray.truncate() / ray.w;
                        let point = ray * (-depth / ray.z);
                        let world = view.inverse().transform_point3(point);
                        let clip = cascade.light_view_projection * world.extend(1.);
                        let ndc = clip.truncate() / clip.w;
                        assert!(
                            ndc.x.abs() <= 1.0001 && ndc.y.abs() <= 1.0001 && (-0.0001..=1.0001).contains(&ndc.z),
                            "{ndc:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn overlap_covers_previous_blend_interval() {
        let c = config();
        let projection = Mat4::perspective_rh(1., 1.5, c.near, c.far);
        let cascades = build_cascades_with_overlap(c, Mat4::IDENTITY, projection, Vec3::Y, 0.25).unwrap();
        for i in 1..cascades.len() {
            let previous_start = if i == 1 { 0. } else { cascades[i - 2].far };
            let depth = (cascades[i - 1].far - (cascades[i - 1].far - previous_start) * 0.25).max(c.near);
            let ray = projection.inverse() * Vec4::new(1., 1., 1., 1.);
            let ray = ray.truncate() / ray.w;
            let world = ray * (-depth / ray.z);
            let clip = cascades[i].light_view_projection * world.extend(1.);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() <= 1.0001 && ndc.y.abs() <= 1.0001 && (-0.0001..=1.0001).contains(&ndc.z));
        }
        assert!(build_cascades_with_overlap(c, Mat4::IDENTITY, projection, Vec3::Y, f32::NAN).is_err());
    }

    #[test]
    fn snaps_subtexel_camera_translation() {
        let config = config();
        let projection = Mat4::perspective_rh(1., 1., config.near, config.far);
        let a = build_cascades(config, Mat4::IDENTITY, projection, Vec3::Z).unwrap();
        let b =
            build_cascades(config, Mat4::from_translation(Vec3::new(-0.00001, 0., 0.)), projection, Vec3::Z).unwrap();
        for (a, b) in a.iter().zip(b) {
            let p = Vec4::new(0., 0., -1., 1.);
            let delta = (a.light_view_projection * p - b.light_view_projection * p).abs();
            assert!(delta.x < 0.00001 && delta.y < 0.00001);
        }
    }

    #[test]
    fn rejects_invalid_configuration() {
        let c = config();
        assert!(matches!(
            build_cascades(CascadeConfig { count: 0, ..c }, Mat4::IDENTITY, Mat4::IDENTITY, Vec3::Y),
            Err(CascadeError::InvalidConfig)
        ));
        assert!(matches!(build_cascades(c, Mat4::IDENTITY, Mat4::ZERO, Vec3::Y), Err(CascadeError::InvalidCamera)));
        assert!(matches!(
            build_cascades(c, Mat4::IDENTITY, Mat4::IDENTITY, Vec3::ZERO),
            Err(CascadeError::InvalidLight)
        ));
    }
}
