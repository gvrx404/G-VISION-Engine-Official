//! RGB approximations for photometric lights in a meter-based scene.
use glam::Vec3;

/// Maximum photopic luminous efficacy in lumens per watt.
pub const LUMINOUS_EFFICACY: f32 = 683.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhotometryError {
    InvalidColor,
    InvalidMagnitude,
    InvalidCone,
}

/// Convert a photometric magnitude to linear RGB radiant magnitude.
///
/// The color is normalized to unit Rec. 709 luminance. The conversion uses
/// 683 lm/W as the reference efficacy, an RGB approximation of spectral light.
pub fn radiant_rgb(magnitude: f32, color: Vec3) -> Result<Vec3, PhotometryError> {
    if !magnitude.is_finite() || magnitude < 0. {
        return Err(PhotometryError::InvalidMagnitude);
    }
    if !color.is_finite() || color.min_element() < 0. || color.max_element() <= 0. {
        return Err(PhotometryError::InvalidColor);
    }
    // Normalize in f64 to preserve very dim or very large RGB ratios.
    let color = color.as_dvec3();
    let luminance = color.dot(glam::DVec3::new(0.2126, 0.7152, 0.0722));
    if !luminance.is_finite() || luminance <= 0. {
        return Err(PhotometryError::InvalidColor);
    }
    let result = (color / luminance * (f64::from(magnitude) / f64::from(LUMINOUS_EFFICACY))).as_vec3();
    if !result.is_finite() {
        return Err(PhotometryError::InvalidMagnitude);
    }
    Ok(result)
}

/// Directional illuminance in lux, represented as RGB irradiance.
pub fn directional_lux(lux: f32, color: Vec3) -> Result<Vec3, PhotometryError> {
    radiant_rgb(lux, color)
}

/// Point-light intensity in candela, represented as RGB radiant intensity.
pub fn point_candela(candela: f32, color: Vec3) -> Result<Vec3, PhotometryError> {
    radiant_rgb(candela, color)
}

/// Isotropic point-light flux in lumens.
pub fn point_lumens(lumens: f32, color: Vec3) -> Result<Vec3, PhotometryError> {
    point_candela(lumens / (4. * std::f32::consts::PI), color)
}

/// Effective solid angle of a spot with smoothstep falloff in cosine space.
pub fn spot_solid_angle(inner: f32, outer: f32) -> Result<f32, PhotometryError> {
    if !inner.is_finite() || !outer.is_finite() || inner < 0. || outer <= inner || outer > std::f32::consts::FRAC_PI_2 {
        return Err(PhotometryError::InvalidCone);
    }
    Ok(2. * std::f32::consts::PI * ((inner * 0.5).sin().powi(2) + (outer * 0.5).sin().powi(2)))
}

/// Evaluate the cosine-space smoothstep used by the spot-light shader.
/// Cosine is the dot product of normalized light and ray directions.
pub fn spot_falloff(cosine: f32, inner: f32, outer: f32) -> Result<f32, PhotometryError> {
    spot_solid_angle(inner, outer)?;
    if !cosine.is_finite() || !(-1. ..=1.).contains(&cosine) {
        return Err(PhotometryError::InvalidCone);
    }
    let low = outer.cos();
    let high = inner.cos();
    if high <= low {
        return Err(PhotometryError::InvalidCone);
    }
    let t = ((cosine - low) / (high - low)).clamp(0., 1.);
    Ok(t * t * (3. - 2. * t))
}

/// Convert photographic EV100 to the renderer's log2 exposure multiplier.
/// The reflected-light calibration constant is 1.2.
pub fn camera_ev100(ev: f32) -> Result<f32, PhotometryError> {
    if !ev.is_finite() || !(-10. ..=24.).contains(&ev) {
        return Err(PhotometryError::InvalidMagnitude);
    }
    Ok((LUMINOUS_EFFICACY / 1.2).log2() - ev)
}

/// Spot flux in lumens converted to peak radiant intensity.
pub fn spot_lumens(lumens: f32, color: Vec3, inner: f32, outer: f32) -> Result<Vec3, PhotometryError> {
    let solid_angle = spot_solid_angle(inner, outer)?;
    if solid_angle <= f32::EPSILON {
        return Err(PhotometryError::InvalidCone);
    }
    radiant_rgb(lumens / solid_angle, color)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photometric_units_and_color_normalization() {
        let white = directional_lux(683., Vec3::ONE).unwrap();
        assert!((white - Vec3::ONE).length() < 1e-5);
        let point = point_lumens(4. * std::f32::consts::PI * 683., Vec3::ONE).unwrap();
        assert!((point - Vec3::ONE).length() < 1e-5);
        let color = point_candela(683., Vec3::X).unwrap();
        assert!((color.dot(Vec3::new(0.2126, 0.7152, 0.0722)) - 1.).abs() < 1e-5);
        let angle = spot_solid_angle(0.3, 0.6).unwrap();
        let spot = spot_lumens(angle * 683., Vec3::ONE, 0.3, 0.6).unwrap();
        assert!((spot - Vec3::ONE).length() < 1e-5);
        assert!((camera_ev100(1.).unwrap() - camera_ev100(2.).unwrap() - 1.).abs() < 1e-5);
    }

    #[test]
    fn spot_falloff_integrates_to_the_reported_solid_angle() {
        let (inner, outer) = (0.3_f32, 0.8_f32);
        assert_eq!(spot_falloff(1., inner, outer), Ok(1.));
        assert_eq!(spot_falloff(0., inner, outer), Ok(0.));
        assert!(spot_falloff(f32::NAN, inner, outer).is_err());
        let samples = 20_000;
        let low = outer.cos();
        let step = (1. - low) / samples as f32;
        let integral: f32 =
            (0..samples).map(|i| spot_falloff(low + (i as f32 + 0.5) * step, inner, outer).unwrap()).sum::<f32>()
                * step
                * 2.
                * std::f32::consts::PI;
        assert!((integral - spot_solid_angle(inner, outer).unwrap()).abs() < 0.0001);
    }

    #[test]
    fn color_normalization_is_independent_of_rgb_scale() {
        let base = Vec3::new(0.2, 0.5, 1.);
        let expected = radiant_rgb(683., base).unwrap();
        for scale in [1e-35, 1e35] {
            let actual = radiant_rgb(683., base * scale).unwrap();
            assert!((actual - expected).length() < 1e-5);
        }
        let tiny = radiant_rgb(683., Vec3::splat(f32::from_bits(1))).unwrap();
        assert!((tiny - Vec3::ONE).length() < 1e-5);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert_eq!(radiant_rgb(-1., Vec3::ONE), Err(PhotometryError::InvalidMagnitude));
        assert_eq!(radiant_rgb(1., Vec3::ZERO), Err(PhotometryError::InvalidColor));
        assert!(radiant_rgb(f32::NAN, Vec3::ONE).is_err());
        assert!(spot_solid_angle(0.5, 0.4).is_err());
    }
}
