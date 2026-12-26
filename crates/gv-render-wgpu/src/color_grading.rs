//! Linear HDR color grading before tone mapping.
use crate::GpuError;
use glam::Vec3;
use wgpu::*;

#[derive(Clone, Copy, Debug)]
pub struct ColorGrade {
    pub slope: Vec3,
    pub offset: Vec3,
    pub power: Vec3,
    pub saturation: f32,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self { slope: Vec3::ONE, offset: Vec3::ZERO, power: Vec3::ONE, saturation: 1. }
    }
}

impl ColorGrade {
    pub fn is_valid(self) -> bool {
        self.slope.is_finite()
            && self.slope.min_element() >= 0.
            && self.slope.max_element() <= 10.
            && self.offset.is_finite()
            && self.offset.abs().max_element() <= 10.
            && self.power.is_finite()
            && self.power.min_element() >= 0.1
            && self.power.max_element() <= 4.
            && (0. ..=3.).contains(&self.saturation)
    }

    /// Evaluate the grading transform on a linear HDR color for editor previews.
    pub fn apply(self, color: Vec3) -> Result<Vec3, GpuError> {
        if !self.is_valid() || !color.is_finite() || color.min_element() < 0. {
            return Err(GpuError::Frame("invalid color grade input"));
        }
        let base = (color * self.slope + self.offset).clamp(Vec3::ZERO, Vec3::splat(65504.));
        let graded = Vec3::new(base.x.powf(self.power.x), base.y.powf(self.power.y), base.z.powf(self.power.z))
            .min(Vec3::splat(65504.));
        let luminance = graded.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        Ok(Vec3::splat(luminance).lerp(graded, self.saturation).max(Vec3::ZERO))
    }

    /// Interpolate two valid grading presets. The blend factor must be in [0, 1].
    pub fn blend(self, other: Self, weight: f32) -> Result<Self, GpuError> {
        if !self.is_valid() || !other.is_valid() || !(0. ..=1.).contains(&weight) {
            return Err(GpuError::Frame("invalid color grade blend"));
        }
        Ok(Self {
            slope: self.slope.lerp(other.slope, weight),
            offset: self.offset.lerp(other.offset, weight),
            power: self.power.lerp(other.power, weight),
            saturation: self.saturation * (1. - weight) + other.saturation * weight,
        })
    }
}

pub(crate) struct ColorGrading {
    pub(crate) params: Buffer,
}

impl ColorGrading {
    pub(crate) fn gpu_buffer_bytes(&self) -> u64 {
        self.params.size()
    }

    pub(crate) fn new(device: &Device, queue: &Queue) -> Self {
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("color grading"),
            size: 64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grade = Self { params };
        grade.configure(queue, None).expect("default color grade");
        grade
    }

    pub(crate) fn configure(&self, queue: &Queue, config: Option<ColorGrade>) -> Result<(), GpuError> {
        if config.is_some_and(|c| !c.is_valid()) {
            return Err(GpuError::Frame("invalid color grade"));
        }
        let c = config.unwrap_or_default();
        let mut data = [0f32; 16];
        data[0..3].copy_from_slice(&c.slope.to_array());
        data[4..7].copy_from_slice(&c.offset.to_array());
        data[8..11].copy_from_slice(&c.power.to_array());
        data[12] = c.saturation;
        data[13] = if config.is_some() { 1. } else { 0. };
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_matches_linear_grading_and_rejects_invalid_colors() {
        let grade = ColorGrade::default();
        let color = Vec3::new(0.5, 1., 2.);
        assert!((grade.apply(color).unwrap() - color).length() < 1e-6);
        let gray = ColorGrade { saturation: 0., ..grade }.apply(color).unwrap();
        assert!((gray.x - gray.y).abs() < 1e-6 && (gray.y - gray.z).abs() < 1e-6);
        assert!(grade.apply(Vec3::NAN).is_err());
        assert!(grade.apply(Vec3::NEG_X).is_err());
    }

    #[test]
    fn blend_presets_and_reject_invalid_inputs() {
        let a = ColorGrade::default();
        let b = ColorGrade { slope: Vec3::splat(3.), saturation: 0., ..a };
        let middle = a.blend(b, 0.5).unwrap();
        assert_eq!(middle.slope, Vec3::splat(2.));
        assert_eq!(middle.saturation, 0.5);
        assert_eq!(a.blend(b, 0.).unwrap().slope, a.slope);
        assert_eq!(a.blend(b, 1.).unwrap().slope, b.slope);
        assert!(a.blend(b, f32::NAN).is_err());
        assert!(a.blend(ColorGrade { power: Vec3::ZERO, ..b }, 0.5).is_err());
    }
}
