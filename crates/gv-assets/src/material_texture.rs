//! Bounded decoding for standalone PBR material texture images.
use crate::mesh::{MaterialTexture, Wrap};
use std::io::Cursor;

const MAX_DIMENSION: u32 = 8192;
const MAX_PIXELS: u64 = 16 * 1024 * 1024;
const MAX_RGBA_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug)]
pub enum TextureImportError {
    Decode(String),
    TooLarge,
}

impl std::fmt::Display for TextureImportError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(message) => write!(formatter, "invalid or unsupported material texture image: {message}"),
            Self::TooLarge => {
                formatter.write_str("material texture exceeds the 8192-pixel or 16-megapixel import limit")
            }
        }
    }
}

impl std::error::Error for TextureImportError {}

/// Decode a PNG or JPEG into the renderer's bounded RGBA material format.
/// Color maps should use sRGB; normal, ARM, roughness, AO and height maps use
/// linear data. Wrap and mip sampling default to repeat and trilinear filtering.
pub fn decode_material_texture(
    bytes: &[u8],
    srgb: bool,
    wrap: [Wrap; 2],
) -> Result<MaterialTexture, TextureImportError> {
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| TextureImportError::Decode(error.to_string()))?;
    let (width, height) = reader.into_dimensions().map_err(|error| TextureImportError::Decode(error.to_string()))?;
    let pixels = u64::from(width).checked_mul(u64::from(height)).ok_or(TextureImportError::TooLarge)?;
    let rgba_bytes = pixels.checked_mul(4).ok_or(TextureImportError::TooLarge)?;
    if width == 0
        || height == 0
        || width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || pixels > MAX_PIXELS
        || rgba_bytes > MAX_RGBA_BYTES
    {
        return Err(TextureImportError::TooLarge);
    }
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| TextureImportError::Decode(error.to_string()))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DIMENSION);
    limits.max_image_height = Some(MAX_DIMENSION);
    limits.max_alloc = Some(MAX_RGBA_BYTES);
    reader.limits(limits);
    let rgba = reader.decode().map_err(|error| TextureImportError::Decode(error.to_string()))?.into_rgba8().into_raw();
    if rgba.len() as u64 != rgba_bytes {
        return Err(TextureImportError::Decode("decoded pixel length does not match dimensions".into()));
    }
    Ok(MaterialTexture {
        size: [width, height],
        rgba,
        srgb,
        wrap,
        linear_min: true,
        linear_mag: true,
        linear_mip: Some(true),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageBuffer, ImageFormat, Rgba};

    fn png() -> Vec<u8> {
        let image = DynamicImage::ImageRgba8(ImageBuffer::from_fn(2, 1, |x, _| {
            if x == 0 {
                Rgba([255, 0, 0, 255])
            } else {
                Rgba([0, 255, 0, 128])
            }
        }));
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, ImageFormat::Png).unwrap();
        bytes.into_inner()
    }

    #[test]
    fn preserves_image_data_and_sampler_color_space() {
        let decoded = decode_material_texture(&png(), false, [Wrap::Repeat, Wrap::Mirror]).unwrap();
        assert_eq!(decoded.size, [2, 1]);
        assert_eq!(decoded.rgba, [255, 0, 0, 255, 0, 255, 0, 128]);
        assert!(!decoded.srgb);
        assert_eq!(decoded.wrap, [Wrap::Repeat, Wrap::Mirror]);
        assert_eq!(decoded.linear_mip, Some(true));
    }

    #[test]
    fn rejects_invalid_and_oversized_images() {
        assert!(matches!(
            decode_material_texture(b"not an image", true, [Wrap::Clamp; 2]),
            Err(TextureImportError::Decode(_))
        ));
        let oversized = DynamicImage::ImageRgba8(ImageBuffer::from_pixel(1, 1, Rgba([0, 0, 0, 0])));
        let mut bytes = Cursor::new(Vec::new());
        oversized.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let mut large_header = bytes.into_inner();
        large_header[16..20].copy_from_slice(&8193u32.to_be_bytes());
        let header_crc = crc32fast::hash(&large_header[12..29]);
        large_header[29..33].copy_from_slice(&header_crc.to_be_bytes());
        assert!(matches!(
            decode_material_texture(&large_header, true, [Wrap::Repeat; 2]),
            Err(TextureImportError::TooLarge)
        ));
    }
}
