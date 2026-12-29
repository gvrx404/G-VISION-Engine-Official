/// Logical RGBA8 texel bytes for a texture and, optionally, its full mip chain.
pub fn rgba8_texture_payload_bytes(size: [u32; 2], mipmapped: bool) -> Option<u64> {
    let [width, height] = size;
    if width == 0 || height == 0 {
        return None;
    }
    let levels = if mipmapped { width.max(height).ilog2() + 1 } else { 1 };
    (0..levels).try_fold(0u64, |total, level| {
        let mip_width = u64::from((width >> level).max(1));
        let mip_height = u64::from((height >> level).max(1));
        total.checked_add(mip_width.checked_mul(mip_height)?.checked_mul(4)?)
    })
}

#[cfg(test)]
mod tests {
    use super::rgba8_texture_payload_bytes;

    #[test]
    fn estimates_base_level_and_full_mip_chain() {
        assert_eq!(rgba8_texture_payload_bytes([2, 2], false), Some(16));
        assert_eq!(rgba8_texture_payload_bytes([2, 2], true), Some(20));
        assert_eq!(rgba8_texture_payload_bytes([4, 2], true), Some(44));
        assert_eq!(rgba8_texture_payload_bytes([0, 2], true), None);
    }
}
