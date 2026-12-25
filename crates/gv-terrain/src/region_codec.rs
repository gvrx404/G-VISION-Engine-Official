//! Versioned terrain region payload for streaming packs.
use crate::{IVec2Compat, RegionId, TerrainRegion};
use glam::UVec2;

pub fn encode(region: &TerrainRegion) -> Option<Vec<u8>> {
    let count = (region.resolution.x as usize).checked_mul(region.resolution.y as usize)?;
    if region.resolution.min_element() < 2
        || region.heights.len() != count
        || region.control.len() != count
        || region.holes.len() != count
        || region.heights.iter().any(|h| !h.is_finite())
    {
        return None;
    }
    let length = 20usize.checked_add(count.checked_mul(9)?)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).ok()?;
    bytes.extend_from_slice(b"GVT1");
    bytes.extend(region.id.0.x.to_le_bytes());
    bytes.extend(region.id.0.y.to_le_bytes());
    bytes.extend(region.resolution.x.to_le_bytes());
    bytes.extend(region.resolution.y.to_le_bytes());
    for i in 0..count {
        bytes.extend(region.heights[i].to_le_bytes());
        bytes.extend(region.control[i]);
        bytes.push(u8::from(region.holes[i]));
    }
    Some(bytes)
}

const COMPRESSED_MAGIC: &[u8; 4] = b"GVZ1";

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3))
}

/// Encode a region with bounded byte run compression. The caller can compare
/// the result with GVT1 and keep the smaller representation.
pub fn encode_compressed(region: &TerrainRegion) -> Option<Vec<u8>> {
    compress_raw(&encode(region)?)
}

fn compress_raw(raw: &[u8]) -> Option<Vec<u8>> {
    let length = u32::try_from(raw.len()).ok()?;
    let mut out = Vec::new();
    let capacity = 16usize.checked_add(raw.len())?.checked_add(raw.len() / 128)?.checked_add(2)?;
    out.try_reserve_exact(capacity).ok()?;
    out.extend_from_slice(COMPRESSED_MAGIC);
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(&checksum(raw).to_le_bytes());
    fn run(bytes: &[u8], at: usize) -> usize {
        let mut len = 1;
        while len < 130 && at + len < bytes.len() && bytes[at + len] == bytes[at] {
            len += 1;
        }
        len
    }
    let mut pos = 0;
    while pos < raw.len() {
        let repeated = run(raw, pos);
        if repeated >= 3 {
            out.push(0x80 | (repeated - 3) as u8);
            out.push(raw[pos]);
            pos += repeated;
        } else {
            let start = pos;
            pos += 1;
            while pos < raw.len() && pos - start < 128 && run(raw, pos) < 3 {
                pos += 1;
            }
            out.push((pos - start - 1) as u8);
            out.extend_from_slice(&raw[start..pos]);
        }
    }
    Some(out)
}

/// Encode using the smaller of GVT1 and GVZ1. Incompressible regions remain
/// in the uncompressed format.
pub fn encode_compact(region: &TerrainRegion) -> Option<Vec<u8>> {
    let raw = encode(region)?;
    let compressed = compress_raw(&raw)?;
    Some(if compressed.len() < raw.len() { compressed } else { raw })
}

fn decompress(bytes: &[u8], max_samples: usize) -> Option<Vec<u8>> {
    let length = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let expected = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?);
    let limit = max_samples.checked_mul(9)?.checked_add(20)?;
    if length < 20 || length > limit {
        return None;
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(length).ok()?;
    let mut pos = 16;
    while pos < bytes.len() {
        let tag = *bytes.get(pos)?;
        pos += 1;
        if tag & 0x80 != 0 {
            let count = usize::from(tag & 0x7f) + 3;
            let value = *bytes.get(pos)?;
            pos += 1;
            if raw.len().checked_add(count)? > length {
                return None;
            }
            raw.resize(raw.len() + count, value);
        } else {
            let count = usize::from(tag) + 1;
            if raw.len().checked_add(count)? > length {
                return None;
            }
            raw.extend_from_slice(bytes.get(pos..pos.checked_add(count)?)?);
            pos += count;
        }
    }
    (raw.len() == length && checksum(&raw) == expected && raw.starts_with(b"GVT1")).then_some(raw)
}

pub fn decode(bytes: &[u8], max_samples: usize) -> Option<TerrainRegion> {
    if bytes.starts_with(COMPRESSED_MAGIC) {
        let raw = decompress(bytes, max_samples)?;
        return decode(&raw, max_samples);
    }
    if bytes.len() < 20 || &bytes[..4] != b"GVT1" {
        return None;
    }
    let x = i32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let z = i32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let w = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let h = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
    let count = (w as usize).checked_mul(h as usize)?;
    if w < 2 || h < 2 || count > max_samples || bytes.len() != 20usize.checked_add(count.checked_mul(9)?)? {
        return None;
    }
    let mut heights = Vec::new();
    heights.try_reserve_exact(count).ok()?;
    let mut control = Vec::new();
    control.try_reserve_exact(count).ok()?;
    let mut holes = Vec::new();
    holes.try_reserve_exact(count).ok()?;
    for sample in bytes[20..].as_chunks::<9>().0 {
        let height = f32::from_le_bytes(sample[..4].try_into().ok()?);
        if !height.is_finite() || sample[8] > 1 {
            return None;
        }
        heights.push(height);
        control.push(sample[4..8].try_into().ok()?);
        holes.push(sample[8] != 0);
    }
    Some(TerrainRegion { id: RegionId(IVec2Compat { x, y: z }), resolution: UVec2::new(w, h), heights, control, holes })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compressed_regions_are_bounded_and_checked() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: -3, y: 4 }), UVec2::splat(33));
        region.heights[10] = 9.25;
        let packed = encode_compressed(&region).unwrap();
        assert!(packed.len() < encode(&region).unwrap().len());
        assert!(encode_compact(&region).unwrap().starts_with(b"GVZ1"));
        let decoded = decode(&packed, 1089).unwrap();
        assert_eq!(decoded.id, region.id);
        assert_eq!(decoded.heights, region.heights);
        assert_eq!(decoded.control, region.control);
        assert_eq!(decoded.holes, region.holes);
        assert!(decode(&packed, 1088).is_none());
        let mut corrupt = packed.clone();
        corrupt[8] ^= 1;
        assert!(decode(&corrupt, 1089).is_none());
        assert!(decode(&packed[..packed.len() - 1], 1089).is_none());
        let mut noisy = region.clone();
        let mut state = 1u32;
        for (height, control) in noisy.heights.iter_mut().zip(&mut noisy.control) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *height = (state >> 8) as f32 / 65536.;
            *control = state.to_le_bytes();
        }
        let compact = encode_compact(&noisy).unwrap();
        assert!(compact.len() <= encode(&noisy).unwrap().len());
        assert_eq!(decode(&compact, 1089).unwrap().heights, noisy.heights);
    }

    #[test]
    fn roundtrip_and_reject_malformed_regions() {
        let mut region = TerrainRegion::new(RegionId(IVec2Compat { x: -2, y: 3 }), UVec2::splat(3));
        region.heights[2] = 4.;
        region.control[1] = [1, 2, 3, 4];
        region.holes[3] = true;
        let bytes = encode(&region).unwrap();
        let decoded = decode(&bytes, 9).unwrap();
        assert_eq!(decoded.id, region.id);
        assert_eq!(decoded.heights, region.heights);
        assert_eq!(decoded.control, region.control);
        assert_eq!(decoded.holes, region.holes);
        assert!(decode(&bytes, 8).is_none());
        assert!(decode(&bytes[..bytes.len() - 1], 9).is_none());
        let mut corrupt = bytes;
        corrupt[28] = 2;
        assert!(decode(&corrupt, 9).is_none());
    }
}
