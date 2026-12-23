//! Bounded RIFF/WAVE decoding for uncompressed mono and stereo PCM.
use crate::{AudioError, PcmClip};

/// Decode PCM8/16/24/32 or IEEE float32 WAVE. `max_frames` bounds decoded allocation.
pub fn decode(bytes: &[u8], max_frames: usize) -> Result<PcmClip, AudioError> {
    let invalid = || AudioError::Clip;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid());
    }
    let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let end = size.checked_add(8).ok_or_else(invalid)?;
    if end < 12 || end > bytes.len() {
        return Err(invalid());
    }
    let mut chunks = &bytes[12..end];
    let mut format = None;
    let mut data = None;
    while !chunks.is_empty() {
        if chunks.len() < 8 {
            return Err(invalid());
        }
        let tag = &chunks[..4];
        let len = u32::from_le_bytes(chunks[4..8].try_into().unwrap()) as usize;
        let payload = chunks.get(8..8usize.checked_add(len).ok_or_else(invalid)?).ok_or_else(invalid)?;
        match tag {
            b"fmt " => {
                if format.is_some() || payload.len() < 16 {
                    return Err(invalid());
                }
                let u16_at = |i| u16::from_le_bytes(payload[i..i + 2].try_into().unwrap());
                let rate = u32::from_le_bytes(payload[4..8].try_into().unwrap());
                let byte_rate = u32::from_le_bytes(payload[8..12].try_into().unwrap());
                let mut kind = u16_at(0);
                let channels = usize::from(u16_at(2));
                let align = usize::from(u16_at(12));
                let bits = u16_at(14);
                let mut padding = 0;
                if kind == 0xfffe {
                    // WAVEFORMATEXTENSIBLE stores the PCM/float subtype as a GUID.
                    if payload.len() < 40 || u16_at(16) < 22 || usize::from(u16_at(16)) + 18 > payload.len() {
                        return Err(invalid());
                    }
                    let valid_bits = u16_at(18);
                    let mask = u32::from_le_bytes(payload[20..24].try_into().unwrap());
                    let guid = &payload[24..40];
                    const GUID_TAIL: &[u8] = &[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71];
                    if guid[2..] != *GUID_TAIL
                        || valid_bits == 0
                        || valid_bits > bits
                        || !matches!((channels, mask), (1, 0 | 1 | 4) | (2, 0 | 3))
                    {
                        return Err(invalid());
                    }
                    kind = u16::from_le_bytes(guid[..2].try_into().unwrap());
                    if kind == 3 && valid_bits != bits {
                        return Err(invalid());
                    }
                    if kind == 1 {
                        padding = bits - valid_bits;
                    }
                }
                let width = match (kind, bits) {
                    (1, 8) => 1,
                    (1, 16) => 2,
                    (1, 24) => 3,
                    (1, 32) | (3, 32) => 4,
                    _ => return Err(invalid()),
                };
                if rate == 0
                    || !matches!(channels, 1 | 2)
                    || align != channels * width
                    || rate.checked_mul(align as u32) != Some(byte_rate)
                {
                    return Err(invalid());
                }
                format = Some((kind, channels, rate, width, align, padding));
            }
            b"data" if data.replace(payload).is_some() => {
                return Err(invalid());
            }
            _ => {}
        }
        let next = 8usize.checked_add(len).and_then(|n| n.checked_add(len & 1)).ok_or_else(invalid)?;
        chunks = chunks.get(next..).ok_or_else(invalid)?;
    }
    let (kind, channels, rate, width, align, padding) = format.ok_or_else(invalid)?;
    let data = data.ok_or_else(invalid)?;
    if data.is_empty() || data.len() % align != 0 || data.len() / align > max_frames {
        return Err(invalid());
    }
    let mut samples = Vec::new();
    samples.try_reserve_exact(data.len() / width).map_err(|_| AudioError::Capacity)?;
    samples.extend(data.chunks_exact(width).map(|sample| {
        // Extensible PCM stores valid bits left-aligned in the container.
        let mut storage = [0u8; 4];
        storage[..width].copy_from_slice(sample);
        let masked = (u32::from_le_bytes(storage) & (u32::MAX << padding)).to_le_bytes();
        let sample = &masked[..width];
        match (kind, width) {
            (1, 1) => (f32::from(sample[0]) - 128.) / 128.,
            (1, 2) => f32::from(i16::from_le_bytes(sample.try_into().unwrap())) / 32768.,
            (1, 3) => {
                let signed =
                    i32::from_le_bytes([sample[0], sample[1], sample[2], if sample[2] & 0x80 != 0 { 0xff } else { 0 }]);
                signed as f32 / 8_388_608.
            }
            (1, 4) => (i32::from_le_bytes(sample.try_into().unwrap()) as f64 / 2_147_483_648.) as f32,
            _ => f32::from_le_bytes(sample.try_into().unwrap()),
        }
    }));
    PcmClip::new(samples, rate, channels)
}

/// Encode the clip's frame range as interleaved 16-bit PCM WAVE.
pub fn encode_pcm16(clip: &PcmClip) -> Result<Vec<u8>, AudioError> {
    let mut bytes = Vec::new();
    encode_pcm16_into(clip, &mut bytes)?;
    Ok(bytes)
}

/// Encode into reusable storage. Size and allocation failures preserve output.
pub fn encode_pcm16_into(clip: &PcmClip, bytes: &mut Vec<u8>) -> Result<(), AudioError> {
    let channels = clip.channels as u16;
    let align = channels * 2;
    let byte_rate = clip.rate.checked_mul(u32::from(align)).ok_or(AudioError::Clip)?;
    let data_len = clip.frames().checked_mul(usize::from(align)).ok_or(AudioError::Clip)?;
    let riff_len = u32::try_from(data_len).ok().and_then(|n| n.checked_add(36)).ok_or(AudioError::Clip)?;
    let total = data_len.checked_add(44).ok_or(AudioError::Clip)?;
    bytes.try_reserve(total.saturating_sub(bytes.len())).map_err(|_| AudioError::Capacity)?;
    bytes.clear();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_len.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&clip.rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&align.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data_len as u32).to_le_bytes());
    for frame in 0..clip.frames() {
        for &sample in clip.frame(frame).unwrap() {
            let pcm = (f64::from(sample) * 32768.).round().clamp(-32768., 32767.) as i16;
            bytes.extend_from_slice(&pcm.to_le_bytes());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mixer, VoiceSettings};

    fn fixture(kind: u16, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
        out.extend_from_slice(b"JUNK\x01\0\0\0x\0");
        out.extend_from_slice(b"fmt \x10\0\0\0");
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(4 * u32::from(bits / 8)).to_le_bytes());
        out.extend_from_slice(&(bits / 8).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        if !data.len().is_multiple_of(2) {
            out.push(0);
        }
        let size = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&size.to_le_bytes());
        out
    }

    #[test]
    fn pcm16_export_round_trips_sliced_stereo() {
        let clip = PcmClip::new(vec![0., 0., -1., 0.5, 0.25, 1., 0., 0.], 48_000, 2).unwrap();
        let slice = clip.slice_frames(1..3).unwrap();
        let mut bytes = Vec::with_capacity(128);
        let pointer = bytes.as_ptr();
        encode_pcm16_into(&slice, &mut bytes).unwrap();
        assert_eq!(bytes.as_ptr(), pointer);
        let decoded = decode(&bytes, 2).unwrap();
        assert_eq!(decoded.sample_rate(), 48_000);
        assert_eq!(decoded.frame(0).unwrap(), &[-1., 0.5]);
        assert_eq!(decoded.frame(1).unwrap(), &[0.25, 32767. / 32768.]);
        assert_eq!(encode_pcm16(&slice).unwrap(), bytes);
    }

    #[test]
    fn rejects_inconsistent_byte_rate() {
        let mut bytes = fixture(1, 16, &[0, 0]);
        let fmt = bytes.windows(4).position(|tag| tag == b"fmt ").unwrap();
        bytes[fmt + 16..fmt + 20].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode(&bytes, 10).is_err());
    }

    #[test]
    fn decodes_pcm_and_plays() {
        let bytes = fixture(1, 16, &[0, 128, 0, 0]);
        let clip = decode(&bytes, 2).unwrap();
        let mut mixer = Mixer::new(4, 1).unwrap();
        mixer.play(clip, VoiceSettings::default()).unwrap();
        let mut output = [0.; 4];
        mixer.mix_into(&mut output).unwrap();
        assert_eq!(output, [-1., -1., 0., 0.]);
        assert!(decode(&bytes, 1).is_err());
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n], 2).is_err());
        }
    }

    #[test]
    fn rejects_nonfinite_float_and_unsupported_format() {
        assert!(decode(&fixture(3, 32, &0.5f32.to_le_bytes()), 1).is_ok());
        assert!(decode(&fixture(3, 32, &f32::NAN.to_le_bytes()), 1).is_err());
        assert!(decode(&fixture(1, 12, &[0, 0]), 1).is_err());
    }

    #[test]
    fn extensible_pcm_and_float_validate_subtype_and_layout() {
        fn extensible(kind: u16, bits: u16, data: &[u8]) -> Vec<u8> {
            let mut bytes = fixture(1, bits, data);
            let fmt = bytes.windows(4).position(|w| w == b"fmt ").unwrap();
            bytes[fmt + 4..fmt + 8].copy_from_slice(&40u32.to_le_bytes());
            bytes[fmt + 8..fmt + 10].copy_from_slice(&0xfffeu16.to_le_bytes());
            let mut extra = Vec::new();
            extra.extend_from_slice(&22u16.to_le_bytes());
            extra.extend_from_slice(&bits.to_le_bytes());
            extra.extend_from_slice(&4u32.to_le_bytes());
            extra.extend_from_slice(&kind.to_le_bytes());
            extra.extend_from_slice(&[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
            bytes.splice(fmt + 24..fmt + 24, extra);
            let size = (bytes.len() - 8) as u32;
            bytes[4..8].copy_from_slice(&size.to_le_bytes());
            bytes
        }
        let pcm = extensible(1, 24, &[0, 0, 128]);
        assert!(decode(&pcm, 1).is_ok());
        assert!(decode(&extensible(3, 32, &0.5f32.to_le_bytes()), 1).is_ok());
        let mut padded = extensible(1, 24, &[0xff, 0x00, 0x80]);
        let fmt = padded.windows(4).position(|w| w == b"fmt ").unwrap();
        padded[fmt + 26..fmt + 28].copy_from_slice(&16u16.to_le_bytes());
        assert_eq!(decode(&padded, 1).unwrap().frame(0).unwrap(), &[-1.]);
        let mut bad = pcm.clone();
        let fmt = bad.windows(4).position(|w| w == b"fmt ").unwrap();
        bad[fmt + 8 + 20..fmt + 8 + 24].copy_from_slice(&0x10u32.to_le_bytes());
        assert!(decode(&bad, 1).is_err());
        bad = pcm;
        bad[fmt + 8 + 39] ^= 1;
        assert!(decode(&bad, 1).is_err());
    }

    #[test]
    fn decodes_integer_widths_with_correct_sign() {
        for (bits, data) in [(8, vec![0, 128]), (24, vec![0, 0, 128, 0, 0, 0]), (32, vec![0, 0, 0, 128, 0, 0, 0, 0])] {
            let clip = decode(&fixture(1, bits, &data), 2).unwrap();
            let mut mixer = Mixer::new(4, 1).unwrap();
            mixer.play(clip, VoiceSettings::default()).unwrap();
            let mut output = [0.; 4];
            mixer.mix_into(&mut output).unwrap();
            assert_eq!(output, [-1., -1., 0., 0.]);
        }
    }
}
