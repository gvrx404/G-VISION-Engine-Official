//! Independently compressed entries with a seekable index.
use flate2::{write::ZlibEncoder, Compression, Decompress, FlushDecompress, Status};
use std::{
    collections::BTreeMap,
    io::{self, Read, Seek, SeekFrom, Write},
};

const BLOCK_BYTES: usize = 64 * 1024;

struct LimitedWriter<'a, W> {
    inner: &'a mut W,
    remaining: u64,
    written: u64,
    exceeded: bool,
}

impl<W: Write> Write for LimitedWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            self.exceeded = true;
            return Ok(0);
        }
        let count = bytes.len().min(usize::try_from(self.remaining).unwrap_or(usize::MAX));
        let written = self.inner.write(&bytes[..count])?;
        self.remaining -= written as u64;
        self.written += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Write a pack one entry at a time. Names must be sorted and unique.
/// Writing starts at the current position; trailing destination bytes are not truncated.
pub fn write_generated<W, F, B>(writer: &mut W, names: &[String], mut generate: F) -> io::Result<()>
where
    W: Write + Seek,
    F: FnMut(&str) -> io::Result<B>,
    B: AsRef<[u8]>,
{
    if names.len() > 65535 || names.iter().any(|n| !valid_name(n)) || names.windows(2).any(|w| w[0] >= w[1]) {
        return Err(invalid());
    }
    let mut positions = Vec::new();
    positions.try_reserve_exact(names.len()).map_err(io::Error::other)?;
    let start = writer.stream_position()?;
    let index_size = 8u64 + names.iter().map(|n| 30u64 + n.len() as u64).sum::<u64>();
    writer.write_all(b"GVS2")?;
    writer.write_all(&(names.len() as u32).to_le_bytes())?;
    for name in names {
        writer.write_all(&[name.len() as u8])?;
        writer.write_all(name.as_bytes())?;
        positions.push(writer.stream_position()?);
        writer.write_all(&[0; 29])?;
    }
    let mut offset = index_size;
    for (name, position) in names.iter().zip(positions) {
        let raw = generate(name)?;
        let raw = raw.as_ref();
        let raw_bytes = u64::try_from(raw.len()).map_err(|_| invalid())?;
        let payload_offset = offset;
        let payload_start = start.checked_add(payload_offset).ok_or_else(invalid)?;
        writer.seek(SeekFrom::Start(payload_start))?;
        let (compression_result, compressed_bytes, exceeded_limit) = {
            let mut limited = LimitedWriter { inner: &mut *writer, remaining: raw_bytes, written: 0, exceeded: false };
            let result = {
                let mut encoder = ZlibEncoder::new(&mut limited, Compression::default());
                encoder.write_all(raw).and_then(|()| encoder.finish().map(|_| ()))
            };
            (result, limited.written, limited.exceeded)
        };
        let use_compressed = match compression_result {
            Ok(()) => compressed_bytes < raw_bytes,
            Err(_) if exceeded_limit => false,
            Err(error) => return Err(error),
        };
        let stored_bytes = if use_compressed {
            compressed_bytes
        } else {
            writer.seek(SeekFrom::Start(payload_start))?;
            writer.write_all(raw)?;
            raw_bytes
        };
        offset = offset.checked_add(stored_bytes).ok_or_else(invalid)?;
        writer.seek(SeekFrom::Start(position))?;
        // Pack offsets are relative to the beginning of the pack.
        writer.write_all(&[u8::from(use_compressed)])?;
        writer.write_all(&payload_offset.to_le_bytes())?;
        writer.write_all(&stored_bytes.to_le_bytes())?;
        writer.write_all(&raw_bytes.to_le_bytes())?;
        writer.write_all(&crc32fast::hash(raw).to_le_bytes())?;
    }
    writer.seek(SeekFrom::Start(start.checked_add(offset).ok_or_else(invalid)?))?;
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid stream pack")
}
pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && name.split('/').all(|part| {
            !part.is_empty()
                && !part.starts_with('.')
                && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    offset: u64,
    stored: u64,
    raw: u64,
    compressed: bool,
    checksum: Option<u32>,
}

/// Build a deterministic pack. Each entry can be decoded independently.
pub fn encode(entries: &BTreeMap<String, Vec<u8>>) -> io::Result<Vec<u8>> {
    let mut writer = io::Cursor::new(Vec::new());
    let mut names = Vec::new();
    names.try_reserve_exact(entries.len()).map_err(io::Error::other)?;
    names.extend(entries.keys().cloned());
    write_generated(&mut writer, &names, |name| Ok(&entries[name]))?;
    Ok(writer.into_inner())
}

fn verify_checksum(bytes: &[u8], expected: Option<u32>, cancelled: &mut impl FnMut() -> bool) -> io::Result<()> {
    if let Some(expected) = expected {
        let mut hash = crc32fast::Hasher::new();
        for chunk in bytes.chunks(BLOCK_BYTES) {
            if cancelled() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "Pack checksum cancelled"));
            }
            hash.update(chunk);
        }
        if hash.finalize() != expected {
            return Err(invalid());
        }
    }
    Ok(())
}

/// A bounded view of a pack embedded in a larger seekable file.
/// Offsets exposed to the pack reader are relative to the view.
pub struct PackSlice<R> {
    reader: R,
    start: u64,
    length: u64,
    position: u64,
}

impl<R: Read + Seek> PackSlice<R> {
    pub fn new(mut reader: R, start: u64, length: u64) -> io::Result<Self> {
        let end = start.checked_add(length).ok_or_else(invalid)?;
        if end > reader.seek(SeekFrom::End(0))? {
            return Err(invalid());
        }
        reader.seek(SeekFrom::Start(start))?;
        Ok(Self { reader, start, length, position: 0 })
    }
}

impl<R: Read + Seek> Read for PackSlice<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = (self.length - self.position).min(buffer.len() as u64) as usize;
        let read = self.reader.read(&mut buffer[..count])?;
        self.position += read as u64;
        Ok(read)
    }
}

impl<R: Read + Seek> Seek for PackSlice<R> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(n) => self.position.checked_add_signed(n),
            SeekFrom::End(n) => self.length.checked_add_signed(n),
        }
        .filter(|&n| n <= self.length)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek outside pack"))?;
        self.reader.seek(SeekFrom::Start(self.start + position))?;
        self.position = position;
        Ok(position)
    }
}

pub struct StreamPack<R> {
    reader: R,
    entries: PackIndex,
}

/// Index metadata. Reading this does not verify the payload checksum.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct EntryInfo {
    pub stored_bytes: u64,
    pub raw_bytes: u64,
    pub compressed: bool,
    pub crc32: Option<u32>,
}

/// Aggregate index sizes. Payloads are not decoded or verified by this report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct PackStats {
    pub entries: usize,
    pub compressed_entries: usize,
    pub stored_bytes: u64,
    pub raw_bytes: u64,
    pub largest_raw_entry: u64,
    pub checksummed: bool,
}

/// Shared validated index for readers of the same immutable pack.
#[derive(Clone)]
pub struct PackIndex(std::sync::Arc<BTreeMap<String, Entry>>, bool);

impl PackIndex {
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    pub fn entry_info(&self, name: &str) -> Option<EntryInfo> {
        self.0.get(name).map(|entry| EntryInfo {
            stored_bytes: entry.stored,
            raw_bytes: entry.raw,
            compressed: entry.compressed,
            crc32: entry.checksum,
        })
    }
}

impl<R> StreamPack<R> {
    /// Summarize index sizes with checked arithmetic.
    pub fn stats(&self) -> io::Result<PackStats> {
        let mut stats = PackStats {
            entries: self.entries.0.len(),
            compressed_entries: 0,
            stored_bytes: 0,
            raw_bytes: 0,
            largest_raw_entry: 0,
            checksummed: self.has_checksums(),
        };
        for entry in self.entries.0.values() {
            stats.stored_bytes = stats.stored_bytes.checked_add(entry.stored).ok_or_else(invalid)?;
            stats.raw_bytes = stats.raw_bytes.checked_add(entry.raw).ok_or_else(invalid)?;
            stats.largest_raw_entry = stats.largest_raw_entry.max(entry.raw);
            stats.compressed_entries += usize::from(entry.compressed);
        }
        Ok(stats)
    }

    pub fn entry_info(&self, name: &str) -> Option<EntryInfo> {
        self.entries.entry_info(name)
    }

    /// Whether this pack carries per-entry CRC32 checksums.
    pub fn has_checksums(&self) -> bool {
        self.entries.1
    }

    /// Iterate entry names in deterministic order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.names()
    }

    pub fn index(&self) -> PackIndex {
        self.entries.clone()
    }

    /// The reader must refer to the same immutable pack used to validate the index.
    pub fn with_index(reader: R, index: PackIndex) -> Self {
        Self { reader, entries: index }
    }
}

impl<R: Read + Seek> StreamPack<R> {
    /// Batch small index reads on file-backed sources. Drop the read-ahead
    /// buffer before random payload access, which seeks to an absolute offset.
    pub fn open_buffered(mut reader: R) -> io::Result<Self> {
        let index = StreamPack::open(io::BufReader::with_capacity(BLOCK_BYTES, &mut reader))?.entries;
        Ok(Self::with_index(reader, index))
    }

    pub fn open(mut reader: R) -> io::Result<Self> {
        let length = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut header = [0; 8];
        reader.read_exact(&mut header)?;
        let checksummed = match &header[..4] {
            b"GVS1" => false,
            b"GVS2" => true,
            _ => return Err(invalid()),
        };
        let count = u32::from_le_bytes(header[4..].try_into().unwrap());
        if count > 65535 {
            return Err(invalid());
        }
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            let mut n = [0];
            reader.read_exact(&mut n)?;
            let mut name = vec![0; n[0] as usize];
            reader.read_exact(&mut name)?;
            let name = String::from_utf8(name).map_err(|_| invalid())?;
            if !valid_name(&name) {
                return Err(invalid());
            }
            let mut data = [0; 25];
            reader.read_exact(&mut data)?;
            if data[0] > 1 {
                return Err(invalid());
            }
            let checksum = if checksummed {
                let mut bytes = [0; 4];
                reader.read_exact(&mut bytes)?;
                Some(u32::from_le_bytes(bytes))
            } else {
                None
            };
            let entry = Entry {
                checksum,
                compressed: data[0] == 1,
                offset: u64::from_le_bytes(data[1..9].try_into().unwrap()),
                stored: u64::from_le_bytes(data[9..17].try_into().unwrap()),
                raw: u64::from_le_bytes(data[17..25].try_into().unwrap()),
            };
            if entry.offset.checked_add(entry.stored).is_none_or(|end| end > length)
                || (entry.compressed && entry.stored == 0)
                || (!entry.compressed && entry.raw != entry.stored)
                || entries.insert(name, entry).is_some()
            {
                return Err(invalid());
            }
        }
        let index_end = reader.stream_position()?;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(entries.len()).map_err(io::Error::other)?;
        ranges.extend(entries.values().map(|e| (e.offset, e.offset + e.stored)));
        ranges.sort_unstable();
        let mut end = index_end;
        for (start, next) in ranges {
            if start < end {
                return Err(invalid());
            }
            end = next;
        }
        Ok(Self { reader, entries: PackIndex(std::sync::Arc::new(entries), checksummed) })
    }

    /// Read and verify every payload with bounded reusable storage. Legacy
    /// packs without checksums can only be checked for valid encoding.
    pub fn verify_all_until(
        &mut self,
        max_entry_bytes: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> io::Result<usize> {
        let index = self.index();
        let mut output = Vec::new();
        let mut scratch = Vec::new();
        for name in index.names() {
            if !self.read_entry_into_until(name, max_entry_bytes, &mut output, &mut scratch, &mut cancelled)? {
                return Err(invalid());
            }
        }
        Ok(index.0.len())
    }

    /// Limit both stored and decoded allocation before reading a block.
    pub fn read_entry(&mut self, name: &str, max_bytes: usize) -> io::Result<Option<Vec<u8>>> {
        self.read_entry_until(name, max_bytes, || false)
    }

    /// Check cancellation between bounded reads and before decoding.
    pub fn read_entry_until(
        &mut self,
        name: &str,
        max_bytes: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> io::Result<Option<Vec<u8>>> {
        let mut output = Vec::new();
        let mut scratch = Vec::new();
        if self.read_entry_into_until(name, max_bytes, &mut output, &mut scratch, &mut cancelled)? {
            Ok(Some(output))
        } else {
            Ok(None)
        }
    }

    /// Read an entry into reusable buffers. Returns false for a missing entry.
    /// Output is empty on failure or cancellation. Scratch may retain capacity.
    pub fn read_entry_into_until(
        &mut self,
        name: &str,
        max_bytes: usize,
        output: &mut Vec<u8>,
        scratch: &mut Vec<u8>,
        mut cancelled: impl FnMut() -> bool,
    ) -> io::Result<bool> {
        output.clear();
        scratch.clear();
        let result = (|| {
            let interrupted = || io::Error::new(io::ErrorKind::Interrupted, "Pack read cancelled");
            if cancelled() {
                return Err(interrupted());
            }
            let Some(entry) = self.entries.0.get(name).copied() else {
                return Ok(false);
            };
            if entry.raw > max_bytes as u64 || entry.stored > max_bytes as u64 {
                return Err(invalid());
            }
            let stored_len = usize::try_from(entry.stored).map_err(|_| invalid())?;
            let raw_len = usize::try_from(entry.raw).map_err(|_| invalid())?;
            self.reader.seek(SeekFrom::Start(entry.offset))?;
            if !entry.compressed {
                output.try_reserve_exact(raw_len).map_err(io::Error::other)?;
                output.resize(raw_len, 0);
                for chunk in output.chunks_mut(BLOCK_BYTES) {
                    if cancelled() {
                        return Err(interrupted());
                    }
                    self.reader.read_exact(chunk)?;
                }
                if cancelled() {
                    return Err(interrupted());
                }
                verify_checksum(output, entry.checksum, &mut cancelled)?;
                return Ok(true);
            }
            // Refill only after the decoder consumes the previous block. It
            // may need several output windows for a single block of input.
            let window = stored_len.min(BLOCK_BYTES);
            scratch.try_reserve_exact(window).map_err(io::Error::other)?;
            scratch.resize(window, 0);
            let mut remaining = stored_len;
            let mut input = &[][..];
            // One spare byte detects expansion beyond the declared raw size.
            let capacity = raw_len.checked_add(1).ok_or_else(invalid)?;
            output.try_reserve_exact(capacity).map_err(io::Error::other)?;
            let mut decoder = Decompress::new(true);
            loop {
                if cancelled() {
                    return Err(interrupted());
                }
                if input.is_empty() && remaining != 0 {
                    let count = remaining.min(window);
                    self.reader.read_exact(&mut scratch[..count])?;
                    remaining -= count;
                    input = &scratch[..count];
                }
                let before = decoder.total_in();
                let written = decoder.total_out() as usize;
                let end = written.saturating_add(BLOCK_BYTES).min(capacity);
                if written >= end {
                    return Err(invalid());
                }
                output.resize(end, 0);
                let status = decoder
                    .decompress(input, &mut output[written..end], FlushDecompress::None)
                    .map_err(|_| invalid())?;
                if status == Status::StreamEnd {
                    break;
                }
                let consumed = (decoder.total_in() - before) as usize;
                if consumed == 0 && decoder.total_out() as usize == written {
                    return Err(invalid());
                }
                input = &input[consumed..];
            }
            if decoder.total_in() != entry.stored || decoder.total_out() != entry.raw {
                return Err(invalid());
            }
            output.truncate(raw_len);
            verify_checksum(output, entry.checksum, &mut cancelled)?;
            Ok(true)
        })();
        if !matches!(result, Ok(true)) {
            output.clear();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn verify_all_checks_payloads_limits_and_cancellation() {
        let entries = BTreeMap::from([("a".into(), vec![1; 1000]), ("b".into(), vec![2; 10])]);
        let bytes = encode(&entries).unwrap();
        let mut pack = StreamPack::open(io::Cursor::new(bytes.clone())).unwrap();
        assert_eq!(pack.verify_all_until(1000, || false).unwrap(), 2);
        assert!(pack.verify_all_until(9, || false).is_err());
        assert_eq!(pack.verify_all_until(1000, || true).unwrap_err().kind(), io::ErrorKind::Interrupted);
        let mut corrupt = bytes;
        *corrupt.last_mut().unwrap() ^= 1;
        let mut pack = StreamPack::open(io::Cursor::new(corrupt)).unwrap();
        assert!(pack.verify_all_until(1000, || false).is_err());
    }

    #[test]
    fn entry_buffers_are_reused_and_cleared_on_failure() {
        let entries = BTreeMap::from([("compressed".into(), vec![42; 100_000]), ("plain".into(), vec![1, 2, 3])]);
        let mut pack = StreamPack::open(io::Cursor::new(encode(&entries).unwrap())).unwrap();
        let mut output = Vec::with_capacity(100_001);
        let mut scratch = Vec::with_capacity(4096);
        let capacities = (output.capacity(), scratch.capacity());
        assert!(pack.read_entry_into_until("compressed", 100_000, &mut output, &mut scratch, || false).unwrap());
        assert_eq!(output, entries["compressed"]);
        assert!(pack.read_entry_into_until("plain", 3, &mut output, &mut scratch, || false).unwrap());
        assert_eq!(output, entries["plain"]);
        assert_eq!((output.capacity(), scratch.capacity()), capacities);
        assert!(pack.read_entry_into_until("plain", 3, &mut output, &mut scratch, || true).is_err());
        assert!(output.is_empty());
        assert!(!pack.read_entry_into_until("missing", 3, &mut output, &mut scratch, || false).unwrap());
    }

    #[test]
    fn index_stats_report_storage_without_decoding() {
        let entries = BTreeMap::from([("a".to_owned(), vec![1; 4096]), ("b".to_owned(), vec![2; 3])]);
        let pack = StreamPack::open(io::Cursor::new(encode(&entries).unwrap())).unwrap();
        let stats = pack.stats().unwrap();
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.raw_bytes, 4099);
        assert_eq!(stats.largest_raw_entry, 4096);
        assert_eq!(stats.compressed_entries, 1);
        assert!(stats.stored_bytes < stats.raw_bytes);
        assert!(stats.checksummed);
    }

    #[test]
    fn embedded_pack_view_respects_bounds() {
        let mut file = io::Cursor::new(vec![9; 12]);
        file.set_position(12);
        write_generated(&mut file, &["tile".into()], |_| Ok(vec![1, 2, 3])).unwrap();
        let end = file.position();
        file.write_all(&[8; 10]).unwrap();
        let mut slice = PackSlice::new(file.clone(), 12, end - 12).unwrap();
        assert!(slice.seek(SeekFrom::End(1)).is_err());
        assert_eq!(slice.seek(SeekFrom::End(0)).unwrap(), end - 12);
        assert_eq!(slice.read(&mut [0; 1]).unwrap(), 0);
        let mut pack = StreamPack::open(slice).unwrap();
        assert_eq!(pack.read_entry("tile", 10).unwrap(), Some(vec![1, 2, 3]));
        assert!(PackSlice::new(file, 12, u64::MAX).is_err());
    }

    use super::*;

    #[test]
    fn buffered_open_batches_index_reads_and_seeks_back_after_read_ahead() {
        struct CountingReader {
            cursor: Cursor<Vec<u8>>,
            reads: usize,
        }
        impl Read for CountingReader {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                self.reads += 1;
                self.cursor.read(buffer)
            }
        }
        impl Seek for CountingReader {
            fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
                self.cursor.seek(from)
            }
        }
        // Force an index field across the buffer boundary, with payloads
        // small enough to be read ahead in the second block.
        let count = 2048u32;
        let mut bytes = b"GVS1".to_vec();
        bytes.extend(count.to_le_bytes());
        let start = 8 + u64::from(count) * (26 + 8);
        for i in 0..count {
            bytes.push(8);
            bytes.extend(format!("{i:08}").bytes());
            bytes.push(0);
            bytes.extend((start + u64::from(i)).to_le_bytes());
            bytes.extend(1u64.to_le_bytes());
            bytes.extend(1u64.to_le_bytes());
        }
        bytes.extend((0..count).map(|i| i as u8));
        let mut pack = StreamPack::open_buffered(CountingReader { cursor: Cursor::new(bytes), reads: 0 }).unwrap();
        assert_eq!(pack.reader.reads, 2);
        assert_eq!(pack.read_entry("00002047", 1).unwrap(), Some(vec![255]));
        assert_eq!(pack.read_entry("00000000", 1).unwrap(), Some(vec![0]));
    }

    #[test]
    fn index_rejects_invalid_ranges_names_flags_and_sizes_before_loading() {
        let bytes = encode(&BTreeMap::from([("a".into(), vec![1, 2]), ("b".into(), vec![3, 4])])).unwrap();
        // Two 31-byte GVS2 index records with one-byte names.
        let second = 8 + 31;
        for (offset, value) in [
            (second + 1, vec![b'a']),
            (second + 1, vec![b'/']),
            (second + 2, vec![2]),
            (second + 3, 0u64.to_le_bytes().to_vec()),
            (second + 3, 71u64.to_le_bytes().to_vec()),
            (second + 3, u64::MAX.to_le_bytes().to_vec()),
            (second + 19, 1u64.to_le_bytes().to_vec()),
        ] {
            let mut broken = bytes.clone();
            broken[offset..offset + value.len()].copy_from_slice(&value);
            assert!(StreamPack::open(Cursor::new(broken)).is_err(), "offset {offset}");
        }
        let mut empty_block = bytes;
        empty_block[second + 2] = 1;
        empty_block[second + 11..second + 19].fill(0);
        assert!(StreamPack::open(Cursor::new(empty_block)).is_err());
    }

    #[test]
    fn compressed_reads_refill_one_window_and_recover_after_cancellation() {
        let mut state = 17u32;
        let mut raw = Vec::new();
        for _ in 0..(BLOCK_BYTES * 4) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            raw.push(state as u8);
        }
        raw.resize(BLOCK_BYTES * 12, 42);
        let entries = BTreeMap::from([("tile".into(), raw), ("tail".into(), vec![7])]);
        let mut pack = StreamPack::open(Cursor::new(encode(&entries).unwrap())).unwrap();
        let info = pack.entry_info("tile").unwrap();
        assert!(info.compressed && info.stored_bytes > (BLOCK_BYTES * 3) as u64);
        let mut scratch = Vec::new();
        let mut output = Vec::new();
        let mut checks = 0;
        let error = pack
            .read_entry_into_until("tile", BLOCK_BYTES * 12, &mut output, &mut scratch, || {
                checks += 1;
                checks == 4
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert!(output.is_empty());
        assert!(pack.read_entry_into_until("tile", BLOCK_BYTES * 12, &mut output, &mut scratch, || false).unwrap());
        assert_eq!(output, entries["tile"]);
        assert!(scratch.capacity() <= BLOCK_BYTES);
        assert_eq!(pack.read_entry("tail", 1).unwrap(), Some(vec![7]));
    }

    #[test]
    fn entry_read_can_cancel_between_chunks() {
        let mut state = 0x1234_5678u32;
        let raw: Vec<u8> = (0..200_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let bytes = encode(&BTreeMap::from([("tile".into(), raw)])).unwrap();
        let mut pack = StreamPack::open(io::Cursor::new(bytes)).unwrap();
        assert!(pack.entry_info("tile").unwrap().stored_bytes > 64 * 1024);
        let mut checks = 0;
        let error = pack
            .read_entry_until("tile", 300_000, || {
                checks += 1;
                checks >= 3
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert!(pack.read_entry("tile", 300_000).unwrap().is_some());
    }

    #[test]
    fn compressed_decode_can_cancel_between_output_chunks() {
        let bytes = encode(&BTreeMap::from([("tile".into(), vec![42; 500_000])])).unwrap();
        let mut pack = StreamPack::open(io::Cursor::new(bytes)).unwrap();
        assert!(pack.entry_info("tile").unwrap().compressed);
        let mut checks = 0;
        let error = pack
            .read_entry_until("tile", 500_000, || {
                checks += 1;
                checks >= 5
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(pack.read_entry("tile", 500_000).unwrap().unwrap(), vec![42; 500_000]);
    }

    #[test]
    fn checksum_verification_can_cancel_between_chunks() {
        let bytes = vec![17; 200_000];
        let mut checks = 0;
        let result = verify_checksum(&bytes, Some(crc32fast::hash(&bytes)), &mut || {
            checks += 1;
            checks == 2
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert!(verify_checksum(&bytes, Some(0), &mut || false).is_err());
    }

    #[test]
    fn checksum_rejects_uncompressed_corruption_and_reads_legacy() {
        let mut bytes = encode(&BTreeMap::from([("a".into(), vec![1, 2, 3])])).unwrap();
        assert_eq!(&bytes[..4], b"GVS2");
        *bytes.last_mut().unwrap() ^= 1;
        let mut pack = StreamPack::open(io::Cursor::new(bytes)).unwrap();
        assert!(pack.read_entry("a", 3).is_err());

        let mut legacy = b"GVS1".to_vec();
        legacy.extend(1u32.to_le_bytes());
        legacy.extend([1, b'a', 0]);
        legacy.extend(35u64.to_le_bytes());
        legacy.extend(3u64.to_le_bytes());
        legacy.extend(3u64.to_le_bytes());
        legacy.extend([1, 2, 3]);
        let mut pack = StreamPack::open(io::Cursor::new(legacy)).unwrap();
        assert_eq!(pack.read_entry("a", 3).unwrap(), Some(vec![1, 2, 3]));
    }

    #[test]
    fn compressed_entries_require_a_complete_exact_stream() {
        let bytes = encode(&BTreeMap::from([("tile".into(), vec![42; 1024])])).unwrap();
        assert_eq!(bytes[13], 1);
        let mut trailing = bytes.clone();
        let stored = u64::from_le_bytes(trailing[22..30].try_into().unwrap());
        trailing[22..30].copy_from_slice(&(stored + 1).to_le_bytes());
        trailing.push(0);
        let mut pack = StreamPack::open(io::Cursor::new(trailing)).unwrap();
        assert!(pack.read_entry("tile", 2048).is_err());
        let mut truncated = bytes;
        truncated.pop();
        truncated[22..30].copy_from_slice(&(stored - 1).to_le_bytes());
        let mut pack = StreamPack::open(io::Cursor::new(truncated)).unwrap();
        assert!(pack.read_entry("tile", 2048).is_err());
    }

    #[test]
    fn readers_share_validated_index_with_independent_positions() {
        let bytes = encode(&BTreeMap::from([("tile".into(), vec![42; 256])])).unwrap();
        let mut first = StreamPack::open(io::Cursor::new(bytes.clone())).unwrap();
        let mut second = StreamPack::with_index(io::Cursor::new(bytes), first.index());
        assert!(std::sync::Arc::ptr_eq(&first.entries.0, &second.entries.0));
        assert_eq!(first.read_entry("tile", 256).unwrap(), second.read_entry("tile", 256).unwrap());
    }
    use std::io::Cursor;
    #[test]
    fn generated_writer_matches_in_memory_encoding() {
        let entries = BTreeMap::from([("a".into(), vec![42; 4096]), ("b".into(), vec![1, 2, 3])]);
        let names: Vec<String> = entries.keys().cloned().collect();
        let mut output = Cursor::new(Vec::new());
        write_generated(&mut output, &names, |name| Ok(entries[name].clone())).unwrap();
        assert_eq!(output.into_inner(), encode(&entries).unwrap());
        assert!(write_generated(&mut Cursor::new(Vec::new()), &["b".into(), "a".into()], |_| Ok(vec![])).is_err());
    }
    #[test]
    fn roundtrip_random_access_and_limits() {
        let entries = BTreeMap::from([("terrain".into(), vec![42; 4096]), ("small".into(), vec![1, 2, 3])]);
        let bytes = encode(&entries).unwrap();
        assert!(bytes.len() < 4096);
        assert_eq!(bytes, encode(&entries).unwrap());
        let mut pack = StreamPack::open(Cursor::new(bytes.clone())).unwrap();
        assert_eq!(pack.read_entry("small", 10).unwrap().unwrap(), vec![1, 2, 3]);
        assert!(pack.read_entry("terrain", 100).is_err());
        assert_eq!(pack.read_entry("terrain", 4096).unwrap().unwrap(), vec![42; 4096]);
        assert!(pack.read_entry("missing", 10).unwrap().is_none());
        for i in 0..bytes.len() {
            assert!(StreamPack::open(Cursor::new(&bytes[..i])).is_err());
        }
    }
}
