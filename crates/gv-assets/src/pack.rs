//! Deterministic uncompressed assets for small sample bundles.
use std::collections::BTreeMap;
use std::io::{self, Read};

#[derive(Default)]
pub struct Pack<'a>(BTreeMap<&'a str, &'a [u8]>);

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid asset pack")
}

fn take<'a>(src: &mut &'a [u8], len: usize) -> io::Result<&'a [u8]> {
    src.split_off(..len).ok_or_else(invalid)
}

impl<'a> Pack<'a> {
    pub fn insert(&mut self, name: &'a str, bytes: &'a [u8]) -> io::Result<()> {
        if name.is_empty()
            || name.len() > 255
            || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
            || name.starts_with('.')
            || self.0.contains_key(name)
            || bytes.len() > u32::MAX as usize
            || self.0.len() >= 65535
        {
            return Err(invalid());
        }
        self.0.insert(name, bytes);
        Ok(())
    }
    pub fn get(&self, name: &str) -> Option<&'a [u8]> {
        self.0.get(name).copied()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"GVP1".to_vec();
        out.extend((self.0.len() as u16).to_le_bytes());
        for (&name, &bytes) in &self.0 {
            out.push(name.len() as u8);
            out.extend((bytes.len() as u32).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(bytes);
        }
        out
    }
    pub fn open(mut bytes: &'a [u8]) -> io::Result<Self> {
        if take(&mut bytes, 4)? != b"GVP1" {
            return Err(invalid());
        }
        let mut count = [0; 2];
        bytes.read_exact(&mut count)?;
        let mut pack = Self::default();
        for _ in 0..u16::from_le_bytes(count) {
            let mut lengths = [0; 5];
            bytes.read_exact(&mut lengths)?;
            let len = u32::from_le_bytes(lengths[1..5].try_into().unwrap());
            let name = std::str::from_utf8(take(&mut bytes, lengths[0] as usize)?).map_err(|_| invalid())?;
            pack.insert(name, take(&mut bytes, len as usize)?)?;
        }
        if !bytes.is_empty() {
            return Err(invalid());
        }
        Ok(pack)
    }
}

#[test]
fn rejects_duplicate_and_truncated_entries() {
    let mut p = Pack::default();
    p.insert("scene.wgsl", b"foo").unwrap();
    assert!(p.insert("scene.wgsl", b"bar").is_err());
    assert!(p.insert("../a", b"").is_err());
    let data = p.encode();
    for n in 0..data.len() {
        assert!(Pack::open(&data[..n]).is_err())
    }
    let loaded = Pack::open(&data).unwrap();
    assert_eq!(loaded.get("scene.wgsl").unwrap(), b"foo");
    assert_eq!(loaded.encode(), data);
}
