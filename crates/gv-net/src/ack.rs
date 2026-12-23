//! A bounded receipt window for monotonically increasing session message IDs.
//! IDs do not wrap within a session.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Receipt {
    New,
    Duplicate,
    TooOld,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AckWindow {
    newest: Option<u64>,
    mask: u64,
}

impl AckWindow {
    /// Record an ID. Bit zero represents the newest received message.
    pub fn observe(&mut self, id: u64) -> Receipt {
        let Some(newest) = self.newest else {
            self.newest = Some(id);
            self.mask = 1;
            return Receipt::New;
        };
        if id > newest {
            let distance = id - newest;
            self.mask = if distance >= 64 { 1 } else { (self.mask << distance) | 1 };
            self.newest = Some(id);
            return Receipt::New;
        }
        let distance = newest - id;
        if distance >= 64 {
            return Receipt::TooOld;
        }
        let bit = 1u64 << distance;
        if self.mask & bit != 0 {
            Receipt::Duplicate
        } else {
            self.mask |= bit;
            Receipt::New
        }
    }

    pub fn contains(&self, id: u64) -> bool {
        self.newest.is_some_and(|newest| id <= newest && newest - id < 64 && self.mask & (1u64 << (newest - id)) != 0)
    }

    /// Encode the current window. An empty window has no acknowledgement.
    pub fn encode(&self) -> Option<[u8; 16]> {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&self.newest?.to_le_bytes());
        bytes[8..].copy_from_slice(&self.mask.to_le_bytes());
        Some(bytes)
    }

    /// Decode a nonempty acknowledgement window.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 16 {
            return None;
        }
        let newest = u64::from_le_bytes(bytes[..8].try_into().ok()?);
        let mask = u64::from_le_bytes(bytes[8..].try_into().ok()?);
        if mask & 1 == 0 || (newest < 63 && mask >> (newest + 1) != 0) {
            return None;
        }
        Some(Self { newest: Some(newest), mask })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_reordered_and_duplicate_messages() {
        let mut window = AckWindow::default();
        assert_eq!(window.encode(), None);
        assert_eq!(window.observe(70), Receipt::New);
        assert_eq!(window.observe(68), Receipt::New);
        assert_eq!(window.observe(68), Receipt::Duplicate);
        assert_eq!(window.observe(6), Receipt::TooOld);
        assert!(window.contains(70));
        assert!(window.contains(68));
        assert!(!window.contains(69));
        assert_eq!(AckWindow::decode(&window.encode().unwrap()), Some(window));
        assert_eq!(window.observe(200), Receipt::New);
        assert!(!window.contains(70));
    }

    #[test]
    fn rejects_impossible_wire_masks() {
        let mut bytes = [0; 16];
        assert!(AckWindow::decode(&bytes).is_none());
        bytes[8] = 3;
        assert!(AckWindow::decode(&bytes).is_none());
        bytes[0] = 1;
        assert!(AckWindow::decode(&bytes).is_some());
        assert!(AckWindow::decode(&bytes[..15]).is_none());
    }
}
