//! Bounded datagram fragmentation for snapshot payloads.
//! Both peers must use the same datagram size and message limits.
const HEADER: usize = 20;
const MAX_PARTS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentError {
    InvalidConfig,
    InvalidPacket,
    Limit,
    Stale,
    Conflict,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SnapshotFragmentError {
    #[error(transparent)]
    Replication(#[from] crate::replication::ReplicationError),
    #[error("fragmentation failed: {0:?}")]
    Fragment(FragmentError),
}

#[derive(Debug, Clone, Copy)]
pub struct FragmentConfig {
    datagram_bytes: usize,
    max_message_bytes: usize,
}

impl FragmentConfig {
    pub fn new(datagram_bytes: usize, max_message_bytes: usize) -> Result<Self, FragmentError> {
        if !(HEADER + 1..=65_507).contains(&datagram_bytes)
            || max_message_bytes == 0
            || max_message_bytes > u32::MAX as usize
        {
            return Err(FragmentError::InvalidConfig);
        }
        Ok(Self { datagram_bytes, max_message_bytes })
    }

    fn payload(self) -> usize {
        self.datagram_bytes - HEADER
    }

    fn parts(self, size: usize) -> Result<usize, FragmentError> {
        let count = size.div_ceil(self.payload());
        if size == 0 || size > self.max_message_bytes || count > MAX_PARTS {
            return Err(FragmentError::Limit);
        }
        Ok(count)
    }

    /// Encode a validated replication delta and split it for transport.
    /// The caller supplies a monotonically increasing message ID per session.
    pub fn split_snapshot(
        self,
        id: u64,
        delta: &crate::replication::ReplicationDelta,
        limits: crate::replication::ReplicationLimits,
    ) -> Result<Vec<Vec<u8>>, SnapshotFragmentError> {
        let bytes = delta.encode(limits)?;
        self.split(id, &bytes).map_err(SnapshotFragmentError::Fragment)
    }

    /// Encode one message into datagrams. IDs must increase within a session.
    pub fn split(self, id: u64, message: &[u8]) -> Result<Vec<Vec<u8>>, FragmentError> {
        let count = self.parts(message.len())?;
        Ok((0..count).map(|index| self.packet(id, message, index, count)).collect())
    }

    fn packet(self, id: u64, message: &[u8], index: usize, count: usize) -> Vec<u8> {
        let start = index * self.payload();
        let end = start.saturating_add(self.payload()).min(message.len());
        let mut packet = Vec::with_capacity(HEADER + end - start);
        packet.extend_from_slice(b"GVF1");
        packet.extend_from_slice(&id.to_le_bytes());
        packet.extend_from_slice(&(message.len() as u32).to_le_bytes());
        packet.extend_from_slice(&(index as u16).to_le_bytes());
        packet.extend_from_slice(&(count as u16).to_le_bytes());
        packet.extend_from_slice(&message[start..end]);
        packet
    }

    /// Decode a bounded missing-fragment request and generate its datagrams.
    /// Session authentication and request rate limits belong to the transport.
    pub fn retransmit_request(self, message: &[u8], request: &[u8]) -> Result<Vec<Vec<u8>>, FragmentError> {
        if request.len() < 14 || request.len() > self.datagram_bytes || &request[..4] != b"GVR1" {
            return Err(FragmentError::InvalidPacket);
        }
        let id = u64::from_le_bytes(request[4..12].try_into().unwrap());
        let count = u16::from_le_bytes(request[12..14].try_into().unwrap()) as usize;
        if count == 0 || count > MAX_PARTS || request.len() != 14 + count * 2 {
            return Err(FragmentError::InvalidPacket);
        }
        let indices: Vec<_> =
            request[14..].as_chunks::<2>().0.iter().map(|bytes| u16::from_le_bytes(*bytes) as usize).collect();
        self.retransmit(id, message, &indices)
    }

    /// Re-encode only requested fragments for a retransmission. Indices must
    /// be strictly increasing and belong to this original message.
    pub fn retransmit(self, id: u64, message: &[u8], indices: &[usize]) -> Result<Vec<Vec<u8>>, FragmentError> {
        let count = self.parts(message.len())?;
        if indices.iter().any(|&index| index >= count) || indices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(FragmentError::InvalidPacket);
        }
        Ok(indices.iter().map(|&index| self.packet(id, message, index, count)).collect())
    }
}

/// Bounded sender-side retention for selective retransmission. The transport
/// owns acknowledgements, expiry and peer authentication.
pub struct FragmentSender {
    config: FragmentConfig,
    messages: std::collections::BTreeMap<u64, Vec<u8>>,
    bytes: usize,
    byte_limit: usize,
    message_limit: usize,
    newest: Option<u64>,
}

impl FragmentSender {
    pub fn new(config: FragmentConfig, byte_limit: usize, message_limit: usize) -> Result<Self, FragmentError> {
        if byte_limit == 0 || message_limit == 0 {
            return Err(FragmentError::InvalidConfig);
        }
        Ok(Self { config, messages: Default::default(), bytes: 0, byte_limit, message_limit, newest: None })
    }

    /// Retain a message and produce its initial datagrams. Rejected messages
    /// do not consume an ID or evict previously retained data.
    pub fn queue(&mut self, id: u64, message: &[u8]) -> Result<Vec<Vec<u8>>, FragmentError> {
        if self.newest.is_some_and(|newest| id <= newest) {
            return Err(FragmentError::Stale);
        }
        self.config.parts(message.len())?;
        let total = self.bytes.checked_add(message.len()).ok_or(FragmentError::Limit)?;
        if total > self.byte_limit || self.messages.len() >= self.message_limit {
            return Err(FragmentError::Limit);
        }
        let mut retained = Vec::new();
        retained.try_reserve_exact(message.len()).map_err(|_| FragmentError::Limit)?;
        retained.extend_from_slice(message);
        let packets = self.config.split(id, &retained)?;
        self.messages.insert(id, retained);
        self.bytes = total;
        self.newest = Some(id);
        Ok(packets)
    }

    pub fn retained_bytes(&self) -> usize {
        self.bytes
    }

    /// Release a message after acknowledgement or transport-level expiry.
    pub fn release(&mut self, id: u64) -> bool {
        let Some(message) = self.messages.remove(&id) else { return false };
        self.bytes -= message.len();
        true
    }

    /// Release messages covered by a transport-level cumulative acknowledgement.
    /// Returns the number released. Use only when the peer acknowledges every
    /// message through this ID.
    pub fn release_through(&mut self, id: u64) -> usize {
        let newer = if id == u64::MAX { std::collections::BTreeMap::new() } else { self.messages.split_off(&(id + 1)) };
        let released = self.messages.len();
        let bytes: usize = self.messages.values().map(Vec::len).sum();
        self.messages = newer;
        self.bytes -= bytes;
        released
    }

    /// Release only messages explicitly acknowledged in the receipt window.
    /// IDs outside the window remain retained for transport-level expiry.
    pub fn release_acknowledged(&mut self, ack: &crate::ack::AckWindow) -> usize {
        let mut released = 0;
        let mut bytes = 0;
        self.messages.retain(|id, message| {
            if ack.contains(*id) {
                released += 1;
                bytes += message.len();
                false
            } else {
                true
            }
        });
        self.bytes -= bytes;
        released
    }

    /// Number of messages currently retained for retransmission.
    pub fn retained_messages(&self) -> usize {
        self.messages.len()
    }

    pub fn retry(&self, request: &[u8]) -> Result<Vec<Vec<u8>>, FragmentError> {
        if request.len() < 14 || request.len() > self.config.datagram_bytes || &request[..4] != b"GVR1" {
            return Err(FragmentError::InvalidPacket);
        }
        let id = u64::from_le_bytes(request[4..12].try_into().unwrap());
        let message = self.messages.get(&id).ok_or(FragmentError::Stale)?;
        self.config.retransmit_request(message, request)
    }
}

struct Assembly {
    id: u64,
    data: Vec<u8>,
    received: Vec<bool>,
    remaining: usize,
}

/// Reassemble one message at a time. A newer valid message supersedes an
/// incomplete older one. Duplicate datagrams are accepted if identical.
pub struct Reassembler {
    config: FragmentConfig,
    active: Option<Assembly>,
    retired_through: Option<u64>,
}

impl Reassembler {
    pub fn new(config: FragmentConfig) -> Self {
        Self { config, active: None, retired_through: None }
    }

    pub fn reset(&mut self) {
        self.active = None;
        self.retired_through = None;
    }

    /// Discard an incomplete message after the caller's timeout expires.
    /// Late fragments of that message remain stale until the session resets.
    pub fn discard_incomplete(&mut self) -> Option<u64> {
        let active = self.active.take()?;
        self.retired_through = Some(active.id);
        Some(active.id)
    }

    /// ID and missing fragment indices for the current incomplete message.
    /// The caller decides when and how to request retransmission.
    pub fn missing_fragments(&self) -> Option<(u64, impl Iterator<Item = usize> + '_)> {
        let active = self.active.as_ref()?;
        Some((active.id, active.received.iter().enumerate().filter_map(|(i, received)| (!received).then_some(i))))
    }

    /// Encode missing indices into requests that each fit one configured
    /// datagram. The caller must associate the message ID with its original
    /// payload and validate the peer before responding.
    pub fn missing_requests(&self) -> Vec<Vec<u8>> {
        let Some((id, missing)) = self.missing_fragments() else { return Vec::new() };
        let per_packet = ((self.config.datagram_bytes - 14) / 2).min(MAX_PARTS);
        let indices: Vec<_> = missing.collect();
        indices
            .chunks(per_packet)
            .map(|chunk| {
                let mut packet = Vec::with_capacity(14 + chunk.len() * 2);
                packet.extend_from_slice(b"GVR1");
                packet.extend_from_slice(&id.to_le_bytes());
                packet.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
                for &index in chunk {
                    packet.extend_from_slice(&(index as u16).to_le_bytes());
                }
                packet
            })
            .collect()
    }

    pub fn pending_bytes(&self) -> usize {
        self.active.as_ref().map_or(0, |a| a.data.len())
    }

    pub fn push(&mut self, packet: &[u8]) -> Result<Option<Vec<u8>>, FragmentError> {
        if packet.len() <= HEADER || packet.len() > self.config.datagram_bytes || &packet[..4] != b"GVF1" {
            return Err(FragmentError::InvalidPacket);
        }
        let id = u64::from_le_bytes(packet[4..12].try_into().unwrap());
        let size = u32::from_le_bytes(packet[12..16].try_into().unwrap()) as usize;
        let index = u16::from_le_bytes(packet[16..18].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(packet[18..20].try_into().unwrap()) as usize;
        let expected = self.config.parts(size)?;
        if count != expected || index >= count {
            return Err(FragmentError::InvalidPacket);
        }
        let start = index * self.config.payload();
        let end = start.saturating_add(self.config.payload()).min(size);
        if packet.len() - HEADER != end - start {
            return Err(FragmentError::InvalidPacket);
        }
        if self.retired_through.is_some_and(|last| id <= last) || self.active.as_ref().is_some_and(|a| id < a.id) {
            return Err(FragmentError::Stale);
        }
        if self.active.as_ref().is_some_and(|a| a.id == id && a.data.len() != size) {
            return Err(FragmentError::Conflict);
        }
        if self.active.as_ref().is_none_or(|a| a.id != id) {
            let mut data = Vec::new();
            data.try_reserve_exact(size).map_err(|_| FragmentError::Limit)?;
            data.resize(size, 0);
            self.active = Some(Assembly { id, data, received: vec![false; count], remaining: count });
        }
        let active = self.active.as_mut().unwrap();
        let payload = &packet[HEADER..];
        if active.received[index] {
            return if &active.data[start..end] == payload { Ok(None) } else { Err(FragmentError::Conflict) };
        }
        active.data[start..end].copy_from_slice(payload);
        active.received[index] = true;
        active.remaining -= 1;
        if active.remaining == 0 {
            self.retired_through = Some(id);
            return Ok(Some(self.active.take().unwrap().data));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_release_preserves_newer_messages_and_id_order() {
        let mut sender = FragmentSender::new(FragmentConfig::new(32, 64).unwrap(), 64, 4).unwrap();
        sender.queue(2, b"one").unwrap();
        sender.queue(5, b"two").unwrap();
        sender.queue(9, b"three").unwrap();
        assert_eq!(sender.release_through(5), 2);
        assert_eq!(sender.retained_messages(), 1);
        assert_eq!(sender.retained_bytes(), 5);
        assert_eq!(sender.release_through(5), 0);
        assert_eq!(sender.queue(5, b"old"), Err(FragmentError::Stale));
        assert_eq!(sender.release_through(u64::MAX), 1);
        assert_eq!(sender.retained_bytes(), 0);
        assert!(sender.queue(10, b"new").is_ok());
    }

    #[test]
    fn sender_retains_until_released_and_rejects_over_budget() {
        let config = FragmentConfig::new(24, 32).unwrap();
        let mut sender = FragmentSender::new(config, 12, 2).unwrap();
        let packets = sender.queue(1, b"abcdefghij").unwrap();
        assert_eq!(sender.retained_bytes(), 10);
        assert_eq!(sender.queue(2, b"xyz"), Err(FragmentError::Limit));
        let mut receiver = Reassembler::new(config);
        receiver.push(&packets[0]).unwrap();
        let requests = receiver.missing_requests();
        assert_eq!(sender.retry(&requests[0]).unwrap(), packets[1..]);
        assert!(sender.release(1));
        assert_eq!(sender.retry(&requests[0]), Err(FragmentError::Stale));
        assert!(sender.queue(2, b"xyz").is_ok());
        assert_eq!(sender.queue(1, b"x"), Err(FragmentError::Stale));
    }

    #[test]
    fn missing_requests_fit_datagrams_and_reject_malformed_requests() {
        let config = FragmentConfig::new(21, 32).unwrap();
        let message = b"abcdefghij";
        let parts = config.split(11, message).unwrap();
        let mut receiver = Reassembler::new(config);
        receiver.push(&parts[2]).unwrap();
        let requests = receiver.missing_requests();
        assert!(requests.len() > 1);
        let mut result = None;
        for request in &requests {
            assert!(request.len() <= 21);
            for part in config.retransmit_request(message, request).unwrap() {
                if let Some(bytes) = receiver.push(&part).unwrap() {
                    result = Some(bytes);
                }
            }
        }
        assert_eq!(result, Some(message.to_vec()));
        assert!(receiver.missing_requests().is_empty());
        let mut invalid = requests[0].clone();
        invalid[12] = 255;
        assert!(config.retransmit_request(message, &invalid).is_err());
        assert!(config.retransmit_request(message, &requests[0][..13]).is_err());
    }

    #[test]
    fn retransmit_only_missing_fragments() {
        let config = FragmentConfig::new(24, 32).unwrap();
        let message = b"abcdefghij";
        let parts = config.split(9, message).unwrap();
        let mut receiver = Reassembler::new(config);
        assert_eq!(receiver.push(&parts[1]), Ok(None));
        let (id, missing) = receiver.missing_fragments().unwrap();
        let indices: Vec<_> = missing.collect();
        assert_eq!(indices, [0, 2]);
        assert!(config.retransmit(id, message, &[2, 2]).is_err());
        assert!(config.retransmit(id, message, &[3]).is_err());
        let retry = config.retransmit(id, message, &indices).unwrap();
        assert_eq!(retry, [parts[0].clone(), parts[2].clone()]);
        assert_eq!(receiver.push(&retry[0]), Ok(None));
        assert_eq!(receiver.push(&retry[1]), Ok(Some(message.to_vec())));
        assert!(receiver.missing_fragments().is_none());
    }

    #[test]
    fn reassembles_a_replication_snapshot() {
        use crate::replication::{ReplicationDelta, ReplicationLimits};
        use crate::{EntityDelta, Tick};
        let limits = ReplicationLimits { components: 10, bytes: 1024 };
        let delta = ReplicationDelta {
            tick: Tick(42),
            base: None,
            upserts: vec![EntityDelta { entity: 3, component_type: 2, bytes: vec![7; 100] }],
            removed: vec![],
        };
        let config = FragmentConfig::new(48, 1024).unwrap();
        let mut receiver = Reassembler::new(config);
        let mut complete = None;
        for part in config.split_snapshot(42, &delta, limits).unwrap().iter().rev() {
            if let Some(bytes) = receiver.push(part).unwrap() {
                complete = Some(bytes);
            }
        }
        let decoded = ReplicationDelta::decode(&complete.unwrap(), limits).unwrap();
        assert_eq!(decoded.tick, Tick(42));
        assert_eq!(decoded.upserts[0].bytes, vec![7; 100]);
    }

    #[test]
    fn reorders_and_deduplicates_datagrams() {
        let config = FragmentConfig::new(24, 32).unwrap();
        let parts = config.split(7, b"abcdefghij").unwrap();
        let mut receiver = Reassembler::new(config);
        assert_eq!(receiver.push(&parts[2]), Ok(None));
        assert_eq!(receiver.push(&parts[2]), Ok(None));
        assert_eq!(receiver.push(&parts[0]), Ok(None));
        assert_eq!(receiver.push(&parts[1]), Ok(Some(b"abcdefghij".to_vec())));
        assert_eq!(receiver.pending_bytes(), 0);
        assert_eq!(receiver.push(&parts[0]), Err(FragmentError::Stale));
    }

    #[test]
    fn invalid_packets_preserve_pending_message() {
        let config = FragmentConfig::new(24, 16).unwrap();
        let parts = config.split(1, b"abcdefgh").unwrap();
        let mut receiver = Reassembler::new(config);
        receiver.push(&parts[0]).unwrap();
        let mut conflict = parts[0].clone();
        conflict[HEADER] ^= 1;
        assert_eq!(receiver.push(&conflict), Err(FragmentError::Conflict));
        let mut invalid = parts[1].clone();
        invalid[4..12].copy_from_slice(&2u64.to_le_bytes());
        invalid.pop();
        assert_eq!(receiver.push(&invalid), Err(FragmentError::InvalidPacket));
        assert_eq!(receiver.push(&parts[1]), Ok(Some(b"abcdefgh".to_vec())));
        assert_eq!(config.split(2, &[0; 17]), Err(FragmentError::Limit));
    }

    #[test]
    fn discarded_message_cannot_restart_from_late_fragments() {
        let config = FragmentConfig::new(24, 16).unwrap();
        let parts = config.split(4, b"abcdefgh").unwrap();
        let mut receiver = Reassembler::new(config);
        receiver.push(&parts[0]).unwrap();
        assert_eq!(receiver.discard_incomplete(), Some(4));
        assert_eq!(receiver.pending_bytes(), 0);
        assert_eq!(receiver.push(&parts[1]), Err(FragmentError::Stale));
        assert_eq!(receiver.discard_incomplete(), None);
        let next = config.split(5, b"ok").unwrap();
        assert_eq!(receiver.push(&next[0]), Ok(Some(b"ok".to_vec())));
    }

    #[test]
    fn newer_message_replaces_incomplete_and_reset_clears_session() {
        let config = FragmentConfig::new(24, 16).unwrap();
        let old = config.split(1, b"abcdefgh").unwrap();
        let new = config.split(2, b"xyz").unwrap();
        let mut receiver = Reassembler::new(config);
        receiver.push(&old[0]).unwrap();
        assert_eq!(receiver.push(&new[0]), Ok(Some(b"xyz".to_vec())));
        assert_eq!(receiver.push(&old[1]), Err(FragmentError::Stale));
        receiver.reset();
        assert_eq!(receiver.push(&old[0]), Ok(None));
    }
}

#[cfg(test)]
mod selective_ack_tests {
    use super::*;
    use crate::ack::AckWindow;

    #[test]
    fn releases_only_explicitly_received_messages() {
        let mut sender = FragmentSender::new(FragmentConfig::new(64, 100).unwrap(), 100, 5).unwrap();
        for id in [1, 70, 71, 72] {
            sender.queue(id, &[1, 2]).unwrap();
        }
        let mut ack = AckWindow::default();
        ack.observe(72);
        ack.observe(70);
        assert_eq!(sender.release_acknowledged(&ack), 2);
        assert_eq!(sender.retained_bytes(), 4);
        assert_eq!(sender.retained_messages(), 2);
        assert!(sender.release(1));
        assert!(sender.release(71));
        assert_eq!(sender.release_acknowledged(&ack), 0);
    }
}
