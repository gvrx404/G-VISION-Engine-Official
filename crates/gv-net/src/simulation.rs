//! Local, unauthenticated movement transport. One command per player per server tick.
use glam::Vec3;
use gv_gameplay::{CharacterMotor, MovementInput};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    io,
    net::{SocketAddr, UdpSocket},
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Command {
    pub sequence: u32,
    pub x: i8,
    pub z: i8,
    pub jump: bool,
}

impl Command {
    pub fn encode(self) -> [u8; 11] {
        let mut bytes = [0u8; 11];
        bytes[..4].copy_from_slice(b"GVI1");
        bytes[4..8].copy_from_slice(&self.sequence.to_le_bytes());
        bytes[8] = self.x as u8;
        bytes[9] = self.z as u8;
        bytes[10] = self.jump as u8;
        bytes
    }
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 11 || &bytes[..4] != b"GVI1" || bytes[10] > 1 || bytes[8..10].contains(&128) {
            return None;
        }
        Some(Self {
            sequence: u32::from_le_bytes(bytes[4..8].try_into().ok()?),
            x: bytes[8] as i8,
            z: bytes[9] as i8,
            jump: bytes[10] == 1,
        })
    }
    fn apply(self, motor: &mut CharacterMotor, hz: Rate) {
        motor.step(
            MovementInput { wish_direction: Vec3::new(self.x as f32, 0., self.z as f32) / 127., jump: self.jump },
            1. / hz.get() as f32,
        );
    }
}

#[derive(Clone, Copy)]
pub struct Rate(u32);
impl Rate {
    pub fn new(hz: u32) -> Option<Self> {
        matches!(hz, 30 | 60 | 128).then_some(Self(hz))
    }
    pub fn get(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct State {
    pub tick: u64,
    pub ack: u32,
    pub motor: CharacterMotor,
}

impl Default for State {
    fn default() -> Self {
        Self {
            tick: 0,
            ack: 0,
            motor: CharacterMotor {
                position: Vec3::ZERO,
                velocity: Vec3::ZERO,
                speed: 6.,
                jump_speed: 5.,
                grounded: true,
            },
        }
    }
}

impl State {
    fn encode(&self) -> [u8; 49] {
        let mut data = [0u8; 49];
        data[..4].copy_from_slice(b"GVS2");
        data[4..12].copy_from_slice(&self.tick.to_le_bytes());
        data[12..16].copy_from_slice(&self.ack.to_le_bytes());
        for (dst, f) in data[16..40]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.motor.position.to_array().into_iter().chain(self.motor.velocity.to_array()))
        {
            dst.copy_from_slice(&f.to_le_bytes());
        }
        data[40] = self.motor.grounded as u8;
        data[41..45].copy_from_slice(&self.motor.speed.to_le_bytes());
        data[45..49].copy_from_slice(&self.motor.jump_speed.to_le_bytes());
        data
    }
    fn encode_legacy(&self) -> [u8; 41] {
        let mut data: [u8; 41] = self.encode()[..41].try_into().unwrap();
        data[..4].copy_from_slice(b"GVS1");
        data
    }

    pub fn decode(data: &[u8]) -> Option<Self> {
        let legacy = data.len() == 41 && &data[..4] == b"GVS1";
        let current = data.len() == 49 && &data[..4] == b"GVS2";
        if (!legacy && !current) || data[40] > 1 {
            return None;
        }
        let mut v = [0.; 6];
        for (dst, chunk) in v.iter_mut().zip(data[16..40].as_chunks::<4>().0.iter()) {
            *dst = f32::from_le_bytes(*chunk);
            if !dst.is_finite() {
                return None;
            }
        }
        let mut s = Self {
            tick: u64::from_le_bytes(data[4..12].try_into().ok()?),
            ack: u32::from_le_bytes(data[12..16].try_into().ok()?),
            ..Self::default()
        };
        s.motor.position = Vec3::from_slice(&v);
        s.motor.velocity = Vec3::from_slice(&v[3..]);
        s.motor.grounded = data[40] == 1;
        if current {
            let speed = f32::from_le_bytes(data[41..45].try_into().ok()?);
            let jump_speed = f32::from_le_bytes(data[45..49].try_into().ok()?);
            if !speed.is_finite() || !jump_speed.is_finite() || speed < 0. || jump_speed < 0. {
                return None;
            }
            s.motor.speed = speed;
            s.motor.jump_speed = jump_speed;
        }
        Some(s)
    }
}

pub struct Prediction {
    pub motor: CharacterMotor,
    last: State,
    rate: Rate,
    pending: VecDeque<Command>,
}
impl Prediction {
    pub fn new(rate: Rate) -> Self {
        Self { motor: State::default().motor, last: State::default(), rate, pending: VecDeque::with_capacity(128) }
    }

    /// Unacknowledged commands in submission order for transport retransmission.
    /// Reading these commands does not advance prediction.
    pub fn pending_commands(&self) -> impl ExactSizeIterator<Item = Command> + DoubleEndedIterator + '_ {
        self.pending.iter().copied()
    }
    pub fn submit(&mut self, cmd: Command) -> bool {
        let previous = self.pending.back().map_or(self.last.ack, |c| c.sequence);
        if self.pending.len() >= 128
            || previous.checked_add(1) != Some(cmd.sequence)
            || cmd.x == i8::MIN
            || cmd.z == i8::MIN
        {
            return false;
        }
        cmd.apply(&mut self.motor, self.rate);
        self.pending.push_back(cmd);
        true
    }
    pub fn reconcile(&mut self, state: State) -> bool {
        if !state.motor.position.is_finite()
            || !state.motor.velocity.is_finite()
            || !state.motor.speed.is_finite()
            || !state.motor.jump_speed.is_finite()
            || state.motor.speed < 0.
            || state.motor.jump_speed < 0.
            || state.tick <= self.last.tick
            || state.ack < self.last.ack
            || state.ack > self.pending.back().map_or(self.last.ack, |c| c.sequence)
        {
            return false;
        }
        while self.pending.front().is_some_and(|c| c.sequence <= state.ack) {
            self.pending.pop_front();
        }
        self.last = state;
        self.motor = state.motor;
        for c in &self.pending {
            c.apply(&mut self.motor, self.rate)
        }
        true
    }
}

/// Snapshot wire format. Legacy snapshots omit movement configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnapshotVersion {
    Legacy,
    #[default]
    Current,
}

#[derive(Default)]
struct Player {
    state: State,
    pending: BTreeMap<u32, Command>,
    last_seen: u64,
}

/// Cumulative transport counters. Counters saturate rather than wrap.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TransportStats {
    pub received: u64,
    pub malformed: u64,
    pub rejected: u64,
    pub queued: u64,
    pub simulated: u64,
    pub snapshots_sent: u64,
    pub snapshots_dropped: u64,
    pub snapshot_errors: u64,
}

pub struct Server {
    players: HashMap<SocketAddr, Player>,
    tick: u64,
    rate: Rate,
    stats: TransportStats,
    snapshot_version: SnapshotVersion,
    receive_budget: usize,
}
impl Server {
    pub fn new(rate: Rate) -> Self {
        Self {
            players: HashMap::with_capacity(100),
            tick: 0,
            rate,
            stats: TransportStats::default(),
            snapshot_version: SnapshotVersion::Current,
            receive_budget: 256,
        }
    }
    /// Select the wire format for all connected clients.
    pub fn set_snapshot_version(&mut self, version: SnapshotVersion) {
        self.snapshot_version = version;
    }

    /// Bound incoming datagrams processed per simulation tick.
    pub fn set_receive_budget(&mut self, budget: usize) -> bool {
        if !(1..=4096).contains(&budget) {
            return false;
        }
        self.receive_budget = budget;
        true
    }

    pub fn stats(&self) -> TransportStats {
        self.stats
    }
    fn accept(&mut self, addr: SocketAddr, c: Command) {
        if !addr.ip().is_loopback() || self.players.len() >= 100 && !self.players.contains_key(&addr) {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
            return;
        }
        let ack = self.players.get(&addr).map_or(0, |p| p.state.ack);
        if c.sequence <= ack || c.sequence - ack > 128 {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
            return;
        }
        let p = self.players.entry(addr).or_default();
        if let std::collections::btree_map::Entry::Vacant(entry) = p.pending.entry(c.sequence) {
            entry.insert(c);
            p.last_seen = self.tick;
            self.stats.queued = self.stats.queued.saturating_add(1);
        } else {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
        }
    }
    /// Drive with a nonblocking socket bound to loopback. Snapshot send errors
    /// are counted per player so one failed send cannot interrupt simulation.
    pub fn step(&mut self, socket: &UdpSocket) -> io::Result<()> {
        let next_tick = self.tick.checked_add(1).ok_or_else(|| io::Error::other("server tick counter exhausted"))?;
        let mut bytes = [0u8; 12];
        for _ in 0..self.receive_budget {
            match socket.recv_from(&mut bytes) {
                Ok((n, addr)) => {
                    self.stats.received = self.stats.received.saturating_add(1);
                    if let Some(c) = Command::decode(&bytes[..n]) {
                        self.accept(addr, c)
                    } else {
                        self.stats.malformed = self.stats.malformed.saturating_add(1);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                #[cfg(windows)]
                Err(e) if e.raw_os_error() == Some(10040) || e.kind() == io::ErrorKind::ConnectionReset => continue,
                Err(e) => return Err(e),
            }
        }
        self.tick = next_tick;
        self.players.retain(|_, p| self.tick - p.last_seen <= u64::from(self.rate.get()) * 5);
        for (addr, p) in &mut self.players {
            // Acknowledge only commands actually simulated, in sequence order.
            let next = p.state.ack.checked_add(1).and_then(|seq| p.pending.remove(&seq));
            if next.is_some() {
                self.stats.simulated = self.stats.simulated.saturating_add(1);
            }
            let command = next.unwrap_or(Command { sequence: p.state.ack, x: 0, z: 0, jump: false });
            command.apply(&mut p.state.motor, self.rate);
            p.state.tick = self.tick;
            p.state.ack = command.sequence;
            let current;
            let legacy;
            let packet: &[u8] = match self.snapshot_version {
                SnapshotVersion::Current => {
                    current = p.state.encode();
                    &current
                }
                SnapshotVersion::Legacy => {
                    legacy = p.state.encode_legacy();
                    &legacy
                }
            };
            match socket.send_to(packet, addr) {
                Err(e) => {
                    self.stats.snapshots_dropped = self.stats.snapshots_dropped.saturating_add(1);
                    if e.kind() != io::ErrorKind::WouldBlock {
                        self.stats.snapshot_errors = self.stats.snapshot_errors.saturating_add(1);
                    }
                }
                Ok(_) => self.stats.snapshots_sent = self.stats.snapshots_sent.saturating_add(1),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn receive_budget_and_tick_exhaustion_are_checked() {
        let mut server = Server::new(Rate::new(60).unwrap());
        assert!(!server.set_receive_budget(0));
        assert!(!server.set_receive_budget(4097));
        assert!(server.set_receive_budget(1));
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        server.tick = u64::MAX;
        assert!(server.step(&socket).is_err());
        assert_eq!(server.tick, u64::MAX);
        assert_eq!(server.stats().received, 0);
    }

    #[test]
    fn receive_budget_defers_extra_datagrams() {
        let mut server = Server::new(Rate::new(60).unwrap());
        server.set_receive_budget(1);
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        for sequence in 1..=2 {
            client
                .send_to(&Command { sequence, x: 0, z: 0, jump: false }.encode(), socket.local_addr().unwrap())
                .unwrap();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        for expected in 1..=2 {
            while server.stats().received < expected {
                assert!(std::time::Instant::now() < deadline, "datagram {expected} timed out");
                server.step(&socket).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(server.stats().received, expected);
        }
    }

    #[test]
    fn invalid_reconciliation_preserves_pending_commands() {
        let mut prediction = Prediction::new(Rate::new(60).unwrap());
        assert!(prediction.submit(Command { sequence: 1, x: 127, z: 0, jump: false }));
        let position = prediction.motor.position;
        let mut state = State { tick: 1, ack: 1, ..State::default() };
        state.motor.position.x = f32::NAN;
        assert!(!prediction.reconcile(state));
        assert_eq!(prediction.motor.position, position);
        assert_eq!(prediction.pending.len(), 1);
        state.motor.position = Vec3::ZERO;
        assert!(prediction.reconcile(state));
        assert!(prediction.pending.is_empty());
    }

    #[test]
    fn pending_commands_expose_only_unacknowledged_inputs() {
        let mut prediction = Prediction::new(Rate::new(60).unwrap());
        let command = Command { sequence: 1, x: 127, z: 0, jump: false };
        for sequence in 1..=3 {
            assert!(prediction.submit(Command { sequence, ..command }));
        }
        assert_eq!(prediction.pending_commands().map(|c| c.sequence).collect::<Vec<_>>(), [1, 2, 3]);
        assert!(prediction.reconcile(State { tick: 1, ack: 2, ..State::default() }));
        assert_eq!(prediction.pending_commands().collect::<Vec<_>>(), [Command { sequence: 3, ..command }]);
    }
    #[test]
    fn loopback_reconciles_loss_and_reordering() {
        for hz in [30, 60, 128] {
            let rate = Rate::new(hz).unwrap();
            let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
            socket.set_nonblocking(true).unwrap();
            let client = UdpSocket::bind("127.0.0.1:0").unwrap();
            client.connect(socket.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(std::time::Duration::from_secs(1))).unwrap();
            let mut server = Server::new(rate);
            let mut prediction = Prediction::new(rate);
            let c = Command { sequence: 1, x: 127, z: 0, jump: false };
            for sequence in 1..=4 {
                assert!(prediction.submit(Command { sequence, ..c }))
            }
            for sequence in [3, 2, 3, 999] {
                client.send(&Command { sequence, ..c }.encode()).unwrap();
            }
            let mut buf = [0; 64];
            // UDP delivery can lag a nonblocking poll on hosted runners.
            // Drain each emitted snapshot while waiting for all sent datagrams.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            let mut state = None;
            while server.stats().received < 4 {
                assert!(std::time::Instant::now() < deadline, "initial datagrams timed out");
                let sent = server.stats().snapshots_sent;
                server.step(&socket).unwrap();
                if server.stats().snapshots_sent > sent {
                    let n = client.recv(&mut buf).unwrap();
                    state = Some(State::decode(&buf[..n]).unwrap());
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let state = state.unwrap();
            assert_eq!(state.ack, 0);
            assert_eq!(state.motor.position.x, 0.);
            assert!(prediction.reconcile(state));
            for sequence in [1, 4] {
                client.send(&Command { sequence, ..c }.encode()).unwrap();
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            let mut ack = 0;
            while ack < 4 {
                assert!(std::time::Instant::now() < deadline, "reconciliation timed out at {ack}");
                let sent = server.stats().snapshots_sent;
                server.step(&socket).unwrap();
                if server.stats().snapshots_sent > sent {
                    let n = client.recv(&mut buf).unwrap();
                    let state = State::decode(&buf[..n]).unwrap();
                    assert!(state.ack >= ack && state.ack <= ack + 1);
                    // A newer server tick can acknowledge the same input when
                    // the next datagram has yet to arrive.
                    assert!(prediction.reconcile(state));
                    ack = state.ack;
                    assert!(!prediction.reconcile(state));
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(prediction.pending_commands().len(), 0);
            assert!((prediction.motor.position.x - 4. * 6. / hz as f32).abs() < 0.00001);
        }
    }

    #[test]
    fn transport_counters_track_duplicates_and_invalid_packets() {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        let address = socket.local_addr().unwrap();
        let command = Command { sequence: 1, x: 0, z: 0, jump: false }.encode();
        client.send_to(b"bad", address).unwrap();
        client.send_to(&command, address).unwrap();
        client.send_to(&command, address).unwrap();
        let mut server = Server::new(Rate::new(60).unwrap());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while server.stats().received < 3 {
            assert!(std::time::Instant::now() < deadline, "datagrams timed out");
            server.step(&socket).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let stats = server.stats();
        assert_eq!((stats.received, stats.malformed, stats.rejected, stats.queued), (3, 1, 1, 1));
        assert_eq!(stats.simulated, 1);
        assert!(stats.snapshots_sent >= 1);
        assert_eq!(stats.snapshots_dropped, 0);
    }

    #[test]
    fn failed_snapshot_does_not_interrupt_other_players() {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client.set_read_timeout(Some(std::time::Duration::from_secs(1))).unwrap();
        let command = Command { sequence: 1, x: 127, z: 0, jump: false };
        let mut server = Server::new(Rate::new(60).unwrap());
        server.accept("[::1]:12345".parse().unwrap(), command);
        server.accept(client.local_addr().unwrap(), command);
        server.step(&socket).unwrap();
        let mut bytes = [0; 64];
        let n = client.recv(&mut bytes).unwrap();
        assert_eq!(State::decode(&bytes[..n]).unwrap().ack, 1);
        assert!(server.players.values().all(|p| p.state.tick == 1 && p.state.ack == 1));
        assert_eq!(server.stats().snapshots_sent, 1);
        assert_eq!(server.stats().snapshot_errors, 1);
        assert_eq!(server.stats().snapshots_dropped, 1);
    }

    #[test]
    fn server_can_send_legacy_snapshots() {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client.set_read_timeout(Some(std::time::Duration::from_secs(1))).unwrap();
        let mut server = Server::new(Rate::new(60).unwrap());
        server.set_snapshot_version(SnapshotVersion::Legacy);
        server.accept(client.local_addr().unwrap(), Command { sequence: 1, x: 0, z: 0, jump: false });
        server.step(&socket).unwrap();
        let mut bytes = [0; 64];
        let n = client.recv(&mut bytes).unwrap();
        assert_eq!(n, 41);
        assert_eq!(&bytes[..4], b"GVS1");
        assert_eq!(State::decode(&bytes[..n]).unwrap().ack, 1);
    }

    #[test]
    fn snapshots_preserve_motor_configuration_and_read_legacy_packets() {
        let mut state = State::default();
        state.motor.speed = 12.;
        state.motor.jump_speed = 8.;
        let mut bytes = state.encode();
        let decoded = State::decode(&bytes).unwrap();
        assert_eq!((decoded.motor.speed, decoded.motor.jump_speed), (12., 8.));
        bytes[41..45].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(State::decode(&bytes).is_none());
        let legacy_bytes = state.encode_legacy();
        let legacy = State::decode(&legacy_bytes).unwrap();
        assert_eq!(legacy.motor.speed, State::default().motor.speed);
        assert!(State::decode(&bytes[..3]).is_none());
    }

    #[test]
    fn invalid_bytes_and_rates() {
        assert!(Rate::new(0).is_none());
        let mut bytes = Command { sequence: 1, x: 1, z: 1, jump: false }.encode();
        for len in 0..bytes.len() {
            assert!(Command::decode(&bytes[..len]).is_none())
        }
        bytes[10] = 2;
        assert!(Command::decode(&bytes).is_none());
        let mut snapshot = State::default().encode();
        snapshot[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(State::decode(&snapshot).is_none());
    }
}
