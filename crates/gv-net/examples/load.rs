//! Closed-loop local load test. Client send/drain cost is excluded from step time.
use gv_net::simulation::{Command, Rate, Server, State};
use std::{
    io,
    net::UdpSocket,
    time::{Duration, Instant},
};

fn measure(count: usize, hz: u32) -> io::Result<()> {
    let socket = UdpSocket::bind("127.0.0.1:0")?;
    socket.set_nonblocking(true)?;
    let mut server = Server::new(Rate::new(hz).unwrap());
    let mut clients = Vec::with_capacity(count);
    for _ in 0..count {
        let client = UdpSocket::bind("127.0.0.1:0")?;
        client.connect(socket.local_addr()?)?;
        client.set_nonblocking(true)?;
        clients.push(client);
    }
    let mut times = Vec::with_capacity(512);
    let mut late = 0;
    let mut acks = 0;
    let budget = Duration::from_secs_f64(1. / hz as f64);
    let start = Instant::now();
    for sequence in 1..=hz * 4 {
        let data = Command { sequence, x: 127, z: 60, jump: sequence % hz == 1 }.encode();
        for c in &clients {
            c.send(&data)?;
        }
        let before = Instant::now();
        server.step(&socket)?;
        times.push(before.elapsed());
        let deadline = start + budget * sequence;
        late += usize::from(Instant::now() > deadline);
        for c in &clients {
            let mut buffer = [0; 64];
            loop {
                match c.recv(&mut buffer) {
                    Ok(len) => {
                        if State::decode(&buffer[..len]).is_some_and(|s| s.ack == sequence) {
                            acks += 1;
                            break;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) => return Err(e),
                }
            }
        }
        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
    }
    times.sort_unstable();
    println!(
        "{count} clients {hz} Hz, {} ticks, p50 {:?}, p99 {:?}, max {:?}, late {}, current acks {acks}/{}",
        times.len(),
        times[times.len() / 2],
        times[(times.len() * 99).div_ceil(100) - 1],
        times.last().unwrap(),
        late,
        times.len() * count
    );
    Ok(())
}

fn main() -> io::Result<()> {
    measure(10, 128)?;
    measure(100, 60)?;
    measure(100, 30)
}
