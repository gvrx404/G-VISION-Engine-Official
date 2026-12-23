use gv_net::simulation::{Rate, Server};
use std::{
    net::UdpSocket,
    time::{Duration, Instant},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let rate = Rate::new(args.next().as_deref().unwrap_or("128").parse()?).ok_or("use 30, 60 or 128 Hz")?;
    let ticks = args.next().map(|s| s.parse::<u64>()).transpose()?.unwrap_or(u64::MAX);
    let socket = UdpSocket::bind("127.0.0.1:37401")?;
    socket.set_nonblocking(true)?;
    println!("Local movement server on {} at {} Hz", socket.local_addr()?, rate.get());
    let mut server = Server::new(rate);
    let interval = Duration::from_secs_f64(1. / rate.get() as f64);
    let mut deadline = Instant::now();
    let mut peak = Duration::ZERO;
    for _ in 0..ticks {
        let start = Instant::now();
        server.step(&socket)?;
        peak = peak.max(start.elapsed());
        deadline += interval;
        if start.saturating_duration_since(deadline) > interval * 4 {
            deadline = start + interval
        }
        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
    }
    println!("{ticks} ticks, peak server step {peak:?}");
    Ok(())
}
