use gv_net::simulation::{Command, Prediction, Rate, State};
use std::{net::UdpSocket, time::Duration};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rate = Rate::new(std::env::args().nth(1).as_deref().unwrap_or("128").parse()?).ok_or("invalid rate")?;
    let socket = UdpSocket::bind("127.0.0.1:0")?;
    socket.connect("127.0.0.1:37401")?;
    socket.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut prediction = Prediction::new(rate);
    let mut data = [0; 64];
    for sequence in 1..=rate.get() {
        let c = Command { sequence, x: 127, z: 0, jump: sequence == 1 };
        assert!(prediction.submit(c));
        socket.send(&c.encode())?;
        let mut received = false;
        for _ in 0..rate.get() * 2 {
            let n = socket.recv(&mut data)?;
            let state = State::decode(&data[..n]).ok_or("bad snapshot")?;
            if prediction.reconcile(state) && state.ack == sequence {
                received = true;
                break;
            }
        }
        if !received {
            return Err("command was not acknowledged".into());
        }
    }
    println!("Reconciled {} commands at {:?}", rate.get(), prediction.motor.position);
    Ok(())
}
