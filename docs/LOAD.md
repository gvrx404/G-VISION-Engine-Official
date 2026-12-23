# Loopback movement load

Run `cargo run --release -p gv-net --example load` to repeat. One Windows host ran a release build with independent UDP sockets on 127.0.0.1. Each row covers four seconds. No warmup was excluded.

| Clients | Hz | Ticks | Median | p99 | Peak | Late | Same-tick acknowledgements |
|---|---|---|---|---|---|---|---|
| 10 | 128 | 512 | 78 µs | 104.6 µs | 125.5 µs | 0 | 5,120 / 5,120 |
| 100 | 60 | 240 | 534.8 µs | 919.3 µs | 1,120.6 µs | 0 | 24,000 / 24,000 |
| 100 | 30 | 120 | 526.1 µs | 694.8 µs | 846.7 µs | 0 | 12,000 / 12,000 |

The timed interval covers nonblocking receive, validation, shared movement, per-client state encoding and sends. Clients send before each step and drain responses after it on the same thread. Late means the server finished after its absolute tick deadline, including delays from prior work. A current acknowledgement means the client read a response carrying the command sequence in the same iteration.

This is a short local baseline. It excludes rendering, game logic beyond movement, Jolt, opponent replication, visibility, encryption, real network conditions and long-run jitter. It cannot establish a full match performance budget.
