# PlaySession CPU benchmark — 2026-12-29

Measured with `cargo bench --locked -p gv-runtime --bench play_session` in nine consecutive successful release runs on Windows 10 Pro (build 26300), AMD Ryzen 5 7600X (6 cores, 12 logical processors). Both workloads used 128 objects and 4,096 fixed ticks.

| Workload | Elapsed range | Time per tick range | Throughput range | Worst observed tick |
| --- | ---: | ---: | ---: | ---: |
| Box runtime with one FixedUpdate action per object | 73.3386–75.3833 ms | 17.905–18.404 µs | 54,336–55,851 ticks/s | 40.5–143.5 µs |
| Traversal with water and delivery interaction | 78.7647–81.6575 ms | 19.230–19.936 µs | 50,161–52,003 ticks/s | 32.9–209.6 µs |

The traversal workload delivered at tick 1,242 in all nine runs with score 5,354 and cargo integrity 100%. Run-to-run worst-tick values vary, so they are recorded as observations rather than a latency guarantee.

This is an isolated CPU microbenchmark, not a complete game frame. It does not include rendering, presentation, audio, Studio or Player event processing, and it does not measure memory. It cannot establish the 60 FPS target. The command above reruns both workloads and prints each measured result.
