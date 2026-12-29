# PlaySession CPU benchmark — GitHub Windows 2022 — 2026-12-29

Captured by COWT benchmark workflow run 279 at commit `60e292db9965c11734ec3b14d03db02fb964a871`. The hosted Windows 2022 job passed and uploaded the raw output in the `hosted-cpu-report` artifact. The hosted runner's exact CPU model was not recorded.

Both workloads used 128 objects and 4,096 fixed ticks in a release build.

| Workload | Elapsed | Time per tick | Throughput | Worst observed tick |
| --- | ---: | ---: | ---: | ---: |
| Box runtime with one FixedUpdate action per object | 109.7308 ms | 26.790 µs | 37,328 ticks/s | 125.2 µs |
| Traversal with water and delivery interaction | 115.6545 ms | 28.236 µs | 35,416 ticks/s | 75.9 µs |

Traversal delivered at tick 1,242 with score 5,354 and cargo integrity 100%.

This is one hosted CPU sample. It is kept separate from the four-run local Windows 10 Pro / Ryzen 5 7600X sample. It excludes rendering and presentation, and does not establish the full-frame 60 FPS target.
