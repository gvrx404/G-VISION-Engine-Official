# PlaySession CPU benchmark — GitHub Windows 2022 run 282

Captured by COWT benchmark workflow run 282 at commit `9f08ce2e54acdd22fdcf60f7d7a1603281b27fdc`. The hosted Windows 2022 job completed successfully and archived the raw benchmark output.

Runner details from the job log:

- CPU: Intel Xeon Platinum 8370C at 2.80 GHz, 2 cores / 4 logical processors
- OS: Microsoft Windows Server 2022 Datacenter, build 20348, 64-bit
- Build: release
- Workloads: 128 objects and 4,096 fixed ticks

| Workload | Elapsed | Time per tick | Throughput | Worst observed tick |
| --- | ---: | ---: | ---: | ---: |
| Box runtime with one FixedUpdate action per object | 137.4668 ms | 33.561 µs | 29,796 ticks/s | 94.9 µs |
| Traversal with water and delivery interaction | 147.7221 ms | 36.065 µs | 27,728 ticks/s | 96.6 µs |

Traversal delivered at tick 1,242 with score 5,354 and cargo integrity 100%.

This is one hosted CPU sample. It is not combined with the local Ryzen 5 7600X runs or used as a regression baseline. It excludes rendering and presentation, and does not establish the full-frame 60 FPS target.
