# PlaySession CPU benchmark — GitHub Windows 2022 run 289

Captured by COWT benchmark run 289 at commit `3886cd775839975fde7f4d5ce6b839408e674d4b`. The hosted CPU job passed, parsed all three PlaySession samples and uploaded the raw log plus JSON aggregate.

Runner identity: AMD EPYC 7763 64-Core Processor (2 cores / 4 logical processors exposed to the job), Microsoft Windows Server 2022 Datacenter build 20348, 64-bit.

Each sample used 128 objects and 4,096 fixed ticks.

| Workload | Elapsed min / median / max | ns per tick min / median / max | Worst tick min / median / max |
| --- | ---: | ---: | ---: |
| Box runtime with one FixedUpdate action per object | 134.9594 / 137.3533 / 153.2578 ms | 32,949 / 33,534 / 37,416 | 86.9 / 97.3 / 132.5 µs |
| Traversal with water and delivery interaction | 143.7281 / 144.0007 / 151.3495 ms | 35,090 / 35,156 / 36,951 | 107.8 / 116.5 / 325.9 µs |

Traversal delivered at tick 1,242 with score 5,354 and cargo integrity 100% in all three samples.

This sample is kept separate from the hosted Xeon 8370C and local Ryzen 5 7600X measurements. It excludes rendering and presentation and is not a full-frame 60 FPS measurement.
