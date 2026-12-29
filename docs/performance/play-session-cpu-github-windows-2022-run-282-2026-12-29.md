# PlaySession CPU benchmark — GitHub Windows 2022 hosted samples

Captured by COWT benchmark runs 282 and 285. Run 282 used commit `9f08ce2e54acdd22fdcf60f7d7a1603281b27fdc`; run 285 used `d653e24b298197b39b608f2d6dc55ff991240f66`. Both hosted Windows 2022 jobs completed successfully, and run 285 archived a parser-validated JSON report with the raw benchmark output.

Runner details from the job log:

- CPU: Intel Xeon Platinum 8370C at 2.80 GHz, 2 cores / 4 logical processors
- OS: Microsoft Windows Server 2022 Datacenter, build 20348, 64-bit
- Build: release
- Workloads: 128 objects and 4,096 fixed ticks

| Workload | Run 282 elapsed / ns per tick | Run 285 elapsed / ns per tick | Elapsed range | Worst-tick range |
| --- | ---: | ---: | ---: | ---: |
| Box runtime with one FixedUpdate action per object | 137.4668 ms / 33,561 ns | 137.0026 ms / 33,448 ns | 137.0026–137.4668 ms | 94.9–170.9 µs |
| Traversal with water and delivery interaction | 147.7221 ms / 36,065 ns | 145.9984 ms / 35,644 ns | 145.9984–147.7221 ms | 93.0–96.6 µs |

Traversal delivered at tick 1,242 with score 5,354 and cargo integrity 100% in both runs. Throughput ranged from 29,796–29,897 ticks/s for the box runtime and 27,728–28,055 ticks/s for traversal.

These are two hosted CPU samples from the same identified machine. They are not combined with the local Ryzen 5 7600X runs or used as a regression baseline. They exclude rendering and presentation, and do not establish the full-frame 60 FPS target.
