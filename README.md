<div align="center">
  <img src="assets/g.gif" width="540" alt="G-VISION Game Engine">
  <h1>G-VISION Game Engine</h1>
  <p>Engine integration progress</p>
  <a href="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/ci.yml"><img src="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/progress.yml"><img src="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/progress.yml/badge.svg" alt="Progress publisher status"></a>
</div>

## Production integration

The native coastal island benchmark is under development; see
[`docs/ISLAND_BENCHMARK.md`](docs/ISLAND_BENCHMARK.md) for current asset
acquisition and renderer status.

[![G-VISION engine status map](docs/progress-overview.svg)](https://gvrx404.github.io/G-VISION-Engine-Official/progress.html)

🟩 Complete · 🟨 In progress · ⬛ Remaining

Each square represents one integration check. Select a square on the dashboard to see what must work and how it was tested.

[Open the live progress dashboard](https://gvrx404.github.io/G-VISION-Engine-Official/progress.html) · [Detailed subsystem map](docs/progress-status.svg) · [Progress history](https://gvrx404.github.io/G-VISION-Engine-Official/history.html) · [Production plan](docs/ENGINE_INTEGRATION.md)

GitHub Actions updates the panel after pushes to main. The percentage counts passed checks for the first integrated build. Release qualification is tracked separately from individual features.

## Delivery slice route profile

Run the fixed native delivery route and collect 1080p forward-render timings:

```powershell
cargo run --locked --release -p gv-editor --features native --example delivery_route_profile -- Game-engine/Delivery-Slice
```

On Windows, collect the same report with process memory sampling:

```powershell
.\tools\bench\measure_delivery_route.ps1
```

The script writes the raw profile and a JSON memory report under `target/delivery-route-profile/<timestamp>`. The example runs 128 fixed simulation ticks between render samples, discards 15 warmup samples, and stops after delivery or 360 render samples. CPU submission time is not GPU completion time, and renderer tracked payload does not include driver allocations. Treat this as a repeatable traversal workload, not a full interactive frame capture.

The [latest local RTX 3050 sample](docs/performance/delivery-route-2026-12-29.md) records the measured timings and memory with the limits of this workload.

When the dedicated GPU benchmark runner is enabled, CI runs this route profile, uploads its raw timing and memory report, and compares p95, maximum and memory values against the four-run RTX 3050 baseline with a 1.5× limit.

For a CPU-only PlaySession microbenchmark, run `cargo bench --locked -p gv-runtime --bench play_session`. It runs both the box-runtime and traversal workloads; the [nine-run local CPU report](docs/performance/play-session-cpu-2026-12-29.md) records timing ranges and machine details. Hosted results are separated by runner identity: [first Windows 2022 sample](docs/performance/play-session-cpu-github-windows-2022-2026-12-29.md), [Xeon 8370C samples](docs/performance/play-session-cpu-github-windows-2022-run-282-2026-12-29.md), and the [three-run EPYC 7763 aggregate](docs/performance/play-session-cpu-github-windows-2022-run-289-2026-12-29.md). CI archives three raw samples and a validated JSON summary with host details. These exclude rendering and presentation, so they are not full-frame measurements.
