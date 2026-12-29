<div align="center">
  <img src="assets/g.gif" width="540" alt="G-VISION Game Engine">
  <h1>G-VISION Game Engine</h1>
  <p>Engine integration progress</p>
  <a href="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/ci.yml"><img src="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/progress.yml"><img src="https://github.com/gvrx404/G-VISION-Engine-Official/actions/workflows/progress.yml/badge.svg" alt="Progress publisher status"></a>
</div>

## Production integration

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

The example runs 128 fixed simulation ticks between render samples, discards 15 warmup samples, and stops after delivery or 360 render samples. It reports fixed-tick CPU time, CPU render submission time, GPU pass time when timestamp queries are available, and renderer tracked payload sizes. CPU submission time is not GPU completion time. The process working set is not currently sampled, and the tracked renderer payload does not include driver allocations. Treat this as a repeatable traversal workload, not a full interactive frame capture.
