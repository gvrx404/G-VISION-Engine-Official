# Delivery route profile — 2026-12-29

Measured with `tools/bench/measure_delivery_route.ps1` on the native delivery route. The run completed delivery in 247 render samples over 31,595 fixed simulation ticks, after 15 warmup samples.

## Machine

- CPU: AMD Ryzen 5 7600X, 6 cores / 12 logical processors
- GPU: NVIDIA GeForce RTX 3050, driver 32.0.16.2147
- Render target: 1920 × 1080
- Workload: `delivery-slice-native-v1`

## Timings

| Measurement | p50 | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Fixed simulation tick | 0.0085 ms | 0.0120 ms | 0.1196 ms |
| CPU render submission | 0.0909 ms | 0.1387 ms | 0.1869 ms |
| GPU render pass | 0.5652 ms | 0.7967 ms | 0.9492 ms |

## Memory

- Process peak working set: 204,779,520 bytes
- Peak sampled private bytes: 412,348,416 bytes, sampled every 50 ms
- Renderer tracked GPU payload: 95,051,260 bytes
- Offscreen color target: 8,294,400 bytes
- Renderer tracked CPU payload: 262,629 bytes

Each reported timing is below the 16.6 ms budget, but the GPU value measures render-pass timestamps and CPU submission is measured separately. This profile does not measure complete interactive frame time or certify 60 FPS. Renderer payload excludes driver allocations. This is one local run; other concurrent workloads may affect memory sampling.
